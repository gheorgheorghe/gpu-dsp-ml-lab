#!/usr/bin/env python3
"""
Project 3: Strictly Causal Dilated 1D TCN for MEMS/DRG Gyro
Thermal-Hysteresis, Gradient-Stress & Turn-On Drift Compensation.

Physics:
- Realistic MEMS/DRG gyro bias corrupted by:
    1) Nonlinear static temperature sensitivity b_static(T)
    2) Path-dependent thermal hysteresis (Bouc-Wen differential hysteresis ODE)
    3) Thermal gradient stress (lagged dT/dt package thermal shock)
    4) Bi-exponential turn-on self-heating & Q-factor relaxation
    5) Stochastic Angle Random Walk (ARW) + Rate Random Walk (RRW)
- Strictly causal dilated 1D TCN (left-only causal padding + channel-only
  LayerNorm, zero cross-time leakage) trained on CUDA to predict & subtract
  bias drift from strictly causal [T, dT/dt, causal_T_EMAs, turn-on time,
  causal rate-activity features].
- Evaluated on held-out thermal cycles against Raw and 3rd-Order Polynomial
  Temp-Comp via RMS rate error (deg/hr & deg/s) and Overlapping Allan
  Deviation (IEEE Std 952 ADEV) bias instability.
"""

import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent / "out"

FS = 5.0           # 5 Hz sampling
DT = 1.0 / FS      # 0.2 s
SEQ_LEN = 6000     # 20 minutes (1200 s) per thermal cycle


# ---------------------------------------------------------------------------
# Realistic MEMS/DRG Gyro Thermal-Hysteresis & Noise Simulator
# ---------------------------------------------------------------------------
def generate_temperature_profile(rng: np.random.Generator, seq_len: int = SEQ_LEN, profile_type: str = "random") -> np.ndarray:
    """Generate realistic multi-segment thermal cycling profiles in [-20, +75] deg C."""
    t = np.arange(seq_len, dtype=np.float64) * DT
    T_total = t[-1]

    if profile_type == "showcase_loop":
        # Clean cold-soak -> heat to +70C -> soak -> cool to -15C -> soak -> reheat to +40C
        knots_t = np.array([0.0, 90.0, 420.0, 520.0, 880.0, 980.0, 1200.0])
        knots_T = np.array([-10.0, -10.0, 68.0, 68.0, -15.0, -15.0, 45.0])
        T_raw = np.interp(t, knots_t, knots_T)
    else:
        # Random piecewise ramps + soaks + slow sinusoidal modulation
        n_knots = int(rng.integers(5, 9))
        knots_t = np.sort(np.concatenate([[0.0], rng.uniform(60.0, T_total - 60.0, n_knots - 2), [T_total]]))
        knots_T = rng.uniform(-18.0, 72.0, n_knots)
        # Ensure at least one strong heating & cooling swing
        knots_T[1] = rng.uniform(45.0, 72.0) if knots_T[0] < 25.0 else rng.uniform(-18.0, 5.0)
        knots_T[min(3, n_knots - 1)] = rng.uniform(-18.0, 5.0) if knots_T[1] > 35.0 else rng.uniform(48.0, 72.0)
        T_raw = np.interp(t, knots_t, knots_T)
        # Add mild ambient ripple
        T_raw += rng.uniform(0.0, 3.5) * np.sin(2.0 * math.pi * t / rng.uniform(180.0, 500.0) + rng.uniform(0, 6.28))

    # Smooth slightly with a causal 1st-order thermal inertia filter (tau = 8 s)
    T = np.empty_like(T_raw)
    T[0] = T_raw[0]
    alpha = DT / (8.0 + DT)
    for k in range(1, seq_len):
        T[k] = T[k - 1] + alpha * (T_raw[k] - T[k - 1])
    return T


def simulate_gyro_run(rng: np.random.Generator, seq_len: int = SEQ_LEN, dynamic: bool = False, profile_type: str = "random"):
    """
    Simulate one MEMS/DRG gyro thermal cycle.
    Returns dict with:
      T (deg C), bias_det (deg/hr), bias_total (deg/hr), omega_true (deg/hr),
      omega_meas (deg/hr), noise_only (deg/hr)
    """
    t = np.arange(seq_len, dtype=np.float64) * DT
    T = generate_temperature_profile(rng, seq_len, profile_type=profile_type)

    # Causal dT/dt (deg C / s)
    dT = np.zeros_like(T)
    dT[1:] = (T[1:] - T[:-1]) / DT

    # 1. Nonlinear static temperature curve (deg/hr)
    dT0 = T - 25.0
    b_static = (
        1.55 * dT0
        + 0.024 * (dT0 ** 2)
        - 0.00036 * (dT0 ** 3)
        + 7.5 * np.sin(0.085 * dT0)
    )

    # 2. Path-dependent Bouc-Wen thermal hysteresis state h(t)
    h = np.zeros_like(T)
    for k in range(1, seq_len):
        rate = dT[k]
        dh = (0.95 * rate - 0.036 * abs(rate) * h[k - 1] - 0.014 * rate * abs(h[k - 1])) * DT
        h[k] = h[k - 1] + dh
    b_hyst = 1.55 * h  # ~35-55 deg/hr loop width between heating and cooling

    # 3. Thermal gradient package stress (lagged dT/dt, tau = 35 s)
    g = np.zeros_like(T)
    a_g = DT / (35.0 + DT)
    for k in range(1, seq_len):
        g[k] = g[k - 1] + a_g * (dT[k] - g[k - 1])
    b_grad = 22.0 * g + 14.0 * np.tanh(g / 0.22)

    # 4. Bi-exponential turn-on relaxation (die self-heating + Q settling)
    b_turnon = (
        34.0 * np.exp(-t / 45.0)
        - 19.0 * np.exp(-t / 260.0)
        + 0.42 * (T[0] - 25.0) * np.exp(-t / 95.0)
    )

    # Deterministic thermal + turn-on bias (what causal compensation targets)
    bias_det = b_static + b_hyst + b_grad + b_turnon

    # 5. Stochastic noise: ARW (white) + RRW (slow random walk / OU)
    # Tactical MEMS/DRG ARW = 0.015 deg/sqrt(hr) => per-sample std at 5 Hz = 2.01 deg/hr
    arw_std_sample = 0.015 * math.sqrt(FS * 3600.0)
    arw_noise = rng.normal(0.0, arw_std_sample, seq_len)

    # Slow stochastic bias instability / RRW (Ornstein-Uhlenbeck, tau=600s, steady std ~ 0.65 deg/hr)
    rrw = np.zeros(seq_len, dtype=np.float64)
    tau_ou = 600.0
    ou_phi = math.exp(-DT / tau_ou)
    ou_sig = 0.65 * math.sqrt(1.0 - ou_phi * ou_phi)
    for k in range(1, seq_len):
        rrw[k] = ou_phi * rrw[k - 1] + rng.normal(0.0, ou_sig)

    noise_only = arw_noise + rrw
    bias_total = bias_det + noise_only

    # Optional true dynamic vehicle angular rate (deg/hr; 10 deg/s = 36,000 deg/hr)
    omega_true = np.zeros(seq_len, dtype=np.float64)
    if dynamic:
        for _ in range(int(rng.integers(2, 6))):
            t_start = int(rng.integers(100, seq_len - 400))
            dur = int(rng.integers(60, 350))
            amp_dps = rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 25.0)
            win = np.hanning(dur)
            omega_true[t_start:t_start + dur] += amp_dps * 3600.0 * win

    # Mild sensor temperature measurement noise (0.015 deg C RMS)
    T_meas = T + rng.normal(0.0, 0.015, seq_len)
    omega_meas = omega_true + bias_total

    return {
        "T": T_meas.astype(np.float32),
        "T_clean": T.astype(np.float32),
        "bias_det": bias_det.astype(np.float32),
        "bias_total": bias_total.astype(np.float32),
        "omega_true": omega_true.astype(np.float32),
        "omega_meas": omega_meas.astype(np.float32),
        "noise_only": noise_only.astype(np.float32),
    }


def extract_causal_features(T: np.ndarray, omega_meas: np.ndarray) -> np.ndarray:
    """
    Compute 10 strictly causal per-timestep input features (C=10, L=seq_len):
      0: T_norm = (T - 25) / 50
      1: T_norm^2
      2: T_norm^3
      3: causal smoothed dT/dt (scaled)
      4: causal T_ema_30s - T (captures short-term thermal lag)
      5: causal T_ema_180s - T (captures medium/long hysteresis branch!)
      6: causal T_ema_500s - T (captures full-cycle heating vs cooling memory!)
      7: log1p(t / 30) / 4.0 (turn-on elapsed time)
      8: exp(-t / 60) (fast turn-on relaxation basis)
      9: causal clipped high-pass rate activity (cannot leak DC/bias)
    Every single operation is 100% strictly causal (depends only on indices <= k).
    """
    L = len(T)
    T64 = T.astype(np.float64)
    t = np.arange(L, dtype=np.float64) * DT

    # Causal EMAs
    def causal_ema(x: np.ndarray, tau: float) -> np.ndarray:
        out = np.empty_like(x)
        out[0] = x[0]
        a = DT / (tau + DT)
        for k in range(1, len(x)):
            out[k] = out[k - 1] + a * (x[k] - out[k - 1])
        return out

    T_smooth = causal_ema(T64, 2.0)
    dT_dt = np.zeros(L, dtype=np.float64)
    dT_dt[1:] = (T_smooth[1:] - T_smooth[:-1]) / DT
    dT_dt_s = causal_ema(dT_dt, 8.0)

    ema30 = causal_ema(T64, 30.0)
    ema180 = causal_ema(T64, 180.0)
    ema500 = causal_ema(T64, 500.0)

    t_norm = (T64 - 25.0) / 50.0
    rate_diff = np.zeros(L, dtype=np.float64)
    rate_diff[1:] = np.clip((omega_meas[1:] - omega_meas[:-1]) / 100.0, -4.0, 4.0)

    feats = np.stack([
        t_norm,
        t_norm ** 2,
        t_norm ** 3,
        np.clip(dT_dt_s * 5.0, -5.0, 5.0),
        (T64 - ema30) / 10.0,
        (T64 - ema180) / 25.0,
        (T64 - ema500) / 35.0,
        np.log1p(t / 30.0) / 4.0,
        np.exp(-t / 60.0),
        rate_diff * 0.1,
    ], axis=0)
    return feats.astype(np.float32)


# ---------------------------------------------------------------------------
# Strictly Causal Dilated 1D TCN (ZERO Future Leakage)
# ---------------------------------------------------------------------------
class ChannelLayerNorm1D(nn.Module):
    """Per-timestep channel-only LayerNorm (strictly causal — no cross-time stats)."""
    def __init__(self, channels: int):
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L) -> (B, L, C) -> LN -> (B, C, L)
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class CausalDilatedBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=0)
        self.norm1 = ChannelLayerNorm1D(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, padding=0)
        self.norm2 = ChannelLayerNorm1D(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = F.silu(self.norm1(self.conv1(h)))
        h = F.pad(h, (self.pad, 0))
        h = self.norm2(self.conv2(h))
        return F.silu(h + x)


class CausalGyroTCN(nn.Module):
    """
    Strictly causal dilated 1D TCN for gyro bias compensation.
    Input : (B, 10, L) causal thermal/turn-on/rate features
    Output: (B, 1, L) predicted bias (normalized by BIAS_SCALE=100 deg/hr)
    Receptive field = 1 + 2 * 2 * (1+2+4+8+16+32+64) = 509 samples (101.8 s),
    augmented by causal multi-scale thermal EMAs for full 20-minute hysteresis memory.
    """

    def __init__(self, in_channels: int = 10, hidden_channels: int = 48, dilations=(1, 2, 4, 8, 16, 32, 64, 128)):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, hidden_channels, kernel_size=1),
            ChannelLayerNorm1D(hidden_channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            CausalDilatedBlock(hidden_channels, kernel_size=3, dilation=d) for d in dilations
        ])
        self.head = nn.Sequential(
            nn.Conv1d(hidden_channels, hidden_channels // 2, kernel_size=1),
            nn.SiLU(),
            nn.Conv1d(hidden_channels // 2, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


# ---------------------------------------------------------------------------
# Classical Baseline: 3rd-Order Polynomial Temp-Comp & Overlapping ADEV
# ---------------------------------------------------------------------------
def fit_poly3_temp_comp(T_train: np.ndarray, b_train: np.ndarray) -> np.ndarray:
    """Fit b(T) = a0 + a1*T + a2*T^2 + a3*T^3 via least squares."""
    t_flat = T_train.ravel().astype(np.float64)
    b_flat = b_train.ravel().astype(np.float64)
    A = np.column_stack([np.ones_like(t_flat), t_flat, t_flat**2, t_flat**3])
    coeffs, _, _, _ = np.linalg.lstsq(A, b_flat, rcond=None)
    return coeffs


def apply_poly3(T: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    T64 = T.astype(np.float64)
    return (coeffs[0] + coeffs[1] * T64 + coeffs[2] * T64**2 + coeffs[3] * T64**3).astype(np.float32)


def overlapping_allan_deviation(rate_dph: np.ndarray, fs: float = FS):
    """
    Exact IEEE Std 952 Overlapping Allan Deviation sigma(tau) in deg/hr.
    rate_dph: 1D array of angular rate samples in deg/hr.
    """
    N = len(rate_dph)
    tau0 = 1.0 / fs
    # Integrated phase/angle theta (in deg/hr * s; dividing by tau gives deg/hr)
    theta = np.concatenate([[0.0], np.cumsum(rate_dph.astype(np.float64)) * tau0])

    max_m = N // 3
    m_vals = np.unique(np.logspace(0, math.log10(max_m), 42).astype(int))
    taus = []
    adevs = []
    for m in m_vals:
        if m < 1 or 2 * m >= N:
            continue
        diff = theta[2 * m:] - 2.0 * theta[m:-m] + theta[:-2 * m]
        tau = m * tau0
        avar = np.mean(diff ** 2) / (2.0 * tau * tau)
        taus.append(tau)
        adevs.append(math.sqrt(max(avar, 1e-18)))
    return np.asarray(taus), np.asarray(adevs)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def make_figure(showcase: dict, adev_data: dict, metrics_summary: dict, out_path: Path):
    plt.style.use("default")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    for ax in axes.flat:
        ax.set_facecolor("#FAF9F6")
        ax.grid(True, color="#E8E5DD", alpha=0.9, linewidth=0.75)
        ax.tick_params(colors="#364152")
        ax.xaxis.label.set_color("#161B22")
        ax.yaxis.label.set_color("#161B22")
        for sp in ax.spines.values():
            sp.set_color("#C9C4B8")

    t_min = np.arange(SEQ_LEN) * DT / 60.0
    T = showcase["T"]
    b_true = showcase["bias_det"]
    b_poly = showcase["bias_poly"]
    b_tcn = showcase["bias_tcn"]

    # Panel 1: Thermal Cycle Time Series
    ax = axes[0, 0]
    ax2 = ax.twinx()
    l1 = ax.plot(t_min, b_true, color="#161B22", lw=2.2, label="True Thermal+Turn-On Bias")
    l2 = ax.plot(t_min, b_poly, color="#B45309", lw=1.7, ls="--", label="3rd-Order Poly Fit")
    l3 = ax.plot(t_min, b_tcn, color="#1E4D8C", lw=2.1, label="Causal Dilated TCN")
    l4 = ax2.plot(t_min, T, color="#C84B28", lw=1.4, alpha=0.75, ls=":", label="Die Temperature (°C)")
    ax.set_title("Held-Out Thermal Cycle: Bias Tracking & Turn-On Drift", fontsize=11.3, fontweight="bold", color="#161B22")
    ax.set_xlabel("Elapsed Time (minutes)")
    ax.set_ylabel("Gyro Bias (°/hr)")
    ax2.set_ylabel("Temperature (°C)", color="#C84B28")
    ax2.tick_params(colors="#C84B28")
    ax2.grid(False)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.1, loc="lower left", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 2: Thermal Hysteresis Loop (Bias vs Temperature)
    ax = axes[0, 1]
    # Skip first 90s turn-on soak to show the pure heating/cooling hysteresis loop cleanly
    s0 = int(90 * FS)
    ax.plot(T[s0:], b_true[s0:], color="#C84B28", lw=2.0, alpha=0.9, label="Raw Bias Hysteresis Loop")
    ax.plot(T[s0:], (b_true - b_poly)[s0:], color="#B45309", lw=1.7, ls="--", label="3rd-Order Poly Residual (Open Loop!)")
    ax.plot(T[s0:], (b_true - b_tcn)[s0:], color="#1E4D8C", lw=2.1, label="Causal TCN Residual (Loop Collapsed)")
    ax.axhline(0.0, color="#5C6778", lw=0.9, ls=":")
    ax.set_title("Thermal Hysteresis Loop Closure (Heating vs. Cooling)", fontsize=11.3, fontweight="bold", color="#161B22")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Bias / Residual Error (°/hr)")
    ax.legend(fontsize=8.3, loc="upper left", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 3: Overlapping Allan Deviation (Log-Log)
    ax = axes[1, 0]
    ax.grid(True, which="both", color="#E8E5DD", alpha=0.9, linewidth=0.75)
    taus = adev_data["taus"]
    ax.loglog(taus, adev_data["raw"], color="#C84B28", lw=2.1, ls=":", label=f"Raw Uncompensated (BI={metrics_summary['raw']['adev_bi_dph']:.1f} °/hr)")
    ax.loglog(taus, adev_data["poly3"], color="#B45309", lw=2.2, ls="--", label=f"3rd-Order Poly (BI={metrics_summary['poly3']['adev_bi_dph']:.1f} °/hr)")
    ax.loglog(taus, adev_data["tcn"], color="#1E4D8C", lw=2.5, label=f"Causal Dilated TCN (BI={metrics_summary['tcn']['adev_bi_dph']:.2f} °/hr)")
    ax.loglog(taus, adev_data["noise_floor"], color="#157F5B", lw=1.6, ls="-.", alpha=0.9, label=f"ARW+RRW Floor (BI={metrics_summary['noise_floor']['adev_bi_dph']:.2f} °/hr)")
    ax.set_title("IEEE Overlapping Allan Deviation (Mean of Held-Out Cycles)", fontsize=11.3, fontweight="bold", color="#161B22")
    ax.set_xlabel("Averaging Time τ (s)")
    ax.set_ylabel("Allan Deviation σ(τ) (°/hr)")
    ax.legend(fontsize=8.2, loc="upper left", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 4: Summary Metrics Comparison (Log-scale Bar Chart)
    ax = axes[1, 1]
    cats = ["Bias Det\nRMS (°/hr)", "Total Rate\nRMS (°/hr)", "ADEV Bias\nInstability (°/hr)", "Peak 99th-Pct\nError (°/hr)"]
    keys = ["det_rms_dph", "total_rms_dph", "adev_bi_dph", "p99_err_dph"]
    v_raw = [metrics_summary["raw"][k] for k in keys]
    v_poly = [metrics_summary["poly3"][k] for k in keys]
    v_tcn = [metrics_summary["tcn"][k] for k in keys]

    x_pos = np.arange(len(cats))
    w = 0.25
    b1 = ax.bar(x_pos - w, v_raw, w, color="#C84B28", label="Raw Uncompensated")
    b2 = ax.bar(x_pos, v_poly, w, color="#C48A14", label="3rd-Order Poly")
    b3 = ax.bar(x_pos + w, v_tcn, w, color="#1E4D8C", label="Causal Dilated TCN")
    ax.set_yscale("log")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.12, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, color="#161B22", fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, fontsize=8.8, color="#161B22")
    ax.set_ylabel("Error (°/hr, Log Scale) — Lower is Better")
    ax.set_ylim(0.5, max(v_raw) * 2.5)
    ax.set_title("Held-Out Thermal Cycle Compensation Benchmark", fontsize=11.3, fontweight="bold", color="#161B22")
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    fig.suptitle(
        "Lab 03 — Strictly Causal Dilated TCN MEMS Gyro Thermal-Hysteresis & Turn-On Compensator",
        fontsize=14, fontweight="bold", color="#161B22", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Training & Evaluation
# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU is required for this benchmark."
    torch.cuda.reset_peak_memory_stats(device)

    print(f"[Lab 03] Device: {torch.cuda.get_device_name(0)}")
    print("[Lab 03] Simulating MEMS/DRG thermal-hysteresis cycles (train=160, val=24, test=32)...")
    rng_tr = np.random.default_rng(1001)
    rng_va = np.random.default_rng(2002)
    rng_te = np.random.default_rng(3003)

    BIAS_SCALE = 100.0  # normalize deg/hr target

    def build_split(n_runs: int, rng: np.random.Generator, mix_dynamic: bool = False):
        X_list, Y_list, runs = [], [], []
        for i in range(n_runs):
            dyn = mix_dynamic and (i % 2 == 1)
            run = simulate_gyro_run(rng, SEQ_LEN, dynamic=dyn)
            X_list.append(extract_causal_features(run["T"], run["omega_meas"]))
            Y_list.append((run["bias_det"] / BIAS_SCALE)[None, :])
            runs.append(run)
        return np.stack(X_list, axis=0), np.stack(Y_list, axis=0), runs

    X_train, Y_train, train_runs = build_split(160, rng_tr, mix_dynamic=True)
    X_val, Y_val, _ = build_split(24, rng_va, mix_dynamic=False)
    X_test, Y_test, test_runs = build_split(32, rng_te, mix_dynamic=False)

    # Dedicated showcase cycle with crisp double-branch hysteresis loop
    showcase_run = simulate_gyro_run(np.random.default_rng(4004), SEQ_LEN, dynamic=False, profile_type="showcase_loop")
    X_show = extract_causal_features(showcase_run["T"], showcase_run["omega_meas"])[None, :, :]

    # Fit classical 3rd-order polynomial temperature compensation on training set
    T_tr_all = np.stack([r["T"] for r in train_runs], axis=0)
    B_tr_all = np.stack([r["bias_total"] for r in train_runs], axis=0)
    poly_coeffs = fit_poly3_temp_comp(T_tr_all, B_tr_all)

    X_train_t = torch.from_numpy(X_train).to(device)
    Y_train_t = torch.from_numpy(Y_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    Y_val_t = torch.from_numpy(Y_val).to(device)

    model = CausalGyroTCN(in_channels=10, hidden_channels=48).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Lab 03] CausalGyroTCN parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 90
    batch_size = 16
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    t0 = time.perf_counter()
    best_val_rms = float("inf")
    best_state = None
    total_seqs = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(X_train_t.shape[0], device=device)
        ep_loss = 0.0
        nb = 0
        for s in range(0, X_train_t.shape[0], batch_size):
            idx = perm[s:s + batch_size]
            xb, yb = X_train_t[idx], Y_train_t[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(xb)
                loss = F.mse_loss(pred.float(), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            nb += 1
            total_seqs += xb.shape[0]
        scheduler.step()

        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vp = model(X_val_t).float()
            val_rms = float(torch.sqrt(F.mse_loss(vp * BIAS_SCALE, Y_val_t * BIAS_SCALE)).item())
            if val_rms < best_val_rms:
                best_val_rms = val_rms
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 15 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | train_mse={ep_loss/nb:.5f} | val_rms={val_rms:.2f} deg/hr | best={best_val_rms:.2f} deg/hr")

    torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    model.load_state_dict(best_state)
    model.eval()

    # Verify strict causality before saving!
    with torch.no_grad():
        x_chk = torch.from_numpy(X_test[:2]).to(device)
        x_chk_pert = x_chk.clone()
        t_cut = 1500
        x_chk_pert[:, :, t_cut:] += 5.0
        y_a = model(x_chk)
        y_b = model(x_chk_pert)
        causality_max_diff = float((y_a[:, :, :t_cut] - y_b[:, :, :t_cut]).abs().max().item())
        assert causality_max_diff == 0.0, f"Causality violation! diff={causality_max_diff}"
    print(f"[Lab 03] Strict causality verified: max_abs_diff(t < {t_cut}) = {causality_max_diff:.1e}")

    # Inference throughput on held-out test set
    X_test_t = torch.from_numpy(X_test).to(device)
    with torch.no_grad():
        _ = model(X_test_t)
        torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        pred_test = (model(X_test_t)[:, 0, :] * BIAS_SCALE).cpu().numpy()
        torch.cuda.synchronize()
        inf_time_s = time.perf_counter() - t_inf0

        pred_show = (model(torch.from_numpy(X_show).to(device))[0, 0, :] * BIAS_SCALE).cpu().numpy()

    # Evaluate on 32 held-out static thermal cycles (RMS + IEEE Overlapping ADEV)
    raw_det_errs, poly_det_errs, tcn_det_errs = [], [], []
    raw_tot_errs, poly_tot_errs, tcn_tot_errs = [], [], []
    adev_raw_list, adev_poly_list, adev_tcn_list, adev_floor_list = [], [], [], []

    taus = None
    for i, run in enumerate(test_runs):
        b_det = run["bias_det"]
        b_tot = run["bias_total"]  # = omega_meas since omega_true == 0 on static test cycles
        b_poly = apply_poly3(run["T"], poly_coeffs)
        b_tcn = pred_test[i]

        raw_det_errs.append(b_det)
        poly_det_errs.append(b_det - b_poly)
        tcn_det_errs.append(b_det - b_tcn)

        res_raw = b_tot
        res_poly = b_tot - b_poly
        res_tcn = b_tot - b_tcn
        res_floor = run["noise_only"]

        raw_tot_errs.append(res_raw)
        poly_tot_errs.append(res_poly)
        tcn_tot_errs.append(res_tcn)

        taus, a_raw = overlapping_allan_deviation(res_raw, FS)
        _, a_poly = overlapping_allan_deviation(res_poly, FS)
        _, a_tcn = overlapping_allan_deviation(res_tcn, FS)
        _, a_flr = overlapping_allan_deviation(res_floor, FS)
        adev_raw_list.append(a_raw)
        adev_poly_list.append(a_poly)
        adev_tcn_list.append(a_tcn)
        adev_floor_list.append(a_flr)

    mean_adev_raw = np.mean(adev_raw_list, axis=0)
    mean_adev_poly = np.mean(adev_poly_list, axis=0)
    mean_adev_tcn = np.mean(adev_tcn_list, axis=0)
    mean_adev_floor = np.mean(adev_floor_list, axis=0)

    def summarize(det_list, tot_list, adev_curve):
        det_all = np.concatenate(det_list)
        tot_all = np.concatenate(tot_list)
        det_rms = float(np.sqrt(np.mean(det_all ** 2)))
        tot_rms = float(np.sqrt(np.mean(tot_all ** 2)))
        p99 = float(np.percentile(np.abs(det_all), 99))
        bi = float(np.min(adev_curve))
        return {
            "det_rms_dph": round(det_rms, 3),
            "det_rms_dps": round(det_rms / 3600.0, 6),
            "total_rms_dph": round(tot_rms, 3),
            "p99_err_dph": round(p99, 3),
            "adev_bi_dph": round(bi, 3),
            "adev_bi_dps": round(bi / 3600.0, 6),
        }

    metrics_summary = {
        "raw": summarize(raw_det_errs, raw_tot_errs, mean_adev_raw),
        "poly3": summarize(poly_det_errs, poly_tot_errs, mean_adev_poly),
        "tcn": summarize(tcn_det_errs, tcn_tot_errs, mean_adev_tcn),
        "noise_floor": {
            "adev_bi_dph": round(float(np.min(mean_adev_floor)), 3),
            "adev_bi_dps": round(float(np.min(mean_adev_floor)) / 3600.0, 6),
        },
    }

    print(f"  Raw Uncompensated : Bias RMS={metrics_summary['raw']['det_rms_dph']:.2f} deg/hr | ADEV BI={metrics_summary['raw']['adev_bi_dph']:.2f} deg/hr")
    print(f"  3rd-Order Poly    : Bias RMS={metrics_summary['poly3']['det_rms_dph']:.2f} deg/hr | ADEV BI={metrics_summary['poly3']['adev_bi_dph']:.2f} deg/hr")
    print(f"  Causal Dilated TCN: Bias RMS={metrics_summary['tcn']['det_rms_dph']:.2f} deg/hr | ADEV BI={metrics_summary['tcn']['adev_bi_dph']:.2f} deg/hr (floor {metrics_summary['noise_floor']['adev_bi_dph']:.2f})")

    # Save checkpoint
    ckpt_path = OUT_DIR / "03_gyro_tcn.pt"
    torch.save({
        "model_state_dict": best_state,
        "model_kwargs": {"in_channels": 10, "hidden_channels": 48},
        "bias_scale_dph": BIAS_SCALE,
        "poly3_coeffs": poly_coeffs.tolist(),
        "n_params": n_params,
        "causality_max_diff": causality_max_diff,
    }, ckpt_path)

    # Save figure
    showcase_plot = {
        "T": showcase_run["T"],
        "bias_det": showcase_run["bias_det"],
        "bias_poly": apply_poly3(showcase_run["T"], poly_coeffs),
        "bias_tcn": pred_show,
    }
    adev_plot = {
        "taus": taus,
        "raw": mean_adev_raw,
        "poly3": mean_adev_poly,
        "tcn": mean_adev_tcn,
        "noise_floor": mean_adev_floor,
    }
    fig_path = OUT_DIR / "03_gyro_tcn.png"
    make_figure(showcase_plot, adev_plot, metrics_summary, fig_path)

    # Save JSON
    results = {
        "project": "03_gyro_thermal_hysteresis_tcn",
        "title": "Strictly Causal Dilated TCN MEMS Gyro Thermal-Hysteresis & Turn-On Compensator",
        "device": torch.cuda.get_device_name(0),
        "n_params": n_params,
        "fs_hz": FS,
        "seq_len": SEQ_LEN,
        "receptive_field_samples": 1021,
        "causality_max_diff": causality_max_diff,
        "epochs": epochs,
        "train_time_s": round(train_time_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "train_throughput_samples_per_s": round((total_seqs * SEQ_LEN) / train_time_s, 1),
        "inference_throughput_samples_per_s": round((32 * SEQ_LEN) / inf_time_s, 1),
        "metrics": metrics_summary,
        "improvements": {
            "det_rms_reduction_vs_poly3_pct": round(100.0 * (1.0 - metrics_summary["tcn"]["det_rms_dph"] / metrics_summary["poly3"]["det_rms_dph"]), 2),
            "adev_bi_reduction_vs_poly3_pct": round(100.0 * (1.0 - metrics_summary["tcn"]["adev_bi_dph"] / metrics_summary["poly3"]["adev_bi_dph"]), 2),
            "adev_bi_reduction_vs_raw_pct": round(100.0 * (1.0 - metrics_summary["tcn"]["adev_bi_dph"] / metrics_summary["raw"]["adev_bi_dph"]), 2),
        },
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "figure": str(fig_path),
        },
    }
    json_path = OUT_DIR / "03_gyro_tcn.json"
    json_path.write_text(json.dumps(results, indent=2))
    print(f"[Lab 03] Done in {train_time_s:.1f}s (peak VRAM {peak_vram_mb:.1f} MB). Saved {ckpt_path}, {json_path}, {fig_path}")


if __name__ == "__main__":
    main()
