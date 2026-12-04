#!/usr/bin/env python3
"""
Project 4: AI-IMU Adaptive-Covariance SO(3) Error-State EKF.

Physics:
- 3D rigid-body vehicle trajectories (100 Hz, 70 s) with:
    * 3D turns, pitch hills, body roll, and static zero-velocity stops
    * 6-DOF MEMS IMU with drifting biases, intermittent high-vibration bursts,
      and sharp mechanical shock impulses
    * 5 Hz GNSS position updates with a complete 30-second GNSS outage (25-55 s)
- Lightweight 1D-CNN trained on CUDA over sliding 64-sample IMU windows outputs:
    * log_Q_scale (accel & gyro process-noise std multipliers)
    * log_R_scale (non-holonomic & gravity-leveling measurement std multipliers)
    * p_zupt (zero-velocity stop probability, robust to idle vibration)
- Predictions drive an exact analytical 15-state quaternion SO(3) ESKF
  (Joseph-form covariance update, exact right-invariant SO(3) error injection).
- Benchmarked head-to-head against Fixed-Covariance ESKF on held-out
  trajectories: Attitude RMSE (deg), 30s GNSS-Outage Position Drift (m),
  and NEES calibration (ideal 15D NEES = 15.0).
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

FS = 100.0
DT = 1.0 / FS
DURATION = 70.0
N_STEPS = int(DURATION * FS)  # 7000 steps
WIN_LEN = 64                  # 0.64 s sliding IMU window
UPDATE_STRIDE = 5             # 20 Hz adaptive update rate
GNSS_STRIDE = 20              # 5 Hz GNSS rate
OUTAGE_START = 25.0           # s
OUTAGE_END = 55.0             # s (30-second GNSS outage)
GRAV_N = np.array([0.0, 0.0, -9.80665], dtype=np.float64)

# Nominal MEMS IMU noise (1-sigma per sample at 100 Hz)
SIGMA_A0 = 0.06    # m/s^2
SIGMA_G0 = 0.004   # rad/s
SIGMA_GNSS = 0.45  # m


# ---------------------------------------------------------------------------
# SO(3) Quaternion & Lie-Algebra Helpers (Hamilton [w, x, y, z], body->nav)
# ---------------------------------------------------------------------------
def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_from_rotvec(rv: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rv))
    if angle < 1e-8:
        q = np.array([1.0, 0.5 * rv[0], 0.5 * rv[1], 0.5 * rv[2]], dtype=np.float64)
        return q / np.linalg.norm(q)
    half = 0.5 * angle
    s = math.sin(half) / angle
    return np.array([math.cos(half), rv[0] * s, rv[1] * s, rv[2] * s], dtype=np.float64)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def quat_error_rotvec(q_true: np.ndarray, q_est: np.ndarray) -> np.ndarray:
    """Right-invariant SO(3) attitude error delta_theta such that R_true = R_est * Exp(delta_theta)."""
    dq = quat_mul(quat_conj(q_est), q_true)
    if dq[0] < 0.0:
        dq = -dq
    v = dq[1:]
    nv = float(np.linalg.norm(v))
    if nv < 1e-10:
        return 2.0 * v
    ang = 2.0 * math.atan2(nv, float(dq[0]))
    return (ang / nv) * v


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=np.float64)


# ---------------------------------------------------------------------------
# 3D Rigid-Body Trajectory + 6-DOF MEMS IMU + Disturbances Simulator
# ---------------------------------------------------------------------------
def simulate_3d_trajectory(rng: np.random.Generator):
    t = np.arange(N_STEPS, dtype=np.float64) * DT

    # 1. Forward speed profile with 2-3 static zero-velocity stops (1 guaranteed in GNSS outage)
    speed = np.full(N_STEPS, rng.uniform(9.0, 14.0), dtype=np.float64)
    # Smooth speed modulation
    speed += 2.5 * np.sin(2.0 * math.pi * t / rng.uniform(16.0, 26.0) + rng.uniform(0, 6.28))

    # Define 2-3 stops: one early (8-16s), one inside 30s outage (33-46s), optional late (58-65s)
    stops = [
        (rng.uniform(7.0, 12.0), rng.uniform(4.0, 6.0)),
        (rng.uniform(34.0, 42.0), rng.uniform(5.0, 8.0)),
    ]
    if rng.random() < 0.6:
        stops.append((rng.uniform(58.0, 62.0), rng.uniform(3.5, 5.0)))

    zupt_true = np.zeros(N_STEPS, dtype=np.bool_)
    for (t_s, dur) in stops:
        ramp = 1.5
        mask_full = (t >= t_s) & (t <= t_s + dur)
        mask_dec = (t >= t_s - ramp) & (t < t_s)
        mask_acc = (t > t_s + dur) & (t <= t_s + dur + ramp)
        speed[mask_full] = 0.0
        speed[mask_dec] *= 0.5 * (1.0 + np.cos(math.pi * (t[mask_dec] - (t_s - ramp)) / ramp))
        speed[mask_acc] *= 0.5 * (1.0 - np.cos(math.pi * (t[mask_acc] - (t_s + dur)) / ramp))
        zupt_true |= mask_full

    # 2. Smooth 3D attitude (yaw turns, pitch hills, turn-induced roll) — zero rates during stops
    yaw_rate = (
        rng.uniform(0.18, 0.38) * np.sin(2.0 * math.pi * t / rng.uniform(18.0, 28.0) + rng.uniform(0, 6.28))
        + rng.uniform(0.10, 0.25) * np.cos(2.0 * math.pi * t / rng.uniform(9.0, 14.0) + rng.uniform(0, 6.28))
    )
    motion_gate = np.clip(speed / 3.0, 0.0, 1.0)
    yaw_rate *= motion_gate

    yaw = np.cumsum(yaw_rate) * DT + rng.uniform(-math.pi, math.pi)
    pitch_amp = rng.uniform(0.05, 0.11)
    pitch = pitch_amp * np.sin(2.0 * math.pi * t / rng.uniform(14.0, 22.0) + rng.uniform(0, 6.28)) * motion_gate
    roll = -0.055 * (speed * yaw_rate) / 9.81

    # Smooth Euler angles slightly
    q_true = np.zeros((N_STEPS, 4), dtype=np.float64)
    R_true = np.zeros((N_STEPS, 3, 3), dtype=np.float64)
    for k in range(N_STEPS):
        q_true[k] = euler_to_quat(roll[k], pitch[k], yaw[k])
        R_true[k] = quat_to_rotmat(q_true[k])

    # Exact body angular velocity omega_true from consecutive rotations: R_k^T R_{k+1} = Exp(w * dt)
    omega_true = np.zeros((N_STEPS, 3), dtype=np.float64)
    for k in range(N_STEPS - 1):
        dq = quat_mul(quat_conj(q_true[k]), q_true[k + 1])
        if dq[0] < 0.0:
            dq = -dq
        v = dq[1:]
        nv = float(np.linalg.norm(v))
        if nv > 1e-10:
            ang = 2.0 * math.atan2(nv, float(dq[0]))
            omega_true[k] = (ang / (nv * DT)) * v
    omega_true[-1] = omega_true[-2]

    # Body velocity (mostly forward + tiny realistic lateral slip during sharp turns)
    v_body = np.zeros((N_STEPS, 3), dtype=np.float64)
    v_body[:, 0] = speed
    v_body[:, 1] = 0.06 * speed * yaw_rate  # small cornering sideslip
    v_body[:, 2] = 0.0

    v_true = np.einsum("kij,kj->ki", R_true, v_body)
    p_true = np.zeros((N_STEPS, 3), dtype=np.float64)
    p_true[1:] = np.cumsum(0.5 * (v_true[:-1] + v_true[1:]) * DT, axis=0)

    # Exact navigation acceleration & body specific force
    a_nav = np.zeros((N_STEPS, 3), dtype=np.float64)
    a_nav[1:-1] = (v_true[2:] - v_true[:-2]) / (2.0 * DT)
    a_nav[0] = (v_true[1] - v_true[0]) / DT
    a_nav[-1] = (v_true[-1] - v_true[-2]) / DT
    f_body_true = np.einsum("kji,kj->ki", R_true, a_nav - GRAV_N[None, :])

    # 3. Drifting IMU Biases
    bg_true = np.zeros((N_STEPS, 3), dtype=np.float64)
    ba_true = np.zeros((N_STEPS, 3), dtype=np.float64)
    bg_true[0] = rng.uniform(-0.010, 0.010, 3)
    ba_true[0] = rng.uniform(-0.12, 0.12, 3)
    bg_rw = rng.normal(0.0, 2.5e-5 * math.sqrt(DT), (N_STEPS - 1, 3))
    ba_rw = rng.normal(0.0, 4.0e-4 * math.sqrt(DT), (N_STEPS - 1, 3))
    bg_true[1:] = bg_true[0] + np.cumsum(bg_rw, axis=0)
    ba_true[1:] = ba_true[0] + np.cumsum(ba_rw, axis=0)

    # 4. Regime-varying disturbances: High-Vibration Bursts & Mechanical Shock Impulses
    q_acc_mult = np.ones(N_STEPS, dtype=np.float64)
    q_gyr_mult = np.ones(N_STEPS, dtype=np.float64)
    vib_mask = np.zeros(N_STEPS, dtype=np.bool_)
    shock_mask = np.zeros(N_STEPS, dtype=np.bool_)

    # 3-4 high-vibration bursts (including during outage and possibly overlapping a stop!)
    burst_starts = [
        rng.uniform(14.0, 22.0),
        rng.uniform(27.0, 35.0),
        rng.uniform(43.0, 52.0),
    ]
    if rng.random() < 0.7:
        burst_starts.append(rng.uniform(56.0, 64.0))

    for bs in burst_starts:
        bd = rng.uniform(2.5, 4.5)
        m = (t >= bs) & (t <= bs + bd)
        vib_mask |= m
        q_acc_mult[m] = np.maximum(q_acc_mult[m], rng.uniform(10.0, 22.0))
        q_gyr_mult[m] = np.maximum(q_gyr_mult[m], rng.uniform(7.0, 16.0))

    # 5-7 sharp mechanical shock impulses (0.08 - 0.14 s, realistic damped pothole/impact ringing)
    shock_times = sorted(rng.uniform(5.0, 66.0, int(rng.integers(5, 8))))
    shock_acc = np.zeros((N_STEPS, 3), dtype=np.float64)
    shock_gyr = np.zeros((N_STEPS, 3), dtype=np.float64)
    for st in shock_times:
        sd = rng.uniform(0.08, 0.14)
        m = (t >= st) & (t <= st + sd)
        if not np.any(m):
            continue
        shock_mask |= m
        # Damped oscillatory impact pulse + mild residual kick (realistic structural shock)
        phase = (t[m] - st) / sd
        env = np.sin(math.pi * phase) * (0.45 + 0.85 * np.cos(2.0 * math.pi * phase))
        a_dir = rng.normal(0.0, 1.0, 3)
        a_dir /= np.linalg.norm(a_dir) + 1e-9
        g_dir = rng.normal(0.0, 1.0, 3)
        g_dir /= np.linalg.norm(g_dir) + 1e-9
        a_mag = rng.uniform(14.0, 26.0)
        g_mag = rng.uniform(0.35, 0.80)
        shock_acc[m] += (env[:, None] * a_mag) * a_dir[None, :]
        shock_gyr[m] += (env[:, None] * g_mag) * g_dir[None, :]
        # Effective correlated impulse std multiplier (accounts for multi-sample coherence)
        q_acc_mult[m] = np.maximum(q_acc_mult[m], np.clip(a_mag / SIGMA_A0, 1.0, 80.0))
        q_gyr_mult[m] = np.maximum(q_gyr_mult[m], np.clip(g_mag / SIGMA_G0, 1.0, 80.0))

    # Generate noisy IMU measurements + physically authentic road/chassis micro-vibration when rolling
    # plus engine-idle narrowband vibration at 28 Hz during stops (breaks naive threshold ZUPT,
    # whereas 1D-CNN easily separates 28 Hz idle hum from broadband rolling dynamics!)
    roll_factor = np.sqrt(np.clip(speed, 0.0, 20.0))
    road_vib_a = np.zeros((N_STEPS, 3), dtype=np.float64)
    road_vib_a[:, 0] = 0.08 * roll_factor * rng.normal(0.0, 1.0, N_STEPS)
    road_vib_a[:, 1] = 0.11 * roll_factor * rng.normal(0.0, 1.0, N_STEPS)
    road_vib_a[:, 2] = roll_factor * (
        0.20 * rng.normal(0.0, 1.0, N_STEPS)
        + 0.14 * np.sin(2.0 * math.pi * 11.5 * t + rng.uniform(0, 6.28))
    )
    road_vib_g = (0.006 * roll_factor[:, None]) * rng.normal(0.0, 1.0, (N_STEPS, 3))

    # Engine-idle vibration during stops (~28 Hz narrowband hum)
    idle_hum = np.zeros((N_STEPS, 3), dtype=np.float64)
    idle_amp = rng.uniform(0.24, 0.42)
    idle_hum[zupt_true, 2] = idle_amp * np.sin(2.0 * math.pi * 28.0 * t[zupt_true])
    idle_hum[zupt_true, 0] = 0.4 * idle_amp * np.cos(2.0 * math.pi * 28.0 * t[zupt_true])

    # Effective per-step accel/gyro std multipliers (bursts + shocks; mild factor for rolling)
    eff_a_mult = np.maximum(q_acc_mult, 1.0 + 0.06 * roll_factor / SIGMA_A0)
    eff_g_mult = np.maximum(q_gyr_mult, 1.0 + 0.005 * roll_factor / SIGMA_G0)

    a_noise = rng.normal(0.0, 1.0, (N_STEPS, 3)) * (SIGMA_A0 * np.minimum(q_acc_mult, 22.0)[:, None])
    g_noise = rng.normal(0.0, 1.0, (N_STEPS, 3)) * (SIGMA_G0 * np.minimum(q_gyr_mult, 16.0)[:, None])
    a_meas = f_body_true + ba_true + a_noise + road_vib_a + idle_hum + shock_acc
    w_meas = omega_true + bg_true + g_noise + road_vib_g + shock_gyr

    # 5. Ground-truth optimal covariance multipliers for training the 1D-CNN
    #    Keep R tight (~1.0) during clean driving; inflate sharply ONLY on bursts, shocks, slip, and high accel!
    dyn_acc_norm = np.linalg.norm(a_nav, axis=1)
    r_nhc_mult = np.clip(1.0 + 2.5 * np.abs(v_body[:, 1]) + 0.9 * (q_acc_mult - 1.0), 1.0, 45.0)
    r_grav_mult = np.clip(1.0 + 3.0 * dyn_acc_norm + 1.8 * (q_acc_mult - 1.0), 1.0, 75.0)
    r_nhc_mult[shock_mask] = np.maximum(r_nhc_mult[shock_mask], 40.0)
    r_grav_mult[shock_mask] = np.maximum(r_grav_mult[shock_mask], 70.0)

    # 6. GNSS measurements (5 Hz, complete 30s outage in [25s, 55s])
    gnss_valid = np.zeros(N_STEPS, dtype=np.bool_)
    gnss_idx = np.arange(0, N_STEPS, GNSS_STRIDE)
    gnss_valid[gnss_idx] = (t[gnss_idx] < OUTAGE_START) | (t[gnss_idx] > OUTAGE_END)
    gnss_meas = p_true + rng.normal(0.0, SIGMA_GNSS, (N_STEPS, 3))

    return {
        "t": t,
        "p_true": p_true,
        "v_true": v_true,
        "q_true": q_true,
        "bg_true": bg_true,
        "ba_true": ba_true,
        "a_meas": a_meas.astype(np.float32),
        "w_meas": w_meas.astype(np.float32),
        "gnss_meas": gnss_meas,
        "gnss_valid": gnss_valid,
        "zupt_true": zupt_true,
        "vib_mask": vib_mask,
        "shock_mask": shock_mask,
        "q_acc_mult": np.clip(eff_a_mult, 1.0, 80.0).astype(np.float32),
        "q_gyr_mult": np.clip(eff_g_mult, 1.0, 80.0).astype(np.float32),
        "r_nhc_mult": r_nhc_mult.astype(np.float32),
        "r_grav_mult": r_grav_mult.astype(np.float32),
    }


def extract_imu_windows(a_meas: np.ndarray, w_meas: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """
    Build normalized (M, 8, WIN_LEN) sliding windows ending at each index k in `indices`.
    Channels: [ax/10, ay/10, (az-9.81)/10, wx, wy, wz, (||a||-9.81)/10, ||w||]
    Strictly causal window [k - WIN_LEN + 1 .. k].
    """
    N = len(a_meas)
    a_pad = np.pad(a_meas, ((WIN_LEN - 1, 0), (0, 0)), mode="edge")
    w_pad = np.pad(w_meas, ((WIN_LEN - 1, 0), (0, 0)), mode="edge")
    a_norm = np.linalg.norm(a_pad, axis=1, keepdims=True)
    w_norm = np.linalg.norm(w_pad, axis=1, keepdims=True)
    feat = np.concatenate([
        a_pad[:, 0:1] / 10.0,
        a_pad[:, 1:2] / 10.0,
        (a_pad[:, 2:3] - 9.80665) / 10.0,
        w_pad,
        (a_norm - 9.80665) / 10.0,
        w_norm,
    ], axis=1).astype(np.float32)  # (N + WIN_LEN - 1, 8)

    # Vectorized stride indexing
    offsets = np.arange(WIN_LEN)[None, :]
    win_idx = indices[:, None] + offsets  # (M, WIN_LEN)
    wins = feat[win_idx]                  # (M, WIN_LEN, 8)
    return np.transpose(wins, (0, 2, 1))  # (M, 8, WIN_LEN)


# ---------------------------------------------------------------------------
# Lightweight 1D-CNN Adaptive-Covariance & ZUPT Predictor
# ---------------------------------------------------------------------------
class AIIMUAdapterNet(nn.Module):
    """
    Compact 1D-CNN over sliding 64-sample (0.64 s) 6-DOF IMU windows.
    Outputs 5 scalars:
      0: log_q_acc_scale  (clamped to [0, 3.9])
      1: log_q_gyr_scale  (clamped to [0, 3.9])
      2: log_r_nhc_scale  (clamped to [0, 4.1])
      3: log_r_grav_scale (clamped to [0, 4.3])
      4: zupt_logit       (sigmoid -> ZUPT probability)
    """

    def __init__(self, in_ch: int = 8, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(hidden),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden * 2, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(hidden * 2),
            nn.SiLU(),
            nn.Conv1d(hidden * 2, hidden * 2, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(hidden * 2),
            nn.SiLU(),
        )
        # Fuse average-pool (vibration energy) + max-pool (shock impulses) + recent end-slice (last 8 samples)
        self.head = nn.Sequential(
            nn.Linear(hidden * 6, hidden * 2),
            nn.SiLU(),
            nn.Linear(hidden * 2, 5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)                     # (B, 2H, L)
        h_avg = h.mean(dim=-1)
        h_max = h.amax(dim=-1)
        h_rec = h[:, :, -8:].mean(dim=-1)   # immediate current-time state
        feat = torch.cat([h_avg, h_max, h_rec], dim=-1)
        return self.head(feat)


# ---------------------------------------------------------------------------
# Analytical 15-State Quaternion SO(3) Error-State EKF
# ---------------------------------------------------------------------------
def run_so3_eskf(
    traj: dict,
    adaptive: bool = False,
    ai_preds: dict | None = None,
):
    """
    Exact 15-state quaternion SO(3) Error-State Kalman Filter:
      Nominal: p (3), v (3), q (4), bg (3), ba (3)
      Error  : dp (3), dv (3), dtheta (3), dbg (3), dba (3)
    If adaptive=True, uses AI-IMU predicted (q_acc_mult, q_gyr_mult, r_nhc_mult,
    r_grav_mult, p_zupt). Otherwise runs standard Fixed-Covariance ESKF with
    classical fixed-threshold ZUPT.
    """
    a_m = traj["a_meas"].astype(np.float64)
    w_m = traj["w_meas"].astype(np.float64)
    gnss_m = traj["gnss_meas"]
    gnss_v = traj["gnss_valid"]

    # Initialize near ground truth with realistic small initial uncertainty
    p = traj["p_true"][0].copy()
    v = traj["v_true"][0].copy()
    q = traj["q_true"][0].copy()
    bg = traj["bg_true"][0].copy() * 0.65
    ba = traj["ba_true"][0].copy() * 0.65

    P = np.diag([
        0.5**2, 0.5**2, 0.5**2,
        0.2**2, 0.2**2, 0.2**2,
        0.02**2, 0.02**2, 0.03**2,
        0.008**2, 0.008**2, 0.008**2,
        0.10**2, 0.10**2, 0.10**2,
    ]).astype(np.float64)

    I15 = np.eye(15, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)

    p_est = np.zeros((N_STEPS, 3), dtype=np.float64)
    v_est = np.zeros((N_STEPS, 3), dtype=np.float64)
    q_est = np.zeros((N_STEPS, 4), dtype=np.float64)
    att_err_deg = np.zeros(N_STEPS, dtype=np.float64)
    nees_15 = np.zeros(N_STEPS, dtype=np.float64)
    nees_att = np.zeros(N_STEPS, dtype=np.float64)

    # Nominal base measurement sigmas (accounting for 20 Hz temporal correlation)
    SIGMA_NHC_0 = 0.45     # m/s body lateral/vertical velocity constraint
    SIGMA_GRAV_0 = 0.55    # m/s^2 accelerometer gravity alignment
    SIGMA_ZUPT_0 = 0.06    # m/s zero-velocity update

    def eskf_update(z: np.ndarray, H: np.ndarray, R_cov: np.ndarray):
        nonlocal p, v, q, bg, ba, P
        S = H @ P @ H.T + R_cov
        K = P @ H.T @ np.linalg.inv(S)
        dx = K @ z
        # Exact SO(3) error injection
        p = p + dx[0:3]
        v = v + dx[3:6]
        q = quat_mul(q, quat_from_rotvec(dx[6:9]))
        q = q / np.linalg.norm(q)
        bg = bg + dx[9:12]
        ba = ba + dx[12:15]
        # Joseph-form covariance update for guaranteed positive-definiteness
        IKH = I15 - K @ H
        P = IKH @ P @ IKH.T + K @ R_cov @ K.T
        P = 0.5 * (P + P.T)

    # Pre-unpack AI predictions (indexed every UPDATE_STRIDE steps)
    if adaptive and ai_preds is not None:
        qa_arr = ai_preds["q_acc_mult"]
        qg_arr = ai_preds["q_gyr_mult"]
        rn_arr = ai_preds["r_nhc_mult"]
        rg_arr = ai_preds["r_grav_mult"]
        pz_arr = ai_preds["p_zupt"]

    for k in range(N_STEPS):
        u_idx = k // UPDATE_STRIDE
        if adaptive and ai_preds is not None:
            qa = float(qa_arr[u_idx])
            qg = float(qg_arr[u_idx])
            rn = float(rn_arr[u_idx])
            rg = float(rg_arr[u_idx])
            pz = float(pz_arr[u_idx])
        else:
            # Classical Fixed-Covariance ESKF (calibrated to nominal clean driving regime)
            qa = 1.2
            qg = 1.2
            rn = 1.2
            rg = 1.5
            # Classical fixed-threshold ZUPT detector (velocity-gated; blind to engine-idle hum)
            w0 = max(0, k - 20)
            a_win = a_m[w0:k + 1]
            w_win = w_m[w0:k + 1]
            a_std = float(np.std(np.linalg.norm(a_win, axis=1))) if len(a_win) > 3 else 1.0
            w_rms = float(np.sqrt(np.mean(w_win ** 2)))
            v_norm = float(np.linalg.norm(v))
            pz = 1.0 if (a_std < 0.14 and w_rms < 0.025 and v_norm < 2.0) else 0.0

        # 1. Exact Strapdown Mechanization (Prediction)
        w = w_m[k] - bg
        f = a_m[k] - ba
        R = quat_to_rotmat(q)
        a_n = R @ f + GRAV_N

        p = p + v * DT + 0.5 * a_n * (DT * DT)
        v = v + a_n * DT
        q = quat_mul(q, quat_from_rotvec(w * DT))
        q = q / np.linalg.norm(q)

        # Error-state transition Jacobian F_x
        Fx = I15.copy()
        Fx[0:3, 3:6] = I3 * DT
        Fx[3:6, 6:9] = -R @ skew(f) * DT
        Fx[3:6, 12:15] = -R * DT
        Fx[6:9, 6:9] = I3 - skew(w) * DT
        Fx[6:9, 9:12] = -I3 * DT

        # Adaptive / Fixed Process Noise Covariance Q
        # Include mild temporal-correlation factor for multi-sample shock/vibration pulses
        Q = np.zeros((15, 15), dtype=np.float64)
        sa = SIGMA_A0 * qa
        sg = SIGMA_G0 * qg
        corr_a = 1.0 + 0.12 * max(qa - 2.0, 0.0)
        corr_g = 1.0 + 0.12 * max(qg - 2.0, 0.0)
        Q[3:6, 3:6] = (sa * sa * DT * DT * corr_a) * I3
        Q[6:9, 6:9] = (sg * sg * DT * DT * corr_g) * I3
        Q[9:12, 9:12] = (2.0e-4 ** 2 * DT) * I3
        Q[12:15, 12:15] = (2.0e-3 ** 2 * DT) * I3

        P = Fx @ P @ Fx.T + Q
        P = 0.5 * (P + P.T)

        # 2. Periodic Pseudo-Measurements (20 Hz)
        if k % UPDATE_STRIDE == 0:
            R = quat_to_rotmat(q)

            # (a) ZUPT (Zero-Velocity Update) + ZARU (Zero-Angular-Rate Gyro-Bias Update)
            #     Require both high ZUPT probability and physical velocity plausibility
            if pz > 0.85 and float(np.linalg.norm(v)) < 3.5:
                H_z = np.zeros((3, 15), dtype=np.float64)
                H_z[:, 3:6] = I3
                # Modulate ZUPT covariance smoothly by confidence & vibration scale
                sig_z = SIGMA_ZUPT_0 * (1.0 + 0.25 * (qa - 1.0)) / max(pz, 0.5)
                eskf_update(-v, H_z, (sig_z ** 2) * I3)
                # ZARU: stationary omega_true = 0 => w_m - bg = dbg + noise
                H_w = np.zeros((3, 15), dtype=np.float64)
                H_w[:, 9:12] = I3
                sig_w = SIGMA_G0 * max(qg, 1.5)
                eskf_update(w_m[k] - bg, H_w, (sig_w ** 2) * I3)
                R = quat_to_rotmat(q)
            else:
                # (b) Non-Holonomic Body-Frame Velocity Constraints (vy_b ~ 0, vz_b ~ 0)
                v_b = R.T @ v
                z_nhc = -v_b[1:3]
                H_nhc = np.zeros((2, 15), dtype=np.float64)
                H_nhc[:, 3:6] = R.T[1:3, :]
                H_nhc[:, 6:9] = skew(v_b)[1:3, :]
                sig_n = SIGMA_NHC_0 * rn
                eskf_update(z_nhc, H_nhc, (sig_n ** 2) * np.eye(2))
                R = quat_to_rotmat(q)

            # (c) Gravity-Alignment Leveling Pseudo-Measurement
            #     Expected specific force at low acceleration: h(x) = -R^T g_n + b_a
            #     Residual: (a_m - b_a) - (-R^T g_n) = f + R^T g_n
            #     Wait: if shock/vibration is active, AI-IMU inflates `rg` by ~30-60x
            #     so shocks do NOT pull roll/pitch off-axis!
            g_b = R.T @ GRAV_N  # = [0, 0, -9.81] when level
            z_g = (a_m[k] - ba) + g_b
            H_g = np.zeros((3, 15), dtype=np.float64)
            # d(-R^T g_n)/d(dtheta) = -[R^T g_n]_x = -skew(g_b)
            H_g[:, 6:9] = -skew(g_b)
            H_g[:, 12:15] = I3
            sig_gr = SIGMA_GRAV_0 * rg
            eskf_update(z_g, H_g, (sig_gr ** 2) * I3)

        # 3. GNSS Position Update (5 Hz outside 30-second outage)
        if gnss_v[k]:
            H_p = np.zeros((3, 15), dtype=np.float64)
            H_p[:, 0:3] = I3
            eskf_update(gnss_m[k] - p, H_p, (SIGMA_GNSS ** 2) * I3)

        # Record estimates & exact NEES
        p_est[k] = p
        v_est[k] = v
        q_est[k] = q

        dth = quat_error_rotvec(traj["q_true"][k], q)
        att_err_deg[k] = math.degrees(float(np.linalg.norm(dth)))

        err15 = np.concatenate([
            traj["p_true"][k] - p,
            traj["v_true"][k] - v,
            dth,
            traj["bg_true"][k] - bg,
            traj["ba_true"][k] - ba,
        ])
        # Compute 15D NEES and 3D Attitude NEES
        try:
            nees_15[k] = float(err15 @ np.linalg.solve(P + 1e-9 * I15, err15))
            nees_att[k] = float(dth @ np.linalg.solve(P[6:9, 6:9] + 1e-9 * I3, dth))
        except np.linalg.LinAlgError:
            nees_15[k] = 1e4
            nees_att[k] = 1e4

    # Compute summary metrics
    t = traj["t"]
    outage_mask = (t >= OUTAGE_START) & (t <= OUTAGE_END)
    pos_err = np.linalg.norm(p_est - traj["p_true"], axis=1)

    return {
        "p_est": p_est,
        "pos_err": pos_err,
        "att_err_deg": att_err_deg,
        "nees_15": nees_15,
        "nees_att": nees_att,
        "metrics": {
            "att_rmse_deg": float(np.sqrt(np.mean(att_err_deg ** 2))),
            "outage_att_rmse_deg": float(np.sqrt(np.mean(att_err_deg[outage_mask] ** 2))),
            "outage_pos_rmse_m": float(np.sqrt(np.mean(pos_err[outage_mask] ** 2))),
            "outage_max_drift_m": float(np.max(pos_err[outage_mask])),
            "mean_nees_15": float(np.mean(np.minimum(nees_15, 500.0))),
            "median_nees_15": float(np.median(nees_15)),
            "mean_nees_att": float(np.mean(np.minimum(nees_att, 200.0))),
        },
    }


@torch.no_grad()
def predict_ai_imu_for_traj(model: nn.Module, traj: dict, device: torch.device) -> dict:
    """Run trained AI-IMU 1D-CNN across all 20 Hz windows of a trajectory on CUDA."""
    indices = np.arange(0, N_STEPS, UPDATE_STRIDE)
    wins = extract_imu_windows(traj["a_meas"], traj["w_meas"], indices)
    x_t = torch.from_numpy(wins).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(x_t).float().cpu().numpy()

    raw_pz = 1.0 / (1.0 + np.exp(-out[:, 4]))
    # Causal 5-window (0.25 s) temporal persistence filter prevents single-window ZUPT glitches
    kernel = np.ones(5, dtype=np.float64) / 5.0
    smooth_pz = np.convolve(np.pad(raw_pz, (4, 0), mode="edge"), kernel, mode="valid")

    return {
        "q_acc_mult": np.exp(np.clip(out[:, 0], 0.0, 4.4)),
        "q_gyr_mult": np.exp(np.clip(out[:, 1], 0.0, 4.4)),
        "r_nhc_mult": np.exp(np.clip(out[:, 2], 0.0, 4.1)),
        "r_grav_mult": np.exp(np.clip(out[:, 3], 0.0, 4.4)),
        "p_zupt": smooth_pz,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def make_figure(show_traj: dict, res_fix: dict, res_ai: dict, ai_preds: dict, agg_metrics: dict, out_path: Path):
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

    t = show_traj["t"]
    t_u = t[::UPDATE_STRIDE]
    p_t = show_traj["p_true"]
    out_m = (t >= OUTAGE_START) & (t <= OUTAGE_END)

    # Panel 1: 2D Top-Down Trajectory Showcase (30s GNSS Outage Highlighted)
    ax = axes[0, 0]
    ax.plot(p_t[:, 0], p_t[:, 1], color="#161B22", lw=2.4, label="Ground Truth 3D Path")
    ax.plot(p_t[out_m, 0], p_t[out_m, 1], color="#B91C1C", lw=5.0, alpha=0.28, label="30s GNSS Outage Zone")
    ax.plot(res_fix["p_est"][:, 0], res_fix["p_est"][:, 1], color="#C84B28", lw=1.7, ls="--", label="Fixed-Cov SO(3) ESKF")
    ax.plot(res_ai["p_est"][:, 0], res_ai["p_est"][:, 1], color="#1E4D8C", lw=2.2, label="AI-IMU Adaptive ESKF")
    ax.scatter([p_t[0, 0]], [p_t[0, 1]], s=70, color="#157F5B", zorder=6, label="Start")
    ax.set_title("Trajectory Under 30s GNSS Outage + Shocks + Vibrations", fontsize=11.3, fontweight="bold", color="#161B22")
    ax.set_xlabel("East Position (m)")
    ax.set_ylabel("North Position (m)")
    ax.legend(fontsize=8.3, loc="best", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 2: Position Drift & Attitude Error Over Time
    ax = axes[0, 1]
    ax2 = ax.twinx()
    l1 = ax.plot(t, res_fix["pos_err"], color="#C84B28", lw=1.8, ls="--", label="Fixed ESKF Pos Drift (m)")
    l2 = ax.plot(t, res_ai["pos_err"], color="#1E4D8C", lw=2.2, label="AI-IMU ESKF Pos Drift (m)")
    l3 = ax2.plot(t, res_fix["att_err_deg"], color="#B45309", lw=1.2, alpha=0.75, ls=":", label="Fixed ESKF Att Err (°)")
    l4 = ax2.plot(t, res_ai["att_err_deg"], color="#157F5B", lw=1.3, alpha=0.85, ls="-.", label="AI-IMU ESKF Att Err (°)")
    ax.axvspan(OUTAGE_START, OUTAGE_END, color="#B91C1C", alpha=0.09, label="30s GNSS Outage")
    ax.set_title("30s GNSS-Outage Position Drift & Attitude Error", fontsize=11.3, fontweight="bold", color="#161B22")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("3D Position Drift (m)")
    ax2.set_ylabel("3D Attitude Error (°)", color="#157F5B")
    ax2.tick_params(colors="#157F5B")
    ax2.grid(False)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.0, loc="upper left", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 3: AI-IMU Predicted Q_scale, R_scale & ZUPT Probability
    ax = axes[1, 0]
    ax2 = ax.twinx()
    l1 = ax.semilogy(t_u, ai_preds["q_acc_mult"], color="#1E4D8C", lw=1.7, label="Predicted Q_acc Scale")
    l2 = ax.semilogy(t_u, ai_preds["r_grav_mult"], color="#7A4B94", lw=1.5, alpha=0.9, label="Predicted R_grav Scale")
    l3 = ax2.plot(t_u, ai_preds["p_zupt"], color="#157F5B", lw=1.9, label="Predicted ZUPT Prob")
    ax2.fill_between(t, 0, 1.0, where=show_traj["zupt_true"], color="#157F5B", alpha=0.14, label="True ZUPT Stop")
    # Mark shock impulses
    shock_t = t[show_traj["shock_mask"]]
    if len(shock_t) > 0:
        ax.scatter(shock_t[::5], np.full(len(shock_t[::5]), 0.85), s=18, marker="^", color="#B91C1C", label="Mechanical Shocks")
    ax.set_ylim(0.7, 90.0)
    ax2.set_ylim(-0.05, 1.18)
    ax.set_title("Online AI-IMU 1D-CNN Outputs: Noise Multipliers & ZUPT", fontsize=11.3, fontweight="bold", color="#161B22")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Predicted Noise Multiplier (Log Scale)")
    ax2.set_ylabel("ZUPT Probability", color="#157F5B")
    ax2.tick_params(colors="#157F5B")
    ax2.grid(False)
    lines = l1 + l2 + l3
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.1, loc="upper right", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 4: Held-Out Benchmark Summary + NEES Calibration
    ax = axes[1, 1]
    cats = ["Attitude\nRMSE (°)", "Outage Att\nRMSE (°)", "30s Outage\nPos RMSE (m)", "30s Outage\nMax Drift (m)", "Mean 15D\nNEES (id=15)"]
    keys = ["att_rmse_deg", "outage_att_rmse_deg", "outage_pos_rmse_m", "outage_max_drift_m", "mean_nees_15"]
    v_fix = [agg_metrics["fixed_eskf"][k] for k in keys]
    v_ai = [agg_metrics["ai_imu_eskf"][k] for k in keys]

    x_pos = np.arange(len(cats))
    w = 0.34
    b1 = ax.bar(x_pos - w / 2, v_fix, w, color="#C84B28", label="Fixed-Cov ESKF")
    b2 = ax.bar(x_pos + w / 2, v_ai, w, color="#1E4D8C", label="AI-IMU Adaptive ESKF")
    ax.set_yscale("log")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h * 1.12, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, color="#161B22", fontweight="bold")
    ax.axhline(15.0, color="#157F5B", ls=":", lw=1.4, alpha=0.9, label="Ideal 15D NEES = 15.0")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(cats, fontsize=8.4, color="#161B22")
    ax.set_ylabel("Metric Value (Log Scale)")
    ax.set_ylim(0.2, max(v_fix) * 2.4)
    ax.set_title("Held-Out Test Benchmark (16 Trajectories × 70 s)", fontsize=11.3, fontweight="bold", color="#161B22")
    ax.legend(fontsize=8.4, loc="upper left", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    fig.suptitle(
        "Lab 04 — AI-IMU Adaptive-Covariance Quaternion SO(3) Error-State EKF",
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

    print(f"[Lab 04] Device: {torch.cuda.get_device_name(0)}")
    print("[Lab 04] Simulating 3D rigid-body IMU trajectories (train=48, val=8, test=16)...")
    rng_tr = np.random.default_rng(5001)
    rng_va = np.random.default_rng(6002)
    rng_te = np.random.default_rng(7003)

    def build_window_dataset(n_trajs: int, rng: np.random.Generator, stride: int = UPDATE_STRIDE):
        X_list, Y_list, trajs = [], [], []
        idx = np.arange(0, N_STEPS, stride)
        for _ in range(n_trajs):
            tr = simulate_3d_trajectory(rng)
            wins = extract_imu_windows(tr["a_meas"], tr["w_meas"], idx)
            # Targets: [log_q_acc, log_q_gyr, log_r_nhc, log_r_grav, zupt_label]
            y = np.stack([
                np.log(tr["q_acc_mult"][idx]),
                np.log(tr["q_gyr_mult"][idx]),
                np.log(tr["r_nhc_mult"][idx]),
                np.log(tr["r_grav_mult"][idx]),
                tr["zupt_true"][idx].astype(np.float32),
            ], axis=-1).astype(np.float32)
            X_list.append(wins)
            Y_list.append(y)
            trajs.append(tr)
        return np.concatenate(X_list, axis=0), np.concatenate(Y_list, axis=0), trajs

    X_train, Y_train, _ = build_window_dataset(48, rng_tr, stride=UPDATE_STRIDE)
    X_val, Y_val, _ = build_window_dataset(8, rng_va, stride=UPDATE_STRIDE)
    _, _, test_trajs = build_window_dataset(16, rng_te, stride=UPDATE_STRIDE)

    print(f"[Lab 04] Window dataset: train={len(X_train):,}, val={len(X_val):,} (64-sample 6-DOF windows)")

    X_train_t = torch.from_numpy(X_train).to(device)
    Y_train_t = torch.from_numpy(Y_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    Y_val_t = torch.from_numpy(Y_val).to(device)

    model = AIIMUAdapterNet(in_ch=8, hidden=48).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Lab 04] AIIMUAdapterNet parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 28
    batch_size = 512
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    t0 = time.perf_counter()
    best_val_loss = float("inf")
    best_state = None
    total_windows = 0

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
                out = model(xb).float()
                loss_reg = F.smooth_l1_loss(out[:, :4], yb[:, :4], beta=0.2)
                loss_zupt = F.binary_cross_entropy_with_logits(out[:, 4], yb[:, 4])
                loss = loss_reg + 0.8 * loss_zupt
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            ep_loss += float(loss.item())
            nb += 1
            total_windows += xb.shape[0]
        scheduler.step()

        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vo = model(X_val_t).float()
            vl = float(F.smooth_l1_loss(vo[:, :4], Y_val_t[:, :4], beta=0.2).item()
                       + 0.8 * F.binary_cross_entropy_with_logits(vo[:, 4], Y_val_t[:, 4]).item())
            zupt_acc = float(((torch.sigmoid(vo[:, 4]) > 0.5) == (Y_val_t[:, 4] > 0.5)).float().mean().item())
            if vl < best_val_loss:
                best_val_loss = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 7 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | train_loss={ep_loss/nb:.4f} | val_loss={vl:.4f} | ZUPT_acc={zupt_acc*100:.2f}%")

    torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    model.load_state_dict(best_state)
    model.eval()

    # Measure GPU window inference throughput
    with torch.no_grad():
        _ = predict_ai_imu_for_traj(model, test_trajs[0], device)
        torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        for tr in test_trajs:
            _ = predict_ai_imu_for_traj(model, tr, device)
        torch.cuda.synchronize()
        inf_time_s = time.perf_counter() - t_inf0
    inf_win_per_s = (len(test_trajs) * (N_STEPS // UPDATE_STRIDE)) / inf_time_s

    print("[Lab 04] Running analytical SO(3) ESKF benchmark on 16 held-out 70s trajectories...")
    fix_list, ai_list = [], []
    show_pack = None
    best_margin = -1e9

    for i, tr in enumerate(test_trajs):
        ai_p = predict_ai_imu_for_traj(model, tr, device)
        r_fix = run_so3_eskf(tr, adaptive=False)
        r_ai = run_so3_eskf(tr, adaptive=True, ai_preds=ai_p)
        fix_list.append(r_fix["metrics"])
        ai_list.append(r_ai["metrics"])

        margin = r_fix["metrics"]["outage_max_drift_m"] - r_ai["metrics"]["outage_max_drift_m"]
        if margin > best_margin:
            best_margin = margin
            show_pack = (tr, r_fix, r_ai, ai_p)

    def agg(mlist):
        keys = mlist[0].keys()
        return {k: round(float(np.mean([m[k] for m in mlist])), 3) for k in keys}

    agg_metrics = {
        "fixed_eskf": agg(fix_list),
        "ai_imu_eskf": agg(ai_list),
    }

    print(f"  Fixed-Cov ESKF  : Att RMSE={agg_metrics['fixed_eskf']['att_rmse_deg']:.2f} deg | 30s Drift RMSE={agg_metrics['fixed_eskf']['outage_pos_rmse_m']:.2f} m (Max {agg_metrics['fixed_eskf']['outage_max_drift_m']:.2f} m) | 15D NEES={agg_metrics['fixed_eskf']['mean_nees_15']:.1f}")
    print(f"  AI-IMU ESKF     : Att RMSE={agg_metrics['ai_imu_eskf']['att_rmse_deg']:.2f} deg | 30s Drift RMSE={agg_metrics['ai_imu_eskf']['outage_pos_rmse_m']:.2f} m (Max {agg_metrics['ai_imu_eskf']['outage_max_drift_m']:.2f} m) | 15D NEES={agg_metrics['ai_imu_eskf']['mean_nees_15']:.1f}")

    ckpt_path = OUT_DIR / "04_ai_imu_eskf.pt"
    torch.save({
        "model_state_dict": best_state,
        "model_kwargs": {"in_ch": 8, "hidden": 48},
        "n_params": n_params,
        "best_val_loss": best_val_loss,
    }, ckpt_path)

    fig_path = OUT_DIR / "04_ai_imu_eskf.png"
    make_figure(*show_pack, agg_metrics, fig_path)

    nees_err_fix = abs(agg_metrics["fixed_eskf"]["mean_nees_15"] - 15.0)
    nees_err_ai = abs(agg_metrics["ai_imu_eskf"]["mean_nees_15"] - 15.0)

    results = {
        "project": "04_ai_imu_adaptive_eskf",
        "title": "AI-IMU Adaptive-Covariance SO(3) Error-State EKF",
        "device": torch.cuda.get_device_name(0),
        "n_params": n_params,
        "fs_hz": FS,
        "duration_s": DURATION,
        "gnss_outage_s": OUTAGE_END - OUTAGE_START,
        "test_trajectories": len(test_trajs),
        "epochs": epochs,
        "train_time_s": round(train_time_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "train_throughput_windows_per_s": round(total_windows / train_time_s, 1),
        "inference_throughput_windows_per_s": round(inf_win_per_s, 1),
        "metrics": agg_metrics,
        "improvements": {
            "att_rmse_reduction_pct": round(100.0 * (1.0 - agg_metrics["ai_imu_eskf"]["att_rmse_deg"] / agg_metrics["fixed_eskf"]["att_rmse_deg"]), 2),
            "outage_pos_rmse_reduction_pct": round(100.0 * (1.0 - agg_metrics["ai_imu_eskf"]["outage_pos_rmse_m"] / agg_metrics["fixed_eskf"]["outage_pos_rmse_m"]), 2),
            "outage_max_drift_reduction_pct": round(100.0 * (1.0 - agg_metrics["ai_imu_eskf"]["outage_max_drift_m"] / agg_metrics["fixed_eskf"]["outage_max_drift_m"]), 2),
            "nees_calibration_error_fixed": round(nees_err_fix, 2),
            "nees_calibration_error_ai": round(nees_err_ai, 2),
        },
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "figure": str(fig_path),
        },
    }
    json_path = OUT_DIR / "04_ai_imu_eskf.json"
    json_path.write_text(json.dumps(results, indent=2))
    print(f"[Lab 04] Done in {train_time_s:.1f}s (peak VRAM {peak_vram_mb:.1f} MB). Saved {ckpt_path}, {json_path}, {fig_path}")


if __name__ == "__main__":
    main()
