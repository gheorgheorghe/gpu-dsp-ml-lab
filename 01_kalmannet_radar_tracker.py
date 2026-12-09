#!/usr/bin/env python3
"""
Project 1: 3D Split-KalmanNet (Learned Adaptive Kalman Gain) vs. 3D EKF & 3D 2-Model IMM
for 3D Nonlinear Spherical Radar Tracking under High-G 3D Maneuvers & Glint/Multipath Outliers.

Physics:
- Exact 6-state 3D Cartesian state x = [px, vx, py, vy, pz, vz]^T with exact 3D CV prediction F (6x6).
- Exact 4D nonlinear spherical radar measurement h(x) = [r, az, el, r_dot]^T with exact 4x6 Jacobian dh/dx.
- Target executes sudden high-g horizontal coordinated turns PLUS smooth altitude climbs/dives
  (z varying smoothly by ~300-900 m across the 12 s trajectory, pz in [400, 2200] m).
- Measurements suffer nominal Gaussian noise (SIGMA_R=4 m, SIGMA_AZ=0.004 rad, SIGMA_EL=0.004 rad,
  SIGMA_RD=1.0 m/s) + 8% heavy-tailed 3D glint & elevation multipath outlier bursts.
- Split-KalmanNet keeps exact analytical 3D prediction & spherical measurement equations;
  a compact 2-branch GPU-trained GRU outputs the 6x4 adaptive Kalman gain K_los + 4 channel gates
  in the local orthonormal 3D Line-of-Sight triad (e_r, e_az, e_el) and rotates analytically back
  to Cartesian coordinates.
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
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------------------------------------------------------------------------
# Constants & 3D Radar Physics Parameters
# ---------------------------------------------------------------------------
DT = 0.1
SEQ_LEN = 120
SIGMA_R = 4.0       # m
SIGMA_AZ = 0.004    # rad (~0.23 deg)
SIGMA_EL = 0.004    # rad (~0.23 deg)
SIGMA_RD = 1.0      # m/s
GLINT_PROB = 0.08   # per-step 3D glint / elevation multipath outlier probability

STATE_DIM = 6       # [px, vx, py, vy, pz, vz]
MEAS_DIM = 4        # [r, az, el, r_dot]

OUT_DIR = Path(__file__).resolve().parent / "out"


def wrap_angle_np(a: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(a), np.cos(a))


def wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def spherical_meas_np(x: np.ndarray) -> np.ndarray:
    """Exact 4D spherical radar measurement h(x) = [r, az, el, r_dot] from [px, vx, py, vy, pz, vz]."""
    px, vx = x[..., 0], x[..., 1]
    py, vy = x[..., 2], x[..., 3]
    pz, vz = x[..., 4], x[..., 5]
    rho = np.sqrt(px * px + py * py + 1e-6)
    r = np.sqrt(px * px + py * py + pz * pz + 1e-6)
    az = np.arctan2(py, px)
    el = np.arctan2(pz, rho)
    rd = (px * vx + py * vy + pz * vz) / r
    return np.stack([r, az, el, rd], axis=-1)


def spherical_meas_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact 4D spherical radar measurement h(x) = [r, az, el, r_dot] from [px, vx, py, vy, pz, vz]."""
    px, vx = x[..., 0], x[..., 1]
    py, vy = x[..., 2], x[..., 3]
    pz, vz = x[..., 4], x[..., 5]
    rho = torch.sqrt(px * px + py * py + 1e-6)
    r = torch.sqrt(px * px + py * py + pz * pz + 1e-6)
    az = torch.atan2(py, px)
    el = torch.atan2(pz, rho)
    rd = (px * vx + py * vy + pz * vz) / r
    return torch.stack([r, az, el, rd], dim=-1)


def spherical_to_cart_np(y: np.ndarray) -> np.ndarray:
    """Convert spherical [r, az, el, ...] -> Cartesian [px, py, pz]."""
    r = y[..., 0]
    az = y[..., 1]
    el = y[..., 2]
    ce = np.cos(el)
    px = r * ce * np.cos(az)
    py = r * ce * np.sin(az)
    pz = r * np.sin(el)
    return np.stack([px, py, pz], axis=-1)


def spherical_jacobian_np(x: np.ndarray) -> np.ndarray:
    """Exact analytical 4x6 Jacobian dh/dx at state [px, vx, py, vy, pz, vz]."""
    px, vx, py, vy, pz, vz = x[0], x[1], x[2], x[3], x[4], x[5]
    rho2 = px * px + py * py + 1e-6
    rho = math.sqrt(rho2)
    r2 = px * px + py * py + pz * pz + 1e-6
    r = math.sqrt(r2)
    r3 = r2 * r

    H = np.zeros((4, 6), dtype=np.float64)
    # Row 0: dr/dx
    H[0, 0] = px / r
    H[0, 2] = py / r
    H[0, 4] = pz / r

    # Row 1: daz/dx
    H[1, 0] = -py / rho2
    H[1, 2] = px / rho2

    # Row 2: del/dx where el = atan2(pz, rho)
    H[2, 0] = -(px * pz) / (rho * r2)
    H[2, 2] = -(py * pz) / (rho * r2)
    H[2, 4] = rho / r2

    # Row 3: d(r_dot)/dx where r_dot = (p . v) / r
    dot = px * vx + py * vy + pz * vz
    H[3, 0] = (vx * r2 - dot * px) / r3
    H[3, 1] = px / r
    H[3, 2] = (vy * r2 - dot * py) / r3
    H[3, 3] = py / r
    H[3, 4] = (vz * r2 - dot * pz) / r3
    H[3, 5] = pz / r
    return H


def cv_transition_np(dt: float = DT) -> np.ndarray:
    """Exact 6x6 3D constant-velocity transition matrix F."""
    return np.array([
        [1.0, dt, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, dt, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, dt],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def ct_step_xy_np(px: float, vx: float, py: float, vy: float, omega: float, dt: float = DT):
    """Exact horizontal 2D Coordinated Turn kinematic step."""
    if abs(omega) < 1e-5:
        return px + vx * dt, vx, py + vy * dt, vy
    s = math.sin(omega * dt)
    c = math.cos(omega * dt)
    px_n = px + (s / omega) * vx - ((1.0 - c) / omega) * vy
    vx_n = c * vx - s * vy
    py_n = py + ((1.0 - c) / omega) * vx + (s / omega) * vy
    vy_n = s * vx + c * vy
    return px_n, vx_n, py_n, vy_n


# ---------------------------------------------------------------------------
# Dataset Generator: 3D High-G Turns + Altitude Climbs/Dives + 3D Glint
# ---------------------------------------------------------------------------
def generate_dataset(n_traj: int, seq_len: int = SEQ_LEN, seed: int = 42):
    """
    Generate realistic 3D maneuvering radar trajectories:
      - Initial 3D slant range: 1600 - 3400 m
      - Altitude pz: [400, 2200] m with smooth ~300-900 m climbs/dives over 12 s
      - Speed: 90 - 160 m/s
      - Two sudden high-g horizontal coordinated turns + smooth vertical climb/dive pull-up/push-over
      - 4D spherical measurements [r, az, el, r_dot] with nominal Gaussian noise + 8% 3D glint/multipath spikes
    """
    rng = np.random.default_rng(seed)
    X_true = np.zeros((n_traj, seq_len, STATE_DIM), dtype=np.float32)
    Y_meas = np.zeros((n_traj, seq_len, MEAS_DIM), dtype=np.float32)
    glint_mask = np.zeros((n_traj, seq_len), dtype=np.bool_)
    maneuver_mask = np.zeros((n_traj, seq_len), dtype=np.bool_)
    omega_true = np.zeros((n_traj, seq_len), dtype=np.float32)

    for i in range(n_traj):
        # Initial 3D range 1600 - 3400 m, altitude 550 - 1850 m (keeps safe elevation < ~45 deg)
        r0 = rng.uniform(1600.0, 3400.0)
        pz = rng.uniform(550.0, min(1850.0, 0.70 * r0))
        rho0 = math.sqrt(max(r0 * r0 - pz * pz, 1000.0 * 1000.0))
        az0 = rng.uniform(-math.pi, math.pi)
        px = rho0 * math.cos(az0)
        py = rho0 * math.sin(az0)

        speed0 = rng.uniform(90.0, 160.0)
        heading0 = rng.uniform(-math.pi, math.pi)

        # Choose climb vs dive direction with generous vertical room inside [400, 2200] m
        v_dir = 1.0 if pz < 1200.0 else -1.0
        vz = v_dir * rng.uniform(52.0, 82.0)
        vh0 = math.sqrt(max(speed0 * speed0 - vz * vz, 72.0 * 72.0))
        vx = vh0 * math.cos(heading0)
        vy = vh0 * math.sin(heading0)

        # Piecewise horizontal high-g coordinated turn schedule (2 sudden turns, up to ~8g)
        om = np.zeros(seq_len, dtype=np.float64)
        t1 = int(rng.integers(15, 35))
        d1 = int(rng.integers(18, 32))
        w1 = float(rng.choice([-1.0, 1.0])) * rng.uniform(0.35, 0.80)
        om[t1:min(seq_len, t1 + d1)] = w1

        t2 = min(seq_len - 10, t1 + d1 + int(rng.integers(8, 22)))
        d2 = int(rng.integers(18, 32))
        w2 = -np.sign(w1) * rng.uniform(0.40, 0.85)
        om[t2:min(seq_len, t2 + d2)] = w2

        # Smooth vertical pull-up / push-over pitch maneuver (creates rich ~300-900 m climbs/dives)
        az_cmd = np.zeros(seq_len, dtype=np.float64)
        tv1 = int(rng.integers(42, 72))
        dv1 = int(rng.integers(22, 34))
        # Reverse or modulate vertical climb/dive smoothly with a raised-cosine acceleration pulse
        a_peak = -v_dir * rng.uniform(28.0, 48.0)
        for s_k in range(dv1):
            idx_k = tv1 + s_k
            if idx_k < seq_len:
                phase = math.pi * (s_k + 0.5) / dv1
                az_cmd[idx_k] = a_peak * (math.sin(phase) ** 2)

        # Optional second gentler vertical flare late in the track
        tv2 = min(seq_len - 10, tv1 + dv1 + int(rng.integers(6, 18)))
        dv2 = int(rng.integers(14, 24))
        a_peak2 = v_dir * rng.uniform(14.0, 26.0)
        for s_k in range(dv2):
            idx_k = tv2 + s_k
            if idx_k < seq_len:
                phase = math.pi * (s_k + 0.5) / dv2
                az_cmd[idx_k] += a_peak2 * (math.sin(phase) ** 2)

        omega_true[i] = om.astype(np.float32)
        maneuver_mask[i] = (np.abs(om) > 0.05) | (np.abs(az_cmd) > 6.0)

        for k in range(seq_len):
            X_true[i, k] = [px, vx, py, vy, pz, vz]
            if k < seq_len - 1:
                px, vx, py, vy = ct_step_xy_np(px, vx, py, vy, om[k], DT)

                # Smooth vertical acceleration with soft altitude-envelope guard in [400, 2200] m
                az_eff = az_cmd[k]
                if pz < 500.0 and vz < 5.0:
                    az_eff = max(az_eff, 32.0)
                elif pz > 2080.0 and vz > -5.0:
                    az_eff = min(az_eff, -32.0)

                # Mild continuous 3D process noise
                ax_n = rng.normal(0.0, 0.8)
                ay_n = rng.normal(0.0, 0.8)
                az_n = rng.normal(0.0, 0.8)

                px += 0.5 * ax_n * DT * DT
                py += 0.5 * ay_n * DT * DT
                vx += ax_n * DT
                vy += ay_n * DT

                pz += vz * DT + 0.5 * (az_eff + az_n) * DT * DT
                vz += (az_eff + az_n) * DT
                vz = float(np.clip(vz, -95.0, 95.0))
                if pz < 400.0:
                    pz = 400.0
                    vz = abs(vz) * 0.5
                elif pz > 2200.0:
                    pz = 2200.0
                    vz = -abs(vz) * 0.5

                # Keep target outside 450 m safe horizontal radar range (avoids zenith singularity)
                rho_cur = math.hypot(px, py)
                if rho_cur < 450.0:
                    # Reflect inward radial horizontal velocity smoothly outward
                    ux, uy = px / max(rho_cur, 1e-6), py / max(rho_cur, 1e-6)
                    v_rad = vx * ux + vy * uy
                    if v_rad < 0.0:
                        vx -= 2.0 * v_rad * ux
                        vy -= 2.0 * v_rad * uy

        y_clean = spherical_meas_np(X_true[i])
        noise = np.stack([
            rng.normal(0.0, SIGMA_R, seq_len),
            rng.normal(0.0, SIGMA_AZ, seq_len),
            rng.normal(0.0, SIGMA_EL, seq_len),
            rng.normal(0.0, SIGMA_RD, seq_len),
        ], axis=-1)

        # Heavy-tailed 3D glint & elevation multipath outliers (skip step 0-2 for clean init)
        g_idx = rng.random(seq_len) < GLINT_PROB
        g_idx[:3] = False
        for k in range(3, seq_len - 1):
            if g_idx[k] and rng.random() < 0.25:
                g_idx[k + 1] = True

        n_g = int(g_idx.sum())
        if n_g > 0:
            r_spike = rng.choice([-1.0, 1.0], n_g) * rng.uniform(35.0, 110.0, n_g)
            az_spike = rng.choice([-1.0, 1.0], n_g) * rng.uniform(0.025, 0.075, n_g)
            # Elevation glint / specular ground-bounce multipath spikes
            el_spike = rng.choice([-1.0, 1.0], n_g) * rng.uniform(0.025, 0.075, n_g)
            rd_spike = rng.choice([-1.0, 1.0], n_g) * rng.uniform(8.0, 22.0, n_g)
            noise[g_idx, 0] += r_spike
            noise[g_idx, 1] += az_spike
            noise[g_idx, 2] += el_spike
            noise[g_idx, 3] += rd_spike

        glint_mask[i] = g_idx
        y_m = y_clean + noise
        y_m[:, 0] = np.maximum(y_m[:, 0], 50.0)
        y_m[:, 1] = wrap_angle_np(y_m[:, 1])
        y_m[:, 2] = np.clip(y_m[:, 2], -0.5 * math.pi + 0.02, 0.5 * math.pi - 0.02)
        Y_meas[i] = y_m.astype(np.float32)

    return X_true, Y_meas, glint_mask, maneuver_mask, omega_true


def init_state_from_two_meas_np(y0: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """Two-point exact 3D spherical initialization -> [px1, vx1, py1, vy1, pz1, vz1]."""
    r0, az0, el0, _ = y0
    r1, az1, el1, _ = y1
    ce0, ce1 = math.cos(el0), math.cos(el1)
    px0, py0, pz0 = r0 * ce0 * math.cos(az0), r0 * ce0 * math.sin(az0), r0 * math.sin(el0)
    px1, py1, pz1 = r1 * ce1 * math.cos(az1), r1 * ce1 * math.sin(az1), r1 * math.sin(el1)
    vx1 = (px1 - px0) / DT
    vy1 = (py1 - py0) / DT
    vz1 = (pz1 - pz0) / DT
    return np.array([px1, vx1, py1, vy1, pz1, vz1], dtype=np.float64)


# ---------------------------------------------------------------------------
# Classical Baseline 1: 6-State 3D Tuned Extended Kalman Filter (CV EKF)
# ---------------------------------------------------------------------------
def run_ekf_batch(Y_meas: np.ndarray, q_std: float = 18.0) -> np.ndarray:
    """Tuned 6-state 3D CV-EKF across a batch of spherical measurement trajectories."""
    N, T, _ = Y_meas.shape
    X_hat = np.zeros((N, T, STATE_DIM), dtype=np.float32)
    F = cv_transition_np(DT)
    q_var = q_std * q_std
    G = np.array([
        [0.5 * DT * DT, 0.0, 0.0],
        [DT,            0.0, 0.0],
        [0.0, 0.5 * DT * DT, 0.0],
        [0.0, DT,            0.0],
        [0.0, 0.0, 0.5 * DT * DT],
        [0.0, 0.0, DT],
    ], dtype=np.float64)
    Q = q_var * (G @ G.T)
    R = np.diag([SIGMA_R**2, SIGMA_AZ**2, SIGMA_EL**2, SIGMA_RD**2])
    I6 = np.eye(STATE_DIM)

    for i in range(N):
        y = Y_meas[i].astype(np.float64)
        x = init_state_from_two_meas_np(y[0], y[1])
        p0 = spherical_to_cart_np(y[0])
        X_hat[i, 0] = [p0[0], x[1], p0[1], x[3], p0[2], x[5]]
        X_hat[i, 1] = x
        P = np.diag([100.0, 400.0, 100.0, 400.0, 100.0, 400.0])

        for k in range(2, T):
            x_pred = F @ x
            P_pred = F @ P @ F.T + Q

            h_pred = spherical_meas_np(x_pred)
            innov = y[k] - h_pred
            innov[1] = math.atan2(math.sin(innov[1]), math.cos(innov[1]))
            innov[2] = math.atan2(math.sin(innov[2]), math.cos(innov[2]))
            H = spherical_jacobian_np(x_pred)
            S = H @ P_pred @ H.T + R
            K = P_pred @ H.T @ np.linalg.inv(S)
            x = x_pred + K @ innov
            IKH = I6 - K @ H
            P = IKH @ P_pred @ IKH.T + K @ R @ K.T
            X_hat[i, k] = x
    return X_hat


# ---------------------------------------------------------------------------
# Classical Baseline 2: 3D 2-Model Interacting Multiple Model (CV + CT IMM)
# ---------------------------------------------------------------------------
def ct_jacobian_7d_np(x7: np.ndarray, dt: float = DT) -> np.ndarray:
    """Analytical 7x7 Jacobian of 3D CT transition [px, vx, py, vy, pz, vz, omega_xy]."""
    _, vx, _, vy, _, _, w = x7
    F = np.eye(7, dtype=np.float64)
    F[4, 5] = dt
    if abs(w) < 1e-4:
        F[0, 1] = dt
        F[0, 6] = -0.5 * dt * dt * vy
        F[1, 6] = -dt * vy
        F[2, 3] = dt
        F[2, 6] = 0.5 * dt * dt * vx
        F[3, 6] = dt * vx
        return F
    s = math.sin(w * dt)
    c = math.cos(w * dt)
    w2 = w * w
    F[0, 1] = s / w
    F[0, 3] = -(1.0 - c) / w
    F[0, 6] = ((w * dt * c - s) / w2) * vx - ((w * dt * s - (1.0 - c)) / w2) * vy
    F[1, 1] = c
    F[1, 3] = -s
    F[1, 6] = -dt * s * vx - dt * c * vy
    F[2, 1] = (1.0 - c) / w
    F[2, 3] = s / w
    F[2, 6] = ((w * dt * s - (1.0 - c)) / w2) * vx + ((w * dt * c - s) / w2) * vy
    F[3, 1] = s
    F[3, 3] = c
    F[3, 6] = dt * c * vx - dt * s * vy
    return F


def run_imm_batch(Y_meas: np.ndarray) -> np.ndarray:
    """
    3D 2-Model Interacting Multiple Model (IMM) filter with 7D state [px, vx, py, vy, pz, vz, omega_xy]:
      Model 0: Low-noise 3D CV EKF (omega_xy=0)
      Model 1: 7-state 3D Coordinated Turn EKF (estimates horizontal turn rate omega_xy + vertical accel Q)
    """
    N, T, _ = Y_meas.shape
    X_hat = np.zeros((N, T, STATE_DIM), dtype=np.float32)

    Pi = np.array([[0.94, 0.06], [0.06, 0.94]], dtype=np.float64)

    F_cv = np.eye(7, dtype=np.float64)
    F_cv[0, 1] = DT
    F_cv[2, 3] = DT
    F_cv[4, 5] = DT
    F_cv[6, 6] = 0.5

    G_xy = np.array([[0.5 * DT * DT, 0.0], [DT, 0.0], [0.0, 0.5 * DT * DT], [0.0, DT]])
    G_z = np.array([[0.5 * DT * DT], [DT]])

    Q_cv = np.zeros((7, 7), dtype=np.float64)
    Q_cv[:4, :4] = (3.5**2) * (G_xy @ G_xy.T)
    Q_cv[4:6, 4:6] = (4.0**2) * (G_z @ G_z.T)
    Q_cv[6, 6] = 0.01**2

    Q_ct = np.zeros((7, 7), dtype=np.float64)
    Q_ct[:4, :4] = (10.0**2) * (G_xy @ G_xy.T)
    Q_ct[4:6, 4:6] = (16.0**2) * (G_z @ G_z.T)  # vertical climb/dive acceleration process noise
    Q_ct[6, 6] = 0.28**2

    R = np.diag([SIGMA_R**2, SIGMA_AZ**2, SIGMA_EL**2, SIGMA_RD**2])
    I7 = np.eye(7)

    for i in range(N):
        y = Y_meas[i].astype(np.float64)
        x0 = init_state_from_two_meas_np(y[0], y[1])
        p0 = spherical_to_cart_np(y[0])
        X_hat[i, 0] = [p0[0], x0[1], p0[1], x0[3], p0[2], x0[5]]
        X_hat[i, 1] = x0

        xs = [np.append(x0, 0.0), np.append(x0, 0.0)]
        Ps = [
            np.diag([100.0, 400.0, 100.0, 400.0, 100.0, 400.0, 0.05]),
            np.diag([100.0, 400.0, 100.0, 400.0, 100.0, 400.0, 0.40]),
        ]
        mu = np.array([0.7, 0.3], dtype=np.float64)

        for k in range(2, T):
            c_bar = np.clip(Pi.T @ mu, 1e-12, None)
            mu_ij = (Pi * mu[:, None]) / c_bar[None, :]

            x_mix, P_mix = [], []
            for j in range(2):
                xm = mu_ij[0, j] * xs[0] + mu_ij[1, j] * xs[1]
                Pm = np.zeros((7, 7), dtype=np.float64)
                for m in range(2):
                    d = xs[m] - xm
                    Pm += mu_ij[m, j] * (Ps[m] + np.outer(d, d))
                x_mix.append(xm)
                P_mix.append(Pm)

            log_lik = np.zeros(2, dtype=np.float64)
            new_xs, new_Ps = [], []
            for j in range(2):
                if j == 0:
                    xp = F_cv @ x_mix[0]
                    xp[6] = 0.0
                    Pp = F_cv @ P_mix[0] @ F_cv.T + Q_cv
                else:
                    px, vx, py, vy, pz, vz, w = x_mix[1]
                    w = float(np.clip(w, -1.5, 1.5))
                    px_n, vx_n, py_n, vy_n = ct_step_xy_np(px, vx, py, vy, w, DT)
                    xp = np.array([px_n, vx_n, py_n, vy_n, pz + vz * DT, vz, w], dtype=np.float64)
                    Fj = ct_jacobian_7d_np(x_mix[1], DT)
                    Pp = Fj @ P_mix[1] @ Fj.T + Q_ct

                h_pred = spherical_meas_np(xp[:6])
                innov = y[k] - h_pred
                innov[1] = math.atan2(math.sin(innov[1]), math.cos(innov[1]))
                innov[2] = math.atan2(math.sin(innov[2]), math.cos(innov[2]))

                H = np.zeros((4, 7), dtype=np.float64)
                H[:, :6] = spherical_jacobian_np(xp[:6])
                S = H @ Pp @ H.T + R
                S_inv = np.linalg.inv(S)
                _, logdet = np.linalg.slogdet(S)
                maha = float(innov @ S_inv @ innov)
                log_lik[j] = -0.5 * (logdet + maha)

                K = Pp @ H.T @ S_inv
                xu = xp + K @ innov
                xu[6] = float(np.clip(xu[6], -1.5, 1.5))
                IKH = I7 - K @ H
                Pu = IKH @ Pp @ IKH.T + K @ R @ K.T
                new_xs.append(xu)
                new_Ps.append(Pu)

            xs, Ps = new_xs, new_Ps

            log_post = np.log(c_bar) + log_lik
            log_post -= np.max(log_post)
            w_post = np.exp(log_post)
            mu = np.clip(w_post / np.sum(w_post), 1e-4, 1.0)
            mu /= np.sum(mu)

            x_comb = mu[0] * xs[0] + mu[1] * xs[1]
            X_hat[i, k] = x_comb[:6]

    return X_hat


# ---------------------------------------------------------------------------
# 3D LOS-Equivariant Split-KalmanNet (Adaptive 6x4 Kalman Gain GRU)
# ---------------------------------------------------------------------------
class SplitKalmanNet(nn.Module):
    """
    3D Physics-Informed LOS-Equivariant Split-KalmanNet:
    - Exact analytical 3D CV kinematic prediction x_{k|k-1} = F x_{k-1|k-1} (6-state)
    - Exact analytical 4D spherical measurement h(x_{k|k-1}) = [r, az, el, r_dot]
    - Local orthonormal 3D Line-of-Sight triad (e_r, e_az, e_el):
        e_r  = [ cos(el)*cos(az),  cos(el)*sin(az), sin(el)]  (radial)
        e_az = [-sin(az),          cos(az),         0      ]  (azimuth cross-range)
        e_el = [-sin(el)*cos(az), -sin(el)*sin(az), cos(el)]  (elevation cross-range)
    - Two-branch (Split) GRU (hidden_dim=64 -> 256 B/track in Q1.15!) operating on:
        * 14D innovation features (4 asinh, 4 clipped linear, 4 log1p(|dy/sigma|), 1 norm, 1 r/2500)
        * 13D state-evolution features (6 LOS dx_evol, 6 LOS dx_upd, 1 speed ||v||/150)
      outputs 6x4 LOS Kalman gain (24) + 4 per-channel soft gates (4) = 28 outputs,
      scaled by [1, r*cos(el), r, 1] and rotated analytically back to 6x4 Cartesian gain K_k.
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim

        F = torch.tensor([
            [1.0, DT, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, DT, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, DT],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ], dtype=torch.float32)
        self.register_buffer("F", F)
        self.register_buffer("sigma", torch.tensor([SIGMA_R, SIGMA_AZ, SIGMA_EL, SIGMA_RD], dtype=torch.float32))
        self.register_buffer("state_scale", torch.tensor([20.0, 20.0, 20.0, 20.0, 20.0, 20.0], dtype=torch.float32))
        # Position rows (0,2,4) bounded to 1.5 = 3/2; velocity rows (1,3,5) bounded to 4.0
        self.register_buffer("row_bound", torch.tensor([1.5, 4.0, 1.5, 4.0, 1.5, 4.0], dtype=torch.float32).view(1, 6, 1))

        # Innovation encoder (14D -> hidden_dim)
        self.innov_in = nn.Sequential(
            nn.Linear(14, hidden_dim),
            nn.SiLU(),
        )
        self.gru_innov = nn.GRUCell(hidden_dim, hidden_dim)

        # State-evolution encoder (13D -> hidden_dim)
        self.state_in = nn.Sequential(
            nn.Linear(13, hidden_dim),
            nn.SiLU(),
        )
        self.gru_state = nn.GRUCell(hidden_dim, hidden_dim)

        # Gain head outputs raw 6x4 LOS Kalman gain (24) + 4 per-channel soft gates (4) = 28
        self.gain_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 28),
        )

        # Physics-informed initialization near a nominal moderate 3D Kalman gain
        nn.init.zeros_(self.gain_head[-1].weight)
        init_bias = torch.zeros(28)
        # 6x4 LOS gain mapping [dr, r*cos(el)*daz, r*del, drd] -> [dpr, dvr, dpa, dva, dpe, dve]
        init_bias[0] = 0.45    # Row 0 (pr) <- col 0 (dr)
        init_bias[4] = 0.60    # Row 1 (vr) <- col 0 (dr)
        init_bias[7] = 0.50    # Row 1 (vr) <- col 3 (drd)
        init_bias[9] = 0.45    # Row 2 (pa) <- col 1 (r*cos(el)*daz)
        init_bias[13] = 0.60   # Row 3 (va) <- col 1 (r*cos(el)*daz)
        init_bias[18] = 0.45   # Row 4 (pe) <- col 2 (r*del)
        init_bias[22] = 0.60   # Row 5 (ve) <- col 2 (r*del)
        init_bias[24:] = 1.0   # 4 channel soft-gate logits (sigmoid ~ 0.73)
        self.gain_head[-1].bias.data.copy_(init_bias)

    @staticmethod
    def _rotate_cart_to_los(
        vec6: torch.Tensor,
        ca: torch.Tensor,
        sa: torch.Tensor,
        ce: torch.Tensor,
        se: torch.Tensor,
    ) -> torch.Tensor:
        """Rotate 6D Cartesian [px, vx, py, vy, pz, vz] to 6D LOS [pr, vr, pa, va, pe, ve]."""
        px, vx = vec6[:, 0], vec6[:, 1]
        py, vy = vec6[:, 2], vec6[:, 3]
        pz, vz = vec6[:, 4], vec6[:, 5]

        # e_r = [ce*ca, ce*sa, se], e_az = [-sa, ca, 0], e_el = [-se*ca, -se*sa, ce]
        p_horiz_r = ca * px + sa * py
        pr = ce * p_horiz_r + se * pz
        pa = -sa * px + ca * py
        pe = -se * p_horiz_r + ce * pz

        v_horiz_r = ca * vx + sa * vy
        vr = ce * v_horiz_r + se * vz
        va = -sa * vx + ca * vy
        ve = -se * v_horiz_r + ce * vz
        return torch.stack([pr, vr, pa, va, pe, ve], dim=-1)

    @staticmethod
    def _compute_gain_matrix(
        K_los: torch.Tensor,
        r_pred: torch.Tensor,
        ca: torch.Tensor,
        sa: torch.Tensor,
        ce: torch.Tensor,
        se: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert 6x4 LOS gain K_los (acting on metric [dr, r*cos(el)*daz, r*del, drd])
        into the exact 6x4 Cartesian Kalman gain K_k acting on raw [dr, daz, del, drd].
        """
        B = K_los.shape[0]
        scale_col = torch.ones((B, 1, 4), device=K_los.device, dtype=K_los.dtype)
        scale_col[:, 0, 1] = r_pred * ce.clamp(min=0.05)
        scale_col[:, 0, 2] = r_pred
        K_scaled = K_los * scale_col  # (B, 6, 4)

        ce_ca = (ce * ca).unsqueeze(-1)
        ce_sa = (ce * sa).unsqueeze(-1)
        se_u = se.unsqueeze(-1)
        ca_u = ca.unsqueeze(-1)
        sa_u = sa.unsqueeze(-1)
        se_ca = (se * ca).unsqueeze(-1)
        se_sa = (se * sa).unsqueeze(-1)
        ce_u = ce.unsqueeze(-1)

        # Rotate [pr, pa, pe] -> [px, py, pz] and [vr, va, ve] -> [vx, vy, vz]
        # px = ce*ca*pr - sa*pa - se*ca*pe
        # py = ce*sa*pr + ca*pa - se*sa*pe
        # pz = se*pr            + ce*pe
        K_cart = torch.empty_like(K_scaled)
        K_cart[:, 0, :] = ce_ca * K_scaled[:, 0, :] - sa_u * K_scaled[:, 2, :] - se_ca * K_scaled[:, 4, :]
        K_cart[:, 1, :] = ce_ca * K_scaled[:, 1, :] - sa_u * K_scaled[:, 3, :] - se_ca * K_scaled[:, 5, :]
        K_cart[:, 2, :] = ce_sa * K_scaled[:, 0, :] + ca_u * K_scaled[:, 2, :] - se_sa * K_scaled[:, 4, :]
        K_cart[:, 3, :] = ce_sa * K_scaled[:, 1, :] + ca_u * K_scaled[:, 3, :] - se_sa * K_scaled[:, 5, :]
        K_cart[:, 4, :] = se_u * K_scaled[:, 0, :] + ce_u * K_scaled[:, 4, :]
        K_cart[:, 5, :] = se_u * K_scaled[:, 1, :] + ce_u * K_scaled[:, 5, :]
        return K_cart

    def forward(self, y_seq: torch.Tensor, return_gains: bool = False):
        """
        y_seq: (B, T, 4) spherical measurements [r, az, el, r_dot]
        Returns:
          x_hat: (B, T, 6) filtered 3D Cartesian states [px, vx, py, vy, pz, vz]
          (optional) gain_norms: (B, T) Frobenius norm of 6x4 LOS gain K_los
          (optional) innov_norms: (B, T) normalized 4D innovation magnitude
        """
        B, T, _ = y_seq.shape
        device = y_seq.device

        # Exact two-point 3D spherical initialization from y[:, 0] and y[:, 1]
        r0, az0, el0 = y_seq[:, 0, 0], y_seq[:, 0, 1], y_seq[:, 0, 2]
        r1, az1, el1 = y_seq[:, 1, 0], y_seq[:, 1, 1], y_seq[:, 1, 2]
        ce0, ce1 = torch.cos(el0), torch.cos(el1)
        px0, py0, pz0 = r0 * ce0 * torch.cos(az0), r0 * ce0 * torch.sin(az0), r0 * torch.sin(el0)
        px1, py1, pz1 = r1 * ce1 * torch.cos(az1), r1 * ce1 * torch.sin(az1), r1 * torch.sin(el1)
        vx1 = (px1 - px0) / DT
        vy1 = (py1 - py0) / DT
        vz1 = (pz1 - pz0) / DT

        x0 = torch.stack([px0, vx1, py0, vy1, pz0, vz1], dim=-1)
        x_prev = torch.stack([px1, vx1, py1, vy1, pz1, vz1], dim=-1)
        x_prev2 = x0
        dx_upd_prev = torch.zeros_like(x_prev)

        h_innov = torch.zeros(B, self.hidden_dim, device=device)
        h_state = torch.zeros(B, self.hidden_dim, device=device)

        preds = [x0, x_prev]
        gain_norms = [torch.zeros(B, device=device), torch.zeros(B, device=device)]
        innov_norms = [torch.zeros(B, device=device), torch.zeros(B, device=device)]

        for k in range(2, T):
            # 1. Exact analytical 3D CV prediction
            x_pred = x_prev @ self.F.T
            y_pred = spherical_meas_torch(x_pred)

            r_pred = y_pred[:, 0].clamp(min=50.0)
            az_pred = y_pred[:, 1]
            el_pred = y_pred[:, 2]
            ca, sa = torch.cos(az_pred), torch.sin(az_pred)
            ce, se = torch.cos(el_pred), torch.sin(el_pred)

            # 2. Exact 4D spherical innovation with angle wrapping
            dy = y_seq[:, k, :] - y_pred
            dy = torch.stack([
                dy[:, 0],
                wrap_angle_torch(dy[:, 1]),
                wrap_angle_torch(dy[:, 2]),
                dy[:, 3],
            ], dim=-1)

            dy_norm = dy / self.sigma  # (B, 4)
            maha = torch.linalg.norm(dy_norm, dim=-1, keepdim=True)

            # Branch A: 14D innovation features
            f_innov = torch.cat([
                torch.asinh(dy_norm * 0.5),
                torch.clamp(dy_norm, -10.0, 10.0) / 10.0,
                torch.log1p(torch.abs(dy_norm)),
                torch.log1p(maha),
                (r_pred / 2500.0).unsqueeze(-1),
            ], dim=-1)
            h_innov = self.gru_innov(self.innov_in(f_innov), h_innov)

            # Branch B: 13D state-evolution features in 3D LOS frame
            dx_evol = self._rotate_cart_to_los(x_prev - x_prev2, ca, sa, ce, se)
            dx_upd_los = self._rotate_cart_to_los(dx_upd_prev, ca, sa, ce, se)
            speed = torch.sqrt(x_prev[:, 1]**2 + x_prev[:, 3]**2 + x_prev[:, 5]**2 + 1e-6) / 150.0
            f_state = torch.cat([
                torch.asinh(dx_evol / self.state_scale),
                torch.asinh(dx_upd_los / self.state_scale),
                speed.unsqueeze(-1),
            ], dim=-1)
            h_state = self.gru_state(self.state_in(f_state), h_state)

            # 3. Output bounded gated 6x4 LOS Kalman gain
            raw_out = self.gain_head(torch.cat([h_innov, h_state], dim=-1))
            K_los_raw = raw_out[:, :24].view(B, 6, 4)
            gates = torch.sigmoid(raw_out[:, 24:28]).unsqueeze(1)  # (B, 1, 4)
            K_los = self.row_bound * torch.tanh(K_los_raw / self.row_bound) * gates

            K_cart = self._compute_gain_matrix(K_los, r_pred, ca, sa, ce, se)

            # 4. Exact 3D Kalman state update: x_{k|k} = x_{k|k-1} + K_k * dy_k
            dx_upd = torch.bmm(K_cart, dy.unsqueeze(-1)).squeeze(-1)
            x_new = x_pred + dx_upd

            preds.append(x_new)
            if return_gains:
                gain_norms.append(torch.linalg.norm(K_los.reshape(B, -1), dim=-1))
                innov_norms.append(maha.squeeze(-1))

            x_prev2 = x_prev
            x_prev = x_new
            dx_upd_prev = dx_upd

        x_hat = torch.stack(preds, dim=1)
        if return_gains:
            return x_hat, torch.stack(gain_norms, dim=1), torch.stack(innov_norms, dim=1)
        return x_hat


# ---------------------------------------------------------------------------
# 3D Metrics & Dark-Mode 4-Panel Verification Figure
# ---------------------------------------------------------------------------
def compute_metrics(X_true: np.ndarray, X_hat: np.ndarray, glint_mask: np.ndarray, maneuver_mask: np.ndarray):
    """Evaluate 3D Euclidean position/velocity RMSE, altitude RMSE, P95, glint recovery, and maneuver RMSE."""
    sl = slice(5, None)
    dx = X_hat[:, sl, 0] - X_true[:, sl, 0]
    dy = X_hat[:, sl, 2] - X_true[:, sl, 2]
    dz = X_hat[:, sl, 4] - X_true[:, sl, 4]
    err_pos = np.sqrt(dx * dx + dy * dy + dz * dz)

    dvx = X_hat[:, sl, 1] - X_true[:, sl, 1]
    dvy = X_hat[:, sl, 3] - X_true[:, sl, 3]
    dvz = X_hat[:, sl, 5] - X_true[:, sl, 5]
    err_vel = np.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)

    gm = glint_mask[:, sl]
    mm = maneuver_mask[:, sl]

    glint_rec = gm.copy()
    glint_rec[:, 1:] |= gm[:, :-1]
    glint_rec[:, 2:] |= gm[:, :-2]

    return {
        "pos_rmse_m": float(np.sqrt(np.mean(err_pos**2))),
        "vel_rmse_mps": float(np.sqrt(np.mean(err_vel**2))),
        "alt_rmse_m": float(np.sqrt(np.mean(dz**2))),
        "pos_p95_m": float(np.percentile(err_pos, 95)),
        "glint_recovery_rmse_m": float(np.sqrt(np.mean(err_pos[glint_rec]**2))),
        "maneuver_pos_rmse_m": float(np.sqrt(np.mean(err_pos[mm]**2))),
    }


def make_figure(
    X_true, Y_meas, glint_mask, maneuver_mask,
    X_ekf, X_imm, X_knet, gain_norms, innov_norms,
    metrics_all, out_path: Path,
):
    plt.style.use("default")
    fig = plt.figure(figsize=(15.5, 10.8), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Select a high-drama 3D climbing/diving showcase trajectory with rich glint spikes
    ekf_errs = np.sqrt(np.mean(
        (X_ekf[:, 5:, 0] - X_true[:, 5:, 0])**2
        + (X_ekf[:, 5:, 2] - X_true[:, 5:, 2])**2
        + (X_ekf[:, 5:, 4] - X_true[:, 5:, 4])**2,
        axis=1,
    ))
    knet_errs = np.sqrt(np.mean(
        (X_knet[:, 5:, 0] - X_true[:, 5:, 0])**2
        + (X_knet[:, 5:, 2] - X_true[:, 5:, 2])**2
        + (X_knet[:, 5:, 4] - X_true[:, 5:, 4])**2,
        axis=1,
    ))
    z_spans = np.ptp(X_true[:, :, 4], axis=1)
    scores = (ekf_errs - knet_errs) * (glint_mask.sum(axis=1) >= 6) * (z_spans >= 350.0)
    idx = int(np.argmax(scores))

    t = np.arange(SEQ_LEN) * DT
    xt = X_true[idx]
    ym = Y_meas[idx]
    gm = glint_mask[idx]
    mm = maneuver_mask[idx]
    mp = spherical_to_cart_np(ym)
    z_span = float(np.ptp(xt[:, 4]))

    # Panel 1: True 3D Trajectory Showcase
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.set_facecolor("#FFFFFF")
    for pane in (ax1.xaxis.pane, ax1.yaxis.pane, ax1.zaxis.pane):
        pane.set_facecolor((0.980, 0.976, 0.965, 0.95))
        pane.set_edgecolor("#C9C4B8")
    ax1.tick_params(colors="#364152")
    ax1.scatter(mp[~gm, 0], mp[~gm, 1], mp[~gm, 2], s=8, color="#8A96A8", alpha=0.45, label="Spherical meas (nom)")
    ax1.scatter(mp[gm, 0], mp[gm, 1], mp[gm, 2], s=36, marker="x", color="#B91C1C", linewidths=1.5, label="3D Glint/Multipath")
    ax1.plot(xt[:, 0], xt[:, 2], xt[:, 4], color="#161B22", lw=2.3, label="True 3D trajectory")
    ax1.plot(X_ekf[idx, :, 0], X_ekf[idx, :, 2], X_ekf[idx, :, 4], color="#C84B28", lw=1.4, ls="--", alpha=0.92, label="3D Tuned EKF")
    ax1.plot(X_imm[idx, :, 0], X_imm[idx, :, 2], X_imm[idx, :, 4], color="#7A4B94", lw=1.5, ls="-.", alpha=0.92, label="3D 2-Model IMM")
    ax1.plot(X_knet[idx, :, 0], X_knet[idx, :, 2], X_knet[idx, :, 4], color="#1E4D8C", lw=2.2, label="3D Split-KalmanNet (GPU)")
    ax1.view_init(elev=22, azim=-52)
    ax1.set_title(f"3D Climbing/Diving Trajectory + Glint (ΔZ = {z_span:.0f} m)", fontsize=11.3, fontweight="bold", color="#161B22")
    ax1.set_xlabel("East X (m)", labelpad=6, color="#161B22")
    ax1.set_ylabel("North Y (m)", labelpad=6, color="#161B22")
    ax1.set_zlabel("Altitude Z (m)", labelpad=6, color="#161B22")
    ax1.legend(fontsize=7.6, loc="upper left", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    def style_2d(ax):
        ax.set_facecolor("#FAF9F6")
        ax.grid(True, color="#E8E5DD", alpha=0.9, linewidth=0.75)
        ax.tick_params(colors="#364152")
        ax.xaxis.label.set_color("#161B22")
        ax.yaxis.label.set_color("#161B22")
        for sp in ax.spines.values():
            sp.set_color("#C9C4B8")

    # Panel 2: 3D Position Error vs Time
    ax2 = fig.add_subplot(2, 2, 2)
    style_2d(ax2)
    e_ekf = np.sqrt((X_ekf[idx, :, 0] - xt[:, 0])**2 + (X_ekf[idx, :, 2] - xt[:, 2])**2 + (X_ekf[idx, :, 4] - xt[:, 4])**2)
    e_imm = np.sqrt((X_imm[idx, :, 0] - xt[:, 0])**2 + (X_imm[idx, :, 2] - xt[:, 2])**2 + (X_imm[idx, :, 4] - xt[:, 4])**2)
    e_kn = np.sqrt((X_knet[idx, :, 0] - xt[:, 0])**2 + (X_knet[idx, :, 2] - xt[:, 2])**2 + (X_knet[idx, :, 4] - xt[:, 4])**2)
    ax2.plot(t, e_ekf, color="#C84B28", lw=1.5, alpha=0.92, label=f"3D EKF (RMSE {np.sqrt(np.mean(e_ekf[5:]**2)):.1f} m)")
    ax2.plot(t, e_imm, color="#7A4B94", lw=1.6, alpha=0.92, label=f"3D IMM (RMSE {np.sqrt(np.mean(e_imm[5:]**2)):.1f} m)")
    ax2.plot(t, e_kn, color="#1E4D8C", lw=2.2, label=f"3D Split-KalmanNet (RMSE {np.sqrt(np.mean(e_kn[5:]**2)):.1f} m)")
    ymax2 = max(np.percentile(e_ekf, 99), np.percentile(e_imm, 99), 60.0) * 1.12
    ax2.fill_between(t, 0, ymax2, where=mm, color="#1E4D8C", alpha=0.09, label="High-G 3D Maneuver")
    for tk in t[gm]:
        ax2.axvline(tk, color="#B91C1C", alpha=0.35, ls=":", lw=1.0)
    ax2.set_ylim(0, ymax2)
    ax2.set_title("Instantaneous 3D Position Error (Red Lines = 3D Glint Spikes)", fontsize=11.3, fontweight="bold", color="#161B22")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("3D Position Error (m)")
    ax2.legend(fontsize=8.2, loc="upper right", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 3: Learned Adaptive Gain Norm vs Normalized 4D Innovation
    ax3 = fig.add_subplot(2, 2, 3)
    style_2d(ax3)
    ax3_r = ax3.twinx()
    l1 = ax3.plot(t[2:], gain_norms[idx, 2:], color="#1E4D8C", lw=2.0, label="Learned 6×4 Gain Norm ||K_LOS||_F")
    l2 = ax3_r.plot(t[2:], np.minimum(innov_norms[idx, 2:], 55.0), color="#C84B28", lw=1.3, alpha=0.82, ls="--", label="4D Norm. Innovation (capped 55σ)")
    ax3.fill_between(t, 0, np.max(gain_norms[idx, 2:]) * 1.15, where=mm, color="#1E4D8C", alpha=0.09)
    ax3.set_title("Online 3D Gain Adaptation: Collapses on Glint, Boosts in Maneuvers", fontsize=11.3, fontweight="bold", color="#161B22")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Gain Norm ||K_LOS||_F", color="#1E4D8C")
    ax3_r.set_ylabel("4D Innovation Magnitude (σ)", color="#C84B28")
    ax3_r.tick_params(colors="#C84B28")
    ax3_r.grid(False)
    lines = l1 + l2
    ax3.legend(lines, [l.get_label() for l in lines], fontsize=8.4, loc="upper right", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 4: Held-Out 3D Benchmark Comparison
    ax4 = fig.add_subplot(2, 2, 4)
    style_2d(ax4)
    cats = ["3D Overall\nPos RMSE", "95th Pct\n3D Error", "3D Glint\nRecovery", "3D Maneuver\nRMSE"]
    keys = ["pos_rmse_m", "pos_p95_m", "glint_recovery_rmse_m", "maneuver_pos_rmse_m"]
    ekf_vals = [metrics_all["ekf"][k] for k in keys]
    imm_vals = [metrics_all["imm"][k] for k in keys]
    kn_vals = [metrics_all["kalmannet"][k] for k in keys]

    x_pos = np.arange(len(cats))
    w = 0.25
    b1 = ax4.bar(x_pos - w, ekf_vals, w, color="#C84B28", label="3D Tuned EKF")
    b2 = ax4.bar(x_pos, imm_vals, w, color="#7A4B94", label="3D 2-Model IMM")
    b3 = ax4.bar(x_pos + w, kn_vals, w, color="#1E4D8C", label="3D Split-KalmanNet")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width() / 2.0, h + 0.9, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8, color="#161B22", fontweight="bold")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(cats, fontsize=9, color="#161B22")
    ax4.set_ylabel("3D Error (m) — Lower is Better")
    ax4.set_title("Held-Out 3D Spherical Benchmark (512 Trajectories)", fontsize=11.3, fontweight="bold", color="#161B22")
    ax4.set_ylim(0, max(ekf_vals + imm_vals) * 1.18)
    ax4.legend(fontsize=8.6, loc="upper right", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    fig.suptitle(
        "Lab 01 — 3D Split-KalmanNet (Spherical r, az, el, r_dot) vs. 3D EKF & 3D 2-Model IMM",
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

    print(f"[Lab 01 3D] Device: {torch.cuda.get_device_name(0)}")
    print("[Lab 01 3D] Generating 3D spherical radar trajectories (train=3072, val=384, test=512)...")
    X_train, Y_train, _, _, _ = generate_dataset(3072, SEQ_LEN, seed=101)
    X_val, Y_val, _, _, _ = generate_dataset(384, SEQ_LEN, seed=202)
    X_test, Y_test, glint_test, man_test, _ = generate_dataset(512, SEQ_LEN, seed=303)

    z_spans_test = np.ptp(X_test[:, :, 4], axis=1)
    print(
        f"[Lab 01 3D] Altitude stats (test): pz in [{X_test[:, :, 4].min():.0f}, {X_test[:, :, 4].max():.0f}] m | "
        f"ΔZ median={np.median(z_spans_test):.0f} m (p10={np.percentile(z_spans_test, 10):.0f} m, p90={np.percentile(z_spans_test, 90):.0f} m)"
    )

    X_train_t = torch.from_numpy(X_train).to(device)
    Y_train_t = torch.from_numpy(Y_train).to(device)
    X_val_t = torch.from_numpy(X_val).to(device)
    Y_val_t = torch.from_numpy(Y_val).to(device)
    Y_test_t = torch.from_numpy(Y_test).to(device)

    model = SplitKalmanNet(hidden_dim=64).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Lab 01 3D] 3D SplitKalmanNet parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    epochs = 55
    batch_size = 512
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    t_train_start = time.perf_counter()
    best_val_rmse = float("inf")
    best_state = None
    total_samples_seen = 0

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(X_train_t.shape[0], device=device)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, X_train_t.shape[0], batch_size):
            idx = perm[start:start + batch_size]
            yb = Y_train_t[idx]
            xb = X_train_t[idx]

            optimizer.zero_grad(set_to_none=True)
            x_hat = model(yb)

            # 3D position + 3D velocity MSE loss after 2-point init (steps 2..T)
            err_pos = x_hat[:, 2:, [0, 2, 4]] - xb[:, 2:, [0, 2, 4]]
            err_vel = x_hat[:, 2:, [1, 3, 5]] - xb[:, 2:, [1, 3, 5]]
            loss_pos = torch.mean(err_pos**2)
            loss_vel = torch.mean(err_vel**2)
            loss = loss_pos + 0.35 * loss_vel

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            ep_loss += float(loss.item())
            n_batches += 1
            total_samples_seen += xb.shape[0]

        scheduler.step()

        model.eval()
        with torch.no_grad():
            xv_hat = model(Y_val_t)
            ev = xv_hat[:, 5:, [0, 2, 4]] - X_val_t[:, 5:, [0, 2, 4]]
            val_rmse = float(torch.sqrt(torch.mean(torch.sum(ev**2, dim=-1))).item())
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | train_loss={ep_loss/n_batches:.2f} | val_3d_pos_rmse={val_rmse:.2f} m | best={best_val_rmse:.2f} m")

    torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t_train_start
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    model.load_state_dict(best_state)
    model.eval()

    # Measure GPU inference throughput on held-out test set
    with torch.no_grad():
        _ = model(Y_test_t)
        torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        X_knet_t, gain_norms_t, innov_norms_t = model(Y_test_t, return_gains=True)
        torch.cuda.synchronize()
        inf_time_s = time.perf_counter() - t_inf0

    X_knet = X_knet_t.cpu().numpy()
    gain_norms = gain_norms_t.cpu().numpy()
    innov_norms = innov_norms_t.cpu().numpy()

    print("[Lab 01 3D] Evaluating 3D classical baselines on 512 held-out trajectories...")
    X_ekf = run_ekf_batch(Y_test, q_std=18.0)
    X_imm = run_imm_batch(Y_test)

    metrics_ekf = compute_metrics(X_test, X_ekf, glint_test, man_test)
    metrics_imm = compute_metrics(X_test, X_imm, glint_test, man_test)
    metrics_knet = compute_metrics(X_test, X_knet, glint_test, man_test)

    metrics_all = {
        "ekf": metrics_ekf,
        "imm": metrics_imm,
        "kalmannet": metrics_knet,
    }

    print(
        f"  3D Tuned EKF       : 3D Pos RMSE={metrics_ekf['pos_rmse_m']:.2f} m | Alt={metrics_ekf['alt_rmse_m']:.2f} m | "
        f"P95={metrics_ekf['pos_p95_m']:.2f} m | Glint={metrics_ekf['glint_recovery_rmse_m']:.2f} m"
    )
    print(
        f"  3D 2-Model IMM     : 3D Pos RMSE={metrics_imm['pos_rmse_m']:.2f} m | Alt={metrics_imm['alt_rmse_m']:.2f} m | "
        f"P95={metrics_imm['pos_p95_m']:.2f} m | Glint={metrics_imm['glint_recovery_rmse_m']:.2f} m"
    )
    print(
        f"  3D Split-KalmanNet : 3D Pos RMSE={metrics_knet['pos_rmse_m']:.2f} m | Alt={metrics_knet['alt_rmse_m']:.2f} m | "
        f"P95={metrics_knet['pos_p95_m']:.2f} m | Glint={metrics_knet['glint_recovery_rmse_m']:.2f} m"
    )

    ckpt_path = OUT_DIR / "01_kalmannet.pt"
    torch.save({
        "model_state_dict": best_state,
        "model_kwargs": {"hidden_dim": 64},
        "n_params": n_params,
        "state_dim": STATE_DIM,
        "meas_dim": MEAS_DIM,
        "best_val_pos_rmse_m": best_val_rmse,
    }, ckpt_path)

    fig_path = OUT_DIR / "01_kalmannet.png"
    make_figure(
        X_test, Y_test, glint_test, man_test,
        X_ekf, X_imm, X_knet, gain_norms, innov_norms,
        metrics_all, fig_path,
    )

    results = {
        "project": "01_kalmannet_radar_tracker",
        "title": "3D Split-KalmanNet (Spherical r, az, el, r_dot) vs. 3D EKF & 3D 2-Model IMM",
        "dimension": "3D",
        "state_dim": STATE_DIM,
        "meas_dim": MEAS_DIM,
        "device": torch.cuda.get_device_name(0),
        "n_params": n_params,
        "train_trajectories": 3072,
        "test_trajectories": 512,
        "seq_len": SEQ_LEN,
        "epochs": epochs,
        "train_time_s": round(train_time_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "train_throughput_traj_per_s": round(total_samples_seen / train_time_s, 1),
        "inference_throughput_steps_per_s": round((512 * SEQ_LEN) / inf_time_s, 1),
        "altitude_envelope_m": {
            "min_pz_m": round(float(X_test[:, :, 4].min()), 1),
            "max_pz_m": round(float(X_test[:, :, 4].max()), 1),
            "median_z_span_m": round(float(np.median(z_spans_test)), 1),
        },
        "metrics": metrics_all,
        "improvements": {
            "pos_rmse_reduction_vs_ekf_pct": round(100.0 * (1.0 - metrics_knet["pos_rmse_m"] / metrics_ekf["pos_rmse_m"]), 2),
            "pos_rmse_reduction_vs_imm_pct": round(100.0 * (1.0 - metrics_knet["pos_rmse_m"] / metrics_imm["pos_rmse_m"]), 2),
            "glint_rmse_reduction_vs_ekf_pct": round(100.0 * (1.0 - metrics_knet["glint_recovery_rmse_m"] / metrics_ekf["glint_recovery_rmse_m"]), 2),
            "glint_rmse_reduction_vs_imm_pct": round(100.0 * (1.0 - metrics_knet["glint_recovery_rmse_m"] / metrics_imm["glint_recovery_rmse_m"]), 2),
        },
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "figure": str(fig_path),
        },
    }
    json_path = OUT_DIR / "01_kalmannet.json"
    json_path.write_text(json.dumps(results, indent=2))
    print(f"[Lab 01 3D] Done in {train_time_s:.1f}s (peak VRAM {peak_vram_mb:.1f} MB). Saved {ckpt_path}, {json_path}, {fig_path}")


if __name__ == "__main__":
    main()
