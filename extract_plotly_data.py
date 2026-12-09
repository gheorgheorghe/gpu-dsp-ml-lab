#!/usr/bin/env python3
"""
Extract compact, physically-calibrated interactive Plotly data payloads from all
4 RTX-5070 checkpoints and both ZUBoard 1CG INT8/Q6.10 exports into
`out/dashboard_plot_data.json`.

Conventions:
  - RDMs use physical Range (km) and Doppler (kHz) axes (fc=15 GHz, B=1 MHz, PRF=16 kHz)
    and continuous dB / Log-Likelihood Ratio (LLR in dB) surfaces so the clutter/noise
    floor is always visible (never a blank linear-[0,1] probability background).
  - Trajectories include explicit (x, y, z) coordinates for 3D Plotly (`scatter3d`);
    both 3D spherical radar trajectories (Labs 01 & 06) and 3D AI-IMU trajectories (Lab 04)
    include real altitude Z variation (`has_z_variation=True`, defaulting to 3D Isometric view
    with one-click Bird's-Eye XY toggle).
"""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"

# Physical Ku-band radar parameters for Lab 02 64x64 RDM axes
RADAR_FC_GHZ = 15.0
RADAR_BW_MHZ = 1.0          # dR = c / (2*B) = 150 m = 0.15 km
RADAR_DR_KM = 0.15
RADAR_R0_KM = 0.50          # 0.50 .. 9.95 km across 64 range bins
RADAR_PRF_KHZ = 16.0        # df = PRF / 64 = 0.25 kHz -> [-8.0, +7.75] kHz


def load_mod(stem: str):
    path = ROOT / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"m_{stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rlist(arr, dec: int = 3):
    return np.round(np.asarray(arr, dtype=np.float64), dec).tolist()


def extract_lab01_and_lab06(device: torch.device):
    m01 = load_mod("01_kalmannet_radar_tracker")
    m06 = load_mod("export_kalmannet_zu1cg")

    ckpt = torch.load(OUT_DIR / "01_kalmannet.pt", map_location=device, weights_only=True)
    model = m01.SplitKalmanNet(**ckpt["model_kwargs"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    X_test, Y_test, glint_test, man_test, _ = m01.generate_dataset(16, seed=9999)
    # Pick a high-drama 3D climbing/diving trajectory with multiple glints & strong turns
    glint_counts = glint_test.sum(axis=1)
    z_spans = np.ptp(X_test[:, :, 4], axis=1)
    idx = int(np.argmax(glint_counts * (z_spans >= 400.0) + 0.002 * z_spans))

    X_ekf = m01.run_ekf_batch(Y_test[idx:idx + 1])[0]
    X_imm = m01.run_imm_batch(Y_test[idx:idx + 1])[0]
    with torch.no_grad():
        x_knet_t, g_norm_t, i_norm_t = model(
            torch.from_numpy(Y_test[idx:idx + 1]).to(device), return_gains=True
        )
    X_fp32 = x_knet_t[0].cpu().numpy()
    g_norm = g_norm_t[0].cpu().numpy()
    i_norm = i_norm_t[0].cpu().numpy()

    # INT8 fixed-point trajectories on exact same measurements (batch-vectorized!)
    q = m06.quantize_split_kalmannet(ckpt["model_state_dict"])
    int8_res = m06.run_int8_tracker_batch(Y_test, q, m01)
    X_int8_16 = int8_res["X_hat"]
    X_int8 = X_int8_16[idx]

    # Collect INT8-vs-FP32 per-dwell 3D position residual histogram across 16 trajectories (1888 dwells)
    with torch.no_grad():
        X_fp32_16 = model(torch.from_numpy(Y_test).to(device)).cpu().numpy()
    pos_deltas = np.sqrt(
        (X_int8_16[:, 2:, 0] - X_fp32_16[:, 2:, 0]) ** 2
        + (X_int8_16[:, 2:, 2] - X_fp32_16[:, 2:, 2]) ** 2
        + (X_int8_16[:, 2:, 4] - X_fp32_16[:, 2:, 4]) ** 2
    ).ravel()
    hist_cnt, hist_edges = np.histogram(pos_deltas, bins=45, range=(0.0, float(np.percentile(pos_deltas, 99.5))))
    hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])

    X_true = X_test[idx]
    Y_i = Y_test[idx]
    mp = m01.spherical_to_cart_np(Y_i)
    gmask = glint_test[idx]
    mmask = man_test[idx]
    t = np.arange(len(X_true)) * m01.DT
    z_span = float(np.ptp(X_true[:, 4]))

    def pos_err(est):
        return np.sqrt(
            (est[:, 0] - X_true[:, 0]) ** 2
            + (est[:, 2] - X_true[:, 2]) ** 2
            + (est[:, 4] - X_true[:, 4]) ** 2
        )

    lab01_data = {
        "has_z_variation": z_span > 1.0,
        "z_span_m": round(z_span, 1),
        "t_s": rlist(t, 2),
        "true_xyz": [rlist(X_true[:, 0], 2), rlist(X_true[:, 2], 2), rlist(X_true[:, 4], 2)],
        "ekf_xyz": [rlist(X_ekf[:, 0], 2), rlist(X_ekf[:, 2], 2), rlist(X_ekf[:, 4], 2)],
        "imm_xyz": [rlist(X_imm[:, 0], 2), rlist(X_imm[:, 2], 2), rlist(X_imm[:, 4], 2)],
        "fp32_xyz": [rlist(X_fp32[:, 0], 2), rlist(X_fp32[:, 2], 2), rlist(X_fp32[:, 4], 2)],
        "int8_xyz": [rlist(X_int8[:, 0], 2), rlist(X_int8[:, 2], 2), rlist(X_int8[:, 4], 2)],
        "meas_nom_xyz": [
            rlist(mp[~gmask, 0], 2),
            rlist(mp[~gmask, 1], 2),
            rlist(mp[~gmask, 2], 2),
        ],
        "meas_glint_xyz": [
            rlist(mp[gmask, 0], 2),
            rlist(mp[gmask, 1], 2),
            rlist(mp[gmask, 2], 2),
        ],
        "err_ekf_m": rlist(pos_err(X_ekf), 2),
        "err_imm_m": rlist(pos_err(X_imm), 2),
        "err_fp32_m": rlist(pos_err(X_fp32), 2),
        "err_int8_m": rlist(pos_err(X_int8), 2),
        "glint_t_s": rlist(t[gmask], 2),
        "maneuver_mask": [bool(v) for v in mmask],
        "gain_norm": rlist(g_norm, 3),
        "innov_norm": rlist(i_norm, 3),
        "int8_pos_delta_hist": {
            "centers_m": rlist(hist_centers, 4),
            "counts": [int(c) for c in hist_cnt],
        },
    }
    return lab01_data


def extract_lab02(device: torch.device):
    m02 = load_mod("02_radar_rdm_tbd_3dcnn")
    ckpt = torch.load(OUT_DIR / "02_rdm_tbd.pt", map_location=device, weights_only=True)
    model = m02.SpatioTemporalTBDNet(**ckpt["model_kwargs"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    j02 = json.loads((OUT_DIR / "02_rdm_tbd.json").read_text())

    th_cfar = float(j02["metrics"]["th_cfar_1e4"])
    th_cnn = float(j02["metrics"]["th_cnn_1e4"])

    gen = torch.Generator(device=device).manual_seed(202602)
    np_rng = np.random.default_rng(202602)
    pwr, _, meta = m02.generate_rdm_batch_gpu(4, device, mode="showcase", generator=gen, np_rng=np_rng)
    with torch.no_grad():
        cfar_ratio = m02.ca_cfar_2d_ratio(pwr[:, :, -1])[:, 0].cpu().numpy()[0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cnn_logit = model(m02.preprocess_rdm_for_cnn(pwr))[:, 0].float().cpu().numpy()[0]

    rdm_last_db = 10.0 * np.log10(np.maximum(pwr[0, 0, -1].cpu().numpy(), 1e-6))
    cfar_db = 10.0 * np.log10(np.maximum(cfar_ratio, 1e-6))
    # Continuous Log-Likelihood Ratio in dB: 10*log10(p/(1-p)) = (10/ln 10) * logit
    # Keeps the full background clutter/noise floor visible instead of collapsing to 0!
    cnn_llr_db = cnn_logit * (10.0 / math.log(10.0))
    cnn_prob = 1.0 / (1.0 + np.exp(-np.clip(cnn_logit, -30.0, 30.0)))

    H, W = rdm_last_db.shape
    range_km = RADAR_R0_KM + np.arange(H) * RADAR_DR_KM
    doppler_khz = (np.arange(W) - W / 2.0) * (RADAR_PRF_KHZ / W)

    # Detections outside zero-Doppler clutter notch
    valid = np.ones((H, W), dtype=np.bool_)
    valid[:, 28:37] = False
    cfar_det = np.argwhere((cfar_ratio >= th_cfar) & valid)
    cnn_det = np.argwhere((cnn_logit >= th_cnn) & valid)

    m0 = meta[0]
    weak_set = {(wr, wd) for (wr, wd, _) in m0["weak_masked"]}
    targets = []
    for (ri, di, snr) in m0["targets"]:
        targets.append({
            "range_km": round(float(range_km[ri]), 3),
            "doppler_khz": round(float(doppler_khz[di]), 3),
            "snr_db": round(float(snr), 1),
            "masked_weak": (ri, di) in weak_set,
        })

    return {
        "radar_params": {
            "fc_ghz": RADAR_FC_GHZ,
            "bw_mhz": RADAR_BW_MHZ,
            "dr_m": int(RADAR_DR_KM * 1000),
            "prf_khz": RADAR_PRF_KHZ,
            "df_khz": round(RADAR_PRF_KHZ / W, 3),
        },
        "range_km": rlist(range_km, 3),
        "doppler_khz": rlist(doppler_khz, 3),
        "rdm_last_db": rlist(np.clip(rdm_last_db, -10.0, 26.0), 2),
        "cnn_llr_db": rlist(cnn_llr_db, 2),
        "cnn_llr_zmin": round(float(np.percentile(cnn_llr_db, 2)), 1),
        "cnn_llr_zmax": round(min(float(np.max(cnn_llr_db)), 28.0), 1),
        "cnn_th_llr_db": round(th_cnn * (10.0 / math.log(10.0)), 2),
        "cfar_db": rlist(np.clip(cfar_db, -8.0, 22.0), 2),
        "cfar_th_db": round(10.0 * math.log10(max(th_cfar, 1e-6)), 2),
        "cnn_prob": rlist(cnn_prob, 4),
        "targets": targets,
        "cfar_det_khz": rlist(doppler_khz[cfar_det[:, 1]], 3) if len(cfar_det) else [],
        "cfar_det_km": rlist(range_km[cfar_det[:, 0]], 3) if len(cfar_det) else [],
        "cnn_det_khz": rlist(doppler_khz[cnn_det[:, 1]], 3) if len(cnn_det) else [],
        "cnn_det_km": rlist(range_km[cnn_det[:, 0]], 3) if len(cnn_det) else [],
    }


def extract_lab03_and_lab05(device: torch.device):
    m03 = load_mod("03_gyro_thermal_hysteresis_tcn")
    m05 = load_mod("export_gyro_tcn_zu1cg")

    ckpt = torch.load(OUT_DIR / "03_gyro_tcn.pt", map_location="cpu", weights_only=True)
    bias_scale = float(ckpt["bias_scale_dph"])
    poly3_coeffs = np.asarray(ckpt["poly3_coeffs"], dtype=np.float64)

    model = m03.CausalGyroTCN(**ckpt["model_kwargs"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    q = m05.quantize_gyro_tcn(ckpt["model_state_dict"])

    rng = np.random.default_rng(20260331)
    n_eval = 12
    runs = [
        m03.simulate_gyro_run(rng, dynamic=False, profile_type="showcase_loop" if i == 0 else "random")
        for i in range(n_eval)
    ]
    feats = np.stack([m03.extract_causal_features(r["T"], r["omega_meas"]) for r in runs], axis=0)
    with torch.no_grad():
        pred_fp32 = model(torch.from_numpy(feats).to(device)).squeeze(1).cpu().numpy() * bias_scale
    pred_int8 = np.stack([m05.run_quantized_seq(feats[i], q) for i in range(n_eval)], axis=0) * (bias_scale / m05.ACT_SCALE)
    pred_poly = np.stack([m03.apply_poly3(r["T"], poly3_coeffs) for r in runs], axis=0)

    # Overlapping ADEV across the 12 cycles
    adev_raw, adev_poly, adev_fp32, adev_int8, adev_nf = [], [], [], [], []
    taus = None
    for i, r in enumerate(runs):
        bt = r["bias_total"].astype(np.float64)
        taus, a0 = m03.overlapping_allan_deviation(bt)
        _, a1 = m03.overlapping_allan_deviation(bt - pred_poly[i])
        _, a2 = m03.overlapping_allan_deviation(bt - pred_fp32[i])
        _, a3 = m03.overlapping_allan_deviation(bt - pred_int8[i])
        _, an = m03.overlapping_allan_deviation(r["noise_only"].astype(np.float64))
        adev_raw.append(a0)
        adev_poly.append(a1)
        adev_fp32.append(a2)
        adev_int8.append(a3)
        adev_nf.append(an)

    # Quantization residual histogram across all 12 cycles (72,000 samples)
    q_delta = (pred_int8 - pred_fp32).ravel()
    q_lim = float(np.percentile(np.abs(q_delta), 99.6))
    h_cnt, h_edges = np.histogram(q_delta, bins=55, range=(-q_lim, q_lim))
    h_centers = 0.5 * (h_edges[:-1] + h_edges[1:])

    # Downsample showcase 6000 -> 600 points (every 10 samples = 2 s) for ultra-snappy Plotly rendering
    ds = slice(0, m03.SEQ_LEN, 10)
    t_min = (np.arange(m03.SEQ_LEN) * m03.DT / 60.0)[ds]
    s0 = int(90 * m03.FS) // 10  # skip first 90s turn-on soak for pure hysteresis loop

    r0 = runs[0]
    b_true = r0["bias_det"][ds]
    b_poly = pred_poly[0][ds]
    b_fp32 = pred_fp32[0][ds]
    b_int8 = pred_int8[0][ds]
    T_ds = r0["T"][ds]

    return {
        "t_min": rlist(t_min, 3),
        "T_degC": rlist(T_ds, 2),
        "bias_true_dph": rlist(b_true, 2),
        "bias_poly3_dph": rlist(b_poly, 2),
        "bias_fp32_dph": rlist(b_fp32, 2),
        "bias_int8_dph": rlist(b_int8, 2),
        "hyst_start_idx": s0,
        "adev": {
            "taus_s": rlist(taus, 3),
            "raw": rlist(np.mean(adev_raw, axis=0), 4),
            "poly3": rlist(np.mean(adev_poly, axis=0), 4),
            "fp32": rlist(np.mean(adev_fp32, axis=0), 4),
            "int8": rlist(np.mean(adev_int8, axis=0), 4),
            "noise_floor": rlist(np.mean(adev_nf, axis=0), 4),
        },
        "int8_delta_hist": {
            "centers_dph": rlist(h_centers, 4),
            "counts": [int(c) for c in h_cnt],
        },
    }


def extract_lab04(device: torch.device):
    m04 = load_mod("04_ai_imu_adaptive_eskf")
    ckpt = torch.load(OUT_DIR / "04_ai_imu_eskf.pt", map_location=device, weights_only=True)
    model = m04.AIIMUAdapterNet(**ckpt["model_kwargs"]).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])

    rng = np.random.default_rng(20260401)
    # Pick a trajectory with prominent 3D Z variation & clean outage comparison
    best = None
    for _ in range(4):
        traj = m04.simulate_3d_trajectory(rng)
        res_fix = m04.run_so3_eskf(traj, adaptive=False, ai_preds=None)
        preds = m04.predict_ai_imu_for_traj(model, traj, device)
        res_ai = m04.run_so3_eskf(traj, adaptive=True, ai_preds=preds)
        z_span = float(np.ptp(traj["p_true"][:, 2]))
        score = res_fix["metrics"]["outage_pos_rmse_m"] - res_ai["metrics"]["outage_pos_rmse_m"] + 0.1 * z_span
        if best is None or score > best[0]:
            best = (score, traj, res_fix, res_ai, preds)

    assert best is not None
    _, traj, res_fix, res_ai, preds = best
    # Downsample 7000 steps (100 Hz) -> 700 points (10 Hz); preds are at 20 Hz (1400 pts -> stride 2 -> 700 pts)
    ds = slice(0, len(traj["t"]), 10)
    ds_p = slice(0, len(preds["q_acc_mult"]), 2)
    t = traj["t"][ds]
    p_true = traj["p_true"][ds]
    p_fix = res_fix["p_est"][ds]
    p_ai = res_ai["p_est"][ds]
    out_mask = (t >= m04.OUTAGE_START) & (t <= m04.OUTAGE_END)

    z_span = float(np.ptp(p_true[:, 2]))
    return {
        "has_z_variation": z_span > 1.0,
        "z_span_m": round(z_span, 2),
        "t_s": rlist(t, 2),
        "outage_start_s": m04.OUTAGE_START,
        "outage_end_s": m04.OUTAGE_END,
        "true_xyz": [rlist(p_true[:, 0], 2), rlist(p_true[:, 1], 2), rlist(p_true[:, 2], 2)],
        "fixed_xyz": [rlist(p_fix[:, 0], 2), rlist(p_fix[:, 1], 2), rlist(p_fix[:, 2], 2)],
        "ai_xyz": [rlist(p_ai[:, 0], 2), rlist(p_ai[:, 1], 2), rlist(p_ai[:, 2], 2)],
        "outage_true_xyz": [
            rlist(p_true[out_mask, 0], 2),
            rlist(p_true[out_mask, 1], 2),
            rlist(p_true[out_mask, 2], 2),
        ],
        "pos_err_fixed_m": rlist(res_fix["pos_err"][ds], 2),
        "pos_err_ai_m": rlist(res_ai["pos_err"][ds], 2),
        "att_err_fixed_deg": rlist(res_fix["att_err_deg"][ds], 2),
        "att_err_ai_deg": rlist(res_ai["att_err_deg"][ds], 2),
        "nees15_fixed": rlist(np.clip(res_fix["nees_15"][ds], 0.0, 250.0), 2),
        "nees15_ai": rlist(np.clip(res_ai["nees_15"][ds], 0.0, 250.0), 2),
        "qa_scale": rlist(preds["q_acc_mult"][ds_p], 2),
        "rg_scale": rlist(preds["r_grav_mult"][ds_p], 2),
        "p_zupt": rlist(preds["p_zupt"][ds_p], 3),
        "zupt_true": [1 if v else 0 for v in traj["zupt_true"][ds]],
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Extract] Running fast checkpoint inference on {device}...")
    payload = {
        "lab01_06": extract_lab01_and_lab06(device),
        "lab02": extract_lab02(device),
        "lab03_05": extract_lab03_and_lab05(device),
        "lab04": extract_lab04(device),
    }
    out_path = OUT_DIR / "dashboard_plot_data.json"
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[Extract] Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"  Lab 01/06 3D Radar Z span: {payload['lab01_06']['z_span_m']} m (has_z_variation={payload['lab01_06']['has_z_variation']})")
    print(f"  Lab 02 LLR range: [{payload['lab02']['cnn_llr_zmin']}, {payload['lab02']['cnn_llr_zmax']}] dB (th={payload['lab02']['cnn_th_llr_db']} dB)")
    print(f"  Lab 04 Z span: {payload['lab04']['z_span_m']} m (has_z_variation={payload['lab04']['has_z_variation']})")


if __name__ == "__main__":
    main()
