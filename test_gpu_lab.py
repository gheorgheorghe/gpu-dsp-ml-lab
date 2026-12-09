#!/usr/bin/env python3
"""
Verification suite (`test_gpu_lab.py`) for the 4 GPU Physics-ML DSP projects.
Verifies:
  - CUDA availability & Blackwell RTX compute
  - All checkpoints, metric JSONs, figures, and standalone HTML dashboard exist
  - Saved `.pt` checkpoints load cleanly & execute finite CUDA forward passes
  - Exact mathematical causality of Lab 03 Causal Dilated TCN (zero future leakage)
  - Verified held-out benchmark superiority over classical baselines in all 4 labs
"""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"


def load_module(stem: str):
    path = ROOT / f"{stem}.py"
    spec = importlib.util.spec_from_file_location(f"mod_{stem}", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cuda_available_and_compute():
    assert torch.cuda.is_available(), "CUDA must be available"
    dev = torch.device("cuda")
    a = torch.randn(128, 128, device=dev)
    b = torch.randn(128, 128, device=dev)
    c = a @ b
    torch.cuda.synchronize()
    assert torch.isfinite(c).all()
    assert c.shape == (128, 128)


@pytest.mark.parametrize("rel", [
    "01_kalmannet.pt", "01_kalmannet.json", "01_kalmannet.png",
    "02_rdm_tbd.pt", "02_rdm_tbd.json", "02_rdm_tbd.png",
    "lab02b_tbd_2p1d_student.pt", "lab02b_distill_results.json", "02b_rdm_tbd_2p1d_distill.png",
    "zu1cg_tbd_2p1d/zu1cg_tbd_2p1d.h",
    "zu1cg_tbd_2p1d/zu1cg_tbd_2p1d_weights.h",
    "zu1cg_tbd_2p1d/zu1cg_tbd_2p1d.c",
    "zu1cg_tbd_2p1d/test_zu1cg_tbd_2p1d.c",
    "zu1cg_tbd_2p1d/test_vectors.h",
    "zu1cg_tbd_2p1d/hls_pragmas_tbd_2p1d.tcl",
    "zu1cg_tbd_2p1d/zu1cg_resource_budget.json",
    "03_gyro_tcn.pt", "03_gyro_tcn.json", "03_gyro_tcn.png",
    "04_ai_imu_eskf.pt", "04_ai_imu_eskf.json", "04_ai_imu_eskf.png",
    "05_zu1cg_gyro_tcn_int8.json", "05_zu1cg_gyro_tcn_int8.png",
    "zu1cg_gyro_tcn/zu1cg_gyro_tcn.h",
    "zu1cg_gyro_tcn/zu1cg_gyro_tcn.c",
    "zu1cg_gyro_tcn/zu1cg_gyro_tcn_weights.h",
    "zu1cg_gyro_tcn/test_c_streaming.c",
    "zu1cg_gyro_tcn/zu1cg_resource_budget.json",
    "06_zu1cg_split_kalmannet_int8.json", "06_zu1cg_split_kalmannet_int8.png",
    "zu1cg_split_kalmannet/zu1cg_split_kalmannet.h",
    "zu1cg_split_kalmannet/zu1cg_split_kalmannet.c",
    "zu1cg_split_kalmannet/zu1cg_split_kalmannet_weights.h",
    "zu1cg_split_kalmannet/test_vectors.h",
    "zu1cg_split_kalmannet/test_c_kalmannet.c",
    "zu1cg_split_kalmannet/zu1cg_resource_budget.json",
    "gpu_dsp_ml_dashboard.html",
    "dashboard_plot_data.json",
])
def test_artifacts_exist_and_nonempty(rel: str):
    p = OUT_DIR / rel
    assert p.exists(), f"Missing artifact: {p}"
    assert p.stat().st_size > 1024, f"Artifact unexpectedly small: {p}"


def test_dashboard_is_interactive_plotly_with_parula_and_3d():
    import numpy as np

    html = (OUT_DIR / "gpu_dsp_ml_dashboard.html").read_text(encoding="utf-8")
    assert "plotly-2.35.2.min.js" in html
    assert "const PARULA =" in html
    assert "Doppler Frequency (kHz)" in html
    assert "Range (km)" in html
    assert "type: 'scatter3d'" in html
    assert "CAM_BIRDS_EYE" in html
    assert "CAM_3D_ISO" in html
    assert "ZUBoard 1CG" in html
    assert "INT8/Q6.10 C99 + Vitis HLS" in html
    assert "Split-KalmanNet" in html
    for div_id in [
        "p1_traj", "p1_err", "p1_gain", "p1_bar",
        "p2_rdm", "p2_tbd", "p2_roc", "p2_snr",
        "p2b_llr", "p2b_roc", "p2b_snr", "p2b_fpga",
        "p3_ts", "p3_hyst", "p3_adev", "p3_bar",
        "p4_traj", "p4_err", "p4_scales", "p4_nees",
        "p5_ts", "p5_hist", "p5_adev", "p5_fpga",
        "p6_traj", "p6_hist", "p6_bar", "p6_fpga",
    ]:
        assert f'id="{div_id}"' in html, f"Missing Plotly container {div_id}"

    # Verify Lab 02 LLR surface preserves visible clutter/noise floor texture (not flat/blank)
    pdata = json.loads((OUT_DIR / "dashboard_plot_data.json").read_text(encoding="utf-8"))
    llr = np.asarray(pdata["lab02"]["cnn_llr_db"], dtype=np.float64)
    bg = llr[llr < pdata["lab02"]["cnn_th_llr_db"]]
    assert float(np.std(bg)) > 5.0, f"Background noise floor looks flat! std={np.std(bg)}"
    assert pdata["lab04"]["has_z_variation"] is True
    assert pdata["lab01_06"]["has_z_variation"] is True
    assert pdata["lab01_06"]["z_span_m"] > 200.0


def test_lab01_checkpoint_and_metrics():
    mod = load_module("01_kalmannet_radar_tracker")
    ckpt = torch.load(OUT_DIR / "01_kalmannet.pt", map_location="cuda", weights_only=True)
    model = mod.SplitKalmanNet(**ckpt["model_kwargs"]).cuda().eval()
    model.load_state_dict(ckpt["model_state_dict"])

    # Synthetic 3D spherical measurement batch (B=4, T=40, 4): [r, az, el, r_dot]
    y = torch.zeros(4, 40, 4, device="cuda")
    y[:, :, 0] = 2200.0 + torch.linspace(0.0, 200.0, 40, device="cuda")
    y[:, :, 1] = 0.5
    y[:, :, 2] = 0.35 + torch.linspace(0.0, 0.12, 40, device="cuda")
    y[:, :, 3] = 50.0
    with torch.no_grad():
        x_hat, g_norm, i_norm = model(y, return_gains=True)
    assert x_hat.shape == (4, 40, 6)
    assert g_norm.shape == (4, 40)
    assert i_norm.shape == (4, 40)
    assert torch.isfinite(x_hat).all()

    j = json.loads((OUT_DIR / "01_kalmannet.json").read_text())
    assert j["dimension"] == "3D"
    assert j["state_dim"] == 6
    assert j["meas_dim"] == 4
    m = j["metrics"]
    assert m["kalmannet"]["pos_rmse_m"] < m["ekf"]["pos_rmse_m"] * 0.4
    assert m["kalmannet"]["pos_rmse_m"] < m["imm"]["pos_rmse_m"] * 0.4
    assert m["kalmannet"]["glint_recovery_rmse_m"] < m["ekf"]["glint_recovery_rmse_m"] * 0.4
    assert m["kalmannet"]["pos_p95_m"] < m["imm"]["pos_p95_m"] * 0.4


def test_lab02_checkpoint_and_metrics():
    mod = load_module("02_radar_rdm_tbd_3dcnn")
    ckpt = torch.load(OUT_DIR / "02_rdm_tbd.pt", map_location="cuda", weights_only=True)
    model = mod.SpatioTemporalTBDNet(**ckpt["model_kwargs"]).cuda().eval()
    model.load_state_dict(ckpt["model_state_dict"])

    x = torch.randn(2, 1, 8, 64, 64, device="cuda")
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(x)
    assert out.shape == (2, 1, 64, 64)
    assert torch.isfinite(out.float()).all()

    j = json.loads((OUT_DIR / "02_rdm_tbd.json").read_text())
    m = j["metrics"]
    assert m["roc_auc_cnn"] > m["roc_auc_cfar"]
    assert m["pd_at_1e4_mixed_cnn"] > m["pd_at_1e4_mixed_cfar"] + 0.15
    assert m["pd_vs_snr_cnn"]["7"] > m["pd_vs_snr_cfar"]["7"] + 0.20
    assert m["masking_recovery_cnn"] > m["masking_recovery_cfar"] + 0.20


def test_lab03_checkpoint_causality_and_metrics():
    mod = load_module("03_gyro_thermal_hysteresis_tcn")
    ckpt = torch.load(OUT_DIR / "03_gyro_tcn.pt", map_location="cuda", weights_only=True)
    model = mod.CausalGyroTCN(**ckpt["model_kwargs"]).cuda().eval()
    model.load_state_dict(ckpt["model_state_dict"])

    # Strict causality test: perturbing t >= t_cut must produce EXACT 0.0 change for t < t_cut
    torch.manual_seed(0)
    x_a = torch.randn(2, 10, 1024, device="cuda")
    x_b = x_a.clone()
    t_cut = 512
    x_b[:, :, t_cut:] += 10.0
    with torch.no_grad():
        y_a = model(x_a)
        y_b = model(x_b)
    assert y_a.shape == (2, 1, 1024)
    assert torch.isfinite(y_a).all()
    max_past_diff = float((y_a[:, :, :t_cut] - y_b[:, :, :t_cut]).abs().max().item())
    assert max_past_diff == 0.0, f"TCN leaked future information! max_past_diff={max_past_diff}"
    # Confirm future outputs DO respond to the perturbation
    max_future_diff = float((y_a[:, :, t_cut:] - y_b[:, :, t_cut:]).abs().max().item())
    assert max_future_diff > 1e-4

    j = json.loads((OUT_DIR / "03_gyro_tcn.json").read_text())
    m = j["metrics"]
    assert j["causality_max_diff"] == 0.0
    assert m["tcn"]["det_rms_dph"] < m["poly3"]["det_rms_dph"] * 0.25
    assert m["tcn"]["adev_bi_dph"] < m["poly3"]["adev_bi_dph"] * 0.85
    assert m["tcn"]["adev_bi_dph"] < m["raw"]["adev_bi_dph"] * 0.70


def test_lab04_checkpoint_and_metrics():
    mod = load_module("04_ai_imu_adaptive_eskf")
    ckpt = torch.load(OUT_DIR / "04_ai_imu_eskf.pt", map_location="cuda", weights_only=True)
    model = mod.AIIMUAdapterNet(**ckpt["model_kwargs"]).cuda().eval()
    model.load_state_dict(ckpt["model_state_dict"])

    x = torch.randn(8, 8, 64, device="cuda")
    with torch.no_grad():
        out = model(x)
    assert out.shape == (8, 5)
    assert torch.isfinite(out).all()

    j = json.loads((OUT_DIR / "04_ai_imu_eskf.json").read_text())
    m = j["metrics"]
    assert m["ai_imu_eskf"]["outage_pos_rmse_m"] < m["fixed_eskf"]["outage_pos_rmse_m"] * 0.75
    assert m["ai_imu_eskf"]["att_rmse_deg"] < m["fixed_eskf"]["att_rmse_deg"] * 0.85
    # NEES closer to ideal 15.0 than fixed-covariance ESKF
    assert abs(m["ai_imu_eskf"]["mean_nees_15"] - 15.0) < abs(m["fixed_eskf"]["mean_nees_15"] - 15.0)


def test_lab05_zu1cg_gyro_tcn_int8_export_and_c99_parity():
    import subprocess

    j = json.loads((OUT_DIR / "05_zu1cg_gyro_tcn_int8.json").read_text())
    m = j["metrics"]
    q = j["quantization_parity"]
    b = j["zu1cg_resource_budget"]

    # Quantized INT8/Q6.10 accuracy & ADEV preservation vs GPU FP32
    assert j["seq_vs_ring_max_lsb"] == 0
    assert q["mae_dph"] < 0.25
    assert abs(q["rms_degradation_dph"]) < 0.15
    assert abs(q["adev_bi_degradation_dph"]) < 0.03
    assert m["int8"]["det_rms_dph"] < m["poly3"]["det_rms_dph"] * 0.25

    # XCZU1CG coexistence bounds (balanced U=16 + Stage 1 MEMS HIL v4)
    cfg = b["hls_configs"]["balanced_u16"]
    assert cfg["coexist_stage1_dsp_pct"] < 50.0
    assert cfg["coexist_stage1_bram_pct"] < 80.0
    assert cfg["coexist_stage1_lut_pct"] < 50.0
    assert cfg["latency_us_100mhz"] < 250.0

    # Re-compile and run the zero-dependency C99 streaming kernel live
    exp_dir = OUT_DIR / "zu1cg_gyro_tcn"
    bin_path = exp_dir / "test_c_streaming_pytest"
    subprocess.run(
        [
            "gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2",
            str(exp_dir / "zu1cg_gyro_tcn.c"),
            str(exp_dir / "test_c_streaming.c"),
            "-o", str(bin_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    run = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    bin_path.unlink(missing_ok=True)
    c_res = json.loads(run.stdout.strip())
    assert c_res["n_steps"] == 600
    assert c_res["mismatches"] == 0
    assert c_res["max_lsb_err"] == 0
    assert c_res["causality_past_diff_lsb"] == 0
    assert c_res["causality_future_diff_lsb"] > 0


def test_lab06_zu1cg_split_kalmannet_int8_export_and_c99_parity():
    import subprocess

    j = json.loads((OUT_DIR / "06_zu1cg_split_kalmannet_int8.json").read_text())
    m = j["metrics"]
    q = j["quantization_parity"]
    b = j["zu1cg_resource_budget"]

    # Batched vs single-track streaming exactness & INT8 accuracy preservation vs GPU FP32
    assert j["batch_vs_stream_max_lsb"]["h"] == 0
    assert j["batch_vs_stream_max_lsb"]["out"] == 0
    assert abs(q["pos_rmse_degradation_m"]) < 0.05
    assert abs(q["glint_rmse_degradation_m"]) < 0.05
    assert q["pos_diff_mae_m"] < 0.15
    assert q["gain_norm_mae"] < 0.01
    assert m["int8"]["pos_rmse_m"] < m["ekf"]["pos_rmse_m"] * 0.5
    assert m["int8"]["pos_rmse_m"] < m["imm"]["pos_rmse_m"] * 0.5
    assert m["int8"]["glint_recovery_rmse_m"] < m["ekf"]["glint_recovery_rmse_m"] * 0.5

    # XCZU1CG footprint & Stage 2 Radar coexistence bounds
    assert b["model_footprint"]["per_track_state_bytes"] == 256
    assert b["model_footprint"]["rom_compression_ratio"] > 3.0
    cfg16 = b["hls_configs"]["balanced_u16"]
    assert cfg16["coexist_stage2_radar_dsp_pct"] < 50.0
    assert cfg16["coexist_stage2_radar_bram_pct"] < 65.0
    assert cfg16["coexist_stage2_radar_lut_pct"] < 50.0
    assert cfg16["latency_us_100mhz"] < 100.0

    # Verify zero floating-point types in the C99 neural core executable code
    import re
    exp_dir = OUT_DIR / "zu1cg_split_kalmannet"
    c_src = (exp_dir / "zu1cg_split_kalmannet.c").read_text(encoding="utf-8")
    c_code = re.sub(r"/\*.*?\*/", "", c_src, flags=re.S)
    assert re.search(r"\b(float|double)\b", c_code) is None

    # Re-compile and run the zero-dependency C99 kernel live with strict -Werror
    bin_path = exp_dir / "test_c_kalmannet_pytest"
    subprocess.run(
        [
            "gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2",
            str(exp_dir / "zu1cg_split_kalmannet.c"),
            str(exp_dir / "test_c_kalmannet.c"),
            "-o", str(bin_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    run = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    bin_path.unlink(missing_ok=True)
    c_res = json.loads(run.stdout.strip())
    assert c_res["n_trajs"] >= 2
    assert c_res["n_dwells"] >= 240
    assert c_res["mismatches"] == 0
    assert c_res["max_lsb_err_h"] == 0
    assert c_res["max_lsb_err_out"] == 0
    assert c_res["state_bytes"] == 256


def test_lab02b_distilled_2p1d_student_and_c99_parity():
    import re
    import subprocess

    import numpy as np

    mod = load_module("02b_distill_tbd_2p1d_zu1cg")
    ckpt = torch.load(OUT_DIR / "lab02b_tbd_2p1d_student.pt", map_location="cuda", weights_only=True)
    assert ckpt["bn_folded"] is True
    model = mod.TBD2p1DStudent(**ckpt["model_kwargs"]).cuda().eval()
    model.load_state_dict(ckpt["model_state_dict"])

    # Verify zero BatchNorm layers at inference and finite CUDA forward pass
    bn_layers = [m for m in model.modules() if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm3d))]
    assert len(bn_layers) == 0, f"Student still contains BatchNorm layers: {bn_layers}"

    x = torch.randn(2, 1, 8, 64, 64, device="cuda")
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1, 64, 64)
    assert torch.isfinite(out).all()

    j = json.loads((OUT_DIR / "lab02b_distill_results.json").read_text(encoding="utf-8"))
    m = j["metrics"]
    b = j["zu1cg_resource_budget"]
    fp = b["model_footprint"]

    # Budget: strictly <= 150 KB INT8 ROM and fits comfortably inside XCZU1CG 486 KB BRAM36K
    assert fp["int8_weight_kb"] <= 150.0
    assert fp["total_int8_rom_kb"] <= 150.0
    assert fp["rom_pct_of_zu1cg_bram36"] < 20.0
    assert fp["param_compression_ratio"] > 15.0
    assert fp["mac_reduction_ratio"] > 10.0

    # Distilled student (FP32 and INT8) retains > 90% of teacher Pd gain over CA-CFAR at low SNR
    assert m["low_snr_gain_retention_fp32"] > 0.90
    assert m["low_snr_gain_retention_int8"] > 0.90
    assert m["mixed_gain_retention_int8"] > 0.90
    assert m["roc_auc"]["student_int8"] > m["roc_auc"]["cfar"] + 0.04
    assert m["masking_recovery"]["student_int8"] > 0.90

    # Verify continuous unclipped LLR surface has visible clutter/noise floor texture
    sc = m["showcase"]
    llr = np.asarray(sc["student_int8_llr_db"], dtype=np.float64)
    bg = llr[llr < sc["student_int8_th_llr_db"]]
    assert float(np.std(bg)) > 5.0, f"Student INT8 background noise floor looks flat! std={np.std(bg)}"

    # Verify zero floating-point types in the C99 neural core executable code
    exp_dir = OUT_DIR / "zu1cg_tbd_2p1d"
    c_src = (exp_dir / "zu1cg_tbd_2p1d.c").read_text(encoding="utf-8")
    c_code = re.sub(r"/\*.*?\*/", "", c_src, flags=re.S)
    assert re.search(r"\b(float|double)\b", c_code) is None

    # Re-compile with strict gcc -Werror (zero -lm!) and verify 0-LSB bit-exact parity
    bin_path = exp_dir / "test_zu1cg_tbd_2p1d_pytest"
    subprocess.run(
        [
            "gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2",
            str(exp_dir / "zu1cg_tbd_2p1d.c"),
            str(exp_dir / "test_zu1cg_tbd_2p1d.c"),
            "-o", str(bin_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    run = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    bin_path.unlink(missing_ok=True)
    c_res = json.loads(run.stdout.strip())
    assert c_res["n_stacks"] >= 3
    assert c_res["total_bins"] == c_res["n_stacks"] * 64 * 64
    assert c_res["mismatches"] == 0
    assert c_res["max_lsb_err"] == 0


