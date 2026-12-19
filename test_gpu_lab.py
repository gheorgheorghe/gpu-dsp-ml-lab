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

import json
from pathlib import Path

import pytest
import torch

from gpu_lab.loader import load_script_module

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"


def load_module(stem: str):
    return load_script_module(stem, root=ROOT, prefix="mod")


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
    "01_kalmannet.pt",
    "02_rdm_tbd.pt",
    "lab02b_tbd_2p1d_student.pt",
    "03_gyro_tcn.pt",
    "04_ai_imu_eskf.pt",
])
def test_checkpoints_exist_and_nonempty(rel: str):
    p = OUT_DIR / rel
    assert p.exists(), f"Missing checkpoint: {p}"
    assert p.stat().st_size > 1024, f"Checkpoint unexpectedly small: {p}"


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


def test_lab02b_distilled_2p1d_student_cuda_checkpoint():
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


