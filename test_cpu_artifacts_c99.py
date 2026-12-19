#!/usr/bin/env python3
"""CPU-only unit, artifact, and ISO C99 parity tests (zero PyTorch/CUDA imports).

Covers:
  - Always-on CPU unit tests for `gpu_lab.loader` and `prose_polisher.tech_voice_gate`
  - Non-CUDA artifact, interactive Plotly dashboard, and strict `gcc -std=c99 -Werror`
    0-LSB parity checks for the ZU1CG INT8 exports (Labs 02b, 05, 06) whenever local
    generated `out/` artifacts are present.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from gpu_lab.loader import load_script_module
from prose_polisher import tech_voice_gate as tvg

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"

NON_PT_ARTIFACTS = [
    "01_kalmannet.json",
    "01_kalmannet.png",
    "02_rdm_tbd.json",
    "02_rdm_tbd.png",
    "lab02b_distill_results.json",
    "02b_rdm_tbd_2p1d_distill.png",
    "zu1cg_tbd_2p1d/zu1cg_tbd_2p1d.h",
    "zu1cg_tbd_2p1d/zu1cg_tbd_2p1d_weights.h",
    "zu1cg_tbd_2p1d/zu1cg_tbd_2p1d.c",
    "zu1cg_tbd_2p1d/test_zu1cg_tbd_2p1d.c",
    "zu1cg_tbd_2p1d/test_vectors.h",
    "zu1cg_tbd_2p1d/hls_pragmas_tbd_2p1d.tcl",
    "zu1cg_tbd_2p1d/zu1cg_resource_budget.json",
    "03_gyro_tcn.json",
    "03_gyro_tcn.png",
    "04_ai_imu_eskf.json",
    "04_ai_imu_eskf.png",
    "05_zu1cg_gyro_tcn_int8.json",
    "05_zu1cg_gyro_tcn_int8.png",
    "zu1cg_gyro_tcn/zu1cg_gyro_tcn.h",
    "zu1cg_gyro_tcn/zu1cg_gyro_tcn.c",
    "zu1cg_gyro_tcn/zu1cg_gyro_tcn_weights.h",
    "zu1cg_gyro_tcn/test_c_streaming.c",
    "zu1cg_gyro_tcn/zu1cg_resource_budget.json",
    "06_zu1cg_split_kalmannet_int8.json",
    "06_zu1cg_split_kalmannet_int8.png",
    "zu1cg_split_kalmannet/zu1cg_split_kalmannet.h",
    "zu1cg_split_kalmannet/zu1cg_split_kalmannet.c",
    "zu1cg_split_kalmannet/zu1cg_split_kalmannet_weights.h",
    "zu1cg_split_kalmannet/test_vectors.h",
    "zu1cg_split_kalmannet/test_c_kalmannet.c",
    "zu1cg_split_kalmannet/zu1cg_resource_budget.json",
    "gpu_dsp_ml_dashboard.html",
    "dashboard_plot_data.json",
]

requires_out_dir = pytest.mark.skipif(
    not OUT_DIR.is_dir(),
    reason="Local generated out/ artifacts are not checked into git",
)


# -----------------------------------------------------------------------------
# Always-on CPU unit tests (run in GitHub Actions without out/ or CUDA)
# -----------------------------------------------------------------------------
def test_load_script_module_roundtrip_and_missing(tmp_path: Path) -> None:
    sample = tmp_path / "99_sample_mod.py"
    sample.write_text("VALUE = 42\n\ndef add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")

    mod = load_script_module("99_sample_mod", root=tmp_path, prefix="unit_test")
    assert mod.VALUE == 42
    assert mod.add(19, 23) == 42

    with pytest.raises((FileNotFoundError, ImportError)):
        load_script_module("00_does_not_exist", root=tmp_path, prefix="unit_test")


def test_tech_voice_gate_self_tests_and_violations() -> None:
    tvg._run_self_tests()

    score_empty, viols_empty = tvg.evaluate_prose("   ")
    assert score_empty == 0.0
    assert viols_empty == ["empty_output"]

    score_trunc, viols_trunc = tvg.evaluate_prose("Too short.", source="A longer original engineering sentence.")
    assert score_trunc == 0.0
    assert viols_trunc == ["truncated_output"]

    em_dash_text = "First clause — second clause — third clause — fourth clause keeps running cleanly."
    score_em, viols_em = tvg.evaluate_prose(em_dash_text)
    assert score_em < 1.0
    assert any(v.startswith("style:too_many_em_dashes") for v in viols_em)

    jargon_text = "The FPGA AXI4 DMA BRAM DSP48 LUT pipeline runs cleanly at nominal speed."
    score_jargon, viols_jargon = tvg.evaluate_prose(jargon_text)
    assert score_jargon < 1.0
    assert any(v.startswith("dense:jargon_chain_s1") for v in viols_jargon)

    # Unit scaling (1000 ms -> 1.0 s) is accepted as grounded, while ungrounded numbers fail.
    assert tvg.factual_number_violations("Latency was 1000 ms on the board.", "Latency was 1 s on the board.") == []
    inv = tvg.factual_number_violations("Latency was 25 ms.", "Latency was 812 ms.")
    assert "invented_number:812" in inv


def test_tech_voice_gate_lint_html_skips_tables_and_scripts(tmp_path: Path) -> None:
    html_file = tmp_path / "sample_report.html"
    html_file.write_text(
        """<!doctype html>
<html>
<head><style>p { color: red; }</style></head>
<body>
  <script>const msg = "It's not a bug, it's a paradigm shift";</script>
  <table><tr><td><p>1.2 3.4 5.6 7.8 9.0 (7.2 dps · 9-24 Hz · 2.2g)</p></td></tr></table>
  <p class="photo-credit">Credit: 12 34 56 78 90 archive photo credit text long enough to skip.</p>
  <p>The radar tracker fuses range and Doppler detections across consecutive scans to suppress clutter.</p>
  <p>It's not just a filter, it's a game-changer that seamlessly unlocks the power of radar tracking.</p>
</body>
</html>
""",
        encoding="utf-8",
    )
    passed, total = tvg.lint_html_file(html_file)
    assert total == 2
    assert passed == 1


# -----------------------------------------------------------------------------
# Local artifact & strict ISO C99 parity tests (zero PyTorch / zero CUDA)
# -----------------------------------------------------------------------------
@requires_out_dir
@pytest.mark.parametrize("rel", NON_PT_ARTIFACTS)
def test_non_checkpoint_artifacts_exist_and_nonempty(rel: str) -> None:
    p = OUT_DIR / rel
    assert p.exists(), f"Missing artifact: {p}"
    assert p.stat().st_size > 1024, f"Artifact unexpectedly small: {p}"


@requires_out_dir
def test_dashboard_is_interactive_plotly_with_parula_and_3d() -> None:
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

    pdata = json.loads((OUT_DIR / "dashboard_plot_data.json").read_text(encoding="utf-8"))
    llr = np.asarray(pdata["lab02"]["cnn_llr_db"], dtype=np.float64)
    bg = llr[llr < pdata["lab02"]["cnn_th_llr_db"]]
    assert float(np.std(bg)) > 5.0, f"Background noise floor looks flat! std={np.std(bg)}"
    assert pdata["lab04"]["has_z_variation"] is True
    assert pdata["lab01_06"]["has_z_variation"] is True
    assert pdata["lab01_06"]["z_span_m"] > 200.0


@requires_out_dir
def test_lab05_zu1cg_gyro_tcn_int8_export_and_c99_parity(tmp_path: Path) -> None:
    j = json.loads((OUT_DIR / "05_zu1cg_gyro_tcn_int8.json").read_text(encoding="utf-8"))
    m = j["metrics"]
    q = j["quantization_parity"]
    b = j["zu1cg_resource_budget"]

    assert j["seq_vs_ring_max_lsb"] == 0
    assert q["mae_dph"] < 0.25
    assert abs(q["rms_degradation_dph"]) < 0.15
    assert abs(q["adev_bi_degradation_dph"]) < 0.03
    assert m["int8"]["det_rms_dph"] < m["poly3"]["det_rms_dph"] * 0.25

    cfg = b["hls_configs"]["balanced_u16"]
    assert cfg["coexist_stage1_dsp_pct"] < 50.0
    assert cfg["coexist_stage1_bram_pct"] < 80.0
    assert cfg["coexist_stage1_lut_pct"] < 50.0
    assert cfg["latency_us_100mhz"] < 250.0

    exp_dir = OUT_DIR / "zu1cg_gyro_tcn"
    bin_path = tmp_path / "test_c_streaming_pytest"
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
    c_res = json.loads(run.stdout.strip())
    assert c_res["n_steps"] == 600
    assert c_res["mismatches"] == 0
    assert c_res["max_lsb_err"] == 0
    assert c_res["causality_past_diff_lsb"] == 0
    assert c_res["causality_future_diff_lsb"] > 0


@requires_out_dir
def test_lab06_zu1cg_split_kalmannet_int8_export_and_c99_parity(tmp_path: Path) -> None:
    j = json.loads((OUT_DIR / "06_zu1cg_split_kalmannet_int8.json").read_text(encoding="utf-8"))
    m = j["metrics"]
    q = j["quantization_parity"]
    b = j["zu1cg_resource_budget"]

    assert j["batch_vs_stream_max_lsb"]["h"] == 0
    assert j["batch_vs_stream_max_lsb"]["out"] == 0
    assert abs(q["pos_rmse_degradation_m"]) < 0.05
    assert abs(q["glint_rmse_degradation_m"]) < 0.05
    assert q["pos_diff_mae_m"] < 0.15
    assert q["gain_norm_mae"] < 0.01
    assert m["int8"]["pos_rmse_m"] < m["ekf"]["pos_rmse_m"] * 0.5
    assert m["int8"]["pos_rmse_m"] < m["imm"]["pos_rmse_m"] * 0.5
    assert m["int8"]["glint_recovery_rmse_m"] < m["ekf"]["glint_recovery_rmse_m"] * 0.5

    assert b["model_footprint"]["per_track_state_bytes"] == 256
    assert b["model_footprint"]["rom_compression_ratio"] > 3.0
    cfg16 = b["hls_configs"]["balanced_u16"]
    assert cfg16["coexist_stage2_radar_dsp_pct"] < 50.0
    assert cfg16["coexist_stage2_radar_bram_pct"] < 65.0
    assert cfg16["coexist_stage2_radar_lut_pct"] < 50.0
    assert cfg16["latency_us_100mhz"] < 100.0

    exp_dir = OUT_DIR / "zu1cg_split_kalmannet"
    c_src = (exp_dir / "zu1cg_split_kalmannet.c").read_text(encoding="utf-8")
    c_code = re.sub(r"/\*.*?\*/", "", c_src, flags=re.S)
    assert re.search(r"\b(float|double)\b", c_code) is None

    bin_path = tmp_path / "test_c_kalmannet_pytest"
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
    c_res = json.loads(run.stdout.strip())
    assert c_res["n_trajs"] >= 2
    assert c_res["n_dwells"] >= 240
    assert c_res["mismatches"] == 0
    assert c_res["max_lsb_err_h"] == 0
    assert c_res["max_lsb_err_out"] == 0
    assert c_res["state_bytes"] == 256


@requires_out_dir
def test_lab02b_zu1cg_tbd_2p1d_metrics_and_c99_parity(tmp_path: Path) -> None:
    j = json.loads((OUT_DIR / "lab02b_distill_results.json").read_text(encoding="utf-8"))
    m = j["metrics"]
    b = j["zu1cg_resource_budget"]
    fp = b["model_footprint"]

    assert fp["int8_weight_kb"] <= 150.0
    assert fp["total_int8_rom_kb"] <= 150.0
    assert fp["rom_pct_of_zu1cg_bram36"] < 20.0
    assert fp["param_compression_ratio"] > 15.0
    assert fp["mac_reduction_ratio"] > 10.0

    assert m["low_snr_gain_retention_fp32"] > 0.90
    assert m["low_snr_gain_retention_int8"] > 0.90
    assert m["mixed_gain_retention_int8"] > 0.90
    assert m["roc_auc"]["student_int8"] > m["roc_auc"]["cfar"] + 0.04
    assert m["masking_recovery"]["student_int8"] > 0.90

    sc = m["showcase"]
    llr = np.asarray(sc["student_int8_llr_db"], dtype=np.float64)
    bg = llr[llr < sc["student_int8_th_llr_db"]]
    assert float(np.std(bg)) > 5.0, f"Student INT8 background noise floor looks flat! std={np.std(bg)}"

    exp_dir = OUT_DIR / "zu1cg_tbd_2p1d"
    c_src = (exp_dir / "zu1cg_tbd_2p1d.c").read_text(encoding="utf-8")
    c_code = re.sub(r"/\*.*?\*/", "", c_src, flags=re.S)
    assert re.search(r"\b(float|double)\b", c_code) is None

    bin_path = tmp_path / "test_zu1cg_tbd_2p1d_pytest"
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
    c_res = json.loads(run.stdout.strip())
    assert c_res["n_stacks"] >= 3
    assert c_res["total_bins"] == c_res["n_stacks"] * 64 * 64
    assert c_res["mismatches"] == 0
    assert c_res["max_lsb_err"] == 0
