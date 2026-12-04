#!/usr/bin/env python3
"""
Build an interactive, Observatory Light Plotly HTML dashboard
(`out/gpu_dsp_ml_dashboard.html`) covering all 4 RTX-5070 Physics-ML labs
plus both ZUBoard 1CG (AMD XCZU1CG) INT8/Fixed-Point C99 + Vitis HLS exports.

Visualization Standards:
  - 24 native interactive Plotly.js charts (4 per section) with zoom, pan, hover,
    trace toggling, and embedded JSON data payloads (no CORS issues over file://).
  - Range-Doppler Maps (Lab 02) use physical Range (km) and Doppler (kHz) axes
    (fc=15 GHz, B=1 MHz, PRF=16 kHz), authentic MATLAB `parula` colorscale, and
    continuous Log-Likelihood Ratio (LLR in dB) + toggleable 2D CA-CFAR (dB)
    surfaces so the background clutter/noise floor is clearly visible.
  - Trajectories (Labs 01, 04, 06) render in 3D Plotly (`scatter3d`), defaulting
    to 3D Isometric view when Z varies (Labs 01, 04 & 06) and Bird's-Eye XY when
    planar, with one-click camera toggle buttons.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"


def load_json(name: str) -> dict:
    return json.loads((OUT_DIR / name).read_text(encoding="utf-8"))


def build_dashboard():
    j1 = load_json("01_kalmannet.json")
    j2 = load_json("02_rdm_tbd.json")
    j2b = load_json("lab02b_distill_results.json")
    j3 = load_json("03_gyro_tcn.json")
    j4 = load_json("04_ai_imu_eskf.json")
    j5 = load_json("05_zu1cg_gyro_tcn_int8.json")
    j6 = load_json("06_zu1cg_split_kalmannet_int8.json")
    pdata = load_json("dashboard_plot_data.json")

    total_train_s = j1["train_time_s"] + j2["train_time_s"] + j3["train_time_s"] + j4["train_time_s"] + j2b["train_time_s"]
    max_vram_mb = max(j1["peak_vram_mb"], j2["peak_vram_mb"], j2b["peak_vram_mb"], j3["peak_vram_mb"], j4["peak_vram_mb"])
    total_params = j1["n_params"] + j2["n_params"] + j3["n_params"] + j4["n_params"]
    gpu_name = j1["device"]

    m1 = j1["metrics"]
    m2 = j2["metrics"]
    m2b = j2b["metrics"]
    q2b = m2b["quantization_parity"]
    c2b = j2b["c99_verification"]
    b2b = j2b["zu1cg_resource_budget"]
    fp2b = b2b["model_footprint"]
    cfg2b_32 = b2b["hls_configs"]["balanced_u32"]
    cfg2b_64 = b2b["hls_configs"]["fast_u64"]
    m3 = j3["metrics"]
    m4 = j4["metrics"]
    m5 = j5["metrics"]
    q5 = j5["quantization_parity"]
    c5 = j5["c99_verification"]
    b5 = j5["zu1cg_resource_budget"]
    cfg16 = b5["hls_configs"]["balanced_u16"]

    m6 = j6["metrics"]
    q6 = j6["quantization_parity"]
    c6 = j6["c99_verification"]
    b6 = j6["zu1cg_resource_budget"]
    cfg6 = b6["hls_configs"]["balanced_u16"]
    fp6 = b6["model_footprint"]
    rom6_kb = fp6["int8_rom_bytes"] / 1024.0
    delta6_mm = q6["pos_rmse_degradation_m"] * 1000.0
    imp1 = j1["improvements"]
    z1_span = pdata["lab01_06"]["z_span_m"]

    rp = pdata["lab02"]["radar_params"]

    # Trim duplicate fp32 heatmap from JS payload to keep HTML lightweight
    j2b_js = dict(j2b)
    j2b_js["metrics"] = dict(m2b)
    j2b_js["metrics"]["showcase"] = {k: v for k, v in m2b["showcase"].items() if k != "student_fp32_llr_db"}

    # Compact bundle injected directly into <script> for zero-CORS rendering
    js_bundle = {
        "j1": j1,
        "j2": j2,
        "j2b": j2b_js,
        "j3": j3,
        "j4": j4,
        "j5": j5,
        "j6": j6,
        "p": pdata,
    }
    js_bundle_str = json.dumps(js_bundle, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>GPU Physics-ML DSP &amp; Navigation Lab — Interactive Plotly Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  :root {{
    --bg: #FAF9F6;
    --panel: #FFFFFF;
    --panel2: #F2F0EA;
    --border: #E2DFD7;
    --text: #161B22;
    --muted: #5C6778;
    --cyan: #1E4D8C;
    --amber: #C84B28;
    --green: #157F5B;
    --rose: #B91C1C;
    --purple: #7A4B94;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Inter", sans-serif;
    background: radial-gradient(circle at top right, #F0F5FC 0%, var(--bg) 52%);
    color: var(--text);
    line-height: 1.55;
  }}
  .wrap {{
    max-width: 1460px;
    margin: 0 auto;
    padding: 26px 22px 64px;
  }}
  header {{
    background: linear-gradient(135deg, #FFFFFF 0%, #F2F0EA 65%, #EFF6FF 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 26px 30px;
    margin-bottom: 22px;
    box-shadow: 0 18px 42px rgba(22, 27, 34, 0.08);
  }}
  .badge-row {{ display: flex; flex-wrap: wrap; gap: 9px; margin-bottom: 12px; }}
  .badge {{
    font-size: 12px; font-weight: 600; letter-spacing: 0.04em;
    padding: 4px 11px; border-radius: 999px;
    background: rgba(30, 77, 140, 0.09); color: var(--cyan);
    border: 1px solid rgba(30, 77, 140, 0.28);
  }}
  .badge.green {{ background: rgba(21, 127, 91, 0.10); color: var(--green); border-color: rgba(21, 127, 91, 0.28); }}
  .badge.purple {{ background: rgba(122, 75, 148, 0.10); color: #6D3B8E; border-color: rgba(122, 75, 148, 0.28); }}
  .badge.amber {{ background: rgba(180, 83, 9, 0.10); color: #B45309; border-color: rgba(180, 83, 9, 0.28); }}
  h1 {{ margin: 0 0 8px; font-size: 27px; font-weight: 800; letter-spacing: -0.02em; color: #161B22; }}
  .subtitle {{ margin: 0; color: var(--muted); font-size: 14.3px; max-width: 1050px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px; margin: 20px 0 26px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 15px 17px;
  }}
  .kpi .label {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi .val {{ font-size: 23px; font-weight: 800; margin-top: 4px; color: var(--cyan); }}
  .kpi .sub {{ font-size: 12px; color: var(--muted); margin-top: 3px; }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 14px; padding: 22px 24px; margin-bottom: 24px;
    box-shadow: 0 12px 30px rgba(22, 27, 34, 0.06);
  }}
  .card h2 {{
    margin: 0 0 6px; font-size: 19.5px; color: #161B22;
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  }}
  .lab-tag {{
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    padding: 3px 9px; border-radius: 6px;
    background: rgba(30, 77, 140, 0.10); color: var(--cyan);
  }}
  .lab-tag.export {{ background: rgba(21, 127, 91, 0.10); color: var(--green); }}
  .desc {{ margin: 0 0 15px; color: var(--muted); font-size: 13.8px; }}
  .plot-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin: 14px 0 16px;
  }}
  @media (max-width: 1050px) {{
    .plot-grid {{ grid-template-columns: 1fr; }}
  }}
  .plot-box {{
    background: #FFFFFF;
    border: 1px solid #E2DFD7;
    border-radius: 10px;
    padding: 6px 6px 4px;
    min-height: 410px;
    position: relative;
  }}
  .plot-div {{
    width: 100%;
    height: 400px;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.3px; margin-top: 8px; }}
  th, td {{ padding: 9px 11px; text-align: left; border-bottom: 1px solid #E8E5DD; }}
  th {{ font-size: 11.2px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); background: rgba(242, 240, 234, 0.92); }}
  tr:hover td {{ background: rgba(30, 77, 140, 0.05); }}
  .win {{ color: var(--green); font-weight: 700; }}
  .base {{ color: var(--amber); }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.6px; }}
  .split-2 {{ display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 16px; margin-top: 12px; }}
  @media (max-width: 960px) {{ .split-2 {{ grid-template-columns: 1fr; }} }}
  .subpanel {{
    background: var(--panel2); border: 1px solid #E2DFD7;
    border-radius: 10px; padding: 14px 16px;
  }}
  .subpanel.fpga {{ border-color: rgba(122, 75, 148, 0.28); background: linear-gradient(180deg, rgba(168,85,247,0.06), var(--panel2)); }}
  .subpanel h3 {{ margin: 0 0 8px; font-size: 13.5px; color: var(--cyan); text-transform: uppercase; letter-spacing: 0.05em; }}
  .subpanel.fpga h3 {{ color: #6D3B8E; }}
  ul.clean {{ margin: 0; padding-left: 18px; font-size: 13.4px; color: #364152; }}
  ul.clean li {{ margin-bottom: 6px; }}
  #plotly-offline-warn {{
    display: none; background: rgba(185, 28, 28, 0.10); border: 1px solid var(--rose);
    color: #991B1B; border-radius: 10px; padding: 12px 16px; margin-bottom: 18px; font-size: 13.5px;
  }}
  footer {{ text-align: center; color: var(--muted); font-size: 12.5px; margin-top: 28px; }}
</style>
</head>
<body>
<div class="wrap">
  <div id="plotly-offline-warn">
    Plotly.js CDN could not be loaded (offline environment). Connect to the internet or serve a local copy of <span class="mono">plotly-2.35.2.min.js</span> to interact with the 28 charts.
  </div>

  <header>
    <div class="badge-row">
      <span class="badge">{gpu_name}</span>
      <span class="badge green">28 Interactive Plotly Charts</span>
      <span class="badge amber">MATLAB Parula RDMs (km &times; kHz)</span>
      <span class="badge purple">3D Plotly Trajectories &amp; 3 ZU1CG INT8 C99/HLS Exports</span>
    </div>
    <h1>GPU Physics-ML DSP, Radar &amp; Inertial Navigation Lab</h1>
    <p class="subtitle">
      Physics-grounded neural DSP &amp; state-estimation models trained on CUDA 12.8 (<span class="mono">sm_120</span>) plus three bit-exact
      <strong>INT8 / Fixed-Point ZUBoard 1CG (AMD XCZU1CG)</strong> C99 + Vitis HLS exports (Causal Gyro TCN, 3D Split-KalmanNet, and Distilled <span class="mono">(2+1)D</span> Radar TBD). Every chart below is interactive Plotly —
      hover for exact telemetry, drag to zoom/orbit 3D trajectories, and toggle layers via legends or view buttons.
    </p>
  </header>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="label">Total GPU Training Time</div>
      <div class="val">{total_train_s:.1f} s</div>
      <div class="sub">All 4 labs sequentially on RTX 5070</div>
    </div>
    <div class="kpi">
      <div class="label">Max Peak VRAM</div>
      <div class="val">{max_vram_mb:.0f} MB</div>
      <div class="sub">Out of 8,151 MB GDDR7 ({max_vram_mb/8151*100:.1f}%)</div>
    </div>
    <div class="kpi">
      <div class="label">3D Split-KalmanNet (INT8)</div>
      <div class="val">{m6['int8']['pos_rmse_m']:.2f} m</div>
      <div class="sub">&minus;{imp1['pos_rmse_reduction_vs_ekf_pct']:.1f}% vs 3D EKF · {delta6_mm:+.1f} mm vs FP32 · 0 LSB C99</div>
    </div>
    <div class="kpi">
      <div class="label">3D-CNN RDM TBD</div>
      <div class="val">{m2['masking_recovery_cnn']*100:.1f}%</div>
      <div class="sub">Masking-pair recovery vs {m2['masking_recovery_cfar']*100:.1f}% CA-CFAR</div>
    </div>
    <div class="kpi">
      <div class="label">Causal Gyro TCN (INT8)</div>
      <div class="val">{m5['int8']['adev_bi_dph']:.2f} &deg;/hr</div>
      <div class="sub">ADEV BI (0.000 &deg;/hr quant loss · 0 LSB C99)</div>
    </div>
    <div class="kpi">
      <div class="label">AI-IMU 3D SO(3) ESKF</div>
      <div class="val">{m4['ai_imu_eskf']['outage_pos_rmse_m']:.2f} m</div>
      <div class="sub">30 s GNSS outage (&minus;72.8% vs Fixed ESKF)</div>
    </div>
  </div>

  <!-- EXECUTIVE TABLE -->
  <div class="card">
    <h2>Executive Head-to-Head Summary</h2>
    <table>
      <thead>
        <tr>
          <th>Lab</th>
          <th>Architecture</th>
          <th>Params</th>
          <th>GPU Train / VRAM</th>
          <th>Classical Baseline</th>
          <th>Physics-ML Result</th>
          <th>ZU1CG INT8 Status</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td class="mono">Lab 01</td>
          <td>3D Split-KalmanNet (LOS-Equivariant GRU)</td>
          <td class="mono">{j1['n_params']:,}</td>
          <td class="mono">{j1['train_time_s']:.1f}s / {j1['peak_vram_mb']:.0f} MB</td>
          <td class="base">3D EKF {m1['ekf']['pos_rmse_m']:.2f} m · IMM {m1['imm']['pos_rmse_m']:.2f} m</td>
          <td class="win">{m1['kalmannet']['pos_rmse_m']:.2f} m 3D RMSE (&minus;{imp1['pos_rmse_reduction_vs_ekf_pct']:.1f}%)</td>
          <td class="win">Exported: {m6['int8']['pos_rmse_m']:.4f} m · 0 LSB</td>
        </tr>
        <tr>
          <td class="mono">Lab 02</td>
          <td>Multi-CPI 3D-CNN Track-Before-Detect</td>
          <td class="mono">{j2['n_params']:,}</td>
          <td class="mono">{j2['train_time_s']:.1f}s / {j2['peak_vram_mb']:.0f} MB</td>
          <td class="base">CA-CFAR {m2['pd_at_1e4_mixed_cfar']*100:.1f}% Pd · {m2['masking_recovery_cfar']*100:.1f}% mask</td>
          <td class="win">{m2['pd_at_1e4_mixed_cnn']*100:.1f}% Pd · {m2['masking_recovery_cnn']*100:.1f}% mask</td>
          <td class="win">Distilled (Lab 02b): {fp2b['total_int8_rom_kb']:.1f} KB · 0 LSB</td>
        </tr>
        <tr>
          <td class="mono">Lab 02b</td>
          <td>Distilled (2+1)D Depthwise-Sep TBD Student</td>
          <td class="mono">{fp2b['student_params']:,} ({fp2b['param_compression_ratio']:.1f}&times;)</td>
          <td class="mono">{j2b['train_time_s']:.1f}s / {j2b['peak_vram_mb']:.0f} MB</td>
          <td class="base">CA-CFAR {m2b['pd_at_1e4_mixed']['cfar']*100:.1f}% Pd · 5 dB {m2b['pd_vs_snr']['cfar']['5']*100:.1f}%</td>
          <td class="win">INT8 {m2b['pd_at_1e4_mixed']['student_int8']*100:.1f}% Pd · 5 dB {m2b['pd_vs_snr']['student_int8']['5']*100:.1f}%</td>
          <td class="win">Exported: {fp2b['total_int8_rom_kb']:.1f} KB ({fp2b['rom_pct_of_zu1cg_bram36']:.1f}% BRAM) · 0 LSB</td>
        </tr>
        <tr>
          <td class="mono">Lab 03</td>
          <td>Strictly Causal Dilated Gyro TCN</td>
          <td class="mono">{j3['n_params']:,}</td>
          <td class="mono">{j3['train_time_s']:.1f}s / {j3['peak_vram_mb']:.0f} MB</td>
          <td class="base">Poly-3 {m3['poly3']['det_rms_dph']:.2f} &deg;/hr · BI {m3['poly3']['adev_bi_dph']:.2f}</td>
          <td class="win">{m3['tcn']['det_rms_dph']:.2f} &deg;/hr · BI {m3['tcn']['adev_bi_dph']:.2f}</td>
          <td class="win">Wired in R5F: 0 LSB · 95.5% RMS drop</td>
        </tr>
        <tr>
          <td class="mono">Lab 04</td>
          <td>AI-IMU Adaptive-Cov 3D SO(3) ESKF</td>
          <td class="mono">{j4['n_params']:,}</td>
          <td class="mono">{j4['train_time_s']:.1f}s / {j4['peak_vram_mb']:.0f} MB</td>
          <td class="base">Fixed ESKF {m4['fixed_eskf']['outage_pos_rmse_m']:.2f} m · NEES {m4['fixed_eskf']['mean_nees_15']:.0f}</td>
          <td class="win">{m4['ai_imu_eskf']['outage_pos_rmse_m']:.2f} m · NEES {m4['ai_imu_eskf']['mean_nees_15']:.1f}</td>
          <td class="mono">84 KB INT8 + A53 FP64 ESKF</td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- LAB 01 -->
  <div class="card">
    <h2><span class="lab-tag">Lab 01</span> 3D Split-KalmanNet (Spherical r, az, el, r&#775;) vs. 3D EKF &amp; 3D 2-Model IMM</h2>
    <p class="desc">
      True <strong>3D spherical radar tracking</strong> (<span class="mono">r, az, el, r&#775;</span> &rarr; 6-state <span class="mono">[px, vx, py, vy, pz, vz]</span>) under sudden high-g horizontal turns (&le;8g), smooth altitude climbs/dives (&Delta;Z = <span class="mono">{z1_span:.0f} m</span> showcase, <span class="mono">p<sub>z</sub> &isin; [400, 2200] m</span>), and 8% heavy-tailed 3D glint &amp; elevation multipath bursts.
      Rendered in <strong>3D Plotly (<span class="mono">scatter3d</span>)</strong> defaulted to <strong>3D Isometric</strong> view (toggle <strong>Bird&rsquo;s-Eye XY</strong> or drag to orbit).
    </p>
    <div class="plot-grid">
      <div class="plot-box"><div id="p1_traj" class="plot-div"></div></div>
      <div class="plot-box"><div id="p1_err" class="plot-div"></div></div>
      <div class="plot-box"><div id="p1_gain" class="plot-div"></div></div>
      <div class="plot-box"><div id="p1_bar" class="plot-div"></div></div>
    </div>
    <div class="split-2">
      <div class="subpanel">
        <h3>Held-Out 3D Spherical Radar Results (512 Trajectories)</h3>
        <ul class="clean">
          <li><strong>3D Position RMSE:</strong> 3D Split-KalmanNet <span class="win">{m1['kalmannet']['pos_rmse_m']:.2f} m</span> (Alt {m1['kalmannet']['alt_rmse_m']:.2f} m) vs. 3D Tuned EKF <span class="base">{m1['ekf']['pos_rmse_m']:.2f} m</span> (&minus;{imp1['pos_rmse_reduction_vs_ekf_pct']:.1f}%) and 3D 2-Model IMM <span class="base">{m1['imm']['pos_rmse_m']:.2f} m</span> (&minus;{imp1['pos_rmse_reduction_vs_imm_pct']:.1f}%).</li>
          <li><strong>3D Glint/Multipath Recovery RMSE:</strong> <span class="win">{m1['kalmannet']['glint_recovery_rmse_m']:.2f} m</span> vs. {m1['ekf']['glint_recovery_rmse_m']:.2f} m (3D EKF, &minus;{imp1['glint_rmse_reduction_vs_ekf_pct']:.1f}%) &amp; {m1['imm']['glint_recovery_rmse_m']:.2f} m (3D IMM, &minus;{imp1['glint_rmse_reduction_vs_imm_pct']:.1f}%) — 6&times;4 LOS gain collapses on 3D spikes.</li>
          <li><strong>95th-Percentile 3D Error:</strong> <span class="win">{m1['kalmannet']['pos_p95_m']:.2f} m</span> vs. {m1['ekf']['pos_p95_m']:.2f} m (3D EKF) &amp; {m1['imm']['pos_p95_m']:.2f} m (3D IMM).</li>
        </ul>
      </div>
      <div class="subpanel fpga">
        <h3>3D LOS-Equivariant Architecture &amp; ZU1CG Fit</h3>
        <ul class="clean">
          <li><strong>Orthonormal 3D LOS Triad:</strong> Rotates 6D state deltas into <span class="mono">(e<sub>r</sub>, e<sub>az</sub>, e<sub>el</sub>)</span>, predicts bounded gated <strong>6&times;4</strong> LOS gain (<span class="mono">28</span> outputs) with metric cross-range scaling <span class="mono">[1, r cos(el), r, 1]</span>, and rotates analytically back to Cartesian.</li>
          <li><strong>Exported to ZU1CG (Section 6 below):</strong> {rom6_kb:.1f} KB INT8 ROM, 256 B/track, {cfg6['dsp48e2']}/216 DSP48E2 ({cfg6['dsp_pct']}%), 0-LSB C99 parity!</li>
        </ul>
      </div>
    </div>
  </div>

  <!-- LAB 02 -->
  <div class="card">
    <h2><span class="lab-tag">Lab 02</span> Multi-CPI Spatio-Temporal 3D-CNN Track-Before-Detect vs. 2D CA-CFAR</h2>
    <p class="desc">
      8-CPI stacks of 64&times;64 Ku-band Range-Doppler Maps (<span class="mono">f<sub>c</sub> = {rp['fc_ghz']} GHz, B = {rp['bw_mhz']} MHz, &Delta;R = {rp['dr_m']} m, PRF = {rp['prf_khz']} kHz, &Delta;f<sub>d</sub> = {rp['df_khz']} kHz</span>)
      with Weibull clutter, a zero-Doppler ridge, low-SNR targets (3&ndash;12 dB), and closely spaced masking pairs. Both RDMs use physical <strong>Range (km)</strong> &times; <strong>Doppler (kHz)</strong> axes and MATLAB <strong>parula</strong>.
      Panel 2 plots continuous <strong>Log-Likelihood Ratio (LLR in dB)</strong> so the suppressed background clutter/noise floor is clearly visible (with a live toggle to inspect the 2D CA-CFAR SNR surface in dB).
    </p>
    <div class="plot-grid">
      <div class="plot-box"><div id="p2_rdm" class="plot-div"></div></div>
      <div class="plot-box"><div id="p2_tbd" class="plot-div"></div></div>
      <div class="plot-box"><div id="p2_roc" class="plot-div"></div></div>
      <div class="plot-box"><div id="p2_snr" class="plot-div"></div></div>
    </div>
    <div class="split-2">
      <div class="subpanel">
        <h3>Held-Out Detection Metrics (@ Calibrated Pfa = 1e&minus;4 over 2.1M Clutter Cells)</h3>
        <ul class="clean">
          <li><strong>Empirical ROC AUC:</strong> 3D-CNN TBD <span class="win">{m2['roc_auc_cnn']:.4f}</span> vs. 2D CA-CFAR <span class="base">{m2['roc_auc_cfar']:.4f}</span>.</li>
          <li><strong>Low-SNR Pd (@ Pfa=1e&minus;4):</strong> 5 dB: <span class="win">{m2['pd_vs_snr_cnn']['5']*100:.1f}%</span> vs. {m2['pd_vs_snr_cfar']['5']*100:.1f}%; 7 dB: <span class="win">{m2['pd_vs_snr_cnn']['7']*100:.1f}%</span> vs. {m2['pd_vs_snr_cfar']['7']*100:.1f}%; 9 dB: <span class="win">{m2['pd_vs_snr_cnn']['9']*100:.1f}%</span> vs. {m2['pd_vs_snr_cfar']['9']*100:.1f}%.</li>
          <li><strong>Masking-Pair Weak-Target Recovery:</strong> <span class="win">{m2['masking_recovery_cnn']*100:.1f}%</span> vs. <span class="base">{m2['masking_recovery_cfar']*100:.1f}%</span> (CA-CFAR training cells are blinded by the adjacent 19 dB target).</li>
        </ul>
      </div>
      <div class="subpanel fpga">
        <h3>Why Panel 2 Now Shows the Real Noise Floor</h3>
        <ul class="clean">
          <li><strong>Previous Bug Fixed:</strong> Plotting linear probability <span class="mono">p = &sigma;(logit) &isin; [0, 1]</span> compressed clutter logits (&minus;6 to &minus;11, i.e. <span class="mono">p &approx; 10<sup>&minus;5</sup>&ndash;10<sup>&minus;3</sup></span>) into flat dark zero!</li>
          <li><strong>Log-Odds / LLR (dB):</strong> Displaying <span class="mono">LLR = 10 log<sub>10</sub>(p/(1&minus;p))</span> reveals the full clutter-floor texture (&minus;45 to &minus;20 dB), zero-Doppler notch suppression, and &gt;30 dB target peak margin above the <span class="mono">Pfa=10<sup>&minus;4</sup></span> threshold ({pdata['lab02']['cnn_th_llr_db']:.1f} dB).</li>
        </ul>
      </div>
    </div>
  </div>

  <!-- LAB 02b: DISTILLED (2+1)D ON-CHIP ZU1CG TBD STUDENT -->
  <div class="card">
    <h2><span class="lab-tag export">Lab 02b · ZU1CG Export</span> Distilled (2+1)D On-Chip ZU1CG TBD Student ({fp2b['total_int8_rom_kb']:.1f} KB INT8 · 0 LSB C99)</h2>
    <p class="desc">
      Knowledge-distilled &amp; QAT-tuned <strong>Depthwise-Separable (2+1)D ConvNet Student</strong> (<span class="mono">TBD2p1DStudent</span>): every 3D <span class="mono">(T, R, D)</span> conv is factorized into spatial depthwise <span class="mono">(1, 3, 3)</span> + temporal depthwise <span class="mono">(3, 1, 1)</span> + pointwise <span class="mono">(1, 1, 1)</span> with algebraically folded BatchNorm (zero BN at inference), <span class="mono">ClampedReLU [0, 16]</span>, and nearest-neighbor 2&times; upsampling.
      Compresses the 1.10M-param FP32 teacher by <strong>{fp2b['param_compression_ratio']:.1f}&times; params</strong>, <strong>{fp2b['rom_compression_vs_teacher_fp32']:.0f}&times; ROM</strong> (<strong>{fp2b['total_int8_rom_kb']:.2f} KB INT8</strong> = {fp2b['rom_pct_of_zu1cg_bram36']:.1f}% of XCZU1CG&rsquo;s 486 KB BRAM36K, well below the 150 KB target), and <strong>{fp2b['mac_reduction_ratio']:.1f}&times; MACs</strong> ({fp2b['student_macs_per_cpi']/1e6:.2f} MMACs/CPI) while retaining <strong>{m2b['low_snr_gain_retention_int8']*100:.1f}%</strong> of the teacher&rsquo;s low-SNR Pd gain over CA-CFAR!
    </p>
    <div class="plot-grid">
      <div class="plot-box"><div id="p2b_llr" class="plot-div"></div></div>
      <div class="plot-box"><div id="p2b_roc" class="plot-div"></div></div>
      <div class="plot-box"><div id="p2b_snr" class="plot-div"></div></div>
      <div class="plot-box"><div id="p2b_fpga" class="plot-div"></div></div>
    </div>
    <div class="split-2">
      <div class="subpanel">
        <h3>4-Way Held-Out Distillation &amp; QAT INT8 Parity (Pfa = 1e&minus;4)</h3>
        <ul class="clean">
          <li><strong>ROC AUC:</strong> CA-CFAR <span class="base">{m2b['roc_auc']['cfar']:.4f}</span> &rarr; 3D-CNN Teacher <span class="win">{m2b['roc_auc']['teacher']:.4f}</span> | (2+1)D Student FP32 <span class="win">{m2b['roc_auc']['student_fp32']:.4f}</span> | Student INT8 <span class="win">{m2b['roc_auc']['student_int8']:.4f}</span> (quant &Delta; = {q2b['auc_delta']:+.5f}).</li>
          <li><strong>Mixed &amp; Low-SNR Pd (@ 1e&minus;4):</strong> Mixed INT8 <span class="win">{m2b['pd_at_1e4_mixed']['student_int8']*100:.1f}%</span> vs Teacher {m2b['pd_at_1e4_mixed']['teacher']*100:.1f}% &amp; CA-CFAR {m2b['pd_at_1e4_mixed']['cfar']*100:.1f}%; 3 dB: <span class="win">{m2b['pd_vs_snr']['student_int8']['3']*100:.1f}%</span> vs Teacher {m2b['pd_vs_snr']['teacher']['3']*100:.1f}%; 5 dB: <span class="win">{m2b['pd_vs_snr']['student_int8']['5']*100:.1f}%</span>; 7 dB: <span class="win">{m2b['pd_vs_snr']['student_int8']['7']*100:.1f}%</span>; Masking-Pair Recovery <span class="win">{m2b['masking_recovery']['student_int8']*100:.1f}%</span>.</li>
          <li><strong>C99 Bit-Exact Parity (<span class="mono">gcc -Werror</span>, zero <span class="mono">-lm</span>, zero heap, zero float):</strong> {c2b['n_stacks']} 8-CPI stacks ({c2b['total_bins']:,} bins) &rarr; <span class="win">{c2b['mismatches']} mismatches / {c2b['max_lsb_err']} LSB</span> (FP32&rarr;INT8 LLR MAE {q2b['llr_mae_db']:.3f} dB, host {c2b['host_ms_per_8cpi']:.1f} ms/stack).</li>
        </ul>
      </div>
      <div class="subpanel fpga">
        <h3>XCZU1CG On-Chip BRAM &amp; Real-Time HLS Budget</h3>
        <ul class="clean">
          <li><strong>On-Chip Memory:</strong> <span class="win">{fp2b['int8_weight_kb']:.2f} KB</span> INT8 weights + {fp2b['mult_and_bias_bytes']/1024:.2f} KB mult/bias = <strong>{fp2b['total_int8_rom_kb']:.2f} KB ROM</strong> ({fp2b['weight_bram36k']} BRAM36K) + {fp2b['linebuf_bram36k']} line-buffer BRAM36K = <strong>{fp2b['total_bram36k']}/108 BRAM36K ({cfg2b_32['bram_pct']}%)</strong>.</li>
          <li><strong>Balanced HLS (<span class="mono">U=32</span>):</strong> <span class="win">{cfg2b_32['dsp48e2']}/216 DSP ({cfg2b_32['dsp_pct']}%)</span>, {cfg2b_32['latency_ms_150mhz']:.2f} ms @ 150 MHz ({cfg2b_32['latency_ms_100mhz']:.2f} ms @ 100 MHz); coexists with Stage 2 Radar Front-End at <strong>{cfg2b_32['coexist_stage2_radar_dsp_pct']}% DSP &middot; {cfg2b_32['coexist_stage2_radar_bram_pct']}% BRAM</strong>.</li>
          <li><strong>Real-Time 100 MHz HLS (<span class="mono">U=64</span>):</strong> <span class="win">{cfg2b_64['dsp48e2']}/216 DSP ({cfg2b_64['dsp_pct']}%)</span>, <strong>{cfg2b_64['latency_ms_100mhz']:.2f} ms/8-CPI</strong> (&lt; 32.0 ms radar dwell, {cfg2b_64['max_stacks_per_sec_100mhz']:.1f} stacks/s; Stage 2 coexistence {cfg2b_64['coexist_stage2_radar_dsp_pct']}% DSP &middot; {cfg2b_64['coexist_stage2_radar_bram_pct']}% BRAM).</li>
        </ul>
      </div>
    </div>
  </div>

  <!-- LAB 03 -->
  <div class="card">
    <h2><span class="lab-tag">Lab 03</span> Strictly Causal Dilated TCN MEMS Gyro Thermal-Hysteresis &amp; Turn-On Compensator</h2>
    <p class="desc">
      20-minute MEMS/DRG thermal cycles (<span class="mono">&minus;20&deg;C &harr; +75&deg;C</span>) combining nonlinear static tempco, path-dependent Bouc-Wen hysteresis,
      lagged <span class="mono">dT/dt</span> package stress, bi-exponential turn-on relaxation, and ARW+RRW stochastic noise. Zero future leakage (<span class="mono">max_diff = {j3['causality_max_diff']:.1e}</span>).
    </p>
    <div class="plot-grid">
      <div class="plot-box"><div id="p3_ts" class="plot-div"></div></div>
      <div class="plot-box"><div id="p3_hyst" class="plot-div"></div></div>
      <div class="plot-box"><div id="p3_adev" class="plot-div"></div></div>
      <div class="plot-box"><div id="p3_bar" class="plot-div"></div></div>
    </div>
  </div>

  <!-- LAB 04 -->
  <div class="card">
    <h2><span class="lab-tag">Lab 04</span> AI-IMU Adaptive-Covariance 3D Quaternion SO(3) Error-State EKF</h2>
    <p class="desc">
      True <strong>3D rigid-body vehicle trajectories</strong> (altitude span <span class="mono">{pdata['lab04']['z_span_m']:.1f} m</span>, 100 Hz, 70 s) with vibration bursts,
      mechanical shock impulses, static ZUPT stops, and a <strong>30-second GNSS outage (25&ndash;55 s)</strong>. Drag the 3D Plotly trajectory to inspect altitude &amp; horizontal drift, or toggle Bird&rsquo;s-Eye XY.
    </p>
    <div class="plot-grid">
      <div class="plot-box"><div id="p4_traj" class="plot-div"></div></div>
      <div class="plot-box"><div id="p4_err" class="plot-div"></div></div>
      <div class="plot-box"><div id="p4_scales" class="plot-div"></div></div>
      <div class="plot-box"><div id="p4_nees" class="plot-div"></div></div>
    </div>
  </div>

  <!-- SECTION 5: ZU1CG INT8 GYRO TCN EXPORT -->
  <div class="card">
    <h2><span class="lab-tag export">ZU1CG Export</span> GPU-Trained Causal Gyro TCN &rarr; INT8/Q6.10 C99 + Vitis HLS (Wired in R5F)</h2>
    <p class="desc">
      Per-output-channel symmetric <strong>INT8</strong> weights + signed <strong>Q6.10</strong> activations + integer <span class="mono">isqrt64</span> LayerNorm + 513-entry SiLU LUT + 95.6 KB circular ring buffers.
      Wired directly into <span class="mono">zub1cg-dsp-lab/sw/r5f_realtime/src/</span> (zero heap, zero <span class="mono">libm</span>, 241 KB linked image, <strong>0 LSB</strong> parity).
    </p>
    <div class="plot-grid">
      <div class="plot-box"><div id="p5_ts" class="plot-div"></div></div>
      <div class="plot-box"><div id="p5_hist" class="plot-div"></div></div>
      <div class="plot-box"><div id="p5_adev" class="plot-div"></div></div>
      <div class="plot-box"><div id="p5_fpga" class="plot-div"></div></div>
    </div>
    <div class="split-2">
      <div class="subpanel">
        <h3>FP32 vs. ZU1CG INT8/Q6.10 Parity (192,000 Held-Out Samples)</h3>
        <ul class="clean">
          <li><strong>Det Bias RMS:</strong> FP32 <span class="win">{m5['fp32']['det_rms_dph']:.3f} &deg;/hr</span> vs. INT8 <span class="win">{m5['int8']['det_rms_dph']:.3f} &deg;/hr</span> (delta <span class="mono">{q5['rms_degradation_dph']:+.4f} &deg;/hr</span>); ADEV BI <span class="win">{m5['int8']['adev_bi_dph']:.3f} &deg;/hr</span> (0.000 loss).</li>
          <li><strong>C99 Streaming Parity (<span class="mono">gcc -Werror</span>):</strong> {c5['n_steps']} ticks &rarr; <span class="win">{c5['mismatches']} mismatches / {c5['max_lsb_err']} LSB</span>, causality past diff <span class="win">{c5['causality_past_diff_lsb']} LSB</span>, host <span class="mono">{c5['host_us_per_step']:.2f} &mu;s/step</span>.</li>
        </ul>
      </div>
      <div class="subpanel fpga">
        <h3>XCZU1CG Coexistence (with Stage 1 MEMS HIL v4)</h3>
        <ul class="clean">
          <li><strong>Balanced HLS (<span class="mono">UNROLL=16 @ 100 MHz</span>):</strong> <span class="win">{cfg16['dsp48e2']}/216 DSP ({cfg16['dsp_pct']}%)</span>, {cfg16['bram36k']}/108 BRAM ({cfg16['bram_pct']}%), {cfg16['latency_us_100mhz']:.1f} &mu;s/sample (max {cfg16['max_rate_hz']:,} Hz).</li>
          <li><strong>Combined with Stage 1 HIL v4:</strong> {cfg16['coexist_stage1_dsp_pct']}% DSP48E2 · {cfg16['coexist_stage1_bram_pct']}% BRAM36K · {cfg16['coexist_stage1_lut_pct']}% LUT.</li>
        </ul>
      </div>
    </div>
  </div>

  <!-- SECTION 6: ZU1CG INT8 3D SPLIT-KALMANNET EXPORT -->
  <div class="card">
    <h2><span class="lab-tag export">ZU1CG Export</span> GPU-Trained 3D Split-KalmanNet &rarr; INT8/Q6.10/Q1.15 C99 + Vitis HLS</h2>
    <p class="desc">
      Zero-dependency ISO C99 + Vitis HLS export of 3D <span class="mono">SplitKalmanNet</span> ({fp6['total_params']:,} params &rarr; <strong>{rom6_kb:.1f} KB INT8 ROM</strong>, {fp6['rom_compression_ratio']:.2f}&times; compression, <strong>256 B/track</strong>, 6&times;4 LOS gain in Q4.12).
      3D climbing/diving trajectory plotted in <strong>3D Plotly (<span class="mono">scatter3d</span>)</strong> defaulted to 3D Isometric view — FP32 and INT8 curves overlap within <strong>{delta6_mm:+.1f} mm</strong> RMSE delta!
    </p>
    <div class="plot-grid">
      <div class="plot-box"><div id="p6_traj" class="plot-div"></div></div>
      <div class="plot-box"><div id="p6_hist" class="plot-div"></div></div>
      <div class="plot-box"><div id="p6_bar" class="plot-div"></div></div>
      <div class="plot-box"><div id="p6_fpga" class="plot-div"></div></div>
    </div>
    <div class="split-2">
      <div class="subpanel">
        <h3>3D FP32 vs. ZU1CG INT8 Parity (512 Trajectories · 61,440 Radar Dwells)</h3>
        <ul class="clean">
          <li><strong>3D Overall Pos RMSE:</strong> FP32 <span class="win">{m6['fp32']['pos_rmse_m']:.4f} m</span> vs. INT8 <span class="win">{m6['int8']['pos_rmse_m']:.4f} m</span> (<span class="mono">{q6['pos_rmse_degradation_m']:+.4f} m</span> / {delta6_mm:+.1f} mm); 3D Glint Recovery <span class="win">{m6['int8']['glint_recovery_rmse_m']:.4f} m</span>.</li>
          <li><strong>C99 Streaming Parity (<span class="mono">gcc -Werror</span>):</strong> {c6['n_dwells']} dwells &rarr; <span class="win">{c6['mismatches']} mismatches / {c6['max_lsb_err_h']} LSB (h) / {c6['max_lsb_err_out']} LSB (6&times;4 K<sub>los</sub>)</span>, host <span class="mono">{c6['host_us_per_dwell']:.2f} &mu;s/dwell</span>.</li>
        </ul>
      </div>
      <div class="subpanel fpga">
        <h3>XCZU1CG Coexistence (with Stage 2 Radar Front-End)</h3>
        <ul class="clean">
          <li><strong>Balanced HLS (<span class="mono">UNROLL=16 @ 100 MHz</span>):</strong> <span class="win">{cfg6['dsp48e2']}/216 DSP ({cfg6['dsp_pct']}%)</span>, {cfg6['bram36k']}/108 BRAM ({cfg6['bram_pct']}%), {cfg6['latency_us_100mhz']:.2f} &mu;s/dwell ({cfg6['max_tracks_at_10hz']:,} tracks @ 10 Hz).</li>
          <li><strong>Combined with Stage 2 Radar (DDC+2D FFT+CFAR):</strong> {cfg6['coexist_stage2_radar_dsp_pct']}% DSP48E2 · {cfg6['coexist_stage2_radar_bram_pct']}% BRAM36K · {cfg6['coexist_stage2_radar_lut_pct']}% LUT.</li>
        </ul>
      </div>
    </div>
  </div>

  <footer>
    Generated by <span class="mono">build_gpu_lab_report.py</span> · 28 Interactive Plotly Charts · MATLAB Parula RDMs (km &times; kHz) · 3D Plotly Trajectories · Verified with pytest on {gpu_name} &amp; 3 bit-exact ISO C99/HLS ZU1CG exports.
  </footer>
</div>

<script>
const D = {js_bundle_str};

const PARULA = [
  [0.0000, '#352a87'], [0.0667, '#243ab0'], [0.1333, '#1053d0'], [0.2000, '#076ce0'],
  [0.2667, '#127fd6'], [0.3333, '#148fc7'], [0.4000, '#069ec8'], [0.4667, '#14aab9'],
  [0.5333, '#2eb7a4'], [0.6000, '#55bf8c'], [0.6667, '#7fc078'], [0.7333, '#a7be67'],
  [0.8000, '#cebc5a'], [0.8667, '#f1ba41'], [0.9333, '#fecb2e'], [1.0000, '#f9fb0e']
];

const CFG = {{ responsive: true, displaylogo: false, modeBarButtonsToRemove: ['lasso2d', 'select2d'] }};

function baseLayout(title, xTitle, yTitle, extra = {{}}) {{
  return Object.assign({{
    title: {{ text: title, font: {{ size: 13.5, color: '#161B22' }}, x: 0.02, xanchor: 'left' }},
    paper_bgcolor: '#FFFFFF',
    plot_bgcolor: '#FAF9F6',
    font: {{ color: '#364152', size: 11.5 }},
    margin: {{ l: 56, r: 22, t: 44, b: 46 }},
    xaxis: {{ title: xTitle, gridcolor: '#E8E5DD', zerolinecolor: '#C9C4B8' }},
    yaxis: {{ title: yTitle, gridcolor: '#E8E5DD', zerolinecolor: '#C9C4B8' }},
    legend: {{ bgcolor: 'rgba(255,255,255,0.92)', bordercolor: '#E2DFD7', borderwidth: 1, font: {{ size: 10.5 }} }},
    hovermode: 'closest',
  }}, extra);
}}

const CAM_BIRDS_EYE = {{ eye: {{ x: 0.0, y: -0.001, z: 2.35 }}, up: {{ x: 0, y: 1, z: 0 }}, center: {{ x: 0, y: 0, z: 0 }} }};
const CAM_3D_ISO    = {{ eye: {{ x: 1.55, y: 1.45, z: 1.05 }}, up: {{ x: 0, y: 0, z: 1 }}, center: {{ x: 0, y: 0, z: 0 }} }};

function layout3DTraj(title, hasZ) {{
  const zAxisCfg = hasZ
    ? {{ title: 'Altitude Z (m)', gridcolor: '#E8E5DD', backgroundcolor: '#FAF9F6', showbackground: true }}
    : {{ title: 'Altitude Z (m) [planar z=0]', range: [-250, 250], gridcolor: '#E8E5DD', backgroundcolor: '#FAF9F6', showbackground: true }};
  return {{
    title: {{ text: title, font: {{ size: 13.5, color: '#161B22' }}, x: 0.02, xanchor: 'left' }},
    paper_bgcolor: '#FFFFFF',
    font: {{ color: '#364152', size: 11 }},
    margin: {{ l: 8, r: 8, t: 46, b: 8 }},
    legend: {{ bgcolor: 'rgba(255,255,255,0.92)', bordercolor: '#E2DFD7', borderwidth: 1, font: {{ size: 10 }}, x: 0.01, y: 0.99 }},
    scene: {{
      bgcolor: '#FFFFFF',
      xaxis: {{ title: 'East X (m)', gridcolor: '#E8E5DD', backgroundcolor: '#FAF9F6', showbackground: true }},
      yaxis: {{ title: 'North Y (m)', gridcolor: '#E8E5DD', backgroundcolor: '#FAF9F6', showbackground: true }},
      zaxis: zAxisCfg,
      aspectmode: hasZ ? 'data' : 'manual',
      aspectratio: hasZ ? undefined : {{ x: 1, y: 1, z: 0.28 }},
      camera: hasZ ? CAM_3D_ISO : CAM_BIRDS_EYE,
    }},
    updatemenus: [{{
      type: 'buttons', direction: 'left', x: 0.99, xanchor: 'right', y: 1.09, yanchor: 'top',
      bgcolor: '#E8E5DD', bordercolor: '#C9C4B8', font: {{ color: '#161B22', size: 10.5 }},
      buttons: [
        {{ label: "Bird's-Eye XY", method: 'relayout', args: [{{ 'scene.camera': CAM_BIRDS_EYE }}] }},
        {{ label: '3D Isometric',  method: 'relayout', args: [{{ 'scene.camera': CAM_3D_ISO }}] }}
      ]
    }}]
  }};
}}

function renderAll() {{
  if (typeof Plotly === 'undefined') {{
    document.getElementById('plotly-offline-warn').style.display = 'block';
    return;
  }}

  /* ======================== LAB 01 ======================== */
  const p1 = D.p.lab01_06;
  const m1 = D.j1.metrics;
  Plotly.newPlot('p1_traj', [
    {{ type: 'scatter3d', mode: 'markers', name: 'Nominal Meas', x: p1.meas_nom_xyz[0], y: p1.meas_nom_xyz[1], z: p1.meas_nom_xyz[2], marker: {{ size: 2.5, color: 'rgba(148,163,184,0.45)' }} }},
    {{ type: 'scatter3d', mode: 'markers', name: '3D Glint/Multipath', x: p1.meas_glint_xyz[0], y: p1.meas_glint_xyz[1], z: p1.meas_glint_xyz[2], marker: {{ size: 5.5, color: '#B91C1C', symbol: 'diamond' }} }},
    {{ type: 'scatter3d', mode: 'lines', name: 'True 3D Trajectory', x: p1.true_xyz[0], y: p1.true_xyz[1], z: p1.true_xyz[2], line: {{ color: '#161B22', width: 4 }} }},
    {{ type: 'scatter3d', mode: 'lines', name: '3D Tuned EKF', x: p1.ekf_xyz[0], y: p1.ekf_xyz[1], z: p1.ekf_xyz[2], line: {{ color: '#C84B28', width: 2.5, dash: 'dash' }} }},
    {{ type: 'scatter3d', mode: 'lines', name: '3D 2-Model IMM', x: p1.imm_xyz[0], y: p1.imm_xyz[1], z: p1.imm_xyz[2], line: {{ color: '#7A4B94', width: 2.5, dash: 'dot' }} }},
    {{ type: 'scatter3d', mode: 'lines', name: '3D Split-KalmanNet (GPU)', x: p1.fp32_xyz[0], y: p1.fp32_xyz[1], z: p1.fp32_xyz[2], line: {{ color: '#1E4D8C', width: 4 }} }}
  ], layout3DTraj('3D Radar Trajectory (ΔZ = ' + p1.z_span_m + ' m · Default: 3D Iso)', p1.has_z_variation), CFG);

  const gShapes = p1.glint_t_s.map(ts => ({{ type: 'line', x0: ts, x1: ts, y0: 0, y1: 1, yref: 'paper', line: {{ color: 'rgba(244,63,94,0.32)', width: 1, dash: 'dot' }} }}));
  Plotly.newPlot('p1_err', [
    {{ x: p1.t_s, y: p1.err_ekf_m, name: '3D Tuned EKF', line: {{ color: '#C84B28', width: 1.8, dash: 'dash' }} }},
    {{ x: p1.t_s, y: p1.err_imm_m, name: '3D 2-Model IMM', line: {{ color: '#7A4B94', width: 1.8, dash: 'dot' }} }},
    {{ x: p1.t_s, y: p1.err_fp32_m, name: '3D Split-KalmanNet', line: {{ color: '#1E4D8C', width: 2.4 }} }}
  ], baseLayout('3D Position Error vs. Time (Red Dotted = 3D Glint Spikes)', 'Time (s)', '3D Position Error (m)', {{ shapes: gShapes, legend: {{ x: 0.02, y: 0.98 }} }}), CFG);

  Plotly.newPlot('p1_gain', [
    {{ x: p1.t_s, y: p1.gain_norm, name: '||K_LOS||_F (6×4 Gain)', line: {{ color: '#1E4D8C', width: 2.2 }}, yaxis: 'y1' }},
    {{ x: p1.t_s, y: p1.innov_norm, name: '||dy/sigma|| (4D Innovation)', line: {{ color: '#B91C1C', width: 1.5, dash: 'dot' }}, yaxis: 'y2' }}
  ], baseLayout('Online 3D Gain Collapse Under Glint/Multipath Outliers', 'Time (s)', '6×4 Kalman Gain Norm ||K_LOS||_F', {{
    yaxis2: {{ title: '4D Norm. Innovation', overlaying: 'y', side: 'right', gridcolor: 'rgba(0,0,0,0)', color: '#B91C1C' }},
    margin: {{ l: 56, r: 58, t: 44, b: 46 }},
    legend: {{ x: 0.02, y: 0.98 }}
  }}), CFG);

  const rCats = ['3D Overall RMSE', '3D Glint Recovery', '95th-Pct 3D Error'];
  Plotly.newPlot('p1_bar', [
    {{ type: 'bar', name: '3D Tuned EKF', x: rCats, y: [m1.ekf.pos_rmse_m, m1.ekf.glint_recovery_rmse_m, m1.ekf.pos_p95_m], marker: {{ color: '#C84B28' }} }},
    {{ type: 'bar', name: '3D 2-Model IMM', x: rCats, y: [m1.imm.pos_rmse_m, m1.imm.glint_recovery_rmse_m, m1.imm.pos_p95_m], marker: {{ color: '#7A4B94' }} }},
    {{ type: 'bar', name: '3D Split-KalmanNet', x: rCats, y: [m1.kalmannet.pos_rmse_m, m1.kalmannet.glint_recovery_rmse_m, m1.kalmannet.pos_p95_m], marker: {{ color: '#1E4D8C' }} }}
  ], baseLayout('Held-Out 3D Spherical Performance (512 Trajectories)', '', '3D Position Error (m)', {{ barmode: 'group', legend: {{ x: 0.02, y: 0.98 }} }}), CFG);

  /* ======================== LAB 02 (PARULA + km x kHz + VISIBLE NOISE FLOOR) ======================== */
  const p2 = D.p.lab02;
  const m2 = D.j2.metrics;
  const normT = p2.targets.filter(t => !t.masked_weak);
  const weakT = p2.targets.filter(t => t.masked_weak);

  Plotly.newPlot('p2_rdm', [
    {{
      type: 'heatmap', z: p2.rdm_last_db, x: p2.doppler_khz, y: p2.range_km,
      colorscale: PARULA, zmin: -5, zmax: 22,
      colorbar: {{ title: {{ text: 'Power (dB)', side: 'right' }}, thickness: 13, len: 0.9 }},
      hovertemplate: 'Doppler: %{{x:.2f}} kHz<br>Range: %{{y:.2f}} km<br>Power: %{{z:.1f}} dB<extra></extra>'
    }},
    {{
      type: 'scatter', mode: 'markers+text', name: 'Targets',
      x: normT.map(t => t.doppler_khz), y: normT.map(t => t.range_km),
      text: normT.map(t => t.snr_db + ' dB'), textposition: 'top right',
      textfont: {{ color: '#ffffff', size: 10 }},
      marker: {{ symbol: 'circle-open', size: 14, color: '#ffffff', line: {{ width: 2 }} }}
    }},
    {{
      type: 'scatter', mode: 'markers+text', name: 'Masked Weak Target',
      x: weakT.map(t => t.doppler_khz), y: weakT.map(t => t.range_km),
      text: weakT.map(t => 'Masked ' + t.snr_db + ' dB'), textposition: 'bottom right',
      textfont: {{ color: '#1E4D8C', size: 10 }},
      marker: {{ symbol: 'circle-open', size: 15, color: '#1E4D8C', line: {{ width: 2.3 }} }}
    }}
  ], baseLayout('Input RDM (Final CPI #8) — Parula · Physical km × kHz', 'Doppler Frequency (kHz)', 'Range (km)', {{
    margin: {{ l: 58, r: 68, t: 44, b: 46 }},
    legend: {{ x: 0.01, y: 0.99 }}
  }}), CFG);

  // Panel 2: Continuous LLR (dB) with VISIBLE noise floor + interactive switch to CA-CFAR (dB)
  const llrTrace = {{
    type: 'heatmap', name: '3D-CNN LLR (dB)', visible: true,
    z: p2.cnn_llr_db, x: p2.doppler_khz, y: p2.range_km, customdata: p2.cnn_prob,
    colorscale: PARULA, zmin: p2.cnn_llr_zmin, zmax: p2.cnn_llr_zmax,
    colorbar: {{ title: {{ text: 'LLR (dB)', side: 'right' }}, thickness: 13, len: 0.9 }},
    hovertemplate: 'Doppler: %{{x:.2f}} kHz<br>Range: %{{y:.2f}} km<br>3D-CNN LLR: %{{z:.1f}} dB<br>P(tgt): %{{customdata:.4f}}<extra></extra>'
  }};
  const cfarMapTrace = {{
    type: 'heatmap', name: '2D CA-CFAR (dB)', visible: false,
    z: p2.cfar_db, x: p2.doppler_khz, y: p2.range_km,
    colorscale: PARULA, zmin: -4, zmax: 18,
    colorbar: {{ title: {{ text: 'CFAR (dB)', side: 'right' }}, thickness: 13, len: 0.9 }},
    hovertemplate: 'Doppler: %{{x:.2f}} kHz<br>Range: %{{y:.2f}} km<br>CA-CFAR Ratio: %{{z:.1f}} dB<extra></extra>'
  }};
  Plotly.newPlot('p2_tbd', [
    llrTrace,
    cfarMapTrace,
    {{
      type: 'scatter', mode: 'markers', name: 'True Targets',
      x: p2.targets.map(t => t.doppler_khz), y: p2.targets.map(t => t.range_km),
      marker: {{ symbol: 'circle-open', size: 15, color: '#B91C1C', line: {{ width: 2.2 }} }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: '3D-CNN Det (@1e-4)',
      x: p2.cnn_det_khz, y: p2.cnn_det_km,
      marker: {{ symbol: 'cross-thin', size: 10, color: '#ffffff', line: {{ width: 2, color: '#ffffff' }} }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: 'CA-CFAR Det (@1e-4)',
      x: p2.cfar_det_khz, y: p2.cfar_det_km,
      marker: {{ symbol: 'x-thin', size: 9, color: '#f97316', line: {{ width: 2, color: '#f97316' }} }}
    }}
  ], baseLayout('3D-CNN TBD LLR (dB, Noise Floor Visible) vs. CA-CFAR', 'Doppler Frequency (kHz)', 'Range (km)', {{
    margin: {{ l: 58, r: 68, t: 54, b: 46 }},
    legend: {{ x: 0.01, y: 0.99 }},
    updatemenus: [{{
      type: 'buttons', direction: 'left', x: 0.99, xanchor: 'right', y: 1.13, yanchor: 'top',
      bgcolor: '#E8E5DD', bordercolor: '#C9C4B8', font: {{ color: '#161B22', size: 10.2 }},
      buttons: [
        {{ label: '3D-CNN LLR (dB)', method: 'update', args: [{{ visible: [true, false, true, true, true] }}, {{ title: '3D-CNN TBD LLR (dB, Noise Floor Visible) vs. CA-CFAR' }}] }},
        {{ label: '2D CA-CFAR (dB)', method: 'update', args: [{{ visible: [false, true, true, true, true] }}, {{ title: '2D CA-CFAR SNR Ratio (dB) vs. 3D-CNN Detections' }}] }}
      ]
    }}]
  }}), CFG);

  Plotly.newPlot('p2_roc', [
    {{ x: m2.pfa_grid, y: m2.roc_cfar, name: '2D CA-CFAR (AUC=' + m2.roc_auc_cfar.toFixed(3) + ')', line: {{ color: '#C84B28', width: 2.3, dash: 'dash' }} }},
    {{ x: m2.pfa_grid, y: m2.roc_cnn, name: '3D-CNN TBD (AUC=' + m2.roc_auc_cnn.toFixed(4) + ')', line: {{ color: '#1E4D8C', width: 2.8 }} }}
  ], baseLayout('Empirical ROC Curve (2.1M Clutter Cells)', 'Probability of False Alarm (Pfa)', 'Probability of Detection (Pd)', {{
    xaxis: {{ title: 'Probability of False Alarm (Pfa)', type: 'log', range: [-5, -1], gridcolor: '#E8E5DD' }},
    yaxis: {{ title: 'Probability of Detection (Pd)', range: [0, 1.04], gridcolor: '#E8E5DD' }},
    shapes: [{{ type: 'line', x0: 1e-4, x1: 1e-4, y0: 0, y1: 1.04, line: {{ color: '#B91C1C', width: 1.6, dash: 'dot' }} }}],
    annotations: [{{ x: Math.log10(1e-4), y: 0.15, text: 'Pfa = 1e-4', showarrow: false, xanchor: 'left', font: {{ color: '#B91C1C', size: 10.5 }} }}],
    legend: {{ x: 0.45, y: 0.15 }}
  }}), CFG);

  const snrs = Object.keys(m2.pd_vs_snr_cfar).map(Number).sort((a,b) => a - b);
  Plotly.newPlot('p2_snr', [
    {{ x: snrs, y: snrs.map(s => m2.pd_vs_snr_cfar[String(s)] * 100), mode: 'lines+markers', name: '2D CA-CFAR (Single CPI)', line: {{ color: '#C84B28', width: 2.2, dash: 'dash' }}, marker: {{ size: 7 }} }},
    {{ x: snrs, y: snrs.map(s => m2.pd_vs_snr_cnn[String(s)] * 100), mode: 'lines+markers', name: '3D-CNN TBD (8-CPI Stack)', line: {{ color: '#1E4D8C', width: 2.6 }}, marker: {{ size: 7, symbol: 'square' }} }}
  ], baseLayout('Pd vs. Single-CPI SNR (@ Pfa = 1e-4) · Masking: 99.7% vs 0.9%', 'Single-CPI Target SNR (dB)', 'Detection Probability Pd (%)', {{
    yaxis: {{ title: 'Detection Probability Pd (%)', range: [-2, 106], gridcolor: '#E8E5DD' }},
    legend: {{ x: 0.03, y: 0.96 }}
  }}), CFG);

  /* ======================== LAB 02b: DISTILLED (2+1)D ZU1CG TBD STUDENT ======================== */
  const m2b = D.j2b.metrics;
  const sc2b = m2b.showcase;
  const b2b = D.j2b.zu1cg_resource_budget;
  const c2b32 = b2b.hls_configs.balanced_u32;
  const c2b64 = b2b.hls_configs.fast_u64;

  const stInt8Trace = {{
    type: 'heatmap', name: '(2+1)D Student INT8 LLR (dB)', visible: true,
    z: sc2b.student_int8_llr_db, x: sc2b.doppler_khz, y: sc2b.range_km,
    colorscale: PARULA, zmin: sc2b.student_int8_llr_zmin, zmax: sc2b.student_int8_llr_zmax,
    colorbar: {{ title: {{ text: 'LLR (dB)', side: 'right' }}, thickness: 13, len: 0.9 }},
    hovertemplate: 'Doppler: %{{x:.2f}} kHz<br>Range: %{{y:.2f}} km<br>Student INT8 LLR: %{{z:.1f}} dB<extra></extra>'
  }};
  const teachLlrTrace = {{
    type: 'heatmap', name: '3D-CNN Teacher LLR (dB)', visible: false,
    z: sc2b.teacher_llr_db, x: sc2b.doppler_khz, y: sc2b.range_km,
    colorscale: PARULA, zmin: sc2b.teacher_llr_zmin, zmax: sc2b.teacher_llr_zmax,
    colorbar: {{ title: {{ text: 'LLR (dB)', side: 'right' }}, thickness: 13, len: 0.9 }},
    hovertemplate: 'Doppler: %{{x:.2f}} kHz<br>Range: %{{y:.2f}} km<br>Teacher LLR: %{{z:.1f}} dB<extra></extra>'
  }};
  const rdmIn2bTrace = {{
    type: 'heatmap', name: 'Input RDM Final CPI (dB)', visible: false,
    z: sc2b.rdm_last_db, x: sc2b.doppler_khz, y: sc2b.range_km,
    colorscale: PARULA, zmin: -5, zmax: 22,
    colorbar: {{ title: {{ text: 'Power (dB)', side: 'right' }}, thickness: 13, len: 0.9 }},
    hovertemplate: 'Doppler: %{{x:.2f}} kHz<br>Range: %{{y:.2f}} km<br>Power: %{{z:.1f}} dB<extra></extra>'
  }};
  Plotly.newPlot('p2b_llr', [
    stInt8Trace,
    teachLlrTrace,
    rdmIn2bTrace,
    {{
      type: 'scatter', mode: 'markers', name: 'True Targets',
      x: sc2b.targets.map(t => t.doppler_khz), y: sc2b.targets.map(t => t.range_km),
      marker: {{ symbol: 'circle-open', size: 15, color: '#B91C1C', line: {{ width: 2.2 }} }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: '(2+1)D INT8 Det (@1e-4)',
      x: sc2b.student_int8_det_khz, y: sc2b.student_int8_det_km,
      marker: {{ symbol: 'cross-thin', size: 10, color: '#ffffff', line: {{ width: 2, color: '#ffffff' }} }}
    }},
    {{
      type: 'scatter', mode: 'markers', name: 'CA-CFAR Det (@1e-4)',
      x: sc2b.cfar_det_khz, y: sc2b.cfar_det_km,
      marker: {{ symbol: 'x-thin', size: 9, color: '#f97316', line: {{ width: 2, color: '#f97316' }} }}
    }}
  ], baseLayout('(2+1)D Student INT8 Continuous LLR (dB · Parula · km × kHz)', 'Doppler Frequency (kHz)', 'Range (km)', {{
    margin: {{ l: 58, r: 68, t: 54, b: 46 }},
    legend: {{ x: 0.01, y: 0.99 }},
    updatemenus: [{{
      type: 'buttons', direction: 'left', x: 0.99, xanchor: 'right', y: 1.13, yanchor: 'top',
      bgcolor: '#E8E5DD', bordercolor: '#C9C4B8', font: {{ color: '#161B22', size: 10 }},
      buttons: [
        {{ label: 'Student INT8 LLR', method: 'update', args: [{{ visible: [true, false, false, true, true, true] }}, {{ title: '(2+1)D Student INT8 Continuous LLR (dB · Parula · km × kHz)' }}] }},
        {{ label: 'Teacher LLR', method: 'update', args: [{{ visible: [false, true, false, true, true, true] }}, {{ title: '3D-CNN Teacher Continuous LLR (dB · Parula · km × kHz)' }}] }},
        {{ label: 'Input RDM (dB)', method: 'update', args: [{{ visible: [false, false, true, true, true, true] }}, {{ title: 'Input RDM Final CPI #8 (dB · Parula · km × kHz)' }}] }}
      ]
    }}]
  }}), CFG);

  Plotly.newPlot('p2b_roc', [
    {{ x: m2b.pfa_grid, y: m2b.roc.cfar, name: '2D CA-CFAR (AUC=' + m2b.roc_auc.cfar.toFixed(4) + ')', line: {{ color: '#C84B28', width: 2.1, dash: 'dash' }} }},
    {{ x: m2b.pfa_grid, y: m2b.roc.teacher, name: '3D-CNN Teacher FP32 (AUC=' + m2b.roc_auc.teacher.toFixed(4) + ')', line: {{ color: '#1E4D8C', width: 2.8 }} }},
    {{ x: m2b.pfa_grid, y: m2b.roc.student_fp32, name: '(2+1)D Student FP32 (AUC=' + m2b.roc_auc.student_fp32.toFixed(4) + ')', line: {{ color: '#7A4B94', width: 2.2, dash: 'dashdot' }} }},
    {{ x: m2b.pfa_grid, y: m2b.roc.student_int8, name: '(2+1)D Student INT8 (AUC=' + m2b.roc_auc.student_int8.toFixed(4) + ')', line: {{ color: '#157F5B', width: 2.3, dash: 'dot' }} }}
  ], baseLayout('4-Way Empirical ROC (2.1M Clutter Cells)', 'Probability of False Alarm (Pfa)', 'Probability of Detection (Pd)', {{
    xaxis: {{ title: 'Probability of False Alarm (Pfa)', type: 'log', range: [-5, -1], gridcolor: '#E8E5DD' }},
    yaxis: {{ title: 'Probability of Detection (Pd)', range: [0, 1.04], gridcolor: '#E8E5DD' }},
    shapes: [{{ type: 'line', x0: 1e-4, x1: 1e-4, y0: 0, y1: 1.04, line: {{ color: '#B91C1C', width: 1.5, dash: 'dot' }} }}],
    annotations: [{{ x: Math.log10(1e-4), y: 0.14, text: 'Pfa = 1e-4', showarrow: false, xanchor: 'left', font: {{ color: '#B91C1C', size: 10.5 }} }}],
    legend: {{ x: 0.36, y: 0.08 }}
  }}), CFG);

  const snrs2b = Object.keys(m2b.pd_vs_snr.cfar).map(Number).sort((a,b) => a - b);
  Plotly.newPlot('p2b_snr', [
    {{ x: snrs2b, y: snrs2b.map(s => m2b.pd_vs_snr.cfar[String(s)] * 100), mode: 'lines+markers', name: '2D CA-CFAR', line: {{ color: '#C84B28', width: 2.1, dash: 'dash' }}, marker: {{ size: 6.5 }} }},
    {{ x: snrs2b, y: snrs2b.map(s => m2b.pd_vs_snr.teacher[String(s)] * 100), mode: 'lines+markers', name: '3D-CNN Teacher (1.10M)', line: {{ color: '#1E4D8C', width: 2.7 }}, marker: {{ size: 6.5, symbol: 'square' }} }},
    {{ x: snrs2b, y: snrs2b.map(s => m2b.pd_vs_snr.student_fp32[String(s)] * 100), mode: 'lines+markers', name: '(2+1)D Student FP32 (32.8k)', line: {{ color: '#7A4B94', width: 2.1, dash: 'dashdot' }}, marker: {{ size: 6.5, symbol: 'triangle-up' }} }},
    {{ x: snrs2b, y: snrs2b.map(s => m2b.pd_vs_snr.student_int8[String(s)] * 100), mode: 'lines+markers', name: '(2+1)D Student INT8 (42.1 KB)', line: {{ color: '#157F5B', width: 2.3, dash: 'dot' }}, marker: {{ size: 6.5, symbol: 'diamond' }} }}
  ], baseLayout('Pd vs. Single-CPI SNR (0–14 dB @ Pfa=1e-4) · ' + (m2b.low_snr_gain_retention_int8 * 100).toFixed(1) + '% Low-SNR Gain', 'Single-CPI Target SNR (dB)', 'Detection Probability Pd (%)', {{
    yaxis: {{ title: 'Detection Probability Pd (%)', range: [-2, 106], gridcolor: '#E8E5DD' }},
    legend: {{ x: 0.48, y: 0.06 }}
  }}), CFG);

  const s2bFePct = [
    b2b.stage2_radar_pl_frontend.dsp48e2 / b2b.zu1cg_total.dsp48e2 * 100,
    b2b.stage2_radar_pl_frontend.bram36k / b2b.zu1cg_total.bram36k * 100,
    b2b.stage2_radar_pl_frontend.lut / b2b.zu1cg_total.lut * 100,
    b2b.stage2_radar_pl_frontend.ff / b2b.zu1cg_total.ff * 100
  ];
  const fpgaCats2b = ['DSP48E2 (216)', 'BRAM36K (108)', 'LUTs (37.4k)', 'FFs (74.9k)'];
  Plotly.newPlot('p2b_fpga', [
    {{ type: 'bar', name: 'Stage 2 Radar Front-End', x: fpgaCats2b, y: s2bFePct, marker: {{ color: '#1E4D8C' }} }},
    {{ type: 'bar', name: '(2+1)D INT8 TBD (U=32: 22.6 ms @ 150 MHz)', x: fpgaCats2b, y: [c2b32.dsp_pct, c2b32.bram_pct, c2b32.lut_pct, c2b32.ff_pct], marker: {{ color: '#157F5B' }} }},
    {{ type: 'bar', name: 'Extra for U=64 (17.8 ms @ 100 MHz < 32 ms)', x: fpgaCats2b, y: [c2b64.dsp_pct - c2b32.dsp_pct, 0, c2b64.lut_pct - c2b32.lut_pct, c2b64.ff_pct - c2b32.ff_pct], marker: {{ color: '#C48A14' }} }}
  ], baseLayout('XCZU1CG Coexistence Budget (42.1 KB ROM = 8.7% BRAM36K · 0 LSB)', '', 'Fabric Utilization (%)', {{
    barmode: 'stack',
    yaxis: {{ title: 'Utilization (%)', range: [0, 75], gridcolor: '#E8E5DD' }},
    legend: {{ x: 0.34, y: 0.98 }}
  }}), CFG);

  /* ======================== LAB 03 ======================== */
  const p3 = D.p.lab03_05;
  const m3 = D.j3.metrics;
  Plotly.newPlot('p3_ts', [
    {{ x: p3.t_min, y: p3.bias_true_dph, name: 'True Thermal+Hyst Bias', line: {{ color: '#161B22', width: 2.4 }} }},
    {{ x: p3.t_min, y: p3.bias_poly3_dph, name: '3rd-Order Poly Fit', line: {{ color: '#C84B28', width: 1.7, dash: 'dash' }} }},
    {{ x: p3.t_min, y: p3.bias_fp32_dph, name: 'Causal Dilated TCN', line: {{ color: '#1E4D8C', width: 2.2 }} }},
    {{ x: p3.t_min, y: p3.T_degC, name: 'Die Temp (°C)', line: {{ color: 'rgba(244,63,94,0.65)', width: 1.4, dash: 'dot' }}, yaxis: 'y2' }}
  ], baseLayout('20-Min Thermal Cycle: Bias Tracking & Turn-On Drift', 'Elapsed Time (min)', 'Gyro Bias (°/hr)', {{
    yaxis2: {{ title: 'Temperature (°C)', overlaying: 'y', side: 'right', gridcolor: 'rgba(0,0,0,0)', color: '#B91C1C' }},
    margin: {{ l: 56, r: 58, t: 44, b: 46 }},
    legend: {{ x: 0.02, y: 0.04 }}
  }}), CFG);

  const s0 = p3.hyst_start_idx;
  const T_h = p3.T_degC.slice(s0);
  const b_raw_h = p3.bias_true_dph.slice(s0);
  const b_poly_res = b_raw_h.map((v, i) => v - p3.bias_poly3_dph[s0 + i]);
  const b_tcn_res  = b_raw_h.map((v, i) => v - p3.bias_fp32_dph[s0 + i]);
  Plotly.newPlot('p3_hyst', [
    {{ x: T_h, y: b_raw_h, name: 'Raw Hysteresis Loop', line: {{ color: '#B91C1C', width: 2 }} }},
    {{ x: T_h, y: b_poly_res, name: 'Poly-3 Residual (Open Loop)', line: {{ color: '#C84B28', width: 1.8, dash: 'dash' }} }},
    {{ x: T_h, y: b_tcn_res, name: 'Causal TCN Residual (Closed)', line: {{ color: '#1E4D8C', width: 2.2 }} }}
  ], baseLayout('Thermal Hysteresis Loop Closure (Heating vs. Cooling)', 'Temperature (°C)', 'Bias / Residual (°/hr)', {{ legend: {{ x: 0.02, y: 0.98 }} }}), CFG);

  Plotly.newPlot('p3_adev', [
    {{ x: p3.adev.taus_s, y: p3.adev.raw, name: 'Raw Uncompensated', line: {{ color: '#B91C1C', width: 2, dash: 'dot' }} }},
    {{ x: p3.adev.taus_s, y: p3.adev.poly3, name: '3rd-Order Poly', line: {{ color: '#C84B28', width: 2, dash: 'dash' }} }},
    {{ x: p3.adev.taus_s, y: p3.adev.fp32, name: 'Causal Dilated TCN', line: {{ color: '#1E4D8C', width: 2.6 }} }},
    {{ x: p3.adev.taus_s, y: p3.adev.noise_floor, name: 'ARW+RRW Floor', line: {{ color: '#5C6778', width: 1.5, dash: 'dot' }} }}
  ], baseLayout('IEEE Std 952 Overlapping Allan Deviation', 'Averaging Time τ (s)', 'Allan Deviation σ(τ) (°/hr)', {{
    xaxis: {{ title: 'Averaging Time τ (s)', type: 'log', gridcolor: '#E8E5DD' }},
    yaxis: {{ title: 'Allan Deviation σ(τ) (°/hr)', type: 'log', gridcolor: '#E8E5DD' }},
    legend: {{ x: 0.02, y: 0.04 }}
  }}), CFG);

  Plotly.newPlot('p3_bar', [
    {{ type: 'bar', name: 'Raw', x: ['Det Bias RMS', 'P99 Error', 'ADEV BI'], y: [m3.raw.det_rms_dph, m3.raw.p99_err_dph, m3.raw.adev_bi_dph], marker: {{ color: '#B91C1C' }} }},
    {{ type: 'bar', name: '3rd-Order Poly', x: ['Det Bias RMS', 'P99 Error', 'ADEV BI'], y: [m3.poly3.det_rms_dph, m3.poly3.p99_err_dph, m3.poly3.adev_bi_dph], marker: {{ color: '#C84B28' }} }},
    {{ type: 'bar', name: 'Causal TCN', x: ['Det Bias RMS', 'P99 Error', 'ADEV BI'], y: [m3.tcn.det_rms_dph, m3.tcn.p99_err_dph, m3.tcn.adev_bi_dph], marker: {{ color: '#1E4D8C' }} }}
  ], baseLayout('Held-Out Gyro Compensation Metrics (32 Cycles)', '', 'Rate Error (°/hr)', {{ barmode: 'group', legend: {{ x: 0.65, y: 0.98 }} }}), CFG);

  /* ======================== LAB 04 (TRUE 3D TRAJECTORY) ======================== */
  const p4 = D.p.lab04;
  const m4 = D.j4.metrics;
  Plotly.newPlot('p4_traj', [
    {{ type: 'scatter3d', mode: 'lines', name: 'True 3D Trajectory', x: p4.true_xyz[0], y: p4.true_xyz[1], z: p4.true_xyz[2], line: {{ color: '#161B22', width: 4 }} }},
    {{ type: 'scatter3d', mode: 'lines', name: '30s GNSS Outage Segment', x: p4.outage_true_xyz[0], y: p4.outage_true_xyz[1], z: p4.outage_true_xyz[2], line: {{ color: '#B91C1C', width: 6 }} }},
    {{ type: 'scatter3d', mode: 'lines', name: 'Fixed-Cov ESKF', x: p4.fixed_xyz[0], y: p4.fixed_xyz[1], z: p4.fixed_xyz[2], line: {{ color: '#C84B28', width: 2.8, dash: 'dash' }} }},
    {{ type: 'scatter3d', mode: 'lines', name: 'AI-IMU Adaptive ESKF', x: p4.ai_xyz[0], y: p4.ai_xyz[1], z: p4.ai_xyz[2], line: {{ color: '#1E4D8C', width: 4 }} }}
  ], layout3DTraj('3D Vehicle Trajectory (ΔZ = ' + p4.z_span_m + ' m · Default: 3D Iso)', p4.has_z_variation), CFG);

  const outRect = [{{ type: 'rect', x0: p4.outage_start_s, x1: p4.outage_end_s, y0: 0, y1: 1, yref: 'paper', fillcolor: 'rgba(244,63,94,0.12)', line: {{ width: 0 }} }}];
  Plotly.newPlot('p4_err', [
    {{ x: p4.t_s, y: p4.pos_err_fixed_m, name: 'Fixed ESKF Pos Err (m)', line: {{ color: '#C84B28', width: 2, dash: 'dash' }} }},
    {{ x: p4.t_s, y: p4.pos_err_ai_m, name: 'AI-IMU ESKF Pos Err (m)', line: {{ color: '#1E4D8C', width: 2.4 }} }},
    {{ x: p4.t_s, y: p4.att_err_fixed_deg, name: 'Fixed Att Err (°)', line: {{ color: '#B45309', width: 1.4, dash: 'dot' }}, yaxis: 'y2' }},
    {{ x: p4.t_s, y: p4.att_err_ai_deg, name: 'AI-IMU Att Err (°)', line: {{ color: '#157F5B', width: 1.6 }}, yaxis: 'y2' }}
  ], baseLayout('Position & Attitude Error (Shaded = 30s GNSS Outage)', 'Time (s)', '3D Position Error (m)', {{
    shapes: outRect,
    yaxis2: {{ title: '3D Attitude Error (°)', overlaying: 'y', side: 'right', gridcolor: 'rgba(0,0,0,0)', color: '#157F5B' }},
    margin: {{ l: 56, r: 58, t: 44, b: 46 }},
    legend: {{ x: 0.02, y: 0.98 }}
  }}), CFG);

  Plotly.newPlot('p4_scales', [
    {{ x: p4.t_s, y: p4.qa_scale, name: 'Q_acc Scale (Shocks/Vib)', line: {{ color: '#B91C1C', width: 1.8 }} }},
    {{ x: p4.t_s, y: p4.rg_scale, name: 'R_grav Scale', line: {{ color: '#7A4B94', width: 1.6, dash: 'dash' }} }},
    {{ x: p4.t_s, y: p4.p_zupt, name: 'Predicted p(ZUPT)', line: {{ color: '#157F5B', width: 2 }}, yaxis: 'y2' }}
  ], baseLayout('Learned Online Covariance Scales & ZUPT Detector', 'Time (s)', 'Noise Multiplier (×)', {{
    shapes: outRect,
    yaxis: {{ title: 'Noise Multiplier (×)', type: 'log', gridcolor: '#E8E5DD' }},
    yaxis2: {{ title: 'p(ZUPT)', overlaying: 'y', side: 'right', range: [-0.05, 1.15], gridcolor: 'rgba(0,0,0,0)', color: '#157F5B' }},
    margin: {{ l: 56, r: 58, t: 44, b: 46 }},
    legend: {{ x: 0.02, y: 0.98 }}
  }}), CFG);

  Plotly.newPlot('p4_nees', [
    {{ x: p4.t_s, y: p4.nees15_fixed, name: 'Fixed-Cov ESKF NEES', line: {{ color: '#C84B28', width: 1.8, dash: 'dash' }} }},
    {{ x: p4.t_s, y: p4.nees15_ai, name: 'AI-IMU Adaptive NEES', line: {{ color: '#1E4D8C', width: 2.2 }} }}
  ], baseLayout('15D NEES Consistency (Ideal = 15.0 · Clipped at 250)', 'Time (s)', '15-DOF NEES', {{
    shapes: outRect.concat([{{ type: 'line', x0: 0, x1: 70, y0: 15, y1: 15, line: {{ color: '#157F5B', width: 1.6, dash: 'dot' }} }}]),
    annotations: [{{ x: 68, y: 20, text: 'Ideal NEES = 15', showarrow: false, xanchor: 'right', font: {{ color: '#157F5B', size: 10.5 }} }}],
    legend: {{ x: 0.02, y: 0.98 }}
  }}), CFG);

  /* ======================== SECTION 5: ZU1CG INT8 GYRO TCN ======================== */
  const b5 = D.j5.zu1cg_resource_budget;
  const c16_5 = b5.hls_configs.balanced_u16;
  Plotly.newPlot('p5_ts', [
    {{ x: p3.t_min, y: p3.bias_true_dph, name: 'True Bias', line: {{ color: '#161B22', width: 2.2 }} }},
    {{ x: p3.t_min, y: p3.bias_poly3_dph, name: 'Poly-3 Baseline', line: {{ color: '#C84B28', width: 1.4, dash: 'dash' }} }},
    {{ x: p3.t_min, y: p3.bias_fp32_dph, name: 'GPU FP32 TCN', line: {{ color: '#1E4D8C', width: 2.5 }} }},
    {{ x: p3.t_min, y: p3.bias_int8_dph, name: 'ZU1CG INT8/Q6.10 C99', line: {{ color: '#157F5B', width: 1.8, dash: 'dot' }} }}
  ], baseLayout('GPU FP32 vs. ZU1CG INT8 C99 Streaming Bias Tracking', 'Elapsed Time (min)', 'Gyro Bias (°/hr)', {{ legend: {{ x: 0.02, y: 0.04 }} }}), CFG);

  Plotly.newPlot('p5_hist', [
    {{ type: 'bar', x: p3.int8_delta_hist.centers_dph, y: p3.int8_delta_hist.counts, name: 'INT8 − FP32', marker: {{ color: '#157F5B' }} }}
  ], baseLayout('FP32 → INT8/Q6.10 Residual (MAE = ' + D.j5.quantization_parity.mae_dph.toFixed(4) + ' °/hr · 0 LSB C99)', 'INT8 − FP32 Delta (°/hr)', 'Sample Count', {{ bargap: 0.04 }}), CFG);

  Plotly.newPlot('p5_adev', [
    {{ x: p3.adev.taus_s, y: p3.adev.raw, name: 'Raw', line: {{ color: '#B91C1C', width: 1.8, dash: 'dot' }} }},
    {{ x: p3.adev.taus_s, y: p3.adev.poly3, name: 'Poly-3', line: {{ color: '#C84B28', width: 1.8, dash: 'dash' }} }},
    {{ x: p3.adev.taus_s, y: p3.adev.fp32, name: 'GPU FP32 TCN', line: {{ color: '#1E4D8C', width: 2.8 }} }},
    {{ x: p3.adev.taus_s, y: p3.adev.int8, name: 'ZU1CG INT8 TCN (0.000 loss)', line: {{ color: '#157F5B', width: 1.9, dash: 'dashdot' }} }},
    {{ x: p3.adev.taus_s, y: p3.adev.noise_floor, name: 'Stochastic Floor', line: {{ color: '#5C6778', width: 1.3, dash: 'dot' }} }}
  ], baseLayout('Overlapping ADEV: Zero Degradation After INT8 Export', 'Averaging Time τ (s)', 'Allan Deviation σ(τ) (°/hr)', {{
    xaxis: {{ title: 'Averaging Time τ (s)', type: 'log', gridcolor: '#E8E5DD' }},
    yaxis: {{ title: 'Allan Deviation σ(τ) (°/hr)', type: 'log', gridcolor: '#E8E5DD' }},
    legend: {{ x: 0.02, y: 0.04 }}
  }}), CFG);

  const s1Pct = [
    b5.stage1_mems_hil_v4.dsp48e2 / b5.zu1cg_total.dsp48e2 * 100,
    b5.stage1_mems_hil_v4.bram36k / b5.zu1cg_total.bram36k * 100,
    b5.stage1_mems_hil_v4.lut / b5.zu1cg_total.lut * 100,
    b5.stage1_mems_hil_v4.ff / b5.zu1cg_total.ff * 100
  ];
  Plotly.newPlot('p5_fpga', [
    {{ type: 'bar', name: 'Stage 1 MEMS HIL v4', x: ['DSP48E2 (216)', 'BRAM36K (108)', 'LUTs (37.4k)', 'FFs (74.9k)'], y: s1Pct, marker: {{ color: '#1E4D8C' }} }},
    {{ type: 'bar', name: 'INT8 Causal TCN (U=16)', x: ['DSP48E2 (216)', 'BRAM36K (108)', 'LUTs (37.4k)', 'FFs (74.9k)'], y: [c16_5.dsp_pct, c16_5.bram_pct, c16_5.lut_pct, c16_5.ff_pct], marker: {{ color: '#157F5B' }} }}
  ], baseLayout('XCZU1CG Coexistence Budget (' + c16_5.latency_us_100mhz + ' µs @ 100 MHz)', '', 'Fabric Utilization (%)', {{ barmode: 'stack', yaxis: {{ title: 'Utilization (%)', range: [0, 85], gridcolor: '#E8E5DD' }}, legend: {{ x: 0.55, y: 0.98 }} }}), CFG);

  /* ======================== SECTION 6: ZU1CG INT8 3D SPLIT-KALMANNET ======================== */
  const m6 = D.j6.metrics;
  const b6 = D.j6.zu1cg_resource_budget;
  const c16_6 = b6.hls_configs.balanced_u16;
  const delta6Mm = (D.j6.quantization_parity.pos_rmse_degradation_m * 1000).toFixed(1);
  Plotly.newPlot('p6_traj', [
    {{ type: 'scatter3d', mode: 'markers', name: '3D Glint/Multipath', x: p1.meas_glint_xyz[0], y: p1.meas_glint_xyz[1], z: p1.meas_glint_xyz[2], marker: {{ size: 5.5, color: '#B91C1C', symbol: 'diamond' }} }},
    {{ type: 'scatter3d', mode: 'lines', name: 'True 3D Trajectory', x: p1.true_xyz[0], y: p1.true_xyz[1], z: p1.true_xyz[2], line: {{ color: '#161B22', width: 4 }} }},
    {{ type: 'scatter3d', mode: 'lines', name: '3D Tuned EKF', x: p1.ekf_xyz[0], y: p1.ekf_xyz[1], z: p1.ekf_xyz[2], line: {{ color: '#C84B28', width: 2.2, dash: 'dash' }} }},
    {{ type: 'scatter3d', mode: 'lines', name: 'GPU FP32 3D Split-KNet', x: p1.fp32_xyz[0], y: p1.fp32_xyz[1], z: p1.fp32_xyz[2], line: {{ color: '#1E4D8C', width: 4.5 }} }},
    {{ type: 'scatter3d', mode: 'lines', name: 'ZU1CG INT8 C99 (+' + delta6Mm + ' mm)', x: p1.int8_xyz[0], y: p1.int8_xyz[1], z: p1.int8_xyz[2], line: {{ color: '#157F5B', width: 3, dash: 'dot' }} }}
  ], layout3DTraj('3D FP32 vs. ZU1CG INT8 Trajectory (ΔZ = ' + p1.z_span_m + ' m · Default: 3D Iso)', p1.has_z_variation), CFG);

  Plotly.newPlot('p6_hist', [
    {{ type: 'bar', x: p1.int8_pos_delta_hist.centers_m, y: p1.int8_pos_delta_hist.counts, name: '|p_INT8 − p_FP32|', marker: {{ color: '#157F5B' }} }}
  ], baseLayout('Per-Dwell Position Delta (MAE = ' + D.j6.quantization_parity.pos_diff_mae_m.toFixed(4) + ' m · 0 LSB C99)', 'INT8 vs. FP32 Position Delta (m)', 'Dwell Count', {{ bargap: 0.04 }}), CFG);

  const reg6 = ['Overall', 'Nominal CV', 'High-G Turn', 'Glint Recov.', 'P95 Err'];
  Plotly.newPlot('p6_bar', [
    {{ type: 'bar', name: 'Tuned EKF', x: reg6, y: [m6.ekf.pos_rmse_m, m6.ekf.nominal_pos_rmse_m, m6.ekf.maneuver_pos_rmse_m, m6.ekf.glint_recovery_rmse_m, m6.ekf.pos_p95_m], marker: {{ color: '#C84B28' }} }},
    {{ type: 'bar', name: '2-Model IMM', x: reg6, y: [m6.imm.pos_rmse_m, m6.imm.nominal_pos_rmse_m, m6.imm.maneuver_pos_rmse_m, m6.imm.glint_recovery_rmse_m, m6.imm.pos_p95_m], marker: {{ color: '#7A4B94' }} }},
    {{ type: 'bar', name: 'GPU FP32', x: reg6, y: [m6.fp32.pos_rmse_m, m6.fp32.nominal_pos_rmse_m, m6.fp32.maneuver_pos_rmse_m, m6.fp32.glint_recovery_rmse_m, m6.fp32.pos_p95_m], marker: {{ color: '#1E4D8C' }} }},
    {{ type: 'bar', name: 'ZU1CG INT8', x: reg6, y: [m6.int8.pos_rmse_m, m6.int8.nominal_pos_rmse_m, m6.int8.maneuver_pos_rmse_m, m6.int8.glint_recovery_rmse_m, m6.int8.pos_p95_m], marker: {{ color: '#157F5B' }} }}
  ], baseLayout('Held-Out Regime RMSE: GPU FP32 vs. ZU1CG INT8 (512 Trajs)', '', 'Position Error (m)', {{ barmode: 'group', legend: {{ x: 0.02, y: 0.98 }} }}), CFG);

  const s2Pct = [
    b6.stage2_radar_pl_frontend.dsp48e2 / b6.zu1cg_total.dsp48e2 * 100,
    b6.stage2_radar_pl_frontend.bram36k / b6.zu1cg_total.bram36k * 100,
    b6.stage2_radar_pl_frontend.lut / b6.zu1cg_total.lut * 100,
    b6.stage2_radar_pl_frontend.ff / b6.zu1cg_total.ff * 100
  ];
  Plotly.newPlot('p6_fpga', [
    {{ type: 'bar', name: 'Stage 2 Radar Front-End', x: ['DSP48E2 (216)', 'BRAM36K (108)', 'LUTs (37.4k)', 'FFs (74.9k)'], y: s2Pct, marker: {{ color: '#1E4D8C' }} }},
    {{ type: 'bar', name: 'INT8 Split-KNet (U=16)', x: ['DSP48E2 (216)', 'BRAM36K (108)', 'LUTs (37.4k)', 'FFs (74.9k)'], y: [c16_6.dsp_pct, c16_6.bram_pct, c16_6.lut_pct, c16_6.ff_pct], marker: {{ color: '#157F5B' }} }}
  ], baseLayout('Stage 2 Radar Coexistence Budget (' + c16_6.latency_us_100mhz + ' µs @ 100 MHz)', '', 'Fabric Utilization (%)', {{ barmode: 'stack', yaxis: {{ title: 'Utilization (%)', range: [0, 70], gridcolor: '#E8E5DD' }}, legend: {{ x: 0.50, y: 0.98 }} }}), CFG);
}}

window.addEventListener('DOMContentLoaded', renderAll);
</script>
</body>
</html>
"""

    out_html = OUT_DIR / "gpu_dsp_ml_dashboard.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"[Dashboard] Built interactive Plotly HTML dashboard: {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_dashboard()
