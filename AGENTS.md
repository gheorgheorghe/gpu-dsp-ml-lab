# `gpu-dsp-ml-lab` — GPU DSP & ML Radar Lab Rules

GPU-accelerated radar tracking (`01_kalmannet_radar_tracker.py`), multi-CPI 3D-CNN Track-Before-Detect (`02_radar_rdm_tbd_3dcnn.py`), gyro thermal hysteresis TCN (`03_gyro_thermal_hysteresis_tcn.py`), AI-IMU adaptive ESKF (`04_ai_imu_adaptive_eskf.py`), ZU1CG INT8 C99/HLS exports, and interactive dashboard (`build_gpu_lab_report.py` -> `out/gpu_dsp_ml_dashboard.html`).

## Visualization & Theme Standards

- **Default Light Theme (Mandatory):** Follow `/gemini/AGENTS.md` and `/gemini/report-theme/observatory_light.py`:
  - All Matplotlib PNG plots (`out/*.png`) MUST render on clean white (`#FFFFFF` figure/axes facecolor, `#161B22` ink, `#E8E5DD` grid, `#C9C4B8` spines, Observatory 6-series palette) — never dark `#0d1117`/`#0f1117` backgrounds.
  - `out/gpu_dsp_ml_dashboard.html` and all Plotly charts MUST default to Observatory Light (`--bg: #FAF9F6`, `--surface: #FFFFFF`, `--border: #E2DFD7`, `--ink: #161B22`, Plotly `paper_bgcolor: '#FFFFFF'`, `plot_bgcolor: '#FFFFFF'`, `gridcolor: '#E8E5DD'`).
  - Range-Doppler Maps (RDMs) must use physical units (`Range (km)`, `Doppler (kHz)`), MATLAB `parula` colorscale, and continuous dB/LLR surfaces.
- **Protect trained checkpoints:** Do not overwrite `out/*.pt` unless explicitly retraining.
