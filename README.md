# GPU DSP & ML Radar / IMU Lab (`gpu-dsp-ml-lab`)

GPU-accelerated radar tracking, Track-Before-Detect, MEMS gyroscope compensation, adaptive inertial navigation, bit-exact INT8 FPGA exports for the **Avnet ZUBoard 1CG (`XCZU1CG`)**, and a local technical prose polisher.

All four ML labs and distillation pipelines were trained and benchmarked on an **NVIDIA GeForce RTX 5070 Laptop GPU** (`8 GB` VRAM), with zero-float, heap-free C99/HLS exports verified bit-exact against Python fixed-point golden models.

---

## 1. Core GPU ML Labs

| Lab | Script | Problem & Architecture | Key Result vs. Classical Baseline | Params / Train Time / VRAM |
|---|---|---|---|---|
| **Lab 01** | `01_kalmannet_radar_tracker.py` | 3D Split-KalmanNet (`[r, az, el, r_dot]` → 6-state) under maneuvers & glint | **7.72 m** pos RMSE vs. **28.58 m** EKF and **33.43 m** 2-model IMM (`8.80 m` vs. `41.96 m` glint recovery) | `61.9k` · `171 s` · `575 MB` |
| **Lab 02** | `02_radar_rdm_tbd_3dcnn.py` | Multi-CPI (8-CPI) spatio-temporal 3D-CNN Track-Before-Detect | **97.1% Pd** at `Pfa = 1e-4` vs. **39.6%** 2D CA-CFAR (`100%` vs. `0%` strong-target masking recovery) | `1.10M` · `75 s` · `1.41 GB` |
| **Lab 03** | `03_gyro_thermal_hysteresis_tcn.py` | Strictly causal dilated TCN (`1021`-sample receptive field) for MEMS gyro thermal hysteresis | **3.79 °/hr** det. RMS vs. **22.66 °/hr** 3rd-order poly and **57.73 °/hr** raw (`0.0` causality leak) | `114.7k` · `60 s` · `886 MB` |
| **Lab 04** | `04_ai_imu_adaptive_eskf.py` | AI-IMU adaptive-covariance `SO(3)` Error-State EKF (`30 s` GNSS outage) | **3.54 m** outage pos RMSE vs. **13.02 m** fixed EKF (`-72.8%`); mean NEES `11.3` vs. `352.1` | `84.0k` · `13 s` · `701 MB` |

---

## 2. ZUBoard 1CG (`XCZU1CG`) Bit-Exact INT8 C99 & HLS Exports

Each target model is quantized to per-channel symmetric INT8 weights + fixed-point integer activations and compiled with `-std=c99 -Wall -Wextra -Werror -O2` (zero floating-point math, zero heap allocation, zero `-lm`).

| Export | Script | Quantization & Footprint | FP32 → INT8 Parity & Verification |
|---|---|---|---|
| **Distilled `(2+1)D` RDM TBD Student** | `02b_distill_tbd_2p1d_zu1cg.py` | `32.8k` params (`33.5×` smaller, `21.2×` fewer MACs than 3D-CNN teacher); `42.1 KB` ROM, `21` BRAM36k, `17.8 ms` @ 100 MHz (`fast_u64`) | **98.94% Pd** INT8 vs. **99.06%** FP32 at `Pfa = 1e-4`; **0 / 12,288** bin mismatches (`0` LSB max error) |
| **Gyro Thermal-Hysteresis TCN** | `export_gyro_tcn_zu1cg.py` | INT8 weights, `Q6.10` activations, integer `isqrt64` LayerNorm, 513-entry SiLU LUT | **3.89 °/hr** INT8 vs. **3.87 °/hr** FP32 det. RMS (`0.604 °/hr` ADEV floor match across 32 held-out cycles) |
| **3D Split-KalmanNet Tracker** | `export_kalmannet_zu1cg.py` | INT8 weights, `Q6.10` linear / `Q1.15` GRU (`256 B`/track) / `Q4.12` Kalman gain, `12.1 µs`/dwell host C99 | **7.73 m** INT8 vs. **7.72 m** FP32 pos RMSE; **0 / 354** dwell mismatches (`0` LSB max error) |

---

## 3. Technical Prose Polisher (`prose_polisher/`)

A deterministic linter and local/remote rewrite pipeline inspired by `Inkling-2-Mini-tweet-v5`, tuned specifically for clear engineering reports:

- **`tech_voice_gate.py`** — Flags number walls, parenthetical spec dumps, long sentences, acronym chains, AI-copywriter crutches, empty/truncated rewrites, and invented numbers.
- **`build_dataset.py` & `data/`** — 42 verified `before → after` pairs (`34` train / `8` eval) seeded from report rewrites and anonymized technical writing samples.
- **`train_local_qlora.py` & `polish_prose.py`** — Local 4-bit NF4 QLoRA fine-tuning on `Qwen/Qwen2.5-3B-Instruct` (`~73 s` on RTX 5070, `~25 tok/s` inference).
- **`polish_inkling_local.py`** — Runs `Inkling-2-Mini` (`26.4B / 3.4B-active` MoE, Unsloth `UD-IQ4_XS` 4-bit GGUF) locally via CUDA `llama-server` in hybrid GPU + RAM mode (`--cpu-moe --reasoning-effort none`, `~4.5–5.9 tok/s`, supports `--text`, `--html`, and `--benchmark-studies`).
- **`harvest_git_pairs.py`, `audit_dataset.py` & `build_v3_dataset.py`** — Extracts real `before → after` edits from git history, enforces a 6-gate deterministic + independent LLM factual-faithfulness audit (`dataset_review.html`), and builds leak-free document-split train/eval datasets (`101` curated `v3` pairs across 33 docs).
- **`train_tinker_inkling.py` & `polish_tinker.py`** — Remote `$0` Tinker LoRA SFT + voice-gated ReST trainer for `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`tml_v0` renderer) plus a 1-command `k=4` voice-gated CLI polisher (`~4.5 s`/para).

See [prose_polisher/README.md](prose_polisher/README.md) for dataset formatting and fine-tuning details.

---

## Quickstart

### Run GPU Labs, Verification Suite & Interactive Dashboard
```bash
# Run verification suite
.venv/bin/python test_gpu_lab.py

# Train individual labs (writes checkpoints/metrics/plots to out/)
.venv/bin/python 01_kalmannet_radar_tracker.py
.venv/bin/python 02_radar_rdm_tbd_3dcnn.py
.venv/bin/python 02b_distill_tbd_2p1d_zu1cg.py
.venv/bin/python 03_gyro_thermal_hysteresis_tcn.py
.venv/bin/python 04_ai_imu_adaptive_eskf.py

# Build interactive Observatory Light HTML dashboard -> out/gpu_dsp_ml_dashboard.html
.venv/bin/python build_gpu_lab_report.py
```

### Lint & Polish Technical Prose
```bash
# Lint any HTML study page (zero model downloads required)
.venv/bin/python prose_polisher/tech_voice_gate.py --lint-html path/to/study.html

# Polish failing paragraphs in an HTML study using local Inkling-2-Mini GGUF
.venv/bin/python prose_polisher/polish_inkling_local.py --html path/to/study.html --k 2

# Polish any paragraph or HTML study with your fine-tuned $0 Tinker Inkling-2-Mini v3 LoRA
.venv/bin/python prose_polisher/polish_tinker.py --text "Paste dense paragraph here..."
.venv/bin/python prose_polisher/polish_tinker.py --html path/to/study.html --k 4

# Retrain Inkling-2-Mini remotely on Tinker ($0 free PEFT tier)
.venv/bin/python prose_polisher/train_tinker_inkling.py --sft-epochs 3 --rest-rounds 1 --eval-k 4
```

---

## Repository Layout

- `01_kalmannet_radar_tracker.py` – `04_ai_imu_adaptive_eskf.py` — Core PyTorch GPU training and evaluation labs
- `02b_distill_tbd_2p1d_zu1cg.py`, `export_gyro_tcn_zu1cg.py`, `export_kalmannet_zu1cg.py` — INT8 quantization, bit-exact C99/HLS exporters, and ZU1CG resource budgets
- `build_gpu_lab_report.py`, `extract_plotly_data.py` — Interactive Plotly HTML dashboard generator
- `test_gpu_lab.py` — Automated verification tests
- `prose_polisher/` — Voice-gate linter, 42-pair dataset, local QLoRA, local `Inkling-2-Mini` GGUF runner, and Tinker LoRA trainer

> **Note:** Large binary artifacts (`out/*.pt`, `prose_polisher/models/*.gguf`, `prose_polisher/bin/`, and `prose_polisher/out/qlora_prose_adapter/`) are gitignored by design and recreated locally by the scripts above.
