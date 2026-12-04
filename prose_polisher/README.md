# Technical Prose Polisher (Voice Gate + Local QLoRA + Tinker Inkling-2-Mini)

Inspired by [`poseljacob/Inkling-2-Mini-tweet-v5`](https://huggingface.co/poseljacob/Inkling-2-Mini-tweet-v5) (MIT), adapted specifically for engineering studies and technical reports.

## What's Inside

- **`tech_voice_gate.py`** — Deterministic linter that catches number-wall paragraphs, parenthetical spec dumps (`(7.2 dps · 9–24 Hz · 2.2g)`), acronym walls, AI-copywriter crutches (`"not X, it's Y"`, `"Why? Because..."`, buzzwords), and invented numbers on rewrites.
- **`data/prose_pairs.jsonl`** — Seeded with 12 real `before -> after` rewrites from our HIL IMU report. Add your own pairs here or drop raw `.txt`/`.md` samples in `data/my_writing/`.
- **`build_dataset.py`** — Validates every pair through `tech_voice_gate.py` and writes `data/train.jsonl` + `data/eval.jsonl`.
- **`train_local_qlora.py` & `polish_prose.py`** — Local 4-bit QLoRA trainer & best-of-N gated rewriter sized for this machine's **RTX 5070 Laptop GPU (8 GB VRAM)** using a dense 3B–4B instruct model (`Qwen/Qwen2.5-3B-Instruct`).
- **`train_tinker_inkling.py`** — Remote Tinker LoRA trainer (SFT + voice-gated ReST) for the 26.4B / 3.4B-active **`Inkling-2-Mini`** model.

## Quickstart

### 1. Lint any HTML report right now (zero extra downloads)
```bash
/gemini/gpu-dsp-ml-lab/.venv/bin/python prose_polisher/tech_voice_gate.py \
  --lint-html /gemini/zub1cg-dsp-lab/studies/hil_imu_ins_startracker.html
```

### 2. Contribute your training data & rebuild splits
Append `{"id": "...", "category": "intro", "before": "...", "after": "..."}` lines to `data/prose_pairs.jsonl` (aim for 40–100 examples for strong style transfer), or drop `.md`/`.txt` samples in `data/my_writing/`, then run:
```bash
/gemini/gpu-dsp-ml-lab/.venv/bin/python prose_polisher/build_dataset.py
```

### 3. Train locally on RTX 5070 (8 GB VRAM)
```bash
uv pip install --python /gemini/gpu-dsp-ml-lab/.venv/bin/python transformers peft bitsandbytes accelerate datasets
/gemini/gpu-dsp-ml-lab/.venv/bin/python prose_polisher/train_local_qlora.py --epochs 4
/gemini/gpu-dsp-ml-lab/.venv/bin/python prose_polisher/polish_prose.py --text "Paste dense paragraph here..."
```

### 4. Or train `Inkling-2-Mini` remotely on Tinker
```bash
uv pip install --python /gemini/gpu-dsp-ml-lab/.venv/bin/python tinker tinker-cookbook
export TINKER_API_KEY="your-key"
/gemini/gpu-dsp-ml-lab/.venv/bin/python prose_polisher/train_tinker_inkling.py
```
