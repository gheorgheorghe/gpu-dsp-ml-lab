#!/usr/bin/env python3
"""Local RTX 5070 (8 GB VRAM) 4-bit QLoRA trainer for plain-English technical prose.

Trains a lightweight LoRA adapter on a dense 3B-4B instruct model (default:
Qwen/Qwen2.5-3B-Instruct, ~3.0 GB in 4-bit NF4 -> ~5.2 GB peak VRAM during QLoRA)
using your curated before->after pairs in data/train.jsonl.

Install optional HF dependencies once (into a dedicated venv or gpu-dsp-ml-lab/.venv):
    uv pip install transformers peft bitsandbytes accelerate datasets
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out" / "qlora_prose_adapter"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a local 4-bit QLoRA technical prose rewriter (8 GB VRAM safe)")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="Dense 3B-4B HF instruct model")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--dry-run", action="store_true", help="Check dataset, GPU VRAM, and dependencies without downloading weights")
    args = ap.parse_args()

    train_path = DATA_DIR / "train.jsonl"
    eval_path = DATA_DIR / "eval.jsonl"
    if not train_path.is_file():
        print(f"Missing {train_path}. Run build_dataset.py first.", file=sys.stderr)
        sys.exit(1)

    train_rows = load_jsonl(train_path)
    eval_rows = load_jsonl(eval_path) if eval_path.is_file() else []
    print(f"Dataset ready: {len(train_rows)} train, {len(eval_rows)} eval | Base model: {args.model}")
    if len(train_rows) < 25:
        print("Tip: 10-20 pairs work for a smoke test; add 40-100 of your own before->after examples in data/prose_pairs.jsonl for strong generalization.")

    import torch
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / (1024**3):.1f} GB VRAM) | bf16={torch.cuda.is_bf16_supported()}")
    else:
        print("WARNING: CUDA not detected; QLoRA requires an NVIDIA GPU.")

    if args.dry_run:
        missing = []
        for mod in ("transformers", "peft", "bitsandbytes", "accelerate", "datasets"):
            try:
                __import__(mod)
            except ImportError:
                missing.append(mod)
        if missing:
            print(f"[DRY-RUN] Missing optional HF packages: {', '.join(missing)}")
            print("  Install with: uv pip install --python /gemini/gpu-dsp-ml-lab/.venv/bin/python " + " ".join(missing))
        else:
            print("[DRY-RUN] All QLoRA packages present and ready to train!")
        return

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map="auto",
        attn_implementation="sdpa",
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def encode_row(row: dict) -> dict:
        msgs = row["messages"]
        prompt_only = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_ids = tok(prompt_only, add_special_tokens=False)["input_ids"]
        full = tok(full_text, truncation=True, max_length=args.max_len, add_special_tokens=False)
        labels = list(full["input_ids"])
        # Mask system + user prompt tokens so loss trains ONLY on the plain-English target prose
        mask_len = min(len(prompt_ids), len(labels))
        for i in range(mask_len):
            labels[i] = -100
        full["labels"] = labels
        return full

    train_ds = Dataset.from_list([encode_row(r) for r in train_rows])
    eval_ds = Dataset.from_list([encode_row(r) for r in eval_rows]) if eval_rows else None

    args.out.mkdir(parents=True, exist_ok=True)
    t_args = TrainingArguments(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch" if eval_ds is not None else "no",
        report_to="none",
        gradient_checkpointing=True,
    )

    trainer = Trainer(
        model=model,
        args=t_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
    )
    trainer.train()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved local QLoRA prose adapter -> {args.out}")


if __name__ == "__main__":
    main()
