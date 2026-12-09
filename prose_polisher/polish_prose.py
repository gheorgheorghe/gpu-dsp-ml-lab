#!/usr/bin/env python3
"""Best-of-N gated prose rewriter using your local QLoRA adapter + tech_voice_gate."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from build_dataset import SYSTEM_PROMPT
from tech_voice_gate import evaluate_prose

ROOT = Path(__file__).resolve().parent
DEFAULT_ADAPTER = ROOT / "out" / "qlora_prose_adapter"


def main() -> None:
    ap = argparse.ArgumentParser(description="Rewrite dense technical prose with local QLoRA + voice gate")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER, help="Path to trained QLoRA adapter (optional)")
    ap.add_argument("--n-samples", type=int, default=4, help="Best-of-N candidates filtered by tech_voice_gate")
    ap.add_argument("--text", type=str, help="Raw paragraph to rewrite (or pipe via stdin)")
    args = ap.parse_args()

    raw = args.text if args.text else sys.stdin.read().strip()
    if not raw:
        print("Pass --text '...' or pipe text on stdin.", file=sys.stderr)
        sys.exit(1)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map="auto",
        use_kernels=False,
    )
    if args.adapter and (args.adapter / "adapter_config.json").is_file():
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"[Loaded local QLoRA adapter: {args.adapter}]", file=sys.stderr)
    model.eval()

    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Rewrite this technical paragraph in clear plain English:\n\n{raw}"},
    ]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(model.device)

    best_text, best_score, best_viols = "", -1.0, []
    for i in range(args.n_samples):
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=260,
                do_sample=True,
                temperature=0.65,
                top_p=0.9,
                pad_token_id=tok.eos_token_id,
            )
        cand = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        sc, viols = evaluate_prose(cand, source=raw)
        print(f"  [cand {i+1}/{args.n_samples}] gate={sc:.2f} viols={viols}", file=sys.stderr)
        if sc > best_score:
            best_text, best_score, best_viols = cand, sc, viols
        if sc >= 1.0:
            break

    print(f"\n--- Best Rewrite (gate={best_score:.2f}, viols={best_viols or 'none'}) ---", file=sys.stderr)
    print(best_text)


if __name__ == "__main__":
    main()
