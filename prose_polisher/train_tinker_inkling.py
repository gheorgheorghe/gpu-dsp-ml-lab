#!/usr/bin/env python3
"""Remote $0 Tinker Inkling-2-Mini (26.4B / 3.4B-active MoE) Technical Prose LoRA Trainer.

Directly adapted from poseljacob/Inkling-2-Mini-tweet-v5 (train_writer_v5.py, MIT):
  1. Stage 1 (SFT): Supervised LoRA fine-tuning of Inkling-2-Mini on your
     before->after technical prose pairs in data/train.jsonl.
  2. Stage 2 (ReST): Samples N rewrites per prompt, filters through our
     deterministic tech_voice_gate (zero number walls, zero AI slop, zero
     invented numbers), and trains one reinforcement-style polish pass on
     the clean winners.

Prerequisites:
    uv pip install tinker tinker-cookbook
    export TINKER_API_KEY=...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from build_dataset import SYSTEM_PROMPT
from tech_voice_gate import evaluate_prose

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
INKLING_MINI_MODEL = "thinkingmachines/Inkling-2-Mini"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


async def run_tinker_pipeline(args: argparse.Namespace) -> None:
    import tinker
    import torch
    from tinker import types
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    eval_rows = load_jsonl(DATA_DIR / "eval.jsonl")

    client = tinker.ServiceClient()
    training_client = await client.create_lora_training_client_async(
        base_model=args.base_model,
        rank=args.lora_r,
    )
    tok = get_tokenizer(args.base_model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(args.base_model), tok)

    def make_datum(before: str, after: str) -> types.Datum:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Rewrite this technical paragraph in clear plain English:\n\n{before}"},
            {"role": "assistant", "content": after},
        ]
        model_input, weights = renderer.build_supervised_example(msgs, effort=0.0)
        if not isinstance(weights, torch.Tensor):
            weights = torch.tensor(weights, dtype=torch.float32)
        return datum_from_model_input_weights(model_input, weights)

    # --- Stage 1: Supervised Fine-Tuning (SFT) ---
    print(f"[Tinker SFT] Training {args.base_model} (rank={args.lora_r}) on {len(train_rows)} pairs for {args.sft_epochs} epochs...")
    datums = [make_datum(r["before"], r["after"]) for r in train_rows]
    for ep in range(1, args.sft_epochs + 1):
        fwdbwd = await training_client.forward_backward_async(datums, loss_fn="cross_entropy")
        await training_client.optim_step_async(types.AdamParams(learning_rate=args.lr))
        res = await fwdbwd.result_async()
        print(f"  SFT epoch {ep}/{args.sft_epochs}: loss={res.metrics.get('loss:sum', 'ok')}")

    sft_ckpt = await training_client.save_weights_for_sampler_async(name="tech_prose_sft")
    sampler = client.create_sampling_client(model_path=sft_ckpt.path)
    print(f"Saved SFT checkpoint: {sft_ckpt.path}")

    # --- Stage 2: Voice-Gated ReST Rejection Sampling ---
    if args.rest_rounds > 0:
        print(f"[Tinker ReST] Sampling {args.k_samples} gated candidates per prompt...")
        winners: list[types.Datum] = []
        for r in train_rows:
            prompt = renderer.build_generation_prompt(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Rewrite this technical paragraph in clear plain English:\n\n{r['before']}"},
                ],
                effort=0.0,
            )
            resp = await sampler.sample_async(
                prompt=prompt,
                num_samples=args.k_samples,
                sampling_params=types.SamplingParams(max_tokens=320, temperature=0.7, stop=renderer.get_stop_sequences()),
            )
            for seq in resp.sequences:
                parsed, _ = renderer.parse_response(seq.tokens)
                cand = renderers.get_text_content(parsed).strip()
                sc, _ = evaluate_prose(cand, source=r["before"])
                if sc >= 1.0:
                    winners.append(make_datum(r["before"], cand))
                    break
        print(f"  ReST winners passing tech_voice_gate=1.00: {len(winners)}/{len(train_rows)}")
        if winners:
            await training_client.forward_backward_async(winners, loss_fn="cross_entropy")
            await training_client.optim_step_async(types.AdamParams(learning_rate=args.lr * 0.5))
            final_ckpt = await training_client.save_weights_for_sampler_async(name="tech_prose_rest_final")
            print(f"Saved ReST checkpoint: {final_ckpt.path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Inkling-2-Mini LoRA for technical prose via Tinker")
    ap.add_argument("--base-model", default=INKLING_MINI_MODEL)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--rest-rounds", type=int, default=1)
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--dry-run", action="store_true", help="Verify dataset and Tinker SDK availability without calling API")
    args = ap.parse_args()

    train_rows = load_jsonl(DATA_DIR / "train.jsonl")
    print(f"Tinker target: {args.base_model} | {len(train_rows)} train pairs")
    if args.dry_run:
        has_key = bool(os.environ.get("TINKER_API_KEY"))
        try:
            import tinker  # noqa: F401
            has_sdk = True
        except ImportError:
            has_sdk = False
        print(f"[DRY-RUN] tinker SDK installed: {has_sdk} | TINKER_API_KEY set: {has_key}")
        if not has_sdk:
            print("  Install with: uv pip install --python /gemini/gpu-dsp-ml-lab/.venv/bin/python tinker tinker-cookbook")
        return

    asyncio.run(run_tinker_pipeline(args))


if __name__ == "__main__":
    main()
