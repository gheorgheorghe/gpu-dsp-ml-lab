#!/usr/bin/env python3
"""Remote $0 Tinker Inkling-2-Mini (26.4B / 3.4B-active MoE) Technical Prose LoRA Trainer.

Directly adapted from poseljacob/Inkling-2-Mini-tweet-v5 (train_writer_v5.py, MIT):
  1. Stage 1 (SFT): Minibatched supervised LoRA fine-tuning of Inkling-2-Mini
     on your before->after technical prose pairs in data/train.jsonl.
  2. Stage 2 (ReST): Samples N rewrites per prompt, filters through our
     deterministic tech_voice_gate (zero number walls, zero AI slop, zero
     invented numbers, zero thinking-tag leaks), and runs a refinement pass
     on the clean winners.
  3. Evaluation: Benchmarks the resulting Tinker LoRA checkpoint against
     data/eval.jsonl and the exact same 3 unseen study paragraphs in
     out/inkling_local_bench.json for a direct apples-to-apples comparison
     against local Inkling-2-Mini GGUF.

Prerequisites:
    uv pip install tinker tinker-cookbook tml-renderers
    tinker auth login   # or export TINKER_API_KEY=...
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path

from audit_dataset import _evaluate_possibly_bulleted
from build_dataset import SYSTEM_PROMPT as BASE_SYSTEM_PROMPT

V3_SYSTEM_PROMPT = (
    BASE_SYSTEM_PROMPT
    + " When a paragraph packs three or more distinct items, sites, or regimes, you may use a short 1-sentence lead "
    "followed by 2-3 concise '- ' bullets. If the input is already clear plain English with no clutter, keep it nearly unchanged."
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"
INKLING_MINI_FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def extract_clean_text(renderer, tokens: list[int]) -> tuple[str, bool]:
    """Return (assistant_text, is_valid_non_thinking)."""
    from tinker_cookbook import renderers

    parsed, term = renderer.parse_response(tokens)
    text = renderers.get_text_content(parsed).strip()
    # Reject raw thinking-channel leaks or truncated malformed sequences
    if "<|content_thinking|>" in text or "<|message_model|>" in text:
        # If there is a <|content_text|> block after thinking, extract it
        m = re.search(r"<\|content_text\|>([\s\S]*?)(?:<\|end_message\|>|$)", text)
        if m:
            text = m.group(1).strip()
        else:
            return "", False
    # Strip any trailing special control tokens if present
    text = re.sub(r"<\|[a-z_]+\|>", "", text).strip()
    return text, bool(text)


async def run_tinker_pipeline(args: argparse.Namespace) -> None:
    import tinker
    import torch
    from tinker import types
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.supervised.common import datum_from_model_input_weights
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    t0_all = time.time()
    rng = random.Random(args.seed)
    train_rows = load_jsonl(args.train_file)
    eval_rows = load_jsonl(args.eval_file)
    sys_prompt = V3_SYSTEM_PROMPT

    tok_model_id = args.base_model.split(":")[0]
    tok = get_tokenizer(tok_model_id)
    renderer_name = model_info.get_recommended_renderer_name(tok_model_id)
    renderer = renderers.get_renderer(renderer_name, tok)
    print(
        f"[Tinker] Base={args.base_model} | renderer={renderer_name} | rank={args.lora_r} | "
        f"train={len(train_rows)} | eval={len(eval_rows)} | bs={args.batch_size} | epochs={args.sft_epochs} | lr={args.lr}",
        flush=True,
    )

    client = tinker.ServiceClient()
    training_client = await client.create_lora_training_client_async(
        base_model=args.base_model,
        rank=args.lora_r,
    )

    def make_datum(before: str, after: str) -> types.Datum:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Rewrite this technical paragraph in clear plain English:\n\n{before}"},
            {"role": "assistant", "content": after},
        ]
        model_input, weights = renderer.build_supervised_example(msgs, effort=0.0)
        if not isinstance(weights, torch.Tensor):
            weights = torch.tensor(weights, dtype=torch.float32)
        return datum_from_model_input_weights(model_input, weights)

    def make_prompt(before: str):
        return renderer.build_generation_prompt(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Rewrite this technical paragraph in clear plain English:\n\n{before}"},
            ],
            effort=0.0,
        )

    # --- Stage 1: Minibatched Supervised Fine-Tuning (SFT) ---
    all_datums = [make_datum(r["before"], r["after"]) for r in train_rows]
    sft_history = []
    step_idx = 0
    total_steps = args.sft_epochs * ((len(all_datums) + args.batch_size - 1) // args.batch_size)
    print(f"[Tinker SFT] Training {len(all_datums)} pairs across {args.sft_epochs} epochs ({total_steps} grad steps)...", flush=True)

    for ep in range(1, args.sft_epochs + 1):
        t_ep = time.time()
        order = list(range(len(all_datums)))
        rng.shuffle(order)
        ep_loss_sum = 0.0
        n_batches = 0
        for i in range(0, len(order), args.batch_size):
            batch = [all_datums[j] for j in order[i : i + args.batch_size]]
            step_idx += 1
            # Linear LR decay from lr -> 0.2*lr over SFT steps
            lr_now = args.lr * (1.0 - 0.8 * (step_idx - 1) / max(total_steps - 1, 1))
            fb_fut = training_client.forward_backward(batch, loss_fn="cross_entropy")
            opt_fut = training_client.optim_step(adam_params=types.AdamParams(learning_rate=lr_now))
            res = await fb_fut
            await opt_fut
            ep_loss_sum += float(res.metrics.get("loss:sum", 0.0))
            n_batches += 1
        sft_history.append({"epoch": ep, "loss_sum": round(ep_loss_sum, 2), "lr": round(lr_now, 6), "wall_s": round(time.time() - t_ep, 2)})
        print(f"  SFT epoch {ep}/{args.sft_epochs}: loss_sum={ep_loss_sum:.1f} lr={lr_now:.2e} ({time.time() - t_ep:.1f}s)", flush=True)

    sft_ckpt = await training_client.save_weights_for_sampler(name=f"{args.ckpt_prefix}_sft")
    final_path = sft_ckpt.path
    print(f"Saved SFT checkpoint: {final_path}", flush=True)

    sampler = client.create_sampling_client(model_path=final_path)
    if hasattr(sampler, "result_async"):
        sampler = await sampler.result_async()

    # --- Stage 2: Voice-Gated ReST Rejection Sampling ---
    rest_summary = {"enabled": args.rest_rounds > 0, "winners": 0, "total": len(train_rows)}
    if args.rest_rounds > 0:
        print(f"[Tinker ReST] Sampling {args.k_samples} gated candidates per prompt across {len(train_rows)} train pairs...", flush=True)
        stop_seqs = renderer.get_stop_sequences()
        sp = types.SamplingParams(max_tokens=512, temperature=0.6, stop=stop_seqs)
        sample_futs = [
            sampler.sample(prompt=make_prompt(r["before"]), num_samples=args.k_samples, sampling_params=sp)
            for r in train_rows
        ]
        responses = await asyncio.gather(*sample_futs)
        winners: list[types.Datum] = []
        for r, resp in zip(train_rows, responses):
            for seq in resp.sequences:
                cand, ok = extract_clean_text(renderer, seq.tokens)
                if not ok:
                    continue
                sc, _ = _evaluate_possibly_bulleted(cand, r["before"])
                if sc >= 1.0:
                    winners.append(make_datum(r["before"], cand))
                    break
        rest_summary["winners"] = len(winners)
        print(f"  ReST winners passing tech_voice_gate=1.00: {len(winners)}/{len(train_rows)}", flush=True)
        if winners:
            for rr in range(1, args.rest_rounds + 1):
                rng.shuffle(winners)
                rr_loss = 0.0
                for i in range(0, len(winners), args.batch_size):
                    batch = winners[i : i + args.batch_size]
                    fb_fut = training_client.forward_backward(batch, loss_fn="cross_entropy")
                    opt_fut = training_client.optim_step(adam_params=types.AdamParams(learning_rate=args.lr * 0.25))
                    res = await fb_fut
                    await opt_fut
                    rr_loss += float(res.metrics.get("loss:sum", 0.0))
                print(f"  ReST round {rr}/{args.rest_rounds}: loss_sum={rr_loss:.1f} ({len(winners)} winners)", flush=True)
            final_ckpt = await training_client.save_weights_for_sampler(name=f"{args.ckpt_prefix}_rest")
            final_path = final_ckpt.path
            print(f"Saved ReST checkpoint: {final_path}", flush=True)
            sampler = client.create_sampling_client(model_path=final_path)
            if hasattr(sampler, "result_async"):
                sampler = await sampler.result_async()

    # --- Stage 3: Best-of-K Voice-Gated Evaluation on held-out eval + 3 unseen study paragraphs ---
    stop_seqs = renderer.get_stop_sequences()
    eval_sp = types.SamplingParams(max_tokens=512, temperature=0.45 if args.eval_k > 1 else 0.3, stop=stop_seqs)

    async def eval_batch(items: list[tuple[str, str]]) -> tuple[list[dict], float]:
        from tech_voice_gate import evaluate_prose
        t0 = time.time()
        futs = [
            sampler.sample(prompt=make_prompt(src), num_samples=args.eval_k, sampling_params=eval_sp)
            for _, src in items
        ]
        resps = await asyncio.gather(*futs)
        wall_total = round(time.time() - t0, 2)
        out_rows = []
        for (label, src), resp in zip(items, resps):
            sc_before, _ = evaluate_prose(src)
            best = None
            for seq in resp.sequences:
                cand, ok = extract_clean_text(renderer, seq.tokens)
                sc_after, flags_after = _evaluate_possibly_bulleted(cand, src) if ok else (0.0, ["thinking_leak_or_empty"])
                if best is None or sc_after > best[0]:
                    best = (sc_after, flags_after, len(seq.tokens), cand)
            assert best is not None
            sc_after, flags_after, n_tok, cand = best
            out_rows.append({
                "case": label,
                "before_score": sc_before,
                "after_score": sc_after,
                "after_flags": flags_after,
                "n_tokens": n_tok,
                "before": src,
                "after": cand,
            })
        return out_rows, wall_total

    print(f"[Tinker Eval] Evaluating {len(eval_rows)} held-out eval pairs (best-of-{args.eval_k})...", flush=True)
    eval_out, eval_wall_s = await eval_batch([(r.get("id", f"eval_{i}"), r["before"]) for i, r in enumerate(eval_rows)])
    eval_clean = sum(1 for r in eval_out if r["after_score"] >= 1.0)
    print(f"  Held-out eval: {eval_clean}/{len(eval_out)} clean (1.00) in {eval_wall_s}s", flush=True)

    study_out = []
    study_wall_s = 0.0
    local_bench_path = OUT_DIR / "inkling_local_bench.json"
    if local_bench_path.exists():
        local_cases = json.loads(local_bench_path.read_text(encoding="utf-8"))
        print(f"[Tinker Eval] Evaluating exact same {len(local_cases)} unseen study paragraphs (best-of-{args.eval_k})...", flush=True)
        study_out, study_wall_s = await eval_batch([(c["case"], c["before"]) for c in local_cases])
        study_clean = sum(1 for r in study_out if r["after_score"] >= 1.0)
        print(f"  Unseen study benchmark: {study_clean}/{len(study_out)} clean (1.00) in {study_wall_s}s", flush=True)
        for r in study_out:
            print(f"\n  CASE: {r['case']} -> score={r['after_score']:.2f} flags={r['after_flags']}\n    {r['after']}", flush=True)

    summary = {
        "base_model": args.base_model,
        "renderer": renderer_name,
        "train_file": str(args.train_file),
        "eval_file": str(args.eval_file),
        "lora_r": args.lora_r,
        "batch_size": args.batch_size,
        "sft_epochs": args.sft_epochs,
        "rest_rounds": args.rest_rounds,
        "eval_k": args.eval_k,
        "sft_checkpoint": sft_ckpt.path,
        "final_checkpoint": final_path,
        "total_wall_s": round(time.time() - t0_all, 2),
        "sft_history": sft_history,
        "rest_summary": rest_summary,
        "eval_clean": f"{eval_clean}/{len(eval_out)}",
        "eval_wall_s": eval_wall_s,
        "eval_results": eval_out,
        "study_bench_clean": f"{sum(1 for r in study_out if r['after_score'] >= 1.0)}/{len(study_out)}" if study_out else "n/a",
        "study_bench_wall_s": study_wall_s,
        "study_bench_results": study_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full Tinker run & benchmark to {args.out_json} ({summary['total_wall_s']}s total)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Inkling-2-Mini LoRA for technical prose via Tinker")
    ap.add_argument("--base-model", default=INKLING_MINI_FREE)
    ap.add_argument("--train-file", type=Path, default=DATA_DIR / "train_v3.jsonl")
    ap.add_argument("--eval-file", type=Path, default=DATA_DIR / "eval_v3.jsonl")
    ap.add_argument("--ckpt-prefix", default="tech_prose_v3")
    ap.add_argument("--out-json", type=Path, default=OUT_DIR / "tinker_inkling_v3_results.json")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--sft-epochs", type=int, default=3)
    ap.add_argument("--rest-rounds", type=int, default=1)
    ap.add_argument("--k-samples", type=int, default=4)
    ap.add_argument("--eval-k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true", help="Verify dataset and Tinker SDK availability without calling API")
    args = ap.parse_args()

    train_rows = load_jsonl(args.train_file)
    print(f"Tinker target: {args.base_model} | {len(train_rows)} train pairs ({args.train_file.name})")
    if args.dry_run:
        has_key = bool(os.environ.get("TINKER_API_KEY"))
        try:
            import tinker  # noqa: F401
            has_sdk = True
        except ImportError:
            has_sdk = False
        print(f"[DRY-RUN] tinker SDK installed: {has_sdk} | TINKER_API_KEY env set: {has_key}")
        return

    asyncio.run(run_tinker_pipeline(args))


if __name__ == "__main__":
    main()
