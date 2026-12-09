#!/usr/bin/env python3
"""1-Command Tinker Inkling-2-Mini Technical Prose Polisher CLI.

Uses your fine-tuned $0 Tinker Inkling-2-Mini LoRA checkpoint (defaulting to the
latest checkpoint in out/tinker_inkling_v3_results.json), samples K candidates
concurrently, and selects the cleanest rewrite passing tech_voice_gate.py.

Usage:
    .venv/bin/python prose_polisher/polish_tinker.py --text "Paste dense paragraph..."
    .venv/bin/python prose_polisher/polish_tinker.py --html path/to/study.html
    .venv/bin/python prose_polisher/polish_tinker.py --text "..." --k 4 --bullets
"""
from __future__ import annotations

import argparse
import asyncio
import html as html_lib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from audit_dataset import _evaluate_possibly_bulleted  # noqa: E402
from tech_voice_gate import evaluate_prose  # noqa: E402
from train_tinker_inkling import (  # noqa: E402
    INKLING_MINI_FREE,
    V3_SYSTEM_PROMPT,
    extract_clean_text,
)

DEFAULT_RESULTS_JSON = ROOT / "out" / "tinker_inkling_v3_results.json"


def _resolve_default_checkpoint() -> str:
    for p in (DEFAULT_RESULTS_JSON, ROOT / "out" / "tinker_inkling_results.json"):
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            ckpt = d.get("final_checkpoint")
            if ckpt:
                return ckpt
    raise FileNotFoundError(
        "No Tinker checkpoint found in prose_polisher/out/. Pass --model-path tinker://... or run train_tinker_inkling.py first."
    )


def _extract_failing_html_paragraphs(path: Path) -> list[tuple[str, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"<(script|style)\b[^>]*>[\s\S]*?</\1>", "", raw, flags=re.I)
    tasks: list[tuple[str, str]] = []
    for m in re.finditer(r"<p\b[^>]*>([\s\S]*?)</p>", raw, flags=re.I):
        line_no = raw[: m.start()].count("\n") + 1
        txt = html_lib.unescape(re.sub(r"<[^>]+>", " ", m.group(1)))
        txt = re.sub(r"\s+", " ", txt).strip()
        if len(txt) < 100:
            continue
        sc, _ = evaluate_prose(txt)
        if sc < 1.0:
            tasks.append((f"{path.name}:L{line_no} (before={sc:.2f})", txt))
    return tasks


async def polish_items(
    items: list[tuple[str, str]],
    model_path: str,
    base_model: str,
    k: int,
    temperature: float,
    prefer_bullets: bool,
) -> list[dict]:
    import tinker
    from tinker import types
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok_id = base_model.split(":")[0]
    tok = get_tokenizer(tok_id)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(tok_id), tok)
    stop_seqs = renderer.get_stop_sequences()

    client = tinker.ServiceClient()
    sampler = client.create_sampling_client(model_path=model_path)
    if hasattr(sampler, "result_async"):
        sampler = await sampler.result_async()

    user_prefix = (
        "Rewrite this technical paragraph as a crisp 1-sentence lead followed by 2-3 short '- ' bullets in clear plain English:\n\n"
        if prefer_bullets
        else "Rewrite this technical paragraph in clear plain English:\n\n"
    )
    sp = types.SamplingParams(max_tokens=512, temperature=temperature, stop=stop_seqs)

    t0 = time.time()
    futs = []
    for _, src in items:
        prompt = renderer.build_generation_prompt(
            [
                {"role": "system", "content": V3_SYSTEM_PROMPT},
                {"role": "user", "content": user_prefix + src},
            ],
            effort=0.0,
        )
        futs.append(sampler.sample(prompt=prompt, num_samples=k, sampling_params=sp))

    resps = await asyncio.gather(*futs)
    wall_s = round(time.time() - t0, 2)

    results: list[dict] = []
    for (label, src), resp in zip(items, resps):
        sc_before, flags_before = evaluate_prose(src)
        best = None
        for seq in resp.sequences:
            cand, ok = extract_clean_text(renderer, seq.tokens)
            if not ok:
                continue
            # Strip occasional 1-line meta-preamble if emitted before the rewrite
            cand = re.sub(
                r"^(?:[^\n]*?(?:here is (?:a |the )?(?:clearer|rewritten|plain-english|revised) version|rewrite)[^\n]*:\s*\n+)",
                "",
                cand,
                flags=re.I,
            ).strip()
            sc_after, flags_after = _evaluate_possibly_bulleted(cand, src)
            # Break ties by preferring concise rewrites with ratio <= 1.0
            ratio = len(cand.split()) / max(len(src.split()), 1)
            rank_key = (sc_after, -abs(ratio - 0.72))
            if best is None or rank_key > best[0]:
                best = (rank_key, sc_after, flags_after, cand)
        if best is None:
            sc_after, flags_after, cand = 0.0, ["no_valid_candidate"], ""
        else:
            _, sc_after, flags_after, cand = best
        results.append({
            "case": label,
            "before_score": sc_before,
            "before_flags": flags_before,
            "after_score": sc_after,
            "after_flags": flags_after,
            "wall_s_batch": wall_s,
            "before": src,
            "after": cand,
        })
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="1-command Tinker Inkling-2-Mini technical prose polisher")
    ap.add_argument("--model-path", default="", help="Tinker checkpoint URI (defaults to latest v3 checkpoint)")
    ap.add_argument("--base-model", default=INKLING_MINI_FREE)
    ap.add_argument("--text", default="", help="Single dense paragraph to rewrite")
    ap.add_argument("--html", nargs="+", type=Path, help="HTML file(s); rewrites all paragraphs failing tech_voice_gate")
    ap.add_argument("--k", type=int, default=4, help="Concurrent candidates per paragraph (best voice-gate wins)")
    ap.add_argument("--temp", type=float, default=0.45)
    ap.add_argument("--bullets", action="store_true", help="Request a 1-sentence lead + 2-3 bullets")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON path to save drafts")
    args = ap.parse_args()

    model_path = args.model_path or _resolve_default_checkpoint()
    items: list[tuple[str, str]] = []
    if args.text:
        items.append(("CLI input", args.text.strip()))
    elif args.html:
        for fp in args.html:
            if fp.exists():
                items.extend(_extract_failing_html_paragraphs(fp))
        if not items:
            print("All paragraphs in the specified HTML file(s) already pass tech_voice_gate (100% clean).")
            return
    else:
        ap.error("Provide --text '...' or --html <file.html>")

    results = asyncio.run(polish_items(items, model_path, args.base_model, args.k, args.temp, args.bullets))
    for r in results:
        if len(results) == 1 and args.text:
            print(r["after"])
            print(
                f"\n[tech_voice_gate: {r['before_score']:.2f} -> {r['after_score']:.2f} | "
                f"flags={r['after_flags']} | k={args.k} in {r['wall_s_batch']}s | ckpt={model_path.split('/')[-1]}]",
                file=sys.stderr,
            )
        else:
            print("\n" + "=" * 78)
            print(f"CASE: {r['case']} | {r['before_score']:.2f} -> {r['after_score']:.2f} | flags={r['after_flags']}")
            print(f"BEFORE:\n  {r['before']}")
            print(f"AFTER:\n  {r['after']}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved {len(results)} rewrites -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
