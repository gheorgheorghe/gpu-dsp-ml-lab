#!/usr/bin/env python3
"""Validate prose training pairs against tech_voice_gate and build train/eval JSONL splits."""
from __future__ import annotations

import json
from pathlib import Path
import random
import re

from tech_voice_gate import evaluate_prose

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PAIRS_PATH = DATA_DIR / "prose_pairs.jsonl"
MY_WRITING_DIR = DATA_DIR / "my_writing"

SYSTEM_PROMPT = (
    "Rewrite dense, jargon-heavy technical drafts into clear, direct plain English. "
    "Keep every technical claim accurate and preserve real caveats, but move stacked numbers, "
    "parenthetical spec dumps, and acronym walls out of prose (let tables and charts hold exact decimals). "
    "Never invent new numbers, units, or claims not present in the source. "
    "Avoid AI cliches ('not X, it's Y', 'Why? Because...', 'delve', 'paradigm shift', 'seamlessly'). "
    "Output only the rewritten paragraph."
)


def load_pairs(path: Path) -> list[dict]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            rows.append(json.loads(ln))
    return rows


def collect_standalone_writing(folder: Path) -> list[dict]:
    samples: list[dict] = []
    for p in sorted(folder.glob("*")):
        if p.name.lower() == "readme.md" or p.suffix.lower() not in (".md", ".txt"):
            continue
        raw = p.read_text(encoding="utf-8")
        for idx, para in enumerate(re.split(r"\n\s*\n", raw)):
            txt = re.sub(r"\s+", " ", para).strip()
            if len(txt) < 60 or txt.startswith(("#", "```", "|")):
                continue
            sc, viols = evaluate_prose(txt)
            samples.append({
                "source_file": p.name,
                "para_idx": idx,
                "text": txt,
                "gate_score": sc,
                "violations": viols,
            })
    return samples


def main() -> None:
    pairs = load_pairs(PAIRS_PATH)
    print(f"Loaded {len(pairs)} before->after pairs from {PAIRS_PATH}")

    clean_pairs: list[dict] = []
    before_flagged = 0
    after_clean = 0
    for row in pairs:
        sc_b, v_b = evaluate_prose(row["before"])
        sc_a, v_a = evaluate_prose(row["after"], source=row["before"])
        if sc_b < 1.0:
            before_flagged += 1
        if sc_a == 1.0:
            after_clean += 1
        else:
            print(f"  [WARN] target '{row['id']}' scored {sc_a:.2f}: {v_a}")
        clean_pairs.append({
            "id": row["id"],
            "category": row.get("category", "prose"),
            "before": row["before"],
            "after": row["after"],
            "before_score": sc_b,
            "after_score": sc_a,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Rewrite this technical paragraph in clear plain English:\n\n{row['before']}"},
                {"role": "assistant", "content": row["after"]},
            ],
        })

    print(f"Gate check: {before_flagged}/{len(pairs)} 'before' drafts flagged dense/slop | {after_clean}/{len(pairs)} 'after' rewrites scored 1.00")

    rng = random.Random(42)
    shuffled = clean_pairs[:]
    rng.shuffle(shuffled)
    n_eval = max(2, min(len(shuffled) // 5, 25))
    eval_rows = shuffled[:n_eval]
    train_rows = shuffled[n_eval:]

    (DATA_DIR / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    (DATA_DIR / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")
    print(f"Wrote {len(train_rows)} train -> {DATA_DIR / 'train.jsonl'} | {len(eval_rows)} eval -> {DATA_DIR / 'eval.jsonl'}")

    exemplars = collect_standalone_writing(MY_WRITING_DIR)
    if exemplars:
        (DATA_DIR / "style_exemplars.jsonl").write_text("\n".join(json.dumps(r) for r in exemplars) + "\n", encoding="utf-8")
        print(f"Indexed {len(exemplars)} standalone user writing paragraphs -> {DATA_DIR / 'style_exemplars.jsonl'}")
    else:
        print(f"No user .txt/.md files in {MY_WRITING_DIR} yet (drop your writing samples there anytime).")


if __name__ == "__main__":
    main()
