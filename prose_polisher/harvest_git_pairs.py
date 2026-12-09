#!/usr/bin/env python3
"""Harvest 100% real before->after prose edits from git history + clean pass-through controls.

Extracts genuine paragraph->paragraph and paragraph->bullet-list edits from
prose-cleanup commits in /gemini/zub1cg-dsp-lab (zero synthetic bloat), plus
already-clean pass-through negative controls so the model learns when NOT to
over-edit clear engineering writing.

Writes candidate JSONL to prose_polisher/out/harvested_candidates.jsonl for
audit_dataset.py and human review before touching data/train.jsonl.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tech_voice_gate import evaluate_prose  # noqa: E402

DEFAULT_REPO = Path("/gemini/zub1cg-dsp-lab")
DEFAULT_COMMITS = [
    "e8de5b5",  # 32 study files: plain-English prose pass
    "e115eba",  # gyro_land_video header -> bulleted list
    "421f672",  # hil_imu_ins_startracker header/Mission E/callouts -> bulleted lists
    "3fcedf8",  # hil_imu_ins_startracker plain-English rewrite
]


def _git_show(repo: Path, rev: str, path: str) -> str:
    res = subprocess.run(
        ["git", "-C", str(repo), "show", f"{rev}:{path}"],
        capture_output=True,
        text=True,
    )
    return res.stdout if res.returncode == 0 else ""


def _git_changed_html(repo: Path, commit: str) -> list[str]:
    res = subprocess.run(
        ["git", "-C", str(repo), "diff-tree", "--no-commit-id", "--name-only", "-r", commit],
        capture_output=True,
        text=True,
        check=True,
    )
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip().endswith(".html")]


def _clean_html_fragment(frag: str) -> str:
    # Convert <li> items into markdown bullets if a list is present
    if re.search(r"<li\b", frag, flags=re.I):
        # Extract any leading <p> before <ul>
        lead = ""
        m_ul = re.search(r"<ul\b", frag, flags=re.I)
        if m_ul and m_ul.start() > 0:
            pre = html_lib.unescape(re.sub(r"<[^>]+>", " ", frag[: m_ul.start()]))
            lead = re.sub(r"\s+", " ", pre).strip()
        items = []
        for m in re.finditer(r"<li\b[^>]*>([\s\S]*?)</li>", frag, flags=re.I):
            txt = html_lib.unescape(re.sub(r"<[^>]+>", " ", m.group(1)))
            txt = re.sub(r"\s+", " ", txt).strip()
            if txt:
                items.append(f"- {txt}")
        if items:
            return (lead + "\n" if lead else "") + "\n".join(items)
    txt = html_lib.unescape(re.sub(r"<[^>]+>", " ", frag))
    return re.sub(r"\s+", " ", txt).strip()


def _extract_prose_blocks(html_doc: str) -> list[tuple[str, str]]:
    """Extract ordered narrative blocks (<p>, hero bullet lists, or compact <p>+<ul> pairs)."""
    cleaned = re.sub(r"<(script|style)\b[^>]*>[\s\S]*?</\1>", "", html_doc, flags=re.I)
    pat = re.compile(
        r"(<p\b[^>]*>[\s\S]*?</p>\s*<ul\b[^>]*>[\s\S]*?</ul>|<p\b[^>]*>[\s\S]*?</p>|<ul\b[^>]*class=\"[^\"]*hero-(?:bullets|list)[^\"]*\"[^>]*>[\s\S]*?</ul>)",
        flags=re.I,
    )
    blocks: list[tuple[str, str]] = []
    for m in pat.finditer(cleaned):
        raw_blk = m.group(1)
        if 'class="photo-credit"' in raw_blk or "Provenance receipt:" in raw_blk:
            continue
        # If matched <p>+<ul> where the <ul> is huge (>5 items or >700 chars), keep only the <p> part
        if re.match(r"<p\b", raw_blk, flags=re.I) and "<ul" in raw_blk.lower():
            li_count = len(re.findall(r"<li\b", raw_blk, flags=re.I))
            if li_count > 5 or len(raw_blk) > 1200:
                m_p = re.match(r"(<p\b[^>]*>[\s\S]*?</p>)", raw_blk, flags=re.I)
                if m_p:
                    raw_blk = m_p.group(1)
        txt = _clean_html_fragment(raw_blk)
        if len(txt) < 85:
            continue
        shape = "bullets" if ("\n- " in txt or txt.startswith("- ")) else "paragraph"
        blocks.append((shape, txt))
    return blocks


def _extract_js_callout_pairs(before_html: str, after_html: str, doc_name: str, commit: str) -> list[dict]:
    """Extract JS-rendered callout innerHTML edits (e.g., autoInsightBar, f737InsightBar, bqmInsightBar)."""
    pat = re.compile(r"document\.getElementById\(['\"](\w+(?:InsightBar|GapNote))['\"]\)\.innerHTML\s*=\s*([\s\S]*?);\n")
    b_map = {m.group(1): m.group(2) for m in pat.finditer(before_html)}
    a_map = {m.group(1): m.group(2) for m in pat.finditer(after_html)}

    def _de_js(expr: str) -> str:
        # Join template literals and replace ${...} with clean placeholder numbers/text only if minimal
        if "${" in expr:
            return ""
        parts = re.findall(r"`([\s\S]*?)`", expr)
        joined = "".join(parts)
        return _clean_html_fragment(joined)

    out = []
    for key in sorted(set(b_map) & set(a_map)):
        if b_map[key] == a_map[key]:
            continue
        b_txt = _de_js(b_map[key])
        a_txt = _de_js(a_map[key])
        if len(b_txt) >= 90 and len(a_txt) >= 50 and b_txt != a_txt:
            shape = "bullets" if ("\n- " in a_txt or a_txt.startswith("- ")) else "paragraph"
            out.append({
                "id": f"git_{commit}_{Path(doc_name).stem}_{key}",
                "source_group": "git_real_edit",
                "doc_group": Path(doc_name).name,
                "commit": commit,
                "shape": shape,
                "before": b_txt,
                "after": a_txt,
                "notes": f"Real JS callout edit from {doc_name} ({commit})",
            })
    return out


def _pair_changed_blocks(
    before_blocks: list[tuple[str, str]],
    after_blocks: list[tuple[str, str]],
    doc_name: str,
    commit: str,
) -> list[dict]:
    b_texts = [t for _, t in before_blocks]
    a_texts = [t for _, t in after_blocks]
    sm = SequenceMatcher(None, b_texts, a_texts)
    pairs: list[dict] = []
    pair_idx = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "replace":
            continue
        b_slice = before_blocks[i1:i2]
        a_slice = after_blocks[j1:j2]
        # 1-to-1 matched replacements, or match by highest token overlap inside small replace hunks
        if len(b_slice) == len(a_slice):
            matched = list(zip(b_slice, a_slice))
        else:
            matched = []
            used_a: set[int] = set()
            for b_item in b_slice:
                b_toks = set(re.findall(r"[a-z0-9]{3,}", b_item[1].lower()))
                best_j, best_ov = -1, 0.0
                for j, a_item in enumerate(a_slice):
                    if j in used_a:
                        continue
                    a_toks = set(re.findall(r"[a-z0-9]{3,}", a_item[1].lower()))
                    ov = len(b_toks & a_toks) / max(len(b_toks | a_toks), 1)
                    if ov > best_ov:
                        best_ov, best_j = ov, j
                if best_j >= 0 and best_ov >= 0.18:
                    used_a.add(best_j)
                    matched.append((b_item, a_slice[best_j]))
        for (_b_shape, b_txt), (a_shape, a_txt) in matched:
            if b_txt == a_txt:
                continue
            # Require meaningful topical overlap (avoid unrelated block swaps)
            b_toks = set(re.findall(r"[a-z0-9]{3,}", b_txt.lower()))
            a_toks = set(re.findall(r"[a-z0-9]{3,}", a_txt.lower()))
            ov = len(b_toks & a_toks) / max(min(len(b_toks), len(a_toks)), 1)
            if ov < 0.25:
                continue
            pair_idx += 1
            pairs.append({
                "id": f"git_{commit}_{Path(doc_name).stem}_{pair_idx:02d}",
                "source_group": "git_real_edit",
                "doc_group": Path(doc_name).name,
                "commit": commit,
                "shape": a_shape,
                "before": b_txt,
                "after": a_txt,
                "notes": f"Real prose edit from {doc_name} ({commit})",
            })
    return pairs


def harvest_passthrough_controls(my_writing_dir: Path, max_controls: int = 14) -> list[dict]:
    """Select already-clean paragraphs from user's own writing as pass-through negative controls."""
    controls: list[dict] = []
    if not my_writing_dir.exists():
        return controls
    for fp in sorted(my_writing_dir.glob("*.txt")):
        paras = [p.strip() for p in re.split(r"\n\s*\n", fp.read_text(encoding="utf-8")) if p.strip()]
        taken = 0
        for idx, p in enumerate(paras, 1):
            p = re.sub(r"\s+", " ", p)
            if len(p) < 110 or len(p) > 480:
                continue
            sc, flags = evaluate_prose(p)
            if sc >= 1.0 and not flags:
                controls.append({
                    "id": f"ctrl_{fp.stem}_{idx:02d}",
                    "source_group": "passthrough_control",
                    "doc_group": fp.name,
                    "commit": "user_writing",
                    "shape": "passthrough",
                    "before": p,
                    "after": p,
                    "notes": f"Clean pass-through control from {fp.name} (teaches model not to over-edit clean prose)",
                })
                taken += 1
                if taken >= 4 or len(controls) >= max_controls:
                    break
        if len(controls) >= max_controls:
            break
    return controls


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest real before->after prose edits from git history")
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--commits", nargs="+", default=DEFAULT_COMMITS)
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "harvested_candidates.jsonl")
    ap.add_argument("--max-controls", type=int, default=14)
    args = ap.parse_args()

    harvested: list[dict] = []
    for commit in args.commits:
        files = _git_changed_html(args.repo, commit)
        for rel in files:
            before_html = _git_show(args.repo, f"{commit}~1", rel)
            after_html = _git_show(args.repo, commit, rel)
            if not before_html or not after_html:
                continue
            b_blocks = _extract_prose_blocks(before_html)
            a_blocks = _extract_prose_blocks(after_html)
            harvested.extend(_pair_changed_blocks(b_blocks, a_blocks, rel, commit))
            harvested.extend(_extract_js_callout_pairs(before_html, after_html, rel, commit))

    controls = harvest_passthrough_controls(ROOT / "data" / "my_writing", max_controls=args.max_controls)
    all_rows = harvested + controls

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    n_bul = sum(1 for r in harvested if r["shape"] == "bullets")
    n_par = sum(1 for r in harvested if r["shape"] == "paragraph")
    print(f"Harvested {len(harvested)} real git pairs ({n_par} paragraph, {n_bul} bullets) + {len(controls)} pass-through controls -> {args.out}")


if __name__ == "__main__":
    main()
