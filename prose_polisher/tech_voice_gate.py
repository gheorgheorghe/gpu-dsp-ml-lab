#!/usr/bin/env python3
"""Technical Prose Voice Gate & Factual Numeric Guard.

Adapted from poseljacob/Inkling-2-Mini-tweet-v5 (voice_gate_v3/v5, MIT) for
engineering studies, hardware reports, and technical documentation:
  1. Catches number-wall prose (too many inline numbers per sentence, stacked
     parenthetical spec dumps like '(7.2 dps · 9-24 Hz · 2.2g)', long run-ons).
  2. Catches AI-copywriter crutches & slop ('not X, it's Y' antithesis,
     'Why? Because...', 'delve', 'game-changer', 'seamlessly', em-dash spam).
  3. Enforces factual numeric grounding on rewrites (never invent numbers that
     were absent from the source paragraph, while allowing clean rounding).
  4. Directly lints any HTML or Markdown report and prints concrete fixes.
"""
from __future__ import annotations

import argparse
from html.parser import HTMLParser
import math
from pathlib import Path
import re
import sys

# --- 1. AI-copywriter & slop patterns (adapted from voice_gate_v3 / v5) ---
ANTITHESIS_PATTERNS: list[tuple[str, str]] = [
    (
        "not_x_its_y",
        r"\b(?:it(?:'s|’s| is)|that(?:'s|’s| is)|this is|they(?:'re|’re| are))\s+not\s+"
        r"[^.!?\n]{2,65}[.,;:\n]+\s*(?:it(?:'s|’s| is)|that(?:'s|’s| is)|this is|they(?:'re|’re| are))\b",
    ),
    (
        "isnt_x_its_y",
        r"\b(?:isn't|isn’t|aren't|aren’t|wasn't|wasn’t)\s+[^.!?\n]{2,65}[.,;:\n]+\s*"
        r"(?:it(?:'s|’s| is| was)|they(?:'re|’re| are| were)|that(?:'s|’s| is| was))\b",
    ),
    ("less_x_more_y", r"\bless\s+(?:about\s+)?[A-Za-z0-9\s-]{2,30},\s*more\s+(?:about\s+)?[A-Za-z0-9\s-]{2,30}"),
    ("not_a_closer", r"\bis\s+a\s+[a-z -]{2,24},\s*not\s+a\s+[a-z -]{2,24}\.?\s*$"),
]

AI_CRUTCH_PATTERNS: list[tuple[str, str]] = [
    ("why_because_qa", r"(?:^|\n)\s*why\?\s+because\b"),
    ("heres_how", r"\bhere(?:'s|’s| is)\s+how\s+to\s+do\s+it\b"),
    ("thats_it_closer", r"\bthat(?:'s|’s)\s+it\.\s*that(?:'s|’s)\s+the\b"),
    ("still_underrated", r"\bis\s+still\s+underrated\.?\s*$"),
    (
        "ai_buzzword",
        r"\b(?:revolutionize|game[- ]changer|tapestry|delve|seamlessly|unlock the power|"
        r"supercharge|elevate your|in today's fast[- ]paced|paradigm shift|synergy|"
        r"it(?:'s| is) worth noting that|needless to say|let(?:'s| us) dive in)\b",
    ),
    ("meta_preamble", r"^(?:here(?:'s| is) (?:a |the )?(?:rewritten|polished|plain[- ]english)|sure[,!:]|certainly[,!:])"),
    ("placeholder", r"\[(?:insert|todo|link|number|value|metric)[^\]]*\]"),
]

# --- 2. Technical prose density patterns ---
NUM_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?\d+(?:[.,]\d+)?(?:\s*(?:%|x|×|°|\"|'|µm|mm|cm|m|km|nm|ms|s|min|hr|Hz|kHz|MHz|GHz|dps|dph|px|kt|g|dB|dBsm|e-))?(?![A-Za-z0-9_])")
PAREN_RE = re.compile(r"\(([^()]{6,180})\)")
ACRONYM_RE = re.compile(r"\b(?:[A-Z]{2,}[0-9A-Z_-]*|[A-Z]+[a-z]*-[A-Z0-9]+)\b")
WORD_RE = re.compile(r"[A-Za-z0-9']+")

SMALL_INTEGERS = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0}
NUMBER_WORDS = {
    "zero": 0.0, "one": 1.0, "two": 2.0, "three": 3.0, "four": 4.0,
    "five": 5.0, "six": 6.0, "seven": 7.0, "eight": 8.0, "nine": 9.0, "ten": 10.0,
    "fifteen": 15.0, "twenty": 20.0, "thirty": 30.0, "sixty": 60.0, "hundred": 100.0,
}


def _split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text.strip())
    if not clean:
        return []
    # Split on sentence-ending punctuation followed by space + uppercase/quote
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", clean)
    return [p.strip() for p in parts if p.strip()]


def _extract_floats(text: str) -> list[float]:
    vals: list[float] = []
    for raw in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text):
        try:
            vals.append(float(raw.replace(",", "")))
        except ValueError:
            pass
    low = text.lower()
    for word, val in NUMBER_WORDS.items():
        if re.search(rf"\b{word}\b", low):
            vals.append(val)
    return vals


def factual_number_violations(source: str, rewrite: str) -> list[str]:
    """Flag numbers introduced in a rewrite that cannot be traced to the source text."""
    if not source.strip():
        return []
    src_vals = _extract_floats(source)
    if not src_vals:
        src_vals = []
    viols: list[str] = []
    for raw in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", rewrite):
        val = float(raw.replace(",", ""))
        if val in SMALL_INTEGERS:
            continue
        # Match exact, rounded (within 6% relative or <= 0.6 abs), or unit-scaled (x1000, /1000, x60, /60)
        matched = False
        for sv in src_vals:
            for factor in (1.0, 1000.0, 1e-3, 100.0, 1e-2, 60.0, 1.0 / 60.0):
                target = sv * factor
                if abs(val - target) <= max(0.6, 0.06 * abs(target)):
                    matched = True
                    break
            if matched:
                break
        if not matched:
            viols.append(f"invented_number:{raw}")
    return viols


def evaluate_prose(
    text: str,
    source: str = "",
    *,
    max_nums_per_sentence: int = 3,
    max_words_per_sentence: int = 44,
    max_em_dashes: int = 2,
) -> tuple[float, list[str]]:
    """Score a technical prose paragraph in [0.0, 1.0] and list concrete violations."""
    t = re.sub(r"\s+", " ", text.strip())
    if not t:
        return 0.0, ["empty_output"]
    if source and len(t) < 20:
        return 0.0, ["truncated_output"]

    viols: list[str] = []

    # 1. Antithesis & AI copywriter crutches
    for name, pat in ANTITHESIS_PATTERNS:
        if re.search(pat, t, flags=re.I | re.S):
            viols.append(f"antithesis:{name}")
    for name, pat in AI_CRUTCH_PATTERNS:
        if re.search(pat, t, flags=re.I | re.M):
            viols.append(f"ai_crutch:{name}")

    # 2. Em-dash overuse
    if t.count("—") > max_em_dashes:
        viols.append(f"style:too_many_em_dashes({t.count('—')})")

    # 3. Parenthetical spec dumps: '(7.2 dps · 9-24 Hz · 2.2g)' or >=2 numbers inside parens
    for m in PAREN_RE.finditer(t):
        inner = m.group(1)
        n_nums = len(re.findall(r"\d+(?:\.\d+)?", inner))
        has_sep = ("·" in inner) or (";" in inner) or (inner.count(",") >= 2) or ("@" in inner)
        if n_nums >= 3 or (n_nums >= 2 and has_sep):
            snippet = inner[:46] + ("..." if len(inner) > 46 else "")
            viols.append(f"dense:parenthetical_spec_dump({snippet})")

    # 4. Per-sentence number density, run-on length, and acronym chains
    for idx, sent in enumerate(_split_sentences(t), start=1):
        words = WORD_RE.findall(sent)
        nums = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", sent)
        if len(nums) > max_nums_per_sentence:
            viols.append(f"dense:numbers_in_s{idx}({len(nums)}>{max_nums_per_sentence})")
        if len(words) > max_words_per_sentence:
            viols.append(f"dense:long_sentence_s{idx}({len(words)}w>{max_words_per_sentence}w)")
        # Flag dense jargon chains: >=4 uppercase acronyms inside one sentence
        acros = [a for a in ACRONYM_RE.findall(sent) if a not in {"GPS", "USA", "LAX", "SFO", "PCH", "AI", "3D", "2D", "1D"}]
        if len(acros) >= 4:
            viols.append(f"dense:jargon_chain_s{idx}({', '.join(acros[:4])})")

    # 5. Paragraph-level numeric overload
    all_words = WORD_RE.findall(t)
    all_nums = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", t)
    if len(all_words) >= 25 and (len(all_nums) / len(all_words)) > 0.14:
        viols.append(f"dense:numeric_ratio({len(all_nums)}/{len(all_words)}={len(all_nums)/len(all_words):.0%})")

    # 6. Factual numeric grounding against source (for rewrites)
    if source:
        viols.extend(factual_number_violations(source, t))

    if not viols:
        return 1.0, []
    hard = any(v.startswith(("antithesis:", "ai_crutch:", "invented_number:")) for v in viols)
    penalty = 0.0 if hard else max(0.1, 1.0 - 0.25 * len(viols))
    return round(penalty, 2), viols


class _HtmlProseExtractor(HTMLParser):
    """Extract visible narrative paragraphs (<p>) from an HTML report (skipping tables/scripts/styles)."""

    def __init__(self) -> None:
        super().__init__()
        self.skip_depth = 0
        self.in_p = False
        self.buf: list[str] = []
        self.paragraphs: list[tuple[int, str]] = []
        self._p_line = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag in ("script", "style", "table", "svg", "noscript"):
            self.skip_depth += 1
            return
        if self.skip_depth == 0 and tag == "p":
            cls = attr_map.get("class") or ""
            if "photo-credit" in cls:
                self.skip_depth += 1
                return
            self.in_p = True
            self.buf = []
            self._p_line = self.getpos()[0]

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "table", "svg", "noscript") and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if tag == "p":
            if self.skip_depth > 0 and not self.in_p:
                self.skip_depth -= 1
                return
            if self.in_p:
                txt = re.sub(r"\s+", " ", "".join(self.buf)).strip()
                if len(txt) >= 40:
                    self.paragraphs.append((self._p_line, txt))
                self.in_p = False
                self.buf = []

    def handle_data(self, data: str) -> None:
        if self.skip_depth == 0 and self.in_p:
            self.buf.append(data)


def lint_html_file(path: Path) -> tuple[int, int]:
    parser = _HtmlProseExtractor()
    parser.feed(path.read_text(encoding="utf-8"))
    passed = 0
    total = len(parser.paragraphs)
    print(f"=== Linting {path} ({total} narrative paragraphs) ===")
    for line_no, para in parser.paragraphs:
        score, viols = evaluate_prose(para)
        if score >= 1.0:
            passed += 1
            print(f"  [PASS 1.00] L{line_no:4d}: {para[:88]}{'...' if len(para) > 88 else ''}")
        else:
            print(f"  [FLAG {score:.2f}] L{line_no:4d}: {para[:88]}{'...' if len(para) > 88 else ''}")
            for v in viols:
                print(f"      - {v}")
    print(f"Summary: {passed}/{total} paragraphs clean ({100.0 * passed / max(total, 1):.0f}%)")
    return passed, total


def _run_self_tests() -> None:
    dense_bad = (
        "64-frame (2.0 s @ 32 fps, short global shutter) photon-shot + CMOS-read-noise + dead-pixel star stacks "
        "of Messier 45 — The Pleiades from J2000 Hipparcos astrometry (1.39°×1.39° FOV @ 52 arcsec/px, diffraction "
        "limit 1.32 px FWHM) deblurred using 1 kHz real ZUBoard 1CG live-silicon IMU CSVs across 4 vibration platforms: "
        "Tripod, Quiet Hold, Airplane-Mounted (7.2 dps · 9–24 Hz · 2.2g), and Helicopter-Mounted (18.3 dps · 1P/4P/8P "
        "up to 36 Hz & 2.4g)."
    )
    clean_good = (
        "To photograph faint stars without motion blur, a camera can take dozens of rapid snapshots and align them "
        "using live gyro readings before stacking. Here we stack two seconds of frames of the real Pleiades star "
        "cluster using live ZUBoard 1CG silicon gyros across four vibration environments: a shaky tripod, a stationary "
        "mount, a fixed-wing airplane, and a helicopter."
    )
    sc_bad, v_bad = evaluate_prose(dense_bad)
    assert sc_bad < 0.5 and any(v.startswith("dense:") for v in v_bad), f"Expected dense flag: {sc_bad}, {v_bad}"

    sc_good, v_good = evaluate_prose(clean_good, source=dense_bad)
    assert sc_good == 1.0, f"False positive on clean rewrite: {sc_good}, {v_good}"

    sc_inv, v_inv = evaluate_prose("The gyro ran at 947 Hz and achieved 42.7% accuracy.", source="The gyro ran at 100 Hz.")
    assert sc_inv == 0.0 and any("invented_number:947" in v for v in v_inv), f"Missed invented number: {sc_inv}, {v_inv}"

    sc_slop, v_slop = evaluate_prose("It's not a hardware problem, it's a paradigm shift. Let's dive in to seamlessly delve deeper.")
    assert sc_slop == 0.0 and any("antithesis:" in v for v in v_slop), f"Missed slop: {sc_slop}, {v_slop}"

    print("[tech_voice_gate self-tests OK] dense prose, invented numbers, and AI slop all caught; clean prose passed 1.00")


def main() -> None:
    ap = argparse.ArgumentParser(description="Technical prose voice gate & HTML/Markdown linter")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit tests")
    ap.add_argument("--lint-html", type=Path, help="Lint narrative <p> paragraphs in an HTML report")
    ap.add_argument("--text", type=str, help="Evaluate a single prose string")
    ap.add_argument("--source", type=str, default="", help="Optional source text for numeric grounding check")
    args = ap.parse_args()

    if args.self_test:
        _run_self_tests()
    if args.lint_html:
        lint_html_file(args.lint_html)
    if args.text:
        sc, viols = evaluate_prose(args.text, source=args.source)
        print(f"Score: {sc:.2f} | Violations: {viols or 'None'}")
    if not (args.self_test or args.lint_html or args.text):
        _run_self_tests()


if __name__ == "__main__":
    main()
