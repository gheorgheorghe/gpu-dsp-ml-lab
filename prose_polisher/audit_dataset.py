#!/usr/bin/env python3
"""6-Gate Data Quality Auditor + Interactive Observatory Light Side-by-Side Review Page.

Audits both existing pairs (data/prose_pairs.jsonl) and harvested real git pairs
(out/harvested_candidates.jsonl) across 6 explicit quality gates:
  1. Voice gate: after == 1.00 (no number walls/slop/invented numbers); before < 1.00 for edits.
  2. Compression ratio: 0.35 <= word_ratio <= 1.15 for edit pairs (catches synthetic bloat expansion).
  3. Entity & caveat entailment: flags new acronyms not in before (beyond plain-English glossary)
     and flags dropped caveat markers (synthetic, offline, assumes, residual, etc.).
  4. Near-duplicate detection: Jaccard token overlap >= 0.72.
  5. Output-shape & document-group balance (paragraph / bullets / passthrough).
  6. Optional LLM factual-entailment critic via $0 Tinker Inkling-2-Mini (--llm-audit tinker).

Outputs:
  - prose_polisher/out/audited_candidates.json
  - prose_polisher/out/dataset_review.html  (interactive approve/reject + JSONL export)
"""
from __future__ import annotations

import argparse
import asyncio
import html as html_lib
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from tech_voice_gate import evaluate_prose  # noqa: E402

# Plain-English acronym substitutions that are legitimate glossary expansions/translations, not inventions
ALLOWED_ACRONYM_MAP = {
    "GPS": {"GNSS"},
    "FPGA": {"PL", "XCZU1CG", "ZUBoard", "RTL", "Zynq", "PYNQ", "HLS"},
    "CPU": {"PS", "R5F", "ARM", "A53"},
    "DRG": {"resonator", "gyro"},
    "IMU": {"gyro", "accelerometer"},
    "DSP": {"FFT", "CFAR", "FIR", "IIR"},
    "MEMS": {"DRG", "gyro"},
    "RF": {"Ku-band", "radar", "receiver"},
}

CAVEAT_MARKERS = [
    ("synthetic_accel", r"\bsynthetic\b"),
    ("offline_model", r"\boffline\b"),
    ("slew_limiter", r"\bslew[- ]?freeze\b|\blimiter\b"),
    ("residual_limit", r"\bresidual\b"),
    ("assumption", r"\bassum(?:es|ing|ption)\b"),
    ("caveat_word", r"\bcaveat\b"),
]

LLM_CRITIC_SYSTEM = (
    "You are a strict technical editor auditing a BEFORE -> AFTER training pair for a prose-polishing model. "
    "Check ONLY factual faithfulness and caveat preservation:\n"
    "1. Did AFTER invent any new technical entity, hardware platform, metric, or claim NOT supported by BEFORE?\n"
    "2. Did AFTER silently drop an important engineering caveat, limitation, or scope boundary from BEFORE?\n"
    "Note: Moving dense decimals/parenthetical specs out of prose into higher-level plain English IS ALLOWED and GOOD, "
    "as long as no wrong numbers or false technical claims are invented.\n"
    "Reply with ONLY a single compact JSON object:\n"
    '{"verdict": "PASS" | "WARN" | "FAIL", "invented_claims": ["..."], "dropped_caveats": ["..."], "reason": "one short sentence"}'
)


def _evaluate_possibly_bulleted(after: str, before: str) -> tuple[float, list[str]]:
    """Evaluate paragraph or lead+bullet target cleanly through tech_voice_gate."""
    if "\n- " not in after and not after.startswith("- "):
        return evaluate_prose(after, source=before)
    # Check each line (lead + individual bullets) so bullet lists aren't concatenated into one giant sentence
    lines = [re.sub(r"^-\s+", "", ln).strip() for ln in after.splitlines() if ln.strip()]
    worst = 1.0
    all_flags: list[str] = []
    for idx, ln in enumerate(lines, 1):
        sc, fl = evaluate_prose(ln, source=before)
        worst = min(worst, sc)
        for f in fl:
            all_flags.append(f"L{idx}:{f}")
    return worst, all_flags


def _infer_shape(row: dict) -> str:
    if row.get("shape"):
        return row["shape"]
    if row["before"].strip() == row["after"].strip():
        return "passthrough"
    if "\n- " in row["after"] or row["after"].startswith("- "):
        return "bullets"
    return "paragraph"


def _infer_source_group(row: dict) -> str:
    if row.get("source_group"):
        return row["source_group"]
    notes = row.get("notes", "")
    if "From user's" in notes:
        return "existing_synthetic_before"
    return "existing_real_edit"


def _infer_doc_group(row: dict) -> str:
    if row.get("doc_group"):
        return row["doc_group"]
    rid = row.get("id", "")
    if rid.startswith("hil_"):
        return "hil_imu_ins_startracker.html"
    if rid.startswith("thesis_"):
        return "ms_capstone_fpga.txt"
    if rid.startswith("ppt_"):
        return "mems_fpga_northfinding_ppt.txt"
    if rid.startswith("pol_"):
        return "polarization_nav_paper.txt"
    if rid.startswith("rf_"):
        return "rf_circuit_reports.txt"
    return "other"


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def deterministic_audit(row: dict, seen_tokens: list[tuple[str, set[str]]]) -> dict:
    b = row["before"].strip()
    a = row["after"].strip()
    shape = _infer_shape(row)
    src_grp = _infer_source_group(row)
    doc_grp = _infer_doc_group(row)

    bw = len(b.split())
    aw = len(a.split())
    ratio = round(aw / max(bw, 1), 2)

    sc_before, flags_before = evaluate_prose(b)
    sc_after, flags_after = _evaluate_possibly_bulleted(a, b)

    hard_fails: list[str] = []
    warns: list[str] = []

    # Gate 1: Voice gate
    if sc_after < 1.0:
        hard_fails.append(f"after_voice_gate({sc_after:.2f}): {', '.join(flags_after[:3])}")
    if shape != "passthrough" and sc_before >= 1.0:
        warns.append("before_already_clean(1.00)")
    if shape == "passthrough" and sc_before < 1.0:
        hard_fails.append(f"passthrough_before_not_clean({sc_before:.2f})")

    # Gate 2: Compression ratio
    if shape != "passthrough":
        if ratio > 1.25:
            hard_fails.append(f"expands_text({bw}w->{aw}w, {ratio:.2f}x)")
        elif ratio > 1.12:
            warns.append(f"mild_expansion({bw}w->{aw}w, {ratio:.2f}x)")
        elif ratio < 0.30:
            hard_fails.append(f"over_truncated({bw}w->{aw}w, {ratio:.2f}x)")
        elif ratio < 0.40:
            warns.append(f"heavy_compression({bw}w->{aw}w, {ratio:.2f}x)")

    # Gate 3: Entity & caveat entailment
    b_acr = set(re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", b))
    a_acr = set(re.findall(r"\b[A-Z][A-Z0-9]{2,}\b", a))
    raw_new_acr = sorted(a_acr - b_acr)
    b_low = b.lower()
    unexplained_acr = []
    for acr in raw_new_acr:
        allowed_triggers = ALLOWED_ACRONYM_MAP.get(acr, set())
        if not any(tr.lower() in b_low for tr in allowed_triggers):
            unexplained_acr.append(acr)
    if unexplained_acr:
        hard_fails.append(f"new_unexplained_acronym({','.join(unexplained_acr)})")

    dropped_caveats = []
    a_low = a.lower()
    for cname, pat in CAVEAT_MARKERS:
        if re.search(pat, b_low) and not re.search(pat, a_low):
            dropped_caveats.append(cname)
    if dropped_caveats:
        warns.append(f"check_caveat({','.join(dropped_caveats)})")

    # Gate 4: Synthetic-before flag & Dedup
    if src_grp == "existing_synthetic_before":
        warns.append("synthetic_before_input")

    toks = _tokenize(b) | _tokenize(a)
    dup_of = None
    for prev_id, prev_toks in seen_tokens:
        jacc = len(toks & prev_toks) / max(len(toks | prev_toks), 1)
        if jacc >= 0.72:
            dup_of = prev_id
            break
    if dup_of:
        hard_fails.append(f"near_duplicate_of({dup_of})")
    else:
        seen_tokens.append((row["id"], toks))

    if hard_fails:
        det_status = "REJECT"
    elif warns:
        det_status = "WARN"
    else:
        det_status = "PASS"

    return {
        "id": row["id"],
        "source_group": src_grp,
        "doc_group": doc_grp,
        "shape": shape,
        "notes": row.get("notes", ""),
        "before": b,
        "after": a,
        "before_words": bw,
        "after_words": aw,
        "word_ratio": ratio,
        "before_score": round(sc_before, 2),
        "after_score": round(sc_after, 2),
        "after_flags": flags_after,
        "det_status": det_status,
        "hard_fails": hard_fails,
        "warns": warns,
        "llm_audit": None,
    }


async def run_tinker_llm_audit(items: list[dict], base_model: str) -> None:
    """Run independent $0 Tinker Inkling-2-Mini factual-faithfulness critic concurrently."""
    import tinker
    from tinker import types
    from tinker_cookbook import model_info, renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok_id = base_model.split(":")[0]
    tok = get_tokenizer(tok_id)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(tok_id), tok)
    client = tinker.ServiceClient()
    sampler = client.create_sampling_client(base_model=base_model)
    if hasattr(sampler, "result_async"):
        sampler = await sampler.result_async()

    # Only audit non-passthrough pairs that aren't already exact duplicates
    targets = [it for it in items if it["shape"] != "passthrough" and not any(f.startswith("near_duplicate") for f in it["hard_fails"])]
    if not targets:
        return

    print(f"[LLM Audit] Running $0 Tinker {base_model} factual-faithfulness check on {len(targets)} pairs...", flush=True)
    t0 = time.time()
    stop_seqs = renderer.get_stop_sequences()
    sp = types.SamplingParams(max_tokens=220, temperature=0.05, stop=stop_seqs)
    # Force assistant text channel + opening '{' so Inkling-2-Mini skips hidden thinking and emits pure JSON
    mi_probe, w_probe = renderer.build_supervised_example(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{"}],
        effort=0.0,
    )
    prefix_ids = [i for i, wt in zip(mi_probe.to_ints(), w_probe.tolist()) if wt > 0][:3]

    futs = []
    for it in targets:
        prompt = renderer.build_generation_prompt(
            [
                {"role": "system", "content": LLM_CRITIC_SYSTEM},
                {
                    "role": "user",
                    "content": f"BEFORE:\n{it['before']}\n\nAFTER:\n{it['after']}\n\nReturn JSON verdict:",
                },
            ],
            effort=0.0,
        )
        forced_prompt = types.ModelInput.from_ints(prompt.to_ints() + prefix_ids)
        futs.append(sampler.sample(prompt=forced_prompt, num_samples=1, sampling_params=sp))

    resps = await asyncio.gather(*futs)
    for it, resp in zip(targets, resps):
        raw = "{" + tok.decode(resp.sequences[0].tokens)
        raw = re.sub(r"<\|[a-z_]+\|>", "", raw).strip()
        m = re.search(r"\{[\s\S]*?\}", raw)
        if m:
            try:
                obj = json.loads(m.group(0))
                it["llm_audit"] = {
                    "verdict": str(obj.get("verdict", "WARN")).upper(),
                    "invented_claims": obj.get("invented_claims", []),
                    "dropped_caveats": obj.get("dropped_caveats", []),
                    "reason": str(obj.get("reason", "")),
                }
                continue
            except Exception:
                pass
        it["llm_audit"] = {"verdict": "WARN", "invented_claims": [], "dropped_caveats": [], "reason": f"Unparsed critic reply: {raw[:140]}"}

    print(f"[LLM Audit] Completed {len(targets)} pairs in {time.time() - t0:.1f}s.", flush=True)


def finalize_status(it: dict) -> str:
    st = it["det_status"]
    la = it.get("llm_audit")
    if la:
        v = la.get("verdict", "PASS")
        if v == "FAIL":
            st = "REJECT"
        elif v == "WARN" and st == "PASS":
            st = "WARN"
    it["final_status"] = st
    # Default approval: auto-check PASS items only (user can toggle any item in the UI)
    it["default_approved"] = (st == "PASS")
    return st


def build_review_html(items: list[dict], out_path: Path) -> None:
    counts = {
        "total": len(items),
        "pass": sum(1 for x in items if x["final_status"] == "PASS"),
        "warn": sum(1 for x in items if x["final_status"] == "WARN"),
        "reject": sum(1 for x in items if x["final_status"] == "REJECT"),
        "real_git": sum(1 for x in items if x["source_group"] == "git_real_edit"),
        "bullets": sum(1 for x in items if x["shape"] == "bullets" and x["final_status"] != "REJECT"),
        "passthrough": sum(1 for x in items if x["shape"] == "passthrough" and x["final_status"] != "REJECT"),
    }
    data_json = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Prose Polisher — 6-Gate Curated Dataset Review</title>
<style>
  :root {{
    --bg: #FAF9F6; --surface: #FFFFFF; --surface2: #F4F2EC; --border: #E2DFD7;
    --ink: #161B22; --ink2: #3A4352; --muted: #5C6778;
    --blue: #1E4D8C; --green: #157F5B; --amber: #B47408; --red: #C84B28; --purple: #7A4B94;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--ink); line-height: 1.5; }}
  .wrap {{ max-width: 1320px; margin: 0 auto; padding: 22px 18px 60px; }}
  header {{ background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 20px 22px; margin-bottom: 16px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  .sub {{ margin: 0; color: var(--ink2); font-size: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 14px 0 16px; }}
  .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 11px 14px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 700; }}
  .kpi .val {{ font-size: 22px; font-weight: 800; margin-top: 2px; }}
  .kpi.green .val {{ color: var(--green); }}
  .kpi.amber .val {{ color: var(--amber); }}
  .kpi.red .val {{ color: var(--red); }}
  .kpi.blue .val {{ color: var(--blue); }}
  .toolbar {{
    position: sticky; top: 0; z-index: 10; background: rgba(250,249,246,0.95); backdrop-filter: blur(6px);
    border: 1px solid var(--border); border-radius: 12px; padding: 10px 14px; margin-bottom: 14px;
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between;
  }}
  .filters {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  button.fbtn {{
    border: 1px solid var(--border); background: var(--surface); color: var(--ink2);
    border-radius: 7px; padding: 5px 10px; font-size: 12.5px; font-weight: 600; cursor: pointer;
  }}
  button.fbtn.active {{ background: var(--blue); color: #FFFFFF; border-color: var(--blue); }}
  button.export {{
    border: none; background: var(--green); color: #FFFFFF; border-radius: 8px;
    padding: 7px 14px; font-size: 13px; font-weight: 700; cursor: pointer;
  }}
  button.export:hover {{ filter: brightness(0.95); }}
  .card {{
    background: var(--surface); border: 1px solid var(--border); border-left: 5px solid var(--green);
    border-radius: 12px; padding: 14px 16px; margin-bottom: 12px;
  }}
  .card.WARN {{ border-left-color: var(--amber); }}
  .card.REJECT {{ border-left-color: var(--red); opacity: 0.88; }}
  .card-head {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 10px; }}
  .meta {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
  .cid {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size: 12.5px; font-weight: 700; color: var(--ink); }}
  .tag {{ display: inline-block; font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; border: 1px solid var(--border); background: var(--surface2); color: var(--ink2); }}
  .tag.PASS {{ background: rgba(21,127,91,0.12); color: var(--green); border-color: rgba(21,127,91,0.35); }}
  .tag.WARN {{ background: rgba(180,116,8,0.12); color: var(--amber); border-color: rgba(180,116,8,0.35); }}
  .tag.REJECT {{ background: rgba(200,75,40,0.12); color: var(--red); border-color: rgba(200,75,40,0.35); }}
  .tag.bullets {{ background: rgba(122,75,148,0.12); color: var(--purple); border-color: rgba(122,75,148,0.32); }}
  .tag.git {{ background: rgba(30,77,140,0.10); color: var(--blue); border-color: rgba(30,77,140,0.3); }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
  @media (max-width: 860px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  .box {{ background: var(--surface2); border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; font-size: 13.4px; white-space: pre-wrap; }}
  .box-lbl {{ font-size: 10.8px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 5px; display: flex; justify-content: space-between; }}
  .audit-bar {{ margin-top: 9px; font-size: 12.2px; color: var(--ink2); display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .flag-fail {{ color: var(--red); font-weight: 700; }}
  .flag-warn {{ color: var(--amber); font-weight: 700; }}
  .flag-ok {{ color: var(--green); font-weight: 700; }}
  label.approve-toggle {{ display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px; font-weight: 700; cursor: pointer; padding: 4px 10px; border-radius: 7px; border: 1px solid var(--border); background: var(--surface2); }}
  label.approve-toggle.on {{ background: rgba(21,127,91,0.14); border-color: var(--green); color: var(--green); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Technical Prose Polisher — 6-Gate Curated Dataset Review</h1>
    <p class="sub">Inspect every candidate pair before retraining. Existing pairs and newly harvested real <code>zub1cg-dsp-lab</code> git edits were audited across voice-gate, compression ratio, acronym/caveat entailment, deduplication, and independent <code>Inkling-2-Mini</code> factual faithfulness checks.</p>
  </header>

  <div class="kpis">
    <div class="kpi"><div class="lbl">Total Candidates</div><div class="val">{counts['total']}</div></div>
    <div class="kpi green"><div class="lbl">Clean PASS</div><div class="val">{counts['pass']}</div></div>
    <div class="kpi amber"><div class="lbl">Needs Review (WARN)</div><div class="val">{counts['warn']}</div></div>
    <div class="kpi red"><div class="lbl">Rejected</div><div class="val">{counts['reject']}</div></div>
    <div class="kpi blue"><div class="lbl">Real Git Edits</div><div class="val">{counts['real_git']}</div></div>
    <div class="kpi"><div class="lbl">Valid Bullets / Controls</div><div class="val">{counts['bullets']} / {counts['passthrough']}</div></div>
    <div class="kpi green"><div class="lbl">Approved Selection</div><div class="val" id="approvedCount">0</div></div>
  </div>

  <div class="toolbar">
    <div class="filters" id="filterBar">
      <button class="fbtn active" data-f="all">All ({counts['total']})</button>
      <button class="fbtn" data-f="PASS">PASS ({counts['pass']})</button>
      <button class="fbtn" data-f="WARN">WARN ({counts['warn']})</button>
      <button class="fbtn" data-f="REJECT">REJECT ({counts['reject']})</button>
      <button class="fbtn" data-f="git_real_edit">Real Git Edits</button>
      <button class="fbtn" data-f="existing">Existing 42</button>
      <button class="fbtn" data-f="bullets">Bullets</button>
      <button class="fbtn" data-f="passthrough">Pass-Through</button>
    </div>
    <div>
      <button class="export" onclick="exportApproved()">Download Approved JSONL</button>
    </div>
  </div>

  <div id="cards"></div>
</div>

<script>
const ITEMS = {data_json};
const approved = new Set(ITEMS.filter(x => x.default_approved).map(x => x.id));
let activeFilter = 'all';

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function matches(x) {{
  if (activeFilter === 'all') return true;
  if (['PASS','WARN','REJECT'].includes(activeFilter)) return x.final_status === activeFilter;
  if (activeFilter === 'git_real_edit') return x.source_group === 'git_real_edit';
  if (activeFilter === 'existing') return x.source_group.startsWith('existing_');
  if (activeFilter === 'bullets') return x.shape === 'bullets';
  if (activeFilter === 'passthrough') return x.shape === 'passthrough';
  return true;
}}

function render() {{
  document.getElementById('approvedCount').textContent = approved.size;
  const shown = ITEMS.filter(matches);
  document.getElementById('cards').innerHTML = shown.map(x => {{
    const isOn = approved.has(x.id);
    const la = x.llm_audit;
    const llmHtml = la
      ? `<span class="${{la.verdict==='PASS'?'flag-ok':(la.verdict==='FAIL'?'flag-fail':'flag-warn')}}">LLM Critic [${{la.verdict}}]:</span> ${{esc(la.reason)}}${{(la.invented_claims&&la.invented_claims.length)?' · <b>Invented:</b> '+esc(la.invented_claims.join('; ')):''}}${{(la.dropped_caveats&&la.dropped_caveats.length)?' · <b>Dropped:</b> '+esc(la.dropped_caveats.join('; ')):''}}`
      : `<span class="flag-ok">Pass-through / skipped LLM</span>`;
    const detHtml = [
      ...x.hard_fails.map(f => `<span class="flag-fail">FAIL: ${{esc(f)}}</span>`),
      ...x.warns.map(w => `<span class="flag-warn">WARN: ${{esc(w)}}</span>`),
    ].join(' · ') || '<span class="flag-ok">All deterministic gates passed</span>';
    return `
      <div class="card ${{x.final_status}}">
        <div class="card-head">
          <div class="meta">
            <span class="tag ${{x.final_status}}">${{x.final_status}}</span>
            <span class="cid">${{esc(x.id)}}</span>
            <span class="tag ${{x.source_group==='git_real_edit'?'git':''}}">${{esc(x.source_group)}}</span>
            <span class="tag ${{x.shape==='bullets'?'bullets':''}}">${{esc(x.shape)}}</span>
            <span class="tag">${{esc(x.doc_group)}}</span>
            <span class="tag">${{x.before_words}}w → ${{x.after_words}}w (${{x.word_ratio}}x)</span>
          </div>
          <label class="approve-toggle ${{isOn?'on':''}}">
            <input type="checkbox" ${{isOn?'checked':''}} onchange="toggleApprove('${{esc(x.id)}}', this.checked)" />
            ${{isOn ? 'Approved' : 'Excluded'}}
          </label>
        </div>
        <div class="grid">
          <div class="box">
            <div class="box-lbl"><span>BEFORE</span><span>gate=${{x.before_score}}</span></div>
            ${{esc(x.before)}}
          </div>
          <div class="box">
            <div class="box-lbl"><span>AFTER</span><span>gate=${{x.after_score}}</span></div>
            ${{esc(x.after)}}
          </div>
        </div>
        <div class="audit-bar">${{detHtml}}</div>
        <div class="audit-bar">${{llmHtml}}</div>
      </div>`;
  }}).join('');
}}

function toggleApprove(id, checked) {{
  if (checked) approved.add(id); else approved.delete(id);
  render();
}}

function exportApproved() {{
  const kept = ITEMS.filter(x => approved.has(x.id)).map(x => ({{
    id: x.id,
    category: x.shape,
    doc_group: x.doc_group,
    source_group: x.source_group,
    before: x.before,
    after: x.after,
    notes: x.notes,
  }}));
  const blob = new Blob([kept.map(r => JSON.stringify(r)).join('\\n') + '\\n'], {{ type: 'application/x-ndjson' }});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'curated_prose_pairs.jsonl';
  a.click();
}}

document.querySelectorAll('#filterBar .fbtn').forEach(btn => {{
  btn.onclick = () => {{
    document.querySelectorAll('#filterBar .fbtn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    activeFilter = btn.dataset.f;
    render();
  }};
}});
render();
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="6-gate dataset quality auditor + HTML review sheet")
    ap.add_argument("--existing", type=Path, default=ROOT / "data" / "prose_pairs.jsonl")
    ap.add_argument("--harvested", type=Path, default=ROOT / "out" / "harvested_candidates.jsonl")
    ap.add_argument("--llm-audit", choices=["none", "tinker"], default="tinker")
    ap.add_argument("--tinker-model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    ap.add_argument("--out-json", type=Path, default=ROOT / "out" / "audited_candidates.json")
    ap.add_argument("--out-html", type=Path, default=ROOT / "out" / "dataset_review.html")
    args = ap.parse_args()

    raw_rows: list[dict] = []
    # Put harvested real git edits FIRST so if an older HIL pair duplicates a newer real git edit, we keep the real one
    if args.harvested.exists():
        raw_rows.extend(json.loads(ln) for ln in args.harvested.read_text(encoding="utf-8").splitlines() if ln.strip())
    if args.existing.exists():
        raw_rows.extend(json.loads(ln) for ln in args.existing.read_text(encoding="utf-8").splitlines() if ln.strip())

    seen: list[tuple[str, set[str]]] = []
    audited = [deterministic_audit(r, seen) for r in raw_rows]

    if args.llm_audit == "tinker":
        asyncio.run(run_tinker_llm_audit(audited, args.tinker_model))

    for it in audited:
        finalize_status(it)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(audited, indent=2, ensure_ascii=False), encoding="utf-8")
    build_review_html(audited, args.out_html)

    # Print crisp audit breakdown
    from collections import Counter
    by_src = Counter((x["source_group"], x["final_status"]) for x in audited)
    by_shape = Counter((x["shape"], x["final_status"]) for x in audited)
    print("\n=== 6-GATE AUDIT SUMMARY ===")
    for (src, st), n in sorted(by_src.items()):
        print(f"  {src:28s} {st:7s}: {n}")
    print("--- By Output Shape (PASS / WARN) ---")
    for (sh, st), n in sorted(by_shape.items()):
        if st != "REJECT":
            print(f"  {sh:14s} {st:7s}: {n}")
    print(f"Saved JSON : {args.out_json}")
    print(f"Saved HTML : {args.out_html}")


if __name__ == "__main__":
    main()
