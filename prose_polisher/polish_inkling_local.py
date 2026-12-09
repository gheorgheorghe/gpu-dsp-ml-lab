#!/usr/bin/env python3
"""Local Inkling-2-Mini (26.4B / 3.4B-active MoE, IQ4_XS GGUF) Technical Prose Polisher.

Runs Unsloth's CUDA 13 llama-server in hybrid RTX 5070 VRAM + CPU RAM mode
(--cpu-moe --moe-cache-mib auto), injects few-shot examples from your personal
before->after pairs in data/train.jsonl, and grades every rewrite with
tech_voice_gate.py.

Usage:
    /gemini/gpu-dsp-ml-lab/.venv/bin/python prose_polisher/polish_inkling_local.py --benchmark-studies
    /gemini/gpu-dsp-ml-lab/.venv/bin/python prose_polisher/polish_inkling_local.py --text "Paste dense paragraph..."
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import html as html_lib  # noqa: E402

from build_dataset import SYSTEM_PROMPT  # noqa: E402
from tech_voice_gate import evaluate_prose  # noqa: E402


def extract_html_paragraphs(path: Path) -> list[tuple[int, str]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    raw = re.sub(r"<(script|style)\b[^>]*>[\s\S]*?</\1>", "", raw, flags=re.I)
    out: list[tuple[int, str]] = []
    for m in re.finditer(r"<p\b[^>]*>([\s\S]*?)</p>", raw, flags=re.I):
        line_no = raw[: m.start()].count("\n") + 1
        txt = html_lib.unescape(re.sub(r"<[^>]+>", " ", m.group(1)))
        txt = re.sub(r"\s+", " ", txt).strip()
        if len(txt) >= 90:
            out.append((line_no, txt))
    return out

LLAMA_DIR = ROOT / "bin" / "llama.cpp"
LLAMA_SERVER = LLAMA_DIR / "llama-server"
DEFAULT_GGUF = ROOT / "models" / "Inkling-2-Mini-UD-IQ4_XS.gguf"
TRAIN_JSONL = ROOT / "data" / "train.jsonl"

DEFAULT_BENCH_FILES = [
    Path("/gemini/zub1cg-dsp-lab/studies/r5f_autonomous_selfcal_gn.html"),
    Path("/gemini/zub1cg-dsp-lab/studies/mems_gyro_hardware_startup_feasibility.html"),
    Path("/gemini/zub1cg-dsp-lab/studies/stage2_radar_rdm_cfar_rtl.html"),
]


def load_few_shot_examples(n: int = 3) -> list[dict]:
    if not TRAIN_JSONL.exists():
        return []
    rows = [json.loads(ln) for ln in TRAIN_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Prefer concise report-edit pairs (not raw-voice continuations) for clean style transfer
    edits = [r for r in rows if r.get("category") != "user_voice_sample"]
    return (edits or rows)[:n]


_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout_s: int = 120) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            with _NO_PROXY_OPENER.open(f"{base_url}/health", timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server did not become ready within {timeout_s}s")


def start_server(model_path: Path, port: int, ctx: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"{LLAMA_DIR}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
    n_threads = max(4, min(12, (os.cpu_count() or 8) // 2))
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(model_path),
        "-ngl", "99",
        "--cpu-moe",
        "-np", "1",
        "-t", str(n_threads),
        "-c", str(ctx),
        "--jinja",
        "--reasoning", "off",
        "--reasoning-effort", "none",
        "--reasoning-budget", "0",
        "--no-reasoning-preserve",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    log_path = ROOT / "out" / "llama_server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, env=env, stdout=log_fh, stderr=subprocess.STDOUT)
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    fh = getattr(proc, "_log_fh", None)
    if fh:
        fh.close()


def chat_rewrite(
    base_url: str,
    text: str,
    few_shot: list[dict],
    temperature: float = 0.45,
    max_tokens: int = 240,
) -> tuple[str, dict]:
    msgs = [
        {
            "role": "system",
            "content": (
                SYSTEM_PROMPT
                + " Output ONLY the rewritten plain-English paragraph. "
                "Do not add preambles like 'Here is the rewrite', bullet meta-notes, or explanations."
            ),
        }
    ]
    for ex in few_shot:
        msgs.append({"role": "user", "content": f"Rewrite this technical paragraph in clear plain English:\n\n{ex['before']}"})
        msgs.append({"role": "assistant", "content": ex["after"]})
    msgs.append({"role": "user", "content": f"Rewrite this technical paragraph in clear plain English:\n\n{text}"})

    payload = json.dumps({
        "model": "inkling-2-mini",
        "messages": msgs,
        "temperature": temperature,
        "top_p": 0.95,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    with _NO_PROXY_OPENER.open(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    content = data["choices"][0]["message"].get("content", "").strip()
    # Strip any stray markdown wrapper if emitted
    content = re.sub(r"^(?:Here is the rewrite:\s*)", "", content, flags=re.I).strip()
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    stats = {
        "wall_s": round(dt, 2),
        "prompt_tok": usage.get("prompt_tokens", 0),
        "gen_tok": usage.get("completion_tokens", 0),
        "gen_tps": round(timings.get("predicted_per_second", 0.0), 2),
        "prompt_tps": round(timings.get("prompt_per_second", 0.0), 2),
    }
    return content, stats


def pick_worst_paragraph(html_path: Path) -> tuple[int, str, float, list[str]] | None:
    paras = extract_html_paragraphs(html_path)
    scored = []
    for line_no, p in paras:
        sc, flags = evaluate_prose(p)
        scored.append((sc, -len(p), line_no, p, flags))
    if not scored:
        return None
    scored.sort()
    sc, _, line_no, p, flags = scored[0]
    return line_no, p, sc, flags


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Inkling-2-Mini GGUF technical prose polisher")
    ap.add_argument("--model", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--port", type=int, default=8097)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--few-shot", type=int, default=3)
    ap.add_argument("--k", type=int, default=1, help="Candidates per paragraph (best tech_voice_gate wins)")
    ap.add_argument("--temp", type=float, default=0.45)
    ap.add_argument("--server-url", default="", help="Use an already-running llama-server URL instead of spawning one")
    ap.add_argument("--text", default="", help="Single dense paragraph to rewrite")
    ap.add_argument("--html", nargs="+", type=Path, help="One or more HTML files; rewrites all paragraphs failing tech_voice_gate")
    ap.add_argument("--out", type=Path, default=ROOT / "out" / "inkling_local_bench.json", help="Output JSON path for drafts")
    ap.add_argument("--benchmark-studies", action="store_true", help="Test on 3 densest unseen study paragraphs")
    args = ap.parse_args()

    few_shot = load_few_shot_examples(args.few_shot)
    tasks: list[tuple[str, str]] = []
    if args.text:
        tasks.append(("CLI input", args.text.strip()))
    elif args.html:
        for fp in args.html:
            if not fp.exists():
                print(f"[SKIP] Missing file: {fp}", file=sys.stderr)
                continue
            for line_no, p in extract_html_paragraphs(fp):
                sc, _ = evaluate_prose(p)
                if sc < 1.0:
                    tasks.append((f"{fp.name}:L{line_no} (before={sc:.2f})", p))
        if not tasks:
            print("All paragraphs in the specified HTML file(s) already pass tech_voice_gate (100% clean).")
            return
    elif args.benchmark_studies:
        for fp in DEFAULT_BENCH_FILES:
            if not fp.exists():
                continue
            pick = pick_worst_paragraph(fp)
            if pick:
                line_no, p, sc, flags = pick
                tasks.append((f"{fp.name}:L{line_no} (before={sc:.2f})", p))
    else:
        ap.error("Specify --text '...', --html <files...>, or --benchmark-studies")

    proc = None
    base_url = args.server_url.rstrip("/")
    if not base_url:
        base_url = f"http://127.0.0.1:{args.port}"
        t_load = time.time()
        print(f"Starting llama-server with {args.model.name} (hybrid GPU+RAM --cpu-moe --moe-cache-mib auto)...", flush=True)
        proc = start_server(args.model, args.port, args.ctx)
        try:
            wait_for_server(base_url, proc)
        except Exception:
            stop_server(proc)
            raise
        print(f"Server ready in {time.time() - t_load:.1f}s (few_shot={len(few_shot)}).", flush=True)

    results = []
    try:
        for label, src in tasks:
            sc_before, flags_before = evaluate_prose(src)
            best = None
            for idx in range(args.k):
                cand, stats = chat_rewrite(base_url, src, few_shot, temperature=args.temp if idx == 0 else args.temp + 0.15)
                sc_after, flags_after = evaluate_prose(cand, source=src)
                if best is None or sc_after > best[0]:
                    best = (sc_after, flags_after, cand, stats)
                if sc_after >= 1.0:
                    break
            assert best is not None
            sc_after, flags_after, cand, stats = best
            print("\n" + "=" * 78)
            print(f"CASE: {label}")
            print(f"BEFORE [score={sc_before:.2f}, flags={flags_before}]:\n  {src}")
            print(f"AFTER  [score={sc_after:.2f}, flags={flags_after}, {stats['gen_tps']} tok/s, {stats['wall_s']}s]:\n  {cand}")
            results.append({
                "case": label,
                "before_score": sc_before,
                "after_score": sc_after,
                "after_flags": flags_after,
                "stats": stats,
                "before": src,
                "after": cand,
            })
    finally:
        if proc is not None:
            stop_server(proc)

    if results:
        clean = sum(1 for r in results if r["after_score"] >= 1.0)
        avg_tps = sum(r["stats"]["gen_tps"] for r in results) / len(results)
        out_json = args.out
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print("\n" + "=" * 78)
        print(f"SUMMARY: {clean}/{len(results)} clean (tech_voice_gate=1.00) | mean decode = {avg_tps:.2f} tok/s | saved {out_json}")


if __name__ == "__main__":
    main()
