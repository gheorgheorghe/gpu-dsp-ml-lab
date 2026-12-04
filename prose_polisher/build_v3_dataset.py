#!/usr/bin/env python3
"""Build leak-free, 6-gate-verified v3 dataset (data/train_v3.jsonl + data/eval_v3.jsonl).

Combines:
  1. All 93 auto-PASS pairs from out/audited_candidates.json (80 real zub1cg-dsp-lab
     git edits + 13 clean pass-through controls), strictly excluding any overlap with
     the 3 unseen benchmark cases in out/inkling_local_bench.json.
  2. 15 curated lead+bullets pairs derived strictly from real multi-item dense
     paragraphs in git history (verified by both deterministic gates AND the $0
     Tinker Inkling-2-Mini factual-faithfulness critic).
  3. Document-grouped train/eval split (~84% train / ~16% eval) so no study file
     leaks across train and eval.
"""
from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from audit_dataset import deterministic_audit, finalize_status, run_tinker_llm_audit  # noqa: E402

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "out"

# 15 curated lead+bullets rewrites grounded 100% in real multi-item BEFORE paragraphs
# (zero synthetic bloat, zero invented claims/numbers/acronyms, all caveats preserved).
CURATED_BULLET_PAIRS: list[dict] = [
    {
        "id": "bul_hil_header_01",
        "source_group": "curated_real_bullets",
        "doc_group": "hil_imu_ins_startracker.html",
        "shape": "bullets",
        "before": (
            "This study compares three gyroscope grades — a Consumer MEMS chip, an Uncalibrated Tactical DRG, "
            "and our Stage 1 v4 Self-Calibrated DRG — across five real-world navigation and imaging scenarios, "
            "checked against seven independent pass/fail tests. Gyro streams for the walking patrol, Malibu Canyon "
            "drive, star-tracker tests, and 10-minute stability soak come directly from our live ZUBoard 1CG FPGA "
            "running three gyro axes in lockstep; the longer airline and target-drone flights use our matched offline "
            "gyro model (with live-chip sensitivity checks shown alongside). Accelerometers in all tests are synthetic, "
            "and the slew-freeze limiter did not trigger during these trajectories."
        ),
        "after": (
            "This study compares three gyroscope grades across five navigation and imaging missions, graded by seven pass/fail tests:\n"
            "- Gyros tested: a Consumer MEMS chip, an Uncalibrated Tactical DRG, and our Stage 1 v4 Self-Calibrated DRG.\n"
            "- Live FPGA data: Gyro streams for the walking patrol, Malibu Canyon drive, star-tracker runs, and 10-minute stability soak come from our live ZUBoard 1CG FPGA running three axes in lockstep.\n"
            "- Model and scope notes: The longer airline and target-drone flights use our matched offline gyro model with live-chip sensitivity checks alongside, all accelerometers are synthetic, and the slew-freeze limiter did not trigger."
        ),
        "notes": "Real HIL report header overview converted to 3 scannable bullets.",
    },
    {
        "id": "bul_hil_pleiades_02",
        "source_group": "curated_real_bullets",
        "doc_group": "hil_imu_ins_startracker.html",
        "shape": "bullets",
        "before": (
            "64-frame ( 2.0 s @ 32 fps , short global shutter) photon-shot + CMOS-read-noise + dead-pixel star stacks "
            "of Messier 45 — The Pleiades from J2000 Hipparcos astrometry ( 1.39°×1.39° FOV @ 52 arcsec/px , diffraction "
            "limit 1.32 px FWHM) deblurred using 1 kHz real ZUBoard 1CG live-silicon IMU CSVs across 4 vibration platforms : "
            "Tripod , Quiet Hold , Airplane-Mounted ( 7.2 dps · 9–24 Hz · 2.2g ) , and Helicopter-Mounted ( 18.3 dps · "
            "1P/4P/8P up to 36 Hz & 2.4g ) . On Tripod Vibration & Quiet Hold , Stage 1 v4 SelfCal + Feedforward recovers "
            "near-diffraction-limited pinpoints ( 1.64 px / 1.53 px FWHM vs. 1.32 px limit, 6.94× SNR gain); under extreme "
            "broadband Airplane ( 1.95 px , 1.47× limit) and Helicopter ( 2.96 px , 2.25× limit, 3.54× SNR gain) shake, "
            "SelfCal still beats Uncal 130 dph by 3.1× in FWHM but remains residual-limited above the diffraction limit:"
        ),
        "after": (
            "We stack two seconds of Pleiades star frames from Hipparcos astrometry and deblur them using live ZUBoard 1CG IMU recordings across four vibration platforms:\n"
            "- Tripod and quiet hold: Stage 1 v4 SelfCal with feedforward recovers sharp stars close to the optical diffraction limit.\n"
            "- Airplane and helicopter shake: SelfCal still cuts blur by over three times compared to the uncalibrated gyro, though severe vibration leaves residual softening above the diffraction limit."
        ),
        "notes": "Real Mission E intro converted to lead + 2 bullets.",
    },
    {
        "id": "bul_stage2_hil_prov_03",
        "source_group": "curated_real_bullets",
        "doc_group": "stage2_radar_soc_study.html",
        "shape": "bullets",
        "before": (
            "Live-board HIL provenance ( stage2_radar_ai @ 150 MHz PL via MMCM ( clk_wiz_pl )): All scenario RDM captures, "
            "Cortex-R5F tracks, and on-chip tbd_2p1d_0 TTC timings below were captured on a connected Avnet ZUBoard 1CG "
            "running the 150 MHz stage2_radar_ai AI+Radar coexistence bitstream ( 109.23 µs/CPI ) over GbE UDP ( 192.168.1.10:5000 ), "
            "using the in-PL digital echo synthesizer ( u_echo_gen , hardware-in-the-loop stimulus — no external RF front-end or ADC). "
            "Identical tracking accuracy (1.83/1.24 m nominal RMSE, 0 swaps, 100% custody) was independently verified on the "
            "200 MHz stage2_radar bitstream ( 81.92 µs/CPI ; see studies/live/stage2_radar_live_200mhz.json ). Scenario CPI dt and "
            "MTI notch are synced via PL SCRATCH ( 0xE8 ) with lost-chunk recovery via CMD_DMA_RESEND ( 0x07 )."
        ),
        "after": (
            "All radar maps, Cortex-R5F tracks, and on-chip detector timings below come from a live Avnet ZUBoard 1CG running the 150 MHz coexistence bitstream:\n"
            "- Hardware stimulus: Echoes come from the on-chip digital echo generator over Ethernet, with no external RF front-end or analog-to-digital converter.\n"
            "- Cross-bitstream parity: Matching tracking accuracy with zero track swaps and full track custody was also verified on the 200 MHz radar bitstream.\n"
            "- Sync and recovery: Scenario timing and moving-target notch settings sync through a scratch register, with automatic resend recovery for dropped packets."
        ),
        "notes": "Real Stage 2 HIL provenance block converted to lead + 3 bullets.",
    },
    {
        "id": "bul_tower_clutter_04",
        "source_group": "curated_real_bullets",
        "doc_group": "tower_clutter_hil_study.html",
        "shape": "bullets",
        "before": (
            "Replaces the uniform zero-Doppler clutter bar in sv_radar_echo_gen.sv with a first-principles monostatic "
            "baseband I/Q clutter engine anchored to real terrain-radar DEM/LOS exports at three actual field deployment "
            "sites: Hawthorne Rooftop (One Rocket Rd parking structure near Lowe’s, 20 m AGL, N 0°), Columbus AFB Tripod "
            "(SW of Runways 13/31, 2.5 m AGL, NE 45°), and Point Mugu Beach Tripod (Shoreline, 2.5 m AGL, SW 225°). "
            "Baseband Q1.15 frames stream cleanly through the existing ZUBoard 1CG AXI-DMA MM2S path ( CTRL[0] src_sel=1 , "
            "zero PL CLB cost) and the bit-exact 256×64 PL R2SDF FFT + 2D CA-CFAR + Cortex-R5F post-CFAR MTI notch ( ±8.0 m/s )."
        ),
        "after": (
            "This update replaces the flat clutter bar in sv_radar_echo_gen.sv with a monostatic baseband clutter engine built from real elevation and line-of-sight maps:\n"
            "- Three field sites: Hawthorne Rooftop (20 m above ground, facing north), Columbus AFB Tripod (2.5 m, northeast), and Point Mugu Beach Tripod (2.5 m, southwest).\n"
            "- Existing hardware pipeline: Baseband frames stream through the ZUBoard 1CG DMA path with zero extra logic cost, feeding the bit-exact FFT, two-dimensional CFAR detector, and Cortex-R5F moving-target notch."
        ),
        "notes": "Real tower clutter HIL intro converted to lead + 2 bullets.",
    },
    {
        "id": "bul_vacuum_leak_05",
        "source_group": "curated_real_bullets",
        "doc_group": "mems_gyro_hardware_startup_feasibility.html",
        "shape": "bullets",
        "before": (
            "Free-molecular squeeze-film damping scales as Q gas ≈ 250·(d 0 /2.5 μm)/P Torr : holding Q ≥ 100k needs "
            "P < 1 mTorr (and nav-grade Q = 800k–2M needs P < 10–50 μTorr ). For a tiny 4×4×0.3 mm ( 0.0048 cm³ ) WLVP "
            "cavity to stay under 1 mTorr for 10 years without active pumping requires a leak rate of L max ≤ 2.0 × 10 −17 "
            "atm·cm³/s ( 2.45 × 10 −16 for a 28-pin LCC). Standard MIL-STD-883 Method 1014 Helium mass-spec fine leak "
            "testing bottoms out around 10 −10 –10 −11 atm·cm³/s — six orders of magnitude too coarse!"
        ),
        "after": (
            "High resonator quality factor depends directly on keeping cavity pressure low over the life of the sensor:\n"
            "- Pressure targets: Reaching tactical quality factors requires staying under one millitorr, while navigation grade pushes the vacuum target down to tens of microtorr.\n"
            "- Ten-year hermeticity: Because a wafer-level cavity holds a tiny gas volume, staying sealed for ten years without pumping demands an ultra-low leak rate.\n"
            "- Testing gap: Standard helium fine-leak testing bottoms out roughly six orders of magnitude too coarse to screen these cavities directly."
        ),
        "notes": "Real vacuum squeeze-film damping paragraph converted to lead + 3 bullets.",
    },
    {
        "id": "bul_radar_dsp_chain_06",
        "source_group": "curated_real_bullets",
        "doc_group": "radar_link_budget.html",
        "shape": "bullets",
        "before": (
            "4-Stage Coherent Radar DSP Chain (@ f s = 67.5 MHz): (1) Raw PH carries the target chirp beneath AWGN. "
            "(2) Fast-time Matched Filtering collapses the chirp (+10 log 10 (Bτ) dB). (3) Slow-time Windowing suppresses "
            "Doppler sidelobes at the cost of window loss. (4) Slow-time Doppler FFT → RDM integrates N p pulses coherently "
            "for 2D CA-CFAR detection, where the chosen P fa directly sets both the CFAR multiplier α and the required Link "
            "Threshold (SW0 P d =0.95 + finite-cell CA-CFAR loss; drag Link Thresh to manually override)."
        ),
        "after": (
            "The coherent radar signal chain processes raw samples through four stages before detection:\n"
            "- Raw phase history and matched filtering: Fast-time matched filtering compresses the target chirp out of background noise.\n"
            "- Slow-time windowing: Applying a window across pulses lowers Doppler sidelobes at the cost of a small window loss.\n"
            "- Doppler FFT and detection: Integrating pulses into a range-Doppler map feeds two-dimensional CFAR detection, where the target false-alarm rate sets the detection threshold."
        ),
        "notes": "Real 4-stage radar DSP chain converted to lead + 3 bullets.",
    },
    {
        "id": "bul_forcer_sizing_07",
        "source_group": "curated_real_bullets",
        "doc_group": "drg_electrode_pin_trades.html",
        "shape": "bullets",
        "before": (
            "Steady-state drive only needs millivolts, so it's tempting to shrink drive/forcer down to 1 tiny finger. "
            "Don't! Your minimum forcer count N D,min is set by the worst-case transient , not steady state: (a) fast "
            "spin-up from rest to x max in <20–50 ms , (b) closed-loop FTR rebalancing ±300–1000 °/s bursts + 120 °/s "
            "quadrature without clipping a 3.3 V / 10 V DAC, and (c) keeping N D ≥ 2 per axis for differential push-pull cancellation."
        ),
        "after": (
            "Steady-state drive takes only millivolts, so shrinking the forcer to a single electrode looks tempting, but worst-case transients set the real minimum count:\n"
            "- Fast startup: The resonator must spin up from rest to full amplitude within tens of milliseconds.\n"
            "- High-rate rebalance: Closed-loop force rebalance must handle sharp turn-rate bursts plus quadrature error without clipping the drive DAC.\n"
            "- Differential symmetry: Each axis needs at least two forcer electrodes for push-pull cancellation."
        ),
        "notes": "Real electrode forcer sizing paragraph converted to lead + 3 bullets.",
    },
    {
        "id": "bul_video_pipeline_08",
        "source_group": "curated_real_bullets",
        "doc_group": "gyro_land_video.html",
        "shape": "bullets",
        "before": (
            "Generated programmatically in Python with native PyCairo vector animation, 240-DPI Computer Modern LaTeX , "
            "real 96×96 Parula star-field crops , Microsoft Neural TTS bound directly to primary logs via video/build_metrics.py , "
            "sidechain-ducked Dmaj9 ambient pad mastered via two-pass EBU R128 loudnorm (−16 LUFS) , 18-core parallel ffmpeg "
            "H.264 encoding ( 98.3 s ), and gated by video/verify_video.py . All generator scripts live in video/ ."
        ),
        "after": (
            "The video is built end-to-end in Python from scripts in the video folder:\n"
            "- Visuals: Vector animations render through PyCairo alongside LaTeX equations and real Parula star-field crops.\n"
            "- Audio and data binding: Spoken numbers pull directly from primary build logs, paired with ducked ambient music mastered to broadcast loudness.\n"
            "- Encoding and verification: Frames encode in parallel with ffmpeg and must pass the automated video verification script."
        ),
        "notes": "Real video pipeline summary converted to lead + 3 bullets.",
    },
    {
        "id": "bul_gyro_video_header_09",
        "source_group": "curated_real_bullets",
        "doc_group": "gyro_land_video.html",
        "shape": "bullets",
        "before": (
            "From a flexing crystal wineglass, \"PI, with no D\", and the BT-Sweep 2×2 Sign Paradox → to Gauss-Newton & "
            "126.6 dB LMS on Cortex-R5F, a time-sliced INT8 neural TCN (346–385 µs), a 200 MHz 3-Axis ZUBoard Triad "
            "(18.69× RT), and 7/7 inertial & J2000 Pleiades (M45) star-tracker oracles."
        ),
        "after": (
            "Stage 1 spans the full gyroscope stack from resonator physics to live hardware verification:\n"
            "- Physics and control: Flexing crystal wineglass, PI-only control, and the BT-Sweep sign paradox.\n"
            "- Calibration and neural loop: Cortex-R5F Gauss-Newton tuning, adaptive LMS cancellation, and a time-sliced INT8 TCN.\n"
            "- Live silicon proof: 200 MHz three-axis ZUBoard Triad passing all seven inertial and Pleiades star-tracker oracles."
        ),
        "notes": "Real gyro_land_video header converted to lead + 3 clean bullets.",
    },
    {
        "id": "bul_rtl_upgrades_10",
        "source_group": "curated_real_bullets",
        "doc_group": "fpga_fixed_point_vs_float64.html",
        "shape": "bullets",
        "before": (
            "We upgraded all four high-Q bottlenecks in RTL ( 40-bit NCO 0.91 µHz/LSB , 32-bit Q10.22 PI 0.06–0.09 °/hr/LSB , "
            "24-bit Q2.22 ΔΣ pickoff , and Q-6.42 plant kick coeffs) — costing only +10 DSP48E2s ( 46/216 = 21.3% ) while "
            "improving timing slack to WNS = +1.343 ns @ 100 MHz :"
        ),
        "after": (
            "We widened all four fixed-point bottlenecks in the hardware control loop while keeping resource overhead low:\n"
            "- Higher-precision blocks: A 40-bit oscillator, 32-bit PI loops, a 24-bit pickoff path, and higher-resolution plant drive coefficients.\n"
            "- Hardware cost: The upgrades added ten DSP slices total and improved timing slack at 100 MHz."
        ),
        "notes": "Real RTL fixed-point upgrade summary converted to lead + 2 bullets.",
    },
    {
        "id": "bul_bug03_tear_11",
        "source_group": "curated_real_bullets",
        "doc_group": "bug03_36bit_split_reg_tear.html",
        "shape": "bullets",
        "before": (
            "How streaming dynamic 6-DOF bipolar angular rates over Gigabit Ethernet UDP exposed a live multi-word AXI-Lite "
            "tear in mems_hil_axis_wrap.sv ( VERSION = 0x5A550104 )—injecting phantom ±139,882 °/s Coriolis shocks for "
            "~0.34 ms on every sign crossing—and how pausing PL ticks across high-nibble transitions dropped live silicon "
            "st_vib RMS error by 214,000× ."
        ),
        "after": (
            "Streaming dynamic angular rates over Ethernet exposed a multi-word register tear in the live FPGA wrapper:\n"
            "- Root cause: Unsynchronized split register writes injected massive phantom Coriolis shocks on every sign crossing.\n"
            "- Fix and result: Pausing programmable-logic ticks across high-nibble transitions eliminated the tear and cut live vibration error dramatically."
        ),
        "notes": "Real Bug 03 summary converted to lead + 2 bullets.",
    },
    {
        "id": "bul_startup_phase1_12",
        "source_group": "curated_real_bullets",
        "doc_group": "mems_gyro_hardware_startup_feasibility.html",
        "shape": "bullets",
        "before": (
            "Goal: Replace synthetic mems_plant_2dof.sv with a real physical MEMS resonator die inside a benchtop vacuum "
            "chamber wired to a custom 1.2 V -translated analog carrier card mating to ZUBoard 1CG ( J6/J1 ). Prove live "
            "autonomous PLL/AGC/CLQ/FTR lock, ringdown Q -fit, BT/BX Gauss-Newton mode-matching, and room-temp ADEV on "
            "a 1-axis rate table."
        ),
        "after": (
            "Phase 1 replaces synthetic mems_plant_2dof.sv with a real MEMS resonator die on the bench:\n"
            "- Hardware setup: Mount the die in a vacuum chamber wired to ZUBoard 1CG via a custom analog carrier card.\n"
            "- Proof points: Verify closed-loop lock, ringdown Q-fit, Gauss-Newton mode matching, and room-temperature stability on a single-axis rate table."
        ),
        "notes": "Real startup Phase 1 goal converted to lead + 2 bullets.",
    },
    {
        "id": "bul_devicetree_fabric_13",
        "source_group": "curated_real_bullets",
        "doc_group": "pl_ps_devicetree_crash_course.html",
        "shape": "bullets",
        "before": (
            "A sea of 37,440 LUTs , 74,880 Flip-Flops , 216 DSP48E2 slices , and 3.8 Mb BRAM . Empty until you flash "
            "a bitstream! In Stage 1 v4 ( VERSION = 0x5A550104 ), we turn this blank fabric into a 100 MHz 48-bit MEMS "
            "gyro physics twin, lock-in/PI controller, and AXI-DMA engine."
        ),
        "after": (
            "The blank fabric holds lookup tables, flip-flops, DSP48E2 slices, and block memory until you flash a bitstream:\n"
            "- Stage 1 v4 build: Flashing our bitstream configures the fabric at 100 MHz.\n"
            "- On-chip blocks: It runs the 48-bit MEMS gyro physics twin, lock-in and PI controller, and AXI-DMA engine."
        ),
        "notes": "Real PL/PS device-tree fabric intro converted to lead + 2 bullets.",
    },
    {
        "id": "bul_fpga_demos_14",
        "source_group": "curated_real_bullets",
        "doc_group": "fpga_run_and_flash_guide.html",
        "shape": "bullets",
        "before": (
            "Below are the actual live silicon measurements captured from ZUBoard 1CG ( studies/fpga_v4_selfcal_demos.json , "
            "mock: false ): Demo 1 shows hardware DRIVE_PHI_TEMPCO flattening thermal bias drift across 25–55 °C, and Demo 4 "
            "proves the full 3-slope ADEV bathtub (ARW −1/2 → BI floor 79.9 °/hr → RRW +1/2) over 120 gyro-seconds:"
        ),
        "after": (
            "The measurements below come directly from live ZUBoard 1CG hardware captures with mock mode off:\n"
            "- Demo 1: Hardware temperature compensation flattens thermal bias drift from 25 to 55 °C.\n"
            "- Demo 4: A 120 gyro-second run proves all three Allan Deviation slopes, reaching a 79.9 °/hr bias instability floor."
        ),
        "notes": "Real FPGA run-and-flash demo summary converted to lead + 2 bullets.",
    },
    {
        "id": "bul_video_provenance_15",
        "source_group": "curated_real_bullets",
        "doc_group": "gyro_land_video.html",
        "shape": "bullets",
        "before": (
            "Every spoken number, waveform, ADEV soak curve, and Pleiades star-field PSF in this refresh is bound directly "
            "to primary build reports (Vivado .rpt ), live ZUBoard 1CG captures ( fpga_v4_selfcal_demos.json , hil_datasets/*.csv , "
            "hil_imu_missions_data.json , r5f_selfcal_gn_bench.json ), and GPU→INT8 quantization logs via video/build_metrics.py "
            "and verified by video/verify_video.py ."
        ),
        "after": (
            "Every spoken number, waveform, ADEV soak curve, and Pleiades star-field PSF pulls straight from primary logs:\n"
            "- Source files: Vivado build reports, live ZUBoard 1CG captures, mission CSVs, and INT8 quantization logs.\n"
            "- Automated guardrails: Values are bound by video/build_metrics.py and checked by video/verify_video.py."
        ),
        "notes": "Real video provenance block converted to lead + 2 bullets.",
    },
]


def main() -> None:
    audited_all = json.loads((OUT_DIR / "audited_candidates.json").read_text(encoding="utf-8"))
    bench = json.loads((OUT_DIR / "inkling_local_bench.json").read_text(encoding="utf-8"))
    bench_prefixes = [b["before"][:60].lower() for b in bench]

    def is_bench_overlap(txt: str) -> bool:
        lo = txt[:60].lower()
        return any(p in lo or lo in p for p in bench_prefixes)

    # 1. Start from the 93 auto-PASS pairs (excluding any overlap with the 3 unseen benchmark cases)
    base_pass = [
        x for x in audited_all
        if x["final_status"] == "PASS" and not is_bench_overlap(x["before"])
    ]
    print(f"Loaded {len(base_pass)} auto-PASS pairs from audited_candidates.json (strictly disjoint from 3-case bench).")

    # 2. Audit all 15 curated bullet pairs through the EXACT SAME 6 gates + $0 Tinker LLM critic!
    seen_tokens = []
    # Pre-seed seen_tokens only for deduplicating among bullet pairs (not rejecting against WARN items we didn't include)
    audited_bullets = [deterministic_audit(r, seen_tokens) for r in CURATED_BULLET_PAIRS]
    asyncio.run(run_tinker_llm_audit(audited_bullets, "thinkingmachines/Inkling-2-Mini:peft:65536:free"))
    for it in audited_bullets:
        finalize_status(it)

    pass_bullets = []
    for it in audited_bullets:
        st = it["final_status"]
        la = it.get("llm_audit") or {}
        print(f"  [{st:6s}] {it['id']:26s} det={it['det_status']} llm={la.get('verdict')} fails={it['hard_fails']} warns={it['warns']} | {la.get('reason','')[:90]}")
        if st == "PASS":
            pass_bullets.append(it)
    print(f"Curated bullets passing ALL 6 gates: {len(pass_bullets)}/{len(CURATED_BULLET_PAIRS)}")

    gold = base_pass + pass_bullets
    print(f"\nTotal GOLD v3 pool: {len(gold)} pairs | shapes={Counter(x['shape'] for x in gold)}")

    # 3. Leak-free document-grouped train/eval split (~16% eval, balanced across shapes)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for x in gold:
        by_doc[x["doc_group"]].append(x)

    # Pick held-out docs spanning paragraph, bullets, and passthrough cleanly
    rng = random.Random(42)
    docs = sorted(by_doc.keys())
    rng.shuffle(docs)

    eval_docs: set[str] = set()
    eval_rows: list[dict] = []
    # Guarantee at least 1 passthrough doc and 1 bullet-bearing doc in eval
    for must_shape in ("passthrough", "bullets"):
        for d in docs:
            if d in eval_docs:
                continue
            if any(x["shape"] == must_shape for x in by_doc[d]) and len(by_doc[d]) <= 6:
                eval_docs.add(d)
                eval_rows.extend(by_doc[d])
                break
    target_eval = max(14, int(round(0.16 * len(gold))))
    for d in docs:
        if len(eval_rows) >= target_eval:
            break
        if d in eval_docs:
            continue
        if len(eval_rows) + len(by_doc[d]) <= target_eval + 3:
            eval_docs.add(d)
            eval_rows.extend(by_doc[d])

    train_rows = [x for x in gold if x["doc_group"] not in eval_docs]

    def _to_clean_record(x: dict) -> dict:
        return {
            "id": x["id"],
            "category": x["shape"],
            "source_group": x["source_group"],
            "doc_group": x["doc_group"],
            "before": x["before"],
            "after": x["after"],
            "notes": x.get("notes", ""),
        }

    (DATA_DIR / "curated_v3_pairs.jsonl").write_text(
        "\n".join(json.dumps(_to_clean_record(x), ensure_ascii=False) for x in gold) + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "train_v3.jsonl").write_text(
        "\n".join(json.dumps(_to_clean_record(x), ensure_ascii=False) for x in train_rows) + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "eval_v3.jsonl").write_text(
        "\n".join(json.dumps(_to_clean_record(x), ensure_ascii=False) for x in eval_rows) + "\n",
        encoding="utf-8",
    )

    print(f"\n=== V3 DATASET BUILT (LEAK-FREE DOCUMENT SPLIT) ===")
    print(f"  Train: {len(train_rows)} pairs across {len({x['doc_group'] for x in train_rows})} docs | shapes={Counter(x['shape'] for x in train_rows)}")
    print(f"  Eval : {len(eval_rows)} pairs across {len(eval_docs)} held-out docs ({sorted(eval_docs)}) | shapes={Counter(x['shape'] for x in eval_rows)}")
    assert not ({x["doc_group"] for x in train_rows} & eval_docs), "Doc leakage detected!"


if __name__ == "__main__":
    main()
