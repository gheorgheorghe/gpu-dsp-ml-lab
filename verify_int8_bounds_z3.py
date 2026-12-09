#!/usr/bin/env python3
"""Layer 4 Formal Verification (Z3 SMT): Prove ZU1CG INT8 MAC & LUT arithmetic cannot overflow.

Symbolically checks ALL possible signed int16 Q6.10 activations, symmetric int8 weights,
and uint16 RSHIFT=22 requantization multipliers across all three ZU1CG exported networks:
  1. CausalGyroTCN         (max fan-in = 48 * 3 = 144)
  2. Split-KalmanNet       (max fan-in = 64)
  3. (2+1)D TBD Student    (max fan-in = 32 * 9 = 288)
"""

from __future__ import annotations

import sys

import z3

from export_gyro_tcn_zu1cg import (
    HID_CH,
    RSHIFT,
    RSHIFT_HALF,
    SILU_MAX_Q,
    SILU_MIN_Q,
    SILU_SEGMENTS,
    SILU_STEP_SHIFT,
)

INT16_MIN, INT16_MAX = -(1 << 15), (1 << 15) - 1
INT32_MIN, INT32_MAX = -(1 << 31), (1 << 31) - 1
INT64_MIN, INT64_MAX = -(1 << 63), (1 << 63) - 1
WEIGHT_ABS_MAX = 127
MULT_MAX = 65535

NETWORK_MAX_FANIN = {
    "CausalGyroTCN_conv1d_k3": HID_CH * 3,   # 144
    "SplitKalmanNet_gru_fc": 64,              # 64
    "TBD_2p1d_spatial_3x3_c32": 32 * 9,       # 288
}


def prove_unsat(name: str, solver: z3.Solver, violation: z3.BoolRef) -> bool:
    solver.push()
    solver.add(violation)
    res = solver.check()
    if res == z3.sat:
        print(f"[FAIL] {name}: counterexample = {solver.model()}", file=sys.stderr)
        solver.pop()
        return False
    print(f"[PROVED unsat] {name}")
    solver.pop()
    return True


def main() -> int:
    ok = True

    # 1. Prove int32 MAC accumulator and int64 requantization product cannot overflow
    for net_name, max_fanin in NETWORK_MAX_FANIN.items():
        s = z3.Solver()
        x = z3.Int("x")
        w = z3.Int("w")
        mult = z3.Int("mult")
        acc = z3.Int("acc")

        s.add(x >= INT16_MIN, x <= INT16_MAX)
        s.add(w >= -WEIGHT_ABS_MAX, w <= WEIGHT_ABS_MAX)
        s.add(mult >= 1, mult <= MULT_MAX)
        # Bound worst-case sum of `max_fanin` terms x_i * w_i
        max_term = INT16_MIN * (-WEIGHT_ABS_MAX)  # 32768 * 127 = 4,161,536
        s.add(acc >= -max_fanin * max_term, acc <= max_fanin * max_term)

        ok &= prove_unsat(
            f"{net_name}: int32 MAC accumulator no-overflow (fanin={max_fanin})",
            s,
            z3.Or(acc < INT32_MIN, acc > INT32_MAX),
        )

        prod = acc * mult + RSHIFT_HALF
        ok &= prove_unsat(
            f"{net_name}: int64 requantization (acc * mult + RSHIFT_HALF) no-overflow (RSHIFT={RSHIFT})",
            s,
            z3.Or(prod < INT64_MIN, prod > INT64_MAX),
        )

    # 2. Prove SiLU LUT indexing stays strictly in-bounds [0, SILU_SEGMENTS] for all int16 inputs
    s_lut = z3.Solver()
    x_raw = z3.Int("x_raw")
    s_lut.add(x_raw >= INT16_MIN, x_raw <= INT16_MAX)
    x_clamped = z3.If(x_raw < SILU_MIN_Q, SILU_MIN_Q, z3.If(x_raw > SILU_MAX_Q, SILU_MAX_Q, x_raw))
    idx = (x_clamped - SILU_MIN_Q) / (1 << SILU_STEP_SHIFT)
    ok &= prove_unsat(
        f"SiLU LUT index in [0, {SILU_SEGMENTS}] for all int16 inputs",
        s_lut,
        z3.Or(idx < 0, idx > SILU_SEGMENTS),
    )

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
