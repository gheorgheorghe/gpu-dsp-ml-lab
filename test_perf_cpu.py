"""CPU-hermetic C99 INT8 MAC/requantization bit-exact parity & inference latency gate."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from gpu_lab.fixed_point import RSHIFT, clamp_i16_np, rshift_round_np

_C99_INT8_CONV_SRC = r"""
#include <stdint.h>

static inline int64_t rshift_round_i64(int64_t val, int shift) {
    int64_t half = ((int64_t)1) << (shift - 1);
    return (val >= 0) ? ((val + half) >> shift) : -(((-val) + half) >> shift);
}

static inline int16_t clamp_i16(int64_t v) {
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

/* Exact ZU1CG Gyro-TCN-sized INT8 Conv1D (C_in=48, C_out=48, K=3, Q6.10 activations) */
void zu1cg_int8_conv1d_step(
    const int16_t *x_q10,     /* [3 * c_in] */
    const int8_t  *w_q8,      /* [c_out * 3 * c_in] */
    const uint16_t *mult_q22, /* [c_out] */
    const int16_t *b_q10,     /* [c_out] */
    int16_t       *y_q10,     /* [c_out] */
    int c_in,
    int c_out,
    int k_size,
    int rshift
) {
    int fanin = c_in * k_size;
    for (int oc = 0; oc < c_out; ++oc) {
        int32_t acc = 0;
        const int8_t *w_row = w_q8 + oc * fanin;
        for (int i = 0; i < fanin; ++i) {
            acc += (int32_t)x_q10[i] * (int32_t)w_row[i];
        }
        int64_t prod = (int64_t)acc * (int64_t)mult_q22[oc];
        int64_t req = rshift_round_i64(prod, rshift) + (int64_t)b_q10[oc];
        y_q10[oc] = clamp_i16(req);
    }
}
"""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
def test_c99_int8_conv_bit_exact_parity_and_latency_budget(tmp_path: Path) -> None:
    c_file = tmp_path / "zu1cg_int8_bench.c"
    so_file = tmp_path / "libzu1cg_int8_bench.so"
    c_file.write_text(_C99_INT8_CONV_SRC, encoding="utf-8")

    res = subprocess.run(
        ["gcc", "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(c_file), "-o", str(so_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"gcc failed: {res.stderr}"

    lib = ctypes.CDLL(str(so_file))
    lib.zu1cg_int8_conv1d_step.argtypes = [
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]

    rng = np.random.default_rng(2026)
    c_in, c_out, k_size = 48, 48, 3
    fanin = c_in * k_size
    x = rng.integers(-4096, 4096, size=(fanin,), dtype=np.int16)
    w = rng.integers(-127, 128, size=(c_out, fanin), dtype=np.int8)
    mult = rng.integers(100, 12000, size=(c_out,), dtype=np.uint16)
    bias = rng.integers(-512, 512, size=(c_out,), dtype=np.int16)
    y_c99 = np.zeros((c_out,), dtype=np.int16)

    # 1. Bit-exact 0-LSB parity against Python fixed-point reference
    acc_py = (w.astype(np.int64) @ x.astype(np.int64)).astype(np.int64)
    y_py = clamp_i16_np(rshift_round_np(acc_py * mult.astype(np.int64), RSHIFT) + bias.astype(np.int64))

    lib.zu1cg_int8_conv1d_step(
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        w.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        mult.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        bias.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        y_c99.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        c_in,
        c_out,
        k_size,
        RSHIFT,
    )
    assert np.array_equal(y_c99, y_py), "C99 INT8 Conv1D diverged from Python reference!"

    # 2. Latency regression gate over 100 steps (48x48x3 = 6,912 INT8 MACs/step)
    n_steps = 100
    t0 = time.perf_counter()
    for _ in range(n_steps):
        lib.zu1cg_int8_conv1d_step(
            x.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            mult.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            bias.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            y_c99.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            c_in,
            c_out,
            k_size,
            RSHIFT,
        )
    total_ms = (time.perf_counter() - t0) * 1e3
    budget_ms = 25.0 if os.environ.get("CI") else 8.0
    assert total_ms < budget_ms, f"100x C99 INT8 Conv1D steps took {total_ms:.2f} ms >= {budget_ms:.1f} ms"
