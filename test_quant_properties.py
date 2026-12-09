"""Layer 3 Hypothesis property-based & differential tests for ZU1CG fixed-point primitives."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from export_gyro_tcn_zu1cg import (
    ACT_SCALE,
    RSHIFT,
    SILU_MAX_Q,
    SILU_MIN_Q,
    build_silu_lut,
    div_round_np,
    div_round_scalar,
    isqrt64_np,
    quantize_conv,
    rshift_round_np,
    rshift_round_scalar,
)


@given(
    val=st.integers(min_value=-(1 << 48), max_value=(1 << 48)),
    shift=st.integers(min_value=1, max_value=30),
)
def test_rshift_round_scalar_vs_np_and_symmetry(val: int, shift: int) -> None:
    s_pos = rshift_round_scalar(val, shift)
    s_neg = rshift_round_scalar(-val, shift)
    assert s_neg == -s_pos
    np_out = int(rshift_round_np(np.array([val], dtype=np.int64), shift)[0])
    assert np_out == s_pos


@given(
    a=st.integers(min_value=-(1 << 30), max_value=(1 << 30)),
    b=st.integers(min_value=-(1 << 30), max_value=(1 << 30)),
    shift=st.integers(min_value=1, max_value=24),
)
def test_rshift_round_monotonic(a: int, b: int, shift: int) -> None:
    if a <= b:
        assert rshift_round_scalar(a, shift) <= rshift_round_scalar(b, shift)


@given(
    num=st.integers(min_value=-(1 << 40), max_value=(1 << 40)),
    den=st.integers(min_value=1, max_value=100_000),
)
def test_div_round_scalar_vs_np_and_symmetry(num: int, den: int) -> None:
    s_pos = div_round_scalar(num, den)
    s_neg = div_round_scalar(-num, den)
    assert s_neg == -s_pos
    np_out = int(div_round_np(np.array([num], dtype=np.int64), den)[0])
    assert np_out == s_pos


@given(x=st.integers(min_value=0, max_value=(1 << 62) - 1))
def test_isqrt64_exact_floor_sqrt(x: int) -> None:
    r = int(isqrt64_np(np.array([x], dtype=np.uint64))[0])
    assert r == math.isqrt(x)
    assert r * r <= x < (r + 1) * (r + 1)


@settings(max_examples=50)
@given(
    c_out=st.integers(min_value=1, max_value=8),
    c_in=st.integers(min_value=1, max_value=8),
    k=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_quantize_conv_bounds_and_reconstruction_error(c_out: int, c_in: int, k: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    weight = rng.uniform(-1.5, 1.5, size=(c_out, c_in, k)).astype(np.float32)
    bias = rng.uniform(-2.0, 2.0, size=(c_out,)).astype(np.float32)

    q = quantize_conv(weight, bias)
    w_q = q["w_q"]
    mult = q["mult"]
    eff_scales = q["eff_scales"]

    assert w_q.dtype == np.int8
    assert int(np.min(w_q)) >= -127 and int(np.max(w_q)) <= 127
    assert mult.dtype == np.uint16
    assert int(np.min(mult)) >= 1 and int(np.max(mult)) <= 65535

    for oc in range(c_out):
        assert math.isclose(float(eff_scales[oc]), int(mult[oc]) / float(1 << RSHIFT), rel_tol=0.0, abs_tol=1e-12)
        recon = w_q[oc].astype(np.float64) * float(eff_scales[oc])
        max_err = float(np.max(np.abs(recon - weight[oc].astype(np.float64))))
        # Rounding error bounded by half a quantum + tiny float32/scale-rounding slack
        assert max_err <= float(eff_scales[oc]) * 0.55 + 1e-6


def test_silu_lut_domain_and_range() -> None:
    lut = build_silu_lut()
    assert lut.dtype == np.int16
    assert int(lut[0]) == 0  # SiLU(-16) ~= 0
    assert abs(int(lut[-1]) - SILU_MAX_Q) <= 2  # SiLU(+16) ~= +16.0 in Q6.10
    assert SILU_MIN_Q < 0 < SILU_MAX_Q
    assert ACT_SCALE == 1024
