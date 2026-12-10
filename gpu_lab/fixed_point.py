"""Bit-exact integer fixed-point primitives & quantization constants shared with ISO C99 / Vitis HLS."""

from __future__ import annotations

import numpy as np

# Fixed-point format constants (shared identically with C99/Vitis HLS)
ACT_FRAC = 10               # Signed Q6.10 (ap_fixed<16, 6>): range [-32.0, +31.999]
ACT_SCALE = 1 << ACT_FRAC   # 1024
GAMMA_FRAC = 12             # Signed Q4.12 for LayerNorm gamma
GAMMA_SCALE = 1 << GAMMA_FRAC
RSHIFT = 22                 # Per-channel INT8 weight requantization right-shift
RSHIFT_HALF = 1 << (RSHIFT - 1)
LN_EPS_Q20 = 11             # 11 / 2^20 = 1.049e-5 (~ PyTorch LayerNorm eps=1e-5)

SILU_MIN_Q = -16384         # -16.0 in Q6.10
SILU_MAX_Q = 16384          # +16.0 in Q6.10
SILU_STEP_SHIFT = 6         # step = 64 LSB (0.0625)
SILU_STEP = 1 << SILU_STEP_SHIFT
SILU_SEGMENTS = (SILU_MAX_Q - SILU_MIN_Q) // SILU_STEP  # 512 segments -> 513 entries

HID_CH = 48


def build_silu_lut() -> np.ndarray:
    xs = (np.arange(SILU_SEGMENTS + 1, dtype=np.float64) * SILU_STEP + SILU_MIN_Q) / ACT_SCALE
    ys = xs / (1.0 + np.exp(-xs))
    lut = np.rint(ys * ACT_SCALE).astype(np.int64)
    return np.clip(lut, -32768, 32767).astype(np.int16)


def rshift_round_np(val: np.ndarray, shift: int) -> np.ndarray:
    """Symmetric round-half-away-from-zero right shift (matches C99 rshift_round_i64)."""
    half = np.int64(1 << (shift - 1))
    v = val.astype(np.int64, copy=False)
    return np.where(v >= 0, (v + half) >> shift, -(((-v) + half) >> shift))


def rshift_round_scalar(val: int, shift: int) -> int:
    half = 1 << (shift - 1)
    if val >= 0:
        return (val + half) >> shift
    return -(((-val) + half) >> shift)


def div_round_scalar(num: int, den: int) -> int:
    half = den // 2
    if num >= 0:
        return (num + half) // den
    return -(((-num) + half) // den)


def div_round_np(num: np.ndarray, den: int) -> np.ndarray:
    half = np.int64(den // 2)
    n = num.astype(np.int64, copy=False)
    return np.where(n >= 0, (n + half) // den, -(((-n) + half) // den))


def isqrt64_np(arr: np.ndarray) -> np.ndarray:
    """Exact floor integer square root for uint64 arrays (matches C99 isqrt64)."""
    a = np.asarray(arr, dtype=np.uint64)
    res = np.zeros_like(a, dtype=np.uint64)
    for bit in range(31, -1, -1):
        cand = res | (np.uint64(1) << np.uint64(bit))
        res = np.where(cand * cand <= a, cand, res)
    return res


def clamp_i16_np(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, -32768, 32767).astype(np.int16)


def clamp_i16_scalar(v: int) -> int:
    if v < -32768:
        return -32768
    if v > 32767:
        return 32767
    return v


def quantize_conv(weight: np.ndarray, bias: np.ndarray) -> dict[str, np.ndarray]:
    """Per-output-channel symmetric INT8 weight quantization + uint16 RSHIFT=22 multiplier."""
    c_out = weight.shape[0]
    w_q = np.zeros_like(weight, dtype=np.int8)
    mult = np.zeros(c_out, dtype=np.uint16)
    scales = np.zeros(c_out, dtype=np.float64)

    for oc in range(c_out):
        w_oc = weight[oc].astype(np.float64)
        w_max = float(np.max(np.abs(w_oc)))
        scale = max(w_max / 127.0, 1e-8)
        m_int = int(round(scale * (1 << RSHIFT)))
        if m_int > 65535:
            raise ValueError(f"Multiplier overflow ({m_int}) for w_max={w_max}")
        m_int = max(m_int, 1)
        eff_scale = m_int / float(1 << RSHIFT)
        q = np.clip(np.rint(w_oc / eff_scale), -127, 127).astype(np.int8)
        w_q[oc] = q
        mult[oc] = np.uint16(m_int)
        scales[oc] = eff_scale

    b_q = clamp_i16_np(np.rint(bias.astype(np.float64) * ACT_SCALE))
    return {"w_q": w_q, "mult": mult, "b_q": b_q, "eff_scales": scales}
