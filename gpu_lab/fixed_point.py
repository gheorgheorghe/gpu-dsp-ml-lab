"""Bit-exact integer fixed-point primitives shared with ISO C99 / Vitis HLS exports."""

from __future__ import annotations

import numpy as np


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
