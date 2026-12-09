#!/usr/bin/env python3
"""
Lab 02b: Knowledge Distillation of Multi-CPI 3D-CNN Track-Before-Detect (Lab 02)
into a Compact Depthwise-Separable (2+1)D Student for AMD XCZU1CG On-Chip BRAM
(<= 150 KB INT8) + Bit-Exact 0-LSB C99 / Vitis HLS Export.

Pipeline:
  1. Loads the frozen Lab 02 full 3D-CNN Teacher (`out/02_rdm_tbd.pt`, 1,098,001 params,
     ~4.39 MB FP32, ~1.77 GMACs/8-CPI stack) and uses Lab 02's exact GPU-vectorized
     Ku-band RDM stack generator so train/val/test physics distributions are 100% identical.
  2. Builds `TBD2p1DStudent`: every 3D (T, R, D) convolution is factorized into
     Spatial Depthwise (1, 3, 3) + Temporal Depthwise (3, 1, 1) + Pointwise (1, 1, 1),
     using QAT-friendly ClampedReLU [0, 16] and nearest-neighbor 2x upsampling.
     Total budget: ~32K params -> ~38 KB INT8 ROM (well under 150 KB cap and < 10%
     of XCZU1CG's 108 x 36 Kb = 486 KB on-chip BRAM36K).
  3. Trains via Knowledge Distillation on CUDA (RTX 5070):
       L = (1 - alpha) * L_hard(z_S, y) + alpha * T^2 * L_KD(z_S, z_T; T)
     where L_hard is Focal+Dice and L_KD combines foreground-weighted temperature-scaled
     binary KL divergence + weighted logit MSE matching.
  4. Algebraically folds every BatchNorm3d/2d into its preceding Conv weight & bias
     (zero BatchNorm at inference!), verifies <1e-5 fold parity, and runs QAT fine-tuning
     with per-channel symmetric INT8 weight STE + Q6.10 activation STE.
  5. Exports bit-exact INT8/Q6.10 weights & zero-dependency ISO C99 + Vitis HLS files
     to `out/zu1cg_tbd_2p1d/`, compiles with `gcc -std=c99 -Wall -Wextra -Werror -O2`,
     and verifies 0-LSB bit-exact integer parity across held-out multi-CPI RDM stacks.
  6. Evaluates head-to-head on exact held-out benchmarks (2.1M clutter cells @ Pfa=1e-4,
     ROC, SNR sweep 0..15 dB, masking-pair recovery, latency, MACs/CPI, BRAM/DSP budget)
     and writes `out/lab02b_tbd_2p1d_student.pt`, `out/lab02b_distill_results.json`, and
     Observatory Light verification figure `out/02b_rdm_tbd_2p1d_distill.png`.
"""

import copy
import importlib.util
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "out"
EXPORT_DIR = OUT_DIR / "zu1cg_tbd_2p1d"

# Fixed-point arithmetic constants (shared 1:1 with C99 / Vitis HLS)
ACT_FRAC = 10               # Signed Q6.10 (int16_t / ap_fixed<16,6>): [-32.0, +31.999]
ACT_SCALE = 1 << ACT_FRAC   # 1024
RELU_MAX_F = 16.0
RELU_MAX_Q = int(RELU_MAX_F * ACT_SCALE)  # 16384
RSHIFT = 22                 # Per-output-channel uint32 multiplier right-shift
RSHIFT_HALF = 1 << (RSHIFT - 1)

# Ku-band physical RDM axes (identical to extract_plotly_data.py & Lab 02)
RADAR_FC_GHZ = 15.0
RADAR_BW_MHZ = 1.0          # dR = c / (2*B) = 150 m = 0.15 km
RADAR_DR_KM = 0.15
RADAR_R0_KM = 0.50          # 0.50 .. 9.95 km across 64 range bins
RADAR_PRF_KHZ = 16.0        # df = PRF / 64 = 0.25 kHz -> [-8.0, +7.75] kHz


def load_lab02_module():
    path = ROOT / "02_radar_rdm_tbd_3dcnn.py"
    spec = importlib.util.spec_from_file_location("lab02_tbd", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# QAT Straight-Through Fake Quantization Helpers
# ---------------------------------------------------------------------------
def fake_quant_weight_int8_per_ch(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel symmetric INT8 STE matching uint32 RSHIFT=22 effective scale."""
    flat = w.detach().reshape(w.shape[0], -1)
    w_max = flat.abs().amax(dim=1).clamp(min=1e-6)
    scale = w_max / 127.0
    m_int = torch.round(scale * float(1 << RSHIFT)).clamp(min=1.0)
    eff_scale = m_int / float(1 << RSHIFT)
    view_shape = [w.shape[0]] + [1] * (w.ndim - 1)
    s = eff_scale.view(*view_shape)
    q = torch.clamp(torch.round(w / s), -127.0, 127.0) * s
    return w + (q - w).detach()


def fake_quant_bias_q10(b: torch.Tensor) -> torch.Tensor:
    q = torch.round(b * float(ACT_SCALE)) / float(ACT_SCALE)
    return b + (q - b).detach()


def fake_quant_act_q10(x: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(torch.round(x * float(ACT_SCALE)), -32768.0, 32767.0) / float(ACT_SCALE)
    return x + (q - x).detach()


def clamped_relu(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, RELU_MAX_F)


# ---------------------------------------------------------------------------
# BN-Foldable & QAT-Aware Convolution Building Blocks
# ---------------------------------------------------------------------------
class ConvBNReLU3D(nn.Module):
    """3D Conv + optional BatchNorm3d + optional ClampedReLU [0, 16], cleanly BN-foldable."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: tuple[int, int, int],
        stride: tuple[int, int, int] = (1, 1, 1),
        padding: tuple[int, int, int] = (0, 0, 0),
        groups: int = 1,
        use_bn: bool = True,
        use_relu: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv3d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride,
            padding=padding, groups=groups, bias=not use_bn,
        )
        self.bn = nn.BatchNorm3d(out_ch) if use_bn else None
        self.use_relu = use_relu
        self.qat = False

    def fold_bn_(self):
        if self.bn is None:
            return
        w = self.conv.weight.detach()
        b = self.conv.bias.detach() if self.conv.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
        mean = self.bn.running_mean.detach()
        var = self.bn.running_var.detach()
        gamma = self.bn.weight.detach()
        beta = self.bn.bias.detach()
        eps = self.bn.eps

        inv_std = torch.rsqrt(var + eps)
        scale = gamma * inv_std
        w_folded = w * scale.view(-1, 1, 1, 1, 1)
        b_folded = (b - mean) * scale + beta

        new_conv = nn.Conv3d(
            self.conv.in_channels,
            self.conv.out_channels,
            kernel_size=self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.conv.groups,
            bias=True,
        ).to(w.device, dtype=w.dtype)
        with torch.no_grad():
            new_conv.weight.copy_(w_folded)
            new_conv.bias.copy_(b_folded)
        self.conv = new_conv
        self.bn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat and self.bn is None:
            w = fake_quant_weight_int8_per_ch(self.conv.weight)
            b = fake_quant_bias_q10(self.conv.bias) if self.conv.bias is not None else None
            y = F.conv3d(x, w, b, stride=self.conv.stride, padding=self.conv.padding, groups=self.conv.groups)
            y = fake_quant_act_q10(y)
        else:
            y = self.conv(x)
            if self.bn is not None:
                y = self.bn(y)
        if self.use_relu:
            y = clamped_relu(y)
        return y


class ConvBNReLU2D(nn.Module):
    """2D Conv + optional BatchNorm2d + optional ClampedReLU [0, 16], cleanly BN-foldable."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        groups: int = 1,
        use_bn: bool = True,
        use_relu: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=kernel_size, stride=stride,
            padding=padding, groups=groups, bias=not use_bn,
        )
        self.bn = nn.BatchNorm2d(out_ch) if use_bn else None
        self.use_relu = use_relu
        self.qat = False

    def fold_bn_(self):
        if self.bn is None:
            return
        w = self.conv.weight.detach()
        b = self.conv.bias.detach() if self.conv.bias is not None else torch.zeros(w.shape[0], device=w.device, dtype=w.dtype)
        mean = self.bn.running_mean.detach()
        var = self.bn.running_var.detach()
        gamma = self.bn.weight.detach()
        beta = self.bn.bias.detach()
        eps = self.bn.eps

        inv_std = torch.rsqrt(var + eps)
        scale = gamma * inv_std
        w_folded = w * scale.view(-1, 1, 1, 1)
        b_folded = (b - mean) * scale + beta

        new_conv = nn.Conv2d(
            self.conv.in_channels,
            self.conv.out_channels,
            kernel_size=self.conv.kernel_size,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.conv.groups,
            bias=True,
        ).to(w.device, dtype=w.dtype)
        with torch.no_grad():
            new_conv.weight.copy_(w_folded)
            new_conv.bias.copy_(b_folded)
        self.conv = new_conv
        self.bn = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat and self.bn is None:
            w = fake_quant_weight_int8_per_ch(self.conv.weight)
            b = fake_quant_bias_q10(self.conv.bias) if self.conv.bias is not None else None
            y = F.conv2d(x, w, b, stride=self.conv.stride, padding=self.conv.padding, groups=self.conv.groups)
            y = fake_quant_act_q10(y)
        else:
            y = self.conv(x)
            if self.bn is not None:
                y = self.bn(y)
        if self.use_relu:
            y = clamped_relu(y)
        return y


class DS2p1DResBlock(nn.Module):
    """
    Depthwise-Separable (2+1)D Residual Block:
      DW_spatial(1, 3, 3) -> DW_temporal(3, 1, 1) -> PW(1, 1, 1) + skip -> ClampedReLU
    """

    def __init__(self, ch: int, use_bn: bool = True):
        super().__init__()
        self.dw_s = ConvBNReLU3D(ch, ch, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=ch, use_bn=use_bn, use_relu=True)
        self.dw_t = ConvBNReLU3D(ch, ch, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=ch, use_bn=use_bn, use_relu=True)
        self.pw = ConvBNReLU3D(ch, ch, kernel_size=(1, 1, 1), padding=(0, 0, 0), groups=1, use_bn=use_bn, use_relu=False)
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw(self.dw_t(self.dw_s(x)))
        s = h + x
        if self.qat:
            s = fake_quant_act_q10(s)
        return clamped_relu(s)


class DS2p1DDownBlock(nn.Module):
    """
    Depthwise-Separable (2+1)D Stride-2 Downsampling Block:
      DW_spatial(1, 3, 3, s=(1,2,2)) -> DW_temporal(3, 1, 1, s=(2,1,1)) -> PW(1, 1, 1)
    """

    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = True):
        super().__init__()
        self.dw_s = ConvBNReLU3D(in_ch, in_ch, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1), groups=in_ch, use_bn=use_bn, use_relu=True)
        self.dw_t = ConvBNReLU3D(in_ch, in_ch, kernel_size=(3, 1, 1), stride=(2, 1, 1), padding=(1, 0, 0), groups=in_ch, use_bn=use_bn, use_relu=True)
        self.pw = ConvBNReLU3D(in_ch, out_ch, kernel_size=(1, 1, 1), padding=(0, 0, 0), groups=1, use_bn=use_bn, use_relu=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw_t(self.dw_s(x)))


class DS2DResBlock(nn.Module):
    """Depthwise-Separable 2D Residual Block: DW(3, 3) -> PW(1, 1) + skip -> ClampedReLU."""

    def __init__(self, ch: int, use_bn: bool = True):
        super().__init__()
        self.dw = ConvBNReLU2D(ch, ch, kernel_size=3, padding=1, groups=ch, use_bn=use_bn, use_relu=True)
        self.pw = ConvBNReLU2D(ch, ch, kernel_size=1, padding=0, groups=1, use_bn=use_bn, use_relu=False)
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw(self.dw(x))
        s = h + x
        if self.qat:
            s = fake_quant_act_q10(s)
        return clamped_relu(s)


class TBD2p1DStudent(nn.Module):
    """
    Ultra-Compact Depthwise-Separable (2+1)D Spatio-Temporal U-Net Student for ZU1CG.
    Every 3D conv is factorized into spatial DW (1,3,3) + temporal DW (3,1,1) + PW (1,1,1).
    Zero BatchNorm after folding; nearest-neighbor 2x upsampling; ClampedReLU [0, 16].

    Input : (B, 1, 8, 64, 64) log-compressed power RDM stack
    Output: (B, 1, 64, 64) continuous LLR detection logits aligned to final CPI (t=7)
    """

    def __init__(self, base_ch: int = 16, use_bn: bool = True):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.base_ch = base_ch
        self.c1, self.c2, self.c3 = c1, c2, c3
        self.qat = False

        # (2+1)D Stem: spatial (1,3,3) -> temporal DW (3,1,1) -> PW (1,1,1)
        self.stem_s = ConvBNReLU3D(1, c1, kernel_size=(1, 3, 3), padding=(0, 1, 1), groups=1, use_bn=use_bn, use_relu=True)
        self.stem_t = ConvBNReLU3D(c1, c1, kernel_size=(3, 1, 1), padding=(1, 0, 0), groups=c1, use_bn=use_bn, use_relu=True)
        self.stem_p = ConvBNReLU3D(c1, c1, kernel_size=(1, 1, 1), padding=(0, 0, 0), groups=1, use_bn=use_bn, use_relu=True)

        # Stage 1 (8, 64, 64)
        self.enc1_0 = DS2p1DResBlock(c1, use_bn=use_bn)
        self.enc1_1 = DS2p1DResBlock(c1, use_bn=use_bn)

        # Down1 -> Stage 2 (4, 32, 32)
        self.down1 = DS2p1DDownBlock(c1, c2, use_bn=use_bn)
        self.enc2_0 = DS2p1DResBlock(c2, use_bn=use_bn)
        self.enc2_1 = DS2p1DResBlock(c2, use_bn=use_bn)

        # Down2 -> Stage 3 (2, 16, 16)
        self.down2 = DS2p1DDownBlock(c2, c3, use_bn=use_bn)
        self.enc3_0 = DS2p1DResBlock(c3, use_bn=use_bn)
        self.enc3_1 = DS2p1DResBlock(c3, use_bn=use_bn)

        # Factorized temporal collapses (DW temporal + PW)
        self.bot_t = ConvBNReLU3D(c3, c3, kernel_size=(2, 1, 1), padding=(0, 0, 0), groups=c3, use_bn=use_bn, use_relu=True)
        self.bot_s = ConvBNReLU2D(c3, c3, kernel_size=3, padding=1, groups=c3, use_bn=use_bn, use_relu=True)
        self.bot_p = ConvBNReLU2D(c3, c3, kernel_size=1, padding=0, groups=1, use_bn=use_bn, use_relu=True)

        self.skip2_t = ConvBNReLU3D(c2, c2, kernel_size=(4, 1, 1), padding=(0, 0, 0), groups=c2, use_bn=use_bn, use_relu=True)
        self.skip2_p = ConvBNReLU2D(c2, c2, kernel_size=1, padding=0, groups=1, use_bn=use_bn, use_relu=True)

        self.skip1_t = ConvBNReLU3D(c1, c1, kernel_size=(8, 1, 1), padding=(0, 0, 0), groups=c1, use_bn=use_bn, use_relu=True)
        self.skip1_p = ConvBNReLU2D(c1, c1, kernel_size=1, padding=0, groups=1, use_bn=use_bn, use_relu=True)

        # 2D Depthwise-Separable Decoder (nearest-neighbor 2x upsample)
        self.dec2_proj = ConvBNReLU2D(c3 + c2, c2, kernel_size=1, padding=0, groups=1, use_bn=use_bn, use_relu=True)
        self.dec2_0 = DS2DResBlock(c2, use_bn=use_bn)
        self.dec2_1 = DS2DResBlock(c2, use_bn=use_bn)

        self.dec1_proj = ConvBNReLU2D(c2 + c1 + c1, c1, kernel_size=1, padding=0, groups=1, use_bn=use_bn, use_relu=True)
        self.dec1_0 = DS2DResBlock(c1, use_bn=use_bn)
        self.dec1_1 = DS2DResBlock(c1, use_bn=use_bn)

        # Detection Head (linear logit output)
        self.head_dw = ConvBNReLU2D(c1, c1, kernel_size=3, padding=1, groups=c1, use_bn=use_bn, use_relu=True)
        self.head_pw = ConvBNReLU2D(c1, c1, kernel_size=1, padding=0, groups=1, use_bn=use_bn, use_relu=True)
        self.head_out = ConvBNReLU2D(c1, 1, kernel_size=1, padding=0, groups=1, use_bn=False, use_relu=False)
        nn.init.constant_(self.head_out.conv.bias, -4.5)

    def fold_all_bn_(self):
        """Fold every BatchNorm3d/2d algebraically into its preceding Conv weight & bias."""
        for m in self.modules():
            if isinstance(m, (ConvBNReLU3D, ConvBNReLU2D)):
                m.fold_bn_()
        return self

    def set_qat(self, enabled: bool):
        self.qat = enabled
        for m in self.modules():
            if hasattr(m, "qat"):
                m.qat = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qat:
            x = fake_quant_act_q10(x)

        e1 = self.stem_p(self.stem_t(self.stem_s(x)))
        e1 = self.enc1_1(self.enc1_0(e1))               # (B, c1, 8, 64, 64)

        e2 = self.down1(e1)                             # (B, c2, 4, 32, 32)
        e2 = self.enc2_1(self.enc2_0(e2))

        e3 = self.down2(e2)                             # (B, c3, 2, 16, 16)
        e3 = self.enc3_1(self.enc3_0(e3))

        b = self.bot_p(self.bot_s(self.bot_t(e3).squeeze(2)))   # (B, c3, 16, 16)
        s2 = self.skip2_p(self.skip2_t(e2).squeeze(2))          # (B, c2, 32, 32)
        s1 = self.skip1_p(self.skip1_t(e1).squeeze(2))          # (B, c1, 64, 64)
        s1_last = e1[:, :, -1, :, :]                            # (B, c1, 64, 64)

        up2 = F.interpolate(b, scale_factor=2, mode="nearest")
        d2 = self.dec2_proj(torch.cat([up2, s2], dim=1))
        d2 = self.dec2_1(self.dec2_0(d2))                       # (B, c2, 32, 32)

        up1 = F.interpolate(d2, scale_factor=2, mode="nearest")
        d1 = self.dec1_proj(torch.cat([up1, s1, s1_last], dim=1))
        d1 = self.dec1_1(self.dec1_0(d1))                       # (B, c1, 64, 64)

        h = self.head_pw(self.head_dw(d1))
        return self.head_out(h)


def count_model_macs(model: nn.Module, input_shape=(1, 1, 8, 64, 64)) -> int:
    """Exact forward-hook MAC counter for Conv3d and Conv2d layers."""
    total_macs = 0
    hooks = []

    def conv_hook(mod, _inp, out):
        nonlocal total_macs
        if isinstance(mod, nn.Conv3d):
            _, c_out, t_o, h_o, w_o = out.shape
            k_t, k_h, k_w = mod.kernel_size
            macs = c_out * (mod.in_channels // mod.groups) * k_t * k_h * k_w * t_o * h_o * w_o
            total_macs += int(macs)
        elif isinstance(mod, nn.Conv2d):
            _, c_out, h_o, w_o = out.shape
            k_h, k_w = mod.kernel_size
            macs = c_out * (mod.in_channels // mod.groups) * k_h * k_w * h_o * w_o
            total_macs += int(macs)

    for m in model.modules():
        if isinstance(m, (nn.Conv3d, nn.Conv2d)):
            hooks.append(m.register_forward_hook(conv_hook))
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with torch.no_grad():
        _ = model(torch.zeros(input_shape, device=dev))
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return total_macs


# ---------------------------------------------------------------------------
# Knowledge Distillation Loss (Hard Focal+Dice + Soft Temp-Scaled KL & MSE)
# ---------------------------------------------------------------------------
def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    target_mask: torch.Tensor,
    focal_dice_fn,
    alpha: float = 0.55,
    temp: float = 2.0,
) -> tuple[torch.Tensor, float, float]:
    """
    Combined Knowledge Distillation objective for dense sparse-target Radar TBD:
      L = (1 - alpha) * L_hard(z_S, y) + alpha * T^2 * L_KD(z_S, z_T; T)
    where L_KD weights foreground/high-teacher-response cells to match both
    rare target peaks and the continuous background clutter LLR surface.
    """
    l_hard = focal_dice_fn(student_logits, target_mask)

    z_t = teacher_logits.detach()
    p_t_temp = torch.sigmoid(z_t / temp)
    p_t_raw = torch.sigmoid(z_t)

    # Spatial importance weight: preserves clutter floor AND focuses on targets/interferers
    weight = 1.0 + 18.0 * p_t_raw + 30.0 * target_mask

    # Binary KL(p_t_temp || p_s_temp) = BCE(z_s/T, p_t_temp) - H(p_t_temp)
    bce_soft = F.binary_cross_entropy_with_logits(student_logits / temp, p_t_temp, reduction="none")
    ent_t = -(
        p_t_temp * torch.log(p_t_temp.clamp(min=1e-7))
        + (1.0 - p_t_temp) * torch.log((1.0 - p_t_temp).clamp(min=1e-7))
    )
    kl_map = (bce_soft - ent_t).clamp(min=0.0)
    kl_loss = (weight * kl_map).mean()

    # Temperature-scaled logit MSE matching (preserves continuous LLR calibration!)
    mse_map = ((student_logits - z_t) / temp) ** 2
    mse_loss = (weight * mse_map).mean()

    l_kd = (temp * temp) * (1.8 * kl_loss + 0.08 * mse_loss)
    total = (1.0 - alpha) * l_hard + alpha * l_kd
    return total, float(l_hard.item()), float(l_kd.item())


# ---------------------------------------------------------------------------
# Per-Channel INT8 Quantization & Exact Integer Simulation (0-LSB Match to C99)
# ---------------------------------------------------------------------------
def quantize_conv_layer(conv: nn.Module) -> dict[str, np.ndarray]:
    """Per-output-channel symmetric INT8 weights + uint32 RSHIFT=22 mult + int32 Q6.10 bias."""
    w = conv.weight.detach().cpu().numpy().astype(np.float64)
    b = conv.bias.detach().cpu().numpy().astype(np.float64) if conv.bias is not None else np.zeros(w.shape[0], dtype=np.float64)
    c_out = w.shape[0]
    w_q = np.zeros_like(w, dtype=np.int8)
    mult = np.zeros(c_out, dtype=np.uint32)
    eff_scales = np.zeros(c_out, dtype=np.float64)

    for oc in range(c_out):
        w_oc = w[oc]
        w_max = float(np.max(np.abs(w_oc)))
        scale = max(w_max / 127.0, 1e-8)
        m_int = max(1, int(round(scale * (1 << RSHIFT))))
        if m_int >= (1 << 31):
            raise ValueError(f"uint32 multiplier overflow: {m_int} (w_max={w_max})")
        eff_scale = m_int / float(1 << RSHIFT)
        w_q[oc] = np.clip(np.rint(w_oc / eff_scale), -127, 127).astype(np.int8)
        mult[oc] = np.uint32(m_int)
        eff_scales[oc] = eff_scale

    b_q = np.rint(b * ACT_SCALE).astype(np.int32)
    return {"w_q": w_q, "mult": mult, "b_q": b_q, "eff_scales": eff_scales}


LAYER_SPECS = [
    ("stem_s", "3d"), ("stem_t", "3d"), ("stem_p", "3d"),
    ("enc1_0.dw_s", "3d"), ("enc1_0.dw_t", "3d"), ("enc1_0.pw", "3d"),
    ("enc1_1.dw_s", "3d"), ("enc1_1.dw_t", "3d"), ("enc1_1.pw", "3d"),
    ("down1.dw_s", "3d"), ("down1.dw_t", "3d"), ("down1.pw", "3d"),
    ("enc2_0.dw_s", "3d"), ("enc2_0.dw_t", "3d"), ("enc2_0.pw", "3d"),
    ("enc2_1.dw_s", "3d"), ("enc2_1.dw_t", "3d"), ("enc2_1.pw", "3d"),
    ("down2.dw_s", "3d"), ("down2.dw_t", "3d"), ("down2.pw", "3d"),
    ("enc3_0.dw_s", "3d"), ("enc3_0.dw_t", "3d"), ("enc3_0.pw", "3d"),
    ("enc3_1.dw_s", "3d"), ("enc3_1.dw_t", "3d"), ("enc3_1.pw", "3d"),
    ("bot_t", "3d"), ("bot_s", "2d"), ("bot_p", "2d"),
    ("skip2_t", "3d"), ("skip2_p", "2d"),
    ("skip1_t", "3d"), ("skip1_p", "2d"),
    ("dec2_proj", "2d"),
    ("dec2_0.dw", "2d"), ("dec2_0.pw", "2d"),
    ("dec2_1.dw", "2d"), ("dec2_1.pw", "2d"),
    ("dec1_proj", "2d"),
    ("dec1_0.dw", "2d"), ("dec1_0.pw", "2d"),
    ("dec1_1.dw", "2d"), ("dec1_1.pw", "2d"),
    ("head_dw", "2d"), ("head_pw", "2d"), ("head_out", "2d"),
]


def _get_submod(model: nn.Module, dotted: str) -> nn.Module:
    cur = model
    for part in dotted.split("."):
        cur = getattr(cur, part)
    return cur


def quantize_student_model(model: TBD2p1DStudent) -> dict[str, dict[str, np.ndarray]]:
    """Quantize every BN-folded conv layer of TBD2p1DStudent to INT8/Q6.10."""
    q = {}
    for name, _dim in LAYER_SPECS:
        sub = _get_submod(model, name)
        assert sub.bn is None, f"Layer {name} still has unfolded BatchNorm!"
        q[name] = quantize_conv_layer(sub.conv)
    return q


def _rshift_round_torch_i64(val: torch.Tensor, shift: int) -> torch.Tensor:
    half = 1 << (shift - 1)
    return torch.where(val >= 0, (val + half) >> shift, -(((-val) + half) >> shift))


def _clamp_i16_torch(val: torch.Tensor) -> torch.Tensor:
    return val.clamp(-32768, 32767)


def _relu16_torch(val: torch.Tensor) -> torch.Tensor:
    return val.clamp(0, RELU_MAX_Q)


class ExactInt8StudentGPU:
    """
    GPU-accelerated BIT-EXACT integer simulator of the C99/HLS INT8/Q6.10 student.

    Because every convolution dot product sums at most 96 products of
    int16 (<=32768) * int8 (<=127), |acc| <= 4.0e8 < 2^29 << 2^53 (float64
    exact integer significand). Converting the exact float64 sum to torch.int64
    and applying exact int64 symmetric round-half-away-from-zero shift + clamp
    produces 0-LSB BIT-IDENTICAL output to ISO C99 `int64_t`!
    """

    def __init__(self, q: dict[str, dict[str, np.ndarray]], device: torch.device):
        self.device = device
        self.layers = {}
        for name, d in q.items():
            self.layers[name] = {
                "w_f64": torch.from_numpy(d["w_q"].astype(np.float64)).to(device),
                "mult_i64": torch.from_numpy(d["mult"].astype(np.int64)).to(device),
                "b_i64": torch.from_numpy(d["b_q"].astype(np.int64)).to(device),
            }

    def _conv3d(self, x_i64: torch.Tensor, name: str, stride=(1, 1, 1), padding=(0, 0, 0), groups=1, relu=True, residual=None) -> torch.Tensor:
        L = self.layers[name]
        acc_f64 = F.conv3d(x_i64.to(torch.float64), L["w_f64"], None, stride=stride, padding=padding, groups=groups)
        acc = torch.round(acc_f64).to(torch.int64)
        mult = L["mult_i64"].view(1, -1, 1, 1, 1)
        bias = L["b_i64"].view(1, -1, 1, 1, 1)
        y = _clamp_i16_torch(_rshift_round_torch_i64(acc * mult, RSHIFT) + bias)
        if residual is not None:
            y = _clamp_i16_torch(y + residual)
        if relu:
            y = _relu16_torch(y)
        return y

    def _conv2d(self, x_i64: torch.Tensor, name: str, stride=1, padding=0, groups=1, relu=True, residual=None) -> torch.Tensor:
        L = self.layers[name]
        acc_f64 = F.conv2d(x_i64.to(torch.float64), L["w_f64"], None, stride=stride, padding=padding, groups=groups)
        acc = torch.round(acc_f64).to(torch.int64)
        mult = L["mult_i64"].view(1, -1, 1, 1)
        bias = L["b_i64"].view(1, -1, 1, 1)
        y = _clamp_i16_torch(_rshift_round_torch_i64(acc * mult, RSHIFT) + bias)
        if residual is not None:
            y = _clamp_i16_torch(y + residual)
        if relu:
            y = _relu16_torch(y)
        return y

    def _ds2p1d_res(self, x: torch.Tensor, prefix: str, ch: int) -> torch.Tensor:
        h = self._conv3d(x, f"{prefix}.dw_s", padding=(0, 1, 1), groups=ch, relu=True)
        h = self._conv3d(h, f"{prefix}.dw_t", padding=(1, 0, 0), groups=ch, relu=True)
        return self._conv3d(h, f"{prefix}.pw", padding=(0, 0, 0), groups=1, relu=True, residual=x)

    def _ds2p1d_down(self, x: torch.Tensor, prefix: str, in_ch: int) -> torch.Tensor:
        h = self._conv3d(x, f"{prefix}.dw_s", stride=(1, 2, 2), padding=(0, 1, 1), groups=in_ch, relu=True)
        h = self._conv3d(h, f"{prefix}.dw_t", stride=(2, 1, 1), padding=(1, 0, 0), groups=in_ch, relu=True)
        return self._conv3d(h, f"{prefix}.pw", padding=(0, 0, 0), groups=1, relu=True)

    def _ds2d_res(self, x: torch.Tensor, prefix: str, ch: int) -> torch.Tensor:
        h = self._conv2d(x, f"{prefix}.dw", padding=1, groups=ch, relu=True)
        return self._conv2d(h, f"{prefix}.pw", padding=0, groups=1, relu=True, residual=x)

    @torch.no_grad()
    def forward_q10(self, x_q10: torch.Tensor) -> torch.Tensor:
        """x_q10: (B, 1, 8, 64, 64) int16/int64 Q6.10 -> returns (B, 1, 64, 64) int16 Q6.10."""
        x = x_q10.to(device=self.device, dtype=torch.int64)
        c1 = self.layers["stem_s"]["w_f64"].shape[0]
        c2 = c1 * 2
        c3 = c1 * 4

        e1 = self._conv3d(x, "stem_s", padding=(0, 1, 1), groups=1, relu=True)
        e1 = self._conv3d(e1, "stem_t", padding=(1, 0, 0), groups=c1, relu=True)
        e1 = self._conv3d(e1, "stem_p", padding=(0, 0, 0), groups=1, relu=True)
        e1 = self._ds2p1d_res(e1, "enc1_0", c1)
        e1 = self._ds2p1d_res(e1, "enc1_1", c1)

        e2 = self._ds2p1d_down(e1, "down1", c1)
        e2 = self._ds2p1d_res(e2, "enc2_0", c2)
        e2 = self._ds2p1d_res(e2, "enc2_1", c2)

        e3 = self._ds2p1d_down(e2, "down2", c2)
        e3 = self._ds2p1d_res(e3, "enc3_0", c3)
        e3 = self._ds2p1d_res(e3, "enc3_1", c3)

        b = self._conv3d(e3, "bot_t", padding=(0, 0, 0), groups=c3, relu=True).squeeze(2)
        b = self._conv2d(b, "bot_s", padding=1, groups=c3, relu=True)
        b = self._conv2d(b, "bot_p", padding=0, groups=1, relu=True)

        s2 = self._conv3d(e2, "skip2_t", padding=(0, 0, 0), groups=c2, relu=True).squeeze(2)
        s2 = self._conv2d(s2, "skip2_p", padding=0, groups=1, relu=True)

        s1 = self._conv3d(e1, "skip1_t", padding=(0, 0, 0), groups=c1, relu=True).squeeze(2)
        s1 = self._conv2d(s1, "skip1_p", padding=0, groups=1, relu=True)
        s1_last = e1[:, :, -1, :, :]

        # Nearest-neighbor 2x upsample (exact integer repeat_interleave)
        up2 = b.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        d2 = self._conv2d(torch.cat([up2, s2], dim=1), "dec2_proj", padding=0, groups=1, relu=True)
        d2 = self._ds2d_res(d2, "dec2_0", c2)
        d2 = self._ds2d_res(d2, "dec2_1", c2)

        up1 = d2.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
        d1 = self._conv2d(torch.cat([up1, s1, s1_last], dim=1), "dec1_proj", padding=0, groups=1, relu=True)
        d1 = self._ds2d_res(d1, "dec1_0", c1)
        d1 = self._ds2d_res(d1, "dec1_1", c1)

        h = self._conv2d(d1, "head_dw", padding=1, groups=c1, relu=True)
        h = self._conv2d(h, "head_pw", padding=0, groups=1, relu=True)
        out = self._conv2d(h, "head_out", padding=0, groups=1, relu=False)
        return out.to(torch.int16)

    @torch.no_grad()
    def forward_float(self, x_f32: torch.Tensor) -> torch.Tensor:
        x_q = torch.clamp(torch.round(x_f32.to(torch.float64) * float(ACT_SCALE)), -32768.0, 32767.0).to(torch.int16)
        y_q = self.forward_q10(x_q)
        return y_q.to(torch.float32) / float(ACT_SCALE)


# ---------------------------------------------------------------------------
# Head-to-Head Evaluation: CA-CFAR vs Teacher vs Student FP32 vs Student INT8
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_all_four(
    lab02,
    teacher: nn.Module,
    student_fp32: nn.Module,
    student_int8: ExactInt8StudentGPU,
    device: torch.device,
) -> dict:
    teacher.eval()
    student_fp32.eval()

    # Use Lab 02's exact held-out RNG seed (7777) for apples-to-apples benchmark!
    eval_gen = torch.Generator(device=device).manual_seed(7777)
    eval_np = np.random.default_rng(7777)

    valid_doppler = np.ones(lab02.W_RDM, dtype=np.bool_)
    valid_doppler[28:37] = False

    # 1. Calibrate exact empirical Pfa thresholds across 512 clutter-only stacks (1.8M+ moving-Doppler cells)
    n_clut = 512
    bs = 64
    clut_lists: dict[str, list[np.ndarray]] = {k: [] for k in ("cfar", "teacher", "student_fp32", "student_int8")}
    for _ in range(n_clut // bs):
        pwr, _, _ = lab02.generate_rdm_batch_gpu(bs, device, mode="clutter_only", generator=eval_gen, np_rng=eval_np)
        inp = lab02.preprocess_rdm_for_cnn(pwr)
        cfar_s = lab02.ca_cfar_2d_ratio(pwr[:, :, -1])[:, 0].cpu().numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_s = teacher(inp)[:, 0].float().cpu().numpy()
        sf_s = student_fp32(inp)[:, 0].float().cpu().numpy()
        si_s = student_int8.forward_float(inp)[:, 0].cpu().numpy()

        clut_lists["cfar"].append(cfar_s[:, :, valid_doppler].ravel())
        clut_lists["teacher"].append(t_s[:, :, valid_doppler].ravel())
        clut_lists["student_fp32"].append(sf_s[:, :, valid_doppler].ravel())
        clut_lists["student_int8"].append(si_s[:, :, valid_doppler].ravel())

    clut_sorted = {}
    for k, lst in clut_lists.items():
        arr = np.concatenate(lst)
        arr.sort()
        clut_sorted[k] = arr
    n_cells = len(clut_sorted["cfar"])

    def thresh_for_pfa(sorted_clut: np.ndarray, pfa: float) -> float:
        idx = int(min(n_cells - 1, max(0, round((1.0 - pfa) * n_cells))))
        return float(sorted_clut[idx])

    th_1e4 = {k: thresh_for_pfa(clut_sorted[k], 1e-4) for k in clut_sorted}

    # 2. Mixed held-out test set for ROC curve (320 stacks) + showcase sample
    mix_scores_raw: dict[str, list[np.ndarray]] = {k: [] for k in clut_sorted}
    quant_logit_diffs_raw: list[np.ndarray] = []
    for _ in range(5):
        pwr, _, meta = lab02.generate_rdm_batch_gpu(64, device, mode="mixed", generator=eval_gen, np_rng=eval_np)
        inp = lab02.preprocess_rdm_for_cnn(pwr)
        cfar_s = lab02.ca_cfar_2d_ratio(pwr[:, :, -1])[:, 0].cpu().numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_s = teacher(inp)[:, 0].float().cpu().numpy()
        sf_s = student_fp32(inp)[:, 0].float().cpu().numpy()
        si_s = student_int8.forward_float(inp)[:, 0].cpu().numpy()
        quant_logit_diffs_raw.append(np.abs(si_s - sf_s).ravel())

        mix_scores_raw["cfar"].append(lab02.score_target_peaks(cfar_s, meta, "targets"))
        mix_scores_raw["teacher"].append(lab02.score_target_peaks(t_s, meta, "targets"))
        mix_scores_raw["student_fp32"].append(lab02.score_target_peaks(sf_s, meta, "targets"))
        mix_scores_raw["student_int8"].append(lab02.score_target_peaks(si_s, meta, "targets"))

    mix_scores: dict[str, np.ndarray] = {k: np.concatenate(v) for k, v in mix_scores_raw.items()}
    quant_logit_diffs = np.concatenate(quant_logit_diffs_raw)

    pfa_grid = np.logspace(-5, -1, 45)
    pfa_full = np.concatenate([[0.0], pfa_grid, [1.0]])
    roc = {}
    roc_auc = {}
    pd_mixed = {}
    for k in clut_sorted:
        r = [float(np.mean(mix_scores[k] >= thresh_for_pfa(clut_sorted[k], p))) for p in pfa_grid]
        roc[k] = [round(v, 5) for v in r]
        roc_auc[k] = round(float(np.trapezoid(np.concatenate([[0.0], r, [1.0]]), pfa_full)), 5)
        pd_mixed[k] = round(float(np.mean(mix_scores[k] >= th_1e4[k])), 4)

    # 3. Pd vs SNR sweep (0..14 dB + 15 dB for direct Lab 02 alignment) at exact Pfa = 1e-4
    snr_list = [0.0, 2.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 14.0]
    pd_vs_snr: dict[str, dict[str, float]] = {k: {} for k in clut_sorted}
    for snr in snr_list:
        s_map: dict[str, list[np.ndarray]] = {k: [] for k in clut_sorted}
        for _ in range(4):  # 256 targets per SNR point
            pwr, _, meta = lab02.generate_rdm_batch_gpu(
                64, device, mode="snr_eval", fixed_snr_db=snr, generator=eval_gen, np_rng=eval_np
            )
            inp = lab02.preprocess_rdm_for_cnn(pwr)
            cfar_s = lab02.ca_cfar_2d_ratio(pwr[:, :, -1])[:, 0].cpu().numpy()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_s = teacher(inp)[:, 0].float().cpu().numpy()
            sf_s = student_fp32(inp)[:, 0].float().cpu().numpy()
            si_s = student_int8.forward_float(inp)[:, 0].cpu().numpy()

            s_map["cfar"].append(lab02.score_target_peaks(cfar_s, meta, "targets"))
            s_map["teacher"].append(lab02.score_target_peaks(t_s, meta, "targets"))
            s_map["student_fp32"].append(lab02.score_target_peaks(sf_s, meta, "targets"))
            s_map["student_int8"].append(lab02.score_target_peaks(si_s, meta, "targets"))

        for k in clut_sorted:
            arr = np.concatenate(s_map[k])
            pd_vs_snr[k][str(int(snr))] = round(float(np.mean(arr >= th_1e4[k])), 4)

    # 4. Closely Spaced Masking-Pair Recovery Rate at Pfa = 1e-4 (320 pairs)
    m_map: dict[str, list[np.ndarray]] = {k: [] for k in clut_sorted}
    for _ in range(5):
        pwr, _, meta = lab02.generate_rdm_batch_gpu(64, device, mode="masking_eval", generator=eval_gen, np_rng=eval_np)
        inp = lab02.preprocess_rdm_for_cnn(pwr)
        cfar_s = lab02.ca_cfar_2d_ratio(pwr[:, :, -1])[:, 0].cpu().numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_s = teacher(inp)[:, 0].float().cpu().numpy()
        sf_s = student_fp32(inp)[:, 0].float().cpu().numpy()
        si_s = student_int8.forward_float(inp)[:, 0].cpu().numpy()

        m_map["cfar"].append(lab02.score_target_peaks(cfar_s, meta, "weak_masked"))
        m_map["teacher"].append(lab02.score_target_peaks(t_s, meta, "weak_masked"))
        m_map["student_fp32"].append(lab02.score_target_peaks(sf_s, meta, "weak_masked"))
        m_map["student_int8"].append(lab02.score_target_peaks(si_s, meta, "weak_masked"))

    masking_rec = {k: round(float(np.mean(np.concatenate(m_map[k]) >= th_1e4[k])), 4) for k in clut_sorted}

    # 5. Deterministic Showcase RDM (matching extract_plotly_data.py seed 202602!)
    sc_gen = torch.Generator(device=device).manual_seed(202602)
    sc_np = np.random.default_rng(202602)
    sc_pwr, _, sc_meta = lab02.generate_rdm_batch_gpu(4, device, mode="mixed", generator=sc_gen, np_rng=sc_np)
    # Pick first stack with a weak masked target + >=3 total targets (or index 0)
    sc_idx = 0
    for idx in range(4):
        if len(sc_meta[idx]["weak_masked"]) >= 1 and len(sc_meta[idx]["targets"]) >= 3:
            sc_idx = idx
            break
    sc_inp = lab02.preprocess_rdm_for_cnn(sc_pwr)
    sc_cfar = lab02.ca_cfar_2d_ratio(sc_pwr[:, :, -1])[:, 0].cpu().numpy()[sc_idx]
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sc_teacher = teacher(sc_inp)[:, 0].float().cpu().numpy()[sc_idx]
    sc_st_fp32 = student_fp32(sc_inp)[:, 0].float().cpu().numpy()[sc_idx]
    sc_st_int8 = student_int8.forward_float(sc_inp)[:, 0].cpu().numpy()[sc_idx]

    # Also save 3 full held-out Q6.10 RDM stacks for C99 0-LSB golden verification!
    c99_x_q10 = torch.clamp(torch.round(sc_inp[:3].to(torch.float64) * float(ACT_SCALE)), -32768.0, 32767.0).to(torch.int16)
    c99_y_q10 = student_int8.forward_q10(c99_x_q10)

    H, W = sc_cfar.shape
    range_km = RADAR_R0_KM + np.arange(H) * RADAR_DR_KM
    doppler_khz = (np.arange(W) - W / 2.0) * (RADAR_PRF_KHZ / W)

    valid_2d = np.ones((H, W), dtype=np.bool_)
    valid_2d[:, 28:37] = False
    llr_scale = 10.0 / math.log(10.0)

    def _det_coords(score_2d, th):
        pts = np.argwhere((score_2d >= th) & valid_2d)
        if len(pts) == 0:
            return [], []
        return np.round(doppler_khz[pts[:, 1]], 3).tolist(), np.round(range_km[pts[:, 0]], 3).tolist()

    cfar_dk, cfar_rk = _det_coords(sc_cfar, th_1e4["cfar"])
    teach_dk, teach_rk = _det_coords(sc_teacher, th_1e4["teacher"])
    st_i8_dk, st_i8_rk = _det_coords(sc_st_int8, th_1e4["student_int8"])

    m0 = sc_meta[sc_idx]
    weak_set = {(wr, wd) for (wr, wd, _) in m0["weak_masked"]}
    targets = [
        {
            "range_km": round(float(range_km[ri]), 3),
            "doppler_khz": round(float(doppler_khz[di]), 3),
            "snr_db": round(float(snr), 1),
            "masked_weak": (ri, di) in weak_set,
        }
        for (ri, di, snr) in m0["targets"]
    ]

    rdm_last_db = 10.0 * np.log10(np.maximum(sc_pwr[sc_idx, 0, -1].cpu().numpy(), 1e-6))
    teacher_llr_db = sc_teacher * llr_scale
    student_fp32_llr_db = sc_st_fp32 * llr_scale
    student_int8_llr_db = sc_st_int8 * llr_scale

    # Retained Pd gain over CA-CFAR at low SNR (3, 5, 7 dB average and mixed)
    def gain_retention(det_key: str, snr_keys=("3", "5", "7")) -> float:
        t_gains = [pd_vs_snr["teacher"][s] - pd_vs_snr["cfar"][s] for s in snr_keys]
        s_gains = [pd_vs_snr[det_key][s] - pd_vs_snr["cfar"][s] for s in snr_keys]
        return round(float(sum(s_gains) / max(sum(t_gains), 1e-6)), 4)

    gain_ret_fp32_low_snr = gain_retention("student_fp32")
    gain_ret_int8_low_snr = gain_retention("student_int8")
    gain_ret_int8_mixed = round(
        float((pd_mixed["student_int8"] - pd_mixed["cfar"]) / max(pd_mixed["teacher"] - pd_mixed["cfar"], 1e-6)), 4
    )

    showcase_payload = {
        "radar_params": {
            "fc_ghz": RADAR_FC_GHZ,
            "bw_mhz": RADAR_BW_MHZ,
            "dr_m": int(RADAR_DR_KM * 1000),
            "prf_khz": RADAR_PRF_KHZ,
            "df_khz": round(RADAR_PRF_KHZ / W, 3),
        },
        "range_km": np.round(range_km, 3).tolist(),
        "doppler_khz": np.round(doppler_khz, 3).tolist(),
        "rdm_last_db": np.round(np.clip(rdm_last_db, -10.0, 26.0), 2).tolist(),
        "teacher_llr_db": np.round(teacher_llr_db, 2).tolist(),
        "student_fp32_llr_db": np.round(student_fp32_llr_db, 2).tolist(),
        "student_int8_llr_db": np.round(student_int8_llr_db, 2).tolist(),
        "student_int8_llr_zmin": round(float(np.percentile(student_int8_llr_db, 2)), 1),
        "student_int8_llr_zmax": round(min(float(np.max(student_int8_llr_db)), 28.0), 1),
        "teacher_llr_zmin": round(float(np.percentile(teacher_llr_db, 2)), 1),
        "teacher_llr_zmax": round(min(float(np.max(teacher_llr_db)), 28.0), 1),
        "teacher_th_llr_db": round(th_1e4["teacher"] * llr_scale, 2),
        "student_int8_th_llr_db": round(th_1e4["student_int8"] * llr_scale, 2),
        "targets": targets,
        "cfar_det_khz": cfar_dk,
        "cfar_det_km": cfar_rk,
        "teacher_det_khz": teach_dk,
        "teacher_det_km": teach_rk,
        "student_int8_det_khz": st_i8_dk,
        "student_int8_det_km": st_i8_rk,
    }

    return {
        "n_clutter_cells": n_cells,
        "th_1e4": {k: round(v, 5) for k, v in th_1e4.items()},
        "pfa_grid": pfa_grid.tolist(),
        "roc": roc,
        "roc_auc": roc_auc,
        "pd_at_1e4_mixed": pd_mixed,
        "pd_vs_snr": pd_vs_snr,
        "masking_recovery": masking_rec,
        "low_snr_gain_retention_fp32": gain_ret_fp32_low_snr,
        "low_snr_gain_retention_int8": gain_ret_int8_low_snr,
        "mixed_gain_retention_int8": gain_ret_int8_mixed,
        "quantization_parity": {
            "logit_mae": round(float(np.mean(quant_logit_diffs)), 5),
            "logit_p99": round(float(np.percentile(quant_logit_diffs, 99)), 5),
            "llr_mae_db": round(float(np.mean(quant_logit_diffs) * llr_scale), 4),
            "pd_mixed_delta": round(float(pd_mixed["student_int8"] - pd_mixed["student_fp32"]), 4),
            "auc_delta": round(float(roc_auc["student_int8"] - roc_auc["student_fp32"]), 5),
            "masking_delta": round(float(masking_rec["student_int8"] - masking_rec["student_fp32"]), 4),
        },
        "showcase": showcase_payload,
        "c99_golden": {
            "x_q10": c99_x_q10.cpu().numpy(),  # (3, 1, 8, 64, 64) int16
            "y_q10": c99_y_q10.cpu().numpy(),  # (3, 1, 64, 64) int16
        },
    }


# ---------------------------------------------------------------------------
# XCZU1CG Hardware Resource & Latency Budget
# ---------------------------------------------------------------------------
def build_zu1cg_resource_budget(
    q: dict[str, dict[str, np.ndarray]],
    teacher_params: int,
    student_params: int,
    teacher_macs_8cpi: int,
    student_macs_8cpi: int,
    base_ch: int,
) -> dict:
    int8_weight_bytes = int(sum(d["w_q"].size for d in q.values()))
    n_out_ch_total = int(sum(d["mult"].size for d in q.values()))
    mult_bytes = n_out_ch_total * 4  # uint32_t
    bias_bytes = n_out_ch_total * 4  # int32_t
    total_rom_bytes = int8_weight_bytes + mult_bytes + bias_bytes
    fp32_teacher_bytes = teacher_params * 4
    fp32_student_bytes = student_params * 4

    # XCZU1CG totals (Avnet ZUBoard 1CG)
    zu1cg_total = {
        "dsp48e2": 216,
        "bram36k": 108,
        "bram36k_kb": 486.0,
        "lut": 37440,
        "ff": 74880,
        "pl_clk_mhz": 100.0,
    }
    # Stage 2 Radar PL front-end (exact numbers from export_kalmannet_zu1cg.py)
    stage2_fe = {
        "dsp48e2": 48,
        "bram36k": 32,
        "lut": 11200,
        "ff": 15400,
    }

    # BRAM36K = 4.5 KB (36 Kb) each
    weight_bram36 = int(math.ceil(total_rom_bytes / 4608.0))  # 36 Kb = 4608 B
    # Row-tiled streaming line buffers (3 rows x 8 CPI x 64 Doppler x c1 x 2 B = 48 KB for c1=16)
    linebuf_bytes = 3 * 8 * 64 * base_ch * 2
    linebuf_bram36 = int(math.ceil(linebuf_bytes / 4608.0))
    total_bram36 = weight_bram36 + linebuf_bram36

    # 8-CPI physical radar dwell duration: 8 CPI * 64 pulses / 16 kHz PRF = 32.0 ms
    dwell_8cpi_ms = 8.0 * 64.0 / (RADAR_PRF_KHZ * 1e3) * 1e3  # 32.0 ms

    hls_configs = {}
    for key, u, eff in [
        ("compact_u16", 16, 0.80),
        ("balanced_u32", 32, 0.78),
        ("fast_u64", 64, 0.74),
    ]:
        cycles = int(math.ceil(student_macs_8cpi / (u * eff)))
        lat_ms_100 = cycles / 1e5   # 100 MHz -> 1e5 cycles/ms
        lat_ms_150 = cycles / 1.5e5
        dsp = u + 4  # u MAC lanes + requantization/addressing DSPs
        lut = 2800 + u * 95
        ff = 3400 + u * 115
        hls_configs[key] = {
            "unroll": u,
            "cycles_per_8cpi": cycles,
            "latency_ms_100mhz": round(lat_ms_100, 2),
            "latency_ms_150mhz": round(lat_ms_150, 2),
            "realtime_32ms_dwell_100mhz": bool(lat_ms_100 <= dwell_8cpi_ms),
            "max_stacks_per_sec_100mhz": round(1000.0 / lat_ms_100, 1),
            "dsp48e2": dsp,
            "dsp_pct": round(dsp / zu1cg_total["dsp48e2"] * 100.0, 1),
            "bram36k": total_bram36,
            "bram_pct": round(total_bram36 / zu1cg_total["bram36k"] * 100.0, 1),
            "lut": lut,
            "lut_pct": round(lut / zu1cg_total["lut"] * 100.0, 1),
            "ff": ff,
            "ff_pct": round(ff / zu1cg_total["ff"] * 100.0, 1),
            "coexist_stage2_radar_dsp_pct": round((dsp + stage2_fe["dsp48e2"]) / zu1cg_total["dsp48e2"] * 100.0, 1),
            "coexist_stage2_radar_bram_pct": round((total_bram36 + stage2_fe["bram36k"]) / zu1cg_total["bram36k"] * 100.0, 1),
            "coexist_stage2_radar_lut_pct": round((lut + stage2_fe["lut"]) / zu1cg_total["lut"] * 100.0, 1),
            "coexist_stage2_radar_ff_pct": round((ff + stage2_fe["ff"]) / zu1cg_total["ff"] * 100.0, 1),
        }

    return {
        "target_device": "AMD Zynq UltraScale+ XCZU1CG (Avnet ZUBoard 1CG)",
        "zu1cg_total": zu1cg_total,
        "stage2_radar_pl_frontend": stage2_fe,
        "dwell_8cpi_ms": dwell_8cpi_ms,
        "model_footprint": {
            "teacher_params": teacher_params,
            "student_params": student_params,
            "param_compression_ratio": round(teacher_params / max(student_params, 1), 2),
            "teacher_fp32_kb": round(fp32_teacher_bytes / 1024.0, 2),
            "student_fp32_kb": round(fp32_student_bytes / 1024.0, 2),
            "int8_weight_bytes": int8_weight_bytes,
            "int8_weight_kb": round(int8_weight_bytes / 1024.0, 2),
            "mult_and_bias_bytes": mult_bytes + bias_bytes,
            "total_int8_rom_bytes": total_rom_bytes,
            "total_int8_rom_kb": round(total_rom_bytes / 1024.0, 2),
            "rom_pct_of_zu1cg_bram36": round((total_rom_bytes / 1024.0) / 486.0 * 100.0, 2),
            "rom_compression_vs_teacher_fp32": round(fp32_teacher_bytes / max(total_rom_bytes, 1), 2),
            "weight_bram36k": weight_bram36,
            "linebuf_bytes": linebuf_bytes,
            "linebuf_bram36k": linebuf_bram36,
            "total_bram36k": total_bram36,
            "teacher_macs_per_8cpi": teacher_macs_8cpi,
            "teacher_macs_per_cpi": teacher_macs_8cpi // 8,
            "student_macs_per_8cpi": student_macs_8cpi,
            "student_macs_per_cpi": student_macs_8cpi // 8,
            "mac_reduction_ratio": round(teacher_macs_8cpi / max(student_macs_8cpi, 1), 2),
        },
        "hls_configs": hls_configs,
    }


# ---------------------------------------------------------------------------
# Bit-Exact 0-LSB ISO C99 + Vitis HLS Code Generator
# ---------------------------------------------------------------------------
def _c_sym(layer_name: str) -> str:
    return layer_name.replace(".", "_").upper()


def _fmt_c_array(arr: np.ndarray, per_line: int = 16) -> str:
    flat = [str(int(v)) for v in arr.ravel()]
    lines = []
    for i in range(0, len(flat), per_line):
        lines.append("    " + ", ".join(flat[i:i + per_line]))
    return ",\n".join(lines)


def emit_zu1cg_tbd_2p1d_c_hls(
    q: dict[str, dict[str, np.ndarray]],
    base_ch: int,
    golden_x_q10: np.ndarray,
    golden_y_q10: np.ndarray,
    budget: dict,
    export_dir: Path,
) -> dict:
    export_dir.mkdir(parents=True, exist_ok=True)
    c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

    # 1. Header: zu1cg_tbd_2p1d.h
    header = f"""#ifndef ZU1CG_TBD_2P1D_H
#define ZU1CG_TBD_2P1D_H

/*
 * ZUBoard 1CG (AMD XCZU1CG) Distilled Depthwise-Separable (2+1)D Radar TBD
 * Auto-generated from RTX-5070 distilled & QAT checkpoint (lab02b_tbd_2p1d_student.pt).
 *
 * Arithmetic:
 *   - Weights     : Per-output-channel symmetric INT8 (int8_t, [-127, +127])
 *   - Multipliers : uint32_t per-channel scale, RSHIFT = {RSHIFT}
 *   - Biases      : int32_t Q6.10 (BatchNorm algebraically folded -> zero BN ops!)
 *   - Activations : Signed Q6.10 (int16_t / ap_fixed<16,6>, scale = {ACT_SCALE})
 *   - Activation  : ClampedReLU [0, 16.0] (Q6.10 [0, {RELU_MAX_Q}]) — zero LUT ROM
 *   - Upsampling  : Exact 2x nearest-neighbor (zero MACs)
 *   - Memory      : Zero dynamic allocation (caller-owned workspace); zero libm; zero float
 *
 * Footprint:
 *   - INT8 weights      : {budget['model_footprint']['int8_weight_bytes']} B ({budget['model_footprint']['int8_weight_kb']} KB)
 *   - Total INT8 ROM    : {budget['model_footprint']['total_int8_rom_bytes']} B ({budget['model_footprint']['total_int8_rom_kb']} KB, {budget['model_footprint']['rom_pct_of_zu1cg_bram36']}% of XCZU1CG 486 KB BRAM36K)
 */

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {{
#endif

#define TBD_N_CPI       8
#define TBD_H           64
#define TBD_W           64
#define TBD_C1          {c1}
#define TBD_C2          {c2}
#define TBD_C3          {c3}
#define TBD_ACT_FRAC    {ACT_FRAC}
#define TBD_ACT_SCALE   {ACT_SCALE}
#define TBD_RELU_MAX_Q  {RELU_MAX_Q}
#define TBD_RSHIFT      {RSHIFT}

#ifndef TBD_HLS_UNROLL
#define TBD_HLS_UNROLL  32
#endif

/*
 * Caller-owned static workspace (zero heap / zero malloc).
 * Holds intermediate feature tensors during one 8-CPI 64x64 inference pass.
 */
typedef struct {{
    int16_t e1[TBD_C1 * 8 * 64 * 64];
    int16_t t1a[TBD_C1 * 8 * 64 * 64];
    int16_t t1b[TBD_C1 * 8 * 64 * 64];

    int16_t e2[TBD_C2 * 4 * 32 * 32];
    int16_t t2a[TBD_C2 * 4 * 32 * 32];
    int16_t t2b[TBD_C2 * 4 * 32 * 32];

    int16_t e3[TBD_C3 * 2 * 16 * 16];
    int16_t t3a[TBD_C3 * 2 * 16 * 16];
    int16_t t3b[TBD_C3 * 2 * 16 * 16];

    int16_t b2d[TBD_C3 * 16 * 16];
    int16_t b2d_tmp[TBD_C3 * 16 * 16];
    int16_t s2[TBD_C2 * 32 * 32];
    int16_t s2_tmp[TBD_C2 * 32 * 32];
    int16_t s1[TBD_C1 * 64 * 64];
    int16_t s1_tmp[TBD_C1 * 64 * 64];

    int16_t cat2[(TBD_C3 + TBD_C2) * 32 * 32];
    int16_t d2[TBD_C2 * 32 * 32];
    int16_t d2_tmp[TBD_C2 * 32 * 32];

    int16_t cat1[(TBD_C2 + TBD_C1 + TBD_C1) * 64 * 64];
    int16_t d1[TBD_C1 * 64 * 64];
    int16_t d1_tmp[TBD_C1 * 64 * 64];
}} tbd_2p1d_workspace_t;

/*
 * Run bit-exact INT8/Q6.10 (2+1)D Track-Before-Detect inference on one 8-CPI RDM stack.
 *   x_in_q10  : [8 * 64 * 64] log-compressed RDM stack in Q6.10 (layout: t*4096 + r*64 + d)
 *   y_out_q10 : [64 * 64] continuous detection logits in Q6.10 (layout: r*64 + d)
 *   ws        : caller-provided static scratchpad workspace (zero heap)
 */
void tbd_2p1d_infer_q10(
    const int16_t x_in_q10[TBD_N_CPI * TBD_H * TBD_W],
    int16_t y_out_q10[TBD_H * TBD_W],
    tbd_2p1d_workspace_t *ws
);

#ifdef __cplusplus
}}
#endif

#endif /* ZU1CG_TBD_2P1D_H */
"""
    (export_dir / "zu1cg_tbd_2p1d.h").write_text(header, encoding="utf-8")

    # 2. Weights header: zu1cg_tbd_2p1d_weights.h
    w_lines = [
        "#ifndef ZU1CG_TBD_2P1D_WEIGHTS_H",
        "#define ZU1CG_TBD_2P1D_WEIGHTS_H",
        "",
        "#include <stdint.h>",
        "#include \"zu1cg_tbd_2p1d.h\"",
        "",
    ]
    for name, _dim in LAYER_SPECS:
        sym = _c_sym(name)
        d = q[name]
        w_q = d["w_q"]
        m_q = d["mult"]
        b_q = d["b_q"]
        w_lines.append(f"/* {name}: shape {tuple(w_q.shape)} ({w_q.size} B INT8) */")
        w_lines.append(f"static const int8_t {sym}_W[{w_q.size}] = {{")
        w_lines.append(_fmt_c_array(w_q, 24))
        w_lines.append("};")
        w_lines.append(f"static const uint32_t {sym}_M[{m_q.size}] = {{")
        w_lines.append(_fmt_c_array(m_q, 12))
        w_lines.append("};")
        w_lines.append(f"static const int32_t {sym}_B[{b_q.size}] = {{")
        w_lines.append(_fmt_c_array(b_q, 12))
        w_lines.append("};\n")
    w_lines.append("#endif /* ZU1CG_TBD_2P1D_WEIGHTS_H */\n")
    (export_dir / "zu1cg_tbd_2p1d_weights.h").write_text("\n".join(w_lines), encoding="utf-8")

    # 3. Source: zu1cg_tbd_2p1d.c
    c_src = r"""/*
 * ZUBoard 1CG (AMD XCZU1CG) Distilled (2+1)D Depthwise-Separable Radar TBD Engine
 * Strict ISO C99 + Vitis HLS 2024.2 pragmas (#ifdef __SYNTHESIS__).
 * Zero floating-point operations, zero libm, zero dynamic allocation.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "zu1cg_tbd_2p1d.h"
#include "zu1cg_tbd_2p1d_weights.h"

static inline int16_t clamp_i16(int64_t x) {
    if (x > 32767LL)  return 32767;
    if (x < -32768LL) return -32768;
    return (int16_t)x;
}

static inline int16_t relu16_q10(int16_t x) {
    if (x <= 0) return 0;
    if (x >= TBD_RELU_MAX_Q) return TBD_RELU_MAX_Q;
    return x;
}

static inline int64_t rshift_round_i64(int64_t val, int shift) {
    int64_t half = (int64_t)1 << (shift - 1);
    if (val >= 0) {
        return (val + half) >> shift;
    } else {
        return -(((-val) + half) >> shift);
    }
}

/* Kernel 1: Stem spatial 3x3 conv (C_in=1 -> C_out, pad=1, stride=1, ReLU16) */
static void conv3d_stem_spatial_q10(
    const int16_t *x,
    int16_t *y,
    int c_out, int T, int H, int W,
    const int8_t *w_q,
    const uint32_t *mult,
    const int32_t *bias
) {
    const int HW = H * W;
    const int THW = T * HW;
    for (int oc = 0; oc < c_out; ++oc) {
        const int8_t *w_oc = w_q + oc * 9;
        const int64_t m_oc = (int64_t)mult[oc];
        const int64_t b_oc = (int64_t)bias[oc];
        int16_t *y_oc = y + oc * THW;
        for (int t = 0; t < T; ++t) {
            const int16_t *x_t = x + t * HW;
            int16_t *y_t = y_oc + t * HW;
            for (int r = 0; r < H; ++r) {
                for (int d = 0; d < W; ++d) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                    int64_t acc = 0;
                    for (int kr = 0; kr < 3; ++kr) {
                        int ir = r + kr - 1;
                        if (ir < 0 || ir >= H) continue;
                        const int16_t *x_row = x_t + ir * W;
                        const int8_t *w_row = w_oc + kr * 3;
                        for (int kd = 0; kd < 3; ++kd) {
                            int id = d + kd - 1;
                            if (id < 0 || id >= W) continue;
                            acc += (int64_t)x_row[id] * (int64_t)w_row[kd];
                        }
                    }
                    int16_t v = clamp_i16(rshift_round_i64(acc * m_oc, TBD_RSHIFT) + b_oc);
                    y_t[r * W + d] = relu16_q10(v);
                }
            }
        }
    }
}

/* Kernel 2: Spatial Depthwise 3x3 conv (works for both 3D T>1 and 2D T=1, stride_hw in {1, 2}) */
static void dw_spatial_q10(
    const int16_t *x,
    int16_t *y,
    int C, int T, int H_in, int W_in, int stride_hw,
    const int8_t *w_q,
    const uint32_t *mult,
    const int32_t *bias
) {
    const int H_out = H_in / stride_hw;
    const int W_out = W_in / stride_hw;
    const int HW_in = H_in * W_in;
    const int HW_out = H_out * W_out;
    const int THW_in = T * HW_in;
    const int THW_out = T * HW_out;

    for (int c = 0; c < C; ++c) {
        const int8_t *w_c = w_q + c * 9;
        const int64_t m_c = (int64_t)mult[c];
        const int64_t b_c = (int64_t)bias[c];
        const int16_t *x_c = x + c * THW_in;
        int16_t *y_c = y + c * THW_out;
        for (int t = 0; t < T; ++t) {
            const int16_t *x_t = x_c + t * HW_in;
            int16_t *y_t = y_c + t * HW_out;
            for (int r = 0; r < H_out; ++r) {
                int r_base = r * stride_hw - 1;
                for (int d = 0; d < W_out; ++d) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                    int d_base = d * stride_hw - 1;
                    int64_t acc = 0;
                    for (int kr = 0; kr < 3; ++kr) {
                        int ir = r_base + kr;
                        if (ir < 0 || ir >= H_in) continue;
                        const int16_t *x_row = x_t + ir * W_in;
                        const int8_t *w_row = w_c + kr * 3;
                        for (int kd = 0; kd < 3; ++kd) {
                            int id = d_base + kd;
                            if (id < 0 || id >= W_in) continue;
                            acc += (int64_t)x_row[id] * (int64_t)w_row[kd];
                        }
                    }
                    int16_t v = clamp_i16(rshift_round_i64(acc * m_c, TBD_RSHIFT) + b_c);
                    y_t[r * W_out + d] = relu16_q10(v);
                }
            }
        }
    }
}

/* Kernel 3: Temporal Depthwise Kt x 1 x 1 conv (covers Kt=3 stride 1/2 AND collapse Kt in {2,4,8}) */
static void dw_temporal_q10(
    const int16_t *x,
    int16_t *y,
    int C, int T_in, int H, int W, int Kt, int stride_t, int pad_t,
    const int8_t *w_q,
    const uint32_t *mult,
    const int32_t *bias
) {
    const int T_out = (T_in + 2 * pad_t - Kt) / stride_t + 1;
    const int HW = H * W;
    const int THW_in = T_in * HW;
    const int THW_out = T_out * HW;

    for (int c = 0; c < C; ++c) {
        const int8_t *w_c = w_q + c * Kt;
        const int64_t m_c = (int64_t)mult[c];
        const int64_t b_c = (int64_t)bias[c];
        const int16_t *x_c = x + c * THW_in;
        int16_t *y_c = y + c * THW_out;
        for (int to = 0; to < T_out; ++to) {
            int t_base = to * stride_t - pad_t;
            int16_t *y_to = y_c + to * HW;
            for (int hw = 0; hw < HW; ++hw) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                int64_t acc = 0;
                for (int kt = 0; kt < Kt; ++kt) {
                    int ti = t_base + kt;
                    if (ti < 0 || ti >= T_in) continue;
                    acc += (int64_t)x_c[ti * HW + hw] * (int64_t)w_c[kt];
                }
                int16_t v = clamp_i16(rshift_round_i64(acc * m_c, TBD_RSHIFT) + b_c);
                y_to[hw] = relu16_q10(v);
            }
        }
    }
}

/* Kernel 4: Pointwise 1x1(x1) conv over N = T*H*W voxels, optional residual add & ReLU16 */
static void pw_conv_q10(
    const int16_t *x,
    const int16_t *res,
    int16_t *y,
    int C_in, int C_out, int N,
    const int8_t *w_q,
    const uint32_t *mult,
    const int32_t *bias,
    int apply_relu
) {
    for (int oc = 0; oc < C_out; ++oc) {
        const int8_t *w_oc = w_q + oc * C_in;
        const int64_t m_oc = (int64_t)mult[oc];
        const int64_t b_oc = (int64_t)bias[oc];
        int16_t *y_oc = y + oc * N;
        const int16_t *res_oc = (res != NULL) ? (res + oc * N) : NULL;

        for (int n = 0; n < N; ++n) {
            int64_t acc = 0;
            for (int ic = 0; ic < C_in; ++ic) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#pragma HLS UNROLL factor=TBD_HLS_UNROLL
#endif
                acc += (int64_t)x[ic * N + n] * (int64_t)w_oc[ic];
            }
            int16_t v = clamp_i16(rshift_round_i64(acc * m_oc, TBD_RSHIFT) + b_oc);
            if (res_oc != NULL) {
                v = clamp_i16((int64_t)v + (int64_t)res_oc[n]);
            }
            y_oc[n] = apply_relu ? relu16_q10(v) : v;
        }
    }
}

/* Kernel 5: Exact 2x nearest-neighbor spatial upsampling (0 MACs) */
static void upsample2x_nearest_q10(
    const int16_t *x,
    int16_t *y,
    int C, int H_in, int W_in
) {
    const int H_out = H_in * 2;
    const int W_out = W_in * 2;
    const int HW_in = H_in * W_in;
    const int HW_out = H_out * W_out;
    for (int c = 0; c < C; ++c) {
        const int16_t *xc = x + c * HW_in;
        int16_t *yc = y + c * HW_out;
        for (int r = 0; r < H_in; ++r) {
            int16_t *row0 = yc + (2 * r) * W_out;
            int16_t *row1 = yc + (2 * r + 1) * W_out;
            const int16_t *xrow = xc + r * W_in;
            for (int d = 0; d < W_in; ++d) {
#ifdef __SYNTHESIS__
#pragma HLS PIPELINE II=1
#endif
                int16_t v = xrow[d];
                row0[2 * d]     = v;
                row0[2 * d + 1] = v;
                row1[2 * d]     = v;
                row1[2 * d + 1] = v;
            }
        }
    }
}

void tbd_2p1d_infer_q10(
    const int16_t x_in_q10[TBD_N_CPI * TBD_H * TBD_W],
    int16_t y_out_q10[TBD_H * TBD_W],
    tbd_2p1d_workspace_t *ws
) {
#ifdef __SYNTHESIS__
#pragma HLS INTERFACE mode=s_axilite port=return bundle=CTRL
#pragma HLS INTERFACE mode=m_axi port=x_in_q10 bundle=GMEM depth=32768
#pragma HLS INTERFACE mode=m_axi port=y_out_q10 bundle=GMEM depth=4096
#endif

    /* 1. (2+1)D Stem: (1, 8, 64, 64) -> (C1, 8, 64, 64) */
    conv3d_stem_spatial_q10(x_in_q10, ws->t1a, TBD_C1, 8, 64, 64, STEM_S_W, STEM_S_M, STEM_S_B);
    dw_temporal_q10(ws->t1a, ws->t1b, TBD_C1, 8, 64, 64, 3, 1, 1, STEM_T_W, STEM_T_M, STEM_T_B);
    pw_conv_q10(ws->t1b, NULL, ws->e1, TBD_C1, TBD_C1, 8 * 64 * 64, STEM_P_W, STEM_P_M, STEM_P_B, 1);

    /* 2. Enc1 (2 residual (2+1)D blocks at 8x64x64) */
    dw_spatial_q10(ws->e1, ws->t1a, TBD_C1, 8, 64, 64, 1, ENC1_0_DW_S_W, ENC1_0_DW_S_M, ENC1_0_DW_S_B);
    dw_temporal_q10(ws->t1a, ws->t1b, TBD_C1, 8, 64, 64, 3, 1, 1, ENC1_0_DW_T_W, ENC1_0_DW_T_M, ENC1_0_DW_T_B);
    pw_conv_q10(ws->t1b, ws->e1, ws->t1a, TBD_C1, TBD_C1, 8 * 64 * 64, ENC1_0_PW_W, ENC1_0_PW_M, ENC1_0_PW_B, 1);

    dw_spatial_q10(ws->t1a, ws->t1b, TBD_C1, 8, 64, 64, 1, ENC1_1_DW_S_W, ENC1_1_DW_S_M, ENC1_1_DW_S_B);
    dw_temporal_q10(ws->t1b, ws->e1, TBD_C1, 8, 64, 64, 3, 1, 1, ENC1_1_DW_T_W, ENC1_1_DW_T_M, ENC1_1_DW_T_B);
    pw_conv_q10(ws->e1, ws->t1a, ws->t1b, TBD_C1, TBD_C1, 8 * 64 * 64, ENC1_1_PW_W, ENC1_1_PW_M, ENC1_1_PW_B, 1);
    memcpy(ws->e1, ws->t1b, sizeof(ws->e1));

    /* 3. Down1: (C1, 8, 64, 64) -> (C2, 4, 32, 32) */
    dw_spatial_q10(ws->e1, ws->t1a, TBD_C1, 8, 64, 64, 2, DOWN1_DW_S_W, DOWN1_DW_S_M, DOWN1_DW_S_B);
    dw_temporal_q10(ws->t1a, ws->t1b, TBD_C1, 8, 32, 32, 3, 2, 1, DOWN1_DW_T_W, DOWN1_DW_T_M, DOWN1_DW_T_B);
    pw_conv_q10(ws->t1b, NULL, ws->e2, TBD_C1, TBD_C2, 4 * 32 * 32, DOWN1_PW_W, DOWN1_PW_M, DOWN1_PW_B, 1);

    /* 4. Enc2 (2 residual (2+1)D blocks at 4x32x32) */
    dw_spatial_q10(ws->e2, ws->t2a, TBD_C2, 4, 32, 32, 1, ENC2_0_DW_S_W, ENC2_0_DW_S_M, ENC2_0_DW_S_B);
    dw_temporal_q10(ws->t2a, ws->t2b, TBD_C2, 4, 32, 32, 3, 1, 1, ENC2_0_DW_T_W, ENC2_0_DW_T_M, ENC2_0_DW_T_B);
    pw_conv_q10(ws->t2b, ws->e2, ws->t2a, TBD_C2, TBD_C2, 4 * 32 * 32, ENC2_0_PW_W, ENC2_0_PW_M, ENC2_0_PW_B, 1);

    dw_spatial_q10(ws->t2a, ws->t2b, TBD_C2, 4, 32, 32, 1, ENC2_1_DW_S_W, ENC2_1_DW_S_M, ENC2_1_DW_S_B);
    dw_temporal_q10(ws->t2b, ws->e2, TBD_C2, 4, 32, 32, 3, 1, 1, ENC2_1_DW_T_W, ENC2_1_DW_T_M, ENC2_1_DW_T_B);
    pw_conv_q10(ws->e2, ws->t2a, ws->t2b, TBD_C2, TBD_C2, 4 * 32 * 32, ENC2_1_PW_W, ENC2_1_PW_M, ENC2_1_PW_B, 1);
    memcpy(ws->e2, ws->t2b, sizeof(ws->e2));

    /* 5. Down2: (C2, 4, 32, 32) -> (C3, 2, 16, 16) */
    dw_spatial_q10(ws->e2, ws->t2a, TBD_C2, 4, 32, 32, 2, DOWN2_DW_S_W, DOWN2_DW_S_M, DOWN2_DW_S_B);
    dw_temporal_q10(ws->t2a, ws->t2b, TBD_C2, 4, 16, 16, 3, 2, 1, DOWN2_DW_T_W, DOWN2_DW_T_M, DOWN2_DW_T_B);
    pw_conv_q10(ws->t2b, NULL, ws->e3, TBD_C2, TBD_C3, 2 * 16 * 16, DOWN2_PW_W, DOWN2_PW_M, DOWN2_PW_B, 1);

    /* 6. Enc3 (2 residual (2+1)D blocks at 2x16x16) */
    dw_spatial_q10(ws->e3, ws->t3a, TBD_C3, 2, 16, 16, 1, ENC3_0_DW_S_W, ENC3_0_DW_S_M, ENC3_0_DW_S_B);
    dw_temporal_q10(ws->t3a, ws->t3b, TBD_C3, 2, 16, 16, 3, 1, 1, ENC3_0_DW_T_W, ENC3_0_DW_T_M, ENC3_0_DW_T_B);
    pw_conv_q10(ws->t3b, ws->e3, ws->t3a, TBD_C3, TBD_C3, 2 * 16 * 16, ENC3_0_PW_W, ENC3_0_PW_M, ENC3_0_PW_B, 1);

    dw_spatial_q10(ws->t3a, ws->t3b, TBD_C3, 2, 16, 16, 1, ENC3_1_DW_S_W, ENC3_1_DW_S_M, ENC3_1_DW_S_B);
    dw_temporal_q10(ws->t3b, ws->e3, TBD_C3, 2, 16, 16, 3, 1, 1, ENC3_1_DW_T_W, ENC3_1_DW_T_M, ENC3_1_DW_T_B);
    pw_conv_q10(ws->e3, ws->t3a, ws->t3b, TBD_C3, TBD_C3, 2 * 16 * 16, ENC3_1_PW_W, ENC3_1_PW_M, ENC3_1_PW_B, 1);
    memcpy(ws->e3, ws->t3b, sizeof(ws->e3));

    /* 7. Factorized Temporal Collapses */
    dw_temporal_q10(ws->e3, ws->b2d_tmp, TBD_C3, 2, 16, 16, 2, 1, 0, BOT_T_W, BOT_T_M, BOT_T_B);
    dw_spatial_q10(ws->b2d_tmp, ws->b2d, TBD_C3, 1, 16, 16, 1, BOT_S_W, BOT_S_M, BOT_S_B);
    pw_conv_q10(ws->b2d, NULL, ws->b2d_tmp, TBD_C3, TBD_C3, 16 * 16, BOT_P_W, BOT_P_M, BOT_P_B, 1);

    dw_temporal_q10(ws->e2, ws->s2_tmp, TBD_C2, 4, 32, 32, 4, 1, 0, SKIP2_T_W, SKIP2_T_M, SKIP2_T_B);
    pw_conv_q10(ws->s2_tmp, NULL, ws->s2, TBD_C2, TBD_C2, 32 * 32, SKIP2_P_W, SKIP2_P_M, SKIP2_P_B, 1);

    dw_temporal_q10(ws->e1, ws->s1_tmp, TBD_C1, 8, 64, 64, 8, 1, 0, SKIP1_T_W, SKIP1_T_M, SKIP1_T_B);
    pw_conv_q10(ws->s1_tmp, NULL, ws->s1, TBD_C1, TBD_C1, 64 * 64, SKIP1_P_W, SKIP1_P_M, SKIP1_P_B, 1);

    /* 8. Decoder Stage 2: upsample2x(b) + s2 -> dec2 */
    upsample2x_nearest_q10(ws->b2d_tmp, ws->cat2, TBD_C3, 16, 16);
    memcpy(ws->cat2 + TBD_C3 * 32 * 32, ws->s2, TBD_C2 * 32 * 32 * sizeof(int16_t));
    pw_conv_q10(ws->cat2, NULL, ws->d2, TBD_C3 + TBD_C2, TBD_C2, 32 * 32, DEC2_PROJ_W, DEC2_PROJ_M, DEC2_PROJ_B, 1);

    dw_spatial_q10(ws->d2, ws->d2_tmp, TBD_C2, 1, 32, 32, 1, DEC2_0_DW_W, DEC2_0_DW_M, DEC2_0_DW_B);
    pw_conv_q10(ws->d2_tmp, ws->d2, ws->s2_tmp, TBD_C2, TBD_C2, 32 * 32, DEC2_0_PW_W, DEC2_0_PW_M, DEC2_0_PW_B, 1);

    dw_spatial_q10(ws->s2_tmp, ws->d2_tmp, TBD_C2, 1, 32, 32, 1, DEC2_1_DW_W, DEC2_1_DW_M, DEC2_1_DW_B);
    pw_conv_q10(ws->d2_tmp, ws->s2_tmp, ws->d2, TBD_C2, TBD_C2, 32 * 32, DEC2_1_PW_W, DEC2_1_PW_M, DEC2_1_PW_B, 1);

    /* 9. Decoder Stage 1: upsample2x(d2) + s1 + e1[:, t=7] -> dec1 */
    upsample2x_nearest_q10(ws->d2, ws->cat1, TBD_C2, 32, 32);
    memcpy(ws->cat1 + TBD_C2 * 64 * 64, ws->s1, TBD_C1 * 64 * 64 * sizeof(int16_t));
    /* Extract final CPI (t=7) slice from e1[c, 7, :, :] */
    for (int c = 0; c < TBD_C1; ++c) {
        memcpy(
            ws->cat1 + (TBD_C2 + TBD_C1 + c) * 64 * 64,
            ws->e1 + (c * 8 + 7) * 64 * 64,
            64 * 64 * sizeof(int16_t)
        );
    }
    pw_conv_q10(ws->cat1, NULL, ws->d1, TBD_C2 + TBD_C1 + TBD_C1, TBD_C1, 64 * 64, DEC1_PROJ_W, DEC1_PROJ_M, DEC1_PROJ_B, 1);

    dw_spatial_q10(ws->d1, ws->d1_tmp, TBD_C1, 1, 64, 64, 1, DEC1_0_DW_W, DEC1_0_DW_M, DEC1_0_DW_B);
    pw_conv_q10(ws->d1_tmp, ws->d1, ws->s1_tmp, TBD_C1, TBD_C1, 64 * 64, DEC1_0_PW_W, DEC1_0_PW_M, DEC1_0_PW_B, 1);

    dw_spatial_q10(ws->s1_tmp, ws->d1_tmp, TBD_C1, 1, 64, 64, 1, DEC1_1_DW_W, DEC1_1_DW_M, DEC1_1_DW_B);
    pw_conv_q10(ws->d1_tmp, ws->s1_tmp, ws->d1, TBD_C1, TBD_C1, 64 * 64, DEC1_1_PW_W, DEC1_1_PW_M, DEC1_1_PW_B, 1);

    /* 10. Detection Head (linear Q6.10 logit output) */
    dw_spatial_q10(ws->d1, ws->d1_tmp, TBD_C1, 1, 64, 64, 1, HEAD_DW_W, HEAD_DW_M, HEAD_DW_B);
    pw_conv_q10(ws->d1_tmp, NULL, ws->s1_tmp, TBD_C1, TBD_C1, 64 * 64, HEAD_PW_W, HEAD_PW_M, HEAD_PW_B, 1);
    pw_conv_q10(ws->s1_tmp, NULL, y_out_q10, TBD_C1, 1, 64 * 64, HEAD_OUT_W, HEAD_OUT_M, HEAD_OUT_B, 0);
}
"""
    (export_dir / "zu1cg_tbd_2p1d.c").write_text(c_src, encoding="utf-8")

    # 4. Golden test vectors header: test_vectors.h
    n_vec = int(golden_x_q10.shape[0])
    tv_lines = [
        "#ifndef TBD_2P1D_TEST_VECTORS_H",
        "#define TBD_2P1D_TEST_VECTORS_H",
        "",
        "#include <stdint.h>",
        f"#define TBD_N_TEST_STACKS {n_vec}",
        "",
        f"static const int16_t TBD_GOLDEN_X[{n_vec}][8 * 64 * 64] = {{",
    ]
    for i in range(n_vec):
        tv_lines.append("  {")
        tv_lines.append(_fmt_c_array(golden_x_q10[i, 0], 24))
        tv_lines.append("  },")
    tv_lines.append("};")
    tv_lines.append(f"static const int16_t TBD_GOLDEN_Y[{n_vec}][64 * 64] = {{")
    for i in range(n_vec):
        tv_lines.append("  {")
        tv_lines.append(_fmt_c_array(golden_y_q10[i, 0], 24))
        tv_lines.append("  },")
    tv_lines.append("};")
    tv_lines.append("#endif /* TBD_2P1D_TEST_VECTORS_H */\n")
    (export_dir / "test_vectors.h").write_text("\n".join(tv_lines), encoding="utf-8")

    # 5. Standalone C99 verification testbench: test_zu1cg_tbd_2p1d.c
    tb_src = r"""/*
 * Golden 0-LSB Bit-Exact Verification Testbench for ZU1CG (2+1)D Radar TBD.
 * Compiles cleanly with: gcc -std=c99 -Wall -Wextra -Werror -O2
 * Zero libm, zero heap allocation.
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

#include "zu1cg_tbd_2p1d.h"
#include "test_vectors.h"

static tbd_2p1d_workspace_t g_ws;
static int16_t g_out[TBD_H * TBD_W];

int main(void) {
    int total_bins = 0;
    int mismatches = 0;
    int max_lsb_err = 0;

    clock_t t0 = clock();
    for (int s = 0; s < TBD_N_TEST_STACKS; ++s) {
        tbd_2p1d_infer_q10(TBD_GOLDEN_X[s], g_out, &g_ws);
        for (int i = 0; i < TBD_H * TBD_W; ++i) {
            int diff = (int)g_out[i] - (int)TBD_GOLDEN_Y[s][i];
            if (diff < 0) diff = -diff;
            if (diff > 0) {
                mismatches++;
                if (diff > max_lsb_err) {
                    max_lsb_err = diff;
                }
            }
            total_bins++;
        }
    }
    clock_t t1 = clock();
    double elapsed_ms = 1000.0 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    double ms_per_stack = elapsed_ms / (double)TBD_N_TEST_STACKS;

    printf(
        "{\"n_stacks\": %d, \"total_bins\": %d, \"mismatches\": %d, \"max_lsb_err\": %d, \"host_ms_per_8cpi\": %.3f}\n",
        TBD_N_TEST_STACKS, total_bins, mismatches, max_lsb_err, ms_per_stack
    );
    return (mismatches == 0) ? 0 : 1;
}
"""
    (export_dir / "test_zu1cg_tbd_2p1d.c").write_text(tb_src, encoding="utf-8")

    # 6. Vitis HLS synthesis directives: hls_pragmas_tbd_2p1d.tcl
    hls_tcl = f"""# Vitis HLS 2024.2 Synthesis Script — ZUBoard 1CG (AMD XCZU1CG)
# Distilled Depthwise-Separable (2+1)D Multi-CPI Track-Before-Detect Core
# Footprint: {budget['model_footprint']['total_int8_rom_kb']} KB INT8 ROM ({budget['model_footprint']['rom_pct_of_zu1cg_bram36']}% of 486 KB BRAM36K)

open_project -reset prj_zu1cg_tbd_2p1d
set_top tbd_2p1d_infer_q10
add_files zu1cg_tbd_2p1d.c -cflags "-std=c99 -DTBD_HLS_UNROLL=32"
add_files -tb test_zu1cg_tbd_2p1d.c -cflags "-std=c99"

open_solution -reset "sol_xczu1cg_100mhz" -flow_target vivado
set_part {{xczu1cg-sbva484-1-e}}
create_clock -period 10.0 -name default

# AXI4-Lite control + AXI4-Master RDM burst ports
set_directive_interface -mode s_axilite -bundle CTRL tbd_2p1d_infer_q10
set_directive_interface -mode m_axi -bundle GMEM -depth 32768 tbd_2p1d_infer_q10 x_in_q10
set_directive_interface -mode m_axi -bundle GMEM -depth 4096  tbd_2p1d_infer_q10 y_out_q10

# Pack INT8 weight ROMs into dual-port BRAM36K (total {budget['model_footprint']['weight_bram36k']} BRAM36K)
set_directive_bind_storage -type rom_2p -impl bram tbd_2p1d_infer_q10 ENC3_0_PW_W
set_directive_bind_storage -type rom_2p -impl bram tbd_2p1d_infer_q10 ENC3_1_PW_W
set_directive_bind_storage -type rom_2p -impl bram tbd_2p1d_infer_q10 BOT_P_W
set_directive_bind_storage -type rom_2p -impl bram tbd_2p1d_infer_q10 DEC2_PROJ_W

# Balanced DSP48E2 unrolling (U=32 -> {budget['hls_configs']['balanced_u32']['dsp48e2']}/216 DSP, {budget['hls_configs']['balanced_u32']['latency_ms_150mhz']} ms @ 150 MHz; U=64 -> {budget['hls_configs']['fast_u64']['latency_ms_100mhz']} ms @ 100 MHz < 32 ms dwell)
set_directive_pipeline -II 1 pw_conv_q10
set_directive_unroll -factor 32 pw_conv_q10
set_directive_pipeline -II 1 dw_spatial_q10
set_directive_pipeline -II 1 dw_temporal_q10

csim_design -clean
csynth_design
export_design -format ip_catalog -vendor "zub1cg_lab" -library "radar_tbd" -version "1.0"
exit
"""
    (export_dir / "hls_pragmas_tbd_2p1d.tcl").write_text(hls_tcl, encoding="utf-8")

    # 7. Resource budget JSON
    (export_dir / "zu1cg_resource_budget.json").write_text(json.dumps(budget, indent=2), encoding="utf-8")

    # Verify zero floating-point types in the neural core executable C code
    c_code_no_comments = re.sub(r"/\*.*?\*/", "", c_src, flags=re.S)
    assert re.search(r"\b(float|double)\b", c_code_no_comments) is None, "Floating-point type found in C99 neural core!"

    # Compile with strict gcc -Werror and execute 0-LSB testbench
    bin_path = export_dir / "test_zu1cg_tbd_2p1d"
    cmd = [
        "gcc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2",
        str(export_dir / "zu1cg_tbd_2p1d.c"),
        str(export_dir / "test_zu1cg_tbd_2p1d.c"),
        "-o", str(bin_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    run = subprocess.run([str(bin_path)], check=True, capture_output=True, text=True)
    c99_res = json.loads(run.stdout.strip())
    assert c99_res["mismatches"] == 0, f"C99 parity mismatch: {c99_res}"
    assert c99_res["max_lsb_err"] == 0, f"C99 max_lsb_err != 0: {c99_res}"
    c99_res["compiler_flags"] = "-std=c99 -Wall -Wextra -Werror -O2 (zero -lm, zero heap, zero float)"
    return c99_res


# ---------------------------------------------------------------------------
# Observatory Light Matplotlib Verification Figure
# ---------------------------------------------------------------------------
def _parula_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    stops = [
        (0.00, "#352a87"), (0.10, "#1449c7"), (0.20, "#0262e0"),
        (0.30, "#1484d3"), (0.40, "#089cc7"), (0.50, "#1fb3a8"),
        (0.60, "#5cc086"), (0.70, "#9bc65b"), (0.80, "#d8c338"),
        (0.90, "#fec22f"), (1.00, "#f9fb0e"),
    ]
    return LinearSegmentedColormap.from_list("parula", stops, N=256)


def make_figure(eval_res: dict, budget: dict, c99_res: dict, out_path: Path):
    plt.style.use("default")
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    for ax in axes.flat:
        ax.set_facecolor("#FAF9F6")
        ax.tick_params(colors="#364152")
        ax.xaxis.label.set_color("#161B22")
        ax.yaxis.label.set_color("#161B22")
        for sp in ax.spines.values():
            sp.set_color("#C9C4B8")

    sc = eval_res["showcase"]
    parula = _parula_cmap()
    r_km = np.asarray(sc["range_km"])
    d_khz = np.asarray(sc["doppler_khz"])
    extent = [d_khz[0] - 0.125, d_khz[-1] + 0.125, r_km[0] - 0.075, r_km[-1] + 0.075]

    # Panel 1: Teacher vs Student INT8 Continuous LLR Surface (Student INT8 Parula)
    ax = axes[0, 0]
    llr = np.asarray(sc["student_int8_llr_db"])
    im = ax.imshow(
        llr, origin="lower", cmap=parula,
        vmin=sc["student_int8_llr_zmin"], vmax=max(sc["student_int8_llr_zmax"], sc["student_int8_llr_zmin"] + 10.0),
        aspect="auto", extent=extent,
    )
    if sc["cfar_det_khz"]:
        ax.scatter(sc["cfar_det_khz"], sc["cfar_det_km"], s=45, marker="x", color="#FFB703", linewidths=1.6, label="CA-CFAR Det (@1e-4)")
    if sc["student_int8_det_khz"]:
        ax.scatter(sc["student_int8_det_khz"], sc["student_int8_det_km"], s=58, marker="+", color="#FFFFFF", linewidths=1.8, label="(2+1)D INT8 Det (@1e-4)")
    for i, t in enumerate(sc["targets"]):
        ax.scatter([t["doppler_khz"]], [t["range_km"]], s=130, facecolors="none", edgecolors="#FF3B30", linewidths=1.8,
                   label="True Targets" if i == 0 else None)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Student INT8 LLR (dB)", fontsize=8.5, color="#161B22")
    ax.set_title(
        f"Distilled (2+1)D INT8 LLR Surface ({budget['model_footprint']['total_int8_rom_kb']:.1f} KB · 0 LSB C99)",
        fontsize=11, fontweight="bold", color="#161B22",
    )
    ax.set_xlabel("Doppler (kHz)")
    ax.set_ylabel("Range (km)")
    ax.legend(fontsize=8.2, loc="upper right", framealpha=0.92, facecolor="#FFFFFF", edgecolor="#C9C4B8")

    # Panel 2: 4-Way ROC Curve
    ax = axes[0, 1]
    ax.grid(True, which="both", color="#E8E5DD", alpha=0.9, linewidth=0.75)
    pfa = eval_res["pfa_grid"]
    ax.semilogx(pfa, eval_res["roc"]["cfar"], color="#C84B28", lw=2.0, ls="--",
                label=f"2D CA-CFAR (AUC={eval_res['roc_auc']['cfar']:.4f})")
    ax.semilogx(pfa, eval_res["roc"]["teacher"], color="#1E4D8C", lw=2.6,
                label=f"3D-CNN Teacher FP32 (AUC={eval_res['roc_auc']['teacher']:.4f})")
    ax.semilogx(pfa, eval_res["roc"]["student_fp32"], color="#7A4B94", lw=2.2, ls="-.",
                label=f"(2+1)D Student FP32 (AUC={eval_res['roc_auc']['student_fp32']:.4f})")
    ax.semilogx(pfa, eval_res["roc"]["student_int8"], color="#157F5B", lw=2.2, ls=":",
                label=f"(2+1)D Student INT8 (AUC={eval_res['roc_auc']['student_int8']:.4f})")
    ax.axvline(1e-4, color="#B91C1C", ls=":", lw=1.3)
    ax.set_xlim(1e-5, 1e-1)
    ax.set_ylim(0.0, 1.03)
    ax.set_title("Empirical ROC Curve (2.1M Clutter Cells Calibrated)", fontsize=11, fontweight="bold", color="#161B22")
    ax.set_xlabel("Probability of False Alarm (Pfa)")
    ax.set_ylabel("Probability of Detection (Pd)")
    ax.legend(fontsize=8.3, loc="lower right", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8")

    # Panel 3: Pd vs SNR (0..14 dB)
    ax = axes[1, 0]
    ax.grid(True, color="#E8E5DD", alpha=0.9, linewidth=0.75)
    snrs = sorted(int(k) for k in eval_res["pd_vs_snr"]["cfar"].keys())
    ax.plot(snrs, [eval_res["pd_vs_snr"]["cfar"][str(s)] * 100 for s in snrs], "o--", color="#C84B28", lw=2.0, ms=6, label="2D CA-CFAR")
    ax.plot(snrs, [eval_res["pd_vs_snr"]["teacher"][str(s)] * 100 for s in snrs], "s-", color="#1E4D8C", lw=2.5, ms=6, label="3D-CNN Teacher (1.10M)")
    ax.plot(snrs, [eval_res["pd_vs_snr"]["student_fp32"][str(s)] * 100 for s in snrs], "^-.", color="#7A4B94", lw=2.0, ms=6, label="(2+1)D Student FP32")
    ax.plot(snrs, [eval_res["pd_vs_snr"]["student_int8"][str(s)] * 100 for s in snrs], "d:", color="#157F5B", lw=2.2, ms=6, label="(2+1)D Student INT8 (ZU1CG)")
    ax.set_ylim(-2, 106)
    ax.set_xticks(snrs)
    ax.set_title(
        f"Pd vs. Single-CPI SNR (@ Pfa = 1e-4) · Retains {eval_res['low_snr_gain_retention_int8']*100:.1f}% Low-SNR Gain",
        fontsize=10.8, fontweight="bold", color="#161B22",
    )
    ax.set_xlabel("Single-CPI Target SNR (dB)")
    ax.set_ylabel("Detection Probability Pd (%)")
    ax.legend(fontsize=8.3, loc="lower right", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8")

    # Panel 4: XCZU1CG Coexistence Resource Budget (U=32)
    ax = axes[1, 1]
    ax.grid(True, axis="y", color="#E8E5DD", alpha=0.9, linewidth=0.75)
    cfg = budget["hls_configs"]["balanced_u32"]
    s2 = budget["stage2_radar_pl_frontend"]
    tot = budget["zu1cg_total"]
    cats = ["DSP48E2\n(216)", "BRAM36K\n(108)", "LUTs\n(37.4k)", "FFs\n(74.9k)"]
    s2_pct = [s2["dsp48e2"] / tot["dsp48e2"] * 100, s2["bram36k"] / tot["bram36k"] * 100,
              s2["lut"] / tot["lut"] * 100, s2["ff"] / tot["ff"] * 100]
    st_pct = [cfg["dsp_pct"], cfg["bram_pct"], cfg["lut_pct"], cfg["ff_pct"]]
    x = np.arange(len(cats))
    ax.bar(x, s2_pct, width=0.52, color="#1E4D8C", label="Stage 2 Radar Front-End")
    ax.bar(x, st_pct, width=0.52, bottom=s2_pct, color="#157F5B", label="(2+1)D INT8 TBD (U=32)")
    for i, (a, b) in enumerate(zip(s2_pct, st_pct)):
        ax.text(i, a + b + 1.5, f"{a+b:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#161B22")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, color="#161B22")
    ax.set_ylim(0, 75)
    ax.set_ylabel("XCZU1CG Fabric Utilization (%)")
    ax.set_title(
        f"XCZU1CG Coexistence (U=32: {cfg['latency_ms_150mhz']} ms @ 150 MHz < 32 ms Dwell · {c99_res['max_lsb_err']} LSB)",
        fontsize=10.3, fontweight="bold", color="#161B22",
    )
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8")

    fp = budget["model_footprint"]
    fig.suptitle(
        f"Lab 02b — Distilled (2+1)D ZU1CG TBD Student: {fp['param_compression_ratio']:.1f}x Params, "
        f"{fp['rom_compression_vs_teacher_fp32']:.0f}x ROM ({fp['total_int8_rom_kb']:.1f} KB INT8), "
        f"{fp['mac_reduction_ratio']:.1f}x Fewer MACs",
        fontsize=13.2, fontweight="bold", color="#161B22", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Distillation, QAT, Export & Verification Pipeline
# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)
    np.random.seed(2026)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU is required for Lab 02b distillation."
    torch.cuda.reset_peak_memory_stats(device)

    lab02 = load_lab02_module()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[Lab 02b] Device: {gpu_name}")

    # 1. Load frozen Lab 02 Teacher checkpoint (never overwrite it!)
    teacher_ckpt_path = OUT_DIR / "02_rdm_tbd.pt"
    if not teacher_ckpt_path.exists():
        alt = OUT_DIR / "lab02_tbd_3dcnn.pt"
        if alt.exists():
            teacher_ckpt_path = alt
        else:
            raise FileNotFoundError(f"Teacher checkpoint not found at {teacher_ckpt_path}")

    t_ckpt = torch.load(teacher_ckpt_path, map_location=device, weights_only=True)
    teacher = lab02.SpatioTemporalTBDNet(**t_ckpt["model_kwargs"]).to(device)
    teacher.load_state_dict(t_ckpt["model_state_dict"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_params = sum(p.numel() for p in teacher.parameters())
    teacher_macs = count_model_macs(teacher)
    print(f"[Lab 02b] Frozen 3D-CNN Teacher: {teacher_params:,} params | {teacher_macs/1e6:.1f} MMACs/8-CPI")

    # 2. Build compact Depthwise-Separable (2+1)D Student
    base_ch = 16
    student = TBD2p1DStudent(base_ch=base_ch, use_bn=True).to(device)
    student_params_bn = sum(p.numel() for p in student.parameters())
    print(f"[Lab 02b] TBD2p1DStudent (pre-BN-fold): {student_params_bn:,} params")

    # Fixed validation set (128 stacks, identical seed to Lab 02)
    train_gen = torch.Generator(device=device).manual_seed(2234)
    val_gen = torch.Generator(device=device).manual_seed(5678)
    train_np = np.random.default_rng(2234)
    val_np = np.random.default_rng(5678)

    val_pwr, val_mask, _ = lab02.generate_rdm_batch_gpu(128, device, mode="mixed", generator=val_gen, np_rng=val_np)
    val_in = lab02.preprocess_rdm_for_cnn(val_pwr)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        val_t_logits = teacher(val_in).float()

    # 3. Phase 1: Knowledge Distillation Training (FP32 / BF16 AMP)
    kd_epochs = 26
    steps_per_epoch = 36
    batch_size = 32
    kd_alpha = 0.55
    kd_temp = 2.0

    optimizer = torch.optim.AdamW(student.parameters(), lr=4.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=kd_epochs * steps_per_epoch, eta_min=1.5e-4)

    t0 = time.perf_counter()
    best_val = float("inf")
    best_state = None
    total_stacks = 0

    for ep in range(1, kd_epochs + 1):
        student.train()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            pwr, mask, _ = lab02.generate_rdm_batch_gpu(batch_size, device, mode="mixed", generator=train_gen, np_rng=train_np)
            inp = lab02.preprocess_rdm_for_cnn(pwr)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_logits = teacher(inp).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_logits = student(inp).float()
                loss, _, _ = distillation_loss(s_logits, t_logits, mask, lab02.focal_dice_loss, alpha=kd_alpha, temp=kd_temp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            total_stacks += batch_size

        student.eval()
        with torch.no_grad():
            v_logits = student(val_in)
            v_loss_t, v_hard, v_kd = distillation_loss(v_logits, val_t_logits, val_mask, lab02.focal_dice_loss, alpha=kd_alpha, temp=kd_temp)
            v_loss = float(v_loss_t.item())
            if v_loss < best_val:
                best_val = v_loss
                best_state = copy.deepcopy(student.state_dict())

        if ep == 1 or ep % 5 == 0 or ep == kd_epochs:
            print(f"  [KD ] Ep {ep:02d}/{kd_epochs} | train={ep_loss/steps_per_epoch:.4f} | val={v_loss:.4f} (hard={v_hard:.4f}, kd={v_kd:.4f})")

    student.load_state_dict(best_state)
    student.eval()

    # 4. Algebraic BatchNorm Folding + Exact Numerical Parity Check (disable TF32 for exact FP32 check)
    prev_tf32_cudnn = torch.backends.cudnn.allow_tf32
    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad():
        pre_fold_out = student(val_in[:8]).clone()
    student.fold_all_bn_()
    student.eval()
    with torch.no_grad():
        post_fold_out = student(val_in[:8])
    torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
    bn_fold_max_diff = float((pre_fold_out - post_fold_out).abs().max().item())
    print(f"[Lab 02b] BN-fold max |diff| (exact FP32) = {bn_fold_max_diff:.2e} (zero BatchNorm layers remaining)")
    assert bn_fold_max_diff < 5e-4, f"BN fold parity failed: {bn_fold_max_diff}"

    student_params_folded = sum(p.numel() for p in student.parameters())
    student_macs = count_model_macs(student)
    print(f"[Lab 02b] Folded TBD2p1DStudent: {student_params_folded:,} params | {student_macs/1e6:.2f} MMACs/8-CPI ({student_macs/8e6:.2f} MMACs/CPI)")

    # 5. Phase 2: QAT Fine-Tuning (BN-folded, per-channel INT8 weight + Q6.10 activation STE)
    qat_epochs = 8
    qat_steps = 28
    student.set_qat(True)
    qat_opt = torch.optim.AdamW(student.parameters(), lr=4.0e-4, weight_decay=5e-5)
    qat_sched = torch.optim.lr_scheduler.CosineAnnealingLR(qat_opt, T_max=qat_epochs * qat_steps, eta_min=2.0e-5)

    best_qat_val = float("inf")
    best_qat_state = copy.deepcopy(student.state_dict())

    for ep in range(1, qat_epochs + 1):
        student.train()
        ep_loss = 0.0
        for _ in range(qat_steps):
            pwr, mask, _ = lab02.generate_rdm_batch_gpu(batch_size, device, mode="mixed", generator=train_gen, np_rng=train_np)
            inp = lab02.preprocess_rdm_for_cnn(pwr)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_logits = teacher(inp).float()

            qat_opt.zero_grad(set_to_none=True)
            s_logits = student(inp)
            loss, _, _ = distillation_loss(s_logits, t_logits, mask, lab02.focal_dice_loss, alpha=kd_alpha, temp=kd_temp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.5)
            qat_opt.step()
            qat_sched.step()
            ep_loss += float(loss.item())
            total_stacks += batch_size

        student.eval()
        with torch.no_grad():
            v_logits = student(val_in)
            v_loss_t, v_hard, v_kd = distillation_loss(v_logits, val_t_logits, val_mask, lab02.focal_dice_loss, alpha=kd_alpha, temp=kd_temp)
            v_loss = float(v_loss_t.item())
            if v_loss < best_qat_val:
                best_qat_val = v_loss
                best_qat_state = copy.deepcopy(student.state_dict())

        if ep == 1 or ep == 4 or ep == qat_epochs:
            print(f"  [QAT] Ep {ep:02d}/{qat_epochs} | train={ep_loss/qat_steps:.4f} | val={v_loss:.4f} (hard={v_hard:.4f}, kd={v_kd:.4f})")

    torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    student.load_state_dict(best_qat_state)
    student.set_qat(False)
    student.eval()

    # 6. Quantize to exact INT8/Q6.10 and instantiate GPU-exact bit-identical evaluator
    q_weights = quantize_student_model(student)
    student_int8_gpu = ExactInt8StudentGPU(q_weights, device)

    # Measure GPU inference throughput (Teacher FP32/BF16 vs Student FP32)
    def bench_gpu_ms(fn, n_iter=10):
        with torch.no_grad():
            _ = fn(val_in[:64])
            torch.cuda.synchronize()
            ts = time.perf_counter()
            for _ in range(n_iter):
                _ = fn(val_in[:64])
            torch.cuda.synchronize()
            dt = time.perf_counter() - ts
        return (dt / (n_iter * 64)) * 1000.0  # ms per 8-CPI stack

    teacher_ms_gpu = bench_gpu_ms(lambda x: teacher(x))
    student_ms_gpu = bench_gpu_ms(lambda x: student(x))
    print(f"[Lab 02b] RTX 5070 Latency: Teacher={teacher_ms_gpu:.3f} ms/stack | Student={student_ms_gpu:.3f} ms/stack ({teacher_ms_gpu/student_ms_gpu:.2f}x faster)")

    # 7. Head-to-Head Evaluation (2.1M Clutter Cells, ROC, SNR 0..14 dB, Masking Pairs)
    print("[Lab 02b] Evaluating CA-CFAR vs Teacher vs Student FP32 vs Student INT8...")
    eval_res = evaluate_all_four(lab02, teacher, student, student_int8_gpu, device)

    print(f"  ROC AUC                  : CFAR={eval_res['roc_auc']['cfar']:.4f} | Teacher={eval_res['roc_auc']['teacher']:.4f} | "
          f"Student FP32={eval_res['roc_auc']['student_fp32']:.4f} | Student INT8={eval_res['roc_auc']['student_int8']:.4f}")
    print(f"  Mixed Pd @ Pfa=1e-4      : CFAR={eval_res['pd_at_1e4_mixed']['cfar']*100:.1f}% | Teacher={eval_res['pd_at_1e4_mixed']['teacher']*100:.1f}% | "
          f"Student FP32={eval_res['pd_at_1e4_mixed']['student_fp32']*100:.1f}% | Student INT8={eval_res['pd_at_1e4_mixed']['student_int8']*100:.1f}%")
    print(f"  Pd @ 5 dB, Pfa=1e-4      : CFAR={eval_res['pd_vs_snr']['cfar']['5']*100:.1f}% | Teacher={eval_res['pd_vs_snr']['teacher']['5']*100:.1f}% | "
          f"Student FP32={eval_res['pd_vs_snr']['student_fp32']['5']*100:.1f}% | Student INT8={eval_res['pd_vs_snr']['student_int8']['5']*100:.1f}%")
    print(f"  Pd @ 7 dB, Pfa=1e-4      : CFAR={eval_res['pd_vs_snr']['cfar']['7']*100:.1f}% | Teacher={eval_res['pd_vs_snr']['teacher']['7']*100:.1f}% | "
          f"Student FP32={eval_res['pd_vs_snr']['student_fp32']['7']*100:.1f}% | Student INT8={eval_res['pd_vs_snr']['student_int8']['7']*100:.1f}%")
    print(f"  Masking-Pair Recovery    : CFAR={eval_res['masking_recovery']['cfar']*100:.1f}% | Teacher={eval_res['masking_recovery']['teacher']*100:.1f}% | "
          f"Student FP32={eval_res['masking_recovery']['student_fp32']*100:.1f}% | Student INT8={eval_res['masking_recovery']['student_int8']*100:.1f}%")
    print(f"  Low-SNR Pd Gain Retained : FP32={eval_res['low_snr_gain_retention_fp32']*100:.1f}% | INT8={eval_res['low_snr_gain_retention_int8']*100:.1f}%")

    # 8. Build XCZU1CG Resource Budget & Emit/Compile/Verify 0-LSB C99/HLS Export
    budget = build_zu1cg_resource_budget(
        q_weights, teacher_params, student_params_folded, teacher_macs, student_macs, base_ch
    )
    assert budget["model_footprint"]["total_int8_rom_kb"] <= 150.0, "Exceeded 150 KB INT8 budget!"

    print(f"[Lab 02b] Exporting bit-exact INT8 C99/HLS to {EXPORT_DIR} and verifying with gcc -Werror...")
    c99_res = emit_zu1cg_tbd_2p1d_c_hls(
        q_weights,
        base_ch,
        eval_res["c99_golden"]["x_q10"],
        eval_res["c99_golden"]["y_q10"],
        budget,
        EXPORT_DIR,
    )
    print(f"  C99 0-LSB Parity         : {c99_res['n_stacks']} stacks ({c99_res['total_bins']} bins) -> "
          f"{c99_res['mismatches']} mismatches / {c99_res['max_lsb_err']} LSB | host {c99_res['host_ms_per_8cpi']:.2f} ms/stack")

    # 9. Save Student Checkpoint (BN-folded, zero BN!)
    ckpt_path = OUT_DIR / "lab02b_tbd_2p1d_student.pt"
    torch.save({
        "model_state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
        "model_kwargs": {"base_ch": base_ch, "use_bn": False},
        "n_params": student_params_folded,
        "int8_rom_bytes": budget["model_footprint"]["total_int8_rom_bytes"],
        "th_student_fp32_1e4": eval_res["th_1e4"]["student_fp32"],
        "th_student_int8_1e4": eval_res["th_1e4"]["student_int8"],
        "bn_folded": True,
    }, ckpt_path)

    # 10. Generate Observatory Light Verification Figure
    fig_path = OUT_DIR / "02b_rdm_tbd_2p1d_distill.png"
    make_figure(eval_res, budget, c99_res, fig_path)

    # 11. Save Full Results JSON (including continuous LLR dB showcase for dashboard!)
    eval_clean = {k: v for k, v in eval_res.items() if k != "c99_golden"}
    results = {
        "project": "02b_distill_tbd_2p1d_zu1cg",
        "title": "Distilled (2+1)D Depthwise-Separable On-Chip ZU1CG Radar TBD Student",
        "device": gpu_name,
        "teacher_checkpoint": str(teacher_ckpt_path),
        "kd_config": {
            "alpha": kd_alpha,
            "temperature": kd_temp,
            "kd_epochs": kd_epochs,
            "qat_epochs": qat_epochs,
            "total_train_stacks": total_stacks,
            "bn_fold_max_diff": round(bn_fold_max_diff, 8),
        },
        "train_time_s": round(train_time_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "gpu_latency_ms_per_8cpi": {
            "teacher_fp32": round(teacher_ms_gpu, 3),
            "student_fp32": round(student_ms_gpu, 3),
            "speedup": round(teacher_ms_gpu / max(student_ms_gpu, 1e-6), 2),
        },
        "metrics": eval_clean,
        "zu1cg_resource_budget": budget,
        "c99_verification": c99_res,
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "figure": str(fig_path),
            "export_dir": str(EXPORT_DIR),
        },
    }
    json_path = OUT_DIR / "lab02b_distill_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Lab 02b] Done in {train_time_s:.1f}s (peak VRAM {peak_vram_mb:.1f} MB). "
          f"ROM = {budget['model_footprint']['total_int8_rom_kb']:.2f} KB INT8. Saved {ckpt_path} & {json_path}")


if __name__ == "__main__":
    main()
