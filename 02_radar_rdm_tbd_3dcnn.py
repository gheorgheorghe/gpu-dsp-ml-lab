#!/usr/bin/env python3
"""
Project 2: Multi-CPI Spatio-Temporal 3D-CNN Track-Before-Detect (TBD)
vs. Classical 2D CA-CFAR on Low-SNR Moving Targets & Masking Pairs.

Physics:
- 8-CPI stacks of 64x64 Range-Doppler Maps (RDMs) synthesized in complex I/Q
  before magnitude-squared power detection |Z|^2.
- Non-Gaussian Weibull + thermal Rayleigh clutter plus zero-Doppler ground
  clutter ridge.
- Low-SNR moving targets (3-12 dB single-CPI SNR) with physically coupled
  range migration across the 8 CPIs and Swerling-like scintillation.
- Closely spaced target pairs (strong 16-22 dB interferer 3.5-5.5 bins from
  a weak 6-10 dB target) causing severe classical CA-CFAR masking.
- Compact 3D-CNN / Spatio-Temporal U-Net trained on CUDA with bfloat16 AMP.
"""

import json
import math
import os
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

OUT_DIR = Path(__file__).resolve().parent / "out"

N_CPI = 8
H_RDM = 64
W_RDM = 64
GUARD = 2
TRAIN = 4


# ---------------------------------------------------------------------------
# GPU-Vectorized Physics RDM Stack Generator
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_rdm_batch_gpu(
    batch_size: int,
    device: torch.device,
    mode: str = "mixed",
    fixed_snr_db: float | None = None,
    generator: torch.Generator | None = None,
    np_rng: np.random.Generator | None = None,
):
    """
    Generate (B, 1, 8, 64, 64) linear power RDM stacks & ground-truth targets on GPU.
    Fully vectorized target injection (zero GPU-CPU sync inside batch loop).
    """
    B = batch_size
    T, H, W = N_CPI, H_RDM, W_RDM
    if np_rng is None:
        np_rng = np.random.default_rng()

    # 1. Complex thermal Rayleigh noise: E[|z|^2] = 1.0
    zr = torch.randn((B, T, H, W), device=device, generator=generator) * math.sqrt(0.5)
    zi = torch.randn((B, T, H, W), device=device, generator=generator) * math.sqrt(0.5)

    # 2. Non-Gaussian Weibull clutter component (heavy-tailed spiky power)
    u = torch.rand((B, T, H, W), device=device, generator=generator).clamp(1e-6, 1.0 - 1e-6)
    k_weib = 0.72 + 0.20 * torch.rand((B, 1, 1, 1), device=device, generator=generator)
    w_pow = 0.35 * ((-torch.log(u)) ** (1.0 / k_weib))
    w_amp = torch.sqrt(w_pow)
    w_phi = torch.rand((B, T, H, W), device=device, generator=generator) * (2.0 * math.pi)
    zr = zr + w_amp * torch.cos(w_phi)
    zi = zi + w_amp * torch.sin(w_phi)

    # 3. Zero-Doppler stationary ground clutter ridge (around doppler bin 32)
    d_grid = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)
    ridge_profile = torch.exp(-0.5 * ((d_grid - 32.0) / 1.7) ** 2)
    ridge_gain = (1.5 + 2.5 * torch.rand((B, 1, H, 1), device=device, generator=generator)) * ridge_profile
    clut_r = torch.randn((B, 1, H, W), device=device, generator=generator) * math.sqrt(0.5)
    clut_i = torch.randn((B, 1, H, W), device=device, generator=generator) * math.sqrt(0.5)
    clut_jit_r = torch.randn((B, T, H, W), device=device, generator=generator) * 0.22
    clut_jit_i = torch.randn((B, T, H, W), device=device, generator=generator) * 0.22
    zr = zr + ridge_gain * (clut_r + clut_jit_r)
    zi = zi + ridge_gain * (clut_i + clut_jit_i)

    bg_scale = 1.0 / math.sqrt(1.0 + 0.42)
    zr = zr * bg_scale
    zi = zi * bg_scale

    target_mask = torch.zeros((B, 1, H, W), device=device, dtype=torch.float32)
    meta: list[dict[str, list]] = [{"targets": [], "weak_masked": []} for _ in range(B)]

    if mode == "clutter_only":
        power = (zr * zr + zi * zi).unsqueeze(1)
        return power, target_mask, meta

    # Collect all targets on CPU (microseconds, zero CUDA sync) then inject vectorized on GPU
    t_b, t_re, t_de, t_vr, t_ad, t_snr = [], [], [], [], [], []
    mask_coords = []

    def add_tgt(b_idx: int, r_e: float, d_e: float, vr: float, ad: float, snr_db: float, is_weak_masked: bool = False):
        t_b.append(b_idx)
        t_re.append(r_e)
        t_de.append(d_e)
        t_vr.append(vr)
        t_ad.append(ad)
        t_snr.append(snr_db)
        ri, di = int(round(r_e)), int(round(d_e))
        if 0 <= ri < H and 0 <= di < W:
            mask_coords.append((b_idx, ri, di))
            meta[b_idx]["targets"].append((ri, di, snr_db))
            if is_weak_masked:
                meta[b_idx]["weak_masked"].append((ri, di, snr_db))

    def sample_clean_pos():
        r_e = float(np_rng.uniform(8.0, 55.0))
        d_e = float(np_rng.uniform(8.0, 26.0) if np_rng.random() < 0.5 else np_rng.uniform(38.0, 55.0))
        vr = ((d_e - 32.0) / 24.0) * float(np_rng.uniform(0.65, 1.10))
        ad = float(np_rng.uniform(-0.175, 0.175))
        return r_e, d_e, vr, ad

    for b in range(B):
        if mode == "snr_eval":
            r_e, d_e, vr, ad = sample_clean_pos()
            snr = float(fixed_snr_db) if fixed_snr_db is not None else 7.0
            add_tgt(b, r_e, d_e, vr, ad, snr)

        elif mode == "masking_eval":
            r_e, d_e, vr, ad = sample_clean_pos()
            r_e = max(13.0, min(50.0, r_e))
            d_e = max(13.0, min(22.0, d_e)) if d_e < 32.0 else max(42.0, min(50.0, d_e))
            snr_strong = float(np_rng.uniform(17.0, 21.5))
            snr_weak = float(fixed_snr_db) if fixed_snr_db is not None else float(np_rng.uniform(6.5, 10.0))
            add_tgt(b, r_e, d_e, vr, ad, snr_strong, is_weak_masked=False)

            ang = float(np_rng.uniform(0.0, 2.0 * math.pi))
            dist = float(np_rng.uniform(3.6, 5.2))
            r_w = max(8.0, min(55.0, r_e + dist * math.cos(ang)))
            d_w = max(8.0, min(55.0, d_e + dist * math.sin(ang)))
            vr_w = ((d_w - 32.0) / 24.0) * 0.85
            add_tgt(b, r_w, d_w, vr_w, ad * 0.5, snr_weak, is_weak_masked=True)

        else:  # 'mixed'
            n_iso = 1 if np_rng.random() < 0.5 else 2
            for _ in range(n_iso):
                r_e, d_e, vr, ad = sample_clean_pos()
                add_tgt(b, r_e, d_e, vr, ad, float(np_rng.uniform(3.0, 12.5)))

            if np_rng.random() < 0.55:
                r_e, d_e, vr, ad = sample_clean_pos()
                r_e = max(13.0, min(50.0, r_e))
                d_e = max(13.0, min(22.0, d_e)) if d_e < 32.0 else max(42.0, min(50.0, d_e))
                add_tgt(b, r_e, d_e, vr, ad, float(np_rng.uniform(16.0, 22.0)), is_weak_masked=False)

                ang = float(np_rng.uniform(0.0, 2.0 * math.pi))
                dist = float(np_rng.uniform(3.6, 5.2))
                r_w = max(8.0, min(55.0, r_e + dist * math.cos(ang)))
                d_w = max(8.0, min(55.0, d_e + dist * math.sin(ang)))
                vr_w = ((d_w - 32.0) / 24.0) * 0.85
                add_tgt(b, r_w, d_w, vr_w, ad * 0.5, float(np_rng.uniform(5.0, 10.5)), is_weak_masked=True)

    # Vectorized GPU synthesis of all K targets simultaneously
    K = len(t_b)
    if K > 0:
        b_idx_t = torch.tensor(t_b, device=device, dtype=torch.long)
        re_t = torch.tensor(t_re, device=device, dtype=torch.float32).view(K, 1)
        de_t = torch.tensor(t_de, device=device, dtype=torch.float32).view(K, 1)
        vr_t = torch.tensor(t_vr, device=device, dtype=torch.float32).view(K, 1)
        ad_t = torch.tensor(t_ad, device=device, dtype=torch.float32).view(K, 1)
        snr_t = torch.tensor(t_snr, device=device, dtype=torch.float32).view(K, 1)

        dt_back = ((T - 1) - torch.arange(T, device=device, dtype=torch.float32)).view(1, T)
        r_kt = re_t - vr_t * dt_back  # (K, T)
        d_kt = de_t - ad_t * dt_back  # (K, T)

        scint = torch.randn((K, T), device=device, generator=generator) * 1.2
        amp_kt = torch.pow(10.0, (snr_t + scint) / 20.0)
        phi_kt = torch.rand((K, T), device=device, generator=generator) * (2.0 * math.pi)

        rr = torch.arange(H, device=device, dtype=torch.float32).view(1, 1, H, 1)
        dd = torch.arange(W, device=device, dtype=torch.float32).view(1, 1, 1, W)
        dr = rr - r_kt.view(K, T, 1, 1)
        dd_off = dd - d_kt.view(K, T, 1, 1)
        psf = torch.exp(-0.5 * (dr * dr + dd_off * dd_off) / (0.92 ** 2))

        sig_r = (amp_kt * torch.cos(phi_kt)).view(K, T, 1, 1) * psf
        sig_i = (amp_kt * torch.sin(phi_kt)).view(K, T, 1, 1) * psf

        zr.index_add_(0, b_idx_t, sig_r)
        zi.index_add_(0, b_idx_t, sig_i)

        mc = torch.tensor(mask_coords, device=device, dtype=torch.long)
        target_mask[mc[:, 0], 0, mc[:, 1], mc[:, 2]] = 1.0

    power = (zr * zr + zi * zi).unsqueeze(1)
    return power, target_mask, meta


def preprocess_rdm_for_cnn(power_rdm: torch.Tensor) -> torch.Tensor:
    """Log-compress linear power to approximate dB scale for stable 3D-CNN input."""
    return (torch.log1p(power_rdm) - 0.85) / 1.2


# ---------------------------------------------------------------------------
# Classical Baseline: Exact 2D CA-CFAR on Linear Power RDM
# ---------------------------------------------------------------------------
@torch.no_grad()
def ca_cfar_2d_ratio(power_2d: torch.Tensor, guard: int = GUARD, train: int = TRAIN) -> torch.Tensor:
    """
    Compute 2D Cell-Averaging CFAR test statistic: P_cut / mean(P_train).
    power_2d: (B, 1, H, W) linear power map (final CPI).
    Returns: (B, 1, H, W) CFAR ratio map.
    """
    outer = guard + train
    k_size = 2 * outer + 1
    kernel = torch.ones((1, 1, k_size, k_size), device=power_2d.device, dtype=power_2d.dtype)
    kernel[:, :, train:train + 2 * guard + 1, train:train + 2 * guard + 1] = 0.0
    kernel = kernel / kernel.sum()

    padded = F.pad(power_2d, (outer, outer, outer, outer), mode="reflect")
    bg_mean = F.conv2d(padded, kernel)
    return power_2d / bg_mean.clamp(min=1e-6)


# ---------------------------------------------------------------------------
# Spatio-Temporal 3D-CNN Track-Before-Detect U-Net
# ---------------------------------------------------------------------------
class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class SpatioTemporalTBDNet(nn.Module):
    """
    Compact 3D-CNN Spatio-Temporal U-Net for Multi-CPI Track-Before-Detect.
    Input : (B, 1, 8, 64, 64) log-power RDM stack
    Output: (B, 1, 64, 64) detection logits aligned to the final CPI (t=7)
    """

    def __init__(self, base_ch: int = 24):
        super().__init__()
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4

        # 3D Encoder across (T=8, H=64, W=64)
        self.enc1 = ResBlock3D(1, c1)
        self.down1 = nn.Conv3d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False)  # -> (4, 32, 32)
        self.enc2 = ResBlock3D(c2, c2)
        self.down2 = nn.Conv3d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False)  # -> (2, 16, 16)
        self.enc3 = ResBlock3D(c3, c3)

        # Collapse temporal dimension cleanly at bottleneck and skip connections
        self.bot_t = nn.Conv3d(c3, c3, kernel_size=(2, 3, 3), padding=(0, 1, 1), bias=False)
        self.bot_gn = nn.GroupNorm(8, c3)

        self.skip2_t = nn.Conv3d(c2, c2, kernel_size=(4, 1, 1), bias=False)
        self.skip1_t = nn.Conv3d(c1, c1, kernel_size=(8, 1, 1), bias=False)

        # 2D U-Net Decoder
        self.dec2 = ResBlock2D(c3 + c2, c2)
        self.dec1 = ResBlock2D(c2 + c1 + c1, c1)  # fuse temporal-collapsed skip + final-CPI slice
        self.head = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(c1, 1, kernel_size=1),
        )
        # Initialize bias for rare foreground (~0.1% positive rate)
        nn.init.constant_(self.head[-1].bias, -4.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)                       # (B, c1, 8, 64, 64)
        e2 = self.enc2(F.silu(self.down1(e1)))  # (B, c2, 4, 32, 32)
        e3 = self.enc3(F.silu(self.down2(e2)))  # (B, c3, 2, 16, 16)

        b = F.silu(self.bot_gn(self.bot_t(e3))).squeeze(2)  # (B, c3, 16, 16)

        s2 = self.skip2_t(e2).squeeze(2)                    # (B, c2, 32, 32)
        s1 = self.skip1_t(e1).squeeze(2)                    # (B, c1, 64, 64)
        s1_last = e1[:, :, -1, :, :]                        # (B, c1, 64, 64)

        d2 = F.interpolate(b, scale_factor=2, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, s2], dim=1))

        d1 = F.interpolate(d2, scale_factor=2, mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, s1, s1_last], dim=1))
        return self.head(d1)


def focal_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Focal + Soft Dice loss for extreme foreground sparsity (~0.05% target bins)."""
    probs = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = torch.where(target > 0.5, probs, 1.0 - probs)
    alpha_t = torch.where(target > 0.5, 0.92, 0.08)
    focal = (alpha_t * ((1.0 - pt) ** 2.0) * bce).mean() * 25.0

    # Soft Dice
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1e-4
    dice = 1.0 - (2.0 * inter / denom).mean()
    return focal + 0.65 * dice


# ---------------------------------------------------------------------------
# Evaluation: Exact Empirical ROC, Pd vs SNR @ Pfa=1e-4, Masking Recovery
# ---------------------------------------------------------------------------
@torch.no_grad()
def score_target_peaks(score_map: np.ndarray, meta: list, key: str = "targets") -> np.ndarray:
    """Extract peak detection score within +/-1 bin of each true target center."""
    scores = []
    _, H, W = score_map.shape
    for b, m in enumerate(meta):
        for (ri, di, _snr) in m[key]:
            r0, r1 = max(0, ri - 1), min(H, ri + 2)
            d0, d1 = max(0, di - 1), min(W, di + 2)
            scores.append(float(np.max(score_map[b, r0:r1, d0:d1])))
    return np.asarray(scores, dtype=np.float64)


@torch.no_grad()
def evaluate_detectors(model: nn.Module, device: torch.device):
    model.eval()
    eval_gen = torch.Generator(device=device).manual_seed(7777)
    eval_np = np.random.default_rng(7777)

    # 1. Large clutter-only test set (512 stacks)
    #    Apply standard radar MTI zero-Doppler notch blanking (exclude bins 28..36)
    #    so classical CA-CFAR is evaluated fairly on the moving-target search space.
    valid_doppler = np.ones(W_RDM, dtype=np.bool_)
    valid_doppler[28:37] = False

    n_clut = 512
    cfar_clut_list, cnn_clut_list = [], []
    bs = 64
    for _ in range(n_clut // bs):
        pwr, _, _ = generate_rdm_batch_gpu(bs, device, mode="clutter_only", generator=eval_gen, np_rng=eval_np)
        cfar_s = ca_cfar_2d_ratio(pwr[:, :, -1])[:, 0]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cnn_s = model(preprocess_rdm_for_cnn(pwr))[:, 0].float()
        cfar_clut_list.append(cfar_s.cpu().numpy()[:, :, valid_doppler].ravel())
        cnn_clut_list.append(cnn_s.cpu().numpy()[:, :, valid_doppler].ravel())

    cfar_clut = np.concatenate(cfar_clut_list)
    cnn_clut = np.concatenate(cnn_clut_list)
    # Sort clutter scores ascending for O(log N) exact empirical Pfa thresholds
    cfar_clut.sort()
    cnn_clut.sort()
    n_cells = len(cfar_clut)

    def thresh_for_pfa(sorted_clut: np.ndarray, pfa: float) -> float:
        idx = int(min(n_cells - 1, max(0, round((1.0 - pfa) * n_cells))))
        return float(sorted_clut[idx])

    th_cfar_1e4 = thresh_for_pfa(cfar_clut, 1e-4)
    th_cnn_1e4 = thresh_for_pfa(cnn_clut, 1e-4)

    # 2. Mixed held-out test set for ROC curve (320 stacks)
    cfar_mix_scores, cnn_mix_scores = [], []
    showcase = None
    for bi in range(5):
        pwr, tmask, meta = generate_rdm_batch_gpu(64, device, mode="mixed", generator=eval_gen, np_rng=eval_np)
        cfar_s = ca_cfar_2d_ratio(pwr[:, :, -1])[:, 0].cpu().numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cnn_logits = model(preprocess_rdm_for_cnn(pwr))[:, 0].float()
        cnn_s = cnn_logits.cpu().numpy()
        cfar_mix_scores.append(score_target_peaks(cfar_s, meta, "targets"))
        cnn_mix_scores.append(score_target_peaks(cnn_s, meta, "targets"))
        if bi == 0:
            # Find a rich showcase sample with both isolated low-SNR and a masking pair
            for k in range(64):
                if len(meta[k]["weak_masked"]) >= 1 and len(meta[k]["targets"]) >= 3:
                    showcase = {
                        "rdm_last_db": 10.0 * np.log10(np.maximum(pwr[k, 0, -1].cpu().numpy(), 1e-4)),
                        "cfar_ratio": cfar_s[k],
                        "cnn_prob": 1.0 / (1.0 + np.exp(-cnn_s[k])),
                        "cnn_logit": cnn_s[k],
                        "meta": meta[k],
                    }
                    break

    cfar_mix_arr = np.concatenate(cfar_mix_scores)
    cnn_mix_arr = np.concatenate(cnn_mix_scores)

    pfa_grid = np.logspace(-5, -1, 45)
    roc_cfar = [float(np.mean(cfar_mix_arr >= thresh_for_pfa(cfar_clut, p))) for p in pfa_grid]
    roc_cnn = [float(np.mean(cnn_mix_arr >= thresh_for_pfa(cnn_clut, p))) for p in pfa_grid]

    # Compute partial ROC AUC over Pfa in [1e-5, 1e-1] (and full [0, 1] trapezoidal)
    pfa_full = np.concatenate([[0.0], pfa_grid, [1.0]])
    auc_cfar = float(np.trapezoid(np.concatenate([[0.0], roc_cfar, [1.0]]), pfa_full))
    auc_cnn = float(np.trapezoid(np.concatenate([[0.0], roc_cnn, [1.0]]), pfa_full))

    # 3. Pd vs SNR sweep at exact fixed Pfa = 1e-4
    snr_list = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0]
    pd_snr_cfar, pd_snr_cnn = {}, {}
    for snr in snr_list:
        s_cf, s_cn = [], []
        for _ in range(4):  # 256 targets per SNR point
            pwr, _, meta = generate_rdm_batch_gpu(64, device, mode="snr_eval", fixed_snr_db=snr, generator=eval_gen, np_rng=eval_np)
            cfar_s = ca_cfar_2d_ratio(pwr[:, :, -1])[:, 0].cpu().numpy()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cnn_s = model(preprocess_rdm_for_cnn(pwr))[:, 0].float().cpu().numpy()
            s_cf.append(score_target_peaks(cfar_s, meta, "targets"))
            s_cn.append(score_target_peaks(cnn_s, meta, "targets"))
        s_cf_arr = np.concatenate(s_cf)
        s_cn_arr = np.concatenate(s_cn)
        pd_snr_cfar[str(int(snr))] = round(float(np.mean(s_cf_arr >= th_cfar_1e4)), 4)
        pd_snr_cnn[str(int(snr))] = round(float(np.mean(s_cn_arr >= th_cnn_1e4)), 4)

    # 4. Closely Spaced Masking-Pair Recovery Rate at Pfa = 1e-4 (weak target 6.5-10 dB next to 17-21.5 dB interferer)
    m_cf, m_cn = [], []
    for _ in range(5):  # 320 masking pairs
        pwr, _, meta = generate_rdm_batch_gpu(64, device, mode="masking_eval", generator=eval_gen, np_rng=eval_np)
        cfar_s = ca_cfar_2d_ratio(pwr[:, :, -1])[:, 0].cpu().numpy()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cnn_s = model(preprocess_rdm_for_cnn(pwr))[:, 0].float().cpu().numpy()
        m_cf.append(score_target_peaks(cfar_s, meta, "weak_masked"))
        m_cn.append(score_target_peaks(cnn_s, meta, "weak_masked"))
    m_cf_arr = np.concatenate(m_cf)
    m_cn_arr = np.concatenate(m_cn)
    mask_rec_cfar = float(np.mean(m_cf_arr >= th_cfar_1e4))
    mask_rec_cnn = float(np.mean(m_cn_arr >= th_cnn_1e4))

    return {
        "th_cfar_1e4": th_cfar_1e4,
        "th_cnn_1e4": th_cnn_1e4,
        "pfa_grid": pfa_grid.tolist(),
        "roc_cfar": roc_cfar,
        "roc_cnn": roc_cnn,
        "roc_auc_cfar": round(auc_cfar, 4),
        "roc_auc_cnn": round(auc_cnn, 4),
        "pd_at_1e4_mixed_cfar": round(float(np.mean(cfar_mix_arr >= th_cfar_1e4)), 4),
        "pd_at_1e4_mixed_cnn": round(float(np.mean(cnn_mix_arr >= th_cnn_1e4)), 4),
        "pd_vs_snr_cfar": pd_snr_cfar,
        "pd_vs_snr_cnn": pd_snr_cnn,
        "masking_recovery_cfar": round(mask_rec_cfar, 4),
        "masking_recovery_cnn": round(mask_rec_cnn, 4),
        "showcase": showcase,
    }


def _parula_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    stops = [
        (0.00, "#352a87"), (0.10, "#1449c7"), (0.20, "#0262e0"),
        (0.30, "#1484d3"), (0.40, "#089cc7"), (0.50, "#1fb3a8"),
        (0.60, "#5cc086"), (0.70, "#9bc65b"), (0.80, "#d8c338"),
        (0.90, "#fec22f"), (1.00, "#f9fb0e"),
    ]
    return LinearSegmentedColormap.from_list("parula", stops, N=256)


def make_figure(eval_res: dict, out_path: Path):
    plt.style.use("default")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    for ax in axes.flat:
        ax.set_facecolor("#FAF9F6")
        ax.tick_params(colors="#364152")
        ax.xaxis.label.set_color("#161B22")
        ax.yaxis.label.set_color("#161B22")
        for sp in ax.spines.values():
            sp.set_color("#C9C4B8")

    sc = eval_res["showcase"]
    th_cfar = eval_res["th_cfar_1e4"]
    th_cnn = eval_res["th_cnn_1e4"]
    parula = _parula_cmap()

    # Physical axes matching dashboard_plot_data.json (Ku-band: dr=150m, PRF=16 kHz)
    n_r, n_d = sc["rdm_last_db"].shape
    r_km = 0.5 + np.arange(n_r) * 0.15
    d_khz = -8.0 + np.arange(n_d) * 0.25
    extent = [d_khz[0] - 0.125, d_khz[-1] + 0.125, r_km[0] - 0.075, r_km[-1] + 0.075]

    # Panel 1: Final-CPI Input RDM (dB) with MATLAB parula & physical axes
    ax = axes[0, 0]
    im1 = ax.imshow(sc["rdm_last_db"], origin="lower", cmap=parula, vmin=-5, vmax=22, aspect="auto", extent=extent)
    for (ri, di, snr) in sc["meta"]["targets"]:
        is_weak = any((ri == wr and di == wd) for (wr, wd, _) in sc["meta"]["weak_masked"])
        color = "#FFFFFF" if is_weak else "#FFE45E"
        lbl_txt = f"Masked {snr:.0f}dB" if is_weak else f"{snr:.0f}dB"
        ax.scatter([d_khz[di]], [r_km[ri]], s=110, facecolors="none", edgecolors=color, linewidths=1.8)
        ax.text(d_khz[di] + 0.45, r_km[ri] + 0.2, lbl_txt, color="#161B22", fontsize=7.8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#1E4D8C" if is_weak else "#157F5B", alpha=0.90))
    cb1 = plt.colorbar(im1, ax=ax, fraction=0.046, pad=0.03)
    cb1.set_label("Power (dB)", fontsize=8.5, color="#161B22")
    cb1.ax.tick_params(colors="#364152")
    ax.set_title("Input RDM (Final CPI #8) — Weibull Clutter + Zero-Doppler Ridge", fontsize=11, fontweight="bold", color="#161B22")
    ax.set_xlabel("Doppler (kHz)")
    ax.set_ylabel("Range (km)")

    # Panel 2: 3D-CNN TBD Continuous LLR (dB) Map vs CA-CFAR Detections (parula)
    ax = axes[0, 1]
    llr_db = 10.0 * sc["cnn_logit"] / np.log(10.0)
    zmin = float(np.percentile(llr_db, 5))
    zmax = float(np.percentile(llr_db, 99.8))
    im2 = ax.imshow(llr_db, origin="lower", cmap=parula, vmin=zmin, vmax=max(zmax, zmin + 10.0), aspect="auto", extent=extent)
    cfar_valid_mask = np.ones_like(sc["cfar_ratio"], dtype=np.bool_)
    cfar_valid_mask[:, 28:37] = False
    cfar_det = np.argwhere((sc["cfar_ratio"] >= th_cfar) & cfar_valid_mask)
    cnn_det = np.argwhere((sc["cnn_logit"] >= th_cnn) & cfar_valid_mask)
    if len(cfar_det) > 0:
        ax.scatter(d_khz[cfar_det[:, 1]], r_km[cfar_det[:, 0]], s=48, marker="x", color="#FFB703", linewidths=1.7, label="2D CA-CFAR Det (@1e-4)")
    if len(cnn_det) > 0:
        ax.scatter(d_khz[cnn_det[:, 1]], r_km[cnn_det[:, 0]], s=62, marker="+", color="#FFFFFF", linewidths=1.8, label="3D-CNN TBD Det (@1e-4)")
    for i, (ri, di, _snr) in enumerate(sc["meta"]["targets"]):
        ax.scatter([d_khz[di]], [r_km[ri]], s=130, facecolors="none", edgecolors="#FF3B30", linewidths=1.8,
                   label="True Targets" if i == 0 else None)
    cb2 = plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.03)
    cb2.set_label("TBD LLR (dB)", fontsize=8.5, color="#161B22")
    cb2.ax.tick_params(colors="#364152")
    ax.set_title("3D-CNN TBD LLR Surface vs. 2D CA-CFAR Detections (Pfa = 1e-4)", fontsize=11, fontweight="bold", color="#161B22")
    ax.set_xlabel("Doppler (kHz)")
    ax.set_ylabel("Range (km)")
    ax.legend(fontsize=8.2, loc="upper right", framealpha=0.92, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 3: ROC Curves (log-Pfa)
    ax = axes[1, 0]
    ax.grid(True, which="both", color="#E8E5DD", alpha=0.9, linewidth=0.75)
    ax.semilogx(eval_res["pfa_grid"], eval_res["roc_cfar"], color="#C84B28", lw=2.2, ls="--",
                label=f"2D CA-CFAR (AUC={eval_res['roc_auc_cfar']:.3f})")
    ax.semilogx(eval_res["pfa_grid"], eval_res["roc_cnn"], color="#1E4D8C", lw=2.5,
                label=f"3D-CNN TBD (AUC={eval_res['roc_auc_cnn']:.3f})")
    ax.axvline(1e-4, color="#B91C1C", ls=":", lw=1.4, label="Operating Point Pfa=1e-4")
    ax.set_xlim(1e-5, 1e-1)
    ax.set_ylim(0.0, 1.03)
    ax.set_title("Empirical ROC Curve (2.1M Clutter Cells Calibrated)", fontsize=11.5, fontweight="bold", color="#161B22")
    ax.set_xlabel("Probability of False Alarm (Pfa)")
    ax.set_ylabel("Probability of Detection (Pd)")
    ax.legend(fontsize=8.8, loc="lower right", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Panel 4: Pd vs SNR @ Pfa=1e-4 + Masking-Pair Recovery Bar Inset
    ax = axes[1, 1]
    ax.grid(True, color="#E8E5DD", alpha=0.9, linewidth=0.75)
    snrs = [int(k) for k in eval_res["pd_vs_snr_cfar"].keys()]
    pd_cf = [eval_res["pd_vs_snr_cfar"][str(s)] for s in snrs]
    pd_cn = [eval_res["pd_vs_snr_cnn"][str(s)] for s in snrs]
    ax.plot(snrs, pd_cf, "o--", color="#C84B28", lw=2.2, ms=6.5, label="2D CA-CFAR (Single CPI)")
    ax.plot(snrs, pd_cn, "s-", color="#1E4D8C", lw=2.5, ms=6.5, label="3D-CNN TBD (8-CPI Stack)")
    ax.set_ylim(-0.02, 1.06)
    ax.set_xticks(snrs)
    ax.set_title("Pd vs. Single-CPI SNR at Fixed Pfa = 1e-4", fontsize=11.5, fontweight="bold", color="#161B22")
    ax.set_xlabel("Single-CPI Target SNR (dB)")
    ax.set_ylabel("Probability of Detection (Pd)")
    ax.legend(fontsize=8.8, loc="upper left", framealpha=0.94, facecolor="#FFFFFF", edgecolor="#C9C4B8", labelcolor="#161B22")

    # Inset showing Masking-Pair Recovery Rate
    ins = ax.inset_axes([0.56, 0.12, 0.40, 0.40])
    ins.set_facecolor("#FFFFFF")
    vals = [eval_res["masking_recovery_cfar"] * 100.0, eval_res["masking_recovery_cnn"] * 100.0]
    bars = ins.bar([0, 1], vals, color=["#C84B28", "#1E4D8C"], width=0.55)
    ins.set_xticks([0, 1])
    ins.set_xticklabels(["CA-CFAR", "3D-CNN"], color="#161B22")
    for bar, v in zip(bars, vals):
        ins.text(bar.get_x() + bar.get_width() / 2.0, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, color="#161B22", fontweight="bold")
    ins.set_ylim(0, 115)
    ins.set_title("Masking-Pair Recovery", fontsize=8.5, color="#161B22", fontweight="bold")
    ins.tick_params(labelsize=7.8, colors="#364152")
    for sp in ins.spines.values():
        sp.set_color("#C9C4B8")

    fig.suptitle(
        "Lab 02 — Multi-CPI Spatio-Temporal 3D-CNN Track-Before-Detect vs. 2D CA-CFAR",
        fontsize=14, fontweight="bold", color="#161B22", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Training & Benchmark
# ---------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU is required for this benchmark."
    torch.cuda.reset_peak_memory_stats(device)

    print(f"[Lab 02] Device: {torch.cuda.get_device_name(0)}")
    model = SpatioTemporalTBDNet(base_ch=24).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Lab 02] SpatioTemporalTBDNet parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 18
    steps_per_epoch = 28
    batch_size = 32
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch, eta_min=1e-4)

    train_gen = torch.Generator(device=device).manual_seed(1234)
    val_gen = torch.Generator(device=device).manual_seed(5678)
    train_np = np.random.default_rng(1234)
    val_np = np.random.default_rng(5678)
    # Fixed validation set (128 stacks)
    val_pwr, val_mask, _ = generate_rdm_batch_gpu(128, device, mode="mixed", generator=val_gen, np_rng=val_np)
    val_in = preprocess_rdm_for_cnn(val_pwr)

    t0 = time.perf_counter()
    best_val_loss = float("inf")
    best_state = None
    total_stacks = 0

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            pwr, mask, _ = generate_rdm_batch_gpu(batch_size, device, mode="mixed", generator=train_gen, np_rng=train_np)
            inp = preprocess_rdm_for_cnn(pwr)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = focal_dice_loss(logits.float(), mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ep_loss += float(loss.item())
            total_stacks += batch_size

        model.eval()
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                v_logits = model(val_in)
                v_loss = float(focal_dice_loss(v_logits.float(), val_mask).item())
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | train_loss={ep_loss/steps_per_epoch:.4f} | val_loss={v_loss:.4f} | best={best_val_loss:.4f}")

    torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    model.load_state_dict(best_state)
    model.eval()

    # Measure inference throughput (stacks/sec) in bfloat16
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _ = model(val_in[:64])
        torch.cuda.synchronize()
        t_inf0 = time.perf_counter()
        for _ in range(5):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _ = model(val_in[:64])
        torch.cuda.synchronize()
        inf_time_s = time.perf_counter() - t_inf0
    inf_stacks_per_s = (5 * 64) / inf_time_s

    print("[Lab 02] Running held-out ROC, Pd-vs-SNR (@Pfa=1e-4), and masking-pair evaluations...")
    eval_res = evaluate_detectors(model, device)

    print(f"  ROC AUC                  : CA-CFAR={eval_res['roc_auc_cfar']:.4f} | 3D-CNN TBD={eval_res['roc_auc_cnn']:.4f}")
    print(f"  Mixed Pd @ Pfa=1e-4      : CA-CFAR={eval_res['pd_at_1e4_mixed_cfar']*100:.1f}% | 3D-CNN TBD={eval_res['pd_at_1e4_mixed_cnn']*100:.1f}%")
    print(f"  Pd @ 7 dB, Pfa=1e-4      : CA-CFAR={eval_res['pd_vs_snr_cfar']['7']*100:.1f}% | 3D-CNN TBD={eval_res['pd_vs_snr_cnn']['7']*100:.1f}%")
    print(f"  Masking-Pair Recovery    : CA-CFAR={eval_res['masking_recovery_cfar']*100:.1f}% | 3D-CNN TBD={eval_res['masking_recovery_cnn']*100:.1f}%")

    ckpt_path = OUT_DIR / "02_rdm_tbd.pt"
    torch.save({
        "model_state_dict": best_state,
        "model_kwargs": {"base_ch": 24},
        "n_params": n_params,
        "th_cnn_1e4": eval_res["th_cnn_1e4"],
    }, ckpt_path)

    fig_path = OUT_DIR / "02_rdm_tbd.png"
    make_figure(eval_res, fig_path)

    eval_clean = {k: v for k, v in eval_res.items() if k != "showcase"}
    results = {
        "project": "02_radar_rdm_tbd_3dcnn",
        "title": "Multi-CPI Spatio-Temporal 3D-CNN Track-Before-Detect vs. 2D CA-CFAR",
        "device": torch.cuda.get_device_name(0),
        "precision": "bfloat16 AMP",
        "n_params": n_params,
        "train_stacks": total_stacks,
        "epochs": epochs,
        "train_time_s": round(train_time_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "train_throughput_stacks_per_s": round(total_stacks / train_time_s, 1),
        "inference_throughput_stacks_per_s": round(inf_stacks_per_s, 1),
        "metrics": eval_clean,
        "artifacts": {
            "checkpoint": str(ckpt_path),
            "figure": str(fig_path),
        },
    }
    json_path = OUT_DIR / "02_rdm_tbd.json"
    json_path.write_text(json.dumps(results, indent=2))
    print(f"[Lab 02] Done in {train_time_s:.1f}s (peak VRAM {peak_vram_mb:.1f} MB). Saved {ckpt_path}, {json_path}, {fig_path}")


if __name__ == "__main__":
    main()
