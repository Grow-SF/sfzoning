"""Unified per-tip single-scale `3.0 ft/px` GroupNorm U-Net `ArrowNet v5`:
  - 7 era-invariant pixel-aligned input channels `[raw, 6 InkNet v5 channels]` + 2 radial anchor channels
    `[r, exp(-r^2/(2*sigma_r^2))]` with learned `log_sigma_r`.
  - Dense `64x64` geometric heads (`own_tip_logit`, `any_tip_logit`, `source_off`), `3x3` local-max Euclidean
    Voronoi peak NMS with learned `log_peak_temp`, and one shared per-candidate-tip verifier MLP (`tip_verifier`)
    fed by both `64x64` features and `16x16` bottleneck context.
  - Self-contained dataset builder, synthetic single/dual arrow painter, 4-way TTA inference, sheet-level
    one-owner-per-tip dedupe, active-tip promotion, standalone `retrain_arrownet()`, and `rescore_arrows()`.
"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sfzmaps import gpu
from sfzmaps.find import device as find_device
from sfzmaps.zonereader import grid, labels, paths
from sfzmaps.zonereader.codenet import data as data_mod, inknet as inknet_mod
from sfzmaps.zonereader.codenet.calibration import DEFAULT_CALIBRATION, _fit_binary_platt, _sigmoid
from sfzmaps.zonereader.codenet.model import _gn_groups

ARROW_RAW_SIZE = 544  # 544 * 3.0 = 1,632 ft (±816 ft half-extent, 544 % 16 == 0): 0.00% corner clipping even at r=205 ft shift + 45 deg rot + scl=0.92 (205 + 590.3 = 795.3 < 816.0 ft)
ARROW_IN_SIZE = 256
ARROW_IN_CH = 7       # [raw, code_txt, other_txt, zbd, blk, arr_shaft, arr_tip]
ARROW_FT_PER_PX = 3.0
ARROW_HALF_FT = (ARROW_IN_SIZE * 0.5) * ARROW_FT_PER_PX  # 384.0 ft (exact with align_corners=False!)
ARROW_HM_STRIDE = 4
ARROW_HM_SIZE = ARROW_IN_SIZE // ARROW_HM_STRIDE         # 64 (12.0 ft/px)
ARROW_MAX_TIPS = 3                                       # supports single, dual, and triple leader arrows per label
ARROW_WIDTH = 16
ARROW_ARCH = "arrowmapnet_v5_pertip_7ch_gn"

DEFAULT_ARROW_STEPS = 850
DEFAULT_SEED = 42
ARROW_BATCH_REAL_POS = 6
ARROW_BATCH_SYNTH_POS = 3
ARROW_BATCH_POS = ARROW_BATCH_REAL_POS + ARROW_BATCH_SYNTH_POS
ARROW_BATCH_CLEAN_NEG = 12
ARROW_BATCH_SYNTH_HN = 5
ARROW_BATCH_REAL_HN = 6
ARROW_BATCH_NEG = ARROW_BATCH_CLEAN_NEG + ARROW_BATCH_SYNTH_HN + ARROW_BATCH_REAL_HN
ARROW_PI_TRAIN = ARROW_BATCH_POS / float(ARROW_BATCH_POS + ARROW_BATCH_NEG)
ARROW_TIP_DEDUPE_FT = 22.0  # physical dot + ~10 ft tip noise, strictly < standard 25 ft SF lot width


class _ResBlockGN(nn.Module):
    """GroupNorm + SiLU residual block (immune to BatchNorm crop-vs-sheet stat drift)."""

    def __init__(self, ci: int, co: int):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, padding=1, bias=False)
        self.g1 = nn.GroupNorm(_gn_groups(co), co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1, bias=False)
        self.g2 = nn.GroupNorm(_gn_groups(co), co)
        self.skip = nn.Conv2d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.g1(self.c1(x)), inplace=True)
        h = self.g2(self.c2(h))
        return F.silu(h + self.skip(x), inplace=True)


def _sample_uv_2d(feat: torch.Tensor, tip_uvs: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample `(B, C, H, W)` feature map at `(B, M, 2)` `(u, v)` coordinates (`u` left->right,
    `v` bottom->top in `[-1, 1]`, matching `hm_u`/`hm_v` with `align_corners=False`). Returns `(B, M, C)`."""
    grid_uv = torch.stack([tip_uvs[..., 0], -tip_uvs[..., 1]], dim=-1).unsqueeze(2)  # (B, M, 1, 2)
    samp = F.grid_sample(feat, grid_uv, mode="bilinear", padding_mode="border", align_corners=False)  # (B, C, M, 1)
    return samp.squeeze(-1).transpose(1, 2)


def decode_multi_tip_uvs(
    tip_logit: torch.Tensor,
    max_tips: int = ARROW_MAX_TIPS,
    nms_radius_px: float = 3.0,
    temp: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode up to `max_tips` distinct peaks via greedy iterative **Euclidean** NMS (`d > nms_radius_px` cells =
    `> 36 ft` isotropic separation), then refine each peak with **non-overlapping Voronoi `5x5` soft-argmax** so
    adjacent tips never pull toward each other.
    Returns `(uvs [B, max_tips, 2], peak_logits [B, max_tips])`; exhausted slots carry `peak_logit = -inf`."""
    B, H, W = tip_logit.shape
    dev, dt = tip_logit.device, tip_logit.dtype
    hl_r = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=dev, dtype=dt)
    hl_c = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=dev, dtype=dt)
    h_v, h_u = torch.meshgrid(-hl_r, hl_c, indexing="ij")
    hu_f = h_u.flatten().unsqueeze(0)
    hv_f = h_v.flatten().unsqueeze(0)
    rr = torch.arange(H, device=dev, dtype=dt).view(1, H, 1)
    cc = torch.arange(W, device=dev, dtype=dt).view(1, 1, W)
    r_sq = float(nms_radius_px) ** 2

    # Restrict candidate peaks strictly to `3x3` local maxima (standard CenterNet peak extraction) so a single
    # arrow's Gaussian skirt can NEVER trigger fake secondary peaks 24-36 ft away!
    is_lm = tip_logit == F.max_pool2d(tip_logit.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    work = tip_logit.masked_fill(~is_lm, float("-inf"))
    prs: list[torch.Tensor] = []
    pcs: list[torch.Tensor] = []
    vals_list: list[torch.Tensor] = []
    for _ in range(max_tips):
        flat_w = work.flatten(1)
        pk_val, flat_idx = flat_w.max(dim=1)
        pr = (flat_idx // W).to(dt).view(B, 1, 1)
        pc = (flat_idx % W).to(dt).view(B, 1, 1)
        prs.append(pr)
        pcs.append(pc)
        vals_list.append(pk_val)
        supp = ((rr - pr) ** 2 + (cc - pc) ** 2) <= r_sq
        work = work.masked_fill(supp, float("-inf"))

    # Voronoi-masked 5x5 refinement: each cell inside peak k's 5x5 window belongs strictly to its closest valid peak
    vals = torch.stack(vals_list, dim=1)  # (B, K)
    valid_all = torch.isfinite(vals)      # (B, K)
    pr_all = torch.stack([p.squeeze(-1).squeeze(-1) for p in prs], dim=1)  # (B, K)
    pc_all = torch.stack([p.squeeze(-1).squeeze(-1) for p in pcs], dim=1)  # (B, K)
    d2_all = (rr.unsqueeze(1) - pr_all.view(B, max_tips, 1, 1)) ** 2 + (cc.unsqueeze(1) - pc_all.view(B, max_tips, 1, 1)) ** 2
    d2_masked = d2_all.masked_fill(~valid_all.view(B, max_tips, 1, 1), float("inf"))
    closest_k = d2_masked.argmin(dim=1)  # (B, H, W)

    uvs_list: list[torch.Tensor] = []
    for k in range(max_tips):
        in_win = ((rr - prs[k]).abs() <= 2.0) & ((cc - pcs[k]).abs() <= 2.0) & (closest_k == k)
        is_pk = (rr == prs[k]) & (cc == pcs[k])
        mask_k = in_win | is_pk
        safe_logits = torch.where(mask_k, tip_logit * temp, torch.full_like(tip_logit, -1e9))
        att_k = F.softmax(safe_logits.flatten(1), dim=1)
        u_k = (att_k * hu_f).sum(dim=1)
        v_k = (att_k * hv_f).sum(dim=1)
        uv_k = torch.where(valid_all[:, k].unsqueeze(-1), torch.stack([u_k, v_k], dim=-1), torch.zeros((B, 2), device=dev, dtype=dt))
        uvs_list.append(uv_k)
    return torch.stack(uvs_list, dim=1), vals


class ArrowNet(nn.Module):
    """360-degree + mirror-equivariant unified per-tip `ArrowNet v5` (`3.0 ft/px`, `256x256`, `±384 ft`).

    Takes 7 era-invariant pixel-aligned channels `[raw, code_txt, other_txt, zbd, blk, arr_shaft, arr_tip]`
    plus 2 exact 360-deg & mirror-invariant radial anchor channels `[r, exp(-r^2/(2*sigma_r^2))]` (learned `log_sigma_r`):
      - Dense U-Net (`forward_dense`) predicts `(h [2w, 64, 64], b [8w, 16, 16], own_tip_logit [64, 64],
        any_tip_logit [64, 64], source_off [2, 64, 64])`, where `source_off` traces every arrow tip to its owning label.
      - Shared per-candidate-tip verifier (`score_candidate_tips`) evaluates EVERY candidate `3x3` local-max peak `k`
        identically from `[h@peak_k, h@center, h@traced_src_k, b@peak_k, b@center, b_mean, b_max, code_txt@src_k,
        detached_geom_k]`, handling single, dual, and triple arrows through one unified head and one Platt calibrator."""

    def __init__(self, in_ch: int = ARROW_IN_CH, width: int = ARROW_WIDTH):
        super().__init__()
        self.in_ch = in_ch
        self.width = width
        w = width
        # 2 exact 360-deg & mirror-invariant radial channels `[r, exp(-r^2/(2*sigma_r^2))]` with LEARNED `log_sigma_r`
        # so the translation-equivariant U-Net explicitly knows where the queried center (0, 0) sits!
        self.d0 = _ResBlockGN(in_ch + 2, w)  # 256
        self.d1 = _ResBlockGN(w, w * 2)      # 128
        self.d2 = _ResBlockGN(w * 2, w * 4)  # 64
        self.d3 = _ResBlockGN(w * 4, w * 8)  # 32
        self.d4 = _ResBlockGN(w * 8, w * 8)  # 16 (RF > 600 ft)

        self.u3 = _ResBlockGN(w * 16, w * 4)  # 32
        self.u2 = _ResBlockGN(w * 8, w * 2)   # 64
        # 4 dense channels at 64x64: [own_tip_logit, any_tip_logit, src_du, src_dv]
        self.head = nn.Conv2d(w * 2, 4, 1)
        nn.init.zeros_(self.head.bias)
        prior_bias = -math.log((1.0 - 0.01) / 0.01)  # exact analytic prior init (~ -4.595)
        with torch.no_grad():
            self.head.bias[:2].fill_(prior_bias)

        # Learned radial anchor width `sigma_r` (in normalized [-1, 1] radius, initialized at ~0.20 = 77 ft)
        self.log_sigma_r = nn.Parameter(torch.tensor(math.log(0.20)))
        # Learned softmax temperature for Voronoi peak refinement (exp(clamped) in [0.5, 4.0])
        self.log_peak_temp = nn.Parameter(torch.zeros(()))

        # Shared per-tip verifier MLP:
        # [h_peak(2w), h_ctr(2w), h_src(2w), b_peak(8w), b_ctr(8w), b_mean(8w), b_max(8w), ct_src(1), geom(5)]
        in_ver = 3 * (w * 2) + 4 * (w * 8) + 6
        self.tip_verifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(in_ver, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )
        # Analytic prior bias for ~7.6% positive rate across 4 mined candidates/sample (prevents step-0 negative shock)
        nn.init.constant_(self.tip_verifier[-1].bias, -2.5)

        lin_in = torch.linspace(-1.0 + 1.0 / ARROW_IN_SIZE, 1.0 - 1.0 / ARROW_IN_SIZE, ARROW_IN_SIZE)
        in_v, in_u = torch.meshgrid(-lin_in, lin_in, indexing="ij")
        self.register_buffer("in_r", torch.sqrt(in_u * in_u + in_v * in_v).view(1, 1, ARROW_IN_SIZE, ARROW_IN_SIZE).contiguous())

        hl = torch.linspace(-1.0 + 1.0 / ARROW_HM_SIZE, 1.0 - 1.0 / ARROW_HM_SIZE, ARROW_HM_SIZE)
        h_v, h_u = torch.meshgrid(-hl, hl, indexing="ij")
        self.register_buffer("hm_u", h_u.contiguous())
        self.register_buffer("hm_v", h_v.contiguous())

    def peak_temp(self) -> torch.Tensor:
        return torch.exp(self.log_peak_temp.clamp(-0.7, 1.4))

    def forward_dense(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_in.shape[1] != self.in_ch:
            raise ValueError(f"ArrowNet expected {self.in_ch} input channels, got {x_in.shape[1]}")
        B = x_in.shape[0]
        r_map = self.in_r.expand(B, -1, -1, -1)
        sig_r = torch.exp(self.log_sigma_r.clamp(-3.0, 0.5))
        focus = torch.exp(-(r_map * r_map) / (2.0 * sig_r * sig_r))
        x = torch.cat([x_in, r_map, focus], dim=1)
        s0 = self.d0(x)
        s1 = self.d1(F.max_pool2d(s0, 2))
        s2 = self.d2(F.max_pool2d(s1, 2))
        s3 = self.d3(F.max_pool2d(s2, 2))
        b = self.d4(F.max_pool2d(s3, 2))

        h = self.u3(torch.cat([F.interpolate(b, size=s3.shape[-2:], mode="nearest"), s3], dim=1))
        h = self.u2(torch.cat([F.interpolate(h, size=s2.shape[-2:], mode="nearest"), s2], dim=1))
        out = self.head(h)
        return h, b, out[:, 0], out[:, 1], out[:, 2:4]

    def score_candidate_tips(
        self,
        h: torch.Tensor,
        b: torch.Tensor,
        own_tip_logit: torch.Tensor,
        any_tip_logit: torch.Tensor,
        source_off: torch.Tensor,
        code_txt_hm: torch.Tensor,
        tip_uvs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score `M` candidate tip coordinates `tip_uvs (B, M, 2)` identically through the shared `tip_verifier`.
        Returns `(own_logits [B, M], traced_src_uv [B, M, 2])`. Geometric maps (`source_off`, `own_tip_logit`,
        `any_tip_logit`) are strictly detached so negative classification BCE never corrupts source tracing."""
        B, M, _ = tip_uvs.shape
        zero_uv = torch.zeros((B, 1, 2), device=h.device, dtype=h.dtype)
        h_ctr = _sample_uv_2d(h, zero_uv).expand(B, M, -1)
        h_peak = _sample_uv_2d(h, tip_uvs)
        off_k = _sample_uv_2d(source_off.detach(), tip_uvs)  # (B, M, 2)
        traced_src = tip_uvs + off_k
        src_cl = traced_src.clamp(-1.0, 1.0)
        h_src = _sample_uv_2d(h, src_cl)

        # Deep 600-ft bottleneck context (`b` at 16x16): tip + center label + global mean/max!
        b_peak = _sample_uv_2d(b, tip_uvs)
        b_ctr = b[:, :, 5:11, 5:11].mean(dim=(2, 3)).unsqueeze(1).expand(B, M, -1)
        b_mean = b.mean(dim=(2, 3)).unsqueeze(1).expand(B, M, -1)
        b_max = b.amax(dim=(2, 3)).unsqueeze(1).expand(B, M, -1)

        ct_src = _sample_uv_2d(code_txt_hm, src_cl)
        own_z = _sample_uv_2d(own_tip_logit.detach().unsqueeze(1), tip_uvs)
        any_z = _sample_uv_2d(any_tip_logit.detach().unsqueeze(1), tip_uvs)
        src_dist = torch.sqrt((traced_src[..., 0] ** 2 + traced_src[..., 1] ** 2) + 1e-6).unsqueeze(-1)
        tip_dist = torch.sqrt((tip_uvs[..., 0] ** 2 + tip_uvs[..., 1] ** 2) + 1e-6).unsqueeze(-1)
        arr_len = torch.sqrt((off_k[..., 0] ** 2 + off_k[..., 1] ** 2) + 1e-6).unsqueeze(-1)

        feat = torch.cat([h_peak, h_ctr, h_src, b_peak, b_ctr, b_mean, b_max, ct_src, own_z, any_z, src_dist, tip_dist, arr_len], dim=-1)
        own_logits = self.tip_verifier(feat).squeeze(-1)
        return own_logits, traced_src

    def forward(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, b, own_tip, any_tip, source_off = self.forward_dense(x_in)
        ct_hm = F.avg_pool2d(x_in[:, 1:2], ARROW_HM_STRIDE)
        tips_uv, _ = decode_multi_tip_uvs(own_tip.detach(), max_tips=ARROW_MAX_TIPS, temp=self.peak_temp().detach())
        own_logits, traced_src = self.score_candidate_tips(h, b, own_tip, any_tip, source_off, ct_hm, tips_uv)
        return own_logits, tips_uv, traced_src, own_tip, any_tip, source_off


def centernet_focal_loss(tip_logit: torch.Tensor, gt_hm: torch.Tensor, is_peak: torch.Tensor) -> torch.Tensor:
    """Exact CenterNet / CornerNet modified focal loss (`alpha=2, beta=4`), normalized by `max(N_pos, 1)`."""
    p = torch.sigmoid(tip_logit)
    pos_loss = -((1.0 - p) ** 2) * F.logsigmoid(tip_logit) * is_peak
    neg_w = ((1.0 - gt_hm).clamp(0.0, 1.0) ** 4) * (1.0 - is_peak)
    neg_loss = -neg_w * (p ** 2) * F.logsigmoid(-tip_logit)
    return (pos_loss.sum() + neg_loss.sum()) / is_peak.sum().clamp_min(1.0)


def extract_arrow_crop_7ch(
    ink_u8: np.ndarray,
    layers6_u8: np.ndarray,
    tr,
    wx: float,
    wy: float,
    out_size: int = ARROW_RAW_SIZE,
    ft_per_px: float = ARROW_FT_PER_PX,
) -> np.ndarray:
    """Single-warp `3.0 ft/px` extraction of `(7, out_size, out_size)` uint8 ArrowNet v5 crop directly from sheet
    `ink_u8` and cached `InkNet v5` `layers6_u8`, with exact `align_corners=False` pixel centers.
    100% era-invariant (zero external OBB box-size mismatch and zero `5.0 -> 3.0` seam artifacts)."""
    S = int(out_size)
    out = np.zeros((ARROW_IN_CH, S, S), dtype=np.uint8)
    h, w = ink_u8.shape
    half_c = (S * 0.5 - 0.5) * ft_per_px
    wpts = np.array([
        [wx - half_c, wy + half_c],
        [wx + half_c, wy + half_c],
        [wx - half_c, wy - half_c],
        [wx + half_c, wy - half_c],
    ], dtype=np.float64)
    ppts = np.asarray(tr.to_pixel(wpts), dtype=np.float64)
    if np.all(np.isfinite(ppts)):
        x0 = max(0, int(math.floor(float(ppts[:, 0].min()))) - 4)
        y0 = max(0, int(math.floor(float(ppts[:, 1].min()))) - 4)
        x1 = min(w, int(math.ceil(float(ppts[:, 0].max()))) + 5)
        y1 = min(h, int(math.ceil(float(ppts[:, 1].max()))) + 5)
        if x1 > x0 and y1 > y0:
            src3 = (ppts[:3] - np.array([x0, y0], dtype=np.float64)).astype(np.float32)
            dst3 = np.array([[0.0, 0.0], [S - 1.0, 0.0], [0.0, S - 1.0]], dtype=np.float32)
            M = cv2.getAffineTransform(src3, dst3)
            out[0] = cv2.warpAffine(ink_u8[y0:y1, x0:x1], M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            l_a = cv2.warpAffine(layers6_u8[y0:y1, x0:x1, :3], M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            l_b = cv2.warpAffine(layers6_u8[y0:y1, x0:x1, 3:6], M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            out[1:4] = np.transpose(l_a, (2, 0, 1))
            out[4:7] = np.transpose(l_b, (2, 0, 1))
    return out


def warp_arrow_batch(
    raw: torch.Tensor,
    angles_rad: torch.Tensor,
    scales: torch.Tensor,
    jx_ft: torch.Tensor,
    jy_ft: torch.Tensor,
    dx_ft: torch.Tensor | None = None,
    dy_ft: torch.Tensor | None = None,
    flip_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Vectorized affine crop `(B, C, R, R) -> (B, C, ARROW_IN_SIZE, ARROW_IN_SIZE)` at exact `3.0 ft/px` using
    `align_corners=False` pixel centers so world coordinates and `hm_u`/`hm_v` agree to `0.000 ft`."""
    B = raw.shape[0]
    dev, dt = raw.device, raw.dtype
    cos_t, sin_t = torch.cos(angles_rad), torch.sin(angles_rad)
    fx = torch.where(flip_x, -1.0, 1.0) if flip_x is not None else torch.ones(B, device=dev, dtype=dt)
    raw_half_ft = raw.shape[-1] * 0.5 * ARROW_FT_PER_PX
    lin = torch.linspace(-1.0 + 1.0 / ARROW_IN_SIZE, 1.0 - 1.0 / ARROW_IN_SIZE, ARROW_IN_SIZE, device=dev, dtype=dt)
    g_row, g_col = torch.meshgrid(lin, lin, indexing="ij")
    rx_p = (g_col.unsqueeze(0) * fx.view(B, 1, 1) * ARROW_HALF_FT) / scales.view(B, 1, 1)
    ry_p = -(g_row.unsqueeze(0) * ARROW_HALF_FT) / scales.view(B, 1, 1)
    rx = rx_p * cos_t.view(B, 1, 1) + ry_p * sin_t.view(B, 1, 1)
    ry = -rx_p * sin_t.view(B, 1, 1) + ry_p * cos_t.view(B, 1, 1)
    px_ft = rx + jx_ft.view(B, 1, 1)
    py_ft = ry + jy_ft.view(B, 1, 1)
    grid_s = torch.stack([px_ft / raw_half_ft, -py_ft / raw_half_ft], dim=-1)
    out = F.grid_sample(raw, grid_s, mode="bilinear", padding_mode="zeros", align_corners=False)
    uv = None
    if dx_ft is not None and dy_ft is not None:
        if dx_ft.ndim == 2:
            rx_v, ry_v = dx_ft - jx_ft.unsqueeze(1), dy_ft - jy_ft.unsqueeze(1)
            dx_p = scales.unsqueeze(1) * (rx_v * cos_t.unsqueeze(1) - ry_v * sin_t.unsqueeze(1)) * fx.unsqueeze(1)
            dy_p = scales.unsqueeze(1) * (rx_v * sin_t.unsqueeze(1) + ry_v * cos_t.unsqueeze(1))
        else:
            rx_v, ry_v = dx_ft - jx_ft, dy_ft - jy_ft
            dx_p = scales * (rx_v * cos_t - ry_v * sin_t) * fx
            dy_p = scales * (rx_v * sin_t + ry_v * cos_t)
        uv = torch.stack([dx_p / ARROW_HALF_FT, dy_p / ARROW_HALF_FT], dim=-1)
    return out, uv


def _find_code_txt_neighbors_3ft(code_txt_u8: np.ndarray, r_min_ft: float = 95.0, r_max_ft: float = 195.0) -> list[tuple[float, float]]:
    """Find centroids `(dx_ft, dy_ft)` of real off-center `InkNet` `code_txt` clusters (`95..195 ft` from center)
    so `REAL_HN` shifts land on genuine neighboring zoning codes identically across ALL map eras (1960..2000)
    with zero external `prints.parquet` box-size mismatch and 0.00% corner clipping at `ARROW_RAW_SIZE=544`."""
    H, W = code_txt_u8.shape
    half = (W - 1) * 0.5
    bw = (code_txt_u8 > 90).astype(np.uint8)
    if not bw.any():
        return []
    bw = cv2.dilate(bw, np.ones((5, 5), np.uint8))
    n_cc, _, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    anchors: list[tuple[float, float]] = []
    for ci in range(1, n_cc):
        if int(stats[ci, cv2.CC_STAT_AREA]) < 35:
            continue
        cx_ft = (float(cents[ci, 0]) - half) * ARROW_FT_PER_PX
        cy_ft = (half - float(cents[ci, 1])) * ARROW_FT_PER_PX
        r = math.hypot(cx_ft, cy_ft)
        if r_min_ft <= r <= r_max_ft:
            anchors.append((cx_ft, cy_ft))
    return anchors


def _build_arrow_dataset_7ch(
    meta_l: pd.DataFrame,
    dev: torch.device,
) -> np.ndarray:
    """Build single-warp `(N, 7, ARROW_RAW_SIZE, ARROW_RAW_SIZE)` uint8 ArrowNet v5 training crops directly from
    cached sheet `InkNet v5` layers (100% era-invariant across 1948..2000, zero external OBB mismatch)."""
    n = len(meta_l)
    crops7 = np.zeros((n, ARROW_IN_CH, ARROW_RAW_SIZE, ARROW_RAW_SIZE), dtype=np.uint8)
    if n == 0:
        return crops7

    ser_l = meta_l["series"].astype(str).to_numpy()
    sh_l = meta_l["sheet"].astype(str).to_numpy()
    wx_l = meta_l["wx"].to_numpy(dtype=np.float64)
    wy_l = meta_l["wy"].to_numpy(dtype=np.float64)

    for ser in sorted(set(ser_l.tolist())):
        ser_idx = np.flatnonzero(ser_l == ser)
        for sh in sorted(set(sh_l[ser_idx].tolist())):
            sub_idx = ser_idx[sh_l[ser_idx] == sh]
            ink_u8, _, tr = inknet_mod.load_ink_and_transform(ser, sh)
            fpp = inknet_mod.sheet_ft_per_px(tr, ink_u8.shape)
            layers6 = inknet_mod.load_or_predict_ink_layers_6ch(ser, sh, ink_u8, fpp, device=str(dev))
            for gi in sub_idx:
                crops7[int(gi)] = extract_arrow_crop_7ch(
                    ink_u8, layers6, tr, float(wx_l[gi]), float(wy_l[gi]), out_size=ARROW_RAW_SIZE,
                )
    return crops7


def _paint_synth_arrow_3ft(
    crop: np.ndarray,
    rng: np.random.Generator,
    *,
    distractor: bool = False,
    forced_ang: float | None = None,
) -> tuple[float, float, float, float, np.ndarray]:
    """Paint one realistic SF leader arrow onto `crop[0]` (`raw` at `3.0 ft/px`), returning
    `(tx_ft, ty_ft, owner_x_ft, owner_y_ft, arrow_mask_u8)` where `(owner_x_ft, owner_y_ft)` is the center
    of the arrow's owning label (`(0, 0)` for own arrows; off-center neighbor anchor for distractors).
    Strictly never modifies `crop[1:]` (InkNet channels refreshed live by `InkNet v5` before warp)."""
    C, H, W = crop.shape
    half = (W - 1) * 0.5
    ang0 = float(forced_ang) if forced_ang is not None else float(rng.uniform(0.0, 2.0 * math.pi))
    all_txt = np.maximum(crop[1], crop[2]) if C >= 7 else crop[1]
    zbd = crop[3] if C >= 7 else crop[2]
    owner_x, owner_y = 0.0, 0.0

    if distractor:
        chosen = False
        if rng.random() < 0.80:
            t_sub = all_txt[::4, ::4] > 120
            if t_sub.any():
                ty_i, tx_i = np.nonzero(t_sub)
                wx_t = (tx_i * 4.0 - half) * ARROW_FT_PER_PX
                wy_t = (half - ty_i * 4.0) * ARROW_FT_PER_PX
                rr_t = np.hypot(wx_t, wy_t)
                ok_t = (rr_t >= 125.0) & (rr_t <= 330.0)
                if ok_t.any():
                    k = int(rng.integers(int(ok_t.sum())))
                    owner_x, owner_y = float(wx_t[ok_t][k]), float(wy_t[ok_t][k])
                    r_tip = float(rng.uniform(50.0, 225.0))
                    a_tip = math.atan2(owner_y, owner_x) + float(rng.uniform(-0.95, 0.95))
                    tx, ty = r_tip * math.cos(a_tip), r_tip * math.sin(a_tip)
                    a_s = math.atan2(ty - owner_y, tx - owner_x)
                    sx, sy = owner_x + 16.0 * math.cos(a_s), owner_y + 16.0 * math.sin(a_s)
                    if math.hypot(tx - sx, ty - sy) >= 45.0:
                        chosen = True
        if not chosen:
            r_tip = float(rng.uniform(50.0, 225.0))
            tx, ty = r_tip * math.cos(ang0), r_tip * math.sin(ang0)
            a_tail = ang0 + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.35, 1.45))
            r_tail = float(rng.uniform(140.0, 325.0))
            owner_x, owner_y = r_tail * math.cos(a_tail), r_tail * math.sin(a_tail)
            if math.hypot(tx - owner_x, ty - owner_y) < 55.0:
                owner_x, owner_y = tx + 110.0 * math.cos(ang0), ty + 110.0 * math.sin(ang0)
            a_s = math.atan2(ty - owner_y, tx - owner_x)
            sx, sy = owner_x + 16.0 * math.cos(a_s), owner_y + 16.0 * math.sin(a_s)
    else:
        short_mode = rng.random() < 0.35
        chosen_wall = False
        if forced_ang is None and rng.random() < 0.60:
            z_sub = zbd[::4, ::4] > 140
            if z_sub.any():
                zy, zx = np.nonzero(z_sub)
                wx_z = (zx * 4.0 - half) * ARROW_FT_PER_PX
                wy_z = (half - zy * 4.0) * ARROW_FT_PER_PX
                rr_z = np.hypot(wx_z, wy_z)
                r_lo, r_hi = (28.0, 90.0) if short_mode else (45.0, 220.0)
                ok = (rr_z >= r_lo) & (rr_z <= r_hi)
                if ok.any():
                    k = int(rng.integers(int(ok.sum())))
                    w_x, w_y = float(wx_z[ok][k]), float(wy_z[ok][k])
                    ang0 = math.atan2(w_y, w_x)
                    r_w = max(math.hypot(w_x, w_y), 1.0)
                    r_s = float(rng.uniform(14.0, min(85.0, max(18.0, r_w - 14.0))))
                    sx, sy = r_s * math.cos(ang0), r_s * math.sin(ang0)
                    r_add = float(rng.uniform(16.0, 48.0)) if short_mode else float(rng.uniform(25.0, 95.0))
                    r_t = min(335.0, max(38.0, r_w + r_add))
                    ang_t = ang0 + float(rng.uniform(-0.35, 0.35))
                    tx, ty = r_t * math.cos(ang_t), r_t * math.sin(ang_t)
                    chosen_wall = True
        if not chosen_wall:
            if short_mode:
                r_s = float(rng.uniform(14.0, 42.0))
                r_t = float(rng.uniform(max(r_s + 26.0, 42.0), 110.0))
            else:
                r_s = float(rng.uniform(22.0, 95.0))
                r_t = float(rng.uniform(max(r_s + 42.0, 95.0), 335.0))
            sx, sy = r_s * math.cos(ang0), r_s * math.sin(ang0)
            ang_t = ang0 + float(rng.uniform(-0.55, 0.55))
            tx, ty = r_t * math.cos(ang_t), r_t * math.sin(ang_t)

    dx, dy = tx - sx, ty - sy
    chord = max(math.hypot(dx, dy), 1e-3)
    ux, uy = dx / chord, dy / chord
    nx, ny = -uy, ux

    u_shape = float(rng.random())
    if u_shape < 0.30:
        pts_w = np.array([[sx, sy], [tx, ty]], dtype=np.float64)
        tan_x, tan_y = ux, uy
    elif u_shape < 0.85:
        b_lo = min(10.0, 0.25 * chord)
        b_hi = max(b_lo + 2.0, min(90.0, 0.70 * chord))
        bend = float(rng.choice([-1.0, 1.0]) * rng.uniform(b_lo, b_hi))
        t_mid = float(rng.uniform(0.30, 0.70))
        mx, my = sx + t_mid * dx + bend * nx, sy + t_mid * dy + bend * ny
        ts = np.linspace(0.0, 1.0, 20, dtype=np.float64)[:, None]
        pts_w = ((1.0 - ts) ** 2) * np.array([sx, sy]) + 2.0 * (1.0 - ts) * ts * np.array([mx, my]) + (ts ** 2) * np.array([tx, ty])
        tv_x, tv_y = tx - mx, ty - my
        tv_n = max(math.hypot(tv_x, tv_y), 1e-3)
        tan_x, tan_y = tv_x / tv_n, tv_y / tv_n
    else:
        b_lo = min(12.0, 0.25 * chord)
        b_hi = max(b_lo + 2.0, min(75.0, 0.55 * chord))
        bend = float(rng.choice([-1.0, 1.0]) * rng.uniform(b_lo, b_hi))
        t_mid = float(rng.uniform(0.35, 0.70))
        mx, my = sx + t_mid * dx + bend * nx, sy + t_mid * dy + bend * ny
        pts_w = np.array([[sx, sy], [mx, my], [tx, ty]], dtype=np.float64)
        tv_x, tv_y = tx - mx, ty - my
        tv_n = max(math.hypot(tv_x, tv_y), 1e-3)
        tan_x, tan_y = tv_x / tv_n, tv_y / tv_n

    tn_x, tn_y = -tan_y, tan_x
    shaft_ft = float(rng.uniform(4.0, 10.5))
    u_tip = float(rng.random())
    tip_kind = "dot" if u_tip < 0.62 else ("tri" if u_tip < 0.86 else "v")
    dot_r_ft = float(rng.uniform(8.0, 15.5))
    head_l_ft = float(rng.uniform(17.0, 32.0))
    head_w_ft = float(rng.uniform(7.5, 13.0))
    ink_val = int(rng.integers(185, 256))

    shaft_m = np.zeros((H, W), dtype=np.uint8)
    tip_m = np.zeros((H, W), dtype=np.uint8)
    px_pts = np.stack([half + pts_w[:, 0] / ARROW_FT_PER_PX, half - pts_w[:, 1] / ARROW_FT_PER_PX], axis=-1)
    thick_px = max(1, int(round(shaft_ft / ARROW_FT_PER_PX)))
    ltype = cv2.LINE_8 if rng.random() < 0.45 else cv2.LINE_AA
    cv2.polylines(shaft_m, [np.rint(px_pts).astype(np.int32)], False, ink_val, thickness=thick_px, lineType=ltype)

    tc = int(round(half + tx / ARROW_FT_PER_PX))
    tr = int(round(half - ty / ARROW_FT_PER_PX))
    if tip_kind == "dot":
        cv2.circle(tip_m, (tc, tr), max(2, int(round(dot_r_ft / ARROW_FT_PER_PX))), ink_val, thickness=-1, lineType=ltype)
    elif tip_kind == "tri":
        b1 = (tx - head_l_ft * tan_x + head_w_ft * tn_x, ty - head_l_ft * tan_y + head_w_ft * tn_y)
        b2 = (tx - head_l_ft * tan_x - head_w_ft * tn_x, ty - head_l_ft * tan_y - head_w_ft * tn_y)
        tri = np.array([
            [half + tx / ARROW_FT_PER_PX, half - ty / ARROW_FT_PER_PX],
            [half + b1[0] / ARROW_FT_PER_PX, half - b1[1] / ARROW_FT_PER_PX],
            [half + b2[0] / ARROW_FT_PER_PX, half - b2[1] / ARROW_FT_PER_PX],
        ], dtype=np.float64)
        cv2.fillConvexPoly(tip_m, np.rint(tri).astype(np.int32), ink_val, lineType=ltype)
    else:
        b1 = (tx - head_l_ft * tan_x + head_w_ft * tn_x, ty - head_l_ft * tan_y + head_w_ft * tn_y)
        b2 = (tx - head_l_ft * tan_x - head_w_ft * tn_x, ty - head_l_ft * tan_y - head_w_ft * tn_y)
        cv2.line(tip_m, (tc, tr), (int(round(half + b1[0] / ARROW_FT_PER_PX)), int(round(half - b1[1] / ARROW_FT_PER_PX))), ink_val, thickness=thick_px, lineType=ltype)
        cv2.line(tip_m, (tc, tr), (int(round(half + b2[0] / ARROW_FT_PER_PX)), int(round(half - b2[1] / ARROW_FT_PER_PX))), ink_val, thickness=thick_px, lineType=ltype)

    full_m = np.maximum(shaft_m, tip_m)
    if rng.random() < 0.35:
        full_m = cv2.GaussianBlur(full_m, (3, 3), sigmaX=float(rng.uniform(0.3, 0.7)))
    crop[0] = np.maximum(crop[0], full_m)
    return float(tx), float(ty), float(owner_x), float(owner_y), full_m


def _paint_synth_dual_arrow_3ft(
    crop: np.ndarray,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, np.ndarray]:
    """Paint TWO distinct flanking SF leader arrows (`>= 55 ft` tip separation) starting from the centered label,
    returning `(tx1, ty1, tx2, ty2, union_mask_u8)` for dual-arrow multi-peak training."""
    ang1 = float(rng.uniform(0.0, 2.0 * math.pi))
    tx1, ty1, _, _, m1 = _paint_synth_arrow_3ft(crop, rng, distractor=False, forced_ang=ang1)
    best = None
    for _ in range(6):
        ang2 = ang1 + float(rng.choice([-1.0, 1.0]) * rng.uniform(1.55, math.pi))
        c2 = crop.copy()
        tx2, ty2, _, _, m2 = _paint_synth_arrow_3ft(c2, rng, distractor=False, forced_ang=ang2)
        best = (c2, tx2, ty2, m2)
        if math.hypot(tx1 - tx2, ty1 - ty2) >= 55.0:
            break
    assert best is not None
    c2, tx2, ty2, m2 = best
    crop[0] = c2[0]
    return tx1, ty1, tx2, ty2, np.maximum(m1, m2)


def _dedupe_shared_arrow_tips(
    wx: np.ndarray,
    wy: np.ndarray,
    p_ldr: np.ndarray,
    aft: np.ndarray,
    keep: np.ndarray | None = None,
    radius_ft: float = ARROW_TIP_DEDUPE_FT,
) -> np.ndarray:
    """Enforce one-owner-per-physical-tip on a sheet (supports both 1-tip `p_ldr (N,), aft (N, 2)` and
    multi-tip `p_ldr (N, K), aft (N, K, 2)`): if two kept tips claim the exact same arrow dot (`<= radius_ft`
    apart) and the stronger owner is above `LEADER_PROB_MIN`, suppress the weaker duplicate tip cleanly to `0.0`."""
    is_1d = p_ldr.ndim == 1
    p_arr = p_ldr[:, None].astype(np.float32, copy=True) if is_1d else p_ldr.astype(np.float32, copy=True)
    a_arr = aft[:, None, :] if is_1d else aft
    n, K = p_arr.shape
    if n == 0 or n * K < 2:
        return p_arr[:, 0] if is_1d else p_arr
    k_mask = keep.astype(bool) if keep is not None else np.ones(n, dtype=bool)
    entries: list[tuple[float, int, int, float, float]] = []
    for i in range(n):
        if not k_mask[i] or not (np.isfinite(wx[i]) and np.isfinite(wy[i])):
            continue
        for k in range(K):
            pk = float(p_arr[i, k])
            if pk > 0.0 and np.isfinite(a_arr[i, k, 0]) and np.isfinite(a_arr[i, k, 1]):
                entries.append((pk, i, k, float(wx[i] + a_arr[i, k, 0]), float(wy[i] + a_arr[i, k, 1])))
    if len(entries) < 2:
        return p_arr[:, 0] if is_1d else p_arr
    entries.sort(key=lambda e: -e[0])
    claimed: list[tuple[float, float]] = []
    r2 = float(radius_ft * radius_ft)
    for pk, i, k, tx_i, ty_i in entries:
        if any((tx_i - cx) ** 2 + (ty_i - cy) ** 2 <= r2 for cx, cy in claimed):
            p_arr[i, k] = 0.0
        elif pk >= labels.LEADER_PROB_MIN:
            claimed.append((tx_i, ty_i))
    return p_arr[:, 0] if is_1d else p_arr


def _promote_active_arrow_tips(
    tips_p: np.ndarray,
    tips_ft: np.ndarray,
    prob_min: float = labels.LEADER_PROB_MIN,
) -> tuple[np.ndarray, np.ndarray]:
    """Promote surviving active tips (`>= prob_min`) descending by calibrated probability ahead of suppressed or
    inactive slots, while preserving slot-0 `own_tip` ordering on sub-threshold negatives (no max-of-K inflation)."""
    p_out = np.asarray(tips_p).copy()
    ft_out = np.asarray(tips_ft).copy()
    if len(p_out) == 0:
        return p_out, ft_out
    K = p_out.shape[1]
    for i in range(len(p_out)):
        act_k = sorted([k for k in range(K) if float(p_out[i, k]) >= prob_min], key=lambda k: -float(p_out[i, k]))
        if act_k:
            ord_i = act_k + [k for k in range(K) if k not in act_k]
            p_out[i] = p_out[i, ord_i]
            ft_out[i] = ft_out[i, ord_i]
    return p_out, ft_out


def _rot90_uv(uv: torch.Tensor, k_rot: int) -> torch.Tensor:
    """Exact 90-deg CCW rotation (`k_rot mod 4`) in `(u=east, v=north)` normalized coordinates matching `warp_arrow_batch`."""
    k = k_rot % 4
    if k == 0:
        return uv
    u, v = uv[..., 0], uv[..., 1]
    if k == 1:
        return torch.stack([-v, u], dim=-1)
    if k == 2:
        return torch.stack([-u, -v], dim=-1)
    return torch.stack([v, -u], dim=-1)


@torch.no_grad()
def _infer_arrow_tta4(
    arrow_net: ArrowNet,
    crops_u8: np.ndarray,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 4-way (`0/90/180/270 deg`) TTA for `ArrowNet v5` over `(N, 7, H, W)` uint8 crops.
    Returns `(tip_logits [N, K], tips_ft [N, K, 2], traced_src_ft [N, K, 2])` ordered descending by
    TTA-averaged `own_tip_logit` peak strength (never re-sorted by verifier max-of-K on negatives)."""
    N = len(crops_u8)
    K = ARROW_MAX_TIPS
    if N == 0:
        return (
            np.empty((0, K), dtype=np.float64),
            np.empty((0, K, 2), dtype=np.float64),
            np.empty((0, K, 2), dtype=np.float64),
        )
    z_out = np.empty((N, K), dtype=np.float64)
    tips_out = np.empty((N, K, 2), dtype=np.float64)
    src_out = np.empty((N, K, 2), dtype=np.float64)
    temp = arrow_net.peak_temp()
    for s_i in range(0, N, 32):
        sl = slice(s_i, min(s_i + 32, N))
        B_v = sl.stop - sl.start
        raw_t = torch.from_numpy(crops_u8[sl]).to(dev, dtype=torch.float32).mul_(1.0 / 255.0)
        z0, s1 = torch.zeros(B_v, device=dev), torch.ones(B_v, device=dev)
        hm_acc = torch.zeros((B_v, ARROW_HM_SIZE, ARROW_HM_SIZE), device=dev)
        cached = []
        for k_rot in range(4):
            kr = math.radians(k_rot * 90.0)
            xv, _ = warp_arrow_batch(raw_t, torch.full((B_v,), kr, device=dev), s1, z0, z0)
            h_k, b_k, own_k, any_k, soff_k = arrow_net.forward_dense(xv)
            ct_k = F.avg_pool2d(xv[:, 1:2], ARROW_HM_STRIDE)
            hm_acc += torch.rot90(own_k, k=-k_rot, dims=(1, 2))
            cached.append((k_rot, h_k, b_k, own_k, any_k, soff_k, ct_k))
        tips_uv, _ = decode_multi_tip_uvs(hm_acc * 0.25, max_tips=K, temp=temp)
        logits_acc = torch.zeros((B_v, K), device=dev)
        src_acc = torch.zeros((B_v, K, 2), device=dev)
        for k_rot, h_k, b_k, own_k, any_k, soff_k, ct_k in cached:
            uv_k = _rot90_uv(tips_uv, k_rot)
            own_l_k, src_k = arrow_net.score_candidate_tips(h_k, b_k, own_k, any_k, soff_k, ct_k, uv_k)
            logits_acc += own_l_k
            src_acc += _rot90_uv(src_k, -k_rot)
        z_out[sl] = (logits_acc * 0.25).cpu().numpy().astype(np.float64)
        tips_out[sl] = (tips_uv * ARROW_HALF_FT).cpu().numpy().astype(np.float64)
        src_out[sl] = ((src_acc * 0.25) * ARROW_HALF_FT).cpu().numpy().astype(np.float64)
    return z_out, tips_out, src_out


def _train_one_arrow_fold(
    arrow: ArrowNet,
    crops_in: np.ndarray,
    has_leader: np.ndarray,
    has_vec: np.ndarray,
    is_height: np.ndarray,
    dx_arr: np.ndarray,
    dy_arr: np.ndarray,
    is_train: np.ndarray,
    *,
    dev: torch.device,
    steps: int,
    rng: np.random.Generator,
    ink_net: nn.Module | None = None,
    is_digital_2000: np.ndarray | None = None,
) -> None:
    """Train one unified per-tip 7-ch `ArrowNet v5` fold on era-invariant single-warp cached `InkNet v5` features:
    - joint `(is_height, is_digital_2000)` domain stratification (zero 2000-digital shortcut),
    - real unedited `code_txt`-anchored neighbor shifts for `REAL_HN` (zero pasted fonts, 0.00% corner clipping),
    - continuous-ink `InkNet v5` live refresh on `SYNTH_POS`/`SYNTH_HN`,
    - batch-balanced shared per-tip `tip_verifier` mined on GT + distractor + hard-negative `3x3` local-max peaks
      (strictly detached `source_off` & heatmaps),
    - equal unit-scale task losses (`loss_ver + loss_own_tip + loss_any_tip + loss_src + loss_temp`, zero magic multipliers)
      with CosineAnnealingLR + EMA weights."""
    in_ch = crops_in.shape[1]
    if in_ch != ARROW_IN_CH:
        raise ValueError(f"ArrowNet v5 requires ARROW_IN_CH={ARROW_IN_CH} channels, got {in_ch}")
    if ink_net is None:
        raise ValueError("ink_net is required for 7-ch ArrowNet v5 training (live InkNet v5 refresh on synthetic arrows)")

    pool_neg = np.flatnonzero(is_train & (has_leader == 0))
    pool_pos = np.flatnonzero(is_train & has_vec)
    if not (len(pool_neg) and len(pool_pos)):
        return

    dig = is_digital_2000 if is_digital_2000 is not None else np.zeros(len(has_leader), dtype=bool)
    # 4 joint domain strata: `dom = 2 * is_height + is_digital_2000`
    dom_arr = is_height.astype(np.int64) * 2 + dig.astype(np.int64)
    neg_by_dom = {d: pool_neg[dom_arr[pool_neg] == d] for d in range(4)}
    pos_by_dom = {d: pool_pos[dom_arr[pool_pos] == d] for d in range(4)}
    neg_dom_p = np.array([len(neg_by_dom[d]) / max(len(pool_neg), 1) for d in range(4)], dtype=np.float64)
    pos_dom_p = np.array([len(pos_by_dom[d]) / max(len(pool_pos), 1) for d in range(4)], dtype=np.float64)
    eff_neg_p = (neg_dom_p * (ARROW_BATCH_CLEAN_NEG + ARROW_BATCH_SYNTH_HN) + pos_dom_p * ARROW_BATCH_REAL_HN) / ARROW_BATCH_NEG
    raw_syn_p = np.maximum(0.0, (eff_neg_p * ARROW_BATCH_POS - pos_dom_p * ARROW_BATCH_REAL_POS) / max(ARROW_BATCH_SYNTH_POS, 1))
    avail_neg = np.array([1.0 if len(neg_by_dom[d]) > 0 else 0.0 for d in range(4)], dtype=np.float64)
    syn_dom_p = raw_syn_p * avail_neg
    syn_dom_p = (syn_dom_p / syn_dom_p.sum()) if syn_dom_p.sum() > 1e-6 else (neg_dom_p / max(neg_dom_p.sum(), 1e-6))

    # Pre-index real off-center `code_txt` neighbor centroids (`95..195 ft` from center and `>= 60 ft` from tip)
    # Bounded to `r <= 195 ft` (+`<= 8 ft` jitter => `<= 203 ft`), guaranteeing 0.00% corner clipping at `ARROW_RAW_SIZE=544`.
    pos_real_nbrs: dict[int, list[tuple[float, float]]] = {}
    for gi in pool_pos:
        tx_i, ty_i = float(dx_arr[gi]), float(dy_arr[gi])
        cands = [
            a for a in _find_code_txt_neighbors_3ft(crops_in[int(gi), 1])
            if math.hypot(a[0] - tx_i, a[1] - ty_i) >= 60.0
        ]
        if cands:
            pos_real_nbrs[int(gi)] = cands
    pool_pos_with_nbr = np.array(sorted(pos_real_nbrs.keys()), dtype=np.int64)

    ema_state = {k: v.detach().clone() for k, v in arrow.state_dict().items()}
    opt = torch.optim.AdamW(arrow.parameters(), lr=1.5e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=3e-5)
    hu, hv = arrow.hm_u.unsqueeze(0), arrow.hm_v.unsqueeze(0)
    sigma_uv = 22.0 / ARROW_HALF_FT
    ink_net.eval()
    arrow.train()

    def _sample_by_dom(by_dom: dict[int, np.ndarray], probs: np.ndarray, k_n: int, fallback: np.ndarray) -> np.ndarray:
        doms = rng.choice(4, size=k_n, p=probs)
        out = np.empty(k_n, dtype=np.int64)
        for i_s, d_s in enumerate(doms):
            arr_d = by_dom[int(d_s)]
            out[i_s] = int(arr_d[int(rng.integers(len(arr_d)))]) if len(arr_d) else int(fallback[int(rng.integers(len(fallback)))])
        return out

    def _make_batch():
        clean_i = rng.choice(pool_neg, size=ARROW_BATCH_CLEAN_NEG, replace=True)
        syn_hn_i = rng.choice(pool_neg, size=ARROW_BATCH_SYNTH_HN, replace=True)
        rhn_pool = pool_pos_with_nbr if len(pool_pos_with_nbr) >= 4 else pool_pos
        real_hn_i = rng.choice(rhn_pool, size=ARROW_BATCH_REAL_HN, replace=True)
        syn_p_i = _sample_by_dom(neg_by_dom, syn_dom_p, ARROW_BATCH_SYNTH_POS, pool_neg)
        real_p_i = rng.choice(pool_pos, size=ARROW_BATCH_REAL_POS, replace=True)

        idx_all = np.concatenate([clean_i, syn_hn_i, real_hn_i, syn_p_i, real_p_i])
        b_crops = crops_in[idx_all].copy()
        B = len(b_crops)
        y_ldr = np.zeros(B, dtype=np.float32)
        has_any = np.zeros(B, dtype=bool)
        has_tip2 = np.zeros(B, dtype=bool)
        needs_live_ink = np.zeros(B, dtype=bool)
        tip1_x = np.zeros(B, dtype=np.float32)
        tip1_y = np.zeros(B, dtype=np.float32)
        src1_x = np.zeros(B, dtype=np.float32)
        src1_y = np.zeros(B, dtype=np.float32)
        tip2_x = np.zeros(B, dtype=np.float32)
        tip2_y = np.zeros(B, dtype=np.float32)
        jx = rng.uniform(-16.0, 16.0, size=B).astype(np.float32)
        jy = rng.uniform(-16.0, 16.0, size=B).astype(np.float32)

        for k in range(ARROW_BATCH_SYNTH_HN):
            j = ARROW_BATCH_CLEAN_NEG + k
            tx, ty, ox, oy, _ = _paint_synth_arrow_3ft(b_crops[j], rng, distractor=True)
            has_any[j] = True
            needs_live_ink[j] = True
            tip1_x[j], tip1_y[j], src1_x[j], src1_y[j] = tx, ty, ox, oy

        for k in range(ARROW_BATCH_REAL_HN):
            j = ARROW_BATCH_CLEAN_NEG + ARROW_BATCH_SYNTH_HN + k
            gi = int(real_hn_i[k])
            tx, ty = float(dx_arr[gi]), float(dy_arr[gi])
            cands = pos_real_nbrs.get(gi, [])
            if cands:
                nx_b, ny_b = cands[int(rng.integers(len(cands)))]
                cx_j = nx_b + float(rng.uniform(-8.0, 8.0))
                cy_j = ny_b + float(rng.uniform(-8.0, 8.0))
                r_j = math.hypot(cx_j, cy_j)
                if r_j > 205.0:
                    cx_j *= 205.0 / r_j
                    cy_j *= 205.0 / r_j
                jx[j], jy[j] = cx_j, cy_j
            else:
                ang_t = math.atan2(ty, tx) + float(rng.choice([-1.0, 1.0]) * 1.57)
                jx[j], jy[j] = float(145.0 * math.cos(ang_t)), float(145.0 * math.sin(ang_t))
            has_any[j] = True
            tip1_x[j], tip1_y[j], src1_x[j], src1_y[j] = tx, ty, 0.0, 0.0

        for k in range(ARROW_BATCH_SYNTH_POS):
            j = ARROW_BATCH_NEG + k
            needs_live_ink[j] = True
            y_ldr[j] = 1.0
            has_any[j] = True
            src1_x[j], src1_y[j] = 0.0, 0.0
            if rng.random() < 0.25:
                tx1, ty1, tx2, ty2, _ = _paint_synth_dual_arrow_3ft(b_crops[j], rng)
                tip1_x[j], tip1_y[j] = tx1, ty1
                tip2_x[j], tip2_y[j] = tx2, ty2
                has_tip2[j] = True
            else:
                tx, ty, _, _, _ = _paint_synth_arrow_3ft(b_crops[j], rng, distractor=False)
                tip1_x[j], tip1_y[j] = tx, ty

        sr = ARROW_BATCH_NEG + ARROW_BATCH_SYNTH_POS
        y_ldr[sr:] = 1.0
        has_any[sr:] = True
        tip1_x[sr:] = np.nan_to_num(dx_arr[real_p_i], nan=0.0)
        tip1_y[sr:] = np.nan_to_num(dy_arr[real_p_i], nan=0.0)
        src1_x[sr:] = 0.0
        src1_y[sr:] = 0.0

        ang = np.deg2rad(rng.uniform(-180.0, 180.0, size=B).astype(np.float32))
        scl = rng.uniform(0.84, 1.18, size=B).astype(np.float32)
        rhn_s = ARROW_BATCH_CLEAN_NEG + ARROW_BATCH_SYNTH_HN
        scl[rhn_s : rhn_s + ARROW_BATCH_REAL_HN] = rng.uniform(0.92, 1.18, size=ARROW_BATCH_REAL_HN).astype(np.float32)
        flp = rng.random(B) < 0.5
        pts_x = np.stack([tip1_x, src1_x, tip2_x], 1)
        pts_y = np.stack([tip1_y, src1_y, tip2_y], 1)
        return b_crops, y_ldr, has_any, has_tip2, needs_live_ink, pts_x, pts_y, ang, scl, jx, jy, flp

    import queue
    import threading

    q: queue.Queue = queue.Queue(maxsize=2)
    stop_ev = threading.Event()
    worker_err: list[BaseException] = []

    def _producer() -> None:
        try:
            for _ in range(steps):
                if stop_ev.is_set():
                    break
                item = _make_batch()
                while not stop_ev.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:  # pragma: no cover
            worker_err.append(exc)
        finally:
            while not stop_ev.is_set():
                try:
                    q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    prod_th = threading.Thread(target=_producer, daemon=True)
    prod_th.start()
    min_neg_sep_uv = 60.0 / ARROW_HALF_FT
    try:
        for step in range(steps):
            batch = q.get()
            if batch is None:
                if worker_err:
                    raise worker_err[0]
                break
            b_crops, y_ldr, has_any, has_tip2, needs_live_ink, pts_x, pts_y, ang, scl, jx, jy, flp = batch

            pack_t = torch.from_numpy(b_crops).to(dev, dtype=torch.float32).mul_(1.0 / 255.0)
            if needs_live_ink.any():
                live_idx_np = np.flatnonzero(needs_live_ink)
                live_idx = torch.from_numpy(live_idx_np).to(dev, dtype=torch.long)
                with torch.no_grad():
                    syn_raw = pack_t[live_idx, 0:1]
                    syn_ink = torch.from_numpy((b_crops[live_idx_np, 0:1] > inknet_mod.INKNET_PAPER_CUTOFF).astype(np.float32)).to(dev)
                    syn_pr = torch.sigmoid(ink_net(syn_raw))[:, :6]
                    pack_t[live_idx, 1:7] = torch.round(syn_pr * 255.0).mul_(1.0 / 255.0) * syn_ink

            x_in, pts_uv = warp_arrow_batch(
                pack_t,
                torch.from_numpy(ang).to(dev),
                torch.from_numpy(scl).to(dev),
                torch.from_numpy(jx).to(dev),
                torch.from_numpy(jy).to(dev),
                torch.from_numpy(pts_x).to(dev),
                torch.from_numpy(pts_y).to(dev),
                flip_x=torch.from_numpy(flp).to(dev),
            )
            tip1_uv, src1_uv, tip2_uv = pts_uv[:, 0], pts_uv[:, 1], pts_uv[:, 2]

            h_feat, b_feat, tip_log, any_log, soff = arrow.forward_dense(x_in)
            ct_hm = F.avg_pool2d(x_in[:, 1:2], ARROW_HM_STRIDE)
            y_ldr_t = torch.from_numpy(y_ldr).to(dev)
            has_any_t = torch.from_numpy(has_any).to(dev)
            has_tip2_t = torch.from_numpy(has_tip2).to(dev)
            tip1_in = tip1_uv.abs().amax(dim=-1) < 0.95
            tip2_in = has_tip2_t & (tip2_uv.abs().amax(dim=-1) < 0.95)
            valid_pos = (y_ldr_t > 0.5) & (tip1_in | tip2_in)
            valid_cls = (y_ldr_t < 0.5) | valid_pos

            # 1. Own-tip heatmap loss
            gt_own = torch.zeros_like(tip_log)
            pk_own = torch.zeros_like(tip_log)
            vp1 = (y_ldr_t > 0.5) & tip1_in
            if vp1.any():
                d2 = (hu - tip1_uv[vp1, 0].view(-1, 1, 1)) ** 2 + (hv - tip1_uv[vp1, 1].view(-1, 1, 1)) ** 2
                gt_own[vp1] = torch.exp(-d2 / (2.0 * sigma_uv ** 2))
                flat_p = d2.flatten(1).argmin(dim=1)
                vp_idx = torch.nonzero(vp1, as_tuple=False).squeeze(1)
                gt_own[vp_idx, flat_p // ARROW_HM_SIZE, flat_p % ARROW_HM_SIZE] = 1.0
                pk_own[vp_idx, flat_p // ARROW_HM_SIZE, flat_p % ARROW_HM_SIZE] = 1.0
            vp2 = (y_ldr_t > 0.5) & tip2_in
            if vp2.any():
                d2_2 = (hu - tip2_uv[vp2, 0].view(-1, 1, 1)) ** 2 + (hv - tip2_uv[vp2, 1].view(-1, 1, 1)) ** 2
                gt_own[vp2] = torch.maximum(gt_own[vp2], torch.exp(-d2_2 / (2.0 * sigma_uv ** 2)))
                fp2 = d2_2.flatten(1).argmin(dim=1)
                vp2_idx = torch.nonzero(vp2, as_tuple=False).squeeze(1)
                gt_own[vp2_idx, fp2 // ARROW_HM_SIZE, fp2 % ARROW_HM_SIZE] = 1.0
                pk_own[vp2_idx, fp2 // ARROW_HM_SIZE, fp2 % ARROW_HM_SIZE] = 1.0
            loss_own_tip = centernet_focal_loss(tip_log[valid_cls], gt_own[valid_cls], pk_own[valid_cls])

            # 2. Any-tip heatmap + consistent label-center source_off loss (ALL arrows, own & neighbor!)
            gt_any = torch.zeros_like(any_log)
            pk_any = torch.zeros_like(any_log)
            loss_src_sum = torch.tensor(0.0, device=dev)
            w_src_sum = torch.tensor(0.0, device=dev)
            va1 = has_any_t & tip1_in
            if va1.any():
                d2a = (hu - tip1_uv[va1, 0].view(-1, 1, 1)) ** 2 + (hv - tip1_uv[va1, 1].view(-1, 1, 1)) ** 2
                gt_any[va1] = torch.exp(-d2a / (2.0 * sigma_uv ** 2))
                fpa = d2a.flatten(1).argmin(dim=1)
                via = torch.nonzero(va1, as_tuple=False).squeeze(1)
                gt_any[via, fpa // ARROW_HM_SIZE, fpa % ARROW_HM_SIZE] = 1.0
                pk_any[via, fpa // ARROW_HM_SIZE, fpa % ARROW_HM_SIZE] = 1.0
                w_off = torch.exp(-d2a / (2.0 * (sigma_uv * 0.75) ** 2))
                tgt_du = src1_uv[va1, 0].view(-1, 1, 1) - hu
                tgt_dv = src1_uv[va1, 1].view(-1, 1, 1) - hv
                loss_src_sum = loss_src_sum + (
                    (F.smooth_l1_loss(soff[via, 0], tgt_du, beta=0.1, reduction="none")
                     + F.smooth_l1_loss(soff[via, 1], tgt_dv, beta=0.1, reduction="none")) * w_off
                ).sum()
                w_src_sum = w_src_sum + w_off.sum()
            if vp2.any():
                d2a2 = (hu - tip2_uv[vp2, 0].view(-1, 1, 1)) ** 2 + (hv - tip2_uv[vp2, 1].view(-1, 1, 1)) ** 2
                gt_any[vp2] = torch.maximum(gt_any[vp2], torch.exp(-d2a2 / (2.0 * sigma_uv ** 2)))
                fpa2 = d2a2.flatten(1).argmin(dim=1)
                via2 = torch.nonzero(vp2, as_tuple=False).squeeze(1)
                gt_any[via2, fpa2 // ARROW_HM_SIZE, fpa2 % ARROW_HM_SIZE] = 1.0
                pk_any[via2, fpa2 // ARROW_HM_SIZE, fpa2 % ARROW_HM_SIZE] = 1.0
                w_off2 = torch.exp(-d2a2 / (2.0 * (sigma_uv * 0.75) ** 2))
                tgt_du2 = src1_uv[vp2, 0].view(-1, 1, 1) - hu
                tgt_dv2 = src1_uv[vp2, 1].view(-1, 1, 1) - hv
                loss_src_sum = loss_src_sum + (
                    (F.smooth_l1_loss(soff[via2, 0], tgt_du2, beta=0.1, reduction="none")
                     + F.smooth_l1_loss(soff[via2, 1], tgt_dv2, beta=0.1, reduction="none")) * w_off2
                ).sum()
                w_src_sum = w_src_sum + w_off2.sum()
            loss_src = loss_src_sum / w_src_sum.clamp_min(1.0)
            loss_any_tip = centernet_focal_loss(any_log[valid_cls], gt_any[valid_cls], pk_any[valid_cls])

            # 3. Shared per-tip `tip_verifier` mined on `M = 4` candidates/sample (per-image joint log-likelihood)!
            B_t = x_in.shape[0]
            with torch.no_grad():
                own_masked = tip_log.detach().clone()
                any_masked = any_log.detach().clone()
                if va1.any():
                    m1 = ((hu - tip1_uv[va1, 0].view(-1, 1, 1)) ** 2 + (hv - tip1_uv[va1, 1].view(-1, 1, 1)) ** 2) < (min_neg_sep_uv ** 2)
                    own_masked[va1] = own_masked[va1].masked_fill(m1, -1e4)
                    any_masked[va1] = any_masked[va1].masked_fill(m1, -1e4)
                if vp2.any():
                    m2 = ((hu - tip2_uv[vp2, 0].view(-1, 1, 1)) ** 2 + (hv - tip2_uv[vp2, 1].view(-1, 1, 1)) ** 2) < (min_neg_sep_uv ** 2)
                    own_masked[vp2] = own_masked[vp2].masked_fill(m2, -1e4)
                    any_masked[vp2] = any_masked[vp2].masked_fill(m2, -1e4)
                hn_own_uv, _ = decode_multi_tip_uvs(own_masked, max_tips=3, temp=arrow.peak_temp().detach())
                hn_any_uv, _ = decode_multi_tip_uvs(any_masked, max_tips=1, temp=arrow.peak_temp().detach())
                jit = (torch.rand((B_t, 2, 2), device=dev) * 2.0 - 1.0) * 0.02

                cand_uv = torch.zeros((B_t, 4, 2), device=dev)
                cand_y = torch.zeros((B_t, 4), device=dev)
                cand_valid = valid_cls.unsqueeze(1).expand(B_t, 4).clone()

                slot0_uv = hn_own_uv[:, 0].clone()
                slot0_y = torch.zeros(B_t, device=dev)
                if va1.any():
                    slot0_uv[va1] = (tip1_uv[va1] + jit[va1, 0]).clamp(-0.98, 0.98)
                if vp1.any():
                    slot0_y[vp1] = 1.0
                cand_uv[:, 0] = slot0_uv
                cand_y[:, 0] = slot0_y

                slot1_uv = torch.where(va1.unsqueeze(1), hn_own_uv[:, 0], hn_own_uv[:, 1])
                slot1_y = torch.zeros(B_t, device=dev)
                if vp2.any():
                    slot1_uv[vp2] = (tip2_uv[vp2] + jit[vp2, 1]).clamp(-0.98, 0.98)
                    slot1_y[vp2] = 1.0
                cand_uv[:, 1] = slot1_uv
                cand_y[:, 1] = slot1_y

                cand_uv[:, 2] = torch.where(
                    (va1 & vp2).unsqueeze(1),
                    hn_own_uv[:, 0],
                    torch.where((va1 | vp2).unsqueeze(1), hn_own_uv[:, 1], hn_own_uv[:, 2]),
                )
                cand_uv[:, 3] = hn_any_uv[:, 0]

            ver_logits, _ = arrow.score_candidate_tips(h_feat, b_feat, tip_log, any_log, soff, ct_hm, cand_uv)
            # Exact per-image joint log-likelihood over the M=4 candidate tips (proper scoring rule: sums over candidates
            # per image and averages over valid images, preserving unweighted FP suppression without starving tip_verifier!)
            bce_m = F.binary_cross_entropy_with_logits(ver_logits, cand_y, reduction="none") * cand_valid.float()
            loss_ver = bce_m.sum() / valid_cls.float().sum().clamp_min(1.0)

            # Learned `log_peak_temp` directly from sub-cell peak refinement on single-arrow positives within 36 ft!
            vp_temp = vp1 & (~vp2)
            if vp_temp.any():
                dec_p1, _ = decode_multi_tip_uvs(tip_log[vp_temp].detach(), max_tips=1, temp=arrow.peak_temp())
                d_ref = torch.hypot(dec_p1[:, 0, 0] - tip1_uv[vp_temp, 0], dec_p1[:, 0, 1] - tip1_uv[vp_temp, 1])
                in_ref = d_ref <= (36.0 / ARROW_HALF_FT)
                if in_ref.any():
                    loss_temp = F.smooth_l1_loss(dec_p1[in_ref, 0], tip1_uv[vp_temp][in_ref], beta=0.05)
                else:
                    loss_temp = torch.tensor(0.0, device=dev)
            else:
                loss_temp = torch.tensor(0.0, device=dev)

            loss_total = loss_ver + loss_own_tip + loss_any_tip + loss_src + loss_temp

            opt.zero_grad(set_to_none=True)
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(arrow.parameters(), 2.0)
            opt.step()
            sched.step()
            dec = min(0.985, (step + 1) / (step + 12.0))
            with torch.no_grad():
                for k, v in arrow.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].lerp_(v, 1.0 - dec)
                    else:
                        ema_state[k].copy_(v)
    finally:
        stop_ev.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        prod_th.join(timeout=2.0)
    arrow.load_state_dict(ema_state)


def retrain_arrownet(
    model_dir: Path | None = None,
    inputs_dir: Path | None = None,
    device: str | None = None,
    arrow_steps: int = DEFAULT_ARROW_STEPS,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Fast standalone retrain of all 4 held-out unified per-tip 7-ch `ArrowNet v5` folds on single-warp cached
    `InkNet v5` features and single nested OOF Platt `(tau_ldr, b_ldr)` calibration, updating `codenet_f0..f3.pt`."""
    t0 = time.perf_counter()
    dev = torch.device(device or find_device.default_device())
    mdir = Path(model_dir or paths.CODENET_MODEL_DIR)
    meta, _ = data_mod.load_or_build_human_dataset(inputs_dir=inputs_dir)
    if meta.empty:
        raise RuntimeError("no human OCR labels found under pipeline/inputs/")

    has_leader_all = meta["has_leader"].to_numpy(dtype=np.int64)
    is_code_all = meta["is_code"].to_numpy(dtype=np.int64) if "is_code" in meta.columns else np.full(len(meta), -1, dtype=np.int64)
    keep_m = (has_leader_all == 1) | ((has_leader_all == 0) & (is_code_all != 0))
    meta_l = meta.loc[keep_m].reset_index(drop=True)
    folds_arr = (
        meta_l["ocr_fold"].to_numpy(dtype=np.int64)
        if "ocr_fold" in meta_l.columns
        else grid.ocr_fold_of(meta_l[["wx", "wy"]].to_numpy(dtype=np.float64)).astype(np.int64)
    )
    has_leader = meta_l["has_leader"].to_numpy(dtype=np.int64)
    dx_arr = meta_l["dx_ft"].to_numpy(dtype=np.float32)
    dy_arr = meta_l["dy_ft"].to_numpy(dtype=np.float32)
    has_vec = (has_leader == 1) & np.isfinite(dx_arr) & np.isfinite(dy_arr)
    is_height = meta_l["is_height"].to_numpy(dtype=bool)
    is_dig2000 = (meta_l["series"].astype(str).to_numpy() == paths.SERIES_2000)

    ckpts = []
    for fname in paths.OCR_FOLDS:
        cp = mdir / f"codenet_{fname}.pt"
        if not cp.is_file():
            raise FileNotFoundError(f"missing {cp}: train ZoneSpotter first")
        ckpts.append(torch.load(cp, map_location="cpu", weights_only=False))

    oof_z, oof_y, vec_errs, src_errs = [], [], [], []
    with gpu.gpu_turn(exclusive=True, device=dev):
        ink_net = inknet_mod.load_inknet(device=dev)
        crops7 = _build_arrow_dataset_7ch(meta_l, dev)
        for fi, fname in enumerate(paths.OCR_FOLDS):
            rng = np.random.default_rng(seed + fi * 131 + 77)
            torch.manual_seed(seed + fi * 131 + 77)
            is_val = folds_arr == fi
            arrow = ArrowNet(in_ch=ARROW_IN_CH, width=ARROW_WIDTH).to(dev)
            _train_one_arrow_fold(
                arrow, crops7, has_leader, has_vec, is_height, dx_arr, dy_arr,
                ~is_val, dev=dev, steps=arrow_steps, rng=rng, ink_net=ink_net,
                is_digital_2000=is_dig2000,
            )
            arrow.eval()
            val_idx = np.flatnonzero(is_val)
            fz, ftips, fsrc = _infer_arrow_tta4(arrow, crops7[val_idx], dev)
            fy = has_leader[val_idx].astype(np.float64)
            for bi, gi in enumerate(val_idx):
                if has_vec[gi]:
                    vec_errs.append(float(math.hypot(ftips[bi, 0, 0] - float(dx_arr[gi]), ftips[bi, 0, 1] - float(dy_arr[gi]))))
                    src_errs.append(float(math.hypot(fsrc[bi, 0, 0], fsrc[bi, 0, 1])))
            oof_z.append(fz[:, 0])
            oof_y.append(fy)
            ckpts[fi]["arrow_state"] = {k: v.cpu() for k, v in arrow.state_dict().items()}
            ckpts[fi]["arrow_in_ch"] = ARROW_IN_CH
            ckpts[fi]["arrow_width"] = ARROW_WIDTH
            ckpts[fi]["arrow_arch"] = ARROW_ARCH

    unb = meta["source"].isin(["human_leaders", "human_leaders_none"]) & (is_code_all != 0)
    pi_map = float(np.clip((meta.loc[unb, "has_leader"] == 1).mean() if int(unb.sum()) >= 20 else 0.0571, 1e-4, 1.0 - 1e-4))

    all_p, all_y, all_z = [], [], []
    for fi, fname in enumerate(paths.OCR_FOLDS):
        oz = np.concatenate([oof_z[j] for j in range(len(paths.OCR_FOLDS)) if j != fi])
        oy = np.concatenate([oof_y[j] for j in range(len(paths.OCR_FOLDS)) if j != fi])
        tau_ldr, b_ldr = _fit_binary_platt(oz, oy, pi_map=pi_map)
        cal = dict(ckpts[fi].get("calibration", DEFAULT_CALIBRATION))
        cal["tau_ldr"] = round(tau_ldr, 4)
        cal["b_ldr"] = round(b_ldr, 4)
        cal.pop("tau_tip", None)
        cal.pop("b_tip", None)
        ckpts[fi]["calibration"] = cal
        tmp = mdir / f".codenet_{fname}.{os.getpid()}.tmp.pt"
        torch.save(ckpts[fi], tmp)
        os.replace(tmp, mdir / f"codenet_{fname}.pt")
        all_p.append(_sigmoid(oof_z[fi] / tau_ldr + b_ldr))
        all_y.append(oof_y[fi])
        all_z.append(oof_z[fi])

    lp, ly, lz = np.concatenate(all_p), np.concatenate(all_y), np.concatenate(all_z)
    tp = int(((lp >= 0.5) & (ly == 1)).sum())
    fp = int(((lp >= 0.5) & (ly == 0)).sum())
    fn = int(((lp < 0.5) & (ly == 1)).sum())
    has_pos_and_neg = bool((ly == 1).any() and (ly == 0).any())
    auroc = (
        float((lz[ly == 1][:, None] > lz[ly == 0][None, :]).mean() + 0.5 * (lz[ly == 1][:, None] == lz[ly == 0][None, :]).mean())
        if has_pos_and_neg
        else None
    )
    best_f1 = max(
        (2.0 * int(((lp >= thr) & (ly == 1)).sum()) / max(2 * int(((lp >= thr) & (ly == 1)).sum()) + int(((lp >= thr) & (ly == 0)).sum()) + int(((lp < thr) & (ly == 1)).sum()), 1))
        for thr in np.unique(lp)
    ) if has_pos_and_neg else None
    ve = np.asarray(vec_errs, dtype=np.float64)
    se = np.asarray(src_errs, dtype=np.float64)
    metrics = {
        "arrow_arch": ARROW_ARCH,
        "arrow_steps": arrow_steps,
        "pi_map_leader": round(pi_map, 4),
        "pi_train_leader": round(ARROW_PI_TRAIN, 4),
        "leader_oof_auroc": round(auroc, 4) if auroc is not None else None,
        "leader_best_f1": round(best_f1, 4) if best_f1 is not None else None,
        "leader_cal_f1_at_0.5": round(2.0 * tp / max(2 * tp + fp + fn, 1), 4),
        "leader_cal_precision": round(tp / max(tp + fp, 1), 4),
        "leader_cal_recall": round(tp / max(tp + fn, 1), 4),
        "leader_tp": tp, "leader_fp": fp, "leader_fn": fn,
        "vec_n": int(len(ve)),
        "vec_mae_ft": round(float(ve.mean()), 1) if len(ve) else None,
        "vec_p50_ft": round(float(np.median(ve)), 1) if len(ve) else None,
        "vec_within_50ft": round(float((ve <= 50.0).mean()), 4) if len(ve) else None,
        "src_p50_own_ft": round(float(np.median(se)), 1) if len(se) else None,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    tr_p = mdir / "training.json"
    if tr_p.is_file():
        tr_j = json.loads(tr_p.read_text())
        tr_j["arrow_arch"] = ARROW_ARCH
        tr_j["arrow_steps"] = arrow_steps
        cal_o = tr_j.setdefault("calibration_oof", {})
        cal_o.update({k: metrics[k] for k in ("pi_map_leader", "pi_train_leader", "leader_oof_auroc", "leader_best_f1", "leader_cal_f1_at_0.5", "leader_cal_precision", "leader_cal_recall")})
        cal_o["arrow_vec_mae_ft"] = metrics["vec_mae_ft"]
        cal_o["arrow_vec_p50_ft"] = metrics["vec_p50_ft"]
        cal_o["arrow_vec_within_50ft"] = metrics["vec_within_50ft"]
        cal_o["arrow_src_p50_own_ft"] = metrics["src_p50_own_ft"]
        for fi, fname in enumerate(paths.OCR_FOLDS):
            if fname in tr_j.get("folds", {}):
                tr_j["folds"][fname]["calibration"] = ckpts[fi]["calibration"]
        tmp_tr = mdir / f".training.{os.getpid()}.tmp.json"
        tmp_tr.write_text(json.dumps(tr_j, indent=1) + "\n")
        os.replace(tmp_tr, tr_p)
    print(f"ArrowNet v5 standalone retrain OOF: {metrics}", flush=True)
    return metrics


def rescore_arrows(
    series: str | None = None,
    model_dir: Path | None = None,
    device: str | None = None,
) -> dict:
    """Re-run ONLY `ArrowNet v5` 4-way TTA (over single-warp cached `InkNet v5` 7-ch crops + sheet-level
    one-owner-per-tip dedupe) on existing `prints/prints.parquet` + `codenet/scores.npz` for `series`."""
    t0 = time.perf_counter()
    ser = series or paths.SERIES
    dev = torch.device(device or find_device.default_device())
    src = labels.assemble_source(ser)
    df, sc = labels._load_prints_and_scores(src)
    n = len(df)
    if n == 0:
        return {"series": ser, "kept": 0, "flagged_leaders": 0, "seconds": 0.0}

    from sfzmaps.zonereader.codenet.spotter import load_spotter_models
    models = load_spotter_models(model_dir=model_dir, device=dev)
    keep = labels.keep_print_mask(df, sc, ser)
    p_ldr = np.zeros(n, dtype=np.float32)
    aft = np.zeros((n, 2), dtype=np.float32)
    tips_ft = np.full((n, ARROW_MAX_TIPS, 2), np.nan, dtype=np.float32)
    tips_p = np.zeros((n, ARROW_MAX_TIPS), dtype=np.float32)
    xs_all = df["x"].to_numpy(dtype=np.float64)
    ys_all = df["y"].to_numpy(dtype=np.float64)
    sh_all = df["sheet"].astype(str).to_numpy()
    folds_all = grid.ocr_fold_of(np.column_stack([xs_all, ys_all])).astype(np.int64)

    with gpu.gpu_turn(exclusive=True, device=dev), torch.no_grad():
        for sh in pd.unique(sh_all):
            idxs = np.flatnonzero(sh_all == sh)
            kept_i = idxs[keep[idxs]]
            if not len(kept_i):
                continue
            ink_u8, _, tr = inknet_mod.load_ink_and_transform(ser, str(sh))
            fpp = inknet_mod.sheet_ft_per_px(tr, ink_u8.shape)
            layers6 = inknet_mod.load_or_predict_ink_layers_6ch(ser, str(sh), ink_u8, fpp, device=str(dev))
            crops7 = np.stack([
                extract_arrow_crop_7ch(ink_u8, layers6, tr, float(xs_all[i]), float(ys_all[i]), out_size=ARROW_IN_SIZE)
                for i in kept_i
            ], axis=0)
            f_loc = folds_all[kept_i]
            for fi in range(len(paths.OCR_FOLDS)):
                sub_k = np.flatnonzero(f_loc == fi)
                if not len(sub_k):
                    continue
                _, arrow_net, cal = models[fi]
                tau_ldr = max(float(cal.get("tau_ldr", 1.0)), 1e-3)
                b_ldr = float(cal.get("b_ldr", 0.0))
                z_b, tips_b, _ = _infer_arrow_tta4(arrow_net, crops7[sub_k], dev)
                p_b = _sigmoid(z_b / tau_ldr + b_ldr)
                for bi, loc_k in enumerate(sub_k):
                    gi = int(kept_i[int(loc_k)])
                    tips_ft[gi] = tips_b[bi]
                    tips_p[gi] = p_b[bi]
            tips_p[kept_i] = _dedupe_shared_arrow_tips(xs_all[kept_i], ys_all[kept_i], tips_p[kept_i], tips_ft[kept_i])
            tips_p[kept_i], tips_ft[kept_i] = _promote_active_arrow_tips(tips_p[kept_i], tips_ft[kept_i], labels.LEADER_PROB_MIN)
            p_ldr[kept_i] = tips_p[kept_i, 0]
            aft[kept_i] = tips_ft[kept_i, 0]

    sc["p_leader"] = p_ldr
    sc["arrow_ft"] = aft
    sc["arrow_tips_ft"] = tips_ft
    sc["arrow_tips_p"] = tips_p
    sf = src.labels_dir / "scores.npz"
    tmp = sf.with_name(f".scores.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **sc)
    os.replace(tmp, sf)
    flagged = int(((p_ldr >= labels.LEADER_PROB_MIN) & keep).sum())
    sum_p = src.labels_dir / "summary.json"
    if sum_p.is_file():
        sum_j = json.loads(sum_p.read_text())
        sum_j["flagged_leaders"] = flagged
        tmp_s = sum_p.with_name(f".summary.{os.getpid()}.tmp.json")
        tmp_s.write_text(json.dumps(sum_j, indent=1) + "\n")
        os.replace(tmp_s, sum_p)
    return {"series": ser, "kept": int(keep.sum()), "flagged_leaders": flagged, "seconds": round(time.perf_counter() - t0, 1)}
