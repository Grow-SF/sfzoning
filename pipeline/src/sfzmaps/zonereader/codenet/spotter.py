"""Unified End-to-End 2D-Attention Rotated Text Spotter (`ZoneSpotter v2`) over `InkNet` — ZERO LLM!

Architecture (replaces the obsolete split PrintNet/CodeReader and 1D-CTC spotter):
  1. **Shared Dense OBB Detector (1-ch line-removed `InkNet_text` at `3.0 ft/px` -> stride-2 `6.0 ft/px`)**:
       - Exact-centered `Conv2d(k=4, s=2, p=1)` stem (`width=24`, 5 downsamplings -> RF > 1,300 ft) + odd-dim padding.
       - `seg_head(u1)`            -> `[box_logit, core_logit]` (tight `50%w x 34%h` core spine prevents box merging)
       - `geom_head([u1, up(u3)])` -> `[dx, dy, log_w, log_h]` (per-box area-normalized SmoothL1 + 180-deg corner L1)
       - `ori_head([u1, up(u3)])`  -> `tanh([c2, s2])` (double-angle reading axis; `(0, 0)` on compact square `P`/`OS`)
  2. **Proportional 3-Channel Differentiable `RoIRotate`**:
       - Proportional padding (`0.18*w`, `0.24*h`) keeps glyphs filling ~75% of `ROI_H=48` without pulling distant clutter.
       - Feeds `[x_text (InkNet line-removed), x_raw (unmodified scan), in_box_mask]` (48x256) + native-stride `u1` (24x128).
  3. **2D Cross-Attention Seq2Seq Recognizer + 2D Mask-Weighted Upright Head**:
       - 2D CNN encoder -> `(160, 6, 64)` = **384 spatial 2D tokens** with 2D sin/cos `(y, x)` positional encoding.
       - Custom KV-cached 2-layer causal Cross-Attention Decoder (`d_model=256`, `MAX_DEC_STEPS=28`) reading single-line,
         2-line/3-line stacked codes (`350-/S`, `200-/400-S`, `HAYES/GOUGH/NCD`), 1,170-ft NCDs, and OOV street/block text!
  4. **Bounded Nested-OOF Calibrated Decision (`seq_llr <= 0`, ZERO magic thresholds)**:
       - Batched KV-cached Trie-constrained beam (`beam=6`, top-12 finished buffer) + unconstrained beam (`beam=4`, incl. `""`).
       - Exact length-unbiased `seq_llr = ll_V - ll_all <= 0` + nested-OOF `(prob_thr, w_box, w_core, w_llr, b_det, tau_seq, tau_up)`.
"""
from __future__ import annotations

import concurrent.futures
import copy
import hashlib
import json
import logging
import math
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize, minimize_scalar
import torch
import torch.nn as nn
import torch.nn.functional as F

from sfzmaps import config, gpu
from sfzmaps.find import device as find_device
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import codes, grid, labels, lots as lots_mod, paths, runs
from sfzmaps.zonereader.codenet import data as data_mod, glyphbank
from sfzmaps.zonereader.codenet.infer import (
    EraTrie,
    build_era_trie,
    era_code_vocabulary,
    marginalize_and_score_beam,
)
from sfzmaps.zonereader.codenet.model import (
    ARROW_ARCH,
    ARROW_FT_PER_PX,
    ARROW_HALF_FT,
    ARROW_HM_SIZE,
    ARROW_HM_STRIDE,
    ARROW_IN_CH,
    ARROW_IN_SIZE,
    ARROW_MAX_TIPS,
    ARROW_RAW_SIZE,
    ARROW_WIDTH,
    ATTN_BOS,
    ATTN_EOS,
    ATTN_PAD,
    ATTN_VOCAB_SIZE,
    ArrowNet,
    BASE_CODES as _BASE_CODES,
    CANDIDATE_FONTS as _CANDIDATE_FONTS,
    CHARS,
    CLOSE_FT_PER_PX,
    MAX_DEC_STEPS,
    RAW_SIZE,
    ResBlock,
    WIDE_FT_PER_PX,
    centernet_focal_loss,
    decode_multi_tip_uvs,
    decode_tokens,
    encode_text,
    extract_arrow_crop_7ch,
    warp_arrow_batch,
)

log = logging.getLogger(__name__)

DETECT_FT_PER_PX = 3.0
DENSE_STRIDE = 2
DENSE_FT_PER_PX = DETECT_FT_PER_PX * DENSE_STRIDE   # 6.0 ft/px
PATCH_PX = 384                                      # 384 * 3.0 = 1,152 ft (384/32 = 12 exact; dense: 192 x 192)
DENSE_PATCH_PX = PATCH_PX // DENSE_STRIDE           # 192
EVAL_WIDE_PATCH_PX = 448                            # 448 * 3.0 = 1,344 ft for >550 ft NCDs (matches INFER_TILE_PX!)
INFER_TILE_PX = 448                                 # 1,344 ft inference tile
INFER_OVERLAP_PX = 128                              # 384 ft tile overlap
OFFSET_SCALE_FT = 200.0
BOX_W_REF_FT = 260.0                                # empirical geometric median of audited SF code widths
BOX_H_REF_FT = 95.0                                 # empirical geometric median of audited SF code heights
HALO_FT = 650.0                                     # > 0.5 * max NCD width (1,170 ft)
MAX_PARCEL_DIST_FT = 120.0

ROI_H = 64
ROI_W = 256

DEFAULT_WIDTH = 24
DEFAULT_PRETRAIN_STEPS = 1200                       # ceiling (early-stopped on synth val)
DEFAULT_STEPS = 1200                                # ceiling per fold (cosine + EMA + patience early stop)
DEFAULT_ARROW_STEPS = 850
DEFAULT_SEED = 42
SPOTTER_SYNTH_VERSION = 12
SYNTH_BASE_PATH = paths.ZONEREADER_DIR / "zonespotter_synth_base.pt"
ARROW_BATCH_REAL_POS = 6
ARROW_BATCH_SYNTH_POS = 3
ARROW_BATCH_POS = ARROW_BATCH_REAL_POS + ARROW_BATCH_SYNTH_POS
ARROW_BATCH_CLEAN_NEG = 12
ARROW_BATCH_SYNTH_HN = 5
ARROW_BATCH_REAL_HN = 6
ARROW_BATCH_NEG = ARROW_BATCH_CLEAN_NEG + ARROW_BATCH_SYNTH_HN + ARROW_BATCH_REAL_HN
ARROW_PI_TRAIN = ARROW_BATCH_POS / float(ARROW_BATCH_POS + ARROW_BATCH_NEG)
ARROW_TIP_DEDUPE_FT = 22.0  # physical dot + ~10 ft tip noise, strictly < standard 25 ft SF lot width

DEFAULT_CALIBRATION: dict[str, float] = {
    "prob_thr": 0.30,
    "tau_seq": 1.0,
    "w_box": 0.6,
    "w_core": 0.6,
    "w_llr": 0.3,
    "w_lltok": 0.0,
    "w_pseq": 0.0,
    "b_det": 0.0,
    "tau_up": 1.0,
    "tau_ldr": 1.0,
    "b_ldr": 0.0,
}

_LONG_NCD_STRIPS = (
    "NORTH BEACH NCD", "NORTH BEACH", "HAYES-GOUGH NCD", "HAYES GOUGH NCD",
    "24TH MISSION NCD", "24TH-MISSION NCD", "24TH-NOE VALLEY NCD", "24TH NOE VALLEY NCD", "NOE VALLEY NCD",
    "WEST PORTAL AVENUE NCD", "WEST PORTAL NCD", "UPPER MARKET NCD", "VALENCIA NCD",
    "INNER CLEMENT NCD", "OUTER CLEMENT NCD", "INNER SUNSET NCD", "CASTRO NCD",
    "UNION NCD", "HAIGHT NCD", "POLK NCD", "SACRAMENTO NCD", "PACIFIC AVENUE NCD",
    "BROADWAY NCD", "JAPANTOWN NCD", "CR NC", "40-X/85-B", "200-400-S",
)

FALLBACK_ANGLES_16 = tuple(22.5 * i for i in range(16))

_STREET_NAMES = (
    "BATTERY ST", "SUTTER ST", "MARKET ST", "MISSION ST", "HOWARD ST", "FOLSOM ST", "HARRISON ST",
    "BRYANT ST", "BRANNAN ST", "JESSIE ST", "STEVENSON", "VALENCIA ST", "GUERRERO ST", "DOLORES ST",
    "CHURCH ST", "SANCHEZ ST", "NOE ST", "CASTRO ST", "TWENTY-FOURTH", "TWENTY-FIRST", "SIXTEENTH ST",
    "GEARY BLVD", "CLEMENT ST", "CALIFORNIA ST", "SACRAMENTO ST", "WASHINGTON ST", "JACKSON ST",
    "BROADWAY", "VALLEJO ST", "GREEN ST", "UNION ST", "FILBERT ST", "CHESTNUT ST", "LOMBARD ST",
    "VAN NESS AVE", "POLK ST", "LARKIN ST", "HYDE ST", "LEAVENWORTH", "JONES ST", "TAYLOR ST",
    "FOURTH ST", "FIFTH ST", "SIXTH ST", "SEVENTH ST", "EIGHTH ST", "NINTH ST", "DAVIS ST", "FRONT ST",
    "BEALE ST", "FREMONT ST", "MAIN ST", "SPEAR ST", "STEUART ST", "PARNASSUS AVE", "JUDAH ST", "IRVING ST",
    "CENTRAL", "SHERMAN", "CLEMENTINA", "HARRIET ST", "BOARDMAN PL", "GARDEN PL", "DODGE", "DALE",
    "LANGTON ST", "RITCH ST", "MINNA ST", "NATOMA ST", "TEHAMA ST", "CLARA ST", "SHIPLEY ST",
    "S.U.D.", "FINANCIAL RUSD", "ALCOHOL RUSD", "CIVIC CENTER", "JAMES LICK", "FREEWAY",
    "NCD", "NCD", "NCD", "ENCIA", "RAYCLIFF", "ARTHUR AVE", "3RD & A", "A.F. SUD", "13H", "1SUA", "1SUB",
)

_STACKED_EXAMPLES = (
    ("350-", "S"), ("400-", "S"), ("400-", "S"), ("500-", "S"), ("300-", "S"), ("250-", "S"), ("150-", "S"),
    ("105", "-K"), ("105-", "K"), ("200-", "400-S"), ("200-", "400-S"), ("26-", "40-X"), ("26", "-40-X"),
    ("80-", "130-F"), ("40-X/", "85-B"), ("40-X/", "65-B"),
    ("RH", "-3"), ("RM", "-2"), ("CR", "NC"),
    ("NORTH BEACH", "NCD"), ("NORTH BEACH", "NCD"), ("UPPER MARKET", "NCD"), ("HAYES-GOUGH", "NCD"),
    ("HAYES", "GOUGH", "NCD"), ("CASTRO", "NCD"), ("VALENCIA", "NCD"), ("VALENCIA", "NCD"),
    ("WEST PORTAL", "NCD"), ("HAIGHT", "NCD"), ("UNION", "NCD"), ("INNER CLEMENT", "NCD"),
    ("OUTER CLEMENT", "NCD"), ("24TH-NOE VALLEY", "NCD"), ("24TH-MISSION", "NCD"),
)


# ---------------------------------------------------------------------------
# Pure geometric & proportional-ROI utilities
# ---------------------------------------------------------------------------


def obb_overlap(
    cx1: float, cy1: float, w1: float, h1: float, a1_deg: float,
    cx2: float, cy2: float, w2: float, h2: float, a2_deg: float,
    pad_scale: float = 1.0,
) -> tuple[float, float]:
    """Exact rotated-rectangle overlap `(iou, iomin)` in world `(East, North)` feet via OpenCV C++
    `rotatedRectangleIntersection`.  `a_deg` is clockwise image reading angle (`-a_deg` CCW in Cartesian)."""
    rw1, rh1 = max(1.0, float(w1) * pad_scale), max(1.0, float(h1) * pad_scale)
    rw2, rh2 = max(1.0, float(w2) * pad_scale), max(1.0, float(h2) * pad_scale)
    r_max = 0.5 * (math.hypot(rw1, rh1) + math.hypot(rw2, rh2))
    if (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 > r_max * r_max:
        return 0.0, 0.0
    r1 = ((0.0, 0.0), (rw1, rh1), float(-a1_deg))
    r2 = ((float(cx2 - cx1), float(cy2 - cy1)), (rw2, rh2), float(-a2_deg))
    ret, pts = cv2.rotatedRectangleIntersection(r1, r2)
    if ret == cv2.INTERSECT_NONE or pts is None or len(pts) < 3:
        return 0.0, 0.0
    hull = cv2.convexHull(pts.astype(np.float32))
    inter = float(cv2.contourArea(hull))
    if inter <= 0.0:
        return 0.0, 0.0
    area1, area2 = rw1 * rh1, rw2 * rh2
    union = max(area1 + area2 - inter, 1e-6)
    return inter / union, inter / max(min(area1, area2), 1e-6)


def point_in_obb(
    px: float, py: float, cx: float, cy: float,
    w_ft: float, h_ft: float, angle_deg: float,
    w_scale: float = 1.0, h_scale: float = 1.0,
) -> bool:
    dx = px - cx
    dy = py - cy
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    u = dx * ca - dy * sa
    v = dx * sa + dy * ca
    return abs(u) <= 0.5 * w_ft * w_scale and abs(v) <= 0.5 * h_ft * h_scale


def _oriented_rect_poly(cx: float, cy: float, w_px: float, h_px: float, cw_deg: float) -> np.ndarray:
    rad = math.radians(cw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    hw, hh = 0.5 * w_px, 0.5 * h_px
    pts = [[cx + su * ca - sv * sa, cy + su * sa + sv * ca] for su, sv in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
    return np.rint(np.array(pts, dtype=np.float32)).astype(np.int32)


def _is_compact_square(w_px: float, h_px: float, code_str: str = "") -> bool:
    ar = w_px / max(h_px, 1.0)
    c = code_str.strip().upper()
    if c in ("P", "OS", "C", "S"):
        return True
    if c and len(c) > 2:
        return False
    return ar < 1.35 and max(w_px, h_px) < 42.0


def _box_touches_fold(wx: float, wy: float, bw: float, bh: float, ba: float, fold: int) -> bool:
    if not (np.isfinite(bw) and np.isfinite(bh) and np.isfinite(ba) and bw > 0 and bh > 0):
        return False
    rad = math.radians(ba)
    hx = 0.5 * (abs(bw * math.cos(rad)) + abs(bh * math.sin(rad)))
    hy = 0.5 * (abs(bw * math.sin(rad)) + abs(bh * math.cos(rad)))
    bx0, by0, bx1, by1 = wx - hx, wy - hy, wx + hx, wy + hy
    for lx0, ly0, lx1, ly1, _ in grid.ocr_fold_leaves(fold):
        if bx1 > lx0 and bx0 < lx1 and by1 > ly0 and by0 < ly1:
            return True
    return False


def _roi_framing_scalar(bw_ft: float, bh_ft: float) -> tuple[float, float, float, float, float, float, float]:
    """Single source of truth for proportional RoI framing `(bw, bh, su, sv, w_ctx, h_ctx, taper)`."""
    bw = float(np.clip(bw_ft, 24.0, 1600.0))
    bh = float(np.clip(bh_ft, 24.0, 600.0))
    pad_w = float(np.clip(0.18 * bw, 10.0, 32.0))
    pad_h = float(np.clip(0.24 * bh, 8.0, 28.0))
    taper = float(np.clip(0.14 * min(bw, bh), 6.0, 16.0))
    w_ctx = bw + 2.0 * pad_w
    h_ctx = bh + 2.0 * pad_h
    su_full = float(ROI_W) / w_ctx
    sv_full = float(ROI_H) / h_ctx
    s_iso = min(su_full, sv_full)
    # Keep tall glyphs readable (>= 62.5% of ROI_H -> 40 px at ROI_H=64) on ultra-wide 12:1 NCDs
    h_floor = float(ROI_H) * 0.625
    sv = min(sv_full, h_floor / bh) if (s_iso * bh < h_floor and sv_full > s_iso) else s_iso
    su = s_iso
    return bw, bh, su, sv, w_ctx, h_ctx, taper


def _warp_sheet_3ft(
    tr: SheetTransform,
    src_u8: np.ndarray,
    minx: float,
    maxy: float,
    W: int,
    H: int,
    step_c: int = 16,
) -> np.ndarray:
    """Fast piecewise-bilinear north-up warp of a full sheet `(H_s, W_s)` uint8 onto `(H, W)` at `3.0 ft/px`."""
    cx = np.arange(0, W, step_c, dtype=np.float64)
    if cx[-1] != W - 1:
        cx = np.append(cx, W - 1.0)
    cy = np.arange(0, H, step_c, dtype=np.float64)
    if cy[-1] != H - 1:
        cy = np.append(cy, H - 1.0)
    gxx, gyy = np.meshgrid(minx + (cx + 0.5) * DETECT_FT_PER_PX, maxy - (cy + 0.5) * DETECT_FT_PER_PX)
    ppts = np.asarray(tr.to_pixel(np.column_stack([gxx.ravel(), gyy.ravel()])), dtype=np.float64).reshape(len(cy), len(cx), 2)
    bad = (~np.isfinite(ppts[..., 0])) | (~np.isfinite(ppts[..., 1]))
    if bad.any():
        ppts = ppts.copy()
        ppts[bad] = -1000.0
    xs_f = np.arange(W, dtype=np.float64)
    ys_f = np.arange(H, dtype=np.float64)
    ix = np.clip(np.searchsorted(cx, xs_f, side="right") - 1, 0, len(cx) - 2)
    iy = np.clip(np.searchsorted(cy, ys_f, side="right") - 1, 0, len(cy) - 2)
    tx = ((xs_f - cx[ix]) / np.maximum(cx[ix + 1] - cx[ix], 1e-9)).astype(np.float32)
    ty = ((ys_f - cy[iy]) / np.maximum(cy[iy + 1] - cy[iy], 1e-9)).astype(np.float32)
    p00 = ppts[iy[:, None], ix[None, :]]
    p01 = ppts[iy[:, None], (ix + 1)[None, :]]
    p10 = ppts[(iy + 1)[:, None], ix[None, :]]
    p11 = ppts[(iy + 1)[:, None], (ix + 1)[None, :]]
    wx0, wx1 = (1.0 - tx)[None, :, None], tx[None, :, None]
    wy0, wy1 = (1.0 - ty)[:, None, None], ty[:, None, None]
    full_xy = (wy0 * (wx0 * p00 + wx1 * p01) + wy1 * (wx0 * p10 + wx1 * p11)).astype(np.float32)
    invalid = (p00[..., 0] < -500.0) | (p01[..., 0] < -500.0) | (p10[..., 0] < -500.0) | (p11[..., 0] < -500.0)
    if invalid.any():
        full_xy[invalid] = -1000.0
    return cv2.remap(src_u8, full_xy[..., 0], full_xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    out = 1.0 / (1.0 + np.exp(-xc))
    return float(out) if np.isscalar(x) else out


def _2d_sincos_pos_emb(H: int, W: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    d4 = dim // 4
    omega = torch.exp(-math.log(10000.0) * torch.arange(d4, device=device, dtype=torch.float32) / float(d4))
    ys = torch.arange(H, device=device, dtype=torch.float32)[:, None] * omega[None, :]
    xs = torch.arange(W, device=device, dtype=torch.float32)[:, None] * omega[None, :]
    ey = torch.cat([torch.sin(ys), torch.cos(ys)], dim=-1)[:, None, :].expand(H, W, dim // 2)
    ex = torch.cat([torch.sin(xs), torch.cos(xs)], dim=-1)[None, :, :].expand(H, W, dim // 2)
    return torch.cat([ey, ex], dim=-1).reshape(1, H * W, dim).to(dtype=dtype)


# ---------------------------------------------------------------------------
# Proportional 3-Channel Differentiable RoIRotate + ZoneSpotter v2 Model
# ---------------------------------------------------------------------------


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def roi_rotate_differentiable(
    feat_map: torch.Tensor,
    x_img: torch.Tensor,
    batch_idx: torch.Tensor,
    cx_px: torch.Tensor,
    cy_px: torch.Tensor,
    w_ft: torch.Tensor,
    h_ft: torch.Tensor,
    angle_rad: torch.Tensor,
    mask_drop: torch.Tensor | None = None,
    neutral_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Proportional 3-channel Differentiable Rotated RoI-Align (`F.grid_sample`) returning:
      - `roi_x`: `(N_roi, 3, ROI_H=48, ROI_W=256)` (`[x_text, x_raw, smooth_in_box_mask]`) at full `3.0 ft/px`
        (if `x_img` has only 1 channel, `x_raw` duplicates `x_text`).
      - `roi_u`: `(N_roi, C_f, ROI_H//2=24, ROI_W//2=128)` sampled from stride-2 `feat_map` at its native `6.0 ft/px`!

    Uses proportional context padding (`0.18*w`, `0.24*h`) and exact `align_corners=False` + `2x2` grid midpoints."""
    N = len(batch_idx)
    device = feat_map.device
    dtype = feat_map.dtype
    C_f = feat_map.shape[1]
    H, W = x_img.shape[2], x_img.shape[3]
    if N == 0:
        return (
            torch.empty((0, 3, ROI_H, ROI_W), device=device, dtype=dtype),
            torch.empty((0, C_f, ROI_H // 2, ROI_W // 2), device=device, dtype=dtype),
        )

    x_pair = x_img[:, :2] if x_img.shape[1] >= 2 else x_img[:, :1].expand(-1, 2, -1, -1)

    bw = w_ft.clamp(min=24.0, max=1600.0)
    bh = h_ft.clamp(min=24.0, max=600.0)
    pad_w = (0.18 * bw).clamp(min=10.0, max=32.0)
    pad_h = (0.24 * bh).clamp(min=8.0, max=28.0)
    taper = (0.14 * torch.minimum(bw, bh)).clamp(min=6.0, max=16.0)
    w_ctx = bw + 2.0 * pad_w
    h_ctx = bh + 2.0 * pad_h
    su_full = float(ROI_W) / w_ctx
    sv_full = float(ROI_H) / h_ctx
    s_iso = torch.minimum(su_full, sv_full)
    h_floor = float(ROI_H) * 0.625
    sv_floor = torch.minimum(sv_full, h_floor / bh)
    sv = torch.where((s_iso * bh < h_floor) & (sv_full > s_iso), sv_floor, s_iso)
    su = s_iso

    xs_px = torch.linspace(-0.5 * (ROI_W - 1), 0.5 * (ROI_W - 1), ROI_W, device=device, dtype=dtype)
    ys_px = torch.linspace(-0.5 * (ROI_H - 1), 0.5 * (ROI_H - 1), ROI_H, device=device, dtype=dtype)
    gy_px, gx_px = torch.meshgrid(ys_px, xs_px, indexing="ij")

    u_ft = gx_px.unsqueeze(0) / su.view(N, 1, 1)
    v_ft = gy_px.unsqueeze(0) / sv.view(N, 1, 1)

    ca = torch.cos(angle_rad).view(N, 1, 1)
    sa = torch.sin(angle_rad).view(N, 1, 1)
    col_px = cx_px.view(N, 1, 1) + (u_ft * ca - v_ft * sa) / DETECT_FT_PER_PX
    row_px = cy_px.view(N, 1, 1) + (u_ft * sa + v_ft * ca) / DETECT_FT_PER_PX

    # Account for odd-dim right/bottom padding inside `forward_dense` (`feat_map` spans `Hd*2 x Wd*2`)
    Hf_full = feat_map.shape[2] * DENSE_STRIDE
    Wf_full = feat_map.shape[3] * DENSE_STRIDE
    g_col_x = (2.0 * (col_px + 0.5) / float(W)) - 1.0
    g_row_x = (2.0 * (row_px + 0.5) / float(H)) - 1.0
    grid_x = torch.stack([g_col_x, g_row_x], dim=-1)

    g_col_u = (2.0 * (col_px + 0.5) / float(Wf_full)) - 1.0
    g_row_u = (2.0 * (row_px + 0.5) / float(Hf_full)) - 1.0
    grid_u_full = torch.stack([g_col_u, g_row_u], dim=-1)
    grid_u_half = F.avg_pool2d(grid_u_full.permute(0, 3, 1, 2), kernel_size=2, stride=2).permute(0, 2, 3, 1)

    B = feat_map.shape[0]
    b_cpu = batch_idx.detach().cpu().numpy()
    u_chunks: list[torch.Tensor] = []
    t_chunks: list[torch.Tensor] = []
    out_order: list[np.ndarray] = []
    for b in range(B):
        sel_np = np.flatnonzero(b_cpu == b)
        if len(sel_np) == 0:
            continue
        sel = torch.from_numpy(sel_np).to(device=device, dtype=torch.long)
        u_chunks.append(F.grid_sample(feat_map[b : b + 1].expand(len(sel_np), -1, -1, -1), grid_u_half[sel], mode="bilinear", padding_mode="zeros", align_corners=False))
        t_chunks.append(F.grid_sample(x_pair[b : b + 1].expand(len(sel_np), -1, -1, -1), grid_x[sel], mode="bilinear", padding_mode="zeros", align_corners=False))
        out_order.append(sel_np)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[np.concatenate(out_order)] = np.arange(N, dtype=np.int64)
    inv_t = torch.from_numpy(inv_perm).to(device=device, dtype=torch.long)
    out_u = torch.cat(u_chunks, dim=0)[inv_t]
    out_t = torch.cat(t_chunks, dim=0)[inv_t]

    if neutral_mask is True:
        mask = torch.full((N, 1, ROI_H, ROI_W), 0.5, device=device, dtype=dtype)
    else:
        hw = (0.5 * bw).view(N, 1, 1)
        hh = (0.5 * bh).view(N, 1, 1)
        du = (u_ft.abs() - hw).clamp_min(0.0)
        dv = (v_ft.abs() - hh).clamp_min(0.0)
        dist = torch.sqrt(du * du + dv * dv + 1e-6)
        mask = (1.0 - dist / taper.view(N, 1, 1)).clamp(0.0, 1.0).unsqueeze(1)
        if mask_drop is not None:
            mask = torch.where(mask_drop.view(N, 1, 1, 1), torch.full_like(mask, 0.5), mask)

    return torch.cat([out_t, mask], dim=1), out_u


class _CrossAttnBlock(nn.Module):
    """Pre-LN Causal Cross-Attention Decoder layer with precomputed `(K_mem, V_mem)` and incremental KV-cache.

    Uses `F.scaled_dot_product_attention(..., dropout_p=0.0)` + post-projection `nn.Dropout` so it is 100%
    compatible with Apple Silicon Metal (`mps`) in both `train()` and `eval()` modes!"""

    def __init__(self, dm: int = 256, nhead: int = 8, dff: int = 512, drop: float = 0.10):
        super().__init__()
        assert dm % nhead == 0
        self.dm = dm
        self.nhead = nhead
        self.hd = dm // nhead

        self.norm1 = nn.LayerNorm(dm)
        self.self_qkv = nn.Linear(dm, dm * 3, bias=True)
        self.self_out = nn.Linear(dm, dm, bias=True)

        self.norm2 = nn.LayerNorm(dm)
        self.cross_q = nn.Linear(dm, dm, bias=True)
        self.cross_kv = nn.Linear(dm, dm * 2, bias=True)
        self.cross_out = nn.Linear(dm, dm, bias=True)

        self.norm3 = nn.LayerNorm(dm)
        self.ffn = nn.Sequential(
            nn.Linear(dm, dff),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dff, dm),
        )
        self.drop = nn.Dropout(drop)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        N, L, _ = t.shape
        return t.view(N, L, self.nhead, self.hd).transpose(1, 2)  # (N, H, L, hd)

    def precompute_mem_kv(self, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kv = self.cross_kv(mem)
        k, v = kv.chunk(2, dim=-1)
        return self._split(k), self._split(v)

    def forward_teacher(self, y: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        N, L, _ = y.shape
        h1 = self.norm1(y)
        q, k, v = self.self_qkv(h1).chunk(3, dim=-1)
        sa = F.scaled_dot_product_attention(self._split(q), self._split(k), self._split(v), is_causal=True, dropout_p=0.0)
        y = y + self.drop(self.self_out(sa.transpose(1, 2).reshape(N, L, self.dm)))

        h2 = self.norm2(y)
        km, vm = self.precompute_mem_kv(mem)
        ca = F.scaled_dot_product_attention(self._split(self.cross_q(h2)), km, vm, is_causal=False, dropout_p=0.0)
        y = y + self.drop(self.cross_out(ca.transpose(1, 2).reshape(N, L, self.dm)))

        return y + self.drop(self.ffn(self.norm3(y)))

    def forward_step(
        self,
        y_step: torch.Tensor,
        mem_kv: tuple[torch.Tensor, torch.Tensor],
        self_kv: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Decode 1 timestep `(N, 1, dm)` with incremental self-attention KV-cache and precomputed `mem_kv`."""
        N = y_step.shape[0]
        h1 = self.norm1(y_step)
        q, k_new, v_new = self.self_qkv(h1).chunk(3, dim=-1)
        qh, kh, vh = self._split(q), self._split(k_new), self._split(v_new)
        if self_kv is not None:
            kh = torch.cat([self_kv[0], kh], dim=2)
            vh = torch.cat([self_kv[1], vh], dim=2)
        sa = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False, dropout_p=0.0)
        y = y_step + self.drop(self.self_out(sa.transpose(1, 2).reshape(N, 1, self.dm)))

        h2 = self.norm2(y)
        km, vm = mem_kv
        ca = F.scaled_dot_product_attention(self._split(self.cross_q(h2)), km, vm, is_causal=False, dropout_p=0.0)
        y = y + self.drop(self.cross_out(ca.transpose(1, 2).reshape(N, 1, self.dm)))

        return y + self.drop(self.ffn(self.norm3(y))), (kh, vh)


class _ASPPBottleneck(nn.Module):
    """Multi-scale dilated context bottleneck (`1x1` + `3x3 d=1,2,3` + residual) giving `>1,400 ft` receptive
    field on `11x11..14x14` stride-32 feature maps so wide NCDs (`NORTH BEACH NCD`) unify cleanly into one box."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = max(out_ch // 2, 32)
        self.proj_in = _ConvBlock(in_ch, out_ch)
        self.b0 = nn.Sequential(nn.Conv2d(out_ch, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.b1 = nn.Sequential(nn.Conv2d(out_ch, mid, 3, padding=1, dilation=1, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(out_ch, mid, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(out_ch, mid, 3, padding=3, dilation=3, bias=False), nn.BatchNorm2d(mid), nn.SiLU(inplace=True))
        self.fuse = nn.Sequential(nn.Conv2d(mid * 4, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.SiLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        cat = torch.cat([self.b0(h), self.b1(h), self.b2(h), self.b3(h)], dim=1)
        return h + self.fuse(cat)


class ZoneSpotter(nn.Module):
    """Unified End-to-End 2D-Attention Rotated Text Spotter (`ZoneSpotter v2`):
      - `forward_dense(x_text)` -> `(dense [B, 8, ceil(H/2), ceil(W/2)], u1 [B, 32, ceil(H/2), ceil(W/2)])`
      - `encode_rois(roi_x [N, 3, 48, 256], roi_u [N, 32, 24, 128] | None)` -> `(mem [N, 384, 256], up_logit [N])`
      - `decode_teacher(mem, tgt_in)` -> `logits [N, L, ATTN_VOCAB_SIZE]`
      - `precompute_mem_kv(mem)` / `decode_step(tok_t, step_idx, mem_kv, self_kvs)` for fast KV-cached beam search!"""

    def __init__(self, width: int = DEFAULT_WIDTH, vocab_size: int = ATTN_VOCAB_SIZE):
        super().__init__()
        w = int(width)
        self.width = w
        self.feat_ch = 32
        self.dm = 256
        self.vocab_size = int(vocab_size)

        # Exact-centered stride-2 stem (`k=4, s=2, p=1` -> output k aligns to exact input 2k + 0.5!) on 3-ch `[x_text, x_raw, x_zbd]`
        self.stem = nn.Sequential(
            nn.Conv2d(3, w, 4, stride=DENSE_STRIDE, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.SiLU(inplace=True),
        )
        self.e1 = _ConvBlock(w, w)
        self.e2 = _ConvBlock(w, w * 2)
        self.e3 = _ConvBlock(w * 2, w * 4)
        self.e4 = _ConvBlock(w * 4, w * 6)
        self.bot = _ASPPBottleneck(w * 6, w * 8)
        self.d4 = _ConvBlock(w * 14, w * 4)
        self.d3 = _ConvBlock(w * 8, w * 2)
        self.d2 = _ConvBlock(w * 4, self.feat_ch)
        self.d1 = _ConvBlock(self.feat_ch + w, self.feat_ch)
        self.pool = nn.MaxPool2d(2)

        self.seg_head = nn.Sequential(
            nn.Conv2d(self.feat_ch, self.feat_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.feat_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.feat_ch, 2, 1),
        )
        ctx_ch = self.feat_ch + w * 2
        self.geom_head = nn.Sequential(
            nn.Conv2d(ctx_ch, w * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(w * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(w * 2, 4, 1),
        )
        self.ori_head = nn.Sequential(
            nn.Conv2d(ctx_ch, w * 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(w * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(w * 2, 2, 1),
        )
        nn.init.constant_(self.seg_head[-1].bias[0], -2.5)
        nn.init.constant_(self.seg_head[-1].bias[1], -3.0)
        nn.init.zeros_(self.geom_head[-1].bias)
        nn.init.zeros_(self.ori_head[-1].bias)

        # 2D Recognizer Encoder: exact-centered `k=4, s=2, p=1` on 3-ch `[x_text, x_raw, mask]` + native `1x1` on `u1`
        self.rec_stem_x = nn.Sequential(
            nn.Conv2d(3, 48, 4, stride=2, padding=1, bias=False),              # (48, 24, 128)
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.rec_stem_u = nn.Sequential(
            nn.Conv2d(self.feat_ch, 16, 1, bias=False),                        # (16, 24, 128)
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        # Gentle `0.1` gamma init: avoids Phase-1->Phase-2 shock while keeping `u1` gradients alive from step 0!
        nn.init.constant_(self.rec_stem_u[1].weight, 0.10)
        self.rec_l1 = nn.Sequential(ResBlock(64, 96, 2), ResBlock(96, 96, 1))          # (96, 12, 64)
        self.rec_l2 = nn.Sequential(ResBlock(96, 160, (2, 1)), ResBlock(160, 160, 1))  # (160, 6, 64) -> 384 2D tokens!
        self.mem_proj = nn.Sequential(nn.Linear(160, self.dm), nn.LayerNorm(self.dm))

        # 2-Layer KV-cached Causal Cross-Attention Seq2Seq Decoder
        self.tok_emb = nn.Embedding(self.vocab_size, self.dm)
        self.pos_dec = nn.Parameter(torch.randn(1, MAX_DEC_STEPS + 2, self.dm) * 0.02)
        self.dec_layers = nn.ModuleList([
            _CrossAttnBlock(dm=self.dm, nhead=8, dff=self.dm * 2, drop=0.15) for _ in range(2)
        ])
        self.dec_norm = nn.LayerNorm(self.dm)
        self.out_proj = nn.Linear(self.dm, self.vocab_size)

        # 2D Mask-Weighted Upright Head: top/bot halves + left/mid/right thirds of 2D memory + CNN f_roi
        self.up_head = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(self.dm * 5 + 160, 160),
            nn.SiLU(inplace=True),
            nn.Linear(160, 1),
        )

    def forward_dense(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        C = x.shape[1]
        if C == 1:
            x = torch.cat([x, x, torch.zeros_like(x)], dim=1)
        elif C == 2:
            x = torch.cat([x[:, :2], torch.zeros_like(x[:, :1])], dim=1)
        elif C > 3:
            x = x[:, :3]
        H, W = x.shape[2], x.shape[3]
        if (H % DENSE_STRIDE) != 0 or (W % DENSE_STRIDE) != 0:
            x = F.pad(x, (0, W % DENSE_STRIDE, 0, H % DENSE_STRIDE))
        s1 = self.e1(self.stem(x))
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        s4 = self.e4(self.pool(s3))
        b = self.bot(self.pool(s4))
        u4 = self.d4(torch.cat([F.interpolate(b, size=s4.shape[2:], mode="bilinear", align_corners=False), s4], dim=1))
        u3 = self.d3(torch.cat([F.interpolate(u4, size=s3.shape[2:], mode="bilinear", align_corners=False), s3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[2:], mode="bilinear", align_corners=False), s1], dim=1))

        seg = self.seg_head(u1)
        u3_up = F.interpolate(u3, size=s1.shape[2:], mode="bilinear", align_corners=False)
        ctx = torch.cat([u1, u3_up], dim=1)
        geom = self.geom_head(ctx)
        ori = torch.tanh(self.ori_head(ctx))
        return torch.cat([seg, geom, ori], dim=1), u1

    @torch.no_grad()
    def forward_dense_tta4(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 4x 90-degree equivariant dense TTA (`0, 90, 180, 270 deg`):
          - Pads odd `(H, W)` to even BEFORE rotating (`0.00 px` shift under `Conv2d(k=4, s=2, p=1)`!).
          - Un-rotates and averages the equivariant 8-ch `dense` output `(seg, dx, dy, log_w, log_h, c2, s2)`.
          - Returns `u1` strictly from `k=0` (NEVER averages oriented CNN feature channels across rotations!)."""
        H, W = x.shape[2], x.shape[3]
        if (H % DENSE_STRIDE) != 0 or (W % DENSE_STRIDE) != 0:
            x = F.pad(x, (0, W % DENSE_STRIDE, 0, H % DENSE_STRIDE))
        B, _, He, We = x.shape

        def _unrotate_dense(dk: torch.Tensor, k: int) -> torch.Tensor:
            if k == 0:
                return dk
            dr = torch.rot90(dk, -k, dims=(2, 3))
            du = dr.clone()
            if k == 1:
                du[:, 2] = -dr[:, 3]
                du[:, 3] = dr[:, 2]
                du[:, 6] = -dr[:, 6]
                du[:, 7] = -dr[:, 7]
            elif k == 2:
                du[:, 2] = -dr[:, 2]
                du[:, 3] = -dr[:, 3]
            elif k == 3:
                du[:, 2] = dr[:, 3]
                du[:, 3] = -dr[:, 2]
                du[:, 6] = -dr[:, 6]
                du[:, 7] = -dr[:, 7]
            return du

        if He == We and B <= 2:
            x4 = torch.cat([torch.rot90(x, k, dims=(2, 3)) for k in range(4)], dim=0)
            d4, u4 = self.forward_dense(x4)
            u0 = u4[:B]
            d_sum = sum(_unrotate_dense(d4[k * B : (k + 1) * B], k) for k in range(4))
            return d_sum * 0.25, u0

        d_sum = None
        u0 = None
        for k in range(4):
            dk, uk = self.forward_dense(torch.rot90(x, k, dims=(2, 3)) if k else x)
            if k == 0:
                u0 = uk
            du = _unrotate_dense(dk, k)
            d_sum = du if d_sum is None else (d_sum + du)
        assert d_sum is not None and u0 is not None
        return d_sum * 0.25, u0

    def encode_rois(self, roi_x: torch.Tensor, roi_u: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(N, 3, 48, 256)` + optional `(N_u, 32, 24, 128)` (`N_u <= N`) -> `(mem [N, 384, 256], up_logit [N])`.
        Supports partial `roi_u` so scene RoIs and auxiliary pure-strip RoIs share ONE `BatchNorm2d` forward pass
        without feeding zero-padded tensors into `rec_stem_u`!"""
        s_x = self.rec_stem_x(roi_x)  # (N, 48, 24, 128)
        if roi_u is None or roi_u.shape[0] == 0:
            s_u = s_x.new_zeros(s_x.shape[0], 16, s_x.shape[2], s_x.shape[3])
        elif roi_u.shape[0] == s_x.shape[0]:
            s_u = self.rec_stem_u(roi_u)
        else:
            s_u_part = self.rec_stem_u(roi_u)
            s_u = torch.cat([s_u_part, s_x.new_zeros(s_x.shape[0] - roi_u.shape[0], 16, s_x.shape[2], s_x.shape[3])], dim=0)
        f = self.rec_l2(self.rec_l1(torch.cat([s_x, s_u], dim=1)))  # (N, 160, 6, 64)
        N, C, Hf, Wf = f.shape
        mem_raw = self.mem_proj(f.flatten(2).transpose(1, 2))  # (N, Hf*Wf, dm)
        mem = mem_raw + _2d_sincos_pos_emb(Hf, Wf, self.dm, roi_x.device, mem_raw.dtype)

        # 2D mask-weighted pooling for `up_head` (captures BOTH top/bottom glyph flip AND left/right order!)
        m = F.avg_pool2d(roi_x[:, -1:], kernel_size=(roi_x.shape[2] // Hf, roi_x.shape[3] // Wf), stride=(roi_x.shape[2] // Hf, roi_x.shape[3] // Wf))
        f_roi = (f * m).sum(dim=(2, 3)) / m.sum(dim=(2, 3)).clamp_min(1e-3)
        mem_2d = mem_raw.view(N, Hf, Wf, self.dm)
        m_2d = m.squeeze(1).unsqueeze(-1)  # (N, 6, 64, 1)

        def _mpool(ys_sl: slice, xs_sl: slice) -> torch.Tensor:
            w_sub = m_2d[:, ys_sl, xs_sl, :]
            return (mem_2d[:, ys_sl, xs_sl, :] * w_sub).sum(dim=(1, 2)) / w_sub.sum(dim=(1, 2)).clamp_min(1e-3)

        h_mid = Hf // 2
        w1, w2 = Wf // 3, (2 * Wf) // 3
        up_feat = torch.cat([
            _mpool(slice(0, h_mid), slice(None)),
            _mpool(slice(h_mid, Hf), slice(None)),
            _mpool(slice(None), slice(0, w1)),
            _mpool(slice(None), slice(w1, w2)),
            _mpool(slice(None), slice(w2, Wf)),
            f_roi,
        ], dim=1)
        up_logit = self.up_head(up_feat).squeeze(-1)
        return mem, up_logit

    def decode_teacher(self, mem: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Parallel causal teacher-forced decoding `(N, L) -> (N, L, vocab_size)`."""
        L = tgt_in.shape[1]
        y = self.tok_emb(tgt_in) + self.pos_dec[:, :L, :]
        for blk in self.dec_layers:
            y = blk.forward_teacher(y, mem)
        return self.out_proj(self.dec_norm(y))

    def precompute_mem_kv(self, mem: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [blk.precompute_mem_kv(mem) for blk in self.dec_layers]

    def decode_step(
        self,
        tok_t: torch.Tensor,
        step_idx: int,
        mem_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        self_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] | None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Incremental 1-step decoding `(N,) -> (logits [N, vocab_size], next_self_kvs)`."""
        y = self.tok_emb(tok_t).unsqueeze(1) + self.pos_dec[:, step_idx : step_idx + 1, :]
        nxt_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li, blk in enumerate(self.dec_layers):
            skv = None if self_kvs is None else self_kvs[li]
            y, skv_new = blk.forward_step(y, mem_kvs[li], skv)
            nxt_kvs.append(skv_new)
        return self.out_proj(self.dec_norm(y)).squeeze(1), nxt_kvs

    @torch.no_grad()
    def greedy_decode_mem(self, mem: torch.Tensor, max_steps: int = MAX_DEC_STEPS) -> tuple[list[str], np.ndarray]:
        """Fast KV-cached batched greedy decode over encoded memory `(N, 384, 256)`."""
        N = mem.shape[0]
        dev = mem.device
        if N == 0:
            return [], np.empty(0, dtype=np.float64)
        mem_kvs = self.precompute_mem_kv(mem)
        self_kvs = None
        tok = torch.full((N,), ATTN_BOS, dtype=torch.long, device=dev)
        done = torch.zeros(N, dtype=torch.bool, device=dev)
        ll_tot = torch.zeros(N, dtype=torch.float32, device=dev)
        toks_out: list[np.ndarray] = []
        for step in range(max_steps):
            logits, self_kvs = self.decode_step(tok, step, mem_kvs, self_kvs)
            lp = F.log_softmax(logits, dim=-1)
            val, nxt = lp.max(dim=-1)
            ll_tot = ll_tot + torch.where(done, torch.zeros_like(val), val)
            done = done | (nxt == ATTN_EOS)
            toks_out.append(nxt.cpu().numpy())
            tok = nxt
            if done.all():
                break
        arr = np.stack(toks_out, axis=1) if toks_out else np.empty((N, 0), dtype=np.int64)
        return [decode_tokens(row) for row in arr], ll_tot.cpu().numpy().astype(np.float64)

    @torch.no_grad()
    def score_forced_mem(self, mem_1: torch.Tensor, token_lists: list[list[int]]) -> list[float]:
        """Exact teacher-forced sequence log-likelihood `log P(toks + EOS | mem_1)` for 1 RoI `(1, S, dm)`."""
        if not token_lists:
            return []
        dev = mem_1.device
        M = len(token_lists)
        L = min(MAX_DEC_STEPS, max(len(t) for t in token_lists) + 1)
        tin = np.full((M, L), ATTN_PAD, dtype=np.int64)
        tout = np.full((M, L), ATTN_PAD, dtype=np.int64)
        for i, tl in enumerate(token_lists):
            t_c = tl[: L - 1]
            tin[i, 0] = ATTN_BOS
            if t_c:
                tin[i, 1 : 1 + len(t_c)] = t_c
                tout[i, : len(t_c)] = t_c
            tout[i, len(t_c)] = ATTN_EOS
        logits = self.decode_teacher(mem_1.expand(M, -1, -1), torch.from_numpy(tin).to(dev))
        lp = F.log_softmax(logits, dim=-1)
        tgt_t = torch.from_numpy(tout).to(dev)
        mask = tgt_t != ATTN_PAD
        gathered = lp.gather(-1, tgt_t.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        return (gathered * mask.float()).sum(dim=1).cpu().tolist()

    @torch.no_grad()
    def decode_beam_and_free(
        self,
        mem: torch.Tensor,
        trie: EraTrie,
        beam_trie: int = 6,
        beam_free: int = 4,
        top_fin: int = 12,
    ) -> tuple[list[list[tuple[float, tuple[int, ...], int]]], list[list[tuple[float, tuple[int, ...]]]]]:
        """Fully batched KV-cached dual beam search over `mem (N, 384, 256)`:
          1. Trie-constrained beam (`beam_trie=6`) with a separate `top_fin=12` finished buffer so completed
             short prefixes (`R-1`, `C-3`, `HAIGHT`) NEVER evict unfinished longer extensions (`R-1-D`, `HAIGHT NCD`)!
          2. Unconstrained beam (`beam_free=4`, allowing immediate `""` = `EOS`) for exact bounded `seq_llr <= 0`!
        Returns `(trie_finished_per_item, free_finished_per_item)`."""
        N = mem.shape[0]
        dev = mem.device
        if N == 0:
            return [], []

        base_mem_kvs = self.precompute_mem_kv(mem)
        trans = trie.transitions
        v_toks = trie.valid_toks

        def _expand_mem_kv(B: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
            out = []
            for k, v in base_mem_kvs:
                # (N, H, S, hd) -> (N*B, H, S, hd)
                out.append((
                    k.unsqueeze(1).expand(N, B, -1, -1, -1).reshape(N * B, k.shape[1], k.shape[2], k.shape[3]),
                    v.unsqueeze(1).expand(N, B, -1, -1, -1).reshape(N * B, v.shape[1], v.shape[2], v.shape[3]),
                ))
            return out

        def _gather_self_kv(self_kvs: list[tuple[torch.Tensor, torch.Tensor]], flat_idx: np.ndarray) -> list[tuple[torch.Tensor, torch.Tensor]]:
            idx_t = torch.from_numpy(flat_idx).to(device=dev, dtype=torch.long)
            return [(k.index_select(0, idx_t), v.index_select(0, idx_t)) for k, v in self_kvs]

        # --- Pass 1: Trie-constrained beam (`beam_trie`, separate top-12 finished buffer) ---
        Bt = beam_trie
        mem_kvs_t = _expand_mem_kv(Bt)
        self_kvs_t = None
        tok_t = torch.full((N * Bt,), ATTN_BOS, dtype=torch.long, device=dev)
        act_scores = np.full((N, Bt), -1e9, dtype=np.float64)
        act_scores[:, 0] = 0.0
        act_nodes = np.full((N, Bt), -1, dtype=np.int32)
        act_nodes[:, 0] = 0
        act_seqs: list[list[tuple[int, ...]]] = [[() for _ in range(Bt)] for _ in range(N)]
        trie_fin: list[list[tuple[float, tuple[int, ...], int]]] = [[] for _ in range(N)]

        for step in range(trie.max_len):
            if not np.any(act_nodes >= 0):
                break
            logits, self_kvs_t = self.decode_step(tok_t, step, mem_kvs_t, self_kvs_t)
            lp = F.log_softmax(logits, dim=-1).view(N, Bt, self.vocab_size).cpu().numpy()

            nxt_scores = np.full((N, Bt), -1e9, dtype=np.float64)
            nxt_nodes = np.full((N, Bt), -1, dtype=np.int32)
            nxt_seqs: list[list[tuple[int, ...]]] = [[() for _ in range(Bt)] for _ in range(N)]
            nxt_toks = np.full((N, Bt), ATTN_PAD, dtype=np.int64)
            gather_flat = np.zeros((N, Bt), dtype=np.int64)

            for i in range(N):
                cands_act: list[tuple[float, int, int, int]] = []  # (score, nxt_node, prev_b, tok)
                for b in range(Bt):
                    nd = int(act_nodes[i, b])
                    if nd < 0:
                        continue
                    sc_b = float(act_scores[i, b])
                    lp_b = lp[i, b]
                    row_tr = trans[nd]
                    for tk in v_toks[nd]:
                        nxt_nd = int(row_tr[tk])
                        n_sc = sc_b + float(lp_b[tk])
                        if nxt_nd <= -2:
                            si = -(nxt_nd + 2)
                            trie_fin[i].append((n_sc, act_seqs[i][b], si))
                        else:
                            cands_act.append((n_sc, nxt_nd, b, tk))
                if len(trie_fin[i]) > top_fin * 2:
                    trie_fin[i].sort(key=lambda x: -x[0])
                    trie_fin[i] = trie_fin[i][:top_fin]
                cands_act.sort(key=lambda x: -x[0])
                for nb_i, (n_sc, n_nd, pb, tk) in enumerate(cands_act[:Bt]):
                    nxt_scores[i, nb_i] = n_sc
                    nxt_nodes[i, nb_i] = n_nd
                    nxt_seqs[i][nb_i] = act_seqs[i][pb] + (tk,)
                    nxt_toks[i, nb_i] = tk
                    gather_flat[i, nb_i] = i * Bt + pb
                for nb_i in range(len(cands_act[:Bt]), Bt):
                    gather_flat[i, nb_i] = i * Bt

            act_scores = nxt_scores
            act_nodes = nxt_nodes
            act_seqs = nxt_seqs
            if np.any(act_nodes >= 0):
                self_kvs_t = _gather_self_kv(self_kvs_t, gather_flat.reshape(-1))
                tok_t = torch.from_numpy(nxt_toks.reshape(-1)).to(device=dev, dtype=torch.long)

        for i in range(N):
            trie_fin[i].sort(key=lambda x: -x[0])
            trie_fin[i] = trie_fin[i][:top_fin]

        # --- Pass 2: Unconstrained beam (`beam_free`, allowing immediate `""` = EOS!) ---
        Bf = beam_free
        mem_kvs_f = _expand_mem_kv(Bf)
        self_kvs_f = None
        tok_f = torch.full((N * Bf,), ATTN_BOS, dtype=torch.long, device=dev)
        f_scores = np.full((N, Bf), -1e9, dtype=np.float64)
        f_scores[:, 0] = 0.0
        f_active = np.zeros((N, Bf), dtype=bool)
        f_active[:, 0] = True
        f_seqs: list[list[tuple[int, ...]]] = [[() for _ in range(Bf)] for _ in range(N)]
        free_fin: list[list[tuple[float, tuple[int, ...]]]] = [[] for _ in range(N)]
        k_top = Bf + 2

        for step in range(MAX_DEC_STEPS):
            if not np.any(f_active):
                break
            logits, self_kvs_f = self.decode_step(tok_f, step, mem_kvs_f, self_kvs_f)
            lp = F.log_softmax(logits, dim=-1)
            # Mask PAD and BOS so unconstrained beam only emits valid printable chars + EOS
            lp[:, ATTN_PAD] = -1e9
            lp[:, ATTN_BOS] = -1e9
            top_v, top_i = lp.topk(k_top, dim=-1)
            tv_np = top_v.view(N, Bf, k_top).cpu().numpy()
            ti_np = top_i.view(N, Bf, k_top).cpu().numpy()
            eos_lp_np = lp[:, ATTN_EOS].view(N, Bf).cpu().numpy()

            nxt_scores = np.full((N, Bf), -1e9, dtype=np.float64)
            nxt_active = np.zeros((N, Bf), dtype=bool)
            nxt_seqs: list[list[tuple[int, ...]]] = [[() for _ in range(Bf)] for _ in range(N)]
            nxt_toks = np.full((N, Bf), ATTN_PAD, dtype=np.int64)
            gather_flat = np.zeros((N, Bf), dtype=np.int64)

            for i in range(N):
                # Always include empty-string `""` (immediate EOS at step 0) in free_fin for clean empty-box LLR!
                if step == 0:
                    free_fin[i].append((float(eos_lp_np[i, 0]), ()))
                cands_f: list[tuple[float, int, int]] = []
                for b in range(Bf):
                    if not f_active[i, b]:
                        continue
                    sc_b = float(f_scores[i, b])
                    for ki in range(k_top):
                        tk = int(ti_np[i, b, ki])
                        n_sc = sc_b + float(tv_np[i, b, ki])
                        if tk == ATTN_EOS:
                            free_fin[i].append((n_sc, f_seqs[i][b]))
                        else:
                            cands_f.append((n_sc, b, tk))
                cands_f.sort(key=lambda x: -x[0])
                # Stop expanding any hypothesis already worse than the 4th finished hypothesis
                fin_cutoff = sorted((x[0] for x in free_fin[i]), reverse=True)[Bf - 1] if len(free_fin[i]) >= Bf else -1e9
                n_kept = 0
                for n_sc, pb, tk in cands_f:
                    if n_kept >= Bf or n_sc < fin_cutoff - 1.0:
                        break
                    nxt_scores[i, n_kept] = n_sc
                    nxt_active[i, n_kept] = True
                    nxt_seqs[i][n_kept] = f_seqs[i][pb] + (tk,)
                    nxt_toks[i, n_kept] = tk
                    gather_flat[i, n_kept] = i * Bf + pb
                    n_kept += 1
                for nb_i in range(n_kept, Bf):
                    gather_flat[i, nb_i] = i * Bf

            f_scores = nxt_scores
            f_active = nxt_active
            f_seqs = nxt_seqs
            if np.any(f_active):
                self_kvs_f = _gather_self_kv(self_kvs_f, gather_flat.reshape(-1))
                tok_f = torch.from_numpy(nxt_toks.reshape(-1)).to(device=dev, dtype=torch.long)

        for i in range(N):
            free_fin[i].sort(key=lambda x: -x[0])
            free_fin[i] = free_fin[i][: Bf * 2]
        return trie_fin, free_fin


# ---------------------------------------------------------------------------
# Proposal extraction from unified dense 8-ch predictions
# ---------------------------------------------------------------------------


def extract_proposals(
    dense_8ch: np.ndarray,
    prob_thr: float = 0.35,
    min_core_px: int = 3,
    dense_stride: int = DENSE_STRIDE,
) -> list[dict]:
    """Extract oriented box proposals (in full-res `3.0 ft/px` `(cx_px, cy_px)` coordinates) from stride-2
    dense 8-ch `ZoneSpotter` predictions (`6.0 ft/px`), storing separate `box_logit` and `core_logit`
    for nested-OOF 4-parameter logistic calibration."""
    H, W = dense_8ch.shape[1], dense_8ch.shape[2]
    if H == 0 or W == 0:
        return []
    box_l = dense_8ch[0]
    core_l = dense_8ch[1]
    p_box = _sigmoid(box_l)
    p_core = _sigmoid(core_l)
    if float(p_core.max()) <= prob_thr:
        return []

    core_bin = ((p_core > prob_thr) & (p_box > prob_thr)).astype(np.uint8)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(core_bin, connectivity=8)
    if n_cc <= 1:
        return []

    raw_props: list[dict] = []
    scale_full_px = OFFSET_SCALE_FT / DETECT_FT_PER_PX
    s_f = float(dense_stride)
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_core_px:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        ly, lx = np.nonzero(lab[y0 : y0 + bh_c, x0 : x0 + bw_c] == cid)
        ys = ly + y0
        xs = lx + x0
        w_pix = p_core[ys, xs].astype(np.float64)
        w_sum = max(float(w_pix.sum()), 1e-6)
        xs_full = (xs.astype(np.float64) + 0.5) * s_f - 0.5
        ys_full = (ys.astype(np.float64) + 0.5) * s_f - 0.5
        cx = float(((xs_full + dense_8ch[2, ys, xs] * scale_full_px) * w_pix).sum() / w_sum)
        cy = float(((ys_full + dense_8ch[3, ys, xs] * scale_full_px) * w_pix).sum() / w_sum)
        lw = float(np.clip((dense_8ch[4, ys, xs] * w_pix).sum() / w_sum, -2.4, 2.0))
        lh = float(np.clip((dense_8ch[5, ys, xs] * w_pix).sum() / w_sum, -1.6, 2.0))
        w_ft = float(np.clip(BOX_W_REF_FT * math.exp(lw), 24.0, 1600.0))
        h_ft = float(np.clip(BOX_H_REF_FT * math.exp(lh), 24.0, 600.0))
        c2 = float((dense_8ch[6, ys, xs] * w_pix).sum() / w_sum)
        s2 = float((dense_8ch[7, ys, xs] * w_pix).sum() / w_sum)
        oc = min(1.0, math.hypot(c2, s2))
        ang_deg = float(0.5 * math.degrees(math.atan2(s2, c2))) if oc >= 0.50 else 0.0
        b_log = float(box_l[ys, xs].mean())
        c_log = float(core_l[ys, xs].max())
        raw_props.append({
            "cx_px": cx, "cy_px": cy, "w_ft": w_ft, "h_ft": h_ft,
            "angle_deg": ang_deg, "orient_conf": oc,
            "box_logit": b_log, "core_logit": c_log,
            "det_logit": 0.5 * b_log + 0.5 * c_log,
            "det_score": float(0.5 * p_box[ys, xs].mean() + 0.5 * float(p_core[ys, xs].max())),
            "ys": ys, "xs": xs,
        })

    if len(raw_props) <= 1:
        for p in raw_props:
            p.pop("ys", None); p.pop("xs", None)
        return raw_props

    # Merge split cores that vote for the SAME physical box (`iou >= 0.40` or `iomin >= 0.60`)
    raw_props.sort(key=lambda d: -d["det_logit"])
    merged: list[dict] = []
    used = [False] * len(raw_props)
    for i in range(len(raw_props)):
        if used[i]:
            continue
        pi = raw_props[i]
        group_ys = [pi["ys"]]
        group_xs = [pi["xs"]]
        used[i] = True
        for j in range(i + 1, len(raw_props)):
            if used[j]:
                continue
            pj = raw_props[j]
            iou, iomin = obb_overlap(
                pi["cx_px"] * DETECT_FT_PER_PX, -pi["cy_px"] * DETECT_FT_PER_PX, pi["w_ft"], pi["h_ft"], pi["angle_deg"],
                pj["cx_px"] * DETECT_FT_PER_PX, -pj["cy_px"] * DETECT_FT_PER_PX, pj["w_ft"], pj["h_ft"], pj["angle_deg"],
            )
            if iou >= 0.40:
                group_ys.append(pj["ys"])
                group_xs.append(pj["xs"])
                used[j] = True
        if len(group_ys) == 1:
            merged.append({k: v for k, v in pi.items() if k not in ("ys", "xs")})
        else:
            ys = np.concatenate(group_ys)
            xs = np.concatenate(group_xs)
            w_pix = p_core[ys, xs].astype(np.float64)
            w_sum = max(float(w_pix.sum()), 1e-6)
            xs_full = (xs.astype(np.float64) + 0.5) * s_f - 0.5
            ys_full = (ys.astype(np.float64) + 0.5) * s_f - 0.5
            cx = float(((xs_full + dense_8ch[2, ys, xs] * scale_full_px) * w_pix).sum() / w_sum)
            cy = float(((ys_full + dense_8ch[3, ys, xs] * scale_full_px) * w_pix).sum() / w_sum)
            lw = float(np.clip((dense_8ch[4, ys, xs] * w_pix).sum() / w_sum, -2.4, 2.0))
            lh = float(np.clip((dense_8ch[5, ys, xs] * w_pix).sum() / w_sum, -1.6, 2.0))
            c2 = float((dense_8ch[6, ys, xs] * w_pix).sum() / w_sum)
            s2 = float((dense_8ch[7, ys, xs] * w_pix).sum() / w_sum)
            oc = min(1.0, math.hypot(c2, s2))
            b_log = float(box_l[ys, xs].mean())
            c_log = float(core_l[ys, xs].max())
            merged.append({
                "cx_px": cx, "cy_px": cy,
                "w_ft": float(np.clip(BOX_W_REF_FT * math.exp(lw), 24.0, 1600.0)),
                "h_ft": float(np.clip(BOX_H_REF_FT * math.exp(lh), 24.0, 600.0)),
                "angle_deg": float(0.5 * math.degrees(math.atan2(s2, c2))) if oc >= 0.50 else 0.0,
                "orient_conf": oc,
                "box_logit": b_log, "core_logit": c_log,
                "det_logit": 0.5 * b_log + 0.5 * c_log,
                "det_score": float(0.5 * p_box[ys, xs].mean() + 0.5 * float(p_core[ys, xs].max())),
            })
    merged.sort(key=lambda d: -d["det_logit"])
    return merged


# ---------------------------------------------------------------------------
# Realistic 3-Ch Synthetic Scene & Strip Generator (Matched to Empirical Real Boxes)
# ---------------------------------------------------------------------------


def _synthesize_lines_and_inknet_dim(text_u8: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Given clean `text_u8` (uint8 0..255), synthesize realistic crossing parcel/border lines in `raw_u8`
    AND simulate `InkNet` crossing-dimming (`x0.0..0.45` on 30-55% of intersections) in `out_txt` so the
    3-ch recognizer learns to trust `x_text` for clean ink while recovering crossed strokes from `x_raw`!"""
    H, W = text_u8.shape
    lines = np.zeros((H, W), dtype=np.uint8)
    if rng.random() < 0.78:
        n_lines = int(rng.integers(1, 5))
        for _ in range(n_lines):
            thick = int(rng.choice([1, 2, 2, 3, 5]))
            mode = int(rng.integers(0, 3))
            if mode == 0:  # horizontal or near-horizontal parcel line
                y = int(rng.integers(2, max(3, H - 2)))
                dy = int(rng.integers(-6, 7))
                cv2.line(lines, (0, y), (W - 1, int(np.clip(y + dy, 0, H - 1))), 255, thick)
            elif mode == 1:  # vertical or near-vertical parcel/block line
                x = int(rng.integers(2, max(3, W - 2)))
                dx = int(rng.integers(-6, 7))
                cv2.line(lines, (x, 0), (int(np.clip(x + dx, 0, W - 1)), H - 1), 255, thick)
            else:  # diagonal line
                p1 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
                p2 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
                cv2.line(lines, p1, p2, 255, thick)
    raw_u8 = np.maximum(text_u8, lines)
    out_txt = text_u8.copy()
    if lines.any() and rng.random() < 0.55:
        cross = (text_u8 > 20) & (lines > 120)
        if cross.any():
            keep_f = float(rng.uniform(0.10, 0.55))
            out_txt[cross] = np.rint(out_txt[cross].astype(np.float32) * keep_f).astype(np.uint8)
    # Simulate faint/partial InkNet line leakage stubs (`alpha=0.25..0.85`) in BOTH `x_text` and `x_raw`
    # so the recognizer learns NOT to misread touching vertical parcel borders as leading `'1'` (`50-X -> 150-X`)!
    if lines.any() and rng.random() < 0.35:
        leak_f = float(rng.uniform(0.25, 0.85))
        stub_mask = np.zeros((H, W), dtype=np.uint8)
        for _ in range(int(rng.integers(1, 3))):
            sx = int(rng.integers(0, W))
            sy = int(rng.integers(0, H))
            sw = int(rng.integers(3, max(4, min(28, W))))
            sh = int(rng.integers(6, max(7, min(36, H))))
            stub_mask[max(0, sy - sh // 2) : min(H, sy + sh // 2), max(0, sx - sw // 2) : min(W, sx + sw // 2)] = 1
        leak_px = (lines > 120) & (stub_mask > 0)
        if leak_px.any():
            out_txt[leak_px] = np.maximum(out_txt[leak_px], np.rint(lines[leak_px].astype(np.float32) * leak_f).astype(np.uint8))
    # Occasional 1-px scan ink-bleed / contrast erosion augmentation
    if rng.random() < 0.20:
        k2 = np.ones((2, 2), dtype=np.uint8)
        if rng.random() < 0.55:
            out_txt = cv2.dilate(out_txt, k2, iterations=1)
            raw_u8 = cv2.dilate(raw_u8, k2, iterations=1)
        else:
            out_txt = cv2.erode(out_txt, k2, iterations=1)
    return out_txt, raw_u8


def _random_oov_string(rng: np.random.Generator) -> str:
    """Diverse OOV uppercase strings (SF street names, 3-4 digit block numbers, and random alphanumeric strings)
    so the 2D-Attention recognizer learns general character-level OCR instead of memorizing templates!"""
    r = rng.random()
    if r < 0.35:
        return str(int(rng.integers(100, 9500)))
    if r < 0.70:
        return _STREET_NAMES[int(rng.integers(len(_STREET_NAMES)))]
    # Random character-diverse uppercase string (`3..12` chars) covering all letters, digits, `-`, `/`
    pool = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-/"
    L = int(rng.integers(3, 12))
    chars = [pool[int(rng.integers(len(pool)))] for _ in range(L)]
    if L >= 6 and rng.random() < 0.45:
        chars[int(rng.integers(2, L - 2))] = " "
    return "".join(chars).strip()


class _SynthSceneGen:
    """Generates 2-ch `[x_text, x_raw]` synthetic map scenes & 3-ch `[x_text, x_raw, mask]` warm-up strips
    matched to the empirical size distribution of audited SF human boxes!"""

    def __init__(self, glyph_bank: glyphbank.GlyphBank | None = None):
        self.fonts = [p for p in _CANDIDATE_FONTS if Path(p).is_file()]
        self._fc: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        seen_c: set[str] = set()
        merged_codes: list[str] = []
        for src_list in (
            _BASE_CODES,
            era_code_vocabulary("2000-digital-zoning"),
            era_code_vocabulary("2000-digital-height"),
        ):
            for c in src_list:
                if c not in seen_c and len(encode_text(c)) > 0:
                    seen_c.add(c)
                    merged_codes.append(c)
        self.codes = merged_codes
        self.glyph_bank = glyph_bank
        # Default empirical real box heights (ft) before fold-specific stats are set
        self._real_h_ft = np.array([70.0, 82.0, 95.0, 112.0, 132.0], dtype=np.float32)

    def set_glyph_bank(self, bank: glyphbank.GlyphBank | None) -> None:
        self.glyph_bank = bank

    def set_real_box_stats(self, box_h_ft: np.ndarray) -> None:
        valid = box_h_ft[np.isfinite(box_h_ft) & (box_h_ft >= 35.0) & (box_h_ft <= 260.0)]
        if len(valid) >= 10:
            self._real_h_ft = valid.astype(np.float32)

    def _font(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        k = (path, size)
        if k not in self._fc:
            self._fc[k] = ImageFont.truetype(path, size)
        return self._fc[k]

    def _render_tight_glyph_patch(
        self,
        text: str | tuple[str, ...],
        cap_h_px: int,
        rng: np.random.Generator,
        *,
        stacked: bool = False,
        letter_space: int = 0,
        use_glyph_bank: bool = False,
    ) -> np.ndarray:
        """Render `text` (1, 2, or 3 lines) tightly cropped to its exact inked bounding box `(gh, gw)` uint8."""
        if isinstance(text, tuple):
            lines_g = list(text)
            first_s = text[0]
        elif stacked and ("/" in text or "-" in text or " " in text):
            sep = "/" if "/" in text else (" " if " " in text else "-")
            p0, p1 = text.split(sep, 1)
            lines_g = [p0 + ("-" if sep == "-" else ("/" if sep == "/" else "")), p1]
            first_s = text
        else:
            lines_g = [text]
            first_s = text

        if use_glyph_bank and self.glyph_bank is not None and rng.random() < 0.65:
            # Fix P1-3: use exact `_HEIGHT_CODE` regex, never `first_s[0].isdigit()` (which mis-tagged `24TH MISSION`!)
            full_s = "".join(lines_g).strip().upper()
            is_h = bool(codes._HEIGHT_CODE.fullmatch(full_s)) or (full_s == "OS") or full_s.startswith("HZ-")
            st_g = "height" if is_h else ("zoning_modern" if rng.random() < 0.85 else "zoning_historic")
            rend = self.glyph_bank.render_lines(
                lines_g, max(12, cap_h_px), st_g, rng,
                letter_space_px=float(letter_space) if letter_space > 0 else None,
            )
            if rend is not None and rend.size > 0 and rend.shape[0] >= 6 and rend.shape[1] >= 4:
                return rend

        fsz = max(12, int(round(cap_h_px / 0.76)))
        f = self._font(self.fonts[int(rng.integers(len(self.fonts)))], fsz) if self.fonts else ImageFont.load_default()
        stroke = 0 if fsz < 20 else (int(rng.choice([0, 1])) if fsz < 32 else int(rng.choice([1, 1, 2])))

        # Compute tight canvas size dynamically
        cw = max(128, int(max(len(ln) for ln in lines_g) * (fsz + letter_space) * 1.3 + 48))
        ch = max(64, int(len(lines_g) * fsz * 1.6 + 48))
        tmp = Image.new("L", (cw, ch), 0)
        dr = ImageDraw.Draw(tmp)
        ox, oy = cw * 0.5, ch * 0.5
        if len(lines_g) > 1:
            bbs = [dr.textbbox((0, 0), ln, font=f) for ln in lines_g]
            ws = [max(2, b[2] - b[0]) for b in bbs]
            hs = [max(4, b[3] - b[1]) for b in bbs]
            gap = max(2, int(round(fsz * rng.uniform(0.16, 0.30))))
            tot_h = sum(hs) + gap * (len(lines_g) - 1)
            y_cur = oy - tot_h * 0.5
            for ln, b, wi, hi in zip(lines_g, bbs, ws, hs):
                dr.text((ox - wi * 0.5 - b[0], y_cur - b[1]), ln, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
                y_cur += hi + gap
        elif letter_space > 0 and len(lines_g[0]) > 1:
            s0 = lines_g[0]
            bbs = [dr.textbbox((0, 0), c, font=f) for c in s0]
            ws = [max(4, b[2] - b[0]) for b in bbs]
            hs = [max(4, b[3] - b[1]) for b in bbs]
            tw_c = sum(ws) + letter_space * (len(s0) - 1)
            x_cur = ox - tw_c * 0.5
            for c, b, wi, hi in zip(s0, bbs, ws, hs):
                dr.text((x_cur - b[0], oy - hi * 0.5 - b[1]), c, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
                x_cur += wi + letter_space
        else:
            s0 = lines_g[0]
            b = dr.textbbox((0, 0), s0, font=f)
            tw_c, th_c = b[2] - b[0], b[3] - b[1]
            dr.text((ox - tw_c * 0.5 - b[0], oy - th_c * 0.5 - b[1]), s0, fill=255, font=f, stroke_width=stroke, stroke_fill=255)

        arr = np.asarray(tmp, dtype=np.uint8)
        nz_y, nz_x = np.nonzero(arr > 8)
        if len(nz_y) >= 4:
            return arr[int(nz_y.min()) : int(nz_y.max()) + 1, int(nz_x.min()) : int(nz_x.max()) + 1]
        return np.zeros((16, 24), dtype=np.uint8)

    def _stamp_patch(
        self, canvas: np.ndarray, glyph: np.ndarray, cx: float, cy: float, ang_deg: float
    ) -> None:
        gh, gw = glyph.shape
        ox, oy = gw * 0.5, gh * 0.5
        M = cv2.getRotationMatrix2D((ox, oy), ang_deg, 1.0)
        M[0, 2] += cx - ox
        M[1, 2] += cy - oy
        rot = cv2.warpAffine(glyph, M, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
        np.maximum(canvas, rot, out=canvas)

    def sample_tile(self, rng: np.random.Generator) -> dict:
        """Generate one 3-ch `[x_text, x_raw, x_zbd]` synthetic scene `(3, PATCH_PX, PATCH_PX)` with exact per-box
        normalized regression weights, tight `0.42w x 0.30h` cores, realistic background + between-code `x_zbd`
        zoning borders (`x_zbd <= x_raw`), simulated `InkNet` text dimming, and OOV + empty distractors."""
        code_txt_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        code_raw_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        neg_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        zbd_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        raw_div_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        t_box = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        t_core = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        t_off = np.zeros((2, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        t_size = np.zeros((2, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        t_ori = np.zeros((2, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        w_reg = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        m_in_full = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)

        grid_ang = float(rng.choice([0.0, 0.0, 7.5, -37.0, 37.0, 45.0, -45.0]) + rng.uniform(-3.0, 3.0))
        # Draw realistic thick background zoning borders (`4..9 px`, straight & stair-step) across 80% of tiles
        # (including over empty/distractor regions so `x_zbd > 0` NEVER becomes a shortcut for `code nearby`!)
        if rng.random() < 0.80:
            g_rad = math.radians(-grid_ang)
            cg, sg = math.cos(g_rad), math.sin(g_rad)
            for _ in range(int(rng.integers(2, 6))):
                thick = int(rng.integers(4, 9))
                val_z = int(rng.integers(190, 256))
                cx_z = float(rng.uniform(20, PATCH_PX - 20))
                cy_z = float(rng.uniform(20, PATCH_PX - 20))
                orth = rng.random() < 0.5
                ux, uy = (-sg, cg) if orth else (cg, sg)
                p1 = (int(round(cx_z - 220 * ux)), int(round(cy_z - 220 * uy)))
                p2 = (int(round(cx_z + 220 * ux)), int(round(cy_z + 220 * uy)))
                if rng.random() < 0.45:
                    # L-shaped / stair-stepped zoning border
                    pm = (int(round(cx_z)), int(round(cy_z)))
                    vx, vy = (-uy, ux)
                    p3 = (int(round(cx_z + float(rng.choice([-1, 1])) * 180 * vx)), int(round(cy_z + float(rng.choice([-1, 1])) * 180 * vy)))
                    cv2.line(zbd_img, p1, pm, val_z, thick)
                    cv2.line(zbd_img, pm, p3, val_z, thick)
                else:
                    cv2.line(zbd_img, p1, p2, val_z, thick)
        if rng.random() < 0.55:
            for _ in range(int(rng.integers(2, 8))):
                p1 = (int(rng.integers(4, PATCH_PX - 4)), int(rng.integers(4, PATCH_PX - 4)))
                p2 = (int(np.clip(p1[0] + rng.integers(-16, 17), 0, PATCH_PX - 1)), int(np.clip(p1[1] + rng.integers(-16, 17), 0, PATCH_PX - 1)))
                cv2.line(neg_img, p1, p2, int(rng.integers(45, 130)), int(rng.choice([1, 2])))

        neg_boxes: list[tuple[float, float, float, float, float, list[int]]] = []
        # Dense realistic SF block numbers & street names scaled for `PATCH_PX=352` (1.89x area vs 256)
        for _ in range(int(rng.integers(11, 20))):
            blk = str(int(rng.integers(100, 8999)))
            bx, by = float(rng.uniform(18, PATCH_PX - 18)), float(rng.uniform(18, PATCH_PX - 18))
            cap_b = int(rng.integers(9, 17))
            ang_b = grid_ang if rng.random() < 0.70 else 0.0
            g_b = self._render_tight_glyph_patch(blk, cap_b, rng, use_glyph_bank=(rng.random() < 0.35))
            self._stamp_patch(neg_img, g_b, bx, by, ang_b)
            neg_boxes.append((bx, by, max(45.0, (g_b.shape[1] + 6) * DETECT_FT_PER_PX), max(36.0, (g_b.shape[0] + 6) * DETECT_FT_PER_PX), -ang_b, encode_text(blk)))
        for _ in range(int(rng.integers(6, 13))):
            st = _STREET_NAMES[int(rng.integers(len(_STREET_NAMES)))]
            sx, sy = float(rng.uniform(24, PATCH_PX - 24)), float(rng.uniform(24, PATCH_PX - 24))
            cap_s = int(rng.integers(9, 16))
            ang_s = grid_ang + float(rng.choice([0.0, 90.0]))
            g_s = self._render_tight_glyph_patch(st, cap_s, rng, use_glyph_bank=(rng.random() < 0.25))
            self._stamp_patch(neg_img, g_s, sx, sy, ang_s)
            neg_boxes.append((sx, sy, max(60.0, (g_s.shape[1] + 6) * DETECT_FT_PER_PX), max(36.0, (g_s.shape[0] + 6) * DETECT_FT_PER_PX), -ang_s, encode_text(st)))
        for _ in range(3):
            ex, ey = float(rng.uniform(28, PATCH_PX - 28)), float(rng.uniform(28, PATCH_PX - 28))
            neg_boxes.append((ex, ey, float(rng.uniform(80.0, 240.0)), float(rng.uniform(45.0, 100.0)), float(rng.uniform(-90.0, 90.0)), []))

        yy_d, xx_d = np.mgrid[0:DENSE_PATCH_PX, 0:DENSE_PATCH_PX].astype(np.float32)
        xx_full = (xx_d + 0.5) * float(DENSE_STRIDE) - 0.5
        yy_full = (yy_d + 0.5) * float(DENSE_STRIDE) - 0.5
        n_codes = int(rng.choice([5, 6, 6, 7, 8]))
        pos_boxes: list[dict] = []
        placed_boxes: list[tuple[float, float, float, float, float]] = []

        for _ in range(n_codes):
            r_kind = rng.random()
            letter_space = 0
            stacked = False
            # Sample cap height directly from the empirical real-box height distribution (`self._real_h_ft`)!
            h_ft_emp = float(self._real_h_ft[int(rng.integers(len(self._real_h_ft)))]) * float(rng.uniform(0.85, 1.15))
            if r_kind < 0.18:
                code: str | tuple[str, ...] = str(rng.choice([
                    "P", "P", "P", "OS", "OS", "OS", "C-M", "C-2", "C-3-O", "C-3-G",
                    "NC-1", "RC-4", "CRNC", "CCB", "CVR", "40-X", "40-I", "50-X", "55-X", "80-X",
                    "80-D", "80-E", "RH-1", "RH-2", "RH-3", "RM-1", "RM-2", "RM-3", "350-S",
                    "HZ-1A", "HZ-3", "HZ-4A", "HZ-5", "HZ-6", "28-X", "118-K", "130-V",
                ]))
                cap_h = int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * 0.72), 14, 36))
            elif r_kind < 0.32:
                # Wide printed NCDs (`NORTH BEACH NCD`, `24TH-MISSION NCD`, `WEST PORTAL AVENUE NCD`, etc.)
                code = _LONG_NCD_STRIPS[int(rng.integers(len(_LONG_NCD_STRIPS)))]
                cap_h = int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * 0.72), 16, 30))
                letter_space = int(rng.integers(2, 10)) if rng.random() < 0.45 else 0
            elif r_kind < 0.54:
                code = _STACKED_EXAMPLES[int(rng.integers(len(_STACKED_EXAMPLES)))]
                cap_h = int(np.clip(round((h_ft_emp / DETECT_FT_PER_PX) * rng.uniform(0.75, 1.05)), 14, 34))
            elif r_kind < 0.78:
                code = self.codes[int(rng.integers(len(self.codes)))]
                cap_h = int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * 0.85), 18, 44)) if len(code) <= 6 else int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * 0.70), 15, 28))
                letter_space = int(rng.integers(4, 16)) if (len(code) <= 6 and rng.random() < 0.50) else 0
            else:
                code = self.codes[int(rng.integers(len(self.codes)))]
                stacked = ("-" in code and code[0].isdigit() and rng.random() < 0.28) or ("/" in code and rng.random() < 0.35)
                cap_h = int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * (0.55 if stacked else 0.78)), 14, 34))

            if isinstance(code, tuple):
                parts = list(code)
                ctc_str = ""
                for idx_p, p_s in enumerate(parts):
                    if idx_p == 0:
                        ctc_str = p_s
                    elif ctc_str.endswith("-") or ctc_str.endswith("/") or p_s.startswith("-"):
                        ctc_str += p_s
                    else:
                        ctc_str += " " + p_s
            else:
                ctc_str = str(code)
            toks = encode_text(ctc_str)
            if not toks or len(toks) >= MAX_DEC_STEPS:
                continue

            glyph = self._render_tight_glyph_patch(code, cap_h, rng, stacked=stacked, letter_space=letter_space, use_glyph_bank=True)
            max_span_px = float(PATCH_PX - 24)
            if glyph.shape[1] + 4.0 > max_span_px or glyph.shape[0] + 4.0 > max_span_px:
                s_fit = min((max_span_px - 4.0) / max(float(glyph.shape[1]), 1.0), (max_span_px - 4.0) / max(float(glyph.shape[0]), 1.0))
                nw = max(4, int(round(glyph.shape[1] * s_fit)))
                nh = max(4, int(round(glyph.shape[0] * s_fit)))
                if nh < 10 or nw < 8:
                    continue
                glyph = cv2.resize(glyph, (nw, nh), interpolation=cv2.INTER_AREA)
            w_px = max(14.0, float(glyph.shape[1]) + 4.0)
            h_px = max(14.0, float(glyph.shape[0]) + 4.0)
            if w_px > PATCH_PX - 16 or h_px > PATCH_PX - 16:
                continue

            ang = float(rng.choice([0.0, 0.0, 7.5, 90.0, 37.0, -37.0, 45.0, -45.0]) + rng.uniform(-6.0, 6.0))
            cw_deg = -ang
            rad = math.radians(cw_deg)
            hx = 0.5 * (abs(w_px * math.cos(rad)) + abs(h_px * math.sin(rad)))
            hy = 0.5 * (abs(w_px * math.sin(rad)) + abs(h_px * math.cos(rad)))
            if hx >= PATCH_PX * 0.5 - 6.0 or hy >= PATCH_PX * 0.5 - 6.0:
                continue

            placed = False
            wall_to_draw = None
            wall_is_thin_raw = False
            if placed_boxes and rng.random() < 0.55:
                px0, py0, pw0, ph0, pa0 = placed_boxes[-1]
                cw_deg = pa0
                ang = -cw_deg
                rad = math.radians(cw_deg)
                hx = 0.5 * (abs(w_px * math.cos(rad)) + abs(h_px * math.sin(rad)))
                hy = 0.5 * (abs(w_px * math.sin(rad)) + abs(h_px * math.cos(rad)))
                sgn = float(rng.choice([-1.0, 1.0]))
                if rng.random() < 0.55:
                    # Horizontally side-by-side adjacent district codes (`100-G | 140-H`, `C-2 | RC-4`, `80-E | 130-F`)
                    # separated 50% by a thick `x_zbd` wall and 50% by a thin `x_raw`-only (`x_zbd=0`) vertical divider!
                    gap_px = float(rng.uniform(7.0, 16.0))
                    sep = 0.5 * (pw0 + w_px) + gap_px
                    jx_sep = float(rng.uniform(-2.0, 2.0))
                    jy_sep = float(rng.uniform(-5.0, 5.0))
                    cx = px0 + sgn * sep * math.cos(rad) + jx_sep
                    cy = py0 + sgn * sep * math.sin(rad) + jy_sep
                    # Exact post-jitter midpoint between box 0's edge and box 1's edge along the reading axis
                    dx_pair, dy_pair = cx - px0, cy - py0
                    proj_u = dx_pair * math.cos(rad) + dy_pair * math.sin(rad)
                    mid_u = 0.5 * (sgn * 0.5 * pw0 + (proj_u - sgn * 0.5 * w_px))
                    mid_v = 0.5 * (-dx_pair * math.sin(rad) + dy_pair * math.cos(rad))
                    wx_m = px0 + mid_u * math.cos(rad) - mid_v * math.sin(rad)
                    wy_m = py0 + mid_u * math.sin(rad) + mid_v * math.cos(rad)
                    wall_len = max(ph0, h_px) * float(rng.uniform(1.3, 2.4))
                    wall_to_draw = (
                        (int(round(wx_m - wall_len * math.sin(rad))), int(round(wy_m + wall_len * math.cos(rad)))),
                        (int(round(wx_m + wall_len * math.sin(rad))), int(round(wy_m - wall_len * math.cos(rad)))),
                    )
                    wall_is_thin_raw = bool(rng.random() < 0.50)
                else:
                    # Vertically parallel neighbor codes (`50-X / OS`, `RH-2 / RM-2`)
                    gap_px = float(rng.uniform(5.0, 12.0))
                    sep = 0.5 * (ph0 + h_px) + gap_px
                    cx = px0 - sgn * sep * math.sin(rad) + float(rng.uniform(-10.0, 10.0))
                    cy = py0 + sgn * sep * math.cos(rad) + float(rng.uniform(-10.0, 10.0))
                    if rng.random() < 0.65:
                        wx_m = px0 - sgn * (0.5 * ph0 + 0.5 * gap_px) * math.sin(rad)
                        wy_m = py0 + sgn * (0.5 * ph0 + 0.5 * gap_px) * math.cos(rad)
                        wall_len = max(pw0, w_px) * float(rng.uniform(1.0, 1.8))
                        wall_to_draw = (
                            (int(round(wx_m - wall_len * math.cos(rad))), int(round(wy_m - wall_len * math.sin(rad)))),
                            (int(round(wx_m + wall_len * math.cos(rad))), int(round(wy_m + wall_len * math.sin(rad)))),
                        )
                        wall_is_thin_raw = bool(rng.random() < 0.35)
                if cx - hx >= 4.0 and cx + hx <= PATCH_PX - 4.0 and cy - hy >= 4.0 and cy + hy <= PATCH_PX - 4.0:
                    if all(obb_overlap(cx, -cy, w_px + 3, h_px + 3, cw_deg, px, -py, pw + 3, ph + 3, pa)[0] == 0.0 for px, py, pw, ph, pa in placed_boxes):
                        placed = True
            if not placed:
                wall_to_draw = None
                wall_is_thin_raw = False
                for _try in range(14):
                    cx = float(rng.uniform(hx + 4.0, PATCH_PX - hx - 4.0))
                    cy = float(rng.uniform(hy + 4.0, PATCH_PX - hy - 4.0))
                    if all(obb_overlap(cx, -cy, w_px + 5, h_px + 5, cw_deg, px, -py, pw + 5, ph + 5, pa)[0] == 0.0 for px, py, pw, ph, pa in placed_boxes):
                        placed = True
                        break
            if not placed:
                continue

            # Clip-before-stamp guarantee: ONLY stamp after confirming bounds & non-overlap!
            # On 20% of codes, simulate heavy/full `InkNet` text dimming (`0.00..0.50`) in `x_text` while keeping `x_raw` intact!
            self._stamp_patch(code_raw_img, glyph, cx, cy, ang)
            if rng.random() < 0.20:
                dim_f = float(rng.uniform(0.0, 0.50))
                self._stamp_patch(code_txt_img, np.rint(glyph.astype(np.float32) * dim_f).astype(np.uint8), cx, cy, ang)
            else:
                self._stamp_patch(code_txt_img, glyph, cx, cy, ang)
            if wall_to_draw is not None:
                if wall_is_thin_raw:
                    cv2.line(raw_div_img, wall_to_draw[0], wall_to_draw[1], int(rng.integers(200, 256)), int(rng.integers(2, 4)))
                else:
                    cv2.line(zbd_img, wall_to_draw[0], wall_to_draw[1], int(rng.integers(200, 256)), int(rng.integers(4, 8)))
            placed_boxes.append((cx, cy, w_px, h_px, cw_deg))

            cv2.fillConvexPoly(m_in_full, _oriented_rect_poly(cx, cy, w_px, h_px, cw_deg), 1)
            cx_d = (cx + 0.5) / float(DENSE_STRIDE) - 0.5
            cy_d = (cy + 0.5) / float(DENSE_STRIDE) - 0.5
            w_d = w_px / float(DENSE_STRIDE)
            h_d = h_px / float(DENSE_STRIDE)

            box_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(box_m, _oriented_rect_poly(cx_d, cy_d, max(4.0, w_d), max(4.0, h_d), cw_deg), 1)
            bm = box_m > 0
            area_b = int(bm.sum())
            if area_b < 2:
                continue
            t_box[bm] = 1.0
            # Per-box area-normalized regression weight (`sum(w_reg[bm]) == 1.0` for EVERY box!)
            w_reg[bm] = 1.0 / float(area_b)

            # Geometry-aware `0.48w x 0.46h` core (min 4.0 cells = 24 ft): keeps side-by-side codes split while
            # spanning both lines of 2-line stacked labels & preserving tiny `P`/`OS` cores!
            core_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(core_m, _oriented_rect_poly(cx_d, cy_d, max(4.0, w_d * 0.48), max(4.0, h_d * 0.46), cw_deg), 1)
            cm = core_m > 0
            t_core[cm] = 1.0

            w_ft = w_px * DETECT_FT_PER_PX
            h_ft = h_px * DETECT_FT_PER_PX
            t_off[0, bm] = (cx - xx_full[bm]) * (DETECT_FT_PER_PX / OFFSET_SCALE_FT)
            t_off[1, bm] = (cy - yy_full[bm]) * (DETECT_FT_PER_PX / OFFSET_SCALE_FT)
            t_size[0, bm] = math.log(max(w_ft, 24.0) / BOX_W_REF_FT)
            t_size[1, bm] = math.log(max(h_ft, 24.0) / BOX_H_REF_FT)

            is_sq = _is_compact_square(w_px, h_px, ctc_str)
            if not is_sq:
                t_ori[0, bm] = math.cos(2.0 * rad)
                t_ori[1, bm] = math.sin(2.0 * rad)
            else:
                t_ori[0, bm] = 0.0
                t_ori[1, bm] = 0.0

            cy_i, cx_i = np.nonzero(cm)
            if len(cy_i) >= 2:
                pos_boxes.append({
                    "cx_px": cx, "cy_px": cy, "w_ft": w_ft, "h_ft": h_ft,
                    "cw_deg": cw_deg, "tokens": toks, "core_ys": cy_i, "core_xs": cx_i,
                    "is_square": is_sq, "is_real": False,
                })

        clean_negs = [
            nb for nb in neg_boxes
            if all(
                obb_overlap(nb[0] * 3, -nb[1] * 3, nb[2], nb[3], nb[4], pb["cx_px"] * 3, -pb["cy_px"] * 3, pb["w_ft"] + 30, pb["h_ft"] + 30, pb["cw_deg"])[0] == 0.0
                for pb in pos_boxes
            )
        ]

        if rng.random() < 0.80:
            neg_img[m_in_full > 0] = 0
        # Prevent background `zbd_img` from accidentally slicing right through the interior of a wide NCD
        zbd_img[m_in_full > 0] = np.where(rng.random() < 0.25, zbd_img[m_in_full > 0], 0)
        text_clean = np.maximum(code_txt_img, neg_img)
        text_img, raw_img = _synthesize_lines_and_inknet_dim(text_clean, rng)
        # Physical invariants: `x_raw` ALWAYS contains all undimmed code ink, thick `zbd` borders, & thin `raw_div_img`!
        raw_img = np.maximum(raw_img, code_raw_img)
        raw_img = np.maximum(raw_img, zbd_img)
        raw_img = np.maximum(raw_img, raw_div_img)
        if rng.random() < 0.30:
            sig_b = float(rng.uniform(0.3, 0.70))
            text_img = cv2.GaussianBlur(text_img, (3, 3), sigmaX=sig_b)
            raw_img = cv2.GaussianBlur(raw_img, (3, 3), sigmaX=sig_b)
            zbd_img = cv2.GaussianBlur(zbd_img, (3, 3), sigmaX=sig_b)
        x3 = np.stack([text_img, raw_img, zbd_img], axis=0).astype(np.float32) * (1.0 / 255.0)
        return {
            "x": x3, "t_box": t_box, "t_core": t_core,
            "t_off": t_off, "t_size": t_size, "t_ori": t_ori, "w_reg": w_reg,
            "pos_boxes": pos_boxes, "neg_boxes": clean_negs,
        }

    def sample_strip_batch(self, n: int, rng: np.random.Generator, oov_heavy: bool = False) -> tuple[np.ndarray, list[list[int]]]:
        """Fast pure-CPU generator of `(n, 3, ROI_H=48, ROI_W=256)` `[x_text, x_raw, in_box_mask]` strips matching
        `roi_rotate_differentiable`'s EXACT proportional framing, crossing-line `x_raw` + `InkNet` dimming,
        neighboring clutter outside `in_box_mask`, OOV strings, stacked 2/3-line codes, and empty strips!
        Set `oov_heavy=True` for fine-tuning anchor regularization (50% OOV + 20% empty + 30% confusable codes)."""
        out = np.zeros((n, 3, ROI_H, ROI_W), dtype=np.float32)
        toks_list: list[list[int]] = []
        xs_px = np.linspace(-0.5 * (ROI_W - 1), 0.5 * (ROI_W - 1), ROI_W, dtype=np.float32)
        ys_px = np.linspace(-0.5 * (ROI_H - 1), 0.5 * (ROI_H - 1), ROI_H, dtype=np.float32)

        for i in range(n):
            r_kind = rng.random()
            # Truly empty / dashed-line-only strips (`tokens=[]` -> `[EOS]`!)
            emp_p = 0.20 if oov_heavy else 0.08
            if r_kind < emp_p:
                blank_txt = np.zeros((ROI_H, ROI_W), dtype=np.uint8)
                txt_im, raw_im = _synthesize_lines_and_inknet_dim(blank_txt, rng)
                if rng.random() < 0.45:
                    for _ in range(int(rng.integers(1, 4))):
                        p1 = (int(rng.integers(0, ROI_W)), int(rng.integers(0, ROI_H)))
                        p2 = (int(np.clip(p1[0] + rng.integers(-14, 15), 0, ROI_W - 1)), int(np.clip(p1[1] + rng.integers(-10, 11), 0, ROI_H - 1)))
                        cv2.line(txt_im, p1, p2, int(rng.integers(30, 110)), 1)
                out[i, 0] = txt_im.astype(np.float32) * (1.0 / 255.0)
                out[i, 1] = raw_im.astype(np.float32) * (1.0 / 255.0)
                bw_p = float(rng.uniform(40.0, 180.0))
                bh_p = float(rng.uniform(0.46 * ROI_H, 0.79 * ROI_H))
                du = np.maximum(np.abs(xs_px)[None, :] - 0.5 * bw_p, 0.0)
                dv = np.maximum(np.abs(ys_px)[:, None] - 0.5 * bh_p, 0.0)
                out[i, 2] = np.clip(1.0 - np.hypot(du, dv) / 6.0, 0.0, 1.0)
                toks_list.append([])
                continue

            letter_space = 0
            stacked = False
            if oov_heavy:
                if r_kind < 0.70:
                    code: str | tuple[str, ...] = _random_oov_string(rng)
                    cap_h = int(rng.integers(14, 28))
                elif r_kind < 0.85:
                    code = str(rng.choice([
                        "RH-1", "RH-2", "RH-3", "RM-1", "RM-2", "RM-3", "RM-4",
                        "C-3-O", "C-3-G", "C-M", "NC-1", "RC-1", "CRNC", "CVR", "CCB", "M-1",
                        "350-S", "550-S", "55-X", "35-X", "80-D", "80-E", "80-X", "40-I", "105-F", "105-K",
                        "HZ-1A", "HZ-3", "HZ-4A", "HZ-5", "HZ-6", "28-X", "118-K", "130-V", "26-40-X",
                    ]))
                    cap_h = int(rng.integers(16, 32))
                else:
                    code = _LONG_NCD_STRIPS[int(rng.integers(len(_LONG_NCD_STRIPS)))]
                    cap_h = int(rng.integers(14, 26))
                    letter_space = int(rng.integers(2, 10)) if rng.random() < 0.45 else 0
            elif r_kind < 0.30:
                # 22% diverse OOV strings (SF streets + block numbers + random character-diverse strings)
                code: str | tuple[str, ...] = _random_oov_string(rng)
                cap_h = int(rng.integers(14, 28))
            elif r_kind < 0.44:
                code = str(rng.choice([
                    "P", "P", "P", "OS", "OS", "OS", "C-M", "C-2", "C-3-O", "C-3-G",
                    "NC-1", "RC-4", "CRNC", "CCB", "CVR", "40-X", "50-X", "55-X", "80-X",
                    "80-D", "80-E", "RH-1", "RH-2", "RH-3", "RM-1", "RM-2", "RM-3", "350-S", "550-S",
                ]))
                cap_h = int(rng.integers(18, 34))
            elif r_kind < 0.58:
                # 14% long multi-word printed NCDs (`12..22 chars`, aspect `8..14:1`) -> kills attention repetition loops!
                code = _LONG_NCD_STRIPS[int(rng.integers(len(_LONG_NCD_STRIPS)))]
                cap_h = int(rng.integers(14, 26))
                letter_space = int(rng.integers(2, 10)) if rng.random() < 0.45 else 0
            elif r_kind < 0.76:
                code = _STACKED_EXAMPLES[int(rng.integers(len(_STACKED_EXAMPLES)))]
                cap_h = int(rng.integers(14, 24))
            else:
                code = self.codes[int(rng.integers(len(self.codes)))]
                stacked = ("-" in code and code[0].isdigit() and rng.random() < 0.25) or ("/" in code and rng.random() < 0.35)
                letter_space = int(rng.integers(4, 14)) if (not stacked and len(code) <= 6 and rng.random() < 0.45) else 0
                cap_h = int(rng.integers(16, 36)) if len(code) <= 6 else int(rng.integers(14, 26))

            if isinstance(code, tuple):
                parts = list(code)
                ctc_str = ""
                for idx_p, p_s in enumerate(parts):
                    if idx_p == 0:
                        ctc_str = p_s
                    elif ctc_str.endswith("-") or ctc_str.endswith("/") or p_s.startswith("-"):
                        ctc_str += p_s
                    else:
                        ctc_str += " " + p_s
            else:
                ctc_str = str(code)
            toks = encode_text(ctc_str)
            if not toks or len(toks) >= MAX_DEC_STEPS:
                code = "40-X"; toks = encode_text(code); stacked = False; letter_space = 0

            raw_glyph = self._render_tight_glyph_patch(code, cap_h, rng, stacked=stacked, letter_space=letter_space, use_glyph_bank=True)
            gh, gw = raw_glyph.shape
            bw_ft = max(24.0, (float(gw) + 4.0) * DETECT_FT_PER_PX)
            bh_ft = max(24.0, (float(gh) + 4.0) * DETECT_FT_PER_PX)
            bw, bh, su, sv, _, _, taper = _roi_framing_scalar(bw_ft, bh_ft)

            tw = max(4, min(ROI_W - 4, int(round(gw * DETECT_FT_PER_PX * su))))
            th = max(4, min(ROI_H - 4, int(round(gh * DETECT_FT_PER_PX * sv))))
            scaled = cv2.resize(raw_glyph, (tw, th), interpolation=cv2.INTER_LINEAR)
            strip = np.zeros((ROI_H, ROI_W), dtype=np.uint8)
            x0 = (ROI_W - tw) // 2
            y0 = (ROI_H - th) // 2
            strip[y0 : y0 + th, x0 : x0 + tw] = scaled

            # Realistic detector shift/scale/angle jitter (`+-10%` shift, `0.86..1.14` scale, `+-9 deg`)!
            ox_s, oy_s = ROI_W * 0.5, ROI_H * 0.5
            jx_px = float(rng.uniform(-0.10, 0.10) * tw)
            jy_px = float(rng.uniform(-0.08, 0.08) * th)
            M_s = cv2.getRotationMatrix2D((ox_s, oy_s), float(rng.uniform(-9.0, 9.0)), float(rng.uniform(0.86, 1.14)))
            M_s[0, 2] += jx_px
            M_s[1, 2] += jy_px
            strip = cv2.warpAffine(strip, M_s, (ROI_W, ROI_H), flags=cv2.INTER_LINEAR, borderValue=0)

            # Add realistic neighboring block-number/street clutter OUTSIDE the box on 45% of strips!
            if rng.random() < 0.45:
                clut = str(int(rng.integers(100, 7999))) if rng.random() < 0.65 else _STREET_NAMES[int(rng.integers(len(_STREET_NAMES)))][:6]
                cg = self._render_tight_glyph_patch(clut, int(rng.integers(10, 16)), rng, use_glyph_bank=False)
                ch_c, cw_c = min(ROI_H - 2, cg.shape[0]), min(ROI_W // 4, cg.shape[1])
                if ch_c >= 6 and cw_c >= 6:
                    cg_r = cv2.resize(cg, (cw_c, ch_c))
                    side = int(rng.choice([-1, 1]))
                    cx_c = int(np.clip(x0 - cw_c - int(rng.integers(2, 10)) if side < 0 else x0 + tw + int(rng.integers(2, 10)), 0, ROI_W - cw_c))
                    cy_c = int(rng.integers(0, max(1, ROI_H - ch_c)))
                    strip[cy_c : cy_c + ch_c, cx_c : cx_c + cw_c] = np.maximum(strip[cy_c : cy_c + ch_c, cx_c : cx_c + cw_c], cg_r)

            txt_im, raw_im = _synthesize_lines_and_inknet_dim(strip, rng)
            if rng.random() < 0.30:
                sb = float(rng.uniform(0.3, 0.7))
                txt_im = cv2.GaussianBlur(txt_im, (3, 3), sigmaX=sb)
                raw_im = cv2.GaussianBlur(raw_im, (3, 3), sigmaX=sb)

            out[i, 0] = txt_im.astype(np.float32) * (1.0 / 255.0)
            out[i, 1] = raw_im.astype(np.float32) * (1.0 / 255.0)
            if rng.random() < 0.10:
                out[i, 2] = 0.5
            else:
                bw_p = max(14.0, bw * su * float(rng.uniform(0.90, 1.12)))
                bh_p = max(12.0, bh * sv * float(rng.uniform(0.90, 1.12)))
                du = np.maximum(np.abs(xs_px)[None, :] - 0.5 * bw_p, 0.0)
                dv = np.maximum(np.abs(ys_px)[:, None] - 0.5 * bh_p, 0.0)
                out[i, 2] = np.clip(1.0 - np.hypot(du, dv) / max(taper * su, 1.0), 0.0, 1.0)
            toks_list.append(toks)
        return out, toks_list


# ---------------------------------------------------------------------------
# Real 2-Ch `[x_text, x_raw]` Patch Sampling (Boxed Positives + Real Negatives)
# ---------------------------------------------------------------------------


def _sample_real_spotter_patches(
    crops: np.ndarray,
    indices: np.ndarray,
    is_pos: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
    box_w_ft: np.ndarray,
    box_h_ft: np.ndarray,
    box_angle_deg: np.ndarray,
    codes_arr: np.ndarray,
    encoded: list[list[int]],
    real_box_weight: float = 2.0,
    sibling_boxes_by_idx: dict[int, list[tuple[float, float, float, float, float, str, list[int], float]]] | None = None,
    box_dx_ft: np.ndarray | None = None,
    box_dy_ft: np.ndarray | None = None,
    sample_weights: np.ndarray | None = None,
) -> dict:
    """Warp `(B, 8, RAW_SIZE, RAW_SIZE)` dual crops onto 2-ch `(B, 2, PATCH_PX, PATCH_PX)` `[x_text, x_raw]` at
    `3.0 ft/px` with random 360-deg rotation, scale, and shift. Masks out-of-bounds crop corners from `m_box`/`m_core`,
    supports off-center `(box_dx_ft, box_dy_ft)` pseudo-boxes + per-sample weights, and projects sibling training boxes."""
    B = len(indices)
    raw = torch.from_numpy(crops[indices].astype(np.float32) * (1.0 / 255.0)).to(device)
    bw = box_w_ft[indices].astype(np.float32)
    bh = box_h_ft[indices].astype(np.float32)
    ba = box_angle_deg[indices].astype(np.float32)
    bdx = np.zeros(B, dtype=np.float32) if box_dx_ft is None else box_dx_ft[indices].astype(np.float32)
    bdy = np.zeros(B, dtype=np.float32) if box_dy_ft is None else box_dy_ft[indices].astype(np.float32)
    sw_b = np.full(B, float(real_box_weight), dtype=np.float32) if sample_weights is None else sample_weights.astype(np.float32)

    angles_np = np.deg2rad(rng.uniform(-180.0, 180.0, size=B).astype(np.float32))
    scales_np = rng.uniform(0.85, 1.15, size=B).astype(np.float32)
    shift_x_px = rng.uniform(-28.0, 28.0, size=B).astype(np.float32)
    shift_y_px = rng.uniform(-28.0, 28.0, size=B).astype(np.float32)
    # Fit even 1,170-ft NCDs cleanly inside `PATCH_PX` near `1.0x` scale and clamp shift so primary boxes NEVER drop!
    max_fit_ft = min(PATCH_PX * DETECT_FT_PER_PX * 0.92, 1080.0)
    ctr_p = (PATCH_PX - 1) * 0.5
    for b in range(B):
        if is_pos[b] and np.isfinite(bw[b]) and np.isfinite(bh[b]) and np.isfinite(ba[b]) and bw[b] > 0.0 and bh[b] > 0.0:
            span_b = max(float(bw[b]), float(bh[b]))
            if span_b * float(scales_np[b]) > max_fit_ft:
                scales_np[b] = float(np.clip(max_fit_ft / span_b * rng.uniform(0.93, 1.00), 0.58, 1.00))
            sc_b = float(scales_np[b])
            ang_b = float(angles_np[b])
            ca_b, sa_b = math.cos(ang_b), math.sin(ang_b)
            pw_s, ph_s = float(bw[b] * sc_b), float(bh[b] * sc_b)
            pth = float(np.deg2rad(ba[b]) - ang_b)
            phx = 0.5 * (abs(pw_s * math.cos(pth)) + abs(ph_s * math.sin(pth))) / DETECT_FT_PER_PX
            phy = 0.5 * (abs(pw_s * math.sin(pth)) + abs(ph_s * math.cos(pth))) / DETECT_FT_PER_PX
            off_x = sc_b * (float(bdx[b]) * ca_b - float(bdy[b]) * sa_b) / DETECT_FT_PER_PX
            off_y = -sc_b * (float(bdx[b]) * sa_b + float(bdy[b]) * ca_b) / DETECT_FT_PER_PX
            lo_x = (phx + 3.0) - (ctr_p + off_x)
            hi_x = (PATCH_PX - 3.0 - phx) - (ctr_p + off_x)
            lo_y = (phy + 3.0) - (ctr_p + off_y)
            hi_y = (PATCH_PX - 3.0 - phy) - (ctr_p + off_y)
            if lo_x <= hi_x:
                shift_x_px[b] = float(np.clip(shift_x_px[b], lo_x, hi_x))
            if lo_y <= hi_y:
                shift_y_px[b] = float(np.clip(shift_y_px[b], lo_y, hi_y))

    half_ft = (PATCH_PX - 1) * 0.5 * DETECT_FT_PER_PX
    xs = torch.linspace(-half_ft, half_ft, PATCH_PX, device=device)
    ys = torch.linspace(half_ft, -half_ft, PATCH_PX, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    sx_ft = torch.from_numpy(shift_x_px * DETECT_FT_PER_PX).to(device).view(B, 1, 1)
    sy_ft = torch.from_numpy(-shift_y_px * DETECT_FT_PER_PX).to(device).view(B, 1, 1)
    scales = torch.from_numpy(scales_np).to(device)
    angles = torch.from_numpy(angles_np).to(device)
    rx = (gx.unsqueeze(0) - sx_ft) / scales.view(B, 1, 1)
    ry = (gy.unsqueeze(0) - sy_ft) / scales.view(B, 1, 1)
    ct, st = torch.cos(angles).view(B, 1, 1), torch.sin(angles).view(B, 1, 1)
    px_ft = rx * ct + ry * st
    py_ft = -rx * st + ry * ct

    raw_half_px = (raw.shape[-1] - 1) * 0.5
    c_col = (px_ft / CLOSE_FT_PER_PX) / raw_half_px
    c_row = -(py_ft / CLOSE_FT_PER_PX) / raw_half_px
    in_c = (c_col.abs() <= 0.98) & (c_row.abs() <= 0.98)
    grid_c = torch.stack([c_col, c_row], dim=-1)
    w_col = (px_ft / WIDE_FT_PER_PX) / raw_half_px
    w_row = -(py_ft / WIDE_FT_PER_PX) / raw_half_px
    in_w = (w_col.abs() <= 0.98) & (w_row.abs() <= 0.98)
    grid_w = torch.stack([w_col, w_row], dim=-1)
    # Valid dense-grid mask (never supervise out-of-bounds zero-padded crop corners as negative background!)
    in_w_d = (F.avg_pool2d(in_w.float().unsqueeze(1), DENSE_STRIDE, DENSE_STRIDE).squeeze(1) > 0.95).cpu().numpy()

    s_raw_c = F.grid_sample(raw[:, 0:1], grid_c, mode="bilinear", padding_mode="zeros", align_corners=True)
    s_raw_w = F.grid_sample(raw[:, 1:2], grid_w, mode="bilinear", padding_mode="zeros", align_corners=True)
    x_raw = torch.where(in_c.unsqueeze(1), s_raw_c, s_raw_w)
    if raw.shape[1] >= 4:
        s_txt_c = F.grid_sample(raw[:, 2:3], grid_c, mode="bilinear", padding_mode="zeros", align_corners=True)
        s_txt_w = F.grid_sample(raw[:, 3:4], grid_w, mode="bilinear", padding_mode="zeros", align_corners=True)
        x_txt = torch.where(in_c.unsqueeze(1), s_txt_c, s_txt_w)
    else:
        x_txt = x_raw
    if raw.shape[1] >= 6:
        s_zbd_c = F.grid_sample(raw[:, 4:5], grid_c, mode="bilinear", padding_mode="zeros", align_corners=True)
        s_zbd_w = F.grid_sample(raw[:, 5:6], grid_w, mode="bilinear", padding_mode="zeros", align_corners=True)
        x_zbd = torch.where(in_c.unsqueeze(1), s_zbd_c, s_zbd_w)
    else:
        x_zbd = torch.zeros_like(x_txt)
    x = torch.cat([x_txt, x_raw, x_zbd], dim=1)  # (B, 3, PATCH_PX, PATCH_PX)
    x_text_np = x_txt[:, 0].detach().cpu().numpy()

    t_box = np.zeros((B, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
    m_box = np.zeros((B, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
    t_core = np.zeros((B, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
    m_core = np.zeros((B, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
    t_off = np.zeros((B, 2, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
    t_size = np.zeros((B, 2, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
    t_ori = np.zeros((B, 2, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
    w_reg = np.zeros((B, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)

    yy_d, xx_d = np.mgrid[0:DENSE_PATCH_PX, 0:DENSE_PATCH_PX].astype(np.float32)
    xx_full = (xx_d + 0.5) * float(DENSE_STRIDE) - 0.5
    yy_full = (yy_d + 0.5) * float(DENSE_STRIDE) - 0.5

    pos_boxed_rois: list[dict] = []
    neg_rois: list[tuple[int, float, float, float, float, float, list[int]]] = []

    for b in range(B):
        gi = int(indices[b])
        cx = float((PATCH_PX - 1) * 0.5 + shift_x_px[b])
        cy = float((PATCH_PX - 1) * 0.5 + shift_y_px[b])
        cx_d = (cx + 0.5) / float(DENSE_STRIDE) - 0.5
        cy_d = (cy + 0.5) / float(DENSE_STRIDE) - 0.5
        icx_d, icy_d = int(round(cx_d)), int(round(cy_d))
        x_txt_d = cv2.resize(x_text_np[b], (DENSE_PATCH_PX, DENSE_PATCH_PX), interpolation=cv2.INTER_AREA)
        valid_d = in_w_d[b]

        if not bool(is_pos[b]):
            # 120-ft (`20` dense px) ink-scoped negative mask covers street text without bleeding onto nearby codes!
            seed_neg = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.circle(seed_neg, (icx_d, icy_d), 5, 1, thickness=-1)
            cap_neg = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.circle(cap_neg, (icx_d, icy_d), 20, 1, thickness=-1)
            txt_dil = cv2.dilate(((x_txt_d >= 0.22) & (cap_neg > 0)).astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1)
            n_cc, cc_l = cv2.connectedComponents(txt_dil, connectivity=8)
            neg_m = (seed_neg > 0) & valid_d
            if n_cc > 1:
                hits = np.unique(cc_l[seed_neg > 0])
                hits = hits[hits > 0]
                if len(hits):
                    neg_m |= np.isin(cc_l, hits) & valid_d
            m_box[b, neg_m] = 1.0
            m_core[b, neg_m] = 1.0
            # Keep `< 0.30` guard strictly for recognizer `[EOS]` empty-box targets (never force `[EOS]` on real text!)
            if neg_m.any() and float(x_txt_d[neg_m].max()) < 0.30:
                neg_rois.append((b, cx, cy, float(rng.uniform(90.0, 260.0)), float(rng.uniform(50.0, 110.0)), float(rng.uniform(-180.0, 180.0)), []))
            continue

        # Build list of boxes inside this patch (primary box w/ exact `(bdx, bdy)` offset + any training-fold siblings!)
        box_entries: list[tuple[float, float, float, float, float, str, list[int], float]] = []
        ang_b = float(angles_np[b])
        sc_b = float(scales_np[b])
        ca_b, sa_b = math.cos(ang_b), math.sin(ang_b)
        has_b = bool(np.isfinite(bw[b]) and np.isfinite(bh[b]) and np.isfinite(ba[b]) and bw[b] > 0.0 and bh[b] > 0.0)
        if has_b:
            dx_p, dy_p = float(bdx[b]), float(bdy[b])
            pcx = cx + sc_b * (dx_p * ca_b - dy_p * sa_b) / DETECT_FT_PER_PX
            pcy = cy - sc_b * (dx_p * sa_b + dy_p * ca_b) / DETECT_FT_PER_PX
            pw_s, ph_s = float(bw[b] * sc_b), float(bh[b] * sc_b)
            pth = float(np.deg2rad(ba[b]) - ang_b)
            phx = 0.5 * (abs(pw_s * math.cos(pth)) + abs(ph_s * math.sin(pth))) / DETECT_FT_PER_PX
            phy = 0.5 * (abs(pw_s * math.sin(pth)) + abs(ph_s * math.cos(pth))) / DETECT_FT_PER_PX
            if pcx - phx >= 2.0 and pcx + phx <= PATCH_PX - 2.0 and pcy - phy >= 2.0 and pcy + phy <= PATCH_PX - 2.0:
                box_entries.append((pcx, pcy, pw_s, ph_s, pth, str(codes_arr[gi]), encoded[gi], float(sw_b[b])))
        if sibling_boxes_by_idx and gi in sibling_boxes_by_idx:
            for s_item in sibling_boxes_by_idx[gi]:
                dx_w, dy_w, sw_f, sh_f, sa_d, scode, stoks = s_item[:7]
                s_wt = float(s_item[7]) if len(s_item) > 7 else float(real_box_weight)
                rx_f = sc_b * (dx_w * ca_b - dy_w * sa_b)
                ry_f = sc_b * (dx_w * sa_b + dy_w * ca_b)
                scx = cx + rx_f / DETECT_FT_PER_PX
                scy = cy - ry_f / DETECT_FT_PER_PX
                sw_s, sh_s = sw_f * sc_b, sh_f * sc_b
                sth = math.radians(sa_d) - ang_b
                hx = 0.5 * (abs(sw_s * math.cos(sth)) + abs(sh_s * math.sin(sth))) / DETECT_FT_PER_PX
                hy = 0.5 * (abs(sw_s * math.sin(sth)) + abs(sh_s * math.cos(sth))) / DETECT_FT_PER_PX
                if scx - hx >= 4.0 and scx + hx <= PATCH_PX - 4.0 and scy - hy >= 4.0 and scy + hy <= PATCH_PX - 4.0:
                    box_entries.append((scx, scy, sw_s, sh_s, sth, scode, stoks, s_wt))

        if not box_entries:
            continue

        col_union = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=bool)
        ring_union = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=bool)
        full_union = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=bool)
        core_union = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=bool)
        core_excl_union = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=bool)

        for bcx, bcy, w_ft_s, h_ft_s, th_rad, c_str, toks, b_wt in box_entries:
            w_px = float(np.clip(w_ft_s / DETECT_FT_PER_PX, 12.0, PATCH_PX - 8.0))
            h_px = float(np.clip(h_ft_s / DETECT_FT_PER_PX, 10.0, PATCH_PX - 8.0))
            w_d, h_d = w_px / float(DENSE_STRIDE), h_px / float(DENSE_STRIDE)
            bcx_d = (bcx + 0.5) / float(DENSE_STRIDE) - 0.5
            bcy_d = (bcy + 0.5) / float(DENSE_STRIDE) - 0.5
            cw_deg = math.degrees(th_rad)

            full_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(full_m, _oriented_rect_poly(bcx_d, bcy_d, max(4.0, w_d), max(4.0, h_d), cw_deg), 1)
            col_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(col_m, _oriented_rect_poly(bcx_d, bcy_d, max(6.0, w_d + 2.0), max(6.0, h_d + 2.0), cw_deg), 1)
            ring_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(ring_m, _oriented_rect_poly(bcx_d, bcy_d, w_d + 5.0, h_d + 5.0, cw_deg), 1)

            core_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(core_m, _oriented_rect_poly(bcx_d, bcy_d, max(4.0, w_d * 0.48), max(4.0, h_d * 0.46), cw_deg), 1)
            core_excl = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(core_excl, _oriented_rect_poly(bcx_d, bcy_d, max(5.5, w_d * 0.68), max(5.5, h_d * 0.68), cw_deg), 1)

            in_full = (full_m > 0) & valid_d
            in_core = (core_m > 0) & valid_d
            area_b = int(in_full.sum())
            if area_b < 2:
                continue

            full_union |= in_full
            core_union |= in_core
            col_union |= col_m > 0
            ring_union |= ring_m > 0
            core_excl_union |= core_excl > 0

            w_reg[b, in_full] = float(b_wt) / float(area_b)
            t_off[b, 0, in_full] = (bcx - xx_full[in_full]) * (DETECT_FT_PER_PX / OFFSET_SCALE_FT)
            t_off[b, 1, in_full] = (bcy - yy_full[in_full]) * (DETECT_FT_PER_PX / OFFSET_SCALE_FT)
            t_size[b, 0, in_full] = math.log(max(w_ft_s, 24.0) / BOX_W_REF_FT)
            t_size[b, 1, in_full] = math.log(max(h_ft_s, 24.0) / BOX_H_REF_FT)
            is_sq = _is_compact_square(w_px, h_px, c_str)
            if not is_sq:
                t_ori[b, 0, in_full] = math.cos(2.0 * th_rad)
                t_ori[b, 1, in_full] = math.sin(2.0 * th_rad)
            else:
                t_ori[b, 0, in_full] = 0.0
                t_ori[b, 1, in_full] = 0.0

            cy_i, cx_i = np.nonzero(in_core)
            if toks and len(toks) < MAX_DEC_STEPS and len(cy_i) >= 2:
                pos_boxed_rois.append({
                    "b": b, "cx_px": bcx, "cy_px": bcy, "w_ft": w_ft_s, "h_ft": h_ft_s,
                    "cw_deg": cw_deg, "tokens": toks, "core_ys": cy_i, "core_xs": cx_i,
                    "is_square": is_sq, "is_real": True, "weight": float(b_wt),
                })

        any_txt = cv2.dilate((x_txt_d >= 0.12).astype(np.uint8), np.ones((5, 5), dtype=np.uint8), iterations=1) > 0
        outer_ring = (ring_union & (~col_union)) & valid_d
        neg_bg = (outer_ring | ((~col_union) & (~any_txt))) & valid_d

        t_box[b, full_union] = 1.0
        m_box[b, (full_union | neg_bg) & valid_d] = 1.0
        t_core[b, core_union] = 1.0
        m_core[b, (core_union | neg_bg | (full_union & (~core_excl_union))) & valid_d] = 1.0

    return {
        "x": x,
        "t_box": torch.from_numpy(t_box).to(device),
        "m_box": torch.from_numpy(m_box).to(device),
        "t_core": torch.from_numpy(t_core).to(device),
        "m_core": torch.from_numpy(m_core).to(device),
        "t_off": torch.from_numpy(t_off).to(device),
        "t_size": torch.from_numpy(t_size).to(device),
        "t_ori": torch.from_numpy(t_ori).to(device),
        "w_reg": torch.from_numpy(w_reg).to(device),
        "pos_boxed_rois": pos_boxed_rois,
        "neg_rois": neg_rois,
    }


def _masked_bce_dice_ohem(logits: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Masked BCE + Dice + top-25% hard-negative OHEM BCE so street-name & block-number false alarms get hammered!"""
    bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    msum = mask.sum(dim=(1, 2))
    has_m = msum > 0.5
    loss_bce = ((bce * mask).sum(dim=(1, 2))[has_m] / msum[has_m]).mean() if has_m.any() else torch.tensor(0.0, device=logits.device)

    # Hard-negative OHEM over supervised negative pixels (`mask > 0.5 & tgt < 0.5`)
    neg_m = (mask > 0.5) & (tgt < 0.5)
    loss_ohem = torch.tensor(0.0, device=logits.device)
    if neg_m.any():
        neg_vals = bce[neg_m]
        k = max(1, int(neg_vals.numel() * 0.15))
        loss_ohem = neg_vals.topk(k).values.mean()

    p = torch.sigmoid(logits) * mask
    y = tgt * mask
    inter = (p * y).sum(dim=(1, 2))
    denom = p.sum(dim=(1, 2)) + y.sum(dim=(1, 2))
    has_pos = y.sum(dim=(1, 2)) > 0.5
    loss_dice = (1.0 - (2.0 * inter[has_pos] + 1.0) / (denom[has_pos] + 1.0)).mean() if has_pos.any() else torch.tensor(0.0, device=logits.device)
    return loss_bce + 0.65 * loss_dice + 0.35 * loss_ohem


def _augment_pair_patch(x: torch.Tensor) -> torch.Tensor:
    """Apply photometric `(gamma, gain, noise)` to `[x_text, x_raw]` and clean gain + 10% dropout (zero floor noise!)
    to `x_zbd` so `InkNet`'s hard-masked `0.0` background on white paper is preserved!"""
    B, C = x.shape[0], x.shape[1]
    dev = x.device
    gamma = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.75, 1.35)
    gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.85, 1.15)
    tr = (x[:, :2].clamp(1e-4, 1.0).pow(gamma) * gain + torch.randn_like(x[:, :2]) * 0.02).clamp(0.0, 1.0)
    if C <= 2:
        return tr
    z_gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.75, 1.20)
    z_keep = (torch.rand((B, 1, 1, 1), device=dev) > 0.10).float()
    zbd = (x[:, 2:3] * z_gain * z_keep).clamp(0.0, 1.0)
    return torch.cat([tr, zbd], dim=1)


def _corrupt_tgt_in(tin: torch.Tensor, prob: float = 0.12) -> torch.Tensor:
    """Corrupt `prob` of valid printable character tokens (`1..len(CHARS)`) in teacher-forced `tgt_in`
    (NEVER touching `ATTN_PAD=0`, `ATTN_BOS=43`, or `ATTN_EOS=44`!) so the causal Seq2Seq decoder MUST
    verify every character visually via 2D cross-attention instead of autocompleting from prefix LM priors."""
    if prob <= 0.0 or tin.numel() == 0:
        return tin
    n_chars = len(CHARS)
    valid = (tin >= 1) & (tin <= n_chars)
    drop = valid & (torch.rand(tin.shape, device=tin.device) < float(prob))
    if not drop.any():
        return tin
    rand_toks = torch.randint(1, n_chars + 1, tin.shape, device=tin.device, dtype=tin.dtype)
    return torch.where(drop, rand_toks, tin)


def _dim_x_text_rois(rx: torch.Tensor, prob: float = 0.12) -> torch.Tensor:
    """Non-in-place heavy `x_text` dimming (`x uniform(0.0, 0.20)`) on `prob` of RoIs while leaving `x_raw`
    untouched, so the recognizer reads effortlessly from `x_raw` whenever `InkNet` erases faint/crossed ink."""
    if prob <= 0.0 or rx.shape[0] == 0 or rx.shape[1] < 2:
        return rx
    N = rx.shape[0]
    dim_m = torch.rand((N, 1, 1, 1), device=rx.device) < float(prob)
    if not dim_m.any():
        return rx
    dim_f = torch.empty((N, 1, 1, 1), device=rx.device, dtype=rx.dtype).uniform_(0.0, 0.20)
    sc = torch.where(dim_m, dim_f, torch.ones_like(dim_f))
    return torch.cat([rx[:, 0:1] * sc, rx[:, 1:]], dim=1)


def _pack_seq2seq_targets(toks_list: list[list[int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack token sequences (including empty `[]` -> `[BOS] -> [EOS]`) into teacher-forced `(tgt_in, tgt_out)`."""
    N = len(toks_list)
    L = min(MAX_DEC_STEPS, max((len(t) for t in toks_list), default=0) + 1)
    tin = np.full((N, L), ATTN_PAD, dtype=np.int64)
    tout = np.full((N, L), ATTN_PAD, dtype=np.int64)
    for i, tl in enumerate(toks_list):
        tc = tl[: L - 1]
        tin[i, 0] = ATTN_BOS
        if tc:
            tin[i, 1 : 1 + len(tc)] = tc
            tout[i, : len(tc)] = tc
        tout[i, len(tc)] = ATTN_EOS
    return torch.from_numpy(tin).to(device), torch.from_numpy(tout).to(device)


# ---------------------------------------------------------------------------
# End-to-End Training Step (Per-Box Normalized Detector + 2D-Attention Seq2Seq)
# ---------------------------------------------------------------------------


def _spotter_train_step(
    net: ZoneSpotter,
    x: torch.Tensor,
    t_box: torch.Tensor,
    m_box: torch.Tensor,
    t_core: torch.Tensor,
    m_core: torch.Tensor,
    t_off: torch.Tensor,
    t_size: torch.Tensor,
    t_ori: torch.Tensor,
    w_reg: torch.Tensor,
    pos_boxed: list[dict],
    neg_boxes: list[tuple[int, float, float, float, float, float, list[int]]],
    rng: np.random.Generator,
    label_smoothing: float = 0.0,
    need_stats: bool = True,
    aux_strips: tuple[torch.Tensor, list[list[int]]] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """One unified end-to-end forward + loss step on 3-ch `[x_text, x_raw, x_zbd]`:
      1. Dense OBB segmentation (`box`, `core`) with hard-negative OHEM.
      2. **Per-box area-normalized** (`w_reg`) SmoothL1 on `(dx, dy, log_w, log_h)` + MSE on `(c2, s2)` +
         `180°-continuous` predicted-corner L1 loss (ZERO giant-NCD weighting bias, ZERO width bloat!).
      3. 2D Cross-Attention Seq2Seq cross-entropy on jittered GT boxes + detached-box predicted RoIs + OOV + empty
         + optional single-pass partial-`roi_u` auxiliary OOV/empty/confusable anchor strips!
      4. Balanced 2D mask-weighted `up_head` loss (`0°` vs `180°/90°/270°/45°`)."""
    dev = x.device
    dense, u1 = net.forward_dense(x)

    loss_box = _masked_bce_dice_ohem(dense[:, 0], t_box, m_box)
    loss_core = _masked_bce_dice_ohem(dense[:, 1], t_core, m_core)

    # Exact per-box normalized regression loss (`sum(w_reg) == total_box_weight`!)
    denom_w = (2.0 * w_reg.sum()).clamp_min(1e-6)
    loss_off = (F.smooth_l1_loss(dense[:, 2:4], t_off, reduction="none", beta=0.08) * w_reg.unsqueeze(1)).sum() / denom_w
    loss_size = (F.smooth_l1_loss(dense[:, 4:6], t_size, reduction="none", beta=0.08) * w_reg.unsqueeze(1)).sum() / denom_w
    loss_ori = (F.mse_loss(dense[:, 6:8], t_ori, reduction="none") * w_reg.unsqueeze(1)).sum() / denom_w

    # Vectorized 180°-continuous predicted-corner L1 loss (ZERO per-box loops or GPU-CPU syncs!)
    loss_corner = torch.tensor(0.0, device=dev)
    pred_b_t: torch.Tensor | None = None
    pred_cx_t: torch.Tensor | None = None
    pred_cy_t: torch.Tensor | None = None
    pred_w_t: torch.Tensor | None = None
    pred_h_t: torch.Tensor | None = None
    pred_ang_t: torch.Tensor | None = None
    pred_toks_sel: list[list[int]] = []
    if pos_boxed:
        M = len(pos_boxed)
        b_list = []
        ys_list = []
        xs_list = []
        gid_list = []
        counts = np.empty(M, dtype=np.float32)
        gt_cx = np.empty(M, dtype=np.float32)
        gt_cy = np.empty(M, dtype=np.float32)
        gt_w = np.empty(M, dtype=np.float32)
        gt_h = np.empty(M, dtype=np.float32)
        gt_rad_np = np.empty(M, dtype=np.float32)
        is_sq_np = np.empty(M, dtype=bool)
        wt_np = np.empty(M, dtype=np.float32)
        for mi, pb in enumerate(pos_boxed):
            ys_a = pb["core_ys"]
            xs_a = pb["core_xs"]
            n_k = len(ys_a)
            b_list.append(np.full(n_k, pb["b"], dtype=np.int64))
            ys_list.append(ys_a)
            xs_list.append(xs_a)
            gid_list.append(np.full(n_k, mi, dtype=np.int64))
            counts[mi] = max(float(n_k), 1.0)
            gt_cx[mi] = pb["cx_px"]
            gt_cy[mi] = pb["cy_px"]
            gt_w[mi] = pb["w_ft"]
            gt_h[mi] = pb["h_ft"]
            gt_rad_np[mi] = math.radians(pb["cw_deg"])
            is_sq_np[mi] = bool(pb.get("is_square", False))
            wt_np[mi] = float(pb.get("weight", 2.0 if pb.get("is_real", False) else 1.0))

        b_fl = torch.from_numpy(np.concatenate(b_list)).to(dev)
        ys_fl = torch.from_numpy(np.concatenate(ys_list)).to(dev)
        xs_fl = torch.from_numpy(np.concatenate(xs_list)).to(dev)
        gid_fl = torch.from_numpy(np.concatenate(gid_list)).to(dev)
        cnt_t = torch.from_numpy(counts).to(dev)

        scale_px = OFFSET_SCALE_FT / DETECT_FT_PER_PX
        xs_full = (xs_fl.float() + 0.5) * float(DENSE_STRIDE) - 0.5
        ys_full = (ys_fl.float() + 0.5) * float(DENSE_STRIDE) - 0.5
        # Single batched gather: `(K, 6)` -> `(cx_pix, cy_pix, lw, lh, c2, s2)`
        d_sel = dense[b_fl, 2:8, ys_fl, xs_fl]  # (K, 6)
        pix_feat = torch.stack([
            xs_full + d_sel[:, 0] * scale_px,
            ys_full + d_sel[:, 1] * scale_px,
            d_sel[:, 2],
            d_sel[:, 3],
            d_sel[:, 4],
            d_sel[:, 5],
        ], dim=1)  # (K, 6)
        sums = torch.zeros((M, 6), dtype=pix_feat.dtype, device=dev)
        sums.index_add_(0, gid_fl, pix_feat)
        means = sums / cnt_t.unsqueeze(1)

        cx_p = means[:, 0].clamp(4.0, PATCH_PX - 4.0)
        cy_p = means[:, 1].clamp(4.0, PATCH_PX - 4.0)
        w_p = (BOX_W_REF_FT * torch.exp(means[:, 2].clamp(-2.4, 2.0))).clamp(24.0, 1600.0)
        h_p = (BOX_H_REF_FT * torch.exp(means[:, 3].clamp(-1.6, 2.0))).clamp(24.0, 600.0)
        c2_p = means[:, 4]
        s2_p = means[:, 5]

        gt_cx_t = torch.from_numpy(gt_cx).to(dev)
        gt_cy_t = torch.from_numpy(gt_cy).to(dev)
        gt_w_t = torch.from_numpy(gt_w).to(dev)
        gt_h_t = torch.from_numpy(gt_h).to(dev)
        gt_rad_t = torch.from_numpy(gt_rad_np).to(dev)
        is_sq_t = torch.from_numpy(is_sq_np).to(dev)
        wt_t = torch.from_numpy(wt_np).to(dev)

        r_sq = (c2_p * c2_p + s2_p * s2_p).detach()
        good = (r_sq >= 0.05) & (~is_sq_t)
        c2g, s2g = torch.cos(2.0 * gt_rad_t), torch.sin(2.0 * gt_rad_t)
        dot = c2_p * c2g + s2_p * s2g
        cross = s2_p * c2g - c2_p * s2g
        ang_p = gt_rad_t + 0.5 * torch.atan2(
            torch.where(good, cross, torch.zeros_like(cross)),
            torch.where(good, dot, torch.ones_like(dot)),
        )

        # Batched 4-corner normalized SmoothL1 `(M, 4)`
        ca_p, sa_p = torch.cos(ang_p).unsqueeze(1), torch.sin(ang_p).unsqueeze(1)
        ca_g, sa_g = torch.cos(gt_rad_t).unsqueeze(1), torch.sin(gt_rad_t).unsqueeze(1)
        dx_c = ((cx_p - gt_cx_t) * DETECT_FT_PER_PX).unsqueeze(1)
        dy_c = ((cy_p - gt_cy_t) * DETECT_FT_PER_PX).unsqueeze(1)
        hw_p, hh_p = (0.5 * w_p).unsqueeze(1), (0.5 * h_p).unsqueeze(1)
        hw_g, hh_g = (0.5 * gt_w_t).unsqueeze(1), (0.5 * gt_h_t).unsqueeze(1)
        diag_g = torch.hypot(gt_w_t, gt_h_t).clamp_min(40.0).unsqueeze(1)

        su_c = torch.tensor([[-1.0, 1.0, 1.0, -1.0]], dtype=torch.float32, device=dev)
        sv_c = torch.tensor([[-1.0, -1.0, 1.0, 1.0]], dtype=torch.float32, device=dev)
        px_c = (dx_c + su_c * hw_p * ca_p - sv_c * hh_p * sa_p) / diag_g
        py_c = (dy_c + su_c * hw_p * sa_p + sv_c * hh_p * ca_p) / diag_g
        gx_c = (su_c * hw_g * ca_g - sv_c * hh_g * sa_g) / diag_g
        gy_c = (su_c * hw_g * sa_g + sv_c * hh_g * ca_g) / diag_g
        c_err = (F.smooth_l1_loss(px_c, gx_c, reduction="none", beta=0.05) + F.smooth_l1_loss(py_c, gy_c, reduction="none", beta=0.05)).mean(dim=1)
        loss_corner = (wt_t * 0.5 * c_err).mean()

        # Select up to 8 detached predicted-box RoIs purely on GPU (ZERO `.item()` syncs!)
        if M > 8:
            sel_idx = rng.choice(M, size=8, replace=False)
            sel_t = torch.from_numpy(sel_idx.astype(np.int64)).to(dev)
            pred_b_t = torch.tensor([pos_boxed[int(i)]["b"] for i in sel_idx], dtype=torch.long, device=dev)
            pred_cx_t = cx_p.detach()[sel_t]
            pred_cy_t = cy_p.detach()[sel_t]
            pred_w_t = w_p.detach()[sel_t]
            pred_h_t = h_p.detach()[sel_t]
            pred_ang_t = ang_p.detach()[sel_t]
            pred_toks_sel = [pos_boxed[int(i)]["tokens"] for i in sel_idx]
        else:
            pred_b_t = torch.tensor([pb["b"] for pb in pos_boxed], dtype=torch.long, device=dev)
            pred_cx_t = cx_p.detach()
            pred_cy_t = cy_p.detach()
            pred_w_t = w_p.detach()
            pred_h_t = h_p.detach()
            pred_ang_t = ang_p.detach()
            pred_toks_sel = [pb["tokens"] for pb in pos_boxed]

    # --- Assemble ALL RoIs into ONE batched `roi_rotate_differentiable` + `encode_rois` call! ---
    all_b: list[int] = []
    all_cx: list[float] = []
    all_cy: list[float] = []
    all_w: list[float] = []
    all_h: list[float] = []
    all_ang: list[float] = []
    all_mdrop: list[bool] = []
    seq_toks: list[list[int]] = []

    def _add(b_i: int, cx_v: float, cy_v: float, w_v: float, h_v: float, ang_r: float, md: bool) -> None:
        all_b.append(b_i); all_cx.append(cx_v); all_cy.append(cy_v)
        all_w.append(w_v); all_h.append(h_v); all_ang.append(ang_r); all_mdrop.append(md)

    # 1. Jittered-GT positive RoIs (realistic `+-10%` detector shift jitter!)
    for pb in pos_boxed:
        w_px = pb["w_ft"] / DETECT_FT_PER_PX
        h_px = pb["h_ft"] / DETECT_FT_PER_PX
        _add(
            pb["b"],
            pb["cx_px"] + float(rng.uniform(-0.10, 0.10) * w_px),
            pb["cy_px"] + float(rng.uniform(-0.08, 0.08) * h_px),
            pb["w_ft"] * float(rng.uniform(0.88, 1.14)),
            pb["h_ft"] * float(rng.uniform(0.88, 1.14)),
            math.radians(pb["cw_deg"] + float(rng.uniform(-9.0, 9.0))),
            bool(rng.random() < 0.10),
        )
        seq_toks.append(pb["tokens"])
    n_gt_pos = len(seq_toks)
    n_pred_pos = len(pred_toks_sel)
    seq_toks.extend(pred_toks_sel)
    n_pos_up = len(seq_toks)

    # 3. OOV printed text (`"3742"`, `"FREMONT ST"`) + truly empty (`[]` -> `[EOS]`) negatives
    oov_negs = [nb for nb in neg_boxes if len(nb) >= 7 and nb[6]]
    blank_negs = [nb for nb in neg_boxes if len(nb) < 7 or not nb[6]]
    if len(oov_negs) > 6:
        oov_negs = [oov_negs[int(i)] for i in rng.choice(len(oov_negs), size=6, replace=False)]
    if len(blank_negs) > 3:
        blank_negs = [blank_negs[int(i)] for i in rng.choice(len(blank_negs), size=3, replace=False)]
    for nb in oov_negs:
        _add(nb[0], nb[1], nb[2], nb[3], nb[4], math.radians(nb[5]), False)
        seq_toks.append(nb[6])
    for nb in blank_negs:
        _add(nb[0], nb[1], nb[2], nb[3], nb[4], math.radians(nb[5]), False)
        seq_toks.append([])
    n_seq_tot = len(seq_toks)

    # 4. Matched 180-deg + 90/270/45-deg rotated positive RoIs strictly for `up_head`
    rot_src = pos_boxed if len(pos_boxed) <= 8 else [pos_boxed[int(i)] for i in rng.choice(len(pos_boxed), size=8, replace=False)]
    n_rot = len(rot_src)
    if n_rot > 0:
        r_offs = rng.choice([180.0, 180.0, 180.0, 180.0, 90.0, 270.0, 45.0, 135.0, 225.0, 315.0], size=n_rot)
        for pb, ro in zip(rot_src, r_offs):
            w_px = pb["w_ft"] / DETECT_FT_PER_PX
            h_px = pb["h_ft"] / DETECT_FT_PER_PX
            _add(
                pb["b"],
                pb["cx_px"] + float(rng.uniform(-0.08, 0.08) * w_px),
                pb["cy_px"] + float(rng.uniform(-0.08, 0.08) * h_px),
                pb["w_ft"] * float(rng.uniform(0.88, 1.14)),
                pb["h_ft"] * float(rng.uniform(0.88, 1.14)),
                math.radians(pb["cw_deg"] + float(ro)),
                False,
            )

    loss_seq = torch.tensor(0.0, device=dev)
    loss_seq_aux = torch.tensor(0.0, device=dev)
    loss_up = torch.tensor(0.0, device=dev)
    has_aux = aux_strips is not None and len(aux_strips[1]) > 0
    if all_b or n_pred_pos > 0 or has_aux:
        if all_b or n_pred_pos > 0:
            b_cpu = torch.tensor(all_b, dtype=torch.long, device=dev)
            cx_cpu = torch.tensor(all_cx, dtype=torch.float32, device=dev)
            cy_cpu = torch.tensor(all_cy, dtype=torch.float32, device=dev)
            w_cpu = torch.tensor(all_w, dtype=torch.float32, device=dev)
            h_cpu = torch.tensor(all_h, dtype=torch.float32, device=dev)
            ang_cpu = torch.tensor(all_ang, dtype=torch.float32, device=dev)
            md_cpu = torch.tensor(all_mdrop, dtype=torch.bool, device=dev)
            if n_pred_pos > 0 and pred_b_t is not None:
                b_all = torch.cat([b_cpu[:n_gt_pos], pred_b_t, b_cpu[n_gt_pos:]], dim=0)
                cx_all = torch.cat([cx_cpu[:n_gt_pos], pred_cx_t, cx_cpu[n_gt_pos:]], dim=0)
                cy_all = torch.cat([cy_cpu[:n_gt_pos], pred_cy_t, cy_cpu[n_gt_pos:]], dim=0)
                w_all = torch.cat([w_cpu[:n_gt_pos], pred_w_t, w_cpu[n_gt_pos:]], dim=0)
                h_all = torch.cat([h_cpu[:n_gt_pos], pred_h_t, h_cpu[n_gt_pos:]], dim=0)
                ang_all = torch.cat([ang_cpu[:n_gt_pos], pred_ang_t, ang_cpu[n_gt_pos:]], dim=0)
                md_all = torch.cat([md_cpu[:n_gt_pos], torch.zeros(n_pred_pos, dtype=torch.bool, device=dev), md_cpu[n_gt_pos:]], dim=0)
            else:
                b_all, cx_all, cy_all, w_all, h_all, ang_all, md_all = b_cpu, cx_cpu, cy_cpu, w_cpu, h_cpu, ang_cpu, md_cpu
            roi_x, roi_u = roi_rotate_differentiable(
                u1, x, b_all, cx_all, cy_all, w_all, h_all, ang_all, mask_drop=md_all,
            )
            n_scene = roi_x.shape[0]
            if has_aux and aux_strips is not None:
                rx_cat = torch.cat([roi_x, aux_strips[0]], dim=0)
                if net.training:
                    rx_cat = _dim_x_text_rois(rx_cat, prob=0.12)
                mem, up_logit = net.encode_rois(rx_cat, roi_u)
            else:
                rx_in = _dim_x_text_rois(roi_x, prob=0.12) if net.training else roi_x
                mem, up_logit = net.encode_rois(rx_in, roi_u)
        else:
            n_scene = 0
            assert aux_strips is not None
            rx_a = _dim_x_text_rois(aux_strips[0], prob=0.12) if net.training else aux_strips[0]
            mem, up_logit = net.encode_rois(rx_a, None)

        if n_seq_tot > 0:
            tin, tout = _pack_seq2seq_targets(seq_toks, dev)
            if net.training:
                tin = _corrupt_tgt_in(tin, prob=0.12)
            logits_seq = net.decode_teacher(mem[:n_seq_tot], tin)
            loss_seq = F.cross_entropy(
                logits_seq.reshape(-1, net.vocab_size),
                tout.reshape(-1),
                ignore_index=ATTN_PAD,
                label_smoothing=float(label_smoothing),
            )
        if has_aux and aux_strips is not None:
            tin_a, tout_a = _pack_seq2seq_targets(aux_strips[1], dev)
            if net.training:
                tin_a = _corrupt_tgt_in(tin_a, prob=0.12)
            logits_a = net.decode_teacher(mem[n_scene:], tin_a)
            loss_seq_aux = F.cross_entropy(
                logits_a.reshape(-1, net.vocab_size),
                tout_a.reshape(-1),
                ignore_index=ATTN_PAD,
                label_smoothing=float(label_smoothing),
            )
        if n_rot > 0 and n_pos_up > 0:
            up_logits_sel = torch.cat([up_logit[:n_pos_up], up_logit[n_seq_tot : n_seq_tot + n_rot]], dim=0)
            y_up = torch.cat([torch.ones(n_pos_up, device=dev), torch.zeros(n_rot, device=dev)], dim=0)
            pw_up = torch.tensor(float(n_rot) / max(float(n_pos_up), 1.0), dtype=torch.float32, device=dev)
            loss_up = F.binary_cross_entropy_with_logits(up_logits_sel, y_up, pos_weight=pw_up)

    total = (
        loss_box + loss_core
        + 2.50 * loss_off + 3.00 * loss_size + 3.50 * loss_ori + 2.50 * loss_corner
        + 2.50 * loss_seq + 0.75 * loss_seq_aux + 0.80 * loss_up
    )
    stats = (
        {
            "box": float(loss_box.item()), "core": float(loss_core.item()),
            "off": float(loss_off.item()), "size": float(loss_size.item()),
            "ori": float(loss_ori.item()), "corner": float(loss_corner.item()),
            "seq": float(loss_seq.item()),
        }
        if need_stats
        else {}
    )
    return total, stats


# ---------------------------------------------------------------------------
# Nested OOF Calibration (`prob_thr`, `(w_box, w_core, w_llr, b_det)`, `tau_seq`, `tau_up`, `ArrowNet`)
# ---------------------------------------------------------------------------


def _binary_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10, sample_w: np.ndarray | None = None) -> float | None:
    p, y = np.asarray(probs, dtype=np.float64), np.asarray(y_true, dtype=np.float64)
    if len(p) == 0:
        return None
    w = np.ones_like(p) if sample_w is None else np.asarray(sample_w, dtype=np.float64)
    w_tot = float(w.sum())
    if w_tot <= 0.0:
        return None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if m.any():
            wm = w[m]
            ws = float(wm.sum())
            if ws > 0.0:
                ece += (ws / w_tot) * abs(float((wm * y[m]).sum() / ws) - float((wm * p[m]).sum() / ws))
    return float(ece)


def _log_pseq_from_canon_lls(canon_lls: list[tuple[float, ...]], tau_seq: float) -> np.ndarray:
    """Compute exact calibrated `log(p_top1(tau_seq))` (`in [-10.0, 0.0]`) from immutable sorted canonical
    log-likelihood tuples, returning `log(1e-4)` when empty (matching `recognize_proposals_on_features`)."""
    tau = max(float(tau_seq), 1e-3)
    out = np.empty(len(canon_lls), dtype=np.float64)
    empty_v = math.log(1e-4)
    for i, vals in enumerate(canon_lls):
        if not vals:
            out[i] = empty_v
            continue
        if len(vals) == 1:
            out[i] = 0.0
            continue
        m = float(vals[0])
        denom = sum(math.exp(max(-60.0, (float(v) - m) / tau)) for v in vals)
        p1 = 1.0 / max(denom, 1.0)
        out[i] = float(np.clip(math.log(max(p1, 1e-4)), -10.0, 0.0))
    return out


def _fit_seq_temperature_sparse(ll_dicts: list[dict[int, float]], true_idx: list[int]) -> float:
    """Fit exact sequence temperature `tau_seq` over sparse `{canon_idx: log_prob}` dicts (which ALWAYS include
    the teacher-forced `ll(gt)` even when `gt` missed the top-12 beam, so misses are never dropped!)."""
    if len(ll_dicts) < 10:
        return 1.0
    arrs = []
    tpos = []
    for d, ti in zip(ll_dicts, true_idx):
        if ti not in d or len(d) < 2:
            continue
        keys = list(d.keys())
        arrs.append(np.array([d[k] for k in keys], dtype=np.float64))
        tpos.append(keys.index(ti))
    if len(arrs) < 10:
        return 1.0

    def nll(tau: float) -> float:
        tot = 0.0
        for ll, pos in zip(arrs, tpos):
            s = ll / tau
            m = float(np.max(s))
            tot += float(m + math.log(max(float(np.exp(np.clip(s - m, -60.0, 0.0)).sum()), 1e-12)) - s[pos])
        return tot / len(arrs)

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def _fit_binary_temperature(logits: np.ndarray, y_true: np.ndarray, target_prior: float = 0.5) -> float:
    z, y = np.asarray(logits, dtype=np.float64), np.asarray(y_true, dtype=np.float64)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos < 5 or n_neg < 5:
        return 1.0
    pi = float(np.clip(target_prior, 1e-4, 1.0 - 1e-4))
    w = np.where(y == 1, pi / n_pos, (1.0 - pi) / n_neg)

    def nll(tau: float) -> float:
        s = np.clip(z / tau, -40.0, 40.0)
        return float(np.sum(w * (np.logaddexp(0.0, s) - y * s)))

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def _fit_spotter_code_logistic6(
    box_z: np.ndarray,
    core_z: np.ndarray,
    seq_llr: np.ndarray,
    ll_tok: np.ndarray,
    log_pseq: np.ndarray,
    y_true: np.ndarray,
    sample_w: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Fit exact convex 6-parameter logistic combiner `(w_box, w_core, w_llr, w_lltok, w_pseq, b_det)` minimizing
    class-balanced NLL of `sigmoid(w_box*box_z + w_core*core_z + w_llr*seq_llr + w_lltok*ll_tok + w_pseq*log_pseq + b_det)`.
    All five weights are non-negative (`log_pseq <= 0`, `ll_tok <= 0`, `seq_llr <= 0`), preserving exact `pc_ub` pruning!"""
    zb = np.asarray(box_z, dtype=np.float64)
    zc = np.asarray(core_z, dtype=np.float64)
    zl = np.asarray(seq_llr, dtype=np.float64)
    zt = np.asarray(ll_tok, dtype=np.float64)
    zp = np.asarray(log_pseq, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    sw = np.ones_like(y) if sample_w is None else np.asarray(sample_w, dtype=np.float64)
    pos_m, neg_m = y == 1, y == 0
    if int(pos_m.sum()) < 5 or int(neg_m.sum()) < 5:
        return 0.6, 0.6, 0.3, 0.5, 0.5, 0.0
    w_pos = float(sw[pos_m].sum())
    w_neg = float(sw[neg_m].sum())
    w_s = np.where(pos_m, 0.5 * sw / max(w_pos, 1e-6), 0.5 * sw / max(w_neg, 1e-6))

    def obj(p: np.ndarray) -> float:
        wb, wc, wl, wt, wp, bd = p
        s = np.clip(wb * zb + wc * zc + wl * zl + wt * zt + wp * zp + bd, -40.0, 40.0)
        return float(np.sum(w_s * (np.logaddexp(0.0, s) - y * s))) + 1e-2 * float(wb * wb + wc * wc + wl * wl + wt * wt + wp * wp + 0.1 * bd * bd)

    res = minimize(
        obj,
        x0=np.array([0.6, 0.6, 0.3, 0.5, 0.5, 0.0]),
        method="L-BFGS-B",
        bounds=[(0.0, 4.0), (0.0, 4.0), (0.0, 4.0), (0.0, 6.0), (0.0, 6.0), (-8.0, 8.0)],
    )
    if res.success and np.all(np.isfinite(res.x)):
        return float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3]), float(res.x[4]), float(res.x[5])
    return 0.6, 0.6, 0.3, 0.5, 0.5, 0.0


def _fit_logistic_on_oof_folds(
    folds_list: list[dict],
    thr: float | None,
    tau_seq: float = 1.0,
) -> tuple[float, float, float, float, float, float]:
    def _get(o: dict, k: str, default_zero: bool = False) -> np.ndarray:
        src = o["thr_data"][thr] if (thr is not None and "thr_data" in o and thr in o["thr_data"]) else o
        if k in src:
            return np.asarray(src[k])
        if default_zero:
            return np.zeros(len(src["det_y"]), dtype=np.float64)
        return np.empty(0)

    def _get_log_pseq(o: dict) -> np.ndarray:
        src = o["thr_data"][thr] if (thr is not None and "thr_data" in o and thr in o["thr_data"]) else o
        if "det_canon_ll" in src:
            return _log_pseq_from_canon_lls(src["det_canon_ll"], tau_seq)
        return np.zeros(len(src["det_y"]), dtype=np.float64)

    box_z = np.concatenate([_get(o, "box_z") for o in folds_list]) if folds_list else np.empty(0)
    core_z = np.concatenate([_get(o, "core_z") for o in folds_list]) if folds_list else np.empty(0)
    det_llr = np.concatenate([_get(o, "det_llr") for o in folds_list]) if folds_list else np.empty(0)
    det_lltok = np.concatenate([_get(o, "det_lltok", default_zero=True) for o in folds_list]) if folds_list else np.empty(0)
    det_lpseq = np.concatenate([_get_log_pseq(o) for o in folds_list]) if folds_list else np.empty(0)
    det_y = np.concatenate([_get(o, "det_y") for o in folds_list]) if folds_list else np.empty(0)
    det_is_prop = np.concatenate([_get(o, "det_is_prop").astype(bool) for o in folds_list]) if folds_list else np.empty(0, dtype=bool)
    n_neg_prop = int(((det_y == 0) & det_is_prop).sum())
    if n_neg_prop >= 25:
        sel = det_is_prop
        sw = np.ones(int(sel.sum()), dtype=np.float64)
    else:
        sel = np.ones(len(det_y), dtype=bool)
        sw = np.where((det_y == 0) & (~det_is_prop), 0.25, 1.0)
    return _fit_spotter_code_logistic6(box_z[sel], core_z[sel], det_llr[sel], det_lltok[sel], det_lpseq[sel], det_y[sel], sw)


def _fit_binary_platt(z: np.ndarray, y: np.ndarray, pi_map: float) -> tuple[float, float]:
    """Fit exact 2-parameter `(tau_ldr, b_ldr)` Platt scaling on held-out OOF logits weighted to map prior `pi_map`
    so `_sigmoid(z / tau_ldr + b_ldr)` is calibrated even when training minibatches include hard negatives."""
    from scipy import optimize

    pi_c = float(np.clip(pi_map, 1e-4, 1.0 - 1e-4))
    if len(z) < 6 or not ((y == 1).any() and (y == 0).any()):
        return 1.0, float(math.log(pi_c / (1.0 - pi_c)))
    pos = y == 1
    neg = y == 0
    w = np.where(pos, pi_c / max(int(pos.sum()), 1), (1.0 - pi_c) / max(int(neg.sum()), 1))

    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        zz = a * z + b
        return float((w * (np.logaddexp(0.0, zz) - y * zz)).sum()) + 1e-4 * (b * b + (a - 1.0) ** 2)

    r = optimize.minimize(_nll, x0=np.array([1.0, -1.5]), bounds=[(0.15, 5.0), (-8.0, 4.0)], method="L-BFGS-B")
    a_fit, b_fit = float(r.x[0]), float(r.x[1])
    return 1.0 / max(a_fit, 1e-3), b_fit


def fit_nested_spotter_calibration(oof_by_fold: list[dict], pi_map_leader: float) -> tuple[list[dict[str, float]], dict]:
    """Leave-one-fold-out nested OOF calibration for `prob_thr` (inner LOO class-balanced end-to-end Brier
    score AFTER the 6-param logistic rejector!), `(w_box, w_core, w_llr, w_lltok, w_pseq, b_det)`, `tau_seq`, `tau_up`, & `ArrowNet`."""
    n_folds = len(oof_by_fold)
    pi_map = float(np.clip(pi_map_leader, 1e-4, 1.0 - 1e-4))

    cals: list[dict[str, float]] = []
    for fi in range(n_folds):
        others = [oof_by_fold[fj] for fj in range(n_folds) if fj != fi]

        # 1. Select `prob_thr` strictly via INNER LOO minimizing class-balanced end-to-end Brier score!
        best_thr = 0.30
        thr_data_keys = sorted({k for o in others for k in o.get("thr_data", {}).keys()})
        if thr_data_keys and len(others) >= 2:
            best_brier = float("inf")
            for tk in thr_data_keys:
                pos_sq: list[np.ndarray] = []
                neg_sq: list[np.ndarray] = []
                for inner_i, val_o in enumerate(others):
                    if tk not in val_o.get("thr_data", {}):
                        continue
                    tr_o = [o for idx_o, o in enumerate(others) if idx_o != inner_i and tk in o.get("thr_data", {})]
                    if not tr_o:
                        continue
                    tau_seq_i = _fit_seq_temperature_sparse(
                        [d for o in tr_o for d in o["seq_ll"]],
                        [ti for o in tr_o for ti in o["seq_ti"]],
                    )
                    wb_i, wc_i, wl_i, wt_i, wp_i, bd_i = _fit_logistic_on_oof_folds(tr_o, tk, tau_seq=tau_seq_i)
                    td = val_o["thr_data"][tk]
                    bz = np.asarray(td["box_z"], dtype=np.float64)
                    cz = np.asarray(td["core_z"], dtype=np.float64)
                    dl = np.asarray(td["det_llr"], dtype=np.float64)
                    dt = np.asarray(td.get("det_lltok", np.zeros_like(dl)), dtype=np.float64)
                    dp = _log_pseq_from_canon_lls(td["det_canon_ll"], tau_seq_i) if "det_canon_ll" in td else np.zeros_like(dl)
                    dy = np.asarray(td["det_y"], dtype=np.float64)
                    ip = np.asarray(td["det_is_prop"], dtype=bool)
                    p_raw = _sigmoid(wb_i * bz + wc_i * cz + wl_i * dl + wt_i * dt + wp_i * dp + bd_i)
                    p_e2e = np.where(ip, p_raw, 0.0)
                    if (dy == 1).any():
                        pos_sq.append((p_e2e[dy == 1] - 1.0) ** 2)
                    if (dy == 0).any():
                        neg_sq.append(p_e2e[dy == 0] ** 2)
                if pos_sq and neg_sq:
                    brier_bal = 0.5 * float(np.concatenate(pos_sq).mean()) + 0.5 * float(np.concatenate(neg_sq).mean())
                    # Prefer higher `tk` on near-ties (`<= 1e-5`) to keep proposal count lean
                    if brier_bal < best_brier - 1e-5 or (abs(brier_bal - best_brier) <= 1e-5 and float(tk) > best_thr):
                        best_brier = brier_bal
                        best_thr = float(tk)
        else:
            thr_keys = sorted({k for o in others for k in o.get("thr_f1", {}).keys()})
            if thr_keys:
                best_f1 = -1.0
                for tk in thr_keys:
                    tp = sum(o["thr_f1"][tk][0] for o in others if tk in o.get("thr_f1", {}))
                    fp = sum(o["thr_f1"][tk][1] for o in others if tk in o.get("thr_f1", {}))
                    fn = sum(o["thr_f1"][tk][2] for o in others if tk in o.get("thr_f1", {}))
                    f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
                    if f1 > best_f1:
                        best_f1 = f1; best_thr = float(tk)

        seq_ll = [d for o in others for d in o["seq_ll"]]
        seq_ti = [ti for o in others for ti in o["seq_ti"]]
        up_z = np.concatenate([o["up_z"] for o in others]) if others else np.empty(0)
        up_y = np.concatenate([o["up_y"] for o in others]) if others else np.empty(0)
        ldr_z = np.concatenate([o["ldr_z"] for o in others]) if others else np.empty(0)
        ldr_y = np.concatenate([o["ldr_y"] for o in others]) if others else np.empty(0)

        # Fit `tau_seq` strictly on `others` BEFORE fitting the 6-param logistic rejector (zero leakage!)
        tau_seq = _fit_seq_temperature_sparse(seq_ll, seq_ti)
        use_tk = best_thr if (thr_data_keys and best_thr in thr_data_keys) else None
        w_box, w_core, w_llr, w_lltok, w_pseq, b_det = _fit_logistic_on_oof_folds(others, use_tk, tau_seq=tau_seq)
        tau_up = _fit_binary_temperature(up_z, up_y, target_prior=0.5)
        tau_ldr, b_ldr = _fit_binary_platt(ldr_z, ldr_y, pi_map=pi_map)
        cal_f: dict[str, float] = {
            "prob_thr": round(best_thr, 3),
            "tau_seq": round(tau_seq, 4),
            "w_box": round(w_box, 4),
            "w_core": round(w_core, 4),
            "w_llr": round(w_llr, 4),
            "w_lltok": round(w_lltok, 4),
            "w_pseq": round(w_pseq, 4),
            "b_det": round(b_det, 4),
            "tau_up": round(tau_up, 4),
            "tau_ldr": round(tau_ldr, 4),
            "b_ldr": round(b_ldr, 4),
        }
        cals.append(cal_f)

    # Strictly held-out calibrated OOF diagnostics
    seq_nll_raw, seq_nll_cal, seq_top_p, seq_hit = [], [], [], []
    code_p, code_y, code_e2e_pred = [], [], []
    up_p, up_y = [], []
    ldr_p, ldr_y = [], []
    for fi, o in enumerate(oof_by_fold):
        c = cals[fi]
        for d, ti in zip(o["seq_ll"], o["seq_ti"]):
            if ti not in d or len(d) < 2:
                continue
            keys = list(d.keys())
            ll = np.array([d[k] for k in keys], dtype=np.float64)
            pos = keys.index(ti)
            for tv, acc in ((1.0, seq_nll_raw), (c["tau_seq"], seq_nll_cal)):
                s = ll / tv
                m = float(np.max(s))
                acc.append(float(m + math.log(max(float(np.exp(np.clip(s - m, -60.0, 0.0)).sum()), 1e-12)) - s[pos]))
            sc = ll / c["tau_seq"]
            sc -= sc.max()
            pr = np.exp(np.clip(sc, -60.0, 0.0))
            pr /= max(float(pr.sum()), 1e-12)
            pred_pos = int(np.argmax(pr))
            seq_top_p.append(float(pr[pred_pos]))
            seq_hit.append(1.0 if pred_pos == pos else 0.0)
        td = o["thr_data"][c["prob_thr"]] if ("thr_data" in o and c["prob_thr"] in o["thr_data"]) else o
        if len(td["box_z"]):
            bz = np.asarray(td["box_z"], dtype=np.float64)
            cz = np.asarray(td["core_z"], dtype=np.float64)
            dl = np.asarray(td["det_llr"], dtype=np.float64)
            dt = np.asarray(td.get("det_lltok", np.zeros_like(dl)), dtype=np.float64)
            dp = _log_pseq_from_canon_lls(td["det_canon_ll"], c["tau_seq"]) if "det_canon_ll" in td else np.zeros_like(dl)
            ip = np.asarray(td.get("det_is_prop", np.ones_like(dl, dtype=bool)), dtype=bool)
            p_raw = _sigmoid(c["w_box"] * bz + c["w_core"] * cz + c["w_llr"] * dl + c["w_lltok"] * dt + c["w_pseq"] * dp + c["b_det"])
            code_p.append(np.where(ip, p_raw, 0.0))
            code_y.append(np.asarray(td["det_y"], dtype=np.float64))
            code_e2e_pred.append(ip & (p_raw >= 0.5))
        if len(o["up_z"]):
            up_p.append(_sigmoid(o["up_z"] / c["tau_up"]))
            up_y.append(o["up_y"])
        if len(o["ldr_z"]):
            ldr_p.append(_sigmoid(o["ldr_z"] / c["tau_ldr"] + c["b_ldr"]))
            ldr_y.append(o["ldr_y"])

    diag: dict = {"pi_map_leader": round(pi_map, 4), "pi_train_leader": round(ARROW_PI_TRAIN, 4)}
    if seq_nll_cal:
        sp, sh = np.asarray(seq_top_p), np.asarray(seq_hit)
        diag.update({
            "seq_nll_raw": round(float(np.mean(seq_nll_raw)), 4),
            "seq_nll_cal": round(float(np.mean(seq_nll_cal)), 4),
            "seq_top1_acc": round(float(sh.mean()), 4),
            "seq_ece": round(float(_binary_ece(sp, sh) or 0.0), 4),
        })
    if code_p:
        cp, cy, cpred = np.concatenate(code_p), np.concatenate(code_y), np.concatenate(code_e2e_pred)
        n_pos_c = int((cy == 1).sum())
        n_neg_c = int((cy == 0).sum())
        w_bal = np.where(cy == 1, 0.5 / max(n_pos_c, 1), 0.5 / max(n_neg_c, 1)) if (n_pos_c and n_neg_c) else None
        diag.update({
            "code_ece_bal": round(float(_binary_ece(cp, cy, sample_w=w_bal) or 0.0), 4),
            "code_ece": round(float(_binary_ece(cp, cy) or 0.0), 4),
            "code_pos_keep_cal": round(float(cpred[cy == 1].mean()), 4) if n_pos_c else None,
            "code_neg_rej_cal": round(float((~cpred[cy == 0]).mean()), 4) if n_neg_c else None,
        })
    if up_p:
        up, uy = np.concatenate(up_p), np.concatenate(up_y)
        diag["upright_acc"] = round(float(((up >= 0.5) == (uy == 1)).mean()), 4)
    if ldr_p:
        lp, ly = np.concatenate(ldr_p), np.concatenate(ldr_y)
        tp = int(((lp >= 0.5) & (ly == 1)).sum())
        fp = int(((lp >= 0.5) & (ly == 0)).sum())
        fn = int(((lp < 0.5) & (ly == 1)).sum())
        diag["leader_cal_f1_at_0.5"] = round(2.0 * tp / max(2 * tp + fp + fn, 1), 4)
        diag["leader_cal_precision"] = round(tp / max(tp + fp, 1), 4)
        diag["leader_cal_recall"] = round(tp / max(tp + fn, 1), 4)
    return cals, diag


# ---------------------------------------------------------------------------
# Pure-Synthetic Shared Pretrain (Validation-Monitored Early Stopping)
# ---------------------------------------------------------------------------


def pretrain_synth_spotter(
    device: torch.device,
    steps: int = DEFAULT_PRETRAIN_STEPS,
    seed: int = DEFAULT_SEED,
    save_path: Path | None = SYNTH_BASE_PATH,
    cache_path: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Pre-train ONE shared `ZoneSpotter v2` base strictly on pure PIL/OpenCV synthetic scenes (ZERO real pixels!)
    using validation-monitored `ReduceLROnPlateau` + best-checkpoint early stopping."""
    if steps <= 0:
        return {k: v.cpu() for k, v in ZoneSpotter(width=DEFAULT_WIDTH).state_dict().items()}
    for cand in (save_path, cache_path):
        if cand is not None and cand.is_file():
            ck = torch.load(cand, map_location="cpu", weights_only=False)
            if (
                ck.get("arch") == "zonespotter_v2_3ch_aspp"
                and ck.get("patch_px") == PATCH_PX
                and ck.get("roi_h") == ROI_H
                and ck.get("vocab_size") == ATTN_VOCAB_SIZE
                and ck.get("width") == DEFAULT_WIDTH
                and ck.get("synth_version") == SPOTTER_SYNTH_VERSION
                and ck.get("steps", 0) >= min(steps, 400)
            ):
                print(f"Loaded cached synthetic ZoneSpotter v2 base ({cand}, acc={ck.get('synth_acc')})", flush=True)
                if save_path is not None and cand != save_path:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = save_path.with_name(f".{save_path.name}.{os.getpid()}.tmp")
                    torch.save(ck, tmp)
                    os.replace(tmp, save_path)
                return ck["state_dict"]

    rng = np.random.default_rng(seed + 8888)
    torch.manual_seed(seed + 8888)
    synth = _SynthSceneGen(glyph_bank=None)
    net = ZoneSpotter(width=DEFAULT_WIDTH).to(device)

    # --- Phase 1: Fast 2D-Attention Recognizer Warm-up (`roi_u=None`, validation-monitored early stopping!) ---
    rec_prefixes = ("rec_stem_x", "rec_l1", "rec_l2", "mem_proj", "tok_emb", "pos_dec", "dec_layers", "dec_norm", "out_proj", "up_head")
    rec_params = [p for n, p in net.named_parameters() if any(n.startswith(pfx) for pfx in rec_prefixes)]
    max_warm = 4500 if steps >= 300 else max(300, steps)
    lr_w_base = 1.8e-3
    opt_w = torch.optim.AdamW(rec_params, lr=lr_w_base, weight_decay=2e-4)

    # Fixed 192-strip held-out synthetic validation suite (covers single, stacked, OOV, & empty!)
    val_rng = np.random.default_rng(seed + 99991)
    val_s_np, val_toks = synth.sample_strip_batch(192, val_rng)
    val_s_t = torch.from_numpy(val_s_np).to(device)
    val_strs = [decode_tokens(t) for t in val_toks]

    best_w_acc = -1.0
    best_w_state = None
    stale_w = 0
    lr_w_cur = lr_w_base
    t_w0 = time.perf_counter()
    net.train()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut = pool.submit(synth.sample_strip_batch, 48, np.random.default_rng(seed + 7777))
        ema_w = 0.0
        for ws in range(max_warm):
            # 200-step linear warmup -> plateau-driven decay
            lr_step = lr_w_cur * min(1.0, float(ws + 1) / 200.0)
            for pg in opt_w.param_groups:
                pg["lr"] = lr_step
            strips_np, toks_w = fut.result()
            if ws + 1 < max_warm:
                fut = pool.submit(synth.sample_strip_batch, 48, np.random.default_rng(seed + 7778 + ws))
            x3 = torch.from_numpy(strips_np).to(device)
            gamma = torch.empty((48, 1, 1, 1), device=device).uniform_(0.75, 1.35)
            x3[:, :2] = (x3[:, :2].clamp(1e-4, 1.0).pow(gamma) + torch.randn_like(x3[:, :2]) * 0.02).clamp(0.0, 1.0)

            x3 = _dim_x_text_rois(x3, prob=0.12)
            rois_cat = torch.cat([x3, torch.flip(x3[:24], dims=(2, 3))], dim=0)
            mem_w, up_w = net.encode_rois(rois_cat, None)
            tin_w, tout_w = _pack_seq2seq_targets(toks_w, device)
            tin_w = _corrupt_tgt_in(tin_w, prob=0.12)
            logits_w = net.decode_teacher(mem_w[:48], tin_w)
            l_seq = F.cross_entropy(logits_w.reshape(-1, net.vocab_size), tout_w.reshape(-1), ignore_index=ATTN_PAD, label_smoothing=0.01)
            # Only supervise `up_head` on non-empty strips!
            non_emp = torch.tensor([len(t) > 0 for t in toks_w], dtype=torch.bool, device=device)
            up_pos = up_w[:48][non_emp]
            up_neg = up_w[48:][non_emp[:24]]
            if len(up_pos) and len(up_neg):
                l_up = F.binary_cross_entropy_with_logits(
                    torch.cat([up_pos, up_neg]),
                    torch.cat([torch.ones(len(up_pos), device=device), torch.zeros(len(up_neg), device=device)]),
                    pos_weight=torch.tensor(float(len(up_neg)) / float(len(up_pos)), device=device),
                )
            else:
                l_up = torch.tensor(0.0, device=device)
            loss_w = l_seq + 0.50 * l_up
            opt_w.zero_grad(set_to_none=True)
            loss_w.backward()
            torch.nn.utils.clip_grad_norm_(rec_params, 2.0)
            opt_w.step()
            if ws == 0 or (ws + 1) % 25 == 0:
                v_l = float(l_seq.item())
                ema_w = v_l if ws == 0 else (0.75 * ema_w + 0.25 * v_l)

            if (ws + 1) % 300 == 0 or ws + 1 == max_warm:
                net.eval()
                with torch.no_grad():
                    preds_v = []
                    for s_i in range(0, 192, 64):
                        mv, _ = net.encode_rois(val_s_t[s_i : s_i + 64], None)
                        ps_v, _ = net.greedy_decode_mem(mv)
                        preds_v.extend(ps_v)
                hits_v = sum(p == g for p, g in zip(preds_v, val_strs))
                acc_v = hits_v / 192.0
                print(
                    f"Spotter v2 recognizer warm-up {ws+1}/{max_warm}: seq_ce={ema_w:.3f} "
                    f"val_exact={hits_v}/192 ({100*acc_v:.1f}%) lr={lr_w_cur:.1e} [{time.perf_counter()-t_w0:.1f}s]",
                    flush=True,
                )
                if acc_v > best_w_acc + 0.005:
                    best_w_acc = acc_v
                    best_w_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    stale_w = 0
                else:
                    stale_w += 1
                    if stale_w == 2:
                        lr_w_cur = max(lr_w_cur * 0.5, 1e-4)
                    elif stale_w >= 4 and (ws + 1) >= 1200:
                        print(f"Warm-up converged at step {ws+1} (best val_exact={100*best_w_acc:.1f}%)", flush=True)
                        break
                if acc_v >= 0.965 and (ws + 1) >= 1500:
                    print(f"Warm-up reached target {100*acc_v:.1f}% at step {ws+1}", flush=True)
                    break
                net.train()

    if best_w_state is not None:
        net.load_state_dict(best_w_state)

    # --- Phase 2: Joint End-to-End U-Net + 2D-Attention Pretrain (with validation early stopping!) ---
    rec_id_set = {id(p) for p in rec_params}
    unet_params = [p for p in net.parameters() if id(p) not in rec_id_set]
    lr_u_cur, lr_r_cur = 2.0e-3, 4.0e-4
    opt = torch.optim.AdamW(
        [{"params": unet_params, "lr": lr_u_cur}, {"params": rec_params, "lr": lr_r_cur}],
        weight_decay=2e-4,
    )

    # Fixed 16-tile held-out synthetic scene validation set
    ev_rng = np.random.default_rng(12345)
    val_tiles = [synth.sample_tile(ev_rng) for _ in range(16)]

    net.train()
    ema: dict[str, float] = {}
    best_p2 = -1e9
    best_p2_state = None
    acc_last = best_w_acc
    stale_p2 = 0
    B = 6

    def _gen_scene_batch(s_seed: int) -> list[dict]:
        r_loc = np.random.default_rng(s_seed)
        return [synth.sample_tile(r_loc) for _ in range(B)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_tiles = pool.submit(_gen_scene_batch, seed + 20000)
        for step in range(steps):
            warm_f = min(1.0, float(step + 1) / 100.0)
            opt.param_groups[0]["lr"] = lr_u_cur * warm_f
            opt.param_groups[1]["lr"] = lr_r_cur * warm_f
            tiles = fut_tiles.result()
            if step + 1 < steps:
                fut_tiles = pool.submit(_gen_scene_batch, seed + 20001 + step)
            x = _augment_pair_patch(torch.from_numpy(np.stack([t["x"] for t in tiles])).to(device))
            tb = torch.from_numpy(np.stack([t["t_box"] for t in tiles])).to(device)
            tc = torch.from_numpy(np.stack([t["t_core"] for t in tiles])).to(device)
            ms = torch.ones_like(tb)
            toff = torch.from_numpy(np.stack([t["t_off"] for t in tiles])).to(device)
            tsize = torch.from_numpy(np.stack([t["t_size"] for t in tiles])).to(device)
            tori = torch.from_numpy(np.stack([t["t_ori"] for t in tiles])).to(device)
            wreg = torch.from_numpy(np.stack([t["w_reg"] for t in tiles])).to(device)

            pos_b: list[dict] = []
            neg_b: list[tuple[int, float, float, float, float, float, list[int]]] = []
            for bi, t in enumerate(tiles):
                for pb in t["pos_boxes"]:
                    d = dict(pb); d["b"] = bi; pos_b.append(d)
                oov_t = [nb for nb in t["neg_boxes"] if nb[5]]
                blk_t = [nb for nb in t["neg_boxes"] if not nb[5]]
                for nb in oov_t[:2] + blk_t[:1]:
                    neg_b.append((bi, nb[0], nb[1], nb[2], nb[3], nb[4], nb[5]))

            log_now = (step == 0) or ((step + 1) % 25 == 0) or ((step + 1) % 200 == 0) or (step + 1 == steps)
            loss, st = _spotter_train_step(
                net, x, tb, ms, tc, ms, toff, tsize, tori, wreg,
                pos_b, neg_b, rng, label_smoothing=0.0, need_stats=log_now,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            for k, v in st.items():
                ema[k] = v if k not in ema else (0.75 * ema[k] + 0.25 * v)

            if (step + 1) % 200 == 0 or step + 1 == steps:
                net.eval()
                hits = tot = 0
                ious_s: list[float] = []
                with torch.no_grad():
                    for t in val_tiles:
                        if not t["pos_boxes"]:
                            continue
                        xt = torch.from_numpy(t["x"][None]).to(device)
                        d_e, u1_e = net.forward_dense(xt)
                        props_s = extract_proposals(d_e[0].cpu().numpy(), prob_thr=0.35)
                        pbs = t["pos_boxes"]
                        for p in pbs:
                            biou = max(
                                (obb_overlap(p["cx_px"] * 3, -p["cy_px"] * 3, p["w_ft"], p["h_ft"], p["cw_deg"], q["cx_px"] * 3, -q["cy_px"] * 3, q["w_ft"], q["h_ft"], q["angle_deg"])[0] for q in props_s),
                                default=0.0,
                            )
                            ious_s.append(biou)
                        rx, ru = roi_rotate_differentiable(
                            u1_e, xt,
                            torch.zeros(len(pbs), dtype=torch.long, device=device),
                            torch.tensor([p["cx_px"] for p in pbs], dtype=torch.float32, device=device),
                            torch.tensor([p["cy_px"] for p in pbs], dtype=torch.float32, device=device),
                            torch.tensor([p["w_ft"] for p in pbs], dtype=torch.float32, device=device),
                            torch.tensor([p["h_ft"] for p in pbs], dtype=torch.float32, device=device),
                            torch.tensor([math.radians(p["cw_deg"]) for p in pbs], dtype=torch.float32, device=device),
                        )
                        mem_e, _ = net.encode_rois(rx, ru)
                        preds_e, _ = net.greedy_decode_mem(mem_e)
                        for g_txt, p in zip(preds_e, pbs):
                            hits += int(g_txt == decode_tokens(p["tokens"]))
                            tot += 1
                acc_last = hits / max(tot, 1)
                miou = float(np.mean(ious_s)) if ious_s else 0.0
                comp = miou + acc_last
                print(
                    f"Spotter v2 synth pretrain {step+1}/{steps}: "
                    f"box={ema['box']:.3f} core={ema['core']:.3f} off={ema['off']:.3f} size={ema['size']:.3f} "
                    f"corner={ema['corner']:.3f} seq={ema['seq']:.3f} | synth_iou={miou:.3f} synth_acc={hits}/{tot} ({100*acc_last:.1f}%)",
                    flush=True,
                )
                if comp > best_p2 + 0.005:
                    best_p2 = comp
                    best_p2_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    stale_p2 = 0
                else:
                    stale_p2 += 1
                    if stale_p2 == 2:
                        lr_u_cur *= 0.5; lr_r_cur *= 0.5
                    elif stale_p2 >= 4 and (step + 1) >= 600:
                        print(f"Synth pretrain converged at step {step+1} (best score={best_p2:.3f})", flush=True)
                        break
                net.train()

    if best_p2_state is not None:
        net.load_state_dict(best_p2_state)
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_path.with_name(f".{save_path.name}.{os.getpid()}.tmp")
        torch.save({
            "arch": "zonespotter_v2_3ch_aspp",
            "patch_px": PATCH_PX,
            "roi_h": ROI_H,
            "state_dict": state,
            "vocab_size": ATTN_VOCAB_SIZE,
            "width": DEFAULT_WIDTH,
            "synth_version": SPOTTER_SYNTH_VERSION,
            "steps": steps,
            "synth_acc": round(acc_last, 4),
        }, tmp)
        os.replace(tmp, save_path)
    return state


# ---------------------------------------------------------------------------
# 4-Fold Spatial K-D Tree End-to-End Training with Inner-Val Early Stopping
# ---------------------------------------------------------------------------


def _build_eval_grids(patch_px: int, raw_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    half_ft = (patch_px - 1) * 0.5 * DETECT_FT_PER_PX
    xs = torch.linspace(-half_ft, half_ft, patch_px, device=device)
    ys = torch.linspace(half_ft, -half_ft, patch_px, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    rh = (raw_size - 1) * 0.5
    cc_g, cr_g = (gx / CLOSE_FT_PER_PX) / rh, -(gy / CLOSE_FT_PER_PX) / rh
    in_c = (cc_g.abs() <= 0.98) & (cr_g.abs() <= 0.98)
    gc = torch.stack([cc_g, cr_g], dim=-1).unsqueeze(0)
    gw = torch.stack([(gx / WIDE_FT_PER_PX) / rh, -(gy / WIDE_FT_PER_PX) / rh], dim=-1).unsqueeze(0)
    return gc, gw, in_c.view(1, 1, patch_px, patch_px)


def _warp_eval_pair(raw: torch.Tensor, gc: torch.Tensor, gw: torch.Tensor, in_c: torch.Tensor) -> torch.Tensor:
    B = raw.shape[0]
    gc_b = gc.expand(B, -1, -1, -1)
    gw_b = gw.expand(B, -1, -1, -1)
    r_c = F.grid_sample(raw[:, 0:1], gc_b, mode="bilinear", padding_mode="zeros", align_corners=True)
    r_w = F.grid_sample(raw[:, 1:2], gw_b, mode="bilinear", padding_mode="zeros", align_corners=True)
    x_raw = torch.where(in_c, r_c, r_w)
    if raw.shape[1] >= 4:
        t_c = F.grid_sample(raw[:, 2:3], gc_b, mode="bilinear", padding_mode="zeros", align_corners=True)
        t_w = F.grid_sample(raw[:, 3:4], gw_b, mode="bilinear", padding_mode="zeros", align_corners=True)
        x_txt = torch.where(in_c, t_c, t_w)
    else:
        x_txt = x_raw
    if raw.shape[1] >= 6:
        z_c = F.grid_sample(raw[:, 4:5], gc_b, mode="bilinear", padding_mode="zeros", align_corners=True)
        z_w = F.grid_sample(raw[:, 5:6], gw_b, mode="bilinear", padding_mode="zeros", align_corners=True)
        x_zbd = torch.where(in_c, z_c, z_w)
    else:
        x_zbd = torch.zeros_like(x_txt)
    return torch.cat([x_txt, x_raw, x_zbd], dim=1)


class _SpotterEMA:
    """BN-safe Exponential Moving Average of `ZoneSpotter` float parameters & float buffers (never casts int64
    `num_batches_tracked`, warms up decay `min(max_decay, (1 + step) / (10 + step))` to flush synth base!)."""

    def __init__(self, net: ZoneSpotter, max_decay: float = 0.995):
        self.max_decay = float(max_decay)
        self.shadow: dict[str, torch.Tensor] = {k: v.detach().clone() for k, v in net.state_dict().items()}
        self._float_keys: list[str] = [k for k, v in self.shadow.items() if v.is_floating_point()]
        self._nonfloat_keys: list[str] = [k for k, v in self.shadow.items() if not v.is_floating_point()]
        self._shadow_floats: list[torch.Tensor] = [self.shadow[k] for k in self._float_keys]
        self.updates = 0

    @torch.no_grad()
    def update(self, net: ZoneSpotter) -> None:
        self.updates += 1
        d = min(self.max_decay, float(1 + self.updates) / float(10 + self.updates))
        sd = net.state_dict()
        if self._shadow_floats:
            src_floats = [sd[k].detach() for k in self._float_keys]
            torch._foreach_lerp_(self._shadow_floats, src_floats, 1.0 - d)
        for k in self._nonfloat_keys:
            self.shadow[k].copy_(sd[k].detach())

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


@torch.no_grad()
def _refresh_spotter_bn(
    net: ZoneSpotter,
    sample_fn,
    n_batches: int = 24,
) -> None:
    """Recompute exact `BatchNorm2d` running stats on `net` across BOTH `forward_dense` AND `encode_rois`."""
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None  # exact cumulative moving average over the `n_batches` refresh passes
    net.train()
    for _ in range(n_batches):
        x_cat, pos_b = sample_fn()
        _, u1 = net.forward_dense(x_cat)
        if pos_b:
            dev = x_cat.device
            rx, ru = roi_rotate_differentiable(
                u1, x_cat,
                torch.tensor([pb["b"] for pb in pos_b], dtype=torch.long, device=dev),
                torch.tensor([pb["cx_px"] for pb in pos_b], dtype=torch.float32, device=dev),
                torch.tensor([pb["cy_px"] for pb in pos_b], dtype=torch.float32, device=dev),
                torch.tensor([pb["w_ft"] for pb in pos_b], dtype=torch.float32, device=dev),
                torch.tensor([pb["h_ft"] for pb in pos_b], dtype=torch.float32, device=dev),
                torch.tensor([math.radians(pb["cw_deg"]) for pb in pos_b], dtype=torch.float32, device=dev),
            )
            net.encode_rois(rx, ru)
    for m in net.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.momentum = 0.1
    net.eval()


def _split_sha256(
    tr_pos: np.ndarray,
    iv_idx: np.ndarray,
    tr_neg: np.ndarray,
    content_arrays: tuple[np.ndarray, ...] = (),
    inknet_path: Path | None = None,
) -> str:
    h = hashlib.sha256()
    for a in (tr_pos, iv_idx, tr_neg):
        h.update(np.asarray(a, dtype=np.int64).tobytes())
        h.update(b"|")
    for arr in content_arrays:
        if arr.dtype.kind in ("U", "O", "S"):
            h.update("\x1f".join(str(v) for v in arr.tolist()).encode("utf-8"))
        else:
            h.update(np.ascontiguousarray(arr).tobytes())
        h.update(b"|")
    if inknet_path is not None and inknet_path.is_file():
        with open(inknet_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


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
    from sfzmaps.zonereader.codenet import inknet as inknet_mod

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
    from sfzmaps.zonereader.codenet import inknet as inknet_mod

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

    from sfzmaps.zonereader.codenet import inknet as inknet_mod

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

    from sfzmaps.zonereader.codenet import inknet as inknet_mod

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


def train_spotter(
    out_dir: Path | None = None,
    inputs_dir: Path | None = None,
    device: str | None = None,
    pretrain_steps: int = DEFAULT_PRETRAIN_STEPS,
    steps: int = DEFAULT_STEPS,
    arrow_steps: int = DEFAULT_ARROW_STEPS,
    seed: int = DEFAULT_SEED,
    keep_existing_arrow: bool = False,
    audited_only: bool = True,
) -> dict:
    """Train all 4 strictly held-out Spatial K-D Tree unified `ZoneSpotter v2` (+ `ArrowNet`) models
    with inner-validation `ReduceLROnPlateau` + best-checkpoint early stopping and nested OOF calibration.
    When `audited_only=True` (default), OCR training and OOF calibration strictly use only rows adjudicated
    in `ocr_training_boxes.csv` (zero unaudited legacy positives/negatives or Stage-1 pseudo-boxes)."""
    dev = torch.device(device or find_device.default_device())
    meta, crops = data_mod.load_or_build_human_dataset(inputs_dir=inputs_dir)
    if meta.empty:
        raise RuntimeError("no human OCR labels found under pipeline/inputs/")

    target = Path(out_dir or paths.CODENET_MODEL_DIR)
    existing_arrows: dict[str, dict[str, torch.Tensor]] = {}
    if keep_existing_arrow:
        for f in paths.OCR_FOLDS:
            ck_p = target / f"codenet_{f}.pt"
            if ck_p.is_file():
                ck_old = torch.load(ck_p, map_location="cpu", weights_only=False)
                if (
                    "arrow_state" in ck_old
                    and ck_old.get("arrow_arch") == ARROW_ARCH
                    and int(ck_old.get("arrow_in_ch", 0)) == ARROW_IN_CH
                    and int(ck_old.get("arrow_width", ARROW_WIDTH)) == ARROW_WIDTH
                ):
                    existing_arrows[f] = ck_old["arrow_state"]
    part = runs.fresh_folder(target)

    folds = meta["ocr_fold"].to_numpy(dtype=np.int64) if "ocr_fold" in meta.columns else grid.ocr_fold_of(meta[["wx", "wy"]].to_numpy(dtype=np.float64)).astype(np.int64)
    is_code = meta["is_code"].to_numpy(dtype=np.int64)
    is_height = meta["is_height"].to_numpy(dtype=bool)
    series_arr = meta["series"].astype(str).to_numpy()
    sheet_arr = meta["sheet"].astype(str).to_numpy()
    code_arr = meta["code"].astype(str).to_numpy()
    ctc_arr = meta["ctc_text"].astype(str).to_numpy() if "ctc_text" in meta.columns else code_arr
    has_box = meta["has_box"].to_numpy(dtype=bool) if "has_box" in meta.columns else np.zeros(len(meta), dtype=bool)
    audited = meta["audited"].to_numpy(dtype=bool) if "audited" in meta.columns else (has_box | (is_code == 0))
    ocr_elig = audited if audited_only else np.ones(len(meta), dtype=bool)
    bw_arr = meta["box_w_ft"].to_numpy(dtype=np.float32) if "box_w_ft" in meta.columns else np.full(len(meta), np.nan, dtype=np.float32)
    bh_arr = meta["box_h_ft"].to_numpy(dtype=np.float32) if "box_h_ft" in meta.columns else np.full(len(meta), np.nan, dtype=np.float32)
    ba_arr = meta["box_angle_deg"].to_numpy(dtype=np.float32) if "box_angle_deg" in meta.columns else np.full(len(meta), np.nan, dtype=np.float32)
    wx_arr = meta["wx"].to_numpy(dtype=np.float64)
    wy_arr = meta["wy"].to_numpy(dtype=np.float64)
    has_leader = meta["has_leader"].to_numpy(dtype=np.int64)
    dx_arr = meta["dx_ft"].to_numpy(dtype=np.float32)
    dy_arr = meta["dy_ft"].to_numpy(dtype=np.float32)
    has_vec = (has_leader == 1) & np.isfinite(dx_arr) & np.isfinite(dy_arr)
    encoded = [encode_text(c) if ic == 1 else [] for ic, c in zip(is_code, ctc_arr)]

    full_bank = glyphbank.GlyphBank.from_dataset(meta, crops)
    synth = _SynthSceneGen()
    trie_cache: dict[tuple[str, bool], EraTrie] = {}

    def _get_trie(ser: str, is_h_flag: bool) -> EraTrie:
        key = (ser, bool(is_h_flag))
        if key not in trie_cache:
            trie_cache[key] = build_era_trie(ser, is_height=bool(is_h_flag))
        return trie_cache[key]

    ckpts: list[dict] = []
    oof_list: list[dict] = []
    summary: dict[str, dict] = {}
    arrow_in_ch = ARROW_IN_CH
    keep_ldr_idx = np.flatnonzero((has_leader == 1) | ((has_leader == 0) & (is_code != 0)))
    ldr_pos_of = {int(gi): loc for loc, gi in enumerate(keep_ldr_idx)}

    from sfzmaps.zonereader.codenet import inknet as inknet_mod

    with gpu.gpu_turn(exclusive=True, device=dev):
        ink_net = inknet_mod.load_inknet(device=dev)
        meta_ldr = meta.iloc[keep_ldr_idx].reset_index(drop=True)
        crops7_arrow = _build_arrow_dataset_7ch(meta_ldr, dev)
        is_dig2000_ldr = (meta_ldr["series"].astype(str).to_numpy() == paths.SERIES_2000) if len(meta_ldr) else np.empty(0, dtype=bool)
        base_state = (
            pretrain_synth_spotter(
                dev, steps=pretrain_steps, seed=seed,
                save_path=part / "zonespotter_synth_base.pt",
                cache_path=target / "zonespotter_synth_base.pt" if (target / "zonespotter_synth_base.pt").is_file() else SYNTH_BASE_PATH,
            )
            if pretrain_steps > 0
            else None
        )

        gc_std, gw_std, inc_std = _build_eval_grids(PATCH_PX, crops.shape[-1], dev)
        gc_wide, gw_wide, inc_wide = _build_eval_grids(EVAL_WIDE_PATCH_PX, crops.shape[-1], dev)
        thr_grid = (0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.45)

        def _dom_w(pool_idx: np.ndarray) -> np.ndarray:
            if not len(pool_idx):
                return np.empty(0, dtype=np.float64)
            cc = pd.Series(code_arr[pool_idx]).value_counts().to_dict()
            grp = np.where(is_height[pool_idx], 0, np.where(series_arr[pool_idx] == paths.SERIES_2000, 2, 1))
            gc = np.bincount(grp, minlength=3).astype(np.float64)
            gt_w = np.sqrt(np.maximum(gc, 1.0))
            gb = (gt_w / gt_w.sum()) / np.maximum(gc, 1.0)
            w = np.array([gb[g] * (float(cc[code_arr[i]]) ** -0.25) for i, g in zip(pool_idx, grp)], dtype=np.float64)
            return w / w.sum()

        def _build_sib_map(
            pool_idx: np.ndarray,
            wx_eff: np.ndarray,
            wy_eff: np.ndarray,
            bw_eff: np.ndarray,
            bh_eff: np.ndarray,
            ba_eff: np.ndarray,
            enc_eff: list[list[int]],
            wt_eff: np.ndarray,
        ) -> dict[int, list[tuple[float, float, float, float, float, str, list[int], float]]]:
            sib_m: dict[int, list[tuple[float, float, float, float, float, str, list[int], float]]] = {}
            by_ss: dict[tuple[str, str], list[int]] = {}
            for gi in pool_idx:
                by_ss.setdefault((series_arr[gi], sheet_arr[gi]), []).append(int(gi))
            for idxs_s in by_ss.values():
                for gi in idxs_s:
                    sibs = []
                    for gj in idxs_s:
                        if gj == gi:
                            continue
                        dx_w = float(wx_eff[gj] - wx_arr[gi])
                        dy_w = float(wy_eff[gj] - wy_arr[gi])
                        if dx_w * dx_w + dy_w * dy_w <= 650.0 ** 2:
                            sibs.append((dx_w, dy_w, float(bw_eff[gj]), float(bh_eff[gj]), float(ba_eff[gj]), code_arr[gj], enc_eff[gj], float(wt_eff[gj])))
                    if sibs:
                        sib_m[gi] = sibs
            return sib_m

        def _read_prop_unified(
            net_r: ZoneSpotter,
            u1_e: torch.Tensor,
            xp: torch.Tensor,
            trie: EraTrie,
            r_cx: float,
            r_cy: float,
            r_w: float,
            r_h: float,
            r_a: float,
            r_oc: float,
            r_det_score: float = 0.0,
        ) -> tuple[float, str, str, float, float, dict[int, float], torch.Tensor, list[int]]:
            """Run IDENTICAL angle-search + `up_head`-gated `FALLBACK_ANGLES_16` on OOF positives, OOF negatives,
            and Stage-1 pseudo-boxing! Returns `(J, top_code, greedy_str, llr, ll_tok, canon_ll, best_mem1, best_sp_toks)`."""
            def _eval_angs(angs: tuple[float, ...], gate_up: bool) -> tuple[float, str, str, float, float, dict[int, float], torch.Tensor, list[int]] | None:
                na = len(angs)
                rx_t, ru_t = roi_rotate_differentiable(
                    u1_e, xp, torch.zeros(na, dtype=torch.long, device=dev),
                    torch.full((na,), r_cx, device=dev), torch.full((na,), r_cy, device=dev),
                    torch.full((na,), r_w, device=dev), torch.full((na,), r_h, device=dev),
                    torch.tensor([math.radians(d) for d in angs], device=dev),
                )
                mem_t, uzt = net_r.encode_rois(rx_t, ru_t)
                pu_t = _sigmoid(uzt.cpu().numpy().astype(np.float64))
                if gate_up and na > 2:
                    cand_j = [j for j in range(na) if pu_t[j] >= 0.15]
                    if not cand_j:
                        cand_j = list(np.argsort(pu_t)[-2:])
                else:
                    cand_j = list(range(na))
                sel_t = torch.tensor(cand_j, dtype=torch.long, device=dev)
                mem_sel = mem_t.index_select(0, sel_t)
                tf_t, ff_t = net_r.decode_beam_and_free(mem_sel, trie, beam_trie=6, beam_free=4)
                g_sel, _ = net_r.greedy_decode_mem(mem_sel)
                best_r = None
                for local_k, j in enumerate(cand_j):
                    cs, ps, llr_v, lltok_v, canon_ll = marginalize_and_score_beam(tf_t[local_k], ff_t[local_k], trie, tau_seq=1.0, k=1)
                    J = float(pu_t[j]) * ps[0] * math.exp(max(-20.0, min(0.0, llr_v)))
                    if best_r is None or J > best_r[0]:
                        best_sp = list(tf_t[local_k][0][1]) if tf_t[local_k] else []
                        if tf_t[local_k]:
                            top_tf = max(tf_t[local_k], key=lambda item: item[0])
                            best_sp = list(top_tf[1])
                        best_r = (J, cs[0], g_sel[local_k], llr_v, lltok_v, canon_ll, mem_sel[local_k : local_k + 1], best_sp)
                return best_r

            best_r = _eval_angs((r_a, r_a + 180.0), gate_up=False) if r_oc >= 0.50 else None
            need_fb = (
                (r_oc < 0.65)
                or (r_w / max(r_h, 1.0) < 1.80 and (best_r is None or best_r[0] < 0.70))
                or (r_det_score >= 0.50 and (best_r is None or best_r[0] < 0.55))
            )
            if need_fb:
                fb_r = _eval_angs(FALLBACK_ANGLES_16, gate_up=True)
                if fb_r is not None and (best_r is None or fb_r[0] > best_r[0]):
                    best_r = fb_r
            assert best_r is not None
            return best_r

        def _train_one_stage(
            stage_tag: str,
            stage_steps: int,
            stage_seed: int,
            aud_pool: np.ndarray,
            pseudo_pool: np.ndarray,
            tr_neg_pool: np.ndarray,
            iv_idx: np.ndarray,
            bw_eff: np.ndarray,
            bh_eff: np.ndarray,
            ba_eff: np.ndarray,
            dx_eff: np.ndarray,
            dy_eff: np.ndarray,
            enc_eff: list[list[int]],
            wt_eff: np.ndarray,
            sib_m: dict,
        ) -> tuple[ZoneSpotter, dict[str, float]]:
            rng_s = np.random.default_rng(stage_seed)
            torch.manual_seed(stage_seed)
            w_aud = _dom_w(aud_pool)
            w_pse = _dom_w(pseudo_pool)
            net_s = ZoneSpotter(width=DEFAULT_WIDTH).to(dev)
            if base_state is not None:
                net_s.load_state_dict(base_state)
            lr_max = 7e-4 if base_state is not None else 1.5e-3
            lr_min = 5e-5
            warmup_s = min(100, max(1, stage_steps // 5))
            opt_s = torch.optim.AdamW(net_s.parameters(), lr=lr_max, weight_decay=2.5e-4)
            ema_w = _SpotterEMA(net_s, max_decay=0.995)

            def _make_batch(local_rng: np.random.Generator, syn_list: list[dict]) -> tuple[dict | None, list[dict], int]:
                b_parts, isp_parts, w_parts = [], [], []
                if len(aud_pool):
                    n_aud = 2 if len(pseudo_pool) >= 20 else 3
                    b_parts.append(local_rng.choice(aud_pool, size=n_aud, replace=True, p=w_aud))
                    isp_parts.append(np.ones(n_aud, dtype=bool))
                    w_parts.append(np.full(n_aud, 2.0, dtype=np.float32))
                if len(pseudo_pool) >= 20:
                    b_parts.append(local_rng.choice(pseudo_pool, size=1, replace=True, p=w_pse))
                    isp_parts.append(np.ones(1, dtype=bool))
                    w_parts.append(np.full(1, 0.75, dtype=np.float32))
                if len(tr_neg_pool):
                    b_parts.append(local_rng.choice(tr_neg_pool, size=1, replace=True))
                    isp_parts.append(np.zeros(1, dtype=bool))
                    w_parts.append(np.ones(1, dtype=np.float32))
                b_real = np.concatenate(b_parts) if b_parts else np.empty(0, dtype=np.int64)
                b_isp = np.concatenate(isp_parts) if isp_parts else np.empty(0, dtype=bool)
                b_wt = np.concatenate(w_parts) if w_parts else np.empty(0, dtype=np.float32)
                nr = len(b_real)
                real_d = _sample_real_spotter_patches(
                    crops, b_real, b_isp, local_rng, dev, bw_eff, bh_eff, ba_eff, code_arr, enc_eff,
                    real_box_weight=2.0, sibling_boxes_by_idx=sib_m,
                    box_dx_ft=dx_eff, box_dy_ft=dy_eff, sample_weights=b_wt,
                ) if nr else None
                return real_d, syn_list, nr

            def _bn_refresh_sample() -> tuple[torch.Tensor, list[dict]]:
                syn_b = [synth.sample_tile(rng_s) for _ in range(2)]
                real_d, _, nr = _make_batch(rng_s, syn_b)
                xs_syn = torch.from_numpy(np.stack([t["x"] for t in syn_b])).to(dev)
                x_c = torch.cat([real_d["x"], xs_syn], dim=0) if real_d is not None else xs_syn
                pbs = list(real_d["pos_boxed_rois"]) if real_d is not None else []
                for k_s, t in enumerate(syn_b):
                    for pb in t["pos_boxes"]:
                        d = dict(pb); d["b"] = nr + k_s; pbs.append(d)
                return x_c, pbs

            net_s.train()
            ema_loss: dict[str, float] = {}
            best_iv_score = -1e9
            best_iv_state = None
            iv_no_improve = 0
            eval_every = 200
            eval_net = ZoneSpotter(width=DEFAULT_WIDTH).to(dev)
            ns_target = max(1, 6 - (3 if len(aud_pool) else 0) - (1 if len(tr_neg_pool) else 0))

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_syn = None
                for step in range(stage_steps):
                    if step < warmup_s:
                        lr_step = lr_max * float(step + 1) / float(warmup_s)
                    else:
                        prog = float(step - warmup_s) / float(max(stage_steps - warmup_s, 1))
                        lr_step = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                    for pg in opt_s.param_groups:
                        pg["lr"] = lr_step

                    def _gen_syn_and_aux(ss: int, n_s: int) -> tuple[list[dict], tuple[np.ndarray, list[list[int]]]]:
                        # Thread-safe sequential generation inside ONE worker (PIL FreeTypeFont cache is not thread-safe!)
                        tiles_loc = [synth.sample_tile(np.random.default_rng(ss + k)) for k in range(n_s)]
                        aux_loc = synth.sample_strip_batch(8, np.random.default_rng(ss + 99), oov_heavy=True)
                        return tiles_loc, aux_loc

                    if fut_syn is None:
                        syn_tiles, (aux_np, aux_toks) = _gen_syn_and_aux(stage_seed + 49993, ns_target)
                    else:
                        syn_tiles, (aux_np, aux_toks) = fut_syn.result()
                    if step + 1 < stage_steps:
                        nxt_sd = stage_seed + 50000 + step * 7
                        fut_syn = pool.submit(_gen_syn_and_aux, nxt_sd, ns_target)

                    aux_t = torch.from_numpy(aux_np).to(dev)
                    g_aux = torch.empty((aux_t.shape[0], 1, 1, 1), device=dev).uniform_(0.78, 1.30)
                    aux_t[:, :2] = (aux_t[:, :2].clamp(1e-4, 1.0).pow(g_aux) + torch.randn_like(aux_t[:, :2]) * 0.02).clamp(0.0, 1.0)

                    real_d, _, nr = _make_batch(rng_s, syn_tiles)
                    xs_syn = torch.from_numpy(np.stack([t["x"] for t in syn_tiles])).to(dev)
                    tb_syn = torch.from_numpy(np.stack([t["t_box"] for t in syn_tiles])).to(dev)
                    tc_syn = torch.from_numpy(np.stack([t["t_core"] for t in syn_tiles])).to(dev)
                    ms_syn = torch.ones_like(tb_syn)
                    toff_syn = torch.from_numpy(np.stack([t["t_off"] for t in syn_tiles])).to(dev)
                    tsize_syn = torch.from_numpy(np.stack([t["t_size"] for t in syn_tiles])).to(dev)
                    tori_syn = torch.from_numpy(np.stack([t["t_ori"] for t in syn_tiles])).to(dev)
                    wreg_syn = torch.from_numpy(np.stack([t["w_reg"] for t in syn_tiles])).to(dev)

                    if real_d is not None:
                        x_cat = _augment_pair_patch(torch.cat([real_d["x"], xs_syn], dim=0))
                        tb_cat = torch.cat([real_d["t_box"], tb_syn], 0)
                        mb_cat = torch.cat([real_d["m_box"], ms_syn], 0)
                        tc_cat = torch.cat([real_d["t_core"], tc_syn], 0)
                        mc_cat = torch.cat([real_d["m_core"], ms_syn], 0)
                        toff_cat = torch.cat([real_d["t_off"], toff_syn], 0)
                        tsize_cat = torch.cat([real_d["t_size"], tsize_syn], 0)
                        tori_cat = torch.cat([real_d["t_ori"], tori_syn], 0)
                        wreg_cat = torch.cat([real_d["w_reg"], wreg_syn], 0)
                        pos_b = list(real_d["pos_boxed_rois"])
                        neg_b = list(real_d["neg_rois"])
                    else:
                        x_cat = _augment_pair_patch(xs_syn)
                        tb_cat, mb_cat, tc_cat, mc_cat = tb_syn, ms_syn, tc_syn, ms_syn
                        toff_cat, tsize_cat, tori_cat, wreg_cat = toff_syn, tsize_syn, tori_syn, wreg_syn
                        pos_b, neg_b = [], []

                    for k_s, t in enumerate(syn_tiles):
                        bi = nr + k_s
                        for pb in t["pos_boxes"]:
                            d = dict(pb); d["b"] = bi; pos_b.append(d)
                        oov_t = [nb for nb in t["neg_boxes"] if nb[5]]
                        blk_t = [nb for nb in t["neg_boxes"] if not nb[5]]
                        for nb in oov_t[:3] + blk_t[:1]:
                            neg_b.append((bi, nb[0], nb[1], nb[2], nb[3], nb[4], nb[5]))

                    log_now = (step == 0) or ((step + 1) % 25 == 0) or ((step + 1) % eval_every == 0) or (step + 1 == stage_steps)
                    loss, st = _spotter_train_step(
                        net_s, x_cat, tb_cat, mb_cat, tc_cat, mc_cat, toff_cat, tsize_cat, tori_cat, wreg_cat,
                        pos_b, neg_b, rng_s, label_smoothing=0.02, need_stats=log_now,
                        aux_strips=(aux_t, aux_toks),
                    )
                    opt_s.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net_s.parameters(), 2.0)
                    opt_s.step()
                    ema_w.update(net_s)
                    for k, v in st.items():
                        ema_loss[k] = v if k not in ema_loss else (0.75 * ema_loss[k] + 0.25 * v)

                    if (step + 1) % eval_every == 0 or step + 1 == stage_steps:
                        iv_msg = ""
                        stop_early = False
                        if len(iv_idx):
                            eval_net.load_state_dict(ema_w.shadow)
                            eval_net.eval()
                            iv_ious, iv_ces, iv_hits = [], [], []
                            iv_wide_set = {int(gi) for gi in iv_idx if np.isfinite(bw_arr[gi]) and float(bw_arr[gi]) > 550.0}
                            iv_std = [int(gi) for gi in iv_idx if int(gi) not in iv_wide_set]
                            iv_wide = [int(gi) for gi in iv_idx if int(gi) in iv_wide_set]
                            with torch.no_grad():
                                for grp_idx, use_w in ((iv_std, False), (iv_wide, True)):
                                    if not grp_idx:
                                        continue
                                    ppx = EVAL_WIDE_PATCH_PX if use_w else PATCH_PX
                                    ctr_i = (ppx - 1) * 0.5
                                    grids_g = (gc_wide, gw_wide, inc_wide) if use_w else (gc_std, gw_std, inc_std)
                                    for s_i in range(0, len(grp_idx), 16):
                                        sl = grp_idx[s_i : s_i + 16]
                                        bsz = len(sl)
                                        raw_b = torch.from_numpy(crops[sl].astype(np.float32) * (1.0 / 255.0)).to(dev)
                                        xp_b = _warp_eval_pair(raw_b, *grids_g)
                                        d_b, u1_b = eval_net.forward_dense(xp_b)
                                        d_np = d_b.cpu().numpy()

                                        # Batched GT-box CE across all `bsz` items in ONE `encode_rois` + `decode_teacher` call!
                                        gt_b = torch.arange(bsz, dtype=torch.long, device=dev)
                                        rx_g, ru_g = roi_rotate_differentiable(
                                            u1_b, xp_b, gt_b,
                                            torch.full((bsz,), ctr_i, device=dev),
                                            torch.full((bsz,), ctr_i, device=dev),
                                            torch.tensor([float(bw_arr[gi]) for gi in sl], dtype=torch.float32, device=dev),
                                            torch.tensor([float(bh_arr[gi]) for gi in sl], dtype=torch.float32, device=dev),
                                            torch.tensor([math.radians(float(ba_arr[gi])) for gi in sl], dtype=torch.float32, device=dev),
                                        )
                                        mem_g, _ = eval_net.encode_rois(rx_g, ru_g)
                                        tin_g, tout_g = _pack_seq2seq_targets([encoded[gi] for gi in sl], dev)
                                        lg_g = eval_net.decode_teacher(mem_g, tin_g)
                                        ce_tok = F.cross_entropy(lg_g.reshape(-1, eval_net.vocab_size), tout_g.reshape(-1), ignore_index=ATTN_PAD, reduction="none").view(bsz, -1)
                                        tok_m = (tout_g != ATTN_PAD).float()
                                        ce_per = ((ce_tok * tok_m).sum(dim=1) / tok_m.sum(dim=1).clamp_min(1.0)).cpu().numpy()
                                        iv_ces.extend(ce_per.tolist())

                                        # Collect matched proposals for batched greedy decode!
                                        pr_b, pr_cx, pr_cy, pr_w, pr_h, pr_a, pr_gi = [], [], [], [], [], [], []
                                        matched_pos = []
                                        for bi, gi in enumerate(sl):
                                            props_i = extract_proposals(d_np[bi], prob_thr=0.30)
                                            gw_f, gh_f, ga_f = float(bw_arr[gi]), float(bh_arr[gi]), float(ba_arr[gi])
                                            best_p = None; best_iou = 0.0
                                            for p in props_i:
                                                iou_v, _ = obb_overlap(0.0, 0.0, gw_f, gh_f, ga_f, (p["cx_px"] - ctr_i) * 3.0, (ctr_i - p["cy_px"]) * 3.0, p["w_ft"], p["h_ft"], p["angle_deg"])
                                                if iou_v > best_iou:
                                                    best_iou = iou_v; best_p = p
                                            iv_ious.append(best_iou)
                                            if best_p is not None:
                                                matched_pos.append(len(iv_hits))
                                                iv_hits.append(0.0)
                                                for d_off in (0.0, 180.0):
                                                    pr_b.append(bi); pr_cx.append(best_p["cx_px"]); pr_cy.append(best_p["cy_px"])
                                                    pr_w.append(best_p["w_ft"]); pr_h.append(best_p["h_ft"])
                                                    pr_a.append(math.radians(best_p["angle_deg"] + d_off))
                                                pr_gi.append(gi)
                                            else:
                                                iv_hits.append(0.0)
                                        if pr_gi:
                                            rx_p, ru_p = roi_rotate_differentiable(
                                                u1_b, xp_b,
                                                torch.tensor(pr_b, dtype=torch.long, device=dev),
                                                torch.tensor(pr_cx, dtype=torch.float32, device=dev),
                                                torch.tensor(pr_cy, dtype=torch.float32, device=dev),
                                                torch.tensor(pr_w, dtype=torch.float32, device=dev),
                                                torch.tensor(pr_h, dtype=torch.float32, device=dev),
                                                torch.tensor(pr_a, dtype=torch.float32, device=dev),
                                            )
                                            mem_p, uz_p = eval_net.encode_rois(rx_p, ru_p)
                                            n_m = len(pr_gi)
                                            uz_pair = uz_p.view(n_m, 2)
                                            best_ori = uz_pair.argmax(dim=1)
                                            sel_m = torch.arange(n_m, device=dev) * 2 + best_ori
                                            gp_list, _ = eval_net.greedy_decode_mem(mem_p.index_select(0, sel_m))
                                            for k_m, (hit_pos, gi) in enumerate(zip(matched_pos, pr_gi)):
                                                iv_hits[hit_pos] = 1.0 if gp_list[k_m] == ctc_arr[gi] else 0.0
                            miou_iv = float(np.mean(iv_ious))
                            mce_iv = float(np.mean(iv_ces))
                            mhit_iv = float(np.mean(iv_hits))
                            iv_score = miou_iv - 0.25 * mce_iv + 0.50 * mhit_iv
                            iv_msg = f" | iv_iou={miou_iv:.3f} iv_ce={mce_iv:.3f} iv_gacc={100*mhit_iv:.1f}% score={iv_score:.3f} lr={lr_step:.1e}"
                            min_stop_step = max(800, int(0.75 * stage_steps))
                            if iv_score > best_iv_score + 0.002:
                                best_iv_score = iv_score
                                best_iv_state = ema_w.state_dict_cpu()
                                iv_no_improve = 0
                            else:
                                iv_no_improve += 1
                                if (step + 1) >= min_stop_step and iv_no_improve >= 2:
                                    stop_early = True
                                    iv_msg += " [early-stop]"
                        print(
                            f"  [{stage_tag}] step {step+1}/{stage_steps}: "
                            f"box={ema_loss['box']:.3f} core={ema_loss['core']:.3f} off={ema_loss['off']:.3f} "
                            f"size={ema_loss['size']:.3f} corner={ema_loss['corner']:.3f} seq={ema_loss['seq']:.3f}{iv_msg}",
                            flush=True,
                        )
                        if stop_early:
                            break

            if best_iv_state is not None:
                net_s.load_state_dict(best_iv_state)
            else:
                net_s.load_state_dict(ema_w.shadow)
            if stage_steps >= 50:
                _refresh_spotter_bn(net_s, _bn_refresh_sample, n_batches=24)
            net_s.eval()
            return net_s, ema_loss

        for fi, fname in enumerate(paths.OCR_FOLDS):
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed + fi * 131)
            torch.manual_seed(seed + fi * 131)

            touches_fi = np.array(
                [_box_touches_fold(wx_arr[i], wy_arr[i], bw_arr[i], bh_arr[i], ba_arr[i], fi) if has_box[i] else False for i in range(len(meta))],
                dtype=bool,
            )
            is_train = (folds != fi) & (~touches_fi)
            is_val = folds == fi

            all_tr_boxed = np.flatnonzero(is_train & ocr_elig & (is_code == 1) & has_box & np.isfinite(bw_arr) & np.isfinite(bh_arr) & np.isfinite(ba_arr))
            tr_neg = np.flatnonzero(is_train & ocr_elig & (is_code == 0))

            # Carve a stratified 10% inner-validation split strictly inside `all_tr_boxed` (excluded from GlyphBank & pseudo-boxes!)
            inner_val_idx = np.empty(0, dtype=np.int64)
            tr_pos_boxed = all_tr_boxed
            if len(all_tr_boxed) >= 30 and steps >= 500:
                iv_rng = np.random.default_rng(seed + fi * 977 + 17)
                perm = iv_rng.permutation(all_tr_boxed)
                n_iv = max(10, int(round(0.10 * len(all_tr_boxed))))
                inner_val_idx = np.sort(perm[:n_iv])
                tr_pos_boxed = np.sort(perm[n_iv:])

            inner_val_set = set(int(i) for i in inner_val_idx)
            touches_set = set(int(i) for i in np.flatnonzero(touches_fi))
            synth.set_glyph_bank(full_bank.for_fold(fi, exclude_indices=inner_val_set | touches_set))
            if len(tr_pos_boxed):
                synth.set_real_box_stats(bh_arr[tr_pos_boxed])

            fold_tr_idx = np.concatenate([tr_pos_boxed, iv_idx if len(iv_idx := inner_val_idx) else np.empty(0, dtype=np.int64), tr_neg])
            split_sig = _split_sha256(
                tr_pos_boxed, inner_val_idx, tr_neg,
                content_arrays=(
                    wx_arr[fold_tr_idx], wy_arr[fold_tr_idx],
                    bw_arr[fold_tr_idx], bh_arr[fold_tr_idx], ba_arr[fold_tr_idx],
                    code_arr[fold_tr_idx], ctc_arr[fold_tr_idx],
                ),
                inknet_path=paths.INKNET_MODEL_DIR / "inknet.pt",
            )
            zero_d = np.zeros(len(meta), dtype=np.float32)
            wt_aud = np.full(len(meta), 2.0, dtype=np.float32)
            sib_map_s1 = _build_sib_map(tr_pos_boxed, wx_arr, wy_arr, bw_arr, bh_arr, ba_arr, encoded, wt_aud)

            # --- Stage 1 (Audited Boxes Only) -> Leak-Free Self-Aligned Pseudo-Boxes -> Stage 2 ---
            unboxed_tr_cand = np.flatnonzero((folds != fi) & ocr_elig & (is_code == 1) & (~has_box))
            use_two_stage = (not audited_only) and (steps >= 400) and (len(unboxed_tr_cand) >= 40) and (len(tr_pos_boxed) >= 30)
            if use_two_stage:
                s1_steps = min(steps, 1100)
                s1_cache = target / f"zonespotter_stage1_{fname}.pt"
                s1_part = part / f"zonespotter_stage1_{fname}.pt"
                s1_net = None
                if s1_cache.is_file():
                    ck1 = torch.load(s1_cache, map_location="cpu", weights_only=False)
                    if (
                        ck1.get("arch") == "zonespotter_v2_3ch_aspp"
                        and ck1.get("synth_version") == SPOTTER_SYNTH_VERSION
                        and ck1.get("patch_px") == PATCH_PX
                        and ck1.get("roi_h") == ROI_H
                        and ck1.get("width") == DEFAULT_WIDTH
                        and ck1.get("vocab_size") == ATTN_VOCAB_SIZE
                        and ck1.get("seed") == seed
                        and ck1.get("n_meta") == len(meta)
                        and ck1.get("split_sig") == split_sig
                    ):
                        s1_net = ZoneSpotter(width=DEFAULT_WIDTH).to(dev)
                        s1_net.load_state_dict(ck1["state_dict"])
                        s1_net.eval()
                        print(f"  [{fname}] Loaded cached Stage-1 model ({s1_cache})", flush=True)
                if s1_net is None:
                    s1_net, _ = _train_one_stage(
                        f"{fname}-s1", s1_steps, seed + fi * 131,
                        tr_pos_boxed, np.empty(0, dtype=np.int64), tr_neg, inner_val_idx,
                        bw_arr, bh_arr, ba_arr, zero_d, zero_d, encoded, wt_aud, sib_map_s1,
                    )
                    tmp1 = s1_part.with_name(f".{s1_part.name}.{os.getpid()}.tmp")
                    torch.save({
                        "arch": "zonespotter_v2_3ch_aspp", "synth_version": SPOTTER_SYNTH_VERSION,
                        "patch_px": PATCH_PX, "roi_h": ROI_H, "width": DEFAULT_WIDTH, "vocab_size": ATTN_VOCAB_SIZE,
                        "seed": seed, "n_meta": len(meta), "split_sig": split_sig,
                        "state_dict": {k: v.cpu() for k, v in s1_net.state_dict().items()},
                    }, tmp1)
                    os.replace(tmp1, s1_part)
                else:
                    shutil.copy2(s1_cache, s1_part)

                # Extract strictly LEAK-FREE pseudo-boxes on `ocr_fold != fi` using ONLY fold `fi`'s Stage-1 model
                # and strictly UNCALIBRATED fold-`fi`-only thresholds (zero dependency on other folds or held-out `fi`!)
                iv_by_ss: dict[tuple[str, str], list[tuple[float, float]]] = {}
                for iv_i in inner_val_idx:
                    iv_by_ss.setdefault((series_arr[iv_i], sheet_arr[iv_i]), []).append((float(wx_arr[iv_i]), float(wy_arr[iv_i])))

                bw_s2 = bw_arr.copy()
                bh_s2 = bh_arr.copy()
                ba_s2 = ba_arr.copy()
                dx_s2 = np.zeros(len(meta), dtype=np.float32)
                dy_s2 = np.zeros(len(meta), dtype=np.float32)
                wx_s2 = wx_arr.copy()
                wy_s2 = wy_arr.copy()
                enc_s2 = list(encoded)
                wt_s2 = np.full(len(meta), 2.0, dtype=np.float32)
                pseudo_idx_list: list[int] = []
                ctr_w = (EVAL_WIDE_PATCH_PX - 1) * 0.5

                with torch.no_grad():
                    for gi in unboxed_tr_cand:
                        # Skip any candidate within 650 ft of an `inner_val_idx` box on the same `(series, sheet)`!
                        iv_pts = iv_by_ss.get((series_arr[gi], sheet_arr[gi]), ())
                        if any((wx_arr[gi] - ix) ** 2 + (wy_arr[gi] - iy) ** 2 <= 650.0 ** 2 for ix, iy in iv_pts):
                            continue
                        raw_g = torch.from_numpy(crops[gi : gi + 1].astype(np.float32) * (1.0 / 255.0)).to(dev)
                        xp_w = _warp_eval_pair(raw_g, gc_wide, gw_wide, inc_wide)
                        d_w, u1_w = s1_net.forward_dense_tta4(xp_w)
                        props_w = [
                            p for p in extract_proposals(d_w[0].cpu().numpy(), prob_thr=0.35)
                            if math.hypot(p["cx_px"] - ctr_w, p["cy_px"] - ctr_w) * DETECT_FT_PER_PX <= 60.0
                            and p["det_score"] >= 0.65
                        ]
                        if not props_w:
                            continue
                        bp = max(props_w, key=lambda d: d["det_logit"])
                        # Ensure predicted box sits cleanly inside 448x448 eval patch with >= 16 px margin
                        rad_p = math.radians(bp["angle_deg"])
                        hx_p = 0.5 * (abs(bp["w_ft"] * math.cos(rad_p)) + abs(bp["h_ft"] * math.sin(rad_p))) / DETECT_FT_PER_PX
                        hy_p = 0.5 * (abs(bp["w_ft"] * math.sin(rad_p)) + abs(bp["h_ft"] * math.cos(rad_p))) / DETECT_FT_PER_PX
                        if (
                            bp["cx_px"] - hx_p < 16.0 or bp["cx_px"] + hx_p > EVAL_WIDE_PATCH_PX - 16.0
                            or bp["cy_px"] - hy_p < 16.0 or bp["cy_px"] + hy_p > EVAL_WIDE_PATCH_PX - 16.0
                        ):
                            continue
                        dx_f = float((bp["cx_px"] - ctr_w) * DETECT_FT_PER_PX)
                        dy_f = float((ctr_w - bp["cy_px"]) * DETECT_FT_PER_PX)
                        p_wx = float(wx_arr[gi]) + dx_f
                        p_wy = float(wy_arr[gi]) + dy_f
                        # Strict spatial fold-boundary check: reject if pseudo-box physically touches held-out fold `fi`!
                        if _box_touches_fold(p_wx, p_wy, bp["w_ft"], bp["h_ft"], bp["angle_deg"], fi):
                            continue
                        trie_g = _get_trie(series_arr[gi], bool(is_height[gi]))
                        _, pred_v, _, llr_v, lltok_v, canon_ll, _, best_sp_toks = _read_prop_unified(
                            s1_net, u1_w, xp_w, trie_g,
                            bp["cx_px"], bp["cy_px"], bp["w_ft"], bp["h_ft"], bp["angle_deg"], bp["orient_conf"],
                            r_det_score=bp["det_score"],
                        )
                        if pred_v != code_arr[gi] or llr_v < -1.0 or lltok_v < -0.35 or not best_sp_toks:
                            continue
                        # Uncalibrated `tau_seq=1.0` top-1 probability check (`>= 0.75`)
                        ll_vals = np.array(list(canon_ll.values()), dtype=np.float64)
                        ll_vals -= ll_vals.max()
                        top_p_u = float(1.0 / max(float(np.exp(np.clip(ll_vals, -60.0, 0.0)).sum()), 1e-12))
                        if top_p_u < 0.75:
                            continue
                        bw_s2[gi] = float(bp["w_ft"])
                        bh_s2[gi] = float(bp["h_ft"])
                        ba_s2[gi] = float(bp["angle_deg"])
                        dx_s2[gi] = dx_f
                        dy_s2[gi] = dy_f
                        wx_s2[gi] = p_wx
                        wy_s2[gi] = p_wy
                        enc_s2[gi] = list(best_sp_toks)
                        wt_s2[gi] = 0.75
                        pseudo_idx_list.append(int(gi))

                pseudo_pool = np.asarray(sorted(pseudo_idx_list), dtype=np.int64)
                print(
                    f"  [{fname}] Stage-1 leak-free pseudo-boxes accepted: {len(pseudo_pool)}/{len(unboxed_tr_cand)} "
                    f"(audited={len(tr_pos_boxed)}, total_real_boxes={len(tr_pos_boxed) + len(pseudo_pool)})",
                    flush=True,
                )
                all_s2_pool = np.concatenate([tr_pos_boxed, pseudo_pool]) if len(pseudo_pool) else tr_pos_boxed
                sib_map_s2 = _build_sib_map(all_s2_pool, wx_s2, wy_s2, bw_s2, bh_s2, ba_s2, enc_s2, wt_s2)
                del s1_net
                net, ema = _train_one_stage(
                    f"{fname}-s2", steps, seed + fi * 131 + 7777,
                    tr_pos_boxed, pseudo_pool, tr_neg, inner_val_idx,
                    bw_s2, bh_s2, ba_s2, dx_s2, dy_s2, enc_s2, wt_s2, sib_map_s2,
                )
            else:
                pseudo_pool = np.empty(0, dtype=np.int64)
                net, ema = _train_one_stage(
                    fname, steps, seed + fi * 131,
                    tr_pos_boxed, pseudo_pool, tr_neg, inner_val_idx,
                    bw_arr, bh_arr, ba_arr, zero_d, zero_d, encoded, wt_aud, sib_map_s1,
                )

            # Train (or reuse) unified per-tip 7-ch ArrowNet v5 on single-warp cached InkNet v5 features
            arrow = ArrowNet(in_ch=arrow_in_ch, width=ARROW_WIDTH).to(dev)
            if fname in existing_arrows:
                arrow.load_state_dict(existing_arrows[fname])
            else:
                _train_one_arrow_fold(
                    arrow, crops7_arrow, has_leader[keep_ldr_idx], has_vec[keep_ldr_idx],
                    is_height[keep_ldr_idx], dx_arr[keep_ldr_idx], dy_arr[keep_ldr_idx],
                    is_train[keep_ldr_idx], dev=dev, steps=arrow_steps, rng=rng, ink_net=ink_net,
                    is_digital_2000=is_dig2000_ldr,
                )

            # --- Strictly held-out outer-fold OOF evaluation & exact per-threshold calibration collection ---
            net.eval()
            arrow.eval()
            oof: dict = {
                "seq_ll": [], "seq_ti": [],
                "box_z": [], "core_z": [], "det_llr": [], "det_lltok": [], "det_canon_ll": [], "det_y": [], "det_is_prop": [],
                "up_z": [], "up_y": [], "ldr_z": [], "ldr_y": [],
                "thr_data": {
                    thr: {"box_z": [], "core_z": [], "det_llr": [], "det_lltok": [], "det_canon_ll": [], "det_y": [], "det_is_prop": []}
                    for thr in thr_grid
                },
            }
            val_idx = np.flatnonzero(is_val)
            ious, w_errs, h_errs, w_bias, h_bias, a_errs, c_errs = [], [], [], [], [], [], []
            boxed_hits_v, boxed_hits_g, gt_box_hits_v, gt_box_hits_g = [], [], [], []
            all_hits_v, all_hits_g = [], []

            with torch.no_grad():
                val_ocr = [int(gi) for gi in val_idx if is_code[gi] in (0, 1) and ocr_elig[gi]]
                val_std = [gi for gi in val_ocr if not (has_box[gi] and np.isfinite(bw_arr[gi]) and float(bw_arr[gi]) > 550.0)]
                val_wide = [gi for gi in val_ocr if has_box[gi] and np.isfinite(bw_arr[gi]) and float(bw_arr[gi]) > 550.0]
                for grp_val, use_w in ((val_std, False), (val_wide, True)):
                    if not grp_val:
                        continue
                    ppx = EVAL_WIDE_PATCH_PX if use_w else PATCH_PX
                    dppx = ppx // DENSE_STRIDE
                    ctr = (ppx - 1) * 0.5
                    grids_v = (gc_wide, gw_wide, inc_wide) if use_w else (gc_std, gw_std, inc_std)
                    for s_i in range(0, len(grp_val), 8):
                        sl_v = grp_val[s_i : s_i + 8]
                        raw_v = torch.from_numpy(crops[sl_v].astype(np.float32) * (1.0 / 255.0)).to(dev)
                        xp_v = _warp_eval_pair(raw_v, *grids_v)
                        dense_v, u1_v = net.forward_dense_tta4(xp_v)
                        dense_v_np = dense_v.cpu().numpy()
                        for bi_v, gi in enumerate(sl_v):
                            has_b = bool(has_box[gi] and np.isfinite(bw_arr[gi]) and np.isfinite(bh_arr[gi]) and np.isfinite(ba_arr[gi]))
                            xp = xp_v[bi_v : bi_v + 1]
                            u1_e = u1_v[bi_v : bi_v + 1]
                            dense_np = dense_v_np[bi_v]
                            trie = _get_trie(series_arr[gi], bool(is_height[gi]))

                            # Exact per-threshold proposal extraction + deduplicated recognizer cache (`iou >= 0.85`)
                            rec_cache: list[tuple[dict, tuple]] = []

                            def _cached_read(p_cand: dict) -> tuple:
                                for prev_p, prev_r in rec_cache:
                                    iv_c, _ = obb_overlap(
                                        prev_p["cx_px"] * 3.0, -prev_p["cy_px"] * 3.0, prev_p["w_ft"], prev_p["h_ft"], prev_p["angle_deg"],
                                        p_cand["cx_px"] * 3.0, -p_cand["cy_px"] * 3.0, p_cand["w_ft"], p_cand["h_ft"], p_cand["angle_deg"],
                                    )
                                    if iv_c >= 0.85:
                                        return prev_r
                                res_r = _read_prop_unified(
                                    net, u1_e, xp, trie,
                                    p_cand["cx_px"], p_cand["cy_px"], p_cand["w_ft"], p_cand["h_ft"], p_cand["angle_deg"], p_cand["orient_conf"],
                                    r_det_score=p_cand["det_score"],
                                )
                                rec_cache.append((p_cand, res_r))
                                return res_r

                            c0, c1 = dppx // 2 - 4, dppx // 2 + 4
                            fb_bz = float(dense_np[0, c0:c1, c0:c1].mean())
                            fb_cz = float(dense_np[1, c0:c1, c0:c1].max())
                            fb_read_cache: list[tuple | None] = [None]

                            def _fallback_read() -> tuple:
                                if fb_read_cache[0] is None:
                                    rw = float(bw_arr[gi]) if (is_code[gi] == 1 and has_b) else (240.0 if is_code[gi] == 1 else 160.0)
                                    rh = float(bh_arr[gi]) if (is_code[gi] == 1 and has_b) else (90.0 if is_code[gi] == 1 else 70.0)
                                    ra = float(ba_arr[gi]) if (is_code[gi] == 1 and has_b) else 0.0
                                    fb_read_cache[0] = _read_prop_unified(net, u1_e, xp, trie, ctr, ctr, rw, rh, ra, 0.0)
                                return fb_read_cache[0]

                            props_by_thr: dict[float, list[dict]] = {thr: extract_proposals(dense_np, prob_thr=thr) for thr in thr_grid}

                            for thr in thr_grid:
                                pt = props_by_thr[thr]
                                td = oof["thr_data"][thr]
                                if is_code[gi] == 0:
                                    c_props = [p for p in pt if math.hypot(p["cx_px"] - ctr, p["cy_px"] - ctr) * DETECT_FT_PER_PX <= 60.0]
                                    if c_props:
                                        bp_t = max(c_props, key=lambda d: d["det_logit"])
                                        _, _, _, llr_t, lltok_t, cll_t, _, _ = _cached_read(bp_t)
                                        td["box_z"].append(bp_t["box_logit"]); td["core_z"].append(bp_t["core_logit"])
                                        td["det_llr"].append(llr_t); td["det_lltok"].append(lltok_t)
                                        td["det_canon_ll"].append(tuple(sorted(cll_t.values(), reverse=True)))
                                        td["det_y"].append(0.0); td["det_is_prop"].append(True)
                                    else:
                                        _, _, _, llr_t, lltok_t, cll_t, _, _ = _fallback_read()
                                        td["box_z"].append(fb_bz); td["core_z"].append(fb_cz)
                                        td["det_llr"].append(llr_t); td["det_lltok"].append(lltok_t)
                                        td["det_canon_ll"].append(tuple(sorted(cll_t.values(), reverse=True)))
                                        td["det_y"].append(0.0); td["det_is_prop"].append(False)
                                else:
                                    bp_t = None
                                    if has_b:
                                        gw_f, gh_f, ga_f = float(bw_arr[gi]), float(bh_arr[gi]), float(ba_arr[gi])
                                        best_iv = 0.0
                                        for p in pt:
                                            iv, _ = obb_overlap(0.0, 0.0, gw_f, gh_f, ga_f, (p["cx_px"] - ctr) * 3.0, (ctr - p["cy_px"]) * 3.0, p["w_ft"], p["h_ft"], p["angle_deg"])
                                            if iv > best_iv:
                                                best_iv = iv; bp_t = p
                                        if best_iv < 0.25:
                                            bp_t = None
                                    else:
                                        c_props = [p for p in pt if math.hypot(p["cx_px"] - ctr, p["cy_px"] - ctr) * DETECT_FT_PER_PX <= 75.0]
                                        if c_props:
                                            bp_t = min(c_props, key=lambda d: math.hypot(d["cx_px"] - ctr, d["cy_px"] - ctr))
                                    if bp_t is not None:
                                        _, _, _, llr_t, lltok_t, cll_t, _, _ = _cached_read(bp_t)
                                        td["box_z"].append(bp_t["box_logit"]); td["core_z"].append(bp_t["core_logit"])
                                        td["det_llr"].append(llr_t); td["det_lltok"].append(lltok_t)
                                        td["det_canon_ll"].append(tuple(sorted(cll_t.values(), reverse=True)))
                                        td["det_y"].append(1.0); td["det_is_prop"].append(True)
                                    else:
                                        _, _, _, llr_t, lltok_t, cll_t, _, _ = _fallback_read()
                                        td["box_z"].append(fb_bz); td["core_z"].append(fb_cz)
                                        td["det_llr"].append(llr_t); td["det_lltok"].append(lltok_t)
                                        td["det_canon_ll"].append(tuple(sorted(cll_t.values(), reverse=True)))
                                        td["det_y"].append(1.0); td["det_is_prop"].append(False)

                            # Reference metrics & `tau_seq`/`tau_up` at nominal `prob_thr = 0.30`
                            props = props_by_thr[0.30]
                            if is_code[gi] == 0:
                                td30 = oof["thr_data"][0.30]
                                oof["box_z"].append(td30["box_z"][-1]); oof["core_z"].append(td30["core_z"][-1])
                                oof["det_llr"].append(td30["det_llr"][-1]); oof["det_lltok"].append(td30["det_lltok"][-1])
                                oof["det_canon_ll"].append(td30["det_canon_ll"][-1])
                                oof["det_y"].append(0.0); oof["det_is_prop"].append(td30["det_is_prop"][-1])
                            else:
                                gt = code_arr[gi]
                                best_p = None
                                best_iou = 0.0
                                if has_b:
                                    gw_f, gh_f, ga_f = float(bw_arr[gi]), float(bh_arr[gi]), float(ba_arr[gi])
                                    for p in props:
                                        iou_v, _ = obb_overlap(0.0, 0.0, gw_f, gh_f, ga_f, (p["cx_px"] - ctr) * 3.0, (ctr - p["cy_px"]) * 3.0, p["w_ft"], p["h_ft"], p["angle_deg"])
                                        if iou_v > best_iou:
                                            best_iou = iou_v; best_p = p
                                    ious.append(best_iou)
                                    if best_p is not None:
                                        w_errs.append(abs(best_p["w_ft"] - gw_f))
                                        h_errs.append(abs(best_p["h_ft"] - gh_f))
                                        w_bias.append(best_p["w_ft"] - gw_f)
                                        h_bias.append(best_p["h_ft"] - gh_f)
                                        c_errs.append(math.hypot(best_p["cx_px"] - ctr, best_p["cy_px"] - ctr) * DETECT_FT_PER_PX)
                                        if not _is_compact_square(gw_f / 3.0, gh_f / 3.0, gt):
                                            a_errs.append(abs(((best_p["angle_deg"] - ga_f + 90.0) % 180.0) - 90.0))

                                    rx_gt, ru_gt = roi_rotate_differentiable(
                                        u1_e, xp, torch.zeros(3, dtype=torch.long, device=dev),
                                        torch.full((3,), ctr, device=dev), torch.full((3,), ctr, device=dev),
                                        torch.full((3,), gw_f, device=dev), torch.full((3,), gh_f, device=dev),
                                        torch.tensor([math.radians(ga_f), math.radians(ga_f + 180.0), math.radians(ga_f + 90.0)], device=dev),
                                    )
                                    mem_gt, uz_gt = net.encode_rois(rx_gt, ru_gt)
                                    oof["up_z"].extend([float(uz_gt[0]), float(uz_gt[1]), float(uz_gt[2])])
                                    oof["up_y"].extend([1.0, 0.0, 0.0])
                                    tf_gt, ff_gt = net.decode_beam_and_free(mem_gt[:1], trie, beam_trie=6, beam_free=4)
                                    cs_gt, _, _, _, _ = marginalize_and_score_beam(tf_gt[0], ff_gt[0], trie)
                                    g_gt, _ = net.greedy_decode_mem(mem_gt[:1])
                                    gt_box_hits_v.append(1.0 if cs_gt[0] == gt else 0.0)
                                    gt_box_hits_g.append(1.0 if g_gt[0] == ctc_arr[gi] else 0.0)
                                else:
                                    c_props = [p for p in props if math.hypot(p["cx_px"] - ctr, p["cy_px"] - ctr) * DETECT_FT_PER_PX <= 75.0]
                                    if c_props:
                                        best_p = min(c_props, key=lambda d: math.hypot(d["cx_px"] - ctr, d["cy_px"] - ctr))

                                if best_p is not None:
                                    _, pred_v, pred_g, llr_v, lltok_v, canon_ll, best_mem1, _ = _cached_read(best_p)
                                    bz, cz, is_pr = best_p["box_logit"], best_p["core_logit"], True
                                else:
                                    _, pred_v, pred_g, llr_v, lltok_v, canon_ll, best_mem1, _ = _fallback_read()
                                    bz, cz, is_pr = fb_bz, fb_cz, False

                                oof["box_z"].append(bz); oof["core_z"].append(cz)
                                oof["det_llr"].append(llr_v); oof["det_lltok"].append(lltok_v)
                                oof["det_canon_ll"].append(tuple(sorted(canon_ll.values(), reverse=True)))
                                oof["det_y"].append(1.0); oof["det_is_prop"].append(is_pr)

                                det_matched = (best_p is not None) and ((not has_b) or (best_iou >= 0.30))
                                if gt in trie.canon_to_idx and det_matched and has_b:
                                    ti_gt = trie.canon_to_idx[gt]
                                    canon_ll_seq = dict(canon_ll)
                                    if ti_gt not in canon_ll_seq:
                                        sp_toks_gt = [trie.spelling_tokens[si] for si in trie.canon_to_spellings[ti_gt]]
                                        lls_gt = net.score_forced_mem(best_mem1, sp_toks_gt)
                                        m_gt = max(lls_gt)
                                        canon_ll_seq[ti_gt] = float(m_gt + math.log(max(sum(math.exp(max(-60.0, v - m_gt)) for v in lls_gt), 1e-12)))
                                    oof["seq_ll"].append(canon_ll_seq)
                                    oof["seq_ti"].append(ti_gt)

                                hit_v = 1.0 if (det_matched and pred_v == gt) else 0.0
                                hit_g = 1.0 if (det_matched and pred_g == ctc_arr[gi]) else 0.0
                                all_hits_v.append(hit_v); all_hits_g.append(hit_g)
                                if has_b:
                                    boxed_hits_v.append(hit_v); boxed_hits_g.append(hit_g)

                # ArrowNet v5 OOF logits using exact 4-way TTA (`0/90/180/270 deg`) on real codes (`is_code != 0`)!
                l_idx = val_idx[(has_leader[val_idx] == 1) | ((has_leader[val_idx] == 0) & (is_code[val_idx] != 0))]
                if len(l_idx):
                    l_loc = np.array([ldr_pos_of[int(gi)] for gi in l_idx], dtype=np.int64)
                    fz_a, _, _ = _infer_arrow_tta4(arrow, crops7_arrow[l_loc], dev)
                    oof["ldr_z"].extend(fz_a[:, 0].tolist())
                    oof["ldr_y"].extend(has_leader[l_idx].astype(float).tolist())

            for k in ("box_z", "core_z", "det_llr", "det_lltok", "det_y", "up_z", "up_y", "ldr_z", "ldr_y"):
                oof[k] = np.asarray(oof[k], dtype=np.float64)
            oof["det_is_prop"] = np.asarray(oof["det_is_prop"], dtype=bool)
            for thr in thr_grid:
                td = oof["thr_data"][thr]
                for k in ("box_z", "core_z", "det_llr", "det_lltok", "det_y"):
                    td[k] = np.asarray(td[k], dtype=np.float64)
                td["det_is_prop"] = np.asarray(td["det_is_prop"], dtype=bool)

            m_dict = {
                "fold": fname,
                "pseudo_n": int(len(pseudo_pool)),
                "loss_box": round(ema.get("box", 0.0), 4),
                "loss_corner": round(ema.get("corner", 0.0), 4),
                "loss_seq": round(ema.get("seq", 0.0), 4),
                "box_n": int(len(ious)),
                "box_mean_iou": round(float(np.mean(ious)), 4) if ious else None,
                "box_iou50": round(float(np.mean([v >= 0.50 for v in ious])), 4) if ious else None,
                "box_ctr_p50_ft": round(float(np.median(c_errs)), 1) if c_errs else None,
                "box_w_mae_ft": round(float(np.mean(w_errs)), 1) if w_errs else None,
                "box_h_mae_ft": round(float(np.mean(h_errs)), 1) if h_errs else None,
                "box_w_bias_ft": round(float(np.mean(w_bias)), 1) if w_bias else None,
                "box_h_bias_ft": round(float(np.mean(h_bias)), 1) if h_bias else None,
                "box_ang_mae_deg": round(float(np.mean(a_errs)), 1) if a_errs else None,
                "gt_box_vocab_acc": round(float(np.mean(gt_box_hits_v)), 4) if gt_box_hits_v else None,
                "gt_box_greedy_acc": round(float(np.mean(gt_box_hits_g)), 4) if gt_box_hits_g else None,
                "e2e_boxed_vocab_acc": round(float(np.mean(boxed_hits_v)), 4) if boxed_hits_v else None,
                "e2e_boxed_greedy_acc": round(float(np.mean(boxed_hits_g)), 4) if boxed_hits_g else None,
                "e2e_all_pos_n": int(len(all_hits_v)),
                "e2e_all_vocab_acc": round(float(np.mean(all_hits_v)), 4) if all_hits_v else None,
                "seconds": round(time.perf_counter() - t0, 1),
            }
            ckpts.append({
                "arch": "zonespotter_v2_3ch_aspp",
                "spotter_state": {k: v.cpu() for k, v in net.state_dict().items()},
                "arrow_state": {k: v.cpu() for k, v in arrow.state_dict().items()},
                "width": DEFAULT_WIDTH,
                "roi_h": ROI_H,
                "vocab_size": ATTN_VOCAB_SIZE,
                "arrow_in_ch": arrow_in_ch,
                "arrow_width": ARROW_WIDTH,
                "arrow_arch": ARROW_ARCH,
                "chars": CHARS,
                "fold": fname,
                "calibration": dict(DEFAULT_CALIBRATION),
                "metrics": m_dict,
            })
            oof_list.append(oof)
            summary[fname] = m_dict
            print(f"ZoneSpotter v2 [{fname}]: {m_dict}", flush=True)

    unb = meta["source"].isin(["human_leaders", "human_leaders_none"]) & (is_code != 0)
    pi_map_ldr = float((meta.loc[unb, "has_leader"] == 1).mean()) if int(unb.sum()) >= 20 else 0.0571
    cals, cal_diag = fit_nested_spotter_calibration(oof_list, pi_map_leader=pi_map_ldr)
    for fi, fname in enumerate(paths.OCR_FOLDS):
        ckpts[fi]["calibration"] = cals[fi]
        summary[fname]["calibration"] = cals[fi]
        torch.save(ckpts[fi], part / f"codenet_{fname}.pt")
    print(f"ZoneSpotter v2 Nested OOF calibration: {cal_diag}", flush=True)

    out_summary = {
        "source": "human_audited_boxes_plus_real_glyphbank_and_synth_scenes",
        "arch": f"zonespotter_v2_2dattn_3ch_w{DEFAULT_WIDTH}_kdtree16",
        "kdtree_version": grid.OCR_KDTREE_VERSION,
        "kdtree_leaves": len(grid.OCR_KDTREE_LEAVES),
        "samples": int(len(meta)),
        "calibration_oof": cal_diag,
        "folds": summary,
    }
    (part / "training.json").write_text(json.dumps(out_summary, indent=1) + "\n")
    runs.replace_folder(part, target)
    return out_summary


# ---------------------------------------------------------------------------
# Unified End-to-End Inference (`ZoneSpotter v2` + `ArrowNet`)
# ---------------------------------------------------------------------------


def load_spotter_models(model_dir: Path | None = None, device: torch.device | None = None) -> list[tuple[ZoneSpotter, ArrowNet, dict[str, float]]]:
    d = Path(model_dir or paths.CODENET_MODEL_DIR)
    dev = device or torch.device(find_device.default_device())
    out: list[tuple[ZoneSpotter, ArrowNet, dict[str, float]]] = []
    for f in paths.OCR_FOLDS:
        ck = torch.load(d / f"codenet_{f}.pt", map_location="cpu", weights_only=False)
        ck_roi_h = int(ck.get("roi_h", 48))
        if ck_roi_h != ROI_H:
            raise ValueError(f"Checkpoint {d / f'codenet_{f}.pt'} has roi_h={ck_roi_h}, expected ROI_H={ROI_H}; retrain with `sfzmaps zonereader codenet-train`")
        sp = ZoneSpotter(width=int(ck.get("width", DEFAULT_WIDTH)), vocab_size=int(ck.get("vocab_size", ATTN_VOCAB_SIZE))).to(dev)
        sp.load_state_dict(ck["spotter_state"])
        sp.eval()
        ck_arrow_arch = ck.get("arrow_arch")
        if ck_arrow_arch != ARROW_ARCH:
            raise ValueError(
                f"Checkpoint {d / f'codenet_{f}.pt'} has arrow_arch={ck_arrow_arch!r}, expected {ARROW_ARCH!r}; "
                "retrain ArrowNet with `retrain_arrownet()` or `sfzmaps zonereader codenet-train`"
            )
        an = ArrowNet(in_ch=int(ck.get("arrow_in_ch", ARROW_IN_CH)), width=int(ck.get("arrow_width", ARROW_WIDTH))).to(dev)
        an.load_state_dict(ck["arrow_state"])
        an.eval()
        cal = dict(DEFAULT_CALIBRATION)
        if isinstance(ck.get("calibration"), dict):
            cal.update({k: float(v) for k, v in ck["calibration"].items()})
        out.append((sp, an, cal))
    return out


@torch.no_grad()
def predict_dense_and_features(
    net: ZoneSpotter,
    text_3ft: np.ndarray,
    device: torch.device,
    tile: int = INFER_TILE_PX,
    overlap: int = INFER_OVERLAP_PX,
    batch_size: int = 8,
    active_mask: np.ndarray | None = None,
    raw_3ft: np.ndarray | None = None,
    zbd_3ft: np.ndarray | None = None,
    tta4: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run tiled stride-2 `ZoneSpotter` (`forward_dense_tta4` by default) on 3-ch `[x_text, x_raw, x_zbd]`
    at `3.0 ft/px`, padding odd dims cleanly across ALL 3 channels so the final row/col is never dropped!"""
    H0, W0 = text_3ft.shape
    raw_im = text_3ft if raw_3ft is None else raw_3ft
    zbd_im = np.zeros_like(text_3ft) if zbd_3ft is None else zbd_3ft
    pad_h = H0 % DENSE_STRIDE
    pad_w = W0 % DENSE_STRIDE
    if pad_h or pad_w:
        text_3ft = np.pad(text_3ft, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        raw_im = np.pad(raw_im, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        zbd_im = np.pad(zbd_im, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        if active_mask is not None:
            active_mask = np.pad(active_mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    H, W = text_3ft.shape
    Hd, Wd = H // DENSE_STRIDE, W // DENSE_STRIDE
    tile_d = tile // DENSE_STRIDE
    ov_d = overlap // DENSE_STRIDE
    C_f = net.feat_ch
    acc_d = np.zeros((8, Hd, Wd), dtype=np.float32)
    acc_u = np.zeros((C_f, Hd, Wd), dtype=np.float32)
    wsum = np.zeros((Hd, Wd), dtype=np.float32)

    wy = np.ones(tile_d, dtype=np.float32)
    wx = np.ones(tile_d, dtype=np.float32)
    ramp = np.linspace(0.05, 1.0, max(ov_d, 1), dtype=np.float32)
    wy[:ov_d] = ramp; wy[-ov_d:] = ramp[::-1]
    wx[:ov_d] = ramp; wx[-ov_d:] = ramp[::-1]
    win = np.outer(wy, wx)

    stride = tile - overlap
    ys = list(range(0, max(1, H - tile + 1), stride))
    if ys[-1] + tile < H:
        ys.append((max(0, H - tile) // DENSE_STRIDE) * DENSE_STRIDE)
    xs = list(range(0, max(1, W - tile + 1), stride))
    if xs[-1] + tile < W:
        xs.append((max(0, W - tile) // DENSE_STRIDE) * DENSE_STRIDE)

    active = [
        (y0, x0)
        for y0 in ys
        for x0 in xs
        if (text_3ft[y0 : min(H, y0 + tile), x0 : min(W, x0 + tile)].max() > 0 or raw_im[y0 : min(H, y0 + tile), x0 : min(W, x0 + tile)].max() > 0)
        and (active_mask is None or active_mask[y0 : min(H, y0 + tile), x0 : min(W, x0 + tile)].any())
    ]

    for s_i in range(0, len(active), batch_size):
        chunk = active[s_i : s_i + batch_size]
        B = len(chunk)
        batch = np.zeros((B, 3, tile, tile), dtype=np.float32)
        for bi, (y0, x0) in enumerate(chunk):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            batch[bi, 0, : y1 - y0, : x1 - x0] = text_3ft[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
            batch[bi, 1, : y1 - y0, : x1 - x0] = raw_im[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
            batch[bi, 2, : y1 - y0, : x1 - x0] = zbd_im[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
        xb = torch.from_numpy(batch).to(device)
        d_out, u_out = net.forward_dense_tta4(xb) if tta4 else net.forward_dense(xb)
        d_np, u_np = d_out.cpu().numpy(), u_out.cpu().numpy()
        for bi, (y0, x0) in enumerate(chunk):
            yd0, xd0 = y0 // DENSE_STRIDE, x0 // DENSE_STRIDE
            yd1, xd1 = min(Hd, yd0 + tile_d), min(Wd, xd0 + tile_d)
            ph, pw = yd1 - yd0, xd1 - xd0
            ww = win[:ph, :pw]
            acc_d[:, yd0:yd1, xd0:xd1] += d_np[bi, :, :ph, :pw] * ww[None, :, :]
            acc_u[:, yd0:yd1, xd0:xd1] += u_np[bi, :, :ph, :pw] * ww[None, :, :]
            wsum[yd0:yd1, xd0:xd1] += ww
    if device.type == "mps":
        torch.mps.empty_cache()

    m = wsum > 1e-6
    inv_w = np.where(m, 1.0 / np.maximum(wsum, 1e-6), 0.0).astype(np.float32)
    acc_d *= inv_w[None, :, :]
    acc_d[0, ~m] = -10.0
    acc_d[1, ~m] = -10.0
    acc_u *= inv_w[None, :, :]
    return acc_d, acc_u


@torch.no_grad()
def recognize_proposals_on_features(
    net: ZoneSpotter,
    cal: dict[str, float],
    u1_np: np.ndarray,
    text_3ft: np.ndarray,
    props: list[dict],
    series: str,
    device: torch.device,
    raw_3ft: np.ndarray | None = None,
    trie: EraTrie | None = None,
) -> list[dict]:
    """Run batched proportional 3-ch `RoIRotate` + `encode_rois` + KV-cached Trie/free beam search over `props`,
    returning calibrated chain-rule code posteriors (`FALLBACK_ANGLES_16` gated by `encode_rois` `up_head`!)."""
    if not props:
        return []
    era_trie = trie if trie is not None else build_era_trie(series)
    tau_seq = max(float(cal.get("tau_seq", 1.0)), 1e-3)
    w_box = float(cal.get("w_box", 0.6))
    w_core = float(cal.get("w_core", 0.6))
    w_llr = float(cal.get("w_llr", 0.3))
    w_lltok = float(cal.get("w_lltok", 0.0))
    w_pseq = float(cal.get("w_pseq", 0.0))
    b_det = float(cal.get("b_det", 0.0))
    tau_up = max(float(cal.get("tau_up", 1.0)), 1e-3)

    raw_im = text_3ft if raw_3ft is None else raw_3ft
    H, W = text_3ft.shape
    Hd, Wd = u1_np.shape[1], u1_np.shape[2]
    N = len(props)
    best_J = np.full(N, -1.0, dtype=np.float64)
    best_pc = np.zeros(N, dtype=np.float64)
    best_llr = np.full(N, -30.0, dtype=np.float64)
    best_lltok = np.full(N, -10.0, dtype=np.float64)
    best_cs: list[list[str]] = [[""] * 3 for _ in range(N)]
    best_ps: list[list[float]] = [[0.0] * 3 for _ in range(N)]

    xs_px_c = torch.linspace(-0.5 * (ROI_W - 1), 0.5 * (ROI_W - 1), ROI_W, dtype=torch.float32)
    ys_px_c = torch.linspace(-0.5 * (ROI_H - 1), 0.5 * (ROI_H - 1), ROI_H, dtype=torch.float32)
    gy_px_c, gx_px_c = torch.meshgrid(ys_px_c, xs_px_c, indexing="ij")

    def _crop_roi_cpu(p: dict, ang_deg: float) -> tuple[torch.Tensor, torch.Tensor]:
        bw, bh, su, sv, w_ctx, h_ctx, taper = _roi_framing_scalar(p["w_ft"], p["h_ft"])
        rad_d = int(math.ceil(0.5 * math.hypot(w_ctx, h_ctx) / DENSE_FT_PER_PX)) + 3
        cx, cy = float(p["cx_px"]), float(p["cy_px"])
        xd0 = max(0, int(math.floor(cx / DENSE_STRIDE)) - rad_d)
        xd1 = min(Wd, int(math.ceil(cx / DENSE_STRIDE)) + rad_d + 1)
        yd0 = max(0, int(math.floor(cy / DENSE_STRIDE)) - rad_d)
        yd1 = min(Hd, int(math.ceil(cy / DENSE_STRIDE)) + rad_d + 1)
        x0, x1 = xd0 * DENSE_STRIDE, min(W, xd1 * DENSE_STRIDE)
        y0, y1 = yd0 * DENSE_STRIDE, min(H, yd1 * DENSE_STRIDE)
        tw_px = max(1, (xd1 - xd0) * DENSE_STRIDE)
        th_px = max(1, (yd1 - yd0) * DENSE_STRIDE)
        u_loc = torch.from_numpy(np.ascontiguousarray(u1_np[:, yd0:yd1, xd0:xd1])).unsqueeze(0)

        t_sub = text_3ft[y0:y1, x0:x1]
        r_sub = raw_im[y0:y1, x0:x1]
        if t_sub.shape != (th_px, tw_px):
            pair_pad = np.zeros((2, th_px, tw_px), dtype=np.float32)
            pair_pad[0, : t_sub.shape[0], : t_sub.shape[1]] = t_sub.astype(np.float32) * (1.0 / 255.0)
            pair_pad[1, : r_sub.shape[0], : r_sub.shape[1]] = r_sub.astype(np.float32) * (1.0 / 255.0)
            tr_loc = torch.from_numpy(pair_pad).unsqueeze(0)
        else:
            tr_loc = torch.from_numpy(np.stack([t_sub, r_sub], axis=0).astype(np.float32) * (1.0 / 255.0)).unsqueeze(0)

        u_ft = gx_px_c / su
        v_ft = gy_px_c / sv
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        col_px = (cx - x0) + (u_ft * ca - v_ft * sa) / DETECT_FT_PER_PX
        row_px = (cy - y0) + (u_ft * sa + v_ft * ca) / DETECT_FT_PER_PX
        g_col = (2.0 * (col_px + 0.5) / float(tw_px)) - 1.0
        g_row = (2.0 * (row_px + 0.5) / float(th_px)) - 1.0
        g_uv = torch.stack([g_col, g_row], dim=-1).unsqueeze(0)
        g_uv_half = F.avg_pool2d(g_uv.permute(0, 3, 1, 2), kernel_size=2, stride=2).permute(0, 2, 3, 1)
        fu = F.grid_sample(u_loc, g_uv_half, mode="bilinear", padding_mode="zeros", align_corners=False)
        ftr = F.grid_sample(tr_loc, g_uv, mode="bilinear", padding_mode="zeros", align_corners=False)
        du = (u_ft.abs() - 0.5 * bw).clamp_min(0.0)
        dv = (v_ft.abs() - 0.5 * bh).clamp_min(0.0)
        mask = (1.0 - torch.hypot(du, dv) / float(taper)).clamp(0.0, 1.0).view(1, 1, ROI_H, ROI_W)
        return torch.cat([ftr, mask], dim=1), fu

    def _eval_candidates(cand_idx: list[int], cand_ang: list[float], gate_upright: bool = False) -> None:
        """Encode first (`~3 ms/64`), prune non-upright / upper-bound-dominated candidates, then run
        batched KV-cached Trie+free beam search ONLY on surviving candidates!"""
        if not cand_idx:
            return
        for s in range(0, len(cand_idx), 64):
            chunk_i = cand_idx[s : s + 64]
            chunk_a = cand_ang[s : s + 64]
            pairs = [_crop_roi_cpu(props[i], a) for i, a in zip(chunk_i, chunk_a)]
            rx = torch.cat([p[0] for p in pairs], dim=0).to(device)
            ru = torch.cat([p[1] for p in pairs], dim=0).to(device)
            mem, uz = net.encode_rois(rx, ru)
            pu_np = _sigmoid(uz.cpu().numpy().astype(np.float64) / tau_up)

            keep_local: list[int] = []
            for j, pi in enumerate(chunk_i):
                pu_j = float(pu_np[j])
                if gate_upright and best_J[pi] >= 0.0 and pu_j < 0.15:
                    continue
                bz_j = float(props[pi].get("box_logit", props[pi]["det_logit"]))
                cz_j = float(props[pi].get("core_logit", props[pi]["det_logit"]))
                # Exact upper bound (`seq_llr <= 0.0` always!)
                pc_ub = float(_sigmoid(w_box * bz_j + w_core * cz_j + b_det))
                if pu_j * pc_ub <= best_J[pi]:
                    continue
                keep_local.append(j)
            if not keep_local:
                continue

            sel_t = torch.tensor(keep_local, dtype=torch.long, device=device)
            tf_b, ff_b = net.decode_beam_and_free(mem.index_select(0, sel_t), era_trie, beam_trie=6, beam_free=4)
            for lk, j in enumerate(keep_local):
                pi = chunk_i[j]
                pu_j = float(pu_np[j])
                cs, ps, llr_j, lltok_j, _ = marginalize_and_score_beam(tf_b[lk], ff_b[lk], era_trie, tau_seq=tau_seq, k=3)
                bz_j = float(props[pi].get("box_logit", props[pi]["det_logit"]))
                cz_j = float(props[pi].get("core_logit", props[pi]["det_logit"]))
                lpseq_j = math.log(max(float(ps[0]), 1e-4))
                pc_j = float(_sigmoid(w_box * bz_j + w_core * cz_j + w_llr * llr_j + w_lltok * lltok_j + w_pseq * lpseq_j + b_det))
                J_val = pu_j * pc_j * ps[0]
                if J_val > best_J[pi]:
                    best_J[pi] = J_val
                    best_pc[pi] = pc_j
                    best_llr[pi] = llr_j
                    best_lltok[pi] = lltok_j
                    best_cs[pi] = cs
                    best_ps[pi] = ps

    ori_idx = [i for i, p in enumerate(props) if p["orient_conf"] >= 0.50]
    iso_idx = [i for i, p in enumerate(props) if p["orient_conf"] < 0.50]
    if ori_idx:
        _eval_candidates(ori_idx, [props[i]["angle_deg"] for i in ori_idx], gate_upright=False)
        _eval_candidates(ori_idx, [props[i]["angle_deg"] + 180.0 for i in ori_idx], gate_upright=False)

    # Also test `FALLBACK_ANGLES_16` on low-confidence, near-square (`w/h < 1.80` stacked `105-K`/`CRNC`/`P`),
    # or strong-detector mis-oriented boxes (`pc_ub >= 0.35` eliminates dead noise proposals before `_crop_roi_cpu`!)
    fb_idx = iso_idx + [
        i for i in ori_idx
        if (props[i]["orient_conf"] < 0.65)
        or (props[i]["w_ft"] / max(props[i]["h_ft"], 1.0) < 1.80 and best_J[i] < 0.70)
        or (
            best_J[i] < 0.55
            and props[i]["det_score"] >= 0.50
            and float(_sigmoid(w_box * float(props[i].get("box_logit", props[i]["det_logit"])) + w_core * float(props[i].get("core_logit", props[i]["det_logit"])) + b_det)) >= 0.35
        )
    ]
    if fb_idx:
        # Unified `FALLBACK_ANGLES_16` (22.5-deg steps, covers SF's +-37 deg SOMA & +-9 deg grids!) gated by `up_head`
        all_fi = [i for i in fb_idx for _ in FALLBACK_ANGLES_16]
        all_fa = [deg for _ in fb_idx for deg in FALLBACK_ANGLES_16]
        _eval_candidates(all_fi, all_fa, gate_upright=True)

    out: list[dict] = []
    for i, p in enumerate(props):
        pc_i = float(best_pc[i])
        d = dict(p)
        d["top_code"] = best_cs[i][0]
        d["top_prob"] = float(pc_i * best_ps[i][0])
        d["top3_code"] = best_cs[i]
        d["top3_prob"] = [float(pc_i * pr) for pr in best_ps[i]]
        d["p_not"] = float(1.0 - pc_i)
        d["seq_llr"] = float(best_llr[i])
        d["ll_tok"] = float(best_lltok[i])
        out.append(d)
    return out


def spot_series(
    series: str | None = None,
    model_dir: Path | None = None,
    device: str | None = None,
) -> dict:
    """Run ONE unified end-to-end `ZoneSpotter v2` (+ `ArrowNet`) pass over `series`, writing BOTH
    `prints/prints.parquet` AND `codenet/scores.npz` atomically!"""
    from sfzmaps.zonereader import prints as pr_mod
    from sfzmaps.zonereader.codenet.infer import deduplicate_scores, era_code_vocabulary

    t0 = time.perf_counter()
    s = series or paths.SERIES
    dev = torch.device(device or find_device.default_device())
    lots_ = lots_mod.load_lots(s)
    sheets_img = cv2.imread(str(paths.zonereader_dir(s) / "page" / "sheets.png"), cv2.IMREAD_GRAYSCALE)
    if sheets_img is None:
        raise FileNotFoundError(f"missing {paths.zonereader_dir(s) / 'page' / 'sheets.png'}: run `sfzmaps zonereader --series {s} page` first")
    mapped = sheets_img > 0
    sheets = paths.sheet_names(s)
    era_trie = build_era_trie(s)

    lot_bin = (lots_.lot >= 0).astype(np.uint8)
    rad_lot_px = int(math.ceil(MAX_PARCEL_DIST_FT / grid.FT_PER_PX))
    k_lot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_lot_px + 1, 2 * rad_lot_px + 1))
    valid_lot_grid = cv2.dilate(lot_bin, k_lot) > 0
    gh, gw = valid_lot_grid.shape

    rows_pr: list[dict] = []
    rows_sc: list[dict] = []

    from sfzmaps.zonereader.codenet import inknet as inknet_mod

    with gpu.gpu_turn(exclusive=True, device=dev):
        models = load_spotter_models(model_dir, dev)
        for sh in sheets:
            ink_u8, crop, tr = inknet_mod.load_ink_and_transform(s, sh)
            fpp_sh = inknet_mod.sheet_ft_per_px(tr, ink_u8.shape)
            layers6_u8 = inknet_mod.load_or_predict_ink_layers_6ch(s, sh, ink_u8, fpp_sh, device=str(dev))
            h_s, w_s = ink_u8.shape
            text_u8 = np.maximum(layers6_u8[..., 0], layers6_u8[..., 1])
            zbd_u8 = layers6_u8[..., 2]
            ys_c, xs_c = np.nonzero(crop)
            if not len(xs_c):
                continue
            bx0, bx1 = float(xs_c.min()), float(xs_c.max())
            by0, by1 = float(ys_c.min()), float(ys_c.max())
            border_px = np.array([
                [bx0, by0], [bx1, by0], [bx0, by1], [bx1, by1],
                [0.5 * (bx0 + bx1), by0], [0.5 * (bx0 + bx1), by1],
                [bx0, 0.5 * (by0 + by1)], [bx1, 0.5 * (by0 + by1)],
            ], dtype=np.float64)
            w_corners = np.asarray(tr.to_world(border_px), dtype=np.float64)
            w_corners = w_corners[np.all(np.isfinite(w_corners), axis=1)]
            if not len(w_corners):
                continue
            minx, maxx = float(w_corners[:, 0].min()) - 60.0, float(w_corners[:, 0].max()) + 60.0
            miny, maxy = float(w_corners[:, 1].min()) - 60.0, float(w_corners[:, 1].max()) + 60.0
            W_3 = int(math.ceil((maxx - minx) / DETECT_FT_PER_PX))
            H_3 = int(math.ceil((maxy - miny) / DETECT_FT_PER_PX))
            if W_3 < 32 or H_3 < 32:
                continue

            print(f"ZoneSpotter v2 [{s}] {sh} ({w_s}x{h_s}): unified 3-ch 2D-Attn + TTA-4x detection + reading...", flush=True)
            t_sh = time.perf_counter()
            w_3ch = _warp_sheet_3ft(tr, np.stack([text_u8, ink_u8, zbd_u8], axis=-1), minx, maxy, W_3, H_3)
            w_txt, w_raw, w_zbd = w_3ch[..., 0], w_3ch[..., 1], w_3ch[..., 2]

            wx_v = minx + (np.arange(W_3, dtype=np.float64) + 0.5) * DETECT_FT_PER_PX
            wy_v = maxy - (np.arange(H_3, dtype=np.float64) + 0.5) * DETECT_FT_PER_PX
            ci_v = np.clip(np.floor((wx_v - grid.X0) / grid.FT_PER_PX).astype(np.int64), 0, gw - 1)
            ri_v = np.clip(np.floor((grid.Y1 - wy_v) / grid.FT_PER_PX).astype(np.int64), 0, gh - 1)
            in_b_x = (wx_v >= grid.X0) & (wx_v <= grid.X0 + gw * grid.FT_PER_PX)
            in_b_y = (wy_v >= grid.Y1 - gh * grid.FT_PER_PX) & (wy_v <= grid.Y1)
            active_lot = np.zeros((H_3, W_3), dtype=bool)
            active_lot[np.ix_(in_b_y, in_b_x)] = valid_lot_grid[np.ix_(ri_v[in_b_y], ci_v[in_b_x])]

            canonical_spotted: list[dict] = []
            straddle_spotted: list[dict] = []
            for fi in range(len(paths.OCR_FOLDS)):
                halo_m = np.zeros((H_3, W_3), dtype=bool)
                for lx0, ly0, lx1, ly1, _ in grid.ocr_fold_leaves(fi):
                    ix0 = max(0, int(math.floor((lx0 - HALO_FT - minx) / DETECT_FT_PER_PX)))
                    ix1 = min(W_3, int(math.ceil((lx1 + HALO_FT - minx) / DETECT_FT_PER_PX)))
                    iy0 = max(0, int(math.floor((maxy - (ly1 + HALO_FT)) / DETECT_FT_PER_PX)))
                    iy1 = min(H_3, int(math.ceil((maxy - (ly0 - HALO_FT)) / DETECT_FT_PER_PX)))
                    if ix1 > ix0 and iy1 > iy0:
                        halo_m[iy0:iy1, ix0:ix1] = True
                active_f = active_lot & halo_m
                if not active_f.any():
                    continue
                sp_net, _, cal = models[fi]
                dense_f, u1_f = predict_dense_and_features(
                    sp_net, w_txt, dev, active_mask=active_f, raw_3ft=w_raw, zbd_3ft=w_zbd, tta4=True,
                )
                props_f = extract_proposals(dense_f, prob_thr=float(cal.get("prob_thr", 0.35)))
                if not props_f:
                    continue
                cand_props: list[dict] = []
                cand_is_canon: list[bool] = []
                for p in props_f:
                    wx = minx + (p["cx_px"] + 0.5) * DETECT_FT_PER_PX
                    wy = maxy - (p["cy_px"] + 0.5) * DETECT_FT_PER_PX
                    r_g = int(math.floor((grid.Y1 - wy) / grid.FT_PER_PX))
                    c_g = int(math.floor((wx - grid.X0) / grid.FT_PER_PX))
                    if not (0 <= r_g < gh and 0 <= c_g < gw and valid_lot_grid[r_g, c_g] and mapped[r_g, c_g]):
                        continue
                    f_of = int(grid.ocr_fold_of(np.array([[wx, wy]]))[0])
                    if f_of == fi:
                        p["wx"], p["wy"], p["fold"] = wx, wy, fi
                        cand_props.append(p); cand_is_canon.append(True)
                    elif _box_touches_fold(wx, wy, p["w_ft"], p["h_ft"], p["angle_deg"], fi):
                        p["wx"], p["wy"], p["fold"] = wx, wy, fi
                        cand_props.append(p); cand_is_canon.append(False)
                if not cand_props:
                    continue
                scored_f = recognize_proposals_on_features(sp_net, cal, u1_f, w_txt, cand_props, s, dev, raw_3ft=w_raw, trie=era_trie)
                for rec, is_c in zip(scored_f, cand_is_canon):
                    if is_c:
                        canonical_spotted.append(rec)
                    else:
                        straddle_spotted.append(rec)

            sheet_spotted = list(canonical_spotted)
            for st in straddle_spotted:
                if not any(obb_overlap(st["wx"], st["wy"], st["w_ft"], st["h_ft"], st["angle_deg"], cp["wx"], cp["wy"], cp["w_ft"], cp["h_ft"], cp["angle_deg"])[1] >= 0.25 for cp in canonical_spotted):
                    sheet_spotted.append(st)

            # ArrowNet v5 4-way TTA on kept candidates (`p_not < 0.50`) over single-warp cached InkNet v5 7-ch crops!
            n_sh = len(sheet_spotted)
            pldr_v = np.zeros(n_sh, dtype=np.float32)
            aft_v = np.zeros((n_sh, 2), dtype=np.float32)
            tips_ft_v = np.full((n_sh, ARROW_MAX_TIPS, 2), np.nan, dtype=np.float32)
            tips_p_v = np.zeros((n_sh, ARROW_MAX_TIPS), dtype=np.float32)
            kept_local = [i for i, d in enumerate(sheet_spotted) if d["p_not"] < labels.NON_CODE_CUTOFF]
            if kept_local:
                crops7_a = np.stack([
                    extract_arrow_crop_7ch(
                        ink_u8, layers6_u8, tr, float(sheet_spotted[i]["wx"]), float(sheet_spotted[i]["wy"]),
                        out_size=ARROW_IN_SIZE,
                    )
                    for i in kept_local
                ], axis=0)
                f_local = np.array([sheet_spotted[i]["fold"] for i in kept_local], dtype=np.int64)
                with torch.no_grad():
                    for fi in range(len(paths.OCR_FOLDS)):
                        sub_i = np.flatnonzero(f_local == fi)
                        if not len(sub_i):
                            continue
                        _, arrow_net, cal = models[fi]
                        tau_ldr = max(float(cal.get("tau_ldr", 1.0)), 1e-3)
                        b_ldr = float(cal.get("b_ldr", 0.0))
                        z_b, tips_b, _ = _infer_arrow_tta4(arrow_net, crops7_a[sub_i], dev)
                        p_b = _sigmoid(z_b / tau_ldr + b_ldr)
                        for idx_loc, orig_k in enumerate(sub_i):
                            gi_sh = kept_local[int(orig_k)]
                            pldr_v[gi_sh] = float(p_b[idx_loc, 0])
                            aft_v[gi_sh, 0] = float(tips_b[idx_loc, 0, 0])
                            aft_v[gi_sh, 1] = float(tips_b[idx_loc, 0, 1])
                            tips_ft_v[gi_sh] = tips_b[idx_loc]
                            tips_p_v[gi_sh] = p_b[idx_loc]

            if sheet_spotted:
                wxy_sh = np.array([[float(d["wx"]), float(d["wy"])] for d in sheet_spotted], dtype=np.float64)
                pxy_sh = np.asarray(tr.to_pixel(wxy_sh), dtype=np.float64)
                on_sh, lab_sh, street_sh = pr_mod.under(wxy_sh, lots_.lot, lots_.grown, mapped)
                for i, d in enumerate(sheet_spotted):
                    if not (bool(on_sh[i]) and np.all(np.isfinite(pxy_sh[i]))):
                        continue
                    rows_pr.append({
                        "sheet": sh,
                        "page_x": float(pxy_sh[i, 0]), "page_y": float(pxy_sh[i, 1]),
                        "x": float(wxy_sh[i, 0]), "y": float(wxy_sh[i, 1]),
                        "det_score": float(d["det_score"]),
                        "box_w_ft": float(d["w_ft"]), "box_h_ft": float(d["h_ft"]),
                        "box_angle_deg": float(d["angle_deg"]),
                        "box_orient_conf": float(d["orient_conf"]),
                        "lab_lot": int(lab_sh[i]),
                        "street": bool(street_sh[i]),
                    })
                    rows_sc.append({
                        "top_code": str(d["top_code"]),
                        "top_prob": float(d["top_prob"]),
                        "top3_code": list(d["top3_code"]),
                        "top3_prob": list(d["top3_prob"]),
                        "p_not": float(d["p_not"]),
                        "p_leader": float(pldr_v[i]),
                        "arrow_ft": [float(aft_v[i, 0]), float(aft_v[i, 1])],
                        "arrow_tips_ft": tips_ft_v[i].tolist(),
                        "arrow_tips_p": tips_p_v[i].tolist(),
                    })
            n_k = len(kept_local)
            print(f"  -> {sh}: {n_sh} spotted ({n_k} kept) in {time.perf_counter()-t_sh:.1f}s", flush=True)

    # Atomic write of `prints/prints.parquet` (exact `prints.COLUMNS` schema) AND `codenet/scores.npz` (`allow_pickle=False`!)
    df = pr_mod._frame(pd.DataFrame(rows_pr, columns=pr_mod.COLUMNS))
    N = len(df)
    top_code = np.array([r["top_code"] for r in rows_sc], dtype=str) if N else np.empty(0, dtype="<U1")
    top_prob = np.array([r["top_prob"] for r in rows_sc], dtype=np.float32) if N else np.empty(0, dtype=np.float32)
    top3_code = np.array([r["top3_code"] for r in rows_sc], dtype=str).reshape(N, 3) if N else np.empty((0, 3), dtype="<U1")
    top3_prob = np.array([r["top3_prob"] for r in rows_sc], dtype=np.float32).reshape(N, 3) if N else np.empty((0, 3), dtype=np.float32)
    p_not_raw = np.array([r["p_not"] for r in rows_sc], dtype=np.float32) if N else np.empty(0, dtype=np.float32)
    p_ldr = np.array([r["p_leader"] for r in rows_sc], dtype=np.float32) if N else np.empty(0, dtype=np.float32)
    arrow_ft = np.array([r["arrow_ft"] for r in rows_sc], dtype=np.float32).reshape(N, 2) if N else np.empty((0, 2), dtype=np.float32)
    arrow_tips_ft = np.array([r["arrow_tips_ft"] for r in rows_sc], dtype=np.float32).reshape(N, ARROW_MAX_TIPS, 2) if N else np.empty((0, ARROW_MAX_TIPS, 2), dtype=np.float32)
    arrow_tips_p = np.array([r["arrow_tips_p"] for r in rows_sc], dtype=np.float32).reshape(N, ARROW_MAX_TIPS) if N else np.empty((0, ARROW_MAX_TIPS), dtype=np.float32)

    p_not = deduplicate_scores(
        df[["x", "y"]].to_numpy(dtype=np.float64) if N else np.empty((0, 2), dtype=np.float64),
        top_code, top_prob, p_not_raw, p_ldr,
        box_w_ft=df["box_w_ft"].to_numpy(dtype=np.float32) if N else None,
        box_h_ft=df["box_h_ft"].to_numpy(dtype=np.float32) if N else None,
        box_angle_deg=df["box_angle_deg"].to_numpy(dtype=np.float32) if N else None,
        sheets=df["sheet"].astype(str).to_numpy() if N else None,
    )
    if N:
        # Enforce sheet-level one-owner-per-tip dedupe strictly AFTER on-sheet filter, NMS dedupe, and canon_for_series!
        keep_m = labels.keep_print_mask(df, {"p_not": p_not, "top_code": top_code}, s)
        wx_all = df["x"].to_numpy(dtype=np.float64)
        wy_all = df["y"].to_numpy(dtype=np.float64)
        sh_all = df["sheet"].astype(str).to_numpy()
        for sh_u in pd.unique(sh_all):
            idx_s = np.flatnonzero(sh_all == sh_u)
            arrow_tips_p[idx_s] = _dedupe_shared_arrow_tips(wx_all[idx_s], wy_all[idx_s], arrow_tips_p[idx_s], arrow_tips_ft[idx_s], keep=keep_m[idx_s])
            arrow_tips_p[idx_s], arrow_tips_ft[idx_s] = _promote_active_arrow_tips(arrow_tips_p[idx_s], arrow_tips_ft[idx_s], labels.LEADER_PROB_MIN)
            p_ldr[idx_s] = arrow_tips_p[idx_s, 0]
            arrow_ft[idx_s] = arrow_tips_ft[idx_s, 0]

    by_sheet = {sh: int((df["sheet"] == sh).sum()) for sh in sheets}
    pr_dir = paths.zonereader_dir(s) / "prints"
    part_pr = runs.fresh_folder(pr_dir)
    df.to_parquet(part_pr / "prints.parquet", index=False)
    pr_summary = {
        "series": s, "detector": "zonespotter_v2_2dattn_3ch",
        "sheets": len(sheets), "prints": int(N),
        "in_street": int(df["street"].sum()),
        "kept_codes": int((p_not < labels.NON_CODE_CUTOFF).sum()),
        "by_sheet": by_sheet,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (part_pr / "summary.json").write_text(json.dumps(pr_summary, indent=1) + "\n")
    runs.replace_folder(part_pr, pr_dir)

    sc_dir = paths.zonereader_dir(s) / "codenet"
    part_sc = runs.fresh_folder(sc_dir)
    np.savez_compressed(
        part_sc / "scores.npz",
        top_code=top_code, top_prob=top_prob,
        top3_code=top3_code, top3_prob=top3_prob,
        p_not=p_not, p_not_raw=p_not_raw,
        p_leader=p_ldr, arrow_ft=arrow_ft,
        arrow_tips_ft=arrow_tips_ft, arrow_tips_p=arrow_tips_p,
    )
    sc_summary = {
        "series": s, "prints": int(N), "era_vocab": len(era_code_vocabulary(s)),
        "flagged_leaders": int(((p_ldr >= 0.5) & (p_not < labels.NON_CODE_CUTOFF)).sum()),
        "flagged_non_codes": int((p_not >= labels.NON_CODE_CUTOFF).sum()),
        "kept_codes": int((p_not < labels.NON_CODE_CUTOFF).sum()),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (part_sc / "summary.json").write_text(json.dumps(sc_summary, indent=1) + "\n")
    runs.replace_folder(part_sc, sc_dir)
    print(f"ZoneSpotter v2 [{s}]: {sc_summary}", flush=True)
    return sc_summary
