"""Unconditioned, sheet-wide `3.0 ft/px` GroupNorm U-Net `ArrowNet` (`sheet_arrownet_v6_7ch_gn`):
  - Trained on real-map crops (`arrow_crops.csv` exhaustive crops + masked-disk legacy positive arrows).
  - Translation-equivariant GroupNorm U-Net with stride-32 dilated bottleneck (`RF > 900 ft`) over
    7 era-invariant pixel-aligned channels `[raw, code_txt, other_txt, zbd, blk, arr_shaft, arr_tip]`.
  - 4 dense stride-4 (`12 ft/px`) outputs `[tip_loc, tip_cls, src_dx, src_dy]`:
      * `tip_loc`: CenterNet focal loss for sharp ~13 ft tip localization + 3x3 union logit `z_union`.
      * `tip_cls`: click-jitter-tolerant `r <= 18 ft` disk focal BCE (`18..36 ft` ignore ring).
      * `(src_dx, src_dy)`: offset from tip back along the shaft to its owning zoning code box.
  - Physical tail-termination assignment (`assign_arrows_to_codes`): every detected arrow is assigned to its
    nearest kept `ZoneSpotter` code box when the shaft terminates at a real code (`d_obb <= 40 ft`),
    ensuring one owner per tip and supporting single, dual, and triple leader arrows."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from sfzmaps import config
from sfzmaps.zonereader import grid, paths
from sfzmaps.zonereader.codenet import data as data_mod, inknet as inknet_mod
from sfzmaps.zonereader.codenet.calibration import DEFAULT_CALIBRATION, _sigmoid
from sfzmaps.zonereader.codenet.model import _gn_groups

ARROW_RAW_SIZE = 544       # 544 * 3.0 = 1,632 ft -> 0.00% corner clipping at 256px + rot + scl=0.86 + ±100 ft shift
ARROW_IN_SIZE = 256        # 768x768 ft training crop size
ARROW_INFER_TILE_PX = 384  # 1,152x1,152 ft inference tile (1.78x vs 2.56x overlap; preserves AUROC & tip p50)
ARROW_OVERLAP_PX = 96      # 288 ft tile overlap (> p95 SF arrow length -> zero tile-border truncation!)
ARROW_IN_CH = 7            # [raw, code_txt, other_txt, zbd, blk, arr_shaft, arr_tip]
ARROW_FT_PER_PX = 3.0
ARROW_HM_STRIDE = 4
ARROW_HM_SIZE = ARROW_IN_SIZE // ARROW_HM_STRIDE  # 64 (12.0 ft/px)
ARROW_SRC_SCALE_FT = 200.0
ARROW_TIP_SIGMA_FT = 18.0
ARROW_MAX_OBB_DIST_FT = 40.0  # Physical invariant: arrow shaft must terminate at a detected zoning code OBB
ARROW_MAX_TIPS = 3            # supports single, dual, and triple leader arrows per label
ARROW_WIDTH = 24
ARROW_ARCH = "sheet_arrownet_v6_7ch_gn"
DEFAULT_ARROW_TTA = 2

DEFAULT_ARROW_STEPS = 850
DEFAULT_SEED = 42


class _ResBlockGN(nn.Module):
    """GroupNorm + SiLU residual block with optional bottleneck dilation."""

    def __init__(self, ci: int, co: int, dilation: int = 1):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, padding=dilation, dilation=dilation, bias=False)
        self.g1 = nn.GroupNorm(_gn_groups(co), co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1, bias=False)
        self.g2 = nn.GroupNorm(_gn_groups(co), co)
        self.skip = nn.Conv2d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.g1(self.c1(x)), inplace=True)
        h = self.g2(self.c2(h))
        return F.silu(h + self.skip(x), inplace=True)


class ArrowNet(nn.Module):
    """Unconditioned, translation-equivariant sheet-wide `ArrowNet` (`3.0 ft/px`, stride-4 output).

    Takes 7 era-invariant pixel-aligned channels `[raw, code_txt, other_txt, zbd, blk, arr_shaft, arr_tip]`
    and predicts 4 dense stride-4 maps `[tip_loc, tip_cls, src_dx, src_dy]` where `(src_dx, src_dy)` is
    scaled by `ARROW_SRC_SCALE_FT` in `(east, north)` world coordinates."""

    def __init__(self, in_ch: int = ARROW_IN_CH, width: int = ARROW_WIDTH):
        super().__init__()
        self.in_ch = in_ch
        self.width = width
        w = width
        self.d0 = _ResBlockGN(in_ch, w)
        self.d1 = _ResBlockGN(w, w * 2)
        self.d2 = _ResBlockGN(w * 2, w * 4)
        self.d3 = _ResBlockGN(w * 4, w * 6)
        self.d4 = _ResBlockGN(w * 6, w * 8)
        self.d5 = _ResBlockGN(w * 8, w * 8, dilation=2)
        self.u4 = _ResBlockGN(w * 16, w * 6)
        self.u3 = _ResBlockGN(w * 12, w * 4)
        self.u2 = _ResBlockGN(w * 8, w * 2)
        self.head = nn.Conv2d(w * 2, 4, 1)
        nn.init.zeros_(self.head.bias)
        prior_bias = -math.log((1.0 - 0.01) / 0.01)  # exact analytic 1% prior init (~ -4.595)
        with torch.no_grad():
            self.head.bias[0].fill_(prior_bias)
            self.head.bias[1].fill_(prior_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != self.in_ch:
            raise ValueError(f"ArrowNet expected {self.in_ch} input channels, got {x.shape[1]}")
        s0 = self.d0(x)
        s1 = self.d1(F.max_pool2d(s0, 2))
        s2 = self.d2(F.max_pool2d(s1, 2))
        s3 = self.d3(F.max_pool2d(s2, 2))
        s4 = self.d4(F.max_pool2d(s3, 2))
        b = self.d5(F.max_pool2d(s4, 2))
        h = self.u4(torch.cat([F.interpolate(b, size=s4.shape[-2:], mode="bilinear", align_corners=False), s4], dim=1))
        h = self.u3(torch.cat([F.interpolate(h, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        h = self.u2(torch.cat([F.interpolate(h, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        return self.head(h)

    @torch.no_grad()
    def forward_tta(self, x: torch.Tensor, n_tta: int = DEFAULT_ARROW_TTA) -> torch.Tensor:
        """Exact `90°`-equivariant TTA (`n_tta=1`: `0°`; `n_tta=2`: `0°, 180°`; `n_tta=4`: `0°, 90°, 180°, 270°`)
        over `(B, 7, H, W)` tiles."""
        if n_tta not in (1, 2, 4):
            raise ValueError(f"n_tta must be 1, 2, or 4, got {n_tta}")
        ks = (0,) if n_tta == 1 else ((0, 2) if n_tta == 2 else (0, 1, 2, 3))
        acc: torch.Tensor | None = None
        for k in ks:
            xk = torch.rot90(x, k, dims=(2, 3)) if k else x
            yk = self.forward(xk)
            if k:
                yr = torch.rot90(yk, -k, dims=(2, 3))
                yu = yr.clone()
                if k == 1:
                    yu[:, 2] = yr[:, 3]
                    yu[:, 3] = -yr[:, 2]
                elif k == 2:
                    yu[:, 2] = -yr[:, 2]
                    yu[:, 3] = -yr[:, 3]
                elif k == 3:
                    yu[:, 2] = -yr[:, 3]
                    yu[:, 3] = yr[:, 2]
            else:
                yu = yk
            acc = yu if acc is None else (acc + yu)
        assert acc is not None
        return acc * (1.0 / len(ks))


def centernet_focal_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Exact CenterNet / CornerNet modified focal loss (`alpha=2, beta=4`) masked to `mask > 0.5` (zero GPU sync)."""
    p = torch.sigmoid(logits)
    m = mask > 0.5
    pos = (target >= 0.999) & m
    neg = (~pos) & m
    pos_f = pos.float()
    loss_p = (-((1.0 - p) ** 2) * F.logsigmoid(logits) * pos_f).sum()
    loss_n = (-((1.0 - target).clamp(0.0, 1.0) ** 4) * (p ** 2) * F.logsigmoid(-logits) * neg.float()).sum()
    return (loss_p + loss_n) / pos_f.sum().clamp_min(1.0)


def disk_focal_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Click-jitter-immune disk focal BCE (`gamma=2.0`) over `mask > 0.5`, normalized by positive cells (zero GPU sync)."""
    p = torch.sigmoid(logits)
    m = mask > 0.5
    pos = (target >= 0.5) & m
    neg = (target < 0.5) & m
    pos_f = pos.float()
    loss_p = (-((1.0 - p) ** 2) * F.logsigmoid(logits) * pos_f).sum()
    loss_n = (-(p ** 2) * F.logsigmoid(-logits) * neg.float()).sum()
    return (loss_p + loss_n) / pos_f.sum().clamp_min(1.0)


def _point_to_obb_dist_ft(
    px: float,
    py: float,
    cx: np.ndarray,
    cy: np.ndarray,
    bw: np.ndarray,
    bh: np.ndarray,
    ang_deg: np.ndarray,
) -> np.ndarray:
    """Exact Euclidean distance (ft) from world point `(px, py)` to each oriented bounding box (`0.0` inside)."""
    dx = px - cx
    dy = py - cy
    rad = np.deg2rad(ang_deg)
    ca, sa = np.cos(rad), np.sin(rad)
    # Match `obb_overlap` / `spotter_model` clockwise-image angle convention (`y` north-up -> `-dy`)
    u = dx * ca - dy * sa
    v = -dx * sa - dy * ca
    du = np.maximum(np.abs(u) - 0.5 * np.maximum(bw, 24.0), 0.0)
    dv = np.maximum(np.abs(v) - 0.5 * np.maximum(bh, 24.0), 0.0)
    return np.hypot(du, dv)


def _find_code_clusters_in_box(code_txt_u8: np.ndarray, half_box_ft: float) -> list[tuple[float, float]]:
    """Find `(cx_ft, cy_ft)` centroids of `InkNet` `code_txt` clusters inside `[-half_box_ft, +half_box_ft]^2`
    for self-contained OOF calibration on held-out exhaustive crops (zero `prints.parquet` dependency)."""
    H, W = code_txt_u8.shape
    half_x = (W - 1) * 0.5
    half_y = (H - 1) * 0.5
    bw = (code_txt_u8 > 90).astype(np.uint8)
    if not bw.any():
        return []
    bw = cv2.dilate(bw, np.ones((5, 5), np.uint8))
    n_cc, _, stats, cents = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out: list[tuple[float, float]] = []
    for ci in range(1, n_cc):
        if int(stats[ci, cv2.CC_STAT_AREA]) < 35:
            continue
        cx = (float(cents[ci, 0]) - half_x) * ARROW_FT_PER_PX
        cy = (half_y - float(cents[ci, 1])) * ARROW_FT_PER_PX
        if abs(cx) <= half_box_ft and abs(cy) <= half_box_ft:
            out.append((cx, cy))
    return out


def extract_arrow_crop_7ch(
    ink_u8: np.ndarray,
    layers6_u8: np.ndarray,
    tr,
    wx: float,
    wy: float,
    out_size: int = ARROW_RAW_SIZE,
    ft_per_px: float = ARROW_FT_PER_PX,
) -> np.ndarray:
    """Single-warp `3.0 ft/px` extraction of `(7, out_size, out_size)` uint8 ArrowNet crop directly from sheet
    `ink_u8` and cached `InkNet` `layers6_u8`, with exact `align_corners=False` pixel centers."""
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


def _decode_heatmap_peaks(
    out4: np.ndarray,
    minx: float,
    maxy: float,
    *,
    loc_thr: float = -4.0,
    nms_ft: float = 36.0,
    cell_fold: np.ndarray | None = None,
) -> list[dict]:
    """Decode `3x3` local maxima of `tip_loc` (`out4[0]`), refining `(tip_wx, tip_wy)` and `(src_wx, src_wy)`
    via local softmax and computing the `3x3` union logit `z_union = logit(1 - prod(1 - sigmoid(patch)))`."""
    Hh, Wh = out4.shape[1], out4.shape[2]
    tip_loc = out4[0]
    t_t = torch.from_numpy(tip_loc).unsqueeze(0).unsqueeze(0)
    is_lm = (t_t == F.max_pool2d(t_t, kernel_size=3, stride=1, padding=1)).squeeze(0).squeeze(0).numpy()
    cand_r, cand_c = np.nonzero(is_lm & (tip_loc >= loc_thr))
    if not len(cand_r):
        return []
    order = np.argsort(-tip_loc[cand_r, cand_c])
    cell_ft = ARROW_HM_STRIDE * ARROW_FT_PER_PX
    use_nms = float(nms_ft) > 0.0
    nms_f = float(nms_ft)
    nms_sq = nms_f * nms_f if use_nms else 0.0
    buckets: dict[tuple[int, int], list[tuple[float, float]]] = {}
    kept: list[dict] = []
    for idx in order:
        r0, c0 = int(cand_r[idx]), int(cand_c[idx])
        r_lo, r_hi = max(0, r0 - 1), min(Hh, r0 + 2)
        c_lo, c_hi = max(0, c0 - 1), min(Wh, c0 + 2)
        patch = tip_loc[r_lo:r_hi, c_lo:c_hi]
        p_max = float(patch.max())
        if not math.isfinite(p_max):
            continue
        w_s = np.exp(np.clip(patch - p_max, -20.0, 0.0))
        w_sum = float(w_s.sum())
        if not (math.isfinite(w_sum) and w_sum > 0.0):
            continue
        w_s /= max(w_sum, 1e-9)
        r_mean = float((np.arange(r_lo, r_hi, dtype=np.float64) * w_s.sum(axis=1)).sum())
        c_mean = float((np.arange(c_lo, c_hi, dtype=np.float64) * w_s.sum(axis=0)).sum())
        twx = minx + (c_mean + 0.5) * cell_ft
        twy = maxy - (r_mean + 0.5) * cell_ft
        if not (math.isfinite(twx) and math.isfinite(twy)):
            continue
        if use_nms:
            bx = int(math.floor(twx / nms_f))
            by = int(math.floor(twy / nms_f))
            suppressed = False
            for ny in (by - 1, by, by + 1):
                for nx in (bx - 1, bx, bx + 1):
                    pts_b = buckets.get((nx, ny))
                    if pts_b is not None:
                        for kx, ky in pts_b:
                            dx = twx - kx
                            dy = twy - ky
                            if dx * dx + dy * dy < nms_sq:
                                suppressed = True
                                break
                        if suppressed:
                            break
                if suppressed:
                    break
            if suppressed:
                continue
            buckets.setdefault((bx, by), []).append((twx, twy))
        p_patch = 1.0 / (1.0 + np.exp(-np.clip(patch, -20.0, 20.0)))
        p_u = 1.0 - float(np.prod(1.0 - p_patch))
        z_union = math.log(max(p_u, 1e-6) / max(1.0 - p_u, 1e-6))
        sdx = float((out4[2, r_lo:r_hi, c_lo:c_hi] * w_s).sum()) * ARROW_SRC_SCALE_FT
        sdy = float((out4[3, r_lo:r_hi, c_lo:c_hi] * w_s).sum()) * ARROW_SRC_SCALE_FT
        kept.append({
            "tip_wx": twx,
            "tip_wy": twy,
            "tip_loc": float(tip_loc[r0, c0]),
            "z_union": z_union,
            "src_wx": twx + sdx,
            "src_wy": twy + sdy,
            "fold": int(cell_fold[r0, c0]) if cell_fold is not None else 0,
        })
    return kept


@torch.no_grad()
def predict_sheet_arrows(
    arrow_models: list[ArrowNet],
    w7_u8: np.ndarray,
    minx: float,
    maxy: float,
    dev: torch.device,
    *,
    tile_px: int = ARROW_INFER_TILE_PX,
    overlap_px: int = ARROW_OVERLAP_PX,
    loc_thr: float = -4.0,
    batch_size: int = 16,
    code_xy: np.ndarray | None = None,
    code_pad_ft: float = 300.0,
    n_tta: int = DEFAULT_ARROW_TTA,
) -> list[dict]:
    """Run held-out K-D tree fold-routed equivariant TTA (`n_tta` defaults to 2-way `0°/180°`) sheet-wide
    `ArrowNet` once over a north-up `3.0 ft/px` 7-channel sheet tensor `w7_u8 (H, W, 7)` and return decoded
    candidate leader arrows. When `code_xy` `(M, 2)` is supplied, tiles more than `code_pad_ft` outside every
    kept code are skipped."""
    H0, W0 = w7_u8.shape[:2]
    if H0 < 32 or W0 < 32:
        return []
    if code_xy is not None:
        cxy = np.asarray(code_xy, dtype=np.float64).reshape(-1, 2)
        cxy = cxy[np.all(np.isfinite(cxy), axis=1)]
        if not len(cxy):
            return []
        cx_a, cy_a = cxy[:, 0], cxy[:, 1]
    else:
        cx_a = cy_a = None
    pad_h = (ARROW_HM_STRIDE - (H0 % ARROW_HM_STRIDE)) % ARROW_HM_STRIDE
    pad_w = (ARROW_HM_STRIDE - (W0 % ARROW_HM_STRIDE)) % ARROW_HM_STRIDE
    if pad_h or pad_w:
        w7 = np.pad(w7_u8, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant", constant_values=0)
    else:
        w7 = w7_u8
    H3, W3 = w7.shape[:2]
    Hh, Wh = H3 // ARROW_HM_STRIDE, W3 // ARROW_HM_STRIDE
    td, ovd = tile_px // ARROW_HM_STRIDE, overlap_px // ARROW_HM_STRIDE

    wy = np.ones(td, dtype=np.float32)
    wx = np.ones(td, dtype=np.float32)
    if ovd > 0:
        ramp = np.linspace(0.05, 1.0, ovd, dtype=np.float32)
        wy[:ovd] = ramp
        wy[-ovd:] = ramp[::-1]
        wx[:ovd] = ramp
        wx[-ovd:] = ramp[::-1]
    win = np.outer(wy, wx)

    stride = tile_px - overlap_px
    ys = list(range(0, max(1, H3 - tile_px + 1), stride))
    if ys[-1] + tile_px < H3:
        ys.append(((max(0, H3 - tile_px)) // ARROW_HM_STRIDE) * ARROW_HM_STRIDE)
    xs = list(range(0, max(1, W3 - tile_px + 1), stride))
    if xs[-1] + tile_px < W3:
        xs.append(((max(0, W3 - tile_px)) // ARROW_HM_STRIDE) * ARROW_HM_STRIDE)

    cell_ft = ARROW_HM_STRIDE * ARROW_FT_PER_PX
    cell_wx = minx + (np.arange(Wh, dtype=np.float64) + 0.5) * cell_ft
    cell_wy = maxy - (np.arange(Hh, dtype=np.float64) + 0.5) * cell_ft
    gx_c, gy_c = np.meshgrid(cell_wx, cell_wy)
    cell_fold = grid.ocr_fold_of(np.column_stack([gx_c.ravel(), gy_c.ravel()])).reshape(Hh, Wh)

    final_out = np.zeros((4, Hh, Wh), dtype=np.float32)
    final_out[0] = -10.0
    final_out[1] = -10.0
    n_folds = len(arrow_models)
    if n_folds not in (1, len(paths.OCR_FOLDS)):
        raise ValueError(f"predict_sheet_arrows expected 1 or {len(paths.OCR_FOLDS)} models, got {n_folds}")
    for fi in range(n_folds):
        f_mask = (cell_fold == fi) if n_folds > 1 else np.ones((Hh, Wh), dtype=bool)
        if not f_mask.any():
            continue
        acc = np.zeros((4, Hh, Wh), dtype=np.float32)
        wsum = np.zeros((Hh, Wh), dtype=np.float32)
        def _tile_near_code(y0: int, x0: int) -> bool:
            if cx_a is None:
                return True
            tx_lo = minx + x0 * ARROW_FT_PER_PX - code_pad_ft
            tx_hi = minx + (x0 + tile_px) * ARROW_FT_PER_PX + code_pad_ft
            ty_hi = maxy - y0 * ARROW_FT_PER_PX + code_pad_ft
            ty_lo = maxy - (y0 + tile_px) * ARROW_FT_PER_PX - code_pad_ft
            return bool(((cx_a >= tx_lo) & (cx_a <= tx_hi) & (cy_a >= ty_lo) & (cy_a <= ty_hi)).any())

        active = [
            (y0, x0)
            for y0 in ys
            for x0 in xs
            if f_mask[y0 // ARROW_HM_STRIDE : min(Hh, y0 // ARROW_HM_STRIDE + td), x0 // ARROW_HM_STRIDE : min(Wh, x0 // ARROW_HM_STRIDE + td)].any()
            and _tile_near_code(y0, x0)
            and w7[y0 : min(H3, y0 + tile_px), x0 : min(W3, x0 + tile_px), 0].max() > 0
        ]
        net = arrow_models[fi]
        m_dtype = next((p.dtype for p in net.parameters()), torch.float32)
        if active:
            win_t = torch.from_numpy(win).to(device=dev, dtype=torch.float32)
            acc_t = torch.zeros((4, Hh, Wh), dtype=torch.float32, device=dev)
            wsum_t = torch.zeros((Hh, Wh), dtype=torch.float32, device=dev)
            for s_i in range(0, len(active), batch_size):
                chunk = active[s_i : s_i + batch_size]
                B = len(chunk)
                batch_u8 = np.zeros((B, ARROW_IN_CH, tile_px, tile_px), dtype=np.uint8)
                for bi, (y0, x0) in enumerate(chunk):
                    y1, x1 = min(H3, y0 + tile_px), min(W3, x0 + tile_px)
                    batch_u8[bi, :, : y1 - y0, : x1 - x0] = np.transpose(w7[y0:y1, x0:x1], (2, 0, 1))
                xb = torch.from_numpy(batch_u8).to(dev).to(m_dtype).mul_(1.0 / 255.0)
                out_t = net.forward_tta(xb, n_tta=n_tta)
                out_f = out_t.float() if out_t.dtype != torch.float32 else out_t
                out_w = out_f * win_t
                for bi, (y0, x0) in enumerate(chunk):
                    yd0, xd0 = y0 // ARROW_HM_STRIDE, x0 // ARROW_HM_STRIDE
                    yd1, xd1 = min(Hh, yd0 + td), min(Wh, xd0 + td)
                    ph, pw = yd1 - yd0, xd1 - xd0
                    acc_t[:, yd0:yd1, xd0:xd1].add_(out_w[bi, :, :ph, :pw])
                    wsum_t[yd0:yd1, xd0:xd1].add_(win_t[:ph, :pw])
            acc = acc_t.cpu().numpy()
            wsum = wsum_t.cpu().numpy()
            del acc_t, wsum_t, win_t
        m = f_mask & (wsum > 1e-6)
        inv_w = np.where(m, 1.0 / np.maximum(wsum, 1e-6), 0.0).astype(np.float32)
        for ch in range(4):
            final_out[ch] = np.where(m, acc[ch] * inv_w, final_out[ch])

    return _decode_heatmap_peaks(final_out, minx, maxy, loc_thr=loc_thr, cell_fold=cell_fold)


def assign_arrows_to_codes(
    arrows: list[dict],
    wx: np.ndarray,
    wy: np.ndarray,
    box_w_ft: np.ndarray,
    box_h_ft: np.ndarray,
    box_angle_deg: np.ndarray,
    cals: list[dict[str, float]],
    *,
    keep: np.ndarray | None = None,
    max_obb_dist_ft: float = ARROW_MAX_OBB_DIST_FT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assign each sheet-wide candidate arrow to its SINGLE nearest kept zoning code OBB ONLY when the traced
    shaft tail terminates directly at that code (`d_obb <= max_obb_dist_ft`).
    Guarantees one-owner-per-tip and descending calibrated probability across up to `ARROW_MAX_TIPS` arrows.
    Returns `(p_leader [N], arrow_ft [N, 2], arrow_tips_ft [N, K, 2], arrow_tips_p [N, K])`."""
    n = len(wx)
    K = ARROW_MAX_TIPS
    p_ldr = np.zeros(n, dtype=np.float32)
    aft = np.zeros((n, 2), dtype=np.float32)
    tips_ft = np.full((n, K, 2), np.nan, dtype=np.float32)
    tips_p = np.zeros((n, K), dtype=np.float32)
    if n == 0 or not arrows:
        return p_ldr, aft, tips_ft, tips_p

    k_mask = keep.astype(bool) if keep is not None else np.ones(n, dtype=bool)
    k_idx = np.flatnonzero(k_mask & np.isfinite(wx) & np.isfinite(wy))
    if not len(k_idx):
        return p_ldr, aft, tips_ft, tips_p

    kx = np.asarray(wx[k_idx], dtype=np.float64)
    ky = np.asarray(wy[k_idx], dtype=np.float64)
    kbw = np.nan_to_num(np.asarray(box_w_ft[k_idx], dtype=np.float64), nan=80.0)
    kbh = np.nan_to_num(np.asarray(box_h_ft[k_idx], dtype=np.float64), nan=45.0)
    kba = np.nan_to_num(np.asarray(box_angle_deg[k_idx], dtype=np.float64), nan=0.0)

    by_code: dict[int, list[tuple[float, float, float]]] = {}
    for a in arrows:
        sx, sy = float(a["src_wx"]), float(a["src_wy"])
        tx, ty = float(a["tip_wx"]), float(a["tip_wy"])
        zu = float(a["z_union"])
        if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(tx) and math.isfinite(ty) and math.isfinite(zu)):
            continue
        d_obb = _point_to_obb_dist_ft(sx, sy, kx, ky, kbw, kbh, kba)
        valid = np.flatnonzero(d_obb <= max_obb_dist_ft)
        if not len(valid):
            continue
        d_ctr = np.hypot(kx[valid] - sx, ky[valid] - sy)
        j_min = int(valid[int(np.argmin(d_obb[valid] + 0.05 * d_ctr))])
        ci = int(k_idx[j_min])
        fi = int(a.get("fold", 0))
        cal = cals[fi] if 0 <= fi < len(cals) else DEFAULT_CALIBRATION
        tau_ldr = max(float(cal.get("tau_ldr", 1.0)), 1e-3)
        b_ldr = float(cal.get("b_ldr", 0.0))
        p_cal = float(_sigmoid(zu / tau_ldr + b_ldr))
        by_code.setdefault(ci, []).append((p_cal, float(tx - wx[ci]), float(ty - wy[ci])))

    for ci, hits in by_code.items():
        hits.sort(key=lambda t: -t[0])
        for slot, (pk, dx_k, dy_k) in enumerate(hits[:K]):
            tips_p[ci, slot] = pk
            tips_ft[ci, slot, 0] = dx_k
            tips_ft[ci, slot, 1] = dy_k
        p_ldr[ci] = tips_p[ci, 0]
        aft[ci, 0] = tips_ft[ci, 0, 0]
        aft[ci, 1] = tips_ft[ci, 0, 1]
    return p_ldr, aft, tips_ft, tips_p


def load_arrow_training_items(
    *,
    inputs_dir: Path | None = None,
    meta: pd.DataFrame | None = None,
    dev: torch.device,
) -> tuple[list[dict], list[dict], float]:
    """Load real-map training items for `ArrowNet` (excluding `arrow_benchmark.csv`):
      - `ex_items`: exhaustive real-map crops from `inputs/hand-labels-training/arrow_crops.csv` (`status == 'ok'`).
      - `leg_pos`: legacy real positive arrows (`has_leader == 1`) with finite `(dx_ft, dy_ft)` outside benchmark.
      - `pi_map`: empirical unbiased map leader prevalence from `human_leaders` / `human_leaders_none`."""
    in_root = Path(inputs_dir or config.INPUTS_DIR)
    train_dir = in_root / "hand-labels-training"
    crops_csv = train_dir / "arrow_crops.csv"
    if not crops_csv.is_file():
        raise FileNotFoundError(f"missing {crops_csv}: exhaustive arrow crops are required for ArrowNet training")

    # Parse all metadata first, then extract crops one `(series, sheet)` at a time so only a single sheet's
    # ink + 6-ch InkNet arrays live in RAM (avoids 9+ GB peak RSS across ~60 sheets).
    ex_specs: list[dict] = []
    with crops_csv.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if str(r.get("status", "")).strip() != "ok":
                continue
            ser, sh = str(r["series"]).strip(), str(r["sheet"]).strip()
            wx, wy = float(r["wx"]), float(r["wy"])
            raw_aj = str(r.get("arrows_json", "") or "[]").strip()
            arrs = json.loads(raw_aj) if raw_aj else []
            fov_s = str(r.get("fov_ft", "") or "768.0").strip()
            fold_v = int(grid.ocr_fold_of(np.array([[wx, wy]]))[0])
            ex_specs.append({
                "id": str(r["id"]),
                "series": ser,
                "sheet": sh,
                "wx": wx,
                "wy": wy,
                "fov_ft": float(fov_s) if fov_s else 768.0,
                "fold": fold_v,
                "arrows": [(float(a["tx_ft"]), float(a["ty_ft"]), float(a["sx_ft"]), float(a["sy_ft"])) for a in arrs],
                "exhaustive": True,
            })

    if meta is None:
        meta, _ = data_mod.load_or_build_human_dataset(inputs_dir=in_root)
    is_code_all = meta["is_code"].to_numpy(dtype=np.int64) if "is_code" in meta.columns else np.full(len(meta), -1, dtype=np.int64)
    unb = meta["source"].isin(["human_leaders", "human_leaders_none"]) & (is_code_all != 0) if len(meta) else np.zeros(0, dtype=bool)
    pi_map = float(np.clip((meta.loc[unb, "has_leader"] == 1).mean() if int(unb.sum()) >= 20 else 0.0571, 1e-4, 1.0 - 1e-4))

    leg_specs: list[dict] = []
    if len(meta):
        has_l = meta["has_leader"].to_numpy(dtype=np.int64)
        dx = meta["dx_ft"].to_numpy(dtype=np.float64)
        dy = meta["dy_ft"].to_numpy(dtype=np.float64)
        sub_pos = meta.loc[(has_l == 1) & np.isfinite(dx) & np.isfinite(dy)].reset_index(drop=True)
        for i, r in sub_pos.iterrows():
            ser, sh = str(r["series"]).strip(), str(r["sheet"]).strip()
            wx, wy = float(r["wx"]), float(r["wy"])
            tx_r, ty_r = float(r["dx_ft"]), float(r["dy_ft"])
            tip_wx, tip_wy = wx + tx_r, wy + ty_r
            mid_wx, mid_wy = wx + 0.5 * tx_r, wy + 0.5 * ty_r
            code_fold = int(grid.ocr_fold_of(np.array([[wx, wy]]))[0])
            tip_fold = int(grid.ocr_fold_of(np.array([[tip_wx, tip_wy]]))[0])
            leg_specs.append({
                "id": f"leg_{i}",
                "series": ser,
                "sheet": sh,
                "wx": mid_wx,
                "wy": mid_wy,
                "fov_ft": 768.0,
                "fold": tip_fold,
                "code_fold": code_fold,
                "arrows": [(0.5 * tx_r, 0.5 * ty_r, -0.5 * tx_r, -0.5 * ty_r)],
                "exhaustive": False,
            })

    by_sheet: dict[tuple[str, str], list[dict]] = {}
    for spec in ex_specs:
        by_sheet.setdefault((spec["series"], spec["sheet"]), []).append(spec)
    for spec in leg_specs:
        by_sheet.setdefault((spec["series"], spec["sheet"]), []).append(spec)

    def _extract_arrow_sheet_cached(item: tuple[tuple[str, str], list[dict]]) -> tuple[tuple[str, str], list[dict], bool]:
        (ser, sh), items_sh = item
        ink_u8, _, tr = inknet_mod.load_ink_and_transform(ser, sh)
        l6 = inknet_mod.try_load_cached_ink_layers_6ch(ser, sh, ink_u8.shape)
        if l6 is None:
            del ink_u8, tr
            return (ser, sh), items_sh, False
        for spec in items_sh:
            spec["crop7"] = extract_arrow_crop_7ch(ink_u8, l6, tr, spec["wx"], spec["wy"], out_size=ARROW_RAW_SIZE)
        del ink_u8, l6, tr
        return (ser, sh), items_sh, True

    sheet_groups = list(by_sheet.items())
    arrow_misses: list[tuple[tuple[str, str], list[dict]]] = []
    n_workers = min(4, max(1, len(sheet_groups)))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for ss_key, items_sh, hit in pool.map(_extract_arrow_sheet_cached, sheet_groups):
            if not hit:
                arrow_misses.append((ss_key, items_sh))

    for (ser, sh), items_sh in arrow_misses:
        ink_u8, _, tr = inknet_mod.load_ink_and_transform(ser, sh)
        fpp = inknet_mod.sheet_ft_per_px(tr, ink_u8.shape)
        l6 = inknet_mod.load_or_predict_ink_layers_6ch(ser, sh, ink_u8, fpp, device=str(dev))
        for spec in items_sh:
            spec["crop7"] = extract_arrow_crop_7ch(ink_u8, l6, tr, spec["wx"], spec["wy"], out_size=ARROW_RAW_SIZE)
        del ink_u8, l6, tr

    return ex_specs, leg_specs, pi_map


def _prep_arrow_batch_cpu(items: list[dict], rng: np.random.Generator):
    """Build raw uint8 stack, affine warp parameters, and dense heatmap targets 100% on CPU (zero GPU sync!)."""
    B = len(items)
    raw_np = np.stack([it["crop7"] for it in items], axis=0)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=B).astype(np.float32)
    scl = rng.uniform(0.86, 1.14, size=B).astype(np.float32)
    fx = rng.choice([-1.0, 1.0], size=B).astype(np.float32)
    shx = rng.uniform(-100.0, 100.0, size=B).astype(np.float32)
    shy = rng.uniform(-100.0, 100.0, size=B).astype(np.float32)

    half_out = (ARROW_IN_SIZE * 0.5) * ARROW_FT_PER_PX
    cell_ft = ARROW_HM_STRIDE * ARROW_FT_PER_PX
    lin_h = np.linspace(-half_out + 0.5 * cell_ft, half_out - 0.5 * cell_ft, ARROW_HM_SIZE, dtype=np.float32)
    hy_np, hx_np = np.meshgrid(-lin_h, lin_h, indexing="ij")

    cos_np = np.cos(ang)[:, None, None]
    sin_np = np.sin(ang)[:, None, None]
    ux_h = (hx_np[None, :, :] * fx[:, None, None]) / scl[:, None, None]
    uy_h = hy_np[None, :, :] / scl[:, None, None]
    px_h_np = ux_h * cos_np + uy_h * sin_np + shx[:, None, None]
    py_h_np = -ux_h * sin_np + uy_h * cos_np + shy[:, None, None]

    y_loc_np = np.zeros((B, ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=np.float32)
    y_cls_np = np.zeros((B, ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=np.float32)
    loc_m_np = np.zeros((B, ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=np.float32)
    cls_m_np = np.zeros((B, ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=np.float32)
    t_src_np = np.zeros((B, 2, ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=np.float32)
    src_w_np = np.zeros((B, ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=np.float32)

    for b, it in enumerate(items):
        half_box = 0.5 * float(it["fov_ft"])
        c_b, s_b, sc_b, fx_b, sx_b, sy_b = float(cos_np[b, 0, 0]), float(sin_np[b, 0, 0]), float(scl[b]), float(fx[b]), float(shx[b]), float(shy[b])
        if it["exhaustive"]:
            in_b = ((np.abs(px_h_np[b]) <= half_box) & (np.abs(py_h_np[b]) <= half_box)).astype(np.float32)
            lm_b = in_b.copy()
            cm_b = in_b.copy()
        else:
            lm_b = np.zeros((ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=np.float32)
            cm_b = np.zeros((ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=np.float32)

        yl_b = y_loc_np[b]
        yc_b = y_cls_np[b]
        ign_b = np.zeros((ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=bool)
        edge_ign_b = np.zeros((ARROW_HM_SIZE, ARROW_HM_SIZE), dtype=bool)
        ts_b = t_src_np[b]
        sw_b = src_w_np[b]

        for tx0, ty0, ox0, oy0 in it["arrows"]:
            rtx, rty = tx0 - sx_b, ty0 - sy_b
            tx_o = sc_b * (rtx * c_b - rty * s_b) * fx_b
            ty_o = sc_b * (rtx * s_b + rty * c_b)
            rox, roy = ox0 - sx_b, oy0 - sy_b
            ox_o = sc_b * (rox * c_b - roy * s_b) * fx_b
            oy_o = sc_b * (rox * s_b + roy * c_b)
            d2 = (hx_np - tx_o) ** 2 + (hy_np - ty_o) ** 2
            if abs(tx_o) > half_out - 12.0 or abs(ty_o) > half_out - 12.0:
                if abs(tx_o) <= half_out + 36.0 and abs(ty_o) <= half_out + 36.0:
                    edge_ign_b |= d2 <= (36.0 ** 2)
                continue
            g_k = np.exp(-d2 / (2.0 * ARROW_TIP_SIGMA_FT * ARROW_TIP_SIGMA_FT)).astype(np.float32)
            pk_i = int(np.argmin(d2))
            g_k.ravel()[pk_i] = 1.0
            better = g_k > yl_b
            np.maximum(yl_b, g_k, out=yl_b)

            pos_d = d2 <= (18.0 ** 2)
            yc_b[pos_d] = 1.0
            ign_b |= (d2 > (18.0 ** 2)) & (d2 <= (36.0 ** 2))

            if it["exhaustive"]:
                lm_b.ravel()[pk_i] = 1.0
                cm_b[pos_d] = 1.0
            else:
                np.maximum(lm_b, (d2 <= 36.0 ** 2).astype(np.float32), out=lm_b)
                np.maximum(cm_b, pos_d.astype(np.float32), out=cm_b)
            if abs(ox_o) <= half_out - 12.0 and abs(oy_o) <= half_out - 12.0:
                in_src = (d2 <= 24.0 ** 2) & better
                if in_src.any():
                    ts_b[0, in_src] = (ox_o - hx_np[in_src]) / ARROW_SRC_SCALE_FT
                    ts_b[1, in_src] = (oy_o - hy_np[in_src]) / ARROW_SRC_SCALE_FT
                    sw_b[in_src] = np.maximum(g_k[in_src], 0.25)

        lm_b[edge_ign_b & (yl_b < 0.999)] = 0.0
        cm_b[(ign_b | edge_ign_b) & (yc_b < 0.5)] = 0.0
        loc_m_np[b] = lm_b
        cls_m_np[b] = cm_b
    return raw_np, ang, scl, fx, shx, shy, y_loc_np, loc_m_np, y_cls_np, cls_m_np, t_src_np, src_w_np


def _upload_and_warp_arrow_batch(
    prep_tuple,
    dev: torch.device,
    *,
    grid_ox_oy: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    raw_np, ang, scl, fx, shx, shy, y_loc_np, loc_m_np, y_cls_np, cls_m_np, t_src_np, src_w_np = prep_tuple
    B = len(ang)
    x_raw = torch.from_numpy(raw_np).to(dev).to(torch.float32).mul_(1.0 / 255.0)
    half_out = (ARROW_IN_SIZE * 0.5) * ARROW_FT_PER_PX
    if grid_ox_oy is None:
        lin_o = torch.linspace(-half_out + 0.5 * ARROW_FT_PER_PX, half_out - 0.5 * ARROW_FT_PER_PX, ARROW_IN_SIZE, device=dev)
        oy_ft, ox_ft = torch.meshgrid(-lin_o, lin_o, indexing="ij")
    else:
        ox_ft, oy_ft = grid_ox_oy
    cos_t = torch.from_numpy(np.cos(ang)).to(dev).view(B, 1, 1)
    sin_t = torch.from_numpy(np.sin(ang)).to(dev).view(B, 1, 1)
    scl_t = torch.from_numpy(scl).to(dev).view(B, 1, 1)
    fx_t = torch.from_numpy(fx).to(dev).view(B, 1, 1)
    shx_t = torch.from_numpy(shx).to(dev).view(B, 1, 1)
    shy_t = torch.from_numpy(shy).to(dev).view(B, 1, 1)

    ux = (ox_ft.unsqueeze(0) * fx_t) / scl_t
    uy = oy_ft.unsqueeze(0) / scl_t
    px_ft = ux * cos_t + uy * sin_t + shx_t
    py_ft = -ux * sin_t + uy * cos_t + shy_t
    half_raw = (x_raw.shape[-1] * 0.5) * ARROW_FT_PER_PX
    x = F.grid_sample(x_raw, torch.stack([px_ft / half_raw, -py_ft / half_raw], dim=-1), mode="bilinear", padding_mode="zeros", align_corners=False)

    gamma = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.78, 1.30)
    gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.85, 1.15)
    x = torch.where(x > 0.0, (x.clamp(1e-4, 1.0).pow(gamma) * gain).clamp(0.0, 1.0), x)
    drop_arr = (torch.rand((B, 1, 1, 1), device=dev) < 0.15).float()
    dim_arr = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.15, 0.65)
    scale_arr = 1.0 - drop_arr * (1.0 - dim_arr)
    x = torch.cat([x[:, :5], x[:, 5:7] * scale_arr], dim=1)
    return (
        x,
        torch.from_numpy(y_loc_np).to(dev),
        torch.from_numpy(loc_m_np).to(dev),
        torch.from_numpy(y_cls_np).to(dev),
        torch.from_numpy(cls_m_np).to(dev),
        torch.from_numpy(t_src_np).to(dev),
        torch.from_numpy(src_w_np).to(dev),
    )


def _sample_arrow_batch(items: list[dict], rng: np.random.Generator, dev: torch.device):
    return _upload_and_warp_arrow_batch(_prep_arrow_batch_cpu(items, rng), dev)


def _train_one_arrow_fold(
    arrow: ArrowNet,
    ex_items: list[dict],
    leg_pos: list[dict],
    val_fold: int,
    *,
    dev: torch.device,
    steps: int = DEFAULT_ARROW_STEPS,
    rng: np.random.Generator,
    use_fp16: bool | None = None,
) -> None:
    """Train one unconditioned `ArrowNet` fold on real crops (`6 ex_pos + 6 ex_neg + 4 leg_pos`)
    with overlapped CPU prefetching, CosineAnnealingLR + EMA, and FP16-compute + FP32-master
    mixed precision on MPS (with dynamic loss scaling and FP32 loss/EMA)."""
    import queue
    import threading

    ex_pos = [it for it in ex_items if int(it["fold"]) != val_fold and len(it["arrows"]) > 0]
    ex_neg = [it for it in ex_items if int(it["fold"]) != val_fold and len(it["arrows"]) == 0]
    lp_tr = [it for it in leg_pos if val_fold not in (int(it["fold"]), int(it.get("code_fold", it["fold"])))]
    if not (ex_pos and ex_neg):
        raise RuntimeError(f"insufficient exhaustive arrow training crops for fold f{val_fold} (pos={len(ex_pos)}, neg={len(ex_neg)})")

    fp16_mps = (dev.type == "mps") if use_fp16 is None else bool(use_fp16)
    ema = {k: v.detach().float().clone() for k, v in arrow.state_dict().items()}
    ema_fkeys = [k for k, v in ema.items() if v.is_floating_point()]
    ema_nfkeys = [k for k, v in ema.items() if not v.is_floating_point()]
    ema_floats = [ema[k] for k in ema_fkeys]

    if fp16_mps:
        arrow.half()
        named_p16 = list(arrow.named_parameters())
        p16_list = [p for _, p in named_p16]
        master_by_name = {n: p.detach().float().clone().requires_grad_(True) for n, p in named_p16}
        master_params = [master_by_name[n] for n, _ in named_p16]
        opt = torch.optim.AdamW(master_params, lr=1.3e-3, weight_decay=4e-4, foreach=True)
    else:
        p16_list = []
        master_by_name = {}
        master_params = []
        opt = torch.optim.AdamW(arrow.parameters(), lr=1.3e-3, weight_decay=4e-4, foreach=True)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=3e-5)
    half_out = (ARROW_IN_SIZE * 0.5) * ARROW_FT_PER_PX
    lin_o = torch.linspace(-half_out + 0.5 * ARROW_FT_PER_PX, half_out - 0.5 * ARROW_FT_PER_PX, ARROW_IN_SIZE, device=dev)
    oy_ft, ox_ft = torch.meshgrid(-lin_o, lin_o, indexing="ij")

    def _make_one():
        batch_items = [ex_pos[int(i)] for i in rng.integers(len(ex_pos), size=6)] + [ex_neg[int(i)] for i in rng.integers(len(ex_neg), size=6)]
        if lp_tr:
            batch_items += [lp_tr[int(i)] for i in rng.integers(len(lp_tr), size=4)]
        else:
            batch_items += [ex_pos[int(i)] for i in rng.integers(len(ex_pos), size=4)]
        return _prep_arrow_batch_cpu(batch_items, rng)

    q: queue.Queue = queue.Queue(maxsize=4)
    stop_ev = threading.Event()
    worker_err: list[BaseException] = []

    def _producer() -> None:
        try:
            for _ in range(steps):
                if stop_ev.is_set():
                    break
                item = _make_one()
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

    prod = threading.Thread(target=_producer, daemon=True)
    prod.start()
    arrow.train()
    loss_scale = 256.0
    good_steps = 0
    ema_step = 0
    try:
        for step in range(steps):
            prep = q.get()
            if prep is None:
                if worker_err:
                    raise worker_err[0]
                break
            x, y_loc, loc_m, y_cls, cls_m, t_src, src_w = _upload_and_warp_arrow_batch(
                prep, dev, grid_ox_oy=(ox_ft, oy_ft),
            )
            if fp16_mps:
                out = arrow(x.half()).float()
            else:
                out = arrow(x)
            l_loc = centernet_focal_loss(out[:, 0], y_loc, loc_m)
            l_cls = disk_focal_bce(out[:, 1], y_cls, cls_m)
            w_sum = src_w.sum().clamp_min(1.0)
            l_src = (F.smooth_l1_loss(out[:, 2:4], t_src, reduction="none", beta=0.10) * src_w.unsqueeze(1)).sum() / (2.0 * w_sum)
            loss = l_loc + l_cls + 3.0 * l_src
            if fp16_mps:
                arrow.zero_grad(set_to_none=True)
                (loss * loss_scale).backward()
                inv_scale = 1.0 / loss_scale
                with torch.no_grad():
                    for pm, p16 in zip(master_params, p16_list):
                        pm.grad = p16.grad.float().mul_(inv_scale) if p16.grad is not None else None
                    total_norm = torch.nn.utils.clip_grad_norm_(master_params, 2.0)
                    if torch.isfinite(total_norm).item():
                        opt.step()
                        sched.step()
                        for pm, p16 in zip(master_params, p16_list):
                            p16.copy_(pm)
                        good_steps += 1
                        if good_steps >= 200:
                            loss_scale = min(4096.0, loss_scale * 2.0)
                            good_steps = 0
                        d = min(0.992, (1.0 + ema_step) / (10.0 + ema_step))
                        ema_step += 1
                        sd = arrow.state_dict()
                        if ema_floats:
                            src_floats = [master_by_name[k].detach() if k in master_by_name else sd[k].detach().float() for k in ema_fkeys]
                            torch._foreach_lerp_(ema_floats, src_floats, 1.0 - d)
                        for k in ema_nfkeys:
                            ema[k].copy_(sd[k].detach())
                    else:
                        loss_scale = max(1.0, loss_scale * 0.5)
                        good_steps = 0
            else:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(arrow.parameters(), 2.0)
                opt.step()
                sched.step()
                d = min(0.992, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    sd = arrow.state_dict()
                    if ema_floats:
                        torch._foreach_lerp_(ema_floats, [sd[k].detach() for k in ema_fkeys], 1.0 - d)
                    for k in ema_nfkeys:
                        ema[k].copy_(sd[k].detach())
    finally:
        stop_ev.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        prod.join(timeout=2.0)
        if fp16_mps:
            arrow.float()
    arrow.load_state_dict(ema)
    arrow.eval()


@torch.no_grad()
def eval_oof_arrow_fold(
    arrow: ArrowNet,
    val_ex: list[dict],
    dev: torch.device,
    *,
    n_tta: int = DEFAULT_ARROW_TTA,
) -> tuple[np.ndarray, np.ndarray, list[float], list[float], dict[str, int]]:
    """Evaluate one held-out `ArrowNet` fold on its held-out exhaustive crops for conditional
    candidate-peak Bayes Platt calibration (on assigned candidate peaks at production `loc_thr=-4.0`)."""
    arrow.eval()
    zs: list[float] = []
    ys: list[float] = []
    tip_errs: list[float] = []
    src_errs: list[float] = []
    counts = {"gt_total": 0, "gt_matched": 0, "neg_codes": 0, "neg_cand": 0}
    half_in = (ARROW_IN_SIZE * 0.5) * ARROW_FT_PER_PX
    if not val_ex:
        return np.asarray(zs, dtype=np.float64), np.asarray(ys, dtype=np.float64), tip_errs, src_errs, counts
    crops_in = []
    for it in val_ex:
        c7 = it["crop7"]
        off = (c7.shape[-1] - ARROW_IN_SIZE) // 2
        crops_in.append(c7[:, off : off + ARROW_IN_SIZE, off : off + ARROW_IN_SIZE])
    m_dtype = next((p.dtype for p in arrow.parameters()), torch.float32)
    outs_all: list[np.ndarray] = []
    for s_i in range(0, len(crops_in), 16):
        xb = torch.from_numpy(np.stack(crops_in[s_i : s_i + 16], axis=0)).to(dev).to(m_dtype).mul_(1.0 / 255.0)
        outs_all.append(arrow.forward_tta(xb, n_tta=n_tta).float().cpu().numpy())
    outs_cat = np.concatenate(outs_all, axis=0)
    for idx_it, it in enumerate(val_ex):
        crop_in = crops_in[idx_it]
        out = outs_cat[idx_it]
        half_box = 0.5 * float(it["fov_ft"])
        preds = [
            p for p in _decode_heatmap_peaks(out, -half_in, half_in, loc_thr=-4.0)
            if abs(p["tip_wx"]) <= half_box and abs(p["tip_wy"]) <= half_box
        ]
        gt_in = [(gx, gy, gsx, gsy) for gx, gy, gsx, gsy in it["arrows"] if abs(gx) <= half_box and abs(gy) <= half_box]
        counts["gt_total"] += len(gt_in)

        code_pts = _find_code_clusters_in_box(crop_in[1], half_box)
        gt_owner_idx: set[int] = set()
        for gx, gy, gsx, gsy in gt_in:
            dists = [math.hypot(cx - gsx, cy - gsy) for cx, cy in code_pts]
            if dists and min(dists) <= 65.0:
                gt_owner_idx.add(int(np.argmin(dists)))
            else:
                gt_owner_idx.add(len(code_pts))
                code_pts.append((gsx, gsy))
        counts["neg_codes"] += max(0, len(code_pts) - len(gt_owner_idx))

        # One-to-one matching verifying BOTH tip accuracy (`<= 50 ft`) AND owner proximity (`<= 75 ft`)!
        pairs = sorted(
            (math.hypot(preds[pi]["tip_wx"] - gx, preds[pi]["tip_wy"] - gy), gi, pi)
            for gi, (gx, gy, gsx, gsy) in enumerate(gt_in)
            for pi in range(len(preds))
            if math.hypot(preds[pi]["src_wx"] - gsx, preds[pi]["src_wy"] - gsy) <= 75.0
        )
        used_gt: set[int] = set()
        used_p: set[int] = set()
        for d_tip, gi, pi in pairs:
            if d_tip > 50.0:
                break
            if gi in used_gt or pi in used_p:
                continue
            used_gt.add(gi)
            used_p.add(pi)
            zs.append(float(preds[pi]["z_union"]))
            ys.append(1.0)
            counts["gt_matched"] += 1
            tip_errs.append(d_tip)
            src_errs.append(math.hypot(preds[pi]["src_wx"] - gt_in[gi][2], preds[pi]["src_wy"] - gt_in[gi][3]))

        # Unmatched predicted peaks assigned to any code cluster (even a positive code!) are FP candidates (`y = 0.0`)
        for pi, p in enumerate(preds):
            if pi in used_p or not code_pts:
                continue
            dists = [math.hypot(cx - p["src_wx"], cy - p["src_wy"]) for cx, cy in code_pts]
            if min(dists) <= 75.0:
                zs.append(float(p["z_union"]))
                ys.append(0.0)
                counts["neg_cand"] += 1
    return np.asarray(zs, dtype=np.float64), np.asarray(ys, dtype=np.float64), tip_errs, src_errs, counts
