"""End-to-end inference (`ZoneSpotter` + `ArrowNet`) over `InkNet` layers.

Reads held-out 4-fold checkpoints from `data/zonereader/codenet/` and writes both
`prints/prints.parquet` and `codenet/scores.npz` atomically in one pass (`spot_series`).
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import logging
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sfzmaps import gpu
from sfzmaps.find import device as find_device
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import grid, labels, lots as lots_mod, paths, runs
from sfzmaps.zonereader.codenet import inknet as inknet_mod
from sfzmaps.zonereader.codenet.arrow import (
    ARROW_ARCH,
    ARROW_IN_CH,
    ARROW_MAX_TIPS,
    ARROW_WIDTH,
    ArrowNet,
    assign_arrows_to_codes,
    predict_sheet_arrows,
)
from sfzmaps.zonereader.codenet.calibration import DEFAULT_CALIBRATION, _sigmoid
from sfzmaps.zonereader.codenet.infer import (
    EraTrie,
    build_era_trie,
    deduplicate_scores,
    era_code_vocabulary,
    marginalize_trie_beam,
)
from sfzmaps.zonereader.codenet.model import ATTN_VOCAB_SIZE, obb_overlap
from sfzmaps.zonereader.codenet.spotter_model import (
    DEFAULT_WIDTH,
    DENSE_FT_PER_PX,
    DENSE_OUT_CH,
    DENSE_STRIDE,
    DETECT_FT_PER_PX,
    HALO_FT,
    INFER_OVERLAP_PX,
    INFER_TILE_PX,
    MAX_PARCEL_DIST_FT,
    ROI_H,
    ROI_W,
    SPOTTER_ARCH,
    SPOTTER_IN_CH,
    ZoneSpotter,
    _box_touches_fold,
    _roi_framing_scalar,
    extract_proposals,
    smooth_swap_wh,
)

log = logging.getLogger(__name__)


def _build_warp_maps_3ft(
    tr: SheetTransform,
    minx: float,
    maxy: float,
    W: int,
    H: int,
    step_c: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute separable float32 piecewise-bilinear `(map_x, map_y)` arrays of shape `(H, W)` at `3.0 ft/px`."""
    cx = np.arange(0, W, step_c, dtype=np.float64)
    if cx[-1] != W - 1:
        cx = np.append(cx, W - 1.0)
    cy = np.arange(0, H, step_c, dtype=np.float64)
    if cy[-1] != H - 1:
        cy = np.append(cy, H - 1.0)
    gxx, gyy = np.meshgrid(minx + (cx + 0.5) * DETECT_FT_PER_PX, maxy - (cy + 0.5) * DETECT_FT_PER_PX)
    ppts = np.asarray(tr.to_pixel(np.column_stack([gxx.ravel(), gyy.ravel()])), dtype=np.float32).reshape(len(cy), len(cx), 2)
    bad = (~np.isfinite(ppts[..., 0])) | (~np.isfinite(ppts[..., 1]))
    if bad.any():
        ppts[bad] = -1000.0
    xs_f = np.arange(W, dtype=np.float32)
    ys_f = np.arange(H, dtype=np.float32)
    cx32 = cx.astype(np.float32)
    cy32 = cy.astype(np.float32)
    ix = np.clip(np.searchsorted(cx, xs_f, side="right") - 1, 0, len(cx) - 2)
    iy = np.clip(np.searchsorted(cy, ys_f, side="right") - 1, 0, len(cy) - 2)
    tx = (xs_f - cx32[ix]) / np.maximum(cx32[ix + 1] - cx32[ix], 1e-9)
    ty = (ys_f - cy32[iy]) / np.maximum(cy32[iy + 1] - cy32[iy], 1e-9)
    # Separable horizontal interpolation first: (len(cy), W, 2) -> 16x smaller than full-sheet float64 buffers
    px_row = ppts[:, ix] * (1.0 - tx)[None, :, None] + ppts[:, ix + 1] * tx[None, :, None]
    bad_row = (ppts[:, ix, 0] < -500.0) | (ppts[:, ix + 1, 0] < -500.0)
    wy0 = (1.0 - ty)[:, None]
    wy1 = ty[:, None]
    mx = (px_row[iy, :, 0] * wy0 + px_row[iy + 1, :, 0] * wy1).astype(np.float32)
    my = (px_row[iy, :, 1] * wy0 + px_row[iy + 1, :, 1] * wy1).astype(np.float32)
    invalid = bad_row[iy] | bad_row[iy + 1]
    if invalid.any():
        mx[invalid] = -1000.0
        my[invalid] = -1000.0
    return mx, my


def _warp_sheet_3ft(
    tr: SheetTransform,
    src_u8: np.ndarray,
    minx: float,
    maxy: float,
    W: int,
    H: int,
    step_c: int = 16,
) -> np.ndarray:
    """Fast piecewise-bilinear north-up warp of a full sheet `(H_s, W_s[, C])` uint8 onto `(H, W[, C])` at `3.0 ft/px`."""
    mx, my = _build_warp_maps_3ft(tr, minx, maxy, W, H, step_c=step_c)
    if src_u8.ndim == 3 and src_u8.shape[2] == 7:
        out = np.empty((H, W, 7), dtype=src_u8.dtype)
        out[..., 0] = cv2.remap(src_u8[..., 0], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[..., 1:4] = cv2.remap(src_u8[..., 1:4], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out[..., 4:7] = cv2.remap(src_u8[..., 4:7], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out
    return cv2.remap(src_u8, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _warp_sheet_7ch_3ft(
    tr: SheetTransform,
    ink_u8: np.ndarray,
    layers6_u8: np.ndarray,
    minx: float,
    maxy: float,
    W: int,
    H: int,
    step_c: int = 16,
) -> np.ndarray:
    """Warp `(ink_u8, layers6_u8)` directly into `(H, W, 7)` uint8 without concatenating a 7-ch source copy."""
    mx, my = _build_warp_maps_3ft(tr, minx, maxy, W, H, step_c=step_c)
    out = np.empty((H, W, 7), dtype=np.uint8)
    out[..., 0] = cv2.remap(ink_u8, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[..., 1:4] = cv2.remap(layers6_u8[..., :3], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out[..., 4:7] = cv2.remap(layers6_u8[..., 3:6], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out


_DENSE_SUBMODULES = (
    "stem", "e1", "e2", "e3", "e4", "bot", "d4", "d3", "d2", "d1",
    "seg_head", "geom_head", "ori_head",
)


def _dense_dtype(net: torch.nn.Module) -> torch.dtype:
    stem = getattr(net, "stem", None)
    if stem is not None:
        for p in stem.parameters():
            return p.dtype
    for p in net.parameters():
        return p.dtype
    return torch.float32


def _rec_dtype(net: torch.nn.Module) -> torch.dtype:
    rec = getattr(net, "rec_stem_x", None)
    if rec is not None:
        for p in rec.parameters():
            return p.dtype
    for p in net.parameters():
        return p.dtype
    return torch.float32


def load_spotter_models(
    model_dir: Path | None = None,
    device: torch.device | None = None,
    *,
    half_dense: bool = False,
) -> list[tuple[ZoneSpotter, ArrowNet, dict[str, float]]]:
    d = Path(model_dir or paths.CODENET_MODEL_DIR)
    dev = device or torch.device(find_device.default_device())
    out: list[tuple[ZoneSpotter, ArrowNet, dict[str, float]]] = []
    for f in paths.OCR_FOLDS:
        ck = torch.load(d / f"codenet_{f}.pt", map_location="cpu", weights_only=False)
        ck_arch = ck.get("arch")
        if ck_arch != SPOTTER_ARCH:
            raise ValueError(
                f"Checkpoint {d / f'codenet_{f}.pt'} has arch={ck_arch!r}, expected {SPOTTER_ARCH!r}; "
                "retrain with `sfzmaps zonereader codenet-train`"
            )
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
                "retrain with `sfzmaps zonereader codenet-train`"
            )
        an = ArrowNet(in_ch=int(ck.get("arrow_in_ch", ARROW_IN_CH)), width=int(ck.get("arrow_width", ARROW_WIDTH))).to(dev)
        an.load_state_dict(ck["arrow_state"])
        an.eval()
        if half_dense and dev.type == "mps":
            for nm in _DENSE_SUBMODULES:
                getattr(sp, nm).half()
            an = an.half()
        cal = dict(DEFAULT_CALIBRATION)
        if isinstance(ck.get("calibration"), dict):
            cal.update({k: float(v) for k, v in ck["calibration"].items()})
        out.append((sp, an, cal))
    return out


@torch.no_grad()
def _predict_dense_and_features_roi(
    net: ZoneSpotter,
    raw_3ft: np.ndarray,
    device: torch.device,
    tile: int = INFER_TILE_PX,
    overlap: int = INFER_OVERLAP_PX,
    batch_size: int = 8,
    active_mask: np.ndarray | None = None,
    text_3ft: np.ndarray | None = None,
    zbd_3ft: np.ndarray | None = None,
    tta4: bool = True,
    keep_u1_on_device: bool = False,
) -> tuple[np.ndarray, np.ndarray | torch.Tensor, int, int, int, int]:
    """Run tiled stride-2 `ZoneSpotter` (`forward_dense_tta4` by default) accumulating `acc_d`/`acc_u`/`wsum`
    directly on `device` strictly over the active tile bounding box `[y_lo_d:y_hi_d, x_lo_d:x_hi_d]` (zero
    per-batch GPU->CPU syncs!). When `keep_u1_on_device=True`, returns `acc_u` as a device tensor so
    `recognize_proposals_on_features` samples `u1` directly on GPU without copying hundreds of MB to CPU."""
    H0, W0 = raw_3ft.shape
    text_im = raw_3ft if text_3ft is None else text_3ft
    zbd_im = np.zeros_like(raw_3ft) if zbd_3ft is None else zbd_3ft
    pad_h = H0 % DENSE_STRIDE
    pad_w = W0 % DENSE_STRIDE
    if pad_h or pad_w:
        raw_3ft = np.pad(raw_3ft, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        text_im = np.pad(text_im, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        zbd_im = np.pad(zbd_im, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        if active_mask is not None:
            active_mask = np.pad(active_mask, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
    H, W = raw_3ft.shape
    Hd, Wd = H // DENSE_STRIDE, W // DENSE_STRIDE
    tile_d = tile // DENSE_STRIDE
    ov_d = overlap // DENSE_STRIDE
    C_f = net.feat_ch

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
        if (active_mask is None or active_mask[y0 : min(H, y0 + tile), x0 : min(W, x0 + tile)].any())
        and (raw_3ft[y0 : min(H, y0 + tile), x0 : min(W, x0 + tile)].max() > 0 or text_im[y0 : min(H, y0 + tile), x0 : min(W, x0 + tile)].max() > 0)
    ]

    if not active:
        empty_u: np.ndarray | torch.Tensor = (
            torch.empty((C_f, 0, 0), dtype=torch.float32, device=device)
            if keep_u1_on_device
            else np.empty((C_f, 0, 0), dtype=np.float32)
        )
        return np.empty((DENSE_OUT_CH, 0, 0), dtype=np.float32), empty_u, 0, 0, Hd, Wd

    y_lo_d = min(y0 // DENSE_STRIDE for y0, _ in active)
    y_hi_d = min(Hd, max(y0 // DENSE_STRIDE + tile_d for y0, _ in active))
    x_lo_d = min(x0 // DENSE_STRIDE for _, x0 in active)
    x_hi_d = min(Wd, max(x0 // DENSE_STRIDE + tile_d for _, x0 in active))
    rH, rW = y_hi_d - y_lo_d, x_hi_d - x_lo_d

    acc_d_t = torch.zeros((DENSE_OUT_CH, rH, rW), dtype=torch.float32, device=device)
    acc_u_t = torch.zeros((C_f, rH, rW), dtype=torch.float32, device=device)
    wsum_t = torch.zeros((rH, rW), dtype=torch.float32, device=device)

    wy = np.ones(tile_d, dtype=np.float32)
    wx = np.ones(tile_d, dtype=np.float32)
    ramp = np.linspace(0.05, 1.0, max(ov_d, 1), dtype=np.float32)
    wy[:ov_d] = ramp; wy[-ov_d:] = ramp[::-1]
    wx[:ov_d] = ramp; wx[-ov_d:] = ramp[::-1]
    win_t = torch.from_numpy(np.outer(wy, wx)).to(device=device, dtype=torch.float32)

    m_dtype = _dense_dtype(net)

    for s_i in range(0, len(active), batch_size):
        chunk = active[s_i : s_i + batch_size]
        B = len(chunk)
        batch_u8 = np.zeros((B, SPOTTER_IN_CH, tile, tile), dtype=np.uint8)
        for bi, (y0, x0) in enumerate(chunk):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            batch_u8[bi, 0, : y1 - y0, : x1 - x0] = raw_3ft[y0:y1, x0:x1]
            batch_u8[bi, 1, : y1 - y0, : x1 - x0] = text_im[y0:y1, x0:x1]
            batch_u8[bi, 2, : y1 - y0, : x1 - x0] = zbd_im[y0:y1, x0:x1]
        xb = torch.from_numpy(batch_u8).to(device).to(m_dtype).mul_(1.0 / 255.0)
        d_out, u_out = net.forward_dense_tta4(xb) if tta4 else net.forward_dense(xb)
        d_f = d_out.float() if d_out.dtype != torch.float32 else d_out
        u_f = u_out.float() if u_out.dtype != torch.float32 else u_out
        d_w = d_f * win_t
        u_w = u_f * win_t
        for bi, (y0, x0) in enumerate(chunk):
            yd0 = y0 // DENSE_STRIDE - y_lo_d
            xd0 = x0 // DENSE_STRIDE - x_lo_d
            yd1 = min(rH, yd0 + tile_d)
            xd1 = min(rW, xd0 + tile_d)
            ph, pw = yd1 - yd0, xd1 - xd0
            acc_d_t[:, yd0:yd1, xd0:xd1].add_(d_w[bi, :, :ph, :pw])
            acc_u_t[:, yd0:yd1, xd0:xd1].add_(u_w[bi, :, :ph, :pw])
            wsum_t[yd0:yd1, xd0:xd1].add_(win_t[:ph, :pw])

    m_sub = wsum_t > 1e-6
    inv_sub = torch.where(m_sub, 1.0 / wsum_t.clamp_min(1e-6), torch.zeros_like(wsum_t))
    acc_d_t[0:2] = torch.where(m_sub.unsqueeze(0), acc_d_t[0:2] * inv_sub, acc_d_t.new_full((), -10.0))
    acc_d_t[2:].mul_(inv_sub)
    acc_u_t.mul_(inv_sub)
    acc_d = acc_d_t.cpu().numpy()
    acc_u_out: np.ndarray | torch.Tensor = acc_u_t if keep_u1_on_device else acc_u_t.cpu().numpy()
    return acc_d, acc_u_out, y_lo_d, x_lo_d, Hd, Wd


@torch.no_grad()
def predict_dense_and_features(
    net: ZoneSpotter,
    raw_3ft: np.ndarray,
    device: torch.device,
    tile: int = INFER_TILE_PX,
    overlap: int = INFER_OVERLAP_PX,
    batch_size: int = 8,
    active_mask: np.ndarray | None = None,
    text_3ft: np.ndarray | None = None,
    zbd_3ft: np.ndarray | None = None,
    tta4: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run tiled stride-2 `ZoneSpotter` (`forward_dense_tta4` by default) on 3-ch `[raw, text_all, zbd]`
    at `3.0 ft/px`, padding odd dims cleanly across all 3 channels so the final row/col is never dropped!"""
    acc_d_roi, acc_u_roi, y_lo_d, x_lo_d, Hd, Wd = _predict_dense_and_features_roi(
        net, raw_3ft, device, tile=tile, overlap=overlap, batch_size=batch_size,
        active_mask=active_mask, text_3ft=text_3ft, zbd_3ft=zbd_3ft, tta4=tta4,
    )
    acc_d = np.zeros((DENSE_OUT_CH, Hd, Wd), dtype=np.float32)
    acc_d[0] = -10.0
    acc_d[1] = -10.0
    acc_u = np.zeros((net.feat_ch, Hd, Wd), dtype=np.float32)
    if acc_d_roi.shape[1] > 0 and acc_d_roi.shape[2] > 0:
        rH, rW = acc_d_roi.shape[1], acc_d_roi.shape[2]
        acc_d[:, y_lo_d : y_lo_d + rH, x_lo_d : x_lo_d + rW] = acc_d_roi
        acc_u[:, y_lo_d : y_lo_d + rH, x_lo_d : x_lo_d + rW] = acc_u_roi
    return acc_d, acc_u


@torch.no_grad()
def recognize_proposals_on_features(
    net: ZoneSpotter,
    cal: dict[str, float],
    u1_np: np.ndarray | torch.Tensor,
    raw_3ft: np.ndarray,
    props: list[dict],
    series: str,
    device: torch.device,
    text_3ft: np.ndarray | None = None,
    trie: EraTrie | None = None,
    u1_offset: tuple[int, int] = (0, 0),
) -> list[dict]:
    """Run single-pass batched proportional 3-ch `RoIRotate` (`[raw, text_all, mask]`) + `encode_rois` +
    Trie beam & free greedy decoding directly at each proposal's learned `360°` upright `angle_deg`."""
    if not props:
        return []
    era_trie = trie if trie is not None else build_era_trie(series)
    tau_seq = max(float(cal.get("tau_seq", 1.0)), 1e-3)
    w_det = float(cal.get("w_det", 0.5))
    w_code = float(cal.get("w_code", 0.5))
    w_llr = float(cal.get("w_llr", 0.5))
    w_lltok = float(cal.get("w_lltok", 1.0))
    w_pseq = float(cal.get("w_pseq", 1.0))
    b_code = float(cal.get("b_code", 0.0))

    text_im = raw_3ft if text_3ft is None else text_3ft
    H, W = raw_3ft.shape
    y_off_d, x_off_d = int(u1_offset[0]), int(u1_offset[1])
    u1_on_dev = isinstance(u1_np, torch.Tensor)
    Hd_u, Wd_u = int(u1_np.shape[1]), int(u1_np.shape[2])
    N = len(props)
    best_pc = np.zeros(N, dtype=np.float64)
    best_cs: list[list[str]] = [[""] * 3 for _ in range(N)]
    best_ps: list[list[float]] = [[0.0] * 3 for _ in range(N)]
    refined_a = np.zeros(N, dtype=np.float64)
    refined_w = np.zeros(N, dtype=np.float64)
    refined_h = np.zeros(N, dtype=np.float64)

    xs_px_c = torch.linspace(-0.5 * (ROI_W - 1), 0.5 * (ROI_W - 1), ROI_W, dtype=torch.float32)
    ys_px_c = torch.linspace(-0.5 * (ROI_H - 1), 0.5 * (ROI_H - 1), ROI_H, dtype=torch.float32)
    gy_px_c, gx_px_c = torch.meshgrid(ys_px_c, xs_px_c, indexing="ij")
    m_dtype = _rec_dtype(net)
    can_share_kv = type(net) is ZoneSpotter
    u1_dev_4d = u1_np.to(device=device, dtype=torch.float32).unsqueeze(0) if u1_on_dev else None
    u_roi_w_px = float(Wd_u * DENSE_STRIDE)
    u_roi_h_px = float(Hd_u * DENSE_STRIDE)
    x_off_px = float(x_off_d * DENSE_STRIDE)
    y_off_px = float(y_off_d * DENSE_STRIDE)

    def _crop_roi_cpu(p: dict, ang_deg: float, w_ft: float, h_ft: float) -> tuple[torch.Tensor, torch.Tensor]:
        bw, bh, su, sv, _, _, taper = _roi_framing_scalar(w_ft, h_ft)
        rad_d = int(math.ceil(0.5 * math.hypot((ROI_W - 1) / su, (ROI_H - 1) / sv) / DENSE_FT_PER_PX)) + 3
        cx, cy = float(p["cx_px"]), float(p["cy_px"])
        u_ft = gx_px_c / su
        v_ft = gy_px_c / sv
        rad = math.radians(ang_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        dcol_px = (u_ft * ca - v_ft * sa) / DETECT_FT_PER_PX
        drow_px = (u_ft * sa + v_ft * ca) / DETECT_FT_PER_PX
        du = (u_ft.abs() - 0.5 * bw).clamp_min(0.0)
        dv = (v_ft.abs() - 0.5 * bh).clamp_min(0.0)
        mask = (1.0 - torch.hypot(du, dv) / float(taper)).clamp(0.0, 1.0).view(1, 1, ROI_H, ROI_W)

        xd0_g = max(x_off_d, int(math.floor(cx / DENSE_STRIDE)) - rad_d)
        xd1_g = min(x_off_d + Wd_u, int(math.ceil(cx / DENSE_STRIDE)) + rad_d + 1)
        yd0_g = max(y_off_d, int(math.floor(cy / DENSE_STRIDE)) - rad_d)
        yd1_g = min(y_off_d + Hd_u, int(math.ceil(cy / DENSE_STRIDE)) + rad_d + 1)
        if xd1_g <= xd0_g or yd1_g <= yd0_g:
            rx_1 = torch.cat([torch.zeros((1, 2, ROI_H, ROI_W), dtype=torch.float32), mask], dim=1)
            if u1_on_dev:
                g_col_u = (2.0 * ((cx - x_off_px) + dcol_px + 0.5) / u_roi_w_px) - 1.0
                g_row_u = (2.0 * ((cy - y_off_px) + drow_px + 0.5) / u_roi_h_px) - 1.0
                g_uv_u = torch.stack([g_col_u, g_row_u], dim=-1).unsqueeze(0)
                g_uv_half = F.avg_pool2d(g_uv_u.permute(0, 3, 1, 2), kernel_size=2, stride=2).permute(0, 2, 3, 1)
                return rx_1, g_uv_half
            return rx_1, torch.zeros((1, int(u1_np.shape[0]), ROI_H // 2, ROI_W // 2), dtype=torch.float32)

        x0, x1 = xd0_g * DENSE_STRIDE, min(W, xd1_g * DENSE_STRIDE)
        y0, y1 = yd0_g * DENSE_STRIDE, min(H, yd1_g * DENSE_STRIDE)
        tw_px = (xd1_g - xd0_g) * DENSE_STRIDE
        th_px = (yd1_g - yd0_g) * DENSE_STRIDE

        r_sub = raw_3ft[y0:y1, x0:x1]
        t_sub = text_im[y0:y1, x0:x1]
        if r_sub.shape != (th_px, tw_px):
            pair_pad = np.zeros((2, th_px, tw_px), dtype=np.float32)
            pair_pad[0, : r_sub.shape[0], : r_sub.shape[1]] = r_sub.astype(np.float32) * (1.0 / 255.0)
            pair_pad[1, : t_sub.shape[0], : t_sub.shape[1]] = t_sub.astype(np.float32) * (1.0 / 255.0)
            tr_loc = torch.from_numpy(pair_pad).unsqueeze(0)
        else:
            tr_loc = torch.from_numpy(np.stack([r_sub, t_sub], axis=0)).to(torch.float32).mul_(1.0 / 255.0).unsqueeze(0)

        col_px = (cx - x0) + dcol_px
        row_px = (cy - y0) + drow_px
        g_col = (2.0 * (col_px + 0.5) / float(tw_px)) - 1.0
        g_row = (2.0 * (row_px + 0.5) / float(th_px)) - 1.0
        g_uv = torch.stack([g_col, g_row], dim=-1).unsqueeze(0)
        ftr = F.grid_sample(tr_loc, g_uv, mode="bilinear", padding_mode="zeros", align_corners=False)
        rx_1 = torch.cat([ftr, mask], dim=1)
        if u1_on_dev:
            # Return global ROI grid for one batched GPU grid_sample on `u1_dev_4d`
            g_col_u = (2.0 * ((cx - x_off_px) + dcol_px + 0.5) / u_roi_w_px) - 1.0
            g_row_u = (2.0 * ((cy - y_off_px) + drow_px + 0.5) / u_roi_h_px) - 1.0
            g_uv_u = torch.stack([g_col_u, g_row_u], dim=-1).unsqueeze(0)
            g_uv_half = F.avg_pool2d(g_uv_u.permute(0, 3, 1, 2), kernel_size=2, stride=2).permute(0, 2, 3, 1)
            return rx_1, g_uv_half
        u_loc = torch.from_numpy(
            np.ascontiguousarray(u1_np[:, yd0_g - y_off_d : yd1_g - y_off_d, xd0_g - x_off_d : xd1_g - x_off_d])
        ).unsqueeze(0)
        g_uv_half = F.avg_pool2d(g_uv.permute(0, 3, 1, 2), kernel_size=2, stride=2).permute(0, 2, 3, 1)
        fu = F.grid_sample(u_loc, g_uv_half, mode="bilinear", padding_mode="zeros", align_corners=False)
        return rx_1, fu

    def _sample_ru(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        rx_b = torch.cat([p[0] for p in pairs], dim=0).to(device=device, dtype=m_dtype)
        if u1_on_dev:
            assert u1_dev_4d is not None
            g_b = torch.cat([p[1] for p in pairs], dim=0).to(device=device, dtype=torch.float32)
            ru_b = F.grid_sample(
                u1_dev_4d.expand(g_b.shape[0], -1, -1, -1), g_b, mode="bilinear", padding_mode="zeros", align_corners=False
            ).to(dtype=m_dtype)
            return rx_b, ru_b
        ru_b = torch.cat([p[1] for p in pairs], dim=0).to(device=device, dtype=m_dtype)
        return rx_b, ru_b

    for s in range(0, N, 64):
        e = min(N, s + 64)
        # Step 1: Predict learned continuous `360°` residual `Δθ` on the full-res `3.0 ft/px` proposal RoI
        pairs0 = [_crop_roi_cpu(props[pi], float(props[pi]["angle_deg"]), float(props[pi]["w_ft"]), float(props[pi]["h_ft"])) for pi in range(s, e)]
        rx0, ru0 = _sample_ru(pairs0)
        deltas = net.predict_roi_delta_deg(rx0, ru0).float().cpu().numpy()

        # Step 2: Smoothly update `(angle_deg, w_ft, h_ft)` and run ONE final encode + Trie beam + greedy decode
        pairs1 = []
        for j, pi in enumerate(range(s, e)):
            d_deg = float(deltas[j])
            a_fin = float(((float(props[pi]["angle_deg"]) + d_deg + 180.0) % 360.0) - 180.0)
            w_fin, h_fin = smooth_swap_wh(float(props[pi]["w_ft"]), float(props[pi]["h_ft"]), d_deg)
            refined_a[pi] = a_fin
            refined_w[pi] = w_fin
            refined_h[pi] = h_fin
            pairs1.append(_crop_roi_cpu(props[pi], a_fin, w_fin, h_fin))
        rx, ru = _sample_ru(pairs1)
        mem, cz = net.encode_rois(rx, ru)
        cz_np = cz.float().cpu().numpy().astype(np.float64)
        if can_share_kv:
            mem_kvs = net.precompute_mem_kv(mem)
            tf_b = net.decode_beam_trie(mem, era_trie, beam_trie=6, mem_kvs=mem_kvs)
            _, free_lls = net.greedy_decode_mem(mem, mem_kvs=mem_kvs)
        else:
            tf_b = net.decode_beam_trie(mem, era_trie, beam_trie=6)
            _, free_lls = net.greedy_decode_mem(mem)
        for j, pi in enumerate(range(s, e)):
            cz_d = float(cz_np[j])
            cs, ps, lltok_d, llr_d, _ = marginalize_trie_beam(tf_b[j], era_trie, tau_seq=tau_seq, k=3, free_ll=float(free_lls[j]))
            lpseq_d = math.log(max(float(ps[0]), 1e-4))
            best_pc[pi] = float(_sigmoid(w_det * float(props[pi]["det_logit"]) + w_code * cz_d + w_llr * llr_d + w_lltok * lltok_d + w_pseq * lpseq_d + b_code))
            best_cs[pi] = cs
            best_ps[pi] = ps

    out: list[dict] = []
    for i, p in enumerate(props):
        pc_i = float(best_pc[i])
        d = dict(p)
        d["angle_deg"] = float(refined_a[i])
        d["w_ft"] = float(refined_w[i])
        d["h_ft"] = float(refined_h[i])
        d["top_code"] = best_cs[i][0]
        d["top_prob"] = float(pc_i * best_ps[i][0])
        d["top3_code"] = best_cs[i]
        d["top3_prob"] = [float(pc_i * pr) for pr in best_ps[i]]
        d["p_not"] = float(1.0 - pc_i)
        out.append(d)
    return out


def spot_series(
    series: str | None = None,
    model_dir: Path | None = None,
    device: str | None = None,
) -> dict:
    """Run one end-to-end `ZoneSpotter` + sheet-wide `ArrowNet` pass over `series`, writing
    `prints/prints.parquet` and `codenet/scores.npz` atomically."""
    from sfzmaps.zonereader import prints as pr_mod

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

    rad_lot_px = int(math.ceil(MAX_PARCEL_DIST_FT / grid.FT_PER_PX))
    valid_lot_grid = (
        cv2.distanceTransform((lots_.lot < 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= float(rad_lot_px)
    )
    gh, gw = valid_lot_grid.shape

    rows_pr: list[dict] = []
    rows_sc: list[dict] = []
    sheet_arrows: dict[str, list[dict]] = {}

    def _compute_warp_bounds(crop: np.ndarray, tr: SheetTransform) -> tuple[float, float, int, int] | None:
        ys_c, xs_c = np.nonzero(crop)
        if not len(xs_c):
            return None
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
            return None
        minx, maxx = float(w_corners[:, 0].min()) - 60.0, float(w_corners[:, 0].max()) + 60.0
        miny, maxy = float(w_corners[:, 1].min()) - 60.0, float(w_corners[:, 1].max()) + 60.0
        W_3 = int(math.ceil((maxx - minx) / DETECT_FT_PER_PX))
        H_3 = int(math.ceil((maxy - miny) / DETECT_FT_PER_PX))
        if W_3 < 32 or H_3 < 32:
            return None
        return minx, maxy, W_3, H_3

    def _build_active_lot(minx: float, maxy: float, W_3: int, H_3: int) -> np.ndarray:
        wx_v = minx + (np.arange(W_3, dtype=np.float64) + 0.5) * DETECT_FT_PER_PX
        wy_v = maxy - (np.arange(H_3, dtype=np.float64) + 0.5) * DETECT_FT_PER_PX
        ci_v = np.clip(np.floor((wx_v - grid.X0) / grid.FT_PER_PX).astype(np.int64), 0, gw - 1)
        ri_v = np.clip(np.floor((grid.Y1 - wy_v) / grid.FT_PER_PX).astype(np.int64), 0, gh - 1)
        in_b_x = (wx_v >= grid.X0) & (wx_v <= grid.X0 + gw * grid.FT_PER_PX)
        in_b_y = (wy_v >= grid.Y1 - gh * grid.FT_PER_PX) & (wy_v <= grid.Y1)
        active_lot = np.zeros((H_3, W_3), dtype=bool)
        active_lot[np.ix_(in_b_y, in_b_x)] = valid_lot_grid[np.ix_(ri_v[in_b_y], ci_v[in_b_x])]
        return active_lot

    def _prefetch_sheet_cpu(sh: str) -> dict | None:
        """Pure-CPU/IO prefetch of sheet `sh`: loads scan + transform + cached InkNet PNGs and warps to 3 ft/px.
        If InkNet cache misses, returns `(ink_u8, tr, bounds)` so the main thread runs InkNet safely on MPS."""
        ink_u8, crop, tr = inknet_mod.load_ink_and_transform(s, sh)
        bounds = _compute_warp_bounds(crop, tr)
        if bounds is None:
            return None
        minx, maxy, W_3, H_3 = bounds
        h_s, w_s = ink_u8.shape
        l6_cached = inknet_mod.try_load_cached_ink_layers_6ch(s, sh, ink_u8.shape)
        if l6_cached is not None:
            w7 = _warp_sheet_7ch_3ft(tr, ink_u8, l6_cached, minx, maxy, W_3, H_3)
            active_lot = _build_active_lot(minx, maxy, W_3, H_3)
            return {
                "sh": sh, "tr": tr, "h_s": h_s, "w_s": w_s,
                "minx": minx, "maxy": maxy, "W_3": W_3, "H_3": H_3,
                "w7": w7, "active_lot": active_lot,
            }
        return {
            "sh": sh, "tr": tr, "h_s": h_s, "w_s": w_s,
            "minx": minx, "maxy": maxy, "W_3": W_3, "H_3": H_3,
            "ink_u8": ink_u8,
        }

    print(f"ZoneSpotter [{s}] on {dev}: {len(sheets)} sheets", flush=True)
    with gpu.gpu_turn(exclusive=True, device=dev), ThreadPoolExecutor(max_workers=1) as io_pool:
        models = load_spotter_models(model_dir, dev, half_dense=(dev.type == "mps"))
        arrow_models = [m[1] for m in models]
        cals = [m[2] for m in models]
        fut_next: Future | None = io_pool.submit(_prefetch_sheet_cpu, sheets[0]) if sheets else None
        for idx_sh, sh in enumerate(sheets):
            assert fut_next is not None
            prep = fut_next.result()
            fut_next = io_pool.submit(_prefetch_sheet_cpu, sheets[idx_sh + 1]) if (idx_sh + 1 < len(sheets)) else None
            if prep is None:
                continue
            tr = prep["tr"]
            h_s, w_s = prep["h_s"], prep["w_s"]
            minx, maxy, W_3, H_3 = prep["minx"], prep["maxy"], prep["W_3"], prep["H_3"]

            print(f"ZoneSpotter [{s}] {sh} ({w_s}x{h_s}): TTA-4x detection + sheet-wide ArrowNet...", flush=True)
            t_sh = time.perf_counter()
            if "w7" in prep:
                w7 = prep["w7"]
                active_lot = prep["active_lot"]
            else:
                ink_u8 = prep["ink_u8"]
                fpp_sh = inknet_mod.sheet_ft_per_px(tr, ink_u8.shape)
                layers6_u8 = inknet_mod.load_or_predict_ink_layers_6ch(s, sh, ink_u8, fpp_sh, device=str(dev))
                w7 = _warp_sheet_7ch_3ft(tr, ink_u8, layers6_u8, minx, maxy, W_3, H_3)
                active_lot = _build_active_lot(minx, maxy, W_3, H_3)
                del ink_u8, layers6_u8
            w_raw = w7[..., 0]
            w_text = np.maximum(w7[..., 1], w7[..., 2])
            w_zbd = w7[..., 3]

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
                dense_roi, u1_roi, y_lo_d, x_lo_d, _, _ = _predict_dense_and_features_roi(
                    sp_net, w_raw, dev, active_mask=active_f, text_3ft=w_text, zbd_3ft=w_zbd, tta4=True,
                    keep_u1_on_device=(dev.type == "mps"),
                )
                if dense_roi.shape[1] == 0 or dense_roi.shape[2] == 0:
                    del dense_roi, u1_roi
                    continue
                props_f = extract_proposals(dense_roi, prob_thr=float(cal.get("prob_thr", 0.35)))
                if not props_f:
                    del dense_roi, u1_roi
                    continue
                x_off_px = float(x_lo_d * DENSE_STRIDE)
                y_off_px = float(y_lo_d * DENSE_STRIDE)
                cand_props: list[dict] = []
                cand_is_canon: list[bool] = []
                for p in props_f:
                    p["cx_px"] = float(p["cx_px"]) + x_off_px
                    p["cy_px"] = float(p["cy_px"]) + y_off_px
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
                    del dense_roi, u1_roi
                    continue
                scored_f = recognize_proposals_on_features(
                    sp_net, cal, u1_roi, w_raw, cand_props, s, dev,
                    text_3ft=w_text, trie=era_trie, u1_offset=(y_lo_d, x_lo_d),
                )
                del dense_roi, u1_roi
                for rec, is_c in zip(scored_f, cand_is_canon):
                    if is_c:
                        canonical_spotted.append(rec)
                    else:
                        straddle_spotted.append(rec)

            sheet_spotted = list(canonical_spotted)
            for st in straddle_spotted:
                if not any(obb_overlap(st["wx"], st["wy"], st["w_ft"], st["h_ft"], st["angle_deg"], cp["wx"], cp["wy"], cp["w_ft"], cp["h_ft"], cp["angle_deg"])[1] >= 0.25 for cp in canonical_spotted):
                    sheet_spotted.append(st)

            # Sheet-wide ArrowNet 4-way TTA once per sheet (assigned to deduplicated kept code boxes below)
            n_sh = len(sheet_spotted)
            kept_local = [i for i, d in enumerate(sheet_spotted) if d["p_not"] < labels.NON_CODE_CUTOFF]
            if kept_local:
                kept_xy = np.array([[float(sheet_spotted[i]["wx"]), float(sheet_spotted[i]["wy"])] for i in kept_local], dtype=np.float64)
                sheet_arrows[sh] = predict_sheet_arrows(arrow_models, w7, minx, maxy, dev, code_xy=kept_xy)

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
                    })
            n_k = len(kept_local)
            print(f"  -> {sh}: {n_sh} spotted ({n_k} kept, {len(sheet_arrows.get(sh, []))} arrow peaks) in {time.perf_counter()-t_sh:.1f}s", flush=True)
        if dev.type == "mps":
            torch.mps.empty_cache()

    # Atomic write of `prints/prints.parquet` (exact `prints.COLUMNS` schema) AND `codenet/scores.npz` (`allow_pickle=False`!)
    df = pr_mod._frame(pd.DataFrame(rows_pr, columns=pr_mod.COLUMNS))
    N = len(df)
    top_code = np.array([r["top_code"] for r in rows_sc], dtype=str) if N else np.empty(0, dtype="<U1")
    top_prob = np.array([r["top_prob"] for r in rows_sc], dtype=np.float32) if N else np.empty(0, dtype=np.float32)
    top3_code = np.array([r["top3_code"] for r in rows_sc], dtype=str).reshape(N, 3) if N else np.empty((0, 3), dtype="<U1")
    top3_prob = np.array([r["top3_prob"] for r in rows_sc], dtype=np.float32).reshape(N, 3) if N else np.empty((0, 3), dtype=np.float32)
    p_not_raw = np.array([r["p_not"] for r in rows_sc], dtype=np.float32) if N else np.empty(0, dtype=np.float32)
    p_ldr = np.zeros(N, dtype=np.float32)
    arrow_ft = np.zeros((N, 2), dtype=np.float32)
    arrow_tips_ft = np.full((N, ARROW_MAX_TIPS, 2), np.nan, dtype=np.float32)
    arrow_tips_p = np.zeros((N, ARROW_MAX_TIPS), dtype=np.float32)

    p_not = deduplicate_scores(
        df[["x", "y"]].to_numpy(dtype=np.float64) if N else np.empty((0, 2), dtype=np.float64),
        top_code, top_prob, p_not_raw, p_ldr,
        box_w_ft=df["box_w_ft"].to_numpy(dtype=np.float32) if N else None,
        box_h_ft=df["box_h_ft"].to_numpy(dtype=np.float32) if N else None,
        box_angle_deg=df["box_angle_deg"].to_numpy(dtype=np.float32) if N else None,
        sheets=df["sheet"].astype(str).to_numpy() if N else None,
    )
    keep_m = labels.keep_print_mask(df, {"p_not": p_not, "top_code": top_code}, s) if N else np.zeros(0, dtype=bool)
    if N:
        # Assign sheet-wide arrows strictly to final kept, deduplicated `ZoneSpotter` code OBBs (exact tail-to-code invariant!)
        wx_all = df["x"].to_numpy(dtype=np.float64)
        wy_all = df["y"].to_numpy(dtype=np.float64)
        bw_all = df["box_w_ft"].to_numpy(dtype=np.float64)
        bh_all = df["box_h_ft"].to_numpy(dtype=np.float64)
        ba_all = df["box_angle_deg"].to_numpy(dtype=np.float64)
        sh_all = df["sheet"].astype(str).to_numpy()
        for sh_u in pd.unique(sh_all):
            arrs_s = sheet_arrows.get(str(sh_u), [])
            if not arrs_s:
                continue
            idx_s = np.flatnonzero(sh_all == sh_u)
            p_s, a_s, tf_s, tp_s = assign_arrows_to_codes(
                arrs_s, wx_all[idx_s], wy_all[idx_s], bw_all[idx_s], bh_all[idx_s], ba_all[idx_s], cals, keep=keep_m[idx_s],
            )
            p_ldr[idx_s] = p_s
            arrow_ft[idx_s] = a_s
            arrow_tips_ft[idx_s] = tf_s
            arrow_tips_p[idx_s] = tp_s

    by_sheet = {sh: int((df["sheet"] == sh).sum()) for sh in sheets}
    pr_dir = paths.zonereader_dir(s) / "prints"
    part_pr = runs.fresh_folder(pr_dir)
    df.to_parquet(part_pr / "prints.parquet", index=False)
    pr_summary = {
        "series": s, "detector": SPOTTER_ARCH,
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
        "flagged_leaders": int(((p_ldr >= labels.LEADER_PROB_MIN) & keep_m).sum()),
        "flagged_non_codes": int((p_not >= labels.NON_CODE_CUTOFF).sum()),
        "kept_codes": int((p_not < labels.NON_CODE_CUTOFF).sum()),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (part_sc / "summary.json").write_text(json.dumps(sc_summary, indent=1) + "\n")
    runs.replace_folder(part_sc, sc_dir)
    print(f"ZoneSpotter [{s}]: {sc_summary}", flush=True)
    return sc_summary
