"""Decoupled `CodeBoxNet` + `CodeRecognizer` (+ `ArrowNet`) training pipeline:
- `pretrain_box_base`: fast synthetic stride-4 (`12 ft/px`) `CodeBoxNet` pretraining.
- `pretrain_rec_base`: fast synthetic full-res (`3.0 ft/px`) 2D-Attention `CodeRecognizer` pretraining.
- `train_spotter`: 4-fold spatial K-D tree decoupled fine-tuning with FP16-compute + FP32-master
  mixed precision on MPS and nested OOF calibration."""
from __future__ import annotations

import collections
import concurrent.futures
import gc
import json
import logging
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
from sfzmaps.zonereader import grid, paths, runs
from sfzmaps.zonereader.codenet import data as data_mod, glyphbank
from sfzmaps.zonereader.codenet.arrow import (
    ARROW_ARCH,
    ARROW_IN_CH,
    ARROW_WIDTH,
    DEFAULT_ARROW_STEPS,
    ArrowNet,
    _train_one_arrow_fold,
    eval_oof_arrow_fold,
    load_arrow_training_items,
)
from sfzmaps.zonereader.codenet.calibration import (
    DEFAULT_CALIBRATION,
    fit_nested_spotter_calibration,
)
from sfzmaps.zonereader.codenet.infer import (
    EraTrie,
    build_era_trie,
    marginalize_trie_beam,
)
from sfzmaps.zonereader.codenet.model import (
    ATTN_BOS,
    ATTN_EOS,
    ATTN_PAD,
    ATTN_VOCAB_SIZE,
    CHARS,
    MAX_DEC_STEPS,
    SPOTTER_FT_PER_PX,
    decode_tokens,
    encode_text,
    obb_overlap,
)
from sfzmaps.zonereader.codenet.spotter_model import (
    BOX_H_REF_FT,
    BOX_W_REF_FT,
    DEFAULT_BOX_TTA,
    DEFAULT_BOX_WIDTH,
    DEFAULT_REC_DM,
    DEFAULT_REC_HEADS,
    DENSE_FT_PER_PX,
    DENSE_PATCH_PX,
    DENSE_STRIDE,
    DETECT_FT_PER_PX,
    EVAL_WIDE_PATCH_PX,
    OFFSET_SCALE_FT,
    PATCH_PX,
    ROI_H,
    ROI_W,
    SPOTTER_ARCH,
    CodeBoxNet,
    CodeRecognizer,
    _box_touches_fold,
    _oriented_rect_poly,
    extract_proposals,
    roi_ori_bin_centers,
    roi_rotate_crops,
    smooth_swap_wh,
)
from sfzmaps.zonereader.codenet.synth import _SynthSceneGen

log = logging.getLogger(__name__)

DEFAULT_PRETRAIN_STEPS = 600
DEFAULT_STEPS = 1000
DEFAULT_SEED = 42
BOX_SYNTH_VERSION = 23
REC_SYNTH_VERSION = 21
BOX_BASE_PATH = paths.CODENET_MODEL_DIR / "codenet_box_base.pt"
REC_BASE_PATH = paths.CODENET_MODEL_DIR / "codenet_rec_base.pt"


def _roi_ori_loss(ori_logits: torch.Tensor, ori_res: torch.Tensor, target_delta_deg: torch.Tensor) -> torch.Tensor:
    """Soft circular Gaussian cross-entropy over `K=36` continuous bins (`σ = 4.2°`) + sub-bin SmoothL1 residual."""
    if ori_logits.shape[0] == 0:
        return torch.tensor(0.0, device=ori_logits.device)
    ori_logits_f = ori_logits.float()
    ori_res_f = ori_res.float()
    tgt_f = target_delta_deg.float()
    bin_centers = roi_ori_bin_centers(ori_logits_f.device, torch.float32)
    diff = ((tgt_f.unsqueeze(1) - bin_centers.unsqueeze(0) + 180.0) % 360.0) - 180.0
    tgt_p = F.softmax(-0.5 * (diff / 4.2) ** 2, dim=-1)
    loss_ce = -(tgt_p * F.log_softmax(ori_logits_f, dim=-1)).sum(dim=-1).mean()
    near_bi = diff.abs().argmin(dim=-1)
    near_diff = diff.gather(1, near_bi.unsqueeze(1)).squeeze(1)
    pred_res = ori_res_f.gather(1, near_bi.unsqueeze(1)).squeeze(1)
    loss_res = F.smooth_l1_loss(pred_res, near_diff, beta=1.0) / 5.0
    return loss_ce + loss_res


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
    sample_weights: np.ndarray | None = None,
) -> dict:
    """Warp `(B, 3, 448, 448)` single-scale `3.0 ft/px` crops onto 3-ch `(B, 3, PATCH_PX, PATCH_PX)`
    `[raw, text_all, zbd]` with random 360-deg rotation, scale, and shift, generating physical-foot
    stride-invariant dense box targets at `DENSE_STRIDE`."""
    B = len(indices)
    raw = torch.from_numpy(np.asarray(crops[indices], dtype=np.float32) * (1.0 / 255.0)).to(device)
    bw = box_w_ft[indices].astype(np.float32)
    bh = box_h_ft[indices].astype(np.float32)
    ba = box_angle_deg[indices].astype(np.float32)
    sw_b = np.full(B, float(real_box_weight), dtype=np.float32) if sample_weights is None else sample_weights.astype(np.float32)

    angles_np = np.deg2rad(rng.uniform(-180.0, 180.0, size=B).astype(np.float32))
    scales_np = rng.uniform(0.85, 1.15, size=B).astype(np.float32)
    shift_x_px = rng.uniform(-28.0, 28.0, size=B).astype(np.float32)
    shift_y_px = rng.uniform(-28.0, 28.0, size=B).astype(np.float32)
    max_fit_ft = min(PATCH_PX * DETECT_FT_PER_PX * 0.92, 1080.0)
    ctr_p = (PATCH_PX - 1) * 0.5
    for b in range(B):
        if is_pos[b] and np.isfinite(bw[b]) and np.isfinite(bh[b]) and np.isfinite(ba[b]) and bw[b] > 0.0 and bh[b] > 0.0:
            span_b = max(float(bw[b]), float(bh[b]))
            if span_b * float(scales_np[b]) > max_fit_ft:
                scales_np[b] = float(np.clip(max_fit_ft / span_b * rng.uniform(0.93, 1.00), 0.58, 1.00))
            sc_b = float(scales_np[b])
            ang_b = float(angles_np[b])
            pw_s, ph_s = float(bw[b] * sc_b), float(bh[b] * sc_b)
            pth = float(np.deg2rad(ba[b]) - ang_b)
            phx = 0.5 * (abs(pw_s * math.cos(pth)) + abs(ph_s * math.sin(pth))) / DETECT_FT_PER_PX
            phy = 0.5 * (abs(pw_s * math.sin(pth)) + abs(ph_s * math.cos(pth))) / DETECT_FT_PER_PX
            lo_x, hi_x = (phx + 3.0) - ctr_p, (PATCH_PX - 3.0 - phx) - ctr_p
            lo_y, hi_y = (phy + 3.0) - ctr_p, (PATCH_PX - 3.0 - phy) - ctr_p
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

    raw_half_ft = raw.shape[-1] * 0.5 * SPOTTER_FT_PER_PX
    s_col = px_ft / raw_half_ft
    s_row = -py_ft / raw_half_ft
    in_w = (s_col.abs() <= 0.98) & (s_row.abs() <= 0.98)
    grid_s = torch.stack([s_col, s_row], dim=-1)
    in_w_d = (F.avg_pool2d(in_w.float().unsqueeze(1), DENSE_STRIDE, DENSE_STRIDE).squeeze(1) > 0.95).cpu().numpy()

    x = F.grid_sample(raw, grid_s, mode="bilinear", padding_mode="zeros", align_corners=False)
    x_text_np = x[:, 1].detach().cpu().numpy()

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

    # Physical-foot geometry constants converted to dense cells (invariant to DENSE_STRIDE!)
    seed_neg_r = max(2, int(math.ceil(30.0 / float(DENSE_FT_PER_PX))))
    cap_neg_r = max(4, int(round(120.0 / float(DENSE_FT_PER_PX))))
    k_dil = max(3, int(round(24.0 / float(DENSE_FT_PER_PX))) | 1)
    dil_kernel = np.ones((k_dil, k_dil), dtype=np.uint8)
    min_box_d = max(1.5, 24.0 / float(DENSE_FT_PER_PX))
    col_pad_d = 12.0 / float(DENSE_FT_PER_PX)
    ring_pad_d = 30.0 / float(DENSE_FT_PER_PX)
    excl_min_d = max(min_box_d + 0.75, 33.0 / float(DENSE_FT_PER_PX))

    pos_boxed_rois: list[dict] = []

    for b in range(B):
        gi = int(indices[b])
        cx = float((PATCH_PX - 1) * 0.5 + shift_x_px[b])
        cy = float((PATCH_PX - 1) * 0.5 + shift_y_px[b])
        cx_d = (cx + 0.5) / float(DENSE_STRIDE) - 0.5
        cy_d = (cy + 0.5) / float(DENSE_STRIDE) - 0.5
        icx_d, icy_d = int(round(cx_d)), int(round(cy_d))
        x_txt_d = x_text_np[b].reshape(DENSE_PATCH_PX, DENSE_STRIDE, DENSE_PATCH_PX, DENSE_STRIDE).max(axis=(1, 3))
        valid_d = in_w_d[b]

        if not bool(is_pos[b]):
            seed_neg = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.circle(seed_neg, (icx_d, icy_d), seed_neg_r, 1, thickness=-1)
            cap_neg = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.circle(cap_neg, (icx_d, icy_d), cap_neg_r, 1, thickness=-1)
            txt_dil = cv2.dilate(((x_txt_d >= 0.22) & (cap_neg > 0)).astype(np.uint8), dil_kernel, iterations=1)
            n_cc, cc_l = cv2.connectedComponents(txt_dil, connectivity=8)
            neg_m = (seed_neg > 0) & valid_d
            if n_cc > 1:
                hits = np.unique(cc_l[seed_neg > 0])
                hits = hits[hits > 0]
                if len(hits):
                    neg_m |= np.isin(cc_l, hits) & valid_d
            m_box[b, neg_m] = 1.0
            m_core[b, neg_m] = 1.0
            continue

        box_entries: list[tuple[float, float, float, float, float, str, list[int], float]] = []
        ang_b = float(angles_np[b])
        sc_b = float(scales_np[b])
        ca_b, sa_b = math.cos(ang_b), math.sin(ang_b)
        has_b = bool(np.isfinite(bw[b]) and np.isfinite(bh[b]) and np.isfinite(ba[b]) and bw[b] > 0.0 and bh[b] > 0.0)
        if has_b:
            pw_s, ph_s = float(bw[b] * sc_b), float(bh[b] * sc_b)
            pth = float(np.deg2rad(ba[b]) - ang_b)
            phx = 0.5 * (abs(pw_s * math.cos(pth)) + abs(ph_s * math.sin(pth))) / DETECT_FT_PER_PX
            phy = 0.5 * (abs(pw_s * math.sin(pth)) + abs(ph_s * math.cos(pth))) / DETECT_FT_PER_PX
            if cx - phx >= 2.0 and cx + phx <= PATCH_PX - 2.0 and cy - phy >= 2.0 and cy + phy <= PATCH_PX - 2.0:
                box_entries.append((cx, cy, pw_s, ph_s, pth, str(codes_arr[gi]), encoded[gi], float(sw_b[b])))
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
            cv2.fillConvexPoly(full_m, _oriented_rect_poly(bcx_d, bcy_d, max(min_box_d, w_d), max(min_box_d, h_d), cw_deg), 1)
            col_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(col_m, _oriented_rect_poly(bcx_d, bcy_d, max(min_box_d + col_pad_d, w_d + col_pad_d), max(min_box_d + col_pad_d, h_d + col_pad_d), cw_deg), 1)
            ring_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(ring_m, _oriented_rect_poly(bcx_d, bcy_d, w_d + ring_pad_d, h_d + ring_pad_d, cw_deg), 1)

            core_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(core_m, _oriented_rect_poly(bcx_d, bcy_d, max(min_box_d, w_d * 0.48), max(min_box_d, h_d * 0.46), cw_deg), 1)
            core_excl = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(core_excl, _oriented_rect_poly(bcx_d, bcy_d, max(excl_min_d, w_d * 0.68), max(excl_min_d, h_d * 0.68), cw_deg), 1)

            in_full = (full_m > 0) & valid_d
            in_core = (core_m > 0) & valid_d
            area_b = int(in_full.sum())
            if area_b < 1:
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
            t_ori[b, 0, in_full] = math.cos(2.0 * th_rad)
            t_ori[b, 1, in_full] = math.sin(2.0 * th_rad)

            cy_i, cx_i = np.nonzero(in_core)
            if toks and len(toks) < MAX_DEC_STEPS and len(cy_i) >= 1:
                pos_boxed_rois.append({
                    "b": b, "cx_px": bcx, "cy_px": bcy, "w_ft": w_ft_s, "h_ft": h_ft_s,
                    "cw_deg": cw_deg, "tokens": toks, "core_ys": cy_i, "core_xs": cx_i,
                    "is_real": True, "weight": float(b_wt),
                })

        any_txt = cv2.dilate((x_txt_d >= 0.12).astype(np.uint8), dil_kernel, iterations=1) > 0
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
    }


def _masked_bce_dice_ohem(
    logits: torch.Tensor,
    tgt: torch.Tensor,
    mask: torch.Tensor,
    n_neg: int | None = None,
) -> torch.Tensor:
    """Masked BCE + Dice + top-15% hard-negative OHEM BCE so street-name & block-number false alarms get hammered."""
    bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
    msum = mask.sum(dim=(1, 2))
    has_m = (msum > 0.5).float()
    loss_bce = (((bce * mask).sum(dim=(1, 2)) / msum.clamp_min(1.0)) * has_m).sum() / has_m.sum().clamp_min(1.0)

    neg_m = (mask > 0.5) & (tgt < 0.5)
    n_neg_i = int(neg_m.sum().item()) if n_neg is None else int(n_neg)
    if n_neg_i > 0:
        k = max(1, int(n_neg_i * 0.15))
        loss_ohem = bce.masked_fill(~neg_m, -1.0).reshape(-1).topk(k).values.mean()
    else:
        loss_ohem = logits.new_zeros(())

    p = torch.sigmoid(logits) * mask
    y = tgt * mask
    inter = (p * y).sum(dim=(1, 2))
    denom = p.sum(dim=(1, 2)) + y.sum(dim=(1, 2))
    has_pos = (y.sum(dim=(1, 2)) > 0.5).float()
    loss_dice = ((1.0 - (2.0 * inter + 1.0) / (denom + 1.0)) * has_pos).sum() / has_pos.sum().clamp_min(1.0)
    return loss_bce + 0.65 * loss_dice + 0.35 * loss_ohem


def _augment_spotter_3ch(x: torch.Tensor) -> torch.Tensor:
    """Apply photometric `(gamma, gain, noise)` to `[raw, text_all]` and clean gain + 10% dropout to `zbd`."""
    B, C = x.shape[0], x.shape[1]
    dev = x.device
    gamma = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.75, 1.35)
    gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.85, 1.15)
    pair = (x[:, : min(C, 2)].clamp(1e-4, 1.0).pow(gamma) * gain + torch.randn_like(x[:, : min(C, 2)]) * 0.02).clamp(0.0, 1.0)
    if C < 3:
        return pair
    z_gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.75, 1.20)
    z_keep = (torch.rand((B, 1, 1, 1), device=dev) > 0.10).float()
    zbd = (x[:, 2:3] * z_gain * z_keep).clamp(0.0, 1.0)
    return torch.cat([pair, zbd], dim=1)


def _augment_rois_photometric(rx: torch.Tensor) -> torch.Tensor:
    """Apply photometric `(gamma, gain, noise)` strictly to `[raw, text_all]` (`ch 0:2`), leaving `mask` intact."""
    B = rx.shape[0]
    if B == 0:
        return rx
    dev = rx.device
    gamma = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.75, 1.35)
    gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.85, 1.15)
    pair = (rx[:, :2].clamp(1e-4, 1.0).pow(gamma) * gain + torch.randn_like(rx[:, :2]) * 0.02).clamp(0.0, 1.0)
    return torch.cat([pair, rx[:, 2:]], dim=1)


def _corrupt_tgt_in(tin: torch.Tensor, prob: float = 0.12) -> torch.Tensor:
    """Corrupt `prob` of valid printable character tokens (`1..len(CHARS)`) in teacher-forced `tgt_in`."""
    if prob <= 0.0 or tin.numel() == 0:
        return tin
    n_chars = len(CHARS)
    valid = (tin >= 1) & (tin <= n_chars)
    drop = valid & (torch.rand(tin.shape, device=tin.device) < float(prob))
    rand_toks = torch.randint(1, n_chars + 1, tin.shape, device=tin.device, dtype=tin.dtype)
    return torch.where(drop, rand_toks, tin)


def _dim_text_rois(rx: torch.Tensor, prob: float = 0.12) -> torch.Tensor:
    """Non-in-place heavy `text_all` (`ch 1`) dimming (`x uniform(0.0, 0.20)`) on `prob` of 3-ch RoIs."""
    if prob <= 0.0 or rx.shape[0] == 0 or rx.shape[1] < 2:
        return rx
    N = rx.shape[0]
    dim_m = torch.rand((N, 1, 1, 1), device=rx.device) < float(prob)
    dim_f = torch.empty((N, 1, 1, 1), device=rx.device, dtype=rx.dtype).uniform_(0.0, 0.20)
    sc = torch.where(dim_m, dim_f, torch.ones_like(dim_f))
    return torch.cat([rx[:, 0:1], rx[:, 1:2] * sc, rx[:, 2:]], dim=1)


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
# Reusable FP16-Compute + FP32-Master + EMA Helper
# ---------------------------------------------------------------------------


class _FP16MasterTrainer:
    """Manages FP16-compute + FP32-master mixed precision on MPS (or standard FP32 on CPU/CUDA)
    with dynamic loss scaling, gradient clipping, FP32 EMA updated strictly on accepted steps,
    and guaranteed FP32 restoration."""

    def __init__(
        self,
        net: nn.Module,
        lr: float,
        weight_decay: float,
        *,
        use_fp16: bool,
        use_ema: bool = True,
        ema_decay: float = 0.995,
    ):
        self.net = net
        self.use_fp16 = bool(use_fp16)
        self.use_ema = bool(use_ema)
        self.ema_decay = float(ema_decay)
        self.loss_scale = 256.0
        self.good_steps = 0
        self.skipped_steps = 0
        self._consec_skips = 0
        self.ema_step = 0

        if self.use_ema:
            self.ema: dict[str, torch.Tensor] | None = {
                k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone())
                for k, v in net.state_dict().items()
            }
            self._ema_fkeys = [k for k, v in self.ema.items() if v.is_floating_point()]
            self._ema_nfkeys = [k for k, v in self.ema.items() if not v.is_floating_point()]
            self._ema_floats = [self.ema[k] for k in self._ema_fkeys]
        else:
            self.ema = None
            self._ema_fkeys = []
            self._ema_nfkeys = []
            self._ema_floats = []

        if self.use_fp16:
            net.half()
            named_p16 = list(net.named_parameters())
            self._p16_list = [p for _, p in named_p16]
            self._master_by_name = {n: p.detach().float().clone().requires_grad_(True) for n, p in named_p16}
            self._master_params = [self._master_by_name[n] for n, _ in named_p16]
            self.opt = torch.optim.AdamW(self._master_params, lr=lr, weight_decay=weight_decay, foreach=True)
        else:
            self._p16_list = []
            self._master_by_name = {}
            self._master_params = []
            self.opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay, foreach=True)

    def set_lr(self, lr: float) -> None:
        for pg in self.opt.param_groups:
            pg["lr"] = lr

    def step(self, loss: torch.Tensor, clip_norm: float = 2.0) -> bool:
        if self.use_fp16:
            self.net.zero_grad(set_to_none=True)
            (loss * self.loss_scale).backward()
            inv_scale = 1.0 / self.loss_scale
            with torch.no_grad():
                for pm, p16 in zip(self._master_params, self._p16_list):
                    pm.grad = p16.grad.float().mul_(inv_scale) if p16.grad is not None else None
                total_norm = torch.nn.utils.clip_grad_norm_(self._master_params, clip_norm)
                if torch.isfinite(total_norm).item():
                    self.opt.step()
                    for pm, p16 in zip(self._master_params, self._p16_list):
                        p16.copy_(pm)
                    self.good_steps += 1
                    self._consec_skips = 0
                    if self.good_steps >= 200:
                        self.loss_scale = min(4096.0, self.loss_scale * 2.0)
                        self.good_steps = 0
                    self._update_ema()
                    return True
                self.loss_scale = max(1.0, self.loss_scale * 0.5)
                self.good_steps = 0
                self.skipped_steps += 1
                self._consec_skips += 1
                if self._consec_skips >= 5 and self.loss_scale <= 1.0:
                    log.warning("FP16 trainer skipped %d consecutive non-finite steps at loss_scale=1.0", self._consec_skips)
                return False

        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        total_norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), clip_norm)
        if not torch.isfinite(total_norm).item():
            self.skipped_steps += 1
            self._consec_skips += 1
            return False
        self._consec_skips = 0
        self.opt.step()
        self._update_ema()
        return True

    @torch.no_grad()
    def _update_ema(self) -> None:
        if not self.use_ema or self.ema is None:
            return
        self.ema_step += 1
        d = min(self.ema_decay, float(1 + self.ema_step) / float(10 + self.ema_step))
        sd = self.net.state_dict()
        if self._ema_floats:
            if self.use_fp16:
                src_floats = [self._master_by_name[k].detach() if k in self._master_by_name else sd[k].detach().float() for k in self._ema_fkeys]
            else:
                src_floats = [sd[k].detach() for k in self._ema_fkeys]
            torch._foreach_lerp_(self._ema_floats, src_floats, 1.0 - d)
        for k in self._ema_nfkeys:
            self.ema[k].copy_(sd[k].detach())

    def current_fp32_state_cpu(self) -> dict[str, torch.Tensor]:
        if self.ema is not None:
            return {k: v.detach().cpu().clone() for k, v in self.ema.items()}
        sd = self.net.state_dict()
        if self.use_fp16:
            return {
                k: (
                    self._master_by_name[k].detach().cpu().clone()
                    if k in self._master_by_name
                    else (v.detach().float() if v.is_floating_point() else v.detach()).cpu().clone()
                )
                for k, v in sd.items()
            }
        return {k: v.detach().cpu().clone() for k, v in sd.items()}

    def restore_fp32(self, state_dict: dict[str, torch.Tensor] | None = None) -> None:
        self.net.float()
        if state_dict is not None:
            self.net.load_state_dict(state_dict)
        elif self.ema is not None:
            self.net.load_state_dict(self.ema)
        elif self.use_fp16:
            sd = {
                k: (
                    self._master_by_name[k].detach()
                    if k in self._master_by_name
                    else (v.detach().float() if v.is_floating_point() else v.detach())
                )
                for k, v in self.net.state_dict().items()
            }
            self.net.load_state_dict(sd)


# ---------------------------------------------------------------------------
# Decoupled CodeBoxNet Loss
# ---------------------------------------------------------------------------


def _box_train_loss(
    dense: torch.Tensor,
    t_box: torch.Tensor,
    m_box: torch.Tensor,
    t_core: torch.Tensor,
    m_core: torch.Tensor,
    t_off: torch.Tensor,
    t_size: torch.Tensor,
    t_ori: torch.Tensor,
    w_reg: torch.Tensor,
    pos_boxed: list[dict],
    *,
    need_stats: bool = True,
    n_neg_box: int | None = None,
    n_neg_core: int | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Pure dense oriented-box loss in FP32: masked BCE+Dice+OHEM on `box`/`core`, per-box
    area-normalized SmoothL1 on `(dx, dy, log_w, log_h)`, MSE on `180°` axis `(cos 2θ, sin 2θ)`,
    and vectorized `180°`-continuous 4-corner SmoothL1 loss."""
    dense_f = dense.float() if dense.dtype != torch.float32 else dense
    dev = dense_f.device

    loss_box = _masked_bce_dice_ohem(dense_f[:, 0], t_box, m_box, n_neg=n_neg_box)
    loss_core = _masked_bce_dice_ohem(dense_f[:, 1], t_core, m_core, n_neg=n_neg_core)

    denom_w = (2.0 * w_reg.sum()).clamp_min(1e-6)
    loss_off = (F.smooth_l1_loss(dense_f[:, 2:4], t_off, reduction="none", beta=0.08) * w_reg.unsqueeze(1)).sum() / denom_w
    loss_size = (F.smooth_l1_loss(dense_f[:, 4:6], t_size, reduction="none", beta=0.08) * w_reg.unsqueeze(1)).sum() / denom_w
    loss_ori = (F.mse_loss(dense_f[:, 6:8], t_ori, reduction="none") * w_reg.unsqueeze(1)).sum() / denom_w

    loss_corner = dense_f.new_zeros(())
    if pos_boxed:
        M = len(pos_boxed)
        b_list, ys_list, xs_list, gid_list = [], [], [], []
        counts = np.empty(M, dtype=np.float32)
        gt_cx = np.empty(M, dtype=np.float32)
        gt_cy = np.empty(M, dtype=np.float32)
        gt_w = np.empty(M, dtype=np.float32)
        gt_h = np.empty(M, dtype=np.float32)
        gt_rad_np = np.empty(M, dtype=np.float32)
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
            wt_np[mi] = float(pb.get("weight", 2.0 if pb.get("is_real", False) else 1.0))

        b_fl = torch.from_numpy(np.concatenate(b_list)).to(dev)
        ys_fl = torch.from_numpy(np.concatenate(ys_list)).to(dev)
        xs_fl = torch.from_numpy(np.concatenate(xs_list)).to(dev)
        gid_fl = torch.from_numpy(np.concatenate(gid_list)).to(dev)
        cnt_t = torch.from_numpy(counts).to(dev)

        scale_px = OFFSET_SCALE_FT / DETECT_FT_PER_PX
        xs_full = (xs_fl.float() + 0.5) * float(DENSE_STRIDE) - 0.5
        ys_full = (ys_fl.float() + 0.5) * float(DENSE_STRIDE) - 0.5
        d_sel = dense_f[b_fl, 2:8, ys_fl, xs_fl]
        pix_feat = torch.stack([
            xs_full + d_sel[:, 0] * scale_px,
            ys_full + d_sel[:, 1] * scale_px,
            d_sel[:, 2],
            d_sel[:, 3],
            d_sel[:, 4],
            d_sel[:, 5],
        ], dim=1)
        sums = torch.zeros((M, 6), dtype=torch.float32, device=dev)
        sums.index_add_(0, gid_fl, pix_feat)
        means = sums / cnt_t.unsqueeze(1)

        cx_p = means[:, 0].clamp(4.0, PATCH_PX - 4.0)
        cy_p = means[:, 1].clamp(4.0, PATCH_PX - 4.0)
        w_p = (BOX_W_REF_FT * torch.exp(means[:, 2].clamp(-2.4, 2.0))).clamp(24.0, 1600.0)
        h_p = (BOX_H_REF_FT * torch.exp(means[:, 3].clamp(-1.6, 2.0))).clamp(24.0, 600.0)
        c2_p, s2_p = means[:, 4], means[:, 5]

        gt_cx_t = torch.from_numpy(gt_cx).to(dev)
        gt_cy_t = torch.from_numpy(gt_cy).to(dev)
        gt_w_t = torch.from_numpy(gt_w).to(dev)
        gt_h_t = torch.from_numpy(gt_h).to(dev)
        gt_rad_t = torch.from_numpy(gt_rad_np).to(dev)
        wt_t = torch.from_numpy(wt_np).to(dev)

        good = (c2_p * c2_p + s2_p * s2_p).detach() >= 0.05
        c2g, s2g = torch.cos(2.0 * gt_rad_t), torch.sin(2.0 * gt_rad_t)
        ang_p = gt_rad_t + 0.5 * torch.atan2(
            torch.where(good, s2_p * c2g - c2_p * s2g, torch.zeros_like(c2_p)),
            torch.where(good, c2_p * c2g + s2_p * s2g, torch.ones_like(c2_p)),
        )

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

    total = loss_box + loss_core + 2.50 * loss_off + 3.00 * loss_size + 2.50 * loss_ori + 2.50 * loss_corner
    stats = (
        {
            "box": float(loss_box.item()),
            "core": float(loss_core.item()),
            "off": float(loss_off.item()),
            "size": float(loss_size.item()),
            "ori": float(loss_ori.item()),
            "corner": float(loss_corner.item()),
        }
        if need_stats
        else {}
    )
    return total, stats


# ---------------------------------------------------------------------------
# Shared Synthetic Pretraining: CodeBoxNet + CodeRecognizer (Independent!)
# ---------------------------------------------------------------------------


def pretrain_box_base(
    device: torch.device,
    steps: int = 600,
    seed: int = DEFAULT_SEED,
    save_path: Path | None = BOX_BASE_PATH,
    cache_path: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Pre-train one shared `CodeBoxNet` base on pure synthetic map scenes (no real scan pixels)."""
    if steps <= 0:
        return {k: v.cpu() for k, v in CodeBoxNet(width=DEFAULT_BOX_WIDTH).state_dict().items()}
    for cand in (save_path, cache_path):
        if cand is not None and cand.is_file():
            ck = torch.load(cand, map_location="cpu", weights_only=False)
            if (
                ck.get("arch") == SPOTTER_ARCH
                and ck.get("patch_px") == PATCH_PX
                and ck.get("box_width") == DEFAULT_BOX_WIDTH
                and ck.get("dense_stride") == DENSE_STRIDE
                and ck.get("synth_version") == BOX_SYNTH_VERSION
                and int(ck.get("steps", 0)) >= int(steps)
            ):
                print(f"Loaded cached synthetic CodeBoxNet base ({cand}, iou={ck.get('synth_iou')})", flush=True)
                if save_path is not None and cand != save_path:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = save_path.with_name(f".{save_path.name}.{os.getpid()}.tmp")
                    torch.save(ck, tmp)
                    os.replace(tmp, save_path)
                return ck["state_dict"]

    torch.manual_seed(seed + 8888)
    synth = _SynthSceneGen(glyph_bank=None)
    net = CodeBoxNet(width=DEFAULT_BOX_WIDTH).to(device)
    use_fp16 = device.type == "mps"
    lr_max, lr_min = 2.5e-3, 1.5e-4
    warmup_s = min(60, max(1, steps // 10))
    trainer = _FP16MasterTrainer(net, lr=lr_max, weight_decay=2e-4, use_fp16=use_fp16, use_ema=True, ema_decay=0.992)

    ev_rng = np.random.default_rng(12345)
    val_tiles = [t for t in (synth.sample_tile(ev_rng) for _ in range(16)) if t["pos_boxes"]]
    B = 6

    def _gen_batch(s_seed: int) -> list[dict]:
        r_loc = np.random.default_rng(s_seed)
        return [synth.sample_tile(r_loc) for _ in range(B)]

    ema_loss: dict[str, float] = {}
    miou_last = 0.0
    best_iou = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()
    net.train()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            prefetch = 3
            futs = collections.deque(pool.submit(_gen_batch, seed + 20000 + k) for k in range(min(prefetch, steps)))
            for step in range(steps):
                if step < warmup_s:
                    lr_step = lr_max * float(step + 1) / float(warmup_s)
                else:
                    prog = float(step - warmup_s) / float(max(steps - warmup_s, 1))
                    lr_step = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                trainer.set_lr(lr_step)

                tiles = futs.popleft().result()
                if step + prefetch < steps:
                    futs.append(pool.submit(_gen_batch, seed + 20000 + step + prefetch))

                tb_np = np.stack([t["t_box"] for t in tiles])
                tc_np = np.stack([t["t_core"] for t in tiles])
                n_neg_b = int((tb_np < 0.5).sum())
                n_neg_c = int((tc_np < 0.5).sum())
                x = _augment_spotter_3ch(torch.from_numpy(np.stack([t["x"] for t in tiles])).to(device))
                tb = torch.from_numpy(tb_np).to(device)
                tc = torch.from_numpy(tc_np).to(device)
                ms = torch.ones_like(tb)
                toff = torch.from_numpy(np.stack([t["t_off"] for t in tiles])).to(device)
                tsize = torch.from_numpy(np.stack([t["t_size"] for t in tiles])).to(device)
                tori = torch.from_numpy(np.stack([t["t_ori"] for t in tiles])).to(device)
                wreg = torch.from_numpy(np.stack([t["w_reg"] for t in tiles])).to(device)

                pos_b: list[dict] = []
                for bi, t in enumerate(tiles):
                    for pb in t["pos_boxes"]:
                        d = dict(pb); d["b"] = bi; pos_b.append(d)

                log_now = (step == 0) or ((step + 1) % 25 == 0) or ((step + 1) % 200 == 0) or (step + 1 == steps)
                dense = net(x.half() if use_fp16 else x)
                loss, st = _box_train_loss(
                    dense, tb, ms, tc, ms, toff, tsize, tori, wreg, pos_b,
                    need_stats=log_now, n_neg_box=n_neg_b, n_neg_core=n_neg_c,
                )
                accepted = trainer.step(loss, clip_norm=2.0)
                if accepted:
                    for k, v in st.items():
                        if math.isfinite(v):
                            ema_loss[k] = v if k not in ema_loss else (0.75 * ema_loss[k] + 0.25 * v)

                if (step + 1) % 200 == 0 or step + 1 == steps:
                    net.eval()
                    ious_s: list[float] = []
                    with torch.no_grad():
                        for s_v in range(0, len(val_tiles), 8):
                            chunk_v = val_tiles[s_v : s_v + 8]
                            xt_b = torch.from_numpy(np.stack([t["x"] for t in chunk_v])).to(device)
                            d_eb = net(xt_b.half() if use_fp16 else xt_b).float().cpu().numpy()
                            for bi_v, t in enumerate(chunk_v):
                                props_s = extract_proposals(d_eb[bi_v], prob_thr=0.35)
                                for p in t["pos_boxes"]:
                                    biou = max(
                                        (obb_overlap(p["cx_px"] * 3, -p["cy_px"] * 3, p["w_ft"], p["h_ft"], p["cw_deg"], q["cx_px"] * 3, -q["cy_px"] * 3, q["w_ft"], q["h_ft"], q["angle_deg"])[0] for q in props_s),
                                        default=0.0,
                                    )
                                    ious_s.append(biou)
                    miou_last = float(np.mean(ious_s)) if ious_s else 0.0
                    if miou_last > best_iou:
                        best_iou = miou_last
                        best_state = trainer.current_fp32_state_cpu()
                    print(
                        f"CodeBoxNet synth pretrain {step+1}/{steps}: "
                        f"box={ema_loss.get('box', float('nan')):.3f} core={ema_loss.get('core', float('nan')):.3f} "
                        f"off={ema_loss.get('off', float('nan')):.3f} size={ema_loss.get('size', float('nan')):.3f} "
                        f"corner={ema_loss.get('corner', float('nan')):.3f} | synth_iou={miou_last:.3f} "
                        f"[{time.perf_counter()-t0:.1f}s]",
                        flush=True,
                    )
                    net.train()
    finally:
        trainer.restore_fp32(best_state)

    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    del net, trainer, best_state
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_path.with_name(f".{save_path.name}.{os.getpid()}.tmp")
        torch.save({
            "arch": SPOTTER_ARCH,
            "patch_px": PATCH_PX,
            "dense_stride": DENSE_STRIDE,
            "box_width": DEFAULT_BOX_WIDTH,
            "synth_version": BOX_SYNTH_VERSION,
            "steps": steps,
            "synth_iou": round(max(best_iou, miou_last, 0.0), 4),
            "state_dict": state,
        }, tmp)
        os.replace(tmp, save_path)
    return state


def pretrain_rec_base(
    device: torch.device,
    steps: int = 2400,
    seed: int = DEFAULT_SEED,
    save_path: Path | None = REC_BASE_PATH,
    cache_path: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Pre-train one shared `CodeRecognizer` base on synthetic strips (upright + 180°-flipped + OOV/empty)."""
    if steps <= 0:
        return {k: v.cpu() for k, v in CodeRecognizer(dm=DEFAULT_REC_DM, nhead=DEFAULT_REC_HEADS).state_dict().items()}
    for cand in (save_path, cache_path):
        if cand is not None and cand.is_file():
            ck = torch.load(cand, map_location="cpu", weights_only=False)
            if (
                ck.get("arch") == SPOTTER_ARCH
                and ck.get("roi_h") == ROI_H
                and ck.get("vocab_size") == ATTN_VOCAB_SIZE
                and ck.get("rec_dm") == DEFAULT_REC_DM
                and ck.get("rec_heads") == DEFAULT_REC_HEADS
                and ck.get("synth_version") == REC_SYNTH_VERSION
                and int(ck.get("steps", 0)) >= int(steps)
            ):
                print(f"Loaded cached synthetic CodeRecognizer base ({cand}, acc={ck.get('synth_acc')})", flush=True)
                if save_path is not None and cand != save_path:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = save_path.with_name(f".{save_path.name}.{os.getpid()}.tmp")
                    torch.save(ck, tmp)
                    os.replace(tmp, save_path)
                return ck["state_dict"]

    torch.manual_seed(seed + 8889)
    synth = _SynthSceneGen(glyph_bank=None)
    net = CodeRecognizer(dm=DEFAULT_REC_DM, nhead=DEFAULT_REC_HEADS).to(device)
    use_fp16 = device.type == "mps"
    lr_max, lr_min = 2.2e-3, 1.5e-4
    warmup_s = min(150, max(1, steps // 10))
    trainer = _FP16MasterTrainer(net, lr=lr_max, weight_decay=2e-4, use_fp16=use_fp16, use_ema=False)

    val_rng = np.random.default_rng(seed + 99991)
    val_s_np, val_toks, _ = synth.sample_strip_batch(192, val_rng)
    val_s_t = torch.from_numpy(val_s_np).to(device)
    val_strs = [decode_tokens(t) for t in val_toks]

    best_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    ema_w = 0.0
    t0 = time.perf_counter()
    net.train()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            prefetch = 3
            futs = collections.deque(
                pool.submit(synth.sample_strip_batch, 48, np.random.default_rng(seed + 7777 + k), False, True)
                for k in range(min(prefetch, steps))
            )
            for ws in range(steps):
                if ws < warmup_s:
                    lr_step = lr_max * float(ws + 1) / float(warmup_s)
                else:
                    prog = float(ws - warmup_s) / float(max(steps - warmup_s, 1))
                    lr_step = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                trainer.set_lr(lr_step)

                strips_np, toks_w, is_code_w, ang_w = futs.popleft().result()
                if ws + prefetch < steps:
                    futs.append(
                        pool.submit(synth.sample_strip_batch, 48, np.random.default_rng(seed + 7777 + ws + prefetch), False, True)
                    )
                x3 = torch.from_numpy(strips_np).to(device)
                gamma = torch.empty((48, 1, 1, 1), device=device).uniform_(0.75, 1.35)
                x3[:, :2] = (x3[:, :2].clamp(1e-4, 1.0).pow(gamma) + torch.randn_like(x3[:, :2]) * 0.02).clamp(0.0, 1.0)
                x3 = _dim_text_rois(x3, prob=0.12)

                rois_cat = torch.cat([x3, torch.flip(x3[:24], dims=(2, 3))], dim=0)
                mem_w, code_w, ori_lw, ori_rw = net.encode_rois_with_ori(rois_cat.half() if use_fp16 else rois_cat)
                tin_w, tout_w = _pack_seq2seq_targets(toks_w, device)
                tin_w = _corrupt_tgt_in(tin_w, prob=0.12)
                logits_w = net.decode_teacher(mem_w[:48], tin_w).float()
                l_seq = F.cross_entropy(logits_w.reshape(-1, net.vocab_size), tout_w.reshape(-1), ignore_index=ATTN_PAD, label_smoothing=0.01)

                ic_t = torch.from_numpy(is_code_w).to(device)
                y_code_w = torch.cat([ic_t, torch.zeros(24, device=device)], dim=0)
                n_pw = (y_code_w > 0.5).float().sum()
                n_nw = (y_code_w <= 0.5).float().sum()
                l_code = ((n_pw > 0.5) & (n_nw > 0.5)).float() * F.binary_cross_entropy_with_logits(
                    code_w.float(), y_code_w, pos_weight=(n_nw / n_pw.clamp_min(1.0)).clamp(0.1, 10.0),
                )
                ori_mask_w = torch.cat([ic_t > 0.5, ic_t[:24] > 0.5], dim=0)
                ang_t = torch.from_numpy(ang_w).to(device)
                ang_flip = ((ang_t[:24] + 360.0) % 360.0) - 180.0
                ori_tgt_w = torch.cat([ang_t, ang_flip], dim=0)
                l_ori_w = _roi_ori_loss(ori_lw[ori_mask_w], ori_rw[ori_mask_w], ori_tgt_w[ori_mask_w])
                loss_w = l_seq + 0.50 * l_code + 0.40 * l_ori_w
                accepted = trainer.step(loss_w, clip_norm=2.0)

                if accepted and (ws == 0 or (ws + 1) % 25 == 0):
                    v_l = float(l_seq.item())
                    if math.isfinite(v_l):
                        ema_w = v_l if ema_w == 0.0 else (0.75 * ema_w + 0.25 * v_l)

                if (ws + 1) % 300 == 0 or ws + 1 == steps:
                    net.eval()
                    with torch.no_grad():
                        preds_v = []
                        for s_i in range(0, 192, 64):
                            xv = val_s_t[s_i : s_i + 64]
                            mv, _ = net.encode_rois(xv.half() if use_fp16 else xv)
                            ps_v, _ = net.greedy_decode_mem(mv)
                            preds_v.extend(ps_v)
                    hits_v = sum(p == g for p, g in zip(preds_v, val_strs))
                    acc_v = hits_v / 192.0
                    print(
                        f"CodeRecognizer synth pretrain {ws+1}/{steps}: seq_ce={ema_w:.3f} "
                        f"val_exact={hits_v}/192 ({100*acc_v:.1f}%) lr={lr_step:.1e} [{time.perf_counter()-t0:.1f}s]",
                        flush=True,
                    )
                    if acc_v > best_acc + 0.005:
                        best_acc = acc_v
                        best_state = trainer.current_fp32_state_cpu()
                        stale = 0
                    else:
                        stale += 1
                        if stale >= 3 and (ws + 1) >= 1500:
                            print(f"CodeRecognizer pretrain converged at step {ws+1} (best val_exact={100*best_acc:.1f}%)", flush=True)
                            break
                    if acc_v >= 0.960 and (ws + 1) >= 1500:
                        print(f"CodeRecognizer pretrain reached target {100*acc_v:.1f}% at step {ws+1}", flush=True)
                        break
                    net.train()
    finally:
        trainer.restore_fp32(best_state)

    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    del net, trainer, val_s_t, best_state
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_path.with_name(f".{save_path.name}.{os.getpid()}.tmp")
        torch.save({
            "arch": SPOTTER_ARCH,
            "roi_h": ROI_H,
            "vocab_size": ATTN_VOCAB_SIZE,
            "rec_dm": DEFAULT_REC_DM,
            "rec_heads": DEFAULT_REC_HEADS,
            "synth_version": REC_SYNTH_VERSION,
            "steps": steps,
            "synth_acc": round(max(best_acc, 0.0), 4),
            "state_dict": state,
        }, tmp)
        os.replace(tmp, save_path)
    return state


# ---------------------------------------------------------------------------
# 4-Fold Spatial K-D Tree Decoupled Training
# ---------------------------------------------------------------------------


def _eval_crop_3ch(crops_u8: np.ndarray, indices: list[int], patch_px: int, device: torch.device) -> torch.Tensor:
    """Exact center slice of single-scale `3.0 ft/px` `(B, 3, 448, 448)` uint8 crops to `(B, 3, patch_px, patch_px)`."""
    raw = np.asarray(crops_u8[indices], dtype=np.float32) * (1.0 / 255.0)
    S = raw.shape[-1]
    if patch_px < S:
        off = (S - patch_px) // 2
        raw = raw[:, :, off : off + patch_px, off : off + patch_px]
    return torch.from_numpy(np.ascontiguousarray(raw)).to(device)


def train_spotter(
    out_dir: Path | None = None,
    inputs_dir: Path | None = None,
    device: str | None = None,
    pretrain_steps: int = DEFAULT_PRETRAIN_STEPS,
    steps: int = DEFAULT_STEPS,
    arrow_steps: int = DEFAULT_ARROW_STEPS,
    seed: int = DEFAULT_SEED,
    keep_existing_arrow: bool = False,
) -> dict:
    """Train all 4 held-out spatial K-D tree decoupled `CodeBoxNet` + `CodeRecognizer` (+ `ArrowNet`)
    models on human-audited boxes (`ocr_training_boxes.csv`) and exhaustive real arrow crops
    (`arrow_crops.csv`), with nested OOF calibration."""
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
    ocr_elig = meta["audited"].to_numpy(dtype=bool) if "audited" in meta.columns else (has_box | (is_code == 0))
    bw_arr = meta["box_w_ft"].to_numpy(dtype=np.float32) if "box_w_ft" in meta.columns else np.full(len(meta), np.nan, dtype=np.float32)
    bh_arr = meta["box_h_ft"].to_numpy(dtype=np.float32) if "box_h_ft" in meta.columns else np.full(len(meta), np.nan, dtype=np.float32)
    ba_arr = meta["box_angle_deg"].to_numpy(dtype=np.float32) if "box_angle_deg" in meta.columns else np.full(len(meta), np.nan, dtype=np.float32)
    wx_arr = meta["wx"].to_numpy(dtype=np.float64)
    wy_arr = meta["wy"].to_numpy(dtype=np.float64)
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
    use_fp16 = dev.type == "mps"

    with gpu.gpu_turn(exclusive=True, device=dev):
        ex_arrow_items, leg_pos_arrows, pi_map_ldr = load_arrow_training_items(inputs_dir=inputs_dir, meta=meta, dev=dev)
        box_pre_steps = int(pretrain_steps) if pretrain_steps > 0 else 0
        rec_pre_steps = int(pretrain_steps) * 4 if pretrain_steps > 0 else 0
        box_base_state = (
            pretrain_box_base(
                dev, steps=box_pre_steps, seed=seed,
                save_path=part / "codenet_box_base.pt",
                cache_path=target / "codenet_box_base.pt" if (target / "codenet_box_base.pt").is_file() else BOX_BASE_PATH,
            )
            if box_pre_steps > 0
            else None
        )
        rec_base_state = (
            pretrain_rec_base(
                dev, steps=rec_pre_steps, seed=seed,
                save_path=part / "codenet_rec_base.pt",
                cache_path=target / "codenet_rec_base.pt" if (target / "codenet_rec_base.pt").is_file() else REC_BASE_PATH,
            )
            if rec_pre_steps > 0
            else None
        )

        thr_grid = (0.18, 0.22, 0.26, 0.30, 0.35, 0.40, 0.45)

        def _dom_w(pool_idx: np.ndarray) -> np.ndarray:
            if not len(pool_idx):
                return np.empty(0, dtype=np.float64)
            cc = pd.Series(code_arr[pool_idx]).value_counts().to_dict()
            grp = np.where(is_height[pool_idx], 0, np.where(series_arr[pool_idx] == paths.SERIES_2000, 2, 1))
            gc_b = np.bincount(grp, minlength=3).astype(np.float64)
            gt_w = np.sqrt(np.maximum(gc_b, 1.0))
            gb = (gt_w / gt_w.sum()) / np.maximum(gc_b, 1.0)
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

        def _train_box_fold(
            stage_tag: str,
            stage_steps: int,
            stage_seed: int,
            aud_pool: np.ndarray,
            tr_neg_pool: np.ndarray,
            sib_m: dict,
        ) -> tuple[CodeBoxNet, dict[str, float]]:
            torch.manual_seed(stage_seed)
            w_aud = _dom_w(aud_pool)
            net_b = CodeBoxNet(width=DEFAULT_BOX_WIDTH).to(dev)
            if box_base_state is not None:
                net_b.load_state_dict(box_base_state)
            lr_max = 1.0e-3 if box_base_state is not None else 2.0e-3
            lr_min = 5e-5
            warmup_s = min(100, max(1, stage_steps // 5))
            trainer = _FP16MasterTrainer(net_b, lr=lr_max, weight_decay=2.5e-4, use_fp16=use_fp16, use_ema=True, ema_decay=0.995)
            cpu_dev = torch.device("cpu")

            ns_target = max(1, 6 - (3 if len(aud_pool) else 0) - (1 if len(tr_neg_pool) else 0))

            def _prep_box_cpu(ss: int) -> tuple[dict | None, int, list[dict]]:
                local_rng = np.random.default_rng(ss)
                b_parts, isp_parts, w_parts = [], [], []
                if len(aud_pool):
                    b_parts.append(local_rng.choice(aud_pool, size=3, replace=True, p=w_aud))
                    isp_parts.append(np.ones(3, dtype=bool))
                    w_parts.append(np.full(3, 2.0, dtype=np.float32))
                if len(tr_neg_pool):
                    b_parts.append(local_rng.choice(tr_neg_pool, size=1, replace=True))
                    isp_parts.append(np.zeros(1, dtype=bool))
                    w_parts.append(np.ones(1, dtype=np.float32))
                b_real = np.concatenate(b_parts) if b_parts else np.empty(0, dtype=np.int64)
                b_isp = np.concatenate(isp_parts) if isp_parts else np.empty(0, dtype=bool)
                b_wt = np.concatenate(w_parts) if w_parts else np.empty(0, dtype=np.float32)
                nr = len(b_real)
                real_d = _sample_real_spotter_patches(
                    crops, b_real, b_isp, local_rng, cpu_dev, bw_arr, bh_arr, ba_arr, code_arr, encoded,
                    real_box_weight=2.0, sibling_boxes_by_idx=sib_m, sample_weights=b_wt,
                ) if nr else None
                tiles_loc = [synth.sample_tile(np.random.default_rng(ss + 11 + k)) for k in range(ns_target)]
                return real_d, nr, tiles_loc

            ema_loss: dict[str, float] = {}
            log_every = 250
            t_b0 = time.perf_counter()
            net_b.train()
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    prefetch = 3
                    step_seeds = [stage_seed + 49993] + [stage_seed + 50000 + s * 7 for s in range(max(0, stage_steps - 1))]
                    futs = collections.deque(pool.submit(_prep_box_cpu, step_seeds[k]) for k in range(min(prefetch, stage_steps)))
                    for step in range(stage_steps):
                        if step < warmup_s:
                            lr_step = lr_max * float(step + 1) / float(warmup_s)
                        else:
                            prog = float(step - warmup_s) / float(max(stage_steps - warmup_s, 1))
                            lr_step = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                        trainer.set_lr(lr_step)

                        real_d, nr, syn_tiles = futs.popleft().result()
                        if step + prefetch < stage_steps:
                            futs.append(pool.submit(_prep_box_cpu, step_seeds[step + prefetch]))

                        tb_syn_np = np.stack([t["t_box"] for t in syn_tiles])
                        tc_syn_np = np.stack([t["t_core"] for t in syn_tiles])
                        n_neg_b = int((tb_syn_np < 0.5).sum())
                        n_neg_c = int((tc_syn_np < 0.5).sum())
                        xs_syn = torch.from_numpy(np.stack([t["x"] for t in syn_tiles])).to(dev)
                        tb_syn = torch.from_numpy(tb_syn_np).to(dev)
                        tc_syn = torch.from_numpy(tc_syn_np).to(dev)
                        ms_syn = torch.ones_like(tb_syn)
                        toff_syn = torch.from_numpy(np.stack([t["t_off"] for t in syn_tiles])).to(dev)
                        tsize_syn = torch.from_numpy(np.stack([t["t_size"] for t in syn_tiles])).to(dev)
                        tori_syn = torch.from_numpy(np.stack([t["t_ori"] for t in syn_tiles])).to(dev)
                        wreg_syn = torch.from_numpy(np.stack([t["w_reg"] for t in syn_tiles])).to(dev)

                        if real_d is not None:
                            n_neg_b += int(((real_d["m_box"] > 0.5) & (real_d["t_box"] < 0.5)).sum().item())
                            n_neg_c += int(((real_d["m_core"] > 0.5) & (real_d["t_core"] < 0.5)).sum().item())
                            x_cat = _augment_spotter_3ch(torch.cat([real_d["x"].to(dev), xs_syn], dim=0))
                            tb_cat = torch.cat([real_d["t_box"].to(dev), tb_syn], 0)
                            mb_cat = torch.cat([real_d["m_box"].to(dev), ms_syn], 0)
                            tc_cat = torch.cat([real_d["t_core"].to(dev), tc_syn], 0)
                            mc_cat = torch.cat([real_d["m_core"].to(dev), ms_syn], 0)
                            toff_cat = torch.cat([real_d["t_off"].to(dev), toff_syn], 0)
                            tsize_cat = torch.cat([real_d["t_size"].to(dev), tsize_syn], 0)
                            tori_cat = torch.cat([real_d["t_ori"].to(dev), tori_syn], 0)
                            wreg_cat = torch.cat([real_d["w_reg"].to(dev), wreg_syn], 0)
                            pos_b = list(real_d["pos_boxed_rois"])
                        else:
                            x_cat = _augment_spotter_3ch(xs_syn)
                            tb_cat, mb_cat, tc_cat, mc_cat = tb_syn, ms_syn, tc_syn, ms_syn
                            toff_cat, tsize_cat, tori_cat, wreg_cat = toff_syn, tsize_syn, tori_syn, wreg_syn
                            pos_b = []

                        for k_s, t in enumerate(syn_tiles):
                            bi = nr + k_s
                            for pb in t["pos_boxes"]:
                                d = dict(pb); d["b"] = bi; pos_b.append(d)

                        log_now = (step == 0) or ((step + 1) % 25 == 0) or ((step + 1) % log_every == 0) or (step + 1 == stage_steps)
                        dense = net_b(x_cat.half() if use_fp16 else x_cat)
                        loss, st = _box_train_loss(
                            dense, tb_cat, mb_cat, tc_cat, mc_cat, toff_cat, tsize_cat, tori_cat, wreg_cat, pos_b,
                            need_stats=log_now, n_neg_box=n_neg_b, n_neg_core=n_neg_c,
                        )
                        accepted = trainer.step(loss, clip_norm=2.0)
                        if accepted:
                            for k, v in st.items():
                                if math.isfinite(v):
                                    ema_loss[k] = v if k not in ema_loss else (0.75 * ema_loss[k] + 0.25 * v)

                        if (step + 1) % log_every == 0 or step + 1 == stage_steps:
                            print(
                                f"  [{stage_tag}:box] step {step+1}/{stage_steps}: "
                                f"box={ema_loss.get('box', float('nan')):.3f} core={ema_loss.get('core', float('nan')):.3f} "
                                f"off={ema_loss.get('off', float('nan')):.3f} size={ema_loss.get('size', float('nan')):.3f} "
                                f"corner={ema_loss.get('corner', float('nan')):.3f} lr={lr_step:.1e} [{time.perf_counter()-t_b0:.1f}s]",
                                flush=True,
                            )
            finally:
                trainer.restore_fp32()
                del trainer
            net_b.eval()
            return net_b, ema_loss

        def _train_rec_fold(
            stage_tag: str,
            stage_steps: int,
            stage_seed: int,
            aud_pool: np.ndarray,
            tr_neg_pool: np.ndarray,
        ) -> tuple[CodeRecognizer, dict[str, float]]:
            """Pure standalone `CodeRecognizer` fine-tune directly on full-res `3.0 ft/px` real audited
            crops + real `not_a_code` crops + continuously rotated real positives + fold `GlyphBank`/OOV strips."""
            torch.manual_seed(stage_seed + 71)
            w_aud = _dom_w(aud_pool)
            net_r = CodeRecognizer(dm=DEFAULT_REC_DM, nhead=DEFAULT_REC_HEADS).to(dev)
            if rec_base_state is not None:
                net_r.load_state_dict(rec_base_state)
            lr_max = 7e-4 if rec_base_state is not None else 1.8e-3
            lr_min = 4e-5
            warmup_s = min(100, max(1, stage_steps // 5))
            trainer = _FP16MasterTrainer(net_r, lr=lr_max, weight_decay=2.5e-4, use_fp16=use_fp16, use_ema=True, ema_decay=0.995)

            n_real_pos = 14 if len(aud_pool) else 0
            n_real_neg = 6 if len(tr_neg_pool) else 0
            n_real_rot = 12 if len(aud_pool) else 0
            crop_ctr = (crops.shape[-1] - 1) * 0.5

            def _prep_rec_cpu(ss: int) -> dict:
                lrng = np.random.default_rng(ss)
                pos_idx = lrng.choice(aud_pool, size=n_real_pos, replace=True, p=w_aud) if n_real_pos else np.empty(0, dtype=np.int64)
                neg_idx = lrng.choice(tr_neg_pool, size=n_real_neg, replace=True) if n_real_neg else np.empty(0, dtype=np.int64)
                all_idx = np.concatenate([pos_idx, neg_idx]) if (n_real_pos or n_real_neg) else np.empty(0, dtype=np.int64)
                raw_2ch = np.asarray(crops[all_idx, :2], dtype=np.uint8) if len(all_idx) else np.empty((0, 2, crops.shape[2], crops.shape[3]), dtype=np.uint8)

                rb: list[int] = []
                rcx: list[float] = []
                rcy: list[float] = []
                rw: list[float] = []
                rh: list[float] = []
                rang: list[float] = []
                rmdrop: list[bool] = []
                real_seq_toks: list[list[int]] = []
                real_seq_idx: list[int] = []
                real_neg_rids: list[int] = []
                real_ori_idx: list[int] = []
                real_ori_tgt: list[float] = []
                real_y_code: list[float] = []
                real_v_code: list[bool] = []

                for bi_r, gi in enumerate(pos_idx):
                    bw_g, bh_g, ba_g = float(bw_arr[gi]), float(bh_arr[gi]), float(ba_arr[gi])
                    w_px, h_px = bw_g / DETECT_FT_PER_PX, bh_g / DETECT_FT_PER_PX
                    wide_j = bi_r >= 10
                    ang_j = float(lrng.uniform(-12.0, 12.0) if wide_j else lrng.uniform(-9.0, 9.0))
                    jx = float(lrng.uniform(-0.15, 0.15) if wide_j else lrng.uniform(-0.10, 0.10)) * w_px
                    jy = float(lrng.uniform(-0.12, 0.12) if wide_j else lrng.uniform(-0.08, 0.08)) * h_px
                    sw_j = float(lrng.uniform(0.80, 1.22) if wide_j else lrng.uniform(0.88, 1.14))
                    sh_j = float(lrng.uniform(0.80, 1.22) if wide_j else lrng.uniform(0.88, 1.14))
                    rid = len(rb)
                    rb.append(bi_r)
                    rcx.append(crop_ctr + jx)
                    rcy.append(crop_ctr + jy)
                    rw.append(bw_g * sw_j)
                    rh.append(bh_g * sh_j)
                    rang.append(math.radians(ba_g + ang_j))
                    rmdrop.append(False if wide_j else bool(lrng.random() < 0.10))
                    toks_i = encoded[int(gi)]
                    if toks_i and len(toks_i) < MAX_DEC_STEPS:
                        real_seq_idx.append(rid)
                        real_seq_toks.append(toks_i)
                    real_ori_idx.append(rid)
                    real_ori_tgt.append(-ang_j)
                    real_y_code.append(1.0)
                    real_v_code.append(True)

                for j_n, gi in enumerate(neg_idx):
                    bi_r = n_real_pos + j_n
                    rid = len(rb)
                    rb.append(bi_r)
                    rcx.append(crop_ctr + float(lrng.uniform(-14.0, 14.0)))
                    rcy.append(crop_ctr + float(lrng.uniform(-14.0, 14.0)))
                    rw.append(float(lrng.uniform(90.0, 260.0)))
                    rh.append(float(lrng.uniform(50.0, 110.0)))
                    rang.append(math.radians(float(lrng.uniform(-180.0, 180.0))))
                    rmdrop.append(False)
                    real_y_code.append(0.0)
                    real_v_code.append(True)
                    real_neg_rids.append(rid)

                if n_real_rot > 0:
                    u_r = lrng.random(n_real_rot)
                    deltas_r = np.where(
                        u_r < 0.45,
                        ((180.0 + lrng.uniform(-16.0, 16.0, size=n_real_rot) + 180.0) % 360.0) - 180.0,
                        lrng.uniform(-180.0, 180.0, size=n_real_rot),
                    )
                    deltas_r = ((deltas_r + 180.0) % 360.0) - 180.0
                    for bi_r, d_deg in enumerate(deltas_r):
                        gi = int(pos_idx[bi_r % n_real_pos])
                        d_f = float(d_deg)
                        w_j = float(bw_arr[gi]) * float(lrng.uniform(0.78, 1.24))
                        h_j = float(bh_arr[gi]) * float(lrng.uniform(0.78, 1.24))
                        wp_j, hp_j = smooth_swap_wh(w_j, h_j, d_f)
                        rid = len(rb)
                        rb.append(bi_r % n_real_pos)
                        rcx.append(crop_ctr + float(lrng.uniform(-0.16, 0.16) * (w_j / DETECT_FT_PER_PX)))
                        rcy.append(crop_ctr + float(lrng.uniform(-0.14, 0.14) * (h_j / DETECT_FT_PER_PX)))
                        rw.append(wp_j)
                        rh.append(hp_j)
                        rang.append(math.radians(float(ba_arr[gi]) - d_f))
                        rmdrop.append(bool(lrng.random() < 0.10))
                        real_ori_idx.append(rid)
                        real_ori_tgt.append(d_f)
                        real_y_code.append(0.0)
                        real_v_code.append(abs(d_f) >= 30.0)

                s1_np, s1_toks, s1_ic, s1_ang = synth.sample_strip_batch(14, np.random.default_rng(ss + 31), oov_heavy=False, return_angles=True)
                s2_np, s2_toks, s2_ic, s2_ang = synth.sample_strip_batch(6, np.random.default_rng(ss + 67), oov_heavy=True, return_angles=True)
                syn_np = np.concatenate([s1_np, s2_np], axis=0)
                syn_toks = s1_toks + s2_toks
                syn_ic = np.concatenate([s1_ic, s2_ic], axis=0)
                syn_ang = np.concatenate([s1_ang, s2_ang], axis=0)

                return {
                    "raw_2ch": raw_2ch,
                    "rb": np.asarray(rb, dtype=np.int64),
                    "rcx": np.asarray(rcx, dtype=np.float32),
                    "rcy": np.asarray(rcy, dtype=np.float32),
                    "rw": np.asarray(rw, dtype=np.float32),
                    "rh": np.asarray(rh, dtype=np.float32),
                    "rang": np.asarray(rang, dtype=np.float32),
                    "rmdrop": np.asarray(rmdrop, dtype=bool),
                    "real_seq_idx": np.asarray(real_seq_idx, dtype=np.int64),
                    "real_seq_toks": real_seq_toks,
                    "real_neg_rids": np.asarray(real_neg_rids, dtype=np.int64),
                    "real_ori_idx": np.asarray(real_ori_idx, dtype=np.int64),
                    "real_ori_tgt": np.asarray(real_ori_tgt, dtype=np.float32),
                    "real_y_code": np.asarray(real_y_code, dtype=np.float32),
                    "real_v_code": np.asarray(real_v_code, dtype=bool),
                    "syn_np": syn_np,
                    "syn_toks": syn_toks,
                    "syn_ic": syn_ic,
                    "syn_ang": syn_ang,
                }

            ema_loss: dict[str, float] = {}
            log_every = 250
            t_r0 = time.perf_counter()
            net_r.train()
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    prefetch = 3
                    step_seeds = [stage_seed + 79993] + [stage_seed + 80000 + s * 13 for s in range(max(0, stage_steps - 1))]
                    futs = collections.deque(pool.submit(_prep_rec_cpu, step_seeds[k]) for k in range(min(prefetch, stage_steps)))
                    for step in range(stage_steps):
                        if step < warmup_s:
                            lr_step = lr_max * float(step + 1) / float(warmup_s)
                        else:
                            prog = float(step - warmup_s) / float(max(stage_steps - warmup_s, 1))
                            lr_step = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
                        trainer.set_lr(lr_step)

                        batch = futs.popleft().result()
                        if step + prefetch < stage_steps:
                            futs.append(pool.submit(_prep_rec_cpu, step_seeds[step + prefetch]))

                        n_real_rois = len(batch["rb"])
                        if n_real_rois > 0:
                            x_raw2 = torch.from_numpy(batch["raw_2ch"]).to(dev, dtype=torch.float32).mul_(1.0 / 255.0)
                            rx_real = roi_rotate_crops(
                                x_raw2,
                                torch.from_numpy(batch["rb"]).to(dev),
                                torch.from_numpy(batch["rcx"]).to(dev),
                                torch.from_numpy(batch["rcy"]).to(dev),
                                torch.from_numpy(batch["rw"]).to(dev),
                                torch.from_numpy(batch["rh"]).to(dev),
                                torch.from_numpy(batch["rang"]).to(dev),
                                mask_drop=torch.from_numpy(batch["rmdrop"]).to(dev),
                                batch_idx_np=batch["rb"],
                            )
                        else:
                            rx_real = torch.empty((0, 3, ROI_H, ROI_W), device=dev, dtype=torch.float32)

                        rseq_idx_list = batch["real_seq_idx"].tolist()
                        rseq_toks_list = list(batch["real_seq_toks"])
                        neg_rids_np = batch["real_neg_rids"]
                        if len(neg_rids_np) > 0 and n_real_rois > 0:
                            neg_t = torch.from_numpy(neg_rids_np).to(dev)
                            neg_max_txt = (rx_real[neg_t, 1] * (rx_real[neg_t, 2] > 0.5).float()).amax(dim=(1, 2)).cpu().numpy()
                            for rid_n, mx_v in zip(neg_rids_np.tolist(), neg_max_txt.tolist()):
                                if mx_v < 0.30:
                                    rseq_idx_list.append(rid_n)
                                    rseq_toks_list.append([])

                        rx_syn = torch.from_numpy(batch["syn_np"]).to(dev)
                        syn_ic_t = torch.from_numpy(batch["syn_ic"]).to(dev)
                        syn_ang_t = torch.from_numpy(batch["syn_ang"]).to(dev)
                        rx_syn_flip = torch.flip(rx_syn[:8], dims=(2, 3))
                        rx_all = _dim_text_rois(_augment_rois_photometric(torch.cat([rx_real, rx_syn, rx_syn_flip], dim=0)), prob=0.12)

                        mem, code_logit, ori_logits, ori_res = net_r.encode_rois_with_ori(rx_all.half() if use_fp16 else rx_all)
                        n_syn = rx_syn.shape[0]
                        n_syn_flip = rx_syn_flip.shape[0]

                        n_rseq = len(rseq_toks_list)
                        seq_toks_all = rseq_toks_list + batch["syn_toks"]
                        if seq_toks_all:
                            if n_rseq > 0:
                                rseq_idx_t = torch.tensor(rseq_idx_list, dtype=torch.long, device=dev)
                                mem_seq = torch.cat([mem[rseq_idx_t], mem[n_real_rois : n_real_rois + n_syn]], dim=0)
                            else:
                                mem_seq = mem[n_real_rois : n_real_rois + n_syn]
                            tin_all, tout_all = _pack_seq2seq_targets(seq_toks_all, dev)
                            tin_all = _corrupt_tgt_in(tin_all, prob=0.12)
                            logits_all = net_r.decode_teacher(mem_seq, tin_all).float()
                            if n_rseq > 0:
                                loss_seq_real = F.cross_entropy(
                                    logits_all[:n_rseq].reshape(-1, net_r.vocab_size),
                                    tout_all[:n_rseq].reshape(-1),
                                    ignore_index=ATTN_PAD,
                                    label_smoothing=0.02,
                                )
                                loss_seq_syn = F.cross_entropy(
                                    logits_all[n_rseq:].reshape(-1, net_r.vocab_size),
                                    tout_all[n_rseq:].reshape(-1),
                                    ignore_index=ATTN_PAD,
                                    label_smoothing=0.02,
                                )
                                loss_seq = loss_seq_real + 0.55 * loss_seq_syn
                            else:
                                loss_seq = F.cross_entropy(
                                    logits_all.reshape(-1, net_r.vocab_size),
                                    tout_all.reshape(-1),
                                    ignore_index=ATTN_PAD,
                                    label_smoothing=0.02,
                                )
                        else:
                            loss_seq = torch.tensor(0.0, device=dev)

                        y_code = torch.cat([
                            torch.from_numpy(batch["real_y_code"]).to(dev),
                            syn_ic_t,
                            torch.zeros(n_syn_flip, device=dev),
                        ], dim=0)
                        v_code = torch.cat([
                            torch.from_numpy(batch["real_v_code"]).to(dev),
                            torch.ones(n_syn + n_syn_flip, dtype=torch.bool, device=dev),
                        ], dim=0).float()
                        n_p = ((y_code > 0.5).float() * v_code).sum()
                        n_n = ((y_code <= 0.5).float() * v_code).sum()
                        pw_c = (n_n / n_p.clamp_min(1.0)).clamp(0.1, 10.0)
                        bce_c = F.binary_cross_entropy_with_logits(code_logit.float(), y_code, pos_weight=pw_c, reduction="none")
                        loss_code = (((n_p > 0.5) & (n_n > 0.5)).float() * (bce_c * v_code).sum() / v_code.sum().clamp_min(1.0))

                        ori_sel_parts: list[torch.Tensor] = []
                        ori_tgt_parts: list[torch.Tensor] = []
                        if len(batch["real_ori_idx"]) > 0:
                            ori_sel_parts.append(torch.from_numpy(batch["real_ori_idx"]).to(dev))
                            ori_tgt_parts.append(torch.from_numpy(batch["real_ori_tgt"]).to(dev))
                        syn_pos_m = torch.nonzero(syn_ic_t > 0.5, as_tuple=False).squeeze(1)
                        if syn_pos_m.numel() > 0:
                            ori_sel_parts.append(n_real_rois + syn_pos_m)
                            ori_tgt_parts.append(syn_ang_t[syn_pos_m])
                        sf_pos_m = torch.nonzero(syn_ic_t[:n_syn_flip] > 0.5, as_tuple=False).squeeze(1)
                        if sf_pos_m.numel() > 0:
                            ori_sel_parts.append(n_real_rois + n_syn + sf_pos_m)
                            ori_tgt_parts.append(((syn_ang_t[sf_pos_m] + 360.0) % 360.0) - 180.0)
                        if ori_sel_parts:
                            ori_sel = torch.cat(ori_sel_parts, dim=0)
                            ori_tgt = torch.cat(ori_tgt_parts, dim=0)
                            loss_ori = _roi_ori_loss(ori_logits[ori_sel], ori_res[ori_sel], ori_tgt)
                        else:
                            loss_ori = torch.tensor(0.0, device=dev)

                        total = 2.50 * loss_seq + 1.00 * loss_code + 1.00 * loss_ori
                        accepted = trainer.step(total, clip_norm=2.0)

                        log_now = (step == 0) or ((step + 1) % 25 == 0) or ((step + 1) % log_every == 0) or (step + 1 == stage_steps)
                        if accepted and log_now:
                            for k, v in (("seq", float(loss_seq.item())), ("code", float(loss_code.item())), ("rori", float(loss_ori.item()))):
                                if math.isfinite(v):
                                    ema_loss[k] = v if k not in ema_loss else (0.75 * ema_loss[k] + 0.25 * v)

                        if (step + 1) % log_every == 0 or step + 1 == stage_steps:
                            print(
                                f"  [{stage_tag}:rec] step {step+1}/{stage_steps}: "
                                f"seq={ema_loss.get('seq', float('nan')):.3f} code={ema_loss.get('code', float('nan')):.3f} "
                                f"rori={ema_loss.get('rori', float('nan')):.3f} "
                                f"lr={lr_step:.1e} [{time.perf_counter()-t_r0:.1f}s]",
                                flush=True,
                            )
            finally:
                trainer.restore_fp32()
                del trainer
            net_r.eval()
            return net_r, ema_loss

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

            tr_pos_boxed = np.flatnonzero(is_train & ocr_elig & (is_code == 1) & has_box & np.isfinite(bw_arr) & np.isfinite(bh_arr) & np.isfinite(ba_arr))
            tr_neg = np.flatnonzero(is_train & ocr_elig & (is_code == 0))

            touches_set = set(int(i) for i in np.flatnonzero(touches_fi))
            synth.set_glyph_bank(full_bank.for_fold(fi, exclude_indices=touches_set))
            if len(tr_pos_boxed):
                synth.set_real_box_stats(bh_arr[tr_pos_boxed])
            else:
                synth._real_h_ft = None

            wt_aud = np.full(len(meta), 2.0, dtype=np.float32)
            sib_map_s1 = _build_sib_map(tr_pos_boxed, wx_arr, wy_arr, bw_arr, bh_arr, ba_arr, encoded, wt_aud)

            t_box0 = time.perf_counter()
            box_net, ema_box = _train_box_fold(fname, steps, seed + fi * 131, tr_pos_boxed, tr_neg, sib_map_s1)
            box_sec = time.perf_counter() - t_box0

            t_rec0 = time.perf_counter()
            rec_net, ema_rec = _train_rec_fold(fname, steps, seed + fi * 131, tr_pos_boxed, tr_neg)
            rec_sec = time.perf_counter() - t_rec0

            arrow = ArrowNet(in_ch=arrow_in_ch, width=ARROW_WIDTH).to(dev)
            if fname in existing_arrows:
                arrow.load_state_dict(existing_arrows[fname])
            else:
                _train_one_arrow_fold(
                    arrow, ex_arrow_items, leg_pos_arrows, fi, dev=dev, steps=arrow_steps, rng=rng,
                )

            # --- Strictly held-out outer-fold OOF evaluation & exact per-threshold calibration collection ---
            box_net.eval()
            rec_net.eval()
            arrow.eval()
            oof: dict = {
                "seq_ll": [], "seq_ti": [],
                "det_z": [], "code_z": [], "det_llr": [], "det_lltok": [], "det_canon_ll": [], "det_y": [], "det_is_prop": [],
                "ldr_z": [], "ldr_y": [],
                "thr_data": {
                    thr: {"det_z": [], "code_z": [], "det_llr": [], "det_lltok": [], "det_canon_ll": [], "det_y": [], "det_is_prop": []}
                    for thr in thr_grid
                },
            }
            val_idx = np.flatnonzero(is_val)
            ious, w_errs, h_errs, w_bias, h_bias, a_errs, c_errs = [], [], [], [], [], [], []
            boxed_hits_v, boxed_hits_g, gt_box_hits_v, gt_box_hits_g = [], [], [], []
            all_hits_v, all_hits_g = [], []

            fb_rad_d = max(2, int(round(24.0 / float(DENSE_FT_PER_PX))))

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
                    chunk_sz = 8 if use_w else 16
                    can_share_kv = type(rec_net) is CodeRecognizer
                    for s_i in range(0, len(grp_val), chunk_sz):
                        sl_v = grp_val[s_i : s_i + chunk_sz]
                        xp_v = _eval_crop_3ch(crops, sl_v, ppx, dev)
                        dense_v = box_net.forward_tta(xp_v, n_tta=DEFAULT_BOX_TTA)
                        dense_v_np = dense_v.cpu().numpy()

                        ori_reqs: list[tuple[int, float, float, float, float, float, tuple[str, bool]]] = []
                        gt_reqs: list[tuple[int, float, float, float, float, float, tuple[str, bool]]] = []
                        crop_plans: list[dict] = []

                        for bi_v, gi in enumerate(sl_v):
                            has_b = bool(has_box[gi] and np.isfinite(bw_arr[gi]) and np.isfinite(bh_arr[gi]) and np.isfinite(ba_arr[gi]))
                            dense_np = dense_v_np[bi_v]
                            tkey = (str(series_arr[gi]), bool(is_height[gi]))
                            _get_trie(*tkey)

                            prop_cache: list[tuple[dict, int]] = []

                            def _queue_prop(p_cand: dict) -> int:
                                for prev_p, prev_id in prop_cache:
                                    iv_c, _ = obb_overlap(
                                        prev_p["cx_px"] * 3.0, -prev_p["cy_px"] * 3.0, prev_p["w_ft"], prev_p["h_ft"], prev_p["angle_deg"],
                                        p_cand["cx_px"] * 3.0, -p_cand["cy_px"] * 3.0, p_cand["w_ft"], p_cand["h_ft"], p_cand["angle_deg"],
                                    )
                                    if iv_c >= 0.85:
                                        return prev_id
                                rid = len(ori_reqs)
                                ori_reqs.append((
                                    bi_v, float(p_cand["cx_px"]), float(p_cand["cy_px"]),
                                    float(p_cand["w_ft"]), float(p_cand["h_ft"]), float(p_cand["angle_deg"]), tkey,
                                ))
                                prop_cache.append((p_cand, rid))
                                return rid

                            c0, c1 = dppx // 2 - fb_rad_d, dppx // 2 + fb_rad_d
                            fb_dz = 0.5 * float(dense_np[0, c0:c1, c0:c1].mean()) + 0.5 * float(dense_np[1, c0:c1, c0:c1].max())
                            fb_rid_box: list[int | None] = [None]

                            def _queue_fb() -> int:
                                if fb_rid_box[0] is None:
                                    rw = float(bw_arr[gi]) if (is_code[gi] == 1 and has_b) else (240.0 if is_code[gi] == 1 else 160.0)
                                    rh = float(bh_arr[gi]) if (is_code[gi] == 1 and has_b) else (90.0 if is_code[gi] == 1 else 70.0)
                                    ra = float(ba_arr[gi]) if (is_code[gi] == 1 and has_b) else 0.0
                                    rid = len(ori_reqs)
                                    ori_reqs.append((bi_v, ctr, ctr, rw, rh, ra, tkey))
                                    fb_rid_box[0] = rid
                                return fb_rid_box[0]

                            props_by_thr: dict[float, list[dict]] = {thr: extract_proposals(dense_np, prob_thr=thr) for thr in thr_grid}
                            thr_entries: dict[float, tuple[int, float, bool]] = {}
                            for thr in thr_grid:
                                pt = props_by_thr[thr]
                                if is_code[gi] == 0:
                                    c_props = [p for p in pt if math.hypot(p["cx_px"] - ctr, p["cy_px"] - ctr) * DETECT_FT_PER_PX <= 60.0]
                                    if c_props:
                                        bp_t = max(c_props, key=lambda d: d["det_logit"])
                                        thr_entries[thr] = (_queue_prop(bp_t), float(bp_t["det_logit"]), True)
                                    else:
                                        thr_entries[thr] = (_queue_fb(), fb_dz, False)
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
                                        thr_entries[thr] = (_queue_prop(bp_t), float(bp_t["det_logit"]), True)
                                    else:
                                        thr_entries[thr] = (_queue_fb(), fb_dz, False)

                            plan: dict = {
                                "gi": gi, "has_b": has_b, "tkey": tkey, "fb_dz": fb_dz,
                                "thr_entries": thr_entries, "best_p": None, "best_iou": 0.0,
                                "gt_rid": None, "nom_rid": None, "nom_dz": fb_dz, "nom_is_pr": False,
                            }
                            if is_code[gi] != 0:
                                props = props_by_thr[0.30]
                                best_p = None
                                best_iou = 0.0
                                if has_b:
                                    gw_f, gh_f, ga_f = float(bw_arr[gi]), float(bh_arr[gi]), float(ba_arr[gi])
                                    for p in props:
                                        iou_v, _ = obb_overlap(0.0, 0.0, gw_f, gh_f, ga_f, (p["cx_px"] - ctr) * 3.0, (ctr - p["cy_px"]) * 3.0, p["w_ft"], p["h_ft"], p["angle_deg"])
                                        if iou_v > best_iou:
                                            best_iou = iou_v; best_p = p
                                    gt_rid = len(gt_reqs)
                                    gt_reqs.append((bi_v, ctr, ctr, gw_f, gh_f, ga_f, tkey))
                                    plan["gt_rid"] = gt_rid
                                else:
                                    c_props = [p for p in props if math.hypot(p["cx_px"] - ctr, p["cy_px"] - ctr) * DETECT_FT_PER_PX <= 75.0]
                                    if c_props:
                                        best_p = min(c_props, key=lambda d: math.hypot(d["cx_px"] - ctr, d["cy_px"] - ctr))
                                plan["best_p"] = best_p
                                plan["best_iou"] = best_iou
                                if best_p is not None:
                                    plan["nom_rid"] = _queue_prop(best_p)
                                    plan["nom_dz"] = float(best_p["det_logit"])
                                    plan["nom_is_pr"] = True
                                else:
                                    plan["nom_rid"] = _queue_fb()
                                    plan["nom_dz"] = fb_dz
                                    plan["nom_is_pr"] = False
                            crop_plans.append(plan)

                        n_ori = len(ori_reqs)
                        refined_ori: list[tuple[int, float, float, float, float, float, tuple[str, bool]]] = []
                        if n_ori > 0:
                            for r0 in range(0, n_ori, 64):
                                sl_r = ori_reqs[r0 : r0 + 64]
                                b_np = np.array([q[0] for q in sl_r], dtype=np.int64)
                                rx0 = roi_rotate_crops(
                                    xp_v, torch.from_numpy(b_np).to(dev),
                                    torch.tensor([q[1] for q in sl_r], dtype=torch.float32, device=dev),
                                    torch.tensor([q[2] for q in sl_r], dtype=torch.float32, device=dev),
                                    torch.tensor([q[3] for q in sl_r], dtype=torch.float32, device=dev),
                                    torch.tensor([q[4] for q in sl_r], dtype=torch.float32, device=dev),
                                    torch.tensor([math.radians(q[5]) for q in sl_r], dtype=torch.float32, device=dev),
                                    batch_idx_np=b_np,
                                )
                                deltas = rec_net.predict_roi_delta_deg(rx0).cpu().numpy()
                                for q, d_val in zip(sl_r, deltas):
                                    d_deg = float(d_val)
                                    a_fin = float(((q[5] + d_deg + 180.0) % 360.0) - 180.0)
                                    w_fin, h_fin = smooth_swap_wh(q[3], q[4], d_deg)
                                    refined_ori.append((q[0], q[1], q[2], w_fin, h_fin, a_fin, q[6]))

                        all_final_reqs = refined_ori + gt_reqs
                        n_tot = len(all_final_reqs)
                        mem_all_list: list[torch.Tensor] = []
                        cz_all = np.zeros(n_tot, dtype=np.float64)
                        g_str_all = [""] * n_tot
                        g_ll_all = np.zeros(n_tot, dtype=np.float64)
                        tf_all: list[list[tuple[int, float]]] = [[] for _ in range(n_tot)]
                        if n_tot > 0:
                            for r0 in range(0, n_tot, 64):
                                sl_r = all_final_reqs[r0 : r0 + 64]
                                m_sz = len(sl_r)
                                b_np = np.array([q[0] for q in sl_r], dtype=np.int64)
                                rx_b = roi_rotate_crops(
                                    xp_v, torch.from_numpy(b_np).to(dev),
                                    torch.tensor([q[1] for q in sl_r], dtype=torch.float32, device=dev),
                                    torch.tensor([q[2] for q in sl_r], dtype=torch.float32, device=dev),
                                    torch.tensor([q[3] for q in sl_r], dtype=torch.float32, device=dev),
                                    torch.tensor([q[4] for q in sl_r], dtype=torch.float32, device=dev),
                                    torch.tensor([math.radians(q[5]) for q in sl_r], dtype=torch.float32, device=dev),
                                    batch_idx_np=b_np,
                                )
                                mem_b, cz_b = rec_net.encode_rois(rx_b)
                                mem_all_list.append(mem_b)
                                cz_all[r0 : r0 + m_sz] = cz_b.cpu().numpy().astype(np.float64)
                                if can_share_kv:
                                    kvs_b = rec_net.precompute_mem_kv(mem_b)
                                    gs_b, gll_b = rec_net.greedy_decode_mem(mem_b, mem_kvs=kvs_b)
                                else:
                                    kvs_b = None
                                    gs_b, gll_b = rec_net.greedy_decode_mem(mem_b)
                                for j in range(m_sz):
                                    g_str_all[r0 + j] = gs_b[j]
                                    g_ll_all[r0 + j] = float(gll_b[j])
                                by_tkey: dict[tuple[str, bool], list[int]] = {}
                                for j, q in enumerate(sl_r):
                                    by_tkey.setdefault(q[6], []).append(j)
                                for tk, loc_idxs in by_tkey.items():
                                    tr_k = _get_trie(*tk)
                                    if len(loc_idxs) == m_sz:
                                        tf_g = rec_net.decode_beam_trie(mem_b, tr_k, beam_trie=6, mem_kvs=kvs_b)
                                    else:
                                        idx_t = torch.tensor(loc_idxs, dtype=torch.long, device=dev)
                                        kv_g = [(k[idx_t], v[idx_t]) for k, v in kvs_b] if kvs_b is not None else None
                                        tf_g = rec_net.decode_beam_trie(mem_b[idx_t], tr_k, beam_trie=6, mem_kvs=kv_g)
                                    for loc_j, beams_j in zip(loc_idxs, tf_g):
                                        tf_all[r0 + loc_j] = beams_j
                        mem_all = torch.cat(mem_all_list, dim=0) if mem_all_list else None

                        ori_res: list[tuple[str, str, float, float, float, dict[int, float], float]] = []
                        for rid in range(n_ori):
                            tr_r = _get_trie(*refined_ori[rid][6])
                            cs_r, _, lltok_r, llr_r, cll_r = marginalize_trie_beam(
                                tf_all[rid], tr_r, tau_seq=1.0, k=1, free_ll=float(g_ll_all[rid]),
                            )
                            ori_res.append((cs_r[0], g_str_all[rid], float(cz_all[rid]), llr_r, lltok_r, cll_r, float(refined_ori[rid][5])))

                        for plan in crop_plans:
                            gi = plan["gi"]
                            has_b = plan["has_b"]
                            trie = _get_trie(*plan["tkey"])
                            thr_entries = plan["thr_entries"]

                            for thr in thr_grid:
                                rid_t, dz_t, is_pr_t = thr_entries[thr]
                                _, _, cz_t, llr_t, lltok_t, cll_t, _ = ori_res[rid_t]
                                td = oof["thr_data"][thr]
                                td["det_z"].append(dz_t); td["code_z"].append(cz_t)
                                td["det_llr"].append(llr_t); td["det_lltok"].append(lltok_t)
                                td["det_canon_ll"].append(tuple(sorted(cll_t.values(), reverse=True)))
                                td["det_y"].append(0.0 if is_code[gi] == 0 else 1.0); td["det_is_prop"].append(is_pr_t)

                            if is_code[gi] == 0:
                                td30 = oof["thr_data"][0.30]
                                oof["det_z"].append(td30["det_z"][-1]); oof["code_z"].append(td30["code_z"][-1])
                                oof["det_llr"].append(td30["det_llr"][-1]); oof["det_lltok"].append(td30["det_lltok"][-1])
                                oof["det_canon_ll"].append(td30["det_canon_ll"][-1])
                                oof["det_y"].append(0.0); oof["det_is_prop"].append(td30["det_is_prop"][-1])
                            else:
                                gt = code_arr[gi]
                                best_p = plan["best_p"]
                                best_iou = plan["best_iou"]
                                if has_b:
                                    gw_f, gh_f, ga_f = float(bw_arr[gi]), float(bh_arr[gi]), float(ba_arr[gi])
                                    ious.append(best_iou)
                                    if best_p is not None:
                                        w_errs.append(abs(best_p["w_ft"] - gw_f))
                                        h_errs.append(abs(best_p["h_ft"] - gh_f))
                                        w_bias.append(best_p["w_ft"] - gw_f)
                                        h_bias.append(best_p["h_ft"] - gh_f)
                                        c_errs.append(math.hypot(best_p["cx_px"] - ctr, best_p["cy_px"] - ctr) * DETECT_FT_PER_PX)
                                    gt_idx = n_ori + int(plan["gt_rid"])
                                    cs_gt, _, _, _, _ = marginalize_trie_beam(tf_all[gt_idx], trie)
                                    gt_box_hits_v.append(1.0 if cs_gt[0] == gt else 0.0)
                                    gt_box_hits_g.append(1.0 if g_str_all[gt_idx] == ctc_arr[gi] else 0.0)

                                nom_rid = int(plan["nom_rid"])
                                pred_v, pred_g, cz_v, llr_v, lltok_v, canon_ll, ref_ang = ori_res[nom_rid]
                                dz_v, is_pr = plan["nom_dz"], plan["nom_is_pr"]
                                if best_p is not None and has_b:
                                    a_errs.append(abs(((ref_ang - ga_f + 180.0) % 360.0) - 180.0))

                                oof["det_z"].append(dz_v); oof["code_z"].append(cz_v)
                                oof["det_llr"].append(llr_v); oof["det_lltok"].append(lltok_v)
                                oof["det_canon_ll"].append(tuple(sorted(canon_ll.values(), reverse=True)))
                                oof["det_y"].append(1.0); oof["det_is_prop"].append(is_pr)

                                det_matched = (best_p is not None) and ((not has_b) or (best_iou >= 0.30))
                                if gt in trie.canon_to_idx and det_matched and has_b:
                                    ti_gt = trie.canon_to_idx[gt]
                                    canon_ll_seq = dict(canon_ll)
                                    if ti_gt not in canon_ll_seq:
                                        assert mem_all is not None
                                        sp_toks_gt = [trie.spelling_tokens[si] for si in trie.canon_to_spellings[ti_gt]]
                                        lls_gt = rec_net.score_forced_mem(mem_all[nom_rid : nom_rid + 1], sp_toks_gt)
                                        m_gt = max(lls_gt)
                                        canon_ll_seq[ti_gt] = float(m_gt + math.log(max(sum(math.exp(max(-60.0, v - m_gt)) for v in lls_gt), 1e-12)))
                                    oof["seq_ll"].append(canon_ll_seq)
                                    oof["seq_ti"].append(ti_gt)

                                hit_v = 1.0 if (det_matched and pred_v == gt) else 0.0
                                hit_g = 1.0 if (det_matched and pred_g == ctc_arr[gi]) else 0.0
                                all_hits_v.append(hit_v); all_hits_g.append(hit_g)
                                if has_b:
                                    boxed_hits_v.append(hit_v); boxed_hits_g.append(hit_g)
                        del xp_v, dense_v, mem_all, mem_all_list

                val_ex_f = [it for it in ex_arrow_items if int(it["fold"]) == fi]
                fz_a, fy_a, _, _, fcnt_a = eval_oof_arrow_fold(arrow, val_ex_f, dev)
                oof["ldr_z"].extend(fz_a.tolist())
                oof["ldr_y"].extend(fy_a.tolist())
                oof["ldr_gt_total"] = fcnt_a["gt_total"]
                oof["ldr_gt_matched"] = fcnt_a["gt_matched"]
                oof["ldr_neg_codes"] = fcnt_a["neg_codes"]
                oof["ldr_neg_cand"] = fcnt_a["neg_cand"]

            for k in ("det_z", "code_z", "det_llr", "det_lltok", "det_y", "ldr_z", "ldr_y"):
                oof[k] = np.asarray(oof[k], dtype=np.float64)
            oof["det_is_prop"] = np.asarray(oof["det_is_prop"], dtype=bool)
            for thr in thr_grid:
                td = oof["thr_data"][thr]
                for k in ("det_z", "code_z", "det_llr", "det_lltok", "det_y"):
                    td[k] = np.asarray(td[k], dtype=np.float64)
                td["det_is_prop"] = np.asarray(td["det_is_prop"], dtype=bool)

            m_dict = {
                "fold": fname,
                "loss_box": round(ema_box.get("box", 0.0), 4),
                "loss_corner": round(ema_box.get("corner", 0.0), 4),
                "loss_seq": round(ema_rec.get("seq", 0.0), 4),
                "loss_code": round(ema_rec.get("code", 0.0), 4),
                "box_n": int(len(ious)),
                "box_mean_iou": round(float(np.mean(ious)), 4) if ious else None,
                "box_iou50": round(float(np.mean([v >= 0.50 for v in ious])), 4) if ious else None,
                "box_ctr_p50_ft": round(float(np.median(c_errs)), 1) if c_errs else None,
                "box_w_mae_ft": round(float(np.mean(w_errs)), 1) if w_errs else None,
                "box_h_mae_ft": round(float(np.mean(h_errs)), 1) if h_errs else None,
                "box_w_bias_ft": round(float(np.mean(w_bias)), 1) if w_bias else None,
                "box_h_bias_ft": round(float(np.mean(h_bias)), 1) if h_bias else None,
                "box_ang_mae_deg": round(float(np.mean(a_errs)), 1) if a_errs else None,
                "box_flip90_rate": round(float(np.mean([v > 90.0 for v in a_errs])), 4) if a_errs else None,
                "gt_box_vocab_acc": round(float(np.mean(gt_box_hits_v)), 4) if gt_box_hits_v else None,
                "gt_box_greedy_acc": round(float(np.mean(gt_box_hits_g)), 4) if gt_box_hits_g else None,
                "e2e_boxed_vocab_acc": round(float(np.mean(boxed_hits_v)), 4) if boxed_hits_v else None,
                "e2e_boxed_greedy_acc": round(float(np.mean(boxed_hits_g)), 4) if boxed_hits_g else None,
                "e2e_all_pos_n": int(len(all_hits_v)),
                "e2e_all_vocab_acc": round(float(np.mean(all_hits_v)), 4) if all_hits_v else None,
                "box_seconds": round(box_sec, 1),
                "rec_seconds": round(rec_sec, 1),
                "seconds": round(time.perf_counter() - t0, 1),
            }
            ckpts.append({
                "arch": SPOTTER_ARCH,
                "box_state": {k: v.cpu() for k, v in box_net.state_dict().items()},
                "rec_state": {k: v.cpu() for k, v in rec_net.state_dict().items()},
                "arrow_state": {k: v.cpu() for k, v in arrow.state_dict().items()},
                "box_width": DEFAULT_BOX_WIDTH,
                "dense_stride": DENSE_STRIDE,
                "patch_px": PATCH_PX,
                "rec_dm": DEFAULT_REC_DM,
                "rec_heads": DEFAULT_REC_HEADS,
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
            print(f"CodeNet [{fname}]: {m_dict}", flush=True)
            del box_net, rec_net, arrow
            gc.collect()
            if dev.type == "mps":
                torch.mps.empty_cache()

    cals, cal_diag = fit_nested_spotter_calibration(oof_list, pi_map_leader=pi_map_ldr)
    for fi, fname in enumerate(paths.OCR_FOLDS):
        ckpts[fi]["calibration"] = cals[fi]
        summary[fname]["calibration"] = cals[fi]
        torch.save(ckpts[fi], part / f"codenet_{fname}.pt")
    print(f"CodeNet Nested OOF calibration: {cal_diag}", flush=True)

    out_summary = {
        "source": "human_audited_boxes_plus_real_glyphbank_and_synth_scenes",
        "arch": SPOTTER_ARCH,
        "kdtree_version": grid.OCR_KDTREE_VERSION,
        "kdtree_leaves": len(grid.OCR_KDTREE_LEAVES),
        "samples": int(len(meta)),
        "calibration_oof": cal_diag,
        "folds": summary,
    }
    (part / "training.json").write_text(json.dumps(out_summary, indent=1) + "\n")
    runs.replace_folder(part, target)
    return out_summary
