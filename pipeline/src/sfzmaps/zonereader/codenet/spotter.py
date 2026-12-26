"""Unified End-to-End Inference (`ZoneSpotter v3` + `ArrowNet v5`) over `InkNet v5` — ZERO LLM!

Reads held-out 4-fold checkpoints from `data/zonereader/codenet/` and writes both
`prints/prints.parquet` and `codenet/scores.npz` atomically in one pass (`spot_series`).
"""
from __future__ import annotations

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
    ARROW_IN_SIZE,
    ARROW_MAX_TIPS,
    ARROW_WIDTH,
    ArrowNet,
    _dedupe_shared_arrow_tips,
    _infer_arrow_tta4,
    _promote_active_arrow_tips,
    extract_arrow_crop_7ch,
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
    DENSE_STRIDE,
    DETECT_FT_PER_PX,
    FALLBACK_ANGLES_4,
    HALO_FT,
    INFER_OVERLAP_PX,
    INFER_TILE_PX,
    MAX_PARCEL_DIST_FT,
    PATCH_PX,
    ROI_H,
    ROI_W,
    SPOTTER_ARCH,
    SPOTTER_IN_CH,
    ZoneSpotter,
    _box_touches_fold,
    _roi_framing_scalar,
    extract_proposals,
    roi_rotate_differentiable,
)

log = logging.getLogger(__name__)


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


def load_spotter_models(model_dir: Path | None = None, device: torch.device | None = None) -> list[tuple[ZoneSpotter, ArrowNet, dict[str, float]]]:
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
                "retrain ArrowNet with `arrow.retrain_arrownet()` or `sfzmaps zonereader codenet-train`"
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
    """Run tiled stride-2 `ZoneSpotter v3` (`forward_dense_tta4` by default) on 3-ch `[raw, text_all, zbd]`
    at `3.0 ft/px`, padding odd dims cleanly across all 3 channels so the final row/col is never dropped!"""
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
        if (raw_3ft[y0 : min(H, y0 + tile), x0 : min(W, x0 + tile)].max() > 0 or text_im[y0 : min(H, y0 + tile), x0 : min(W, x0 + tile)].max() > 0)
        and (active_mask is None or active_mask[y0 : min(H, y0 + tile), x0 : min(W, x0 + tile)].any())
    ]

    for s_i in range(0, len(active), batch_size):
        chunk = active[s_i : s_i + batch_size]
        B = len(chunk)
        batch = np.zeros((B, SPOTTER_IN_CH, tile, tile), dtype=np.float32)
        for bi, (y0, x0) in enumerate(chunk):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            batch[bi, 0, : y1 - y0, : x1 - x0] = raw_3ft[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
            batch[bi, 1, : y1 - y0, : x1 - x0] = text_im[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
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
    raw_3ft: np.ndarray,
    props: list[dict],
    series: str,
    device: torch.device,
    text_3ft: np.ndarray | None = None,
    trie: EraTrie | None = None,
) -> list[dict]:
    """Run batched proportional 3-ch `RoIRotate` (`[raw, text_all, mask]`) + `encode_rois` (`is_code_head`
    picks upright orientation from `(angle, angle+180°)` or `FALLBACK_ANGLES_4` when `orient_conf < 0.50`,
    breaking ambiguous ties within 3.0 logits using Trie beam + free greedy `seq_llr`)!"""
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
    Hd, Wd = u1_np.shape[1], u1_np.shape[2]
    N = len(props)
    best_pc = np.zeros(N, dtype=np.float64)
    best_cs: list[list[str]] = [[""] * 3 for _ in range(N)]
    best_ps: list[list[float]] = [[0.0] * 3 for _ in range(N)]
    win_ang = np.array([float(p["angle_deg"]) for p in props], dtype=np.float64)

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

        r_sub = raw_3ft[y0:y1, x0:x1]
        t_sub = text_im[y0:y1, x0:x1]
        if r_sub.shape != (th_px, tw_px):
            pair_pad = np.zeros((2, th_px, tw_px), dtype=np.float32)
            pair_pad[0, : r_sub.shape[0], : r_sub.shape[1]] = r_sub.astype(np.float32) * (1.0 / 255.0)
            pair_pad[1, : t_sub.shape[0], : t_sub.shape[1]] = t_sub.astype(np.float32) * (1.0 / 255.0)
            tr_loc = torch.from_numpy(pair_pad).unsqueeze(0)
        else:
            tr_loc = torch.from_numpy(np.stack([r_sub, t_sub], axis=0).astype(np.float32) * (1.0 / 255.0)).unsqueeze(0)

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

    def _run_group(group_idx: list[int], angs_fn) -> None:
        if not group_idx:
            return
        k_ang = len(angs_fn(props[group_idx[0]]))
        step_p = max(1, 64 // k_ang)
        for s in range(0, len(group_idx), step_p):
            sub_p = group_idx[s : s + step_p]
            m_p = len(sub_p)
            pairs = []
            cand_angs = []
            for pi in sub_p:
                as_i = angs_fn(props[pi])
                cand_angs.append(as_i)
                for a in as_i:
                    pairs.append(_crop_roi_cpu(props[pi], a))
            rx = torch.cat([p[0] for p in pairs], dim=0).to(device)
            ru = torch.cat([p[1] for p in pairs], dim=0).to(device)
            mem, cz = net.encode_rois(rx, ru)
            cz_np = cz.view(m_p, k_ang).cpu().numpy().astype(np.float64)

            # Decode top-1 orientation by `code_z` + runner-up ONLY when within 3.0 logits (ambiguous ties!)
            dec_flat: list[int] = []
            dec_meta: list[tuple[int, int, float, float]] = []  # (j, pi, ang, cz)
            for j, pi in enumerate(sub_p):
                order = np.argsort(-cz_np[j])
                k0 = int(order[0])
                dec_flat.append(j * k_ang + k0)
                dec_meta.append((j, pi, float(cand_angs[j][k0]), float(cz_np[j, k0])))
                if k_ang >= 2:
                    k1 = int(order[1])
                    if (cz_np[j, k0] - cz_np[j, k1]) < 3.0:
                        dec_flat.append(j * k_ang + k1)
                        dec_meta.append((j, pi, float(cand_angs[j][k1]), float(cz_np[j, k1])))

            mem_dec = mem.index_select(0, torch.tensor(dec_flat, dtype=torch.long, device=device))
            tf_b = net.decode_beam_trie(mem_dec, era_trie, beam_trie=6)
            _, free_lls = net.greedy_decode_mem(mem_dec)

            best_j_score = np.full(m_p, -1e18, dtype=np.float64)
            for idx_d, (j, pi, ang_d, cz_d) in enumerate(dec_meta):
                cs, ps, lltok_d, llr_d, canon_ll_d = marginalize_trie_beam(tf_b[idx_d], era_trie, tau_seq=tau_seq, k=3, free_ll=float(free_lls[idx_d]))
                lpseq_d = math.log(max(float(ps[0]), 1e-4))
                pc_d = float(_sigmoid(w_det * float(props[pi]["det_logit"]) + w_code * cz_d + w_llr * llr_d + w_lltok * lltok_d + w_pseq * lpseq_d + b_code))
                # Use uncalibrated `tau=1.0` top-1 probability in orientation selection to match OOF calibration exactly!
                if canon_ll_d:
                    v_raw = np.fromiter(canon_ll_d.values(), dtype=np.float64)
                    m_raw = float(v_raw.max())
                    p1_raw = 1.0 / max(float(np.exp(np.clip(v_raw - m_raw, -60.0, 0.0)).sum()), 1.0)
                else:
                    p1_raw = 0.0
                joint_d = float(_sigmoid(cz_d)) * p1_raw * math.exp(max(-20.0, min(0.0, llr_d)))
                if joint_d > best_j_score[j]:
                    best_j_score[j] = joint_d
                    win_ang[pi] = ang_d
                    best_pc[pi] = pc_d
                    best_cs[pi] = cs
                    best_ps[pi] = ps

    ori_idx = [i for i, p in enumerate(props) if p["orient_conf"] >= 0.50]
    iso_idx = [i for i, p in enumerate(props) if p["orient_conf"] < 0.50]
    _run_group(ori_idx, lambda p: (float(p["angle_deg"]), float(p["angle_deg"]) + 180.0))
    _run_group(iso_idx, lambda _p: FALLBACK_ANGLES_4)

    out: list[dict] = []
    for i, p in enumerate(props):
        pc_i = float(best_pc[i])
        d = dict(p)
        d["angle_deg"] = float(((win_ang[i] + 180.0) % 360.0) - 180.0)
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
    """Run ONE unified end-to-end `ZoneSpotter v3` (+ `ArrowNet v5`) pass over `series`, writing BOTH
    `prints/prints.parquet` AND `codenet/scores.npz` atomically!"""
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

    lot_bin = (lots_.lot >= 0).astype(np.uint8)
    rad_lot_px = int(math.ceil(MAX_PARCEL_DIST_FT / grid.FT_PER_PX))
    k_lot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad_lot_px + 1, 2 * rad_lot_px + 1))
    valid_lot_grid = cv2.dilate(lot_bin, k_lot) > 0
    gh, gw = valid_lot_grid.shape

    rows_pr: list[dict] = []
    rows_sc: list[dict] = []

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

            print(f"ZoneSpotter v3 [{s}] {sh} ({w_s}x{h_s}): unified 3-ch GN + TTA-4x detection + reading...", flush=True)
            t_sh = time.perf_counter()
            w_3ch = _warp_sheet_3ft(tr, np.stack([ink_u8, text_u8, zbd_u8], axis=-1), minx, maxy, W_3, H_3)
            w_raw, w_text, w_zbd = w_3ch[..., 0], w_3ch[..., 1], w_3ch[..., 2]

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
                    sp_net, w_raw, dev, active_mask=active_f, text_3ft=w_text, zbd_3ft=w_zbd, tta4=True,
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
                scored_f = recognize_proposals_on_features(sp_net, cal, u1_f, w_raw, cand_props, s, dev, text_3ft=w_text, trie=era_trie)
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
        "flagged_leaders": int(((p_ldr >= 0.5) & (p_not < labels.NON_CODE_CUTOFF)).sum()),
        "flagged_non_codes": int((p_not >= labels.NON_CODE_CUTOFF).sum()),
        "kept_codes": int((p_not < labels.NON_CODE_CUTOFF).sum()),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (part_sc / "summary.json").write_text(json.dumps(sc_summary, indent=1) + "\n")
    runs.replace_folder(part_sc, sc_dir)
    print(f"ZoneSpotter v3 [{s}]: {sc_summary}", flush=True)
    return sc_summary
