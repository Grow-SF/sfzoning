"""Train the 4 quarter-held-out `WallMapNet` models on `2000-digital-zoning` (`sfzmaps zonereader boundary`).

Uses `InkNet` (`[x_raw, x_zbd, x_blk, x_txt]` at fixed `3.0 ft/px`) with zero legacy `find` dependency,
length-invariant crossing BCE (`0.5 * max + 0.5 * top3_mean`), uniform crop sampling, cross-era
stroke-width / text-overlap / `zbd -> blk` continuity augmentation, and vectorized `_WallEMA`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sfzmaps import gpu
from sfzmaps.find import device as find_device
from sfzmaps.zonereader import lots as lots_mod, paths, runs
from sfzmaps.zonereader.boundary import cuts as cuts_mod, model as model_mod
from sfzmaps.zonereader.codenet import inknet as inknet_mod

log = logging.getLogger(__name__)

CROP_SIZE = 384
MARGIN = 8
MAX_CUT_STEPS = 128
GRID_CELL = 256
DEFAULT_STEPS = 1000
DEFAULT_BATCH_SIZE = 6
DEFAULT_LR = 1e-3
DEFAULT_SEED = 42
EVAL_EVERY = 200
MAX_CUTS_PER_CROP = 768


class _WallEMA:
    """Vectorized MPS-friendly EMA using `torch._foreach_lerp_`."""

    def __init__(self, net: model_mod.WallMapNet, max_decay: float = 0.992):
        self.max_decay = float(max_decay)
        self.shadow = {k: v.detach().clone() for k, v in net.state_dict().items()}
        self._float_keys = [k for k, v in self.shadow.items() if v.is_floating_point()]
        self._nonfloat_keys = [k for k, v in self.shadow.items() if not v.is_floating_point()]
        self._shadow_floats = [self.shadow[k] for k in self._float_keys]
        self.updates = 0

    @torch.no_grad()
    def update(self, net: model_mod.WallMapNet) -> None:
        self.updates += 1
        d = min(self.max_decay, float(1 + self.updates) / float(10 + self.updates))
        sd = net.state_dict()
        if self._shadow_floats:
            torch._foreach_lerp_(self._shadow_floats, [sd[k].detach() for k in self._float_keys], 1.0 - d)
        for k in self._nonfloat_keys:
            self.shadow[k].copy_(sd[k].detach())

    def state_dict_cpu(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.shadow.items()}


class SheetData:
    """In-memory `(4, H3, W3)` uint8 `[raw, zbd, blk, txt]` at `3.0 ft/px` + spatially binned crossings."""

    def __init__(self, series: str, sheet: str, sheet_cuts: dict[str, np.ndarray], device: str | None = None):
        self.series = series
        self.sheet = sheet
        ink_u8, layers_u8, _, tr = inknet_mod.load_ink_stripped_and_transform(series, sheet, device=device)
        fpp = inknet_mod.sheet_ft_per_px(tr, ink_u8.shape)
        self.arr4, _ = model_mod.pack_sheet_4ch(ink_u8, layers_u8, fpp)
        _, self.h, self.w = self.arr4.shape

        self.p0 = sheet_cuts["p0"].astype(np.float32)
        self.p1 = sheet_cuts["p1"].astype(np.float32)
        self.says = sheet_cuts["says"].astype(bool)
        self.is_street = sheet_cuts["is_street"].astype(bool)
        self.qa = sheet_cuts["qa"].astype(np.int8)
        self.qb = sheet_cuts["qb"].astype(np.int8)

        mid = 0.5 * (self.p0 + self.p1)
        self.nx = (self.w + GRID_CELL - 1) // GRID_CELL
        self.ny = (self.h + GRID_CELL - 1) // GRID_CELL
        gx = np.clip((mid[:, 0] // GRID_CELL).astype(np.int32), 0, self.nx - 1)
        gy = np.clip((mid[:, 1] // GRID_CELL).astype(np.int32), 0, self.ny - 1)
        cell = gy * self.nx + gx
        self.cell_order = np.argsort(cell, kind="stable").astype(np.int32)
        counts = np.bincount(cell, minlength=self.nx * self.ny)
        self.cell_starts = np.zeros(self.nx * self.ny + 1, dtype=np.int32)
        np.cumsum(counts, out=self.cell_starts[1:])

    def query_box(self, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        gx0 = max(0, int(x0 // GRID_CELL))
        gx1 = min(self.nx - 1, int(x1 // GRID_CELL))
        gy0 = max(0, int(y0 // GRID_CELL))
        gy1 = min(self.ny - 1, int(y1 // GRID_CELL))
        chunks = []
        for gy in range(gy0, gy1 + 1):
            base = gy * self.nx
            s = self.cell_starts[base + gx0]
            e = self.cell_starts[base + gx1 + 1]
            if e > s:
                chunks.append(self.cell_order[s:e])
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)


def apply_d4(img: np.ndarray, p0: np.ndarray, p1: np.ndarray, k: int, flip_x: bool, sz: int):
    if k:
        img = np.rot90(img, k=k, axes=(1, 2))
        for _ in range(k):
            p0 = np.stack([p0[:, 1], (sz - 1) - p0[:, 0]], axis=-1)
            p1 = np.stack([p1[:, 1], (sz - 1) - p1[:, 0]], axis=-1)
    if flip_x:
        img = img[:, :, ::-1]
        p0 = np.stack([(sz - 1) - p0[:, 0], p0[:, 1]], axis=-1)
        p1 = np.stack([(sz - 1) - p1[:, 0], p1[:, 1]], axis=-1)
    return np.ascontiguousarray(img), p0, p1


_OCCL_TEXTS = (
    "RH-1", "RH-2", "RH-3", "RM-1", "RM-2", "NC-1", "NC-2", "NC-3", "C-2", "C-3-O", "OS", "P",
    "R-2", "R-3", "R-4", "40-X", "50-X", "80-X", "80-130-X", "240-H", "250-S", "300-S", "350-S",
    "VALENCIA", "MISSION", "PERALTA AVE.", "SEVENTEENTH ST.", "POST ST.", "GEARY BLVD.",
    "HARRISON ST.", "SYCAMORE", "CLARION", "ALBION ST.", "270", "286", "3576", "5353",
)
_FONTS_CACHE: list[str] | None = None


def _stamp_text_occlusions(
    out: np.ndarray, p0: np.ndarray, p1: np.ndarray, says: np.ndarray, rng: np.random.Generator
) -> None:
    """Stamp synthetic SF-style codes & street names directly over positive walls and open interiors.

    Crucially, keep `x_zbd` (`out[1]`) intact on overlapping walls most of the time (matching the real
    non-mutually-exclusive `InkNet` channels where BOTH `zbd=1` and `txt=1` on shared text/wall pixels!),
    so `WallMapNet` learns NEVER to carve text out of a solid wall while still erasing isolated text!"""
    global _FONTS_CACHE
    if _FONTS_CACHE is None:
        _FONTS_CACHE = inknet_mod._available_fonts()
    if not _FONTS_CACHE:
        return
    h, w = out.shape[1], out.shape[2]
    canvas = np.zeros((h, w), dtype=np.uint8)
    pos_i = np.flatnonzero(says)
    n_on_wall = int(rng.integers(3, 8)) if len(pos_i) else 0
    n_random = int(rng.integers(2, 5))
    for k in range(n_on_wall + n_random):
        if k < n_on_wall:
            ci = int(pos_i[rng.integers(len(pos_i))])
            cx = float(0.5 * (p0[ci, 0] + p1[ci, 0]) + rng.uniform(-10.0, 10.0))
            cy = float(0.5 * (p0[ci, 1] + p1[ci, 1]) + rng.uniform(-10.0, 10.0))
        else:
            cx = float(rng.uniform(24.0, w - 24.0))
            cy = float(rng.uniform(24.0, h - 24.0))
        txt = str(rng.choice(_OCCL_TEXTS))
        fp = str(rng.choice(_FONTS_CACHE))
        fs = int(rng.integers(11, 21)) if (" " in txt or "." in txt) else int(rng.integers(14, 38))
        ang = float(rng.choice([0.0, 0.0, 90.0, 90.0, -90.0, float(rng.uniform(-45.0, 45.0))]))
        inknet_mod._draw_rotated_text(canvas, txt, cx, cy, ang, inknet_mod._get_font(fp, fs), stroke_w=int(rng.choice([1, 2])))
    if canvas.any():
        t_f = canvas.astype(np.float32) * (1.0 / 255.0)
        out[0] = np.maximum(out[0], t_f)
        out[3] = np.maximum(out[3], t_f)
        # Keep `x_zbd` intact 70% of the time (teaching WallMapNet that `(x_zbd=1, x_txt=1)` on a wall stays wall!),
        # and lightly attenuate only on the stroke 30% of the time to tolerate mild residual InkNet dip.
        if rng.random() < 0.30:
            out[1] = out[1] * (1.0 - float(rng.uniform(0.35, 0.75)) * t_f)


def _swap_zbd_to_blk_gaps(
    out: np.ndarray, p0: np.ndarray, p1: np.ndarray, says: np.ndarray, rng: np.random.Generator
) -> None:
    """Simulate local `InkNet` `zbd -> blk` channel misrouting over short (`14-36 px`) stretches of positive walls
    (as happens at narrow street intersections or alley centerlines) while keeping `x_raw` unbroken, so `WallMapNet`
    learns to bridge short `zbd -> blk` dropouts along continuous raw ink without firing on ordinary block lines."""
    pos_i = np.flatnonzero(says)
    if len(pos_i) == 0:
        return
    h, w = out.shape[1], out.shape[2]
    mask = np.zeros((h, w), dtype=np.float32)
    n_gaps = int(rng.integers(2, 5))
    for _ in range(n_gaps):
        ci = int(pos_i[rng.integers(len(pos_i))])
        cx = int(round(0.5 * (p0[ci, 0] + p1[ci, 0])))
        cy = int(round(0.5 * (p0[ci, 1] + p1[ci, 1])))
        rx = int(rng.integers(7, 19))
        ry = int(rng.integers(7, 19))
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 1.0, thickness=-1)
    if mask.any():
        soft = cv2.boxFilter(mask, -1, (5, 5), normalize=True)
        drop = float(rng.uniform(0.75, 1.0)) * soft
        moved = out[1] * drop
        out[2] = np.maximum(out[2], moved)
        out[1] = out[1] - moved


def augment_ratio_preserving(
    img: np.ndarray,
    rng: np.random.Generator,
    p0: np.ndarray | None = None,
    p1: np.ndarray | None = None,
    says: np.ndarray | None = None,
    allow_thin: bool = True,
) -> np.ndarray:
    """Cross-era appearance + stroke-width jitter bridging fat 1-bit 2000-zoning (`~9 px` walls) to thinner
    `1960`/`1968`/`2000-height` scans (`~5.5-7.5 px` walls), plus synthetic text-over-wall overlap and
    local `zbd -> blk` channel-swap continuity training."""
    out = img.copy()
    # Mild 1-pass stroke thinning (only when not already downscaled!) so WallMapNet covers 5.5-7.5 px 1960/1968/height
    # walls cleanly without ever erasing thinner 2000-zoning curves to zero!
    if allow_thin and rng.random() < 0.35:
        k_wall = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_blk = np.ones((2, 2), np.uint8)
        out[1] = cv2.erode(out[1], k_wall, iterations=1)
        out[2] = cv2.erode(out[2], k_blk, iterations=1)
        out[3] = cv2.erode(out[3], k_blk, iterations=1)
        out[0] = np.maximum(cv2.erode(out[0], k_wall, iterations=1), np.maximum(out[2], out[3]))
    if p0 is not None and p1 is not None and says is not None and rng.random() < 0.60:
        _stamp_text_occlusions(out, p0, p1, says, rng)
    if p0 is not None and p1 is not None and says is not None and rng.random() < 0.45:
        _swap_zbd_to_blk_gaps(out, p0, p1, says, rng)
    if rng.random() < 0.70:
        raw = out[0]
        if rng.random() < 0.45:
            raw = cv2.GaussianBlur(raw, (0, 0), sigmaX=float(rng.uniform(0.3, 0.85)))
        gain = float(rng.uniform(0.75, 1.05))
        bias = float(rng.uniform(0.0, 0.12))
        raw = raw * gain + bias
        if rng.random() < 0.50:
            raw = raw + rng.normal(0.0, float(rng.uniform(0.005, 0.03)), size=raw.shape).astype(np.float32)
        out[0] = np.clip(raw, 0.0, 1.0)
    # Independent mild dropout/jitter on InkNet channels so the U-Net uses BOTH raw ink and InkNet!
    for ch in (1, 2, 3):
        if rng.random() < 0.10:
            out[ch] = 0.0
        elif rng.random() < 0.35:
            out[ch] = np.clip(out[ch] * float(rng.uniform(0.85, 1.05)), 0.0, 1.0)
    return out


def sample_crop(
    sh: SheetData,
    held_q: int,
    rng: np.random.Generator,
    all_indices: np.ndarray,
    augment: bool,
    max_cuts: int = MAX_CUTS_PER_CROP,
    crop_size: int = CROP_SIZE,
):
    """Uniformly sample one `(4, crop_size, crop_size)` crop and its quarter-filtered crossings."""
    for _ in range(12):
        scale = float(rng.uniform(0.75, 1.15)) if augment else 1.0
        src_sz = max(16, min(min(sh.h, sh.w) - 2, int(round(crop_size / scale))))
        ci = all_indices[rng.integers(len(all_indices))]
        mx = 0.5 * (sh.p0[ci, 0] + sh.p1[ci, 0]) + rng.uniform(-0.4 * src_sz, 0.4 * src_sz)
        my = 0.5 * (sh.p0[ci, 1] + sh.p1[ci, 1]) + rng.uniform(-0.4 * src_sz, 0.4 * src_sz)

        sx0 = max(0, min(sh.w - src_sz, int(round(mx - src_sz / 2))))
        sy0 = max(0, min(sh.h - src_sz, int(round(my - src_sz / 2))))
        sx1, sy1 = sx0 + src_sz, sy0 + src_sz

        cand = sh.query_box(sx0, sy0, sx1, sy1)
        if len(cand) < 8:
            continue
        q_ok = ((sh.qa[cand] != held_q) & (sh.qb[cand] != held_q)) if augment else ((sh.qa[cand] == held_q) & (sh.qb[cand] == held_q))
        cand = cand[q_ok]
        if len(cand) < 8:
            continue

        s_eff = crop_size / float(src_sz)
        p0 = (sh.p0[cand] - np.array([sx0, sy0], np.float32)) * s_eff
        p1 = (sh.p1[cand] - np.array([sx0, sy0], np.float32)) * s_eff
        in_crop = (
            (p0[:, 0] >= MARGIN) & (p0[:, 0] <= crop_size - 1 - MARGIN)
            & (p0[:, 1] >= MARGIN) & (p0[:, 1] <= crop_size - 1 - MARGIN)
            & (p1[:, 0] >= MARGIN) & (p1[:, 0] <= crop_size - 1 - MARGIN)
            & (p1[:, 1] >= MARGIN) & (p1[:, 1] <= crop_size - 1 - MARGIN)
        )
        cand = cand[in_crop]
        if len(cand) < 8:
            continue
        p0, p1 = p0[in_crop], p1[in_crop]
        says = sh.says[cand]
        is_st = sh.is_street[cand]

        if max_cuts > 0 and len(cand) > max_cuts:
            pick = rng.choice(len(cand), size=max_cuts, replace=False)
            p0, p1, says, is_st = p0[pick], p1[pick], says[pick], is_st[pick]

        patch_u8 = sh.arr4[:, sy0:sy1, sx0:sx1]
        if src_sz != crop_size:
            interp = cv2.INTER_AREA if src_sz > crop_size else cv2.INTER_LINEAR
            patch_u8 = np.stack([cv2.resize(patch_u8[c], (crop_size, crop_size), interpolation=interp) for c in range(4)], axis=0)
        img = patch_u8.astype(np.float32) * (1.0 / 255.0)
        if augment:
            img, p0, p1 = apply_d4(img, p0, p1, int(rng.integers(4)), bool(rng.integers(2)), crop_size)
            img = augment_ratio_preserving(img, rng, p0, p1, says, allow_thin=(scale >= 0.92))
        return img, p0, p1, says, is_st
    return None


def rasterize_cuts_batch(cuts_list: list[tuple], sz: int):
    b_parts, p0_parts, p1_parts, says_parts, st_parts = [], [], [], [], []
    for b, (p0, p1, says, is_st) in enumerate(cuts_list):
        if len(p0) == 0:
            continue
        b_parts.append(np.full(len(p0), b, dtype=np.int64))
        p0_parts.append(p0)
        p1_parts.append(p1)
        says_parts.append(says)
        st_parts.append(is_st)
    b_idx = np.concatenate(b_parts)
    p0 = np.concatenate(p0_parts)
    p1 = np.concatenate(p1_parts)
    says = np.concatenate(says_parts)
    is_st = np.concatenate(st_parts)

    dx = p1[:, 0] - p0[:, 0]
    dy = p1[:, 1] - p0[:, 1]
    steps = np.clip(np.ceil(np.maximum(np.abs(dx), np.abs(dy))).astype(np.int32) + 1, 2, MAX_CUT_STEPS)
    max_l = int(steps.max())
    j = np.arange(max_l, dtype=np.float32)[None, :]
    valid = j < steps[:, None]
    u = np.clip(j / np.maximum(steps - 1, 1).astype(np.float32)[:, None], 0.0, 1.0)
    xs = np.clip(np.rint(p0[:, 0:1] + u * dx[:, None]).astype(np.int64), 0, sz - 1)
    ys = np.clip(np.rint(p0[:, 1:2] + u * dy[:, None]).astype(np.int64), 0, sz - 1)
    return b_idx, ys, xs, valid, says, is_st


@torch.no_grad()
def evaluate_val(net: model_mod.WallMapNet, val_batches: list, device: torch.device) -> dict:
    net.eval()
    tot_loss = 0.0
    tot_n = 0
    stats = {"t_tp": 0, "t_fp": 0, "t_fn": 0, "s_tp": 0, "s_fp": 0, "s_fn": 0}
    for imgs, b_idx, ys, xs, valid, says, is_st in val_batches:
        logits = net(imgs.to(device))
        seg_l = model_mod.crossing_logits(logits, b_idx.to(device), ys.to(device), xs.to(device), valid.to(device))
        y_t = says.to(device=device, dtype=torch.float32)
        loss = F.binary_cross_entropy_with_logits(seg_l, y_t, reduction="sum")
        tot_loss += float(loss.item())
        tot_n += int(len(y_t))
        pred = (seg_l > 0.0).cpu().numpy()
        y_np = says.numpy()
        st_np = is_st.numpy()
        for pref, m in (("t", ~st_np), ("s", st_np)):
            stats[f"{pref}_tp"] += int((pred[m] & y_np[m]).sum())
            stats[f"{pref}_fp"] += int((pred[m] & ~y_np[m]).sum())
            stats[f"{pref}_fn"] += int((~pred[m] & y_np[m]).sum())
    net.train()
    return {
        "val_nll": round(tot_loss / max(tot_n, 1), 6),
        "touch_rec": round(stats["t_tp"] / max(1, stats["t_tp"] + stats["t_fn"]), 4),
        "touch_prec": round(stats["t_tp"] / max(1, stats["t_tp"] + stats["t_fp"]), 4),
        "street_rec": round(stats["s_tp"] / max(1, stats["s_tp"] + stats["s_fn"]), 4),
        "street_prec": round(stats["s_tp"] / max(1, stats["s_tp"] + stats["s_fp"]), 4),
        "n_cuts": tot_n,
    }


def train_quarter(
    sheets: list[SheetData],
    q_name: str,
    out_path: Path,
    *,
    device: str | torch.device,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LR,
    width: int = model_mod.WIDTH,
    seed: int = DEFAULT_SEED,
) -> dict:
    held_q = paths.QUARTERS.index(q_name)
    dev = torch.device(device)
    rng = np.random.default_rng(seed + held_q * 1009)
    torch.manual_seed(seed + held_q * 1009)

    train_sheets, train_all, train_weights = [], [], []
    val_sheets, val_all = [], []
    for sh in sheets:
        tr_idx = np.flatnonzero((sh.qa != held_q) & (sh.qb != held_q))
        if len(tr_idx) > 200:
            train_sheets.append(sh)
            train_all.append(tr_idx)
            train_weights.append(len(tr_idx))
        va_idx = np.flatnonzero((sh.qa == held_q) & (sh.qb == held_q))
        if len(va_idx) > 200:
            val_sheets.append(sh)
            val_all.append(va_idx)

    if not train_sheets or not val_sheets:
        raise ValueError(f"{q_name}: insufficient train/val sheets ({len(train_sheets)}/{len(val_sheets)})")

    train_probs = np.asarray(train_weights, float)
    train_probs /= train_probs.sum()

    # Uniform unbiased validation crops on held-out quarter
    val_rng = np.random.default_rng(12345 + held_q)
    val_batches = []
    for _ in range(10):
        imgs, cuts = [], []
        for _b in range(batch_size):
            si = int(val_rng.integers(len(val_sheets)))
            res = sample_crop(val_sheets[si], held_q, val_rng, val_all[si], augment=False, max_cuts=0)
            if res is not None:
                imgs.append(res[0])
                cuts.append(res[1:])
        if not imgs:
            continue
        b_idx, ys, xs, valid, says, is_st = rasterize_cuts_batch(cuts, CROP_SIZE)
        val_batches.append((
            torch.from_numpy(np.stack(imgs, axis=0)),
            torch.from_numpy(b_idx), torch.from_numpy(ys), torch.from_numpy(xs),
            torch.from_numpy(valid), torch.from_numpy(says), torch.from_numpy(is_st),
        ))
    if not val_batches:
        raise ValueError(f"{q_name}: could not sample any validation crops inside quarter {q_name}")

    net = model_mod.WallMapNet(in_channels=4, width=width).to(dev)
    eval_net = model_mod.WallMapNet(in_channels=4, width=width).to(dev)
    ema = _WallEMA(net)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)

    best_val = float("inf")
    best_metrics: dict = {}
    t0 = time.perf_counter()
    net.train()

    def _make_train_batch():
        imgs, cuts = [], []
        for _ in range(batch_size):
            si = int(rng.choice(len(train_sheets), p=train_probs))
            res = sample_crop(train_sheets[si], held_q, rng, train_all[si], augment=True)
            if res is not None:
                imgs.append(res[0])
                cuts.append(res[1:])
        if not imgs:
            return None
        b_idx, ys, xs, valid, says, _ = rasterize_cuts_batch(cuts, CROP_SIZE)
        return np.stack(imgs, axis=0), b_idx, ys, xs, valid, says.astype(np.float32)

    with ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_make_train_batch)
        for step in range(1, steps + 1):
            batch = fut.result()
            if step < steps:
                fut = pool.submit(_make_train_batch)
            if batch is None:
                continue
            x_np, b_idx, ys, xs, valid, says_f = batch
            x_t = torch.from_numpy(x_np).to(dev)
            seg_l = model_mod.crossing_logits(
                net(x_t),
                torch.from_numpy(b_idx).to(dev),
                torch.from_numpy(ys).to(dev),
                torch.from_numpy(xs).to(dev),
                torch.from_numpy(valid).to(dev),
            )
            loss = F.binary_cross_entropy_with_logits(seg_l, torch.from_numpy(says_f).to(dev))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            ema.update(net)

            if step % EVAL_EVERY == 0 or step == 1 or step == steps:
                eval_net.load_state_dict(ema.shadow)
                m = evaluate_val(eval_net, val_batches, dev)
                if m["val_nll"] < best_val:
                    best_val = m["val_nll"]
                    best_metrics = {**m, "best_step": step}
                    model_mod.save_checkpoint(out_path, eval_net, quarter=q_name, step=step, metrics=m)
                log.info(
                    "%s step %d/%d (%.0fs): val_nll=%.4f touch=%.1f%%/%.1f%% street=%.1f%%/%.1f%% zbd_s=%.2f",
                    q_name, step, steps, time.perf_counter() - t0, m["val_nll"],
                    100 * m["touch_rec"], 100 * m["touch_prec"],
                    100 * m["street_rec"], 100 * m["street_prec"],
                    float(eval_net.zbd_scale.item()),
                )

    if not best_metrics:
        eval_net.load_state_dict(ema.shadow)
        m = evaluate_val(eval_net, val_batches, dev)
        best_metrics = {**m, "best_step": steps}
        model_mod.save_checkpoint(out_path, eval_net, quarter=q_name, step=steps, metrics=m)
    return best_metrics


def build_boundary_models(
    device: str | None = None,
    steps: int = DEFAULT_STEPS,
    width: int = model_mod.WIDTH,
    out_dir: Path | None = None,
) -> dict:
    """Train all 4 quarter-held-out `WallMapNet` checkpoints on `2000-digital-zoning` into `BOUNDARY_MODEL_DIR`."""
    dev = device or find_device.default_device()
    target_dir = Path(out_dir) if out_dir is not None else paths.BOUNDARY_MODEL_DIR
    ser = paths.SERIES_2000
    lots_ser = lots_mod.load_lots(ser)
    world = cuts_mod.extract_pair_crossings(
        lots_ser, max_per_pair=8, known_only=True, filter_neg_safe=True, include_perp_street_pos=True,
    )
    per_sheet = cuts_mod.project_cuts_to_sheets(world, ser, wall_ft_per_px=model_mod.WALL_FT_PER_PX)

    t0 = time.perf_counter()
    part = runs.fresh_folder(target_dir)
    quarters: dict[str, dict] = {}
    with gpu.gpu_turn(exclusive=True, device=dev):
        sheets = [SheetData(ser, sh, sc, device=dev) for sh, sc in per_sheet.items()]
        for q in paths.QUARTERS:
            quarters[q] = train_quarter(sheets, q, part / f"boundary_{q}.pt", device=dev, steps=steps, width=width)
    summary = {"series": [ser], "arch": "wallmapnet_v2_4ch_gn", "width": width, "steps": steps, "quarters": quarters}
    (part / "training.json").write_text(json.dumps(summary, indent=1) + "\n")
    runs.replace_folder(part, target_dir)
    return {**summary, "device": dev, "seconds": round(time.perf_counter() - t0, 1)}
