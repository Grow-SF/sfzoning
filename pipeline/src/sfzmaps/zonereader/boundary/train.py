"""Train the 4 quarter-held-out `BoundaryNet` models on `2000-digital-zoning` (`sfzmaps zonereader boundary`).

Writes atomically into `paths.BOUNDARY_MODEL_DIR` (`data/zonereader/boundary/`):
  boundary_{q}.pt   held-out checkpoint for quarter q in (nw, ne, sw, se)
  training.json     deterministic summary (val NLL and cut accuracy per quarter; no wall-clock times)
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from sfzmaps import gpu
from sfzmaps.find import device as find_device, pages
from sfzmaps.zonereader import lots as lots_mod, paths, runs
from sfzmaps.zonereader.boundary import cuts as cuts_mod, model as model_mod

log = logging.getLogger(__name__)

CROP_SIZE = 384
MARGIN = 8
MAX_CUT_STEPS = 168
GRID_CELL = 256
DEFAULT_STEPS = 1250
DEFAULT_BATCH_SIZE = 8
DEFAULT_LR = 1e-3
DEFAULT_SEED = 42
EVAL_EVERY = 250


class SheetData:
    """In-memory uint8 channels [lum, street, edge] + 2D spatially binned cuts for one sheet."""

    def __init__(self, series: str, sheet: str, sheet_cuts: dict[str, np.ndarray]):
        self.series = series
        self.sheet = sheet
        lum = pages.load_scan((series, sheet))
        h, w = lum.shape
        self.h, self.w = h, w
        find_npz = np.load(paths.FIND_SHEETS_DIR / series / f"{sheet}.npz")
        self.lum = np.rint(np.clip(lum, 0.0, 1.0) * 255.0).astype(np.uint8)
        self.street = find_npz["street"].astype(np.uint8)
        self.edge = find_npz["edge"].astype(np.uint8)

        self.p0 = sheet_cuts["p0"].astype(np.float32)
        self.p1 = sheet_cuts["p1"].astype(np.float32)
        self.core_frac = sheet_cuts["core_frac"].astype(np.float32)
        self.sigma_frac = sheet_cuts["sigma_frac"].astype(np.float32)
        self.says = sheet_cuts["says"].astype(bool)
        self.qa = sheet_cuts["qa"].astype(np.int8)
        self.qb = sheet_cuts["qb"].astype(np.int8)

        mid = 0.5 * (self.p0 + self.p1)
        self.nx = (w + GRID_CELL - 1) // GRID_CELL
        self.ny = (h + GRID_CELL - 1) // GRID_CELL
        gx = np.clip((mid[:, 0] // GRID_CELL).astype(np.int32), 0, self.nx - 1)
        gy = np.clip((mid[:, 1] // GRID_CELL).astype(np.int32), 0, self.ny - 1)
        cell = gy * self.nx + gx
        self.cell_order = np.argsort(cell, kind="stable").astype(np.int32)
        counts = np.bincount(cell, minlength=self.nx * self.ny)
        self.cell_starts = np.zeros(self.nx * self.ny + 1, dtype=np.int32)
        np.cumsum(counts, out=self.cell_starts[1:])

    def query_box(self, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
        """Indices of cuts whose midpoints fall in grid cells overlapping [x0, x1] x [y0, y1]."""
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
    """Apply exact D4 symmetry (rot90 k times CCW + optional horizontal flip) to (3, H, W) and points (N, 2)."""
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


def augment_appearance(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Domain-generalization augmentation bridging 1-bit 2000 to 8-bit 1960-1980 scans."""
    lum = img[0].copy()
    street = img[1].copy()
    edge = img[2].copy()

    if rng.random() < 0.85:
        r_morph = rng.random()
        if r_morph < 0.35:
            thin = cv2.dilate(lum, np.ones((3, 3), np.uint8))
            a = rng.uniform(0.25, 0.85)
            lum = (1.0 - a) * lum + a * thin
        elif r_morph < 0.55:
            thick = cv2.erode(lum, np.ones((3, 3), np.uint8))
            a = rng.uniform(0.2, 0.65)
            lum = (1.0 - a) * lum + a * thick
        if rng.random() < 0.65:
            lum = cv2.GaussianBlur(lum, (0, 0), sigmaX=rng.uniform(0.3, 1.05))
        paper_hi = rng.uniform(0.78, 1.0)
        ink_lo = rng.uniform(0.0, 0.32)
        lum = ink_lo + lum * (paper_hi - ink_lo)
        if rng.random() < 0.6:
            lum = lum + rng.normal(0.0, rng.uniform(0.005, 0.035), size=lum.shape).astype(np.float32)
        lum = np.clip(lum, 0.0, 1.0)

    if rng.random() < 0.5:
        street = np.clip(street * rng.uniform(0.85, 1.0) + rng.normal(0.0, 0.015, street.shape).astype(np.float32), 0.0, 1.0)
        edge = np.clip(edge * rng.uniform(0.85, 1.0) + rng.normal(0.0, 0.015, edge.shape).astype(np.float32), 0.0, 1.0)

    return np.stack([lum, street, edge], axis=0)


def sample_crop(
    sh: SheetData,
    held_q: int,
    mode: str,
    rng: np.random.Generator,
    pos_indices: np.ndarray,
    all_indices: np.ndarray,
    augment: bool,
    max_neg_cuts: int = 900,
    crop_size: int = CROP_SIZE,
):
    """Sample one `(3, crop_size, crop_size)` crop and its quarter-filtered cuts."""
    for _ in range(12):
        scale = float(rng.uniform(0.75, 1.35)) if augment else 1.0
        src_sz = int(round(crop_size / scale))
        max_src = max(1, min(sh.h, sh.w) - 2)
        min_src = max(1, min(int(round(crop_size / 1.35)), max_src))
        src_sz = max(min_src, min(src_sz, max_src))

        pool = pos_indices if (mode == "pos" and len(pos_indices) > 0) else all_indices
        ci = pool[rng.integers(len(pool))]
        mx = 0.5 * (sh.p0[ci, 0] + sh.p1[ci, 0]) + rng.uniform(-0.35 * src_sz, 0.35 * src_sz)
        my = 0.5 * (sh.p0[ci, 1] + sh.p1[ci, 1]) + rng.uniform(-0.35 * src_sz, 0.35 * src_sz)

        sx0 = max(0, min(sh.w - src_sz, int(round(mx - src_sz / 2))))
        sy0 = max(0, min(sh.h - src_sz, int(round(my - src_sz / 2))))
        sx1, sy1 = sx0 + src_sz, sy0 + src_sz

        cand = sh.query_box(sx0, sy0, sx1, sy1)
        if len(cand) == 0:
            continue
        q_ok = ((sh.qa[cand] != held_q) & (sh.qb[cand] != held_q)) if augment else ((sh.qa[cand] == held_q) & (sh.qb[cand] == held_q))
        cand = cand[q_ok]
        if len(cand) < 8:
            continue

        s_eff = crop_size / float(src_sz)
        p0 = (sh.p0[cand] - np.array([sx0, sy0], np.float32)) * s_eff
        p1 = (sh.p1[cand] - np.array([sx0, sy0], np.float32)) * s_eff

        in_crop = ((p0[:, 0] >= MARGIN) & (p0[:, 0] <= crop_size - 1 - MARGIN) &
                   (p0[:, 1] >= MARGIN) & (p0[:, 1] <= crop_size - 1 - MARGIN) &
                   (p1[:, 0] >= MARGIN) & (p1[:, 0] <= crop_size - 1 - MARGIN) &
                   (p1[:, 1] >= MARGIN) & (p1[:, 1] <= crop_size - 1 - MARGIN))
        cand = cand[in_crop]
        if len(cand) < 8:
            continue
        p0, p1 = p0[in_crop], p1[in_crop]
        says = sh.says[cand]
        core = sh.core_frac[cand]
        sig = sh.sigma_frac[cand]

        w_cut = np.ones(len(cand), dtype=np.float32)
        if max_neg_cuts > 0:
            neg_i = np.flatnonzero(~says)
            pos_i = np.flatnonzero(says)
            if len(neg_i) > max_neg_cuts:
                picked_neg = rng.choice(neg_i, size=max_neg_cuts, replace=False)
                w_scale = len(neg_i) / float(max_neg_cuts)
                keep_i = np.concatenate([pos_i, picked_neg])
                p0, p1 = p0[keep_i], p1[keep_i]
                says, core, sig = says[keep_i], core[keep_i], sig[keep_i]
                w_cut = np.where(says, 1.0, w_scale).astype(np.float32)

        interp = cv2.INTER_AREA if src_sz > crop_size else cv2.INTER_LINEAR
        c0 = sh.lum[sy0:sy1, sx0:sx1]
        c1 = sh.street[sy0:sy1, sx0:sx1]
        c2 = sh.edge[sy0:sy1, sx0:sx1]
        if src_sz != crop_size:
            c0 = cv2.resize(c0, (crop_size, crop_size), interpolation=interp)
            c1 = cv2.resize(c1, (crop_size, crop_size), interpolation=interp)
            c2 = cv2.resize(c2, (crop_size, crop_size), interpolation=interp)
        img = np.stack([c0, c1, c2], axis=0).astype(np.float32) / 255.0

        if augment:
            k = int(rng.integers(4))
            flip_x = bool(rng.integers(2))
            img, p0, p1 = apply_d4(img, p0, p1, k, flip_x, crop_size)
            img = augment_appearance(img, rng)

        return img, p0, p1, core, sig, says, w_cut

    return None


def rasterize_cuts_batch(cuts_list: list[tuple], sz: int):
    """Pack a batch of continuous cut segments into padded arrays for `padded_cut_log_chance`."""
    b_parts, p0_parts, p1_parts, core_parts, sig_parts, says_parts, w_parts = [], [], [], [], [], [], []
    for b, (p0, p1, core, sig, says, w) in enumerate(cuts_list):
        if len(p0) == 0:
            continue
        b_parts.append(np.full(len(p0), b, dtype=np.int64))
        p0_parts.append(p0)
        p1_parts.append(p1)
        core_parts.append(core)
        sig_parts.append(sig)
        says_parts.append(says)
        w_parts.append(w)

    b_idx = np.concatenate(b_parts)
    p0 = np.concatenate(p0_parts)
    p1 = np.concatenate(p1_parts)
    core = np.concatenate(core_parts)
    sig = np.concatenate(sig_parts)
    says = np.concatenate(says_parts)
    weight = np.concatenate(w_parts)

    dx = p1[:, 0] - p0[:, 0]
    dy = p1[:, 1] - p0[:, 1]
    steps = np.clip(np.ceil(np.maximum(np.abs(dx), np.abs(dy))).astype(np.int32) + 1, 2, MAX_CUT_STEPS)
    max_l = int(steps.max())

    j = np.arange(max_l, dtype=np.float32)[None, :]
    valid = j < steps[:, None]
    u = np.clip(j / np.maximum(steps - 1, 1).astype(np.float32)[:, None], 0.0, 1.0)

    xs = np.clip(np.rint(p0[:, 0:1] + u * dx[:, None]).astype(np.int64), 0, sz - 1)
    ys = np.clip(np.rint(p0[:, 1:2] + u * dy[:, None]).astype(np.int64), 0, sz - 1)

    t_sym = np.abs(2.0 * u - 1.0)
    excess = np.maximum(t_sym - core[:, None], 0.0)
    prior_pos = np.exp(-0.5 * (excess / np.maximum(sig[:, None], 1e-4)) ** 2).astype(np.float32)
    prior = np.where(says[:, None], prior_pos, 1.0).astype(np.float32)
    return b_idx, ys, xs, valid, prior, says, weight


@torch.no_grad()
def evaluate_val(net: model_mod.BoundaryNet, val_batches: list, device: torch.device) -> dict:
    net.eval()
    tot_loss = 0.0
    tot_w = 0.0
    pos_hits = pos_tot = 0
    neg_hits = neg_tot = 0

    for imgs, b_idx, ys, xs, valid, prior, says, weight in val_batches:
        logits = net(imgs.to(device))
        log_p = model_mod.padded_cut_log_chance(
            logits,
            b_idx.to(device), ys.to(device), xs.to(device),
            valid.to(device), prior.to(device), says.to(device),
        )
        w = weight.to(device)
        tot_loss += float((-log_p * w).sum().item())
        tot_w += float(w.sum().item())

        p_stmt = torch.exp(log_p).cpu().numpy()
        s_np = says.numpy()
        p_pos = p_stmt[s_np]
        p_neg = p_stmt[~s_np]
        if len(p_pos):
            pos_hits += int((p_pos > 0.5).sum())
            pos_tot += len(p_pos)
        if len(p_neg):
            neg_hits += int((p_neg > 0.5).sum())
            neg_tot += len(p_neg)

    net.train()
    return {
        "val_nll": round(tot_loss / max(tot_w, 1.0), 6),
        "pos_acc": round(pos_hits / max(pos_tot, 1), 4),
        "neg_acc": round(neg_hits / max(neg_tot, 1), 4),
        "n_pos": pos_tot,
        "n_neg": neg_tot,
    }


def sheet_sampling_probs(series_names: list[str], weights: list[int] | np.ndarray) -> np.ndarray:
    """Return sampling probabilities across training sheets, balancing 65% zoning / 35% height when both exist."""
    w_arr = np.asarray(weights, dtype=float)
    if len(set(series_names)) > 1:
        h_mask = np.array([paths.is_height(s) for s in series_names], dtype=bool)
        if h_mask.any() and (~h_mask).any():
            probs = np.zeros_like(w_arr)
            probs[~h_mask] = 0.65 * (w_arr[~h_mask] / w_arr[~h_mask].sum())
            probs[h_mask] = 0.35 * (w_arr[h_mask] / w_arr[h_mask].sum())
            return probs
    return w_arr / w_arr.sum()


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
    """Train one held-out fold of `BoundaryNet` and save the best checkpoint to `out_path`."""
    held_q = paths.QUARTERS.index(q_name)
    dev = torch.device(device)
    rng = np.random.default_rng(seed + held_q * 1009)
    torch.manual_seed(seed + held_q * 1009)

    train_sheets, train_pos, train_all, train_weights = [], [], [], []
    val_sheets, val_pos, val_all = [], [], []
    for sh in sheets:
        tr_ok = (sh.qa != held_q) & (sh.qb != held_q)
        va_ok = (sh.qa == held_q) & (sh.qb == held_q)
        tr_idx = np.flatnonzero(tr_ok)
        if len(tr_idx) > 200:
            train_sheets.append(sh)
            train_all.append(tr_idx)
            train_pos.append(np.flatnonzero(tr_ok & sh.says))
            train_weights.append(len(tr_idx))
        va_idx = np.flatnonzero(va_ok)
        if len(va_idx) > 200:
            val_sheets.append(sh)
            val_all.append(va_idx)
            val_pos.append(np.flatnonzero(va_ok & sh.says))

    if not train_sheets:
        raise ValueError(f"{q_name}: no sheets have >200 training cuts outside quarter {q_name}")
    if not val_sheets:
        raise ValueError(f"{q_name}: no sheets have >200 validation cuts inside quarter {q_name}")

    # Balance across distinct map series (e.g., 65% zoning / 35% height) so sparser height walls get strong signal
    train_probs = sheet_sampling_probs([sh.series for sh in train_sheets], train_weights)

    val_rng = np.random.default_rng(12345 + held_q)
    val_batches = []
    for _ in range(8):
        imgs, cuts = [], []
        for b in range(batch_size):
            si = int(val_rng.integers(len(val_sheets)))
            mode = "pos" if b % 2 == 0 else "any"
            res = sample_crop(val_sheets[si], held_q, mode, val_rng, val_pos[si], val_all[si], augment=False, max_neg_cuts=0)
            if res is not None:
                imgs.append(res[0])
                cuts.append(res[1:])
        if not imgs:
            continue
        b_idx, ys, xs, valid, prior, says, weight = rasterize_cuts_batch(cuts, CROP_SIZE)
        val_batches.append((
            torch.from_numpy(np.stack(imgs, axis=0)),
            torch.from_numpy(b_idx),
            torch.from_numpy(ys),
            torch.from_numpy(xs),
            torch.from_numpy(valid),
            torch.from_numpy(prior),
            torch.from_numpy(says),
            torch.from_numpy(weight),
        ))
    if not val_batches:
        raise ValueError(f"{q_name}: could not sample any validation crops inside quarter {q_name}")

    net = model_mod.BoundaryNet(in_channels=3, width=width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)

    best_val = float("inf")
    best_metrics: dict = {}
    t0 = time.perf_counter()
    net.train()

    for step in range(1, steps + 1):
        imgs, cuts = [], []
        for _ in range(batch_size):
            si = int(rng.choice(len(train_sheets), p=train_probs))
            mode = "pos" if rng.random() < 0.65 else "any"
            res = sample_crop(train_sheets[si], held_q, mode, rng, train_pos[si], train_all[si], augment=True)
            if res is not None:
                imgs.append(res[0])
                cuts.append(res[1:])
        if not imgs:
            continue

        b_idx, ys, xs, valid, prior, says, weight = rasterize_cuts_batch(cuts, CROP_SIZE)
        x_t = torch.from_numpy(np.stack(imgs, axis=0)).to(dev)
        log_p = model_mod.padded_cut_log_chance(
            net(x_t),
            torch.from_numpy(b_idx).to(dev),
            torch.from_numpy(ys).to(dev),
            torch.from_numpy(xs).to(dev),
            torch.from_numpy(valid).to(dev),
            torch.from_numpy(prior).to(dev),
            torch.from_numpy(says).to(dev),
        )
        w_t = torch.from_numpy(weight).to(dev)
        loss = (-log_p * w_t).sum() / w_t.sum().clamp(min=1.0)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % EVAL_EVERY == 0 or step == 1 or step == steps:
            m = evaluate_val(net, val_batches, dev)
            if m["val_nll"] < best_val:
                best_val = m["val_nll"]
                best_metrics = {**m, "best_step": step}
                model_mod.save_checkpoint(out_path, net, quarter=q_name, step=step, metrics=m)
            log.info("%s step %d/%d (%.0fs): val_nll=%.4f pos_acc=%.1f%% neg_acc=%.1f%%",
                     q_name, step, steps, time.perf_counter() - t0, m["val_nll"], 100 * m["pos_acc"], 100 * m["neg_acc"])

    if not best_metrics:
        m = evaluate_val(net, val_batches, dev)
        best_metrics = {**m, "best_step": steps}
        model_mod.save_checkpoint(out_path, net, quarter=q_name, step=steps, metrics=m)
    return best_metrics


def build_boundary_models(
    device: str | None = None,
    steps: int = DEFAULT_STEPS,
    width: int = model_mod.WIDTH,
    out_dir: Path | None = None,
) -> dict:
    """Train all 4 held-out `BoundaryNet` checkpoints jointly on `2000-digital-zoning` and (when built)
    `2000-digital-height` into `BOUNDARY_MODEL_DIR`."""
    dev = device or find_device.default_device()
    target_dir = Path(out_dir) if out_dir is not None else paths.BOUNDARY_MODEL_DIR

    train_series = [paths.SERIES_2000]
    h_lots = paths.zonereader_dir(paths.SERIES_2000_HEIGHT) / "lots" / "lots.npz"
    h_find = paths.FIND_SHEETS_DIR / paths.SERIES_2000_HEIGHT
    if h_lots.is_file() and h_find.is_dir() and paths.sheet_names(paths.SERIES_2000_HEIGHT):
        train_series.append(paths.SERIES_2000_HEIGHT)

    sheets: list[SheetData] = []
    for ser in train_series:
        lots_ser = lots_mod.load_lots(ser)
        if not lots_ser.known.any():
            continue
        world = cuts_mod.extract_world_cuts(lots_ser)
        per_sheet = cuts_mod.project_cuts_to_sheets(world, ser)
        sheets.extend(SheetData(ser, sh, sc) for sh, sc in per_sheet.items())

    t0 = time.perf_counter()
    part = runs.fresh_folder(target_dir)
    quarters: dict[str, dict] = {}
    with gpu.gpu_turn(exclusive=True, device=dev):
        for q in paths.QUARTERS:
            quarters[q] = train_quarter(sheets, q, part / f"boundary_{q}.pt", device=dev, steps=steps, width=width)
    summary = {"series": train_series, "width": width, "steps": steps, "quarters": quarters}
    (part / "training.json").write_text(json.dumps(summary, indent=1) + "\n")
    runs.replace_folder(part, target_dir)
    return {**summary, "device": dev, "seconds": round(time.perf_counter() - t0, 1)}
