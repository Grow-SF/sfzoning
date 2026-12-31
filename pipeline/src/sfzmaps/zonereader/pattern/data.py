"""Canonical 2.5 ft/px sheet resampling, per-sheet paper/ink normalization, and touching-parcel adjacency for
the 1921-1948 pattern maps."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np

from sfzmaps import config
from sfzmaps.find import pages
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import grid, paths
from sfzmaps.zonereader.pattern.model import CLASS_IDX, TARGET_FT_PER_PX

STEP = 8


def sheet_ft_per_px(tr: SheetTransform, ph: int, pw: int) -> float:
    cx, cy = pw * 0.5, ph * 0.5
    pts = np.array([[cx, cy], [cx + 100.0, cy], [cx, cy + 100.0]], float)
    w = tr.to_world(pts)
    sx = np.hypot(w[1, 0] - w[0, 0], w[1, 1] - w[0, 1]) / 100.0
    sy = np.hypot(w[2, 0] - w[0, 0], w[2, 1] - w[0, 1]) / 100.0
    return float(0.5 * (sx + sy))


def normalize_sheet_channels(era: str, sheet: str) -> dict[str, np.ndarray | float | SheetTransform]:
    """Load and resample one pattern-map sheet to canonical `2.5 ft/px` `[lum, street, edge, keep, keep_printed]`."""
    folder = config.DATA_DIR / "warp" / era / sheet
    tr = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
    lum = pages.load_scan((era, sheet))
    ph, pw = lum.shape
    keep = pages.load_keep((era, sheet), (ph, pw))
    f = np.load(paths.FIND_SHEETS_DIR / era / f"{sheet}.npz")
    street, edge = f["street"], f["edge"]

    vals = lum[keep] if keep.any() else lum.ravel()
    p01, p90 = np.percentile(vals, [1, 90]) if vals.size else (0.0, 1.0)
    lum_norm = np.clip((lum - float(p01)) / max(float(p90 - p01), 0.15), 0.0, 1.0)

    fpp = sheet_ft_per_px(tr, ph, pw)
    scale = fpp / TARGET_FT_PER_PX
    nh, nw = int(round(ph * scale)), int(round(pw * scale))
    interp = cv2.INTER_LINEAR if scale >= 1.0 else cv2.INTER_AREA
    lum_u8 = np.rint(lum_norm * 255.0).astype(np.uint8)
    lum_c = cv2.resize(lum_u8, (nw, nh), interpolation=interp)
    st_c = cv2.resize(street, (nw, nh), interpolation=interp)
    # `edge` is a 1-px-thin boundary probability map: when downsampling (`scale < 1`), preserve peak probability
    # via morphological max-pooling over the pooling footprint instead of averaging thin ridges with zero neighbors.
    if scale < 1.0:
        k = max(2, int(math.ceil(1.0 / scale)))
        ed_c = cv2.resize(cv2.dilate(edge, np.ones((k, k), np.uint8)), (nw, nh), interpolation=cv2.INTER_NEAREST)
    else:
        ed_c = cv2.resize(edge, (nw, nh), interpolation=cv2.INTER_LINEAR)
    kp_c = cv2.resize(keep.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0

    # Keep only street components backed by real street crossings from `data/streets/<era>/<sheet>.npz`
    # (mirrors the street stitcher's noise rejection — drops hundreds of isolated floating false-positive
    # street blobs inside parks, cemeteries, and blocks without touching real historic streets or alleys).
    streets_npz = config.DATA_DIR / "streets" / era / f"{sheet}.npz"
    if streets_npz.is_file():
        sz = np.load(streets_npz)
        xy = sz["xy"]
        if len(xy):
            raw_st = ((st_c > 127) & kp_c).astype(np.uint8)
            n_sc, lbl_st = cv2.connectedComponents(raw_st, connectivity=8)
            cx = np.clip(np.rint(xy[:, 0] * scale).astype(int), 0, nw - 1)
            cy = np.clip(np.rint(xy[:, 1] * scale).astype(int), 0, nh - 1)
            c_counts = np.bincount(lbl_st[cy, cx], minlength=n_sc)
            c_counts[0] = 0
            keep_comp = c_counts >= 2
            noise_st = (raw_st > 0) & (~keep_comp[lbl_st])
            if noise_st.any():
                st_c = np.where(noise_st, np.uint8(0), st_c)

    ink = ((lum_c < 185) & kp_c).astype(np.float32)
    dens = cv2.boxFilter(ink, -1, (115, 115), normalize=True)
    kp_printed = kp_c & (dens >= 0.008)

    return {
        "lum": lum_c,
        "street": st_c,
        "edge": ed_c,
        "keep": kp_c,
        "keep_printed": kp_printed,
        "scale": float(scale),
        "ft_per_px": float(fpp),
        "transform": tr,
    }


def sheet_grid_coords(tr: SheetTransform, nh: int, nw: int, scale: float, stride: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Map every `stride`-th pixel of a canonical `(nh, nw)` sheet to city-grid `(col, row)` int32 arrays
    using exact node-aligned bilinear interpolation (matching `page.py`, zero half-pixel edge drift)."""
    from scipy.ndimage import map_coordinates

    ys_n = np.arange(0, nh + STEP, STEP)
    xs_n = np.arange(0, nw + STEP, STEP)
    xx, yy = np.meshgrid(xs_n, ys_n)
    w_pts = tr.to_world(np.stack([xx.ravel() / scale, yy.ravel() / scale], axis=-1))
    cr = grid.to_grid(w_pts).reshape(len(ys_n), len(xs_n), 2)

    ys_sub = np.arange(0, nh, stride, dtype=np.float64) / float(STEP)
    xs_sub = np.arange(0, nw, stride, dtype=np.float64) / float(STEP)
    rr, cc = np.meshgrid(ys_sub, xs_sub, indexing="ij")
    col_f = map_coordinates(cr[..., 0], [rr, cc], order=1, mode="nearest")
    row_f = map_coordinates(cr[..., 1], [rr, cc], order=1, mode="nearest")
    return np.rint(col_f).astype(np.int32), np.rint(row_f).astype(np.int32)


def touching_pairs_from_raster(lot: np.ndarray, n_lots: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract sorted touching-parcel pairs `(a, b, shared_px)` directly from `lot` raster (4-connected)."""
    pairs_a, pairs_b, pairs_w = [], [], []
    for ga, gb in ((lot[:, :-1], lot[:, 1:]), (lot[:-1, :], lot[1:, :])):
        m = (ga >= 0) & (gb >= 0) & (ga != gb)
        if not m.any():
            continue
        u = np.minimum(ga[m], gb[m]).astype(np.int64)
        v = np.maximum(ga[m], gb[m]).astype(np.int64)
        uk, cnt = np.unique(u * n_lots + v, return_counts=True)
        pairs_a.append((uk // n_lots).astype(np.int32))
        pairs_b.append((uk % n_lots).astype(np.int32))
        pairs_w.append(cnt.astype(np.int32))
    if not pairs_a:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty
    all_a = np.concatenate(pairs_a)
    all_b = np.concatenate(pairs_b)
    all_w = np.concatenate(pairs_w)
    keys = all_a.astype(np.int64) * n_lots + all_b
    order = np.argsort(keys)
    keys, all_a, all_b, all_w = keys[order], all_a[order], all_b[order], all_w[order]
    uniq_idx = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    return all_a[uniq_idx], all_b[uniq_idx], np.add.reduceat(all_w, uniq_idx).astype(np.int32)


def stack_groups_from_centroids(centroids: np.ndarray) -> np.ndarray:
    """Group stacked condo parcels sharing identical rounded centroid (within 1 ft) for footprint inheritance."""
    ok = np.all(np.isfinite(centroids), axis=1)
    cx = np.where(ok, np.round(centroids[:, 0]), -1).astype(np.int64)
    cy = np.where(ok, np.round(centroids[:, 1]), -1).astype(np.int64)
    keys = np.where(ok, cx * 10_000_000 + cy, -np.arange(1, len(centroids) + 1))
    _, inv = np.unique(keys, return_inverse=True)
    return inv.astype(np.int32)


def load_published_era_classes(era: str, blklots: np.ndarray) -> np.ndarray:
    """Load published `parcels.fgb` classes for `era` aligned to `blklots` (255 = missing/unknown)."""
    import geopandas as gpd

    fgb = config.OUT_DIR / era / "districts" / "parcels.fgb"
    out = np.full(len(blklots), 255, dtype=np.uint8)
    if not fgb.is_file():
        return out
    g = gpd.read_file(fgb, ignore_geometry=True)
    b2i = {str(b): i for i, b in enumerate(blklots)}
    for b, c in zip(g["blklot"].astype(str).values, g["code"].astype(str).values):
        idx = b2i.get(b)
        primary = c.split("|", 1)[0]
        if idx is not None and primary in CLASS_IDX:
            out[idx] = CLASS_IDX[primary]
    return out
