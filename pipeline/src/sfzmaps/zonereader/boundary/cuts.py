"""Parcel-border geometry primitives (`Border`, `local_ink_density`) and straight parcel-to-parcel crossings.

One uniform geometric rule for both training (`WallMapNet`) and inference (`walls.py`):
  - Touching pairs (`touching > 0`): sample strictly on their actual shared touching fence pixels (ignoring
    side-by-side Voronoi street tails), extending `EXT_FT` into each parcel interior.
  - Across-street pairs (`touching == 0`): trace straight from parcel A's curb (`-EXT_FT`) across the street
    to parcel B's curb (`+EXT_FT`) so mid-street AND curb-drawn walls on either curb sit cleanly inside the segment.
"""
from __future__ import annotations

import json
import logging
import time

import cv2
import numpy as np
from scipy import ndimage

from sfzmaps import config
from sfzmaps.find import pages
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import grid, lots as lots_mod, paths
from sfzmaps.zonereader.codenet import inknet as inknet_mod

log = logging.getLogger(__name__)

EXT_FT = 16.0
MAX_STREET_FT = 350.0
NEG_SAFE_DIST_FT = 14.0
KEEP_ERODE_PX = 8
MIN_INK_DENSITY = 0.008
REL_INK_DENSITY = 0.35
INK_BOX_PX = 65
INK_LUM_THRESHOLD = 0.72


class Border:
    """Every neighbor pair's border pixels on the 4 ft/px Voronoi raster `grown`."""

    def __init__(self, lots: lots_mod.Lots):
        grown, n = lots.grown, lots.n
        keys = lots.a.astype(np.int64) * n + lots.b
        self.pairs = len(keys)
        self.blocks: list[int] = []
        rows, cols, pair = [], [], []
        for d in (0, 1):
            ga, gb = (grown[:, :-1], grown[:, 1:]) if d == 0 else (grown[:-1], grown[1:])
            m = ga != gb
            r, c = np.nonzero(m)
            lo = np.minimum(ga[m], gb[m]).astype(np.int64)
            hi = np.maximum(ga[m], gb[m]).astype(np.int64)
            del m
            k = np.minimum(np.searchsorted(keys, lo * n + hi), len(keys) - 1) if len(keys) else np.zeros(len(lo), np.int64)
            ok = (keys[k] == lo * n + hi) if len(keys) else np.zeros(len(lo), bool)
            self.blocks.append(int(ok.sum()))
            for dr, dc in ((0, 0), (d, 1 - d)):
                rows.append((r[ok] + dr).astype(np.int32))
                cols.append((c[ok] + dc).astype(np.int32))
                pair.append(k[ok].astype(np.int32))
        self.rows = np.concatenate(rows) if rows else np.empty(0, np.int32)
        self.cols = np.concatenate(cols) if cols else np.empty(0, np.int32)
        self.pair = np.concatenate(pair) if pair else np.empty(0, np.int32)
        self.count = np.maximum(np.bincount(self.pair, minlength=self.pairs), 1).astype(float)

    def mean(self, values) -> np.ndarray:
        return np.bincount(self.pair, values, minlength=self.pairs) / self.count

    def px_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        first, second, start = [], [], 0
        for k in self.blocks:
            first.append(np.arange(start, start + k))
            second.append(np.arange(start + k, start + 2 * k))
            start += 2 * k
        return np.concatenate(first), np.concatenate(second)


def local_ink_density(lum: np.ndarray, keep: np.ndarray, box_px: int = INK_BOX_PX) -> np.ndarray:
    """Mean fraction of dark ink pixels (`lum < INK_LUM_THRESHOLD` inside `keep`) in a `box_px` square."""
    ink = ((lum < INK_LUM_THRESHOLD) & keep).astype(np.float32)
    return cv2.boxFilter(ink, -1, (box_px, box_px), normalize=True)


def extract_pair_crossings(
    lots: lots_mod.Lots,
    *,
    max_per_pair: int = 8,
    ext_ft: float = EXT_FT,
    max_street_ft: float = MAX_STREET_FT,
    known_only: bool = False,
    filter_neg_safe: bool = False,
    include_perp_street_pos: bool = False,
) -> dict[str, np.ndarray]:
    """Extract evenly spaced straight parcel-to-parcel crossing segments `(w0, w1)` in world feet."""
    t0 = time.perf_counter()
    border = Border(lots)
    f1, f2 = border.px_pairs()
    pid = border.pair[f1]
    r1, c1 = border.rows[f1], border.cols[f1]
    r2, c2 = border.rows[f2], border.cols[f2]

    # Touching pairs normally use ONLY their actual touching fence pixels (never side-by-side street Voronoi tails).
    # During training (`include_perp_street_pos=True`), also keep street-extension pixels of positive touching pairs
    # where BOTH parcels continue with the same zone across the street (`same_across[a] & same_across[b]`), which
    # topologically guarantees the zoning wall crosses the street perpendicularly right through those street pixels!
    pair_tch = lots.touching[pid] > 0
    px_tch = (lots.lot[r1, c1] >= 0) & (lots.lot[r2, c2] >= 0)
    a_all, b_all = lots.a[pid], lots.b[pid]
    both_k_all = lots.known[a_all] & lots.known[b_all]
    perp_st_pos = np.zeros(len(pid), dtype=bool)
    if include_perp_street_pos:
        st_pairs = (lots.touching == 0) & lots.known[lots.a] & lots.known[lots.b] & (lots.codes[lots.a] == lots.codes[lots.b])
        same_across = np.zeros(lots.n, dtype=bool)
        same_across[lots.a[st_pairs]] = True
        same_across[lots.b[st_pairs]] = True
        cand = pair_tch & (~px_tch) & both_k_all & (lots.codes[a_all] != lots.codes[b_all]) & same_across[a_all] & same_across[b_all]
        if cand.any():
            # Strictly require BOTH sides of each connected street-extension segment to touch THEIR OWN lot's
            # same-zone across-street centerline pixel (no cross-boundary dilation bleed, and separates opposite
            # streets on double-frontage through-lots!).
            same_st_px = (~pair_tch) & both_k_all & (lots.codes[a_all] == lots.codes[b_all])
            H, W = lots.lot.shape
            owner = np.full((H, W), -1, dtype=np.int32)
            owner[r1[same_st_px], c1[same_st_px]] = lots.grown[r1[same_st_px], c1[same_st_px]]
            owner[r2[same_st_px], c2[same_st_px]] = lots.grown[r2[same_st_px], c2[same_st_px]]

            cand_idx = np.flatnonzero(cand)
            cr1, cc1 = r1[cand_idx], c1[cand_idx]
            cr2, cc2 = r2[cand_idx], c2[cand_idx]
            g1, g2 = lots.grown[cr1, cc1], lots.grown[cr2, cc2]
            s1 = np.zeros(len(cand_idx), dtype=bool)
            s2 = np.zeros(len(cand_idx), dtype=bool)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    s1 |= owner[np.clip(cr1 + dr, 0, H - 1), np.clip(cc1 + dc, 0, W - 1)] == g1
                    s2 |= owner[np.clip(cr2 + dr, 0, H - 1), np.clip(cc2 + dc, 0, W - 1)] == g2

            cmask = np.zeros((H, W), dtype=np.uint8)
            cmask[cr1, cc1] = 1
            cmask[cr2, cc2] = 1
            n_cc, cc_map = cv2.connectedComponents(cmask, connectivity=8)
            pid_c = pid[cand_idx]
            seg_key = pid_c.astype(np.int64) * max(int(n_cc), 1) + cc_map[cr1, cc1].astype(np.int64)
            _, inv = np.unique(seg_key, return_inverse=True)
            n_seg = int(inv.max()) + 1
            is_1a = g1 == lots.a[pid_c]
            hit_a = np.zeros(n_seg, dtype=bool)
            hit_b = np.zeros(n_seg, dtype=bool)
            hit_a[inv[np.where(is_1a, s1, s2)]] = True
            hit_b[inv[np.where(is_1a, s2, s1)]] = True
            perp_st_pos[cand_idx[hit_a[inv] & hit_b[inv]]] = True

    keep_px = (~pair_tch) | px_tch | perp_st_pos
    if known_only:
        keep_px &= both_k_all

    dist_to_unsafe_ft = None
    if filter_neg_safe:
        unsafe = (~both_k_all) | (lots.codes[a_all] != lots.codes[b_all])
        umask = np.zeros(lots.lot.shape, dtype=np.uint8)
        umask[r1[unsafe], c1[unsafe]] = 1
        umask[r2[unsafe], c2[unsafe]] = 1
        dist_to_unsafe_ft = cv2.distanceTransform(1 - umask, cv2.DIST_L2, 5) * float(grid.FT_PER_PX)
        del umask

    sel_base = np.flatnonzero(keep_px)
    pid_k = pid[sel_base]
    # Subsample regular crossings and perpendicular street-extension crossings separately so both get full coverage
    grp_key = pid_k.astype(np.int64) * 2 + perp_st_pos[sel_base].astype(np.int64)
    ord_p = np.argsort(grp_key, kind="stable")
    sel_base = sel_base[ord_p]
    grp_key = grp_key[ord_p]
    _, starts, counts = np.unique(grp_key, return_index=True, return_counts=True)
    picks = []
    for st, cnt in zip(starts, counts):
        n_pick = min(max_per_pair, int(cnt))
        if n_pick >= cnt:
            picks.append(np.arange(st, st + cnt, dtype=np.int64))
        else:
            picks.append(st + np.linspace(0, cnt - 1, n_pick, dtype=np.int64))
    sel = sel_base[np.concatenate(picks)] if picks else np.empty(0, np.int64)

    idx = ndimage.distance_transform_edt(lots.lot < 0, return_distances=False, return_indices=True)
    r1s, c1s, r2s, c2s = r1[sel], c1[sel], r2[sel], c2[sel]
    is_perp_s = perp_st_pos[sel]
    # For perpendicular street-extension crossings, keep the exact in-street `(r1s, c1s) <-> (r2s, c2s)` points
    # instead of snapping back to the block curb!
    ar = np.where(is_perp_s, r1s, idx[0][r1s, c1s])
    ac = np.where(is_perp_s, c1s, idx[1][r1s, c1s])
    br = np.where(is_perp_s, r2s, idx[0][r2s, c2s])
    bc = np.where(is_perp_s, c2s, idx[1][r2s, c2s])
    del idx

    pid_s = pid[sel]
    is_street = (lots.touching[pid_s] == 0) | is_perp_s
    wa = grid.to_map(np.stack([ac + 0.5, ar + 0.5], axis=-1))
    wb = grid.to_map(np.stack([bc + 0.5, br + 0.5], axis=-1))
    delta = wb - wa
    d_ft = np.hypot(delta[:, 0], delta[:, 1])

    valid = (d_ft > 0.5) & ((~is_street) | (d_ft <= max_street_ft))
    wa, wb, delta, d_ft = wa[valid], wb[valid], delta[valid], d_ft[valid]
    is_street, pid_s = is_street[valid], pid_s[valid]

    u = delta / d_ft[:, None]
    w0 = wa - ext_ft * u
    w1 = wb + ext_ft * u

    as_, bs_ = lots.a[pid_s], lots.b[pid_s]
    says = lots.codes[as_] != lots.codes[bs_]
    qa, qb = lots.quarter[as_], lots.quarter[bs_]

    keep = np.ones(len(pid_s), dtype=bool)
    if dist_to_unsafe_ft is not None:
        neg_idx = np.flatnonzero(~says)
        h, w = dist_to_unsafe_ft.shape
        neg_ok = np.ones(len(neg_idx), dtype=bool)
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            pt_w = (1.0 - t) * w0[neg_idx] + t * w1[neg_idx]
            cr = np.floor(grid.to_grid(pt_w)).astype(np.int64)
            in_b = (cr[:, 0] >= 0) & (cr[:, 0] < w) & (cr[:, 1] >= 0) & (cr[:, 1] < h)
            neg_ok &= in_b
            neg_ok &= dist_to_unsafe_ft[np.clip(cr[:, 1], 0, h - 1), np.clip(cr[:, 0], 0, w - 1)] >= NEG_SAFE_DIST_FT
        keep[neg_idx] = neg_ok

    log.info("extracted %d crossings (pos=%d, neg=%d) in %.1fs",
             int(keep.sum()), int(says[keep].sum()), int((~says[keep]).sum()), time.perf_counter() - t0)
    return {
        "w0": w0[keep].astype(np.float64),
        "w1": w1[keep].astype(np.float64),
        "says": says[keep],
        "is_street": is_street[keep],
        "qa": qa[keep],
        "qb": qb[keep],
        "pair": pid_s[keep].astype(np.int32),
    }


def project_cuts_to_sheets(
    world: dict[str, np.ndarray],
    series: str = paths.SERIES_2000,
    wall_ft_per_px: float = 3.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Project world crossings onto each sheet's `3.0 ft/px` pixel coordinates, keeping only sheets that print ink."""
    sheet_names = paths.sheet_names(series)
    w0, w1 = world["w0"], world["w1"]
    wmid = 0.5 * (w0 + w1)
    n_world = len(w0)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * KEEP_ERODE_PX + 1, 2 * KEEP_ERODE_PX + 1))

    per_sheet: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    max_dens = np.zeros(n_world, dtype=np.float32)

    for sheet in sheet_names:
        folder = config.DATA_DIR / "warp" / series / sheet
        tr = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
        lum = pages.load_scan((series, sheet))
        ph, pw = lum.shape
        keep = pages.load_keep((series, sheet), (ph, pw))
        keep_inner = cv2.erode(keep.astype(np.uint8), kernel) > 0
        dens_map = local_ink_density(lum, keep)
        fpp = inknet_mod.sheet_ft_per_px(tr, (ph, pw))
        scale = float(fpp) / wall_ft_per_px if abs(float(fpp) / wall_ft_per_px - 1.0) > 0.04 else 1.0

        corners_px = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph],
                               [pw / 2, 0], [pw / 2, ph], [0, ph / 2], [pw, ph / 2]], float)
        corners_w = tr.to_world(corners_px)
        xmin, ymin = corners_w.min(axis=0) - 200.0
        xmax, ymax = corners_w.max(axis=0) + 200.0

        idx = np.flatnonzero((wmid[:, 0] >= xmin) & (wmid[:, 0] <= xmax) &
                             (wmid[:, 1] >= ymin) & (wmid[:, 1] <= ymax))
        if len(idx) == 0:
            continue

        p0 = tr.grid_to_pixel(w0[idx], (ph, pw))
        p1 = tr.grid_to_pixel(w1[idx], (ph, pw))
        pm = 0.5 * (p0 + p1)
        finite = np.isfinite(p0).all(axis=1) & np.isfinite(p1).all(axis=1)

        def _in_keep(pts):
            safe = np.where(finite[:, None], pts, 0.0)
            xi = np.rint(safe[:, 0]).astype(np.int64)
            yi = np.rint(safe[:, 1]).astype(np.int64)
            ok = finite & (xi >= 0) & (xi < pw) & (yi >= 0) & (yi < ph)
            return ok & keep_inner[np.clip(yi, 0, ph - 1), np.clip(xi, 0, pw - 1)]

        ok = finite & _in_keep(p0) & _in_keep(p1) & _in_keep(pm)
        if not ok.any():
            continue
        sel = idx[ok]
        p0_s, p1_s, pm_s = p0[ok], p1[ok], pm[ok]
        d0 = dens_map[np.clip(np.rint(p0_s[:, 1]).astype(np.int64), 0, ph - 1),
                      np.clip(np.rint(p0_s[:, 0]).astype(np.int64), 0, pw - 1)]
        dm = dens_map[np.clip(np.rint(pm_s[:, 1]).astype(np.int64), 0, ph - 1),
                      np.clip(np.rint(pm_s[:, 0]).astype(np.int64), 0, pw - 1)]
        d1 = dens_map[np.clip(np.rint(p1_s[:, 1]).astype(np.int64), 0, ph - 1),
                      np.clip(np.rint(p1_s[:, 0]).astype(np.int64), 0, pw - 1)]
        dens = np.minimum(np.minimum(d0, dm), d1)
        np.maximum.at(max_dens, sel, dens)
        per_sheet.append((sheet, sel, (p0_s * scale).astype(np.float32), (p1_s * scale).astype(np.float32), dens))

    out: dict[str, dict[str, np.ndarray]] = {}
    for sheet, sel, p0_s, p1_s, dens in per_sheet:
        good = (dens >= MIN_INK_DENSITY) & (dens >= REL_INK_DENSITY * max_dens[sel])
        if not good.any():
            continue
        idx_g = sel[good]
        out[sheet] = {
            "p0": p0_s[good],
            "p1": p1_s[good],
            "says": world["says"][idx_g],
            "is_street": world["is_street"][idx_g],
            "qa": world["qa"][idx_g],
            "qb": world["qb"][idx_g],
            "pair": world["pair"][idx_g],
        }
    return out
