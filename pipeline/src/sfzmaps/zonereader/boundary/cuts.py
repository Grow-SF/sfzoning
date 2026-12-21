"""Parcel-border geometry primitives (`Border`, `hats`, `city_limit`) and native-resolution training cut extraction.

Every neighbor pair `(a, b)` in `lots.npz` gets crossing segments from its touching boundary or full
curb-to-curb street corridor (`distance_transform_edt(lot < 0)`).  Negative cuts within `NEG_SAFE_DIST_FT`
of any different-zone or unknown border are excluded so T-junction corners never poison negative training labels.
Multi-sheet projection keeps cuts only on sheets that actually print ink there (`local_ink_density`), eliminating
blank unprinted margins inside rectangular frame cuts.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

from sfzmaps import config
from sfzmaps.find import pages
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import grid, lots as lots_mod, paths

log = logging.getLogger(__name__)

DISTANCE_KNOTS = np.array([0.0, 6.0, 14.0, 26.0, 42.0, 64.0])   # ft from border px to nearest wall

# Training cut geometry (world feet)
TOUCH_POS_EXT_FT = 24.0
TOUCH_POS_SIGMA_FT = 12.0
TOUCH_NEG_EXT_FT = 10.0
STREET_POS_EXT_FT = 16.0
STREET_POS_SIGMA_FT = 10.0
STREET_NEG_EXT_FT = 6.0
MAX_STREET_FT = 300.0
NEG_SAFE_DIST_FT = 16.0
TRAIN_STEP_PX = 4
TRAIN_MAX_PER_PAIR = 32
KEEP_ERODE_PX = 8
MIN_INK_DENSITY = 0.008
REL_INK_DENSITY = 0.35
INK_BOX_PX = 65
INK_LUM_THRESHOLD = 0.72


def hats(x, knots) -> np.ndarray:
    """Hat basis functions of `x` (n,) over `knots` (k,) -> float32 (n, k) summing to 1 per row."""
    knots = np.asarray(knots, float)
    x = np.clip(np.asarray(x, float), knots[0], knots[-1])
    out = np.zeros((len(x), len(knots)), np.float32)
    j = np.clip(np.searchsorted(knots, x, side="right") - 1, 0, len(knots) - 2)
    t = (x - knots[j]) / (knots[j + 1] - knots[j])
    rows = np.arange(len(x))
    out[rows, j] = 1 - t
    out[rows, j + 1] += t
    return out


def city_limit(mapped: np.ndarray) -> np.ndarray:
    """Pixels of `mapped` with a 4-neighbor outside it (raster edges count as outside)."""
    m = np.pad(np.asarray(mapped, bool), 1)
    inner = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return m[1:-1, 1:-1] & ~inner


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
        """Each pair's mean over its border pixels."""
        return np.bincount(self.pair, values, minlength=self.pairs) / self.count

    def px_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Indices into `rows`/`cols`/`pair` for each border pixel-pair's first and second pixel."""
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


def extract_world_cuts(lots: lots_mod.Lots) -> dict[str, np.ndarray]:
    """Extract clean world-coordinate crossing segments for all known neighbor pairs in `lots`."""
    t0 = time.perf_counter()
    border = Border(lots)
    first, second = border.px_pairs()
    pair_id = border.pair[first]

    a, b = lots.a[pair_id], lots.b[pair_id]
    both_known = lots.known[a] & lots.known[b]
    diff = both_known & (lots.codes[a] != lots.codes[b])
    unsafe = (~both_known) | diff

    unsafe_mask = np.zeros(lots.lot.shape, dtype=np.uint8)
    r1, c1 = border.rows[first], border.cols[first]
    r2, c2 = border.rows[second], border.cols[second]
    unsafe_mask[r1[unsafe], c1[unsafe]] = 1
    unsafe_mask[r2[unsafe], c2[unsafe]] = 1
    dist_to_unsafe_ft = cv2.distanceTransform(1 - unsafe_mask, cv2.DIST_L2, 5) * float(grid.FT_PER_PX)
    del unsafe_mask

    keep_idx = np.flatnonzero(both_known)
    pid_k = pair_id[keep_idx]
    order = np.argsort(pid_k, kind="stable")
    keep_idx = keep_idx[order]
    pid_k = pid_k[order]

    _, starts, counts = np.unique(pid_k, return_index=True, return_counts=True)
    picks = []
    for st, cnt in zip(starts, counts):
        n_pick = min(TRAIN_MAX_PER_PAIR, max(1, (int(cnt) + TRAIN_STEP_PX - 1) // TRAIN_STEP_PX))
        if n_pick >= cnt:
            picks.append(np.arange(st, st + cnt, dtype=np.int64))
        else:
            picks.append(st + np.linspace(0, cnt - 1, n_pick, dtype=np.int64))
    sel = keep_idx[np.concatenate(picks)] if picks else np.empty(0, np.int64)

    idx = ndimage.distance_transform_edt(lots.lot < 0, return_distances=False, return_indices=True)
    r1s, c1s, r2s, c2s = r1[sel], c1[sel], r2[sel], c2[sel]
    ar, ac = idx[0][r1s, c1s], idx[1][r1s, c1s]
    br, bc = idx[0][r2s, c2s], idx[1][r2s, c2s]
    del idx

    is_street = ~((lots.lot[r1s, c1s] >= 0) & (lots.lot[r2s, c2s] >= 0))
    pid_s = pair_id[sel]
    as_, bs_ = lots.a[pid_s], lots.b[pid_s]
    says = lots.codes[as_] != lots.codes[bs_]
    qa, qb = lots.quarter[as_], lots.quarter[bs_]

    wa = grid.to_map(np.stack([ac + 0.5, ar + 0.5], axis=-1))
    wb = grid.to_map(np.stack([bc + 0.5, br + 0.5], axis=-1))
    delta = wb - wa
    d_ft = np.hypot(delta[:, 0], delta[:, 1])

    valid = (d_ft > 0.5) & ((~is_street) | (d_ft <= MAX_STREET_FT))
    wa, wb, delta, d_ft = wa[valid], wb[valid], delta[valid], d_ft[valid]
    is_street, says = is_street[valid], says[valid]
    pid_s, qa, qb = pid_s[valid], qa[valid], qb[valid]

    u = delta / d_ft[:, None]
    mid = 0.5 * (wa + wb)
    w0 = np.empty_like(wa)
    w1 = np.empty_like(wb)
    core_frac = np.zeros(len(wa), dtype=np.float32)
    sigma_frac = np.ones(len(wa), dtype=np.float32)

    m = (~is_street) & says
    w0[m] = mid[m] - TOUCH_POS_EXT_FT * u[m]
    w1[m] = mid[m] + TOUCH_POS_EXT_FT * u[m]
    core_frac[m] = 0.0
    sigma_frac[m] = TOUCH_POS_SIGMA_FT / TOUCH_POS_EXT_FT

    m = (~is_street) & (~says)
    w0[m] = mid[m] - TOUCH_NEG_EXT_FT * u[m]
    w1[m] = mid[m] + TOUCH_NEG_EXT_FT * u[m]
    core_frac[m] = 1.0
    sigma_frac[m] = 1.0

    m = is_street & says
    w0[m] = wa[m] - STREET_POS_EXT_FT * u[m]
    w1[m] = wb[m] + STREET_POS_EXT_FT * u[m]
    half_len = 0.5 * d_ft[m] + STREET_POS_EXT_FT
    core_frac[m] = (0.5 * d_ft[m]) / half_len
    sigma_frac[m] = STREET_POS_SIGMA_FT / half_len

    m = is_street & (~says)
    w0[m] = wa[m] - STREET_NEG_EXT_FT * u[m]
    w1[m] = wb[m] + STREET_NEG_EXT_FT * u[m]
    core_frac[m] = 1.0
    sigma_frac[m] = 1.0

    neg_idx = np.flatnonzero(~says)
    h, w = dist_to_unsafe_ft.shape
    neg_ok = np.ones(len(neg_idx), dtype=bool)
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        pt_w = (1.0 - t) * w0[neg_idx] + t * w1[neg_idx]
        cr = np.floor(grid.to_grid(pt_w)).astype(np.int64)
        in_b = (cr[:, 0] >= 0) & (cr[:, 0] < w) & (cr[:, 1] >= 0) & (cr[:, 1] < h)
        neg_ok &= in_b
        neg_ok &= dist_to_unsafe_ft[np.clip(cr[:, 1], 0, h - 1), np.clip(cr[:, 0], 0, w - 1)] >= NEG_SAFE_DIST_FT

    keep = np.ones(len(says), dtype=bool)
    keep[neg_idx] = neg_ok
    log.info("extracted %d world cuts (pos=%d, neg=%d) in %.1fs",
             int(keep.sum()), int(says[keep].sum()), int((~says[keep]).sum()), time.perf_counter() - t0)
    return {
        "w0": w0[keep],
        "w1": w1[keep],
        "core_frac": core_frac[keep],
        "sigma_frac": sigma_frac[keep],
        "says": says[keep],
        "is_street": is_street[keep],
        "qa": qa[keep],
        "qb": qb[keep],
        "pair": pid_s[keep].astype(np.int32),
    }


def project_cuts_to_sheets(world: dict[str, np.ndarray], series: str = paths.SERIES_2000) -> dict[str, dict[str, np.ndarray]]:
    """Project world cuts onto native sheet pixels, keeping only sheets that actually print ink at each cut."""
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

        def inside_keep(pts: np.ndarray) -> np.ndarray:
            pts_safe = np.where(finite[:, None], pts, 0.0)
            xi = np.rint(pts_safe[:, 0]).astype(np.int64)
            yi = np.rint(pts_safe[:, 1]).astype(np.int64)
            ok = finite & (xi >= 0) & (xi < pw) & (yi >= 0) & (yi < ph)
            return ok & keep_inner[np.clip(yi, 0, ph - 1), np.clip(xi, 0, pw - 1)]

        ok = finite & inside_keep(p0) & inside_keep(p1) & inside_keep(pm)
        plen = np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1])
        ok &= (plen >= 1.5) & (plen <= 120.0)
        sel = idx[ok]
        if len(sel) == 0:
            continue
        p0_s = p0[ok].astype(np.float32)
        p1_s = p1[ok].astype(np.float32)
        pm_s = 0.5 * (p0_s + p1_s)

        d_cut = np.minimum(
            np.minimum(
                dens_map[np.clip(np.rint(p0_s[:, 1]).astype(np.int64), 0, ph - 1),
                         np.clip(np.rint(p0_s[:, 0]).astype(np.int64), 0, pw - 1)],
                dens_map[np.clip(np.rint(pm_s[:, 1]).astype(np.int64), 0, ph - 1),
                         np.clip(np.rint(pm_s[:, 0]).astype(np.int64), 0, pw - 1)],
            ),
            dens_map[np.clip(np.rint(p1_s[:, 1]).astype(np.int64), 0, ph - 1),
                     np.clip(np.rint(p1_s[:, 0]).astype(np.int64), 0, pw - 1)],
        )
        np.maximum.at(max_dens, sel, d_cut)
        per_sheet.append((sheet, sel, p0_s, p1_s, d_cut))

    out: dict[str, dict[str, np.ndarray]] = {}
    for sheet, sel, p0_s, p1_s, d_cut in per_sheet:
        printed = (d_cut >= MIN_INK_DENSITY) & (d_cut >= REL_INK_DENSITY * max_dens[sel])
        sel_k = sel[printed]
        out[sheet] = {
            "p0": p0_s[printed],
            "p1": p1_s[printed],
            "core_frac": world["core_frac"][sel_k],
            "sigma_frac": world["sigma_frac"][sel_k],
            "says": world["says"][sel_k],
            "is_street": world["is_street"][sel_k],
            "qa": world["qa"][sel_k],
            "qb": world["qb"][sel_k],
            "pair": world["pair"][sel_k],
        }
        log.info("sheet %s: %d printed cuts (pos=%d, dropped %d blank)",
                 sheet, len(sel_k), int(world["says"][sel_k].sum()), len(sel) - len(sel_k))
    return out
