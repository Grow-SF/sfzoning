"""Wall-split sub-parcels for line-map zoning and height inference (`1960`..`2000`).

Splits any April 2000 parcel polygon cleanly along interior `WallMapNet` probability ridges before
graph assembly, using a **4-fold quarter-held-out calibrated logistic split model** trained on
`2000-digital-zoning` (`'/'` split-zoned vs single-zone April 2000 parcels) — zero hand-tuned
area, share, or radius thresholds:
  1. Pure resolution-floor proposal: on any parcel whose 1-px eroded interior is separated by
     `WallMapNet` (`p >= 0.5`, exact Bayes boundary, 1-px closing), partition via multi-source
     Dijkstra on `1 + 100 * wall_grid^2` so candidate cuts track exact wall-probability crests.
  2. Extract 12 continuous, scale-invariant physical features per candidate interior cut
     (cut `WallMapNet` logits/fraction, log min-basin area, logit share, log min-basin EDT radius,
     log thickness-to-length aspect ratio, log cut length, and 3 citywide 2D enclosure indicators).
  3. Calibrate 4-fold quarter-held-out Ridge Logistic Regression (`split_weights.npz`) on
     `2000-digital-zoning` and transfer to all 13 other line series; iteratively merge any
     interior cut below the exact Bayes boundary (`lo < 0.0`, i.e. `P(real_split | x) < 0.5`).

Persists under `data/zonereader/<series>/walls/`:
  sublots.npz        lot, grown, pairs, edge_px, parent, sub_index, scored, known, quarter, table, n_base
  subtable.parquet   sub-parcel GeoDataFrame (EPSG:2227) in sub-parcel index order with `parent_lot`, `sub_index`, `blklot`
  split_weights.npz  (4, 12) float64 Ridge logistic split weights (on 2000-digital-zoning)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import shapely
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit, logit
from shapely.ops import unary_union

from sfzmaps.zonereader import codes as codes_mod, grid, lots as lots_mod, paths, runs

log = logging.getLogger(__name__)

# Minimal grid-resolution & exact Bayes (0.5) proposal settings — all geometric filtering is learned.
PROPOSAL_WALL_THR = 0.50           # exact Bayes boundary of WallMapNet for proposing candidate interior cuts
PROPOSAL_CLOSE_RADIUS_PX = 1       # 1 px (4 ft) closing bridges single-pixel text-over-wall gaps
MIN_PROPOSAL_PX = 4                # 2x2 px grid-resolution floor for a polygonal basin (64 sq ft)
MAX_PROPOSAL_BASINS = 12           # cap on basins inside one single parcel (giant campuses/parks)
SPLIT_ENCLOSURE_THRS = (0.12, 0.25, 0.45)
SPLIT_RIDGE = 1.0
N_SPLIT_FEATURES = 9 + len(SPLIT_ENCLOSURE_THRS)  # 12 features
EDGE_STEP_PX = 2                   # step +/- 2 px (8 ft) off cut for cross-era representative border pixels


@dataclass
class SubLots(lots_mod.Lots):
    """Wall-split sub-parcel graph extending `lots.Lots` with parent-parcel lineage and border pixel anchors."""
    parent: np.ndarray        # int32 (n_sub,): index into base April 2000 lots (0..n_base-1)
    sub_index: np.ndarray     # int16 (n_sub,): 0, 1, ... within parent
    edge_px: np.ndarray       # int32 (n_pairs, 4): (r1, c1, r2, c2) on side a and side b for temporal alignment
    n_base: int               # number of base April 2000 lots


@dataclass
class _Proposal:
    """One candidate parcel's ridge-partitioned basins and per-cut feature vectors before Bayes pruning."""
    lot_idx: int
    box: tuple[int, int, int, int]
    pmask: np.ndarray
    assigned: np.ndarray       # int16 (sh, sw): basin id 0..n_basins-1 inside dilate(pmask), -1 outside
    n_basins: int
    # Per adjacent interior basin pair `(u, v)` (u < v): feature vector `(N_SPLIT_FEATURES,)` float64
    cut_features: dict[tuple[int, int], np.ndarray]


def _polygonal_only(geom):
    """Extract only Polygon/MultiPolygon parts from `geom`, discarding stray LineString/Point artifacts."""
    if geom is None or geom.is_empty:
        return None
    gt = geom.geom_type
    if gt in ("Polygon", "MultiPolygon"):
        return geom
    if gt == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        return unary_union(polys) if polys else None
    return None


def _mask_to_polygon(mask: np.ndarray, r0: int, c0: int, px_ft: float = grid.FT_PER_PX):
    """Convert a 2D boolean grid mask to an exact pixel-edge-aligned Shapely polygon using horizontal run-length
    strips (fast even on huge parcels, zero half-pixel shift, zero gaps between adjacent masks)."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    breaks = np.flatnonzero((ys[1:] != ys[:-1]) | (xs[1:] != xs[:-1] + 1)) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks - 1, len(ys) - 1]
    ry = ys[starts]
    x0 = xs[starts]
    x1 = xs[ends] + 1
    wx0 = grid.X0 + (c0 + x0) * px_ft
    wx1 = grid.X0 + (c0 + x1) * px_ft
    wy1 = grid.Y1 - (r0 + ry) * px_ft
    wy0 = wy1 - px_ft
    return unary_union(shapely.box(wx0, wy0, wx1, wy1))


def _rasterize_parcel_crop(geom, r0: int, r1: int, c0: int, c1: int, px_ft: float = grid.FT_PER_PX) -> np.ndarray:
    """Rasterize `geom` (with holes) on `[r0:r1, c0:c1]` matching `lots.py`'s exact `-0.5` pixel-center convention."""
    sh, sw = r1 - r0, c1 - c0
    pmask = np.zeros((sh, sw), dtype=np.uint8)
    for poly in lots_mod._polygons(geom):
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        pts = np.column_stack([
            (ext[:, 0] - grid.X0) / px_ft - c0 - 0.5,
            (grid.Y1 - ext[:, 1]) / px_ft - r0 - 0.5,
        ])
        cv2.fillPoly(pmask, [np.rint(pts * 16.0).astype(np.int32)], 1, shift=4)
        for hole in poly.interiors:
            hc = np.asarray(hole.coords, dtype=np.float64)
            hpts = np.column_stack([
                (hc[:, 0] - grid.X0) / px_ft - c0 - 0.5,
                (grid.Y1 - hc[:, 1]) / px_ft - r0 - 0.5,
            ])
            cv2.fillPoly(pmask, [np.rint(hpts * 16.0).astype(np.int32)], 0, shift=4)
    return pmask


def _ridge_voronoi_partition(
    active_mask: np.ndarray,
    basin_labels: np.ndarray,
    n_basins: int,
    wall_crop: np.ndarray,
) -> np.ndarray:
    """Partition `active_mask` across `n_basins` (`1..n_basins`) using multi-source Dijkstra with cost
    `1.0 + 100.0 * wall_crop[v]^2`, placing the exact Voronoi cut along the crest of `WallMapNet`'s ridge."""
    sh, sw = active_mask.shape
    node_id = np.full((sh, sw), -1, dtype=np.int32)
    ay, ax = np.nonzero(active_mask)
    n_nodes = len(ay)
    if n_nodes == 0:
        return np.full((sh, sw), -1, dtype=np.int16)
    node_id[ay, ax] = np.arange(n_nodes, dtype=np.int32)

    src_list, dst_list, w_list = [], [], []
    w_node = 1.0 + 100.0 * (wall_crop[ay, ax].astype(np.float64) ** 2)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        ny = ay + dy
        nx = ax + dx
        ok = (ny >= 0) & (ny < sh) & (nx >= 0) & (nx < sw)
        if not ok.any():
            continue
        dst = np.full(len(ay), -1, dtype=np.int32)
        dst[ok] = node_id[ny[ok], nx[ok]]
        valid = dst >= 0
        if valid.any():
            s = np.flatnonzero(valid).astype(np.int32)
            d = dst[valid]
            src_list.append(s)
            dst_list.append(d)
            w_list.append(w_node[d])

    seed_lbl = basin_labels[ay, ax]
    for b in range(n_basins):
        b_nodes = np.flatnonzero(seed_lbl == (b + 1)).astype(np.int32)
        if len(b_nodes):
            src_list.append(np.full(len(b_nodes), n_nodes + b, dtype=np.int32))
            dst_list.append(b_nodes)
            w_list.append(np.zeros(len(b_nodes), dtype=np.float64))

    total_n = n_nodes + n_basins
    graph = coo_matrix(
        (np.concatenate(w_list), (np.concatenate(src_list), np.concatenate(dst_list))),
        shape=(total_n, total_n),
    ).tocsr()
    dists = dijkstra(graph, directed=True, indices=np.arange(n_nodes, total_n, dtype=np.int32))
    win = np.argmin(dists[:, :n_nodes], axis=0).astype(np.int16)
    out = np.full((sh, sw), -1, dtype=np.int16)
    out[ay, ax] = win
    return out


def _enclosure_maps(wall_grid: np.ndarray, mapped: np.ndarray) -> list[np.ndarray]:
    """Multiscale citywide 2D open-region maps on `wall_grid` at `SPLIT_ENCLOSURE_THRS`."""
    m = np.pad(np.asarray(mapped, bool), 1)
    inner = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    limit = m[1:-1, 1:-1] & ~inner
    maps: list[np.ndarray] = []
    for thr in SPLIT_ENCLOSURE_THRS:
        w0 = (limit | (wall_grid >= thr)).astype(np.uint8)
        _, reg = cv2.connectedComponents(((w0 == 0) & mapped).astype(np.uint8), connectivity=4)
        maps.append(reg)
    return maps


def _cut_features_for_assigned(
    assigned: np.ndarray,
    pmask: np.ndarray,
    wall_crop: np.ndarray,
    enc_crops: list[np.ndarray],
    n_basins: int,
    px_ft: float = grid.FT_PER_PX,
) -> dict[tuple[int, int], np.ndarray]:
    """Extract the 12 continuous physical features for every adjacent interior cut `(u, v)` inside `pmask`."""
    inside = pmask > 0
    n_tot = max(int(inside.sum()), 1)
    px_area = px_ft * px_ft

    # Per-basin area, share, max EDT radius inside pmask, and dominant citywide enclosure id at each thr
    basin_px = np.zeros(n_basins, dtype=np.int64)
    basin_rad_ft = np.zeros(n_basins, dtype=np.float64)
    basin_enc = np.zeros((len(enc_crops), n_basins), dtype=np.int32)
    for b in range(n_basins):
        bm = inside & (assigned == b)
        cnt = int(bm.sum())
        basin_px[b] = cnt
        if cnt > 0:
            edt = cv2.distanceTransform(bm.astype(np.uint8), cv2.DIST_L2, 3)
            basin_rad_ft[b] = max(float(edt.max()) * px_ft, 1.0)
            for ei, ec in enumerate(enc_crops):
                vals = ec[bm]
                pos = vals[vals > 0]
                if len(pos):
                    u_v, c_v = np.unique(pos, return_counts=True)
                    basin_enc[ei, b] = int(u_v[int(np.argmax(c_v))])

    # Gather WallMapNet probabilities along every 4-neighbor interior cut pixel pair
    pair_probs: dict[tuple[int, int], list[float]] = {}
    for a1, a2, m1, m2, w1, w2 in (
        (assigned[:, :-1], assigned[:, 1:], inside[:, :-1], inside[:, 1:], wall_crop[:, :-1], wall_crop[:, 1:]),
        (assigned[:-1, :], assigned[1:, :], inside[:-1, :], inside[1:, :], wall_crop[:-1, :], wall_crop[1:, :]),
    ):
        diff = m1 & m2 & (a1 >= 0) & (a2 >= 0) & (a1 != a2)
        if not diff.any():
            continue
        lo = np.minimum(a1[diff], a2[diff])
        hi = np.maximum(a1[diff], a2[diff])
        wp = np.maximum(w1[diff], w2[diff])
        for u, v, p in zip(lo.tolist(), hi.tolist(), wp.tolist()):
            pair_probs.setdefault((u, v), []).append(p)

    feats: dict[tuple[int, int], np.ndarray] = {}
    for (u, v), probs in pair_probs.items():
        pa = np.asarray(probs, dtype=np.float64)
        med_p = float(np.median(pa))
        mean_p = float(pa.mean())
        frac50 = float((pa >= 0.5).mean())
        cut_len_ft = max(len(pa) * px_ft, px_ft)

        min_px = max(int(min(basin_px[u], basin_px[v])), 1)
        min_area = min_px * px_area
        min_share = min_px / n_tot
        min_rad = max(float(min(basin_rad_ft[u], basin_rad_ft[v])), 1.0)
        aspect = min_rad / cut_len_ft

        enc_diff = [
            1.0 if (basin_enc[ei, u] > 0 and basin_enc[ei, v] > 0 and basin_enc[ei, u] != basin_enc[ei, v]) else 0.0
            for ei in range(len(enc_crops))
        ]
        feats[(u, v)] = np.array([
            1.0,
            float(logit(np.clip(med_p, 1e-3, 1.0 - 1e-3))),
            float(logit(np.clip(mean_p, 1e-3, 1.0 - 1e-3))),
            frac50,
            float(np.log(min_area)),
            float(logit(np.clip(min_share, 1e-4, 0.5))),
            float(np.log(min_rad)),
            float(np.log(max(aspect, 1e-4))),
            float(np.log(cut_len_ft)),
            *enc_diff,
        ], dtype=np.float64)
    return feats


def _propose_parcel_split(
    lot_idx: int,
    geom,
    wall_grid: np.ndarray,
    wall_closed: np.ndarray,
    enc_maps: list[np.ndarray],
) -> _Proposal | None:
    """Propose candidate interior cuts for one parcel at `WallMapNet`'s exact Bayes 0.5 boundary (pure
    resolution-floor filter only; geometric acceptance is decided by the learned calibrated split model)."""
    if geom is None or geom.is_empty:
        return None
    H, W = wall_grid.shape
    px_ft = grid.FT_PER_PX
    minx, miny, maxx, maxy = geom.bounds
    c0 = max(0, int(np.floor((minx - grid.X0) / px_ft)) - 1)
    c1 = min(W, int(np.ceil((maxx - grid.X0) / px_ft)) + 1)
    r0 = max(0, int(np.floor((grid.Y1 - maxy) / px_ft)) - 1)
    r1 = min(H, int(np.ceil((grid.Y1 - miny) / px_ft)) + 1)
    if r1 <= r0 + 2 or c1 <= c0 + 2:
        return None

    pmask = _rasterize_parcel_crop(geom, r0, r1, c0, c1, px_ft)
    if int(pmask.sum()) < 2 * MIN_PROPOSAL_PX:
        return None

    sub_closed = wall_closed[r0:r1, c0:c1]
    cross3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    pmask_inner = cv2.erode(pmask, cross3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    seed_domain = pmask_inner if int(pmask_inner.sum()) >= 2 * MIN_PROPOSAL_PX else pmask
    open_mask = ((seed_domain > 0) & (sub_closed == 0)).astype(np.uint8)
    n_cc, cc = cv2.connectedComponents(open_mask, connectivity=4)
    if n_cc <= 2:
        return None

    counts = np.bincount(cc.ravel(), minlength=n_cc)
    qual = [(int(counts[k]), k) for k in range(1, n_cc) if int(counts[k]) >= MIN_PROPOSAL_PX]
    if len(qual) < 2:
        return None
    qual.sort(reverse=True)
    qual = qual[:MAX_PROPOSAL_BASINS]

    basin_labels = np.zeros_like(cc, dtype=np.int16)
    for new_b, (_, old_k) in enumerate(qual, start=1):
        basin_labels[cc == old_k] = new_b

    sub_wall = wall_grid[r0:r1, c0:c1]
    dil_mask = cv2.dilate(pmask, np.ones((3, 3), np.uint8)) > 0
    assigned = _ridge_voronoi_partition(dil_mask, basin_labels, len(qual), sub_wall)
    enc_crops = [em[r0:r1, c0:c1] for em in enc_maps]
    feats = _cut_features_for_assigned(assigned, pmask, sub_wall, enc_crops, len(qual), px_ft)
    if not feats:
        return None
    return _Proposal(lot_idx, (r0, r1, c0, c1), pmask, assigned, len(qual), feats)


def _prune_proposal_with_weights(
    prop: _Proposal,
    wall_grid: np.ndarray,
    enc_maps: list[np.ndarray],
    w: np.ndarray | None,
) -> tuple[np.ndarray, int]:
    """Iteratively merge the weakest interior cut whose calibrated log-odds is `< 0.0` (exact Bayes boundary
    `P(real_split | x) < 0.5`). When `w is None` (synthetic tests without calibrated weights), falls back to
    `WallMapNet`'s own Bayes boundary `median_wall >= 0.5` (`feat[1] >= 0.0`)."""
    r0, r1, c0, c1 = prop.box
    sub_wall = wall_grid[r0:r1, c0:c1]
    enc_crops = [em[r0:r1, c0:c1] for em in enc_maps]
    cur = prop.assigned.copy()
    cur_n = prop.n_basins
    feats = prop.cut_features

    while cur_n >= 2 and feats:
        weakest_pair = None
        weakest_lo = 0.0  # exact Bayes decision boundary: lo = 0 <=> P(real_split | x) = 0.5
        for pair, x in feats.items():
            lo = float(x @ w) if w is not None else float(x[1])  # x[1] = logit(median cut wall prob)
            if lo < weakest_lo:
                weakest_lo = lo
                weakest_pair = pair
        if weakest_pair is None:
            break
        u, v = weakest_pair
        cur[cur == v] = u
        # Compact basin IDs and preserve `dil_mask \ pmask` pixels cleanly by remapping stragglers to nearest surviving basin
        inside = prop.pmask > 0
        uniq = sorted(int(k) for k in np.unique(cur[inside]) if k >= 0)
        cur_n = len(uniq)
        if cur_n < 2:
            return cur, cur_n
        remap = np.full(prop.n_basins + 1, -1, dtype=np.int16)
        for ni, oi in enumerate(uniq):
            remap[oi] = ni
        remapped = np.where(cur >= 0, remap[np.maximum(cur, 0)], -1).astype(np.int16)
        stragglers = (cur >= 0) & (remapped < 0)
        if stragglers.any() and (remapped >= 0).any():
            edt_i = ndimage.distance_transform_edt(remapped < 0, return_distances=False, return_indices=True)
            remapped[stragglers] = remapped[edt_i[0][stragglers], edt_i[1][stragglers]]
        cur = remapped
        feats = _cut_features_for_assigned(cur, prop.pmask, sub_wall, enc_crops, cur_n)

    return cur, cur_n


def _fit_ridge_logistic(X: np.ndarray, y: np.ndarray, ridge: float = SPLIT_RIDGE) -> np.ndarray:
    """Class-balanced Ridge logistic regression via damped Newton's method on standardized features
    (exact log Bayes factor `log(P(x | split) / P(x | artifact))`, transformed back to raw feature units)."""
    Xt = np.asarray(X, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    d = Xt.shape[1]
    n_pos = max(float(t.sum()), 1.0)
    n_neg = max(float((1.0 - t).sum()), 1.0)
    sw = np.where(t > 0.5, 0.5 * len(t) / n_pos, 0.5 * len(t) / n_neg)

    # Standardize non-intercept columns so isotropic ridge regularizes every feature equally
    mu = np.zeros(d, dtype=np.float64)
    sd = np.ones(d, dtype=np.float64)
    if d > 1 and len(Xt) > 1:
        mu[1:] = Xt[:, 1:].mean(axis=0)
        s_raw = Xt[:, 1:].std(axis=0)
        sd[1:] = np.where(s_raw > 1e-8, s_raw, 1.0)
    Xs = Xt.copy()
    Xs[:, 1:] = (Xt[:, 1:] - mu[1:]) / sd[1:]

    w = np.zeros(d, dtype=np.float64)
    eye = ridge * np.eye(d, dtype=np.float64)
    eye[0, 0] = 1e-6  # unpenalized intercept

    def _obj(wv: np.ndarray) -> float:
        z = np.clip(Xs @ wv, -40.0, 40.0)
        nll = np.sum(sw * (np.logaddexp(0.0, z) - t * z))
        return float(nll + 0.5 * (wv @ (eye @ wv)))

    cur_obj = _obj(w)
    for _ in range(60):
        p = expit(np.clip(Xs @ w, -40.0, 40.0))
        H = Xs.T @ (Xs * (sw * p * (1.0 - p))[:, None]) + eye
        g = Xs.T @ (sw * (t - p)) - (eye @ w)
        step = np.linalg.solve(H, g)
        alpha = 1.0
        while alpha >= 1e-4:
            cand = w + alpha * step
            cand_obj = _obj(cand)
            if cand_obj <= cur_obj + 1e-9:
                w = cand
                cur_obj = cand_obj
                break
            alpha *= 0.5
        if np.abs(alpha * step).max() < 1e-7:
            break

    # Transform standardized weights cleanly back to raw feature coordinates
    w_raw = np.empty_like(w)
    w_raw[1:] = w[1:] / sd[1:]
    w_raw[0] = w[0] - float(np.dot(w[1:], mu[1:] / sd[1:]))
    return w_raw


def _fit_split_calibrator(
    proposals: list[_Proposal],
    base_table: gpd.GeoDataFrame,
    base_lots: lots_mod.Lots,
) -> tuple[np.ndarray, dict]:
    """Fit 4-fold quarter-held-out Ridge logistic split weights on `2000-digital-zoning` (`'/'` split-zoned
    parcels as positives, single-zone `known` parcels as negatives). Each parcel contributes its strongest
    candidate cut to the parcel-level split classifier."""
    tidied = base_table["zoning"].fillna("").astype(str).map(codes_mod.tidy)
    is_split_gt = tidied.str.contains("/", regex=False).to_numpy()

    X_rows: list[np.ndarray] = []
    y_rows: list[float] = []
    q_rows: list[int] = []
    for prop in proposals:
        li = prop.lot_idx
        if is_split_gt[li]:
            y_val = 1.0
        elif base_lots.known[li]:
            y_val = 0.0
        else:
            continue
        # Primary bisection (largest smaller basin `v[4] = log_min_area`) for parcel-level supervision
        best_x = max(prop.cut_features.values(), key=lambda v: float(v[4]))
        X_rows.append(best_x)
        y_rows.append(y_val)
        q_rows.append(int(base_lots.quarter[li]))

    X = np.asarray(X_rows, dtype=np.float64) if X_rows else np.zeros((0, N_SPLIT_FEATURES), dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    qs = np.asarray(q_rows, dtype=np.int8)

    weights = np.zeros((len(paths.QUARTERS), N_SPLIT_FEATURES), dtype=np.float64)
    eval_q: dict[str, dict] = {}
    for qi, q_name in enumerate(paths.QUARTERS):
        tr = qs != qi
        he = qs == qi
        if tr.sum() >= 10 and y[tr].sum() >= 2 and (1.0 - y[tr]).sum() >= 2:
            w = _fit_ridge_logistic(X[tr], y[tr])
        else:
            # Degenerate synthetic fallback: exact WallMapNet Bayes boundary on cut median (x[1] >= 0)
            w = np.zeros(N_SPLIT_FEATURES, dtype=np.float64)
            w[1] = 1.0
        weights[qi] = w
        if he.any():
            p = np.clip(expit(X[he] @ w), 1e-6, 1.0 - 1e-6)
            ll = float(-np.mean(y[he] * np.log(p) + (1.0 - y[he]) * np.log(1.0 - p)))
            pred_pos = (X[he] @ w) >= 0.0
            tp = int((pred_pos & (y[he] > 0.5)).sum())
            fp = int((pred_pos & (y[he] < 0.5)).sum())
            fn = int((~pred_pos & (y[he] > 0.5)).sum())
            eval_q[q_name] = {
                "held_out_log_loss": round(ll, 5),
                "held_out_candidates": int(he.sum()),
                "tp": tp, "fp": fp, "fn": fn,
            }
        else:
            eval_q[q_name] = {"held_out_log_loss": None, "held_out_candidates": 0, "tp": 0, "fp": 0, "fn": 0}
    return weights, eval_q


def default_split_weights_file(series: str | None = None) -> Path:
    """Default 4-fold calibrated split weights (`2000-digital-zoning`, clean April-2000 GIS supervision)."""
    del series
    return paths.zonereader_dir(paths.SERIES_2000) / "walls" / "split_weights.npz"


def representative_edge_pixels(
    lot: np.ndarray,
    grown: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    touching: np.ndarray,
    step_px: int = EDGE_STEP_PX,
) -> np.ndarray:
    """For each neighbour pair `(a[k], b[k])`, pick one median border pixel pair `(r1, c1, r2, c2)` with
    `(r1, c1)` inside `a[k]` and `(r2, c2)` inside `b[k]`, stepped up to `step_px` pixels away from the
    border along its normal so cross-era temporal lookups tolerate small scan-to-scan wall jitter."""
    m = len(a)
    out = np.full((m, 4), -1, dtype=np.int32)
    if m == 0:
        return out
    H, W = grown.shape
    n = int(grown.max()) + 1 if grown.size else 1
    keys = a.astype(np.int64) * n + b.astype(np.int64)

    p_list, r1_list, c1_list, r2_list, c2_list, t_list = [], [], [], [], [], []
    for d in (0, 1):
        ga, gb = (grown[:, :-1], grown[:, 1:]) if d == 0 else (grown[:-1, :], grown[1:, :])
        la, lb = (lot[:, :-1], lot[:, 1:]) if d == 0 else (lot[:-1, :], lot[1:, :])
        diff = ga != gb
        if not diff.any():
            continue
        rr, cc = np.nonzero(diff)
        ga_d, gb_d = ga[diff], gb[diff]
        swap = ga_d > gb_d
        lo = np.where(swap, gb_d, ga_d).astype(np.int64)
        hi = np.where(swap, ga_d, gb_d).astype(np.int64)
        k_idx = np.minimum(np.searchsorted(keys, lo * n + hi), m - 1)
        ok = keys[k_idx] == (lo * n + hi)
        if not ok.any():
            continue
        rr, cc, swap, k_idx = rr[ok], cc[ok], swap[ok], k_idx[ok]
        dr, dc = (0, 1) if d == 0 else (1, 0)
        r1 = np.where(swap, rr + dr, rr).astype(np.int32)
        c1 = np.where(swap, cc + dc, cc).astype(np.int32)
        r2 = np.where(swap, rr, rr + dr).astype(np.int32)
        c2 = np.where(swap, cc, cc + dc).astype(np.int32)
        is_tch = (la[diff][ok] >= 0) & (lb[diff][ok] >= 0)
        p_list.append(k_idx.astype(np.int32))
        r1_list.append(r1); c1_list.append(c1)
        r2_list.append(r2); c2_list.append(c2)
        t_list.append(is_tch)

    if not p_list:
        return out
    pid = np.concatenate(p_list)
    r1 = np.concatenate(r1_list); c1 = np.concatenate(c1_list)
    r2 = np.concatenate(r2_list); c2 = np.concatenate(c2_list)
    is_tch = np.concatenate(t_list)

    want_tch = touching[pid] > 0
    keep = (~want_tch) | is_tch
    if not keep.all():
        pid, r1, c1, r2, c2 = pid[keep], r1[keep], c1[keep], r2[keep], c2[keep]

    ord_i = np.lexsort((c1, r1, pid))
    pid_s = pid[ord_i]
    u_p, st, cnt = np.unique(pid_s, return_index=True, return_counts=True)
    med = ord_i[st + (cnt - 1) // 2]

    br1, bc1, br2, bc2 = r1[med], c1[med], r2[med], c2[med]
    nr = br1 - br2
    nc = bc1 - bc2
    mr1, mc1, mr2, mc2 = br1.copy(), bc1.copy(), br2.copy(), bc2.copy()
    done1 = np.zeros(len(u_p), dtype=bool)
    done2 = np.zeros(len(u_p), dtype=bool)
    for s in range(step_px, 0, -1):
        tr1 = np.clip(br1 + s * nr, 0, H - 1)
        tc1 = np.clip(bc1 + s * nc, 0, W - 1)
        ok1 = (~done1) & (grown[tr1, tc1] == a[u_p])
        mr1 = np.where(ok1, tr1, mr1)
        mc1 = np.where(ok1, tc1, mc1)
        done1 |= ok1

        tr2 = np.clip(br2 - s * nr, 0, H - 1)
        tc2 = np.clip(bc2 - s * nc, 0, W - 1)
        ok2 = (~done2) & (grown[tr2, tc2] == b[u_p])
        mr2 = np.where(ok2, tr2, mr2)
        mc2 = np.where(ok2, tc2, mc2)
        done2 |= ok2

    out[u_p, 0] = mr1
    out[u_p, 1] = mc1
    out[u_p, 2] = mr2
    out[u_p, 3] = mc2
    return out


def identity_sublots(base_lots: lots_mod.Lots) -> SubLots:
    """Wrap unsplit `base_lots` as a `SubLots` with 1-to-1 `parent = arange(n)`."""
    n = base_lots.n
    epx = representative_edge_pixels(base_lots.lot, base_lots.grown, base_lots.a, base_lots.b, base_lots.touching)
    return SubLots(
        lot=base_lots.lot,
        grown=base_lots.grown,
        a=base_lots.a,
        b=base_lots.b,
        touching=base_lots.touching,
        street=base_lots.street,
        scored=base_lots.scored,
        known=base_lots.known,
        quarter=base_lots.quarter,
        codes=base_lots.codes,
        parent=np.arange(n, dtype=np.int32),
        sub_index=np.zeros(n, dtype=np.int16),
        edge_px=epx,
        n_base=n,
    )


def build_sublots(
    base_lots: lots_mod.Lots,
    base_table: gpd.GeoDataFrame | None,
    wall_grid: np.ndarray,
    mapped: np.ndarray,
    *,
    fit_calibrator: bool = False,
    split_weights: np.ndarray | None = None,
    enc_grids: dict[str, np.ndarray] | None = None,
) -> tuple[SubLots, gpd.GeoDataFrame | None, dict, np.ndarray | None]:
    """Split April 2000 parcels along interior `WallMapNet` ridges using the 4-fold calibrated logistic
    split model (`split_weights` of shape `(4, N_SPLIT_FEATURES)`).

    When `fit_calibrator=True` (on `2000-digital-zoning`), fits the `(4, N_SPLIT_FEATURES)` weights strictly
    out-of-fold per quarter against April 2000 `'/'` split-zoned vs single-zone labels and applies each
    quarter's held-out weights to split parcels in that quarter (zero leakage).

    Returns `(sublots, sub_gdf, summary, fitted_weights)`."""
    t0 = time.perf_counter()
    if base_table is None or len(base_table) != base_lots.n:
        sub = identity_sublots(base_lots)
        return sub, base_table, {
            "base_lots": base_lots.n, "sub_lots": sub.n, "split_parents": 0, "added_lots": 0,
            "seconds": round(time.perf_counter() - t0, 2),
        }, None

    # 1. Fast citywide candidate filter (<0.2s): any parcel with >= 2 strictly interior pixels hit by `wall_closed`
    w_bin = (wall_grid >= PROPOSAL_WALL_THR).astype(np.uint8)
    kern = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * PROPOSAL_CLOSE_RADIUS_PX + 1, 2 * PROPOSAL_CLOSE_RADIUS_PX + 1)
    )
    wall_closed = cv2.morphologyEx(w_bin, cv2.MORPH_CLOSE, kern)

    cand_ids: list[int] = []
    lr = base_lots.lot
    if lr.shape[0] >= 3 and lr.shape[1] >= 3:
        center = lr[1:-1, 1:-1]
        interior_wall = (
            (center >= 0)
            & (wall_closed[1:-1, 1:-1] > 0)
            & mapped[1:-1, 1:-1]
            & (center == lr[:-2, 1:-1])
            & (center == lr[2:, 1:-1])
            & (center == lr[1:-1, :-2])
            & (center == lr[1:-1, 2:])
        )
        if interior_wall.any():
            hit_counts = np.bincount(center[interior_wall], minlength=base_lots.n)
            cand_ids = np.flatnonzero(hit_counts >= 2).tolist()

    # Strictly per-quarter enclosure maps when `enc_grids` is supplied (zero cross-quarter leakage across QUARTER_SPLIT)
    if enc_grids is not None:
        enc_maps_by_q = [_enclosure_maps(enc_grids[q], mapped) for q in paths.QUARTERS]
    else:
        shared_enc = _enclosure_maps(wall_grid, mapped)
        enc_maps_by_q = [shared_enc for _ in paths.QUARTERS]
    geoms = base_table.geometry.values

    # 2. Propose candidate interior splits for all candidate parcels (pure resolution floor, no magic cutoffs)
    proposals: list[_Proposal] = []
    prop_by_lot: dict[int, _Proposal] = {}
    for i in cand_ids:
        qi = int(base_lots.quarter[i])
        prop = _propose_parcel_split(i, geoms[i], wall_grid, wall_closed, enc_maps_by_q[qi])
        if prop is not None:
            proposals.append(prop)
            prop_by_lot[i] = prop

    # 3. Fit 4-fold quarter-held-out logistic split calibrator on 2000-digital-zoning, or use transferred weights
    fitted_weights: np.ndarray | None = None
    cal_eval: dict | None = None
    active_weights = split_weights
    if fit_calibrator:
        fitted_weights, cal_eval = _fit_split_calibrator(proposals, base_table, base_lots)
        active_weights = fitted_weights
        log.info("fitted 4-fold split calibrator on %d proposals: %s", len(proposals), cal_eval)

    blklots = base_table["blklot"].astype(str).values
    has_zoning = "zoning" in base_table.columns
    has_height = "height_lim" in base_table.columns
    zoning_vals = base_table["zoning"].astype(str).values if has_zoning else None
    height_vals = base_table["height_lim"].astype(str).values if has_height else None

    rows_parent: list[int] = []
    rows_sub_idx: list[int] = []
    rows_blklot: list[str] = []
    rows_geom: list = []
    rows_zoning: list[str] = []
    rows_height: list[str] = []
    n_split_parents = 0
    next_id = 0

    unsplit_remap = np.full(base_lots.n, -1, dtype=np.int32)
    split_patches: list[tuple[int, tuple[int, int, int, int], np.ndarray, list[int]]] = []
    px_ft = grid.FT_PER_PX

    for i in range(base_lots.n):
        g = geoms[i]
        did_split = False
        prop = prop_by_lot.get(i)
        if prop is not None:
            qi = int(base_lots.quarter[i])
            w_q = None if active_weights is None else active_weights[qi]
            assigned, n_kept = _prune_proposal_with_weights(prop, wall_grid, enc_maps_by_q[qi], w_q)
            if n_kept >= 2:
                g_valid = _polygonal_only(shapely.make_valid(g))
                r0, r1, c0, c1 = prop.box
                if g_valid is not None and not g_valid.is_empty:
                    pieces: list = []
                    kept_ids: list[int] = []
                    for b in range(n_kept):
                        mask_poly = _mask_to_polygon(assigned == b, r0, c0, px_ft)
                        if mask_poly is None or mask_poly.is_empty:
                            continue
                        piece = _polygonal_only(shapely.make_valid(shapely.intersection(g_valid, mask_poly)))
                        if piece is not None and not piece.is_empty and piece.area >= 1.0:
                            pieces.append(piece)
                            kept_ids.append(b)
                    total_area = sum(p.area for p in pieces)
                    if len(pieces) >= 2 and total_area >= 0.99 * g_valid.area:
                        if len(kept_ids) != n_kept:
                            remap = np.full(n_kept, -1, dtype=np.int16)
                            for ni, oi in enumerate(kept_ids):
                                remap[oi] = ni
                            assigned = np.where(assigned >= 0, remap[np.maximum(assigned, 0)], -1).astype(np.int16)
                        own_px = base_lots.lot[r0:r1, c0:c1] == i
                        vis_counts = [int(((assigned == k) & own_px).sum()) for k in range(len(pieces))]
                        # Merge any zero-visibility piece (occluded under a smaller overlapping lot) into its
                        # most-adjacent visible sibling so no sub-lot is emitted with zero raster pixels.
                        if sum(c > 0 for c in vis_counts) >= 2 and any(c == 0 for c in vis_counts):
                            vis_idxs = [k for k, c in enumerate(vis_counts) if c > 0]
                            merged_geoms = [pieces[k] for k in vis_idxs]
                            remap_v = np.full(len(pieces), -1, dtype=np.int16)
                            for ni, oi in enumerate(vis_idxs):
                                remap_v[oi] = ni
                            for k, c in enumerate(vis_counts):
                                if c > 0:
                                    continue
                                pg_z = pieces[k]
                                sh_len = [float(shapely.length(shapely.intersection(pg_z, mg))) for mg in merged_geoms]
                                tgt = int(np.argmax(sh_len)) if max(sh_len) > 0 else int(
                                    np.argmin([float(shapely.distance(pg_z, mg)) for mg in merged_geoms])
                                )
                                u_mg = _polygonal_only(shapely.make_valid(unary_union([merged_geoms[tgt], pg_z])))
                                if u_mg is not None and not u_mg.is_empty:
                                    merged_geoms[tgt] = u_mg
                                remap_v[k] = tgt
                            pieces = merged_geoms
                            assigned = np.where(assigned >= 0, remap_v[np.maximum(assigned, 0)], -1).astype(np.int16)
                            vis_counts = [int(((assigned == k) & own_px).sum()) for k in range(len(pieces))]
                        if len(pieces) >= 2 and all(c > 0 for c in vis_counts):
                            did_split = True
                            n_split_parents += 1
                            new_ids = []
                            for sub_k, piece in enumerate(pieces):
                                sid = next_id
                                next_id += 1
                                new_ids.append(sid)
                                rows_parent.append(i)
                                rows_sub_idx.append(sub_k)
                                rows_blklot.append(blklots[i])
                                rows_geom.append(piece)
                                if has_zoning and zoning_vals is not None:
                                    rows_zoning.append(zoning_vals[i])
                                if has_height and height_vals is not None:
                                    rows_height.append(height_vals[i])
                            split_patches.append((i, prop.box, assigned, new_ids))

        if not did_split:
            sid = next_id
            next_id += 1
            unsplit_remap[i] = sid
            rows_parent.append(i)
            rows_sub_idx.append(0)
            rows_blklot.append(blklots[i])
            rows_geom.append(g)
            if has_zoning and zoning_vals is not None:
                rows_zoning.append(zoning_vals[i])
            if has_height and height_vals is not None:
                rows_height.append(height_vals[i])

    parent = np.asarray(rows_parent, dtype=np.int32)
    sub_index = np.asarray(rows_sub_idx, dtype=np.int16)

    if n_split_parents == 0:
        sub = identity_sublots(base_lots)
        sub_gdf = base_table.copy()
        sub_gdf["parent_lot"] = parent
        sub_gdf["sub_index"] = sub_index
        summary = {
            "base_lots": base_lots.n, "sub_lots": sub.n, "split_parents": 0, "added_lots": 0,
            "candidates": len(cand_ids), "proposals": len(proposals),
            "seconds": round(time.perf_counter() - t0, 2),
        }
        if cal_eval is not None:
            summary["calibrator"] = cal_eval
        return sub, sub_gdf, summary, fitted_weights

    in_base = base_lots.lot >= 0
    sub_lot = np.full_like(base_lots.lot, -1)
    sub_lot[in_base] = unsplit_remap[base_lots.lot[in_base]]
    for orig_i, (r0, r1, c0, c1), assigned, new_ids in split_patches:
        own_px = base_lots.lot[r0:r1, c0:c1] == orig_i
        patch = sub_lot[r0:r1, c0:c1]
        id_arr = np.asarray(new_ids, dtype=np.int32)
        valid_a = own_px & (assigned >= 0) & (assigned < len(new_ids))
        patch[valid_a] = id_arr[assigned[valid_a]]
        leftover = own_px & ~valid_a
        if leftover.any():
            if valid_a.any():
                edt_l = ndimage.distance_transform_edt(~valid_a, return_distances=False, return_indices=True)
                patch[leftover] = patch[edt_l[0][leftover], edt_l[1][leftover]]
            else:
                patch[leftover] = new_ids[0]

    edt_idx = ndimage.distance_transform_edt(sub_lot < 0, return_distances=False, return_indices=True)
    sub_grown = sub_lot[edt_idx[0], edt_idx[1]]
    pairs = lots_mod.neighbour_pairs(sub_lot, sub_grown)
    epx = representative_edge_pixels(sub_lot, sub_grown, pairs[:, 0], pairs[:, 1], pairs[:, 2])

    sub_scored = lots_mod.scored_lots(sub_lot, mapped, base_lots.known[parent])
    sub = SubLots(
        lot=sub_lot,
        grown=sub_grown,
        a=pairs[:, 0],
        b=pairs[:, 1],
        touching=pairs[:, 2],
        street=pairs[:, 3],
        scored=sub_scored,
        known=base_lots.known[parent],
        quarter=base_lots.quarter[parent],
        codes=base_lots.codes[parent],
        parent=parent,
        sub_index=sub_index,
        edge_px=epx,
        n_base=base_lots.n,
    )

    cols: dict[str, object] = {
        "blklot": rows_blklot,
        "parent_lot": parent,
        "sub_index": sub_index,
    }
    if has_zoning:
        cols["zoning"] = rows_zoning
    if has_height:
        cols["height_lim"] = rows_height
    sub_gdf = gpd.GeoDataFrame(cols, geometry=rows_geom, crs=base_table.crs)
    sub_gdf["area"] = sub_gdf.geometry.area

    summary: dict = {
        "base_lots": base_lots.n,
        "sub_lots": sub.n,
        "split_parents": n_split_parents,
        "added_lots": sub.n - base_lots.n,
        "candidates": len(cand_ids),
        "proposals": len(proposals),
        "pairs": len(pairs),
        "seconds": round(time.perf_counter() - t0, 2),
    }
    if cal_eval is not None:
        summary["calibrator"] = cal_eval
    log.info(
        "wall-split %d/%d proposals (%d candidates) into %d sub-parcels (+%d, %d pairs) in %.1fs",
        n_split_parents, len(proposals), len(cand_ids), sub.n, sub.n - base_lots.n, len(pairs), summary["seconds"],
    )
    return sub, sub_gdf, summary, fitted_weights


def write_sublots(
    folder: Path,
    sub: SubLots,
    sub_gdf: gpd.GeoDataFrame | None,
    split_weights: np.ndarray | None = None,
) -> None:
    """Write `sublots.npz`, optional `subtable.parquet`, and optional `split_weights.npz` into `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pairs = np.c_[sub.a, sub.b, sub.touching, sub.street].astype(np.int64)
    np.savez_compressed(
        folder / "sublots.npz",
        lot=sub.lot,
        grown=sub.grown,
        pairs=pairs,
        edge_px=sub.edge_px,
        parent=sub.parent,
        sub_index=sub.sub_index,
        scored=sub.scored,
        known=sub.known,
        quarter=sub.quarter,
        table=sub.codes,
        n_base=np.int32(sub.n_base),
    )
    if sub_gdf is not None:
        sub_gdf.to_parquet(folder / "subtable.parquet")
    if split_weights is not None:
        np.savez_compressed(folder / "split_weights.npz", weights=np.asarray(split_weights, dtype=np.float64))


def has_sublots(series: str | None = None, walls_dir: Path | None = None) -> bool:
    folder = Path(walls_dir) if walls_dir is not None else (
        paths.zonereader_dir(series) / "walls" if series else runs.WALLS_DIR
    )
    return (folder / "sublots.npz").is_file()


def load_sublots(series: str | None = None, walls_dir: Path | None = None) -> SubLots:
    """Load `sublots.npz` from `walls_dir` (default `data/zonereader/<series>/walls/`)."""
    folder = Path(walls_dir) if walls_dir is not None else (
        paths.zonereader_dir(series) / "walls" if series else runs.WALLS_DIR
    )
    f = folder / "sublots.npz"
    if not f.is_file():
        raise FileNotFoundError(f"missing {f}: run `sfzmaps zonereader walls`")
    z = np.load(f)
    p = z["pairs"]
    return SubLots(
        lot=z["lot"],
        grown=z["grown"],
        a=p[:, 0],
        b=p[:, 1],
        touching=p[:, 2],
        street=p[:, 3],
        scored=z["scored"],
        known=z["known"],
        quarter=z["quarter"],
        codes=z["table"],
        parent=z["parent"].astype(np.int32),
        sub_index=z["sub_index"].astype(np.int16),
        edge_px=z["edge_px"].astype(np.int32),
        n_base=int(z["n_base"]),
    )


def load_subtable(series: str | None = None, walls_dir: Path | None = None) -> gpd.GeoDataFrame:
    """Load `subtable.parquet` from `walls_dir` (falling back to base `lots/table.parquet` if unsplit)."""
    folder = Path(walls_dir) if walls_dir is not None else (
        paths.zonereader_dir(series) / "walls" if series else runs.WALLS_DIR
    )
    f = folder / "subtable.parquet"
    if f.is_file():
        return gpd.read_parquet(f)
    lots_dir = paths.zonereader_dir(series) / "lots" if series else paths.LOTS_DIR
    t = gpd.read_parquet(lots_dir / "table.parquet")
    t["parent_lot"] = np.arange(len(t), dtype=np.int32)
    t["sub_index"] = np.zeros(len(t), dtype=np.int16)
    return t


def project_sublots_to_base_lots(
    sub_codes: np.ndarray,
    sub_post: np.ndarray | None,
    parent: np.ndarray,
    areas: np.ndarray,
    n_base: int,
    *,
    unknown_code: str = "UNKNOWN",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Area-weighted majority projection from sub-parcels back onto base April 2000 lots (`0..n_base-1`)."""
    sub_codes = np.asarray(sub_codes, dtype=str)
    parent = np.asarray(parent, dtype=np.int32)
    areas = np.asarray(areas, dtype=np.float64)
    out_code = np.full(n_base, unknown_code, dtype=object)
    out_post = np.zeros(n_base, dtype=np.float32) if sub_post is not None else None

    if len(sub_codes) == 0:
        return out_code.astype(str), out_post

    cnt = np.bincount(parent, minlength=n_base)
    single = cnt[parent] == 1
    if single.any():
        sp = parent[single]
        out_code[sp] = sub_codes[single]
        if out_post is not None and sub_post is not None:
            out_post[sp] = sub_post[single]

    multi_idx = np.flatnonzero(~single)
    if len(multi_idx):
        by_parent: dict[int, list[int]] = {}
        for idx in multi_idx.tolist():
            by_parent.setdefault(int(parent[idx]), []).append(idx)
        for p_id, idxs in by_parent.items():
            area_by_c: dict[str, float] = {}
            wpost_by_c: dict[str, float] = {}
            for idx in idxs:
                c = str(sub_codes[idx])
                a = max(float(areas[idx]), 1e-6)
                area_by_c[c] = area_by_c.get(c, 0.0) + a
                if sub_post is not None:
                    wpost_by_c[c] = wpost_by_c.get(c, 0.0) + a * float(sub_post[idx])
            coded = {c: a for c, a in area_by_c.items() if c and c != unknown_code}
            pool = coded if coded else area_by_c
            best_c = max(pool.items(), key=lambda kv: (kv[1], kv[0]))[0]
            out_code[p_id] = best_c
            if out_post is not None:
                out_post[p_id] = np.float32(wpost_by_c[best_c] / area_by_c[best_c])

    return out_code.astype(str), out_post
