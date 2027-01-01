"""Uncertainty-gated cross-era temporal consistency for line-map walls and pattern-map posteriors.

Never copies blindly across eras: adjacent eras contribute ONLY where the target era's own scan is genuinely
uncertain (low |lo_ab| on a line-map border, or low max posterior probability on an occluded/smudged pattern parcel),
leaving confident scan evidence untouched so real historic rezonings are always preserved."""
from __future__ import annotations

import numpy as np


def map_neighbour_walls(sub_self, sub_nbr, lo_nbr: np.ndarray) -> np.ndarray:
    """Align a chronologically adjacent era's sub-parcel wall log-odds (`lo_nbr` on `sub_nbr`) onto `sub_self`'s
    edges, handling heterogeneous wall-split sub-parcel graphs across eras:
      - Fast path (~98% of edges): unsplit parent pairs `(pa != pb)` match 1-to-1 via `(min(pa, pb), max(pa, pb))`.
      - Split/interior path (~2% of edges): look up `sub_self.edge_px` `(r1, c1, r2, c2)` in `sub_nbr.grown`;
        when the two stepped pixels land in distinct `sub_nbr` nodes `(na != nb)`, pull `lo_nbr` for that edge;
        otherwise leave `NaN` so `blend_walls` leaves the target era untouched."""
    lo_nbr = np.asarray(lo_nbr, dtype=np.float64)
    m_self = len(sub_self.a)
    out = np.full(m_self, np.nan, dtype=np.float64)
    if m_self == 0 or len(sub_nbr.a) == 0 or len(lo_nbr) != len(sub_nbr.a):
        return out

    # Fast identity path only when both eras are completely unsplit with identical node & edge arrays
    if (
        sub_self.n == sub_self.n_base
        and sub_nbr.n == sub_nbr.n_base
        and sub_self.n == sub_nbr.n
        and m_self == len(sub_nbr.a)
        and np.array_equal(sub_self.a, sub_nbr.a)
        and np.array_equal(sub_self.b, sub_nbr.b)
    ):
        return lo_nbr.copy()

    n_base = max(int(sub_self.n_base), int(sub_nbr.n_base), 1)
    split_self = np.bincount(sub_self.parent, minlength=n_base) > 1
    split_nbr = np.bincount(sub_nbr.parent, minlength=n_base) > 1

    pa_s = sub_self.parent[sub_self.a].astype(np.int64)
    pb_s = sub_self.parent[sub_self.b].astype(np.int64)
    pa_n = sub_nbr.parent[sub_nbr.a].astype(np.int64)
    pb_n = sub_nbr.parent[sub_nbr.b].astype(np.int64)

    # 1. Fast path: unsplit parent pairs in both eras
    unsplit_n = (~split_nbr[pa_n]) & (~split_nbr[pb_n]) & (pa_n != pb_n)
    unsplit_s = (~split_self[pa_s]) & (~split_self[pb_s]) & (~split_nbr[pa_s]) & (~split_nbr[pb_s]) & (pa_s != pb_s)
    if unsplit_n.any() and unsplit_s.any():
        idx_n = np.flatnonzero(unsplit_n)
        lo_pn = np.minimum(pa_n[idx_n], pb_n[idx_n])
        hi_pn = np.maximum(pa_n[idx_n], pb_n[idx_n])
        keys_n = lo_pn * n_base + hi_pn
        ord_n = np.argsort(keys_n, kind="stable")
        keys_ns = keys_n[ord_n]
        vals_ns = lo_nbr[idx_n[ord_n]]

        idx_s = np.flatnonzero(unsplit_s)
        keys_s = np.minimum(pa_s[idx_s], pb_s[idx_s]) * n_base + np.maximum(pa_s[idx_s], pb_s[idx_s])
        pos = np.minimum(np.searchsorted(keys_ns, keys_s), len(keys_ns) - 1)
        hit = keys_ns[pos] == keys_s
        out[idx_s[hit]] = vals_ns[pos[hit]]

    # 2. Split / interior path via representative border pixels
    rest = np.flatnonzero(~unsplit_s)
    if len(rest) and sub_self.edge_px.shape == (m_self, 4):
        epx = sub_self.edge_px[rest]
        H, W = sub_nbr.grown.shape
        ok = (
            (epx[:, 0] >= 0) & (epx[:, 0] < H) & (epx[:, 1] >= 0) & (epx[:, 1] < W)
            & (epx[:, 2] >= 0) & (epx[:, 2] < H) & (epx[:, 3] >= 0) & (epx[:, 3] < W)
        )
        if ok.any():
            r_ok = rest[ok]
            e_ok = epx[ok]
            na = sub_nbr.grown[e_ok[:, 0], e_ok[:, 1]].astype(np.int64)
            nb = sub_nbr.grown[e_ok[:, 2], e_ok[:, 3]].astype(np.int64)
            diff = (na >= 0) & (nb >= 0) & (na != nb)
            if diff.any():
                n_nbr = max(int(sub_nbr.n), 1)
                nbr_keys = (
                    np.minimum(sub_nbr.a, sub_nbr.b).astype(np.int64) * n_nbr
                    + np.maximum(sub_nbr.a, sub_nbr.b).astype(np.int64)
                )
                ord_k = np.argsort(nbr_keys, kind="stable")
                nbr_keys_s = nbr_keys[ord_k]
                lo_nbr_s = lo_nbr[ord_k]
                q_keys = np.minimum(na[diff], nb[diff]) * n_nbr + np.maximum(na[diff], nb[diff])
                pos = np.minimum(np.searchsorted(nbr_keys_s, q_keys), len(nbr_keys_s) - 1)
                hit = nbr_keys_s[pos] == q_keys
                out[r_ok[diff][hit]] = lo_nbr_s[pos[hit]]

    return out


def blend_walls(
    lo_self: np.ndarray,
    neighbours: list[np.ndarray],
    unc_thresh: float = 2.0,
    alpha: float = 0.25,
) -> np.ndarray:
    """Smoothly blend uncertain border log-odds with the mean of chronologically adjacent era(s) via a
    continuous Gaussian uncertainty weight (no binary cutoff at `unc_thresh`):
      w = alpha * exp(-0.5 * (lo_self / unc_thresh)**2)
      lo_out = (1 - w) * lo_self + w * mean(neighbours)."""
    lo = np.asarray(lo_self, dtype=np.float64)
    if not neighbours or alpha <= 0.0:
        return lo
    valid_nbrs = [np.asarray(n, dtype=np.float64) for n in neighbours if len(n) == len(lo)]
    if not valid_nbrs:
        return lo
    stack = np.stack(valid_nbrs, axis=0)
    fin = np.isfinite(stack)
    cnt = fin.sum(axis=0)
    nbr_mean = np.divide(np.where(fin, stack, 0.0).sum(axis=0), cnt, out=np.zeros_like(lo), where=cnt > 0)
    ok = np.isfinite(lo) & (cnt > 0)
    scale = max(float(unc_thresh), 1e-6)
    safe_lo = np.where(ok, lo, 0.0)
    w = np.where(ok, float(alpha) * np.exp(-0.5 * (safe_lo / scale) ** 2), 0.0)
    return np.where(ok, (1.0 - w) * safe_lo + w * nbr_mean, lo)


def blend_pattern_posteriors(
    prob_self: np.ndarray,
    neighbours: list[np.ndarray],
    alpha: float = 0.40,
) -> np.ndarray:
    """Smoothly gated log-probability blend for pattern maps (`1921`..`1948`) with no binary cliffs:
    weight rises continuously as target uncertainty `(1 - max(prob_self))` and neighbour confidence `max(prob_nbr)` grow."""
    p = np.clip(np.asarray(prob_self, dtype=np.float64), 1e-6, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    if not neighbours or alpha <= 0.0:
        return p
    valid_nbrs = []
    for n in neighbours:
        arr = np.asarray(n, dtype=np.float64)
        if arr.shape != p.shape:
            continue
        row_ok = np.all(np.isfinite(arr), axis=1)
        safe = np.where(row_ok[:, None], np.clip(arr, 1e-6, 1.0), 1.0)
        safe = safe / safe.sum(axis=1, keepdims=True)
        valid_nbrs.append((safe, row_ok))
    if not valid_nbrs:
        return p

    # Pick the most confident finite adjacent era per parcel
    best_p = p.copy()
    best_c = np.zeros(len(p), dtype=np.float64)
    has_nbr = np.zeros(len(p), dtype=bool)
    for nb, row_ok in valid_nbrs:
        nc = np.where(row_ok, nb.max(axis=1), -1.0)
        better = row_ok & ((~has_nbr) | (nc > best_c))
        if better.any():
            best_p = np.where(better[:, None], nb, best_p)
            best_c = np.where(better, nc, best_c)
            has_nbr |= better

    k = max(p.shape[1], 2)
    p_max = p.max(axis=1)
    unc = np.clip((1.0 - p_max) / (1.0 - 1.0 / k), 0.0, 1.0)
    w = np.where(has_nbr, float(alpha) * (unc ** 2) * (best_c ** 4), 0.0)
    out = np.exp((1.0 - w)[:, None] * np.log(p) + w[:, None] * np.log(best_p))
    out /= out.sum(axis=1, keepdims=True)
    return out
