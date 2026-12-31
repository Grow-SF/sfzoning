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
    """Blend uncertain border log-odds (`|lo_self| < unc_thresh`) with the mean of chronologically adjacent era(s):
      lo_out = (1 - alpha) * lo_self + alpha * mean(neighbours)  where |lo_self| < unc_thresh
               lo_self                                           otherwise."""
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
    unc = np.isfinite(lo) & (np.abs(lo) < unc_thresh) & (cnt > 0)
    out = lo.copy()
    out[unc] = (1.0 - alpha) * lo[unc] + alpha * nbr_mean[unc]
    return out


def blend_pattern_posteriors(
    prob_self: np.ndarray,
    neighbours: list[np.ndarray],
    unc_thresh: float = 0.55,
    nbr_conf: float = 0.90,
    alpha: float = 0.40,
) -> np.ndarray:
    """Tightly gated log-probability blend for pattern maps (`1921`..`1948`):
    Only updates parcels where `max(prob_self) < unc_thresh` AND at least one adjacent era has `max(prob_nbr) >= nbr_conf`."""
    p = np.clip(np.asarray(prob_self, dtype=np.float64), 1e-6, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    if not neighbours or alpha <= 0.0:
        return p
    valid_nbrs = [
        np.clip(np.asarray(n, dtype=np.float64), 1e-6, 1.0)
        for n in neighbours
        if n.shape == p.shape
    ]
    if not valid_nbrs:
        return p

    # Pick the most confident adjacent era per parcel
    best_p = valid_nbrs[0]
    best_c = best_p.max(axis=1)
    for nb in valid_nbrs[1:]:
        nc = nb.max(axis=1)
        better = nc > best_c
        if better.any():
            best_p = np.where(better[:, None], nb, best_p)
            best_c = np.where(better, nc, best_c)

    gate = (p.max(axis=1) < unc_thresh) & (best_c >= nbr_conf)
    if not gate.any():
        return p
    out = p.copy()
    out[gate] = np.exp((1.0 - alpha) * np.log(p[gate]) + alpha * np.log(best_p[gate]))
    out[gate] /= out[gate].sum(axis=1, keepdims=True)
    return out
