"""Uncertainty-gated cross-era temporal consistency for line-map walls and pattern-map posteriors.

Never copies blindly across eras: adjacent eras contribute ONLY where the target era's own scan is genuinely
uncertain (low |lo_ab| on a line-map border, or low max posterior probability on an occluded/smudged pattern parcel),
leaving confident scan evidence untouched so real historic rezonings are always preserved."""
from __future__ import annotations

import numpy as np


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
