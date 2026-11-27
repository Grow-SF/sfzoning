"""SPIKE (2026-11-26): locate a sheet from its few distinctive crossings.  Owner: "THE SHEETS ALL HAVE AT LEAST A
COUPLE SIGNAL-HAVING INTERSECTIONS ... THIS IS A HUNDRED MILLISECOND OPERATION."

A crossing's shape: the angles between its streets in turn (free of scale and turn).  Its rarity: how many of today's
crossings have the same shape (each gap within 3 measured arm spreads x sqrt 2).  The scan's N_TOP rarest crossings,
in pairs, matched to pairs of today's crossings of the same shapes, give placements whose turn must agree with both
crossings' street directions (within the same tolerance).  Those are scored (vectorised), the best checked head to
head against its own rivals and the best different one.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import geom  # noqa: E402
import locate as loc  # noqa: E402
import vote  # noqa: E402

N_TOP = 20                 # engineering: the scan's rarest crossings used (pairs: 190)
N_SCORE = 40               # engineering: candidates with the most support fully scored


def shape(arms) -> tuple[np.ndarray, np.ndarray]:
    """(sorted directions, the gaps between them in turn, summing to 2 pi)."""
    a = np.sort(np.mod(np.asarray(arms, float), 2 * math.pi))
    return a, np.diff(np.r_[a, a[0] + 2 * math.pi])


def match(gs, gm, tol):
    """Best cyclic alignment of two gap lists of the same length: (largest gap difference, shift) or (inf, -1)."""
    if len(gs) != len(gm):
        return math.inf, -1
    costs = [np.abs(gs - np.roll(gm, -k)).max() for k in range(len(gm))]
    k = int(np.argmin(costs))
    return costs[k], k


def turn_of(a_scan, a_map, k):
    """The turn taking the scan crossing's sorted directions onto the map crossing's, aligned by shift k."""
    d = np.roll(a_map, -k) - a_scan
    return math.atan2(np.sin(d).mean(), np.cos(d).mean())


class MapShapes:
    """Today's crossings by shape: per arm count, the gap lists, for rarity look-ups."""

    def __init__(self, map_xy, map_arms, tol):
        self.xy, self.tol = map_xy, tol
        self.shapes = [shape(a) for a in map_arms]
        self.by_n = {}
        for i, (a, g) in enumerate(self.shapes):
            self.by_n.setdefault(len(g), []).append(i)
        self.G = {n: np.array([self.shapes[i][1] for i in ids]) for n, ids in self.by_n.items()}
        self.ids = {n: np.array(ids) for n, ids in self.by_n.items()}

    def candidates(self, gs):
        """Today's crossings whose shape matches gaps gs: (ids, shifts)."""
        n = len(gs)
        if n not in self.G:
            return np.zeros(0, int), np.zeros(0, int)
        G = self.G[n]
        cost = np.stack([np.abs(gs[None] - np.roll(G, -k, axis=1)).max(1) for k in range(n)], 1)
        k = cost.argmin(1)
        ok = cost[np.arange(len(G)), k] <= self.tol
        return self.ids[n][ok], k[ok]


def locate(scan, scan_arms, page_box, map_xy, shapes: MapShapes, cvec, extra, tau, streets=None, log=None,
           usable=None):
    """`usable`: {arm count: share of scan crossings with that many arms that are real and shaped like their map
    crossing}, measured on the training sheets; crossings are ranked by that share times the information of their
    shape, -log(look-alikes / today's crossings)."""
    t0 = time.monotonic()
    mtree = cKDTree(map_xy)
    sh = [shape(a) for a in scan_arms]
    cands = [shapes.candidates(g) for _, g in sh]
    n_map = len(map_xy)
    worth = sorted(((usable or {}).get(len(sh[i][1]), 1.0) * -math.log(len(c[0]) / n_map), i)
                   for i, c in enumerate(cands) if len(c[0]))
    top = [i for _, i in worth[::-1][:N_TOP]]
    if len(top) < 2:
        return None
    turns = {i: np.array([turn_of(sh[i][0], shapes.shapes[m][0], k) for m, k in zip(*cands[i])]) for i in top}
    hyps = []
    for x, i in enumerate(top):
        for j in top[x + 1:]:
            vi = scan[j] - scan[i]
            li = math.hypot(*vi)
            if li == 0:
                continue
            A, B = cands[i][0], cands[j][0]
            V = map_xy[B][None] - map_xy[A][:, None]               # (|A|, |B|, 2)
            L = np.hypot(V[..., 0], V[..., 1])
            th = np.arctan2(V[..., 1], V[..., 0]) - math.atan2(vi[1], vi[0])
            ok = (np.abs(np.angle(np.exp(1j * (th - turns[i][:, None])))) <= shapes.tol) \
                & (np.abs(np.angle(np.exp(1j * (th - turns[j][None])))) <= shapes.tol) & (L > 0)
            for a, b in zip(*np.nonzero(ok)):
                s = L[a, b] / li
                t = map_xy[A[a]] - geom.apply(s, th[a, b], np.zeros(2), scan[i:i + 1])[0]
                hyps.append((s, th[a, b], t))
    if not hyps:
        return None
    # support: how many of the top crossings land where a map crossing of their shape is more likely than an extra
    top_xy = scan[top]
    sup = []
    for pl in hyps:
        X = geom.apply(*pl, top_xy)
        d, _ = mtree.query(X)
        core, broad, share = cvec(np.zeros(len(X)))
        sup.append(int((d <= 3 * core).sum()))
    order = np.argsort(sup)[::-1][:N_SCORE]
    centre = page_box.mean(0)[None]

    def full(pl):
        cc = geom.apply(*pl, centre)[0]
        a = vote.score_points(scan, pl, cc, cvec, map_xy, mtree, extra, page_box)
        if streets is not None:
            a += vote.score_streets(streets["E"], pl, cc, cvec, streets["tree"], streets["bgv"], streets["extra"])
        return a
    scored = [(full(hyps[k]), k) for k in order]
    scored.sort(reverse=True)
    best_s, kb = scored[0]
    pl = hyps[kb]
    cb = geom.apply(*pl, centre)[0]
    others = [s for s, k in scored[1:] if math.dist(geom.apply(*hyps[k], centre)[0], cb) > loc.STREET_FT]
    m_run = best_s - max(others) if others else None
    m_own = best_s - max(full(r) for r in loc.rivals(scan, pl, page_box))
    res = "placed" if m_own > tau and (m_run is None or m_run > tau) else "not placed"
    out = {"placement": pl, "score": best_s, "margin_own": m_own, "margin_runner": m_run, "result": res,
           "hypotheses": len(hyps), "top": len(top), "ms": round(1000 * (time.monotonic() - t0)),
           "code_centre": cb, "band": 2}
    if log:
        log(f"signal locate: {res} in {out['ms']} ms; {len(hyps)} candidates from {len(top)} rare crossings; "
            f"margin over own rivals {m_own:.1f}, over runner-up {m_run}")
    return out
