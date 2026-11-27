"""SPIKE (2026-11-27), step 3: which crossing is which, by the leading eigenvector (spectral matching, Leordeanu &
Hebert 2005).

Candidates: under a placement, every (scan crossing, today's crossing) within 4 broad spreads (as the outward matching
takes them).  Two candidates agree when the step between the two scan crossings, mapped by the placement's turn and
scale, equals the step between the two map crossings within 3 x sqrt 2 x the measured core spread at that distance
(the allowance table: the paper's bending grows with distance); their weight is exp(-e^2 / (4 core^2)).  Candidates
sharing a crossing never agree.  The leading eigenvector of that table is large on the biggest group of candidates
that agree with each other; candidates are accepted largest first, skipping any that shares a crossing with one
already accepted and any that agrees with none of them.  The score is the sum of the weights among the accepted
(what spectral matching maximises): it grows with the number of matches that agree.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import geom  # noqa: E402

MAX_ROUNDS = 200           # engineering: a stop for the power iteration (rounds used are returned)


def candidates(scan, pl, map_xy, map_tree, cvec):
    """(i, a) pairs: scan crossing i lands within 4 broad spreads of today's crossing a."""
    X = geom.apply(*pl, scan)
    r = np.hypot(*(X - X.mean(0)).T)
    _, broad, _ = cvec(r)
    hits = map_tree.query_ball_point(X, 4 * broad)
    lens = np.fromiter((len(h) for h in hits), int, len(hits))
    return np.repeat(np.arange(len(scan)), lens), np.fromiter((x for h in hits for x in h), int, int(lens.sum()))


def affinity(scan, pl, map_xy, ci, ca, cvec) -> np.ndarray:
    s, th, _ = pl
    P = geom.apply(s, th, np.zeros(2), scan[ci])
    Q = map_xy[ca]
    dP = P[:, None] - P[None]
    e = np.hypot(*np.moveaxis((Q[:, None] - Q[None]) - dP, 2, 0))
    r = np.hypot(dP[..., 0], dP[..., 1])
    core = cvec(r.ravel())[0].reshape(r.shape)
    M = np.where(e <= 3 * math.sqrt(2) * core, np.exp(-e ** 2 / (4 * core ** 2)), 0.0)
    M[(ci[:, None] == ci[None]) | (ca[:, None] == ca[None])] = 0.0
    return M


def match(scan, pl, map_xy, map_tree, cvec) -> dict:
    """{pairs: [(i, a)], score, eigenvalue, candidates, rounds}."""
    ci, ca = candidates(scan, pl, map_xy, map_tree, cvec)
    n = len(ci)
    if n < 2:
        return {"pairs": [], "score": 0.0, "eigenvalue": 0.0, "candidates": n, "rounds": 0}
    M = affinity(scan, pl, map_xy, ci, ca, cvec)
    v = np.full(n, 1 / math.sqrt(n))
    lam = 0.0
    for rounds in range(1, MAX_ROUNDS + 1):
        w = M @ v
        new = float(np.linalg.norm(w))
        if new == 0:
            return {"pairs": [], "score": 0.0, "eigenvalue": 0.0, "candidates": n, "rounds": rounds}
        w /= new
        done = abs(new - lam) <= 1e-9 * new
        v, lam = w, new
        if done:
            break
    taken_i, taken_a, acc = set(), set(), []
    agree = np.zeros(n)
    for c in np.argsort(-v, kind="stable"):
        if v[c] <= 0:
            break
        if ci[c] in taken_i or ca[c] in taken_a:
            continue
        if acc and agree[c] <= 0:
            continue
        acc.append(int(c))
        taken_i.add(int(ci[c])), taken_a.add(int(ca[c]))
        agree += M[c]
    x = np.zeros(n)
    x[acc] = 1
    return {"pairs": [(int(ci[c]), int(ca[c])) for c in acc], "score": float(x @ M @ x) / 2, "eigenvalue": lam,
            "candidates": n, "rounds": rounds}
