"""The mixture solve (spike, 2026-12-09): every pair hands over its match map's top and how decisively it wins; one
weighted least squares places the sheets (of one group of joined sheets); pairs that contradict the rest are
discounted by a two-part mixture; each pair's final match is read from its own map where the solve puts it.

1. q = 1 - S / T (a tie 0, no second peak 1): T the top's score, S the runner-up's (the next local maximum of the
   score at least STREET_PX + 1 working px from the top on either axis, inside the side rule's half-plane,
   score > 0; `join.peaks`).
2. Weighted least squares on the pairs' top placements (`join.solve`, the group's first sheet fixed), pair weight w
   (first w = q).
3. r = top's placement of B's kept centre on A minus the solve's, page px; sigma2 = sum w |r|^2 / (2 sum w), floored
   at SIGMA2_FLOOR working px^2; w = q N(r; 0, sigma2 I) / (q N + (1 - q) / A), A = the shifts the side rule allows
   (`allowed_n`, page px^2).  Solved again until max |change of w| < W_TOL or MAX_ROUNDS solves.
4. Each pair's match map again (`join.surface_at`, same rotation and size), times N(B's centre; the solve's, sigma2 I):
   its highest point, sub-pixel by the parabola on the surface's own score there (as `join.peaks`).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import expit

import join

SIGMA2_FLOOR = 1.0     # engineering guard: the spread never below one working px squared
W_TOL = 1e-12          # engineering: the weights have stopped changing (round-off)
MAX_ROUNDS = 1000      # engineering guard: most solves
Q_EPS = 1e-12          # numerical guard: q kept inside (0, 1) by round-off only (logs of q and 1 - q stay finite)


def priors(results):
    """q per pair from its top and second separate peak."""
    q = {}
    for e, res in results.items():
        pk = res["peaks"]
        T = pk[0]["score"]
        S = pk[1]["score"] if len(pk) > 1 else 0.0
        q[e] = float(np.clip(1.0 - S / T, Q_EPS, 1.0 - Q_EPS))
    return q


def solve(Y, P, q):
    """Steps 2-3.  Returns (world, w, r (page px vectors), sigma2 page px^2, rounds, log lines)."""
    d, sheets = P["d"], P["sheets"]
    edges = Y.edges()
    keys = [(e["a"], e["b"]) for e in edges]
    res = P["results"]
    top_c = {k: res[k]["peaks"][0]["centre"] for k in keys}
    A = {k: res[k]["allowed_n"] * d * d for k in keys}
    w = {k: q[k] for k in keys}
    log = []
    for rnd in range(1, MAX_ROUNDS + 1):
        world, _ = join.solve_shift(sheets, [dict(e, w=w[k]) for e, k in zip(edges, keys)], sheets[0], P["rs"])
        r = {k: d * (top_c[k] - join.apply_sim(join.relative(world, *k), res[k]["cb"][None])[0]) for k in keys}
        r2 = np.array([float(r[k] @ r[k]) for k in keys])
        wv = np.array([w[k] for k in keys])
        sigma2 = max(float((wv * r2).sum() / (2 * wv.sum())), SIGMA2_FLOOR * d * d)
        qv = np.array([q[k] for k in keys])
        log_qn = np.log(qv) - r2 / (2 * sigma2) - math.log(2 * math.pi * sigma2)
        log_u = np.log1p(-qv) - np.log([A[k] for k in keys])
        new = expit(log_qn - log_u)
        change = float(np.max(np.abs(new - wv)))
        if rnd <= 5 or change < W_TOL:
            log.append(f"    round {rnd}: sigma {math.sqrt(sigma2):.1f} page px, largest weight change {change:.2e}")
        w = dict(zip(keys, (float(x) for x in new)))
        if change < W_TOL:
            break
    return world, w, r, sigma2, rnd, log


def _subpixel(z, i, j):
    fi, fj = float(i), float(j)
    if 0 < i < z.shape[0] - 1 and np.isfinite(z[i - 1:i + 2, j]).all():
        fi += join._parabola(z[i - 1, j], z[i, j], z[i + 1, j])
    if 0 < j < z.shape[1] - 1 and np.isfinite(z[i, j - 1:j + 2]).all():
        fj += join._parabola(z[i, j - 1], z[i, j], z[i, j + 1])
    return fi, fj


def final_job(args):
    """Step 4 for one pair: (a, b, peak dict of the final match, info)."""
    a, b, side_a, pa, ma, pb, mb, th, r, implied_c, sigma2_w, peak_r, phi_a, ev = args
    s, o, hp = join.surface_for(ev, pa, ma, pb, mb, side_a, th, r, phi_a)
    cb = join.centroid(mb)
    cbp = r * (join.rot(th) @ cb) + o                  # B's centre at shift 0
    ti, tj = join.peaks(s.score, hp, peak_r, k=1)[0][3:5]   # the surface's top, as the pair found it
    ic = s.index_of(implied_c - cbp)                   # the solve's place for B's centre, (i, j)
    H, W = s.score.shape
    lg = -(((np.arange(H) - ic[0])[:, None]) ** 2 + ((np.arange(W) - ic[1])[None, :]) ** 2) / (2 * sigma2_w)
    pos = hp & np.isfinite(s.score) & (s.score > 0)
    # the product's highest point, taken in logs (the Gaussian underflows far away)
    lp = np.where(pos, np.log(np.where(pos, s.score, 1.0)) + lg, -np.inf)
    i, j = (int(v) for v in np.unravel_index(int(np.argmax(lp)), lp.shape))
    fi, fj = _subpixel(s.score, i, j)
    tfi, tfj = _subpixel(s.score, ti, tj)
    sim = (r, th, o + s.shift_of((fi, fj)))
    pk = {"sim": sim, "turn": th, "ratio": r, "score": float(s.score[i, j]), "centre": join.apply_sim(sim, cb[None])[0]}
    info = {"is_top": (i, j) == (int(ti), int(tj)), "from_top_w": math.hypot(fi - tfi, fj - tfj),
            "share": float(s.score[i, j] / s.score[ti, tj]),
            "depth": float(join.depth_at(s.depth_par, s.shift_of((fi, fj))))}
    return a, b, pk, info


def choose(Y, P, ex, peak_r):
    """Steps 1-4 for one group P (edges (a, b, side_a, side_b), sheets, d, pics, results).  Returns {pair: final peak
    dict}, a dict of what to report, log lines, (t solve, t final)."""
    t0 = time.perf_counter()
    d = P["d"]
    q = priors(P["results"])
    world, w, r, sigma2, rounds, log = solve(Y, P, q)
    t1 = time.perf_counter()
    side = {(a, b): (sa, sb) for a, b, sa, sb in P["edges"]}
    pics, res = P["pics"], P["results"]
    ev = P.get("evidence", "lines")
    jobs = []
    for (a, b) in w:
        implied = join.apply_sim(join.relative(world, a, b), res[(a, b)]["cb"][None])[0]
        sa, sb = side[(a, b)]
        if ev == "edge":
            ea, eb = P["edge_pics"][a], P["edge_pics"][b]
            pa_, pb_ = (ea[sa], ea["all"]), (eb["all"], eb[sb])
        else:
            pa_, pb_ = pics[a][0], pics[b][0]
        jobs.append((a, b, sa, pa_, pics[a][1], pb_, pics[b][1],
                     res[(a, b)]["turn"], res[(a, b)]["ratio"], implied, sigma2 / d ** 2, peak_r, P["phi"][a], ev))
    final, info = {}, {}
    for a, b, pk, inf in ex.map(final_job, jobs):
        final[(a, b)] = pk
        info[(a, b)] = inf
    t2 = time.perf_counter()
    log.append(f"    {rounds} solves; sigma at the end {math.sqrt(sigma2):.1f} page px; final matches off their "
               "surface's top: " + (", ".join(f"{e[0]}-{e[1]}" for e in info if not info[e]["is_top"]) or "none"))
    rep = {"q": q, "w": w, "r": {e: float(np.hypot(*v)) for e, v in r.items()}, "sigma": math.sqrt(sigma2),
           "rounds": rounds, "info": info, "A": {e: res[e]["allowed_n"] * d * d for e in w}}
    return final, rep, log, (t1 - t0, t2 - t1)

