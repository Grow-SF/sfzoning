"""The mixture solve (spike, 2026-12-09): every pair hands over its 2-D match map (from Step 2, kept in memory);
weighted least squares places the sheets of one group in two clean phases:

Phase 1 (outlier rejection on the maps' top peaks):
  1. Initial prior per pair from top peak strength: q_e = T_e / (T_e + median(T)) (scale-invariant, in (0, 1); never
     penalises sharp periodic grid seams that have a strong 1-block neighbour peak).
  2. Weighted least squares on the pairs' top placements (`join.solve_shift`, group's first sheet fixed), pair weight
     w (initially w = q).
  3. Two-part mixture weight w = q N(r; 0, sigma2 I) / (q N + (1 - q) / A), iterated until weights settle.  Outliers
     (e.g. an empty corner seam like 1980 8-9) drop to w ~ 0 before any re-reading occurs, so they cannot pull
     neighbours off their true peaks.

Phase 2 (alternating 2-D match-map re-read & global solve):
  4. Starting from the Phase 1 placement (with re-read spread initialised to the settled spread, floored at the
     median of initial residuals so 1-block-shifted periodic peaks stay in reach), each pair re-reads its shift from
     its 2-D match map under N(shift; implied, sigma2_read I).
  5. A pair's mixture weight in Phase 2 multiplies its Gaussian residual likelihood by the match map's local lift
     S_cur / mean(S) over the allowed half-plane (so an empty/outlier seam snapping onto a below-average noise speck
     near the implied shift stays at w ~ 0, while a genuine 1-block-shifted grid peak with S_cur >> mean(S) gets
     w ~ 1).  Repeats until weights and shifts settle.
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import expit

import join

SIGMA2_FLOOR = 1.0     # engineering guard: spread never below one working px squared
W_TOL = 1e-6           # engineering: mixture weights settled
SHIFT_TOL = 0.05       # engineering: re-read shifts settled (working px)
MAX_ROUNDS = 50        # engineering guard: maximum rounds per phase
Q_EPS = 1e-12          # numerical guard: q kept inside (0, 1) so logs stay finite


def priors(results):
    """Initial q per pair from peak strength T_e / (T_e + median(T))."""
    tops = [res["peaks"][0]["score"] for res in results.values() if res["peaks"]]
    med_t = float(np.median(tops)) if tops else 1.0
    q = {}
    for e, res in results.items():
        T = res["peaks"][0]["score"]
        q[e] = float(np.clip(T / (T + med_t), Q_EPS, 1.0 - Q_EPS)) if med_t > 0 else 0.5
    return q, med_t


def _subpixel(z, i, j):
    fi, fj = float(i), float(j)
    if 0 < i < z.shape[0] - 1 and z[i - 1, j] > 0 and z[i + 1, j] > 0:
        fi += join._parabola(float(z[i - 1, j]), float(z[i, j]), float(z[i + 1, j]))
    if 0 < j < z.shape[1] - 1 and z[i, j - 1] > 0 and z[i, j + 1] > 0:
        fj += join._parabola(float(z[i, j - 1]), float(z[i, j]), float(z[i, j + 1]))
    return fi, fj


def _reread_from_map(res, implied_c, sigma2_w):
    """Re-read the best shift from res['map'] under N(shift; implied, sigma2_w I).  Returns (sim, centre, score)."""
    mp = res["map"]
    score = mp["score"]
    hp = mp["hp"]
    off = mp["off"]
    o = mp["o"]
    r, th, cb = res["ratio"], res["turn"], res["cb"]
    cbp = r * (join.rot(th) @ cb) + o
    t_prime = implied_c - cbp
    ic = np.array([t_prime[1], t_prime[0]], float) + off[::-1]
    H, W = score.shape
    lg = -(((np.arange(H) - ic[0])[:, None]) ** 2 + ((np.arange(W) - ic[1])[None, :]) ** 2) / (2.0 * sigma2_w)
    pos = hp & (score > 0)
    if not pos.any():
        pk0 = res["peaks"][0]
        return pk0["sim"], pk0["centre"], 0.0
    lp = np.where(pos, np.log(np.where(pos, score, 1.0)) + lg, -np.inf)
    i, j = (int(v) for v in np.unravel_index(int(np.argmax(lp)), lp.shape))
    fi, fj = _subpixel(score, i, j)
    sim = (r, th, o + np.array([fj, fi], float) - off)
    centre = join.apply_sim(sim, cb[None])[0]
    return sim, centre, float(score[i, j])


def solve(Y, P):
    """Two-phase mixture solve (Phase 1 on top peaks, Phase 2 alternating 2-D map re-read + WLS).
    Returns (world, w, r_page (page px vectors), sigma2_page, rounds, cur_sim, cur_sc, q0, log)."""
    d, sheets = P["d"], P["sheets"]
    edges = Y.edges()
    keys = [(e["a"], e["b"]) for e in edges]
    res = P["results"]
    q0, med_t = priors(res)
    top_sim = {k: res[k]["peaks"][0]["sim"] for k in keys}
    top_c = {k: res[k]["peaks"][0]["centre"] for k in keys}
    A_w = {k: max(float(res[k]["allowed_n"]), 1.0) for k in keys}
    # Mean positive score on each map's allowed half-plane (baseline for chance matches)
    mean_s = {}
    for k in keys:
        mp = res[k].get("map")
        if mp is not None:
            pos = mp["hp"] & (mp["score"] > 0)
            mean_s[k] = float(mp["score"][pos].mean()) if pos.any() else 1e-12
        else:
            mean_s[k] = 1e-12

    # --- Phase 1: settle outlier weights on top peaks before re-reading ---
    w = {k: q0[k] for k in keys}
    qv0 = np.array([q0[k] for k in keys])
    log_Av = np.log([A_w[k] for k in keys])
    log = []
    sigma2_w = SIGMA2_FLOOR
    sigma2_p1_init = SIGMA2_FLOOR
    world = None
    p1_rounds = 0
    for rnd in range(1, MAX_ROUNDS + 1):
        p1_rounds = rnd
        step_edges = [dict(e, sim=top_sim[k], w=w[k]) for e, k in zip(edges, keys)]
        world, _ = join.solve_shift(sheets, step_edges, sheets[0], P["rs"])
        implied_c = {k: join.apply_sim(join.relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        r2_w = np.array([float(np.sum((top_c[k] - implied_c[k]) ** 2)) for k in keys])
        wv = np.array([w[k] for k in keys])
        sigma2_w = max(float((wv * r2_w).sum() / max(2.0 * wv.sum(), 1e-12)), SIGMA2_FLOOR)
        if rnd == 1:
            sigma2_p1_init = sigma2_w
        log_qn = np.log(qv0) - r2_w / (2.0 * sigma2_w) - math.log(2.0 * math.pi * sigma2_w)
        log_u = np.log1p(-qv0) - log_Av
        new = expit(log_qn - log_u)
        change = float(np.max(np.abs(new - wv)))
        if rnd <= 3 or change < W_TOL:
            log.append(f"    phase 1 round {rnd}: sigma {math.sqrt(sigma2_w) * d:.1f} page px, max weight change "
                       f"{change:.2e}")
        w = dict(zip(keys, (float(x) for x in new)))
        if change < W_TOL:
            break

    # --- Phase 2: re-read from 2-D match maps around the Phase 1 frame & settle ---
    cur_sim = dict(top_sim)
    cur_c = dict(top_c)
    cur_sc = {k: float(res[k]["peaks"][0]["score"]) for k in keys}
    # Start re-reading at a spread wide enough to reach 1-block periodic neighbours (Phase 1 round-1 spread)
    sig2_read = max(sigma2_w, sigma2_p1_init / 4.0)
    p2_rounds = 0
    for rnd in range(1, MAX_ROUNDS + 1):
        p2_rounds = rnd
        implied_c = {k: join.apply_sim(join.relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        max_shift = 0.0
        for k in keys:
            if "map" not in res[k]:
                continue
            sim_n, c_n, sc_n = _reread_from_map(res[k], implied_c[k], sig2_read)
            # Only snap off the top peak if the re-read spot sits above the map's chance background AND is at least
            # half of the pair's own top peak (otherwise keep the top peak so true outliers stay flagged as outliers)
            if sc_n >= 0.5 * res[k]["peaks"][0]["score"] and sc_n > mean_s[k]:
                max_shift = max(max_shift, float(np.hypot(*(c_n - cur_c[k]))))
                cur_sim[k], cur_c[k], cur_sc[k] = sim_n, c_n, sc_n
            else:
                max_shift = max(max_shift, float(np.hypot(*(top_c[k] - cur_c[k]))))
                cur_sim[k], cur_c[k], cur_sc[k] = top_sim[k], top_c[k], float(res[k]["peaks"][0]["score"])

        r2_w = np.array([float(np.sum((cur_c[k] - implied_c[k]) ** 2)) for k in keys])
        wv = np.array([w[k] for k in keys])
        sigma2_w = max(float((wv * r2_w).sum() / max(2.0 * wv.sum(), 1e-12)), SIGMA2_FLOOR)
        qv = np.array([float(np.clip(cur_sc[k] / (cur_sc[k] + med_t), Q_EPS, 1.0 - Q_EPS)) for k in keys])
        log_qn = np.log(qv) - r2_w / (2.0 * sigma2_w) - math.log(2.0 * math.pi * sigma2_w)
        log_u = np.log1p(-qv) - log_Av
        new = expit(log_qn - log_u)
        change = float(np.max(np.abs(new - wv)))
        w = dict(zip(keys, (float(x) for x in new)))

        step_edges = [dict(e, sim=cur_sim[k], w=w[k]) for e, k in zip(edges, keys)]
        world, _ = join.solve_shift(sheets, step_edges, sheets[0], P["rs"])
        sig2_read = max(sigma2_w, SIGMA2_FLOOR)
        if rnd <= 3 or (change < W_TOL and max_shift < SHIFT_TOL):
            log.append(f"    phase 2 round {rnd}: sigma {math.sqrt(sigma2_w) * d:.1f} page px, max weight change "
                       f"{change:.2e}, max shift change {max_shift * d:.1f} page px")
        if change < W_TOL and max_shift < SHIFT_TOL:
            break

    r_page = {k: d * (cur_c[k] - join.apply_sim(join.relative(world, *k), res[k]["cb"][None])[0]) for k in keys}
    return world, w, r_page, sigma2_w * d * d, p1_rounds + p2_rounds, cur_sim, cur_sc, q0, log


def choose(Y, P, ex, peak_r):
    """Run the two-phase mixture solve for one group P.  Returns {pair: final peak dict}, a dict of what to report,
    log lines, (t solve, t final)."""
    t0 = time.perf_counter()
    d = P["d"]
    res = P["results"]
    world, w, r_page, sigma2, rounds, cur_sim, cur_sc, q0, log = solve(Y, P)
    t1 = time.perf_counter()

    final, info = {}, {}
    for k in w:
        pk0 = res[k]["peaks"][0]
        sim = cur_sim[k]
        centre = join.apply_sim(sim, res[k]["cb"][None])[0]
        from_top_w = float(np.hypot(*(centre - pk0["centre"])))
        mp = res[k].get("map")
        depth = float(join.depth_at(mp["depth_par"], sim[2] - mp["o"])) if mp is not None else float("nan")
        final[k] = {"sim": sim, "turn": res[k]["turn"], "ratio": res[k]["ratio"], "score": cur_sc[k],
                    "centre": centre}
        info[k] = {
            "is_top": from_top_w < 1.0,
            "from_top_w": from_top_w,
            "share": float(cur_sc[k] / pk0["score"]) if pk0["score"] > 0 else 0.0,
            "depth": depth,
        }
    t2 = time.perf_counter()
    log.append(f"    {rounds} solves; sigma at the end {math.sqrt(sigma2):.1f} page px; final matches off their "
               "surface's top: " + (", ".join(f"{e[0]}-{e[1]}" for e in info if not info[e]["is_top"]) or "none"))
    rep = {"q": q0, "w": w, "r": {e: float(np.hypot(*v)) for e, v in r_page.items()}, "sigma": math.sqrt(sigma2),
           "rounds": rounds, "info": info, "A": {e: res[e]["allowed_n"] * d * d for e in w}, "world": world}
    return final, rep, log, (t1 - t0, t2 - t1)
