"""The mixture shift solve: every pair hands over its 2-D match map (from Step 2, kept in memory);
weighted least squares places the sheets of one group in three steps:

Phase 1 (outlier rejection on the maps' top peaks):
  1. Initial prior per pair from top peak strength `q_e = T_e / (T_e + median(T))` (scale-invariant, in (0, 1)),
     weighted in Phase 1 by top-peak distinctness `max((T_e - R_e) / T_e, 1e-3)` with Rayleigh-median initial spread
     so ambiguous tied periodic repeats cannot outvote unambiguous seams before Phase 2 re-reads.
  2. Weighted least squares on the pairs' top placements (`join.solve_shift`, group's first sheet fixed), pair weight
     w (initially w = q_p1).
  3. Two-part mixture weight w = q_p1 N(r; 0, sigma2 I) / (q_p1 N + (1 - q_p1) / A), iterated until weights settle.
     Outliers (e.g. an empty corner seam like 1980 8-9, or a +1-block periodic alias) drop to w ~ 0 before any
     re-reading occurs, so they cannot pull neighbours off their true peaks.

2-D map consensus (`_consensus_2d`):
  4. For any non-root sheet touching a Phase 1 outlier (w < 0.5), sum the dilated excess match score
     max(score - mean_s, 0) of its incident maps whose other endpoint is anchored (using width-invariant elliptical
     max-dilation with radius max(sigma_w, peak_r) and an anchored strong-support guard) and move the sheet to the
     joint maximum.  Rescues degree-2 sheets with periodic or tied peaks (e.g. 1960 sheet 4, 1929 sheet 9) without
     letting a weak empty seam (1980 8-9) outvote a strong real seam (9-10).

Phase 2 (alternating 2-D match-map re-read & global solve):
  5. Starting from that placement, each pair re-reads its shift from its 2-D match map under N(shift; implied,
     sigma2_read I), accepting an off-top re-read only when sc_n >= 0.5 * top_score and sc_n > mean_s.
  6. Mixture weights update using the full peak-strength prior `sc / (sc + med_t)` (never penalising sharp periodic
     street grids once re-read) and residual, and WLS re-solves until weights and shifts settle.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np
from scipy.special import expit

from . import fourier as join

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


def _reread_from_map(res, implied_c, sigma2_w, min_score=0.0):
    """Re-read the best shift from res['map'] under N(shift; implied, sigma2_w I) restricted to pixels at or above
    `min_score` (so a weak peak shoulder near `implied_c` cannot beat an adjacent valid peak summit or trigger an
    oscillating fallback to `top_sim`).  Returns (sim, centre, score)."""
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
    pos = hp & (score > 0) & (score >= min_score)
    if not pos.any():
        pk0 = res["peaks"][0]
        return pk0["sim"], pk0["centre"], float(pk0["score"])
    lp = np.where(pos, np.log(np.where(pos, score, 1.0)) + lg, -np.inf)
    i, j = (int(v) for v in np.unravel_index(int(np.argmax(lp)), lp.shape))
    fi, fj = _subpixel(score, i, j)
    sim = (r, th, o + np.array([fj, fi], float) - off)
    centre = join.apply_sim(sim, cb[None])[0]
    return sim, centre, float(score[i, j])


def _consensus_2d(sheets, keys, world, w, res, mean_s, rs, blur_sigma):
    """2-D map consensus: for any non-root sheet touching a Phase 1 outlier (w < 0.5), sum the width-invariant
    dilated excess match score max(score - mean_s, 0) of its incident edges whose other endpoint is anchored, warped
    into world working-px coordinates of t_s, and move t_s to the joint maximum.  Morphological max-dilation over a
    disc of radius ceil(blur_sigma) (Phase 1's spatial uncertainty floored at one street width, with a 5% Gaussian
    tie-breaker to centre the peak) lets sharp 1-px peaks within Phase 1's loop-distortion spread overlap at full
    unattenuated height without favouring broad outlier bumps.  An already-anchored sheet only moves if the consensus
    peak achieves strictly more strongly agreeing incident edges (>= 0.5 * top) than already supported it in Phase 1."""
    root = sheets[0]
    inc = {s: [] for s in sheets}
    for k in keys:
        if "map" not in res[k]:
            continue
        inc[k[0]].append((k[1], k))
        inc[k[1]].append((k[0], k))
    inlier_n = {s: sum(1 for _, k in inc[s] if w[k] >= 0.5) for s in sheets}
    conflicted = [s for s in sheets if s != root and any(w[k] < 0.5 for _, k in inc[s])]
    if not conflicted:
        return world, []
    # Anchored = root, unconflicted sheet with an inlier, or conflicted sheet whose majority (>= 2) of edges are
    # Phase-1 inliers; a 1-inlier / 1-outlier degree-2 corner sheet stays unanchored so its stronger real seam can
    # rescue it from a weak empty seam.
    anchored = {root} | {s for s in sheets if inlier_n[s] > 0 and s not in conflicted}
    anchored |= {s for s in conflicted if inlier_n[s] >= 2 and inlier_n[s] >= len(inc[s]) - inlier_n[s]}
    conflicted.sort(key=lambda s: (s in anchored, inlier_n[s], max((w[k] for _, k in inc[s]), default=0.0)))

    rad = max(int(math.ceil(blur_sigma)), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    lift, strong = {}, {}
    for _, k in [item for s in conflicted for item in inc[s]]:
        if k in lift:
            continue
        mp = res[k]["map"]
        sc = mp["score"]
        pos = mp["hp"] & (sc > mean_s[k])
        L = np.zeros(sc.shape, np.float32)
        L[pos] = (sc[pos] - mean_s[k]).astype(np.float32)
        dil = cv2.dilate(L, kernel)
        blur = cv2.GaussianBlur(L, (0, 0), max(float(blur_sigma), 1.0), borderType=cv2.BORDER_CONSTANT)
        lift[k] = (0.95 * dil + 0.05 * blur).astype(np.float32)
        # Local maximum of raw score within rad px (for counting strong-peak support >= 0.5 * top)
        sc_pos = np.where(mp["hp"], sc, 0.0).astype(np.float32)
        strong[k] = (cv2.dilate(sc_pos, kernel) >= 0.5 * res[k]["peaks"][0]["score"]).astype(np.float32)

    world = dict(world)
    moved_sheets = []
    for _ in range(min(max(len(conflicted) + 2, 3), MAX_ROUNDS)):
        any_moved = False
        for s in conflicted:
            terms = []
            for nb, k in inc[s]:
                if nb not in anchored:
                    continue
                mp = res[k]["map"]
                a, b = k
                ra, tha = rs[a]
                A = ra * join.rot(tha)
                d0 = mp["o"] - mp["off"]
                t_nb = np.asarray(world[nb][2], float)
                if s == b:
                    M_lin = A
                    M_t = t_nb + A @ d0
                else:
                    M_lin = -A
                    M_t = t_nb - A @ d0
                terms.append((lift[k], strong[k], M_lin, M_t))
            if not terms:
                continue
            pts = []
            for L, _, M_lin, M_t in terms:
                H, W = L.shape
                corners = np.array([[0, 0], [W - 1, 0], [0, H - 1], [W - 1, H - 1]], float)
                pts.append(corners @ M_lin.T + M_t)
            all_p = np.vstack(pts)
            x0, y0 = np.floor(all_p.min(0)).astype(int)
            x1, y1 = np.ceil(all_p.max(0)).astype(int) + 1
            W_box, H_box = int(x1 - x0), int(y1 - y0)
            if W_box <= 0 or H_box <= 0 or W_box * H_box > 16_000_000:
                continue
            acc = np.zeros((H_box, W_box), np.float32)
            sup = np.zeros((H_box, W_box), np.float32)
            orig = np.array([x0, y0], float)
            for L, S_k, M_lin, M_t in terms:
                M_box = np.hstack([M_lin, (M_t - orig)[:, None]]).astype(np.float64)
                acc += cv2.warpAffine(L, M_box, (W_box, H_box), flags=cv2.INTER_LINEAR, borderValue=0.0)
                sup += cv2.warpAffine(S_k, M_box, (W_box, H_box), flags=cv2.INTER_NEAREST, borderValue=0.0)
            if float(acc.max()) <= 0.0:
                continue
            iy, ix = np.unravel_index(int(np.argmax(acc)), acc.shape)
            t_new = np.array([x0 + ix, y0 + iy], float)
            t_old = np.asarray(world[s][2], float)
            dist = float(np.hypot(*(t_new - t_old)))
            if s in anchored:
                ox, oy = int(round(t_old[0] - x0)), int(round(t_old[1] - y0))
                sup_old = int(round(float(sup[oy, ox]))) if (0 <= ox < W_box and 0 <= oy < H_box) else 0
                sup_new = int(round(float(sup[iy, ix])))
                if sup_new <= max(sup_old, inlier_n[s]):
                    continue
            if dist > 1.0 or s not in anchored:
                world[s] = (world[s][0], world[s][1], t_new)
                anchored.add(s)
                if s not in moved_sheets:
                    moved_sheets.append(s)
                any_moved = True
        if not any_moved:
            break
    return world, moved_sheets


def solve(Y, P, peak_r=3):
    """Two-phase mixture solve (Phase 1 on top peaks, 2-D map consensus for conflicted sheets, Phase 2 alternating
    2-D map re-read + WLS).  Returns (world, w, r_page (page px vectors), sigma2_page, rounds, cur_sim, cur_sc, q0,
    log)."""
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
    # Weight Phase 1 by top-peak distinctness (T - R) / T so unambiguous seams anchor the initial frame and tied
    # periodic aliases cannot outvote them before Phase 2 re-reads from the full 2-D maps.
    q_p1 = {}
    for k in keys:
        pks = res[k]["peaks"]
        T = pks[0]["score"]
        R = pks[1]["score"] if len(pks) > 1 else 0.0
        distinct = min(max((T - R) / T, 1e-3), 1.0) if T > 0 else 1e-3
        q_p1[k] = float(np.clip(q0[k] * distinct, Q_EPS, 1.0 - Q_EPS))
    w = dict(q_p1)
    qv0 = np.array([q_p1[k] for k in keys])
    log_Av = np.log([A_w[k] for k in keys])
    log = []
    sigma2_w = SIGMA2_FLOOR
    world = None
    p1_rounds = 0
    for rnd in range(1, MAX_ROUNDS + 1):
        p1_rounds = rnd
        step_edges = [dict(e, sim=top_sim[k], w=w[k]) for e, k in zip(edges, keys)]
        world, _ = join.solve_shift(sheets, step_edges, sheets[0], P["rs"])
        implied_c = {k: join.apply_sim(join.relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        r2_w = np.array([float(np.sum((top_c[k] - implied_c[k]) ** 2)) for k in keys])
        wv = np.array([w[k] for k in keys])
        if rnd == 1 and len(keys) > len(sheets) - 1:
            sigma2_w = max(float(np.median(r2_w)) / (2.0 * math.log(2.0)), SIGMA2_FLOOR)
        else:
            sigma2_w = max(float((wv * r2_w).sum() / max(2.0 * wv.sum(), 1e-12)), SIGMA2_FLOOR)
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

    # --- 2-D excess-score map consensus for sheets touching any Phase 1 outlier ---
    blur_sigma = max(math.sqrt(sigma2_w), float(peak_r))
    world, moved = _consensus_2d(sheets, keys, world, w, res, mean_s, P["rs"], blur_sigma)
    if moved:
        log.append(f"    2-D map consensus repositioned: {', '.join(moved)}")

    # --- Phase 2: re-read from 2-D match maps around the Phase 1/consensus frame & settle ---
    cur_sim = dict(top_sim)
    cur_c = dict(top_c)
    cur_sc = {k: float(res[k]["peaks"][0]["score"]) for k in keys}
    # Floor re-read spread at one street width squared so sharp 1-px peaks offset by a few px of paper stretch stay
    # reachable on large graphs without oscillating back to distant bogus top peaks
    read_floor = max(float(peak_r) ** 2, SIGMA2_FLOOR)
    sig2_read = max(sigma2_w, read_floor)
    p2_rounds = 0
    for rnd in range(1, MAX_ROUNDS + 1):
        p2_rounds = rnd
        implied_c = {k: join.apply_sim(join.relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        max_shift = 0.0
        for k in keys:
            if "map" not in res[k]:
                continue
            min_sc = max(0.5 * res[k]["peaks"][0]["score"], mean_s[k])
            sim_n, c_n, sc_n = _reread_from_map(res[k], implied_c[k], sig2_read, min_score=min_sc)
            max_shift = max(max_shift, float(np.hypot(*(c_n - cur_c[k]))))
            cur_sim[k], cur_c[k], cur_sc[k] = sim_n, c_n, sc_n

        # E-step first (evaluate weights at current sigma2_w so a distant fallback peak never poisons sigma2_w)
        r2_w = np.array([float(np.sum((cur_c[k] - implied_c[k]) ** 2)) for k in keys])
        wv = np.array([w[k] for k in keys])
        qv = np.array([
            float(np.clip(cur_sc[k] / (cur_sc[k] + med_t) if (cur_sc[k] + med_t) > 0 else 0.5, Q_EPS, 1.0 - Q_EPS))
            for k in keys
        ])
        log_qn = np.log(qv) - r2_w / (2.0 * sigma2_w) - math.log(2.0 * math.pi * sigma2_w)
        log_u = np.log1p(-qv) - log_Av
        new = expit(log_qn - log_u)
        change = float(np.max(np.abs(new - wv)))
        w = dict(zip(keys, (float(x) for x in new)))

        # M-step: solve world with updated weights, then update sigma2_w from the updated inlier residuals
        step_edges = [dict(e, sim=cur_sim[k], w=w[k]) for e, k in zip(edges, keys)]
        world, _ = join.solve_shift(sheets, step_edges, sheets[0], P["rs"])
        implied_new = {k: join.apply_sim(join.relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        r2_new = np.array([float(np.sum((cur_c[k] - implied_new[k]) ** 2)) for k in keys])
        sigma2_w = max(float((new * r2_new).sum() / max(2.0 * new.sum(), 1e-12)), SIGMA2_FLOOR)
        sig2_read = max(sigma2_w, read_floor)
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
    world, w, r_page, sigma2, rounds, cur_sim, cur_sc, q0, log = solve(Y, P, peak_r=peak_r)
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
