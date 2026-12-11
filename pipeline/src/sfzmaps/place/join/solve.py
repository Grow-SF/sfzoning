"""Join a year's scanned zoning-map sheets to each other from the print alone.

uv run --project pipeline python -m sfzmaps.place.join <series> [--evidence auto|lines|frontier] [--no-prior]

The evidence is each sheet's extracted street graph (data/streets/<S>/<sheet>.npz: centre lines and crossings); the
street picture of steps 1-2 is the centre lines drawn at the sheet's median crossing width_px (`sheets.graph_of`),
reduced to each sheet's working grid (`sheets.working_scales`, scaled by north-up page height so mixed-DPI scans
such as 1921 sheet 12 share one working scale).  Steps 1-3 only solve rotations, scales, and translations;
Step 4 (`crossings.solve_held`) jointly refines each sheet's shift, rotation, and scale from matched street crossings.
The scans are read for the mosaic picture only.

1. Rotation (`fourier.sheet_turn`, `solve_turns`): per neighbour pair, one log-polar FFT magnitude comparison of the two
   sheets' street pictures faded from each joining side (`FADE = 0.5`), evaluated at unit working scale (`r = 1.0`)
   inside `|turn| <= TURN_MAX_DEG` (60 deg, excluding +-90 deg grid-symmetry aliases while keeping diagonal sections).
   Each group's sheet rotations are solved in two phases: heteroscedastic curvature-weighted Gaussian + uniform(120 deg)
   mixture EM on the top peaks (weighting each pair by its +-2 deg peak curvature so broad curvy-hill spectra cannot
   outvote sharp grid seams), then anchored-neighbour 1-D log-lift consensus across the correlation curves (`C[0]`),
   local-peak re-read, and a second curvature-weighted EM solve; `s_rot` is the settled EM spread (floored at
   `D_THETA / 2`).
1b. Optional automatic coarse global prior (`anchor.anchor_series`, enabled unless `--no-prior` or `today.npz` is
   absent): matches each sheet's street crossings against `data/placeref/today.npz` via a single-FFT Chamfer field,
   neighbour-frame compass propagation, and similarity ICP (zero hand-picked control points).  Provides photocopy/camera
   scale ratios (preserving Step 1's print-to-print rotations within +-2.5 deg) and ~1-block search windows for Step 2
   only; Steps 3-4 remain strictly print-to-print so historic street positions are preserved faithfully.
2. Match map (`fourier.pair_at`, `evidence=auto` by default): automatically selects `lines` (2-D overlapping street
   interiors: phase correlation x street-ink agreement x `depth_weight`) vs. `frontier` (two-channel abutting outer
   street frontier `F` + zero-mean inward-arriving perpendicular-street density `T` from `fourier.frontier_pics`, matched
   by unit-norm FFT cross-correlation) by signal-to-background ratio (and per-pair hybrid selection inside each coarse
   prior window when Step 1b is active).  Match maps are kept in memory for Step 3.
3. Placing (`mixture.choose`): per group of sheets, Phase 1 distinctness-weighted Gaussian + uniform(`A_w`) mixture EM
   on top peaks (with Rayleigh-median initial spread so tied periodic aliases drop out before re-reading), 2-D dilated
   excess-score consensus for any sheet touching a Phase 1 outlier, and Phase 2 alternating 2-D match-map re-read and
   weighted least squares with full peak-strength priors `sc / (sc + med(T))`.
4. Crossing fit (`crossings.match_crossings`, `crossings.solve_held`): ROUNDS rounds of mutual-nearest crossing matching
   within R (half the seam's shortest street repeat) and iterative mixture-weighted least squares (per-crossing
   Gaussian vs uniform-on-disc(`pi R_e^2`) responsibility, zero hand-picked cutoff), excluding Step 3 outliers from
   round 0 and holding rotation by `s_rot` and log scale by `s_size` measured from round-0 crossing scale residuals
   (floored at `fingerprint.D_RHO`).
5. Pictures (`sheets.run_pictures`).
A sheet with no neighbour in the table, or whose every pair failed, is not joined (printed, and written in
sheets-<S>.csv); a pair whose match map has no positive spot is not used (printed, and written in pairs-<S>.csv).
Writes data/place/join/<S>/: mosaic-<S>.jpg, seams-<S>.jpg, pairs-<S>.csv, mixture-<S>.csv,
loops-<S>.csv (every loop of three or four sheets in the table: report only), sheets-<S>.csv, solve.pkl.
"""
from __future__ import annotations

import csv
import math
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

from sfzmaps.place import fingerprint
from sfzmaps.place.streets import series_sheets

from . import anchor
from . import crossings as s2_year
from . import fourier as join
from . import mixture
from . import sheets as run_year

POOL = min(os.cpu_count() or 4, 8)  # engineering: worker threads (cv2/scipy/PIL release the GIL)
ROUNDS = 3                   # engineering: crossing match-and-solve rounds after the coarse join
MIN_MATCHES = 3              # geometric minimum: 2-D similarity fit needs >= 3 crossing pairs


def _measure_job(args):
    """One seam's matched street crossings (`s2_year.match_crossings`); a failure is returned as its message, never
    raised."""
    series, a, b, ka, kb, Mab, preloaded = args
    t0 = time.perf_counter()
    try:
        got = s2_year.match_crossings(series, a, b, ka, kb, Mab, preloaded=preloaded)
    except Exception as err:           # noqa: BLE001  one broken pair never stops the year
        got = f"its crossing match failed: {type(err).__name__}: {err}"
    return (a, b), got, time.perf_counter() - t0


def solvable(g, corr, lab):
    """None when every sheet of g is tied to g's first through matched pairs; else why the solve cannot run."""
    adj = {s: set() for s in g}
    for a, b in corr:
        if a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    seen = {g[0]}
    stack = [g[0]]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    if len(seen) == len(g):
        return None
    left = [lab[s] for s in g if s not in seen]
    return "no pair with crossings ties sheet(s) " + ", ".join(left) + f" to sheet {lab[g[0]]}"


def loop_sum(cyc, turn):
    """The sum of the pairs' measured rotations round a loop (deg ccw); turn[(a, b)]: B on A."""
    tot = 0.0
    for i in range(len(cyc)):
        a, b = cyc[i], cyc[(i + 1) % len(cyc)]
        tot += turn[(a, b)] if (a, b) in turn else -turn[(b, a)]
    return tot


def solve_turns(g, meas, lab):
    """Step 1's solve for one group g of sheets (`nat` order): each sheet's rotation th from the measured pairs
    meas {(a, b): (th, height[, row])} (B on A, radians; optional 1-D correlation curve `row = C[0]` over [0, 180)
    at step D_THETA).  Runs in two phases (the 1-D analogue of Step 3):
      1. Gaussian + uniform(2 * TURN_MAX_DEG) mixture EM on each pair's top spectral peak.
      2. When curves `row` are supplied, vectorized coordinate ascent on the sum of per-edge log-lift curves
         max(0, log(row / mean_positive(row))) over the already-computed FFT angle grid resolves ambiguous multi-peak
         pairs (e.g. diagonal sheets or diagonal street grids), followed by local-peak re-read and a second EM solve.
    Working size is 1.0 for every sheet (sheets share one working scale via `run_year.working_scales`).
    Returns ({sheet: (1.0, th)}, s_rot_rad, {pair: weight}, notes)."""
    root = g[0]
    out = {s: (1.0, 0.0) for s in g}
    free = [s for s in g if s != root]
    keys = [e for e in meas if e[0] in g and e[1] in g]
    notes = []
    if not free or not keys:
        return out, math.radians(fingerprint.D_THETA), {}, notes
    col = {s: i for i, s in enumerate(free)}
    A = np.zeros((len(keys), len(free)))
    bt = np.zeros(len(keys))
    hv = np.zeros(len(keys))
    has_rows = all(len(meas[e]) >= 3 and meas[e][2] is not None and len(meas[e][2]) > 0 for e in keys)
    for i, (a, b) in enumerate(keys):
        if b != root:
            A[i, col[b]] = 1.0
        if a != root:
            A[i, col[a]] = -1.0
        bt[i], hv[i] = meas[(a, b)][:2]
    dth = fingerprint.D_THETA
    span_rad = math.radians(2.0 * join.TURN_MAX_DEG)
    floor2 = math.radians(dth / 2.0) ** 2
    rows = {e: np.asarray(meas[e][2], float) for e in keys} if has_rows else {}
    nt = len(rows[keys[0]]) if has_rows else 0
    curv_step = max(int(round(2.0 / dth)), 1)   # +-2 deg span for peak curvature (Fisher precision) on C[0]

    def _prec(bt_v):
        if not has_rows:
            return np.ones(len(keys), float)
        curv = np.zeros(len(keys), float)
        for i, e in enumerate(keys):
            r = rows[e]
            k = int(round((-math.degrees(float(bt_v[i]))) / dth)) % nt
            c0 = float(r[k])
            cm = float(r[(k - curv_step) % nt])
            cp = float(r[(k + curv_step) % nt])
            curv[i] = max((2.0 * c0 - cm - cp) / ((curv_step * dth) ** 2), 1e-6)
        med_c = float(np.median(curv))
        return curv / med_c if med_c > 0 else np.ones(len(keys), float)

    def _run_em(bt_v, w_init, prec):
        w = np.clip(w_init, 1e-3, 1.0)
        sig2 = floor2
        for it in range(mixture.MAX_ROUNDS):
            sw = np.sqrt(np.maximum(w * prec, 1e-12))
            xt = np.linalg.lstsq(A * sw[:, None], bt_v * sw, rcond=None)[0]
            res = A @ xt - bt_v
            if it == 0 and len(keys) > len(free):
                sig2 = max((1.4826 * float(np.median(np.sqrt(prec) * np.abs(res)))) ** 2, floor2)
            else:
                sig2 = max(float((w * prec * res ** 2).sum() / max(w.sum(), 1e-12)), floor2)
            var_e = np.clip(sig2 / prec, floor2, span_rad ** 2 / 12.0)
            log_in = -0.5 * res ** 2 / var_e - 0.5 * np.log(2.0 * np.pi * var_e)
            log_out = -math.log(span_rad)
            w_new = expit(log_in - log_out)
            if float(np.max(np.abs(w_new - w))) < mixture.W_TOL:
                w = w_new
                break
            w = w_new
        return xt, w, sig2

    xt, w, sig2 = _run_em(bt, hv, _prec(bt))

    if has_rows:
        angs_deg = (np.arange(nt) * dth + 90.0) % 180.0 - 90.0
        in_band = np.abs(angs_deg) <= join.TURN_MAX_DEG
        lift, bg_map = {}, {}
        for e, r in rows.items():
            pos = r[in_band & (r > 0)]
            bg = float(pos.mean()) if len(pos) else 1e-12
            bg_map[e] = bg
            L = np.zeros(nt, float)
            ok = in_band & (r > bg)
            L[ok] = np.log(r[ok] / bg)
            lift[e] = L

        # deg[s] = -degrees(th_s) (ccw); row[k] measures deg[b] - deg[a] = angs_deg[k]
        # Only reposition sheets touching a Phase-1 rotation outlier (w < 0.5), least-anchored first, summing
        # log-lift over anchored neighbours (the 1-D analogue of `mixture._consensus_2d`), so unanchored garbage
        # sheets (e.g. 1929 sheets 8 & 9) cannot pull an already-anchored hub (sheet 7) off its true basin.
        # Anchor on the best-supported sheet (preferring `root` on ties) so even an all-outlier `g[0]` corner sheet
        # can be pulled into alignment by a consistent core and re-zeroed afterward.
        deg = {root: 0.0}
        for s in free:
            deg[s] = -math.degrees(float(xt[col[s]]))
        inc = {s: [] for s in g}
        for i, (a, b) in enumerate(keys):
            inc[a].append((b, (a, b), -1, float(w[i])))
            inc[b].append((a, (a, b), +1, float(w[i])))
        inlier_n = {s: sum(1 for _, _, _, wi in inc[s] if wi >= 0.5) for s in g}
        anchor = max(g, key=lambda s: (inlier_n[s], s == root))
        conflicted = [s for s in g if s != anchor and any(wi < 0.5 for _, _, _, wi in inc[s])]
        # A sheet whose majority of edges are outliers (or with 0 inliers) is unanchored until resolved
        anchored = {anchor} | {s for s in g if inlier_n[s] > 0 and s not in conflicted}
        anchored |= {s for s in conflicted if inlier_n[s] >= 2 and inlier_n[s] >= len(inc[s]) - inlier_n[s]}
        conflicted.sort(key=lambda s: (s in anchored, inlier_n[s]))
        grid_idx = np.arange(nt)
        if conflicted:
            for _ in range(mixture.MAX_ROUNDS):
                moved = False
                for s in conflicted:
                    tot = np.zeros(nt, float)
                    n_used = 0
                    for nb, e, sgn, _ in inc[s]:
                        if nb not in anchored:
                            continue
                        k_nb = int(round(deg[nb] / dth)) % nt
                        idx = (grid_idx - k_nb) % nt if sgn == +1 else (k_nb - grid_idx) % nt
                        tot += lift[e][idx]
                        n_used += 1
                    if n_used == 0 or float(tot.max()) <= 0.0:
                        continue
                    best_deg = float(angs_deg[int(np.argmax(tot))])
                    if abs(((best_deg - deg[s] + 90.0) % 180.0) - 90.0) > dth or s not in anchored:
                        deg[s] = best_deg
                        anchored.add(s)
                        moved = True
                if not moved:
                    break
            if root != anchor:
                d0 = deg[root]
                deg = {s: ((v - d0 + 90.0) % 180.0) - 90.0 for s, v in deg.items()}

        bt2, hv2 = bt.copy(), hv.copy()
        for i, e in enumerate(keys):
            a, b = e
            r = rows[e]
            rel = ((deg[b] - deg[a] + 90.0) % 180.0) - 90.0
            if abs(rel) <= join.TURN_MAX_DEG + 2.0 * dth:
                rel_c = float(np.clip(rel, -join.TURN_MAX_DEG, join.TURN_MAX_DEG))
                k = int(round(rel_c / dth)) % nt
                # Climb to the nearest local peak on the 1-D correlation curve within |ang| <= TURN_MAX_DEG
                for _ in range(nt):
                    kl, kr = (k - 1) % nt, (k + 1) % nt
                    best_val, best_idx = r[k], k
                    for idx in (kl, kr):
                        if in_band[idx] and r[idx] > best_val:
                            best_val, best_idx = r[idx], idx
                    if best_idx == k:
                        break
                    k = best_idx
                if r[k] > bg_map[e]:
                    ft = k + join._parabola(r[(k - 1) % nt], r[k], r[(k + 1) % nt])
                    d_peak = (ft * dth + 90.0) % 180.0 - 90.0
                    bt2[i] = -math.radians(d_peak)
                    hv2[i] = float(r[k])
        bt, hv = bt2, hv2
        xt, w, sig2 = _run_em(bt, hv, _prec(bt))

    for s in free:
        out[s] = (1.0, float(xt[col[s]]))
    rot_w = dict(zip(keys, (float(v) for v in w)))
    for i, e in enumerate(keys):
        if w[i] < 0.5:
            notes.append(f"pair {lab[e[0]]}-{lab[e[1]]}: rotation outlier downweighted (measured "
                         f"{-math.degrees(bt[i]):+.2f} deg, solved {-math.degrees(float((A @ xt)[i])):+.2f} deg, "
                         f"w={w[i]:.3f})")
    return out, math.sqrt(sig2), rot_w, notes


def _sbr_and_mean(res):
    """Signal-to-background ratio (`top / mean_positive`) and positive-spot mean of a pair's Step 2 match map."""
    mp = res.get("map")
    if mp is None or not res.get("peaks"):
        return 0.0, 0.0
    sc = mp["score"]
    pos = mp["hp"] & (sc > 0)
    mu = float(sc[pos].mean()) if pos.any() else 0.0
    return (float(res["peaks"][0]["score"]) / mu if mu > 0 else 0.0), mu


def _window_one(res, t_prior, rad_wpx):
    """Window a pair's Step 2 map around `t_prior`, widening once to `2 * rad_wpx` if the tight disc has no peak
    exceeding the extreme-value Gaussian noise threshold `bg_full + sqrt(2 ln N_w) * sd_full`."""
    rw = anchor.window_pair_res(res, t_prior, rad_wpx, peak_r=run_year.STREET_PX)
    bg = float(rw.get("bg_full", 0.0))
    sd = float(rw.get("sd_full", 0.0))
    n_w = max(int(rw.get("allowed_n", 1)), 2)
    z_ev = math.sqrt(2.0 * math.log(n_w))
    if not rw["peaks"]:
        weak = True
    elif sd > 0.0:
        weak = (float(rw["peaks"][0]["score"]) - bg) < z_ev * sd
    else:
        weak = bg > 0.0 and float(rw["peaks"][0]["score"]) < (1.0 + z_ev) * bg
    if weak:
        rw2 = anchor.window_pair_res(res, t_prior, 2.0 * rad_wpx, peak_r=run_year.STREET_PX)
        if rw2["peaks"] and (not rw["peaks"] or float(rw2["peaks"][0]["score"]) > float(rw["peaks"][0]["score"])):
            return rw2
    return rw


def _scale_pair_res(res, k_sc):
    """Multiply a pair's peak scores, match map, and `bg_full` by `k_sc` so mixed `lines`/`frontier` edges share one
    numeric scale in `mixture.solve`."""
    out = dict(res, score_scale=float(res.get("score_scale", 1.0)) * k_sc)
    out["peaks"] = [dict(p, score=float(p["score"]) * k_sc) for p in out["peaks"]]
    if "bg_full" in out:
        out["bg_full"] = float(out["bg_full"]) * k_sc
    if out.get("map") is not None:
        out["map"] = dict(out["map"], score=(out["map"]["score"] * k_sc).astype(np.float32))
    return out


def _prune_contradicted_priors(res_l, priors, anchors, lab):
    """Drop translation priors for any sheet whose `today.npz` anchor is contradicted by an unmistakable
    print-to-print overlapping-street match (`lines`: `agree >= 0.50`, unique `sc1 >= 1.8 * sc2`, and `>= 3x`
    stronger than anything inside the prior window).  Keeps `rs`'s solved scale/rotation intact while letting
    all edges incident to the contradicted sheet run unwindowed print-to-print matching."""
    if not priors or not res_l:
        return dict(priors)
    bad_edges = []
    for e, (t_prior, rad_wpx) in priors.items():
        rl = res_l.get(e)
        if not rl or not rl.get("peaks"):
            continue
        pk1 = rl["peaks"][0]
        sc1 = float(pk1["score"])
        ag1 = float(pk1.get("agree", 0.0))
        sc2 = float(rl["peaks"][1]["score"]) if len(rl["peaks"]) > 1 else 0.0
        t1 = pk1["sim"][2]
        if float(np.hypot(*(t1 - t_prior))) <= rad_wpx:
            continue
        if ag1 < 0.50 or sc1 < 1.8 * max(sc2, 1e-12):
            continue
        rlw = _window_one(rl, t_prior, rad_wpx)
        sc_win = float(rlw["peaks"][0]["score"]) if rlw.get("peaks") else 0.0
        if sc1 >= 3.0 * max(sc_win, 1e-12):
            bad_edges.append(e)
    if not bad_edges:
        return dict(priors)

    n_tot: dict[str, int] = {}
    for a, b in priors:
        n_tot[a] = n_tot.get(a, 0) + 1
        n_tot[b] = n_tot.get(b, 0) + 1

    # Greedy hitting-set attribution: pick the sheet covering the most remaining contradicted edges (breaking ties by
    # higher contradicted-edge share, then lower `today.npz` anchor confidence) so a degree-1 neighbour cannot shield
    # a bad hub.
    rem = set(bad_edges)
    dropped: set[str] = set()
    while rem:
        n_rem: dict[str, int] = {}
        for a, b in rem:
            n_rem[a] = n_rem.get(a, 0) + 1
            n_rem[b] = n_rem.get(b, 0) + 1

        def _suspect_key(u: str) -> tuple[int, float, float, str]:
            nr = n_rem[u]
            frac = nr / max(n_tot.get(u, 1), 1)
            anc = anchors.get(u)
            conf = float(anc.llr) if (anc is not None and anc.llr > 0.0) else (
                (anc.n_in / max(anc.med_ft, 1.0)) if anc is not None else 0.0
            )
            return (nr, frac, -conf, u)

        victim = max(n_rem, key=_suspect_key)
        dropped.add(victim)
        rem = {e for e in rem if e[0] != victim and e[1] != victim}
    print("  print-to-print overlap contradicted coarse prior on sheet(s): "
          + ", ".join(lab.get(u, u) for u in sorted(dropped, key=run_year.nat))
          + " (un-windowing their seams while keeping scale/rotation)", flush=True)
    return {e: pr for e, pr in priors.items() if e[0] not in dropped and e[1] not in dropped}


def _select_anchored_evidence(res_l, fail_l, res_f, fail_f, priors, lab):
    """Per-pair `lines` vs `frontier` selection when `today.npz` coarse priors are available.

    For each anchored pair (`e in priors`), windows both `lines` and `frontier` maps around `t_prior` and selects
    `lines` iff its scale-invariant signal-to-background ratio beats `frontier` (`sl > sf`), its peak exceeds the
    extreme-value Gaussian noise bound `sqrt(2 ln N_w)`, and its local street-ink agreement beats both background
    (`al > bg_al`) and the overlap floor (`>= 0.50` when `frontier` also has a significant agreeing border match,
    `>= 0.25` when `frontier` is significant, or `> bg_al` when `frontier` is at noise level).  Any unanchored edge
    uses the series' majority evidence, and minority-evidence maps are normalized onto the majority `bg_full`."""
    all_edges = list(dict.fromkeys([*res_l, *fail_l, *res_f, *fail_f]))
    picked = {}
    failed = {}
    bgs = {"lines": [], "frontier": []}

    # First pass: resolve every pair with a `today.npz` prior
    for e in all_edges:
        if e not in priors:
            continue
        t_prior, rad_wpx = priors[e]
        rlw = _window_one(res_l[e], t_prior, rad_wpx) if e in res_l else None
        rfw = _window_one(res_f[e], t_prior, rad_wpx) if e in res_f else None
        bg_l = float(rlw.get("bg_full", _sbr_and_mean(rlw)[1])) if rlw else 0.0
        bg_f = float(rfw.get("bg_full", _sbr_and_mean(rfw)[1])) if rfw else 0.0
        sd_l = float(rlw.get("sd_full", 0.0)) if rlw else 0.0
        sd_f = float(rfw.get("sd_full", 0.0)) if rfw else 0.0
        sc_l = float(rlw["peaks"][0]["score"]) if (rlw and rlw.get("peaks")) else 0.0
        sc_f = float(rfw["peaks"][0]["score"]) if (rfw and rfw.get("peaks")) else 0.0
        sl = (sc_l / bg_l) if bg_l > 0 else 0.0
        sf = (sc_f / bg_f) if bg_f > 0 else 0.0
        z_ev_l = math.sqrt(2.0 * math.log(max(int(rlw.get("allowed_n", 2)), 2))) if rlw else 0.0
        z_ev_f = math.sqrt(2.0 * math.log(max(int(rfw.get("allowed_n", 2)), 2))) if rfw else 0.0
        lines_sig = ((sc_l - bg_l) >= z_ev_l * sd_l) if sd_l > 0 else (sl >= 1.0 + z_ev_l)
        front_sig = ((sc_f - bg_f) >= z_ev_f * sd_f) if sd_f > 0 else (sf >= 1.0 + z_ev_f)
        al = float(rlw["peaks"][0].get("agree", 0.0)) if (rlw and rlw.get("peaks")) else 0.0
        af = float(rfw["peaks"][0].get("agree", 0.0)) if (rfw and rfw.get("peaks")) else 0.0
        bg_al = float(rlw.get("bg_agree", 0.0)) if rlw else 0.0
        if front_sig and af >= 0.50:
            ag_ok = al >= 0.50 and al > bg_al
        elif front_sig:
            ag_ok = al >= 0.25 and al > bg_al
        else:
            ag_ok = al > bg_al
        if rlw and rlw.get("peaks") and sl > sf and lines_sig and ag_ok:
            chosen = dict(rlw, ev="lines", score_scale=1.0)
        elif rfw and rfw.get("peaks"):
            chosen = dict(rfw, ev="frontier", score_scale=1.0)
        elif rlw and rlw.get("peaks"):
            chosen = dict(rlw, ev="lines", score_scale=1.0)
        else:
            failed[e] = "no positive spot inside the coarse prior window: pair not used"
            continue
        picked[e] = chosen
        if chosen.get("bg_full", 0.0) > 0:
            bgs[chosen["ev"]].append(chosen["bg_full"])

    n_l = sum(1 for r in picked.values() if r["ev"] == "lines")
    n_f = sum(1 for r in picked.values() if r["ev"] == "frontier")
    if n_l > 0 or n_f > 0:
        maj_ev = "lines" if n_l >= n_f else "frontier"
    else:
        # All anchored prior windows were empty; pick majority evidence from unanchored pairs without resurrecting
        # the failed anchored pairs as unwindowed maps.
        un_l = [_sbr_and_mean(res_l[e])[0] for e in all_edges if e not in priors and e in res_l]
        un_f = [_sbr_and_mean(res_f[e])[0] for e in all_edges if e not in priors and e in res_f]
        maj_ev = "frontier" if (un_f and (not un_l or float(np.median(un_f)) > float(np.median(un_l)))) else "lines"

    # Second pass: unanchored edges inherit the series' majority evidence (never unwindowed `lines` on a `frontier` year)
    for e in all_edges:
        if e in priors:
            continue
        src = res_l if maj_ev == "lines" else res_f
        src_fail = fail_l if maj_ev == "lines" else fail_f
        alt = res_f if maj_ev == "lines" else res_l
        if e in src:
            r = dict(src[e], ev=maj_ev, score_scale=1.0)
            if r.get("map") is not None:
                r["map"] = {k: v for k, v in r["map"].items() if k != "agree"}
            _, bg = _sbr_and_mean(r)
            r["bg_full"] = bg
            picked[e] = r
            if bg > 0:
                bgs[maj_ev].append(bg)
        elif e in alt and maj_ev == "lines":
            # In a `lines` series, rescue an unanchored failed edge if `frontier` has strong agreement
            r = dict(alt[e], ev="frontier", score_scale=1.0)
            if r.get("map") is not None:
                r["map"] = {k: v for k, v in r["map"].items() if k != "agree"}
            _, bg = _sbr_and_mean(r)
            r["bg_full"] = bg
            al_f = float(r["peaks"][0].get("agree", 0.0)) if r.get("peaks") else 0.0
            if al_f >= 0.50:
                picked[e] = r
            else:
                failed[e] = src_fail.get(e, "no positive spot: pair not used")
        else:
            failed[e] = src_fail.get(e, "no positive spot: pair not used")

    # Normalize minority-evidence scores to the majority evidence's median background so `mixture.priors` is balanced
    med_bg_maj = float(np.median(bgs[maj_ev])) if bgs[maj_ev] else 0.0
    if med_bg_maj > 0:
        for e, r in list(picked.items()):
            if r["ev"] != maj_ev and r.get("bg_full", 0.0) > 0:
                picked[e] = _scale_pair_res(r, med_bg_maj / r["bg_full"])

    n_l_tot = sum(1 for r in picked.values() if r["ev"] == "lines")
    n_f_tot = sum(1 for r in picked.values() if r["ev"] == "frontier")
    ev_label = "hybrid" if (n_l_tot > 0 and n_f_tot > 0) else maj_ev
    print(f"anchored auto evidence: {n_l_tot} lines, {n_f_tot} frontier ({len(priors)} windowed) -> {ev_label}",
          flush=True)
    return ev_label, picked, failed


def _select_auto_evidence(res_l, fail_l, res_f, fail_f, lab):
    """Choose `lines` vs `frontier` by median signal-to-background ratio, and in mixed-format `lines` series
    (e.g. `1980-1990-su`), rescue abutting pairs whose `frontier` map clearly beats a weak or failed `lines` map."""
    sbr_l_map = {e: _sbr_and_mean(r) for e, r in res_l.items()}
    sbr_f_map = {e: _sbr_and_mean(r) for e, r in res_f.items()}
    sbr_l = float(np.median([v[0] for v in sbr_l_map.values()])) if sbr_l_map else 0.0
    sbr_f = float(np.median([v[0] for v in sbr_f_map.values()])) if sbr_f_map else 0.0
    evidence = "lines" if sbr_l >= sbr_f else "frontier"
    results = dict(res_l if evidence == "lines" else res_f)
    failed = dict(fail_l if evidence == "lines" else fail_f)
    print(f"auto evidence: median signal-to-background lines {sbr_l:.1f} vs frontier {sbr_f:.1f} -> {evidence}",
          flush=True)
    if evidence == "lines":
        pos_ml = [v[1] for v in sbr_l_map.values() if v[1] > 0]
        med_ml = float(np.median(pos_ml)) if pos_ml else 0.0
        candidates = list(results) + [e for e in fail_l if e in res_f]
        for e in candidates:
            if e not in res_f:
                continue
            sl, _ = sbr_l_map.get(e, (0.0, 0.0))
            sf, mf = sbr_f_map[e]
            af = float(res_f[e]["peaks"][0]["agree"])
            if sf > sl and af >= 0.50 and sl < 25.0 and mf > 0:
                k_sc = (med_ml / mf) if med_ml > 0 else 1.0
                rf = dict(res_f[e], ev="frontier", score_scale=k_sc)
                rf["peaks"] = [dict(p, score=float(p["score"]) * k_sc) for p in rf["peaks"]]
                if "map" in rf:
                    rf["map"] = dict(rf["map"], score=(rf["map"]["score"] * k_sc).astype(np.float32))
                results[e] = rf
                failed.pop(e, None)
                print(f"  mixed pair {lab[e[0]]}-{lab[e[1]]}: using frontier (SBR {sf:.1f} vs lines {sl:.1f}, "
                      f"agree {af:.3f})", flush=True)
    return evidence, results, failed


def join_group(series, g, P, ex, T, lab, sheet_data=None):
    """Steps 2-3 for one group g of sheets (`nat` order, the first fixed).  Returns the group's record."""
    results = P["results"]
    d_root = P["ds"][g[0]]
    ge = [e for e in P["edges"] if e[0] in g and (e[0], e[1]) in results]
    Pg = {"edges": ge, "sheets": g, "d": d_root, "ds": P["ds"], "pics": P["pics"], "rs": P["rs"], "phi": P["phi"],
          "results": {(e[0], e[1]): results[(e[0], e[1])] for e in ge},
          "evidence": P["evidence"], "frontier_pics": P["frontier_pics"]}
    eds = [(e[0], e[1]) for e in ge]
    ks = {s: P["pics"][s][2] for s in g}
    Y = run_year.Year(Pg)
    cyc = run_year.cycles(ge)
    before = Y.closures(cyc)
    final, mix, clog, (ts, tf) = mixture.choose(Y, Pg, run_year.STREET_PX)
    T["mixture solve"] = T.get("mixture solve", 0.0) + ts
    T["final matches"] = T.get("final matches", 0.0) + tf
    for e, pk in final.items():
        Y.set(e[0], e[1], dict(results[e], peaks=[pk]), 0)
    after = Y.closures(cyc)
    print(f"mixture step ({ts:.1f} s solve, {tf:.1f} s final matches):")
    print("\n".join(clog))
    # one similarity per sheet from matched crossings, starting from the weighted mixture placement
    t0 = time.perf_counter()
    world = mix["world"]
    ds = P["ds"]
    d_root = ds[g[0]]
    M = {s: run_year.page_matrix(world[s], d_root, ds[s]) for s in g}
    hold_page = {s: (d_root / ds[s] * P["rs"][s][0], P["rs"][s][1]) for s in g}
    log, Ms, tiles_keep, sig_c = {}, [M], {}, {}
    broken, fallback = {}, None        # broken: {pair: why it gave no tiles}; fallback: why the solve could not run
    s_size_g = P["s_size"]
    for rnd in range(ROUNDS + 1):
        tr = time.perf_counter()
        jobs = [
            (
                series, a, b, ks[a], ks[b], np.linalg.inv(M[a]) @ M[b],
                (P["pics"][a][0], ds[a], sheet_data[a][0], sheet_data[a][1], sheet_data[b][0], sheet_data[b][1])
                if sheet_data is not None else None,
            )
            for a, b in eds
        ]
        found, corr, radii, why = {}, {}, {}, {}
        for e, got, sec in ex.map(_measure_job, jobs):
            Mab = np.linalg.inv(M[e[0]]) @ M[e[1]]
            if isinstance(got, str):                             # the job failed: its message
                why[e] = got
                found[e] = (np.zeros((0, 2)), np.zeros((0, 2)), None, Mab)
                continue
            pa, pb, R, reps, n_in = got
            found[e] = (pa, pb, R, Mab)
            if R is None:
                why[e] = "the placement leaves no overlap of the two kept frames: no crossings"
            elif rnd == 0 and mix["w"].get(e, 1.0) < 0.5:
                why[e] = f"downweighted in Step 3 (w={mix['w'][e]:.3f}): excluded from round 0 crossing fit"
            elif len(pa) < MIN_MATCHES:
                why[e] = (f"{len(pa)} matched crossing(s) (crossings in the overlap: A {n_in[0]}, B {n_in[1]}; R {R} "
                          f"page px), fewer than the {MIN_MATCHES} the solve takes: contributes nothing")
            else:
                corr[e] = (pa, pb, np.ones(len(pa)))
                radii[e] = R
            st = s2_year.crossing_stats(pa, pb, R, Mab)
            print(f"    round {rnd} pair {lab[e[0]]}-{lab[e[1]]}: crossings in the overlap A {n_in[0]}, B {n_in[1]}; "
                  f"R {R} page px (repeats x, y {reps}); matched {st['n']}, distance apart median "
                  f"{st.get('med', float('nan')):.1f} / 90th pct {st.get('p90', float('nan')):.1f} page px", flush=True)
        for e, msg in why.items():
            print(f"  round {rnd} pair {lab[e[0]]}-{lab[e[1]]}: {msg}", flush=True)
            broken[e] = broken.get(e, "") + ("; " if e in broken else "") + f"round {rnd}: {msg}"
        log[rnd] = {e: s2_year.crossing_stats(v[0], v[1], v[2], v[3]) for e, v in found.items()}
        tiles_keep[rnd] = {e: v[:3] for e, v in found.items()}
        meds = [log[rnd][e].get("med", np.nan) for e in eds]
        print(f"  round {rnd}: crossings matched at the {'coarse join' if rnd == 0 else f'solve {rnd}'}: median over "
              f"seams of each seam's median distance apart {np.nanmedian(meds):.2f} page px; "
              f"measure {time.perf_counter() - tr:.1f} s", flush=True)
        if corr:
            sig_c[rnd] = math.sqrt(s2_year.crossing_sigma2(corr, M))
            print(f"  round {rnd}: sigma_c {sig_c[rnd]:.2f} page px (per coordinate, over "
                  f"{sum(len(v[0]) for v in corr.values())} matched crossings of {len(corr)} seams)", flush=True)
            if rnd == 0:
                # Measure scale spread from per-seam crossing fits relative to the working-scale hold (handles paper
                # stretch and any residual DPI rounding like 1921 sheet 12 without a hand-picked constant)
                dls = []
                for e, (pa, pb, w_e) in corr.items():
                    sm = s2_year.edge_sim(pa, pb, w_e)
                    r_meas = math.hypot(sm[0, 0], sm[1, 0])
                    r_hold = hold_page[e[1]][0] / hold_page[e[0]][0]
                    if r_meas > 0 and r_hold > 0:
                        dls.append(abs(math.log(r_meas / r_hold)))
                if dls:
                    s_size_g = max(1.4826 * float(np.median(dls)), fingerprint.D_RHO)
                    print(f"  round 0: measured crossing scale spread s_size {100 * s_size_g:.3f} % (from {len(dls)} seams)",
                          flush=True)
        if rnd == ROUNDS:
            break
        fallback = solvable(g, corr, lab)
        if fallback is None:
            try:
                Mn = s2_year.solve_held(g, corr, g[0], M, hold_page, P["s_rot"], s_size_g, sig_c[rnd] ** 2,
                                        radii=radii)
            except Exception as err:   # noqa: BLE001  the year keeps the mixture step's placement
                fallback = f"{type(err).__name__}: {err}"
        if fallback is not None:
            print(f"  the full-detail solve cannot run ({fallback}): the sheets keep the mixture step's placement",
                  flush=True)
            break
        M = Mn
        Ms.append(M)
    if sheet_data is None:
        with s2_year._cache_lock:
            s2_year._cache.clear()
    T["year solve"] = T.get("year solve", 0.0) + time.perf_counter() - t0
    esim = {e: s2_year.edge_sim(*corr[e]) for e in corr}

    def pts_of(c):
        return np.vstack([corr[(c[0], c[1])][0] if (c[0], c[1]) in corr else corr[(c[1], c[0])][1],
                          corr[(c[0], c[-1])][0] if (c[0], c[-1]) in corr else corr[(c[-1], c[0])][1]])

    def has_all(c):
        return all((c[i], c[(i + 1) % len(c)]) in corr or (c[(i + 1) % len(c)], c[i]) in corr for i in range(len(c)))

    fine_cl = [s2_year.closures_from(esim, [c], pts_of)[0] if has_all(c) else float("nan") for c in cyc]
    return {"sheets": g, "edges": ge, "M": M, "Ms": Ms, "log": log, "fine_closures": fine_cl,
            "coarse_closures": (before, after), "cycles": cyc, "clog": clog, "esim": esim, "tiles": tiles_keep,
            "mixture": mix, "no_tiles": broken, "fine_solve_skipped": fallback, "sigma_c": sig_c,
            "s_size": s_size_g}


def run(series, out, evidence="auto", use_prior=True):
    T = {}
    t_all = time.perf_counter()
    sheets = series_sheets(series)
    edges = run_year.neighbour_edges(series, sheets)
    lab = run_year.labels(series, sheets)
    in_table = {x for e in edges for x in e[:2]}
    not_joined = {s: "no neighbour in the table" for s in sheets if s not in in_table}
    for s in not_joined:
        print(f"sheet {lab[s]} ({s}) has no neighbour in the table: not joined", flush=True)
    joined = [s for s in sheets if s in in_table]
    joined.sort(key=run_year.nat)
    with ThreadPoolExecutor(POOL) as ex:
        t0 = time.perf_counter()
        sheet_data = run_year.load_series_data(series, joined, ex)
        d, ds, med = run_year.working_scales(series, joined, sheet_data=sheet_data)
        phi = {s: run_year.frame_angle(series, s) for s in joined}
        diff_ds = {lab[s]: ds[s] for s in joined if ds[s] != d}
        print(f"{series}: {len(sheets)} sheets, {len(edges)} pairs; {POOL} threads; working px {d} page px (median "
              f"street width {med:.1f} page px / STREET_PX {run_year.STREET_PX})"
              + (f"; scaled sheets: {diff_ds}" if diff_ds else ""), flush=True)
        pic_jobs = [(s, sheet_data[s][0], sheet_data[s][2], sheet_data[s][3], sheet_data[s][5], ds[s]) for s in joined]
        pics = {s: (p, m, k) for s, p, m, k in ex.map(run_year.sheet_working_from_data, pic_jobs)}
        T["street pictures"] = time.perf_counter() - t0
        print("way up (quarter turns to north up):", {lab[s]: pics[s][2] for s in joined}, flush=True)
        frontier_pics = {}
        if evidence in ("auto", "frontier"):
            t0 = time.perf_counter()
            frontier_pics = dict(ex.map(
                lambda s: (s, join.frontier_pics(pics[s][0], pics[s][1], run_year.STREET_PX)),
                joined,
            ))
            T["frontier pictures"] = time.perf_counter() - t0
        # step 1: each pair's rotation measured at unit working scale; then solved by mixture EM
        t0 = time.perf_counter()
        jobs = [(a, b, sa, sb, pics[a][0], pics[a][1], phi[a], pics[b][0], pics[b][1], phi[b])
                for a, b, sa, sb in edges]
        meas = {}
        side = {(a, b): (sa, sb) for a, b, sa, sb in edges}
        print("step 1, each pair's measured rotation (unit working scale, |turn| <= 60 deg):")
        for a, b, th, r, info in ex.map(run_year._turn_job, jobs):
            meas[(a, b)] = (th, r, info)
            sa, sb = side[(a, b)]
            print(f"  {lab[a]:>3}-{lab[b]:<3} {b} {sa} of {a}, {a} {sb} of {b}: rotation {-math.degrees(th):+.2f} deg "
                  f"ccw (spectra correlation {info['height']:.2f})", flush=True)
        rs, rot_w = {}, {}
        s_rots = []
        for g in run_year.groups(joined, edges):
            got, sr_g, rw_g, notes = solve_turns(
                g, {e: (meas[e][0], meas[e][2]["height"], meas[e][2].get("curve")) for e in meas if e[0] in g}, lab,
            )
            rs.update(got)
            rot_w.update(rw_g)
            s_rots.append(sr_g)
            for n in notes:
                print("  " + n, flush=True)
        print("each sheet's rotation (deg ccw) and working size, solved by mixture EM: "
              + ", ".join(f"{lab[s]} {-math.degrees(rs[s][1]):+.3f} {rs[s][0]:.4f}" for s in joined), flush=True)
        s_rot = float(np.median(s_rots)) if s_rots else math.radians(fingerprint.D_THETA)
        s_size = fingerprint.D_RHO
        print(f"hold on rotation s_rot {math.degrees(s_rot):.4f} deg (mixture EM); size hold measured per group from "
              f"round-0 crossings (floor {100 * s_size:.3f} %)", flush=True)
        T["rotations and sizes"] = time.perf_counter() - t0
        # step 1b: optional automatic coarse global prior from data/placeref/today.npz
        anchors = {}
        pair_priors = {}
        if use_prior:
            t0 = time.perf_counter()
            city_idx = anchor.load_city_index()
            if city_idx is not None:
                pre_anc = {s: (sheet_data[s][1], sheet_data[s][0].shape) for s in joined}
                anchors = anchor.anchor_series(
                    series, joined, edges, d, ds, med, rs_rot=rs, index=city_idx, preloaded=pre_anc,
                )
                T["today prior"] = time.perf_counter() - t0
                if anchors:
                    med_ft = float(np.median([a.med_ft for a in anchors.values()]))
                    print(f"today.npz coarse prior: anchored {len(anchors)}/{len(joined)} sheets "
                          f"(median {med_ft:.1f} ft, {T['today prior']:.1f} s)", flush=True)
                    rs_rot = dict(rs)
                    for g in run_year.groups(joined, edges):
                        rs.update(anchor.anchor_rs(g, anchors, rs_rot, d, ds, s_rot=s_rot, d_block=city_idx.d_block))
                    for a, b, _, _ in edges:
                        pr = anchor.pair_prior(
                            anchors, a, b, ds[a], ds[b],
                            th_ba=rs[b][1] - rs[a][1], r_ba=rs[b][0] / rs[a][0],
                            d_block=city_idx.d_block, peak_r=run_year.STREET_PX,
                        )
                        if pr is not None:
                            pair_priors[(a, b)] = pr
        # step 2: each pair's match map at the solved sheets' relative rotation and scale
        t0 = time.perf_counter()

        def run_maps(ev):
            def ev_pics(a, b, sa, sb):
                if ev == "frontier":
                    return frontier_pics[a][sa], frontier_pics[b][sb]
                return pics[a][0], pics[b][0]
            jobs = [(a, b, sa, ev_pics(a, b, sa, sb)[0], pics[a][1], ev_pics(a, b, sa, sb)[1], pics[b][1],
                     rs[b][1] - rs[a][1], rs[b][0] / rs[a][0], run_year.STREET_PX, phi[a], ev)
                    for a, b, sa, sb in edges]
            res_ev, fail_ev = {}, {}
            for a, b, res in ex.map(run_year._map_job, jobs):
                th_m, r_m, info = meas[(a, b)]
                res.update(meas_turn=th_m, meas_ratio=r_m, turn_info=info, ev=ev, score_scale=1.0)
                if not res["peaks"]:
                    fail_ev[(a, b)] = "the match map has no positive spot on A's side: pair not used"
                else:
                    res_ev[(a, b)] = res
            return res_ev, fail_ev

        if evidence == "auto":
            res_l, fail_l = run_maps("lines")
            res_f, fail_f = run_maps("frontier")
            if pair_priors:
                pair_priors = _prune_contradicted_priors(res_l, pair_priors, anchors, lab)
            if pair_priors:
                evidence, results, failed = _select_anchored_evidence(res_l, fail_l, res_f, fail_f, pair_priors, lab)
            else:
                evidence, results, failed = _select_auto_evidence(res_l, fail_l, res_f, fail_f, lab)
        else:
            results, failed = run_maps(evidence)
            if pair_priors and evidence == "lines":
                pair_priors = _prune_contradicted_priors(results, pair_priors, anchors, lab)
            if pair_priors:
                for e, (t_prior, rad_wpx) in pair_priors.items():
                    if e not in results:
                        continue
                    rw = _window_one(results[e], t_prior, rad_wpx)
                    if rw["peaks"]:
                        results[e] = rw
                    else:
                        results.pop(e, None)
                        failed[e] = "no positive spot inside the coarse prior window: pair not used"
        # Strip temporary `agree` grids from non-windowed maps to keep memory small
        for r in results.values():
            if r.get("map") is not None:
                r["map"].pop("agree", None)
        print(f"step 2, each pair's match map (evidence {evidence}):", flush=True)
        for a, b, sa, sb in edges:
            if (a, b) in failed:
                print(f"  pair {lab[a]}-{lab[b]} ({a}-{b}): {failed[(a, b)]}", flush=True)
                continue
            res = results[(a, b)]
            print(f"  {lab[a]:>3}-{lab[b]:<3} match map at the solved rotation {-math.degrees(res['turn']):+.2f} "
                  f"deg ccw, size {res['ratio']:.4f}: top {res['peaks'][0]['score']:.4f} "
                  f"(agree {res['peaks'][0]['agree']:.3f}), runner-up "
                  f"{res['peaks'][1]['score'] if len(res['peaks']) > 1 else 0.0:.4f}; {res['seconds']:.2f} s",
                  flush=True)
        T["pairs"] = time.perf_counter() - t0
        gs = run_year.groups(joined, [e for e in edges if (e[0], e[1]) in results])
        if not gs:
            raise run_year.Stop(f"{series}: no pair has a positive spot on its match map; nothing joined")
        in_group = {s for g in gs for s in g}
        for s in joined:
            if s not in in_group:
                not_joined[s] = "every pair of it failed"
                print(f"sheet {lab[s]} ({s}): every pair of it failed: not joined", flush=True)
        if len(gs) > 1:
            print(f"the pairs split the year into {len(gs)} separate groups, each joined on its own: "
                  + "; ".join(", ".join(lab[s] for s in g) for g in gs), flush=True)
        P = {"edges": edges, "sheets": joined, "d": d, "ds": ds, "median_width": med, "pics": pics, "results": results,
             "phi": phi, "rs": rs, "meas": meas, "rot_w": rot_w, "s_rot": s_rot, "s_size": s_size,
             "evidence": evidence, "frontier_pics": frontier_pics}
        G = []
        for i, g in enumerate(gs):
            if len(gs) > 1:
                print(f"\ngroup {i + 1}: sheets " + ", ".join(lab[s] for s in g), flush=True)
            G.append(join_group(series, g, P, ex, T, lab, sheet_data=sheet_data))
        M = {s: m for r in G for s, m in r["M"].items()}
        T["total before pictures"] = time.perf_counter() - t_all
        # strip large 2-D match maps before pickling solve.pkl
        slim_results = {e: {k: v for k, v in r.items() if k != "map"} for e, r in results.items()}
        S = {"series": series, "M": M, "groups": G, "not_joined": not_joined, "failed_pairs": failed, "labels": lab,
             "edges": edges, "d": d, "ds": ds, "median_width": med, "phi": phi,
             "way_up_quarters": {s: pics[s][2] for s in joined}, "pair_results": slim_results, "T": T,
             "evidence": evidence}
        with open(out / "solve.pkl", "wb") as f:
            pickle.dump(S, f)
        report(out, P, S)
        t0 = time.perf_counter()
        run_year.run_pictures(series, out, P, gs, M, lab, sheet_data=sheet_data, ex=ex)
        T["pictures"] = time.perf_counter() - t0
    T["total"] = time.perf_counter() - t_all
    print("\ntimes (s):", {k: round(v, 1) for k, v in T.items()})


def report(out, P, S):
    series, lab = S["series"], S["labels"]
    turn = {e: -math.degrees(m[0]) for e, m in P["meas"].items()}          # each pair's measured rotation
    gi = {s: i + 1 for i, g in enumerate(S["groups"]) for s in g["sheets"]}
    name = lambda e: f"{lab[e[0]]}-{lab[e[1]]}"   # noqa: E731
    print("\nloops: closure page px (coarse, every pair at its top | coarse at the final matches | full detail: each "
          "seam's own tile similarity composed round the loop); measured rotations summed round the loop")
    with open(out / f"loops-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "loop", "loop_pages", "closure_top_matches_page_px", "closure_final_matches_page_px",
                     "closure_full_detail_page_px", "rotation_sum_deg"])
        for i, G in enumerate(S["groups"]):
            d_g = P["ds"][G["sheets"][0]]
            for c, b0, b1, fc in zip(G["cycles"], G["coarse_closures"][0], G["coarse_closures"][1],
                                     G["fine_closures"]):
                ls = loop_sum(c, turn)
                nm = "-".join(lab[x] for x in c)
                wr.writerow([i + 1, nm, "-".join(c), f"{b0 * d_g:.1f}", f"{b1 * d_g:.1f}", f"{fc:.1f}", f"{ls:+.3f}"])
                print(f"  {nm:16s} {b0 * d_g:8.1f} | {b1 * d_g:7.1f} | {fc:6.1f}    rotation sum {ls:+.3f} deg")
    print("\nmixture: per pair q, final weight w, leftover |r| (page px), final match = map's top? (else: distance "
          "from top page px, value as share of top)")
    with open(out / f"mixture-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "pair", "pair_pages", "q", "w_final", "leftover_r_page_px", "allowed_area_page_px2",
                     "final_is_top", "final_from_top_page_px", "final_value_share_of_top", "final_depth_share",
                     "sigma_end_page_px", "rounds"])
        for i, G in enumerate(S["groups"]):
            d_g = P["ds"][G["sheets"][0]]
            mix = G["mixture"]
            print(f"  group {i + 1}: {mix['rounds']} solves, sigma at the end {mix['sigma']:.1f} page px")
            for e in mix["info"]:
                a, b = e
                inf = mix["info"][e]
                wr.writerow([i + 1, name(e), f"{a}-{b}", f"{mix['q'][e]:.4f}", f"{mix['w'].get(e, float('nan')):.6g}",
                             f"{mix['r'].get(e, float('nan')):.1f}", f"{mix['A'].get(e, float('nan')):.0f}",
                             "yes" if inf["is_top"] else "no", f"{inf['from_top_w'] * d_g:.1f}", f"{inf['share']:.4f}",
                             f"{inf['depth']:.4f}", f"{mix['sigma']:.2f}", mix["rounds"]])
                print(f"    {name(e):>9} q {mix['q'][e]:.3f}  w {mix['w'].get(e, float('nan')):.4g}  |r| "
                      f"{mix['r'].get(e, float('nan')):7.1f}  depth share {inf['depth']:.3f}  "
                      + ("top" if inf["is_top"] else f"NOT top: {inf['from_top_w'] * d_g:.0f} page px from it")
                      + f", value {inf['share']:.3f} of top")
    rs = P["rs"]
    print("\nper pair: sides; rotation (deg ccw) and size measured by the pair | implied by the solved sheets | "
          "difference (rotation deg, size ratio); final match; street crossings matched after the final fit: median / "
          "90th pct distance apart (page px), matched crossings (window R); what the seam's own crossings (as matched "
          "for the final fit) leave over (deg)")
    with open(out / f"pairs-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "pair", "pair_pages", "b_side_of_a", "a_side_of_b", "status",
                     "measured_rotation_deg_ccw", "measured_size", "solved_rotation_deg_ccw", "solved_size",
                     "rotation_difference_deg", "size_difference_ratio", "spectra_peak_height", "final_match",
                     "matched_crossings", "window_R_page_px", "median_distance_page_px", "p90_distance_page_px",
                     "crossings_leftover_rotation_deg"])
        for a, b, sa, sb in S["edges"]:
            e = (a, b)
            th_m, r_m, inf_m = P["meas"][e]
            st = -math.degrees(rs[b][1] - rs[a][1])
            sr = rs[b][0] / rs[a][0]
            mt = -math.degrees(th_m)
            cmp_cols = [f"{mt:+.3f}", f"{r_m:.4f}", f"{st:+.3f}", f"{sr:.4f}",
                        f"{mt - st:+.3f}", f"{r_m / sr:.4f}", f"{inf_m['height']:.3f}"]
            cmp_txt = (f"measured {mt:+6.2f} {r_m:.4f} | solved {st:+6.2f} {sr:.4f} | diff {mt - st:+5.2f} "
                       f"{r_m / sr:.4f}")
            if e in S["failed_pairs"]:
                wr.writerow(["", name(e), f"{a}-{b}", sa, sb, S["failed_pairs"][e]] + cmp_cols + [""] * 6)
                print(f"  {name(e):>9} {sa}/{sb}: {cmp_txt}; {S['failed_pairs'][e]}")
                continue
            i = gi[a]
            G = S["groups"][i - 1]
            M, log = G["M"], G["log"]
            s1 = log[max(log)][e]
            left = float("nan")
            if e in G["esim"]:
                _, _, _, left = s2_year.decompose(G["esim"][e] @ np.linalg.inv(np.linalg.inv(M[a]) @ M[b]))
            info = G["mixture"]["info"].get(e)
            top = "not in the solve (no overlap at its top)" if info is None else ("top" if info["is_top"] else "off-top")
            status = "used" + (f"; crossings: {G['no_tiles'][e]}" if e in G["no_tiles"] else "")
            if G["fine_solve_skipped"]:
                status += f"; crossing solve not run ({G['fine_solve_skipped']}): mixture step's placement"
            wr.writerow([i, name(e), f"{a}-{b}", sa, sb, status] + cmp_cols
                        + [top, s1.get("n", 0), s1.get("R", ""), f"{s1.get('med', float('nan')):.1f}",
                           f"{s1.get('p90', float('nan')):.1f}", f"{left:+.3f}"])
            print(f"  {name(e):>9} {sa}/{sb}: {cmp_txt}  {top:7s}  distance "
                  f"{s1.get('med', float('nan')):5.1f} / {s1.get('p90', float('nan')):5.1f}  matched "
                  f"{s1.get('n', 0):<4} (R {s1.get('R')})  crossings leave {left:+.3f}")
    print("\nfinal crossing fit: sigma_c per round (page px, per coordinate): "
          + "; ".join(f"group {i + 1}: " + ", ".join(f"round {k} {v:.2f}" for k, v in G["sigma_c"].items())
                      for i, G in enumerate(S["groups"])))
    sz_str = "; ".join(f"group {i + 1} {100 * G.get('s_size', P['s_size']):.4f} %"
                       for i, G in enumerate(S["groups"]))
    print(f"hold: s_rot {math.degrees(P['s_rot']):.4f} deg, s_size {sz_str} (log)")
    print("\nsheets (relative to each group's first sheet): rotation deg ccw, size, position page px; Fourier-solved "
          "rotation and size; the final fit's correction (rotation deg, size %)")
    with open(out / f"sheets-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sheet", "page", "group", "status", "way_up_quarter_turns", "rotation_deg_ccw", "size",
                     "x_page_px", "y_page_px", "fourier_rotation_deg_ccw", "fourier_size", "rotation_correction_deg",
                     "size_correction_pct", "s_rot_deg", "s_size_pct"])
        for s in sorted(lab, key=run_year.nat):
            if s in S["not_joined"]:
                wr.writerow([lab[s], s, "", "not joined: " + S["not_joined"][s]] + [""] * 11)
                print(f"  {lab[s]:>4}: not joined: {S['not_joined'][s]}")
                continue
            sx, _, _, t = s2_year.decompose(S["M"][s])
            x, y = S["M"][s][:2, 2]
            g_obj = S["groups"][gi[s] - 1]
            d_root = P["ds"][g_obj["sheets"][0]]
            ft, fr = -math.degrees(rs[s][1]), (d_root / P["ds"][s]) * rs[s][0]
            ct, cr = t - ft, 100 * math.log(sx / fr)
            s_sz_g = g_obj.get("s_size", P["s_size"])
            wr.writerow([lab[s], s, gi[s], "joined", S["way_up_quarters"][s], f"{t:+.4f}", f"{sx:.5f}", f"{x:.1f}",
                         f"{y:.1f}", f"{ft:+.4f}", f"{fr:.5f}", f"{ct:+.4f}", f"{cr:+.4f}",
                         f"{math.degrees(P['s_rot']):.4f}", f"{100 * s_sz_g:.4f}"])
            print(f"  {lab[s]:>4} (group {gi[s]}): {t:+7.3f} {sx:.4f}  ({x:8.1f}, {y:8.1f})  Fourier {ft:+7.3f} "
                  f"{fr:.4f}  correction {ct:+.3f} deg, {cr:+.3f} %")


def join_series(series: str, out: Path | None = None, evidence: str = "auto", use_prior: bool = True):
    """Join a year's sheets by `inputs/sheet_neighbours.csv` and write outputs under `out`
    (default `data/place/join/<series>`)."""
    if evidence not in ("auto", "lines", "frontier"):
        raise ValueError(f"evidence must be auto, lines or frontier, got {evidence!r}")
    dest = Path(out) if out is not None else run_year.out_dir(series)
    dest.mkdir(parents=True, exist_ok=True)
    print("writing", dest, flush=True)
    return run(series, dest, evidence, use_prior=use_prior)
