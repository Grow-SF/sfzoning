"""Global solvers for sheet joining: rotation EM, evidence selection, translation mixture, and crossing refinement."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.special import expit

from sfzmaps.place import fingerprint

from . import anchor, match

SIGMA2_FLOOR = 1.0  # Minimum translation variance (working px^2)
W_TOL = 1e-6        # EM weight convergence tolerance
SHIFT_TOL = 0.05    # Phase-2 shift convergence tolerance (working px)
MAX_ROUNDS = 50     # Iteration cap per solver phase
Q_EPS = 1e-12       # Clip floor for log-odds stability


# ---------------------------------------------------------------- Step 1: global sheet rotations

def solve_turns(g, meas: dict, lab: dict):
    """Solve per-sheet rotations `{sheet: (1.0, th)}` for group `g` from pairwise turns `meas`.
    Runs curvature-weighted Gaussian+uniform EM, 1-D log-lift consensus on conflicted sheets, local-peak
    re-read, and a second EM solve. Returns `(rs, s_rot_rad, pair_weights, notes)`."""
    root = g[0]
    out = {s: (1.0, 0.0) for s in g}
    free = [s for s in g if s != root]
    keys = [e for e in meas if e[0] in g and e[1] in g]
    notes = []
    if not free or not keys:
        return out, math.radians(fingerprint.D_THETA), {}, notes

    col = {s: i for i, s in enumerate(free)}
    A = np.zeros((len(keys), len(free)))
    bt, hv = np.zeros(len(keys)), np.zeros(len(keys))
    has_rows = all(len(meas[e]) >= 3 and meas[e][2] is not None and len(meas[e][2]) > 0 for e in keys)
    for i, (a, b) in enumerate(keys):
        if b != root:
            A[i, col[b]] = 1.0
        if a != root:
            A[i, col[a]] = -1.0
        bt[i], hv[i] = meas[(a, b)][:2]

    dth = fingerprint.D_THETA
    span_rad = math.radians(2.0 * match.TURN_MAX_DEG)
    floor2 = math.radians(dth / 2.0) ** 2
    rows = {e: np.asarray(meas[e][2], float) for e in keys} if has_rows else {}
    nt = len(rows[keys[0]]) if has_rows else 0
    curv_step = max(int(round(2.0 / dth)), 1)

    def _prec(bt_v):
        if not has_rows:
            return np.ones(len(keys), float)
        curv = np.zeros(len(keys), float)
        for i, e in enumerate(keys):
            r = rows[e]
            k = int(round((-math.degrees(float(bt_v[i]))) / dth)) % nt
            curv[i] = max((2.0 * float(r[k]) - float(r[(k - curv_step) % nt]) - float(r[(k + curv_step) % nt]))
                          / ((curv_step * dth) ** 2), 1e-6)
        med_c = float(np.median(curv))
        return curv / med_c if med_c > 0 else np.ones(len(keys), float)

    def _run_em(bt_v, w_init, prec):
        w = np.clip(w_init, 1e-3, 1.0)
        sig2 = floor2
        for it in range(MAX_ROUNDS):
            sw = np.sqrt(np.maximum(w * prec, 1e-12))
            xt = np.linalg.lstsq(A * sw[:, None], bt_v * sw, rcond=None)[0]
            res = A @ xt - bt_v
            if it == 0 and len(keys) > len(free):
                sig2 = max((1.4826 * float(np.median(np.sqrt(prec) * np.abs(res)))) ** 2, floor2)
            else:
                sig2 = max(float((w * prec * res ** 2).sum() / max(w.sum(), 1e-12)), floor2)
            var_e = np.clip(sig2 / prec, floor2, span_rad ** 2 / 12.0)
            w_new = expit(-0.5 * res ** 2 / var_e - 0.5 * np.log(2.0 * np.pi * var_e) + math.log(span_rad))
            if float(np.max(np.abs(w_new - w))) < W_TOL:
                w = w_new
                break
            w = w_new
        return xt, w, sig2

    xt, w, sig2 = _run_em(bt, hv, _prec(bt))

    if has_rows:
        angs_deg = (np.arange(nt) * dth + 90.0) % 180.0 - 90.0
        in_band = np.abs(angs_deg) <= match.TURN_MAX_DEG
        lift, bg_map = {}, {}
        for e, r in rows.items():
            pos = r[in_band & (r > 0)]
            bg = float(pos.mean()) if len(pos) else 1e-12
            bg_map[e] = bg
            L = np.zeros(nt, float)
            ok = in_band & (r > bg)
            L[ok] = np.log(r[ok] / bg)
            lift[e] = L

        deg = {root: 0.0, **{s: -math.degrees(float(xt[col[s]])) for s in free}}
        inc = {s: [] for s in g}
        for i, (a, b) in enumerate(keys):
            inc[a].append((b, (a, b), -1, float(w[i])))
            inc[b].append((a, (a, b), +1, float(w[i])))
        inlier_n = {s: sum(1 for _, _, _, wi in inc[s] if wi >= 0.5) for s in g}
        anc = max(g, key=lambda s: (inlier_n[s], s == root))
        conflicted = [s for s in g if s != anc and any(wi < 0.5 for _, _, _, wi in inc[s])]
        anchored = {anc} | {s for s in g if inlier_n[s] > 0 and s not in conflicted}
        anchored |= {s for s in conflicted if inlier_n[s] >= 2 and inlier_n[s] >= len(inc[s]) - inlier_n[s]}
        conflicted.sort(key=lambda s: (s in anchored, inlier_n[s]))
        grid_idx = np.arange(nt)
        if conflicted:
            for _ in range(MAX_ROUNDS):
                moved = False
                for s in conflicted:
                    tot = np.zeros(nt, float)
                    n_used = 0
                    for nb, e, sgn, _ in inc[s]:
                        if nb not in anchored:
                            continue
                        k_nb = int(round(deg[nb] / dth)) % nt
                        tot += lift[e][(grid_idx - k_nb) % nt if sgn == +1 else (k_nb - grid_idx) % nt]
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
            if root != anc:
                d0 = deg[root]
                deg = {s: ((v - d0 + 90.0) % 180.0) - 90.0 for s, v in deg.items()}

        bt2, hv2 = bt.copy(), hv.copy()
        for i, e in enumerate(keys):
            a, b = e
            r = rows[e]
            rel = ((deg[b] - deg[a] + 90.0) % 180.0) - 90.0
            if abs(rel) <= match.TURN_MAX_DEG + 2.0 * dth:
                k = int(round(float(np.clip(rel, -match.TURN_MAX_DEG, match.TURN_MAX_DEG)) / dth)) % nt
                for _ in range(nt):
                    best_val, best_idx = r[k], k
                    for idx in ((k - 1) % nt, (k + 1) % nt):
                        if in_band[idx] and r[idx] > best_val:
                            best_val, best_idx = r[idx], idx
                    if best_idx == k:
                        break
                    k = best_idx
                if r[k] > bg_map[e]:
                    ft = k + match.parabola(r[(k - 1) % nt], r[k], r[(k + 1) % nt])
                    bt2[i] = -math.radians((ft * dth + 90.0) % 180.0 - 90.0)
                    hv2[i] = float(r[k])
        bt, hv = bt2, hv2
        xt, w, sig2 = _run_em(bt, hv, _prec(bt))

    for s in free:
        out[s] = (1.0, float(xt[col[s]]))
    rot_w = dict(zip(keys, (float(v) for v in w)))
    for i, e in enumerate(keys):
        if w[i] < 0.5:
            notes.append(f"pair {lab[e[0]]}-{lab[e[1]]}: rotation outlier downweighted "
                         f"(measured {-math.degrees(bt[i]):+.2f} deg, solved {-math.degrees(float((A @ xt)[i])):+.2f} deg, w={w[i]:.3f})")
    return out, math.sqrt(sig2), rot_w, notes


# ---------------------------------------------------------------- Step 3: windowing, pruning & evidence choice

def _sbr_and_mean(res: dict):
    mp = res.get("map")
    if mp is None or not res.get("peaks"):
        return 0.0, 0.0
    sc = mp["score"]
    pos = mp["hp"] & (sc > 0)
    mu = float(sc[pos].mean()) if pos.any() else 0.0
    return (float(res["peaks"][0]["score"]) / mu if mu > 0 else 0.0), mu


def window_one(res: dict, t_prior: np.ndarray, rad_wpx: float, peak_r: int = 3) -> dict:
    """Window a pair's match map around `t_prior`, widening once to `2 * rad_wpx` if below extreme-value noise."""
    rw = anchor.window_pair_res(res, t_prior, rad_wpx, peak_r=peak_r)
    bg, sd = float(rw.get("bg_full", 0.0)), float(rw.get("sd_full", 0.0))
    z_ev = math.sqrt(2.0 * math.log(max(int(rw.get("allowed_n", 1)), 2)))
    if not rw["peaks"]:
        weak = True
    elif sd > 0.0:
        weak = (float(rw["peaks"][0]["score"]) - bg) < z_ev * sd
    else:
        weak = bg > 0.0 and float(rw["peaks"][0]["score"]) < (1.0 + z_ev) * bg
    if weak:
        rw2 = anchor.window_pair_res(res, t_prior, 2.0 * rad_wpx, peak_r=peak_r)
        if rw2["peaks"] and (not rw["peaks"] or float(rw2["peaks"][0]["score"]) > float(rw["peaks"][0]["score"])):
            return rw2
    return rw


def _scale_pair_res(res: dict, k_sc: float) -> dict:
    out = dict(res, score_scale=float(res.get("score_scale", 1.0)) * k_sc)
    out["peaks"] = [dict(p, score=float(p["score"]) * k_sc) for p in out["peaks"]]
    if "bg_full" in out:
        out["bg_full"] = float(out["bg_full"]) * k_sc
    if out.get("map") is not None:
        out["map"] = dict(out["map"], score=(out["map"]["score"] * k_sc).astype(np.float32))
    return out


def prune_contradicted_priors(res_l: dict, priors: dict, anchors: dict, lab: dict, peak_r: int = 3) -> dict:
    """Un-window any sheet whose `today.npz` prior is contradicted by an unmistakable print-to-print `lines` peak."""
    if not priors or not res_l:
        return dict(priors)
    bad_edges = []
    for e, (t_prior, rad_wpx) in priors.items():
        rl = res_l.get(e)
        if not rl or not rl.get("peaks"):
            continue
        pk1 = rl["peaks"][0]
        sc1, ag1 = float(pk1["score"]), float(pk1.get("agree", 0.0))
        sc2 = float(rl["peaks"][1]["score"]) if len(rl["peaks"]) > 1 else 0.0
        if float(np.hypot(*(pk1["sim"][2] - t_prior))) <= rad_wpx or ag1 < 0.50 or sc1 < 1.8 * max(sc2, 1e-12):
            continue
        rlw = window_one(rl, t_prior, rad_wpx, peak_r=peak_r)
        sc_win = float(rlw["peaks"][0]["score"]) if rlw.get("peaks") else 0.0
        if sc1 >= 3.0 * max(sc_win, 1e-12):
            bad_edges.append(e)
    if not bad_edges:
        return dict(priors)

    n_tot: dict[str, int] = {}
    for a, b in priors:
        n_tot[a], n_tot[b] = n_tot.get(a, 0) + 1, n_tot.get(b, 0) + 1

    # Greedy hitting set: drop the sheet explaining the most contradictions (tie-break by share, then lower GLRT LLR)
    rem, dropped = set(bad_edges), set()
    while rem:
        n_rem: dict[str, int] = {}
        for a, b in rem:
            n_rem[a], n_rem[b] = n_rem.get(a, 0) + 1, n_rem.get(b, 0) + 1

        def _key(u: str):
            anc = anchors.get(u)
            conf = float(anc.llr) if (anc is not None and anc.llr > 0.0) else ((anc.n_in / max(anc.med_ft, 1.0)) if anc else 0.0)
            return (n_rem[u], n_rem[u] / max(n_tot.get(u, 1), 1), -conf, u)

        victim = max(n_rem, key=_key)
        dropped.add(victim)
        rem = {e for e in rem if victim not in e}
    print("  un-windowing contradicted prior on sheet(s): " + ", ".join(lab.get(u, u) for u in sorted(dropped)), flush=True)
    return {e: pr for e, pr in priors.items() if e[0] not in dropped and e[1] not in dropped}


def select_anchored_evidence(res_l, fail_l, res_f, fail_f, priors, peak_r: int = 3):
    """Pick `lines` vs `frontier` per anchored pair inside its prior window, balancing minority maps to majority bg."""
    all_edges = list(dict.fromkeys([*res_l, *fail_l, *res_f, *fail_f]))
    picked, failed, bgs = {}, {}, {"lines": [], "frontier": []}

    for e in all_edges:
        if e not in priors:
            continue
        t_prior, rad_wpx = priors[e]
        rlw = window_one(res_l[e], t_prior, rad_wpx, peak_r=peak_r) if e in res_l else None
        rfw = window_one(res_f[e], t_prior, rad_wpx, peak_r=peak_r) if e in res_f else None
        bg_l = float(rlw.get("bg_full", _sbr_and_mean(rlw)[1])) if rlw else 0.0
        bg_f = float(rfw.get("bg_full", _sbr_and_mean(rfw)[1])) if rfw else 0.0
        sd_l, sd_f = (float(rlw.get("sd_full", 0.0)) if rlw else 0.0), (float(rfw.get("sd_full", 0.0)) if rfw else 0.0)
        sc_l = float(rlw["peaks"][0]["score"]) if (rlw and rlw.get("peaks")) else 0.0
        sc_f = float(rfw["peaks"][0]["score"]) if (rfw and rfw.get("peaks")) else 0.0
        sl, sf = (sc_l / bg_l if bg_l > 0 else 0.0), (sc_f / bg_f if bg_f > 0 else 0.0)
        z_ev_l = math.sqrt(2.0 * math.log(max(int(rlw.get("allowed_n", 2)), 2))) if rlw else 0.0
        z_ev_f = math.sqrt(2.0 * math.log(max(int(rfw.get("allowed_n", 2)), 2))) if rfw else 0.0
        lines_sig = ((sc_l - bg_l) >= z_ev_l * sd_l) if sd_l > 0 else (sl >= 1.0 + z_ev_l)
        front_sig = ((sc_f - bg_f) >= z_ev_f * sd_f) if sd_f > 0 else (sf >= 1.0 + z_ev_f)
        al = float(rlw["peaks"][0].get("agree", 0.0)) if (rlw and rlw.get("peaks")) else 0.0
        af = float(rfw["peaks"][0].get("agree", 0.0)) if (rfw and rfw.get("peaks")) else 0.0
        bg_al = float(rlw.get("bg_agree", 0.0)) if rlw else 0.0
        ag_ok = (al >= 0.50 and al > bg_al) if (front_sig and af >= 0.50) else ((al >= 0.25 and al > bg_al) if front_sig else (al > bg_al))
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
    if n_l or n_f:
        maj_ev = "lines" if n_l >= n_f else "frontier"
    else:
        un_l = [_sbr_and_mean(res_l[e])[0] for e in all_edges if e not in priors and e in res_l]
        un_f = [_sbr_and_mean(res_f[e])[0] for e in all_edges if e not in priors and e in res_f]
        maj_ev = "frontier" if (un_f and (not un_l or float(np.median(un_f)) > float(np.median(un_l)))) else "lines"

    for e in all_edges:
        if e in priors:
            continue
        src, src_fail = (res_l, fail_l) if maj_ev == "lines" else (res_f, fail_f)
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
        elif e in alt and maj_ev == "lines" and alt[e].get("peaks") and float(alt[e]["peaks"][0].get("agree", 0.0)) >= 0.50:
            r = dict(alt[e], ev="frontier", score_scale=1.0)
            if r.get("map") is not None:
                r["map"] = {k: v for k, v in r["map"].items() if k != "agree"}
            _, bg = _sbr_and_mean(r)
            r["bg_full"] = bg
            picked[e] = r
        else:
            failed[e] = src_fail.get(e, "no positive spot: pair not used")

    med_bg_maj = float(np.median(bgs[maj_ev])) if bgs[maj_ev] else 0.0
    if med_bg_maj > 0:
        for e, r in list(picked.items()):
            if r["ev"] != maj_ev and r.get("bg_full", 0.0) > 0:
                picked[e] = _scale_pair_res(r, med_bg_maj / r["bg_full"])

    n_l_tot = sum(1 for r in picked.values() if r["ev"] == "lines")
    n_f_tot = sum(1 for r in picked.values() if r["ev"] == "frontier")
    ev_label = "hybrid" if (n_l_tot > 0 and n_f_tot > 0) else maj_ev
    print(f"anchored auto evidence: {n_l_tot} lines, {n_f_tot} frontier ({len(priors)} windowed) -> {ev_label}", flush=True)
    return ev_label, picked, failed


def select_auto_evidence(res_l, fail_l, res_f, fail_f):
    """Fallback evidence selector when no `today.npz` prior is active (`--no-prior`)."""
    sbr_l_map = {e: _sbr_and_mean(r) for e, r in res_l.items()}
    sbr_f_map = {e: _sbr_and_mean(r) for e, r in res_f.items()}
    sbr_l = float(np.median([v[0] for v in sbr_l_map.values()])) if sbr_l_map else 0.0
    sbr_f = float(np.median([v[0] for v in sbr_f_map.values()])) if sbr_f_map else 0.0
    ev = "lines" if sbr_l >= sbr_f else "frontier"
    results, failed = dict(res_l if ev == "lines" else res_f), dict(fail_l if ev == "lines" else fail_f)
    if ev == "lines":
        pos_ml = [v[1] for v in sbr_l_map.values() if v[1] > 0]
        med_ml = float(np.median(pos_ml)) if pos_ml else 0.0
        for e in list(results) + [e for e in fail_l if e in res_f]:
            if e not in res_f:
                continue
            sl, _ = sbr_l_map.get(e, (0.0, 0.0))
            sf, mf = sbr_f_map[e]
            af = float(res_f[e]["peaks"][0]["agree"])
            if sf > sl and af >= 0.50 and sl < 25.0 and mf > 0:
                results[e] = _scale_pair_res(dict(res_f[e], ev="frontier", score_scale=1.0), (med_ml / mf) if med_ml > 0 else 1.0)
                failed.pop(e, None)
    return ev, results, failed


# ---------------------------------------------------------------- Step 4: two-phase translation mixture & consensus

def _subpixel(z, i: int, j: int):
    fi, fj = float(i), float(j)
    if 0 < i < z.shape[0] - 1 and z[i - 1, j] > 0 and z[i + 1, j] > 0:
        fi += match.parabola(float(z[i - 1, j]), float(z[i, j]), float(z[i + 1, j]))
    if 0 < j < z.shape[1] - 1 and z[i, j - 1] > 0 and z[i, j + 1] > 0:
        fj += match.parabola(float(z[i, j - 1]), float(z[i, j]), float(z[i, j + 1]))
    return fi, fj


def _reread_from_map(res: dict, implied_c: np.ndarray, sigma2_w: float, cand):
    """Re-read the MAP shift from sparse candidate pixels `cand = (ii, jj, log_sc)` under `N(shift; implied, sigma2_w I)`."""
    ii, jj, log_sc = cand
    if not len(ii):
        pk0 = res["peaks"][0]
        return pk0["sim"], pk0["centre"], float(pk0["score"])
    mp = res["map"]
    r, th, cb = res["ratio"], res["turn"], res["cb"]
    t_prime = implied_c - (r * (match.rot(th) @ cb) + mp["o"])
    ic0, ic1 = float(t_prime[1] + mp["off"][1]), float(t_prime[0] + mp["off"][0])
    best = int(np.argmax(log_sc - ((ii - ic0) ** 2 + (jj - ic1) ** 2) / (2.0 * sigma2_w)))
    i, j = int(ii[best]), int(jj[best])
    fi, fj = _subpixel(mp["score"], i, j)
    sim = (r, th, mp["o"] + np.array([fj, fi], float) - mp["off"])
    return sim, match.apply_sim(sim, cb[None])[0], float(mp["score"][i, j])


def _dilated_lift(res_k: dict, mean_s_k: float, kernel, blur_sigma: float):
    mp = res_k["map"]
    sc = mp["score"]
    pos = mp["hp"] & (sc > mean_s_k)
    L = np.zeros(sc.shape, np.float32)
    L[pos] = ((sc[pos] - mean_s_k) / max(float(mean_s_k), 1e-12)).astype(np.float32)
    lift_k = (0.95 * cv2.dilate(L, kernel)
              + 0.05 * cv2.GaussianBlur(L, (0, 0), max(float(blur_sigma), 1.0), borderType=cv2.BORDER_CONSTANT)).astype(np.float32)
    strong_k = (cv2.dilate(np.where(mp["hp"], sc, 0.0).astype(np.float32), kernel) >= 0.5 * res_k["peaks"][0]["score"]).astype(np.float32)
    return lift_k, strong_k


def _accumulate_consensus(terms, box_cap: int = 16_000_000):
    if not terms:
        return None
    all_p = np.vstack([
        np.array([[0, 0], [L.shape[1] - 1, 0], [0, L.shape[0] - 1], [L.shape[1] - 1, L.shape[0] - 1]], float) @ M_lin.T + M_t
        for L, _, M_lin, M_t in terms
    ])
    x0, y0 = np.floor(all_p.min(0)).astype(int)
    x1, y1 = np.ceil(all_p.max(0)).astype(int) + 1
    W_box, H_box = int(x1 - x0), int(y1 - y0)
    if W_box <= 0 or H_box <= 0 or W_box * H_box > box_cap:
        return None
    acc, sup = np.zeros((H_box, W_box), np.float32), np.zeros((H_box, W_box), np.float32)
    orig = np.array([x0, y0], float)
    for L, S_k, M_lin, M_t in terms:
        M_box = np.hstack([M_lin, (M_t - orig)[:, None]]).astype(np.float64)
        acc += cv2.warpAffine(L, M_box, (W_box, H_box), flags=cv2.INTER_LINEAR, borderValue=0.0)
        sup += cv2.warpAffine(S_k, M_box, (W_box, H_box), flags=cv2.INTER_NEAREST, borderValue=0.0)
    return acc, sup, x0, y0


def _consensus_cuts(sheets, keys, world, w, res, mean_s, rs, blur_sigma: float):
    """Shift a rigid sub-block across any Phase-1 bridge cut if it strictly increases strong cut-edge support."""
    root = sheets[0]
    in_adj = {s: [] for s in sheets}
    in_edges = [k for k in keys if w[k] >= 0.5]
    for a, b in in_edges:
        in_adj[a].append((b, (a, b)))
        in_adj[b].append((a, (a, b)))
    if not in_edges:
        return world, [], []

    def _comp(start, skip_k):
        comp, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for nb, ek in in_adj[u]:
                if ek != skip_k and nb not in comp:
                    comp.add(nb)
                    stack.append(nb)
        return comp

    cuts, seen = [], set()
    for bk in in_edges:
        ca = _comp(bk[0], bk)
        if bk[1] in ca:
            continue
        cb = _comp(bk[1], bk)
        if len(ca) < 2 or len(cb) < 2:
            continue
        small, big = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
        sig = frozenset(small)
        if sig in seen:
            continue
        seen.add(sig)
        cut_edges = [k for k in keys if "map" in res[k] and ((k[0] in small and k[1] in big) or (k[1] in small and k[0] in big))]
        if len(cut_edges) >= 2 and any(w[k] < 0.5 for k in cut_edges):
            cuts.append((small, cut_edges))
    if not cuts:
        return world, [], []

    rad = max(int(math.ceil(blur_sigma)), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    world, best = dict(world), None
    for small, cut_edges in cuts:
        terms = []
        for k in cut_edges:
            lift_k, strong_k = _dilated_lift(res[k], mean_s[k], kernel, blur_sigma)
            mp = res[k]["map"]
            a, b = k
            A = rs[a][0] * match.rot(rs[a][1])
            d0 = mp["o"] - mp["off"]
            cur_diff = np.asarray(world[b][2], float) - np.asarray(world[a][2], float)
            M_lin, M_t = (A, A @ d0 - cur_diff) if b in small else (-A, cur_diff - A @ d0)
            terms.append((lift_k, strong_k, M_lin, M_t))
        got = _accumulate_consensus(terms)
        if got is None or float(got[0].max()) <= 0.0:
            continue
        acc, sup, x0, y0 = got
        H_box, W_box = acc.shape
        iy, ix = np.unravel_index(int(np.argmax(acc)), acc.shape)
        dt = np.array([x0 + ix, y0 + iy], float)
        ox, oy = int(round(-x0)), int(round(-y0))
        sup_old = int(round(float(sup[oy, ox]))) if (0 <= ox < W_box and 0 <= oy < H_box) else 0
        sup_new = int(round(float(sup[iy, ix])))
        if sup_new > max(sup_old, 1) and float(np.hypot(*dt)) > 1.0:
            rank = (sup_new - sup_old, len(small), sup_new, float(acc[iy, ix]))
            if best is None or rank > best[0]:
                best = (rank, small, dt, cut_edges, terms, sup_old)
    if best is None:
        return world, [], []
    _, small, dt, cut_edges, terms, sup_old = best
    repaired = []
    for k, (_, S_k, M_lin, M_t) in zip(cut_edges, terms):
        px, py = (int(round(v)) for v in np.linalg.solve(M_lin, dt - M_t))
        if 0 <= py < S_k.shape[0] and 0 <= px < S_k.shape[1] and S_k[py, px] > 0.5:
            repaired.append(k)
    if len(repaired) <= max(sup_old, 1):
        return world, [], []
    for s in small:
        world[s] = (world[s][0], world[s][1], np.asarray(world[s][2], float) + dt)
    t_root = np.asarray(world[root][2], float)
    if float(np.hypot(*t_root)) > 0.0:
        world = {s: (world[s][0], world[s][1], np.asarray(world[s][2], float) - t_root) for s in sheets}
    return world, sorted(small), repaired


def _consensus_2d(sheets, keys, world, w, res, mean_s, rs, blur_sigma: float):
    """Reposition conflicted sheets onto the joint maximum of their anchored neighbours' dilated match maps."""
    root = sheets[0]
    inc = {s: [] for s in sheets}
    for k in keys:
        if "map" in res[k]:
            inc[k[0]].append((k[1], k))
            inc[k[1]].append((k[0], k))
    inlier_n = {s: sum(1 for _, k in inc[s] if w[k] >= 0.5) for s in sheets}
    seen_c, comps = set(), []
    for s0 in sheets:
        if s0 in seen_c:
            continue
        comp, stack = set(), [s0]
        seen_c.add(s0)
        while stack:
            u = stack.pop()
            comp.add(u)
            for nb, k in inc[u]:
                if w[k] >= 0.5 and nb not in seen_c:
                    seen_c.add(nb)
                    stack.append(nb)
        comps.append(comp)
    core = max(comps, key=lambda c: (len(c), root in c))
    conflicted = [s for s in sheets if (s not in core and inc[s]) or any(w[k] < 0.5 for _, k in inc[s])]
    if not conflicted:
        return world, []
    anchored = {s for s in core if inlier_n[s] > 0 and s not in conflicted}
    anchored |= {s for s in core if inlier_n[s] >= 2 and inlier_n[s] >= len(inc[s]) - inlier_n[s]}
    if not anchored:
        anchored, conflicted = {root}, [s for s in conflicted if s != root]

    rad = max(int(math.ceil(blur_sigma)), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    lift, strong = {}, {}
    for _, k in [item for s in conflicted for item in inc[s]]:
        if k not in lift:
            lift[k], strong[k] = _dilated_lift(res[k], mean_s[k], kernel, blur_sigma)

    orig_anchored, world, moved_sheets = set(anchored), dict(world), []
    for _ in range(min(max(len(conflicted) + 2, 3), MAX_ROUNDS)):
        any_moved = False
        order = sorted(conflicted, key=lambda s: (
            s in orig_anchored,
            -sum(1 for nb, _ in inc[s] if nb in anchored),
            -max((res[k]["peaks"][0]["score"] for nb, k in inc[s] if nb in anchored), default=0.0),
        ))
        for s in order:
            terms = []
            for nb, k in inc[s]:
                if nb not in anchored:
                    continue
                mp = res[k]["map"]
                a, b = k
                A = rs[a][0] * match.rot(rs[a][1])
                d0 = mp["o"] - mp["off"]
                t_nb = np.asarray(world[nb][2], float)
                M_lin, M_t = (A, t_nb + A @ d0) if s == b else (-A, t_nb - A @ d0)
                terms.append((lift[k], strong[k], M_lin, M_t))
            got = _accumulate_consensus(terms)
            if got is None or float(got[0].max()) <= 0.0:
                continue
            acc, sup, x0, y0 = got
            H_box, W_box = acc.shape
            iy, ix = np.unravel_index(int(np.argmax(acc)), acc.shape)
            t_new, t_old = np.array([x0 + ix, y0 + iy], float), np.asarray(world[s][2], float)
            if s in orig_anchored:
                ox, oy = int(round(t_old[0] - x0)), int(round(t_old[1] - y0))
                sup_old = int(round(float(sup[oy, ox]))) if (0 <= ox < W_box and 0 <= oy < H_box) else 0
                if int(round(float(sup[iy, ix]))) <= max(sup_old, inlier_n[s]):
                    continue
            if float(np.hypot(*(t_new - t_old))) > 1.0 or s not in anchored:
                world[s] = (world[s][0], world[s][1], t_new)
                anchored.add(s)
                if s not in moved_sheets:
                    moved_sheets.append(s)
                any_moved = True
        if not any_moved:
            break
    t_root = np.asarray(world[root][2], float)
    if float(np.hypot(*t_root)) > 0.0:
        world = {s: (world[s][0], world[s][1], np.asarray(world[s][2], float) - t_root) for s in sheets}
    return world, moved_sheets


def solve_mixture(sheets, keys, res: dict, rs: dict, d_root: int, peak_r: int = 3):
    """Two-phase mixture translation solve: Phase-1 EM on top peaks, 2-D map consensus, Phase-2 MAP re-read.
    Returns `(world, w, sigma_page, rounds, cur_sim, log)`."""
    if not keys:
        return {s: (rs[s][0], rs[s][1], np.zeros(2)) for s in sheets}, {}, math.sqrt(SIGMA2_FLOOR) * d_root, 0, {}, []
    tops = [res[k]["peaks"][0]["score"] for k in keys if res[k]["peaks"]]
    med_t = float(np.median(tops)) if tops else 1.0
    q0 = {k: float(np.clip(res[k]["peaks"][0]["score"] / (res[k]["peaks"][0]["score"] + med_t), Q_EPS, 1.0 - Q_EPS))
          if med_t > 0 else 0.5 for k in keys}
    top_sim = {k: res[k]["peaks"][0]["sim"] for k in keys}
    top_c = {k: res[k]["peaks"][0]["centre"] for k in keys}
    log_Av = np.log([max(float(res[k]["allowed_n"]), 1.0) for k in keys])
    mean_s = {}
    for k in keys:
        if res[k].get("bg_full", 0.0) > 0.0:
            mean_s[k] = float(res[k]["bg_full"])
        elif res[k].get("map") is not None:
            pos = res[k]["map"]["hp"] & (res[k]["map"]["score"] > 0)
            mean_s[k] = float(res[k]["map"]["score"][pos].mean()) if pos.any() else 1e-12
        else:
            mean_s[k] = 1e-12

    # Phase 1: settle outlier weights on top peaks (weighted by distinctness (T - R) / T)
    q_p1 = {}
    for k in keys:
        pks = res[k]["peaks"]
        T, R = pks[0]["score"], (pks[1]["score"] if len(pks) > 1 else 0.0)
        q_p1[k] = float(np.clip(q0[k] * (min(max((T - R) / T, 1e-3), 1.0) if T > 0 else 1e-3), Q_EPS, 1.0 - Q_EPS))
    w, qv0 = dict(q_p1), np.array([q_p1[k] for k in keys])
    log, sigma2_w, world, p1_rounds = [], SIGMA2_FLOOR, None, 0
    for rnd in range(1, MAX_ROUNDS + 1):
        p1_rounds = rnd
        world = match.solve_shift(sheets, [{"a": k[0], "b": k[1], "sim": top_sim[k], "w": w[k]} for k in keys], sheets[0], rs)
        implied_c = {k: match.apply_sim(match.relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        r2_w = np.array([float(np.sum((top_c[k] - implied_c[k]) ** 2)) for k in keys])
        wv = np.array([w[k] for k in keys])
        if rnd == 1 and len(keys) > len(sheets) - 1:
            sigma2_w = max(float(np.median(r2_w)) / (2.0 * math.log(2.0)), SIGMA2_FLOOR)
        else:
            sigma2_w = max(float((wv * r2_w).sum() / max(2.0 * wv.sum(), 1e-12)), SIGMA2_FLOOR)
        new = expit(np.log(qv0) - r2_w / (2.0 * sigma2_w) - math.log(2.0 * math.pi * sigma2_w) - (np.log1p(-qv0) - log_Av))
        change = float(np.max(np.abs(new - wv)))
        w = dict(zip(keys, (float(x) for x in new)))
        if change < W_TOL:
            break

    # 2-D map consensus: rigid-block bridge cuts, then individual conflicted sheets
    blur_sigma = max(math.sqrt(sigma2_w), float(peak_r))
    for _ in range(len(sheets)):
        world, cut_moved, repaired = _consensus_cuts(sheets, keys, world, w, res, mean_s, rs, blur_sigma)
        if not cut_moved:
            break
        log.append(f"    bridge-cut consensus shifted: {', '.join(cut_moved)}")
        w, rep_set, blk_set = dict(w), set(repaired), set(cut_moved)
        for k in repaired:
            w[k] = 1.0
        for k in keys:
            if ((k[0] in blk_set) != (k[1] in blk_set)) and k not in rep_set:
                w[k] = 0.0
    world, moved = _consensus_2d(sheets, keys, world, w, res, mean_s, rs, blur_sigma)
    if moved:
        log.append(f"    2-D consensus repositioned: {', '.join(moved)}")

    # Phase 2: alternate sparse MAP re-reads and weighted least squares
    cur_sim, cur_c = dict(top_sim), dict(top_c)
    cur_sc = {k: float(res[k]["peaks"][0]["score"]) for k in keys}
    p2_cands = {}
    for k in keys:
        if "map" not in res[k]:
            continue
        mp = res[k]["map"]
        sc = mp["score"]
        ii, jj = np.nonzero(mp["hp"] & (sc > 0) & (sc >= max(0.5 * res[k]["peaks"][0]["score"], mean_s[k])))
        p2_cands[k] = (ii.astype(np.float64), jj.astype(np.float64), np.log(sc[ii, jj].astype(np.float64)))
    read_floor = max(float(peak_r) ** 2, SIGMA2_FLOOR)
    sig2_read, p2_rounds = max(sigma2_w, read_floor), 0
    for rnd in range(1, MAX_ROUNDS + 1):
        p2_rounds = rnd
        implied_c = {k: match.apply_sim(match.relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        max_shift = 0.0
        for k, cand in p2_cands.items():
            sim_n, c_n, sc_n = _reread_from_map(res[k], implied_c[k], sig2_read, cand)
            max_shift = max(max_shift, float(np.hypot(*(c_n - cur_c[k]))))
            cur_sim[k], cur_c[k], cur_sc[k] = sim_n, c_n, sc_n
        r2_w = np.array([float(np.sum((cur_c[k] - implied_c[k]) ** 2)) for k in keys])
        wv = np.array([w[k] for k in keys])
        qv = np.array([float(np.clip(cur_sc[k] / (cur_sc[k] + med_t) if (cur_sc[k] + med_t) > 0 else 0.5, Q_EPS, 1.0 - Q_EPS)) for k in keys])
        new = expit(np.log(qv) - r2_w / (2.0 * sigma2_w) - math.log(2.0 * math.pi * sigma2_w) - (np.log1p(-qv) - log_Av))
        change = float(np.max(np.abs(new - wv)))
        w = dict(zip(keys, (float(x) for x in new)))
        world = match.solve_shift(sheets, [{"a": k[0], "b": k[1], "sim": cur_sim[k], "w": w[k]} for k in keys], sheets[0], rs)
        implied_new = {k: match.apply_sim(match.relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        r2_new = np.array([float(np.sum((cur_c[k] - implied_new[k]) ** 2)) for k in keys])
        sigma2_w = max(float((new * r2_new).sum() / max(2.0 * new.sum(), 1e-12)), SIGMA2_FLOOR)
        sig2_read = max(sigma2_w, read_floor)
        if change < W_TOL and max_shift < SHIFT_TOL:
            break
    return world, w, math.sqrt(sigma2_w) * d_root, p1_rounds + p2_rounds, cur_sim, log


# ---------------------------------------------------------------- Step 5: full-resolution crossing refinement

def solve_held(sheets, corr: dict, root: str, M: dict, hold: dict,
               s_rot: float, s_size: float, sigma2_c: float, radii: dict | None = None) -> dict:
    """Jointly refine every sheet's 4-DOF similarity from matched crossings with mixture outlier weighting
    (Gaussian vs uniform-on-disc(`pi R_e^2`)) and weak rotation/scale regularization toward `hold`."""
    free = [s for s in sheets if s != root]
    M_cur = {s: M[s].copy() for s in sheets}
    if not free or not any(len(v[0]) for v in corr.values()):
        return M_cur
    col = {s: 4 * i for i, s in enumerate(free)}
    disc_area = {e: max(math.pi * (radii[e] * math.hypot(M_cur[e[0]][0, 0], M_cur[e[0]][1, 0])) ** 2, 1.0)
                 for e in corr} if radii else {}
    w_cr = {e: np.ones(len(v[0]), float) for e, v in corr.items()}
    sig2 = max(float(sigma2_c), 1.0)

    for it in range(5 if radii else 1):
        if radii and it > 0:
            all_d2, all_w, edge_d2 = [], [], {}
            for e, (pa, pb, _) in corr.items():
                a, b = e
                u = (pa @ M_cur[a][:2, :2].T + M_cur[a][:2, 2]) - (pb @ M_cur[b][:2, :2].T + M_cur[b][:2, 2])
                d2 = (u * u).sum(1)
                edge_d2[e] = d2
                all_d2.append(d2)
                all_w.append(w_cr[e])
            w_cat, d2_cat = np.concatenate(all_w), np.concatenate(all_d2)
            if it == 1:
                sig2, pi_in = max(float(np.median(d2_cat)) / (2.0 * math.log(2.0)), 1.0), 0.5
            else:
                sig2 = max(float((w_cat * d2_cat).sum() / max(2.0 * w_cat.sum(), 1e-12)), 1.0)
                pi_in = float(np.clip(w_cat.mean(), 1e-3, 1.0 - 1e-3))
            logit_pi = math.log(pi_in / (1.0 - pi_in))
            for e, d2 in edge_d2.items():
                w_cr[e] = expit(logit_pi + math.log(disc_area[e]) - d2 / (2.0 * sig2) - math.log(2.0 * math.pi * sig2))

        cur = {s: match.matrix_sim(M_cur[s])[:2] for s in sheets}
        rows, rhs = [], []
        for (a, b), (pa, pb, _) in corr.items():
            wc = np.sqrt(np.maximum(w_cr[(a, b)], 1e-12) / sig2)
            qa, qb = pa @ M_cur[a][:2, :2].T, pb @ M_cur[b][:2, :2].T
            for c in (0, 1):
                A = np.zeros((len(pa), 4 * len(free)))
                const = qa[:, c] - qb[:, c]
                for s, q, sign in ((a, qa, 1.0), (b, qb, -1.0)):
                    if s == root:
                        const = const + sign * M_cur[root][c, 2]
                    else:
                        A[:, col[s]] += sign * (-q[:, 1] if c == 0 else q[:, 0])
                        A[:, col[s] + 1] += sign * q[:, c]
                        A[:, col[s] + 2 + c] += sign
                rows.append(A * wc[:, None])
                rhs.append(-const * wc)
        for s in free:
            rF, thF = hold[s]
            r0, th0 = cur[s]
            A = np.zeros((2, 4 * len(free)))
            A[0, col[s]], A[1, col[s] + 1] = 1.0 / s_rot, 1.0 / s_size
            rows.append(A)
            rhs.append(np.array([(thF - th0) / s_rot, (math.log(rF) - math.log(r0)) / s_size]))
        x = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        for s in free:
            dth, ds, tx, ty = x[col[s]:col[s] + 4]
            r0, th0 = cur[s]
            M_cur[s] = match.sim_matrix((r0 * math.exp(ds), th0 + dth, np.array([tx, ty])))
    return M_cur
