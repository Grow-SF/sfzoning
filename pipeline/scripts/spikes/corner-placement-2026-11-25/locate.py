"""SPIKE (2026-11-26): place a sheet all at once from its street crossings, then match every crossing.

locate: scan codes (4 crossings: A, B the pair, C, D among the 8 nearest AB's middle) against today's codes of the
same relative size; scan codes with the fewest look-alikes first; a candidate's chance score must reach `gate` (the
training right placements' lowest 5th percentile) before its rivals are scored; it is accepted when it beats its own
rivals (one- and two-block shifts along the sheet's two street directions, three quarter turns, double and half
scale) and the best different candidate so far, each by more than `tau` (the largest margin any wrong placement
reached on the training sheets).  Plan: docs/superpowers/plans/2026-11-26-direct-allowances.md, "Next".

grow: matches seeded from the accepted placement (each scan crossing whose nearest map crossing is more likely its
partner than an extra), then outward: each next crossing predicted by a similarity fitted to its k (= 7, measured)
nearest matched crossings, matched when more likely real than extra; a final pass through a TPS of all matches.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import calibrate  # noqa: E402
import direct  # noqa: E402
import geom  # noqa: E402

STREET_FT = 64.0           # linework.STREET_FT: a different placement is one whose page centre moves more than this
N_BANDS = 3                # codes 2 to ~6 crossing spacings across (the plan's sizes; larger ones run to 1e8 codes)


def _spacing(xy: np.ndarray) -> float:
    return float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))


def bands_for_map(map_xy: np.ndarray) -> list:
    s0 = _spacing(map_xy)
    return [(2 * s0 * math.sqrt(2) ** k, 2 * s0 * math.sqrt(2) ** (k + 1)) for k in range(N_BANDS)]


def build_index(map_xy: np.ndarray, bands, cells) -> list:
    """Per band: today's codes in every A/B and C/D order, their k-d tree, and the code tolerance (3 spreads of a
    code point in code units: the near-code landing spread `cells(bi)(lo / 2)` over |AB|)."""
    out = []
    for bi, (lo, hi) in enumerate(bands):
        mq = direct.band_codes(map_xy, lo, hi)
        mq4 = np.r_[mq, mq[:, [1, 0, 3, 2]], mq[:, [0, 1, 3, 2]], mq[:, [1, 0, 2, 3]]]
        tol = 3 * math.sqrt(2) * cells(bi)(lo / 2)[0] / lo
        out.append({"lo": lo, "hi": hi, "mq4": mq4, "tree": cKDTree(calibrate._codes(map_xy, mq4)), "tol": tol})
    return out


def _directions(X: np.ndarray):
    """The two main street directions of mapped crossings and the block length along each: vectors to the 4 nearest
    neighbours, the length-weighted direction histogram's two peaks (over 30 deg apart), the median length near each."""
    d, nn = cKDTree(X).query(X, k=5)
    V = (X[nn[:, 1:]] - X[:, None]).reshape(-1, 2)
    ang = np.arctan2(V[:, 1], V[:, 0]) % math.pi
    L = np.hypot(V[:, 0], V[:, 1])
    h, e = np.histogram(ang, bins=180, range=(0, math.pi), weights=1 / np.maximum(L, 1))
    k1 = int(np.argmax(h))
    far = np.abs(((np.arange(180) - k1 + 90) % 180) - 90) > 30
    k2 = int(np.argmax(np.where(far, h, -1)))
    out = []
    for k in (k1, k2):
        a = (e[k] + e[k + 1]) / 2
        near = np.abs(((ang - a + math.pi / 2) % math.pi) - math.pi / 2) < math.radians(10)
        out.append((a, float(np.median(L[near])) if near.any() else float(np.median(L))))
    return out


def rivals(scan, pl, page_box):
    """The placement's rivals: one- and two-block shifts along its two street directions, three quarter turns and
    double and half scale about the page's centre."""
    s, th, t = pl
    X = geom.apply(*pl, scan)
    centre = page_box.mean(0)[None]
    c_map = geom.apply(*pl, centre)[0]
    out = []
    for a, L in _directions(X):
        for k in (-2, -1, 1, 2):
            out.append((s, th, t + k * L * np.array([math.cos(a), math.sin(a)])))
    for turn, scale in ((math.pi / 2, 1), (math.pi, 1), (3 * math.pi / 2, 1), (0, 2), (0, 0.5)):
        s2, th2 = s * scale, th + turn
        out.append((s2, th2, c_map - geom.apply(s2, th2, np.zeros(2), centre)[0]))
    return out


def _score(scan, pl, cc, cells_r, map_xy, extra, page_box, exclude, streets):
    a = calibrate.check_score(scan, pl, cc, cells_r, map_xy, extra, page_box, exclude)
    if streets is None:
        return a
    return a + calibrate.street_score(streets["paths"], pl, cc, cells_r, streets["tree"], streets["bg"],
                                      streets["extra"])


def locate(scan, streets, page_box, map_xy, index, cells, extra, gate, tau, time_cap_s, log=None,
           collect: list | None = None) -> dict | None:
    """With `collect` (a list), nothing is accepted: every candidate past the gate is appended (tried, score, margin
    over own rivals, placement) until the time cap; for measuring how the search unfolds."""
    t0 = time.monotonic()
    if len(scan) < 6:
        return None
    s_scan, s_map = _spacing(scan), _spacing(map_xy)
    # scan codes per band, with their look-alike counts
    jobs = []
    for bi, band in enumerate(index):
        lo = band["lo"] / s_map * s_scan / math.sqrt(2)               # the same size relative to the crossing spacing,
        hi = band["hi"] / s_map * s_scan * math.sqrt(2)               # widened one step each way (density differs)
        sq = direct.band_codes(scan, lo, hi)
        if not len(sq):
            continue
        codes = calibrate._codes(scan, sq)
        counts = band["tree"].query_ball_point(codes, band["tol"], return_length=True)
        for q, c, n in zip(sq, codes, counts):
            if n:
                jobs.append((int(n), bi, q, c))
    jobs.sort(key=lambda j: j[0])
    if log:
        log(f"{len(jobs)} scan codes with look-alikes; fewest {jobs[0][0] if jobs else 0}")
    seen = []                                                          # (page centre on the map, chance score)
    centre = page_box.mean(0)[None]
    tried = 0
    for n, bi, q, code in jobs:
        band = index[bi]
        for h in band["tree"].query_ball_point(code, band["tol"]):
            if time.monotonic() - t0 > time_cap_s:
                if log:
                    log(f"time cap after {tried} candidates")
                return None
            mq = band["mq4"][h]
            pl = geom.similarity(scan[q], map_xy[mq])
            if not np.isfinite(pl[0]) or pl[0] <= 0:
                continue
            tried += 1
            cc = map_xy[mq].mean(0)
            cells_r = cells(bi)
            score = _score(scan, pl, cc, cells_r, map_xy, extra, page_box, q, streets)
            c_map = geom.apply(*pl, centre)[0]
            if score < gate:
                continue
            rv = max(_score(scan, r, geom.apply(*r, centre)[0], cells_r, map_xy, extra, page_box, (), streets)
                     for r in rivals(scan, pl, page_box))
            others = [s for c, s in seen if math.dist(c, c_map) > STREET_FT]
            runner = max(others) if others else None
            seen.append((c_map, score))
            m_own = score - rv
            m_run = None if runner is None else score - runner
            if log:
                log(f"candidate {tried}: score {score:.1f}, margin over own rivals {m_own:.1f}, over runner-up "
                    f"{'-' if m_run is None else f'{m_run:.1f}'} (look-alikes {n})")
            if collect is not None:
                collect.append((tried, score, m_own, pl, time.monotonic() - t0))
                continue
            if m_own > tau and (m_run is None or m_run > tau):
                return {"placement": pl, "score": score, "margin_own": m_own, "margin_runner": m_run,
                        "tried": tried, "band": bi, "scan_quad": q.tolist(), "map_quad": mq.tolist(),
                        "code_centre": cc, "seconds": time.monotonic() - t0}
    return None


def _odds(d2, rho, cell, extra):
    """Odds that a scan crossing landing d away from a map crossing is that crossing, not an extra."""
    core, broad, share = cell
    return (1 - extra) * calibrate._f2(d2, core, broad, share) / (rho * extra)


def grow(scan, pl, map_xy, status, cells_r, extra, k=7, code_centre=None, log=None) -> dict:
    mtree = cKDTree(map_xy)
    dk = mtree.query(map_xy, k=k + 1)[0][:, -1]
    rho_at = k / (math.pi * dk ** 2)                                  # the map's crossing density at each crossing
    n = len(scan)
    partner = [None] * n
    used = set()
    X = geom.apply(*pl, scan)
    cc = X.mean(0) if code_centre is None else code_centre

    def best(x, cell):
        nb = mtree.query_ball_point(x, 4 * cell[1])
        if not nb:
            return None, 0.0
        nb = [j for j in nb if j not in used]
        if not nb:
            return None, 0.0
        d2 = ((map_xy[nb] - x) ** 2).sum(1)
        o = _odds(d2, rho_at[nb], cell, extra)
        order = np.lexsort(((status[nb] != "today"), -np.round(o, 6)))   # best odds; today's before retired on a tie
        j = nb[int(order[0])]
        return j, float(o[order[0]])

    # seed: under the accepted placement
    cand = []
    for i in range(n):
        cell = cells_r(float(np.hypot(*(X[i] - cc))))
        j, o = best(X[i], cell)
        if j is not None and o > 1:
            cand.append((o, i, j))
    for o, i, j in sorted(cand, reverse=True):
        if j not in used and partner[i] is None:
            partner[i] = j
            used.add(j)
    seeds = sum(p is not None for p in partner)
    # outward, nearest the matched set first
    near_cell = cells_r(0.0)
    todo = set(i for i in range(n) if partner[i] is None)
    while todo:
        m = np.array([i for i in range(n) if partner[i] is not None])
        if len(m) < k:
            break
        mt = cKDTree(scan[m])
        dist, _ = mt.query(scan[list(todo)])
        order = [list(todo)[t] for t in np.argsort(dist)]
        for i in order[:max(1, len(order) // 10)]:                   # a tenth of the ring at a time
            _, nn = mt.query(scan[i], k=k)
            nb = m[np.atleast_1d(nn)]
            fit = geom.similarity(scan[nb], map_xy[[partner[x] for x in nb]])
            x = geom.apply(*fit, scan[i:i + 1])[0]
            j, o = best(x, near_cell)
            todo.discard(i)
            if j is not None and o > 1:
                partner[i] = j
                used.add(j)
    # final pass: a TPS through all matches, every crossing labelled again
    from sfzmaps import config
    from sfzmaps.transform import GCP, SheetTransform
    page = scan * [1, -1]
    gc = [GCP(float(page[i, 0]), float(page[i, 1]), float(map_xy[p, 0]), float(map_xy[p, 1]), "auto")
          for i, p in enumerate(partner) if p is not None]
    T = SheetTransform(gc, config.TPS_SMOOTHING)
    Xt = T.to_world(page)
    before = list(partner)
    partner = [None] * n
    used = set()
    cand = []
    for i in range(n):
        j, o = best(Xt[i], near_cell)
        if j is not None and o > 1:
            cand.append((o, i, j))
    for o, i, j in sorted(cand, reverse=True):
        if j not in used and partner[i] is None:
            partner[i] = j
            used.add(j)
    changed = sum(a != b for a, b in zip(before, partner))
    labels = ["neither" if p is None else str(status[p]) for p in partner]
    if log:
        log(f"grow: {seeds} seeds, {sum(p is not None for p in before)} after growing, "
            f"{sum(p is not None for p in partner)} after the final pass ({changed} changed)")
    return {"partner": partner, "labels": labels, "transform": T, "seeds": seeds, "changed": changed}
