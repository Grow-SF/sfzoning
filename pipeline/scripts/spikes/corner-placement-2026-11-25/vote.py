"""SPIKE (2026-11-26): locate a sheet in seconds.  Owner: "It should be seconds."

1. Vote (geometric hashing, Lamdan & Wolfson): every scan code's look-alikes in today's codes each vote for the
   placement they imply (log scale, turn, where the page centre lands), weighted 1 / (the code's look-alike count).
   Bins are measured: twice the training sheets' median landing error at the far cells of the allowance table, over
   that distance for turn and scale.  The right placement collects votes from many independent codes; look-alikes
   scatter.
2. Check the top peaks only (vectorised scoring): each peak's best vote is scored (crossings + streets) and compared
   with its own rivals (shifts, turns, scales) and with the other peaks.  Accepted when it beats both by more than
   `tau` (the largest wrong margin on the training sheets).
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import calibrate  # noqa: E402
import direct  # noqa: E402
import geom  # noqa: E402
import locate as loc  # noqa: E402

V_MAX = 1_000_000          # engineering: votes at most; codes are taken fewest look-alikes first (1e6 gave the same
                           # placements and margins as 3e6 on Section 2, downtown and p08)
USE_BANDS = (2,)           # measured: the largest code size alone (875-1,238 ft) gave the same placements and margins
                           # as all three on those sheets, in a third of the time; the smaller ones alone failed 2 of 3
N_PEAKS = 8                # engineering: peaks checked; the runner-up is the best of the others
N_PER_PEAK = 30            # engineering: votes in a peak scored to pick its representative
SCAN_M = 8                 # scan side: as many codes as the index (rare codes carry the votes: measured, m=2 left 0.6 of 29.7)


# ---------------------------------------------------------------- vectorised scoring

def cells_vec(cells_r):
    """A cells(r) function made to take an array of r."""
    def f(r):
        a = np.array([cells_r(float(x)) for x in np.atleast_1d(r)], float).reshape(-1, 3)
        return a[:, 0], a[:, 1], a[:, 2]
    return f


def cells_vec_from_table(table: dict, bi: int):
    cells = [c for c in table["bands"][bi]["cells"] if "core" in c]
    mids = np.array([c["r_mid"] for c in cells])
    par = np.array([(c["core"], c["broad"], c["broad_share"]) for c in cells])

    def f(r):
        k = np.abs(np.atleast_1d(r)[:, None] - mids[None]).argmin(1)
        return par[k, 0], par[k, 1], par[k, 2]
    return f


def _on_page(map_xy, map_tree, poly):
    c = poly.mean(0)
    rad = float(np.hypot(*(poly - c).T).max())
    cand = np.array(map_tree.query_ball_point(c, rad), int)
    if not len(cand):
        return cand
    return cand[MPath(poly).contains_points(map_xy[cand])]


def score_points(scan, pl, cc, cvec, map_xy, map_tree, extra, page_box, exclude=()):
    """calibrate.check_score, vectorised (same value)."""
    poly = calibrate._mapped_page(page_box, pl)
    a, b = poly[1] - poly[0], poly[3] - poly[0]
    u = 1.0 / abs(a[0] * b[1] - a[1] * b[0])
    on = _on_page(map_xy, map_tree, poly)
    keep = np.setdiff1d(np.arange(len(scan)), np.asarray(exclude, int))
    M = len(on)
    if M == 0:
        return float(len(scan)) * math.log(extra)
    X = geom.apply(*pl, scan[keep])
    core, broad, share = cvec(np.hypot(*(X - cc).T))
    t = cKDTree(map_xy[on])
    k = min(16, M)
    d, _ = t.query(X, k=k, distance_upper_bound=float(4 * broad.max()) * 1.0001)
    d = d.reshape(len(X), k)
    near = d <= 4 * broad[:, None]
    d2 = np.where(near, d, 0.0) ** 2
    f = ((1 - share)[:, None] / (2 * math.pi * core[:, None] ** 2) * np.exp(-d2 / (2 * core[:, None] ** 2))
         + share[:, None] / (2 * math.pi * broad[:, None] ** 2) * np.exp(-d2 / (2 * broad[:, None] ** 2)))
    s = np.where(near, f, 0.0).sum(1)
    return float(np.log((extra * u + (1 - extra) / M * s) / u).sum())


def street_arrays(paths) -> np.ndarray:
    return np.array(paths, float).reshape(-1, 10, 2) if len(paths) else np.zeros((0, 10, 2))


def bg_vec(street_tree, map_xy, rng, n=50000):
    import shapely
    lo, hi = map_xy.min(0), map_xy.max(0)
    P = rng.random((n, 2)) * (hi - lo) + lo
    _, d = street_tree.query_nearest(shapely.points(P), return_distance=True, all_matches=False)
    edges = np.quantile(d, np.linspace(0, 1, 51))
    dens = 1 / 50 / np.maximum(np.diff(edges), 1e-9)
    return lambda x: dens[np.clip(np.searchsorted(edges, x) - 1, 0, 49)]


def score_streets(E, pl, cc, cvec, street_tree, bgv, e_s):
    """calibrate.street_score, vectorised."""
    import shapely
    if not len(E):
        return 0.0
    X = geom.apply(*pl, E.reshape(-1, 2))
    idx, d = street_tree.query_nearest(shapely.points(X), return_distance=True, all_matches=False)
    dist = np.empty(len(X))
    dist[idx[0]] = d
    dm = np.median(dist.reshape(-1, 10), 1)
    r = np.hypot(*(X.reshape(-1, 10, 2).mean(1) - cc).T)
    core, broad, share = cvec(r)
    g = ((1 - share) * 2 / (math.sqrt(2 * math.pi) * core) * np.exp(-dm ** 2 / (2 * core ** 2))
         + share * 2 / (math.sqrt(2 * math.pi) * broad) * np.exp(-dm ** 2 / (2 * broad ** 2)))
    bb = bgv(dm)
    return float(np.log(((1 - e_s) * g + e_s * bb) / bb).sum())


# ---------------------------------------------------------------- votes

def similarity_many(P: np.ndarray, W: np.ndarray):
    """geom.similarity for many 4-point sets at once: P, W (n, 4, 2) -> s, theta, t (n, 2)."""
    mp, mw = P.mean(1, keepdims=True), W.mean(1, keepdims=True)
    p, q = P - mp, W - mw
    a = (p * q).sum((1, 2))
    b = (p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]).sum(1)
    th = np.arctan2(b, a)
    s = np.hypot(a, b) / (p * p).sum((1, 2))
    c, sn = np.cos(th), np.sin(th)
    mp2 = mp[:, 0]
    t = mw[:, 0] - s[:, None] * np.stack([c * mp2[:, 0] - sn * mp2[:, 1], sn * mp2[:, 0] + c * mp2[:, 1]], 1)
    return s, th, t


def bin_widths(table: dict, half_diag_ft: float) -> np.ndarray:
    """(log scale, turn, x, y) bin widths: twice the median landing error at the page centre's typical distance from a
    code (half the page's half diagonal), from the allowance table's smallest code size; turn and scale: that over
    the distance."""
    cells = [c for c in table["bands"][0]["cells"] if "median" in c]
    r = half_diag_ft / 2
    c = min(cells, key=lambda x: abs(x["r_mid"] - r))
    e = 2 * c["median"]
    return np.array([e / c["r_mid"], e / c["r_mid"], e, e])


def locate(scan, streets, page_box, map_xy, index, cells, extra, tau, table=None, log=None, debug=None,
           scan_m=None) -> dict | None:
    t0 = time.monotonic()
    scan_m = SCAN_M if scan_m is None else scan_m
    if len(scan) < 6:
        return None
    s_scan, s_map = loc._spacing(scan), loc._spacing(map_xy)
    centre = page_box.mean(0)
    import itertools
    cnt_all, bi_all, i_all = [], [], []
    for bi, band in enumerate(index):
        if bi not in USE_BANDS and len(index) > max(USE_BANDS):
            continue
        lo = band["lo"] / s_map * s_scan / math.sqrt(2)
        hi = band["hi"] / s_map * s_scan * math.sqrt(2)
        sq = direct.band_codes(scan, lo, hi, m=scan_m)
        if not len(sq):
            continue
        codes = calibrate._codes(scan, sq)
        counts = np.asarray(band["tree"].query_ball_point(codes, band["tol"], return_length=True, workers=-1))
        nz = np.flatnonzero(counts)
        cnt_all.append(counts[nz]), bi_all.append(np.full(len(nz), bi)), i_all.append(nz)
        band["_sq"], band["_codes"] = sq, codes
    if not cnt_all:
        return None
    cnt, bis, iis = np.concatenate(cnt_all), np.concatenate(bi_all), np.concatenate(i_all)
    order = np.argsort(cnt, kind="stable")                            # fewest look-alikes first, up to V_MAX votes
    keep = order[np.cumsum(cnt[order]) <= V_MAX]
    chosen = {}
    for bi in np.unique(bis[keep]):
        chosen[int(bi)] = iis[keep][bis[keep] == bi]
    sq_all, mq_all, w_all, b_all = [], [], [], []
    for bi, ii in chosen.items():
        band = index[bi]
        hits = band["tree"].query_ball_point(band["_codes"][ii], band["tol"], workers=-1)
        lens = np.fromiter((len(h) for h in hits), int, len(hits))
        flat = np.fromiter(itertools.chain.from_iterable(hits), int, int(lens.sum()))
        sq_all.append(np.repeat(band["_sq"][ii], lens, axis=0))
        mq_all.append(band["mq4"][flat])
        w_all.append(np.repeat(1.0 / lens, lens))
        b_all.append(np.full(int(lens.sum()), bi))
    SQ, MQ, Wt, B = np.concatenate(sq_all), np.concatenate(mq_all), np.concatenate(w_all), np.concatenate(b_all)
    picks = cnt
    s, th, t = similarity_many(scan[SQ], map_xy[MQ])
    ok = np.isfinite(s) & (s > 0)
    SQ, MQ, Wt, B, s, th, t = SQ[ok], MQ[ok], Wt[ok], B[ok], s[ok], th[ok], t[ok]
    C = t + s[:, None] * np.stack([np.cos(th) * centre[0] - np.sin(th) * centre[1],
                                   np.sin(th) * centre[0] + np.cos(th) * centre[1]], 1)
    t_vote = time.monotonic() - t0
    half_diag_ft = float(np.median(s)) * float(np.hypot(*(page_box[1] - page_box[0]))) / 2
    wid = bin_widths(table, half_diag_ft) if table is not None else np.array([0.03, 0.03, 250.0, 250.0])
    if debug is not None:
        debug.update(s=s, th=th, C=C, w=Wt, wid=wid, n_codes=sum(len(v) for v in chosen.values()),
                     n_codes_all=len(picks))
    n_turn = int(math.ceil(2 * math.pi / wid[1]))
    key = np.stack([np.floor(np.log(s) / wid[0]), np.floor((th % (2 * math.pi)) / wid[1]) % n_turn,
                    np.floor(C[:, 0] / wid[2]), np.floor(C[:, 1] / wid[3])], 1).astype(np.int64)
    # one int64 per key (a 1-D unique is several times faster than unique over rows)
    kmin = key.min(0)
    span = key.max(0) - kmin + 3
    packed = (((key[:, 0] - kmin[0]) * span[1] + (key[:, 1] - kmin[1])) * span[2]
              + (key[:, 2] - kmin[2])) * span[3] + (key[:, 3] - kmin[3])
    up, inv = np.unique(packed, return_inverse=True)
    inv = inv.ravel()
    first = np.zeros(len(up), int)
    first[inv[::-1]] = np.arange(len(inv))[::-1]
    uk = key[first]
    wsum = np.bincount(inv, weights=Wt)
    lookup = {tuple(k): i for i, k in enumerate(uk)}
    top = np.argsort(-wsum)[:200]
    neigh = {}
    offs = np.array(np.meshgrid(*[[-1, 0, 1]] * 4)).reshape(4, -1).T
    for i in top:
        tot, members = 0.0, []
        for o in offs:
            k = uk[i] + o
            k[1] %= n_turn
            j = lookup.get(tuple(k))
            if j is not None:
                tot += wsum[j]
                members.append(j)
        neigh[i] = (tot, members)
    peaks = []
    for i in sorted(neigh, key=lambda i: -neigh[i][0]):
        if any(np.abs(uk[i] - uk[p]).max() <= 2 for p in peaks):
            continue
        peaks.append(i)
        if len(peaks) >= N_PEAKS:
            break
    # check each peak: its best vote (crossings only, vectorised) then crossings + streets, and its rivals
    mtree = cKDTree(map_xy)
    rng = np.random.default_rng(0)
    results = []
    for p in peaks:
        members = np.flatnonzero(np.isin(inv, neigh[p][1]))
        pick = rng.choice(members, min(N_PER_PEAK, len(members)), replace=False)
        best, best_s = None, -np.inf
        for v in pick:
            pl = (s[v], th[v], t[v])
            cv = cells_vec_from_table(table, int(B[v])) if table is not None else cells_vec(cells(int(B[v])))
            sc_ = score_points(scan, pl, map_xy[MQ[v]].mean(0), cv, map_xy, mtree, extra, page_box, SQ[v])
            if sc_ > best_s:
                best, best_s = v, sc_
        pl = (s[best], th[best], t[best])
        bi = int(B[best])
        cv = cells_vec_from_table(table, bi) if table is not None else cells_vec(cells(bi))

        def full(p2, cc, ex=()):
            a = score_points(scan, p2, cc, cv, map_xy, mtree, extra, page_box, ex)
            if streets is not None:
                a += score_streets(streets["E"], p2, cc, cv, streets["tree"], streets["bgv"], streets["extra"])
            return a
        cc = map_xy[MQ[best]].mean(0)
        score = full(pl, cc, SQ[best])
        rv = max(full(r, geom.apply(*r, centre[None])[0]) for r in loc.rivals(scan, pl, page_box))
        results.append({"placement": pl, "score": score, "margin_own": score - rv, "votes": float(neigh[p][0]),
                        "band": bi, "code_centre": cc, "centre": geom.apply(*pl, centre[None])[0]})
        if log:
            log(f"peak {len(results)}: votes {neigh[p][0]:.1f}, score {score:.1f}, margin over own rivals "
                f"{score - rv:.1f}")
    results.sort(key=lambda r: -r["score"])
    win = results[0]
    others = [r["score"] for r in results[1:] if math.dist(r["centre"], win["centre"]) > loc.STREET_FT]
    m_run = win["score"] - max(others) if others else None
    win.update(margin_runner=m_run, peaks=len(results), votes_total=int(len(s)), seconds_vote=round(t_vote, 1),
               seconds=round(time.monotonic() - t0, 1), bin_widths=wid.tolist(),
               result="placed" if win["margin_own"] > tau and (m_run is None or m_run > tau) else "not placed")
    return win
