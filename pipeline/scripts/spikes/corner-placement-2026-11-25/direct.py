"""SPIKE (2026-11-26): the placement's allowances measured directly, the way the placement uses them, and how often
a wrong placement scores well.  Plan: docs/superpowers/plans/2026-11-26-direct-allowances.md.

  uv run --with skan==0.12.2 python scripts/spikes/corner-placement-2026-11-25/direct.py table <series/sheet>
  uv run --with skan==0.12.2 python scripts/spikes/corner-placement-2026-11-25/direct.py ring <series/sheet>
"""
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import allowances  # noqa: E402
import geom  # noqa: E402

PIPE = Path(__file__).resolve().parents[3]
OUT = allowances.OUT
CODE_M = 8                 # engineering: C, D among up to the 8 crossings nearest AB's middle (the largest m the
                           # locate step will consider), so every code the locate step can make is measured
BOOT = 200                 # bootstrap draws for intervals
MAX_CODES = 16000          # engineering: codes per band at most (time); the run logs when a band stops on it


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- real matches on a training sheet

def real_matches(sid: str) -> dict:
    """The sheet's crossings (streetgraph), placed by #76 trial's placement only to say which map crossing each one
    is; the real ones (drawn well or badly: fit_distances3's real chance > 1/2), one to one (a map crossing keeps its
    nearest found crossing).  P: scan px, y up.  W: their map crossings (ft)."""
    import streetgraph
    from sfzmaps.transform import SheetTransform
    with open(OUT / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    series, sheet = sid.split("/")
    T = SheetTransform.from_json(json.loads((allowances.TRIAL / sid / "transform.json").read_text()))
    sc = streetgraph.street_crossings(series, sheet)
    page = sc["xy"] * [1, -1]
    Wp = T.to_world(page)
    today = ref0["xy"][ref0["status"] == "today"]
    hull = ConvexHull(Wp)
    rho = sum(np.all(hull.equations[:, :2] @ p + hull.equations[:, 2] <= 0) for p in today) / hull.volume
    d, j = cKDTree(ref0["xy"]).query(Wp)
    fd = allowances.fit_distances3(d, np.full(len(d), rho))
    real = np.flatnonzero(fd["real"] > 0.5)
    keep = {}
    for i in real[np.argsort(d[real])]:
        keep.setdefault(int(j[i]), int(i))                 # one to one: the nearest found crossing wins
    idx = np.array(sorted(keep.values()))
    return {"P": sc["xy"][idx], "W": ref0["xy"][j[idx]], "idx": idx, "found": len(d), "rho": rho,
            "fd": {k: v for k, v in fd.items() if k != "real"}, "sc": sc, "T": T}


# ---------------------------------------------------------------- Task 1: the allowance table

def fit_two_rayleigh(d: np.ndarray, iters: int = 2000) -> dict:
    """EM: errors from two groups, drawn well (Rayleigh core) and badly (Rayleigh broad)."""
    d = np.asarray(d, float)
    s1, s2, b = float(np.quantile(d, 0.3)), float(np.quantile(d, 0.9)), 0.2
    for _ in range(iters):
        f1 = (1 - b) * d / s1 ** 2 * np.exp(-d ** 2 / (2 * s1 ** 2))
        f2 = b * d / s2 ** 2 * np.exp(-d ** 2 / (2 * s2 ** 2))
        r = f2 / np.maximum(f1 + f2, 1e-300)
        b_new = float(r.mean())
        s1_new = math.sqrt(((1 - r) * d ** 2).sum() / (2 * max((1 - r).sum(), 1e-12)))
        s2_new = math.sqrt((r * d ** 2).sum() / (2 * max(r.sum(), 1e-12)))
        done = abs(s1_new - s1) < 1e-7 * s1 and abs(s2_new - s2) < 1e-7 * s2 and abs(b_new - b) < 1e-9
        s1, s2, b = s1_new, s2_new, b_new
        if done:
            break
    if s1 > s2:
        s1, s2, b = s2, s1, 1 - b
    return {"core": s1, "broad": s2, "broad_share": b}


def band_codes(W: np.ndarray, lo: float, hi: float, m: int | None = None) -> np.ndarray:
    """Every code (A, B, C, D) of the locate step's rule in one band: A, B with lo <= |AB| < hi, C, D two of the up to
    m (default CODE_M) crossings nearest AB's middle inside AB's circle.  Unordered (the similarity fit does not
    care)."""
    m = CODE_M if m is None else m
    tree = cKDTree(W)
    out = []
    for a, nb in enumerate(tree.query_ball_point(W, hi)):
        for b in nb:
            if b <= a or math.dist(W[a], W[b]) < lo:
                continue
            mid, rad = (W[a] + W[b]) / 2, math.dist(W[a], W[b]) / 2
            dist, ids = tree.query(mid, k=min(m + 2, len(W)))
            cd = [int(i) for i, dd in zip(ids, dist) if dd < rad and i not in (a, b)][:m]
            for x in range(len(cd)):
                for y in range(x + 1, len(cd)):
                    out.append((a, b, cd[x], cd[y]))
    return np.array(out, np.int64).reshape(-1, 4)


def _weighted_pct(x_sorted: np.ndarray, w_sorted: np.ndarray, qs) -> np.ndarray:
    c = np.cumsum(w_sorted)
    return np.array([x_sorted[min(np.searchsorted(c, q / 100 * c[-1]), len(c) - 1)] for q in qs])


def allowance_table(P: np.ndarray, W: np.ndarray, bands_ft, r_bins: int = 20, codes_per_band: int = 500,
                    rng=None, log=None, adaptive: bool = True) -> dict:
    """Per band of code size: codes of real crossings; the sheet placed from each code's 4 crossings (similarity,
    scan -> map); every other real crossing's landing error |pred - W| by its distance r from the code's centre.
    Per r bin (quantiles of r): count, median, 90th and 99th percentiles with bootstrap 95% intervals over codes
    (errors from one code share its fit), and the two-group Rayleigh fit.  `codes_per_band` doubles until every
    cell's median interval is under 1 ft or the band's codes (or MAX_CODES) run out."""
    rng = rng or np.random.default_rng(0)
    bands = []
    for lo, hi in bands_ft:
        allc = band_codes(W, lo, hi)
        if len(allc) == 0:
            bands.append({"lo": lo, "hi": hi, "codes": 0, "cells": []})
            continue
        order = rng.permutation(len(allc))
        n = min(codes_per_band, len(allc))
        while True:
            use = allc[order[:n]]
            errs, rs, owner = [], [], []
            for ci, q in enumerate(use):
                s, th, t = geom.similarity(P[q], W[q])
                others = np.setdiff1d(np.arange(len(P)), q)
                e = np.hypot(*(geom.apply(s, th, t, P[others]) - W[others]).T)
                r = np.hypot(*(W[others] - W[q].mean(0)).T)
                errs.append(e), rs.append(r), owner.append(np.full(len(e), ci))
            e, r, ow = np.concatenate(errs), np.concatenate(rs), np.concatenate(owner)
            edges = np.quantile(r, np.linspace(0, 1, r_bins + 1))
            cells = []
            for a, b in zip(edges[:-1], edges[1:]):
                m = (r >= a) & (r < b)
                em, om = e[m], ow[m]
                if len(em) < 20:
                    cells.append({"r_lo": float(a), "r_hi": float(b), "n": int(len(em))})
                    continue
                # bootstrap over codes (one code's errors share its fit): each draw weights every error by how many
                # times its code was drawn
                srt = np.argsort(em)
                es, os_ = em[srt], om[srt]
                codes_here = np.unique(om)
                pos = np.searchsorted(codes_here, os_)
                bs = np.array([_weighted_pct(es, np.bincount(rng.integers(0, len(codes_here), len(codes_here)),
                                                              minlength=len(codes_here))[pos], (50, 90, 99))
                               for _ in range(BOOT)])
                cells.append({"r_lo": float(a), "r_hi": float(b), "r_mid": float(np.median(r[m])), "n": int(len(em)),
                              "codes": int(len(codes_here)),
                              "median": float(np.median(em)), "median_lo": float(np.percentile(bs[:, 0], 2.5)),
                              "median_hi": float(np.percentile(bs[:, 0], 97.5)),
                              "q90": float(np.percentile(em, 90)), "q90_lo": float(np.percentile(bs[:, 1], 2.5)),
                              "q90_hi": float(np.percentile(bs[:, 1], 97.5)), "q99": float(np.percentile(em, 99)),
                              **fit_two_rayleigh(em)})
            widths = [c["median_hi"] - c["median_lo"] for c in cells if "median" in c]
            done = (not adaptive) or (widths and max(widths) < 1.0) or n >= min(len(allc), MAX_CODES)
            if log:
                log(f"band {lo:.0f}-{hi:.0f} ft: {n} of {len(allc)} codes, widest median interval "
                    f"{max(widths) if widths else float('nan'):.2f} ft")
            if done:
                break
            n = min(2 * n, len(allc), MAX_CODES)
        bands.append({"lo": lo, "hi": hi, "codes": int(n), "codes_available": int(len(allc)),
                      "stopped_on_max": bool(n >= MAX_CODES and n < len(allc)), "cells": cells})
    return {"bands": bands}


def bands_for(W: np.ndarray, today: np.ndarray) -> list:
    """Code sizes: from 2x today's median crossing spacing, in sqrt(2) steps, while the band's low end is under half
    the sheet's real crossings' extent (codes larger than that do not fit on the sheet)."""
    s0 = float(np.median(cKDTree(today).query(today, k=2)[0][:, 1]))
    ext = float(np.hypot(*(W.max(0) - W.min(0))))
    out, lo = [], 2 * s0
    while lo < ext / 2:
        out.append((lo, lo * math.sqrt(2)))
        lo *= math.sqrt(2)
    return out


# ---------------------------------------------------------------- Task 2: the ring fit's neighbour count

def ring_measured(P: np.ndarray, W: np.ndarray, ks=range(2, 21), rng=None) -> dict:
    """Leave-one-out: each real crossing predicted from a similarity fitted to its k nearest other real crossings;
    per k the median |error| (ft) with a bootstrap 95% interval over crossings, and the 90th percentile."""
    rng = rng or np.random.default_rng(0)
    tree = cKDTree(P)
    out = {}
    for k in ks:
        _, nn = tree.query(P, k=k + 1)
        err = np.array([np.hypot(*(geom.apply(*geom.similarity(P[n[1:]], W[n[1:]]), P[i:i + 1])[0] - W[i]))
                        for i, n in enumerate(nn)])
        bs = [np.median(rng.choice(err, len(err))) for _ in range(BOOT)]
        out[k] = {"median": float(np.median(err)), "lo": float(np.percentile(bs, 2.5)),
                  "hi": float(np.percentile(bs, 97.5)), "q90": float(np.percentile(err, 90))}
    return out


def pick_k(curve: dict) -> int:
    """The smallest k whose median lies inside the best k's 95% interval (cheapest among equals)."""
    best = min(curve, key=lambda k: curve[k]["median"])
    return min(k for k in curve if curve[k]["median"] <= curve[best]["hi"])


# ---------------------------------------------------------------- commands

def cmd_table(sid: str):
    series, sheet = sid.split("/")
    log(sid, "real matches")
    rm = real_matches(sid)
    with open(OUT / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    today = ref0["xy"][ref0["status"] == "today"]
    bands = bands_for(rm["W"], today)
    log(sid, f"{len(rm['P'])} real crossings of {rm['found']}; bands {[(round(a), round(b)) for a, b in bands]}")
    tab = allowance_table(rm["P"], rm["W"], bands, log=lambda *a: log(sid, *a))
    tab.update(sheet=sid, real=len(rm["P"]), found=rm["found"], fd=rm["fd"])
    (OUT / f"direct_table__{series}__{sheet}.json").write_text(json.dumps(tab, indent=1, default=float))
    with open(OUT / f"direct_matches__{series}__{sheet}.pkl", "wb") as f:
        pickle.dump({k: rm[k] for k in ("P", "W", "idx", "found", "rho", "fd")}, f)
    log(sid, "table done")


def cmd_ring(sid: str):
    series, sheet = sid.split("/")
    with open(OUT / f"direct_matches__{series}__{sheet}.pkl", "rb") as f:
        rm = pickle.load(f)
    curve = ring_measured(rm["P"], rm["W"])
    for k, v in curve.items():
        log(sid, f"k {k}: median {v['median']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}] q90 {v['q90']:.1f}")
    out = {"sheet": sid, "curve": curve, "k": pick_k(curve)}
    (OUT / f"direct_ring__{series}__{sheet}.json").write_text(json.dumps(out, indent=1))
    log(sid, "ring k", out["k"])


if __name__ == "__main__":
    {"table": cmd_table, "ring": cmd_ring}[sys.argv[1]](sys.argv[2])
