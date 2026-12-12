"""What `data/placeref/` holds, measured by the pipeline (stage `place-reference`, design §6, §9, §11): today's
street crossings, the crossing allowances and the warp's stretch spread. Everything comes from today's map
(`data/ref/streets.parquet`) and the 2000 map (`TRAINING_SERIES`): its street crossings (`data/streets/<series>/`,
stage `streets-<series>`), its current placements (`data/warp/<series>/`, the truth) and its frame cuts. Nothing is
read from a spike's output and no number comes from 1921.

  * today's crossings (`build_city`): a street node (segment ends within `node_join_ft`) with three or more active
    ends is today's crossing; a node with a kept inactive end is a retired one (inactive segments lying on an
    active street, `retired_split_ft`, are bookkeeping and dropped). Both splits are measured on today's map (Otsu
    on log distances). No arms: the approved reference had none, and nothing on the path reads them.
  * the allowances (`measure_allowances`): `ALLOWANCE_SHEETS`' crossings placed by today's placement only to say
    which map crossing each one is (`real_matches`: the distance fit's real chance over one half, one to one); then
    the sheet placed from every code of four real crossings and every other real crossing's landing error, by its
    distance from the code (`allowance_table`); `extra` is the distance fit's share of found crossings with nothing
    there.
  * the stretch spread (`measure_stretch`): today's corrections' Jacobians about each sheet's median, pooled over
    every sheet of the series (`stretch_spread`, as M0 measured it).

Changed from the spike: the inactive segments' median distances are computed once, for the split and the kept set
alike (the spike computed the same numbers twice, point by point); the crossings are the pipeline's
(`place.crossings`, page px); the EM fits keep the spike's stop (EM_ROUNDS) and also say how they stopped (`em_stop`:
settled, rounds, the last round's step), recorded in `allowances.json`; the table's two-group fits are made for each
band's kept pass only (the stopping rule never reads them); each band also records its kept pass's widest median
interval; and the stage measures only the last band, the one every reader takes, from its own seeded rng (TABLE_SEED).
"""
import json
import logging
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from scipy.spatial import ConvexHull, cKDTree
from skimage.filters import threshold_otsu

from sfzmaps import config
from sfzmaps.place import crossings, inputs, placeref, warpkind
from sfzmaps.place.crossings import Crossings
from sfzmaps.place.placeref import Allowances, City
from sfzmaps.transform import Correction, SheetTransform


def similarity(P: np.ndarray, W: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float, np.ndarray]:
    """Least-squares s, theta, t with W ~ s R(theta) P + t (no reflection), points weighted by w."""
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    mp, mw = (P * w[:, None]).sum(0), (W * w[:, None]).sum(0)
    p, q = P - mp, W - mw
    a = (w * (p * q).sum(1)).sum()
    b = (w * (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])).sum()
    th = math.atan2(b, a)
    s = math.hypot(a, b) / (w * (p * p).sum(1)).sum()
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return s, th, mw - s * (R @ mp)


def apply(s: float, th: float, t: np.ndarray, P: np.ndarray) -> np.ndarray:
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return s * (np.asarray(P, float) @ R.T) + t

log = logging.getLogger(__name__)

TRAINING_SERIES = "2000-digital-zoning"
# call 7: the allowances are measured on the 2000 map only, with data/warp as truth (Section 12 left: its truth would
# be data/warp/1921, a cycle)
ALLOWANCE_SHEETS = ("2000-digital-zoning-p08",)   # inherited: §13 rows 33, 34: to be replaced by the pooled fit
SAMPLE_FT = 10.0     # inherited: §13 row 50 (audit row 50): points every 10 ft along an inactive segment for its
                     # median distance (the spike's "finer changes no median"); no principled value named, a
                     # sensitivity check is to be reported
JOIN_LOG_PLUS_FT = 0.01      # inherited: §13 row 49 (audit row 49): added before the log of the node join's distances
SPLIT_LOG_PLUS_FT = 1.0      # inherited: §13 row 49 (audit row 49): added before the log of the retired split's
                             # distances
REAL_CHANCE = 0.5            # inherited: §13 row 37 (audit row 37): a found crossing is real at even odds or better
CODE_M = 8           # inherited: §13 row 42 (audit row 42): C, D among up to the 8 crossings nearest AB's middle
                     # (the largest m the locate step considered), so every code it could make is measured
BOOT = 200           # inherited: §13 row 43 (audit row 43): bootstrap draws for the cells' intervals
MAX_CODES = 16000    # inherited: §13 row 40 (audit row 40): codes per band at most; a band that stops on it is
                     # recorded (`stopped_on_max`)
R_BINS = 20          # inherited: §13 row 38 (audit row 38): distance cells per band
CODES_PER_BAND = 500         # inherited: §13 row 39 (audit row 39): codes per band to start with, doubled until
MEDIAN_INTERVAL_FT = 1.0     # inherited: §13 row 39: every cell's median interval is under this or the codes run
                             # out (or MAX_CODES)
MIN_CELL = 20        # inherited: §13 row 41 (audit row 41): a cell needs this many landing errors for a fit
TABLE_SEED = 0       # inherited: a seed (the spike's): which of the equally valid samples of codes and bootstrap
                     # draws the table takes; to be settled with the rest of §13 rows 38-46
EM_ROUNDS = 2000     # inherited: the approved method's stop (§13 rows 45, 46, audit rows 45, 46): the EM fits
                     # run at most 2,000 rounds and keep the last, settled or not; whether each settled, its rounds
                     # and how far its last round still moved are recorded (`EmStop`), not refused (coordinator's ruling,
                     # 2026-11-29: refusing would change the approved method; the two-group model is to be
                     # replaced). Measured: on the spike's p08 matches 14 of the table's 180 fits were still
                     # moving at it (worst 0.537 ft from settled), 5 of the last band's 20 (at most 0.021 ft)
EM_SIGMA_TOL, EM_SHARE_TOL = 1e-7, 1e-9   # inherited: the approved method's (§13 row 46): a fit has settled when a
                                          # round moves each spread by under this share and each share by under this

# the EM starts (§13 rows 45, 46, audit rows 45, 46: inherited, to be replaced with the pooled fit)
FD3_START_Q = (0.25, 0.6)            # inherited: fit_distances3's two spreads start at these quantiles of the distances
FD3_START_W = (0.4, 0.2, 0.4)        # inherited: fit_distances3's well-drawn, badly-drawn and nothing-there shares
TWO_RAYLEIGH_START_Q = (0.3, 0.9)    # inherited: fit_two_rayleigh's two spreads start at these quantiles
TWO_RAYLEIGH_START_B = 0.2           # inherited: fit_two_rayleigh's badly-drawn share starts at this


def em_stop(rounds: int, settled: bool, steps: dict) -> dict:
    """How an EM fit stopped: `settled` (its last round moved every parameter by under the tolerances), the `rounds`
    it ran, and `last_step`, each parameter's change in its last round in its own units (ft for spreads)."""
    return {"settled": bool(settled), "rounds": int(rounds), "last_step": {k: float(v) for k, v in steps.items()}}


# ---------------------------------------------------------------- today's and retired crossings

def otsu_log(x: np.ndarray, plus: float) -> float:
    """The split between two groups of positive values, Otsu on log(x + plus); returned in x's units."""
    return float(math.exp(threshold_otsu(np.log(np.asarray(x, float) + plus))) - plus)


def _lines(streets: gpd.GeoDataFrame) -> list:
    """each row's centre line (a multi-line's longest part)"""
    return [g if g.geom_type == "LineString" else max(g.geoms, key=lambda x: x.length) for g in streets.geometry]


def _active(streets: gpd.GeoDataFrame) -> np.ndarray:
    return (streets["active"].astype(str).str.lower() == "true").to_numpy()


def node_join_ft(lines) -> float:
    """Segment ends of one street node lie on top of each other; a dead end is far from any other end. The split
    between the two is measured: each end's distance to the nearest other end, Otsu on log(d + JOIN_LOG_PLUS_FT)."""
    ends = np.array([c for ln in lines for c in (ln.coords[0][:2], ln.coords[-1][:2])])
    d, _ = cKDTree(ends).query(ends, k=2)
    return otsu_log(d[:, 1], JOIN_LOG_PLUS_FT)


def inactive_medians(lines, active: np.ndarray) -> np.ndarray:
    """Each inactive segment's median distance to the nearest active street (ft), in row order: points every
    SAMPLE_FT along it (at least its two ends)."""
    act = [ln for ln, a in zip(lines, active) if a]
    tree = shapely.STRtree(act)
    inact = [ln for ln, a in zip(lines, active) if not a]
    n = [max(2, int(ln.length / SAMPLE_FT) + 1) for ln in inact]
    owner = np.repeat(np.arange(len(inact)), n)
    frac = np.concatenate([np.arange(k) / (k - 1) for k in n]) if inact else np.zeros(0)
    pts = shapely.line_interpolate_point(np.array(inact, dtype=object)[owner], frac, normalized=True)
    near = tree.nearest(pts)
    d = shapely.distance(tree.geometries[near], pts)
    starts = np.concatenate([[0], np.cumsum(n)])
    return np.array([float(np.median(d[a:b])) for a, b in zip(starts[:-1], starts[1:])])


def retired_split_ft(medians: np.ndarray) -> float:
    """Retired (inactive) segments lying on an active street are bookkeeping; the split is measured: each inactive
    segment's median distance to the nearest active street (`inactive_medians`), Otsu on log(d + SPLIT_LOG_PLUS_FT)."""
    return otsu_log(np.asarray(medians, float), SPLIT_LOG_PLUS_FT)


def build_reference(lines, active: np.ndarray, medians: np.ndarray, join_ft: float,
                    split_ft: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Crossings of street centre lines: a node (segment ends within join_ft) with 3+ segment ends. Today's: active
    ends only. Retired: a node with a kept inactive end (inactive segments lying on an active street, median
    distance `medians` under split_ft, are dropped), all its ends, kept where its count of ends differs from today's.
    Returns xy (n, 2) ft, status (n,) "today" / "retired", and the counts of inactive segments dropped and kept."""
    keep_inactive = iter(np.asarray(medians, float) >= split_ft)
    keep = [True if a else bool(next(keep_inactive)) for a in active]
    ends, kind = [], []
    for ln, a, k in zip(lines, active, keep):
        if not k or ln.length == 0:
            continue
        for at_start in (True, False):
            ends.append(ln.coords[0][:2] if at_start else ln.coords[-1][:2])
            kind.append(bool(a))
    ends = np.array(ends)
    parent = list(range(len(ends)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(ends).query_pairs(join_ft):
        parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(ends)):
        groups.setdefault(root(i), []).append(i)
    xy, status = [], []
    for idx in groups.values():
        p = ends[idx].mean(0)
        act_idx = [i for i in idx if kind[i]]
        if len(act_idx) >= 3:
            xy.append(p), status.append("today")
        if len(act_idx) < len(idx) and len(idx) >= 3:
            xy.append(p), status.append("retired")
    counts = {"inactive_dropped": int(sum(1 for a, k in zip(active, keep) if not a and not k)),
              "inactive_kept": int(sum(1 for a, k in zip(active, keep) if not a and k))}
    return np.array(xy, np.float64).reshape(-1, 2), np.array(status), counts


def build_city(streets: gpd.GeoDataFrame) -> tuple[City, float, float]:
    """Today's map as the placement reads it (`streets`: `data/ref/streets.parquet`): today's and retired crossings
    with the active centre lines, and the node join and retired split they were built with (ft)."""
    lines = _lines(streets)
    active = _active(streets)
    join_ft = node_join_ft(lines)
    medians = inactive_medians(lines, active)
    split_ft = retired_split_ft(medians)
    xy, status, _ = build_reference(lines, active, medians, join_ft, split_ft)
    centre = [np.asarray(g.coords)[:, :2] for g, a in zip(lines, active) if a]
    return City(xy=xy, status=status, lines=centre), join_ft, split_ft


# ---------------------------------------------------------------- the distance fits

def fit_distances3(d: np.ndarray, rho: np.ndarray, iters: int = EM_ROUNDS) -> dict:
    """EM: d = distance from a found crossing to the nearest map crossing. Real crossings in two groups (drawn well:
    Rayleigh(core); drawn badly: Rayleigh(broad)) besides "nothing there" (the nearest-neighbour distance of a random
    point among crossings at density rho, 2 pi rho d exp(-pi rho d^2)). Returns the spreads, the extra share, the
    badly drawn share of the real ones, each point's chance of being real (either group), and `stop` (`em_stop`:
    the fit keeps its last round, settled or not)."""
    d, rho = np.asarray(d, float), np.asarray(rho, float)
    ray = lambda s: d / s ** 2 * np.exp(-d ** 2 / (2 * s ** 2))
    bg = 2 * math.pi * rho * d * np.exp(-math.pi * rho * d ** 2)
    s1, s2 = float(np.quantile(d, FD3_START_Q[0])), float(np.quantile(d, FD3_START_Q[1]))
    w = np.array(FD3_START_W)
    done, rounds, steps = False, 0, {}
    for rounds in range(1, iters + 1):
        f = np.stack([w[0] * ray(s1), w[1] * ray(s2), w[2] * bg])
        r = f / np.maximum(f.sum(0), 1e-300)
        w_new = r.mean(1)
        s1_new = math.sqrt((r[0] * d ** 2).sum() / (2 * r[0].sum()))
        s2_new = math.sqrt((r[1] * d ** 2).sum() / (2 * r[1].sum()))
        done = (abs(s1_new - s1) < EM_SIGMA_TOL * s1 and abs(s2_new - s2) < EM_SIGMA_TOL * s2
                and np.abs(w_new - w).max() < EM_SHARE_TOL)
        steps = {"s1_ft": abs(s1_new - s1), "s2_ft": abs(s2_new - s2), "shares": float(np.abs(w_new - w).max())}
        s1, s2, w = s1_new, s2_new, w_new
        if done:
            break
    if s1 > s2:
        s1, s2, w, r = s2, s1, w[[1, 0, 2]], r[[1, 0, 2]]
    return {"core": s1, "broad": s2, "extra": float(w[2]), "broad_share_of_real": float(w[1] / (w[0] + w[1])),
            "real": r[0] + r[1], "stop": em_stop(rounds, done, steps)}


def fit_two_rayleigh(d: np.ndarray, iters: int = EM_ROUNDS) -> dict:
    """EM: errors from two groups, drawn well (Rayleigh core) and badly (Rayleigh broad). Also `stop` (`em_stop`: the
    fit keeps its last round, settled or not)."""
    d = np.asarray(d, float)
    s1, s2 = float(np.quantile(d, TWO_RAYLEIGH_START_Q[0])), float(np.quantile(d, TWO_RAYLEIGH_START_Q[1]))
    b = TWO_RAYLEIGH_START_B
    done, rounds, steps = False, 0, {}
    for rounds in range(1, iters + 1):
        f1 = (1 - b) * d / s1 ** 2 * np.exp(-d ** 2 / (2 * s1 ** 2))
        f2 = b * d / s2 ** 2 * np.exp(-d ** 2 / (2 * s2 ** 2))
        r = f2 / np.maximum(f1 + f2, 1e-300)
        b_new = float(r.mean())
        s1_new = math.sqrt(((1 - r) * d ** 2).sum() / (2 * max((1 - r).sum(), 1e-12)))
        s2_new = math.sqrt((r * d ** 2).sum() / (2 * max(r.sum(), 1e-12)))
        done = (abs(s1_new - s1) < EM_SIGMA_TOL * s1 and abs(s2_new - s2) < EM_SIGMA_TOL * s2
                and abs(b_new - b) < EM_SHARE_TOL)
        steps = {"s1_ft": abs(s1_new - s1), "s2_ft": abs(s2_new - s2), "share": abs(b_new - b)}
        s1, s2, b = s1_new, s2_new, b_new
        if done:
            break
    if s1 > s2:
        s1, s2, b = s2, s1, 1 - b
    return {"core": s1, "broad": s2, "broad_share": b, "stop": em_stop(rounds, done, steps)}


# ---------------------------------------------------------------- real matches on a training sheet

def real_matches(c: Crossings, truth: SheetTransform, city: City) -> dict:
    """The sheet's crossings `c`, placed by `truth` only to say which map crossing each one is; the real ones (drawn
    well or badly: `fit_distances3`'s real chance over REAL_CHANCE), one to one (a map crossing keeps its nearest
    found crossing). The background density is today's crossings per sq ft inside the found crossings' hull.
    P: scan px, y up (`Crossings.scan_xy`). W: their map crossings (ft). idx: the kept crossings' rows of `c`."""
    page = np.asarray(c.xy, float)
    Wp = truth.to_world(page)
    today = city.xy[city.status == "today"]
    hull = ConvexHull(Wp)
    inside = (hull.equations[:, :2] @ today.T + hull.equations[:, 2:3] <= 0).all(0)
    rho = float(inside.sum() / hull.volume)
    d, j = city.tree.query(Wp)
    fd = fit_distances3(d, np.full(len(d), rho))
    real = np.flatnonzero(fd["real"] > REAL_CHANCE)
    keep: dict[int, int] = {}
    for i in real[np.argsort(d[real])]:
        keep.setdefault(int(j[i]), int(i))                 # one to one: the nearest found crossing wins
    idx = np.array(sorted(keep.values()), np.int64)
    return {"P": c.scan_xy[idx], "W": city.xy[j[idx]], "idx": idx, "found": int(len(d)), "rho": rho,
            "fd": {k: v for k, v in fd.items() if k not in ("real", "stop")}, "fd_stop": fd["stop"]}


# ---------------------------------------------------------------- the allowance table

def band_codes(W: np.ndarray, lo: float, hi: float, m: int | None = None) -> np.ndarray:
    """Every code (A, B, C, D) of the locate step's rule in one band: A, B with lo <= |AB| < hi, C, D two of the up to
    m (default CODE_M) crossings nearest AB's middle inside AB's circle. Unordered (the similarity fit does not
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


def allowance_table(P: np.ndarray, W: np.ndarray, bands_ft, r_bins: int = R_BINS, codes_per_band: int = CODES_PER_BAND,
                    rng=None, log=None, adaptive: bool = True) -> dict:
    """Per band of code size: codes of real crossings; the sheet placed from each code's 4 crossings (similarity,
    scan -> map); every other real crossing's landing error |pred - W| by its distance r from the code's centre.
    Per r bin (quantiles of r): count, median, 90th and 99th percentiles with bootstrap 95% intervals over codes
    (errors from one code share its fit), and the two-group Rayleigh fit. `codes_per_band` doubles until every
    cell's median interval is under MEDIAN_INTERVAL_FT or the band's codes (or MAX_CODES) run out; each band records
    its kept pass's `widest_median_interval_ft` beside the spike's `stopped_on_max` (which is True whenever the
    codes stopped at MAX_CODES short of the band's, even when that pass met the interval). The bands are sampled in
    turn from one `rng` (default seeded TABLE_SEED). Returns {"bands": [...], "em_stops": [each fit's `em_stop`,
    with its band and cell]}."""
    rng = rng or np.random.default_rng(TABLE_SEED)
    bands, stops = [], []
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
                s, th, t = similarity(P[q], W[q])
                others = np.setdiff1d(np.arange(len(P)), q)
                e = np.hypot(*(apply(s, th, t, P[others]) - W[others]).T)
                r = np.hypot(*(W[others] - W[q].mean(0)).T)
                errs.append(e), rs.append(r), owner.append(np.full(len(e), ci))
            e, r, ow = np.concatenate(errs), np.concatenate(rs), np.concatenate(owner)
            edges = np.quantile(r, np.linspace(0, 1, r_bins + 1))
            cells, cell_errors = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                m = (r >= a) & (r < b)
                em, om = e[m], ow[m]
                if len(em) < MIN_CELL:
                    cells.append({"r_lo": float(a), "r_hi": float(b), "n": int(len(em))})
                    continue
                cell_errors.append((len(cells), em))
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
                              "q90_hi": float(np.percentile(bs[:, 1], 97.5)), "q99": float(np.percentile(em, 99))})
            widths = [c["median_hi"] - c["median_lo"] for c in cells if "median" in c]
            done = (not adaptive) or (widths and max(widths) < MEDIAN_INTERVAL_FT) or n >= min(len(allc), MAX_CODES)
            if log:
                log(f"band {lo:.0f}-{hi:.0f} ft: {n} of {len(allc)} codes, widest median interval "
                    f"{max(widths) if widths else float('nan'):.2f} ft")
            if done:
                break
            n = min(2 * n, len(allc), MAX_CODES)
        # the two-group fit of the kept pass's cells only (the stopping rule reads the bootstrap intervals, not the
        # fit, and the fit draws nothing from rng: the same cells as fitting every pass)
        for k, em in cell_errors:
            fit = fit_two_rayleigh(em)
            stops.append({"band": len(bands), "cell": k, **fit.pop("stop")})
            cells[k].update(fit)
        bands.append({"lo": lo, "hi": hi, "codes": int(n), "codes_available": int(len(allc)),
                      "stopped_on_max": bool(n >= MAX_CODES and n < len(allc)),
                      "widest_median_interval_ft": float(max(widths)) if widths else None, "cells": cells})
    return {"bands": bands, "em_stops": stops}


def bands_for(W: np.ndarray, today: np.ndarray) -> list:
    """Code sizes (§13 row 44, audit row 44: inherited): from 2x today's median crossing spacing, in sqrt(2) steps,
    while the band's low end is under half the sheet's real crossings' extent (codes larger than that do not fit on
    the sheet)."""
    s0 = float(np.median(cKDTree(today).query(today, k=2)[0][:, 1]))
    ext = float(np.hypot(*(W.max(0) - W.min(0))))
    out, lo = [], 2 * s0
    while lo < ext / 2:
        out.append((lo, lo * math.sqrt(2)))
        lo *= math.sqrt(2)
    return out


def _truth(series: str, sheet: str) -> tuple[SheetTransform, Path]:
    """today's placement of the sheet with its correction (`data/warp/<series>/<sheet>/`), and its folder"""
    folder = config.DATA_DIR / "warp" / series / sheet
    warpkind.refuse_stitched(folder, "the reference's allowances (their truth)")
    truth = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder)
    if truth.correction is None:
        raise ValueError(f"{series}/{sheet}: data/warp's placement has no correction; the allowances are measured "
                         f"against the warped placement (run `sfzmaps build warp-{series}`)")
    return truth, folder


def measure_allowances(city: City | None = None, streets_root: Path | None = None) -> tuple[Allowances, dict]:
    """The allowances, measured on ALLOWANCE_SHEETS of TRAINING_SERIES: the crossings from `streets_root` (default
    `data/streets`), today's placement (`data/warp/<series>/<sheet>/transform.json` with its correction) as the
    truth, today's crossings `city` (built from `data/ref/streets.parquet` when None). Returns the `Allowances` and
    the record `placeref.save_allowances` writes beside them (`truth` relative to `config.DATA_DIR`, `found`,
    `real`, `fd`; how the EM fits stopped, `fd_stop` and `em_stops` per cell; and `band_edges_ft`, every code size
    `bands_for` gives). The table measures and holds only the last of those bands, the one every reader takes
    (`placeref.cells_vec`, `Allowances.tol`), from its own rng seeded TABLE_SEED."""
    if len(ALLOWANCE_SHEETS) != 1:
        raise ValueError(f"measure_allowances measures one sheet; ALLOWANCE_SHEETS holds {len(ALLOWANCE_SHEETS)} "
                         "(pooling several sheets is Phase 4's fit, design §13 rows 33, 34)")
    sheet = ALLOWANCE_SHEETS[0]
    sid = f"{TRAINING_SERIES}/{sheet}"
    if city is None:
        city = build_city(gpd.read_parquet(config.REF_DIR / "streets.parquet"))[0]
    root = Path(streets_root) if streets_root is not None else config.DATA_DIR / "streets"
    path = crossings.path(root, TRAINING_SERIES, sheet)
    if not path.exists():
        raise FileNotFoundError(f"{sid}: no street crossings at {path}: run `sfzmaps build streets-{TRAINING_SERIES}`")
    c = crossings.load(path)
    truth, folder = _truth(TRAINING_SERIES, sheet)
    rm = real_matches(c, truth, city)
    today = city.xy[city.status == "today"]
    bands = bands_for(rm["W"], today)
    if not bands:
        raise ValueError(f"{sid}: its {len(rm['P'])} real crossings span too little for a code band (bands_for)")
    log.info("%s: %d real crossings of %d; the last of %d bands", sid, len(rm["P"]), rm["found"], len(bands))
    table = allowance_table(rm["P"], rm["W"], bands[-1:], rng=np.random.default_rng(TABLE_SEED),
                            log=lambda msg: log.info("%s %s", sid, msg))
    allow = Allowances(table={"bands": table["bands"]}, extra=float(rm["fd"]["extra"]), training=(sid,))
    record = {"truth": folder.relative_to(config.DATA_DIR).as_posix(), "found": rm["found"], "real": int(len(rm["P"])),
              "fd": {k: float(v) for k, v in rm["fd"].items()}, "fd_stop": rm["fd_stop"],
              "band_edges_ft": [[float(a), float(b)] for a, b in bands],
              "em_stops": [{k: v for k, v in s.items() if k != "band"} for s in table["em_stops"]]}
    return allow, record


# ---------------------------------------------------------------- today's corrections: their stretch and shear

def _grid_nodes(corr: Correction) -> np.ndarray:
    """the correction grid's nodes (page px), row-major"""
    gh, gw = corr.grid.shape[1:]
    cols, rows = np.meshgrid(np.arange(gw), np.arange(gh))
    return np.c_[corr.origin[0] + cols.ravel() * corr.spacing, corr.origin[1] + rows.ravel() * corr.spacing]


def correction_jacobians(corr: Correction, keep: np.ndarray) -> np.ndarray:
    """(n, 2, 2): the Jacobian I + du/dp of today's correction (the uncorrected placement's page px p goes to the
    corrected px p + u(p), `SheetTransform.to_pixel`) at the grid's nodes on kept paper, from the grid's own
    differences over its spacing (central inside the grid, one-sided at its edge: exact for an affine u).  Row k is
    the k-th page coordinate (x, y), column l the derivative along page x or y."""
    g = np.asarray(corr.grid, float)
    dux_dy, dux_dx = np.gradient(g[0], corr.spacing)
    duy_dy, duy_dx = np.gradient(g[1], corr.spacing)
    on = inputs.on_map(keep, _grid_nodes(corr))
    J = np.empty((int(on.sum()), 2, 2))
    J[:, 0, 0] = 1.0 + dux_dx.ravel()[on]
    J[:, 0, 1] = dux_dy.ravel()[on]
    J[:, 1, 0] = duy_dx.ravel()[on]
    J[:, 1, 1] = 1.0 + duy_dy.ravel()[on]
    return J


def stretch_spread(jacobians: list[np.ndarray]) -> dict:
    """How much the corrections stretch and shear, as `probabilistic.probabilistic_inputs` measures `tau_j`: per
    sheet, each Jacobian against the sheet's median Jacobian (elementwise), K = J median(J)^-1 - I; the rms of K's
    entries, pooled over the sheets (and per sheet).  An affine correction has one Jacobian: 0."""
    sq, n, per = 0.0, 0, []
    for J in jacobians:
        if not len(J):
            per.append(None)
            continue
        K = J @ np.linalg.inv(np.median(J, axis=0)) - np.eye(2)
        sq += float((K ** 2).sum())
        n += K.size
        per.append(float(np.sqrt(np.mean(K ** 2))))
    return {"value": float(np.sqrt(sq / n)) if n else float("nan"), "per_sheet": per,
            "nodes": int(sum(len(J) for J in jacobians))}


def stretch_sheets(series: str = TRAINING_SERIES) -> list[str]:
    """The series' sheets with today's placement and its correction (`data/warp/<series>/<sheet>/transform.json`,
    `correction.npz`) and a frame cut, less the duplicate scans, sorted."""
    root = config.DATA_DIR / "warp" / series
    dup = inputs.duplicate_scans(series)
    if not root.is_dir():
        return []
    out = sorted(d.name for d in root.iterdir()
                 if d.is_dir() and d.name not in dup and (d / "transform.json").exists()
                 and (d / "correction.npz").exists()
                 and (config.DATA_DIR / "frame" / series / d.name / "outside.png").exists())
    for s in out:
        warpkind.refuse_stitched(root / s, "the reference's stretch spread")
    return out


def measure_stretch() -> dict:
    """The warp's stretch spread (design §11), measured as M0 measured it on every sheet of TRAINING_SERIES
    (`stretch_sheets`): today's correction's Jacobians on kept paper, about each sheet's median, pooled. Returns
    the record `placeref.save_stretch` writes."""
    series = TRAINING_SERIES
    sheets = stretch_sheets(series)
    if not sheets:
        raise ValueError(f"no sheet of {series} has today's placement, its correction and a frame cut "
                         f"(data/warp/{series}, data/frame/{series})")
    jac = [correction_jacobians(Correction.load(config.DATA_DIR / "warp" / series / s / "correction.npz"),
                                inputs.frame_cut(series, s)) for s in sheets]
    st = stretch_spread(jac)
    if not st["nodes"]:
        raise ValueError(f"{series}: no correction grid node lies on kept paper; no stretch spread is measured")
    return {"stretch_spread": st["value"], "nodes": st["nodes"], "per_sheet": dict(zip(sheets, st["per_sheet"])),
            "source": f"data/warp/{series}/<sheet>/correction.npz of {', '.join(sheets)}: today's correction alone, "
                      "its Jacobian I + du/dp at the correction grid's nodes on kept paper (data/frame's cut), from "
                      "the grid's own differences over its spacing; per sheet K = J median(J)^-1 - I; the rms of K's "
                      "entries pooled over the sheets' nodes (per_sheet: each sheet's own rms). As M0's "
                      "stretch_spread (place.reference.stretch_spread)."}


# ---------------------------------------------------------------- the stage

def write_reference(root: Path = placeref.ROOT, streets_root: Path | None = None) -> None:
    """Stage `place-reference`: today's crossings, the allowances and the stretch spread, measured, then written to
    `root` (default `data/placeref`; `placeref`'s formats), the crossings read from `streets_root` (default
    `data/streets`). Everything is measured before anything is written."""
    city, join_ft, split_ft = build_city(gpd.read_parquet(config.REF_DIR / "streets.parquet"))
    log.info("today's crossings: %d (%d today), node join %.4f ft, retired split %.4f ft", len(city.xy),
             int((city.status == "today").sum()), join_ft, split_ft)
    allow, record = measure_allowances(city, streets_root)
    stretch = measure_stretch()
    log.info("allowances: extra %.4f on %s; stretch spread %.6f over %d nodes", allow.extra, allow.training,
             stretch["stretch_spread"], stretch["nodes"])
    placeref.save_city(root, city, join_ft, split_ft)
    placeref.save_allowances(root, allow, record)
    placeref.save_stretch(root, stretch)
