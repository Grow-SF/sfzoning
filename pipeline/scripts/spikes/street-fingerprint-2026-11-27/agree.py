"""SPIKE (2026-11-27): pick each sheet's candidate so the sheets of a series tile the city.

Step 3 scores every candidate placement of a sheet against today's streets and keeps the best.  A sheet's best score
can sit on ground a neighbour already covers, or at a scale no other sheet of the series shares.  This file turns that
into one pick per sheet, from three measured things, each a probability or a count of ground:
  evidence   sqrt(2 x step 3 score) for the candidate
  new share  the part of the candidate's kept area (carried to the map in feet) that no other sheet's pick covers
  scale      how likely the candidate's ground G (the feet its kept area's short side covers) is the series' G: the
             other sheets' picks give a Gaussian for log G, and a flat share (EM) covers the sheets that disagree
value = evidence x new share x scale weight; each sheet takes its best candidate, the others held at their picks, and
the loop repeats until no pick changes.  Pure functions: nothing here reads or writes a file.
"""
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio.features
import shapely
import shapely.geometry

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402,F401  (puts the earlier spike's folder on the path)
import geom  # noqa: E402

SIMPLIFY_PX = 2.0          # engineering: outline wiggle below this is dropped (area changes < 0.1%)
MAX_PASSES = 50            # engineering: stops a pick loop that never settles (1921 settles in 2)
EM_ROUNDS, EM_TOL = 200, 1e-9   # engineering: stop for the EM of the scale mixture's share


@dataclass
class Cand:
    evidence: float            # sqrt(2 x step 3 score)
    foot: shapely.Geometry     # the kept area on the map (ft), carried by the candidate's similarity
    log_g: float               # log of the ground (ft) the kept area's short side covers under this candidate


def evidence(score: float) -> float:
    return math.sqrt(2.0 * score)


def kept_outline(mask: np.ndarray) -> shapely.Geometry:
    """The kept area (mask True) as a polygon in page pixels (x, row)."""
    if not mask.any():
        raise ValueError("kept_outline: the frame cut keeps nothing of this page")
    m = mask.astype(np.uint8)
    polys = [shapely.geometry.shape(g) for g, v in rasterio.features.shapes(m, mask=mask) if v == 1]
    return shapely.union_all(polys).simplify(SIMPLIFY_PX)


def short_side_px(kept: shapely.Geometry) -> float:
    # GEOS divides by a zero run when an edge is axis-aligned (every pixel outline has them), which numpy reports as a
    # RuntimeWarning; the rectangle it returns is right, so only that report is silenced
    with np.errstate(divide="ignore", invalid="ignore"):
        rect = shapely.minimum_rotated_rectangle(kept)
    xy = np.asarray(rect.exterior.coords)
    sides = np.hypot(*np.diff(xy, axis=0).T)[:2]
    return float(sides.min())


def footprint(kept: shapely.Geometry, pl: tuple) -> shapely.Geometry:
    """The kept area on the map in feet; the scan has y up, the page rows go down."""
    s, th, t = pl
    return shapely.transform(kept, lambda xy: geom.apply(s, th, t, xy * [1, -1]))


def new_share(foot: shapely.Geometry, others: list) -> float:
    if not math.isfinite(foot.area):
        raise ValueError(f"new_share: the footprint's area is not finite ({foot.area}); "
                         "a NaN would pass min() as a full share")
    if foot.area == 0:
        return 0.0
    # the part left after taking the others away, so the share is an area over an area: never negative, which
    # "1 - covered / area" was when floating point made the covered part a hair larger than the footprint
    left = foot.difference(shapely.union_all(others)).area if others else foot.area
    if not math.isfinite(left):
        raise ValueError(f"new_share: the uncovered area is not finite ({left}); "
                         "a NaN would pass min() as a full share")
    return min(1.0, left / foot.area)


def _log_scale_fit(cands: dict, pick: dict) -> tuple:
    for s, cs in cands.items():
        for k, c in enumerate(cs):
            if not math.isfinite(c.log_g):
                raise ValueError(f"_log_scale_fit: sheet {s} candidate {k + 1} has a ground G that is not finite "
                                 f"(log G = {c.log_g}); its scale cannot be compared")
    logs = [c.log_g for cs in cands.values() for c in cs]
    span = max(logs) - min(logs)
    if span == 0:
        return {s: [0.0] * len(cs) for s, cs in cands.items()}, 0.5
    log_u = math.log(1.0 / span)
    log_g = {}
    for s in cands:
        v = [cands[t][pick[t]].log_g for t in cands if t != s]
        sd = float(np.std(v, ddof=1)) if len(v) >= 2 else 0.0
        if len(v) < 2 or sd == 0:
            continue                                      # no scale evidence for this sheet
        mu = float(np.mean(v))
        log_g[s] = [-0.5 * ((c.log_g - mu) / sd) ** 2 - math.log(sd) - 0.5 * math.log(2 * math.pi)
                    for c in cands[s]]
    pi = 0.5

    def resp(pi):
        with np.errstate(divide="ignore"):
            lp, lq = math.log(pi) if pi > 0 else -math.inf, math.log(1 - pi) if pi < 1 else -math.inf
        out = {}
        for s, lg in log_g.items():
            a = lp + np.array(lg)
            out[s] = a - np.logaddexp(a, lq + log_u)
        return out

    for _ in range(EM_ROUNDS):
        r = resp(pi)
        if not r:
            break
        new = float(np.mean(np.exp(np.concatenate(list(r.values())))))
        done = abs(new - pi) < EM_TOL
        pi = new
        if done:
            break
    # reached by test_scale_fit_refuses_a_series_share_of_exactly_one (pi = 1.0 exactly)
    if log_g and not 0.0 < pi < 1.0:
        raise RuntimeError(f"_log_scale_fit: the fitted series share pi is {pi}, not strictly between 0 and 1: one "
                           "side of the scale mixture explains every candidate alone (seen when other sheets' picks "
                           "share one G to the last bit, as the same input placed twice would)")
    r = resp(pi)
    return {s: [float(x) for x in r[s]] if s in r else [0.0] * len(cs) for s, cs in cands.items()}, pi


def scale_fit(cands: dict, pick: dict) -> tuple:
    log_w, pi = _log_scale_fit(cands, pick)
    return {s: [math.exp(x) for x in v] for s, v in log_w.items()}, pi


def _sheet_values(cands, pick, s, log_w):
    """(log values, new shares) of every candidate of sheet s against the other sheets' current picks."""
    others = [cands[t][pick[t]].foot for t in cands if t != s]
    shares = [new_share(c.foot, others) for c in cands[s]]
    with np.errstate(divide="ignore"):
        values = [float(np.log(c.evidence) + np.log(sh) + lw) for c, sh, lw in zip(cands[s], shares, log_w[s])]
    return values, shares


def pick_sheets(cands: dict, start: dict | None = None) -> tuple:
    pick = dict(start) if start else {s: 0 for s in cands}    # 0 = step 3's own pick
    for passes in range(1, MAX_PASSES + 1):
        log_w, pi = _log_scale_fit(cands, pick)
        changed = False
        for s in sorted(cands):
            v, _ = _sheet_values(cands, pick, s, log_w)
            if all(x == -math.inf for x in v):
                continue
            best = int(np.argmax(v))
            if best != pick[s]:
                pick[s], changed = best, True
        if not changed:
            return pick, passes, _info(cands, pick, log_w, pi)
    return pick, None, _info(cands, pick, *_log_scale_fit(cands, pick))


def _info(cands, pick, log_w, pi):
    both = {s: _sheet_values(cands, pick, s, log_w) for s in cands}
    return {"w": {s: [math.exp(x) for x in v] for s, v in log_w.items()}, "pi": pi,
            "log_values": {s: v for s, (v, _) in both.items()}, "shares": {s: sh for s, (_, sh) in both.items()}}
