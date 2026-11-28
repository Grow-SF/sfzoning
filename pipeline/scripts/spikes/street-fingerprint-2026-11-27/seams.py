"""SPIKE (2026-11-27): crossings that two overlapping sheets both drew become tie points, so the sheets agree.

Two sheets of a series that overlap each print the same streets.  Where both drew a crossing, the print decides where
that crossing goes: the pair is found by the same eigenvector match step 3 uses (eigen.match), run between the two
sheets' crossings on the map, and the crossing is pulled to one shared spot.  Today's crossing enters only as one
weighted estimate among the two sheets' own, never as an override.  Each estimate carries a spread (the allowance
table's core at the distance from the sheet's nearest control point, or at zero for a crossing step 3 already
matched), and the target is their 1 / spread^2 weighted mean (on 1921 the two spreads are nearly always equal, so
the target is the midpoint; the control points stay put through the TPS fit, not the weights).  A sheet then gets one new control point per tied crossing and is refit.  Pure functions:
nothing here reads or writes a file.
"""
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import eigen  # noqa: E402
from sfzmaps import config  # noqa: E402
from sfzmaps.transform import GCP, SheetTransform  # noqa: E402


@dataclass
class Sheet:
    page: np.ndarray           # (n, 2) scan crossings, page px (x, row)
    T: SheetTransform          # its Part 1 placement
    foot: shapely.Geometry     # its kept area on the map (ft), Part 1's footprint
    today: dict[int, int]      # scan crossing -> index into today_xy of today's crossing it matched (step 3's pairs)
    ft_per_px: float


@dataclass
class Tie:
    a: str
    i: int
    b: str
    j: int
    kind: str                  # "same today" | "different today" | "one today" | "neither"
    target: np.ndarray         # (2,) world ft


def shared_crossings(Wa: np.ndarray, Wb: np.ndarray, overlap: shapely.Geometry, cvec) -> list[tuple[int, int]]:
    """(i, j) indices into Wa, Wb: the crossings inside `overlap` that eigen.match pairs with the identity placement."""
    ia = np.flatnonzero(shapely.contains_xy(overlap, Wa[:, 0], Wa[:, 1]))
    ib = np.flatnonzero(shapely.contains_xy(overlap, Wb[:, 0], Wb[:, 1]))
    if len(ia) < 2 or len(ib) < 2:
        return []
    res = eigen.match(Wa[ia], (1.0, 0.0, np.zeros(2)), Wb[ib], cKDTree(Wb[ib]), cvec)
    return [(int(ia[i]), int(ib[j])) for i, j in res["pairs"]]


def spread_at(sheet: Sheet, i: int, cvec) -> float:
    """core(r) at r = ft from crossing i to the sheet's nearest control point."""
    if not sheet.T.gcps:
        raise ValueError("spread_at: the sheet has no control points, so there is no nearest one to measure from")
    cp = np.array([[g.px, g.py] for g in sheet.T.gcps])
    r = float(np.min(np.hypot(*(cp - sheet.page[i]).T))) * sheet.ft_per_px
    return float(cvec(np.array([r]))[0][0])


def ties(sheets: dict[str, Sheet], today_xy: np.ndarray, cvec) -> list[Tie]:
    core0 = float(cvec(np.zeros(1))[0][0])
    out: list[Tie] = []
    names = sorted(sheets)
    W = {k: sheets[k].T.to_world(sheets[k].page) for k in names}
    for x, a in enumerate(names):
        for b in names[x + 1:]:
            overlap = sheets[a].foot.intersection(sheets[b].foot)
            if overlap.area <= 0:
                continue
            for i, j in shared_crossings(W[a], W[b], overlap, cvec):
                ta, tb = sheets[a].today.get(i), sheets[b].today.get(j)
                if ta is not None and tb is not None:
                    kind = "same today" if ta == tb else "different today"
                else:
                    kind = "one today" if (ta is not None or tb is not None) else "neither"
                est = []
                for k, n, t in ((a, i, ta), (b, j, tb)):
                    if t is not None:
                        est.append((today_xy[t], core0))
                    else:
                        est.append((W[k][n], spread_at(sheets[k], n, cvec)))
                w = np.array([1.0 / s ** 2 for _, s in est])
                target = (w[:, None] * np.array([p for p, _ in est])).sum(0) / w.sum()
                out.append(Tie(a, i, b, j, kind, target))
    return out


def with_ties(sheets: dict[str, Sheet], ties: list[Tie]) -> dict[str, SheetTransform]:
    """Each sheet refit with one new control point per tied crossing it does not already have a today match for."""
    got: dict[str, dict[int, list[np.ndarray]]] = {k: defaultdict(list) for k in sheets}
    for t in ties:
        for k, n in ((t.a, t.i), (t.b, t.j)):
            if k in sheets and n not in sheets[k].today:
                got[k][n].append(t.target)
    out = {}
    for k, s in sheets.items():
        new = [GCP(*s.page[n], *np.mean(tg, axis=0), "auto") for n, tg in got[k].items()]
        out[k] = SheetTransform(list(s.T.gcps) + new, config.TPS_SMOOTHING) if new else s.T
    return out


def apart(T: dict[str, SheetTransform], sheets: dict[str, Sheet], ties: list[Tie]) -> np.ndarray:
    """Per tie: ft between T[a] of a's crossing i and T[b] of b's crossing j."""
    return np.array([float(np.hypot(*(T[t.a].to_world(sheets[t.a].page[[t.i]])
                                      - T[t.b].to_world(sheets[t.b].page[[t.j]]))[0])) for t in ties])
