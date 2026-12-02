"""The overlaps of a series' sheets and the crossings two overlapping sheets both drew, paired from each sheet's rough
start only: the ties the joint stitch (`stitch.fit_joint`) fits the sheets to each other by.

Each sheet's crossings (page px) are carried to feet by its rough start (turn, scale, shift: `rough.known_starts`),
its kept paper (the frame cut's outline, `rough.kept_outline`) likewise.  Inside the overlap of two such footprints (a
seam) the crossings are paired by the seam's own likelihood (`seam.pair_seam`): how one sheet sits on the other
(offset, turn, scale and the share of crossings with a partner), fitted from each sheet's side with the allowance
table's spreads (`Allowances.cvec`), then each crossing tied to its most probable partner when the two sides agree.
There is no window: a seam whose rough starts disagree by more than the old matcher's reach keeps its ties.  The
search reaches one block, the smaller of the two sheets' own crossing spacings (each sheet's median distance to its
nearest crossing under its rough start).  Each tie carries its disc (see `seam`: the smaller of its acceptance radius
and the other sheet's crossing spacing), the area the joint fit's chance term spreads a tie that is not the same spot
over.  Every seam's facts (its status, both sides' fits, its tie count, which limit set its discs) are kept for the
record (`seam_rows`); a seam with no ties is logged.  Today's map enters only through the rough starts, which say
which sheets neighbour and roughly where; nothing here reads today's crossings.  Pure functions apart from the log.

The pairing replaced the rough start's matcher (`fingerprint.match`, its 4-broad window) on 2026-11-30
(docs/superpowers/specs/2026-11-30-seam-pairing-design.md).
"""
import logging
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

from sfzmaps.place import seam
from sfzmaps.place.similarity import Similarity

log = logging.getLogger(__name__)


@dataclass
class SheetIn:
    sid: str
    page_xy: np.ndarray          # (n, 2) crossings, page px (x, row)
    stiff: Similarity            # the rough start, page px -> ft
    shape: tuple[int, int]       # the frame cut's (h, w)
    kept: shapely.Geometry       # kept paper outline, page px (x, row)

    @property
    def ft_per_px(self) -> float:
        return self.stiff.scale_ft_per_px

    def foot(self, to_ft) -> shapely.Geometry:
        """the kept paper carried by to_ft (page px (n, 2) -> ft (n, 2)), its rings closed (`carry`)"""
        return carry(self.kept, to_ft)


def _ring_spans(geom: shapely.Geometry) -> list[tuple[int, int]]:
    """(first, last) row of each closed ring in `geom`'s coordinates (`shapely.get_coordinates` order: part by part, a
    polygon's exterior then its holes); a line or point takes its rows and gives no span"""
    spans, at = [], 0
    for part in shapely.get_parts(geom):
        rings = [part.exterior, *part.interiors] if part.geom_type == "Polygon" else [part]
        for r in rings:
            n = int(shapely.get_num_coordinates(r))
            if r.geom_type == "LinearRing" and n:
                spans.append((at, at + n - 1))
            at += n
    return spans


def carry(geom: shapely.Geometry, to_ft) -> shapely.Geometry:
    """`geom` carried by `to_ft` ((n, 2) -> (n, 2)), in one call as `shapely.transform` does, then each closed ring's
    last point set to its first point's image (the two are one point).  A map evaluated as an array operation need not
    give two equal rows equal results (numpy's `@` on 1929 p12: a hole's first and last points came out 4.7e-10 ft
    apart), and GEOS refuses a ring that does not close; every other point is as `to_ft` gives it."""
    spans = _ring_spans(geom)

    def closed(xy: np.ndarray) -> np.ndarray:
        w = np.array(to_ft(xy), float)
        for a, b in spans:
            w[b] = w[a]
        return w
    return shapely.transform(geom, closed)


@dataclass
class Tie:
    """One crossing both sheets drew: a's crossing i and b's crossing j, each the other's most probable partner under
    their seam's two fits.  `disc_ft` is the tie's disc (`seam`): the smaller of the radius inside which this partner
    beats "no partner" (from either side) and the other sheet's crossing spacing in the overlap; symmetric in a, b."""
    a: str
    i: int
    b: str
    j: int                       # a < b; i, j index SheetIn.page_xy
    pa: np.ndarray               # (2,) page px (x, row)
    pb: np.ndarray               # (2,) page px (x, row)
    disc_ft: float               # the tie's disc (see above), ft


@dataclass
class SeamRecord:
    """One overlap: its sheets (a < b), its ties and its facts (`seam.SeamResult.as_dict`)."""
    a: str
    b: str
    ties: list[Tie]
    record: dict


def overlaps(sheets: dict[str, SheetIn]) -> list[tuple[str, str, shapely.Geometry]]:
    """(a, b, overlap in ft) for every pair whose rough footprints overlap with area > 0; a < b"""
    names = list(sheets)
    foot = {k: sheets[k].foot(sheets[k].stiff.to_world) for k in names}
    out = []
    for x, p in enumerate(names):
        for q in names[x + 1:]:
            a, b = sorted((p, q))
            ov = foot[a].intersection(foot[b])
            if ov.area > 0:
                out.append((a, b, ov))
    return out


def _block_ft(W: np.ndarray) -> float | None:
    """a sheet's own crossing spacing: the median distance from each crossing to its nearest other one (ft); None
    with fewer than two crossings"""
    if len(W) < 2:
        return None
    d, _ = cKDTree(W).query(W, k=2)
    return float(np.median(d[:, 1]))


def pair_seams(sheets: dict[str, SheetIn], cvec) -> list[SeamRecord]:
    """every overlap's seam (`seam.pair_seam` on the crossings inside the overlap, searched over one block: the
    smaller of the two sheets' own crossing spacings), sorted by (a, b)"""
    W = {k: s.stiff.to_world(s.page_xy) for k, s in sheets.items()}
    block = {k: _block_ft(W[k]) for k in W}
    out = []
    for a, b, ov in sorted(overlaps(sheets), key=lambda o: (o[0], o[1])):
        ia = np.flatnonzero(shapely.contains_xy(ov, W[a][:, 0], W[a][:, 1]))
        ib = np.flatnonzero(shapely.contains_xy(ov, W[b][:, 0], W[b][:, 1]))
        reach = None if block[a] is None or block[b] is None else min(block[a], block[b])
        res = seam.pair_seam(W[a][ia], W[b][ib], float(ov.area), cvec, reach, name=f"{a}|{b}")
        ties = [Tie(a, int(ia[i]), b, int(ib[j]), sheets[a].page_xy[ia[i]].copy(), sheets[b].page_xy[ib[j]].copy(),
                    float(d)) for (i, j), d in zip(res.ties, res.disc_ft, strict=True)]
        if not ties:
            log.info("%s|%s: no ties (%s; %d and %d crossings in the overlap)", a, b, res.status, res.n_a, res.n_b)
        out.append(SeamRecord(a, b, ties, res.as_dict()))
    return out


def seam_rows(seams: list[SeamRecord]) -> list[dict]:
    """one row per seam for the record: its sheets and its facts"""
    return [{"a": s.a, "b": s.b, **s.record} for s in seams]


def components(names: list[str], ties: list[Tie]) -> list[list[str]]:
    """the groups of sheets the ties connect (each sorted; groups sorted)"""
    parent = {k: k for k in names}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for t in ties:
        ra, rb = root(t.a), root(t.b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[str, list[str]] = {}
    for k in names:
        groups.setdefault(root(k), []).append(k)
    return sorted(sorted(g) for g in groups.values())


def tie_rows(ties: list[Tie]) -> list[dict]:
    return [{"a": t.a, "i": t.i, "b": t.b, "j": t.j, "pa": [float(v) for v in t.pa], "pb": [float(v) for v in t.pb],
             "disc_ft": t.disc_ft} for t in ties]
