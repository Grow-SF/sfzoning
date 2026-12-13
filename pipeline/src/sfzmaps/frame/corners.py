"""Each corner of the frame: square, rounded or a legend box, whichever keeps the most of the frame field.

On the page-px lattice the rectangle was found on (`sumrect.Fit`), each cell's L (`sumrect.frame_log_odds`, or raw
`sumrect.log_odds` without luminance/chances; area-weighted at the page's edge). Seen from a corner, a cell's centre
lies a, b px inward of the corner's two sides:
  box A x B (whole px) cuts the cells with a < A and b < B: every A, B inside the frame meeting `CornerBounds` (when
    given, measured from the training labels' corner boxes widened by `blocks.WIDEN`, so thin side jogs and tiny
    nibbles are not taken for legend boxes), by 2-D running sums;
  rounded r (whole px) cuts the cells whose fillet radius a + b + sqrt(2 a b) is below r (as `geometry.Lines.kept`
    cuts px): every r up to the frame's shorter side, by running sums.
A cut must reach at least one network patch (`Fit.patch`) into the frame in each direction: a thinner one lies
between the network's own cells (its logits are interpolated there), so the network does not say it. The corner
takes the cut removing the lowest sum when that sum is below 0 (cutting it keeps more L); among equal sums the smaller
cut; else it stays square. A rounded corner needs both sides framed, a box one; between two page-edge sides the
corner is square. Each corner is decided on its own.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon

from sfzmaps.frame import blocks as blk
from sfzmaps.frame import data
from sfzmaps.frame.geometry import CORNERS, CornerBox, Frame
from sfzmaps.frame.sumrect import Fit

_DEPTH = 1.0 - 1.0 / math.sqrt(2.0)       # a rounded corner's cut, deepest at the diagonal: r (1 - 1/sqrt 2) from each side
_SLIVER_FRAC = 0.02                       # morphological opening share stripping side-tilt slivers when reading labels
_BOX_FILL_MIN = 0.75                      # rectangular corner box fill (~1.0 vs fillet ~0.215 and tilt sliver ~0.5)


@dataclass(frozen=True)
class CornerBounds:
    """Size and aspect limits of a corner legend box, measured from the training labels' frame polygons: minimum short
    side as a share of the frame's shorter side (`min_short_frac`) and maximum long/short ratio (`max_aspect`, None
    when unconstrained)."""

    min_short_frac: float = 0.0
    max_aspect: float | None = None


def corner_bounds(sids: Iterable[data.SheetId], root: Path = data.LABELS,
                  page_kinds: Path | None = None) -> CornerBounds:
    """`CornerBounds` measured from the single-map training polygons in `sids`, widened by `blk.WIDEN`."""
    counts = data.map_counts(data.PAGE_KINDS if page_kinds is None else page_kinds)
    short_fracs: list[float] = []
    aspects: list[float] = []
    for sid in sids:
        if counts.get(sid, 1) > 1:
            continue
        polys = data.load_label(*sid, root=root)
        if len(polys) != 1:
            continue
        poly = Polygon(polys[0]).buffer(0)
        if poly.is_empty:
            continue
        pts = np.asarray(poly.exterior.coords, np.float64)
        d = np.diff(pts, axis=0)
        lens = np.hypot(d[:, 0], d[:, 1])
        ang = np.arctan2(d[:, 1], d[:, 0])
        phi = math.degrees(0.25 * math.atan2(
            float(np.sum(lens * np.sin(4.0 * ang))), float(np.sum(lens * np.cos(4.0 * ang)))))
        rot = affinity.rotate(poly, -phi, origin="centroid")
        x0, y0, x1, y1 = rot.bounds
        bw, bh = x1 - x0, y1 - y0
        short_frame = min(bw, bh)
        if short_frame <= 0:
            continue
        frame_box = Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        eps = _SLIVER_FRAC * short_frame
        diff = frame_box.difference(rot).buffer(-eps, join_style="mitre").buffer(eps, join_style="mitre")
        pieces = list(diff.geoms) if hasattr(diff, "geoms") else [diff]
        for g in pieces:
            if g.is_empty:
                continue
            gx0, gy0, gx1, gy1 = g.bounds
            gw, gh = gx1 - gx0, gy1 - gy0
            if min(gw, gh) <= 0:
                continue
            touch_x = min(abs(gx0 - x0), abs(gx1 - x1)) <= 2.0 * eps
            touch_y = min(abs(gy0 - y0), abs(gy1 - y1)) <= 2.0 * eps
            if touch_x and touch_y and g.area / (gw * gh) > _BOX_FILL_MIN:
                short_fracs.append(min(gw, gh) / short_frame)
                aspects.append(max(gw, gh) / min(gw, gh))
    if not short_fracs:
        return CornerBounds()
    return CornerBounds(min_short_frac=min(short_fracs) / blk.WIDEN, max_aspect=max(aspects) * blk.WIDEN)


@dataclass(frozen=True)
class Corner:
    """A corner's decision: `kind` "square", "rounded" or "box"; `radius` (px, rounded), `box` (box), `size` the box's
    depths (across its top/bottom side, across its left/right side, px), `cut` the summed L the cut removes."""

    corner: tuple[str, str]
    kind: str
    radius: float = 0.0
    box: CornerBox | None = None
    size: tuple[float, float] = (0.0, 0.0)
    cut: float = 0.0


def quadrant(L: np.ndarray, cells: tuple[int, int, int, int], corner: tuple[str, str]) -> np.ndarray:
    """The rectangle's cells of `L` turned so the corner is [0, 0]: row i lies i px from the corner's top/bottom side,
    column j j px from its left/right side."""
    r0, r1, c0, c1 = cells
    q = L[r0:r1 + 1, c0:c1 + 1]
    if corner[0] == "bottom":
        q = q[::-1]
    if corner[1] == "right":
        q = q[:, ::-1]
    return q


def best_box(q: np.ndarray, least: tuple[int, int] = (1, 1),
             max_aspect: float | None = None) -> tuple[float, int, int]:
    """(summed L, A, B) of the box {i < A, j < B}, A >= least[0], B >= least[1], with max(A, B) / min(A, B) <=
    `max_aspect` when set, having the lowest sum; ties to the smallest. (0, 0, 0) when no box fits."""
    S = q.cumsum(0).cumsum(1)[least[0] - 1:, least[1] - 1:]
    if S.size == 0:
        return 0.0, 0, 0
    if max_aspect is not None:
        ii = np.arange(least[0], q.shape[0] + 1)[:, None]
        jj = np.arange(least[1], q.shape[1] + 1)[None, :]
        ok = (ii <= max_aspect * jj) & (jj <= max_aspect * ii)
        if not ok.any():
            return 0.0, 0, 0
        S[~ok] = np.inf
    low = S.min()
    i, j = np.nonzero(S == low)
    i, j = i + least[0], j + least[1]
    k = int(np.argmin(i * j))
    return float(low), int(i[k]), int(j[k])


def best_round(q: np.ndarray, least: int = 1) -> tuple[float, int]:
    """(summed L, r) of the rounded corner cutting the cells of fillet radius rho < r with the lowest sum, r in
    least .. the shorter side; ties to the smallest r; (0, 0) when none fits. Cell centres at a = i + 1/2, b = j + 1/2."""
    n = min(q.shape)
    if least > n:
        return 0.0, 0
    a = np.arange(n) + 0.5
    rho = a[:, None] + a[None, :] + np.sqrt(2.0 * a[:, None] * a[None, :])
    # cut by r iff rho < r, i.e. floor(rho) < r for whole r: running sums over floor(rho)
    k = np.floor(rho).astype(np.int64)
    inside = k < n
    S = np.cumsum(np.bincount(k[inside], weights=q[:n, :n][inside], minlength=n)[:n])[least - 1:]
    r = int(np.argmin(S))
    return float(S[r]), r + least


def decide(fit: Fit, frame: Frame, bounds: CornerBounds | None = None) -> dict[tuple[str, str], Corner]:
    """The four corners of `frame` (the rectangle of `fit` with its page-edge sides unframed), see the module."""
    ph, pw = fit.patch
    r0, r1, c0, c1 = fit.cells
    short_frame = min(r1 - r0 + 1, c1 - c0 + 1)
    min_box = math.ceil(bounds.min_short_frac * short_frame) if bounds is not None and bounds.min_short_frac > 0 else 0
    least_box = (max(math.ceil(ph), min_box), max(math.ceil(pw), min_box))
    max_aspect = None if bounds is None else bounds.max_aspect
    least_r = math.ceil(max(ph, pw) / _DEPTH)
    out = {}
    for c in CORNERS:
        framed = [frame.framed(s) for s in c]
        if not any(framed):
            out[c] = Corner(c, "square")
            continue
        q = quadrant(fit.L, fit.cells, c)
        best = Corner(c, "square")
        b_sum, A, B = best_box(q, least_box, max_aspect=max_aspect)
        if b_sum < 0:
            inner = {c[0]: fit.rect.beta[c[0]] + A, c[1]: fit.rect.beta[c[1]] + B}
            best = Corner(c, "box", box=CornerBox(c, fit.rect.phi, inner), size=(float(A), float(B)), cut=b_sum)
        if all(framed):
            r_sum, r = best_round(q, least_r)
            if r_sum < min(best.cut, 0.0) or (r_sum < 0 and r_sum == best.cut and _fillet_area(r) < A * B):
                best = Corner(c, "rounded", radius=float(r), cut=r_sum)
        out[c] = best
    return out


def _fillet_area(r: int) -> int:
    """The cells a rounded corner of radius r cuts (rho < r)."""
    a = np.arange(r) + 0.5
    return int(np.count_nonzero(a[:, None] + a[None, :] + np.sqrt(2.0 * a[:, None] * a[None, :]) < r))
