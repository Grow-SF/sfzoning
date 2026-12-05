"""What the training frames measure (design spec section 6): every family, share, count and size the frame decision
uses, from the hand labels and the network's held-out border on the training pages.

A label is read first (`label_frame`): its own rectangle, fitted by the rectangle EM (`border.fit_rectangle`, its sd
fitted) to the outline at every px of its length, and each side's tilt and bow about it (an EM of its own, each side
its own sd: `_fit_curves`); each side is the page edge when the label runs along the edge of the paper there (label
rule 5: the scan's own edge, or the paper's where the scan shows background beyond it, `_paper`; over the median of
the side's span), and a page-edge side is then read as the paper's edge (`_paper_curves`); each corner is square, a
legend box or a fillet by its marginal likelihood on the label's vertices and segment midpoints (`_corner_kind`): a
hand puts a vertex where the outline turns, and its straight stroke between two vertices says the outline runs there.
Each kind's sizes are fitted to them by maximum likelihood: square (no size), fillet (its radius, between two framed
sides: spec decision 6), box (its two depths, measured from the labelled sides), and a box standing off one of the
corner's sides by blank paper (1980-1990-zoning p01's inset: its offset too; read as a box cut from the corner, blank
paper included, as the decision cuts it). The points' distances to a shape are scored as independent, at the
label's own side stray (label rule 8: its vertices' about their own straight rectangle, a page-edge side's from the
paper's edge, the rounding to its px grid included).

Per training page (`page_measure`, one page per worker): the network's border points (`border`), each one's signed
distance inward of the labelled outline and the part of the label it lies by (a side, a box edge, an arc), and for
the labelled box and fillet corners the corner piece (the network's outside inside the label's frame that holds the
corner px, as `corners` takes it inside the snapped frame).

Then (`fit_border_model`, in the caller): pass 1 fits `point_side` to the border points about the labelled framed
sides (a page-edge side's points lie on the scan's last row or column, where the label is),
beside a uniform "elsewhere" component (density: the outline's length over the page's area, per px of offset), the
count of Gaussians by held-out likelihood over the page folds (`spreads.fit_family`). Pass 2 fits each page's
rectangle with it and measures, about that FITTED rectangle (the same statistic the decision uses: `corners` scores a
corner's points about the fitted rectangle): the fitted side less the labelled side
(the median over the side's span, framed sides) -> `fit_side`, beside a uniform "the network's edge says nothing here"
component over the page's size across the side, whose count's Jeffreys predictive is `side_off` (design 1b,
`_off_share`); the border points by a
labelled box edge or arc, the shape placed at the label's size, a point the shape's when nearer than all four of the
rectangle's sides -> `point_box`, `point_arc`; the box fitted to the piece by region
(`corners.fit_box_region`) less the labelled box edges -> `fit_box`; the radius under which the piece's border points
are likeliest (`corners._fit_radius`, the decision's own fillet likelihood: each point on the arc, on any of the
rectangle's four sides or elsewhere) less the labelled arc's face, both about the fitted rectangle (one frame, as
`corners._fillet` compares them) -> `fit_arc`. From the labels:
the chance a side is the page edge (Jeffreys predictive of the count), the corners by kind, box depths and fillet
radii (log shares of the page's long side); the year's frame (`_year_fields`): the sheet-to-sheet spread of a
series' frame size, the free size as a share of the page's side, the chance a sheet does not share its year's frame
(the labelled sheets' expected count of exceptions under the year model itself, its Jeffreys predictive, iterated to
its fixed point: `exception_share_field`), and the overhang a page edge cuts off a year's frame (the year model's own
posterior predictive, on fixed cells of o, fitted jointly with that chance: `year_share_fit`).
The point families are centred on 0 (their median taken off: where the border sits about the labelled sides is
`fit_side`'s, not each point's); the fitted families keep their measured means. A family with no data is None and
its corner kind's count 0 (never offered).

Owner rules: every number of the frame decision measured on the training frames (the test frames never fit
anything), families Gaussian or mixtures counted by held-out likelihood, nothing typed; one method for every map.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.optimize import brentq, linprog, minimize
from scipy.special import log_ndtr, logsumexp, ndtr, ndtri, stdtr, stdtrit
from scipy.stats import norm

from sfzmaps.frame import corners, spreads, year
from sfzmaps.frame.border import Rect, RectFit, border_points, fit_rectangle, network_kept
from sfzmaps.frame.geometry import CORNERS, SIDES, Canvas, CornerBox, Frame, e_along, half, uv_of
from sfzmaps.frame.snap import Candidate
from sfzmaps.frame.spreads import BorderModel, Family, OverhangTable, fit_family

PARTS = ("side", "box edge", "arc")  # `PageMeasure.part` codes 0, 1, 2
_POINT_CHUNK = 4096  # computational: border points measured against the outline at a time (memory only)
_SLICE_CHUNK = 4096  # computational: an evidence slice's run this short is scored whole, not split (speed only)


@dataclass(frozen=True)
class CornerLabel:
    """A labelled corner: `kind` ("square", "box" or "fillet"), the `box` cut (kind "box": blank paper between the box
    and the corner included) and the fillet `radius` in px (kind "fillet"; else 0)."""

    kind: str
    box: CornerBox | None
    radius: float


@dataclass(frozen=True)
class LabelFrame:
    """A label's own frame: its fitted rectangle, per side whether it is the page edge, per corner its kind, and per
    side its `curve` (c0, slope, bow) about the rectangle's side: at along coordinate a the labelled side lies
    c0 + slope (a - m) + bow (1 - ((a - m) / hw)^2) px inward of it (m, hw: the middle and half length of the side
    between its neighbours, as `Lines.bound` draws a side's tilt and bow)."""

    rect: Rect
    edge: dict[str, bool]
    corners: dict[tuple, CornerLabel]
    curve: dict[str, tuple[float, float, float]]


@dataclass
class PageMeasure:
    """What one training page's held-out border shows about its label: `points` (float32 (N, 2) page column, row) the
    network's border points, `part` (int8) the part of the label each lies by (`PARTS`), `side` (int8) for a point by
    a side that side's index in `SIDES` (-1 otherwise), `resid` (float32) its signed
    distance inward of the labelled outline (px; + on the map side), `outline_len` the outline's length (px), `pieces`
    per labelled box or fillet corner whose corner px the network reads outside, the corner piece as ((row, column)
    origin, bool crop) (corners sharing one piece share one crop), and `outline` the label's vertices ((V, 2) page
    x, y); `strokes` per labelled corner between two framed sides its printed arc strokes about the label's sides
    (`corners.strokes`: (faces, angular coverages))."""

    sid: tuple[str, str]
    fold: int
    shape: tuple[int, int]
    label: LabelFrame
    points: np.ndarray
    part: np.ndarray
    side: np.ndarray
    resid: np.ndarray
    outline_len: float
    pieces: dict
    outline: np.ndarray
    strokes: dict


# ---------------------------------------------------------------------------------------------------------------- label


def _vertices(polygon) -> np.ndarray:
    """The polygon's vertices as (V, 2) float64, a repeated closing vertex dropped."""
    v = np.asarray(polygon, np.float64).reshape(-1, 2)
    if len(v) > 1 and np.array_equal(v[0], v[-1]):
        v = v[:-1]
    if len(v) < 3:
        raise ValueError("a label outline needs at least three vertices")
    return v


def _densify(v: np.ndarray) -> np.ndarray:
    """The closed outline through vertices `v` at points at most 1 px apart, each vertex included (computational: the
    rectangle EM sees the outline by its length, not by how many vertices a hand put on it)."""
    seg = np.roll(v, -1, axis=0) - v
    m = np.maximum(1, np.ceil(np.hypot(seg[:, 0], seg[:, 1]))).astype(np.int64)
    idx = np.repeat(np.arange(len(v)), m)
    j = np.arange(int(m.sum())) - np.repeat(np.cumsum(m) - m, m)
    return v[idx] + (j / np.repeat(m, m))[:, None] * seg[idx]


def _perimeter(v: np.ndarray) -> float:
    seg = np.roll(v, -1, axis=0) - v
    return float(np.hypot(seg[:, 0], seg[:, 1]).sum())


def _middle(rect: Rect, side: str) -> tuple[float, float]:
    """(m, hw): the side's middle and half length between its neighbours' lines (as `Lines.bound` takes them)."""
    lo, hi = rect.ends(side)
    return (lo + hi) / 2.0, max((hi - lo) / 2.0, 1.0)


def _along(rect: Rect, x, y) -> dict[str, np.ndarray]:
    u, v = Canvas.page(rect.phi, *rect.shape).uv(x, y)
    return {s: e_along(s, u, v)[1] for s in SIDES}


def _fit_curves(fit: RectFit, pts: np.ndarray, shape) -> dict[str, tuple[float, float, float]]:
    """Each side's (c0, slope, bow) about the rectangle's side, fitted by EM as the rectangle is (`border`): each
    point on a side (share x Gaussian of its offset from the side's curve, sd fitted, / the page's extent across the
    side) or elsewhere (share / the page's area), each side's curve the least squares fit to the offsets weighted by
    the responsibilities, each side's sd its own. The curves are refitted with the responsibilities: a side tilted
    against the rectangle (1980-1990-zoning p01's bottom, 40 px over 3,300) lies mostly beyond the rectangle EM's
    spread, and a curve fitted to the rectangle's responsibilities alone stays flat; with one sd for all sides the
    exact page-edge sides narrow it before the tilted side's curve has turned. Solved in the side's scaled coordinate
    (computational: conditioning); until the log likelihood stops rising at float64 resolution (computational)."""
    rect = fit.rect
    h, w = int(shape[0]), int(shape[1])
    d = rect.distances(pts[:, 0], pts[:, 1])
    al = _along(rect, pts[:, 0], pts[:, 1])
    X, off = [], np.column_stack([d[s] for s in SIDES])
    for s in SIDES:
        m, hw = _middle(rect, s)
        t = (al[s] - m) / hw
        X.append(np.column_stack([np.ones_like(t), t, 1.0 - t * t]))
    log_along = np.log(np.array([w, w, h, h], np.float64))
    floor = len(pts) * np.spacing(float(max(h, w)))  # computational: coordinate rounding (`border`)
    # start as the rectangle EM does: flat curves, equal shares, the sd at the root mean square of each point's offset
    # from its nearest side, wide enough to hold a tilted side's points while the curves narrow onto them
    coef = [np.zeros(3) for _ in range(4)]
    sd = np.full(4, max(math.sqrt(float((np.abs(off).min(axis=1) ** 2).mean())), floor))
    share = np.full(5, 0.2)
    best, out = -math.inf, None
    while True:
        r = off - np.column_stack([X[k] @ coef[k] for k in range(4)])
        with np.errstate(divide="ignore"):
            lk = np.column_stack([np.log(share[:4]) + norm.logpdf(r, 0.0, sd) - log_along,
                                  np.full(len(pts), math.log(share[4]) - math.log(h * w))])
        lli = np.logaddexp.reduce(lk, axis=1)
        ll = float(lli.sum())
        if not ll > best:
            break
        best, out = ll, coef
        resp = np.exp(lk - lli[:, None])
        coef = []
        for k in range(4):
            sw = np.sqrt(resp[:, k])
            coef.append(np.linalg.lstsq(X[k] * sw[:, None], off[:, k] * sw, rcond=None)[0])
        r = off - np.column_stack([X[k] @ coef[k] for k in range(4)])
        rs = resp[:, :4]
        with np.errstate(invalid="ignore"):
            sd = np.maximum(np.sqrt((rs * r * r).sum(axis=0) / rs.sum(axis=0)), floor)
        sd = np.where(np.isfinite(sd), sd, floor)
        share = resp.mean(axis=0)
    curves = {}
    for k, s in enumerate(SIDES):
        _, hw = _middle(rect, s)
        c0, c1, bow = out[k]
        curves[s] = (float(c0), float(c1) / hw, float(bow))
    return curves


def _curve_at(rect: Rect, curve: dict, side: str, along):
    """The labelled side's offset inward of the rectangle's side at along coordinate(s) `along`."""
    m, hw = _middle(rect, side)
    c0, slope, bow = curve[side]
    t = (np.asarray(along, np.float64) - m) / hw
    return c0 + slope * (along - m) + bow * (1.0 - t * t)


def _box_inner(rect: Rect, offset, corner: tuple, da: float, db: float) -> dict[str, float]:
    """The straight depths (from the rectangle's sides) of a box's inner corner that lies `da`, `db` inward of the
    labelled sides s1, s2: each depth plus its labelled side's offset (`offset(side, along)`: a framed side's curve,
    a page-edge side's paper edge) where the corner meets it, solved by fixed point (the sides' slopes are far below
    1; computational: until the depths repeat at float64 resolution)."""
    s1, s2 = corner
    sign = {"top": 1.0, "bottom": -1.0, "left": 1.0, "right": -1.0}
    q1, q2 = da, db
    seen = set()
    while (q1, q2) not in seen:
        seen.add((q1, q2))
        u = sign[s2] * (rect.beta[s2] + q2)  # the corner's u: s2's e = sign * u
        v = sign[s1] * (rect.beta[s1] + q1)
        q1, q2 = da + float(offset(s1, u)), db + float(offset(s2, v))
    return {s1: q1, s2: q2}


def _dists(rect: Rect, curve: dict, x, y) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(from the labelled sides, from the rectangle's straight sides): per side the inward distance of page px (x, y)
    from the label's side (its curve) and from the rectangle's side."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    straight = rect.distances(x, y)
    al = _along(rect, x, y)
    return {s: straight[s] - _curve_at(rect, curve, s, al[s]) for s in SIDES}, straight


def _d_side(a, b):
    """Signed distance inward of the corner's two sides (the nearer: `corners` takes the signed minimum)."""
    return np.minimum(a, b)


def _d_fillet(a, b, r):
    """Signed distance inward of a fillet of radius r with the corner's sides (as `corners._fillet_distance`)."""
    near = (a < r) & (b < r)
    with np.errstate(invalid="ignore"):
        arc = np.where(near, r - np.hypot(a - r, b - r), np.inf)
    return np.minimum(_d_side(a, b), arc)


def _box_sdf(qa, qb):
    """Signed distance outward of a box, from qa and qb, each the distance outside the box along one axis."""
    out = (qa >= 0) | (qb >= 0)
    return np.where(out, np.hypot(np.maximum(qa, 0.0), np.maximum(qb, 0.0)), np.maximum(qa, qb))


def _d_box(a, b, depth_a, depth_b):
    """Signed distance inward of a corner box {a < depth_a, b < depth_b} with the corner's sides (as `corners`), a and
    b the distances from the labelled sides: the box's edges follow the sides' tilt and bow, so a box cannot stand
    in for a side's own curve (a box measured straight could: a strip a fraction of a px deep along a bowed side)."""
    return np.minimum(_d_side(a, b), _box_sdf(a - depth_a, b - depth_b))


def _d_off_box(a, b, lo, hi, depth_b):
    """As `_d_box` for a box standing `lo` off the side of `a` (lo <= a < hi, b < depth_b; none when hi <= lo): the
    label's form of an inset off a corner by blank paper."""
    return np.minimum(_d_side(a, b), _box_sdf(np.maximum(lo - a, a - hi), b - depth_b))


def _paper(lum: np.ndarray | None, shape) -> dict[str, np.ndarray]:
    """Per side, how far in from the image's edge the paper begins, per column (top, bottom) or row (left, right):
    the run of px from the edge no lighter than the page's own split of dark from paper (Otsu's threshold of its
    luminance, at 1/255: the scans' own grey steps, computational), the scanner's background beyond the paper. Label
    rule 5: where a side has no frame the outline runs along the edge of the paper, if the scan shows background
    beyond it. 0 where the paper reaches the image's edge; all 0 with no page (`lum` None)."""
    h, w = int(shape[0]), int(shape[1])
    if lum is None:
        return {"top": np.zeros(w), "bottom": np.zeros(w), "left": np.zeros(h), "right": np.zeros(h)}
    g = np.clip(np.rint(np.asarray(lum, np.float64) * 255.0), 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = g <= t

    def run(a):  # a: rows in from the edge, columns along it
        return np.where(a.all(axis=0), a.shape[0], np.argmin(a, axis=0)).astype(np.float64)
    return {"top": run(dark), "bottom": run(dark[::-1]), "left": run(dark.T), "right": run(dark.T[::-1])}


def _from_paper(runs: dict, shape, x, y) -> dict[str, np.ndarray]:
    """Per side the inward distance of page points (x, y) from the paper's edge (`_paper`'s runs) at their column
    (top, bottom) or row (left, right)."""
    h, w = int(shape[0]), int(shape[1])
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    cx = np.clip(np.floor(x), 0, w - 1).astype(np.int64)
    ry = np.clip(np.floor(y), 0, h - 1).astype(np.int64)
    return {"top": y - runs["top"][cx], "bottom": (h - y) - runs["bottom"][cx],
            "left": x - runs["left"][ry], "right": (w - x) - runs["right"][ry]}


def _paper_curves(rect: Rect, paper: dict) -> dict[str, tuple[float, float, float]]:
    """Per side the paper's edge across it (`_paper`'s runs) as a curve about the rectangle's side, as a labelled
    side's (`_curve_at`: its offset inward at each along coordinate), fitted to the runs over the side's span by least
    absolute deviations: a map line running off the paper's edge darkens its columns far inward, and the median fit
    passes them by (the least squares one would bend to them)."""
    canvas = Canvas.page(rect.phi, *rect.shape)
    h, w = rect.shape
    out = {}
    for s in SIDES:
        lo, hi = rect.ends(s)
        m, hw = _middle(rect, s)
        al = np.arange(math.ceil(lo), math.floor(hi) + 1, dtype=np.float64)
        u, v = uv_of(s, np.full_like(al, rect.beta[s]), al)
        x, y = canvas.xy(u, v)
        x, y = x - 0.5, y - 0.5  # the side's line in the label's coordinates (px index of a continuous position)
        if s in ("top", "bottom"):
            k = np.clip(np.floor(x), 0, w - 1).astype(np.int64)
            from_edge = y if s == "top" else h - y
        else:
            k = np.clip(np.floor(y), 0, h - 1).astype(np.int64)
            from_edge = x if s == "left" else w - x
        y_off = paper[s][k] - from_edge  # the paper's edge inward of the side's line
        t = (al - m) / hw
        X = np.column_stack([np.ones_like(t), t, 1.0 - t * t])
        n = len(al)
        # min sum |X c - y| as a linear programme: X c + up - dn = y, up, dn >= 0
        eye = sparse.identity(n, format="csr")
        res = linprog(np.r_[np.zeros(3), np.ones(2 * n)], A_eq=sparse.hstack([X, eye, -eye], format="csr"), b_eq=y_off,
                      bounds=[(None, None)] * 3 + [(0, None)] * (2 * n), method="highs")
        c0, c1, bow = res.x[:3] if res.success else np.zeros(3)
        out[s] = (float(c0), float(c1) / hw, float(bow))
    return out


def _grid(v: np.ndarray) -> float:
    """The px grid a label's coordinates were written on: the coarsest of 1, 1/10, 1/100, ... that holds every
    coordinate (to float64 resolution; 0 when none does)."""
    g = 1.0
    while g > np.spacing(float(np.abs(v).max())) * len(v):
        if np.all(np.abs(v / g - np.round(v / g)) * g <= np.spacing(np.abs(v)) * len(v)):
            return g
        g /= 10.0
    return 0.0


class _OutlineScore:
    """The log likelihood of a corner's label points under a corner shape: their distances to the shape independent
    Gaussians of sd `sd` (the label's own spread, `label_frame`), each point's place along the outline uniform over
    the perimeter (grown or shrunk by the shape). A label is the outline itself, so no point is "elsewhere" (the
    rectangle EM's elsewhere share on a label is its corner shapes' share: scoring a box's inner corner as elsewhere
    would let the square explain the box away)."""

    def __init__(self, n: int, sd: float, perimeter: float):
        self.n, self.sd, self.perimeter = n, sd, perimeter
        self.const = -n * (math.log(sd) + 0.5 * math.log(2.0 * math.pi))

    @property
    def step(self) -> float:
        """Computational: no size can pin a peak narrower than this (a size moves each distance at most 1 px per px,
        so the curvature of the log likelihood in it is at most n / sd^2)."""
        return self.sd / math.sqrt(self.n) if self.n else 1.0

    def terms(self, d, extra) -> tuple[np.ndarray, np.ndarray]:
        """(the log likelihood, the distances over the variance) of distances `d` ((m, n)) and added perimeters
        `extra` ((m,))."""
        d = np.asarray(d, np.float64)
        ll = (self.const - 0.5 * (d * d).sum(axis=-1) / self.sd ** 2
              - d.shape[-1] * np.log(self.perimeter + np.asarray(extra)))
        return ll, d / self.sd ** 2

    def __call__(self, d, extra=0.0) -> np.ndarray:
        """Summed over the points (the last axis) for distances `d`, the shape adding `extra` px of perimeter."""
        return self.terms(d, extra)[0]


def _best(score, starts: np.ndarray, bounds) -> tuple[np.ndarray, float]:
    """The sizes of greatest `score` (a function of an (m, k) array of sizes, giving (m,)): the best of `starts`
    ((n, k), ties: the first), refined by Powell's method within `bounds` until the log likelihood stops rising at
    float64 resolution (computational)."""
    ll = np.asarray(score(starts), np.float64)
    i = int(np.argmax(ll))
    x0, best = starts[i], float(ll[i])
    eps = float(np.finfo(np.float64).eps)
    res = minimize(lambda x: -float(score(np.asarray(x)[None, :])[0]), x0, method="Powell", bounds=bounds,
                   options=dict(xtol=eps, ftol=eps))
    if np.all(np.isfinite(res.x)) and -float(res.fun) > best:
        return np.asarray(res.x, np.float64), -float(res.fun)
    return np.asarray(x0, np.float64), best


def _evidence(sc: _OutlineScore, shape, x: np.ndarray, best: float, ranges) -> tuple[float, np.ndarray, float]:
    """The log marginal likelihood of a shape whose sizes `x` maximise its likelihood under `sc` (at `best`); `shape`
    maps sizes ((m, k)) to the points' distances ((m, n)) and the perimeter added ((m,)). Each size is uniform a priori
    over [0, its range] (the frame's own extent across it): `best` plus, per size, the log of the integral over its
    range of the likelihood with the other sizes held at `x`, relative to `best`, over the range (each size's own
    Occam factor; a size no vertex pins is charged the whole share of its range it leaves open). Returns the
    evidence, the sizes and their log likelihood (re-centred, by the optimiser from there, when a slice found a higher
    likelihood than the optimiser).

    Computational: the integral is the trapezoid sum at `_OutlineScore.step` px (no wider than the narrowest peak a
    size can have), and only the samples that can change it are scored. Every point's distance, and the perimeter
    added, are monotone in each size (a box edge, an inset's offsets and depth, a fillet's radius each only move the
    shape one way), so between two scored samples each distance lies between its two values: when they agree the
    samples between are all equal, and otherwise their likelihood is at most either end's plus, per point, the
    distance's change times that end's inverse-covariance-weighted distance (the quadratic's tangent bound) and the
    perimeter term at the smaller perimeter. A run whose samples together stay below float64 resolution of the best
    is left out; any other run is split at its middle sample, down to `_SLICE_CHUNK` samples, scored whole."""
    n = sc.n
    tiny = math.log(float(np.finfo(np.float64).eps))
    step = sc.step
    x = np.array(x, np.float64)
    while True:
        out, higher = best, None
        for j, rng in enumerate(ranges):
            m = max(int(math.ceil(rng / step)), 1)
            dt = rng / m

            def score(ks):
                """(ll, d, extra, inverse covariance times d) of samples `ks` of the slice."""
                xs = np.repeat(x[None, :], len(ks), axis=0)
                xs[:, j] = np.asarray(ks, np.float64) * dt
                d, extra = shape(xs)
                d = np.broadcast_to(d, (len(ks), n))
                extra = np.broadcast_to(np.asarray(extra, np.float64), (len(ks),))
                ll, q = sc.terms(d, extra)
                return ll, d, extra, q

            ends = {}
            logs = []

            def scored(ks, w, keep=True):
                """Score samples `ks` (each weighing `w` px), keeping their terms when `keep` (a run's ends); the
                slice's sample above `best` if any."""
                ll, d, e, q = score(ks)
                for r, k in enumerate(ks if keep else ()):
                    ends[k] = (float(ll[r]), d[r].copy(), float(e[r]), q[r].copy())
                logs.append(ll - best + np.log(w))
                top = int(np.argmax(ll))
                return ks[top] if ll[top] > best + res else None

            # computational: a sample re-centres only above the float64 resolution of the summed log likelihood (n
            # terms of its size), or rounding between two ways of scoring one point re-centres for ever
            res = n * float(np.finfo(np.float64).eps) * abs(best)
            top = scored(np.array([0, m]), np.array([dt / 2.0, dt / 2.0]))
            live = [(0, m)]
            while top is None and live:
                k0, k1 = live.pop()
                cnt = k1 - k0 - 1
                if cnt <= 0:
                    continue
                if cnt <= _SLICE_CHUNK:  # a short run is scored whole
                    top = scored(np.arange(k0 + 1, k1), np.full(cnt, dt), keep=False)
                    continue
                (l0, d0, e0, q0), (l1, d1, e1, q1) = ends[k0], ends[k1]
                if e0 == e1 and np.array_equal(d0, d1):
                    logs.append(np.array([math.log(cnt * dt) + l0 - best]))
                    continue
                ch = np.abs(d1 - d0)
                per = n * math.log(sc.perimeter + min(e0, e1))
                ub = min(l0 + float(ch @ np.abs(q0)) + n * math.log(sc.perimeter + e0) - per,
                         l1 + float(ch @ np.abs(q1)) + n * math.log(sc.perimeter + e1) - per)
                if math.log(cnt) + ub - best < tiny:
                    continue
                km = (k0 + k1) // 2
                top = scored(np.array([km]), np.array([dt]))
                live += [(k0, km), (km, k1)]
            if top is not None:
                higher = x.copy()
                higher[j] = top * dt
                break
            out += float(np.logaddexp.reduce(np.concatenate(logs))) - math.log(rng)
        if higher is None:
            return out, x, best
        # the optimiser stopped short: refine from the higher sample (not one slice at a time) and integrate again
        x, best = _best(lambda p: sc(*shape(p)), higher[None, :], [(0.0, r) for r in ranges])


def _corner_kind(a, b, turn, sc: _OutlineScore, fillet_allowed: bool, ext: tuple[float, float]):
    """(log evidence, (kind, depth across s1, depth across s2, radius)) of one labelled corner from its points
    (vertices and segment midpoints): (a, b) their distances from the labelled sides, `turn` which are vertices (where
    the hand turned: the sizes start there); `ext` the label frame's extent across s1 and across s2, the range of each
    size (a box or an arc lies inside the frame).

    Each kind's sizes are fitted by maximum likelihood (starts at the vertices: a hand puts a vertex where the outline
    turns) and the kinds compared by their marginal likelihood (`_evidence`), not by BIC, its large-sample form: here a
    size is fixed by one or two vertices, and BIC's charge of half the log of the vertex count per size lets a box
    1 px deep fit the 1-2 px stray of a labelled side over a long stretch, and a fillet of a few px a corner vertex's
    scatter."""
    e1, e2 = ext
    # a vertex within one integration step of a side (`_OutlineScore.step`, the finest size the evidence resolves)
    # starts no shape: a shape that small changes no score the integral sees, and its evidence's slices, each taken
    # with the other size at its best, would see the shape empty and charge it no Occam factor (on exact synthetic
    # labels, corner vertices 1e-14 px inside the fitted sides read as boxes 1e-14 px deep)
    inside = turn & (a > sc.step) & (b > sc.step) & (a < e1) & (b < e2)
    ai, bi = a[inside], b[inside]
    hyps = [(float(sc(_d_side(a, b))), ("square", 0.0, 0.0, 0.0))]

    def scored(shape):
        return lambda p: sc(*shape(p))
    if len(ai):
        if fillet_allowed:
            rmax = min(ext)

            def fillet(r):
                return _d_fillet(a, b, r[:, :1]), (math.pi / 2 - 2.0) * r[:, 0]

            starts = np.minimum(ai + bi + np.sqrt(2.0 * ai * bi), rmax)[:, None]  # through each vertex (`_rho`)
            ev, x, _ = _evidence(sc, fillet, *_best(scored(fillet), starts, [(0.0, rmax)]), [rmax])
            r = float(x[0])
            hyps.append((ev, ("fillet", 0.0, 0.0, r)))

        def box(p):
            return _d_box(a, b, p[:, :1], p[:, 1:2]), np.zeros(len(p))

        starts = np.column_stack([ai, bi])  # a box with its inner corner at each point
        ev, x, _ = _evidence(sc, box, *_best(scored(box), starts, [(0.0, e1), (0.0, e2)]), [e1, e2])
        hyps.append((ev, ("box", float(x[0]), float(x[1]), 0.0)))
        # a box off one side by blank paper: its two inner corners at a pair of vertices; the off-side's two edges
        # add 2 x depth to the outline
        for first in (True, False):
            p, q = (ai, bi) if first else (bi, ai)
            i, j = np.nonzero(p[:, None] < p[None, :])
            if len(i) == 0:
                continue
            u, v = (a, b) if first else (b, a)
            eu, ev = ext if first else ext[::-1]

            def off(s, u=u, v=v):
                return _d_off_box(u, v, s[:, :1], s[:, 1:2], s[:, 2:3]), 2.0 * s[:, 2] * (s[:, 1] > s[:, 0])

            starts = np.column_stack([p[i], p[j], (q[i] + q[j]) / 2.0])
            evid, x, _ = _evidence(sc, off, *_best(scored(off), starts, [(0.0, eu), (0.0, eu), (0.0, ev)]),
                                    [eu, eu, ev])
            lo, hi, depth = (float(t) for t in x)
            dims = (hi, depth) if first else (depth, hi)
            hyps.append((evid, ("box", *dims, 0.0)))
    best = max(range(len(hyps)), key=lambda k: (hyps[k][0], -k))  # ties: fewer sizes (listed first)
    return hyps[best]


def label_frame(polygon, shape: tuple[int, int], lum: np.ndarray | None = None) -> LabelFrame:
    """A label's own frame (see the module docstring): `polygon` its outline (page px x, y), `shape` the page's
    (h, w), `lum` the page (where its paper ends: label rule 5; None reads the paper as filling the image)."""
    h, w = int(shape[0]), int(shape[1])
    v = _vertices(polygon)
    pts = _densify(v)
    fit = fit_rectangle(pts, (h, w), None)
    rect = fit.rect
    owner = np.argmax(fit.resp, axis=1)
    runs = _paper(lum, (h, w))
    paper = _paper_curves(rect, runs)
    from_paper = _from_paper(runs, (h, w), pts[:, 0], pts[:, 1])
    edge = {}
    for k, s in enumerate(SIDES):
        mine = owner == k
        edge[s] = bool(mine.any() and np.median(np.maximum(from_paper[s][mine], 0.0)) == 0.0)
    curve = _fit_curves(fit, pts, (h, w))
    curve.update({s: paper[s] for s in SIDES if edge[s]})  # a page-edge side runs along the paper's edge

    def dists(x, y):
        """Per side the inward distance of page points (x, y) from the labelled side (its curve)."""
        straight = rect.distances(x, y)
        al = _along(rect, x, y)
        return {s: straight[s] - _curve_at(rect, curve, s, al[s]) for s in SIDES}
    lo_t, hi_t = rect.ends("top")
    lo_l, hi_l = rect.ends("left")
    perimeter = 2.0 * ((hi_t - lo_t) + (hi_l - lo_l))
    # Each segment's midpoint is scored beside the vertices: the hand's straight stroke between two vertices says the
    # outline runs there, so a shape edge the label does not trace (a box edge floating past the last vertex, an
    # inset's near edge with no stroke along it) costs; the midpoint of the stroke is where it is furthest from both
    # of its vertices.
    q = np.concatenate([v, (v + np.roll(v, -1, axis=0)) / 2.0])
    turn = np.arange(len(q)) < len(v)
    d = dists(q[:, 0], q[:, 1])
    s1_of = np.where(d["top"] <= d["bottom"], "top", "bottom")
    s2_of = np.where(d["left"] <= d["right"], "left", "right")
    # The label's spread: how far its sides stray from straight lines (label rule 8: a straight edge between check
    # points sits up to about 5 px off a bowed rule before the hand adds a point), the spread every kind scores the
    # points at, so a stray of the hand's sides is a side's, not a corner shape's: the vertices' root mean square
    # distance from their own rectangle (the rectangle EM on the vertices, its sd fitted, each vertex weighted by its
    # responsibility for each side), a page-edge side's distance taken from the paper's edge (rule 5), with the
    # rounding to the label's px grid. The densified outline's spread cannot give it, the points between two vertices
    # lying on their segment by construction (too narrow: every jittered square corner would fit a tiny box); nor can
    # the vertices' spread about the curved sides (the curves take up part of the stray, and long title-strip sides
    # would read as boxes a few px deep); a spread fitted with the kinds shrinks onto them.
    fv = fit_rectangle(v, (h, w), None)
    dv, pv = fv.rect.distances(v[:, 0], v[:, 1]), dists(v[:, 0], v[:, 1])
    ev = np.column_stack([pv[s] if edge[s] else dv[s] for s in SIDES])
    rv = fv.resp[:, :4]
    floor = len(v) * np.spacing(float(max(h, w)))  # computational: coordinate rounding (`border`)
    stray = max(math.sqrt(float((rv * ev * ev).sum() / rv.sum())), floor) if rv.sum() > 0 else floor
    sd = math.hypot(stray, _grid(v) / math.sqrt(12.0))
    chosen = {}
    for c in CORNERS:
        m = (s1_of == c[0]) & (s2_of == c[1])
        sc = _OutlineScore(int(m.sum()), sd, perimeter)
        chosen[c] = _corner_kind(d[c[0]][m], d[c[1]][m], turn[m], sc, not (edge[c[0]] or edge[c[1]]),
                                 (hi_l - lo_l, hi_t - lo_t))
    out = {}
    for corner in CORNERS:
        s1, s2 = corner
        kind, da, db, radius = chosen[corner][1]
        if kind == "box":
            depth = _box_inner(rect, lambda s, al: _curve_at(rect, curve, s, al), corner, da, db)
            box = CornerBox(corner, rect.phi, {s1: rect.beta[s1] + depth[s1], s2: rect.beta[s2] + depth[s2]})
            out[corner] = CornerLabel("box", box, 0.0)
        else:
            out[corner] = CornerLabel(kind, None, radius)
    return LabelFrame(rect, edge, out, curve)


def _quadrant(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(i1, i2): the `SIDES` indices of the corner quadrant of points with distances `e` ((N, 4), `SIDES` order)."""
    return np.where(e[:, 0] <= e[:, 1], 0, 1), np.where(e[:, 2] <= e[:, 3], 2, 3)


def _parts(lf: LabelFrame, x, y) -> tuple[np.ndarray, np.ndarray]:
    """(part, side) of page points (x, y) by the label: the part of the label's shape each lies by (`PARTS` codes) in
    the corner quadrant it falls in, and for a side its index in `SIDES` (-1 otherwise)."""
    dc, ds = _dists(lf.rect, lf.curve, x, y)
    e = np.column_stack([dc[s] for s in SIDES])
    es = np.column_stack([ds[s] for s in SIDES])
    i1, i2 = _quadrant(e)
    rows = np.arange(len(e))
    a, b = e[rows, i1], e[rows, i2]
    part = np.zeros(len(e), np.int8)
    side = np.where(a <= b, i1, i2).astype(np.int8)
    for (s1, s2), cl in lf.corners.items():
        mine = (i1 == SIDES.index(s1)) & (i2 == SIDES.index(s2))
        if cl.kind == "box":
            depth_a, depth_b = cl.box.inner[s1] - lf.rect.beta[s1], cl.box.inner[s2] - lf.rect.beta[s2]
            on = mine & (_box_sdf(es[rows, i1] - depth_a, es[rows, i2] - depth_b) < _d_side(a, b))
            part[on] = 1
        elif cl.kind == "fillet":
            on = mine & (_d_fillet(a, b, cl.radius) < _d_side(a, b))
            part[on] = 2
        else:
            continue
        side[on] = -1
    return part, side


def _label_as_frame(lf: LabelFrame, shape) -> Frame:
    """The label's sides as a `Frame` (page-edge sides unframed; each framed side with its curve's tilt and bow), where
    the decision has its snapped frame."""
    h, w = shape
    c = math.cos(math.radians(lf.rect.phi))
    fr = Frame(lf.rect.phi)
    for s in SIDES:
        if not lf.edge[s]:
            c0, slope, bow = lf.curve[s]
            fr.offset[s] = lf.rect.beta[s] + c0 + c * half(s, h, w)
            fr.tilt[s] = math.degrees(math.atan(slope))
            fr.bow[s] = bow
    return fr


# ----------------------------------------------------------------------------------------------------------------- page


def _signed_distance(v: np.ndarray, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(distance, nearest): each point's exact distance to the closed outline through vertices `v`, + inside it (even
    odd rule), and its nearest point on the outline."""
    a, b = v, np.roll(v, -1, axis=0)
    ab = b - a
    l2 = (ab * ab).sum(axis=1)
    dist = np.empty(len(pts))
    near = np.empty((len(pts), 2))
    for k in range(0, len(pts), _POINT_CHUNK):
        p = pts[k:k + _POINT_CHUNK]
        ap = p[:, None, :] - a[None]
        t = np.clip(np.divide((ap * ab).sum(axis=2), l2, out=np.zeros(ap.shape[:2]), where=l2 > 0), 0.0, 1.0)
        q = a[None] + t[..., None] * ab[None]
        d2 = ((p[:, None, :] - q) ** 2).sum(axis=2)
        j = np.argmin(d2, axis=1)
        rows = np.arange(len(p))
        near[k:k + len(p)] = q[rows, j]
        py = p[:, 1:2]
        cross = (a[None, :, 1] > py) != (b[None, :, 1] > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = a[None, :, 0] + (py - a[None, :, 1]) * ab[None, :, 0] / ab[None, :, 1]
        inside = ((cross & (p[:, :1] < xint)).sum(axis=1) % 2) == 1
        dist[k:k + len(p)] = np.where(inside, 1.0, -1.0) * np.sqrt(d2[rows, j])
    return dist, near


def _pieces(lf: LabelFrame, p_net: np.ndarray, shape) -> dict:
    """Per labelled box or fillet corner, the corner piece inside the label's frame (as `corners` takes it inside the
    snapped frame), cropped to its bounding box: ((row, column) origin, bool crop); corners on one piece share it."""
    want = [c for c in CORNERS if lf.corners[c].kind != "square"]
    if not want:
        return {}
    fr = _label_as_frame(lf, shape)
    net_out = np.asarray(p_net[0]) < np.asarray(p_net[1]) + np.asarray(p_net[2])
    lab = corners._labels(net_out, fr, shape)
    geom = corners._Geom(fr, lf.rect.phi, shape)
    objs = ndi.find_objects(lab)
    out, seen = {}, {}
    for c in want:
        at = geom.corner_px(c)
        if at is None or lab[at] == 0:
            continue
        k = int(lab[at])
        if k not in seen:
            sl = objs[k - 1]
            seen[k] = ((sl[0].start, sl[1].start), lab[sl] == k)
        out[c] = seen[k]
    return out


def label_strokes(lf: LabelFrame, lum: np.ndarray) -> dict:
    """Per corner of the label between two framed sides, its printed arc strokes about the label's own sides
    (`corners.strokes`: (faces, angular coverages); no network reading needed, none taken)."""
    shape = tuple(int(n) for n in np.shape(lum))
    geom = corners._Geom(_label_as_frame(lf, shape), lf.rect.phi, shape)
    blank = np.broadcast_to(np.float32(0.0), (3, *shape))
    out = {}
    for c in CORNERS:
        if lf.edge[c[0]] or lf.edge[c[1]]:
            continue
        got = corners.strokes(geom, c, lf.rect, lum, blank)
        out[c] = (np.zeros(0), np.zeros(0)) if got is None else (got[0], got[2])
    return out


def page_measure(sid, fold: int, p_net: np.ndarray, polygon, lum: np.ndarray) -> PageMeasure:
    """What one training page's held-out border shows about its label (see `PageMeasure`): `p_net` (3, h, w) the
    network's held-out chances (`run.chances` of the dev logits, no long-line curve), `polygon` the label's one map
    outline, `lum` the page (its shape)."""
    shape = tuple(int(n) for n in np.shape(lum))
    if tuple(np.shape(p_net)[1:]) != shape:
        raise ValueError(f"chances of shape {np.shape(p_net)[1:]} for a page of {shape}")
    v = _vertices(polygon)
    lf = label_frame(v, shape, lum)
    pts = border_points(network_kept(p_net))
    resid, near = _signed_distance(v, pts)
    part, side = _parts(lf, near[:, 0], near[:, 1])
    return PageMeasure(tuple(sid), int(fold), shape, lf, pts.astype(np.float32), part, side,
                       resid.astype(np.float32), _perimeter(v), _pieces(lf, p_net, shape), v,
                       label_strokes(lf, lum))


# ---------------------------------------------------------------------------------------------------------------- model


def _family(values, groups, scale: str, background=None) -> tuple[Family | None, float]:
    """`spreads.fit_family`, or (None, 0.0) when the values cannot carry a spread (fewer than two distinct)."""
    x = np.asarray(values, np.float64)
    if len(np.unique(x)) < 2:
        return None, 0.0
    return fit_family(x, np.asarray(groups), scale, None if background is None else np.asarray(background))


def _centred(fam: Family | None) -> tuple[Family | None, float]:
    """The family with its median taken off every component, and that median. The median, not the mixture mean: the
    border points' families have heavy tails (a component of a few percent of the side points far inside the map),
    and the mean taken off would move the points' sharp core off the side."""
    if fam is None:
        return None, 0.0
    w, mu, sd = (np.asarray(t, np.float64) for t in (fam.weights, fam.means, fam.sds))
    lo, hi = float(mu.min()), float(mu.max())  # each component holds half its weight below its mean
    # computational: to the float64 spacing of the bracket
    m = lo if lo == hi else brentq(lambda x: float(np.dot(w, norm.cdf((x - mu) / sd))) - 0.5, lo, hi,
                                   xtol=float(np.spacing(max(abs(lo), abs(hi)))))
    return Family(fam.scale, fam.weights, tuple(float(v - m) for v in mu), fam.sds), float(m)


def _next_to(points: np.ndarray, origin, crop: np.ndarray) -> np.ndarray:
    """Bool per border point: 8-adjacent to the piece (as `corners` takes the piece's points)."""
    px, py = points[:, 0].astype(np.int64), points[:, 1].astype(np.int64)
    y0, x0 = origin
    hh, ww = crop.shape
    out = np.zeros(len(points), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = py + dy - y0, px + dx - x0
            ok = (yy >= 0) & (yy < hh) & (xx >= 0) & (xx < ww)
            out[ok] |= crop[yy[ok], xx[ok]]
    return out


def _box_edge_mid(lf: LabelFrame, corner, side: str) -> tuple[float, float]:
    """Page px (x, y) of the middle of the labelled box's edge parallel to `side` (one of the corner's two)."""
    s1, s2 = corner
    other = s2 if side == s1 else s1
    inner = lf.corners[corner].box.inner
    e = {side: inner[side], other: (lf.rect.beta[other] + inner[other]) / 2.0}
    u = e["left"] if "left" in e else -e["right"]
    v = e["top"] if "top" in e else -e["bottom"]
    x, y = Canvas.page(lf.rect.phi, *lf.rect.shape).xy(u, v)
    return x - 0.5, y - 0.5  # px index of a continuous position (`Canvas.uv` puts px centres at +0.5)


def _label_arc_face(lf: LabelFrame, outline: np.ndarray, rect: Rect, corner) -> float:
    """The labelled arc of a fillet corner as a radius about `rect`'s sides (the fitted rectangle's), as `corners`
    measures a printed stroke's face: the median over the arc, weighted by angular extent, of the fillet radius
    (`corners._rho`) through each point of the labelled arc (the densified outline by the arc, in the corner's
    quadrant). NaN when none lies inward of both fitted sides."""
    dens = _densify(outline)
    dc, _ = _dists(lf.rect, lf.curve, dens[:, 0], dens[:, 1])
    i1, i2 = _quadrant(np.column_stack([dc[s] for s in SIDES]))
    part, _ = _parts(lf, dens[:, 0], dens[:, 1])
    mine = (part == 2) & (i1 == SIDES.index(corner[0])) & (i2 == SIDES.index(corner[1]))
    d = rect.distances(dens[mine, 0], dens[mine, 1])
    a, b = d[corner[0]], d[corner[1]]
    ok = (a >= 0) & (b >= 0)
    if not ok.any():
        return math.nan
    rho, ang = corners._rho(a[ok], b[ok]), corners._angle(a[ok], b[ok])
    order = np.argsort(ang, kind="stable")
    rho, ang = rho[order], ang[order]
    edges = np.r_[ang[0], (ang[1:] + ang[:-1]) / 2.0, ang[-1]]
    wt = np.diff(edges)  # each point's share of the arc's angle, between its neighbours' midpoints
    if wt.sum() <= 0:
        return float(np.median(rho))
    k = np.argsort(rho, kind="stable")
    cw = np.cumsum(wt[k])
    return float(rho[k][int(np.flatnonzero(cw >= cw[-1] / 2.0)[0])])


@dataclass(frozen=True)
class SideFit:
    """Pass 1 of `fit_border_model`: `point_side` (centred), its uniform "elsewhere" share, the median taken off it
    and the count of side points it was fitted on."""

    point_side: Family
    elsewhere_share: float
    mean_taken_off: float
    n_points: int


def fit_point_side(measures: list[PageMeasure]) -> SideFit:
    """Pass 1: `point_side` from the border points about the labelled framed sides. A page-edge side's points are the
    network's kept region running out to the scan's edge: its contour px lie on the image's last row or column, where
    the label puts the side (label rule 5), as no printed side's points do: pooled in, they would make the family's
    sharp core."""
    if not measures:
        raise ValueError("no measured pages: nothing to fit a border model on")
    framed = [np.array([not m.label.edge[s] for s in SIDES] + [False]) for m in measures]
    on_side = [(m.part == 0) & f[m.side] for m, f in zip(measures, framed)]
    vals = np.concatenate([m.resid[s].astype(np.float64) for m, s in zip(measures, on_side)])
    groups = np.concatenate([np.full(int(s.sum()), m.fold) for m, s in zip(measures, on_side)])
    back = np.concatenate([_bg(m, int(s.sum())) for m, s in zip(measures, on_side)])
    fam, side_else = _family(vals, groups, "px", back)
    point_side, side_mean = _centred(fam)
    if point_side is None:
        raise ValueError("no border point lies by a labelled side: no rectangle can be fitted")
    return SideFit(point_side, float(side_else), float(side_mean), len(vals))


def _bg(m: PageMeasure, n: int) -> np.ndarray:
    """The uniform "elsewhere" density of `n` of the page's border points: the outline's length over the page's area."""
    return np.full(n, m.outline_len / (m.shape[0] * m.shape[1]))


def _off_share(fam: Family | None, share: float, values, background) -> float:
    """`side_off`: the chance the network's edge says nothing about a side, as the posterior predictive of the uniform
    component's count (Jeffreys prior, as `edge_share`): (sum_i r_i + 1/2) / (n + 1), r_i value i's responsibility
    for the uniform under the fitted family (weight 1 - share) beside the uniform (weight share, density
    `background[i]`), n the number of values. The maximum likelihood share alone falls to 0 when the family's tails
    take every value, which would make the edge being off impossible."""
    x, bg = np.asarray(values, np.float64), np.asarray(background, np.float64)
    r = np.zeros(len(x))
    if fam is not None and share > 0:
        with np.errstate(divide="ignore"):
            lu = math.log(share) + np.log(bg)
            lf = (np.log1p(-share) if share < 1 else -np.inf) + fam.logpdf(x)
        r = np.exp(lu - np.logaddexp(lu, lf))
    return float((r.sum() + 0.5) / (len(x) + 1))


AXES = year.AXES  # an axis's two sides, its page-shape index


def _frame_sizes(m: PageMeasure) -> dict[str, float]:
    """The labelled frame's size (px) per axis whose two sides are both on rules (not the page edge): the distance
    between the label's two sides along its own rectangle (each side keeps e - beta >= 0, so the width is
    -(beta_left + beta_right))."""
    b = m.label.rect.beta
    return {a: -(b[s1] + b[s2]) for a, (s1, s2, _) in AXES.items() if not (m.label.edge[s1] or m.label.edge[s2])}


def _year_fields(measures: list[PageMeasure]) -> tuple[Family | None, dict, dict, dict]:
    """(year_size, free, fitted_on["year_size"], free counts) of the labelled frames (design section 2).

    `year_size`: per series (`sid[0]`) and axis with two or more sheets ruled on both sides of it, each size's
    residual about the series' mean on that axis times sqrt(n / (n - 1)) (n that series' count on that axis: the
    residual's own variance is (n - 1) / n of a size's about the true mean, so the scaled residuals are draws of the
    sheet-to-sheet spread), widths and heights pooled, fitted by `fit_family` over the page folds. An axis with a
    page-edge side is left out (its size is censored: design section 2). `free`: per axis the predictive of
    log(frame size / page size on that axis) over every frame ruled on both sides of it."""
    by = {}  # (series, axis) -> [(size, fold)]
    free_v = {a: [] for a in AXES}
    for m in measures:
        for a, size in _frame_sizes(m).items():
            by.setdefault((m.sid[0], a), []).append((size, m.fold))
            free_v[a].append(math.log(size / m.shape[AXES[a][2]]))
    res, folds, series = [], [], {}
    for (name, a), rows in sorted(by.items()):
        series.setdefault(name, dict.fromkeys(AXES, 0))[a] = len(rows)
        n = len(rows)
        if n < 2:
            continue
        sizes = np.array([s for s, _ in rows])
        res.extend((sizes - sizes.mean()) * math.sqrt(n / (n - 1)))
        folds.extend(g for _, g in rows)
    year_size = _family(res, folds, "px")[0] if res else None
    free = {a: spreads.Predictive.of(np.array(v), "log share") for a, v in free_v.items()}
    return year_size, free, {"series": series, "values": len(res)}, {a: len(v) for a, v in free_v.items()}


# ------------------------------------------------------------------------------------- the year model on the labels

_FIXED_POINT_TOL = 1e-12  # computational: a fixed point's iterate moving by under this (absolute) has stopped
_FIXED_POINT_CAP = 200  # computational: steps before an iteration that has not stopped raises


def _label_sheet(m: PageMeasure) -> year.SheetSides:
    """The labelled frame as the year model's input: per axis exactly one pair, its labelled spacing, censored where
    the label marks either side the page edge (`label.edge`), pair score 0 (the label is read, not scored)."""
    b = m.label.rect.beta
    cands, pairs = {}, {}
    for a, (s1, s2, _) in AXES.items():
        d = -(b[s1] + b[s2])
        for s, pos in ((s1, 0.0), (s2, d)):
            edge = bool(m.label.edge[s])
            cands[s] = [Candidate("page edge" if edge else "rule", pos, None if edge else 0, 1.0, 0.0, 0.0)]
        cens = bool(m.label.edge[s1] or m.label.edge[s2])
        pairs[a] = year.AxisPairs(np.array([d]), np.zeros(1), np.array([cens]), np.zeros(1, np.int64),
                                  np.zeros(1, np.int64))
    return year.SheetSides(tuple(m.sid), (int(m.shape[0]), int(m.shape[1])), cands, pairs["width"], pairs["height"])


def _year_only_model(year_size, free: dict, overhang, e: float) -> BorderModel:
    """A border model holding only the year's fields (all `year.infer_year` reads)."""
    return BorderModel(None, None, None, None, None, None, 0.0, {}, None, None, {}, {}, None, year_size=year_size,
                       free_width=free["width"], free_height=free["height"], exception_share=float(e),
                       overhang=overhang)


def _censored(sh: year.SheetSides) -> bool:
    return bool(sh.width.censored.any() or sh.height.censored.any())


def _labelled_series(measures: list[PageMeasure], uncensored: bool = False) -> dict[str, list[year.SheetSides]]:
    """The labelled sheets as the year model's input, by series, of the series with two or more labelled sheets (a
    lone sheet carries no evidence on the exception share: `exception_share_field`); `uncensored`: only the sheets
    with no page-edge side (with no overhang measured a page-edge sheet's spacing carries no evidence on sharing)."""
    by = {}
    for m in measures:
        sh = _label_sheet(m)
        if not (uncensored and _censored(sh)):
            by.setdefault(m.sid[0], []).append(sh)
    return {k: v for k, v in sorted(by.items()) if len(v) >= 2}


def _shares_given(series: dict, model: BorderModel) -> dict[tuple, float]:
    """Each labelled sheet's P(shares | data) under the year model (`year.infer_year` per series)."""
    out = {}
    for sheets in series.values():
        y = year.infer_year(sheets, model)
        out.update({sh.sid: y.sheets[sh.sid].shares for sh in sheets})
    return out


def _share_step(series: dict, n: int, year_size, free: dict, overhang, e: float) -> tuple[float, dict]:
    """One step of e's fixed point: (sum_s (1 - P_s(shares)) + 1/2) / (n + 1) under e, and the P_s."""
    p = _shares_given(series, _year_only_model(year_size, free, overhang, e))
    return (sum(1.0 - v for v in p.values()) + 0.5) / (n + 1), p


def exception_share_field(measures: list[PageMeasure], year_size: Family | None, free: dict,
                          overhang) -> tuple[float, dict]:
    """(exception_share, fitted_on["exception_share"]) of the labelled frames under a given overhang: the labelled
    sheets' posterior expected count of exceptions under the year model itself, with `edge_share`'s Jeffreys
    predictive,

        e = (sum_s (1 - P_s(shares)) + 1/2) / (n + 1),

    over the n labelled sheets whose series has at least one other labelled sheet, P_s from `year.infer_year` run per
    series on the labels (`_label_sheet`: each labelled sheet with exactly one pair per axis, its labelled spacing,
    censored where the label marks a side the page edge; pair score 0) under the measured `year_size`, free size
    `free` ({"width", "height"}), `overhang` and e itself. e enters `infer_year`, so it is iterated from the
    zero-count value 1/2 / (n + 1) to its fixed point (computational stop: a step under `_FIXED_POINT_TOL`; raises
    after `_FIXED_POINT_CAP` steps). A sheet alone in its series carries no evidence: its P(shares) is the prior
    1 - e, so it would add e to the count and 1 to n, which leaves the fixed point unchanged (e (n + 1) = sum + 1/2
    either way); it is left out. With no `year_size` there is no year model and no sheet's P is measured: every sheet
    is as a lone one, and e is the Jeffreys predictive of no evidence, 1/2. With no `overhang` (no labelled page-edge
    axis has a reference to measure it on) a page-edge sheet's spacing is a crop of unknown size, no evidence on
    whether it shares: those sheets are left out like lone ones (the year model would read their censored spacing as
    impossible for a sharing sheet and count each as an exception), and the count is over the rest.

    f_k (`year_size`) is measured assuming every labelled sheet shares its year's frame (`_year_fields`): a known
    remainder."""
    series = _labelled_series(measures, uncensored=overhang is None)
    n = sum(len(v) for v in series.values())
    if year_size is None or n == 0:
        return 0.5, {"sheets": n, "note": "no year model on the labels: the Jeffreys predictive of no evidence"}
    e = 0.5 / (n + 1)
    for it in range(1, _FIXED_POINT_CAP + 1):
        new, p = _share_step(series, n, year_size, free, overhang, e)
        done = abs(new - e) < _FIXED_POINT_TOL
        e = new
        if done:
            return float(e), _share_on(series, p, n, it)
    raise ValueError(f"exception_share_field: no fixed point after {_FIXED_POINT_CAP} steps (e {e})")


def _share_on(series: dict, p: dict, n: int, steps: int) -> dict:
    return {"sheets": n, "series": {k: len(v) for k, v in series.items()}, "steps": steps,
            "expected_exceptions": float(sum(1.0 - v for v in p.values())),
            "p_shares": {f"{sid[0]}/{sid[1]}": float(v) for sid, v in sorted(p.items())},
            "exceptions (P(shares) < 1/2)": [f"{sid[0]}/{sid[1]}" for sid, v in sorted(p.items()) if v < 0.5]}


# ------------------------------------------------------------------------------ the overhang under the year model

@dataclass(frozen=True)
class OverhangValue:
    """A labelled axis with a page-edge side and a reference (`_overhang_values`): `x` = W_ref - `d`, W_ref the mean
    labelled size on that axis of the series' other labelled sheets ruled on both its sides (`n_ref` of them), `d`
    its labelled spacing (px), `page` the page's side on that axis (px)."""

    series: str
    sid: str
    axis: str
    x: float
    d: float
    n_ref: int
    page: float


def _overhang_values(measures: list[PageMeasure]) -> tuple[list[OverhangValue], list]:
    """Every labelled axis with a page-edge side whose series has another labelled sheet ruled on both sides of that
    axis (`OverhangValue`; none dropped: x <= 0 is data, a sheet a little wider than its reference or an exception),
    and those with no such sheet."""
    sizes = {}
    for m in measures:
        for a, size in _frame_sizes(m).items():
            sizes.setdefault((m.sid[0], a), []).append((tuple(m.sid), size))
    vals, no_ref = [], []
    for m in measures:
        b = m.label.rect.beta
        for a, (s1, s2, dim) in AXES.items():
            if not (m.label.edge[s1] or m.label.edge[s2]):
                continue
            refs = [x for sid, x in sizes.get((m.sid[0], a), []) if sid != tuple(m.sid)]
            if not refs:
                no_ref.append([*m.sid, a])
                continue
            d = -(b[s1] + b[s2])
            vals.append(OverhangValue(m.sid[0], m.sid[1], a, float(np.mean(refs)) - d, d, len(refs),
                                      float(m.shape[dim])))
    return vals, no_ref


class ImproperPosterior(ValueError):
    """The overhang's posterior does not fall under eps of its peak in some direction of (mu, log sigma) however far
    its grid is widened (`overhang_posterior`): it is not proper on these values."""


_OH_DLOG = 1.0 / 32  # computational: the o-cells' log width (h's density moves ~3% across one), / `fine`
_OH_DPX = 1.0 / 8  # computational: o-cells at most this share of f's narrowest sd wide (out to f's reach), / `fine`
_OH_COARSE = 48  # computational: points a side of the grids that locate the posterior, x `fine`
_OH_STEP = 0.5  # computational: the final grid's step in posterior sds on each axis, / `fine` (on the labels 1 sd moved
#   h's 10% quantile by 3%, 0.5 -> 0.25 by 1e-6)
_OH_BLOCK = 256  # computational: grid points per block of the o-cell sums (memory only)
_OH_DX = 1.0 / 2  # computational: the x-cells of the Fisher information at most this share of f's narrowest sd wide
_OH_REACH = 4.0  # computational: the final grid's first reach from the peak in posterior sds (then doubled)
_OH_WIDEN = 40  # computational: doublings of the grid a side before a posterior still over eps there raises


@dataclass
class _OhLik:
    """The overhang likelihood's pieces on the o-cells: `edges` (0 first), `lf` (values, K + 1, cells) per value the
    log mean density over each cell of f'_k(o - x_i) (K rows) and of g_i(d_i + o) (last row), `groups` the values'
    indices per series-axis group, `log_pi` the components' log weights; for the prior (`log_prior`), per value the
    chance of each x-cell given o at each o-cell's middle, `kf` (values, cells, x-cells) a sharing sheet's (x = o -
    eps, eps ~ f'_k, mixed over k by pi_k) and `kg` an exception's (x = W_ref + o - S, S ~ g_i)."""

    edges: np.ndarray
    lf: np.ndarray
    groups: list[list[int]]
    log_pi: np.ndarray
    kf: np.ndarray
    kg: np.ndarray

    def log_prior(self, mu: np.ndarray, ls: np.ndarray, e: float) -> np.ndarray:
        """The Jeffreys prior of the observed values, log sqrt det I(mu, log sigma), up to a constant: I the Fisher
        information of the labels' x values summed over the values, each value's x distributed as its per-value
        likelihood mixed over k, (1 - e) sum_k pi_k (f'_k * h)(x) + e (g_i * h)(W_ref,i - x), binned on the x-cells
        (the information of x read to its cell: computational, it converges as the cells are refined). Each bin's
        chance and its derivatives in mu and log sigma are sums over the o-cells of h's mass there (and its
        derivatives, exact: normal densities at the cells' edges) times the bin's chance given o at the cell's
        middle. The information is taken in the coordinates (c, t) = (-mu / S, log sigma), S = sqrt(sigma^2 + 1)
        (`_cell_mass_grad`), the prior in (mu, log sigma) its root determinant over the Jacobian S (Jeffreys's prior
        is the same in any coordinates): as sigma -> inf every direction but c's changes the x values' distribution
        less and less, and in (mu, log sigma) the determinant of the nearly rank-one I would cancel to float64's
        resolution, in (c, t) its terms stay apart (computational: exact either way). The masses and gradients are
        scaled together to at most 1 a point (I scales as their scale, its determinant as its square, taken back in
        logs), so that no G^2 / P overflows where all of h's mass on the cells underflows. -inf where the information
        is singular."""
        lo = np.log(self.edges[1:])
        ks = [(1.0 - e) * self.kf[i] + e * self.kg[i] for i in range(len(self.kf))]
        out = np.empty(len(mu))
        for j0 in range(0, len(mu), _OH_BLOCK):
            mb, sb = mu[j0:j0 + _OH_BLOCK], np.exp(ls[j0:j0 + _OH_BLOCK])
            m, d_c, d_t, log_s = _cell_mass_grad(lo, mb, sb)
            sc = np.maximum.reduce([np.abs(d_c).max(axis=1), np.abs(d_t).max(axis=1), m.max(axis=1)])
            sc = np.where(sc > 0, sc, 1.0)
            m, d_c, d_t = m / sc[:, None], d_c / sc[:, None], d_t / sc[:, None]
            aa, ab, bb = (np.zeros(len(mb)) for _ in range(3))
            for k in ks:
                pk, ak, bk = m @ k, d_c @ k, d_t @ k
                rp = np.sqrt(pk)
                ak = np.divide(ak, rp, out=np.zeros_like(ak), where=pk > 0)  # G / sqrt(P): no 1 / P to overflow
                bk = np.divide(bk, rp, out=np.zeros_like(bk), where=pk > 0)
                aa += (ak * ak).sum(axis=1)
                ab += (ak * bk).sum(axis=1)
                bb += (bk * bk).sum(axis=1)
            det = aa * bb - ab * ab
            with np.errstate(divide="ignore", invalid="ignore"):
                out[j0:j0 + _OH_BLOCK] = np.where(det > 0, 0.5 * np.log(det) + np.log(sc) - log_s, -np.inf)
        return out

    def log_mass(self, mu: np.ndarray, ls: np.ndarray) -> np.ndarray:
        """(points, cells) log of the normal on log o at (mu, log sigma)'s mass over each o-cell (`_log_cell_mass`)."""
        return _log_cell_mass(np.log(self.edges[1:]), mu, np.exp(ls))

    def terms(self, mu: np.ndarray, ls: np.ndarray) -> np.ndarray:
        """(points, values, K + 1) log of each value's share terms (f'_k * h)(x_i) and exception term (g_i * h)(d_i)
        at each (mu, log sigma): sums over the o-cells as matrix products about each row's largest term, a sum under
        `year._TINY_SUM` redone in logs (computational: exact, as `year.infer_year`'s sums)."""
        rows = self.lf.reshape(-1, self.lf.shape[2])
        bm = rows.max(axis=1)
        eb = np.exp(rows - bm[:, None])
        out = np.empty((len(mu), len(rows)))
        for j0 in range(0, len(mu), _OH_BLOCK):
            lm = self.log_mass(mu[j0:j0 + _OH_BLOCK], ls[j0:j0 + _OH_BLOCK])
            am = lm.max(axis=1)
            with np.errstate(divide="ignore", under="ignore"):
                s = np.exp(lm - am[:, None]) @ eb.T
                blk = np.log(s) + am[:, None] + bm[None, :]
            tiny = s < year._TINY_SUM
            for r in np.nonzero(tiny.any(axis=0))[0]:
                js = np.nonzero(tiny[:, r])[0]
                blk[js, r] = year._lse(lm[js] + rows[r][None, :], axis=1)
            out[j0:j0 + _OH_BLOCK] = blk
        return out.reshape(len(mu), *self.lf.shape[:2])

    def log_lik(self, t: np.ndarray, e: float) -> np.ndarray:
        """The labels' log likelihood at each point from its `terms` (points, values, K + 1): the sum over groups G
        of log sum_k pi_k prod_{i in G} [(1 - e) (f'_k * h)(x_i) + e (g_i * h)(d_i)]."""
        with np.errstate(divide="ignore"):
            v = np.logaddexp(math.log1p(-e) + t[..., :-1], math.log(e) + t[..., -1:])  # (points, values, K)
        out = np.zeros(t.shape[0])
        for g in self.groups:
            out += year._lse(self.log_pi[None, :] + v[:, g, :].sum(axis=1), axis=1)
        return out


_SLIVER = 1e-3  # computational: a cell this small a share of the normal's sd (and of its distance to it) is a sliver


def _log_cell_mass(lo: np.ndarray, mu: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """(points, cells) log mass of the normal on log o (mu, sig) over the o-cells [0, e^lo[0]], [e^lo[c - 1],
    e^lo[c]]. Computational, exact however wide or narrow the normal: the first cell and any cell that is not a
    sliver from the nearer tails in logs (`log_ndtr`, the difference by expm1); a sliver (half-width h = (lo[c] -
    lo[c - 1]) / 2 sig and h |z_m| both under `_SLIVER`, z_m its middle's z) as phi(z_m) 2h (1 + He_2(z_m) h^2 / 6 +
    He_4 h^4 / 120 + He_6 h^6 / 5040), the integral of phi(z_m + v) = phi(z_m) sum_n He_n(-z_m) v^n / n! over |v| < h
    (the next term under 1e-24 of the sum there), where the tails' difference would cancel."""
    sg = sig[:, None]
    z = (lo[None, :] - mu[:, None]) / sg
    za, zb = z[:, :-1], z[:, 1:]
    flip = za > 0
    a, b = np.where(flip, -zb, za), np.where(flip, -za, zb)
    la, lb = log_ndtr(a), log_ndtr(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        gen = np.where(np.isneginf(lb) | (la >= lb), -np.inf, lb + np.log(-np.expm1(la - lb)))
        h = (np.diff(lo) / 2)[None, :] / sg
        zm = (((lo[:-1] + lo[1:]) / 2)[None, :] - mu[:, None]) / sg
        x2, h2 = zm * zm, h * h
        ser = (-0.5 * x2 - 0.5 * math.log(2 * math.pi) + np.log(2 * h)
               + np.log1p((x2 - 1) * h2 / 6 + (x2 * x2 - 6 * x2 + 3) * h2 * h2 / 120
                          + (x2 * x2 * x2 - 15 * x2 * x2 + 45 * x2 - 15) * h2 * h2 * h2 / 5040))
    rest = np.where((h < _SLIVER) & (np.abs(zm) * h < _SLIVER), ser, gen)
    return np.concatenate([log_ndtr(z[:, :1]), rest], axis=1)


def _cell_mass_grad(lo: np.ndarray, mu: np.ndarray, sig: np.ndarray):
    """(mass, d mass / d c, d mass / d t, S), the first three (points, cells), of the normal on log o (mu, sig) over the
    o-cells [0, e^lo[0]], [e^lo[c - 1], e^lo[c]], the derivatives in the coordinates c = -mu / S, t = log sigma, S =
    sqrt(sigma^2 + 1) (`_OhLik.log_prior`): with z = (lo - mu) / sigma at each edge, dz/dc = S / sigma and dz/dt =
    -(lo - mu / S^2) / sigma, so d mass = phi(zb) dzb - phi(za) dza. Computational, without cancellation however wide
    or narrow the normal: the mass `_log_cell_mass`'s; phi(zb) - phi(za) from the edge nearer the middle times expm1
    of the exponents' difference ((zb - za) from the edges' log difference), and d mass / dt as phi(zb) (dzb - dza) +
    (phi(zb) - phi(za)) dza, dzb - dza = -(zb - za) exactly."""
    sg = sig[:, None]
    log_s = np.logaddexp(2 * np.log(sig), 0.0) / 2
    s_over = np.exp(np.logaddexp(0.0, -2 * np.log(sig)) / 2)[:, None]  # S / sigma
    m_s2 = (mu / np.exp(2 * log_s))[:, None]  # mu / S^2
    z = (lo[None, :] - mu[:, None]) / sg  # the upper edges; the first cell's lower edge is -inf
    zt = -(lo[None, :] - m_s2) / sg  # dz/dt at each upper edge
    dz = np.diff(lo)[None, :] / sg
    za, zb = z[:, :-1], z[:, 1:]
    mass = np.exp(_log_cell_mass(lo, mu, sig))
    c = 1.0 / math.sqrt(2.0 * math.pi)
    base_a = np.abs(za) <= np.abs(zb)
    zs = np.where(base_a, za, zb)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        q = -dz * (za + zb) / 2  # -(zb^2 - za^2) / 2
        phs = c * np.exp(-0.5 * zs * zs)
        em = np.where(base_a, np.expm1(q), np.expm1(-q))
        dphi = np.where(base_a, phs * em, -phs * em)  # phi(zb) - phi(za)
        phb = c * np.exp(-0.5 * zb * zb)
        d_t = phb * -dz + dphi * zt[:, :-1]
    p0 = c * np.exp(-0.5 * z[:, 0] ** 2)
    d_c = np.concatenate([p0[:, None], dphi], axis=1) * s_over
    d_t = np.concatenate([(p0 * zt[:, 0])[:, None], d_t], axis=1)
    return mass, np.nan_to_num(d_c), np.nan_to_num(d_t), log_s


def _oh_lik(values: list[OverhangValue], fam: Family, free: dict, fine: float) -> _OhLik:
    """The o-cells and each value's log mean densities on them (`overhang_posterior`)."""
    sp = np.array([[s * math.sqrt(1 + 1 / v.n_ref) for s in fam.sds] for v in values])  # f'_k's sd per value
    s_min = float(sp.min())
    reach = max(v.x + max(m + s * year._Z_EPS for m, s in zip(fam.means, r)) for v, r in zip(values, sp))
    g_hi = []
    for v in values:
        mu_g, sc_g, df_g = year._pred_args(free[v.axis])
        g_hi.append(v.page * math.exp(mu_g - float(stdtrit(df_g, year._EPS)) * sc_g) - v.d)
    o_lo = s_min / 1024 / fine
    o_hi = max(reach, max(g_hi), 2 * o_lo)
    dlog, dpx = _OH_DLOG / fine, s_min * _OH_DPX / fine
    o_sw = min(max(dpx / dlog, 2 * o_lo), o_hi)  # where a cell even in log o grows wider than dpx
    parts = [np.array([0.0]), o_lo * np.exp(dlog * np.arange(math.ceil(math.log(o_sw / o_lo) / dlog) + 1))]
    top = float(parts[-1][-1])
    lin_hi = min(reach, o_hi)
    if lin_hi > top:
        parts.append(top + dpx * np.arange(1, math.ceil((lin_hi - top) / dpx) + 1))
        top = float(parts[-1][-1])
    if o_hi > top:
        parts.append(top * np.exp(dlog * np.arange(1, math.ceil(math.log(o_hi / top) / dlog) + 1)))
    edges = np.concatenate(parts)
    a, b = edges[:-1], edges[1:]
    lw = np.log(b - a)
    lf = np.empty((len(values), len(fam.sds) + 1, len(a)))
    for i, (v, r) in enumerate(zip(values, sp)):
        for k, (m, s) in enumerate(zip(fam.means, r)):
            lf[i, k] = year._log_gauss_mass((a - v.x - m) / s, (b - v.x - m) / s) - lw
        mu_g, sc_g, df_g = year._pred_args(free[v.axis])
        lf[i, -1] = year._log_cell_mass((np.log((v.d + edges) / v.page) - mu_g) / sc_g, df_g) - lw
    keys = sorted({(v.series, v.axis) for v in values})
    groups = [[i for i, v in enumerate(values) if (v.series, v.axis) == k] for k in keys]
    with np.errstate(divide="ignore"):
        log_pi = np.log(np.asarray(fam.weights, np.float64))
    # the x-cells of the prior's Fisher information: even, `_OH_DX` of f's narrowest sd wide, from where a sharing
    # sheet's x can fall with o at 0 out to f's reach, then even in log x out to o's last cell, a tail cell each end
    dx = s_min * _OH_DX / fine
    x_lo = -max(max(m + s * year._Z_EPS for m, s in zip(fam.means, r)) for r in sp)
    x_hi = max(reach, x_lo + dx)
    xs = [x_lo + dx * np.arange(math.ceil((x_hi - x_lo) / dx) + 1)]
    x_top = float(xs[-1][-1])
    if x_top <= 0:
        xs.append(np.array([max(o_lo, dx)]))
        x_top = float(xs[-1][-1])
    if edges[-1] > x_top:
        xs.append(x_top * np.exp(dlog * np.arange(1, math.ceil(math.log(edges[-1] / x_top) / dlog) + 1)))
    xe = np.concatenate([[-np.inf], *xs, [np.inf]])
    xa, xb = xe[:-1], xe[1:]
    mid = (a + b) / 2
    pi = np.asarray(fam.weights, np.float64)
    kf = np.zeros((len(values), len(a), len(xa)))
    kg = np.empty((len(values), len(a), len(xa)))
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, (v, r) in enumerate(zip(values, sp)):
            for w, m, sd in zip(pi, fam.means, r):  # eps = o - x in [o - xb, o - xa]
                za = (mid[:, None] - xb[None, :] - m) / sd
                zb = (mid[:, None] - xa[None, :] - m) / sd
                kf[i] += w * np.where(za > 0, ndtr(-za) - ndtr(-zb), ndtr(zb) - ndtr(za))
            mu_g, sc_g, df_g = year._pred_args(free[v.axis])
            w_ref = v.x + v.d  # S = W_ref + o - x in [W_ref + o - xb, W_ref + o - xa]
            sa, sb = w_ref + mid[:, None] - xb[None, :], w_ref + mid[:, None] - xa[None, :]
            za = np.where(sa > 0, (np.log(np.where(sa > 0, sa, 1.0) / v.page) - mu_g) / sc_g, -np.inf)
            zb = np.where(sb > 0, (np.log(np.where(sb > 0, sb, 1.0) / v.page) - mu_g) / sc_g, -np.inf)
            za, zb = np.where(np.isposinf(sa), np.inf, za), np.where(np.isposinf(sb), np.inf, zb)
            kg[i] = np.where(za > 0, stdtr(df_g, -za) - stdtr(df_g, -zb), stdtr(df_g, zb) - stdtr(df_g, za))
    return _OhLik(edges, lf, groups, log_pi, np.maximum(kf, 0.0), np.maximum(kg, 0.0))


@dataclass
class _OhGrid:
    """A grid in (mu, log sigma): `mu`, `ls` its points (flattened, first axis major), `t` their `_OhLik.terms`,
    `shape` (points on the first axis, on the second), `box` (mu lo, mu hi, log sigma lo, log sigma hi), `lj` each
    point's log cell area in (mu, log sigma) (0: equal cells)."""

    mu: np.ndarray
    ls: np.ndarray
    t: np.ndarray
    shape: tuple[int, int]
    box: tuple[float, float, float, float]
    lj: np.ndarray | float = 0.0


def _oh_grid(lik: _OhLik, box, n_mu: int, n_ls: int) -> _OhGrid:
    m, s = np.meshgrid(np.linspace(box[0], box[1], n_mu), np.linspace(box[2], box[3], n_ls), indexing="ij")
    return _OhGrid(m.ravel(), s.ravel(), lik.terms(m.ravel(), s.ravel()), (n_mu, n_ls), tuple(map(float, box)))


def _plateau(lik: _OhLik, e: float) -> float:
    """The labels' log likelihood where h degenerates, its limit as sigma -> 0 (at any mu) and as mu -> -inf (at any
    sigma): h a point mass in one o-cell, the largest over the cells (the first cell, [0, o_lo], is mu -> -inf)."""
    return float(lik.log_lik(np.moveaxis(lik.lf, 2, 0), e).max())


def _oh_post(lik: _OhLik, g: _OhGrid, e: float) -> np.ndarray:
    """The log posterior (up to a constant) at the grid's points: log likelihood + log Jeffreys prior."""
    return lik.log_lik(g.t, e) + lik.log_prior(g.mu, g.ls, e)


def _oh_peak(lik: _OhLik, e: float, box: list[float], n: int) -> tuple[float, np.ndarray]:
    """The posterior's peak (log) and where: from the best of an n x n grid on `box`, Nelder-Mead on (mu, log sigma)
    to float64's resolution of the log (computational: it bounds the peak from below, exactly at convergence)."""
    g = _oh_grid(lik, box, n, n)
    lp = _oh_post(lik, g, e)
    j = int(np.argmax(lp))

    def neg(v):
        mu, ls = np.array([v[0]]), np.array([v[1]])
        return -float(lik.log_lik(lik.terms(mu, ls), e)[0] + lik.log_prior(mu, ls, e)[0])

    r = minimize(neg, np.array([g.mu[j], g.ls[j]]), method="Nelder-Mead",
                 options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000})
    return max(-float(r.fun), float(lp[j])), (r.x if -r.fun >= lp[j] else np.array([g.mu[j], g.ls[j]]))


def _oh_box(lik: _OhLik) -> list[float]:
    """The data's box in (mu, log sigma): mu over the o-cells' range in log o, log sigma from the narrowest cell's log
    width to the range's width."""
    lo_c = np.log(lik.edges[1:])
    return [float(lo_c[0]), float(lo_c[-1]), float(np.log(np.diff(lo_c).min())), float(np.log(lo_c[-1] - lo_c[0]))]


_SIDES = ("mu down", "mu up", "log sigma down", "log sigma up")


def _edge_rel(lp: np.ndarray, top: float) -> list[float]:
    """The posterior's largest value on each side of a grid (`_SIDES`), less the peak (logs)."""
    return [float(lp[0].max()) - top, float(lp[-1].max()) - top, float(lp[:, 0].max()) - top,
            float(lp[:, -1].max()) - top]


class _Ridge:
    """Coordinates (c, t) about the peak `at`: t = log sigma, c = (at[0] - mu) / S(t), S = sqrt(sigma^2 + sigma_0^2)
    (sigma_0 the peak's): where sigma >> sigma_0 the share of h's sd its median sits under the peak's, along which the
    posterior's tails run straight (mu -> -inf with sigma ~ |mu|: h a share Phi(c) of its mass at o -> 0; sigma -> inf
    at fixed mu: c -> 0); where sigma << sigma_0 mu itself in units of sigma_0 (as sigma -> 0 the posterior spreads
    over mu, h a point mass at any value). Steps `dc`, `dt`; each point's cell area in (mu, log sigma) is S(t) dc dt
    (the Jacobian of (mu, log sigma) in (c, t))."""

    def __init__(self, at, dc: float, dt: float):
        self.at, self.dc, self.dt = (float(at[0]), float(at[1])), float(dc), float(dt)

    def points(self, kc: np.ndarray, kt: np.ndarray):
        c, t = self.dc * kc, self.at[1] + self.dt * kt
        log_s = np.logaddexp(2 * t, 2 * self.at[1]) / 2
        return self.at[0] - c * np.exp(log_s), t, log_s + math.log(self.dc * self.dt)


def _oh_scales(lik: _OhLik, e: float, at, box: list[float], n: int) -> list[float]:
    """The posterior's sds about its peak (the grid's scale only: computational), from n x n grids about the peak at
    8 sds a side, from the data's box, until they move under a tenth."""
    sd = None
    b = box
    for _ in range(_OH_WIDEN):
        g = _oh_grid(lik, b, n, n)
        lp = _oh_post(lik, g, e)
        p = np.exp(lp - lp.max())
        p /= p.sum()
        new = [math.sqrt(float(p @ (v - float(p @ v)) ** 2)) for v in (g.mu, g.ls)]
        steps = [(b[1] - b[0]) / (n - 1), (b[3] - b[2]) / (n - 1)]
        new = [max(v, st / 2) for v, st in zip(new, steps)]  # under a step: resolved to the step's half
        if sd is not None and all(abs(x - y) < 0.1 * y for x, y in zip(new, sd)):
            return new
        sd = new
        b = [at[0] - 8 * sd[0], at[0] + 8 * sd[0], at[1] - 8 * sd[1], at[1] + 8 * sd[1]]
    raise ValueError("overhang_posterior: the posterior's scale did not settle")


def _oh_locate(lik: _OhLik, e: float, fine: float, pad: float) -> _OhGrid:
    """The final grid (`overhang_posterior`): the peak; the posterior's sds there (`_oh_scales`); a lattice even in
    the ridge coordinates (`_Ridge`) through the peak, `_OH_STEP` / fine of those sds a step, out `_OH_REACH` sds each
    side, each side's reach doubled until the largest cell mass on that side is under eps of the largest (raises
    `ImproperPosterior` after `_OH_WIDEN` doublings), and `pad` sds more each side (a superset)."""
    box = _oh_box(lik)
    n = max(8, round(_OH_COARSE * fine))
    floor = math.log(year._EPS)
    peak, at = _oh_peak(lik, e, box, n)
    sd = _oh_scales(lik, e, at, box, n)
    step = _OH_STEP / fine
    rd = _Ridge(at, step * sd[0] / (math.sqrt(2) * math.exp(at[1])), step * sd[1])
    k1 = math.ceil(_OH_REACH / step)
    ext = [k1] * 4  # lattice steps from the peak: c up (mu down), c down (mu up), t down, t up

    def line(side):
        if side < 2:
            kt = np.arange(-ext[2], ext[3] + 1, dtype=np.float64)
            kc = np.full(len(kt), ext[0] if side == 0 else -ext[1], dtype=np.float64)
        else:
            kc = np.arange(-ext[1], ext[0] + 1, dtype=np.float64)
            kt = np.full(len(kc), -ext[2] if side == 2 else ext[3], dtype=np.float64)
        mu, ls, lj = rd.points(kc, kt)
        with np.errstate(all="ignore"):
            lp = lik.log_lik(lik.terms(mu, ls), e) + lik.log_prior(mu, ls, e) + lj
        return float(np.max(lp))  # nan where float64 cannot evaluate it

    top = peak + rd.points(np.zeros(1), np.zeros(1))[2][0]
    over = [True] * 4
    for _ in range(_OH_WIDEN):
        rel = [line(side) for side in range(4)]
        if any(r == math.inf for r in rel):
            raise ValueError("overhang_posterior: the posterior is not finite at its grid's edge")
        top = max(top, *rel)
        over = [not r < top + floor for r in rel]  # nan: not shown under
        if not any(over) or any(math.isnan(r) for r in rel):
            break
        ext = [2 * x if o else x for x, o in zip(ext, over)]
    if any(over):
        raise ImproperPosterior(
            "overhang_posterior: widened %d times, the posterior's cells are still over eps of its largest toward %s "
            "(or past float64's range there): not shown proper on these values" % (
                _OH_WIDEN, ", ".join(sd for sd, o in zip(_SIDES, over) if o)))
    kp = math.ceil(pad / step)
    kc = np.arange(-ext[1] - kp, ext[0] + kp + 1, dtype=np.float64)
    kt = np.arange(-ext[2] - kp, ext[3] + kp + 1, dtype=np.float64)
    c, t = np.meshgrid(kc, kt, indexing="ij")
    mu, ls, lj = rd.points(c.ravel(), t.ravel())
    return _OhGrid(mu, ls, lik.terms(mu, ls), c.shape, (float(mu.min()), float(mu.max()), float(ls.min()),
                                                        float(ls.max())), lj)


def _mix_log_tails(hp: Family, lo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log F and log S (the mass below and above) of the mixture `hp` at log o values `lo` (-inf: o <= 0), summed over
    the components in logs (`log_ndtr`; computational: exact however far into either tail)."""
    low = np.full(lo.shape, -np.inf)
    up = np.full(lo.shape, -np.inf)
    with np.errstate(divide="ignore"):
        for w, m, s in zip(hp.weights, hp.means, hp.sds):
            z = (lo - m) / s
            lw = math.log(w)
            np.logaddexp(low, lw + log_ndtr(z), out=low)
            np.logaddexp(up, lw + log_ndtr(-z), out=up)
    return low, up


def _log_span(fa, fb, sa, sb, log: bool) -> np.ndarray:
    """log of the mass between two edges from their tails (F below, S above; in logs when `log`): the difference of
    the nearer tails, the smaller of F(b) and S(a), so no mass near 1 is subtracted from 1 (computational)."""
    use_low = fb <= sa
    with np.errstate(divide="ignore", invalid="ignore"):
        if log:
            out = np.where(use_low, fb + np.log1p(-np.exp(fa - fb)), sa + np.log1p(-np.exp(sb - sa)))
            empty = np.where(use_low, fa >= fb, sb >= sa)
        else:
            mass = np.where(use_low, fb - fa, sa - sb)
            out, empty = np.log(np.maximum(mass, 0.0)), ~(mass > 0)
    return np.where(empty | np.isnan(out), -np.inf, out)


def _mix_log_mass(hp: Family, o: np.ndarray) -> np.ndarray:
    """log of the mixture h's (a `Family` on "log px", normals on log o) mass over each span of o between consecutive
    values of `o` (last axis, increasing; o <= 0 holds nothing): (..., n - 1). Each edge's lower and upper tails are
    summed over the components, each component's nearer tail from `ndtr` at -|z| (its other tail 1 less it, never
    needed small: a mixture tail is small only where every component's is its nearer one), and each span's mass is
    the difference of its edges' nearer mixture tails (`_log_span`); a span whose nearer tail is under 1e-290
    (`year._TINY_SUM`) is redone in logs (`_mix_log_tails`). Computational: exact far into either tail."""
    pos = o > 0
    lo = np.full(o.shape, -np.inf)
    lo[pos] = np.log(o[pos])
    low = np.zeros(o.shape)  # F(o): the mixture's mass below each edge (0 at o <= 0)
    up = np.ones(o.shape)  # S(o): its mass above (1 at o <= 0)
    lp = lo[pos]
    fp, sp = np.zeros(len(lp)), np.zeros(len(lp))
    for w, m, s in zip(hp.weights, hp.means, hp.sds):
        z = (lp - m) / s
        t = ndtr(-np.abs(z))  # the component's nearer tail
        below = z <= 0
        fp += w * np.where(below, t, 1.0 - t)
        sp += w * np.where(below, 1.0 - t, t)
    low[pos], up[pos] = fp, sp
    fa, fb, sa, sb = low[..., :-1], low[..., 1:], up[..., :-1], up[..., 1:]
    out = _log_span(fa, fb, sa, sb, log=False)
    tiny = (np.minimum(fb, sa) < year._TINY_SUM) & pos[..., 1:]  # (a span at o <= 0 holds nothing: no redo)
    if tiny.any():  # redone in logs: the edges of those spans only
        la, ua = _mix_log_tails(hp, lo[..., :-1][tiny])
        lb, ub = _mix_log_tails(hp, lo[..., 1:][tiny])
        out[tiny] = _log_span(la, lb, ua, ub, log=True)
    return out


def overhang_table(h: Family, year_size: Family, page_top: float, fine: float = 1.0,
                   low: float = 1.0) -> OverhangTable:
    """The mixture h on log o (a `Family` on "log px") as its distribution on fixed cells of o (`OverhangTable`), the
    form the border model stores and `year` reads: each cell's mass is h's exact mass there (`_mix_log_mass`:
    normal distribution differences in logs, from the nearer tails, summed over the components).

    The cells are fixed: edges at the multiples of `_OH_DLOG` / `fine` in log o (px), from `year_size` and the pages
    only, never from h. The first cell, [0, o_1], lumps h's mass below o_1, the last edge at or below eps times f's
    narrowest sd over f's reach in sds (`low` divides that bound): every term convolves h with f_k, whose log density
    moves by at most z_eps / sd_k per px within its reach, so moving o anywhere below o_1 moves no term by more than
    eps (o ~ 0: the frame is the page there; g, a size spread on the page's scale, is flatter still). The rest are
    even in log o up to the first edge at or past `page_top` (the largest page side) plus f's reach: no pair's
    x = W - d with W on a page reaches o beyond it. h's mass above the last edge is kept as the table's
    mass beyond the page (it counts in h's total; no term sees it).

    Computational: the cells' log width, o_1 and the top. Within a cell `year` spreads its mass evenly in log o (the
    first cell's in o). Halving the width moves the labelled sheets' P(shares) by `table_halving_move` (recorded in
    `fitted_on["overhang"]`; on the tests' small year under 1e-5): computational accuracy, far below anything that
    moves a cut. Lowering o_1 adds cells below and moves nothing; raising the top moves P(shares) by under 1e-12
    (tests)."""
    s_min = float(min(year_size.sds))
    reach = max(abs(m) + sd * year._Z_EPS for m, sd in zip(year_size.means, year_size.sds))
    dlog = _OH_DLOG / fine
    k0 = math.floor(math.log(year._EPS * s_min / year._Z_EPS / low) / dlog)
    k1 = max(k0 + 1, math.ceil(math.log(page_top + reach) / dlog))
    edges = np.r_[0.0, np.exp(dlog * np.arange(k0, k1 + 1, dtype=np.float64))]  # on log o's multiples of dlog
    lm = _mix_log_mass(h, edges)
    w, m, sd = (np.asarray(v, np.float64) for v in (h.weights, h.means, h.sds))
    beyond = float(logsumexp(np.log(w) + log_ndtr((m - math.log(edges[-1])) / sd)))
    return OverhangTable(tuple(map(float, edges)), tuple(map(float, lm)), beyond)


def overhang_posterior(values: list[OverhangValue], year_size: Family, free: dict, e: float, fine: float = 1.0,
                       pad: float = 0.0, grid: _OhGrid | None = None, lik: _OhLik | None = None):
    """The overhang h under the year model, fitted on the labelled page-edge axes `values`: (h, info,
    grid, lik), h the posterior predictive, a `Family` on "log px" (a mixture of normals on log o; `overhang_table`
    puts it on the fixed cells of o the border model stores).

    Model: log o ~ N(mu, sigma), prior the Jeffreys prior of the observed values, sqrt det I(mu, log sigma), I the
    Fisher information of the labels' x under the per-value likelihood below (`_OhLik.log_prior`; each value's x
    mixed over k by pi_k, so a group of several values is charged the information of its values one at a time,
    exact for a group of one). Value i of series-axis group G is x_i = W_ref,i - d_i (`OverhangValue`). Given the
    group's component k of `year_size` (its prior the component's weight pi_k) a sharing sheet's x is o - eps, eps ~
    f'_k = N(m_k, s_k^2 (1 + 1/n_ref,i)) (the sheet's own spread plus W_ref's error), so its likelihood is
    (f'_k * h)(x_i); an exception's spacing is a free size cut by an overhang, (g_i * h)(d_i), g_i the measured free
    size (`free[axis]`) on its page side. The group's likelihood is sum_k pi_k prod_{i in G} [(1 - e)(f'_k * h)(x_i)
    + e (g_i * h)(d_i)]. No value is dropped: x <= 0 is a sheet a little wider than W_ref, or an exception.

    The integrals over o are sums over o-cells, each term h's mass there times f' or g's mean density over it, both
    exact in logs (`year._log_gauss_mass`, `year._log_cell_mass`): [0, o_lo] (o_lo f's narrowest sd / 1024: f' and g
    are flat across it), then cells even in log o `_OH_DLOG` wide until they would be wider than `_OH_DPX` of f's
    narrowest sd, then even in o at that width out to f's reach, then even in log o again out to g's upper eps tail
    (h's mass beyond adds under eps of every term's peak). The posterior is taken on a grid in (mu, log sigma)
    (`_oh_locate`): the peak, from the best point of a `_OH_COARSE`-a-side grid on a box from the data (mu over the
    o-cells' range in log o, log sigma from the narrowest cell's log width to the range's width) by Nelder-Mead; the
    posterior's sds about it; then a lattice even in the ridge coordinates (`_Ridge`: (c, t) = ((mu_peak - mu) /
    sigma, log sigma), in which the posterior's tails toward mu -> -inf with sigma ~ |mu| and toward sigma -> inf
    run straight), `_OH_STEP` of those sds a step, widened on each side until the largest cell mass on that side is
    under eps of the largest (`pad` sds more each side). Each point is one normal on log o in h, its
    weight the point's posterior mass (density times its cell's area), components under eps of the total pruned.
    Grid, cells and zoom are computational: `fine` divides every step. Padding moves nothing; halving every step moves
    h's quantiles by under 1e-4 of their value on the tests' drawn overhang (a test): computational accuracy, far
    below anything that moves a cut.

    The likelihood keeps a plateau where h degenerates (sigma -> 0, mu -> -inf, sigma -> inf: `_plateau`); the
    Jeffreys prior of the observation vanishes there (h's moves change the x values' distribution less and less), and
    the posterior is proper when the widening ends; one still over eps of its largest cell after `_OH_WIDEN`
    widenings a side (or past float64's range) raises `ImproperPosterior`.

    `grid`, `lik`: a previous call's, reused (on a fixed grid only e moves the posterior); `info` the fit's numbers."""
    if lik is None:
        lik = _oh_lik(values, year_size, free, fine)
    floor = math.log(year._EPS)
    if grid is None:
        grid = _oh_locate(lik, e, fine, pad)
    lp = _oh_post(lik, grid, e) + grid.lj  # each point's log posterior mass (its cell's area)
    top = float(lp.max())
    plateau = _plateau(lik, e)
    lpg = lp.reshape(grid.shape)
    edges = _edge_rel(lpg, top)
    if max(edges) >= floor:
        raise ValueError("overhang_posterior: the posterior's cells are over eps of the largest at its grid's edge")
    p = np.exp(lp - top)
    keep = p >= year._EPS * p.sum()  # components under eps of the total pruned (computational)
    w = p[keep] / p[keep].sum()
    h = Family("log px", tuple(map(float, w)), tuple(map(float, grid.mu[keep])),
               tuple(map(float, np.exp(grid.ls[keep]))))
    p /= p.sum()
    mean = [float(p @ grid.mu), float(p @ grid.ls)]
    sd = [math.sqrt(float(p @ (grid.mu - mean[0]) ** 2)), math.sqrt(float(p @ (grid.ls - mean[1]) ** 2))]
    info = {"values": len(values), "groups": len(lik.groups), "grid": list(grid.shape), "box": list(grid.box),
            "o_cells": len(lik.edges) - 1, "components": len(w), "posterior_mean (mu, log sigma)": mean,
            "posterior_sd (mu, log sigma)": sd, "x_cells": lik.kf.shape[2],
            "edge_cells_over_largest (mu down, mu up, log sigma down, log sigma up)": [math.exp(r) for r in edges],
            "likelihood_plateau_over_its_peak_on_the_grid": math.exp(plateau - float(lik.log_lik(grid.t, e).max())),
            "o_quantiles (10, 50, 90)": [mix_quantile(h, q) for q in (0.1, 0.5, 0.9)]}
    return h, info, grid, lik


def mix_quantile(h: Family, q: float) -> float:
    """The `q` quantile of o under h (a `Family` on log o): exp of the mixture's quantile on log o, which lies between
    its components' least and greatest q quantiles (taken a widest sd and 1 further out each way, so the bracket holds
    after rounding; to the float64 spacing; computational)."""
    w, m, s = (np.asarray(v, np.float64) for v in (h.weights, h.means, h.sds))
    qs, out = m + s * ndtri(q), float(s.max()) + 1.0
    return math.exp(brentq(lambda u: float(w @ norm.cdf((u - m) / s)) - q, float(qs.min()) - out, float(qs.max()) + out,
                           xtol=1e-15, rtol=4 * float(np.finfo(np.float64).eps), maxiter=10000))


def year_share_fit(measures: list[PageMeasure], year_size: Family | None, free: dict, fine: float = 1.0):
    """(exception_share, overhang, fitted_on["exception_share"], fitted_on["overhang"]) fitted jointly: e enters h's
    posterior (`overhang_posterior`) and h each labelled sheet's P(shares) (`exception_share_field`),
    so they are iterated in turn, one step of each, from e's zero-count value 1/2 / (n + 1), to their joint fixed
    point (computational stop: e moving under `_FIXED_POINT_TOL`, h a function of e on the grid fixed at the first
    step, whose edges are checked under eps of the final posterior's peak; raises after `_FIXED_POINT_CAP` steps).
    h is the posterior predictive on fixed cells of o (`overhang_table`, its top past the labelled pages' largest
    side), the form the year model reads at every step and the border model stores; `table_halving_move` in the
    overhang's info is the most any labelled sheet's P(shares) moves when the table's cells are halved (its
    computational accuracy on these labels). With no overhang value or no
    `year_size`: h None and e from `exception_share_field` with no overhang. `ImproperPosterior` propagates
    (`overhang_posterior`)."""
    values, no_ref = _overhang_values(measures)
    series = _labelled_series(measures)
    n = sum(len(v) for v in series.values())
    if year_size is None or not values or n == 0:
        e, on_e = exception_share_field(measures, year_size, free, None)
        return e, None, on_e, {"values": len(values), "no_reference_sheet": no_ref}
    page_top = float(max(max(m.shape) for m in measures))
    e, grid, lik = 0.5 / (n + 1), None, None
    for it in range(1, _FIXED_POINT_CAP + 1):
        h, info, grid, lik = overhang_posterior(values, year_size, free, e, fine, grid=grid, lik=lik)
        new, p = _share_step(series, n, year_size, free, overhang_table(h, year_size, page_top, fine), e)
        done = abs(new - e) < _FIXED_POINT_TOL
        e = new
        if done:
            break
    else:
        raise ValueError(f"year_share_fit: no joint fixed point after {_FIXED_POINT_CAP} steps (e {e})")
    h, info, grid, lik = overhang_posterior(values, year_size, free, e, fine, grid=grid, lik=lik)
    tab = overhang_table(h, year_size, page_top, fine)
    _, p2 = _share_step(series, n, year_size, free, overhang_table(h, year_size, page_top, 2 * fine), e)
    info.update(table_cells=len(tab.log_masses), table_first_edge=tab.edges[1], table_top=tab.edges[-1],
                table_beyond_page=math.exp(tab.log_beyond),
                table_halving_move=max(abs(p2[sid] - v) for sid, v in p.items()))
    info.update(e=e, no_reference_sheet=no_ref,
                by_value=[[v.series, v.sid, v.axis, v.x, v.d, v.n_ref] for v in values])
    return float(e), tab, _share_on(series, p, n, it), info


def fit_border_model(measures: list[PageMeasure], side_fit: SideFit | None = None) -> BorderModel:
    """The border model of the training pages' measures (see the module docstring). `side_fit`: pass 1's result when
    already fitted on these same measures (`fit_point_side`), else it is fitted here."""
    if not measures:
        raise ValueError("no measured pages: nothing to fit a border model on")
    sf = fit_point_side(measures) if side_fit is None else side_fit
    point_side = sf.point_side
    bg = _bg

    # pass 2: each page's rectangle fitted with it; everything else about that fitted rectangle
    side_v, side_g, side_b = [], [], []
    box_v, box_g, box_b, arc_v, arc_g, arc_b = [], [], [], [], [], []
    boxfit_v, boxfit_g, fillets = [], [], []
    for m in measures:
        fit = fit_rectangle(m.points.astype(np.float64), m.shape, point_side)
        rect = fit.rect
        dens = _densify(m.outline)
        part, side = _parts(m.label, dens[:, 0], dens[:, 1])
        dd = rect.distances(dens[:, 0], dens[:, 1])
        for k, s in enumerate(SIDES):
            mine = (part == 0) & (side == k)
            if not m.label.edge[s] and mine.any():
                side_v.append(-float(np.median(dd[s][mine])))  # the fitted side's offset inward of the label's
                side_g.append(m.fold)
                # "the network's edge says nothing here": uniform over the page's size across the side
                side_b.append(1.0 / m.shape[0 if s in ("top", "bottom") else 1])
        geom = corners._Geom(_label_as_frame(m.label, m.shape), m.label.rect.phi, m.shape)
        width, height = geom.extent()
        for c, (origin, crop) in m.pieces.items():
            s1, s2 = c
            cl = m.label.corners[c]
            near = _next_to(m.points, origin, crop)
            bx, by = m.points[near, 0].astype(np.float64), m.points[near, 1].astype(np.float64)
            dn = rect.distances(bx, by)
            a, b = dn[s1], dn[s2]
            # a point is the shape's when the shape is nearer than every side of the rectangle (all four: the
            # decision's `corners._Scorer` takes the nearest of the four, as a piece ringing the frame holds the
            # other sides' points too)
            d_rect = np.min(np.stack([dn[s] for s in SIDES]), axis=0)
            if cl.kind == "box":
                depth = {s: cl.box.inner[s] - m.label.rect.beta[s] for s in c}
                d = _box_sdf(a - depth[s1], b - depth[s2])
                on = d < d_rect
                box_v.append(d[on]), box_g.append(np.full(int(on.sum()), m.fold)), box_b.append(bg(m, int(on.sum())))
                yy, xx = np.mgrid[origin[0]:origin[0] + crop.shape[0], origin[1]:origin[1] + crop.shape[1]]
                dp = rect.distances(xx, yy)
                fa, fb = corners.fit_box_region(crop, dp[s1], dp[s2])
                if fa > 0 and fb > 0:
                    for s, f in ((s1, fa), (s2, fb)):
                        mx, my = _box_edge_mid(m.label, c, s)
                        boxfit_v.append(f - float(rect.distances(np.array([mx]), np.array([my]))[s][0]))
                        boxfit_g.append(m.fold)
            elif cl.kind == "fillet":
                d = _d_fillet(a, b, cl.radius)
                on = d < d_rect
                arc_v.append(d[on]), arc_g.append(np.full(int(on.sum()), m.fold)), arc_b.append(bg(m, int(on.sum())))
                fillets.append((m, c, fit, dn, _label_arc_face(m.label, m.outline, rect, c), 2.0 * (width + height),
                                int(math.floor(min(width, height)))))
    cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0))  # noqa: E731
    point_box, box_mean = _centred(_family(cat(box_v), cat(box_g), "px", cat(box_b))[0])
    point_arc, arc_mean = _centred(_family(cat(arc_v), cat(arc_g), "px", cat(arc_b))[0])
    # the fitted side beside "the network's edge says nothing here" (design 1b)
    fit_side, side_share = _family(side_v, side_g, "px", side_b)
    side_off = _off_share(fit_side, side_share, side_v, side_b)
    fit_box = _family(boxfit_v, boxfit_g, "px")[0]

    # labels: page edges, corner kinds, page styles, sizes
    n_edge = sum(sum(m.label.edge.values()) for m in measures)
    # the chance a side is the page edge: the posterior predictive of the labelled count (Jeffreys prior, as the
    # coverage outcomes, `corners._cover_lr`), so a set of pages with no page-edge side (or no framed one) never makes
    # either impossible
    edge_share = (n_edge + 0.5) / (4 * len(measures) + 1)
    kinds = [(m, c, cl) for m in measures for c, cl in m.label.corners.items()]
    counts = {k: sum(cl.kind == k for _, _, cl in kinds) for k in ("square", "box", "fillet")}
    rounded = [m for m in measures if any(cl.kind == "fillet" for cl in m.label.corners.values())]
    page_counts = {"rounded": len(rounded), "square": len(measures) - len(rounded)}
    # a box's two depths jointly (across its top/bottom side, across its left/right side: the corner's own order),
    # few boxes: the posterior predictive (`spreads.Predictive`)
    depths = [[math.log((cl.box.inner[s] - m.label.rect.beta[s]) / float(max(m.shape))) for s in c]
              for m, c, cl in kinds if cl.kind == "box"]
    box_depth = spreads.Predictive.of(np.array(depths).reshape(-1, 2), "log share")
    # a rounded page's radius: the mean of its fillets' log shares, one value per page (predictive); a fillet about
    # its page's mean: the pooled within-page sd (each page's mean takes one degree of freedom)
    per_page = [np.array([math.log(cl.radius / float(max(m.shape))) for cl in m.label.corners.values()
                          if cl.kind == "fillet"]) for m in rounded]
    radius = spreads.Predictive.of(np.array([float(r.mean()) for r in per_page]), "log share")
    n_fil = sum(len(r) for r in per_page)
    ss = sum(float(((r - r.mean()) ** 2).sum()) for r in per_page)
    radius_within = math.sqrt(ss / (n_fil - len(per_page))) if n_fil > len(per_page) and ss > 0 else None

    # the printed-arc coverage at labelled fillets and at labelled square corners between framed sides (the stroke a
    # fillet would take on the measured radius alone, `corners.arc_cover`), log coverage by fold
    cov_v = {"fillet": [], "square": []}
    cov_none, cov_full = {"fillet": 0, "square": 0}, {"fillet": 0, "square": 0}
    if radius is not None:
        for m in measures:
            for c, (face, cv) in m.strokes.items():
                kind = m.label.corners[c].kind
                if kind not in cov_v:
                    continue
                x = corners.arc_cover(face, cv, radius, float(max(m.shape))) if len(face) else None
                if x is None:
                    cov_none[kind] += 1
                elif corners.full_cover(x):  # the whole quarter arc: the coverage's ceiling, an outcome of its own
                    cov_full[kind] += 1
                else:
                    cov_v[kind].append((math.log(x), m.fold))
    cover = {k: _family([x for x, _ in v], [g for _, g in v], "log share")[0] if v else None
             for k, v in cov_v.items()}
    cover_counts = {}
    for k in cov_v:
        cover_counts.update({k: len(cov_v[k]) + cov_none[k] + cov_full[k], f"{k}_none": cov_none[k],
                             f"{k}_full": cov_full[k]})

    # the radius the decision fits to a fillet piece's points (`corners._fit_radius`, the fillet hypothesis's own
    # likelihood) less the labelled arc's face, both about the fitted rectangle (one frame, as `corners._fillet`
    # compares them)
    fit_arc, arc_fits = None, []
    if point_arc is not None and fillets:
        so_far = BorderModel(point_side, point_box, point_arc, fit_side, fit_box, None, edge_share, counts, box_depth,
                             radius, {}, page_counts, radius_within)
        for m, c, fit, dn, face, perimeter, r_max in fillets:
            if r_max < 1 or not math.isfinite(face):
                continue
            sc = corners._Scorer(dn, c, fit, so_far, m.shape, perimeter)
            arc_fits.append((corners._fit_radius(sc, r_max) - face, m.fold))
        fit_arc = _family([v for v, _ in arc_fits], [g for _, g in arc_fits], "px")[0]

    if None in (point_box, fit_box, box_depth):
        counts["box"] = 0
    if None in (point_arc, fit_arc, radius):
        counts["fillet"] = 0
        page_counts["rounded"] = 0
    fitted_on = {
        "pages": len(measures), "folds": sorted({int(m.fold) for m in measures}),
        "sides": 4 * len(measures), "page_edge_sides": int(n_edge), "framed_sides_measured": len(side_v),
        "border_points": int(sum(len(m.points) for m in measures)), "side_points": sf.n_points,
        "box_points": int(sum(len(x) for x in box_v)), "arc_points": int(sum(len(x) for x in arc_v)),
        "labelled_corners": {k: sum(cl.kind == k for _, _, cl in kinds) for k in ("square", "box", "fillet")},
        "boxes": len(depths), "rounded_pages": len(rounded), "fillets_on_rounded_pages": n_fil,
        "box_edges_fitted": len(boxfit_v), "fillets_fitted": len(arc_fits),
        "point_means_taken_off": {"point_side": sf.mean_taken_off, "point_box": box_mean, "point_arc": arc_mean},
        "point_side_elsewhere_share": sf.elsewhere_share,
    }

    # the year's frame (design section 2): the sheet-to-sheet spread of a series' frame size, the free size, and,
    # fitted jointly, the chance a sheet does not share its year's frame and the overhang a page edge cuts off
    year_size, free, year_on, free_on = _year_fields(measures)
    exception_share, overhang, share_on, overhang_on = year_share_fit(measures, year_size, free)
    fitted_on.update(year_size=year_on, free_size=free_on, exception_share=share_on, overhang=overhang_on)
    return BorderModel(point_side, point_box, point_arc, fit_side, fit_box, fit_arc, float(edge_share), counts,
                       box_depth, radius, fitted_on, page_counts, radius_within, cover["fillet"], cover["square"],
                       cover_counts, float(side_off), year_size, free["width"], free["height"],
                       float(exception_share), overhang)


# ---------------------------------------------------------------------------------------------------------------- store


def _label_json(lf: LabelFrame) -> dict:
    return {"rect": {"phi": lf.rect.phi, "beta": lf.rect.beta, "shape": list(lf.rect.shape)}, "edge": lf.edge,
            "curve": {s: list(c) for s, c in lf.curve.items()},
            "corners": [{"corner": list(c), "kind": cl.kind, "radius": cl.radius,
                         "box": None if cl.box is None else {"phi": cl.box.phi, "inner": cl.box.inner}}
                        for c, cl in lf.corners.items()]}


def _label_from_json(d: dict) -> LabelFrame:
    r = d["rect"]
    rect = Rect(float(r["phi"]), {s: float(r["beta"][s]) for s in SIDES}, (int(r["shape"][0]), int(r["shape"][1])))
    out = {}
    for q in d["corners"]:
        c = tuple(q["corner"])
        box = None
        if q["box"] is not None:
            box = CornerBox(c, float(q["box"]["phi"]), {s: float(q["box"]["inner"][s]) for s in c})
        out[c] = CornerLabel(q["kind"], box, float(q["radius"]))
    return LabelFrame(rect, {s: bool(d["edge"][s]) for s in SIDES}, out,
                      {s: tuple(float(q) for q in d["curve"][s]) for s in SIDES})


def save_measures(path, measures: list[PageMeasure]) -> None:
    """The measures in one compressed `.npz` (a corner piece shared by corners stored once)."""
    arrays, meta, crops = {}, [], {}
    for i, m in enumerate(measures):
        arrays[f"points/{i}"], arrays[f"part/{i}"], arrays[f"side/{i}"] = m.points, m.part, m.side
        arrays[f"resid/{i}"], arrays[f"outline/{i}"] = m.resid, m.outline
        pieces = {}
        for c, (origin, crop) in m.pieces.items():
            if id(crop) not in crops:
                crops[id(crop)] = len(crops)
                arrays[f"crop/{crops[id(crop)]}"] = crop
            pieces[",".join(c)] = [crops[id(crop)], int(origin[0]), int(origin[1])]
        for c, (face, cv) in m.strokes.items():
            arrays[f"sface/{i}/{','.join(c)}"], arrays[f"scov/{i}/{','.join(c)}"] = face, cv
        meta.append({"sid": list(m.sid), "fold": m.fold, "shape": list(m.shape), "label": _label_json(m.label),
                     "outline_len": m.outline_len, "pieces": pieces, "strokes": [",".join(c) for c in m.strokes]})
    arrays["meta"] = np.array(json.dumps(meta))
    with open(Path(path), "wb") as f:
        np.savez_compressed(f, **arrays)


def load_measures(path) -> list[PageMeasure]:
    """The measures `save_measures` wrote."""
    out = []
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        crops = {}
        for i, d in enumerate(meta):
            pieces = {}
            for key, (j, y0, x0) in d["pieces"].items():
                if j not in crops:
                    crops[j] = z[f"crop/{j}"]
                pieces[tuple(key.split(","))] = ((int(y0), int(x0)), crops[j])
            out.append(PageMeasure(tuple(d["sid"]), int(d["fold"]), (int(d["shape"][0]), int(d["shape"][1])),
                                   _label_from_json(d["label"]), z[f"points/{i}"], z[f"part/{i}"], z[f"side/{i}"],
                                   z[f"resid/{i}"],
                                   float(d["outline_len"]), pieces, z[f"outline/{i}"],
                                   {tuple(k.split(",")): (z[f"sface/{i}/{k}"], z[f"scov/{i}/{k}"])
                                    for k in d["strokes"]}))
    return out
