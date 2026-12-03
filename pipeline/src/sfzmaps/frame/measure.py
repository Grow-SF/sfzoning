"""What the training frames measure (design spec section 6): every family, share, count and size the frame decision
uses, from the hand labels and the network's held-out border on the training pages.

A label is read first (`label_frame`): its own rectangle, fitted by the rectangle EM (`border.fit_rectangle`, its sd
fitted) to the outline at every px of its length, and each side's tilt and bow about it (least squares, each point
weighted by the EM's responsibility for the side); each side is the page edge when the label runs along the page's
own edge there (label rule 5: x = 0 or w, y = 0 or h, over the median of the side's span); each corner is square, a
legend box or a fillet by its marginal likelihood on the label's vertices and segment midpoints (plan decision 8 and
Ruling E name BIC, the large-sample form of the same comparison; see `_corner_kind` for why the exact form): a hand
puts a vertex where the outline turns, and its straight stroke between two vertices says the outline runs there.
Each kind's sizes are fitted to them by maximum likelihood: square (no size), fillet (its radius, between two framed
sides: spec decision 6), box (its two depths, measured from the labelled sides), and a box standing off one of the
corner's sides by blank paper (1980-1990-zoning p01's inset: its offset too; read as a box cut from the corner, blank
paper included, as the decision cuts it). The points' distances to a shape are scored as independent, at the
label's own spread (its vertices' about their rectangle, the rounding to its px grid included).

Per training page (`page_measure`, one page per worker): the network's border points (`border`), each one's signed
distance inward of the labelled outline and the part of the label it lies by (a side, a box edge, an arc), and for
the labelled box and fillet corners the corner piece (the network's outside inside the label's frame that holds the
corner px, as `corners` takes it inside the snapped frame).

Then (`fit_border_model`, in the caller): pass 1 fits `point_side` to the border points about the labelled sides,
beside a uniform "elsewhere" component (density: the outline's length over the page's area, per px of offset), the
count of Gaussians by held-out likelihood over the page folds (`spreads.fit_family`). Pass 2 fits each page's
rectangle with it and measures, about that FITTED rectangle (the same statistic the decision uses: `corners` scores a
corner's points about the fitted rectangle, coordinator ruling 2026-12-03): the fitted side less the labelled side
(the median over the side's span, framed sides) -> `fit_side`; the border points by a labelled box edge or arc, the
shape placed at the label's size -> `point_box`, `point_arc`; the box fitted to the piece by region
(`corners.fit_box_region`) less the labelled box edges -> `fit_box`; the radius under which the piece's border points
are likeliest (`corners._fit_radius`, as the decision fits it) less the labelled radius -> `fit_arc`. From the labels:
the share of sides that are the page edge, the corners by kind, box depths and fillet radii (log shares of the page's
long side). The point families are centred on 0 (their median taken off: where the border sits about the
labelled sides is `fit_side`'s, not each point's); the fitted families keep their measured means. A family with no
data is None and its corner kind's count 0 (never offered).

Owner rules: every number of the frame decision measured on the training frames (the test frames never fit
anything), families Gaussian or mixtures counted by held-out likelihood, nothing typed; one method for every map.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import brentq, minimize
from scipy.stats import norm

from sfzmaps.frame import corners
from sfzmaps.frame.border import Rect, RectFit, border_points, fit_rectangle, network_kept
from sfzmaps.frame.geometry import CORNERS, SIDES, Canvas, CornerBox, Frame, e_along, half
from sfzmaps.frame.spreads import BorderModel, Family, fit_family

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
    network's border points, `part` (int8) the part of the label each lies by (`PARTS`), `resid` (float32) its signed
    distance inward of the labelled outline (px; + on the map side), `outline_len` the outline's length (px), `pieces`
    per labelled box or fillet corner whose corner px the network reads outside, the corner piece as ((row, column)
    origin, bool crop) (corners sharing one piece share one crop), and `outline` the label's vertices ((V, 2) page
    x, y)."""

    sid: tuple[str, str]
    fold: int
    shape: tuple[int, int]
    label: LabelFrame
    points: np.ndarray
    part: np.ndarray
    resid: np.ndarray
    outline_len: float
    pieces: dict
    outline: np.ndarray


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


def _side_sd(fit: RectFit, pts: np.ndarray, shape) -> float:
    """The fitted spread of the outline about its rectangle's sides: the rectangle EM's M step for the sd at its fixed
    point (responsibility-weighted root mean square offset), no smaller than the rounding of the points' coordinates
    (computational, as `border.fit_rectangle` bounds it)."""
    d = fit.rect.distances(pts[:, 0], pts[:, 1])
    e = np.column_stack([d[s] for s in SIDES])
    r = fit.resp[:, :4]
    floor = len(pts) * np.spacing(float(max(shape)))
    return max(math.sqrt(float((r * e * e).sum() / r.sum())), floor)


def _middle(rect: Rect, side: str) -> tuple[float, float]:
    """(m, hw): the side's middle and half length between its neighbours' lines (as `Lines.bound` takes them)."""
    lo, hi = rect.ends(side)
    return (lo + hi) / 2.0, max((hi - lo) / 2.0, 1.0)


def _along(rect: Rect, x, y) -> dict[str, np.ndarray]:
    u, v = Canvas.page(rect.phi, *rect.shape).uv(x, y)
    return {s: e_along(s, u, v)[1] for s in SIDES}


def _fit_curves(fit: RectFit, pts: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """Each side's (c0, slope, bow) about the rectangle's side: the least squares fit to the outline's offsets from it,
    each point weighted by its responsibility for that side (the rectangle EM's), so corner shapes (elsewhere) do not
    bend it. Solved in the side's scaled coordinate (computational: conditioning)."""
    rect = fit.rect
    d = rect.distances(pts[:, 0], pts[:, 1])
    al = _along(rect, pts[:, 0], pts[:, 1])
    out = {}
    for k, s in enumerate(SIDES):
        m, hw = _middle(rect, s)
        t = (al[s] - m) / hw
        sw = np.sqrt(fit.resp[:, k])
        X = np.column_stack([np.ones_like(t), t, 1.0 - t * t]) * sw[:, None]
        c0, c1, bow = np.linalg.lstsq(X, d[s] * sw, rcond=None)[0]
        out[s] = (float(c0), float(c1) / hw, float(bow))
    return out


def _curve_at(rect: Rect, curve: dict, side: str, along):
    """The labelled side's offset inward of the rectangle's side at along coordinate(s) `along`."""
    m, hw = _middle(rect, side)
    c0, slope, bow = curve[side]
    t = (np.asarray(along, np.float64) - m) / hw
    return c0 + slope * (along - m) + bow * (1.0 - t * t)


def _box_inner(rect: Rect, curve: dict, corner: tuple, da: float, db: float) -> dict[str, float]:
    """The straight depths (from the rectangle's sides) of a box's inner corner that lies `da`, `db` inward of the
    labelled sides s1, s2: each depth plus its side's curve where the corner meets it, solved by fixed point (the
    curves' slopes are far below 1; computational: until the depths stop changing at float64 resolution)."""
    s1, s2 = corner
    sign = {"top": 1.0, "bottom": -1.0, "left": 1.0, "right": -1.0}
    q1, q2 = da, db
    while True:
        u = sign[s2] * (rect.beta[s2] + q2)  # the corner's u: s2's e = sign * u
        v = sign[s1] * (rect.beta[s1] + q1)
        n1 = da + float(_curve_at(rect, curve, s1, u))
        n2 = db + float(_curve_at(rect, curve, s2, v))
        if n1 == q1 and n2 == q2:
            return {s1: q1, s2: q2}
        q1, q2 = n1, n2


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
    in for a side's own curve (measured straight, a box 0.5 px deep did that along 2,300 px of 1975 p02's top)."""
    return np.minimum(_d_side(a, b), _box_sdf(a - depth_a, b - depth_b))


def _d_off_box(a, b, lo, hi, depth_b):
    """As `_d_box` for a box standing `lo` off the side of `a` (lo <= a < hi, b < depth_b; none when hi <= lo): the
    label's form of an inset off a corner by blank paper."""
    return np.minimum(_d_side(a, b), _box_sdf(np.maximum(lo - a, a - hi), b - depth_b))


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
    turns) and the kinds compared by their marginal likelihood (`_evidence`): plan decision 8 named BIC, the
    large-sample form of the same comparison, but here a size is fixed by one or two vertices, and BIC's charge of
    half the log of the vertex count per size let a box 1 px deep fit the 1-2 px stray of a labelled side over a
    long stretch, and a fillet of a few px a corner vertex's scatter (12 such strips and 13 such fillets of 4-9 px
    read on the 54 training labels)."""
    e1, e2 = ext
    inside = turn & (a > 0) & (b > 0) & (a < e1) & (b < e2)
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


def label_frame(polygon, shape: tuple[int, int]) -> LabelFrame:
    """A label's own frame (see the module docstring): `polygon` its outline (page px x, y), `shape` the page's
    (h, w)."""
    h, w = int(shape[0]), int(shape[1])
    v = _vertices(polygon)
    pts = _densify(v)
    fit = fit_rectangle(pts, (h, w), None)
    rect = fit.rect
    owner = np.argmax(fit.resp, axis=1)
    from_edge = {"top": pts[:, 1], "bottom": h - pts[:, 1], "left": pts[:, 0], "right": w - pts[:, 0]}
    edge = {}
    for k, s in enumerate(SIDES):
        mine = owner == k
        edge[s] = bool(mine.any() and np.median(np.maximum(from_edge[s][mine], 0.0)) == 0.0)
    curve = _fit_curves(fit, pts)
    lo_t, hi_t = rect.ends("top")
    lo_l, hi_l = rect.ends("left")
    perimeter = 2.0 * ((hi_t - lo_t) + (hi_l - lo_l))
    # Each segment's midpoint is scored beside the vertices: the hand's straight stroke between two vertices says the
    # outline runs there, so a shape edge the label does not trace (a box edge floating past the last vertex, an
    # inset's near edge with no stroke along it) costs; the midpoint of the stroke is where it is furthest from both
    # of its vertices.
    q = np.concatenate([v, (v + np.roll(v, -1, axis=0)) / 2.0])
    turn = np.arange(len(q)) < len(v)
    d, _ = _dists(rect, curve, q[:, 0], q[:, 1])
    s1_of = np.where(d["top"] <= d["bottom"], "top", "bottom")
    s2_of = np.where(d["left"] <= d["right"], "left", "right")
    # The label's spread: its vertices' about their own rectangle (the rectangle EM on the vertices, every corner
    # square), with the rounding to the label's px grid. That is how far the hand's sides stray from straight lines
    # (label rule 8 lets a side stray about 5 px from its rule between check points), the spread a corner shape must
    # beat. The densified outline's spread cannot give it, the points between two vertices lying on their segment by
    # construction (on a synthetic label drawn with the measured 1.1 px vertex scatter it reads 0.25 px, and every
    # jittered square corner then fits a tiny box); a spread fitted with the kinds shrinks onto them (a correlated
    # wander fitted with the kinds read 1 px boxes along 2,300 px of 1972 p08's wavy sides, 13 boxes on the 54
    # training labels against 8 at this spread).
    sd = math.hypot(_side_sd(fit_rectangle(v, (h, w), None), v, (h, w)), _grid(v) / math.sqrt(12.0))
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
            depth = _box_inner(rect, curve, corner, da, db)
            box = CornerBox(corner, rect.phi, {s1: rect.beta[s1] + depth[s1], s2: rect.beta[s2] + depth[s2]})
            out[corner] = CornerLabel("box", box, 0.0)
        else:
            out[corner] = CornerLabel(kind, None, radius)
    return LabelFrame(rect, edge, out, curve)


def _parts(lf: LabelFrame, x, y) -> tuple[np.ndarray, np.ndarray]:
    """(part, side) of page points (x, y) by the label: the part of the label's shape each lies by (`PARTS` codes) in
    the corner quadrant it falls in, and for a side its index in `SIDES` (-1 otherwise)."""
    dc, ds = _dists(lf.rect, lf.curve, x, y)
    e = np.column_stack([dc[s] for s in SIDES])
    es = np.column_stack([ds[s] for s in SIDES])
    i1 = np.where(e[:, 0] <= e[:, 1], 0, 1)
    i2 = np.where(e[:, 2] <= e[:, 3], 2, 3)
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


def page_measure(sid, fold: int, p_net: np.ndarray, polygon, lum: np.ndarray) -> PageMeasure:
    """What one training page's held-out border shows about its label (see `PageMeasure`): `p_net` (3, h, w) the
    network's held-out chances (`run.chances` of the dev logits, no long-line curve), `polygon` the label's one map
    outline, `lum` the page (its shape)."""
    shape = tuple(int(n) for n in np.shape(lum))
    if tuple(np.shape(p_net)[1:]) != shape:
        raise ValueError(f"chances of shape {np.shape(p_net)[1:]} for a page of {shape}")
    v = _vertices(polygon)
    lf = label_frame(v, shape)
    pts = border_points(network_kept(p_net))
    resid, near = _signed_distance(v, pts)
    part, _ = _parts(lf, near[:, 0], near[:, 1])
    return PageMeasure(tuple(sid), int(fold), shape, lf, pts.astype(np.float32), part, resid.astype(np.float32),
                       _perimeter(v), _pieces(lf, p_net, shape), v)


# ---------------------------------------------------------------------------------------------------------------- model


def _family(values, groups, scale: str, background=None) -> tuple[Family | None, float]:
    """`spreads.fit_family`, or (None, 0.0) when the values cannot carry a spread (fewer than two distinct)."""
    x = np.asarray(values, np.float64)
    if len(np.unique(x)) < 2:
        return None, 0.0
    return fit_family(x, np.asarray(groups), scale, None if background is None else np.asarray(background))


def _centred(fam: Family | None) -> tuple[Family | None, float]:
    """The family with its median taken off every component, and that median. The median, not the mixture mean: the
    border points' families have heavy tails (on the training pages a component of 3.6% of the side points sits
    210 px inside the map), and the mean taken off moved the points' sharp core 8 px off the side."""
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


def fit_border_model(measures: list[PageMeasure]) -> BorderModel:
    """The border model of the training pages' measures (see the module docstring)."""
    if not measures:
        raise ValueError("no measured pages: nothing to fit a border model on")

    def bg(m: PageMeasure, n: int) -> np.ndarray:
        return np.full(n, m.outline_len / (m.shape[0] * m.shape[1]))

    # pass 1: border points about the labelled sides
    on_side = [m.part == 0 for m in measures]
    vals = np.concatenate([m.resid[s].astype(np.float64) for m, s in zip(measures, on_side)])
    groups = np.concatenate([np.full(int(s.sum()), m.fold) for m, s in zip(measures, on_side)])
    back = np.concatenate([bg(m, int(s.sum())) for m, s in zip(measures, on_side)])
    fam, side_else = _family(vals, groups, "px", back)
    point_side, side_mean = _centred(fam)
    if point_side is None:
        raise ValueError("no border point lies by a labelled side: no rectangle can be fitted")

    # pass 2: each page's rectangle fitted with it; everything else about that fitted rectangle
    side_v, side_g = [], []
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
        geom = corners._Geom(_label_as_frame(m.label, m.shape), m.label.rect.phi, m.shape)
        width, height = geom.extent()
        for c, (origin, crop) in m.pieces.items():
            s1, s2 = c
            cl = m.label.corners[c]
            near = _next_to(m.points, origin, crop)
            bx, by = m.points[near, 0].astype(np.float64), m.points[near, 1].astype(np.float64)
            dn = rect.distances(bx, by)
            a, b = dn[s1], dn[s2]
            if cl.kind == "box":
                depth = {s: cl.box.inner[s] - m.label.rect.beta[s] for s in c}
                d = _box_sdf(a - depth[s1], b - depth[s2])
                on = d < _d_side(a, b)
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
                on = d < _d_side(a, b)
                arc_v.append(d[on]), arc_g.append(np.full(int(on.sum()), m.fold)), arc_b.append(bg(m, int(on.sum())))
                fillets.append((m, fit, a, b, cl.radius, 2.0 * (width + height), int(math.floor(min(width, height)))))
    cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0))  # noqa: E731
    point_box, box_mean = _centred(_family(cat(box_v), cat(box_g), "px", cat(box_b))[0])
    point_arc, arc_mean = _centred(_family(cat(arc_v), cat(arc_g), "px", cat(arc_b))[0])
    fit_side = _family(side_v, side_g, "px")[0]
    fit_box = _family(boxfit_v, boxfit_g, "px")[0]

    # labels: page edges, corner kinds, sizes
    n_edge = sum(sum(m.label.edge.values()) for m in measures)
    edge_share = n_edge / (4 * len(measures))
    kinds = [(m, c, cl) for m in measures for c, cl in m.label.corners.items()]
    counts = {k: sum(cl.kind == k for _, _, cl in kinds) for k in ("square", "box", "fillet")}
    depth_v, depth_g, rad_v, rad_g = [], [], [], []
    for m, c, cl in kinds:
        long_side = float(max(m.shape))
        if cl.kind == "box":
            for s in c:
                depth_v.append(math.log((cl.box.inner[s] - m.label.rect.beta[s]) / long_side))
                depth_g.append(m.fold)
        elif cl.kind == "fillet":
            rad_v.append(math.log(cl.radius / long_side))
            rad_g.append(m.fold)
    box_depth = _family(depth_v, depth_g, "log share")[0]
    radius = _family(rad_v, rad_g, "log share")[0]

    # the radius the decision fits to a fillet piece's points (`corners._fit_radius`), less the labelled radius
    fit_arc, arc_fits = None, []
    if point_arc is not None and fillets:
        so_far = BorderModel(point_side, point_box, point_arc, fit_side, fit_box, None, edge_share, counts, box_depth,
                             radius, {})
        for m, fit, a, b, r_label, perimeter, r_max in fillets:
            if r_max < 1:
                continue
            sc = corners._Scorer(a, b, fit, so_far, m.shape, perimeter)
            arc_fits.append((corners._fit_radius(sc, r_max, so_far) - r_label, m.fold))
        fit_arc = _family([v for v, _ in arc_fits], [g for _, g in arc_fits], "px")[0]

    if point_side is None:
        counts["square"] = 0
    if None in (point_box, fit_box, box_depth):
        counts["box"] = 0
    if None in (point_arc, fit_arc, radius):
        counts["fillet"] = 0
    fitted_on = {
        "pages": len(measures), "folds": sorted({int(m.fold) for m in measures}),
        "sides": 4 * len(measures), "page_edge_sides": int(n_edge), "framed_sides_measured": len(side_v),
        "border_points": int(sum(len(m.points) for m in measures)), "side_points": len(vals),
        "box_points": int(sum(len(x) for x in box_v)), "arc_points": int(sum(len(x) for x in arc_v)),
        "labelled_corners": {k: sum(cl.kind == k for _, _, cl in kinds) for k in ("square", "box", "fillet")},
        "box_edges_fitted": len(boxfit_v), "fillets_fitted": len(arc_fits),
        "point_means_taken_off": {"point_side": side_mean, "point_box": box_mean, "point_arc": arc_mean},
        "point_side_elsewhere_share": float(side_else),
    }
    return BorderModel(point_side, point_box, point_arc, fit_side, fit_box, fit_arc, float(edge_share), counts,
                       box_depth, radius, fitted_on)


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
        arrays[f"points/{i}"], arrays[f"part/{i}"] = m.points, m.part
        arrays[f"resid/{i}"], arrays[f"outline/{i}"] = m.resid, m.outline
        pieces = {}
        for c, (origin, crop) in m.pieces.items():
            if id(crop) not in crops:
                crops[id(crop)] = len(crops)
                arrays[f"crop/{crops[id(crop)]}"] = crop
            pieces[",".join(c)] = [crops[id(crop)], int(origin[0]), int(origin[1])]
        meta.append({"sid": list(m.sid), "fold": m.fold, "shape": list(m.shape), "label": _label_json(m.label),
                     "outline_len": m.outline_len, "pieces": pieces})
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
                                   _label_from_json(d["label"]), z[f"points/{i}"], z[f"part/{i}"], z[f"resid/{i}"],
                                   float(d["outline_len"]), pieces, z[f"outline/{i}"]))
    return out
