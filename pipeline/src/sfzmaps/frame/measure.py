"""Measure every family, share and size the frame decision uses, from the hand labels and the network's held-out
border on the training pages (`fit_border_model` -> `spreads.BorderModel`).

`label_frame` reads a label: its rectangle, each side's tilt and bow, which sides are the paper's edge, and each
corner's kind (square, box, fillet) by marginal likelihood. `page_measure` measures one page: the network's border
points, each one's signed distance inward of the labelled outline and the part of the label it lies by, and per
labelled ruled side its frame rule's local slant (`rule_sides`). `with_side_rows` then measures, about the network's
rectangle under the fitted `point_side`, each side's printed lines as `snap` reads them (`side_rows`).
`fit_border_model` fits the families on all pages, the frame's aspect on the year's axes (a scan on its side
turned; no px size is shared across scans, whose resolutions differ). Component
counts are chosen by held-out likelihood over the page folds (`spreads`); the test frames never fit anything.
"""
from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy import sparse
from scipy.integrate import quad_vec
from scipy.optimize import brentq, linprog, minimize
from scipy.special import logsumexp
from scipy.stats import norm

from sfzmaps.frame import corners, rules, snap, spreads, year
from sfzmaps.frame.border import Rect, RectFit, border_points, fit_rectangle, network_kept
from sfzmaps.frame.geometry import CORNERS, SIDES, Canvas, CornerBox, Frame, e_along, half, uv_of
from sfzmaps.frame.spreads import BorderModel, Family, fit_family

PARTS = ("side", "box edge", "arc")  # `PageMeasure.part` codes 0, 1, 2
_POINT_CHUNK = 4096  # computational: border points per block in `_signed_distance` (memory only)
_SLICE_CHUNK = 4096  # computational: an `_evidence` run this short is scored whole, not split (speed only)
# measurement grid: the piece lengths (columns) at which `rule_sides` samples a frame rule's local slope and bow about
# the whole rule; `fit_border_model` fits sd(L) = exp(a + b log L) across them, so they set where the law is read,
# not any decision
PIECE_LENGTHS = (64, 128, 256, 512, 1024, 2048)
# the sign turning a rectangle's tilt into a side's inward slope: a line along the label's rectangle, seen from a
# rectangle turned dphi less, has inward slope sign * tan(dphi) (`geometry.Canvas.uv`; e = v, -v, u, -u)
TILT_SIGN = {"top": 1, "bottom": -1, "left": -1, "right": 1}


@dataclass(frozen=True)
class CornerLabel:
    """A labelled corner: `kind` "square", "box" or "fillet"; `box` the cut for a box (blank paper between box and
    corner included), else None; `radius` px for a fillet, else 0."""

    kind: str
    box: CornerBox | None
    radius: float


@dataclass(frozen=True)
class LabelFrame:
    """A label's frame: its rectangle, per side whether it is the page edge, per corner its `CornerLabel`, and per side
    its `curve` (c0, slope, bow), the labelled side's offset inward of the rectangle's side at along coordinate a:

        c0 + slope (a - m) + bow (1 - ((a - m) / hw)^2)  px

    m, hw: the side's middle and half length between its neighbours (`_middle`, as `Lines.bound`)."""

    rect: Rect
    edge: dict[str, bool]
    corners: dict[tuple, CornerLabel]
    curve: dict[str, tuple[float, float, float]]


@dataclass(frozen=True)
class RuleSide:
    """A labelled ruled side's frame rule (`rule_sides`): `n_span` columns between its neighbours; `frame` the
    columns its frame rule covers there; per gap-free piece of the frame rule, `piece_len` its columns
    (`PIECE_LENGTHS`), `piece_slope` its slope less the whole rule's (px per px) and `piece_bow` its quadratic term
    less the whole rule's times the span's half length squared (px)."""

    n_span: int
    frame: int
    piece_len: np.ndarray
    piece_slope: np.ndarray
    piece_bow: np.ndarray


@dataclass
class PageMeasure:
    """One training page's held-out border against its label.

    points: float32 (N, 2) page (x, y), the network's border points. part: int8 `PARTS` code of the label part each
    lies by. side: int8 `SIDES` index for a point by a side, else -1. resid: float32 signed distance inward of the
    labelled outline (px, + toward the map). outline_len: the outline's length (px). pieces: per labelled box or fillet
    corner, the network-outside piece holding its corner px, ((row, col) origin, bool crop), one crop shared by corners
    on one piece. outline: the label's vertices, (V, 2) page (x, y). strokes: `label_strokes`. rule_sides:
    `rule_sides`. turned: the scan lies on its side (`data.turned_sheets`): its width is its year's height.
    side_rows: `side_rows` about the network's rectangle (`with_side_rows`; empty until measured)."""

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
    rule_sides: dict = field(default_factory=dict)
    turned: bool = False
    side_rows: dict = field(default_factory=dict)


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
    """The closed outline through vertices `v` at points at most 1 px apart, vertices included (so the rectangle EM
    weighs the outline by length, not by vertex count)."""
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
    """Per side the along coordinate of page px (x, y) in the rectangle's frame."""
    u, v = Canvas.page(rect.phi, *rect.shape).uv(x, y)
    return {s: e_along(s, u, v)[1] for s in SIDES}


def _fit_curves(fit: RectFit, pts: np.ndarray, shape) -> dict[str, tuple[float, float, float]]:
    """Each side's (c0, slope, bow) about the rectangle's side (`LabelFrame.curve`), by EM on the outline points `pts`.

    A point is on side k (share_k x N(offset - curve_k; 0, sd_k) / the page's length along k) or elsewhere
    (share_4 / the page's area). M step: each curve by responsibility-weighted least squares in t = (a - m) / hw, each
    side its own sd (one shared sd would let exact page-edge sides narrow it before a tilted side's curve turns:
    1980-1990-zoning p01's bottom, 40 px over 3,300). Stops when the log likelihood stops rising."""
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
    # start flat, equal shares, sd the RMS offset from the nearest side (wide enough to hold a tilted side)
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
    """{s1: q1, s2: q2}: depths from the rectangle's sides of a box's inner corner lying `da`, `db` inward of the
    labelled sides s1, s2, q = d + offset(side, along at the corner), `offset` the labelled side's inward offset
    (`_curve_at`). Fixed point until the depths repeat."""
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
    """(from the labelled sides, from the rectangle's sides): per side the inward distance (px) of points (x, y)."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    straight = rect.distances(x, y)
    al = _along(rect, x, y)
    return {s: straight[s] - _curve_at(rect, curve, s, al[s]) for s in SIDES}, straight


def _d_side(a, b):
    """Signed distance inward of the corner's two sides: the smaller (as `corners`)."""
    return np.minimum(a, b)


def _d_fillet(a, b, r):
    """Signed distance inward of a fillet of radius r on the corner: the smaller of `_d_side` and the arc's
    r - |(a, b) - (r, r)|, the arc counting only where a < r and b < r."""
    near = (a < r) & (b < r)
    with np.errstate(invalid="ignore"):
        arc = np.where(near, r - np.hypot(a - r, b - r), np.inf)
    return np.minimum(_d_side(a, b), arc)


def _box_sdf(qa, qb):
    """Signed distance outward of a box, from qa and qb, each the distance outside the box along one axis."""
    out = (qa >= 0) | (qb >= 0)
    return np.where(out, np.hypot(np.maximum(qa, 0.0), np.maximum(qb, 0.0)), np.maximum(qa, qb))


def _d_box(a, b, depth_a, depth_b):
    """Signed distance inward of a corner box {a < depth_a, b < depth_b} on the corner (as `corners`). a, b are from
    the labelled sides, so the box edges follow the sides' tilt and bow and a box cannot stand in for a bowed side."""
    return np.minimum(_d_side(a, b), _box_sdf(a - depth_a, b - depth_b))


def _d_off_box(a, b, lo, hi, depth_b):
    """As `_d_box` for a box standing off a's side by blank paper: {lo <= a < hi, b < depth_b}, empty when hi <= lo."""
    return np.minimum(_d_side(a, b), _box_sdf(np.maximum(lo - a, a - hi), b - depth_b))


def _from_paper(runs: dict, shape, x, y) -> dict[str, np.ndarray]:
    """Per side the inward distance of page points (x, y) from the paper's edge (`snap.paper_runs`) at their column
    (top, bottom) or row (left, right)."""
    h, w = int(shape[0]), int(shape[1])
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    cx = np.clip(np.floor(x), 0, w - 1).astype(np.int64)
    ry = np.clip(np.floor(y), 0, h - 1).astype(np.int64)
    return {"top": y - runs["top"][cx], "bottom": (h - y) - runs["bottom"][cx],
            "left": x - runs["left"][ry], "right": (w - x) - runs["right"][ry]}


def _paper_curves(rect: Rect, paper: dict) -> dict[str, tuple[float, float, float]]:
    """Per side the paper's edge (`snap.paper_runs`) as a curve about the rectangle's side (`LabelFrame.curve`), fitted
    over the side's span by least absolute deviations, so map lines running off the paper do not bend it."""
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
    """Log likelihood of a corner's label points under a corner shape: distances to the shape iid N(0, sd) (`sd` the
    label's spread, `label_frame`), each point's place uniform over the perimeter plus the shape's added length. No
    "elsewhere" component: a label is the outline itself."""

    def __init__(self, n: int, sd: float, perimeter: float):
        self.n, self.sd, self.perimeter = n, sd, perimeter
        self.const = -n * (math.log(sd) + 0.5 * math.log(2.0 * math.pi))

    @property
    def step(self) -> float:
        """Integration step (px), sd / sqrt(n): the narrowest peak a size can have (each distance moves at most 1 px
        per px of size)."""
        return self.sd / math.sqrt(self.n) if self.n else 1.0

    def terms(self, d, extra) -> tuple[np.ndarray, np.ndarray]:
        """(log likelihood (m,), d / sd^2) for distances `d` (m, n) and added perimeters `extra` (m,)."""
        d = np.asarray(d, np.float64)
        ll = (self.const - 0.5 * (d * d).sum(axis=-1) / self.sd ** 2
              - d.shape[-1] * np.log(self.perimeter + np.asarray(extra)))
        return ll, d / self.sd ** 2

    def __call__(self, d, extra=0.0) -> np.ndarray:
        """Log likelihood of distances `d` (points on the last axis), the shape adding `extra` px of perimeter."""
        return self.terms(d, extra)[0]


def _best(score, starts: np.ndarray, bounds) -> tuple[np.ndarray, float]:
    """(sizes, score) maximising `score` ((m, k) sizes -> (m,)): the best of `starts` (n, k) (ties: the first),
    refined by Powell within `bounds` to float64 resolution."""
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
    """(log evidence, sizes, log likelihood) of a corner shape whose likelihood under `sc` peaks at sizes `x` (value
    `best`). `shape` maps sizes (m, k) to the points' distances (m, n) and added perimeter (m,).

    Each size j has a uniform prior on [0, ranges[j]]:
        log evidence = best + sum_j [log integral_0^range_j L(x with x_j = s) / L(x) ds - log range_j]
    Each integral is a trapezoid sum at `_OutlineScore.step` px. Distances and perimeter are monotone in each size, so
    a run of samples whose ends agree is constant, and otherwise is bounded by either end plus a tangent bound; runs
    under float64 resolution of `best` are skipped, others split at their middle down to `_SLICE_CHUNK` samples. When
    a sample beats `best`, Powell restarts from it and the evidence is redone."""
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
                """(ll, d, extra, d / sd^2) of samples `ks` of the slice."""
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
                """Score samples `ks` (each weighing `w` px), keeping their terms when `keep` (a run's ends); return
                a sample above `best`, else None."""
                ll, d, e, q = score(ks)
                for r, k in enumerate(ks if keep else ()):
                    ends[k] = (float(ll[r]), d[r].copy(), float(e[r]), q[r].copy())
                logs.append(ll - best + np.log(w))
                top = int(np.argmax(ll))
                return ks[top] if ll[top] > best + res else None

            # re-centre only above the float64 resolution of the summed log likelihood, or rounding loops for ever
            res = n * float(np.finfo(np.float64).eps) * abs(best)
            top = scored(np.array([0, m]), np.array([dt / 2.0, dt / 2.0]))
            live = [(0, m)]
            while top is None and live:
                k0, k1 = live.pop()
                cnt = k1 - k0 - 1
                if cnt <= 0:
                    continue
                if cnt <= _SLICE_CHUNK:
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
        # Powell stopped short: refine from the higher sample and integrate again
        x, best = _best(lambda p: sc(*shape(p)), higher[None, :], [(0.0, r) for r in ranges])


def _corner_kind(a, b, turn, sc: _OutlineScore, fillet_allowed: bool, ext: tuple[float, float]):
    """(log evidence, (kind, depth across s1, depth across s2, radius)) of the likeliest kind of one labelled corner,
    by marginal likelihood (`_evidence`; ties: fewer sizes).

    a, b: the corner's points' (vertices and segment midpoints) distances from the labelled sides s1, s2; `turn` marks
    the vertices, where size searches start; `ext`: the frame's extent across s1 and s2, each size's range. Kinds:
    square; fillet (if `fillet_allowed`); box; box standing off one side by blank paper (inner corners at two
    vertices)."""
    e1, e2 = ext
    # a vertex within one integration step of a side starts no shape: the evidence cannot resolve a shape that small
    # and would charge it no Occam factor (exact labels' corners read as boxes 1e-14 px deep)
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
        # a box off one side by blank paper: inner corners at a pair of vertices; its two side edges add 2 x depth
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
    """The `LabelFrame` of a label outline `polygon` (page px x, y) on a page of `shape` (h, w); `lum` the page, to
    find where its paper ends (None: the paper fills the image).

    Rectangle: `border.fit_rectangle` on the outline at 1 px. A side is the page edge when the median of its points'
    distance inward of the paper's edge is 0; its curve is then the paper's edge, else `_fit_curves`. Corners:
    `_corner_kind` on the vertices and segment midpoints, at sd = hypot(stray, grid / sqrt 12): stray the vertices'
    RMS distance from their own fitted rectangle (page-edge sides from the paper's edge), grid the label's px grid."""
    h, w = int(shape[0]), int(shape[1])
    v = _vertices(polygon)
    pts = _densify(v)
    fit = fit_rectangle(pts, (h, w), None)
    rect = fit.rect
    owner = np.argmax(fit.resp, axis=1)
    runs = snap.paper_runs(lum, (h, w))
    paper = _paper_curves(rect, runs)
    from_paper = _from_paper(runs, (h, w), pts[:, 0], pts[:, 1])
    edge = {}
    for k, s in enumerate(SIDES):
        mine = owner == k
        edge[s] = bool(mine.any() and np.median(np.maximum(from_paper[s][mine], 0.0)) == 0.0)
    curve = _fit_curves(fit, pts, (h, w))
    curve.update({s: paper[s] for s in SIDES if edge[s]})
    lo_t, hi_t = rect.ends("top")
    lo_l, hi_l = rect.ends("left")
    perimeter = 2.0 * ((hi_t - lo_t) + (hi_l - lo_l))
    # segment midpoints too: a hand's straight stroke says the outline runs there, so a shape edge it does not trace
    # costs
    q = np.concatenate([v, (v + np.roll(v, -1, axis=0)) / 2.0])
    turn = np.arange(len(q)) < len(v)
    d = _dists(rect, curve, q[:, 0], q[:, 1])[0]
    s1_of = np.where(d["top"] <= d["bottom"], "top", "bottom")
    s2_of = np.where(d["left"] <= d["right"], "left", "right")
    # the label's sd: the vertices' stray from their own straight rectangle. Taken about the densified outline (its
    # points lie on segments) or the curves (they absorb the stray) it is too small, and jittered corners read as boxes
    fv = fit_rectangle(v, (h, w), None)
    dv, pv = fv.rect.distances(v[:, 0], v[:, 1]), _dists(rect, curve, v[:, 0], v[:, 1])[0]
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
    """(part, side) per page point (x, y): the `PARTS` code of the label part it lies by in its corner quadrant, and
    its `SIDES` index when by a side (else -1)."""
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
    """The label's sides as a `Frame` (page-edge sides unframed, framed sides with their curve's tilt and bow), in
    place of the decision's snapped frame."""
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
    """(distance, nearest): each point's distance to the closed outline through `v`, + inside (even-odd rule), and
    its nearest point on the outline."""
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
    """Per labelled box or fillet corner, the network-outside piece inside the label's frame holding its corner px (as
    `corners` takes it inside the snapped frame), cropped: ((row, col) origin, bool crop), shared by corners on it."""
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
    """Per corner between two framed sides, its printed arc strokes about the label's sides: `corners.strokes`'
    (faces, angular coverages), read without network chances."""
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


def rule_sides(lf: LabelFrame, lum: np.ndarray) -> dict[str, RuleSide]:
    """Per labelled side not on the page edge, its `RuleSide`.

    Lines: `snap.rule_lines` of `rules.rule_labels(lum)` in the label rectangle's frame, read with no chances (as
    `label_strokes`). Span: the rectangle's side between its neighbours (`Rect.ends`). The frame rule: the same-family
    line with ink in the span whose inner face (median over its span columns) lies nearest the labelled side's (median
    of `_curve_at` over the span's columns). Pieces: the frame rule's span columns cut into runs of L from the first,
    kept when gap-free; slope from a line fit, quadratic term from a quadratic fit, each less the whole rule's. A side
    whose frame rule has under 3 span columns (no quadratic) is left out."""
    rect = lf.rect
    blank = np.broadcast_to(np.float32(0.0), (3, *np.shape(lum)))
    lines = snap.rule_lines(rules.rule_labels(lum), lum, blank, rect)
    out = {}
    for s in SIDES:
        if lf.edge[s]:
            continue
        inward, span = snap.INWARD[s], rect.ends(s)
        lo, hi = math.ceil(span[0]), math.floor(span[1])
        if hi < lo:
            continue
        want = inward * (rect.beta[s] + float(np.median(_curve_at(rect, lf.curve, s, np.arange(lo, hi + 1.0)))))
        got = []  # (distance from the labelled side, line index, covered span columns)
        for k, ln in enumerate(lines):
            if ln.horizontal != (s in ("top", "bottom")):
                continue
            m = snap._in_span(ln.cols, span)
            if m.any():
                face = (ln.inner_max if inward > 0 else ln.inner_min)[m]
                got.append((abs(float(np.median(face)) - want), k, int(m.sum())))
        if not got:
            continue
        got.sort()
        _, kf, k_frame = got[0]
        if k_frame < 3:
            continue
        ln = lines[kf]
        m = snap._in_span(ln.cols, span)
        a = ln.cols[m].astype(np.float64)
        y = (ln.inner_max if inward > 0 else ln.inner_min)[m].astype(np.float64)
        whole_slope, whole_c2 = np.polyfit(a, y, 1)[0], np.polyfit(a, y, 2)[0]
        hw2 = ((span[1] - span[0]) / 2.0) ** 2
        lens, slopes, bows = [], [], []
        for L in PIECE_LENGTHS:
            for st in range(0, len(a) - L + 1, L):
                if a[st + L - 1] - a[st] != L - 1:
                    continue
                seg = slice(st, st + L)
                lens.append(L)
                slopes.append(np.polyfit(a[seg], y[seg], 1)[0] - whole_slope)
                bows.append((np.polyfit(a[seg], y[seg], 2)[0] - whole_c2) * hw2)
        out[s] = RuleSide(hi - lo + 1, k_frame, np.array(lens, np.int64), np.array(slopes, np.float64),
                          np.array(bows, np.float64))
    return out


@dataclass(frozen=True)
class SideRows:
    """A side of the network's fitted rectangle on a training page (`side_rows`), in that rectangle's frame and its
    side's span, as `snap.side_candidates` sees it. e is the side's inward coordinate (`Rect.distances` + beta).

    `n_span`: the span's integer columns; `extent`: the page across the side (px); `net`: the network's side's e
    (beta); `label`: the labelled side's e (median over the labelled outline's points by that side; NaN if none);
    `edge`: the label puts the side on the page edge; `paper`: the paper's edge's e (`snap.paper_edge_across`). Per
    line of `snap.span_lines` (same family, ink in the span, short of the opposite side; `snap.rule_lines` read on
    the network's chances): `k` covered columns, `face` its inner face's e (median over the span), `reading` its
    network reading (p1 + p2 over its ink)."""

    n_span: int
    extent: float
    net: float
    label: float
    edge: bool
    paper: float
    k: np.ndarray
    face: np.ndarray
    reading: np.ndarray


def side_rows(m: PageMeasure, lum: np.ndarray, p_net: np.ndarray, rect: Rect,
              labels: tuple[np.ndarray, int] | None = None) -> dict[str, SideRows]:
    """Per side of `rect` (the network's rectangle, `fit_rectangle` with the fitted `point_side`), its `SideRows`;
    `labels`: `rules.rule_labels(lum)` (computed when None)."""
    lum = np.asarray(lum, np.float32)
    lines = snap.rule_lines(rules.rule_labels(lum) if labels is None else labels, lum, p_net, rect)
    runs = snap.paper_runs(lum, lum.shape)
    dens = _densify(m.outline)
    part, side = _parts(m.label, dens[:, 0], dens[:, 1])
    dd = rect.distances(dens[:, 0], dens[:, 1])
    out = {}
    for j, s in enumerate(SIDES):
        fitted, inward, span, _, horizontal, _, edge, extent, opp = snap.side_args(rect, lines, None, m.shape, s,
                                                                                   runs)
        n_span = math.floor(span[1]) - math.ceil(span[0]) + 1
        mine = (part == 0) & (side == j)
        label = rect.beta[s] + float(np.median(dd[s][mine])) if mine.any() else math.nan
        rows = snap.span_lines(lines, inward, span, horizontal, opp)
        out[s] = SideRows(int(n_span), float(extent), float(rect.beta[s]), float(label), bool(m.label.edge[s]),
                          float(inward * edge), np.array([c for _, c, _, _ in rows], np.int64),
                          np.array([e for *_, e in rows], np.float64),
                          np.array([lines[k].reading for k, *_ in rows], np.float64))
    return out


def with_side_rows(m: PageMeasure, lum: np.ndarray, p_net: np.ndarray, point_side: Family,
                   labels: tuple[np.ndarray, int] | None = None) -> PageMeasure:
    """`m` with its `side_rows` measured about the network's rectangle under `point_side` (`fit_point_side`'s, as
    `fit_border_model` refits it)."""
    rect = fit_rectangle(m.points.astype(np.float64), m.shape, point_side).rect
    return dataclasses.replace(m, side_rows=side_rows(m, lum, p_net, rect, labels))


def page_measure(sid, fold: int, p_net: np.ndarray, polygon, lum: np.ndarray, turned: bool = False) -> PageMeasure:
    """One page's `PageMeasure`: `p_net` (3, h, w) the network's held-out chances (`run.chances` of the dev logits, no
    long-line curve), `polygon` the label's map outline, `lum` the page, `turned` the scan lies on its side."""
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
                       label_strokes(lf, lum), rule_sides(lf, np.asarray(lum, np.float32)), bool(turned))


# ---------------------------------------------------------------------------------------------------------------- model


def _family(values, groups, scale: str, background=None, weights=None) -> tuple[Family | None, float]:
    """`spreads.fit_family`, or (None, 0.0) when the values cannot carry a spread (fewer than two distinct)."""
    x = np.asarray(values, np.float64)
    if len(np.unique(x)) < 2:
        return None, 0.0
    return fit_family(x, np.asarray(groups), scale, None if background is None else np.asarray(background),
                      None if weights is None else np.asarray(weights))


def _centred(fam: Family | None) -> tuple[Family | None, float]:
    """(family with its median taken off every component mean, the median). The median, not the mean: a few percent
    of points far inside the map would pull the mean off the sharp core."""
    if fam is None:
        return None, 0.0
    w, mu, sd = (np.asarray(t, np.float64) for t in (fam.weights, fam.means, fam.sds))
    lo, hi = float(mu.min()), float(mu.max())  # each component holds half its weight below its mean
    m = lo if lo == hi else brentq(lambda x: float(np.dot(w, norm.cdf((x - mu) / sd))) - 0.5, lo, hi,
                                   xtol=float(np.spacing(max(abs(lo), abs(hi)))))
    return Family(fam.scale, fam.weights, tuple(float(v - m) for v in mu), fam.sds), float(m)


def _next_to(points: np.ndarray, origin, crop: np.ndarray) -> np.ndarray:
    """Bool per border point: in or 8-adjacent to the piece (as `corners` takes the piece's points)."""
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
    """The labelled fillet arc's radius about `rect`'s sides, measured as `corners` measures a printed stroke's face:
    the angle-weighted median of `corners._rho` over the densified outline's arc points in the corner's quadrant. NaN
    when none lies inward of both of `rect`'s sides."""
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
    """`fit_point_side`'s result: `point_side` (centred), its "elsewhere" share, the median taken off, the point
    count."""

    point_side: Family
    elsewhere_share: float
    mean_taken_off: float
    n_points: int


def fit_point_side(measures: list[PageMeasure]) -> SideFit:
    """Pass 1: `point_side`, the family of the border points' `resid` by labelled framed sides, beside a uniform
    elsewhere (`_bg`), centred. Page-edge sides are left out: their points lie on the scan's last row or column,
    exactly on the label, and would make a false sharp core."""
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


def _off_share(fam: Family | None, share: float, values, background, weights=None) -> float:
    """`side_off`: the chance the network's edge says nothing about a side, the Jeffreys predictive of the uniform's
    count (never 0, unlike the maximum likelihood `share`):

        (sum_i c_i r_i + 1/2) / (sum_i c_i + 1)

    r_i: value i's responsibility for the uniform (weight `share`, density `background[i]`) beside `fam`; c_i its
    weight (default 1)."""
    x, bg = np.asarray(values, np.float64), np.asarray(background, np.float64)
    c = np.ones(len(x)) if weights is None else np.asarray(weights, np.float64)
    r = np.zeros(len(x))
    if fam is not None and share > 0:
        with np.errstate(divide="ignore"):
            lu = math.log(share) + np.log(bg)
            lf = (np.log1p(-share) if share < 1 else -np.inf) + fam.logpdf(x)
        r = np.exp(lu - np.logaddexp(lu, lf))
    return float((c @ r + 0.5) / (c.sum() + 1))


AXES = year.AXES  # axis -> (side, side, its index in the page shape)


def _year_axes(m: PageMeasure) -> dict[str, tuple[str, str, int]]:
    """Per year axis, the page's (side, side, shape index) measuring it (`year.page_axis`: a turned page's left and
    right measure the year's height)."""
    return {a: AXES[year.page_axis(a, m.turned)] for a in AXES}


def _frame_sizes(m: PageMeasure) -> dict[str, float]:
    """The labelled frame's size (px) per year axis with neither side the page edge: -(beta_s1 + beta_s2); only
    their ratio is used (`_aspect`)."""
    b = m.label.rect.beta
    return {a: -(b[s1] + b[s2]) for a, (s1, s2, _) in _year_axes(m).items()
            if not (m.label.edge[s1] or m.label.edge[s2])}


_EPS64 = float(np.finfo(np.float64).eps)
_Z_EPS = math.sqrt(-2.0 * math.log(_EPS64))  # computational: sds past which a Gaussian is below eps of its peak


_W_GRID_MAX = 2 ** 16  # computational (memory only): past this many grid points `_size_ll` integrates adaptively


def _w_grid(x: np.ndarray, sds: np.ndarray) -> tuple[np.ndarray, float]:
    """(points, step) of a uniform grid over the year's log size w for values `x` (n,) and component sds: step
    min(sd) / sqrt(n), the sd of the narrowest product of densities, from z_eps of the widest sd below the values
    to as far above (past them every product is below eps of its peak). The trapezoid rule on it is exact to
    rounding for such Gaussian products (computational; `test_frame_measure` checks it against the exact sum over
    the K^n component assignments)."""
    lo, hi, h = _w_span(x, sds)
    return lo + h * np.arange(math.ceil((hi - lo) / h) + 1), h


def _w_span(x: np.ndarray, sds: np.ndarray) -> tuple[float, float, float]:
    """(lo, hi, step) of `_w_grid`."""
    reach = _Z_EPS * float(np.max(sds))
    return float(x.min()) - reach, float(x.max()) + reach, float(np.min(sds)) / math.sqrt(len(x))


def _w_terms(w: np.ndarray, x: np.ndarray, lw: np.ndarray, sds: np.ndarray):
    """At each w (G,): log prod_s sum_k pi_k N(x_s - w; sd_k) (G,), each value's component shares r (G, n, K) and
    z^2 = ((x_s - w) / sd_k)^2 (G, n, K)."""
    z2 = ((x[None, :] - w[:, None])[..., None] / sds) ** 2
    lk = lw - np.log(sds) - 0.5 * math.log(2 * math.pi) - 0.5 * z2
    lm = logsumexp(lk, axis=2)
    return lm.sum(axis=1), np.exp(lk - lm[..., None]), z2


def _size_ll_quad(x: np.ndarray, lw: np.ndarray, sds: np.ndarray, grad: bool):
    """`_size_ll`'s "sheet" integral by adaptive Gauss-Kronrod (`quad_vec`, relative 1e-12, computational) with
    breakpoints at each value and z_eps sds of every component either side, for components so unlike that
    `_w_grid` would pass `_W_GRID_MAX` points."""
    lo, hi, _ = _w_span(x, sds)
    pts = np.unique(np.clip(np.concatenate([x, (x[:, None] + _Z_EPS * np.r_[-sds, sds]).ravel()]), lo, hi))
    c = float(_w_terms(pts, x, lw, sds)[0].max())

    def f(w):
        lt, r, z2 = _w_terms(np.array([w]), x, lw, sds)
        e = math.exp(float(lt[0]) - c)
        return np.r_[e, e * r[0].sum(axis=0), e * (r[0] * z2[0]).sum(axis=0)] if grad else np.array([e])
    val, _ = quad_vec(f, lo, hi, epsrel=1e-12, norm="max", points=pts[(pts > lo) & (pts < hi)])
    tot = math.log(val[0]) + c
    if not grad:
        return tot
    K = len(sds)
    rk, rs = val[1:1 + K] / val[0], val[1 + K:] / val[0]
    return tot, np.r_[rk - len(x) * np.exp(lw), rs - rk]


def _size_ll(x: np.ndarray, lw: np.ndarray, sds: np.ndarray, sharing: str, grad: bool = False):
    """log p(x) of one series' log aspects `x`, the year's log aspect w integrated out (flat), under
    the centred mixture (log weights `lw`, sds `sds`): "year" one component for the group (closed form), "sheet" one
    per value (log int prod_s sum_k pi_k N(x_s - w; sd_k) dw, the trapezoid rule on `_w_grid`, or `_size_ll_quad`
    past `_W_GRID_MAX` points). With `grad`, also its gradient in (weight logits, log sds)."""
    K, n = len(sds), len(x)
    if n <= 1:
        return (0.0, np.zeros(2 * K)) if grad else 0.0
    if sharing == "year":
        ss = float(((x - x.mean()) ** 2).sum())
        li = (-0.5 * (n - 1) * math.log(2 * math.pi) - (n - 1) * np.log(sds) - 0.5 * math.log(n)
              - ss / (2 * sds ** 2))
        tot = float(logsumexp(lw + li))
        if not grad:
            return tot
        r = np.exp(lw + li - tot)
        return tot, np.r_[r - np.exp(lw), r * (ss / sds ** 2 - (n - 1))]
    lo, hi, h = _w_span(x, sds)
    if (hi - lo) / h + 1 > _W_GRID_MAX:
        return _size_ll_quad(x, lw, sds, grad)
    w, h = _w_grid(x, sds)
    lt, r, z2 = _w_terms(w, x, lw, sds)
    tot = float(logsumexp(lt)) + math.log(h)
    if not grad:
        return tot
    rho = np.exp(lt - tot + math.log(h))  # (G,)
    rk = np.einsum("g,gnk->k", rho, r)
    rs = np.einsum("g,gnk,gnk->k", rho, r, z2)
    return tot, np.r_[rk - n * np.exp(lw), rs - rk]


def _size_fit(groups: list[np.ndarray], sharing: str, m: int, start_sd: np.ndarray):
    """(log weights, sds, log likelihood) of `m` centred components on `groups` (log aspects) under `sharing`, maximum
    likelihood by L-BFGS-B (`_size_ll`'s gradient) from equal weights and sds at `start_sd`'s m quantiles."""
    th0 = np.r_[np.zeros(m), np.log(np.quantile(start_sd, (np.arange(m) + 0.5) / m))]

    def nll(th):
        lw, sds = th[:m] - logsumexp(th[:m]), np.exp(th[m:])
        tot, g = 0.0, np.zeros(2 * m)
        for x in groups:
            v, gv = _size_ll(x, lw, sds, sharing, grad=True)
            tot, g = tot + v, g + gv
        return -tot, -g
    res = minimize(nll, th0, jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] * m + [(-spreads._LOG_AB, spreads._LOG_AB)] * m)
    return res.x[:m] - logsumexp(res.x[:m]), np.exp(res.x[m:]), -float(res.fun)


def _size_held_out(groups: list[tuple[np.ndarray, np.ndarray]], sharing: str, m: int, start_sd: np.ndarray) -> float:
    """Held-out log likelihood over the page folds: per fold, the fit on the other folds' sizes, each group scored as
    log p(all its sizes) - log p(its other folds' sizes)."""
    folds = np.unique(np.concatenate([f for f, _ in groups]))
    total = 0.0
    for k in folds:
        lw, sds, _ = _size_fit([x[f != k] for f, x in groups if (f != k).any()], sharing, m, start_sd)
        for f, x in groups:
            if (f == k).any():
                total += _size_ll(x, lw, sds, sharing) - _size_ll(x[f != k], lw, sds, sharing)
    return total


def _aspect(m: PageMeasure) -> float | None:
    """log(W / H) of the labelled frame on the year's axes (`_frame_sizes`: a turned page's upright frame); None when
    a side is the page edge."""
    size = _frame_sizes(m)
    return math.log(size["width"] / size["height"]) if len(size) == 2 else None


def _year_fields(measures: list[PageMeasure]) -> tuple[Family | None, str, spreads.Predictive | None, dict]:
    """(sheet_aspect, year_sharing, year_aspect, fitted_on["year"]) of the labelled frames; no px size anywhere.

    sheet_aspect: a "log ratio" mixture with centred components of a sheet's log aspect log(W / H) about its year's
    (the year's integrated out with a flat prior per series, `_size_ll`); year_sharing "sheet" (each sheet draws its
    own component) or "year" (one per series). For each sharing the count grows from one while the held-out log
    likelihood over the page folds rises (`_size_held_out`); the sharing with the higher held-out likelihood is kept,
    fitted on all aspects. year_aspect: the `spreads.Predictive` of the series' mean log aspects. Only sheets with no
    page-edge side (`_aspect`); axes are the year's (`_year_axes`)."""
    by = {}  # series -> [(fold, log aspect)]
    for m in measures:
        x = _aspect(m)
        if x is not None:
            by.setdefault(m.sid[0], []).append((m.fold, x))
    year_aspect = spreads.Predictive.of(np.array([np.mean([x for _, x in r]) for _, r in sorted(by.items())]),
                                        "log ratio")
    groups = [(np.array([f for f, _ in r]), np.array([x for _, x in r])) for _, r in sorted(by.items())]
    # groups whose aspects differ (equal values leave a rounding residual of the mean, not a spread)
    res = np.concatenate([np.abs(x - x.mean()) * math.sqrt(len(x) / (len(x) - 1)) for _, x in groups
                          if len(x) > 1 and np.ptp(x) > 0] or [np.zeros(0)])
    on = {"series": {name: len(r) for name, r in sorted(by.items())},
          "values": int(sum(len(r) for r in by.values() if len(r) > 1))}
    if not (res > 0).any() or len({int(f) for g, _ in groups for f in g}) < 2:
        return None, "sheet", year_aspect, on
    start_sd = res[res > 0]
    best = {}
    for sharing in BorderModel.SHARINGS:
        m, held = 1, {"1": _size_held_out(groups, sharing, 1, start_sd)}
        while True:
            nxt = _size_held_out(groups, sharing, m + 1, start_sd)
            held[str(m + 1)] = nxt
            if not nxt > held[str(m)]:
                break
            m += 1
        best[sharing] = (held[str(m)], m, held)
    sharing = max(BorderModel.SHARINGS, key=lambda s: best[s][0])
    m = best[sharing][1]
    lw, sds, ll = _size_fit([x for _, x in groups], sharing, m, start_sd)
    fam = Family("log ratio", tuple(map(float, np.exp(lw))), (0.0,) * m, tuple(map(float, sds)))
    on.update(sharing=sharing, held_out_log_lik={s: best[s][2] for s in best}, log_lik=ll)
    return fam, sharing, year_aspect, on


def _frame_long(m: PageMeasure) -> float:
    """The labelled frame's long side (px), as `corners` takes a snapped frame's: max(`corners._Geom.extent`)."""
    return float(max(corners._Geom(_label_as_frame(m.label, m.shape), m.label.rect.phi, m.shape).extent()))


def fit_border_model(measures: list[PageMeasure], side_fit: SideFit | None = None) -> BorderModel:
    """The `BorderModel` of the training pages' measures.

    Pass 1: `point_side` (`fit_point_side`; `side_fit` if given, the same pages' fit). Pass 2 refits each page's
    rectangle with it and measures, about that fitted rectangle, as the decision does:
      side picking (`_side_fields` of the pages' `side_rows`, measured about the same rectangle by `with_side_rows`):
        fit_side, side_off, fit_edge, edge_off, the coverage and reading families, the line rate;
      point_box, point_arc: border points by a labelled box edge or arc (the shape nearer than all four sides),
        centred.
      fit_box: `corners.fit_box_region` on the corner piece less the labelled box edges (px).
      fit_arc: `corners._fit_radius` on the piece less the labelled arc (`_label_arc_face`) (px), as
        `corners._arc_strokes` compares them.
    From the labels: edge_share (Jeffreys predictive of the page-edge count), corner and page counts, box depths (log
    shares of the page's long side), fillet radii (log shares of the frame's long side, `_frame_long`), the
    printed-arc coverage at fillets and square corners. Then the year's frame shape (`_year_fields`: aspects, no px
    size) and side picking (`_side_fields`; a labelled ruled side's slope taken about the pass-2 rectangle: slope +
    TILT_SIGN[side] tan(label phi - fitted phi)). A corner kind missing a
    family gets count 0."""
    if not measures:
        raise ValueError("no measured pages: nothing to fit a border model on")
    sf = fit_point_side(measures) if side_fit is None else side_fit
    point_side = sf.point_side

    # pass 2
    box_v, box_g, box_b, arc_v, arc_g, arc_b = [], [], [], [], [], []
    boxfit_v, boxfit_g, fillets = [], [], []
    slopes = []  # each labelled ruled side's slope seen from the fitted rectangle
    for m in measures:
        fit = fit_rectangle(m.points.astype(np.float64), m.shape, point_side)
        rect = fit.rect
        dphi = math.tan(math.radians(m.label.rect.phi - rect.phi))
        slopes.extend(m.label.curve[s][1] + TILT_SIGN[s] * dphi for s in m.rule_sides)
        geom = corners._Geom(_label_as_frame(m.label, m.shape), m.label.rect.phi, m.shape)
        width, height = geom.extent()
        for c, (origin, crop) in m.pieces.items():
            s1, s2 = c
            cl = m.label.corners[c]
            near = _next_to(m.points, origin, crop)
            bx, by = m.points[near, 0].astype(np.float64), m.points[near, 1].astype(np.float64)
            dn = rect.distances(bx, by)
            a, b = dn[s1], dn[s2]
            # a point is the shape's when nearer than all four sides (as `corners._Scorer`)
            d_rect = np.min(np.stack([dn[s] for s in SIDES]), axis=0)
            if cl.kind == "box":
                depth = {s: cl.box.inner[s] - m.label.rect.beta[s] for s in c}
                d = _box_sdf(a - depth[s1], b - depth[s2])
                on = d < d_rect
                box_v.append(d[on]), box_g.append(np.full(int(on.sum()), m.fold)), box_b.append(_bg(m, int(on.sum())))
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
                arc_v.append(d[on]), arc_g.append(np.full(int(on.sum()), m.fold)), arc_b.append(_bg(m, int(on.sum())))
                fillets.append((m, c, fit, dn, _label_arc_face(m.label, m.outline, rect, c), 2.0 * (width + height),
                                int(math.floor(min(width, height)))))
    cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0))  # noqa: E731
    point_box, box_mean = _centred(_family(cat(box_v), cat(box_g), "px", cat(box_b))[0])
    point_arc, arc_mean = _centred(_family(cat(arc_v), cat(arc_g), "px", cat(arc_b))[0])
    sides, sides_on = _side_fields(measures, slopes)
    fit_side = sides["fit_side"]
    fit_box = _family(boxfit_v, boxfit_g, "px")[0]

    # from the labels
    n_edge = sum(sum(m.label.edge.values()) for m in measures)
    edge_share = (n_edge + 0.5) / (4 * len(measures) + 1)
    kinds = [(m, c, cl) for m in measures for c, cl in m.label.corners.items()]
    counts = {k: sum(cl.kind == k for _, _, cl in kinds) for k in ("square", "box", "fillet")}
    rounded = [m for m in measures if any(cl.kind == "fillet" for cl in m.label.corners.values())]
    page_counts = {"rounded": len(rounded), "square": len(measures) - len(rounded)}
    # a box's two depths jointly, in the corner's order (top/bottom, left/right)
    depths = [[math.log((cl.box.inner[s] - m.label.rect.beta[s]) / float(max(m.shape))) for s in c]
              for m, c, cl in kinds if cl.kind == "box"]
    box_depth = spreads.Predictive.of(np.array(depths).reshape(-1, 2), "log share")
    # radius: one value per rounded page, its fillets' mean log share; radius_within: the pooled within-page sd
    per_page = [np.array([math.log(cl.radius / _frame_long(m)) for cl in m.label.corners.values()
                          if cl.kind == "fillet"]) for m in rounded]
    radius = spreads.Predictive.of(np.array([float(r.mean()) for r in per_page]), "log share")
    n_fil = sum(len(r) for r in per_page)
    ss = sum(float(((r - r.mean()) ** 2).sum()) for r in per_page)
    radius_within = math.sqrt(ss / (n_fil - len(per_page))) if n_fil > len(per_page) and ss > 0 else None

    # printed-arc coverage (`corners.arc_cover`) at labelled fillets and square corners between framed sides
    cov_v = {"fillet": [], "square": []}
    cov_none, cov_full = {"fillet": 0, "square": 0}, {"fillet": 0, "square": 0}
    if radius is not None:
        for m in measures:
            for c, (face, cv) in m.strokes.items():
                kind = m.label.corners[c].kind
                if kind not in cov_v:
                    continue
                x = corners.arc_cover(face, cv, radius, _frame_long(m)) if len(face) else None
                if x is None:
                    cov_none[kind] += 1
                elif corners.full_cover(x):  # the whole quarter arc, counted apart
                    cov_full[kind] += 1
                else:
                    cov_v[kind].append((math.log(x), m.fold))
    cover = {k: _family([x for x, _ in v], [g for _, g in v], "log share")[0] if v else None
             for k, v in cov_v.items()}
    cover_counts = {}
    for k in cov_v:
        cover_counts.update({k: len(cov_v[k]) + cov_none[k] + cov_full[k], f"{k}_none": cov_none[k],
                             f"{k}_full": cov_full[k]})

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
        "sides": 4 * len(measures), "page_edge_sides": int(n_edge),
        "border_points": int(sum(len(m.points) for m in measures)), "side_points": sf.n_points,
        "box_points": int(sum(len(x) for x in box_v)), "arc_points": int(sum(len(x) for x in arc_v)),
        "labelled_corners": {k: sum(cl.kind == k for _, _, cl in kinds) for k in ("square", "box", "fillet")},
        "boxes": len(depths), "rounded_pages": len(rounded), "fillets_on_rounded_pages": n_fil,
        "box_edges_fitted": len(boxfit_v), "fillets_fitted": len(arc_fits),
        "point_means_taken_off": {"point_side": sf.mean_taken_off, "point_box": box_mean, "point_arc": arc_mean},
        "point_side_elsewhere_share": sf.elsewhere_share,
    }

    sheet_aspect, sharing, year_aspect, year_on = _year_fields(measures)
    fitted_on.update(year=year_on, side_picking=sides_on)
    sides.pop("fit_side")
    model = BorderModel(point_side, point_box, point_arc, fit_side, fit_box, fit_arc, float(edge_share), counts,
                        box_depth, radius, fitted_on, page_counts, radius_within, cover["fillet"], cover["square"],
                        cover_counts, sheet_aspect=sheet_aspect, year_aspect=year_aspect, year_sharing=sharing,
                        **sides)
    power, power_on = _reading_power(measures, model)
    fitted_on["side_picking"]["reading_power"] = power_on
    return dataclasses.replace(model, reading_power=power)


def _mean_sd(values) -> tuple[float, float] | None:
    """(mean, sd) of `values`, the Gaussian's maximum likelihood; None with fewer than two distinct."""
    x = np.asarray(values, np.float64)
    return (float(x.mean()), float(x.std())) if len(np.unique(x)) > 1 else None


def _piece_law(lengths: np.ndarray, devs: np.ndarray) -> tuple[float, float] | None:
    """(a, b) of sd(L) = exp(a + b log L): least squares of log sd on log L over the lengths, sd each length's
    deviations' sd (ML). None with under two lengths holding two distinct deviations."""
    pts = [(math.log(L), math.log(float(np.std(devs[lengths == L])))) for L in np.unique(lengths)
           if len(np.unique(devs[lengths == L])) > 1]
    if len(pts) < 2:
        return None
    b, a = np.polyfit(*zip(*pts), 1)
    return float(a), float(b)


def _count_form(k, n, groups, wt) -> tuple:
    """(mixture, record) of lines' covered counts k of n weighted `wt`: a share (`spreads.fit_beta_mix`) or a length
    (`spreads.fit_length_mix`), whichever scores higher held out over `groups` at its chosen count (in sample with
    one group)."""
    fits = {"share": spreads.fit_beta_mix(k, n, groups, wt), "length": spreads.fit_length_mix(k, n, groups, wt)}

    def score(form):
        mix, rec = fits[form]
        held = rec["held_out_log_lik"].get(str(rec["components"]))
        return float(wt @ mix.logpmf(k, n)) if held is None else held
    by = {f: score(f) for f in fits}
    form = max(fits, key=by.get)
    return fits[form][0], {**fits[form][1], "form": form, "log_lik_by_form": by}


def _match_weights(r: SideRows, match: Family | None, u: float) -> np.ndarray:
    """Each line's chance w_j of being the labelled ruled side's frame rule (`_side_fields`' match); zeros on a page
    edge or with no match family."""
    if r.edge or match is None or not len(r.k):
        return np.zeros(len(r.k))
    with np.errstate(divide="ignore"):
        lm = math.log1p(-u) + match.logpdf(r.label - r.face) - math.log(len(r.k))
        lu = math.log(u) - math.log(r.extent) if u > 0 else -math.inf
    return np.exp(lm - np.logaddexp(lu, logsumexp(lm)))


def _side_lines(r: SideRows) -> list[snap.RuleLine]:
    """`snap.RuleLine`s standing for a side's rows: k columns from the span's start, the face constant (`snap`
    sees only a line's covered count, face and reading)."""
    return [snap.RuleLine(True, np.arange(k), np.full(k, f), np.full(k, f), float(q))
            for k, f, q in zip(r.k, r.face, r.reading)]


def _reading_power(measures: list[PageMeasure], model: BorderModel) -> tuple[float | None, dict]:
    """(tau, record): the power on the reading term R (`snap.reading_ratio`) that maximises the labelled sides'
    summed log chance of their own candidate under `model` (L-BFGS-B, tau >= 0, from 1):

        sum_s W_s log sum_j (w_j / W_s) P_s(j; tau),   P_s(c; tau) = softmax over the side's candidates of
        base_c + tau R_c

    j the side's frame rule by its match chances w_j (`_match_weights`, W_s their sum) or its page edge (W_s 1).
    The lines' readings are not independent (neighbouring lines of one printed feature read alike), so their summed
    log ratios overstate the evidence; tau measures by how much. None with no labelled side."""
    on = model.fitted_on["side_picking"]
    match = None if on.get("match") is None else Family.from_json(on["match"])
    u = float(on.get("match_uniform_share", 0.0))
    sides = []
    m0, m1 = (dataclasses.replace(model, reading_power=t) for t in (0.0, 1.0))
    for m in measures:
        for r in m.side_rows.values():
            if not (r.edge or (math.isfinite(r.label) and len(r.k))):
                continue
            args = (r.net, 1, (0.0, float(r.n_span - 1)), _side_lines(r), True)
            base = np.array([c.score for c in snap.side_candidates(*args, m0, r.paper, r.extent)])
            full = np.array([c.score for c in snap.side_candidates(*args, m1, r.paper, r.extent)])
            if r.edge and len(base) == len(r.k):
                continue
            if r.edge:
                wj = np.r_[np.zeros(len(r.k)), 1.0]
            else:
                wj = _match_weights(r, match, u)
                wj = np.r_[wj, 0.0] if len(base) > len(r.k) else wj
            if wj.sum() > 0 and np.isfinite(base).any():
                with np.errstate(invalid="ignore"):
                    sides.append((base, np.where(np.isfinite(base), full - base, 0.0), wj))
    if not sides:
        return None, {"sides": 0}

    def nll(t):
        tau = float(t[0])
        val = grad = 0.0
        for base, rr, wj in sides:
            sc = base + tau * rr
            lp = sc - logsumexp(sc)
            keep = wj > 0
            lt = logsumexp(lp[keep], b=wj[keep])  # log sum_j w_j P(j)
            q = np.exp(lp)
            pj = wj[keep] * np.exp(lp[keep] - lt)  # the matched candidates' posterior shares
            val -= lt
            with np.errstate(invalid="ignore"):
                grad -= float(pj @ rr[keep]) - float(np.nansum(q * rr))
        return val, np.array([grad])
    res = minimize(nll, np.array([1.0]), jac=True, method="L-BFGS-B", bounds=[(0.0, None)])
    tau = float(res.x[0])
    rec = {"sides": len(sides), "power": tau, "log_chance": -float(res.fun),
           "log_chance_at_1": -float(nll([1.0])[0]), "log_chance_at_0": -float(nll([0.0])[0])}
    return tau, rec


def _side_fields(measures: list[PageMeasure], slopes: list[float]) -> tuple[dict, dict]:
    """(`BorderModel` side-picking fields, fitted_on["side_picking"]) of the pages' `side_rows` (the network's
    rectangle, its spans and faces, as `snap` uses them) and `rule_sides`. Groups: the page folds.

    match: the labelled ruled side's e less its nearest line's face, beside a uniform 1 / extent (`fit_family`); a
      line's chance w_j of being its side's frame rule, of N lines: (1 - u) M(d_j) / N over that summed plus u / extent.
    fit_side: net - face weighted w_j, beside the uniform; side_off its Jeffreys share (`_off_share`). fit_edge,
      edge_off: net - paper on labelled page-edge sides, the same.
    cover_frame: `spreads.fit_beta_mix` of (k, n_span) weighted w_j. cover_near, cover_far: `_count_form` of every
      line on a labelled side (ruled or page edge) weighted (1 - w_j) v_j and (1 - w_j)(1 - v_j), v_j
      `snap.near_share` of its net - face.
    read_*: `fit_family` on logit(reading) ("logit") beside a uniform over `snap.LOGIT_SPAN` (read_off: its Jeffreys
      share, `_off_share`), a line outside (at or outward of the labelled side) with weight o_j = w_j + (1 - w_j)
      [face < label], inside 1 - o_j, split by face > net (`net_in`) or not (`net_out`).
    line_rate: (sum (1 - w_j) [label < face < the opposite labelled side] + 1/2) / sum of the labelled frame's size
      across.
    side_slope `_mean_sd` of `slopes` (fit_border_model's pass 2), side_bow of the labelled bows; piece_slope,
    piece_bow `_piece_law` of the frame rules' pieces (`rule_sides`)."""
    rows = [(m.fold, m, s, r) for m in measures for s, r in m.side_rows.items() if math.isfinite(r.label)]
    ruled = [(f, r) for f, _, _, r in rows if not r.edge and len(r.k)]
    near = [r.label - r.face[int(np.argmin(np.abs(r.label - r.face)))] for _, r in ruled]
    match, match_u = _family(near, [f for f, _ in ruled], "px", [1.0 / r.extent for _, r in ruled])
    w = [_match_weights(r, match, match_u) for _, _, _, r in rows]
    cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0))  # noqa: E731
    fold = cat([np.full(len(r.k), f) for f, _, _, r in rows])
    k, n = cat([r.k for *_, r in rows]), cat([np.full(len(r.k), r.n_span) for *_, r in rows])
    face, wt = cat([r.face for *_, r in rows]), cat(w)
    net, label = cat([np.full(len(r.k), r.net) for *_, r in rows]), cat([np.full(len(r.k), r.label) for *_, r in rows])
    extent = cat([np.full(len(r.k), r.extent) for *_, r in rows])
    reading = cat([r.reading for *_, r in rows])
    off = net - face

    fw = wt > 0
    fit_side, side_share = _family(off[fw], fold[fw], "px", 1.0 / extent[fw], wt[fw])
    side_off = _off_share(fit_side, side_share, off[fw], 1.0 / extent[fw], wt[fw])
    edges = [(f, r) for f, _, _, r in rows if r.edge]
    e_off = [r.net - r.paper for _, r in edges]
    fit_edge, edge_share = _family(e_off, [f for f, _ in edges], "px", [1.0 / r.extent for _, r in edges])
    edge_off = _off_share(fit_edge, edge_share, e_off, [1.0 / r.extent for _, r in edges])

    nu = np.array([snap.near_share(fit_side, side_off, o, x) for o, x in zip(off, extent)])
    frame = spreads.fit_beta_mix(k[fw], n[fw], fold[fw], wt[fw]) if fw.any() else (None, None)
    w_near, w_far = (1 - wt) * nu, (1 - wt) * (1 - nu)
    c_near = _count_form(k, n, fold, w_near) if w_near.sum() > 0 else (None, None)
    c_far = _count_form(k, n, fold, w_far) if w_far.sum() > 0 else (None, None)

    x = np.log(reading) - np.log1p(-reading)
    o = wt + (1 - wt) * (face < label)
    reads, reads_on, read_off = {}, {}, {}
    for tag, z in (("net_in", face > net), ("net_out", ~(face > net))):
        for cls, cw in (("outside", o), ("inside", 1 - o)):
            sel = z & (cw > 0)
            name = f"read_{cls}_{tag}"
            bg = np.full(int(sel.sum()), 1.0 / snap.LOGIT_SPAN)
            fam, share = _family(x[sel], fold[sel], "logit", bg, cw[sel]) if sel.any() else (None, 0.0)
            reads[name] = fam
            read_off[name] = _off_share(fam, share, x[sel], bg, cw[sel]) if fam is not None else 0.0
            reads_on[name] = float(cw[sel].sum())

    in_n = in_px = 0.0
    for (_, m, s, r), wj in zip(rows, w):
        other = m.side_rows[snap.OPPOSITE[s]].label
        if math.isfinite(other):
            in_n += float(((1 - wj) * ((r.face > r.label) & (r.face < -other))).sum())
            in_px += max(-(r.label + other), 0.0)
    rate = (in_n + 0.5) / in_px if in_px > 0 else None

    rs = [r for m in measures for r in m.rule_sides.values()]
    lens = np.concatenate([r.piece_len for r in rs] or [np.zeros(0)])
    pcat = (lambda key: np.concatenate([getattr(r, key) for r in rs] or [np.zeros(0)]))  # noqa: E731
    bows = [m.label.curve[s][2] for m in measures for s in m.rule_sides]
    out = dict(fit_side=fit_side, side_off=float(side_off), fit_edge=fit_edge, edge_off=float(edge_off),
               cover_frame=frame[0], cover_near=c_near[0], cover_far=c_far[0], **reads, read_off=read_off,
               line_rate=rate,
               side_slope=_mean_sd(slopes), side_bow=_mean_sd(bows),
               piece_slope=_piece_law(lens, pcat("piece_slope")), piece_bow=_piece_law(lens, pcat("piece_bow")))
    on = {"sides": len(rows), "ruled_sides": len(ruled), "page_edge_sides": len(edges), "lines": int(len(k)),
          "match": None if match is None else match.to_json(), "match_uniform_share": float(match_u),
          "frame_weight": float(wt.sum()), "near_weight": float(w_near.sum()), "far_weight": float(w_far.sum()),
          "cover_frame": frame[1], "cover_near": c_near[1], "cover_far": c_far[1], "reading_weights": reads_on,
          "inward": [in_n, in_px], "fit_side_share": float(side_share),
          "fit_edge_share": float(edge_share), "rule_sides": len(rs),
          "pieces": {int(L): int((lens == L).sum()) for L in np.unique(lens)}}
    return out, on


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


_RULE_ARRAYS = ("piece_len", "piece_slope", "piece_bow")  # `RuleSide`'s arrays, in field order
_ROW_ARRAYS = ("k", "face", "reading")  # `SideRows`' arrays, in field order


def save_measures(path, measures: list[PageMeasure]) -> None:
    """Save the measures to one compressed `.npz` (a corner piece shared by corners stored once)."""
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
        for s, r in m.rule_sides.items():
            for key in _RULE_ARRAYS:
                arrays[f"rule/{i}/{s}/{key}"] = getattr(r, key)
        for s, r in m.side_rows.items():
            for key in _ROW_ARRAYS:
                arrays[f"row/{i}/{s}/{key}"] = getattr(r, key)
        meta.append({"sid": list(m.sid), "fold": m.fold, "shape": list(m.shape), "label": _label_json(m.label),
                     "outline_len": m.outline_len, "pieces": pieces, "strokes": [",".join(c) for c in m.strokes],
                     "rule_sides": {s: [r.n_span, r.frame] for s, r in m.rule_sides.items()},
                     "turned": bool(m.turned),
                     "side_rows": {s: [r.n_span, r.extent, r.net, None if math.isnan(r.label) else r.label, r.edge,
                                       r.paper] for s, r in m.side_rows.items()}})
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
                                    for k in d["strokes"]},
                                   {s: RuleSide(int(n), int(k), *(z[f"rule/{i}/{s}/{key}"] for key in _RULE_ARRAYS))
                                    for s, (n, k) in d["rule_sides"].items()},
                                   bool(d["turned"]),
                                   {s: SideRows(int(n), float(ex), float(net), math.nan if lab is None else float(lab),
                                                bool(edge), float(paper),
                                                *(z[f"row/{i}/{s}/{key}"] for key in _ROW_ARRAYS))
                                    for s, (n, ex, net, lab, edge, paper) in d["side_rows"].items()}))
    return out
