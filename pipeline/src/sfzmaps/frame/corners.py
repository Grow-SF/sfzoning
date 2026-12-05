"""The corners of the snapped frame: square, a legend box, or a fillet (design spec section 4), decided per page.

The frame of a map is one rectangle whose corners are square, filleted, or occasionally cut by a legend box (owner,
2026-12-03). A page's corners are rounded or square together, at one radius (owner, 2026-12-03: the 72 labelled
fillets are on 18 pages, four on each); a legend box is a corner's exception whatever the page's style. For each
corner of the snapped frame, the **corner piece** is the network's outside region inside the frame (4-connected) that
holds the frame's corner px; the network's border points next to it (none without a piece) are scored under each
shape, from measured numbers only, as

    sum_b w log(pi_on f(d_b) / perimeter + pi_else / (h w))

with `pi_on` and `pi_else` the page's own shares of border points on the outline and elsewhere (the rectangle EM's);
`d_b` a point's inward distance to the shape's outline (the nearer of the rectangle's four sides and the shape, the
box's two inner edges or the arc); `f` the measured spread of border points about a side (`point_side`) or about the
corner shape (`point_box`, `point_arc`); and each point weighted 1 / patch px (one network patch is one independent
reading). The page's style and each corner's kind then follow from all four corners together (`_page_decision`): the
style prior the training pages' share of each style, a box the labelled corners' share of boxes, a fillet's radius
integrated out against the measured page radius (`radius`) and a corner's spread about it (`radius_within`), a box's
two depths by their Occam factor (`_size_factor`, at most 1). Each corner's posterior over its kinds is kept as its
certainty.

A year's sheets share one corner style and one radius as a share of each page's long side (design section 4): each
page's evidence by style and radius (`corner_evidence`, `PageCorners`) is summed over the year's sharing sheets
(`year_corners`), and a page given its year (`decide_corners(..., year=)`) takes the year's style probability and
radius posterior in place of its own; the same terms as the page alone (`_page_decision`).

- **legend box**: the box fitted to the piece by region (+1 on piece px, -1 on the frame's other px), then each of its
  two inner edges snapped to a printed rule as a side is (`snap.snap_edge` with the measured box-edge spread; no page
  edge: a box edge is a printed rule), so between close rules the one nearer the map wins (label rule 3). Each edge's
  candidates are only the rules lying between the corner's side and the frame's opposite side (`_inside`: a box lies
  inside the frame), each charged only for the rules between it and that opposite side. Offered only when both edges land on
  such a rule: a box edge never lies on blank paper.
- **fillet**: offered only between two framed sides (every labelled arc is). The radius is the inner face of the
  printed arc ink nearest the map (label rule 2): each stroke of ink in the corner (one connected piece, pooled across
  every radius it covers, as rule pieces on one line pool) is a candidate, scored as a side's rule is: the share of
  the arc's angular span it covers, the measured spread of the radius the corner's own border points give
  (`_fit_radius`'s statistic) about the stroke's face, both in the fitted rectangle's frame as `fit_arc` was
  measured, the face about the page's radius (`radius_within`), and the chance that the strokes it would keep
  between itself and the map are map, each stroke's reading taken, as a rule line's is (`snap`), from the learned
  chances (`learned.apply`: the px of a printed rule piece its piece's calibrated chance of being frame or box,
  other ink the ink curve's), not from the network's raw chances.

The border points are scored about the fitted rectangle's sides (the border's own), each kind's shape placed on them
at its snapped size; the snapped frame places the corner, its piece and the printed edges (see `_evidence`).

No typed threshold, window, bound or price (owner rule: probabilities with measured spreads; the old `ARC_MAX`,
`NOTCH_*`, `lam_notch` and `beta` are gone).

Coordinates are the fitted rectangle's (`Canvas.page(rect.phi, h, w)`, as `snap`'s rule lines): for each side its
inward coordinate `e` and along coordinate (`geometry.e_along`), and a px's inward distance from a framed side is
e less the side's line (`Lines.bound`, tilt and bow included); from a page-edge side it is the distance in from the
page's own edge along the same inward direction.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.special import log_ndtr, logsumexp, stdtr, stdtrit
from scipy.stats import norm
from scipy.stats import t as student_t

from sfzmaps.frame import layout, rules
from sfzmaps.frame.border import RectFit
from sfzmaps.frame.geometry import CORNERS, SIDES, Canvas, CornerBox, Frame, Lines, e_along
from sfzmaps.frame.snap import INWARD, OPPOSITE, RuleLine, open_chance, snap_edge
from sfzmaps.frame.spreads import BorderModel, Family, Predictive

KINDS = ("square", "box", "fillet")  # the order ties go in
_FOUR = ndi.generate_binary_structure(2, 1)
_R_CHUNK = 256  # computational: page radii scored at a time when choosing the printed arcs (memory only)
# computational: entries of a (point or radius) x radius block computed at a time (`_Scorer.fillet_loglik`,
# `_corner_given_radius`), a block that stays in the CPU's cache (speed only: each sum runs over the same terms in the
# same order whatever the block)
_BLOCK = 1 << 16
_EPS = float(np.finfo(np.float64).eps)  # float64 resolution: the year's radius grid drops prior mass below it


@dataclass(frozen=True)
class CornerChoice:
    """A corner's kind ("square", "box" or "fillet"), its posterior `certainty`, `log_odds` (its log score less the
    runner-up's; None with one kind offered: consumers use logit(certainty), +inf for a sole kind), the `box` cut
    (kind "box") and the fillet `radius` in px (kind "fillet"; else 0)."""

    corner: tuple[str, str]
    kind: str
    certainty: float
    log_odds: float | None
    box: CornerBox | None
    radius: float


class _Geom:
    """The frame's corner geometry on a page of `shape`, in the coordinates of `Canvas.page(phi, h, w)`."""

    def __init__(self, frame: Frame, phi: float, shape: tuple[int, int]):
        self.h, self.w = int(shape[0]), int(shape[1])
        self.frame = frame
        self.cv = Canvas.page(phi, self.h, self.w)
        self.phi = float(phi)
        framed = any(frame.framed(s) for s in SIDES)
        # a framed frame's phi is the rectangle's (`snap.snap_frame`), so its lines share these coordinates
        self.g = Lines(frame, self.h, self.w) if framed else None

    def side_e(self, side: str, al) -> np.ndarray:
        """The inward coordinate e of `side`'s line at along coordinate(s) `al`: the framed side's bound, or where the
        page's own edge lies."""
        al = np.asarray(al, np.float64)
        if self.frame.framed(side):
            return np.asarray(self.g.bound(side, al), np.float64)
        c, sn, cx, cy = self.cv.c, self.cv.sn, self.cv.cx, self.cv.cy
        if side == "top":  # the page face y = 0
            return (-cy - sn * al) / c
        if side == "bottom":  # y = h
            return -(self.h - cy - sn * al) / c
        if side == "left":  # x = 0
            return (sn * al - cx) / c
        return -(self.w - cx + sn * al) / c  # x = w

    def e(self, side: str, x, y):
        """(e, along) of page px (x, y) (column, row; at their centres) seen from `side`."""
        u, v = self.cv.uv(x, y)
        return e_along(side, u, v)

    def dist(self, side: str, x, y) -> np.ndarray:
        """Inward distance of page px (x, y) from `side`'s line (or the page's own edge)."""
        e, al = self.e(side, x, y)
        return e - self.side_e(side, al)

    def corner_uv(self, corner: tuple[str, str]) -> tuple[float, float]:
        """(u, v) where the corner's two lines meet; repeated until (u, v) repeats exactly (computational)."""
        s1, s2 = corner
        u = v = 0.0
        seen = set()
        while (u, v) not in seen:
            seen.add((u, v))
            v = INWARD[s1] * float(self.side_e(s1, u))
            u = INWARD[s2] * float(self.side_e(s2, v))
        return u, v

    def pad(self, corner: tuple[str, str]) -> int:
        """Px by which a region's page box is widened so it holds every px of that region in the corner's (a, b): how
        far each side's line moves across over the page (tilt, bow, the page edge's turn), plus 2 for the px centres
        (computational: it only bounds where px are looked for)."""
        D = math.ceil(math.hypot(self.h, self.w) / 2.0)
        al = np.arange(-D, D + 1, dtype=np.float64)
        return int(math.ceil(sum(float(np.ptp(self.side_e(s, al))) for s in corner))) + 2

    def window(self, us, vs, pad: int) -> tuple[int, int, int, int]:
        """(y0, y1, x0, x1): the page px box holding the frame-coordinate box us x vs, widened by `pad`, clipped."""
        xs, ys = zip(*[self.cv.xy(u, v) for u in (min(us), max(us)) for v in (min(vs), max(vs))])
        x0, x1 = max(0, math.floor(min(xs)) - pad), min(self.w, math.ceil(max(xs)) + pad + 1)
        y0, y1 = max(0, math.floor(min(ys)) - pad), min(self.h, math.ceil(max(ys)) + pad + 1)
        return y0, max(y0, y1), x0, max(x0, x1)

    def inside(self, x, y) -> np.ndarray:
        """Kept by the frame (`Lines.kept`) at page px (x, y)."""
        if self.g is None:
            return np.ones(np.shape(x), bool)
        return self.g.kept(*self.g.cv.uv(x, y))

    def corner_px(self, corner: tuple[str, str]) -> tuple[int, int] | None:
        """(row, column) of the frame's px nearest the corner's meeting point (ties: first in raster order); None if
        no px of the frame lies within 2 px of it (computational: the nearest px of a right-angled corner is closer)."""
        x, y = self.cv.xy(*self.corner_uv(corner))
        y0, y1 = max(0, math.floor(y) - 2), min(self.h, math.floor(y) + 3)
        x0, x1 = max(0, math.floor(x) - 2), min(self.w, math.floor(x) + 3)
        if y1 <= y0 or x1 <= x0:
            return None
        yy, xx = np.mgrid[y0:y1, x0:x1]
        a, b = self.dist(corner[0], xx, yy), self.dist(corner[1], xx, yy)
        ok = self.inside(xx, yy) & (a >= 0) & (b >= 0)
        if not ok.any():
            return None
        k = int(np.argmin(np.where(ok, a * a + b * b, np.inf)))
        return int(yy.ravel()[k]), int(xx.ravel()[k])

    def extent(self) -> tuple[float, float]:
        """(width, height) of the frame (page-edge sides at the page's edge), at the middle of each side."""
        e = {s: float(self.side_e(s, 0.0)) for s in SIDES}
        return -e["right"] - e["left"], -e["bottom"] - e["top"]


def _labels(net_out: np.ndarray, frame: Frame, shape) -> np.ndarray:
    """The 4-connected components of the network's outside inside the frame."""
    h, w = int(shape[0]), int(shape[1])
    ys, xs = np.nonzero(np.asarray(net_out, bool))
    g = Lines(frame, h, w)
    keep = g.kept(*g.cv.uv(xs, ys))  # `Frame.mask`, at the outside px only
    out = np.zeros((h, w), bool)
    out[ys[keep], xs[keep]] = True
    lab, _ = ndi.label(out, structure=_FOUR)
    return lab


def _piece(lab: np.ndarray, geom: _Geom, corner) -> np.ndarray | None:
    at = geom.corner_px(corner)
    if at is None or lab[at] == 0:
        return None
    return lab == lab[at]


def corner_piece(net_out: np.ndarray, frame: Frame, corner: tuple[str, str]) -> np.ndarray | None:
    """Bool page mask of the corner piece: the 4-connected component of the network's outside (`net_out`) inside the
    frame that holds the frame's corner px; None when that px is not outside."""
    shape = np.shape(net_out)
    return _piece(_labels(net_out, frame, shape), _Geom(frame, frame.phi, shape), corner)


def fit_box_region(piece: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(A, B): the corner box {a < A, b < B} maximising the sum over its px of +1 on piece px and -1 on the frame's
    other px (even odds), over the given px of the frame (`piece` bool, `a`, `b` their inward distances from the
    corner's two sides). Full resolution, one bin per px (computational), over the piece's own extent: a box reaching
    past it only adds -1 px. Ties: the smallest A, then B. (0, 0) when the piece has no px in the corner."""
    piece = np.asarray(piece, bool).ravel()
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    ok = (a >= 0) & (b >= 0)
    if not (piece & ok).any():
        return 0.0, 0.0
    ia, ib = np.floor(a).astype(np.int64), np.floor(b).astype(np.int64)
    na, nb = int(ia[piece & ok].max()) + 1, int(ib[piece & ok].max()) + 1
    sel = ok & (ia < na) & (ib < nb)
    G = np.bincount(ia[sel] * nb + ib[sel], weights=np.where(piece[sel], 1.0, -1.0), minlength=na * nb)
    C = G.reshape(na, nb).cumsum(axis=0).cumsum(axis=1)
    i, j = divmod(int(np.argmax(C)), nb)
    return float(i + 1), float(j + 1)


def _rho(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The radius of the fillet (tangent to both sides) whose arc passes through inward distances (a, b) >= 0."""
    return a + b + np.sqrt(2.0 * a * b)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The fillet angle of (a, b) >= 0 about its own fillet's centre (rho, rho): 0 where the arc meets the corner's
    first side (a = 0), pi/2 at the second (b = 0). rho is homogeneous of degree 1, so the angle is one value along
    each ray from the corner: over a px it runs between its values at the px's four corners."""
    r = _rho(a, b)
    return np.arctan2(r - b, r - a)


def arc_strokes(lab: np.ndarray, angle_lo: np.ndarray, angle_hi: np.ndarray, rho: np.ndarray,
                rho_next: np.ndarray, ink: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(face, cov, reading), one entry per stroke 0..max(lab): the printed arcs of a corner, each stroke one connected
    piece of arc ink whose px (given flat, `lab` its stroke) pool across every radius they cover, as rule pieces on
    one line pool.

    - `cov`: the share of the quarter arc's angular span (pi / 2) where the stroke has ink: the length of the union of
      its px's angular intervals [`angle_lo`, `angle_hi`] (`_angle` at each px's corners), exact, no angle grid.
    - `face`: the stroke's inner face (toward the map), as a fillet radius: on the px of the stroke whose next px
      outward along its ray from the corner is not ink of the stroke (`rho_next` finite: that px's fillet radius),
      the midpoint of the two px centres' radii, the median over those px weighted by their angular extent (the
      inner face's median over the arc, as a side's inner face is its median over the side's columns; NaN: none).
      A fillet of that radius cuts the stroke's px (the pixel-centre rule of `Lines.kept`, rho < radius) and keeps
      the px beyond it.
    - `reading`: the ink-weighted mean of `out` (p1 + p2 of the chances read: the learned ones, `strokes`) over the
      stroke's px."""
    lab = np.asarray(lab, np.int64).ravel()
    n = int(lab.max()) + 1 if len(lab) else 0
    lo, hi = np.asarray(angle_lo, np.float64).ravel(), np.asarray(angle_hi, np.float64).ravel()
    order = np.lexsort((lo, lab))
    g, lo_s, hi_s = lab[order], lo[order], hi[order]
    off = 4.0 * g  # angles lie in [0, pi/2]: each stroke's intervals sit above every earlier stroke's
    run = np.maximum.accumulate(hi_s + off)
    first = np.r_[True, g[1:] != g[:-1]] if len(g) else np.zeros(0, bool)
    prev = np.where(first, -np.inf, np.r_[-np.inf, run[:-1]] - off)
    gain = np.maximum(0.0, hi_s - np.maximum(lo_s, prev))
    cov = np.bincount(g, weights=gain, minlength=n) / (np.pi / 2)

    face = np.full(n, np.nan)
    rho, rho_next = np.asarray(rho, np.float64).ravel(), np.asarray(rho_next, np.float64).ravel()
    m = np.isfinite(rho_next)
    if m.any():
        fg, fv, fw = lab[m], ((rho + rho_next) / 2.0)[m], (hi - lo)[m]
        order = np.lexsort((fv, fg))
        fg, fv, fw = fg[order], fv[order], fw[order]
        cw = np.cumsum(fw)
        starts = np.flatnonzero(np.r_[True, fg[1:] != fg[:-1]])
        base = np.repeat(np.r_[0.0, cw][starts], np.diff(np.r_[starts, len(fg)]))
        total = np.bincount(fg, weights=fw, minlength=n)
        at = np.flatnonzero(cw - base >= total[fg] / 2.0)
        groups, k = np.unique(fg[at], return_index=True)
        face[groups] = fv[at[k]]

    ink, out = np.asarray(ink, np.float64).ravel(), np.asarray(out, np.float64).ravel()
    wsum = np.bincount(lab, weights=ink, minlength=n)
    osum = np.bincount(lab, weights=ink * out, minlength=n)
    reading = np.divide(osum, wsum, out=np.zeros(n), where=wsum > 0)
    return face, cov, reading


class _Scorer:
    """The border points next to a corner piece and the page's numbers they are scored with: `d` per side the points'
    inward distances from the fitted rectangle's side, `corner` the corner's two sides (a, b)."""

    def __init__(self, d: dict, corner: tuple[str, str], fit: RectFit, model: BorderModel, shape, perimeter: float):
        h, w = shape
        self.a, self.b = np.asarray(d[corner[0]], np.float64), np.asarray(d[corner[1]], np.float64)
        # each point's distance from the rectangle's outline, all four sides: a piece that rings the frame holds the
        # other sides' points too, and they are those sides', not this corner's shape's
        self.side = np.min(np.stack([np.asarray(d[s], np.float64) for s in SIDES]), axis=0)
        self.model = model
        self.weight = layout.LONG_PATCHES / max(h, w)  # 1 / patch px
        es = float(fit.elsewhere_share)
        with np.errstate(divide="ignore"):
            self.log_on = math.log1p(-es) if es < 1 else -math.inf
            self.log_else = (math.log(es) if es > 0 else -math.inf) - math.log(h * w)
        self.perimeter = perimeter

    def loglik(self, d_shape: np.ndarray, shape_family: Family | None, perimeter: float) -> float:
        """Summed weighted log likelihood of the points with distance `d_shape` to the corner shape (inf: none):
        each point is on the outline (by the nearer of the shape and the rectangle's sides) or elsewhere."""
        on_shape = d_shape < self.side
        d = np.where(on_shape, d_shape, self.side)
        lf = self.model.point_side.logpdf(d)
        if shape_family is not None and on_shape.any():
            lf = np.where(on_shape, shape_family.logpdf(d), lf)
        ll = np.logaddexp(self.log_on + lf - math.log(perimeter), self.log_else)
        return self.weight * float(ll.sum())

    def fillet_loglik(self, R) -> np.ndarray:
        """`loglik` of a fillet of each radius in `R` (its arc's distances scored by `point_arc`, the outline's
        perimeter shortened by the arc), every point of the piece (computational: in blocks of `_BLOCK`)."""
        R = np.atleast_1d(np.asarray(R, np.float64))
        ls = self.model.point_side.logpdf(self.side)[:, None]
        a, b, side = self.a[:, None], self.b[:, None], self.side[:, None]
        far = np.maximum(a, b)  # a point is beyond the arc's square (`_fillet_distance`) at radii up to this
        out = np.empty(len(R))
        step = max(1, _BLOCK // max(len(self.a), 1))
        for k in range(0, len(R), step):
            r = R[k:k + step]
            d_arc = np.hypot(a - r, b - r)  # `_fillet_distance` where the point is in the arc's square
            np.subtract(r, d_arc, out=d_arc)
            on = far < r
            on &= d_arc < side
            lf = np.repeat(ls, len(r), axis=1)
            lf[on] = self.model.point_arc.logpdf(d_arc[on])
            lf += self.log_on
            lf -= np.log(self.perimeter + (np.pi / 2 - 2.0) * r)
            out[k:k + len(r)] = self.weight * _logaddexp_into(lf, self.log_else).sum(axis=0)
        return out


def _logaddexp_into(x: np.ndarray, c: float) -> np.ndarray:
    """`np.logaddexp(x, c)` for a constant c, written into `x`: the larger of the two plus log1p(exp(-|x - c|)),
    numpy's own formula, in whole-array steps (computational: about twice as fast as the ufunc here)."""
    if c == -math.inf:
        return x
    top = np.maximum(x, c)
    x -= c
    np.abs(x, out=x)
    np.negative(x, out=x)
    np.exp(x, out=x)
    np.log1p(x, out=x)
    x += top
    return x


def _fillet_distance(a: np.ndarray, b: np.ndarray, R) -> np.ndarray:
    """Signed inward distance to the arc of a fillet of radius R (columns of R broadcast against points), inf where
    a point is beyond the arc's square (a or b at least R): the corner's sides are nearer there."""
    R = np.asarray(R, np.float64)
    a, b = a[:, None] if R.ndim else a, b[:, None] if R.ndim else b
    near = (a < R) & (b < R)
    return np.where(near, R - np.hypot(a - R, b - R), np.inf)


def _span_cols(span: tuple[float, float]) -> np.ndarray:
    lo, hi = math.ceil(span[0]), math.floor(span[1])
    return np.arange(lo, hi + 1, dtype=np.float64) if hi >= lo else np.array([(span[0] + span[1]) / 2.0])


def _inside(geom: _Geom, side: str, lines: list[RuleLine]) -> list[RuleLine]:
    """The rule lines of `side`'s family that lie inside the frame between `side` and its opposite side, the lines a
    box edge parallel to `side` may lie on (a box lies inside the frame): a line whose face toward `side` lies inward
    of `side`'s line and whose face toward the opposite side lies short of that side's line, each over the line's own
    columns (the median of the per-column differences, the side's line taken at each column). Each side was fitted
    to its rule's inner face over the rule's whole length (`snap.snap_frame`), so over that length the side lies
    between the rule's two faces in the median, and the rule's far face beyond it by the rule's thickness, whatever
    the rule's local wobble about the fitted line (on 1935 p06 the right side lies 1.2 px outward of its rule's inner
    face at the top of the page and 3 px inward of it at the bottom). A side on the page edge has no rule of its
    own; its line is the page's edge."""
    o = OPPOSITE[side]
    i = INWARD[side]
    out = []
    for ln in lines:
        if ln.horizontal != (side in ("top", "bottom")):
            continue
        al = ln.cols.astype(np.float64)
        near, far = (ln.inner_min, ln.inner_max) if i > 0 else (ln.inner_max, ln.inner_min)  # toward side, toward o
        if (np.median(i * near - geom.side_e(side, al)) > 0
                and np.median(INWARD[o] * far - geom.side_e(o, al)) > 0):
            out.append(ln)
    return out


def _box(geom: _Geom, corner, piece: np.ndarray, lines: list[RuleLine], model: BorderModel):
    """(CornerBox, depth across s1, depth across s2) of the corner's legend box, or None when either fitted edge has
    no rule to snap to between its corner's side and the frame's opposite side (`_inside`: a box lies inside the
    frame; a rule on or beyond either side is that side's, not a box edge), or lands at or outward of its side."""
    s1, s2 = corner
    i1, i2 = INWARD[s1], INWARD[s2]
    # the piece's extent in u and v: u and v run monotonically along a row of px, so each row's first and last px of
    # the piece hold its least and greatest u and v there
    rows = np.flatnonzero(piece.any(axis=1))
    first = piece[rows].argmax(axis=1)
    last = piece.shape[1] - 1 - piece[rows, ::-1].argmax(axis=1)
    u, v = geom.cv.uv(np.r_[first, last], np.r_[rows, rows])
    y0, y1, x0, x1 = geom.window((float(u.min()), float(u.max())), (float(v.min()), float(v.max())),
                                 geom.pad(corner))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ins = geom.inside(xx, yy)
    xx, yy = xx[ins], yy[ins]
    A, B = fit_box_region(piece[yy, xx], geom.dist(s1, xx, yy), geom.dist(s2, xx, yy))
    if A <= 0 or B <= 0:
        return None
    uc, vc = geom.corner_uv(corner)
    span1 = tuple(sorted((uc, uc + i2 * B)))  # along the s1-parallel edge (u): from s2's line to the box's other edge
    span2 = tuple(sorted((vc, vc + i1 * A)))
    c1, c2 = _span_cols(span1), _span_cols(span2)
    fitted1 = float(np.median(i1 * (geom.side_e(s1, c1) + A)))
    fitted2 = float(np.median(i2 * (geom.side_e(s2, c2) + B)))
    # each edge's candidates are the rules lying between its corner's side and the frame's opposite side
    # (`_inside`), each charged only for the rules between it and that opposite side (`snap.side_candidates`, the
    # opposite side's across coordinate over the edge's span, as `fitted`)
    o1, o2 = OPPOSITE[s1], OPPOSITE[s2]
    ch1 = snap_edge(fitted1, i1, span1, _inside(geom, s1, lines), True, model.fit_box, None, model.edge_share,
                    opposite=INWARD[o1] * float(np.median(geom.side_e(o1, c1))))
    ch2 = snap_edge(fitted2, i2, span2, _inside(geom, s2, lines), False, model.fit_box, None, model.edge_share,
                    opposite=INWARD[o2] * float(np.median(geom.side_e(o2, c2))))
    if ch1 is None or ch2 is None:
        return None
    inner = {s1: i1 * ch1.position, s2: i2 * ch2.position}
    depth1 = float(np.median(inner[s1] - geom.side_e(s1, c1)))
    depth2 = float(np.median(inner[s2] - geom.side_e(s2, c2)))
    if depth1 <= 0 or depth2 <= 0:
        return None
    return CornerBox(corner, geom.phi, inner), depth1, depth2


def _fit_radius(sc: _Scorer, r_max: int) -> float:
    """The radius, every integer from 1 to `r_max`, under which the piece's border points are likeliest: the fillet
    hypothesis's own likelihood (`_Scorer.fillet_loglik`: each point on the arc, on the rectangle's sides or
    elsewhere), so points the sides or elsewhere explain do not set it (ties: the smallest)."""
    Rs = np.arange(1, r_max + 1, dtype=np.float64)
    return float(Rs[int(np.argmax(sc.fillet_loglik(Rs)))])


def _stroke_rho(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each px's fillet radius (`_rho`) from its distances (a, b) inward of two sides; inf outward of either."""
    ok = (a >= 0) & (b >= 0)
    return np.where(ok, _rho(np.maximum(a, 0.0), np.maximum(b, 0.0)), np.inf)


def _ink_px(lum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rows, columns) of the page's ink px (ink, 1 - lum, above `rules.INK`: a stroke's px), in raster order."""
    return np.nonzero(1.0 - np.asarray(lum, np.float64) > rules.INK)


def strokes(geom: _Geom, corner, rect, lum: np.ndarray, p_read,
            ink_px: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, ...] | None:
    """The printed arc strokes of a corner of `geom`'s frame (`arc_strokes`): (face about the frame's sides, face
    about `rect`'s, angular coverage, reading) per stroke with a face in both and some coverage, or None. `p_read`
    (3, h, w): the chances each stroke's reading is taken from, the learned chances (`learned.apply`; see the
    module). `ink_px`: the page's `_ink_px(lum)` when the caller has them."""
    s1, s2 = corner
    i1, i2 = INWARD[s1], INWARD[s2]
    width, height = geom.extent()
    r_max = int(math.floor(min(width, height)))
    if r_max < 1:
        return None
    # the printed arcs: the strokes of ink in the corner's square up to the shorter side, each px's fillet radius and
    # angle measured from the snapped sides (the printed lines)
    uc, vc = geom.corner_uv(corner)
    y0, y1, x0, x1 = geom.window((uc, uc + i2 * (r_max + 1)), (vc, vc + i1 * (r_max + 1)), geom.pad(corner))
    # every quantity below is per px, so it is computed only at the window's ink px (and their next px outward)
    if ink_px is None:
        iy, ix = _ink_px(lum[y0:y1, x0:x1])
    else:  # the page's ink px in the window, in the window's raster order
        lo, hi = np.searchsorted(ink_px[0], (y0, y1))
        iy, ix = ink_px[0][lo:hi] - y0, ink_px[1][lo:hi] - x0
        inw = (ix >= 0) & (ix < x1 - x0)
        iy, ix = iy[inw], ix[inw]
    a, b = geom.dist(s1, ix + x0, iy + y0), geom.dist(s2, ix + x0, iy + y0)
    rho = _stroke_rho(a, b)
    keep = (a >= 0) & (b >= 0) & (rho < r_max + 1)
    if not keep.any():
        return None
    iy, ix, a, b, rho = iy[keep], ix[keep], a[keep], b[keep], rho[keep]
    stroke = np.zeros((y1 - y0, x1 - x0), np.uint8)
    stroke[iy, ix] = 1
    lab = cv2.connectedComponents(stroke, connectivity=8)[1][iy, ix] - 1
    px, py = ix + x0, iy + y0

    def rho_fit(x, y):  # the fillet radius of page px (x, y) about `rect`'s sides
        return _stroke_rho(geom.e(s1, x, y)[0] - rect.beta[s1], geom.e(s2, x, y)[0] - rect.beta[s2])
    rho_f = rho_fit(px, py)
    corner_angles = np.column_stack([
        _angle(np.maximum(geom.dist(s1, px + dx, py + dy), 0.0), np.maximum(geom.dist(s2, px + dx, py + dy), 0.0))
        for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)])
    # the next px outward along each px's ray from the corner: the 8-neighbour nearest the ray's direction, from the
    # inward normals of the two sides on the page
    cx, cy = int(np.clip(round((x0 + x1) / 2), 0, geom.w - 1)), int(np.clip(round((y0 + y1) / 2), 0, geom.h - 1))
    normal = [np.array([float(geom.dist(s, cx + 1, cy) - geom.dist(s, cx, cy)),
                        float(geom.dist(s, cx, cy + 1) - geom.dist(s, cx, cy))]) for s in corner]
    d = a[:, None] * normal[0] + b[:, None] * normal[1]
    big = np.maximum(np.abs(d).max(axis=1, keepdims=True), np.finfo(float).tiny)
    step = np.rint(d / big).astype(np.int64)
    ny, nx = iy + step[:, 1], ix + step[:, 0]
    inside = (ny >= 0) & (ny < y1 - y0) & (nx >= 0) & (nx < x1 - x0)
    rho_next, rho_next_f = np.full(len(iy), np.nan), np.full(len(iy), np.nan)
    q = inside.copy()
    qx, qy = nx[inside] + x0, ny[inside] + y0
    rn = _stroke_rho(geom.dist(s1, qx, qy), geom.dist(s2, qx, qy))
    rn_f = rho_fit(qx, qy)
    q[inside] = (stroke[ny[inside], nx[inside]] == 0) & np.isfinite(rn) & np.isfinite(rn_f)
    rho_next[q], rho_next_f[q] = rn[q[inside]], rn_f[q[inside]]
    rho_next_f[~np.isfinite(rho_f)] = np.nan
    ink = 1.0 - np.asarray(lum[py, px], np.float64)
    out = open_chance(np.asarray(p_read[1, py, px], np.float64) + np.asarray(p_read[2, py, px], np.float64),
                      np.asarray(p_read).dtype)  # no single stroke's reading vetoes the strokes outward of it
    lo_ang, hi_ang = corner_angles.min(axis=1), corner_angles.max(axis=1)
    face, cov, reading = arc_strokes(lab, lo_ang, hi_ang, rho, rho_next, ink, out)
    # the same px in the fitted rectangle's frame (a px outward of a fitted side has no radius there)
    face_f = arc_strokes(lab, lo_ang, hi_ang, rho_f, rho_next_f, ink, out)[0]
    cand = np.flatnonzero(np.isfinite(face) & np.isfinite(face_f) & (cov > 0))
    if len(cand) == 0:
        return None
    return face[cand], face_f[cand], cov[cand], reading[cand]


def arc_cover(face: np.ndarray, cov: np.ndarray, radius, L: float) -> float:
    """The printed-arc coverage of a corner: the angular coverage of the stroke a fillet would take on the measured
    radius alone (the likeliest of log coverage + log density of its face, `radius` a density of log(face / L), / face
    in px). Measured alike at labelled fillets and square corners (`BorderModel.cover_*`)."""
    t = np.log(cov) + radius.logpdf(np.log(face / L)) - np.log(face)
    return float(cov[int(np.argmax(t))])


# computational: a stroke's coverage is a sum of angular gains, and the whole quarter arc comes out within float
# rounding of 1 (to 1e-12 on the training corners); one px of arc is over 1e-3 of it, so no partial arc is this near
_FULL_TOL = 1e-9


def full_cover(x: float) -> bool:
    """Whether coverage `x` is the whole quarter arc (to float rounding, `_FULL_TOL`)."""
    return x >= 1.0 - _FULL_TOL


def _cover_lr(x: float | None, model: BorderModel) -> float:
    """log P(coverage | fillet) / P(coverage | square) of a corner's printed-arc coverage `x` (`arc_cover`; None: no
    arc stroke at all): three outcomes (no stroke; the whole quarter arc covered, the coverage's own ceiling; part of
    it), each kind's chance of each the posterior predictive of its labelled counts (Jeffreys prior: (count + 1/2) /
    (n + 3/2), so an outcome the training corners never showed is unlikely, not impossible), a part by the measured
    families of its log coverage; 0 when not measured."""
    k = model.cover_counts
    if model.cover_fillet is None or model.cover_square is None or not k:
        return 0.0

    def share(q, outcome):
        n = k[q]
        c = n - k[f"{q}_none"] - k[f"{q}_full"] if outcome == "part" else k[f"{q}_{outcome}"]
        return math.log((c + 0.5) / (n + 1.5))

    if x is None:
        return share("fillet", "none") - share("square", "none")
    if full_cover(x):
        return share("fillet", "full") - share("square", "full")
    return (float(model.cover_fillet.logpdf(np.log(x)) - model.cover_square.logpdf(np.log(x)))
            + share("fillet", "part") - share("square", "part"))


def _arc_strokes(got: tuple[np.ndarray, ...] | None, r_fit: float | None,
                 model: BorderModel) -> tuple[np.ndarray, np.ndarray] | None:
    """The printed arc strokes of a fillet corner (`got`: its `strokes`, faces about the snapped sides and about the
    fitted rectangle): (each stroke's face about the snapped sides, its log score), or None when the corner's arc
    holds no edge. A stroke's score: the share of the arc's angular span it covers, the
    chance that the strokes it would keep between itself and the map are map, and the radius the corner's own border
    points give (`r_fit`, `_fit_radius` about the fitted sides; None: the corner has no points, no term) less the
    stroke's face measured from the fitted sides, by `fit_arc`: ONE frame, the fitted rectangle's, as
    `fit_arc` was measured (a face from the snapped sides would charge each side's snapped offset again)."""
    if got is None:
        return None
    face, face_f, cov, reading = got
    # the chance that the strokes nearer the map than a candidate (a larger face) are map: prod (1 - cov r)
    cr = cov * reading
    with np.errstate(divide="ignore"):
        keep = np.where(cr < 1, np.log1p(-np.minimum(cr, 1.0)), -np.inf)
    order = np.argsort(face_f, kind="stable")
    suffix = np.r_[np.cumsum(keep[order][::-1])[::-1], 0.0]
    beyond = suffix[np.searchsorted(face_f[order], face_f, side="right")]
    with np.errstate(divide="ignore"):
        score = np.log(cov) + beyond
        if r_fit is not None:
            score = score + model.fit_arc.logpdf(r_fit - face_f)
    return face, score


def _page_arcs(strokes: dict, radii: np.ndarray, model: BorderModel, L: float) -> tuple[float, dict]:
    """The page's printed radius and each fillet corner's chosen stroke: every corner's face is its own radius about
    the page's, log face ~ N(log R, `radius_within`) (a density in px of the observed face), with R's measured prior
    (`radius`, its mass over R's unit cell, `_radius_prior_cells`); R is the likeliest over `radii` (unit steps) of
    prior(R) prod_c sum_k exp(score_ck) N(face_ck; R), each
    corner's strokes (`strokes[c]` = (faces, scores) from `_arc_strokes`) summed, and each corner then takes its
    likeliest stroke at that R (ties: the smaller face). The faces are about the snapped sides, the printed lines, as
    the labels' radii are. With no within-page spread measured every corner takes its own likeliest stroke."""
    if model.radius_within is None:
        return math.nan, {c: float(f[np.flatnonzero(sc == sc.max())].min()) for c, (f, sc) in strokes.items()}
    lr = np.log(radii)
    total = _radius_prior_cells(model, radii, L)

    def page_term(f, r_log):
        return norm.logpdf(np.log(f)[None, :], r_log[:, None], model.radius_within) - np.log(f)[None, :]
    for f, sc in strokes.values():
        for k in range(0, len(radii), _R_CHUNK):  # computational: page radii in chunks (memory only)
            total[k:k + _R_CHUNK] += logsumexp(sc[None, :] + page_term(f, lr[k:k + _R_CHUNK]), axis=1)
    R = float(radii[int(np.argmax(total))])
    out = {}
    for c, (f, sc) in strokes.items():
        t = sc + page_term(f, np.array([math.log(R)]))[0]
        out[c] = float(f[np.flatnonzero(t == t.max())].min())
    return R, out


def _peak_logpdf(family: Family) -> float:
    """The family's log density at its highest mode: the mean-shift fixed point (each step a responsibility-weighted
    mean of the components' means, precision-weighted; it climbs the density) from every component's mean, the
    highest kept (computational: each run until its position repeats at float64 resolution)."""
    w, mu, sd = (np.asarray(t, np.float64) for t in (family.weights, family.means, family.sds))
    best = -math.inf
    for x in mu:
        seen = set()
        while x not in seen:
            seen.add(x)
            lr = np.log(w) - np.log(sd) - 0.5 * ((x - mu) / sd) ** 2
            r = np.exp(lr - lr.max()) / sd ** 2
            x = float(np.dot(r, mu) / r.sum())
        best = max(best, float(family.logpdf(np.array([x]))[0]))
    return best


# computational: the fitted sizes' likelihood is dropped where it is below float resolution of its peak, each mixture
# component farther than sqrt(2 ln(1 / eps)) sd from its mean (there each is under eps of its own peak, so their sum
# under eps of the family's); the prior mass dropped with it is under eps
_SIZE_Z = math.sqrt(2.0 * math.log(1.0 / np.finfo(np.float64).eps))
# computational: cells per size, both over the prior's whole range and over the likelihood's window (each midpoint
# rule); doubling them moves the factor under 2e-5 nats on the training box sizes at 2400 and 6600 px pages, for
# the measured fit_box and a narrow one (sd 9.5 px), `test_the_size_factor_matches_a_dense_grid`
_SIZE_CELLS = 256


def _size_factor(prior: Predictive, fitted: Family, sizes, L: float) -> float:
    """The log Occam factor of a kind's fitted sizes (coordinator ruling I2, 2026-12-03): the integral over the true
    sizes s of prior(s) L(s) / L(s_hat), with L(s) the fitted sizes' likelihood (each fitted size s_hat_i = s_i +
    an error drawn from `fitted`, the measured spread of a fitted size about the true one) and L(s_hat) its highest
    value (`_peak_logpdf` per size). The prior is a density of the sizes' log shares of the page's long side `L`, so
    the integral runs over those (u_i = log(s_i / L)); the factor is at most 1 (a probability: the prior integrates
    to 1 and L(s) / L(s_hat) <= 1) and the same in any unit the sizes are measured in.

    Computed on a grid in each size's prior marginal CDF (v_i = F_i(u_i), the prior's Student-t marginal; du_i =
    dv_i / f_i(u_i)), which maps the prior's heavy tails, down to sizes of a fraction of a px, onto (0, 1): per size
    `_SIZE_CELLS` even cells over (0, 1), the two end cells halved toward 0 and 1, and as many
    even cells over the likelihood's window (the true sizes whose error lies within `_SIZE_Z` sd of a component of
    `fitted`), each cell at its midpoint."""
    s_hat = np.asarray(sizes, np.float64)
    peak = _peak_logpdf(fitted)
    mean = np.asarray(prior.mean, np.float64)
    scale = np.sqrt(np.diag(np.asarray(prior.cov, np.float64)))
    e_lo = min(m - _SIZE_Z * sd for m, sd in zip(fitted.means, fitted.sds))
    e_hi = max(m + _SIZE_Z * sd for m, sd in zip(fitted.means, fitted.sds))
    # the two end cells, where the prior's tails run to sizes of no px and past the page's size, halved down to a cell
    # of float resolution of (0, 1) (a smaller one next to 1 is not held by float64)
    halvings = int(np.log2(1.0 / (np.finfo(np.float64).eps * _SIZE_CELLS)))
    axes = []
    for k, sh in enumerate(s_hat):
        marg = student_t(prior.df, mean[k], scale[k])
        win = [marg.cdf(math.log(x / L)) if x > 0 else 0.0 for x in (sh - e_hi, sh - e_lo)]
        tail = np.exp2(-np.arange(1.0, halvings + 1)) / _SIZE_CELLS  # the end cells halved toward 0 and 1
        edges = np.unique(np.concatenate([np.linspace(0.0, 1.0, _SIZE_CELLS + 1), tail, 1.0 - tail,
                                          np.linspace(win[0], win[1], _SIZE_CELLS + 1)]))
        v = 0.5 * (edges[1:] + edges[:-1])
        u = marg.ppf(v)
        axes.append((u, np.log(np.diff(edges)) - marg.logpdf(u) + fitted.logpdf(sh - L * np.exp(u)) - peak))
    grid = np.stack(np.meshgrid(*(u for u, _ in axes), indexing="ij"), axis=-1)
    total = prior.logpdf(grid)
    for k, (_, w) in enumerate(axes):
        total = total + np.expand_dims(w, tuple(a for a in range(len(axes)) if a != k))
    return float(logsumexp(total))


@dataclass
class _CornerEvidence:
    """A corner's evidence: `square` the log likelihood of its points with no corner shape; `box` (log likelihood
    with the snapped box plus its size factor, CornerBox) or None when no box is offered; `fillet` the log
    likelihood at every radius of `radii` (px), None when no fillet is offered (a side of the corner is the page's
    edge); `sc` the corner's scorer (None: no piece, no points); `strokes` its printed arc strokes (`strokes`, kept
    for the fillet's radius; None: no fillet offered, or no stroke)."""

    square: float
    box: tuple[float, CornerBox] | None
    fillet: np.ndarray | None
    sc: _Scorer | None
    cover: float = 0.0  # log likelihood ratio fillet : square of the corner's printed-arc coverage (`_cover_lr`)
    strokes: tuple[np.ndarray, ...] | None = None


def _can_fillet(frame: Frame, corner, model: BorderModel) -> bool:
    """Whether a fillet is offered at the corner: between two framed sides, with the fillets' numbers measured."""
    return (frame.framed(corner[0]) and frame.framed(corner[1]) and model.corner_counts.get("fillet", 0) > 0
            and None not in (model.point_arc, model.fit_arc, model.radius))


def _evidence(corner, frame: Frame, fit: RectFit, points: np.ndarray, lines, model: BorderModel, shape,
              lab: np.ndarray, radii: np.ndarray, lum: np.ndarray, p_read: np.ndarray,
              ink_px: tuple[np.ndarray, np.ndarray] | None = None) -> _CornerEvidence:
    h, w = int(shape[0]), int(shape[1])
    geom = _Geom(frame, fit.rect.phi, (h, w))
    can_fillet = _can_fillet(frame, corner, model)
    cover, arcs = 0.0, None
    if can_fillet:  # the printed arc ink a fillet would lie on (a fillet edge never lies on blank paper)
        arcs = strokes(geom, corner, fit.rect, lum, p_read, ink_px)
        cover = _cover_lr(None if arcs is None else arc_cover(arcs[0], arcs[2], model.radius, float(max(h, w))),
                          model)
    piece = _piece(lab, geom, corner)
    if piece is None:  # no points by the corner: every shape explains them alike
        return _CornerEvidence(0.0, None, np.zeros(len(radii)) if can_fillet else None, None, cover, arcs)
    # the border points 8-adjacent to the piece
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    px, py = pts[:, 0].astype(np.int64), pts[:, 1].astype(np.int64)
    next_to = np.zeros(len(pts), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = py + dy, px + dx
            ok = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w)
            next_to[ok] |= piece[yy[ok], xx[ok]]
    bx, by = px[next_to], py[next_to]
    width, height = geom.extent()
    perimeter = 2.0 * (width + height)
    # The border points are scored about the FITTED rectangle's sides (`border.fit_rectangle`, the border's own
    # sides), each kind's shape placed on them: a side's offset from its printed line is one number shared by all its
    # points (`fit_side` describes it), so scoring the points about the snapped sides would charge that shared offset
    # again at every point (coordinator ruling, 2026-12-03). The snapped frame still places the corner, the piece and
    # the box's and arc's printed edges.
    sc = _Scorer({s: geom.e(s, bx, by)[0] - fit.rect.beta[s] for s in SIDES}, corner, fit, model, (h, w), perimeter)
    square = sc.loglik(np.full(len(bx), np.inf), None, perimeter)
    box = None
    if model.corner_counts.get("box", 0) > 0 and None not in (model.point_box, model.fit_box, model.box_depth):
        got = _box(geom, corner, piece, lines, model)
        if got is not None:
            bxs, d1, d2 = got
            ea, eb = sc.a - d1, sc.b - d2
            # signed distance to the box's two inner edges (at the snapped depths), + on the map side
            d_box = np.where((ea >= 0) & (eb >= 0), np.hypot(ea, eb), np.maximum(ea, eb))
            size = _size_factor(model.box_depth, model.fit_box, [d1, d2], float(max(h, w)))
            box = (sc.loglik(d_box, model.point_box, perimeter) + size, bxs)
    fillet = sc.fillet_loglik(radii) if can_fillet else None
    return _CornerEvidence(square, box, fillet, sc, cover, arcs)


def _log1mexp(x: np.ndarray) -> np.ndarray:
    """log(1 - exp(x)) for x <= 0, each branch where it keeps full precision (Maechler's split at -log 2)."""
    x = np.asarray(x, np.float64)
    out = np.empty(x.shape)
    near = x > -math.log(2.0)
    with np.errstate(divide="ignore"):
        out[near] = np.log(-np.expm1(x[near]))
        far = ~near
        out[far] = np.log1p(-np.exp(x[far]))
    return out


def _unit_cells(radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log of each radius' unit cell's ends, [r - 1/2, r + 1/2] (px): the cell a radius on a unit grid stands for."""
    r = np.asarray(radii, np.float64)
    return np.log(r - 0.5), np.log(r + 0.5)


def _unit_edges(radii: np.ndarray) -> np.ndarray:
    """log of the edges of a unit grid of radii's cells (`_unit_cells`, consecutive cells sharing an edge): r - 1/2
    for every radius and the last one's r + 1/2."""
    r = np.asarray(radii, np.float64)
    return np.log(np.r_[r - 0.5, r[-1:] + 0.5])


def _lognormal_cells(edges: np.ndarray, centre: np.ndarray, within: float) -> np.ndarray:
    """log of the mass of N(centre_i, `within`) over each cell [edges_j, edges_j+1] (log px; consecutive cells),
    shape (centres, cells): the normal's CDF difference (coordinator ruling B, 2026-12-04: a unit cell holds the
    density's mass, never its value at the cell's centre, which a density narrower than the cell exceeds 1 by). Each
    edge's tail beyond it, log Phi(-|z|), once; a cell below the centre is the difference of its edges' lower tails,
    one above it of their upper tails, and the one across it 1 less both, so no tail loses precision."""
    z = (edges[None, :] - np.asarray(centre, np.float64)[:, None]) / within
    g = log_ndtr(-np.abs(z))  # the tail beyond each edge, away from the centre
    gl, gh = g[:, :-1], g[:, 1:]
    zl, zh = z[:, :-1], z[:, 1:]
    low = zh <= 0
    # Phi(zh) - Phi(zl) below the centre (both edges at or below it), Phi(-zl) - Phi(-zh) above it
    across = (zl <= 0) & ~low  # 1 - Phi(zl) - Phi(-zh): the one cell across the centre fits neither form
    d = np.where(low, gl - gh, gh - gl)
    d[across] = -math.inf  # replaced below
    out = np.where(low, gh, gl) + _log1mexp(d)
    out[across] = _log1mexp(np.logaddexp(gl[across], gh[across]))
    return out


def _radius_prior_cells(model: BorderModel, R: np.ndarray, L: float) -> np.ndarray:
    """log of the measured page radius prior's mass (`radius`, a Student-t of log(R / L)) over each radius' unit
    cell [R - 1/2, R + 1/2] (px; ruling B: the mass, not the density at R times the unit step). A cell wholly above
    the prior's centre takes the upper tail's own CDF (by symmetry), so neither tail loses precision."""
    lo, hi = _unit_cells(R)
    mu, sc, df = float(model.radius.mean[0]), math.sqrt(float(model.radius.cov[0][0])), float(model.radius.df)
    zl, zh = (lo - math.log(L) - mu) / sc, (hi - math.log(L) - mu) / sc
    up = zl > 0
    with np.errstate(divide="ignore"):
        return np.log(np.where(up, stdtr(df, -zl) - stdtr(df, -zh), stdtr(df, zh) - stdtr(df, zl)))


def _corner_given_radius(ll: np.ndarray, radii: np.ndarray, within: float | None,
                         at: np.ndarray | None = None) -> np.ndarray:
    """log of the fillet likelihood of one corner at each page radius in `radii` (px; or at each page radius in
    `at`, px, when given): its own radius r drawn about the page's, log r ~ N(log R, `within`), its points'
    likelihood `ll` at r integrated out over `radii`, each r weighing the normal's mass over its unit cell
    [r - 1/2, r + 1/2] (`_lognormal_cells`, ruling B); with no measured within-page spread, the page's radius itself
    (then `at` must be None: `ll` is known at `radii` only). `ll` may hold several corners' likelihoods, one row each
    (the cells' masses computed once for them all)."""
    if within is None:
        if at is not None:
            raise ValueError("with no within-page spread the likelihood is known at `radii` only")
        return ll
    ll = np.asarray(ll, np.float64)
    edges = _unit_edges(radii)
    la = np.log(radii) if at is None else np.log(np.asarray(at, np.float64))
    rows = np.atleast_2d(ll)
    out = np.empty((rows.shape[0], len(la)))
    step = max(1, _BLOCK // max(len(radii), 1))
    for k in range(0, len(la), step):  # computational: page radii in blocks (memory and cache only)
        z = _lognormal_cells(edges, la[k:k + step], within)
        for i, li in enumerate(rows):
            out[i, k:k + step] = _logsumexp_rows(li + z)
    return out.reshape(ll.shape[:-1] + (len(la),))


def _logsumexp_rows(t: np.ndarray) -> np.ndarray:
    """`scipy.special.logsumexp(t, axis=1)` of a 2-d array, overwriting `t`: its arithmetic step for step (so to the
    last bit) without its per-call overhead (computational)."""
    top = t.max(axis=1, keepdims=True)
    if not np.isfinite(top).all():  # an infinite or empty row: scipy's own handling
        return logsumexp(t, axis=1)
    at = t == top
    m = at.sum(axis=1, keepdims=True, dtype=np.float64)  # the terms at the maximum, taken out of the sum
    np.copyto(t, -np.inf, where=at)
    t -= top
    np.exp(t, out=t)
    s = t.sum(axis=1, keepdims=True)
    s = np.where(s == 0, s, s / m)
    return (np.log1p(s) + np.log(m) + top)[:, 0]


def _style_logs(model: BorderModel) -> tuple[float, float, float, float]:
    """(log p_box, log (1 - p_box), log P(rounded), log P(square)): `p_box` the labelled corners' share of legend
    boxes, the style prior the training pages' share of each style (`page_counts`; no rounded page without a measured
    radius)."""
    total = sum(model.corner_counts.values())
    n_box = model.corner_counts.get("box", 0)
    with np.errstate(divide="ignore"):
        log_box, log_rest = math.log(n_box / total) if n_box else -math.inf, math.log1p(-n_box / total)
    pages = sum(model.page_counts.values())
    n_round = model.page_counts.get("rounded", 0) if model.radius is not None else 0
    with np.errstate(divide="ignore"):
        log_round = math.log(n_round / pages) if n_round else -math.inf
        log_sq = math.log1p(-n_round / pages) if n_round < pages else -math.inf
    return log_box, log_rest, log_round, log_sq


def _box_logs(ev: dict, log_box: float) -> dict:
    """Per corner log(p_box B_c): its box evidence with the box's share (-inf when no box is offered)."""
    box = {c: (e.box[0] if e.box is not None else -math.inf) for c, e in ev.items()}
    return {c: log_box + box[c] for c in ev}


def _square_terms(ev: dict, b: dict, log_rest: float) -> dict:
    """Per corner log(p_box B_c + (1 - p_box) S_c): its evidence on a square page."""
    return {c: np.logaddexp(b[c], log_rest + e.square) for c, e in ev.items()}


def _box_share_square(ev: dict, b: dict, s_terms: dict, log_rest: float) -> dict:
    """Per corner (P(box | square page), P(no box | square page)), each from its own log term less the corner's
    total (never 1 less the other, which rounding can take to 0 or below)."""
    return {c: ((math.exp(b[c] - s_terms[c]), math.exp(log_rest + e.square - s_terms[c])) if s_terms[c] > -math.inf
                else (0.0, 1.0)) for c, e in ev.items()}


def _box_share_rounded(post: np.ndarray, b: dict, f_terms: dict, held: np.ndarray | None = None) -> dict:
    """Per corner (P(box | rounded page), P(no box | rounded page)): at each radius each from its own log term (`b`,
    `f_terms`) less the corner's total (`_rounded_terms`), averaged over the radius posterior `post`, renormalised
    over the radii the page holds (`held`, None: all) and the corner's terms are finite at (a radius the page cannot
    hold has no share; on the page's own posterior, or a year's of which it is a page, none is dropped)."""
    out = {}
    for c in b:
        m = post > 0 if held is None else (post > 0) & held
        r = np.logaddexp(b[c], f_terms[c][m])
        ok = np.isfinite(r)
        w = post[m][ok]
        mass = float(w.sum())
        if mass > 0:
            out[c] = (float(np.dot(w, np.exp(b[c] - r[ok]))) / mass,
                      float(np.dot(w, np.exp(f_terms[c][m][ok] - r[ok]))) / mass)
        else:
            out[c] = (0.0, 1.0)
    return out


def _given(ev: dict, radii: np.ndarray, model: BorderModel, at: np.ndarray | None = None) -> dict:
    """Per fillet corner its fillet likelihood at each page radius (`_corner_given_radius`) in `radii`, or in `at`
    (px) when given; with no within-page spread at `at`, its points' likelihood there (`_Scorer.fillet_loglik`; a
    corner with no points: 0, as its `fillet`)."""
    fil = [c for c, e in ev.items() if e.fillet is not None]
    if not fil:
        return {}
    if at is not None and model.radius_within is None:
        return {c: (ev[c].sc.fillet_loglik(at) if ev[c].sc is not None else np.zeros(len(at))) for c in fil}
    return dict(zip(fil, _corner_given_radius(np.stack([ev[c].fillet for c in fil]), radii, model.radius_within,
                                              at)))


def _no_box_terms(ev: dict, given: dict, log_rest: float, n: int) -> dict:
    """Per corner log((1 - p_box) F_c(R)) at each of `n` page radii: F_c(R) its fillet likelihood (`given`) times its
    printed-arc coverage's ratio (`_cover_lr`); a corner by the page's edge takes no fillet: S_c."""
    return {c: (log_rest + e.cover + given[c] if e.fillet is not None else np.full(n, log_rest + e.square))
            for c, e in ev.items()}


def _rounded_terms(b: dict, f_terms: dict) -> dict:
    """Per corner log(p_box B_c + (1 - p_box) F_c(R)): its box term and its no-box term (`_no_box_terms`)."""
    return {c: np.logaddexp(b[c], f_terms[c]) for c in b}


def _style_post(e_round: float, e_sq: float) -> tuple[float, float]:
    """(log P(rounded | data), log P(square | data)) from the two styles' log evidence, each its own evidence less
    their sum (neither 1 less the other: P(square) stays above 0 where P(rounded) rounds to 1). A style with no
    evidence (-inf) has log probability -inf and the other 0."""
    if e_round == -math.inf:
        return -math.inf, 0.0
    if e_sq == -math.inf:
        return 0.0, -math.inf
    top = float(np.logaddexp(e_round, e_sq))
    return e_round - top, e_sq - top


def _kinds(ev: dict, style: tuple[float, float], round_share: dict, sq_share: dict) -> dict:
    """Per corner (P(square), P(box), P(fillet)) from the page's style probabilities (`style`, (log P(rounded),
    log P(square)), `_style_post`) and each style's (P(box), P(no box)) (`_box_share_rounded`, `_box_share_square`):
    no box on a rounded page is a fillet (a square where no fillet is offered), on a square page a square. Each kind's
    share is its own sum of products, normalised over the three (none is 1 less the others, which rounding can take
    to 0 or below)."""
    p_r, p_s = math.exp(style[0]), math.exp(style[1])
    kinds = {}
    for c, e in ev.items():
        (rb, rn), (sb, sn) = round_share[c], sq_share[c]
        pb = p_r * rb + p_s * sb
        pf = p_r * rn if e.fillet is not None else 0.0
        ps = p_s * sn + (0.0 if e.fillet is not None else p_r * rn)
        total = ps + pb + pf
        kinds[c] = (ps / total, pb / total, pf / total)
    return kinds


def _page_decision(ev: dict, radii: np.ndarray, model: BorderModel, L: float):
    """The page's corner style and each corner's kind from the corners' evidence (`_CornerEvidence` per corner):

        square page:  log P(square) + sum_c log(p_box B_c + (1 - p_box) S_c)
        rounded page: log P(rounded) + log sum_R prior(R) prod_c (p_box B_c + (1 - p_box) F_c(R))

    with the style prior the training pages' share of each style (`page_counts`), `p_box` the labelled corners' share
    of legend boxes (a box is a corner's exception whatever the page's style), S_c the corner's square likelihood,
    B_c its box evidence (0 when none is offered), F_c(R) its fillet likelihood at the page's radius R
    (`_corner_given_radius`) times its printed-arc coverage's ratio (`_cover_lr`; a corner by the page's edge takes
    no fillet: S_c) and prior(R) the measured page radius (`radius`, a density of log(R / L)), its mass over R's unit
    cell [R - 1/2, R + 1/2] (`_radius_prior_cells`; unit steps of R; ruling B). The year's decision
    (`_page_corners`, `year_corners`, `_decide_page`) sums the same terms over its pages.
    Returns (log P(rounded | page), the page radius posterior over `radii` or None, per corner (P(square), P(box),
    P(fillet)))."""
    log_box, log_rest, log_round, log_sq = _style_logs(model)
    b = _box_logs(ev, log_box)
    # square page
    s_terms = _square_terms(ev, b, log_rest)
    e_sq = log_sq + sum(s_terms.values())
    p_box_sq = _box_share_square(ev, b, s_terms, log_rest)
    # rounded page
    post_R, round_share = None, dict.fromkeys(ev, (0.0, 1.0))
    e_round = -math.inf
    if log_round > -math.inf:
        prior = _radius_prior_cells(model, radii, L)
        f_terms = _no_box_terms(ev, _given(ev, radii, model), log_rest, len(radii))
        joint = prior + sum(_rounded_terms(b, f_terms).values())
        e_round = log_round + float(logsumexp(joint))
        post_R = np.exp(joint - logsumexp(joint))
        round_share = _box_share_rounded(post_R, b, f_terms)
    style = _style_post(e_round, e_sq)
    return math.exp(style[0]), post_R, _kinds(ev, style, round_share, p_box_sq)


def _grid_k(L_max: float, model: BorderModel) -> np.ndarray:
    """The integers k of `u_grid`'s points u_k = log(k / L_max), as float64 (empty: no radius measured)."""
    if model.radius is None:
        return np.zeros(0)
    mu, sc = float(model.radius.mean[0]), math.sqrt(float(model.radius.cov[0][0]))
    zt = -float(stdtrit(model.radius.df, _EPS))  # the prior's tails beyond mu +- zt sc hold under eps each
    k_lo = max(1, math.ceil(math.exp(mu - zt * sc) * L_max))
    k_hi = math.floor(math.exp(min(mu + zt * sc, 0.0)) * L_max)
    return np.arange(k_lo, max(k_lo, k_hi + 1), dtype=np.float64)


def u_grid(L_max: float, model: BorderModel) -> np.ndarray:
    """The grid of u = log(R / L), the radius as a log share of a page's long side L, on which a year's pages' corner
    evidence is summed (`PageCorners.joint_u`): every page of the year on this one grid, set by the largest page's
    long side `L_max`. Empty when no radius is measured (no rounded page).

    Both its range and its points are computational (they set where and how finely the integral over u is taken, not
    what is believed):
    - range: `model.radius`'s support, where the prior's tails beyond hold under float64 eps each (its Student-t
      quantile at eps, as `year._axis_grid` clips its grid), within R >= 1 px on the largest page (log(1 / L_max):
      no page has a radius under a px, as today's unit grid of R starts at 1) and u <= 0 (a radius is at most the
      frame's shorter side, under L). Each page then keeps only its own [1, r_max] (`_page_corners`).
    - points: u_k = log(k / L_max) for the integers k in that range (coordinator ruling R9): one point per px of
      radius on the largest page, as today's unit grid of R, and R = k L / L_max spaced under 1 px on any smaller
      page, so no coarser than 1 px anywhere.
    - cells: each point stands for the unit cell of k, [k - 1/2, k + 1/2], and the radius prior weighs it by its mass
      there (`_radius_prior_cells`, ruling B) wherever u is summed or marginalised (`year_corners`): on the largest
      page that is the page alone's rule, the prior's mass over unit cells of R (`_page_decision`), so a page alone
      and a one-sheet year sum the same terms (one rule for both).
    u_k is computed as log(k) - log(L_max), the page-alone path's log(R) - log(L), to the same bits."""
    return np.log(_grid_k(L_max, model)) - math.log(L_max)


@dataclass
class PageCorners:
    """A page's corner evidence for the year (`corner_evidence`): `ev` the per-corner `_CornerEvidence`; `L` the
    page's long side (px); `e_sq` its square-page log evidence, sum_c log(p_box B_c + (1 - p_box) S_c); `joint_u` its
    rounded-page log evidence over the grid `u` (`u_grid(L_max)`), sum_c log(p_box B_c + (1 - p_box) F_c(R)) at
    R = k L / L_max (= exp(u) L), -inf where R falls outside the page's [1, r_max] (as today: no such R is summed);
    neither style's prior nor the radius prior added.

    Beyond the plan's four fields (a page is decided on its year's grid from them, nothing computed again): `u` the
    grid; `f_terms` each corner's no-box term of `joint_u`, log((1 - p_box) F_c(R)) (-inf off the page; with the box
    term, its box share given the radius); `radii` the page's unit grid of R (px), its corners' `fillet`
    likelihoods' radii; `L_max` the long side the grid was set by;
    `p_box_sq` each corner's (P(box | square page), P(no box | square page)); `frame` a copy of the snapped frame
    the evidence was computed on (`corner_evidence`; None on a page built without one), so a caller can check it is
    the frame it decides."""

    ev: dict
    L: float
    e_sq: float
    joint_u: np.ndarray
    u: np.ndarray
    f_terms: dict
    radii: np.ndarray
    L_max: float
    p_box_sq: dict
    frame: Frame | None = None


@dataclass
class YearCorners:
    """The year's corner style and radius (`year_corners`): `log_round`, `log_square` log P(rounded | the year's
    pages) and log P(square | them) (`_style_post`: each from the evidence, neither 1 less the other), `p_round` the
    first's probability; `post_u` the posterior over `u` (the grid) given rounded, each point's cell's mass (over the
    unit cell of k, `u_grid`), summing to 1 (None: no page, or no rounded page possible). Beyond the plan's two
    fields: `u` the grid and `L_max` the long side it was set by (a page is checked against, and computed on, its
    year's grid)."""

    log_round: float
    log_square: float
    post_u: np.ndarray | None
    u: np.ndarray | None = None
    L_max: float | None = None

    @property
    def p_round(self) -> float:
        return math.exp(self.log_round)


def _page_R(page: PageCorners, k: np.ndarray) -> np.ndarray:
    """The page's radius (px) at each grid point k, R = k L / L_max: from k directly, so the page's own px land on
    their integers when L = L_max (exp(u) L can round below them)."""
    return k * page.L / page.L_max


def _on_page(page: PageCorners, k: np.ndarray) -> np.ndarray:
    """The grid points whose radius the page holds: R in its [1, r_max] (its unit grid `radii`)."""
    R = _page_R(page, k)
    return (R >= page.radii[0]) & (R <= page.radii[-1])


def _page_corners(ev: dict, radii: np.ndarray, L: float, model: BorderModel, L_max: float) -> PageCorners:
    """The page's `PageCorners` from its corners' evidence on the grid `u_grid(L_max)`."""
    log_box, log_rest, log_round, _ = _style_logs(model)
    b = _box_logs(ev, log_box)
    s_terms = _square_terms(ev, b, log_rest)
    e_sq = float(sum(s_terms.values()))
    k = _grid_k(L_max, model)
    page = PageCorners(ev, float(L), e_sq, np.full(len(k), -math.inf), u_grid(L_max, model),
                       {c: np.full(len(k), -math.inf) for c in ev}, radii, float(L_max),
                       _box_share_square(ev, b, s_terms, log_rest))
    if log_round > -math.inf and len(k):
        ok = _on_page(page, k)
        if ok.any():
            got = _no_box_terms(ev, _given(ev, radii, model, _page_R(page, k[ok])), log_rest, int(ok.sum()))
            for c in ev:
                page.f_terms[c][ok] = got[c]
            page.joint_u[ok] = sum(_rounded_terms(b, got).values())
    return page


def _page_evidence(frame: Frame, fit: RectFit, net_out: np.ndarray, points: np.ndarray, lum: np.ndarray,
                   p_read: np.ndarray, lines: list[RuleLine], model: BorderModel,
                   shape: tuple[int, int]) -> tuple[dict, np.ndarray, float]:
    """(each corner's `_CornerEvidence`, the page's unit grid of radii (px), its long side L)."""
    h, w = int(shape[0]), int(shape[1])
    lab = _labels(net_out, frame, shape)
    geom = _Geom(frame, fit.rect.phi, (h, w))
    width, height = geom.extent()
    r_max = int(math.floor(min(width, height)))
    radii = np.arange(1, max(r_max, 1) + 1, dtype=np.float64)
    ink_px = _ink_px(lum) if any(_can_fillet(frame, c, model) for c in CORNERS) else None  # the strokes' ink
    ev = {c: _evidence(c, frame, fit, points, lines, model, (h, w), lab, radii, lum, p_read, ink_px) for c in CORNERS}
    return ev, radii, float(max(h, w))


def corner_evidence(frame: Frame, fit: RectFit, net_out: np.ndarray, points: np.ndarray, lum: np.ndarray,
                    p_read: np.ndarray, lines: list[RuleLine], model: BorderModel, shape: tuple[int, int],
                    L_max: float | None = None) -> PageCorners:
    """The page's corner evidence for its year (`PageCorners`), the arguments as `decide_corners`'s, on the grid
    `u_grid(L_max)`: `L_max` the largest long side of the year's pages (None: this page's own). It keeps a copy of
    `frame` (`PageCorners.frame`)."""
    ev, radii, L = _page_evidence(frame, fit, net_out, points, lum, p_read, lines, model, shape)
    page = _page_corners(ev, radii, L, model, L if L_max is None else float(L_max))
    page.frame = copy.deepcopy(frame)
    return page


def year_corners(pages: list[PageCorners], model: BorderModel) -> YearCorners:
    """One corner style and one radius for the year (design section 4) from its sharing pages (chosen by the caller):

        square:  log P(square) + sum_pages e_sq
        rounded: log P(rounded) + log sum_k prior_k prod_pages exp(joint_u)

    the style prior the training pages' share of each style, prior_k the measured page radius' mass (`radius`, a
    density of u = log(R / L)) over the unit cell of k (`_radius_prior_cells`) added once, on the pages' one grid
    (pages on different grids: ValueError), summed over the grid points every page holds (`_on_page`; elsewhere a
    page's joint is -inf). The radius is a share of each page's long side, so pages of one year that differ in size
    share it. No page: the style prior alone."""
    _, _, log_round, log_sq = _style_logs(model)
    if not pages:
        return YearCorners(*_style_post(log_round, log_sq), None, None, None)
    u, L_max = pages[0].u, pages[0].L_max
    if any(p.L_max != L_max or not np.array_equal(p.u, u) for p in pages[1:]):
        raise ValueError("the year's pages are on different radius grids")
    e_sq = log_sq + sum(p.e_sq for p in pages)
    post_u, e_round = None, -math.inf
    k = _grid_k(L_max, model)
    ok = np.ones(len(k), bool)
    for p in pages:
        ok &= _on_page(p, k)
    if log_round > -math.inf and ok.any():
        # the page-alone sum's terms, in its order: the prior's mass over each unit cell of k (of R on the largest
        # page), plus the pages' evidence
        prior = _radius_prior_cells(model, k[ok], L_max)
        joint = prior + sum(p.joint_u[ok] for p in pages)
        total = float(logsumexp(joint))
        if total > -math.inf:
            e_round = log_round + total
            post_u = np.zeros(len(k))
            post_u[ok] = np.exp(joint - total)
    return YearCorners(*_style_post(e_round, e_sq), post_u, u, L_max)


def _choices(ev: dict, radii: np.ndarray, kinds: dict, R_page: float | None, model: BorderModel,
             L: float) -> dict[tuple[str, str], CornerChoice]:
    """Each corner's `CornerChoice` from its kinds' probabilities: its kind, box and fillet radius. `R_page`: the page
    radius (px) at the mode of the radius posterior (None: no rounded page possible)."""
    out = {}
    for c in CORNERS:
        probs = np.array(kinds[c])
        k = int(np.argmax(probs))  # ties: the order of KINDS
        kind = KINDS[k]
        rest = np.delete(probs, k)
        log_odds = float(math.log(probs[k]) - math.log(rest.max())) if rest.max() > 0 else None
        out[c] = (kind, float(probs[k]), log_odds, ev[c].box[1] if kind == "box" else None)
    # the fillet corners' radii, one page radius shared (`_page_arcs`): each corner's printed arc strokes, scored with
    # its own points' likeliest radius; a corner with no arc ink takes its points' likeliest radius about the page's
    # (the border points' page radius, the radius posterior's mode)
    strokes = {}
    for c in CORNERS:
        if out[c][0] == "fillet":
            r_own = None if ev[c].sc is None else float(radii[int(np.argmax(ev[c].fillet))])
            got = _arc_strokes(ev[c].strokes, r_own, model)
            if got is not None:
                strokes[c] = got
    arc = _page_arcs(strokes, radii, model, L)[1] if strokes else {}
    choices = {}
    for c in CORNERS:
        kind, cert, log_odds, bxs = out[c]
        radius = 0.0
        if kind == "fillet":
            if c in arc:
                radius = arc[c]
            else:
                R, ll = R_page, ev[c].fillet
                radius = (R if model.radius_within is None else float(radii[int(np.argmax(
                    ll + _lognormal_cells(_unit_edges(radii), np.array([math.log(R)]), model.radius_within)[0]))]))
        choices[c] = CornerChoice(c, kind, cert, log_odds, bxs, float(radius))
    return choices


def _decide_page(page: PageCorners, year: YearCorners, model: BorderModel) -> dict[tuple[str, str], CornerChoice]:
    """The page's four corners given its year: the page's style probability is the year's `p_round`, and the year's
    radius posterior (`post_u`, R = k L / L_max = exp(u) L on this page) stands where the page's own would: each
    corner's box share on a rounded page averaged over it, and the page radius a fillet corner with no arc stroke
    takes about (its mode). Each corner's kinds and box are the page's own, and so are its printed arcs
    (`_page_arcs`, with `model.radius`'s prior and the page's own stroke fit, as today): a printed arc is direct
    evidence of the page's own radius, and the year's posterior already holds the page's border points, which the
    strokes' fit counts too (coordinator ruling, 2026-12-03)."""
    ev = page.ev
    b = _box_logs(ev, _style_logs(model)[0])
    round_share, R_page = dict.fromkeys(ev, (0.0, 1.0)), None
    if year.post_u is None and year.p_round > 0:
        raise ValueError("a year with no pages decides no page: it has no radius posterior")
    if year.post_u is not None:
        if year.L_max != page.L_max or not np.array_equal(year.u, page.u):
            raise ValueError("the page's radius grid is not its year's")
        round_share = _box_share_rounded(year.post_u, b, page.f_terms, _on_page(page, _grid_k(page.L_max, model)))
        R_page = _year_radius(page, year, model)
    return _choices(ev, page.radii, _kinds(ev, (year.log_round, year.log_square), round_share, page.p_box_sq), R_page, model, page.L)


def _year_radius(page: PageCorners, year: YearCorners, model: BorderModel) -> float:
    """The page radius (px) at the year's radius posterior's mode: R = k L / L_max at its likeliest cell (`post_u`
    holds each unit cell of k's mass; the cells are even in R on every page, so the likeliest cell is that of R, as
    the page alone's over its unit cells of R)."""
    k = _grid_k(year.L_max, model)
    return float(k[int(np.argmax(year.post_u))] * page.L / page.L_max)  # `_page_R` at that k


def decide_corners(frame: Frame, fit: RectFit, net_out: np.ndarray, points: np.ndarray, lum: np.ndarray,
                   p_read: np.ndarray, lines: list[RuleLine], model: BorderModel, shape: tuple[int, int],
                   year: YearCorners | None = None,
                   page: PageCorners | None = None) -> dict[tuple[str, str], CornerChoice]:
    """The four corners of the snapped `frame` (see the module docstring), decided together: `fit` the rectangle EM's
    fit (its shares and coordinates), `net_out` the network's outside (p1 + p2 > p0), `points` the network's border
    points, `p_read` the chances the arc strokes' readings are taken from (the learned chances, `learned.apply`, as
    `lines` were read), `lines` the rule lines in `fit.rect`'s frame (`snap.rule_lines`), `model` the measured
    numbers.

    `year`: the year's corner style and radius (`year_corners` over its sharing pages; `_decide_page`), with `page`
    this page's `corner_evidence` on the year's grid when the caller has it (else computed here). Without `year`, the
    page decides alone (`_page_decision`), on `page`'s corner evidence when given (an exception sheet's, computed on
    this `frame` for its year: its per-corner evidence, radii and long side are the page's own whatever the grid),
    else computed here."""
    if year is not None:
        if page is None:
            page = corner_evidence(frame, fit, net_out, points, lum, p_read, lines, model, shape, L_max=year.L_max)
        return _decide_page(page, year, model)
    if page is not None:
        ev, radii, L = page.ev, page.radii, page.L
    else:
        ev, radii, L = _page_evidence(frame, fit, net_out, points, lum, p_read, lines, model, shape)
    _, post_R, kinds = _page_decision(ev, radii, model, L)
    R_page = None if post_R is None else float(radii[int(np.argmax(post_R))])
    return _choices(ev, radii, kinds, R_page, model, L)
