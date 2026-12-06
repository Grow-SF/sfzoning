"""Decide each corner of the snapped frame: square, legend box, or fillet.

Corner piece: the network's outside inside the frame (4-connected) holding the frame's corner px. The border points
8-adjacent to it, each weighted w = 1 / patch px, are scored under each shape about the fitted rectangle's sides:
    sum_b w log(pi_on f(d_b) / perimeter + pi_else / (h w))
  pi_on, pi_else: the rectangle EM's shares on the outline and elsewhere; d_b: inward distance to the nearer of the
  rectangle's sides (f = `point_side`) and the shape (box's inner edges: `point_box`; arc: `point_arc`).
A box's inner edges snap to printed rules inside the frame (`_box`); a fillet's radius is a printed arc stroke's inner
face (`_arc_strokes`). A page's corners share one style (square or rounded) and one radius, a box being any corner's
exception (`_page_decision`); a year's sheets share them, the radius as a share of each snapped frame's long side
(`year_corners`), so a scan's resolution or crop does not move it. Every number is measured (`BorderModel`) except
the computational constants below.
Coordinates: the fitted rectangle's frame (`Canvas.page(rect.phi, h, w)`); per side inward e and along
(`geometry.e_along`); a px's inward distance from a side is e less the side's line (`Lines.bound`) or the page edge.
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
_R_CHUNK = 256  # typed: page radii scored at a time in `_page_arcs` (memory only)
_BLOCK = 1 << 16  # typed: array entries per block in `_Scorer.fillet_loglik`, `_corner_given_radius` (speed only)
_EPS = float(np.finfo(np.float64).eps)  # the year grid drops radius-prior tails below this


@dataclass(frozen=True)
class CornerChoice:
    """A corner's decision: `kind` ("square", "box", "fillet") and its posterior `certainty`; `log_odds` its log
    score less the runner-up's (None when no other kind has any probability); `box` the cut (kind "box"); `radius` the
    fillet radius in px (kind "fillet", else 0)."""

    corner: tuple[str, str]
    kind: str
    certainty: float
    log_odds: float | None
    box: CornerBox | None
    radius: float


class _Geom:
    """The frame's corner geometry on a page of `shape`, in `Canvas.page(phi, h, w)` coordinates."""

    def __init__(self, frame: Frame, phi: float, shape: tuple[int, int]):
        self.h, self.w = int(shape[0]), int(shape[1])
        self.frame = frame
        self.cv = Canvas.page(phi, self.h, self.w)
        self.phi = float(phi)
        framed = any(frame.framed(s) for s in SIDES)
        # `snap.snap_frame` gives a framed frame the rectangle's phi, so its lines share these coordinates
        self.g = Lines(frame, self.h, self.w) if framed else None

    def side_e(self, side: str, al) -> np.ndarray:
        """Inward coordinate e of `side`'s line at along coordinate(s) `al`: the framed side's bound, else the page
        edge."""
        al = np.asarray(al, np.float64)
        if self.frame.framed(side):
            return np.asarray(self.g.bound(side, al), np.float64)
        c, sn, cx, cy = self.cv.c, self.cv.sn, self.cv.cx, self.cv.cy
        if side == "top":  # y = 0
            return (-cy - sn * al) / c
        if side == "bottom":  # y = h
            return -(self.h - cy - sn * al) / c
        if side == "left":  # x = 0
            return (sn * al - cx) / c
        return -(self.w - cx + sn * al) / c  # x = w

    def e(self, side: str, x, y):
        """(e, along) of page px (x, y) = (column, row), at px centres, seen from `side`."""
        u, v = self.cv.uv(x, y)
        return e_along(side, u, v)

    def dist(self, side: str, x, y) -> np.ndarray:
        """Inward distance of page px (x, y) from `side`'s line (or the page edge)."""
        e, al = self.e(side, x, y)
        return e - self.side_e(side, al)

    def corner_uv(self, corner: tuple[str, str]) -> tuple[float, float]:
        """(u, v) where the corner's two lines meet, iterated until (u, v) repeats exactly."""
        s1, s2 = corner
        u = v = 0.0
        seen = set()
        while (u, v) not in seen:
            seen.add((u, v))
            v = INWARD[s1] * float(self.side_e(s1, u))
            u = INWARD[s2] * float(self.side_e(s2, v))
        return u, v

    def pad(self, corner: tuple[str, str]) -> int:
        """Px to widen a page box by so it holds every px of a region given in the corner's (a, b): how far each side's
        line moves across over the page (tilt, bow, page-edge turn), plus 2 for px centres."""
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
        """Whether the frame keeps page px (x, y) (`Lines.kept`); all True with no framed side."""
        if self.g is None:
            return np.ones(np.shape(x), bool)
        return self.g.kept(*self.g.cv.uv(x, y))

    def corner_px(self, corner: tuple[str, str]) -> tuple[int, int] | None:
        """(row, column) of the frame's px nearest the corner's meeting point (ties: raster order); None if none lies
        within 2 px (typed: a right-angled corner's nearest px is closer)."""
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
        """(width, height) of the frame at the middle of each side; page-edge sides at the page edge."""
        e = {s: float(self.side_e(s, 0.0)) for s in SIDES}
        return -e["right"] - e["left"], -e["bottom"] - e["top"]


def _labels(net_out: np.ndarray, frame: Frame, shape) -> np.ndarray:
    """Labels of the 4-connected components of the network's outside `net_out` inside the frame."""
    h, w = int(shape[0]), int(shape[1])
    ys, xs = np.nonzero(np.asarray(net_out, bool))
    g = Lines(frame, h, w)
    keep = g.kept(*g.cv.uv(xs, ys))  # `Frame.mask`, at the outside px only
    out = np.zeros((h, w), bool)
    out[ys[keep], xs[keep]] = True
    lab, _ = ndi.label(out, structure=_FOUR)
    return lab


def _piece(lab: np.ndarray, geom: _Geom, corner) -> np.ndarray | None:
    """Bool page mask of the corner piece: the `_labels` component holding the frame's corner px; None when that px is
    not outside."""
    at = geom.corner_px(corner)
    if at is None or lab[at] == 0:
        return None
    return lab == lab[at]


def fit_box_region(piece: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(A, B): the corner box {a < A, b < B} maximising the sum of +1 per piece px and -1 per other frame px.

    Inputs per frame px: `piece` (bool) and `a`, `b` (px inward of the corner's two sides). One bin per px, over the
    piece's extent. Ties: the smallest A, then B. (0, 0) when the piece has no px with a, b >= 0."""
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
    """Radius of the fillet tangent to both sides whose arc passes through inward distances (a, b) >= 0:
        rho = a + b + sqrt(2 a b)"""
    return a + b + np.sqrt(2.0 * a * b)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle of (a, b) >= 0 about its own fillet's centre (rho, rho): 0 on the first side (a = 0), pi/2 on the second
    (b = 0). Constant along each ray from the corner, so a px spans the angles of its four corners."""
    r = _rho(a, b)
    return np.arctan2(r - b, r - a)


def arc_strokes(lab: np.ndarray, angle_lo: np.ndarray, angle_hi: np.ndarray, rho: np.ndarray,
                rho_next: np.ndarray, ink: np.ndarray, out: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(face, cov, reading) per stroke 0..max(lab) of a corner's arc ink; inputs are flat per px, `lab` the stroke.

    - cov: share of the quarter arc (pi/2) in the union of the stroke's px intervals [angle_lo, angle_hi]; exact.
    - face: the inner face as a fillet radius: over px whose next px outward along the ray is not this stroke's ink
      (`rho_next` finite: its radius), the median of (rho + rho_next) / 2 weighted by angular extent; NaN if none.
      A fillet of that radius cuts the stroke's px (`Lines.kept`: rho < radius).
    - reading: ink-weighted mean of `out` (p1 + p2 of the learned chances) over the stroke."""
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
    """A corner piece's border points and the page numbers they are scored with (module formula). `d`: per side, the
    points' inward distances from the fitted rectangle's side; `corner`: the two sides giving (a, b)."""

    def __init__(self, d: dict, corner: tuple[str, str], fit: RectFit, model: BorderModel, shape, perimeter: float):
        h, w = shape
        self.a, self.b = np.asarray(d[corner[0]], np.float64), np.asarray(d[corner[1]], np.float64)
        # distance to the outline over all four sides: a piece that rings the frame holds other sides' points too
        self.side = np.min(np.stack([np.asarray(d[s], np.float64) for s in SIDES]), axis=0)
        self.model = model
        self.weight = layout.LONG_PATCHES / max(h, w)  # 1 / patch px
        es = float(fit.elsewhere_share)
        with np.errstate(divide="ignore"):
            self.log_on = math.log1p(-es) if es < 1 else -math.inf
            self.log_else = (math.log(es) if es > 0 else -math.inf) - math.log(h * w)
        self.perimeter = perimeter

    def loglik(self, d_shape: np.ndarray, shape_family: Family | None, perimeter: float) -> float:
        """Weighted log likelihood of the points, each at the nearer of the shape (`d_shape`, scored by
        `shape_family`; inf: no shape) and the rectangle's sides (`point_side`)."""
        on_shape = d_shape < self.side
        d = np.where(on_shape, d_shape, self.side)
        lf = self.model.point_side.logpdf(d)
        if shape_family is not None and on_shape.any():
            lf = np.where(on_shape, shape_family.logpdf(d), lf)
        ll = np.logaddexp(self.log_on + lf - math.log(perimeter), self.log_else)
        return self.weight * float(ll.sum())

    def fillet_loglik(self, R) -> np.ndarray:
        """`loglik` for a fillet of each radius in `R`: arc distances by `point_arc`, perimeter + (pi/2 - 2) r."""
        R = np.atleast_1d(np.asarray(R, np.float64))
        ls = self.model.point_side.logpdf(self.side)[:, None]
        a, b, side = self.a[:, None], self.b[:, None], self.side[:, None]
        far = np.maximum(a, b)  # a point is beyond the arc's square (a or b at least r) at radii up to this
        out = np.empty(len(R))
        step = max(1, _BLOCK // max(len(self.a), 1))
        for k in range(0, len(R), step):
            r = R[k:k + step]
            d_arc = np.hypot(a - r, b - r)  # the arc's inward distance is r less this, in its square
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
    """`np.logaddexp(x, c)` for a scalar c, written into `x`, by numpy's formula max + log1p(exp(-|x - c|)) (about
    twice as fast as the ufunc here)."""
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


def _span_cols(span: tuple[float, float]) -> np.ndarray:
    """The integer along coordinates in `span`; its midpoint when it holds none."""
    lo, hi = math.ceil(span[0]), math.floor(span[1])
    return np.arange(lo, hi + 1, dtype=np.float64) if hi >= lo else np.array([(span[0] + span[1]) / 2.0])


def _inside(geom: _Geom, side: str, lines: list[RuleLine]) -> list[RuleLine]:
    """The rule lines of `side`'s family inside the frame between `side` and its opposite: where a box edge parallel
    to `side` may lie.

    Kept when, in the median over the line's own columns, its face toward `side` is inward of `side`'s line and its
    face toward the opposite side is short of that side's line. Judged over the line's own length because each side
    was fitted to its rule there (`snap.snap_frame`), so a frame rule straddles its side even where it wobbles locally
    (1935 p06's right rule)."""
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
    """(CornerBox, depth across s1, depth across s2) of the corner's legend box, or None.

    The box is fitted to the piece (`fit_box_region`); each inner edge then snaps to a rule from `_inside`
    (`snap.snap_edge` with `model.fit_box`, no page edge, short of the opposite side).
    None when an edge has no rule, or lands at or outward of its side."""
    s1, s2 = corner
    i1, i2 = INWARD[s1], INWARD[s2]
    # u and v are monotonic along a row of px, so each row's first and last piece px bound the piece's u and v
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
    o1, o2 = OPPOSITE[s1], OPPOSITE[s2]
    ch1 = snap_edge(fitted1, i1, span1, _inside(geom, s1, lines), True, model.fit_box, model,
                    INWARD[o1] * float(np.median(geom.side_e(o1, c1))))
    ch2 = snap_edge(fitted2, i2, span2, _inside(geom, s2, lines), False, model.fit_box, model,
                    INWARD[o2] * float(np.median(geom.side_e(o2, c2))))
    if ch1 is None or ch2 is None:
        return None
    inner = {s1: i1 * ch1.position, s2: i2 * ch2.position}
    depth1 = float(np.median(inner[s1] - geom.side_e(s1, c1)))
    depth2 = float(np.median(inner[s2] - geom.side_e(s2, c2)))
    if depth1 <= 0 or depth2 <= 0:
        return None
    return CornerBox(corner, geom.phi, inner), depth1, depth2


def _fit_radius(sc: _Scorer, r_max: int) -> float:
    """The integer radius in [1, `r_max`] maximising `sc.fillet_loglik` (ties: the smallest)."""
    Rs = np.arange(1, r_max + 1, dtype=np.float64)
    return float(Rs[int(np.argmax(sc.fillet_loglik(Rs)))])


def _stroke_rho(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Each px's fillet radius (`_rho`) from inward distances (a, b); inf where either is negative."""
    ok = (a >= 0) & (b >= 0)
    return np.where(ok, _rho(np.maximum(a, 0.0), np.maximum(b, 0.0)), np.inf)


def _ink_px(lum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(rows, columns) of the ink px, 1 - lum > `rules.INK`, in raster order."""
    return np.nonzero(1.0 - np.asarray(lum, np.float64) > rules.INK)


def strokes(geom: _Geom, corner, rect, lum: np.ndarray, p_read,
            ink_px: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, ...] | None:
    """A corner's printed arc strokes (`arc_strokes`): (face about the snapped sides, face about `rect`'s sides,
    coverage, reading) for each stroke with both faces and some coverage; None when there is none.

    Strokes: 8-connected ink px inward of both snapped sides with radius below min(frame width, height) + 1.
    `p_read` (3, h, w): the learned chances (`learned.apply`) readings come from. `ink_px`: `_ink_px(lum)` if known."""
    s1, s2 = corner
    i1, i2 = INWARD[s1], INWARD[s2]
    width, height = geom.extent()
    r_max = int(math.floor(min(width, height)))
    if r_max < 1:
        return None
    uc, vc = geom.corner_uv(corner)
    y0, y1, x0, x1 = geom.window((uc, uc + i2 * (r_max + 1)), (vc, vc + i1 * (r_max + 1)), geom.pad(corner))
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
    # the next px outward along each px's ray from the corner: the 8-neighbour nearest the ray, from the two sides'
    # inward normals at the window's centre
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
    # the same strokes about the fitted rectangle (a px outward of a fitted side has no radius there)
    face_f = arc_strokes(lab, lo_ang, hi_ang, rho_f, rho_next_f, ink, out)[0]
    cand = np.flatnonzero(np.isfinite(face) & np.isfinite(face_f) & (cov > 0))
    if len(cand) == 0:
        return None
    return face[cand], face_f[cand], cov[cand], reading[cand]


def arc_cover(face: np.ndarray, cov: np.ndarray, radius, L: float) -> float:
    """A corner's printed-arc coverage: `cov` of the stroke maximising
        log cov + radius.logpdf(log(face / L)) - log face
    (`radius` a density of log(face / L)). Measured alike on labelled fillets and squares (`BorderModel.cover_*`)."""
    t = np.log(cov) + radius.logpdf(np.log(face / L)) - np.log(face)
    return float(cov[int(np.argmax(t))])


# typed: coverage sums angular gains, so a whole quarter arc is 1 to float rounding (1e-12 on the training corners);
# one px of arc is over 1e-3 of it
_FULL_TOL = 1e-9


def full_cover(x: float) -> bool:
    """Whether coverage `x` is the whole quarter arc (within `_FULL_TOL`)."""
    return x >= 1.0 - _FULL_TOL


def _cover_lr(x: float | None, model: BorderModel) -> float:
    """log P(x | fillet) / P(x | square) of a corner's arc coverage `x` (`arc_cover`; None: no stroke); 0 if not
    measured.

    Outcomes none / full / part, each kind's chance (count + 1/2) / (n + 3/2) from `cover_counts` (Jeffreys prior); a
    part also by the measured densities of log x (`cover_fillet`, `cover_square`)."""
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
    """(face about the snapped sides, log score) per arc stroke of a fillet corner from `strokes`' output `got`; None
    when `got` is None.
        score = log cov + sum_{strokes j with larger face_f} log(1 - cov_j reading_j) + fit_arc.logpdf(r_fit - face_f)
    face_f: the face about the fitted sides, the frame `fit_arc` was measured in; r_fit: the corner's points' radius
    (`_fit_radius`; None: no points, no term)."""
    if got is None:
        return None
    face, face_f, cov, reading = got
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
    """(page radius R, each fillet corner's chosen face), `strokes[c]` its (faces, scores) from `_arc_strokes`:
        R = argmax_{R in radii} prior(R) prod_c sum_k exp(score_ck) N(log face_ck; log R, radius_within) / face_ck
    prior: `_radius_prior_cells`. Each corner then takes its best stroke at R (ties: the smaller face). Without
    `radius_within`: R is NaN and each corner takes its best-scoring stroke."""
    if model.radius_within is None:
        return math.nan, {c: float(f[np.flatnonzero(sc == sc.max())].min()) for c, (f, sc) in strokes.items()}
    lr = np.log(radii)
    total = _radius_prior_cells(model, radii, L)

    def page_term(f, r_log):
        return norm.logpdf(np.log(f)[None, :], r_log[:, None], model.radius_within) - np.log(f)[None, :]
    for f, sc in strokes.values():
        for k in range(0, len(radii), _R_CHUNK):
            total[k:k + _R_CHUNK] += logsumexp(sc[None, :] + page_term(f, lr[k:k + _R_CHUNK]), axis=1)
    R = float(radii[int(np.argmax(total))])
    out = {}
    for c, (f, sc) in strokes.items():
        t = sc + page_term(f, np.array([math.log(R)]))[0]
        out[c] = float(f[np.flatnonzero(t == t.max())].min())
    return R, out


def _peak_logpdf(family: Family) -> float:
    """The family's log density at its highest mode: mean-shift from each component's mean until the position
    repeats, the highest kept."""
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


# typed: beyond _SIZE_Z sd of every component the fitted sizes' likelihood is under eps of its peak
_SIZE_Z = math.sqrt(2.0 * math.log(1.0 / np.finfo(np.float64).eps))
# typed: cells per size, over (0, 1) and over the likelihood window; doubling moves the factor under 2e-5 nats on the
# training box sizes
_SIZE_CELLS = 256


def _size_factor(prior: Predictive, fitted: Family, sizes, L: float) -> float:
    """log Occam factor (<= 0, unit-free) of a box's fitted depths `sizes` (px) on a page of long side `L`:
        log int prior(u) L(s) / L(s_hat) du,   u_i = log(s_i / L),   s_hat_i - s_i ~ `fitted`
    prior: a density of log shares (`box_depth`); L(s_hat): the likelihood's peak (`_peak_logpdf` per size).

    Integrated per size on the prior's Student-t marginal CDF v = F(u) (du = dv / f(u)): `_SIZE_CELLS` even cells over
    (0, 1), the end cells halved toward 0 and 1 to float resolution, plus `_SIZE_CELLS` over the likelihood's window
    (`_SIZE_Z`); midpoint rule."""
    s_hat = np.asarray(sizes, np.float64)
    peak = _peak_logpdf(fitted)
    mean = np.asarray(prior.mean, np.float64)
    scale = np.sqrt(np.diag(np.asarray(prior.cov, np.float64)))
    e_lo = min(m - _SIZE_Z * sd for m, sd in zip(fitted.means, fitted.sds))
    e_hi = max(m + _SIZE_Z * sd for m, sd in zip(fitted.means, fitted.sds))
    halvings = int(np.log2(1.0 / (np.finfo(np.float64).eps * _SIZE_CELLS)))
    axes = []
    for k, sh in enumerate(s_hat):
        marg = student_t(prior.df, mean[k], scale[k])
        win = [marg.cdf(math.log(x / L)) if x > 0 else 0.0 for x in (sh - e_hi, sh - e_lo)]
        tail = np.exp2(-np.arange(1.0, halvings + 1)) / _SIZE_CELLS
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
    """A corner's log likelihoods: `square` with no corner shape; `box` (with the snapped box, plus its size factor;
    CornerBox), None when not offered; `fillet` at each radius of `radii` (px), None when not offered. `sc` its scorer
    (None: no piece); `cover` its `_cover_lr`; `strokes` its `strokes` (None: no fillet offered, or no stroke)."""

    square: float
    box: tuple[float, CornerBox] | None
    fillet: np.ndarray | None
    sc: _Scorer | None
    cover: float = 0.0
    strokes: tuple[np.ndarray, ...] | None = None


def _can_fillet(frame: Frame, corner, model: BorderModel) -> bool:
    """Whether a fillet is offered: both sides framed and the fillet numbers measured."""
    return (frame.framed(corner[0]) and frame.framed(corner[1]) and model.corner_counts.get("fillet", 0) > 0
            and None not in (model.point_arc, model.fit_arc, model.radius))


def _evidence(corner, frame: Frame, fit: RectFit, points: np.ndarray, lines, model: BorderModel, shape,
              lab: np.ndarray, radii: np.ndarray, lum: np.ndarray, p_read: np.ndarray,
              ink_px: tuple[np.ndarray, np.ndarray] | None = None) -> _CornerEvidence:
    """The corner's `_CornerEvidence`. The snapped `frame` places the corner, its piece and the printed edges; points
    are scored about `fit.rect`'s sides, since scoring about the snapped sides would charge each side's one offset
    (`fit_side`) again at every point."""
    h, w = int(shape[0]), int(shape[1])
    geom = _Geom(frame, fit.rect.phi, (h, w))
    can_fillet = _can_fillet(frame, corner, model)
    cover, arcs = 0.0, None
    if can_fillet:
        arcs = strokes(geom, corner, fit.rect, lum, p_read, ink_px)
        cover = _cover_lr(None if arcs is None else arc_cover(arcs[0], arcs[2], model.radius, max(geom.extent())),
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
    sc = _Scorer({s: geom.e(s, bx, by)[0] - fit.rect.beta[s] for s in SIDES}, corner, fit, model, (h, w), perimeter)
    square = sc.loglik(np.full(len(bx), np.inf), None, perimeter)
    box = None
    if model.corner_counts.get("box", 0) > 0 and None not in (model.point_box, model.fit_box, model.box_depth):
        got = _box(geom, corner, piece, lines, model)
        if got is not None:
            bxs, d1, d2 = got
            ea, eb = sc.a - d1, sc.b - d2
            # signed distance to the box's two inner edges, + on the map side
            d_box = np.where((ea >= 0) & (eb >= 0), np.hypot(ea, eb), np.maximum(ea, eb))
            size = _size_factor(model.box_depth, model.fit_box, [d1, d2], float(max(h, w)))
            box = (sc.loglik(d_box, model.point_box, perimeter) + size, bxs)
    fillet = sc.fillet_loglik(radii) if can_fillet else None
    return _CornerEvidence(square, box, fillet, sc, cover, arcs)


def _log1mexp(x: np.ndarray) -> np.ndarray:
    """log(1 - exp(x)) for x <= 0, Maechler's split at -log 2."""
    x = np.asarray(x, np.float64)
    out = np.empty(x.shape)
    near = x > -math.log(2.0)
    with np.errstate(divide="ignore"):
        out[near] = np.log(-np.expm1(x[near]))
        far = ~near
        out[far] = np.log1p(-np.exp(x[far]))
    return out


def _unit_cells(radii: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log of each radius' unit cell ends, r - 1/2 and r + 1/2 (px)."""
    r = np.asarray(radii, np.float64)
    return np.log(r - 0.5), np.log(r + 0.5)


def _unit_edges(radii: np.ndarray) -> np.ndarray:
    """log of a unit grid of radii's cell edges: r - 1/2 for each, then the last r + 1/2."""
    r = np.asarray(radii, np.float64)
    return np.log(np.r_[r - 0.5, r[-1:] + 0.5])


def _lognormal_cells(edges: np.ndarray, centre: np.ndarray, within: float) -> np.ndarray:
    """log mass of N(centre_i, `within`) over each cell [edges_j, edges_j+1] (log px), shape (centres, cells).

    From each edge's tail log Phi(-|z|): below the centre the difference of lower tails, above it of upper tails, across
    it 1 less both, so no tail loses precision."""
    z = (edges[None, :] - np.asarray(centre, np.float64)[:, None]) / within
    g = log_ndtr(-np.abs(z))
    gl, gh = g[:, :-1], g[:, 1:]
    zl, zh = z[:, :-1], z[:, 1:]
    low = zh <= 0
    across = (zl <= 0) & ~low
    d = np.where(low, gl - gh, gh - gl)
    d[across] = -math.inf  # replaced below
    out = np.where(low, gh, gl) + _log1mexp(d)
    out[across] = _log1mexp(np.logaddexp(gl[across], gh[across]))
    return out


def _radius_prior_cells(model: BorderModel, R: np.ndarray, L: float) -> np.ndarray:
    """log mass of the page radius prior (`model.radius`, a Student-t of log(R / L)) over each unit cell
    [R - 1/2, R + 1/2] (px), -inf outside its support (`_k_range`, as the year grid drops it); cells above the centre
    use the upper tail, so neither tail loses precision."""
    lo, hi = _unit_cells(R)
    mu, sc, df = float(model.radius.mean[0]), math.sqrt(float(model.radius.cov[0][0])), float(model.radius.df)
    zl, zh = (lo - math.log(L) - mu) / sc, (hi - math.log(L) - mu) / sc
    up = zl > 0
    k_lo, k_hi = _k_range(L, model)
    with np.errstate(divide="ignore"):
        out = np.log(np.where(up, stdtr(df, -zl) - stdtr(df, -zh), stdtr(df, zh) - stdtr(df, zl)))
    return np.where((R >= k_lo) & (R <= k_hi), out, -np.inf)


def _corner_given_radius(ll: np.ndarray, radii: np.ndarray, within: float | None,
                         at: np.ndarray | None = None) -> np.ndarray:
    """log fillet likelihood of a corner at each page radius R in `radii` (or in `at`, px), its own radius r integrated
    out over `radii`:
        log sum_r exp(ll(r)) P(log r in r's unit cell | N(log R, within))    (`_lognormal_cells`)
    `ll`: one row per corner. `within` None: `ll` as given (`at` must then be None)."""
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
    for k in range(0, len(la), step):
        z = _lognormal_cells(edges, la[k:k + step], within)
        for i, li in enumerate(rows):
            out[i, k:k + step] = _logsumexp_rows(li + z)
    return out.reshape(ll.shape[:-1] + (len(la),))


def _logsumexp_rows(t: np.ndarray) -> np.ndarray:
    """`scipy.special.logsumexp(t, axis=1)` of 2-d `t`, to the last bit, overwriting `t` (without scipy's per-call
    overhead)."""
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
    """(log p_box, log(1 - p_box), log P(rounded), log P(square)): p_box the labelled corners' share of boxes
    (`corner_counts`); the style prior the training pages' shares (`page_counts`; no rounded page without a measured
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
    """Per corner log(p_box B_c), B_c its box evidence (-inf when no box is offered)."""
    return {c: log_box + (e.box[0] if e.box is not None else -math.inf) for c, e in ev.items()}


def _square_terms(ev: dict, b: dict, log_rest: float) -> dict:
    """Per corner log(p_box B_c + (1 - p_box) S_c): its evidence on a square page."""
    return {c: np.logaddexp(b[c], log_rest + e.square) for c, e in ev.items()}


def _box_share_square(ev: dict, b: dict, s_terms: dict, log_rest: float) -> dict:
    """Per corner (P(box | square page), P(no box | square page)), each its own term less the total (not 1 less the
    other, which rounding can take to 0 or below)."""
    return {c: ((math.exp(b[c] - s_terms[c]), math.exp(log_rest + e.square - s_terms[c])) if s_terms[c] > -math.inf
                else (0.0, 1.0)) for c, e in ev.items()}


def _box_share_rounded(post: np.ndarray, b: dict, f_terms: dict, held: np.ndarray | None = None) -> dict:
    """Per corner (P(box | rounded page), P(no box | rounded page)): at each radius from its terms (`b`, `f_terms`),
    averaged over the radius posterior `post`, renormalised over the radii the page holds (`held`; None: all) where
    the corner's terms are finite."""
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
    """Per fillet corner its likelihood at each page radius in `radii`, or in `at` (px) (`_corner_given_radius`).
    Without `radius_within`, at `at`: its points' likelihood there (`_Scorer.fillet_loglik`; no points: 0)."""
    fil = [c for c, e in ev.items() if e.fillet is not None]
    if not fil:
        return {}
    if at is not None and model.radius_within is None:
        return {c: (ev[c].sc.fillet_loglik(at) if ev[c].sc is not None else np.zeros(len(at))) for c in fil}
    return dict(zip(fil, _corner_given_radius(np.stack([ev[c].fillet for c in fil]), radii, model.radius_within,
                                              at)))


def _no_box_terms(ev: dict, given: dict, log_rest: float, n: int) -> dict:
    """Per corner log((1 - p_box) F_c(R)) at `n` page radii, F_c(R) = `given` times its `cover` ratio; a corner with no
    fillet offered: S_c."""
    return {c: (log_rest + e.cover + given[c] if e.fillet is not None else np.full(n, log_rest + e.square))
            for c, e in ev.items()}


def _rounded_terms(b: dict, f_terms: dict) -> dict:
    """Per corner log(p_box B_c + (1 - p_box) F_c(R)): its box term and its no-box term (`_no_box_terms`)."""
    return {c: np.logaddexp(b[c], f_terms[c]) for c in b}


def _style_post(e_round: float, e_sq: float) -> tuple[float, float]:
    """(log P(rounded | data), log P(square | data)) from the styles' log evidence, each its own less their sum (not 1
    less the other); a style at -inf gets -inf and the other 0."""
    if e_round == -math.inf:
        return -math.inf, 0.0
    if e_sq == -math.inf:
        return 0.0, -math.inf
    top = float(np.logaddexp(e_round, e_sq))
    return e_round - top, e_sq - top


def _kinds(ev: dict, style: tuple[float, float], round_share: dict, sq_share: dict) -> dict:
    """Per corner (P(square), P(box), P(fillet)) from `style` (`_style_post`) and each style's box shares
    (`_box_share_rounded`, `_box_share_square`). No box is a fillet on a rounded page (a square where no fillet is
    offered) and a square on a square page. Each kind its own sum, normalised over the three."""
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
    """(P(rounded | page), radius posterior over `radii` or None, per corner (P(square), P(box), P(fillet))) from the
    corners' `_CornerEvidence`:
        square page:  log P(square) + sum_c log(p_box B_c + (1 - p_box) S_c)
        rounded page: log P(rounded) + log sum_R prior(R) prod_c (p_box B_c + (1 - p_box) F_c(R))
    S_c, B_c: square and box evidence; F_c(R): fillet likelihood at page radius R (`_corner_given_radius`) times the
    cover ratio (S_c where no fillet is offered); prior(R): `_radius_prior_cells`; P(style), p_box: `_style_logs`."""
    log_box, log_rest, log_round, log_sq = _style_logs(model)
    b = _box_logs(ev, log_box)
    s_terms = _square_terms(ev, b, log_rest)
    e_sq = log_sq + sum(s_terms.values())
    p_box_sq = _box_share_square(ev, b, s_terms, log_rest)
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
    """The integers k (float64) of the year grid u_k = log(k / L_max): k >= 1, k <= L_max, and within the radius
    prior's support (each tail beyond holds under `_EPS`). Empty without a measured radius."""
    if model.radius is None:
        return np.zeros(0)
    k_lo, k_hi = _k_range(L_max, model)
    return np.arange(k_lo, max(k_lo, k_hi + 1), dtype=np.float64)


def _k_range(L: float, model: BorderModel) -> tuple[int, int]:
    """(lowest, highest) integer radius (px) on long side `L` within the radius prior's support: k >= 1, k <= L, each
    tail beyond holding under `_EPS`."""
    mu, sc = float(model.radius.mean[0]), math.sqrt(float(model.radius.cov[0][0]))
    zt = -float(stdtrit(model.radius.df, _EPS))
    return max(1, math.ceil(math.exp(mu - zt * sc) * L)), math.floor(math.exp(min(mu + zt * sc, 0.0)) * L)


def u_grid(L_max: float, model: BorderModel) -> np.ndarray:
    """The year's grid of u = log(R / L), the radius as a log share of a frame's long side L: u_k = log(k) - log(L_max)
    for k in `_grid_k`, `L_max` the grid's reference (the year's largest page side); empty without a measured radius.

    One point per px of radius on a frame L_max long, finer on smaller ones. Each point stands for k's unit cell,
    weighed by the radius prior's mass there, so a one-sheet year sums the page alone's terms (`_page_decision`) to
    the bit."""
    return np.log(_grid_k(L_max, model)) - math.log(L_max)


@dataclass
class PageCorners:
    """A page's corner evidence for its year (`corner_evidence`), neither style prior nor radius prior added.

    ev: per corner `_CornerEvidence`; L: the frame's long side (px); e_sq: square-page log evidence,
    sum_c log(p_box B_c + (1 - p_box) S_c); joint_u: rounded-page log evidence on grid `u`,
    sum_c log(p_box B_c + (1 - p_box) F_c(R)) at R = k L / L_max, -inf where R is outside [1, r_max]; f_terms: per
    corner the no-box term of joint_u; radii: the page's unit grid of R (px); L_max: the grid's reference; p_box_sq:
    per corner (P(box | square page), P(no box | square page)); frame: a copy of the snapped frame the evidence was computed on (None if not given)."""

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
    """The year's corner style and radius (`year_corners`): `log_round`, `log_square` the styles' log posteriors
    (`_style_post`); `post_u` the posterior over grid `u` given rounded, each point's cell mass, summing to 1 (None:
    no page, or no rounded page possible); `L_max` the grid's long side."""

    log_round: float
    log_square: float
    post_u: np.ndarray | None
    u: np.ndarray | None = None
    L_max: float | None = None

    @property
    def p_round(self) -> float:
        return math.exp(self.log_round)


def _page_R(page: PageCorners, k: np.ndarray) -> np.ndarray:
    """The page's radius (px) at grid points k, R = k L / L_max, computed from k so R is an exact integer when
    L = L_max."""
    return k * page.L / page.L_max


def _on_page(page: PageCorners, k: np.ndarray) -> np.ndarray:
    """Grid points whose radius lies in the page's [1, r_max] (`radii`)."""
    R = _page_R(page, k)
    return (R >= page.radii[0]) & (R <= page.radii[-1])


def _page_corners(ev: dict, radii: np.ndarray, L: float, model: BorderModel, L_max: float) -> PageCorners:
    """The page's `PageCorners` from its corners' evidence, on the grid `u_grid(L_max)`."""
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
    """(per corner `_CornerEvidence`, the page's unit grid of radii [1, r_max] px, the frame's long side L, px)."""
    h, w = int(shape[0]), int(shape[1])
    lab = _labels(net_out, frame, shape)
    geom = _Geom(frame, fit.rect.phi, (h, w))
    width, height = geom.extent()
    r_max = int(math.floor(min(width, height)))
    radii = np.arange(1, max(r_max, 1) + 1, dtype=np.float64)
    ink_px = _ink_px(lum) if any(_can_fillet(frame, c, model) for c in CORNERS) else None
    ev = {c: _evidence(c, frame, fit, points, lines, model, (h, w), lab, radii, lum, p_read, ink_px) for c in CORNERS}
    return ev, radii, float(max(width, height))


def corner_evidence(frame: Frame, fit: RectFit, net_out: np.ndarray, points: np.ndarray, lum: np.ndarray,
                    p_read: np.ndarray, lines: list[RuleLine], model: BorderModel, shape: tuple[int, int],
                    L_max: float | None = None) -> PageCorners:
    """The page's `PageCorners` on the year grid `u_grid(L_max)` (`L_max` None: the frame's long side); arguments as
    `decide_corners`'s."""
    ev, radii, L = _page_evidence(frame, fit, net_out, points, lum, p_read, lines, model, shape)
    page = _page_corners(ev, radii, L, model, L if L_max is None else float(L_max))
    page.frame = copy.deepcopy(frame)
    return page


def year_corners(pages: list[PageCorners], model: BorderModel) -> YearCorners:
    """One corner style and radius for the year from the pages in it (chosen by the caller):
        square:  log P(square) + sum_pages e_sq
        rounded: log P(rounded) + log sum_k prior_k prod_pages exp(joint_u)
    prior_k: `_radius_prior_cells` over k's unit cell on the largest page, summed over the grid points every page holds
    (`_on_page`). Pages on different grids: ValueError. No page: the style prior alone."""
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
    """Each corner's `CornerChoice` from its kinds' probabilities (ties: `KINDS` order).

    A fillet's radius is its chosen arc stroke's face (`_arc_strokes`, `_page_arcs`); with no stroke, its likeliest
    radius about `R_page` (px, the radius posterior's mode), or `R_page` itself without `radius_within`."""
    out = {}
    for c in CORNERS:
        probs = np.array(kinds[c])
        k = int(np.argmax(probs))
        kind = KINDS[k]
        rest = np.delete(probs, k)
        log_odds = float(math.log(probs[k]) - math.log(rest.max())) if rest.max() > 0 else None
        out[c] = (kind, float(probs[k]), log_odds, ev[c].box[1] if kind == "box" else None)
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
            elif model.radius_within is None:
                radius = R_page
            else:
                cells = _lognormal_cells(_unit_edges(radii), np.array([math.log(R_page)]), model.radius_within)[0]
                radius = float(radii[int(np.argmax(ev[c].fillet + cells))])
        choices[c] = CornerChoice(c, kind, cert, log_odds, bxs, float(radius))
    return choices


def _decide_page(page: PageCorners, year: YearCorners, model: BorderModel) -> dict[tuple[str, str], CornerChoice]:
    """The page's corners given its year: the year's style probability and radius posterior (`post_u`) replace the
    page's own for the box shares and `R_page`; each corner's evidence, box and printed arcs stay the page's own."""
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
    kinds = _kinds(ev, (year.log_round, year.log_square), round_share, page.p_box_sq)
    return _choices(ev, page.radii, kinds, R_page, model, page.L)


def _year_radius(page: PageCorners, year: YearCorners, model: BorderModel) -> float:
    """The page radius (px) at the year posterior's mode, R = k L / L_max (`_page_R`)."""
    k = _grid_k(year.L_max, model)
    return float(k[int(np.argmax(year.post_u))] * page.L / page.L_max)


def decide_corners(frame: Frame, fit: RectFit, net_out: np.ndarray, points: np.ndarray, lum: np.ndarray,
                   p_read: np.ndarray, lines: list[RuleLine], model: BorderModel, shape: tuple[int, int],
                   year: YearCorners | None = None,
                   page: PageCorners | None = None) -> dict[tuple[str, str], CornerChoice]:
    """The four corners of the snapped `frame`, decided together.

    fit: the rectangle EM's fit; net_out: the network's outside (p1 + p2 > p0); points: the network's border points;
    p_read: the learned chances (`learned.apply`) arc readings come from; lines: rule lines in `fit.rect`'s frame
    (`snap.rule_lines`); model: the measured numbers. With `year` (`year_corners`), decided on the year's style and
    radius with `page` its `corner_evidence` (`_decide_page`); else alone (`_page_decision`), on `page`'s evidence if
    given, else computed here."""
    if year is not None:
        return _decide_page(page, year, model)
    if page is not None:
        ev, radii, L = page.ev, page.radii, page.L
    else:
        ev, radii, L = _page_evidence(frame, fit, net_out, points, lum, p_read, lines, model, shape)
    _, post_R, kinds = _page_decision(ev, radii, model, L)
    R_page = None if post_R is None else float(radii[int(np.argmax(post_R))])
    return _choices(ev, radii, kinds, R_page, model, L)
