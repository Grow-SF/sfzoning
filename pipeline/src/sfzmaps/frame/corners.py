"""Each corner of the snapped frame: square, a legend box, or a fillet (design spec section 4).

The frame of a map is one rectangle whose corners are square, filleted, or occasionally cut by a legend box (owner,
2026-12-03). For each corner of the snapped frame, the **corner piece** is the network's outside region inside the
frame (4-connected) that holds the frame's corner px. With no piece the corner is square. With a piece, the network's
border points next to it are scored under each kind of corner the page offers, from measured numbers only:

    log prior + log size + sum_b w log(pi_on f(d_b) / perimeter + pi_else / (h w))

with the prior the labelled corners' share of that kind; the size term each size integrated out (`_size_term`): its
measured density in px (box depths, fillet radii: log shares of the page's long side) times the width it is known to,
the measured spread of the fitted size about the true one (`fit_box`, `fit_arc`; sqrt(2 pi) sd for one Gaussian), so
each size adds a probability and a box's two sizes, a fillet's one and the square's none compare in any unit;
`pi_on` and `pi_else` the page's own shares of border points on the outline and elsewhere (the rectangle EM's); `d_b`
a point's inward distance to the kind's outline (the nearer of the rectangle's four sides and the kind's shape, the
box's two inner edges or the arc); `f` the measured spread of border points about a side (`point_side`) or about the
corner shape (`point_box`, `point_arc`); and each point weighted 1 / patch px (one network patch is one independent
reading). The posterior over the kinds offered is kept as the corner's certainty.

- **legend box**: the box fitted to the piece by region (+1 on piece px, -1 on the frame's other px), then each of its
  two inner edges snapped to a printed rule as a side is (`snap.snap_edge` with the measured box-edge spread; no page
  edge: a box edge is a printed rule), so between close rules the one nearer the map wins (label rule 3). Offered
  only when both edges land on a rule inward of the corner's sides: a box edge never lies on blank paper.
- **fillet**: offered only between two framed sides (every labelled arc is). The radius is the inner face of the
  printed arc ink nearest the map (label rule 2): each stroke of ink in the corner (one connected piece, pooled across
  every radius it covers, as rule pieces on one line pool) is a candidate, scored as a side's rule is: the share of
  the arc's angular span it covers, the measured spread of the radius the border points give (`_fit_radius`, the
  fillet hypothesis's own likelihood) about the stroke's face, both in the fitted rectangle's frame as `fit_arc` was
  measured, and the chance that the strokes it would keep between itself and the map are map.

The border points are scored about the fitted rectangle's sides (the border's own), each kind's shape placed on them
at its snapped size; the snapped frame places the corner, its piece and the printed edges (see `_decide`).

No typed threshold, window, bound or price (owner rule: probabilities with measured spreads; the old `ARC_MAX`,
`NOTCH_*`, `lam_notch` and `beta` are gone).

Coordinates are the fitted rectangle's (`Canvas.page(rect.phi, h, w)`, as `snap`'s rule lines): for each side its
inward coordinate `e` and along coordinate (`geometry.e_along`), and a px's inward distance from a framed side is
e less the side's line (`Lines.bound`, tilt and bow included); from a page-edge side it is the distance in from the
page's own edge along the same inward direction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.special import logsumexp

from sfzmaps.frame import layout, rules
from sfzmaps.frame.border import RectFit
from sfzmaps.frame.geometry import CORNERS, SIDES, Canvas, CornerBox, Frame, Lines, e_along
from sfzmaps.frame.snap import INWARD, RuleLine, snap_edge
from sfzmaps.frame.spreads import BorderModel, Family

KINDS = ("square", "box", "fillet")  # the order ties go in
_FOUR = ndi.generate_binary_structure(2, 1)
_R_CHUNK = 256  # computational: radii scored at a time when fitting a fillet to the border points (memory only)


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
    lab, _ = ndi.label(np.asarray(net_out, bool) & frame.mask(tuple(shape)), structure=_FOUR)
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
    - `reading`: the ink-weighted mean of the network's `out` (p1 + p2) over the stroke's px."""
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
        total = sum(model.corner_counts.values())
        self.prior = {k: (math.log(model.corner_counts.get(k, 0) / total) if model.corner_counts.get(k, 0) > 0
                          else None) for k in KINDS}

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
        perimeter shortened by the arc), every point of the piece (computational: radii in chunks of `_R_CHUNK`)."""
        R = np.atleast_1d(np.asarray(R, np.float64))
        ls = self.model.point_side.logpdf(self.side)
        out = np.empty(len(R))
        for k in range(0, len(R), _R_CHUNK):
            r = R[k:k + _R_CHUNK]
            d_arc = _fillet_distance(self.a, self.b, r)
            on = d_arc < self.side[:, None]
            lf = np.broadcast_to(ls[:, None], on.shape).copy()
            lf[on] = self.model.point_arc.logpdf(d_arc[on])
            per = self.perimeter + (np.pi / 2 - 2.0) * r
            out[k:k + len(r)] = self.weight * np.logaddexp(self.log_on + lf - np.log(per), self.log_else).sum(axis=0)
        return out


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


def _box(geom: _Geom, corner, piece: np.ndarray, lines: list[RuleLine], model: BorderModel):
    """(CornerBox, depth across s1, depth across s2) of the corner's legend box, or None when either fitted edge has
    no rule to snap to or lands at or outward of its side."""
    s1, s2 = corner
    i1, i2 = INWARD[s1], INWARD[s2]
    ys, xs = np.nonzero(piece)
    u, v = geom.cv.uv(xs, ys)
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
    ch1 = snap_edge(fitted1, i1, span1, lines, True, model.fit_box, None, model.edge_share)
    ch2 = snap_edge(fitted2, i2, span2, lines, False, model.fit_box, None, model.edge_share)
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


def _fillet(geom: _Geom, corner, sc: _Scorer, rect, lum: np.ndarray, p_net: np.ndarray, model: BorderModel):
    """The fillet's radius about the snapped sides (the inner face of the chosen arc ink), or None when the corner's
    arc holds no edge. The strokes are scored in ONE frame, the fitted rectangle's (`rect`): the radius the border
    points give (`_fit_radius`) less each stroke's face measured from the fitted sides, as `fit_arc` was measured
    (a stroke's face from the snapped sides would charge each side's snapped offset again)."""
    s1, s2 = corner
    i1, i2 = INWARD[s1], INWARD[s2]
    width, height = geom.extent()
    r_max = int(math.floor(min(width, height)))
    if r_max < 1:
        return None
    r_fit = _fit_radius(sc, r_max)
    # the printed arcs: the strokes of ink in the corner's square up to the shorter side, each px's fillet radius and
    # angle measured from the snapped sides (the printed lines)
    uc, vc = geom.corner_uv(corner)
    y0, y1, x0, x1 = geom.window((uc, uc + i2 * (r_max + 1)), (vc, vc + i1 * (r_max + 1)), geom.pad(corner))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    a, b = geom.dist(s1, xx, yy), geom.dist(s2, xx, yy)
    ok = (a >= 0) & (b >= 0)
    rho = _stroke_rho(a, b)
    rho_f = _stroke_rho(geom.e(s1, xx, yy)[0] - rect.beta[s1], geom.e(s2, xx, yy)[0] - rect.beta[s2])
    ink = 1.0 - np.asarray(lum[y0:y1, x0:x1], np.float64)
    stroke = ok & (ink > rules.INK) & (rho < r_max + 1)
    n, lab = cv2.connectedComponents(stroke.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    iy, ix = np.nonzero(stroke)
    px, py = ix + x0, iy + y0
    corner_angles = np.column_stack([
        _angle(np.maximum(geom.dist(s1, px + dx, py + dy), 0.0), np.maximum(geom.dist(s2, px + dx, py + dy), 0.0))
        for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)])
    # the next px outward along each px's ray from the corner: the 8-neighbour nearest the ray's direction, from the
    # inward normals of the two sides on the page
    cx, cy = int(np.clip(round((x0 + x1) / 2), 0, geom.w - 1)), int(np.clip(round((y0 + y1) / 2), 0, geom.h - 1))
    normal = [np.array([float(geom.dist(s, cx + 1, cy) - geom.dist(s, cx, cy)),
                        float(geom.dist(s, cx, cy + 1) - geom.dist(s, cx, cy))]) for s in corner]
    d = a[iy, ix, None] * normal[0] + b[iy, ix, None] * normal[1]
    big = np.maximum(np.abs(d).max(axis=1, keepdims=True), np.finfo(float).tiny)
    step = np.rint(d / big).astype(np.int64)
    ny, nx = iy + step[:, 1], ix + step[:, 0]
    inside = (ny >= 0) & (ny < y1 - y0) & (nx >= 0) & (nx < x1 - x0)
    rho_next, rho_next_f = np.full(len(iy), np.nan), np.full(len(iy), np.nan)
    q = inside.copy()
    q[inside] = (~stroke[ny[inside], nx[inside]] & np.isfinite(rho[ny[inside], nx[inside]])
                 & np.isfinite(rho_f[ny[inside], nx[inside]]))
    rho_next[q], rho_next_f[q] = rho[ny[q], nx[q]], rho_f[ny[q], nx[q]]
    rho_next_f[~np.isfinite(rho_f[iy, ix])] = np.nan
    out = np.asarray(p_net[1, y0:y1, x0:x1], np.float64) + np.asarray(p_net[2, y0:y1, x0:x1], np.float64)
    lo_ang, hi_ang = corner_angles.min(axis=1), corner_angles.max(axis=1)
    face, cov, reading = arc_strokes(lab[iy, ix] - 1, lo_ang, hi_ang, rho[iy, ix], rho_next, ink[iy, ix],
                                     out[iy, ix])
    # the same px in the fitted rectangle's frame (a px outward of a fitted side has no radius there)
    face_f = arc_strokes(lab[iy, ix] - 1, lo_ang, hi_ang, rho_f[iy, ix], rho_next_f, ink[iy, ix], out[iy, ix])[0]
    cand = np.flatnonzero(np.isfinite(face) & np.isfinite(face_f) & (cov > 0))
    if len(cand) == 0:
        return None
    face, face_f, cov, reading = face[cand], face_f[cand], cov[cand], reading[cand]
    # the chance that the strokes nearer the map than a candidate (a larger face) are map: prod (1 - cov r)
    cr = cov * reading
    with np.errstate(divide="ignore"):
        keep = np.where(cr < 1, np.log1p(-np.minimum(cr, 1.0)), -np.inf)
    order = np.argsort(face_f, kind="stable")
    suffix = np.r_[np.cumsum(keep[order][::-1])[::-1], 0.0]
    beyond = suffix[np.searchsorted(face_f[order], face_f, side="right")]
    with np.errstate(divide="ignore"):
        score = np.log(cov) + model.fit_arc.logpdf(r_fit - face_f) + beyond
    best = np.flatnonzero(score == score.max())
    return float(face[best[np.argmin(face_f[best])]])  # ties: the smaller radius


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


def _size_term(prior: Family, fitted: Family, sizes, L: float) -> float:
    """The log of a kind's sizes integrated out: per size, its prior density in px at the snapped size (`prior`'s
    density of log(size / L), less log(size) for the change of variable to px) times the width the size is known to
    (the Occam factor: the fitted size's measured spread about the true one, `fitted`, as 1 / its peak density,
    sqrt(2 pi) sd for one Gaussian), summed over the sizes. Each factor is a probability (px^-1 times px), so a box's
    two sizes, a fillet's one and the square's none compare whatever unit the sizes are measured in, as the label's
    kinds compare (`measure._evidence`: the uniform prior's density times the likelihood's width)."""
    s = np.asarray(sizes, np.float64)
    return float((prior.logpdf(np.log(s / L)) - np.log(s)).sum()) - len(s) * _peak_logpdf(fitted)


def _decide(corner, frame: Frame, fit: RectFit, points: np.ndarray, lum, p_net, lines, model: BorderModel, shape,
            lab: np.ndarray) -> CornerChoice:
    h, w = int(shape[0]), int(shape[1])
    geom = _Geom(frame, fit.rect.phi, (h, w))
    piece = _piece(lab, geom, corner)
    square = CornerChoice(corner, "square", 1.0, None, None, 0.0)
    if piece is None:
        return square
    s1, s2 = corner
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
    # sides), each kind's shape placed on them at its snapped size: a side's offset from its printed line is one
    # number shared by all its points (`fit_side` describes it), so scoring the points about the snapped sides would
    # charge that shared offset again at every point, correlated evidence multiplied as if independent (coordinator
    # ruling, 2026-12-03, replacing the decision half of plan Ruling D; Task 5 measures the corner families about the
    # fitted rectangle too). The snapped frame still places the corner, the piece and the box's and arc's printed
    # edges.
    sc = _Scorer({s: geom.e(s, bx, by)[0] - fit.rect.beta[s] for s in SIDES}, corner, fit, model, (h, w), perimeter)
    L = float(max(h, w))
    hyps = []  # (kind, score, box, radius)
    if sc.prior["square"] is not None and model.point_side is not None:
        hyps.append(("square", sc.prior["square"] + sc.loglik(np.full(len(bx), np.inf), None, perimeter), None, 0.0))
    if sc.prior["box"] is not None and None not in (model.point_box, model.fit_box, model.box_depth):
        got = _box(geom, corner, piece, lines, model)
        if got is not None:
            bxs, d1, d2 = got
            ea, eb = sc.a - d1, sc.b - d2
            # signed distance to the box's two inner edges (at the snapped depths), + on the map side
            d_box = np.where((ea >= 0) & (eb >= 0), np.hypot(ea, eb), np.maximum(ea, eb))
            size = _size_term(model.box_depth, model.fit_box, [d1, d2], L)
            hyps.append(("box", sc.prior["box"] + size + sc.loglik(d_box, model.point_box, perimeter), bxs, 0.0))
    if (sc.prior["fillet"] is not None and frame.framed(s1) and frame.framed(s2)
            and None not in (model.point_arc, model.fit_arc, model.radius)):
        radius = _fillet(geom, corner, sc, fit.rect, lum, p_net, model)
        if radius is not None:
            per = perimeter + (math.pi / 2 - 2.0) * radius
            size = _size_term(model.radius, model.fit_arc, [radius], L)
            ll = sc.loglik(_fillet_distance(sc.a, sc.b, radius), model.point_arc, per)
            hyps.append(("fillet", sc.prior["fillet"] + size + ll, None, radius))
    if not hyps:
        return square
    scores = np.array([hp[1] for hp in hyps])
    best = int(np.argmax(scores))
    post = float(np.exp(scores[best] - logsumexp(scores)))
    log_odds = float(scores[best] - np.max(np.delete(scores, best))) if len(hyps) > 1 else None
    kind, _, bxs, radius = hyps[best]
    return CornerChoice(corner, kind, post, log_odds, bxs, float(radius))


def decide_corner(corner: tuple[str, str], frame: Frame, fit: RectFit, net_out: np.ndarray, points: np.ndarray,
                  lum: np.ndarray, p_net: np.ndarray, lines: list[RuleLine], model: BorderModel,
                  shape: tuple[int, int]) -> CornerChoice:
    """One corner of the snapped `frame` (see the module docstring): `fit` the rectangle EM's fit (its shares and
    coordinates), `net_out` the network's outside (p1 + p2 > p0), `points` the network's border points, `lines` the
    rule lines in `fit.rect`'s frame (`snap.rule_lines`), `model` the measured numbers."""
    return _decide(corner, frame, fit, points, lum, p_net, lines, model, shape, _labels(net_out, frame, shape))


def decide_corners(frame: Frame, fit: RectFit, net_out: np.ndarray, points: np.ndarray, lum: np.ndarray,
                   p_net: np.ndarray, lines: list[RuleLine], model: BorderModel,
                   shape: tuple[int, int]) -> dict[tuple[str, str], CornerChoice]:
    """`decide_corner` for all four corners (the components of the network's outside found once)."""
    lab = _labels(net_out, frame, shape)
    return {c: _decide(c, frame, fit, points, lum, p_net, lines, model, shape, lab) for c in CORNERS}
