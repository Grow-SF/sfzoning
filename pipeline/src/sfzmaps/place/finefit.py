"""The sheet warp's fit (`sheetwarp.probabilistic`) on a sheet placed by a given placement: what it reads of the sheet
and the fit's inputs with no control points.

* `PlacementTransform(base, page_shape)`: any placement (an object with `to_world` and `to_page`) with the methods
  of a `SheetTransform` the warp's fit calls (`to_world`, `to_pixel`, `grid_to_pixel`, `median_scale_ft_per_px`, and
  the linear part `_pm`, `_lin_inv` that `targets._crop` reads, taken from the placement at the page's centre);
* `PlacedSheet(series, name, base)`: what the warp reads of a sheet (`sheetwarp.sheet.Sheet`'s attributes), from the
  frame cut's page and kept paper and today's lots alone;
* `fine_inputs`: the fit's inputs with no control points, today's street width and a given stretch spread;
* `Corrected(base, correction)`: a placement followed by a correction (the warp's convention: page px p of the base
  -> p + u(p)).

Reads the frame cut (`inputs.erased_page`, `inputs.frame_cut`) and today's lots and street centre lines; never an
earlier placement of the sheet."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import cached_property

import cv2
import numpy as np
import shapely

from sfzmaps.place import inputs as place_inputs
from sfzmaps.place.inputs import erased_page, frame_cut
from sfzmaps.sheetwarp import probabilistic, targets
from sfzmaps.sheetwarp.probabilistic import ProbabilisticInputs
from sfzmaps.sheetwarp.targets import SidePoints, Targets
from sfzmaps.transform import Correction

log = logging.getLogger(__name__)

OUTLINE_STEP_PX = 4              # engineering: the kept paper's outline is traced on a page reduced 4 times: the
                                 # outline only clips the block sides (each point is also checked on the page itself)
SCALE_GRID_PX = 150              # engineering: as SheetTransform.median_scale_ft_per_px (its dense grid's step)
JACOBIAN_STEP_PX = 0.5           # engineering: the central difference of the linear part (a placement is smooth there)
INVERSE_STEPS = 60               # engineering: as SheetTransform's corrected to_world (damped fixed-point steps)
INVERSE_TOL_PX = 1e-4            # engineering: as SheetTransform's corrected to_world (converged below this)
THIN_MORE_LIKELY = 0.5           # measure-definition: the more likely of the two stroke groups
PRESIDIO_BLOCK = "1300"          # measure-definition: as sheetwarp.sheet.Sheet.area (the Presidio, block 1300)
PRESIDIO_MARGIN_FT = 8.0         # measure-definition: as sheetwarp.sheet.Sheet.area (and 8 ft round it)
INK_BELOW = 128                  # measure-definition: issue #69 (ink = page grey below 128)
# measured: M0 ink_noise_corr_len_ft (10.24 ft on 2000), rounded to 10 ft for the measure's definition, so
# neighbouring cuts are about independent
STATION_FT = 10.0
# engineering: today's block-side points half a station apart, so a station on a face has one within a quarter station
FACE_STEP_FT = STATION_FT / 2
SCALE_STEP_FT = 1.0              # engineering: the finite difference of the local scale (the placement is smooth there)


def _median_scale(to_world, shape: tuple[int, int], step: int = SCALE_GRID_PX) -> float:
    """the median world distance (ft) per page px between neighbouring points of a grid every `step` px over a page
    of `shape` (its last row and column included), as SheetTransform.median_scale_ft_per_px"""
    h, w = shape
    xs = np.array(sorted(set(range(0, w, step)) | {w - 1}), float)
    ys = np.array(sorted(set(range(0, h, step)) | {h - 1}), float)
    gx, gy = np.meshgrid(xs, ys)
    P = np.stack([gx, gy], -1)
    W = to_world(P.reshape(-1, 2)).reshape(P.shape)
    ratios = []
    for ax in (0, 1):
        dp = np.linalg.norm(np.diff(P, axis=ax), axis=2)
        dw = np.linalg.norm(np.diff(W, axis=ax), axis=2)
        ratios.append((dw / np.maximum(dp, 1e-9)).ravel())
    return float(np.median(np.concatenate(ratios)))


class PlacementTransform:
    """A placement as the sheet warp's fit reads a `SheetTransform`: world <-> page px, and the linear part at the
    page's centre (`_pm`, `_lin_inv`: page px per world ft) that `targets._crop` starts from."""

    def __init__(self, base, page_shape: tuple[int, int]):
        self.base = base
        self.page_shape = tuple(int(v) for v in page_shape)
        h, w = self.page_shape
        self._pm = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
        e = JACOBIAN_STEP_PX
        dx = (self.to_world(self._pm + [e, 0.0]) - self.to_world(self._pm - [e, 0.0]))[0] / (2 * e)
        dy = (self.to_world(self._pm + [0.0, e]) - self.to_world(self._pm - [0.0, e]))[0] / (2 * e)
        self._lin = np.stack([dx, dy], -1)            # d(world)/d(px)
        self._lin_inv = np.linalg.inv(self._lin)

    def _ensure_fit(self):
        """nothing to fit: the placement is given"""

    def to_world(self, px: np.ndarray) -> np.ndarray:
        return self.base.to_world(np.atleast_2d(np.asarray(px, float)))

    def to_pixel(self, w: np.ndarray) -> np.ndarray:
        return self.base.to_page(np.atleast_2d(np.asarray(w, float)))

    def grid_to_pixel(self, w: np.ndarray, page_shape: tuple[int, int], step: int = 32) -> np.ndarray:
        """to_pixel: the base places every point directly (no sampled grid is needed)"""
        return self.to_pixel(w)

    def median_scale_ft_per_px(self, shape: tuple[int, int], step: int = SCALE_GRID_PX) -> float:
        return _median_scale(self.to_world, shape, step)


def kept_paper_world(keep: np.ndarray, to_world) -> shapely.Geometry:
    """The kept paper (`keep`, the frame cut) as a world polygon: its outline and its holes (cut areas inside the
    map) traced on the page reduced OUTLINE_STEP_PX times, each vertex carried to the world by `to_world`, made
    valid."""
    h, w = keep.shape
    sw, sh = max(1, int(np.ceil(w / OUTLINE_STEP_PX))), max(1, int(np.ceil(h / OUTLINE_STEP_PX)))
    small = cv2.resize(keep.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) >= 0.5
    contours, hierarchy = cv2.findContours(small.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return shapely.Polygon()
    k = np.array([w / sw, h / sh])

    def ring(c):
        q = (c[:, 0, :].astype(float) + 0.5) * k - 0.5
        return to_world(q) if len(q) >= 3 else None

    polys = []
    for i, c in enumerate(contours):
        if hierarchy[0][i][3] != -1:                  # a hole: taken with its outline
            continue
        shell = ring(c)
        if shell is None:
            continue
        holes = []
        j = hierarchy[0][i][2]
        while j != -1:
            hole = ring(contours[j])
            if hole is not None:
                holes.append(hole)
            j = hierarchy[0][j][0]
        polys.append(shapely.make_valid(shapely.Polygon(shell, holes)))
    return shapely.union_all(polys) if polys else shapely.Polygon()


@dataclass
class PlacedSheet:
    """A sheet placed by `base`, with the attributes the warp's fit reads of a `sheetwarp.sheet.Sheet`: the frame
    cut's page, its ink (the warp's own rule, grey below 128, on kept paper only), the placement as a transform, the
    area it measures, the block lines' half width, today's lots and the scale."""
    series: str
    name: str
    base: object

    @cached_property
    def page(self) -> np.ndarray:
        return erased_page(self.series, self.name)

    @cached_property
    def keep(self) -> np.ndarray:
        return frame_cut(self.series, self.name)

    @cached_property
    def ink(self) -> np.ndarray:
        """the warp's rule (grey below 128), on kept paper only: a cut area carries no ink"""
        return (self.page < INK_BELOW) & self.keep

    @cached_property
    def transform(self) -> PlacementTransform:
        return PlacementTransform(self.base, self.page.shape)

    @cached_property
    def lots(self):
        return place_inputs._year_lots(self.series)

    @cached_property
    def ft_per_px(self) -> float:
        """the scan's scale under the placement: map feet per page px, the median over the page"""
        return float(self.transform.median_scale_ft_per_px(self.page.shape))

    @cached_property
    def block_line_half_width(self) -> float:
        """The widest half width the thin group explains: the stroke widths of the ink's centre line over the kept
        paper fitted as two groups (`probabilistic.stroke_width_groups`), the largest half width (below the heavy
        group's mean) whose chance of the thin group is at least one half, the more likely class.  (Half the thin
        group's mean width is no cut: a skeleton's half widths take few values (1, 1.41, 2, ...), most of a thin
        line's at or above that mean, and the warp keeps a centre only at or below the cut.)"""
        centres = targets.ink_centres(self.ink)
        if not len(centres.half_width):
            raise targets.NothingToFit(f"{self.series}/{self.name}: no ink on the kept paper")
        hw = centres.half_width
        share, _, heavy_width, _ = probabilistic.stroke_width_groups(2.0 * hw)
        thin = hw[(share >= THIN_MORE_LIKELY) & (2.0 * hw < heavy_width)]
        if not len(thin):
            raise targets.NothingToFit(f"{self.series}/{self.name}: no stroke the thin group explains")
        return float(thin.max())

    @cached_property
    def _kept_world(self):
        return kept_paper_world(self.keep, self.transform.to_world)

    def area(self, cuts: int = 2):
        """the kept paper carried to the world by the placement, less the Presidio (block 1300 and 8 ft round it),
        cut `cuts` times as `Sheet.area` does"""
        presidio = self.lots[self.lots["block_num"] == PRESIDIO_BLOCK].union_all().buffer(PRESIDIO_MARGIN_FT)
        area = self._kept_world
        for _ in range(cuts):
            area = area.difference(presidio)
        return area


def _unit_tangent(lines: np.ndarray, at: np.ndarray) -> np.ndarray:
    """each line's unit direction at `at` ft along it (a central difference of SCALE_STEP_FT, kept on the line)"""
    length = shapely.length(lines)
    a = shapely.get_coordinates(shapely.line_interpolate_point(lines, np.clip(at - SCALE_STEP_FT, 0, length)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(lines, np.clip(at + SCALE_STEP_FT, 0, length)))
    d = b - a
    n = np.hypot(d[:, 0], d[:, 1])
    return d / np.where(n > 0, n, np.nan)[:, None]


def street_width_px(sheet: PlacedSheet) -> float:
    """Today's street width on the page: per street segment of today's (`inputs.segments` over the sheet's area, its
    block-side points FACE_STEP_FT apart, each with its nearest segment) with points on both sides of its centre
    line, the median distance of each side's points from the line, summed; the median over the segments, over the
    sheet's ft/px."""
    segs = place_inputs.segments(sheet.series, sheet.area(cuts=1), FACE_STEP_FT)
    if not len(segs.face_pts):
        raise targets.NothingToFit(f"{sheet.series}/{sheet.name}: no block sides to measure the street width on")
    lines = segs.centre[segs.face_seg]
    on = shapely.get_coordinates(shapely.line_interpolate_point(lines, segs.order))
    tan = _unit_tangent(lines, segs.order)
    v = segs.face_pts - on
    cross = tan[:, 0] * v[:, 1] - tan[:, 1] * v[:, 0]
    d = np.hypot(v[:, 0], v[:, 1])
    ok = np.isfinite(cross) & np.isfinite(d)
    widths = []
    for m in np.unique(segs.face_seg[ok]):
        mine = ok & (segs.face_seg == m)
        left, right = d[mine & (cross > 0)], d[mine & (cross < 0)]
        if len(left) and len(right):
            widths.append(np.median(left) + np.median(right))
    if not widths:
        raise targets.NothingToFit(f"{sheet.series}/{sheet.name}: no street segment with block sides on both sides")
    return float(np.median(widths) / sheet.ft_per_px)


def fine_inputs(sheet: PlacedSheet, points: SidePoints, aim: Targets, stretch_spread: float) -> ProbabilisticInputs:
    """The fit's inputs on the crop of `aim`: every block-side point the placement puts on the crop and on kept
    paper, with its direction (one of 18); no control points; the street width (`street_width_px`); and the given
    stretch spread (`stretch_spread`: measured on today's corrections by the placement reference).  A similarity
    stretches nothing of its own, so the spread the correction is held to cannot come from the base placement."""
    x0, y0 = (int(v) for v in aim.origin)
    B, h, w = aim.maps.shape
    P = points.px - [x0, y0]
    dv = points.pb - points.pa
    pbin = np.round((np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) % 180) / 10.0).astype(int) % B
    ok = np.isfinite(P).all(1) & np.isfinite(dv).all(1) & (P[:, 0] >= 0) & (P[:, 0] < w) & (P[:, 1] >= 0) & (P[:, 1] < h)
    ok &= place_inputs.on_map(sheet.keep, points.px)
    street_px = street_width_px(sheet)
    tau_j = float(stretch_spread)
    log.info("%s/%s: points %d of %d; no control points; street width %.1f px; stretch spread %.4f; crop %d x %d "
             "at (%d, %d)", sheet.series, sheet.name, ok.sum(), len(ok), street_px, tau_j, w, h, x0, y0)
    none = np.zeros((0, 2), np.float32)
    return ProbabilisticInputs(P=P[ok].astype(np.float32), bin=pbin[ok], street_px=street_px,
                               origin=np.array([x0, y0]), gbase=none, gpx=none.copy(), tau_j=tau_j)


@dataclass
class Corrected:
    """`base` followed by `correction`, as the warp lays a correction over a placement: a world point goes to the
    base's page px p, then to p + u(p); a page px q comes from the p with p + u(p) = q (damped fixed-point steps,
    keeping the best p found)."""
    base: object
    correction: Correction

    def to_page(self, w: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(self.base.to_page(np.asarray(w, float)))
        out = p.copy()
        ok = np.isfinite(p).all(1)
        out[ok] = p[ok] + self.correction.u(p[ok])
        return out

    def to_world(self, px: np.ndarray) -> np.ndarray:
        q = np.atleast_2d(np.asarray(px, float))
        u = self.correction.u
        if not len(q):
            return self.base.to_world(q)
        p = q - u(q)
        best, err = p.copy(), np.linalg.norm(p + u(p) - q, axis=1)
        for _ in range(INVERSE_STEPS):
            p = p + 0.5 * (q - u(p) - p)
            e = np.linalg.norm(p + u(p) - q, axis=1)
            better = e < err
            best[better], err[better] = p[better], e[better]
            if err.max() < INVERSE_TOL_PX:
                break
        return self.base.to_world(best)
