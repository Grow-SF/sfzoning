"""The measure set every placement is judged by (issue #69), report-only: nothing here steers a fit.

Every measure reads the frame cut's page (`inputs.erased_page`) and its kept paper (`inputs.frame_cut`): a point on
a cut px is not observed, and is left out of every measure.

* fit to print: per block-side point of today's lots, the distance (px) to the nearest printed thin line running its
  way (the warp's own score, `targets.direction_maps`), on one side set fixed for every placement compared;
* print to lines (ruling P4): the ink side of fit to print, per thin printed ink centre on kept paper, the distance
  (px) to the nearest of today's placed block-side points running its way; a line of today's with no thin ink within
  k px leaves its within-k shares unchanged (lines on blank paper);
* M2, bending of straight print: straight printed lines found on the scan alone, mapped to the world; the bend is
  the largest deviation of the mapped points from their own best-fit line (ft);
* M1, disagreement of two sheets over their overlap: windows one median block across, the shift of one sheet's ink
  against the other's (phase correlation);
* tile_interval: a 95% bootstrap interval that resamples square tiles, so values that err together count once;
* THE SCORE (owner, 11-22; spec "The score: alignment with streets, in feet"), `street_cuts`: block-boundary offsets
  in feet, by cuts across today's streets: per side of each of today's street segments, the printed block boundary
  less today's, across the street, the median over cuts STATION_FT apart; with `reads_in_blocks` beside it (the share
  of block-number reads inside their own block: a shift by one whole block on a regular grid aligns every street).
  Fit to print and print to lines are debugging aids, never the score.

M1 and M2 are ported unchanged in substance from the 11-18 analysis (docs/research/alignment-2026-11-18/scripts/
m1_rescan.py, m2_lines.py); their settings are the owner's measure definitions (issue #69, the 11-18 report).  The
reference placement is today's: data/warp/<series>/<sheet>/transform.json with its correction; `before_warp` is the
same placement without the warp's correction (data/work/<series>/<sheet>/transform.json).  Writes only data/place/."""
import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import pandas as pd
import shapely
from PIL import Image
from scipy import ndimage
from scipy.ndimage import map_coordinates, median_filter
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
from skimage.registration import phase_cross_correlation

from sfzmaps import config
from sfzmaps.place import inputs as place_inputs
from sfzmaps.place.inputs import _year_lots as series_lots  # one cache of the year's lots
from sfzmaps.place.inputs import erased_page, frame_cut  # the frame cut's page and its kept paper
from sfzmaps.place.inputs import ink_probability
from sfzmaps.place.inputs import reads as sheet_reads
from sfzmaps.sheetwarp import probabilistic, targets
from sfzmaps.sheetwarp.street_edges_and_later_blocks import _sample as sample_sides
from sfzmaps.transform import SheetTransform

log = logging.getLogger(__name__)

# "11-18": the 11-18 report (docs/research/alignment-2026-11-18/report.md), whose scripts M1 and M2 come from.
INK_BELOW = 128                  # measure-definition: issue #69 / 11-18 (ink = page grey below 128)
# the within-k-px shares of fit to print that are reported
FIT_WITHIN_PX = (1, 2, 4)        # measure-definition: issue #69 spec (1 and 2 px) and the S1 spike (4 px)
# a thin line: half the thin stroke group's mean width, plus 0.5 px
LINE_HALF_WIDTH_PAD_PX = 0.5     # measure-definition: issue #69 S1 spike
# the within-k-px shares of print to lines that are reported
PRINT_WITHIN_PX = (1, 2)         # measure-definition: ruling P4 (shares within 1 and 2 px)
DIST_CAP_PX = 255.0              # measure-definition: as fit to print (targets' direction maps cap at 255 px)
OUTLINE_STEP_PX = 64             # engineering: samples the page's edge for a box that only bounds a search

# M2: straight printed lines
MIN_LINE_FT = 500.0              # measure-definition: issue #69 / 11-18 (lines >= 500 ft)
MAX_GAP_FT = 130.0               # measure-definition: issue #69 / 11-18 (a street edge carries across cross streets)
LINE_STEP_PX = 4.0               # measure-definition: issue #69 / 11-18 (mapped points every 4 px along a line)
EDGE_FT = 100.0                  # measure-definition: issue #69 / 11-18 (median distance to the map's edge: here
                                 # the frame cut's edge)
SOLID_PX = 7                     # measure-definition: issue #69 / 11-18 (solid fills wider than 7 px)
HOUGH_ANGLE_RAD = np.pi / 720    # measure-definition: issue #69 / 11-18 (Hough at 0.25 degrees, 1 px)
HOUGH_VOTE_SHARE = 0.5           # measure-definition: issue #69 / 11-18 (votes: half the shortest line)
BANDS_PX = (2.0, 1.5, 1.5, 1.5)  # measure-definition: issue #69 / 11-18 (inliers within 1.5 px, first pass 2)
EXTEND_PX = 20.0                 # measure-definition: issue #69 / 11-18 (profiles 20 px past a candidate's ends)
MIN_STRETCH_SAMPLES = 10         # measure-definition: issue #69 / 11-18
MIN_COVERAGE = 0.4               # measure-definition: issue #69 / 11-18 (>= 40% inked)
STEADY_PX_PER_PX = 0.5           # measure-definition: issue #69 / 11-18 (a crossing stroke's centre moves faster)
MAX_RESIDUAL_PX = 1.0            # measure-definition: issue #69 / 11-18 (every stroke-centre residual under 1 px)
RESIDUAL_MEDIAN_SAMPLES = 9      # measure-definition: issue #69 / 11-18 (running median of the residual)
USED_WIDTH_PX = 5                # measure-definition: issue #69 / 11-18 (a kept line covers 5 px: kept once)

# M1: two sheets over their overlap
WINDOW_FT = 546.0                # measure-definition: issue #69 / 11-18 (median 1921 block length; stepped by half)
WINDOW_VALID_SHARE = 0.98        # measure-definition: issue #69 / 11-18 (a window wholly on both sheets' maps)
WINDOW_INK_LEVEL = 100           # measure-definition: issue #69 / 11-18 (ink share: 255 - grey above 100)
WINDOW_INK_SKIP = 0.01           # measure-definition: issue #69 / 11-18 (windows without ink are not recorded)
INK_MIN, INK_RATIO, ISO_MIN = 0.03, 0.5, 0.15  # measure-definition: issue #69 / 11-18 (measurable windows)
PC_BLUR_PX = 0.7                 # measure-definition: issue #69 / 11-18
PC_UPSAMPLE = 20                 # measure-definition: issue #69 / 11-18 (1/20 px refinement)
ISO_BLUR_PX = 1.5                # measure-definition: issue #69 / 11-18

# the tile of the bootstrap intervals in the baseline: one M1 window, a median block
TILE_FT = WINDOW_FT              # engineering: a bootstrap tile one median block across, as M1's window

# the score: cuts across today's streets
# measured: M0 ink_noise_corr_len_ft (10.24 ft on 2000), rounded to 10 ft for the measure's definition, so
# neighbouring cuts are about independent
STATION_FT = 10.0
PROFILE_STEP_PX = 0.25           # engineering: a quarter px
INK_ABOVE = 0.5                  # measure-definition: ink where its probability is above one half (the more likely class)
# engineering: today's block-side points half a station apart, so a station on a face has one within a quarter station
FACE_STEP_FT = STATION_FT / 2
SCALE_STEP_FT = 1.0              # engineering: the finite difference of the local scale (the placement is smooth there)
# engineering: the lots' coordinate precision; a cut starting this near its block starts on it (a centre line drawn
# along a block's edge, as roads at the edge of the Presidio's one block): no face there
ON_BLOCK_FT = 0.01
# measure-definition: issue #69 Task 9, the unit's states; a unit takes the one most of its stations have, ties in
# this order
STATES = ("measured", "not printed", "not observed", "not observed (no width)")
# measure-definition: an edge farther from the face than the street's own width belongs to something else
EDGE_WITHIN_WIDTHS = 1.0
# measure-definition: ruling P9, the two kinds of "not printed": no ink within the cut on that side at all, or ink
# there but not this street's edge
NO_INK, NOT_EDGE = "no ink", "ink, not this street's edge"
# measure-definition: ruling P7, the rule each cut's printed street was chosen by: the pair of strokes that best
# matches today's street (its two faces, or one face and the segment's own far face elsewhere), or with no far face
# at all the white run overlapping today's mirrored street most, bounded by the nearest strokes outward
RULES = ("pairs", "pairs, far face from the segment", "nearest outward")
WORST_STREETS = 5                # measure-definition: issue #69 Task 9 (the five worst streets)


class Placed(Protocol):
    """A placement of a sheet: page px <-> world ft (EPSG:2227), both (n, 2)."""

    def to_world(self, px: np.ndarray) -> np.ndarray: ...

    def to_page(self, w: np.ndarray) -> np.ndarray: ...

    def ft_per_px(self, shape: tuple[int, int]) -> float: ...


@dataclass
class Today:
    """Today's placement of a sheet (data/warp: control points plus the warp's correction)."""
    transform: SheetTransform
    page_shape: tuple[int, int]

    def to_world(self, px: np.ndarray) -> np.ndarray:
        return self.transform.to_world(np.asarray(px, float))

    def to_page(self, w: np.ndarray) -> np.ndarray:
        return self.transform.grid_to_pixel(np.asarray(w, float), self.page_shape)

    def ft_per_px(self, shape: tuple[int, int]) -> float:
        return float(self.transform.median_scale_ft_per_px(shape))


@dataclass
class SidePts:
    """Block-side points (world ft) every 2 ft, the `sid` of the side each is on and its tangent's ends `ta`, `tb`
    (3 ft either way)."""
    pts: np.ndarray
    sid: np.ndarray
    ta: np.ndarray
    tb: np.ndarray


@dataclass
class PrintLine:
    """A straight printed line on the scan, from `p0` to `p1` (page px), with the detector's numbers in `stats`.
    The detector also keeps its last pass's stroke-centre samples: `t` (px along the line, 1 px apart, with gaps
    where a sample was dropped), `res` (each centre's residual from the line, px) and `width` (the stroke's width
    there, px)."""
    p0: np.ndarray
    p1: np.ndarray
    stats: dict = field(default_factory=dict)
    t: np.ndarray | None = None
    res: np.ndarray | None = None
    width: np.ndarray | None = None

    @property
    def len_px(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))


def _work(series: str, sheet: str) -> Path:
    return config.WORK_DIR / series / sheet


def _warp(series: str, sheet: str) -> Path:
    return config.DATA_DIR / "warp" / series / sheet


# measure-definition: issue #69 Task 9, the placements measured and their folders under data/place
AGAINST = {"today": "baseline", "before-warp": "baseline-before-warp"}


def baseline_path(series: str, sheet: str, against: str = "today") -> Path:
    return config.DATA_DIR / "place" / AGAINST[against] / series / f"{sheet}.json"


def look_path(series: str, sheet: str, against: str = "today") -> Path:
    """the offsets picture of a sheet under a placement"""
    return config.DATA_DIR / "place" / "look" / series / f"{sheet}_{against}_offsets.png"


def today_sheets(series: str) -> list[str]:
    """The sheets of the series that have today's placement (data/warp) and a page."""
    root = config.DATA_DIR / "warp" / series
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir()
                  if (d / "transform.json").exists() and (_work(series, d.name) / "page.png").exists())


def _page_shape(series: str, sheet: str) -> tuple[int, int]:
    Image.MAX_IMAGE_PIXELS = None    # our own scans; large pages are expected
    with Image.open(_work(series, sheet) / "page.png") as im:
        w, h = im.size
    return h, w


def today(series: str, sheet: str) -> Today:
    """Today's placement: data/warp's transform.json with its correction."""
    folder = _warp(series, sheet)
    t = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
    return Today(t, _page_shape(series, sheet))


def before_warp(series: str, sheet: str) -> Today:
    """Today's placement before the warp: data/work's transform.json (the corner-matched placement) without the
    warp's correction."""
    folder = _work(series, sheet)
    t = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
    return Today(t.uncorrected() if t.correction is not None else t, _page_shape(series, sheet))


def placement(series: str, sheet: str, against: str) -> Today:
    """the placement named by `against` (AGAINST)"""
    if against == "today":
        return today(series, sheet)
    if against == "before-warp":
        return before_warp(series, sheet)
    raise ValueError(f"no placement {against!r}: one of {', '.join(AGAINST)}")


def _border(shape: tuple[int, int]) -> np.ndarray:
    """points along the page's edge, OUTLINE_STEP_PX apart"""
    h, w = shape
    xs, ys = np.r_[np.arange(0, w, OUTLINE_STEP_PX), w], np.r_[np.arange(0, h, OUTLINE_STEP_PX), h]
    return np.vstack([np.c_[xs, np.zeros_like(xs)], np.c_[xs, np.full_like(xs, h)],
                      np.c_[np.zeros_like(ys), ys], np.c_[np.full_like(ys, w), ys]]).astype(float)


def _on_map(keep: np.ndarray, px: np.ndarray) -> np.ndarray:
    h, w = keep.shape
    ok = np.isfinite(px).all(1)
    q = np.zeros((len(px), 2), int)
    q[ok] = np.round(px[ok]).astype(int)
    ok &= (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    ok[ok] = keep[q[ok, 1], q[ok, 0]]
    return ok


def fixed_sides(series: str, sheet: str, placements: list[Placed]) -> SidePts:
    """Today's block-side points (`street_edges_and_later_blocks._sample`: straight stretches every 2 ft, as the warp's
    `block_side_points`) of the blocks near the page under any placement, kept where every placement puts them on
    kept paper (the frame cut: a point on a cut px is not observed).  One set for every placement compared, whatever
    their order."""
    keep = frame_cut(series, sheet)
    sides = _sides_near(series, keep.shape, placements)
    on = np.ones(len(sides.pts), bool)
    for p in placements:
        on &= _on_map(keep, p.to_page(sides.pts))
    return SidePts(pts=sides.pts[on], sid=sides.sid[on], ta=sides.ta[on], tb=sides.tb[on])


def _sides_near(series: str, shape: tuple[int, int], placements: list[Placed]) -> SidePts:
    """today's block-side points (every 2 ft) of the blocks near a page of `shape` under any of the placements"""
    border = _border(shape)
    corners = np.vstack([p.to_world(border) for p in placements])
    corners = corners[np.isfinite(corners).all(1)]
    area = shapely.box(*corners.min(0), *corners.max(0))
    lots = series_lots(series)
    blocks = lots[lots.intersects(area)].dissolve(by="block_num").geometry
    pts, sid, ta, tb, _ = sample_sides(list(blocks.boundary), area, 0)
    return SidePts(pts=pts, sid=sid, ta=ta, tb=tb)


def _frame(series: str, sheet: str) -> Path:
    """the sheet's frame-cut folder: the key of the per-sheet caches (it changes with config.DATA_DIR)"""
    return config.DATA_DIR / "frame" / series / sheet


@lru_cache(maxsize=1)
def _centres_at(folder: Path, series: str, sheet: str) -> tuple:
    """the ink centres on kept paper of the erased page and the thin lines' half width (None with no ink)"""
    ink = (erased_page(series, sheet) < INK_BELOW) & frame_cut(series, sheet)
    centres = targets.ink_centres(ink)
    if not len(centres.half_width):
        return centres, None
    _, thin_width, _, _ = probabilistic.stroke_width_groups(2.0 * centres.half_width)
    return centres, thin_width / 2 + LINE_HALF_WIDTH_PAD_PX


@lru_cache(maxsize=1)
def _print_maps_at(folder: Path, series: str, sheet: str) -> np.ndarray:
    centres, half = _centres_at(folder, series, sheet)
    if half is None:                                 # no ink on kept paper: nothing is near any point
        return np.full((len(targets.DIRECTIONS), *centres.skeleton.shape), 255, np.uint8)
    return targets.direction_maps(centres, half)


def fit_to_print(series: str, sheet: str, p: Placed, sides: SidePts) -> np.ndarray:
    """Per side point placed by `p`, the distance (px, capped at 255; inf off the page) to the nearest centre of thin
    ink on kept paper of the erased page running its way (within 20 degrees).  Thin: the thinner of the two
    stroke-width groups (`probabilistic.stroke_width_groups`)."""
    maps = _print_maps_at(_frame(series, sheet), series, sheet)
    t = targets.Targets(maps=maps, origin=np.zeros(2, int), page_shape=maps.shape[1:])
    return targets.distances(t, p.to_page(sides.pts), p.to_page(sides.ta), p.to_page(sides.tb))


def print_to_lines(series: str, sheet: str, p: Placed) -> tuple[np.ndarray, np.ndarray]:
    """The ink side of fit to print (ruling P4): per thin ink centre on kept paper (the centres of fit_to_print's
    maps), the continuous distance (px, capped at DIST_CAP_PX) to the nearest of today's block-side points placed by
    `p` running its way, and the centres' world xy (for the tile bootstrap).  Running its way is fit_to_print's rule
    turned round: a side point's tangent falls in one bin of targets.DIRECTIONS, and a centre sees the points of every
    bin within 20 degrees of its own direction.  The side points are every one on the page under `p` (2 ft apart, as
    fixed_sides), on kept paper or not: the denominator is the print.  The invariant is the within-k shares: a line
    of today's that no thin ink lies within k px of leaves them unchanged (today's lines on blank paper), though it
    may lower the distance of farther ink, so the distances themselves and their median are not invariant."""
    centres, half = _centres_at(_frame(series, sheet), series, sheet)
    shape = centres.skeleton.shape
    rows, cols = np.nonzero(centres.skeleton)
    if half is None:
        return np.zeros(0), np.zeros((0, 2))
    thin = centres.half_width <= half
    cxy = np.c_[cols[thin], rows[thin]].astype(float)
    cdir = np.asarray(centres.direction, float)[thin]
    sides = _sides_near(series, shape, [p])
    pp, pa, pb = p.to_page(sides.pts), p.to_page(sides.ta), p.to_page(sides.tb)
    h, w = shape
    ok = np.isfinite(pp).all(1) & (pp[:, 0] >= 0) & (pp[:, 0] < w) & (pp[:, 1] >= 0) & (pp[:, 1] < h)
    dv = pb - pa
    ok &= np.isfinite(dv).all(1)
    nb = len(targets.DIRECTIONS)
    pbin = np.full(len(dv), -1)
    pbin[ok] = np.round((np.degrees(np.arctan2(dv[ok, 1], dv[ok, 0])) % 180) / (180.0 / nb)).astype(int) % nb
    d = np.full(len(cxy), DIST_CAP_PX)
    for k, b in enumerate(targets.DIRECTIONS):
        on = ok & (pbin == k)
        sees = targets.runs_within_20_degrees(cdir, b)
        if not on.any() or not sees.any():
            continue
        dist, _ = cKDTree(pp[on]).query(cxy[sees], distance_upper_bound=DIST_CAP_PX)
        d[sees] = np.minimum(d[sees], dist)
    return d, p.to_world(cxy)


# ---- M2: bending of straight print -------------------------------------------------------------------------------

def tls(q: np.ndarray):
    """total-least-squares line through q: centre, direction, normal"""
    c = q.mean(0)
    _, _, vt = np.linalg.svd(q - c, full_matrices=False)
    return c, vt[0], np.array([-vt[0][1], vt[0][0]])


def longest_stretch(t: np.ndarray, gap: float) -> np.ndarray:
    """indices of the longest run of t with gaps <= gap"""
    if len(t) == 0:
        return np.array([], int)
    br = np.where(np.diff(t) > gap)[0]
    starts = np.r_[0, br + 1]
    ends = np.r_[br, len(t) - 1]
    k = np.argmax(t[ends] - t[starts])
    return np.arange(starts[k], ends[k] + 1)


def detect_lines(page: np.ndarray, ft_per_px: float, reasons: dict[str, int] | None = None) -> list[PrintLine]:
    """Straight printed lines on the scan (the 11-18 detector): OpenCV probabilistic Hough on the skeleton of the thin
    ink (ink less solid fills), each candidate refined on the scan: the stroke centre every 1 px along it (bilinear
    profile across it; a stroke no wider than 2 x the 90th-percentile half-width + 1 px; crossings dropped), the
    inliers' longest stretch with gaps <= MAX_GAP_FT, a total-least-squares fit, iterated.  Kept: >= MIN_LINE_FT
    long, >= MIN_COVERAGE inked, and every stroke-centre residual under MAX_RESIDUAL_PX after a running median.
    Overlapping candidates are kept once, longest first.  `reasons`, if given, counts the candidates dropped by
    each gate (no_stretch, short, coverage, residual_ge_1px)."""
    H, W = page.shape
    ink = page < INK_BELOW
    inkf = ink.astype(np.float32)
    min_len, gap = MIN_LINE_FT / ft_per_px, MAX_GAP_FT / ft_per_px

    solid = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SOLID_PX, SOLID_PX)))
    thin = ink & ~(cv2.dilate(solid, np.ones((3, 3), np.uint8)) > 0)
    skel = skeletonize(thin).astype(np.uint8) * 255
    if not skel.any():
        return []
    cand = cv2.HoughLinesP(skel, 1, HOUGH_ANGLE_RAD, threshold=int(HOUGH_VOTE_SHARE * min_len),
                           minLineLength=int(min_len), maxLineGap=int(gap))
    cand = [] if cand is None else np.asarray(cand).reshape(-1, 4).astype(float)
    cand = sorted(cand, key=lambda c: -np.hypot(c[2] - c[0], c[3] - c[1]))

    hw90 = float(np.percentile(cv2.distanceTransform(thin.astype(np.uint8), cv2.DIST_L2, 5)[skel > 0], 90))
    wmax = 2 * hw90 + 1.0          # widest stroke taken as a line, px (wider = a crossing or a fill)
    half = np.ceil(wmax / 2 + 3)
    S = np.arange(-half, half + 0.01, 0.5)
    NS, C = len(S), len(S) // 2

    def centres(p0, d, t):
        """stroke centre offset (px, along the normal) at each t, NaN where no clean stroke"""
        nrm = np.array([-d[1], d[0]])
        P = p0[None, None, :] + t[:, None, None] * d[None, None, :] + S[None, :, None] * nrm[None, None, :]
        v = map_coordinates(inkf, [P[..., 1], P[..., 0]], order=1, mode="constant", cval=0.0)
        m = v > 0.5
        idx = np.arange(NS)
        near = np.where(m & (np.abs(idx - C) <= 3)[None, :], np.abs(idx - C)[None, :], 99)
        j = near.argmin(1)
        ok = near[np.arange(len(t)), j] < 99
        rid = np.cumsum(~m, axis=1)
        inrun = m & (rid == rid[np.arange(len(t)), j][:, None])
        width = inrun.sum(1) * 0.5
        ok &= (width <= wmax) & ~inrun[:, 0] & ~inrun[:, -1]
        wsum = (v * inrun).sum(1)
        c = np.where(ok, (v * inrun * S[None, :]).sum(1) / np.maximum(wsum, 1e-9), np.nan)
        # a stroke running along the line: the centre moves under 0.5 px per px along it, for 3+ px in a row.
        # A stroke crossing at 27 deg or more moves faster (and from about 60 deg it is too wide anyway).
        with np.errstate(invalid="ignore"):
            dc = np.abs(np.diff(c))
            steady = np.r_[False, dc <= STEADY_PX_PER_PX] & np.r_[dc <= STEADY_PX_PER_PX, False]
        opened = ndimage.binary_opening(steady, structure=np.ones(3, bool))
        steady = opened | ndimage.binary_dilation(opened, np.ones(3, bool)) & np.isfinite(c)
        return np.where(steady, c, np.nan), width

    reasons = {} if reasons is None else reasons

    def fail(k):
        reasons[k] = reasons.get(k, 0) + 1
        return None

    def refine(seg):
        """inliers = stroke centres within the band of the current line; the longest run of inliers with gaps <= gap
        is the line; refit (total least squares) and repeat."""
        p0, p1 = seg[:2], seg[2:]
        L = np.hypot(*(p1 - p0))
        d = (p1 - p0) / L
        for band in BANDS_PX:
            t = np.arange(-EXTEND_PX, L + EXTEND_PX, 1.0)
            c, wid = centres(p0, d, t)
            ok = np.isfinite(c) & (np.abs(c) <= band)
            tt, cc, ww = t[ok], c[ok], wid[ok]
            st = longest_stretch(tt, gap)
            if len(st) < MIN_STRETCH_SAMPLES:
                return fail("no_stretch")
            tt, cc, ww = tt[st], cc[st], ww[st]
            span = tt[-1] - tt[0]
            if span < min_len:
                return fail("short")
            if len(tt) / (span + 1) < MIN_COVERAGE:
                return fail("coverage")
            nrm = np.array([-d[1], d[0]])
            q = p0 + tt[:, None] * d + cc[:, None] * nrm
            cen, dd, nn = tls(q)
            if dd @ d < 0:
                dd, nn = -dd, -nn
            along = (q - cen) @ dd
            p0, L, d = cen + along.min() * dd, along.max() - along.min(), dd
        res = (q - cen) @ nn
        rms, mx = float(np.sqrt((res ** 2).mean())), float(np.abs(res).max())
        sm = median_filter(res, size=RESIDUAL_MEDIAN_SAMPLES, mode="nearest")   # 1-bit edge noise taken out
        smx = float(np.abs(sm).max())
        if smx >= MAX_RESIDUAL_PX:
            return fail("residual_ge_1px")
        return PrintLine(p0=p0, p1=p0 + L * d, t=tt.copy(), res=res, width=ww.copy(), stats={
            "scan_res_rms_px": rms, "scan_res_max_px": mx, "scan_res_smooth_max_px": smx,
            "coverage": float(len(tt) / (span + 1)), "width_px": float(np.median(ww)),
            "angle_deg": float(np.degrees(np.arctan2(d[1], d[0])) % 180)})

    used = np.zeros((H, W), np.uint8)
    lines = []
    for seg in cand:
        x0, y0, x1, y1 = seg
        n = int(np.hypot(x1 - x0, y1 - y0))
        xs = np.clip(np.round(np.linspace(x0, x1, n)).astype(int), 0, W - 1)
        ys = np.clip(np.round(np.linspace(y0, y1, n)).astype(int), 0, H - 1)
        if used[ys, xs].mean() > 0.5:
            continue
        r = refine(np.asarray(seg, float))
        if r is None:
            continue
        cv2.line(used, tuple(np.round(r.p0).astype(int).tolist()), tuple(np.round(r.p1).astype(int).tolist()), 1,
                 USED_WIDTH_PX)
        lines.append(r)
    log.info("straight lines %d of %d candidates; dropped %s", len(lines), len(cand), reasons)
    return lines


def _samples(ln: PrintLine) -> np.ndarray:
    """points every LINE_STEP_PX along the line (both ends included)"""
    m = max(3, int(np.ceil(ln.len_px / LINE_STEP_PX)) + 1)
    return ln.p0 + np.linspace(0, 1, m)[:, None] * (ln.p1 - ln.p0)


def straight_lines(series: str, sheet: str) -> list[PrintLine]:
    """M2's lines of a sheet: `detect_lines` on the erased page with the cut px made paper (not observed: no ink
    there), at today's scale, kept where every point is on kept paper and the line does not run along the cut's edge
    (median distance to it >= EDGE_FT: border rules).  Found on the scan alone: the same lines for every placement."""
    keep = frame_cut(series, sheet)
    page = np.where(keep, erased_page(series, sheet), np.uint8(255)).astype(np.uint8)
    ftpx = today(series, sheet).ft_per_px(page.shape)
    edge_ft = cv2.distanceTransform(np.pad(keep, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] * ftpx
    out = []
    for ln in detect_lines(page, ftpx):
        P = _samples(ln)
        if not _on_map(keep, P).all():
            continue
        q = np.round(P).astype(int)
        if np.median(edge_ft[q[:, 1], q[:, 0]]) < EDGE_FT:
            continue
        out.append(ln)
    return out


def bend_ft(lines: list[PrintLine], p: Placed) -> np.ndarray:
    """Per line, the largest perpendicular deviation (ft) of its points (every LINE_STEP_PX along it) mapped by `p`
    from their own total-least-squares line."""
    if not lines:
        return np.zeros(0)
    P = [_samples(ln) for ln in lines]
    Wp = p.to_world(np.vstack(P))
    out, i = [], 0
    for q in P:
        w = Wp[i:i + len(q)]
        i += len(q)
        c, _, nn = tls(w)
        out.append(float(np.abs((w - c) @ nn).max()))
    return np.array(out)


# ---- M1: two sheets over their overlap -------------------------------------------------------------------------

def _map_world(keep: np.ndarray, p: Placed):
    """the kept paper's outline placed in the world by p"""
    cs, _ = cv2.findContours(keep.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cs:
        c = c[:, 0, :].astype(float)
        if len(c) < 3:
            continue
        w = p.to_world(c)
        w = w[np.isfinite(w).all(1)]
        if len(w) >= 3:
            polys.append(shapely.make_valid(shapely.Polygon(w)))
    return shapely.union_all(polys) if polys else shapely.Polygon()


def _ink_on_grid(page: np.ndarray, keep: np.ndarray, p: Placed, res: float, xy: np.ndarray):
    """the ink (255 - grey) of a page at world points `xy` (bilinear; a page finer than `res` ft/px is first
    averaged down to it), and whether each point is on kept paper"""
    h, w = page.shape
    s = p.ft_per_px(page.shape)
    px = p.to_page(xy)
    ok = _on_map(keep, px)
    img = (255.0 - page.astype(np.float32))
    q = np.where(np.isfinite(px), px, -10.0)
    if s < res * 0.99:
        size = (max(1, round(w * s / res)), max(1, round(h * s / res)))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        q = (q + 0.5) * np.array([size[0] / w, size[1] / h]) - 0.5
    ink = map_coordinates(img, [q[:, 1], q[:, 0]], order=1, mode="constant", cval=0.0).astype(np.float32)
    ink[~ok] = 0
    return ink, ok


def pc(u: np.ndarray, v: np.ndarray, hann: np.ndarray):
    """shift (dx, dy) in grid px of v's content against u's, and the phase-correlation peak height (0..1: 1 = one
    clean translation).  Integer peak of the normalised cross-power spectrum, refined to 1/20 px by the upsampled
    DFT (skimage phase_cross_correlation, normalization='phase')."""
    u = cv2.GaussianBlur(u, (0, 0), PC_BLUR_PX)
    v = cv2.GaussianBlur(v, (0, 0), PC_BLUR_PX)
    u = (u - u.mean()) * hann
    v = (v - v.mean()) * hann
    F = np.fft.fft2(u) * np.conj(np.fft.fft2(v))
    r = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    sh, _, _ = phase_cross_correlation(u, v, upsample_factor=PC_UPSAMPLE, normalization="phase")
    return -float(sh[1]), -float(sh[0]), float(r.max())


def isotropy(u: np.ndarray, hann: np.ndarray) -> float:
    """lambda_min / lambda_max of the window's structure tensor (Hann-weighted): near 0 = the ink runs one way only
    (a shift along it can't be measured; parallel hatch is also periodic), near 1 = lines in every direction."""
    u = cv2.GaussianBlur(u, (0, 0), ISO_BLUR_PX)
    gx = cv2.Sobel(u, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(u, cv2.CV_32F, 0, 1)
    J = np.array([[(gx * gx * hann).sum(), (gx * gy * hann).sum()], [(gx * gy * hann).sum(), (gy * gy * hann).sum()]])
    ev = np.linalg.eigvalsh(J)
    return float(ev[0] / max(ev[1], 1e-9))


def measurable(rec: dict) -> bool:
    """both sheets carry comparable ink here (same printed content present) and the ink runs in more than one
    direction (otherwise a shift along it, or by one hatch period, can't be told)"""
    ia, ib = rec["ink_a"], rec["ink_b"]
    return min(ia, ib) >= INK_MIN and min(ia, ib) / max(ia, ib) >= INK_RATIO and rec["iso"] >= ISO_MIN


# engineering: the columns of M1's frame
WINDOW_COLUMNS = ["cx", "cy", "ink_a", "ink_b", "dx_ft", "dy_ft", "shift_ft", "peak", "iso", "measurable"]


def overlap_windows(a: tuple[str, str, Placed], b: tuple[str, str, Placed]) -> pd.DataFrame:
    """M1: each sheet's ink (the erased page) resampled onto one north-up grid over the overlap of their kept paper,
    at the coarser of the two scales; the overlap tiled with square windows WINDOW_FT across stepped by half a
    window.  In each window wholly on both sheets' kept paper, phase correlation gives the shift (ft; dy north) of b's
    ink against a's and the peak height.  One row per window with ink; `measurable` as in the 11-18 report.  `attrs`:
    res_ft and window_ft."""
    (sa, na, pa), (sb, nb, pb) = a, b
    page_a, page_b = erased_page(sa, na), erased_page(sb, nb)
    keep_a, keep_b = frame_cut(sa, na), frame_cut(sb, nb)
    res = max(pa.ft_per_px(page_a.shape), pb.ft_per_px(page_b.shape))
    n = int(round(WINDOW_FT / res))
    step = n // 2
    rows = []
    ov = _map_world(keep_a, pa).intersection(_map_world(keep_b, pb))
    if not ov.is_empty:
        x0, y0, x1, y1 = ov.bounds
        W, H = int(np.ceil((x1 - x0) / res)), int(np.ceil((y1 - y0) / res))
        X, Y = np.meshgrid(x0 + (np.arange(W) + 0.5) * res, y1 - (np.arange(H) + 0.5) * res)
        inside = shapely.contains_xy(ov.buffer(2 * res), X, Y)
        xy = np.c_[X[inside], Y[inside]]
        grids, valid = [], np.zeros((H, W), bool)
        valid[inside] = True
        for page, keep, p in ((page_a, keep_a, pa), (page_b, keep_b, pb)):
            ink, ok = _ink_on_grid(page, keep, p, res, xy)
            g = np.zeros((H, W), np.float32)
            g[inside] = ink
            grids.append(g)
            valid[inside] &= ok
        hann = cv2.createHanningWindow((n, n), cv2.CV_32F)
        for r0 in range(0, H - n + 1, step):
            for c0 in range(0, W - n + 1, step):
                if valid[r0:r0 + n, c0:c0 + n].mean() < WINDOW_VALID_SHARE:
                    continue
                ua = grids[0][r0:r0 + n, c0:c0 + n]
                ub = grids[1][r0:r0 + n, c0:c0 + n]
                rec = {"cx": x0 + (c0 + n / 2) * res, "cy": y1 - (r0 + n / 2) * res,
                       "ink_a": float((ua > WINDOW_INK_LEVEL).mean()), "ink_b": float((ub > WINDOW_INK_LEVEL).mean())}
                if min(rec["ink_a"], rec["ink_b"]) < WINDOW_INK_SKIP:
                    continue
                dx, dy, peak = pc(ua, ub, hann)
                rec.update({"dx_ft": dx * res, "dy_ft": -dy * res, "shift_ft": float(np.hypot(dx, dy) * res),
                            "peak": peak, "iso": isotropy(ua, hann)})
                rec["measurable"] = measurable(rec)
                rows.append(rec)
    df = pd.DataFrame(rows, columns=WINDOW_COLUMNS)
    df["measurable"] = df["measurable"].astype(bool)
    df.attrs.update(res_ft=res, window_ft=n * res)
    return df


# ---- intervals -------------------------------------------------------------------------------------------------

def tile_interval(values: np.ndarray, xy_ft: np.ndarray, tile_ft: float, stat=np.median, n: int = 2000,
                  seed: int = 0) -> tuple[float, float]:
    """A 95% block-bootstrap interval of stat(values): the points are grouped by square tiles `tile_ft` across, and
    each of `n` draws resamples whole tiles with replacement (as many as there are)."""
    values = np.asarray(values, float)
    if not len(values):
        return float("nan"), float("nan")
    keys = np.floor(np.asarray(xy_ft, float) / tile_ft).astype(np.int64)
    _, tile = np.unique(keys, axis=0, return_inverse=True)
    tile = tile.ravel()
    order = np.argsort(tile, kind="stable")
    v = values[order]
    counts = np.bincount(tile)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    k = len(counts)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, k, size=(n, k))
    if stat is np.mean:               # the same draws, by tile sums
        sums = np.add.reduceat(v, starts)
        draws = sums[picks].sum(1) / counts[picks].sum(1)
    else:
        draws = np.empty(n)
        for i, pick in enumerate(picks):
            lengths = counts[pick]
            first = np.repeat(starts[pick] - np.cumsum(lengths) + lengths, lengths)
            draws[i] = stat(v[first + np.arange(lengths.sum())])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


# ---- the score: block-boundary offsets by cuts across today's streets ------------------------------------------

def _street_names() -> dict[str, str]:
    """a segment's cnn -> its street's name (streets.parquet `streetname`; the first row of a cnn)"""
    s = place_inputs._streets()
    names = s["streetname"].where(s["streetname"].notna(), "").astype(str)
    out: dict[str, str] = {}
    for cnn, name in zip(s["cnn"].astype(str), names):
        out.setdefault(cnn, name)
    return out


def _page_area(p: Placed, shape: tuple[int, int]):
    """the page placed in the world by p (the hull of its edge)"""
    w = p.to_world(_border(shape))
    w = w[np.isfinite(w).all(1)]
    return shapely.MultiPoint(w).convex_hull


def _unit_tangent(lines: np.ndarray, at: np.ndarray) -> np.ndarray:
    """each line's unit direction at `at` ft along it (a central difference of SCALE_STEP_FT, kept on the line)"""
    length = shapely.length(lines)
    a = shapely.get_coordinates(shapely.line_interpolate_point(lines, np.clip(at - SCALE_STEP_FT, 0, length)))
    b = shapely.get_coordinates(shapely.line_interpolate_point(lines, np.clip(at + SCALE_STEP_FT, 0, length)))
    d = b - a
    n = np.hypot(d[:, 0], d[:, 1])
    return d / np.where(n > 0, n, np.nan)[:, None]


def _face_crossings(c: np.ndarray, direction: np.ndarray, polys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per ray (from c along `direction`, ft), where it enters its block (`polys`, one per ray) and where it leaves
    it again (ft from c): the part of the ray inside the block that starts nearest c.  NaN when the ray misses the
    block, only touches it, or starts inside it or on its edge (within ON_BLOCK_FT: no face on that side)."""
    n = len(c)
    entry, exit_ = np.full(n, np.nan), np.full(n, np.nan)
    if not n:
        return entry, exit_
    bounds = shapely.bounds(polys)
    corners = np.stack([bounds[:, [0, 1]], bounds[:, [0, 3]], bounds[:, [2, 1]], bounds[:, [2, 3]]], 1)
    reach = np.hypot(*(corners - c[:, None, :]).transpose(2, 0, 1)).max(1) + 1.0
    rays = shapely.linestrings(np.stack([c, c + direction * reach[:, None]], 1))
    inside = shapely.intersection(rays, polys)
    parts, ray = shapely.get_parts(inside, return_index=True)
    line = shapely.get_type_id(parts) == 1
    parts, ray = parts[line], ray[line]
    keep = shapely.length(parts) > 0
    parts, ray = parts[keep], ray[keep]
    if not len(parts):
        return entry, exit_
    xy, part = shapely.get_coordinates(parts, return_index=True)
    t = ((xy - c[ray[part]]) * direction[ray[part]]).sum(1)
    lo, hi = np.full(len(parts), np.inf), np.full(len(parts), -np.inf)
    np.minimum.at(lo, part, t)
    np.maximum.at(hi, part, t)
    order = np.lexsort((lo, ray))                      # per ray, its parts nearest first
    first = order[np.r_[True, ray[order][1:] != ray[order][:-1]]]
    entry[ray[first]], exit_[ray[first]] = lo[first], hi[first]
    starts_inside = entry <= ON_BLOCK_FT
    entry[starts_inside], exit_[starts_inside] = np.nan, np.nan
    return entry, exit_


def _crossing(t0: float, step: float, prob: np.ndarray, i: int) -> float:
    """where the profile crosses INK_ABOVE between samples i - 1 and i (px along the cut)"""
    a, b = prob[i - 1], prob[i]
    f = (INK_ABOVE - a) / (b - a) if b != a else 0.5
    return t0 + step * (i - 1 + float(np.clip(f, 0.0, 1.0)))


def _ink_runs(prob: np.ndarray, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """the profile's ink (above INK_ABOVE on kept paper) and its runs: starts, ends (exclusive), is-ink"""
    ink = (prob > INK_ABOVE) & obs
    chg = np.flatnonzero(ink[1:] != ink[:-1]) + 1
    starts, ends = np.r_[0, chg], np.r_[chg, len(ink)]
    return ink, starts, ends


def _channel(prob: np.ndarray, obs: np.ndarray, t0: float, step: float, face_r: float, face_l: float,
             reach_r: float, reach_l: float, rule: str = "pairs") -> dict[str, tuple[str, float, float, bool]]:
    """One cut's printed street: per side ("R", "L"), its state, printed edge and the width of the stroke there
    (px along the cut, NaN without one), and whether there is any ink on that side of the street's middle within
    the cut.  Ink runs (the profile above INK_ABOVE) are strokes of any width; a stroke's middle is the mean of its
    two INK_ABOVE crossings; a stroke cut off by the cut's end has no middle and bounds nothing.

    * rule "pairs" (ruling P7), today's street [face_r, face_l] known on both sides: every pair of strokes i < j is a
      candidate printed street, from stroke i's middle to stroke j's (it may span strokes printed inside the street:
      a district line beside the block line or down the street's middle, a car track, a centre line), and so is
      the span from either end of the cut to a stroke (the side at the cut's end unprinted).  The candidate with
      the highest intersection over union with today's street wins; its bounding strokes are the printed block
      boundaries.  No threshold: the best match in position and width.  Then (ruling P11) a bounding stroke nearer
      today's street middle than its own side's face is a line in the street, not that side's boundary: that side
      is "not printed" (ink there, not this street's edge).  Known limits: capture starts to fail at about half the
      gap between an in-street line and the block line (about 7-10 px on 2000), where the inner candidate wins and
      the offset is under-read; and a side drops out (P11, P8) once the placement is off by about a quarter of the
      street's width.  So the cuts measure small offsets; gross offsets are reported by other means (the distance
      to today's placement, `reads_in_blocks`, and `compare_cuts`, which counts a unit that drops out as beyond the
      worst).
    * rule "nearest outward" (no far face at all): the white run that overlaps today's (mirrored) street the most;
      its bounding strokes are the printed edges, and the P11 rule applies to them too, with the mirrored street's
      middle (the centre line): p13's Lake Merced Hill St South read lettering near its centre line, 101 ft from its
      face, as its edge.

    A side with no edge is "not printed"; a side with a sample off kept paper between the street's middle and its
    reach is "not observed"."""
    n = len(prob)
    t = t0 + step * np.arange(n)
    mid = 0.5 * (face_r + face_l)
    unseen = ~obs
    ink, starts, ends = _ink_runs(prob, obs)
    side_ink = {"R": bool((ink & (t >= reach_r - step) & (t <= mid)).any()),
                "L": bool((ink & (t >= mid) & (t <= reach_l + step)).any())}
    out = {k: ["not printed", np.nan, np.nan, side_ink[k]] for k in ("R", "L")}
    whole = ink[starts] & (starts > 0) & (ends < n)
    a = np.array([_crossing(t0, step, prob, i) for i in starts[whole]])
    b = np.array([_crossing(t0, step, prob, i) for i in ends[whole]])
    if rule == "nearest outward":
        white = ~ink[starts]
        overlap = np.minimum(t[ends - 1] + step / 2, face_l) - np.maximum(t[starts] - step / 2, face_r)
        overlap[~white] = -np.inf
        k = int(np.argmax(overlap))
        if overlap[k] > 0:
            run = np.cumsum(whole) - 1                              # each run's index among the whole strokes
            if k + 1 < len(starts) and whole[k + 1]:
                q = run[k + 1]
                out["L"][:3] = ["measured", 0.5 * (a[q] + b[q]), b[q] - a[q]]
            if k >= 1 and whole[k - 1]:
                q = run[k - 1]
                out["R"][:3] = ["measured", 0.5 * (a[q] + b[q]), b[q] - a[q]]
    else:
        pos = np.r_[t[0], 0.5 * (a + b), t[-1]]                     # the cut's two ends, then the strokes' middles
        i, j = np.triu_indices(len(pos), 1)
        inter = np.maximum(0.0, np.minimum(pos[j], face_l) - np.maximum(pos[i], face_r))
        union = np.maximum(pos[j], face_l) - np.minimum(pos[i], face_r)
        iou = inter / np.where(union > 0, union, np.inf)
        k = int(np.argmax(iou))
        if iou[k] > 0:
            if i[k] > 0:
                q = i[k] - 1
                out["R"][:3] = ["measured", pos[i[k]], b[q] - a[q]]
            if j[k] < len(pos) - 1:
                q = j[k] - 1
                out["L"][:3] = ["measured", pos[j[k]], b[q] - a[q]]
    # measure-definition: a stroke nearer the street's middle than its own face is in the street
    for side, face in (("R", face_r), ("L", face_l)):          # both rules (for nearest outward: the mirrored street)
        if out[side][0] == "measured" and abs(out[side][1] - mid) < abs(out[side][1] - face):
            out[side] = ["not printed", np.nan, np.nan, True]
    if bool((unseen & (t >= reach_r - step) & (t <= mid)).any()):
        out["R"][:3] = ["not observed", np.nan, np.nan]
    if bool((unseen & (t >= mid) & (t <= reach_l + step)).any()):
        out["L"][:3] = ["not observed", np.nan, np.nan]
    return {k: tuple(v) for k, v in out.items()}


# engineering: the columns of the station table
STATION_COLUMNS = ["seg", "seg_id", "street", "s_ft", "side", "state", "face_ft", "edge_ft", "offset_ft",
                   "scale_ft_per_px", "face_x_ft", "face_y_ft", "face_px", "face_py", "edge_px", "edge_py", "stroke_px",
                   "rule", "width_ft", "kind"]


def _stations(segs, polys: np.ndarray) -> pd.DataFrame:
    """today's stations: every STATION_FT along each segment's centre line, with each side's block (the block of the
    side's nearest face point within half a station along the line; -1 when there is none)"""
    if not len(segs.face_pts) or not len(polys):
        return pd.DataFrame(columns=["seg", "s_ft", "block_L", "block_R"])
    fp = shapely.points(segs.face_pts)
    _, block = shapely.STRtree(polys).query_nearest(fp, all_matches=False)
    lines = segs.centre[segs.face_seg]
    tan = _unit_tangent(lines, segs.order)
    on = shapely.get_coordinates(shapely.line_interpolate_point(lines, segs.order))
    v = segs.face_pts - on
    left = tan[:, 0] * v[:, 1] - tan[:, 1] * v[:, 0] > 0
    big = float(np.ceil(shapely.length(segs.centre).max() + 2 * STATION_FT))
    seg_ids = np.unique(segs.face_seg)
    s_list, seg_list = [], []
    for m in seg_ids:
        s = np.arange(STATION_FT / 2, shapely.length(segs.centre[m]), STATION_FT)
        s_list.append(s)
        seg_list.append(np.full(len(s), m))
    st_s = np.concatenate(s_list) if s_list else np.zeros(0)
    st_seg = np.concatenate(seg_list) if seg_list else np.zeros(0, int)
    out = {"seg": st_seg, "s_ft": st_s}
    for side, mask in (("L", left), ("R", ~left)):
        key = segs.face_seg[mask] * big + segs.order[mask]
        order = np.argsort(key, kind="stable")
        key, blk = key[order], block[mask][order]
        want = st_seg * big + st_s
        found = np.full(len(want), -1)
        if len(key):
            j = np.searchsorted(key, want)
            for cand in (np.clip(j - 1, 0, len(key) - 1), np.clip(j, 0, len(key) - 1)):
                near = np.abs(key[cand] - want) <= STATION_FT / 2
                better = near & (found < 0)
                found[better] = blk[cand[better]]
        out[f"block_{side}"] = found
    return pd.DataFrame(out)


def _segment_nodes(seg_ids: np.ndarray) -> list[tuple[set, str]]:
    """per segment (its cnn), its two nodes and its street's name, from streets.parquet (the first row of a cnn)"""
    s = place_inputs._streets()
    rows: dict[str, tuple[set, str]] = {}
    for cnn, f, t, name in zip(s["cnn"].astype(str), s["f_node_cnn"], s["t_node_cnn"], s["streetname"]):
        if cnn not in rows:
            rows[cnn] = ({n for n in (_node(f), _node(t)) if n}, name if isinstance(name, str) else "")
    return [rows.get(str(k), (set(), "")) for k in seg_ids]


def cut_stations(series: str, sheet: str, p: Placed) -> pd.DataFrame:
    """The cuts across today's streets under placement `p`, one row per station and side with a face (STATION_COLUMNS).

    * Stations: every STATION_FT along each of today's street segments (`inputs.segments`).  A side (L: left of the
      centre line's direction) has a face at a station when one of today's block-side points of that side lies
      within half a station along the line; its block is that point's block.
    * Today's face: where the cut (the line across the street, perpendicular to the centre line) enters that block,
      if this segment's centre line is the nearest there (the rule `inputs.segments` assigns block sides by);
      its reach on that side: half the block's depth along the cut beyond the face.  A side with no face is no
      unit; the cut there takes the segment's own face on that side elsewhere (its median, rule "pairs, far face
      from the segment"), or with none mirrors the other side (rule "nearest outward"; see `_channel`).
    * The street's own width: face to face (with the segment's far face where one side has none here); with no far
      face at all, the median width of the segments sharing a node with this one that have both faces, of the same
      street name, else of the same street class; a side with no width is "not observed (no width)".  A printed edge farther from today's face than that width is not this
      street's edge (ruling P8): "not printed".  `kind` splits "not printed" (ruling P9): NO_INK (no ink on that
      side of the street's middle within the cut) or NOT_EDGE (ink there, but not this street's edge).
    * The cut is carried to the page by `p` at the station (its page position and the page direction and scale of
      the cut there, SCALE_STEP_FT either way), and the profile is the erased page's ink probability every
      PROFILE_STEP_PX along it (bilinear); `_channel` reads the printed edges.
    * offset_ft: printed edge less today's face, across the street (+ toward L), at the station's local scale (ft
      per page px along the cut); stroke_px: the width of the printed edge's stroke along the cut (a diagnostic)."""
    keep = frame_cut(series, sheet)
    page = erased_page(series, sheet)
    shape = keep.shape
    p_ink, _ = ink_probability(page)
    area = _page_area(p, shape)
    segs = place_inputs.segments(series, area, FACE_STEP_FT)
    lots = series_lots(series)
    near = lots[lots.intersects(area)]
    polys = np.asarray(near.dissolve(by="block_num").geometry.values, dtype=object) if len(near) else np.zeros(0, object)
    st = _stations(segs, polys)
    if not len(st):
        return pd.DataFrame(columns=STATION_COLUMNS)
    lines = segs.centre[st["seg"].to_numpy()]
    s_ft = st["s_ft"].to_numpy(float)
    c = shapely.get_coordinates(shapely.line_interpolate_point(lines, s_ft))
    tan = _unit_tangent(lines, s_ft)
    nl = np.c_[-tan[:, 1], tan[:, 0]]
    face, depth = {}, {}
    seg_tree = shapely.STRtree(segs.centre)
    seg_of = st["seg"].to_numpy()
    for side, sign in (("L", 1.0), ("R", -1.0)):
        blk = st[f"block_{side}"].to_numpy()
        has = (blk >= 0) & np.isfinite(nl).all(1)
        e, x = np.full(len(st), np.nan), np.full(len(st), np.nan)
        e[has], x[has] = _face_crossings(c[has], sign * nl[has], polys[blk[has]])
        # the face is this street's: the cut enters the block where this segment's centre line is the nearest, as
        # inputs.segments assigns block sides (else the cut ran past the street's end to another street's block)
        hit = np.flatnonzero(np.isfinite(e))
        if len(hit):
            entry = c[hit] + sign * nl[hit] * e[hit, None]
            near = seg_tree.query_nearest(shapely.points(entry), all_matches=False)
            mine = np.zeros(len(hit), bool)
            mine[near[0]] = near[1] == seg_of[hit[near[0]]]
            e[hit[~mine]], x[hit[~mine]] = np.nan, np.nan
        face[side], depth[side] = e, x - e
    any_face = np.isfinite(face["L"]) | np.isfinite(face["R"])
    both = np.isfinite(face["L"]) & np.isfinite(face["R"])
    # a side with no face here takes the segment's own face on that side elsewhere (its median), else mirrors the
    # other side: the cut's extent and today's street there (ruling P7)
    seg_s = pd.Series(seg_of)
    far = {k: seg_s.map(pd.Series(face[k]).groupby(seg_of).median()).to_numpy(float) for k in ("L", "R")}
    far_depth = {k: seg_s.map(pd.Series(depth[k]).groupby(seg_of).median()).to_numpy(float) for k in ("L", "R")}
    dl = np.where(np.isfinite(face["L"]), face["L"], np.where(np.isfinite(far["L"]), far["L"], face["R"]))
    dr = np.where(np.isfinite(face["R"]), face["R"], np.where(np.isfinite(far["R"]), far["R"], face["L"]))
    kl = np.where(np.isfinite(face["L"]), depth["L"], np.where(np.isfinite(far["L"]), far_depth["L"], depth["R"]))
    kr = np.where(np.isfinite(face["R"]), depth["R"], np.where(np.isfinite(far["R"]), far_depth["R"], depth["L"]))
    one_far = ~both & np.isfinite(np.where(np.isfinite(face["L"]), far["R"], far["L"]))
    rule = np.where(both, RULES[0], np.where(one_far, RULES[1], RULES[2]))
    # the street's own width (ruling P8): face to face; with no far face at all, the median width of the segments
    # sharing a node with this one that have both faces, of the same street name (else of the same street class);
    # NaN when there is none
    width = np.where(rule != RULES[2], dl + dr, np.nan)
    seg_width = pd.Series((face["L"] + face["R"])[both]).groupby(seg_of[both]).median()
    lone = np.unique(seg_of[any_face & (rule == RULES[2])])
    if len(lone) and len(seg_width):
        info = _segment_nodes(segs.seg_id)
        known = seg_width.index.to_numpy()
        for m in lone:
            nodes_m, name_m = info[m]
            touching = [k for k in known if k != m and nodes_m & info[k][0]]
            same = ([k for k in touching if name_m and info[k][1] == name_m]
                    or [k for k in touching if segs.street_class[k] == segs.street_class[m]])
            if same:
                width[(seg_of == m) & (rule == RULES[2])] = float(np.median(seg_width[same]))
    idx = np.flatnonzero(any_face)
    pts = np.vstack([c[idx], c[idx] + SCALE_STEP_FT * nl[idx], c[idx] - SCALE_STEP_FT * nl[idx]])
    pg = p.to_page(pts).reshape(3, len(idx), 2)
    cp = pg[0]
    dpx = (pg[1] - pg[2]) / (2 * SCALE_STEP_FT)                     # page px per ft along the cut, toward L
    px_per_ft = np.hypot(dpx[:, 0], dpx[:, 1])
    e = dpx / np.where(px_per_ft > 0, px_per_ft, np.nan)[:, None]
    scale = 1.0 / px_per_ft                                         # ft per page px along the cut
    names = _street_names()
    h, w = shape
    rows = []
    for j, i in enumerate(idx):
        sides = [sd for sd in ("L", "R") if np.isfinite(face[sd][i])]
        base = {"seg": int(st["seg"].iat[i]), "seg_id": str(segs.seg_id[st["seg"].iat[i]]), "s_ft": float(s_ft[i]),
                "scale_ft_per_px": float(scale[j])}
        base["street"] = names.get(base["seg_id"], "")
        f_t = {"L": dl[i] / scale[j], "R": -dr[i] / scale[j]}                      # today's faces, px along the cut
        reach_l, reach_r = (dl[i] + kl[i] / 2) / scale[j], -(dr[i] + kr[i] / 2) / scale[j]
        ok = np.isfinite(cp[j]).all() and np.isfinite(scale[j])
        if ok:
            t0 = np.floor(reach_r / PROFILE_STEP_PX) * PROFILE_STEP_PX
            t = np.arange(t0, reach_l + PROFILE_STEP_PX, PROFILE_STEP_PX)
            q = cp[j] + t[:, None] * e[j]
            inside = (q[:, 0] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] >= 0) & (q[:, 1] <= h - 1)
            obs = inside.copy()
            qi = np.round(q[inside]).astype(int)
            obs[inside] = keep[qi[:, 1], qi[:, 0]]
            prob = map_coordinates(p_ink, [q[:, 1], q[:, 0]], order=1, mode="constant", cval=0.0)
            prob = np.where(obs, prob, 0.0)
            got = _channel(prob, obs, t0, PROFILE_STEP_PX, f_t["R"], f_t["L"], reach_r, reach_l, rule[i])
        else:
            got = {"L": ("not observed", np.nan, np.nan, False), "R": ("not observed", np.nan, np.nan, False)}
        for sd in sides:
            state, edge, stroke, has_ink = got[sd]
            kind = ""
            if state != "not observed" and not np.isfinite(width[i]):
                state = "not observed (no width)"
            elif state == "measured" and abs(edge - f_t[sd]) * scale[j] > EDGE_WITHIN_WIDTHS * width[i]:
                state = "not printed"                           # ruling P8: not this street's edge
            if state == "not printed":
                kind = NOT_EDGE if has_ink else NO_INK
            d_ft = dl[i] if sd == "L" else -dr[i]
            fw = c[i] + d_ft * nl[i]
            fpx = cp[j] + f_t[sd] * e[j] if ok else np.array([np.nan, np.nan])
            epx = cp[j] + edge * e[j] if ok else np.array([np.nan, np.nan])
            rows.append({**base, "side": sd, "state": state, "face_ft": float(d_ft),
                         "edge_ft": float(edge * scale[j]), "offset_ft": float((edge - f_t[sd]) * scale[j]),
                         "face_x_ft": float(fw[0]), "face_y_ft": float(fw[1]), "face_px": float(fpx[0]),
                         "face_py": float(fpx[1]), "edge_px": float(epx[0]), "edge_py": float(epx[1]),
                         "stroke_px": float(stroke), "rule": str(rule[i]), "width_ft": float(width[i]),
                         "kind": kind})
    return pd.DataFrame(rows, columns=STATION_COLUMNS)


# engineering: the columns of the unit table
UNIT_COLUMNS = ["seg_id", "street", "side", "x_ft", "y_ft", "state", "stations", "cuts", "offset_ft",
                "street_offset_ft", "width_diff_ft", "x_px", "y_px", "face_px", "rule", "not_printed_kind"]


def _majority(states: pd.Series) -> str:
    counts = states.value_counts()
    return max(STATES, key=lambda s: (counts.get(s, 0), -STATES.index(s)))


def _mode(v: pd.Series) -> str:
    """the most common value ("" when there is none; ties by sort order)"""
    if not len(v):
        return ""
    c = v.value_counts()
    return sorted(c[c == c.max()].index)[0]


def units(stations: pd.DataFrame) -> pd.DataFrame:
    """The units (one side of one of today's street segments) from the station table: the state most of its stations
    have (ties in STATES order); `stations` (the stations that gave an edge) and `offset_ft` (their median offset);
    `cuts` (all its stations); `x_ft`, `y_ft` and `x_px`, `y_px` (today's face at its middle station, in the world
    and on the page); `face_px` (today's face on the page at each station, in order along the street); `rule` (the
    rule most of its stations used, RULES) and `not_printed_kind` (the kind most of its "not printed" stations
    have, NO_INK or NOT_EDGE; "" with none); and per
    segment, from the stations where both sides gave an edge, the medians of the street offset (the mean of the two
    sides' offsets) and the width difference (L less R), NaN unless both sides' units are measured."""
    if not len(stations):
        return pd.DataFrame(columns=UNIT_COLUMNS)
    rows = []
    both = stations[stations["state"] == "measured"].pivot_table(index=["seg", "s_ft"], columns="side",
                                                                  values="offset_ft", aggfunc="first")
    for k in ("L", "R"):
        if k not in both:
            both[k] = np.nan
    both = both.dropna()
    seg_street = ((both["L"] + both["R"]) / 2).groupby(level="seg").median()
    seg_width = (both["L"] - both["R"]).groupby(level="seg").median()
    for (seg, side), g in stations.groupby(["seg", "side"], sort=True):
        g = g.sort_values("s_ft")
        got = g[g["state"] == "measured"]
        m = g.iloc[len(g) // 2]
        rows.append({"seg": seg, "seg_id": g["seg_id"].iat[0], "street": g["street"].iat[0], "side": side,
                     "x_ft": float(m["face_x_ft"]), "y_ft": float(m["face_y_ft"]), "state": _majority(g["state"]),
                     "stations": int(len(got)), "cuts": int(len(g)),
                     "offset_ft": float(got["offset_ft"].median()) if len(got) else np.nan,
                     "x_px": float(m["face_px"]), "y_px": float(m["face_py"]),
                     "face_px": g[["face_px", "face_py"]].to_numpy(float),
                     "rule": g["rule"].value_counts().index[0] if len(g) else "",
                     "not_printed_kind": _mode(g.loc[g["state"] == "not printed", "kind"])})
    df = pd.DataFrame(rows)
    measured = df[df["state"] == "measured"].groupby("seg")["side"].nunique()
    whole = set(measured[measured == 2].index)
    df["street_offset_ft"] = [seg_street.get(s, np.nan) if s in whole else np.nan for s in df["seg"]]
    df["width_diff_ft"] = [seg_width.get(s, np.nan) if s in whole else np.nan for s in df["seg"]]
    return df[UNIT_COLUMNS].reset_index(drop=True)


def street_cuts(series: str, sheet: str, p: Placed) -> pd.DataFrame:
    """THE SCORE's units under placement `p`: one row per side of one of today's street segments (UNIT_COLUMNS; see
    `cut_stations` and `units`)."""
    return units(cut_stations(series, sheet, p))


def _spread(v: np.ndarray, xy: np.ndarray, tile_ft: float) -> dict:
    """median, p90 and max of v, the median's and p90's tile intervals"""
    v = np.asarray(v, float)
    if not len(v):
        return {"n": 0, "median": None, "median_interval": [None, None], "p90": None, "p90_interval": [None, None],
                "max": None}
    return {"n": int(len(v)), "median": _num(np.median(v)),
            "median_interval": [_num(x) for x in tile_interval(v, xy, tile_ft)],
            "p90": _num(_p90(v)), "p90_interval": [_num(x) for x in tile_interval(v, xy, tile_ft, stat=_p90)],
            "max": _num(v.max())}


def summarise_cuts(df: pd.DataFrame, tile_ft: float) -> dict:
    """A sheet's block-boundary offsets (ft, absolute) over its measured units, and per segment measured on both
    sides its absolute street offset and width difference: median, p90 and max, with tile intervals on the median
    and p90; the units' counts by state, the measured share (measured over the units observed: neither "not
    observed" state; ruling P10), the "not printed" ones by kind (ruling P9) and all by rule (ruling P7); and the
    WORST_STREETS worst by median absolute offset: named streets pooled, unnamed segments' units one by one."""
    m = df[df["state"] == "measured"]
    xy = m[["x_ft", "y_ft"]].to_numpy(float)
    seg = m.dropna(subset=["street_offset_ft"]).groupby("seg_id").agg(
        street=("street_offset_ft", "first"), width=("width_diff_ft", "first"), x=("x_ft", "mean"),
        y=("y_ft", "mean"))
    sxy = seg[["x", "y"]].to_numpy(float)
    worst = []
    if len(m):
        a = m.assign(a=m["offset_ft"].abs())
        named = a[a["street"].astype(str).str.strip() != ""]
        by = named.groupby("street")["a"].agg(["median", "size"])
        worst = [{"street": k, "seg_id": None, "median_abs_offset_ft": float(r["median"]), "units": int(r["size"])}
                 for k, r in by.iterrows()]
        worst += [{"street": "", "seg_id": str(r["seg_id"]), "median_abs_offset_ft": float(r["a"]), "units": 1}
                  for _, r in a[a["street"].astype(str).str.strip() == ""].iterrows()]   # unnamed: one by one
        worst = sorted(worst, key=lambda w: (-w["median_abs_offset_ft"], -w["units"], w["street"],
                                             w["seg_id"] or ""))[:WORST_STREETS]
        for w in worst:
            w["median_abs_offset_ft"] = _num(w["median_abs_offset_ft"])
    npr = df[df["state"] == "not printed"]
    observed = int((~df["state"].isin(["not observed", "not observed (no width)"])).sum())
    return {"units": int(len(df)), "states": {s: int((df["state"] == s).sum()) for s in STATES},
            "measured_share": _num(len(m) / observed) if observed else None,
            "not_printed": {k: int((npr["not_printed_kind"] == k).sum()) for k in (NO_INK, NOT_EDGE)},
            "rules": {r: int((df["rule"] == r).sum()) for r in RULES},
            "offset_ft": _spread(m["offset_ft"].abs().to_numpy(), xy, tile_ft),
            "street_offset_ft": _spread(seg["street"].abs().to_numpy(), sxy, tile_ft),
            "width_diff_ft": _spread(seg["width"].abs().to_numpy(), sxy, tile_ft),
            "worst_streets": worst}


def compare_cuts(ref: pd.DataFrame, cand: pd.DataFrame, tile_ft: float) -> dict:
    """Ruling P10: a candidate placement's cuts (`street_cuts`) against a reference's, on the units measured under
    `ref` (matched by seg_id and side).  A unit not measured under `cand` counts as beyond the worst (+inf), so a
    placement that loses units never scores better for it.  The candidate's absolute offsets' median and p90 (ft;
    inf once the dropout share reaches that quantile), the dropouts (count and share), and on the units measured
    under both the paired difference |cand| - |ref| (ft): its median with a tile interval (by the ref units'
    xy).  Standard JSON: a quantile that falls among the dropouts is null, with `median_in_dropouts` /
    `p90_in_dropouts` true beside it."""
    r = ref[ref["state"] == "measured"].set_index(["seg_id", "side"])
    c = cand[cand["state"] == "measured"].set_index(["seg_id", "side"])["offset_ft"]
    got = c.reindex(r.index)
    a = np.where(got.notna(), got.abs(), np.inf)
    both = got.notna().to_numpy()
    diff = (got.abs() - r["offset_ft"].abs()).to_numpy()[both]
    xy = r[["x_ft", "y_ft"]].to_numpy(float)[both]
    n = len(r)
    lo, hi = tile_interval(diff, xy, tile_ft) if len(diff) else (float("nan"), float("nan"))
    med = float(np.median(a)) if n else float("nan")
    p90 = float(np.percentile(a, 90, method="inverted_cdf")) if n else float("nan")
    return {"units": int(n), "dropouts": int(n - both.sum()),
            "dropout_share": round(float(n - both.sum()) / n, 4) if n else None,
            "median_ft": _num(med), "median_in_dropouts": bool(np.isinf(med)),
            "p90_ft": _num(p90), "p90_in_dropouts": bool(np.isinf(p90)),
            "paired_diff_ft": {"n": int(len(diff)), "median": _num(np.median(diff)) if len(diff) else None,
                               "median_interval": [_num(lo), _num(hi)]}}


def reads_in_blocks(series: str, sheet: str, p: Placed) -> dict:
    """The share of the sheet's block-number reads matched to a block (`inputs.reads`: those with a block polygon),
    at a page px on kept paper, whose px `p` places inside its own block (the union of its block polygons); and the
    count.  It catches what the cuts cannot see: a shift by one whole block on a regular grid aligns every street."""
    keep = frame_cut(series, sheet)
    rs = [r for r in sheet_reads(series, sheet) if r.kind == "block_number" and r.block_poly is not None]
    px = np.array([r.page_xy for r in rs], float).reshape(-1, 2)
    on = _on_map(keep, px)
    rs, px = [r for r, o in zip(rs, on) if o], px[on]
    if not rs:
        return {"reads": 0, "inside": 0, "share": None}
    w = p.to_world(px)
    inside = int(sum(bool(np.isfinite(q).all() and shapely.covers(r.block_poly, shapely.Point(q)))
                     for r, q in zip(rs, w)))
    return {"reads": len(rs), "inside": inside, "share": _num(inside / len(rs))}


def distance_ft(a: Placed, b: Placed, series: str, sheet: str) -> dict:
    """How far apart two placements put today's block faces on the page, in ft: per block-side point of today's lots
    that both put on kept paper (`fixed_sides`), the page distance between a's and b's px, at b's local scale there
    (ft per px, sqrt |det| of b's px -> ft map over one px); median, p90 and max, and the count."""
    sides = fixed_sides(series, sheet, [a, b])
    if not len(sides.pts):
        return {"points": 0, "median": None, "p90": None, "max": None}
    pa, pb = a.to_page(sides.pts), b.to_page(sides.pts)
    w0 = b.to_world(pb)
    wx, wy = b.to_world(pb + [1.0, 0.0]) - w0, b.to_world(pb + [0.0, 1.0]) - w0
    scale = np.sqrt(np.abs(wx[:, 0] * wy[:, 1] - wx[:, 1] * wy[:, 0]))
    d = np.hypot(*(pa - pb).T) * scale
    return {"points": int(len(d)), "median": _num(np.median(d)), "p90": _num(_p90(d)), "max": _num(d.max())}

# ---- the baseline file -------------------------------------------------------------------------------------------

def _num(x) -> float | None:
    x = float(x)
    return round(x, 4) if np.isfinite(x) else None


def _p90(v):
    return np.percentile(v, 90)


def measure_sheet(series: str, sheet: str, p: Placed, label: str, stations: pd.DataFrame | None = None) -> dict:
    """The measures of one sheet under placement `p` (named `label`) that need no second sheet, each with its tile
    interval.  THE SCORE: `boundaries` (`summarise_cuts` of `street_cuts`; `stations`, if given, is `cut_stations`
    of the same placement) and `reads_in_blocks` beside it.  Debugging aids: fit to print on its fixed side set,
    print to lines (its ink side), and M2.  M1 needs a twin scan of the sheet (the same print scanned twice); the
    2000 sheets have none, and their overlaps with neighbouring sheets do not match (p01/p08, p02/p07, p05/p13 under
    today's placement: 0-7 windows, median peak about 0.06, shifts of 100-300 ft: failed matches)."""
    shape = frame_cut(series, sheet).shape
    if stations is None:
        stations = cut_stations(series, sheet, p)
    boundaries = summarise_cuts(units(stations), TILE_FT)
    in_blocks = reads_in_blocks(series, sheet, p)
    sides = fixed_sides(series, sheet, [p])
    d = fit_to_print(series, sheet, p, sides)
    fit = {"points": int(len(d)), "sides": int(len(np.unique(sides.sid))),
           "median_px": _num(np.median(d)) if len(d) else None, "within": {}}
    for k in FIT_WITHIN_PX:
        hit = (d <= k).astype(float)
        lo, hi = tile_interval(hit, sides.pts, TILE_FT, stat=np.mean)
        fit["within"][str(k)] = {"share": _num(hit.mean()) if len(d) else None, "interval": [_num(lo), _num(hi)]}

    d, xy = print_to_lines(series, sheet, p)
    # share_at_cap: thin ink with none of today's lines running its way within the cap (roads inside one big lot,
    # text, shorelines)
    ink = {"ink_centres": int(len(d)), "share_at_cap": _num((d >= DIST_CAP_PX).mean()) if len(d) else None,
           "within": {}}
    for k in PRINT_WITHIN_PX:
        hit = (d <= k).astype(float)
        lo, hi = tile_interval(hit, xy, TILE_FT, stat=np.mean)
        ink["within"][str(k)] = {"share": _num(hit.mean()) if len(d) else None, "interval": [_num(lo), _num(hi)]}

    lines = straight_lines(series, sheet)
    bend = bend_ft(lines, p)
    m2 = {"lines": len(lines)}
    if lines:
        ends = p.to_world(np.vstack([np.vstack([ln.p0, ln.p1]) for ln in lines])).reshape(-1, 2, 2)
        mids = ends.mean(1)
        m2.update({"len_ft_median": _num(np.median(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1))),
                   "bend_ft": {"median": _num(np.median(bend)),
                               "median_interval": [_num(x) for x in tile_interval(bend, mids, TILE_FT)],
                               "p90": _num(_p90(bend)),
                               "p90_interval": [_num(x) for x in tile_interval(bend, mids, TILE_FT, stat=_p90)]}})

    return {"series": series, "sheet": sheet, "placement": label, "ft_per_px": _num(p.ft_per_px(shape)),
            "tile_ft": TILE_FT, "boundaries": boundaries, "reads_in_blocks": in_blocks, "fit_to_print": fit,
            "print_to_lines": ink, "m2": m2}


def stations_path(series: str, sheet: str, against: str = "today") -> Path:
    """the station table of a sheet's cuts under a placement, beside its baseline file"""
    return baseline_path(series, sheet, against).with_suffix(".cuts.parquet")


def write_baseline(series: str, sheet: str, against: str = "today") -> tuple[Path, dict]:
    """measure_sheet of the placement `against` (AGAINST: today's, or today's before the warp), written to
    data/place/<AGAINST folder>/<series>/<sheet>.json, with its cuts' station table beside it (.cuts.parquet) and
    the offsets picture (look.street_offsets) at look_path."""
    from sfzmaps.place import look

    p = placement(series, sheet, against)
    stations = cut_stations(series, sheet, p)
    out = measure_sheet(series, sheet, p, against, stations=stations)
    path = baseline_path(series, sheet, against)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    stations.to_parquet(stations_path(series, sheet, against))
    look.street_offsets(series, sheet, units(stations), look_path(series, sheet, against), label=against)
    return path, out


# ---- the eye check of the score: printed crossings against marks by eye -----------------------------------------

def marks_path(series: str) -> Path:
    """the crossing marks by eye (a hand-made input): sheet, crossing, street_a, street_b, marker, px, py (page px of
    the erased page: a crop's px plus its origin, see scripts/place_crossing_crops.py)"""
    return config.INPUTS_DIR / series / "crossing_marks.csv"


def marks_dir(series: str) -> Path:
    return config.DATA_DIR / "place" / "marks" / series


def _node(v) -> str:
    """a node cnn as text ('26132000.0' -> '26132000'); '' when missing"""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    try:
        return str(int(float(v)))
    except (TypeError, ValueError):
        return str(v).strip()


def _arm_middle_line(stations: pd.DataFrame, seg_id: str, at_start: bool, length_ft: float):
    """One arm of a crossing (a segment ending at the crossing's node): a total-least-squares line through the
    middles (page px) of the printed edges at its stations nearest the node, the half of the segment on the node's
    side, where both sides gave an edge; with the stations' median local scale.  None with fewer than two."""
    g = stations[(stations["seg_id"] == seg_id) & (stations["state"] == "measured")]
    near = g["s_ft"] <= length_ft / 2 if at_start else g["s_ft"] >= length_ft / 2
    g = g[near]
    if g.empty:
        return None
    both = g.pivot_table(index=["seg", "s_ft"], columns="side", values=["edge_px", "edge_py", "scale_ft_per_px"],
                         aggfunc="first").dropna()
    if len(both) < 2 or "L" not in both["edge_px"] or "R" not in both["edge_px"]:
        return None
    mid = np.c_[(both["edge_px"]["L"] + both["edge_px"]["R"]) / 2, (both["edge_py"]["L"] + both["edge_py"]["R"]) / 2]
    if np.ptp(mid, axis=0).max() <= 0:
        return None
    c, d, _ = tls(mid)
    return c, d, float(np.median(both["scale_ft_per_px"].to_numpy()))


def _meet(a, b) -> np.ndarray | None:
    """where two lines (centre, direction) meet; None when they are parallel"""
    (ca, da), (cb, db) = a, b
    m = np.c_[da, -db]
    if abs(np.linalg.det(m)) < 1e-9:
        return None
    s = np.linalg.solve(m, cb - ca)
    return ca + s[0] * da


def _px_ft(d_px: list[float], d_ft: list[float]) -> dict:
    if not d_px:
        return {"n": 0, "median_px": None, "p90_px": None, "median_ft": None, "p90_ft": None}
    return {"n": len(d_px), "median_px": _num(np.median(d_px)), "p90_px": _num(_p90(d_px)),
            "median_ft": _num(np.median(d_ft)), "p90_ft": _num(_p90(d_ft))}


# measure-definition: ruling P12, what the eye check covers
MARKS_COVER = ("clean crossings only, each with its four corners' blocks printed on kept paper (the crop script's "
               "picks); it tests the printed street middles where streets meet, not the streets' widths; one-sided "
               "streets and curved streets away from crossings are not covered")


def _printed_crossing(arms: list) -> np.ndarray | None:
    """Where the arms' middle lines meet (ruling P12): every pair of arms whose lines cross, ranked by how well
    conditioned the crossing is (|sin| of the angle between the lines), and the mean of the two best (one when
    there is only one).  A straight street's two arms are near parallel and rank last; a street that bends at the
    crossing pairs its own arms too."""
    found = []
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            (ca, da), (cb, db) = arms[i][:2], arms[j][:2]
            cond = abs(da[0] * db[1] - da[1] * db[0])
            meet = _meet((ca, da), (cb, db))
            if meet is not None:
                found.append((-cond, i, j, meet))
    if not found:
        return None
    found.sort(key=lambda f: f[:3])
    return np.mean([f[3] for f in found[:2]], axis=0)


def marks_check(series: str) -> dict:
    """The eye check of the score (spec "The score", issue #69 Task 9; ruling P12).  Per marked crossing of
    crossing_marks.csv: the measure's printed crossing on today's placement's cuts (the station table beside
    today's baseline, made when missing) against each marker's mark; and marker against marker.  Each arm (a
    segment of either street ending at the crossing's node) is fitted alone (`_arm_middle_line`), and the printed
    crossing is where the arms' middle lines meet (`_printed_crossing`), measured only with an arm of each of the
    two named streets (else "not measured", naming the street with no printed middle line).  The median and p90 of both in px, and in
    ft at the stations' local scale; the same over the crossings every marker called good (`confidence` starting
    "good"), when the file has that column; and `covers` (MARKS_COVER).  Written to
    data/place/marks/<series>/marks_check.json."""
    path = marks_path(series)
    marks = pd.read_csv(path, dtype=str) if path.exists() else pd.DataFrame(
        columns=["sheet", "crossing", "street_a", "street_b", "marker", "px", "py"])
    streets = place_inputs._streets()
    f_nodes, t_nodes = streets["f_node_cnn"].map(_node), streets["t_node_cnn"].map(_node)
    names = streets["streetname"].where(streets["streetname"].notna(), "").astype(str)
    cnn = streets["cnn"].astype(str)
    lengths = shapely.length(np.asarray(streets.geometry.values, dtype=object))
    per = []
    for sheet, by_sheet in marks.groupby("sheet", sort=True):
        st_path = stations_path(series, sheet, "today")
        stations = pd.read_parquet(st_path) if st_path.exists() else cut_stations(series, sheet, today(series, sheet))
        stations["seg_id"] = stations["seg_id"].astype(str)
        for crossing, g in by_sheet.groupby("crossing", sort=True):
            node = _node(crossing)
            rec = {"sheet": sheet, "crossing": str(crossing), "street_a": g["street_a"].iat[0],
                   "street_b": g["street_b"].iat[0], "marks": int(len(g))}
            if "confidence" in g:
                rec["good"] = bool(g["confidence"].fillna("").str.strip().str.lower().str.startswith("good").all())
            rows = np.flatnonzero(((f_nodes == node) | (t_nodes == node)).to_numpy()
                                  & names.isin([rec["street_a"], rec["street_b"]]).to_numpy())
            fitted = [(names.iat[k], _arm_middle_line(stations, cnn.iat[k], f_nodes.iat[k] == node,
                                                      float(lengths[k]))) for k in rows]
            arms = [a for _, a in fitted if a is not None]
            rec["arms"] = len(arms)
            # an arm of each street: two arms of one street meet only where it bends, nothing fixes the point
            # along it
            missing = [rec[k] for k in ("street_a", "street_b")
                       if not any(nm == rec[k] and a is not None for nm, a in fitted)]
            meet = _printed_crossing(arms) if not missing else None
            scale = float(np.median([a[2] for a in arms])) if arms else float(np.median(stations["scale_ft_per_px"]))
            rec["scale_ft_per_px"] = scale
            pts = g[["px", "py"]].astype(float).to_numpy()
            rec["measure_px"] = [_num(v) for v in meet] if meet is not None else None
            if meet is None:
                rec["why"] = (f"no printed middle line for {' and '.join(missing)}" if missing
                              else "the arms' middle lines do not meet")
            else:
                rec["measure_vs_marks_px"] = [_num(v) for v in np.hypot(*(pts - meet).T)]
            rec["marker_vs_marker_px"] = [_num(np.hypot(*(pts[i] - pts[j]))) for i in range(len(pts))
                                          for j in range(i + 1, len(pts))]
            per.append(rec)

    def stats(recs: list) -> dict:
        vs = [(d, d * r["scale_ft_per_px"]) for r in recs for d in r.get("measure_vs_marks_px", [])]
        mm = [(d, d * r["scale_ft_per_px"]) for r in recs for d in r["marker_vs_marker_px"]]
        return {"crossings": len(recs), "measured": sum(r["measure_px"] is not None for r in recs),
                "measure_vs_marks": _px_ft([v[0] for v in vs], [v[1] for v in vs]),
                "marker_vs_marker": _px_ft([v[0] for v in mm], [v[1] for v in mm])}

    out = {"series": series, "marks": str(path), "covers": MARKS_COVER, **stats(per)}
    if per and "good" in per[0]:
        out["good_only"] = stats([r for r in per if r.get("good")])
    out["per_crossing"] = per
    folder = marks_dir(series)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "marks_check.json").write_text(json.dumps(out, indent=1))
    return out
