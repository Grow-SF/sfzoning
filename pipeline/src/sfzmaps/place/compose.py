"""Each sheet's composite placement and its `data/warp/<series>/<sheet>/` files (design §7).

A sheet's page px p is placed by its stitch, then by the whole's warp:
- the stitch: frame ft f = sim(p) + bend(p) (frame ft = world ft), the bend the joint fit's own kernel sum over the
  sheet's tie ends (`exact_bend`; the 50 px bend grid of `stitched.Stitched` is not used).  The correction grid reads
  the stitch's inverse through a grid of its own (`stitch_levels`), evaluated exactly once per node, its error measured
  and counted in the rule;
- the whole's warp: the frame px r = gb^-1(f) is a px of the whole's page, and the world point is gb(r') with
  r' + c(r') = r, c the whole's correction (frame px) and gb = `FrameGrid.base()`.
Past the whole's fitted grid, c is held at its edge value (`clamped_u`: the bilinear value at the nearest point of the
grid), so paper beyond the grid moves rigidly with the nearest fitted edge and no step appears in a sheet; inside the
grid this is the approved placement.  `transform.Correction` keeps its 0 outside the grid for every other reader.

* `Composite(sim, bend, grid, whole)`: `to_frame` and `to_world` (page px -> world ft);
* `edge_shifts`: how far the kept paper lands past each of the page's own edges on the base placement (sim);
* `sheet_correction`: the per-sheet correction over the page grown by the pad, its node spacing halved until it holds
  the composite within `ERROR_TARGET_PX`;
* `base_transform`: the sim as today's `transform.json` holds a placement (its four page corners);
* `write_sheet`: the sheet's folder in today's per-sheet format (`correction.npz` with today's keys and dtypes,
  deflated; `scores.json`; the four warp files through `apply.warp_with_correction`; `transform.json` last), the same
  bytes each run;
* `stitch_record`: what `scores.json` records of the sheet's stitch.
"""
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.ndimage import map_coordinates

from sfzmaps import config
from sfzmaps.place import finefit, stitched, warpkind
from sfzmaps.place.crossings import save_npz
from sfzmaps.place.similarity import Similarity
from sfzmaps.place.stitch import JointFit
from sfzmaps.place.whole import FrameGrid
from sfzmaps.sheetwarp import apply
from sfzmaps.sheetwarp.sheet import Sheet
from sfzmaps.transform import GCP, Correction, SheetTransform

ERROR_TARGET_PX = 1 / math.sqrt(12)   # measure-definition: the spread of a point anywhere within one px
SAMPLE_EVERY_PX = 4                   # engineering: the quarter-subsampled grid the grid error and the edge shifts are
                                      # measured on; it decides only where they are measured
START_FRACTION = 0.5                  # engineering: (design §7) the correction grid starts at half the whole's node
                                      # spacing in the sheet's page px; the halving trades file size only
MIN_SPACING_PX = 1.0                  # measure-definition: the floor, the last attempt (made at exactly this spacing
                                      # when a halving drops below it; failing it refuses the sheet, since a step in the
                                      # placement never meets the rule).  One page px: the tile warp reads the
                                      # correction only at whole canvas px (apply._resampled_by), and nodes 1 px apart
                                      # from the whole px -pad sit on every one of them, where the grid holds the
                                      # composite exactly (float32 aside): no finer grid changes what the warp reads
BEND_CHUNK = 1 << 15                  # engineering: points per block of the bend's kernel sum (memory only)
BAND_NODES = 1 << 20                  # engineering: grid nodes evaluated and compared at once (memory only: each
                                      # node's value is its own, so the bands give the same values as one call)
KIND = warpkind.STITCHED              # correction.npz's kind and transform.json's placement
CHOSEN = "stitched whole"             # scores.json's chosen
STITCH_KEYS = ("ties", "group", "untied", "summed_weight")
WHOLE_KEYS = ("stages", "settled", "floor_px")


def clamped_u(corr: Correction, p) -> np.ndarray:
    """(n, 2) the correction at px p, bilinear between its nodes with the node coordinates clamped to the grid: inside
    the grid it is `corr.u`, outside it the value at the grid's nearest point (its edge value held outward)"""
    p = np.atleast_2d(np.asarray(p, float))
    rows_n, cols_n = corr.grid.shape[1:]
    rows = np.clip((p[:, 1] - corr.origin[1]) / corr.spacing, 0.0, rows_n - 1)
    cols = np.clip((p[:, 0] - corr.origin[0]) / corr.spacing, 0.0, cols_n - 1)
    return np.stack([map_coordinates(corr.grid[k], [rows, cols], order=1, mode="nearest") for k in (0, 1)], -1)


class _Field:
    """a displacement field as the placements read one (`u(p)`)"""

    def __init__(self, u: Callable[[np.ndarray], np.ndarray]):
        self.u = u


def in_blocks(f: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """f (n, 2) -> (n, 2) evaluated on blocks of BEND_CHUNK points in turn, put back in order (the blocks are fixed by
    the points' order, so the same points give the same values every run, in any process).  No threads of its own:
    the exact bend is read only at the stitch grid's nodes (tens of thousands) and the kept paper's samples, and the stage
    runs the sheets side by side in processes (`place.stage`)"""
    def g(px: np.ndarray) -> np.ndarray:
        px = np.atleast_2d(np.asarray(px, float))
        if len(px) <= BEND_CHUNK:
            return np.asarray(f(px), float).reshape(-1, 2)
        return np.concatenate([np.asarray(f(px[i:i + BEND_CHUNK]), float).reshape(-1, 2)
                               for i in range(0, len(px), BEND_CHUNK)])
    return g


@dataclass
class Bend:
    """a sheet's bend (ft) at page px (`f`, (n, 2) -> (n, 2)); its length (ft): the distance over which it changes
    by its own size (the joint fit's Matern length), where the stitch grid starts (`stitch_levels`); and its tie ends
    (page px), where a bend of the rougher Matern families has its kinks (None: none known)"""
    f: Callable[[np.ndarray], np.ndarray]
    length_ft: float
    ends_px: np.ndarray | None = None

    def __call__(self, px: np.ndarray) -> np.ndarray:
        return self.f(px)


def exact_bend(fit: JointFit, sid: str) -> Bend | None:
    """the sheet's bend: the fit's own `bend_ft` (a kernel sum over the sheet's tie ends), in blocks, and the fit's
    length; None when the fit gives the sheet no bend (an untied sheet, or a fit without one)"""
    if not fit.bend or sid not in fit.ends:
        return None
    pos, _ = fit.ends[sid]                       # the tie ends in page ft (page px times the sheet's ft per px)
    return Bend(in_blocks(lambda px: fit.bend_ft(sid, px)), float(fit.hyper.ell_ft),
                np.asarray(pos, float) / fit.ft_per_px[sid])


def _no_bend(px: np.ndarray) -> np.ndarray:
    return np.zeros((len(np.atleast_2d(px)), 2))


class Composite:
    """A sheet's placement on today's map: its stitch into the frame, then the whole's correction (see the module).
    `bend` None: the stitch is the similarity alone.  `sid` only names the sheet in refusals."""

    def __init__(self, sim: Similarity, bend: Bend | None, grid: FrameGrid, whole: Correction,
                 sid: str | None = None):
        self.sim, self.bend, self.grid, self.whole, self.sid = sim, bend, grid, whole, sid
        self.gb = grid.base()
        # the stitch (page px <-> frame ft) and the whole's placement (world ft <-> the whole's px) as the approved
        # SheetFinal composed them; the stitch's page shape is only what stitched.save records, unused here
        self._stitch = stitched.Stitched(sim, _Field(_no_bend if bend is None else bend), (0, 0))
        self._whole = finefit.Corrected(self.gb, _Field(lambda p: clamped_u(whole, p)))

    @property
    def name(self) -> str:
        return self.sid or "the sheet"

    def to_frame(self, p) -> np.ndarray:
        """page px -> frame ft: sim(p) + bend(p)"""
        return self._stitch.to_world(p)

    def to_world(self, q) -> np.ndarray:
        """page px -> world ft: the whole's px r = gb^-1(to_frame(q)), then gb(r') with r' + c(r') = r (damped
        fixed-point steps on the clamped correction, best kept, as finefit.Corrected.to_world)"""
        return self._whole.to_world(self.gb.to_page(self.to_frame(q)))


def finals(fit: JointFit, grid: FrameGrid, whole: Correction) -> dict[str, Composite]:
    """every sheet's composite placement"""
    return {k: Composite(fit.sims[k], exact_bend(fit, k), grid, whole, sid=k) for k in fit.names}


def start_spacing_px(comp: Composite) -> float:
    """START_FRACTION of the whole's node spacing (frame px, GRID_SPACING) in this sheet's page px"""
    return START_FRACTION * float(comp.whole.spacing) * comp.grid.ft / comp.sim.scale_ft_per_px


# ---------------------------------------------------------------------------------------------- edges and pad
def kept_samples(keep: np.ndarray) -> np.ndarray:
    """(n, 2) page px (x, row): every SAMPLE_EVERY_PX px of kept paper and every px of its outline (kept px with a cut
    or off-page 4-neighbour), every piece and hole of the kept paper alike"""
    keep = np.asarray(keep, bool)
    every = np.zeros_like(keep)
    every[::SAMPLE_EVERY_PX, ::SAMPLE_EVERY_PX] = True
    outline = keep & ~ndimage.binary_erosion(keep, border_value=0)
    rows, cols = np.nonzero(keep & (every | outline))
    return np.c_[cols, rows].astype(float)


def edge_shifts(comp: Composite, keep: np.ndarray, shape: tuple[int, int]) -> dict[str, float]:
    """How far the kept paper lands past each of the page's own edges (px, >= 0): kept paper q (`kept_samples`) lands
    on the base canvas at p0 = sim^-1(comp.to_world(q)); each value is how far the farthest p0 lies past the first or
    last px row (top, bottom) or column (left, right) of the page"""
    h, w = (int(v) for v in shape)
    if tuple(np.shape(keep)) != (h, w):
        raise ValueError(f"{comp.name}: the kept paper is {np.shape(keep)}, the page {(h, w)}")
    q = kept_samples(keep)
    if not len(q):
        raise ValueError(f"{comp.name}: no kept paper to place")
    p0 = comp.sim.to_page(comp.to_world(q))
    if not np.isfinite(p0).all():
        raise ValueError(f"{comp.name}: the composite placement of its kept paper is not finite")
    return {"top": max(0.0, float(-p0[:, 1].min())), "bottom": max(0.0, float(p0[:, 1].max() - (h - 1))),
            "left": max(0.0, float(-p0[:, 0].min())), "right": max(0.0, float(p0[:, 0].max() - (w - 1)))}


# ------------------------------------------------------------------------------------------ the correction grid
@dataclass
class SheetCorrection:
    correction: Correction          # page px, nodes from (-pad, -pad) past the last px plus the pad
    spacing_px: float
    error_px: float                 # the total: stitch_error_px + grid_error_px (<= ERROR_TARGET_PX)
    pad_px: int
    edge_shift_px: dict[str, float]
    shape: tuple[int, int]          # the page (h, w) the grid covers
    grid_error_px: float = 0.0      # e_g: the correction grid's own sampling error, measured (against the stitch grid)
    stitch_error_px: float = 0.0    # e_s + 2 e_k: the stitch grid's measured error plus twice the bound of its bends


def canvas_samples(shape: tuple[int, int], pad: int) -> np.ndarray:
    """(n, 2) every SAMPLE_EVERY_PX px over the page grown by `pad` px on every side, its last row and column too"""
    h, w = shape
    xs = sorted(set(range(-pad, w + pad, SAMPLE_EVERY_PX)) | {w - 1 + pad})
    ys = sorted(set(range(-pad, h + pad, SAMPLE_EVERY_PX)) | {h - 1 + pad})
    gx, gy = np.meshgrid(np.array(xs, float), np.array(ys, float))
    return np.c_[gx.ravel(), gy.ravel()]


def _clip_line(a: np.ndarray, d: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[float, float] | None:
    """the parameter range [t0, t1] of the line a + t d inside the box [lo, hi] (None when it misses it)"""
    t0, t1 = -math.inf, math.inf
    for k in (0, 1):
        if d[k] == 0.0:
            if not lo[k] <= a[k] <= hi[k]:
                return None
            continue
        ta, tb = sorted(((lo[k] - a[k]) / d[k], (hi[k] - a[k]) / d[k]))
        t0, t1 = max(t0, ta), min(t1, tb)
    return (t0, t1) if t0 <= t1 else None


def kink_samples(comp: Composite, corr: Correction, shape: tuple[int, int], pad: int) -> np.ndarray:
    """(n, 2) base canvas px on the composite's kinks: u(p0) reads the whole's correction at frame px
    r = gb^-1(sim(p0)) (an affine map of p0), bilinear in each of the whole's cells and held at its edge value outside,
    so u bends along the images of the whole's node rows and columns (its first and last too, where the holding
    starts) and is smooth between them.  On each such line inside the padded canvas: every point where it crosses a
    cell edge of `corr`, the middle between consecutive crossings, and its ends; and every node of the whole inside the
    canvas, where two such lines cross."""
    h, w = shape
    lo, hi = np.array([-pad, -pad], float), np.array([w - 1 + pad, h - 1 + pad], float)
    rows_w, cols_w = comp.whole.grid.shape[1:]
    O, S = np.asarray(comp.whole.origin, float), float(comp.whole.spacing)

    def page(r):
        return comp.sim.to_page(comp.gb.to_world(np.atleast_2d(r)))

    o, s = np.asarray(corr.origin, float), float(corr.spacing)
    rows_c, cols_c = corr.grid.shape[1:]
    edges = (o[0] + np.arange(cols_c) * s, o[1] + np.arange(rows_c) * s)
    out = []
    lines = [((O[0] + k * S, 0.0), (O[0] + k * S, 1.0)) for k in range(cols_w)]
    lines += [((0.0, O[1] + j * S), (1.0, O[1] + j * S)) for j in range(rows_w)]
    for r0, r1 in lines:
        a, b = page(np.array([r0, r1], float))
        d = b - a
        span = _clip_line(a, d, lo, hi)
        if span is None:
            continue
        ts = [np.array(span)]
        for k in (0, 1):
            if d[k] != 0.0:
                t = (edges[k] - a[k]) / d[k]
                ts.append(t[(t > span[0]) & (t < span[1])])
        t = np.unique(np.concatenate(ts))
        t = np.concatenate([t, (t[:-1] + t[1:]) / 2.0])
        out.append(a + t[:, None] * d)
    gx, gy = np.meshgrid(O[0] + np.arange(cols_w) * S, O[1] + np.arange(rows_w) * S)
    nodes = page(np.c_[gx.ravel(), gy.ravel()])
    out.append(nodes[((nodes >= lo) & (nodes <= hi)).all(axis=1)])
    # a line's ends come out a rounding off the canvas edge, where Correction.u reads 0: held on it
    return np.clip(np.concatenate(out), lo, hi)


def largest_error_px(corr: Correction, points: np.ndarray, truth: np.ndarray) -> float:
    """the largest distance (px) between the bilinear correction and the composite's u (`truth`) at derived check
    points (cell centres, edge midpoints, bend lines).  They lie in the box of the grid's nodes; read clamped, so a
    point on its last node row or column that a rounding puts past it reads that row (Correction.u would read 0)"""
    return float(np.hypot(*(clamped_u(corr, points) - truth).T).max()) if len(points) else 0.0


def lattice_error_px(corr: Correction, points: np.ndarray, truth: np.ndarray) -> float:
    """the largest distance (px) at the canvas lattice's whole px, read as the tile warp reads the grid there
    (`Correction.u`, 0 outside the nodes)"""
    return float(np.hypot(*(corr.u(points) - truth).T).max()) if len(points) else 0.0


class _Halvings:
    """Halving grids, nested: grid k has nodes start / 2^k px apart from `origin`, (2^k (R0 - 1) + 1) x
    (2^k (C0 - 1) + 1) of them (R0 x C0 the start's, covering `span` (x, y) px), so every node of grid k is a node of
    grid k + 1 (its even rows and columns, at the very same coordinates: start / 2^k is exact in binary, so j s and
    2j (s / 2) round alike), and grid k's cell centres and edge midpoints are grid k + 1's other nodes.  `evaluate`
    is called once at each node: grid k + 1 takes grid k's values and evaluates only its new nodes.  Only the last
    two grids are kept.  `banded`: the new nodes are evaluated and compared in bands of whole rows of at most
    BAND_NODES nodes, which is the same as all at once for an `evaluate` whose every point's value is its own (the
    composite through its grids); an `evaluate` that iterates over its points together (the stitch's exact inverse)
    is called with all of a grid's new nodes at once (`banded` False)."""

    def __init__(self, evaluate, origin, span, start: float, name: str, banded: bool = True):
        self.evaluate, self.name, self.banded = evaluate, name, banded
        self.origin, self.start = np.asarray(origin, float), float(start)
        self.counts0 = tuple(math.ceil(float(n) / self.start) + 1 for n in (span[1], span[0]))     # rows, cols
        self.u = {0: self._evaluate(0, None)}

    def spacing(self, k: int) -> float:
        return self.start / 2 ** k

    def shape(self, k: int) -> tuple[int, int]:
        return tuple((n - 1) * 2 ** k + 1 for n in self.counts0)

    def _axes(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        rows, cols = self.shape(k)
        s = self.spacing(k)
        return self.origin[0] + np.arange(cols) * s, self.origin[1] + np.arange(rows) * s

    def _bands(self, k: int):
        """(first row, end row) of each band of grid k's rows"""
        rows, cols = self.shape(k)
        step = max(1, BAND_NODES // cols) if self.banded else rows
        return [(r, min(rows, r + step)) for r in range(0, rows, step)]

    def _new(self, k: int, r0: int, r1: int, coarser: bool) -> np.ndarray:
        """which nodes of rows r0:r1 of grid k are not grid k - 1's (its even rows and columns; all of them for a
        grid with no coarser one)"""
        new = np.ones((r1 - r0, self.shape(k)[1]), bool)
        if coarser:
            even = np.nonzero(np.arange(r0, r1) % 2 == 0)[0]
            new[even[:, None], np.arange(0, new.shape[1], 2)[None, :]] = False
        return new

    def _evaluate(self, k: int, coarser: np.ndarray | None) -> np.ndarray:
        rows, cols = self.shape(k)
        xs, ys = self._axes(k)
        u = np.empty((rows, cols, 2))
        if coarser is not None:
            u[::2, ::2] = coarser
        for r0, r1 in self._bands(k):
            gx, gy = np.meshgrid(xs, ys[r0:r1])
            new = self._new(k, r0, r1, coarser is not None)
            band = u[r0:r1]
            band[new] = self.evaluate(np.c_[gx[new], gy[new]])
            if not np.isfinite(band[new]).all():
                raise ValueError(f"{self.name}: the composite placement gives a grid node that is not finite")
        return u

    def nodes(self, k: int) -> np.ndarray:
        """(rows, cols, 2) the values at grid k's nodes (grids finer than the last kept are built in turn)"""
        if k not in self.u:
            last = max(self.u)
            if k < last:
                raise ValueError(f"{self.name}: grid {k} is no longer kept (only the last two are)")
            for m in range(last + 1, k + 1):
                self.u[m] = self._evaluate(m, self.u[m - 1])
                self.u.pop(m - 2, None)
        return self.u[k]

    def correction(self, k: int, dtype=np.float32) -> Correction:
        return Correction(np.moveaxis(self.nodes(k), 2, 0).astype(dtype), self.spacing(k), self.origin.copy())

    def between_nodes(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """grid k's cell centres and edge midpoints (grid k + 1's nodes that are not grid k's) and the values there"""
        u = self.nodes(k + 1)
        xs, ys = self._axes(k + 1)
        gx, gy = np.meshgrid(xs, ys)
        new = self._new(k + 1, 0, len(ys), True)
        return np.c_[gx[new], gy[new]], u[new]

    def between_error(self, k: int, corr: Correction) -> float:
        """the largest distance (px) between `corr` read clamped (`largest_error_px`) and the values at grid k's cell
        centres and edge midpoints, band by band"""
        u = self.nodes(k + 1)
        xs, ys = self._axes(k + 1)
        out = 0.0
        for r0, r1 in self._bands(k + 1):
            gx, gy = np.meshgrid(xs, ys[r0:r1])
            new = self._new(k + 1, r0, r1, True)
            if new.any():
                out = max(out, largest_error_px(corr, np.c_[gx[new], gy[new]], u[r0:r1][new]))
        return out


@dataclass
class StitchGrid:
    """The stitch's inverse on a grid of its own: node v (page px of the sheet's similarity) holds
    d(v) = v - stitch^-1(sim(v)), computed exactly (`stitched.Stitched.to_page`, the bend exact) once; between nodes
    bilinear.  `error_px`: the largest difference of the bilinear d from the exact one at the grid's cell centres, edge
    midpoints and the images of the sheet's tie ends (measured, `_StitchLevels`); `slope_jump`: the largest change of
    the bilinear d's slope (px per px, a vector's length) across one of its node lines."""
    grid: Correction                # d, float64, page px of the similarity
    error_px: float
    slope_jump: float

    def to_page(self, comp: "Composite", f: np.ndarray) -> np.ndarray:
        """frame ft -> page px: v - d(v), v = sim^-1(f)"""
        v = comp.sim.to_page(f)
        return v - clamped_u(self.grid, v)


def _slope_jump(d: Correction) -> float:
    """the largest change of the bilinear d's slope across a node line: the longest second difference (both
    components) along a row or a column of nodes, over the spacing"""
    G = d.grid
    second = [np.hypot(*np.diff(G, 2, axis=a)).max() if G.shape[a] > 2 else 0.0 for a in (1, 2)]
    return float(max(second)) / float(d.spacing)


class _StitchLevels:
    """The sheet's StitchGrids over the box from `origin` spanning `span` (x, y) px, nested halving grids
    (`_Halvings`) from the bend's length in page px, built in turn as `sheet_correction` asks for them.  Each grid's
    error is measured where bilinear interpolation of d errs most: at its cell centres and edge midpoints (where d is
    smooth across a cell the error is, to second order, a sum of two parabolas in x and y that vanish at the nodes,
    largest at a cell's centre or the middle of an edge) and at the images of the sheet's tie ends,
    v_i = sim^-1(to_frame(e_i)), where d itself bends (a bend of Matern family 0.5 is a sum of cones with their apexes
    at the tie ends, and the error of a bilinear cone peaks at its apex); there d(v_i) = v_i - e_i exactly."""

    def __init__(self, comp: Composite, origin, span):
        self.comp = comp

        def exact(v):
            return v - comp._stitch.to_page(comp.sim.to_world(v))
        self.grids = _Halvings(exact, origin, span, comp.bend.length_ft / comp.sim.scale_ft_per_px, comp.name,
                               banded=False)
        ends = comp.bend.ends_px
        if ends is None or not len(ends):
            self.apex_v, self.apex_d = np.zeros((0, 2)), np.zeros((0, 2))
        else:
            e = np.asarray(ends, float).reshape(-1, 2)
            v = comp.sim.to_page(comp.to_frame(e))
            lo, hi = np.asarray(origin, float), np.asarray(origin, float) + np.asarray(span, float)
            inside = ((v >= lo) & (v <= hi)).all(axis=1)
            # an apex just outside the box bends its edge cells most at the apex's nearest point on the box: measured
            # there, exactly
            near = np.clip(v[~inside], lo, hi)
            self.apex_v = np.r_[v[inside], near]
            self.apex_d = np.r_[v[inside] - e[inside], exact(near) if len(near) else np.zeros((0, 2))]
        self.made: dict[int, StitchGrid] = {}

    def spacing(self, j: int) -> float:
        return self.grids.spacing(j)

    def at(self, j: int) -> StitchGrid:
        if j not in self.made:
            d = self.grids.correction(j, dtype=np.float64)
            between, u = self.grids.between_nodes(j)
            pts, vals = np.r_[between, self.apex_v], np.r_[u, self.apex_d]
            err = float(np.hypot(*(clamped_u(d, pts) - vals).T).max()) if len(pts) else 0.0
            self.made[j] = StitchGrid(d, err, _slope_jump(d))
        return self.made[j]


def stitch_levels(comp: Composite, origin, span) -> "_StitchLevels":
    """the sheet's stitch grids (see `_StitchLevels`)"""
    return _StitchLevels(comp, origin, span)


def placed_by_grids(comp: Composite, stitch: StitchGrid | None, p0: np.ndarray) -> np.ndarray:
    """(n, 2) where the base canvas px p0 takes the page, with the stitch read from its grid:
    u(p0) = stitch^-1(gb(r + c(r))) - p0, r = gb^-1(sim(p0)),
    the whole's correction c clamped; with no stitch grid (no bend) the stitch is the similarity, exactly"""
    p0 = np.atleast_2d(np.asarray(p0, float))
    f = comp.gb.to_world(comp._whole.to_page(comp.sim.to_world(p0)))
    page = comp.sim.to_page(f) if stitch is None else stitch.to_page(comp, f)
    return page - p0


def sheet_correction(comp: Composite, shape: tuple[int, int], keep: np.ndarray,
                     start_spacing_px: float) -> SheetCorrection:
    """The sheet's correction over its padded canvas (design §7).

    pad = ceil of the largest edge shift.  The composite is read through the stitch's own grid (`stitch_levels`, none
    for a sheet with no bend).  The rule is e_s + 2 e_k + e_g <= ERROR_TARGET_PX, all three measured or bounded:
    - e_s, the stitch grid's error (`_StitchLevels`);
    - e_g, the largest difference between the bilinear correction and the composite read through the stitch grid,
      on every SAMPLE_EVERY_PX px of the padded canvas (read as the tile warp reads it) and at the grid's check points
      (its cell centres, edge midpoints and the whole's node lines, `_Halvings.between_error`, `kink_samples`);
    - e_k, a bound on what the stitch grid's own bends add between those points: a slope change J across a line
      inside a cell of spacing s moves the bilinear reading by at most J s / 4, and at most
      n = floor(s c_n / s_st) + 1 of the stitch grid's lines of each direction cross a cell; v = p0 + the whole's
      shift, whose Jacobian in page px is R Dc R^T (Dc the whole correction's, each entry at most its steepest slope
      m), so J reaches the canvas scaled by at most c = 1 + 2 m (the spectral norm) and a cell's extent along an axis
      in v by at most c_n = 1 + (1 + sqrt 2) m (the largest row 1-norm of R Dc R^T over every turn R), and
      e_k = c (2 n) J s / 4.  e_g is measured on the composite through the stitch grid, bends included, so at a check
      point the bends can hide up to e_k of the smooth error: the total counts e_k twice, e_s + 2 e_k + e_g.
    The correction grid's nodes (which set the file's size, the memory and the time) are kept as few as the rule
    allows: its spacing starts at `start_spacing_px` and is halved (nested grids, `_Halvings`) only when the stitch
    grid cannot take up the excess, that is when what refining the stitch grid does not change (e_g, and e_k once the
    stitch grid is finer than the cell) is already over the target, or the stitch grid is at its floor; otherwise the
    stitch grid is halved until e_s + 2 e_k fits the rest, and e_g is measured again on it.  Both grids' floor is
    MIN_SPACING_PX (the correction grid's last attempt made at exactly that spacing, where only the lattice is
    measured: nodes on every whole px are what the tile warp reads, and nothing between them is read).  The stitch
    grid is never made finer than the correction grid in force: below it its bends' bound no longer falls and it
    would hold more nodes than the correction grid, so past that the correction grid is halved instead.  Refuses
    (ValueError naming the sheet) a node that is not finite and a composite that fails with both grids at their
    floors."""
    shape = (int(shape[0]), int(shape[1]))
    h, w = shape
    shifts = edge_shifts(comp, keep, shape)
    pad = int(math.ceil(max(shifts.values())))
    origin, span = (-pad, -pad), (w - 1 + 2 * pad, h - 1 + 2 * pad)
    levels, sg, j, c, c_n = None, None, 0, 1.0, 1.0
    if comp.bend is not None:
        # the stitch grid covers every grid node and check point (the nested grids reach up to one start cell past the
        # canvas, the floor grid up to one px) as the whole's correction carries it: by at most its largest node
        # vector, in this sheet's page px
        far = np.maximum(start_spacing_px * np.ceil(np.array(span) / start_spacing_px), np.ceil(span))
        G = comp.whole.grid
        margin = float(np.hypot(*G.reshape(2, -1)).max()) * comp.grid.ft / comp.sim.scale_ft_per_px
        levels = stitch_levels(comp, np.array(origin, float) - margin, far + 2 * margin)
        sg = levels.at(0)
        steepest = max(np.abs(np.diff(G, axis=a)).max() if G.shape[a] > 1 else 0.0 for a in (1, 2))
        m = float(steepest) / float(comp.whole.spacing)
        c, c_n = 1.0 + 2.0 * m, 1.0 + (1.0 + math.sqrt(2.0)) * m
    samples = canvas_samples(shape, pad)

    def e_k(s: float) -> float:
        if sg is None:
            return 0.0
        n = math.floor(s * c_n / sg.grid.spacing) + 1
        return c * 2 * n * sg.slope_jump * s / 4.0

    def grids_for(floor: bool):
        def evaluate(p, sg=sg):
            return placed_by_grids(comp, sg, p)
        truth = evaluate(samples)
        if not np.isfinite(truth).all():
            raise ValueError(f"{comp.name}: the composite placement is not finite on its canvas")
        start = MIN_SPACING_PX if floor else start_spacing_px
        return _Halvings(evaluate, origin, span, start, comp.name), evaluate, truth

    floor, k = False, 0
    grids, evaluate, truth = grids_for(floor)
    while True:
        corr = grids.correction(k)
        s = grids.spacing(k)
        e_s, ek = (sg.error_px if sg is not None else 0.0), e_k(s)
        e_g = lattice_error_px(corr, samples, truth)
        if e_g <= ERROR_TARGET_PX and not floor:   # the lattice is cheap; the check points only for a lattice within
            kinks = kink_samples(comp, corr, shape, pad)   # the target, and never at the floor (see above)
            e_g = max(e_g, grids.between_error(k, corr), largest_error_px(corr, kinks, evaluate(kinks)))
        if e_s + 2 * ek + e_g <= ERROR_TARGET_PX:
            return SheetCorrection(corr, s, e_s + 2 * ek + e_g, pad, shifts, shape, e_g, e_s + 2 * ek)
        unchanged = e_g + (2 * ek if sg is not None and sg.grid.spacing < s else 0.0)
        if levels is not None and unchanged < ERROR_TARGET_PX and levels.spacing(j + 1) >= s:
            while True:                     # the stitch grid finer, never below the correction grid's spacing, until
                j += 1                      # its terms fit the rest; then e_g again
                sg = levels.at(j)
                if sg.error_px + 2 * e_k(s) <= ERROR_TARGET_PX - e_g or levels.spacing(j + 1) < s:
                    break
            grids, evaluate, truth = grids_for(floor)
            continue
        if floor:
            raise ValueError(f"{comp.name}: no correction grid holds the composite placement: at "
                             f"{MIN_SPACING_PX:g} px node spacing it is still {e_s + 2 * ek + e_g:.3g} px off (more "
                             f"than 1/sqrt(12) px; stitch grid {e_s + 2 * ek:.3g}, correction grid {e_g:.3g}); a step in the "
                             f"placement?")
        k += 1
        if grids.spacing(k) < MIN_SPACING_PX:   # the floor: one last attempt at exactly MIN_SPACING_PX
            floor, k = True, 0
            grids, evaluate, truth = grids_for(floor)


# ------------------------------------------------------------------------------------------------------ files
def base_transform(sim: Similarity, shape: tuple[int, int]) -> SheetTransform:
    """the sim as a placement: the four page corners and sim of each (affine only with four control points, so it
    is the sim itself), config.TPS_SMOOTHING"""
    h, w = shape
    P = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    W = sim.to_world(P)
    return SheetTransform([GCP(float(p[0]), float(p[1]), float(q[0]), float(q[1]), "auto") for p, q in zip(P, W)],
                          config.TPS_SMOOTHING)


def stitch_record(fit: JointFit, evidence: list, sid: str) -> dict:
    """what scores.json records of the sheet's stitch: its ties (every evidence class), the group the ties connect
    it to, whether it is untied, and its ties' summed weight"""
    ties, weight = 0, 0.0
    for ev in evidence:
        mine = np.array([a == sid or b == sid for a, b in zip(ev.a, ev.b)], bool)
        ties += int(mine.sum())
        if mine.any():
            weight += float(np.sum(np.asarray(fit.weights[ev.name])[mine]))
    group = next(g for g in fit.components if sid in g)
    return {"ties": ties, "group": list(group), "untied": sid in fit.untied, "summed_weight": weight}


def write_sheet(out_dir: Path, series: str, sheet: str, comp: Composite, sc: SheetCorrection, stitch_record: dict,
                whole_record: dict) -> None:
    """The sheet's files into `out_dir` (a fresh folder): correction.npz (kind KIND; the keys and dtypes
    Correction.save writes, each member deflated by `crossings.save_npz`), scores.json, the four warp files
    (`apply.warp_with_correction` of data/work's scan with the base placement and the pad), and transform.json last.
    `stitch_record`: `stitch_record`'s keys; `whole_record`: the whole fit's info, of which only its device, stages,
    settled and floor are written (not its memory probe: allocator readings differ from run to run).  Nothing written
    holds a time or a path, so the same inputs give the same bytes."""
    out_dir = Path(out_dir)
    sid = f"{series}/{sheet}"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{sid}: {out_dir.name} is not a fresh folder")
    missing = [k for k in STITCH_KEYS if k not in stitch_record] + [k for k in ("device", *WHOLE_KEYS)
                                                                     if k not in whole_record]
    if missing:
        raise ValueError(f"{sid}: the stitch and whole records lack {', '.join(missing)}")
    scan = Sheet(series, sheet)
    if tuple(scan.page.shape[:2]) != tuple(sc.shape):
        raise ValueError(f"{sid}: the page is {scan.page.shape[:2]}, its correction covers {sc.shape}")
    apply._require_covers(sc.correction, sc.shape, sc.pad_px)       # every pad, 0 too: the warp reads every canvas px
    out_dir.mkdir(parents=True, exist_ok=True)
    c = sc.correction            # Correction.save's keys and dtypes, deflated and dated NPZ_DATE (the same bytes each run)
    save_npz(out_dir / "correction.npz", compressed=True, Gc=c.grid, spacing=np.float64(c.spacing),
             origin=np.asarray(c.origin, float), kind=np.str_(KIND))
    scores = {"chosen": CHOSEN, "device": whole_record["device"], "grid_spacing_px": float(sc.spacing_px),
              "grid_error_px": float(sc.grid_error_px), "stitch_error_px": float(sc.stitch_error_px),
              "error_px": float(sc.error_px),
              "edge_shift_px": {k: float(v) for k, v in sc.edge_shift_px.items()},
              "pad_px": int(sc.pad_px), "stitch": {k: stitch_record[k] for k in STITCH_KEYS},
              "whole_warp": {k: whole_record[k] for k in WHOLE_KEYS}}
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=1))
    base = base_transform(comp.sim, sc.shape)
    apply.warp_with_correction(scan, sc.correction, out_dir, base=base, pad=sc.pad_px)
    (out_dir / "transform.json").write_text(json.dumps({**base.to_json(), "correction": {"file": "correction.npz"},
                                                        "placement": KIND}))
