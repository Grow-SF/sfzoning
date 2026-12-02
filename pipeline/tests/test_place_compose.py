"""Each sheet's composite placement (its stitch, then the whole's warp held at its edge value outward), its measured
correction grid over the padded canvas, and its data/warp files.

Numbers, all measured (design §20 "Fixtures": no pipeline step reads a test):
- the whole: 50 px nodes (`GRID_SPACING`) at 4.737820907627363 ft per frame px (data/place/stitch-first/whole/
  frame.json); its correction's node-to-node steps, p99 4.057 frame px per component (whole/c2/correction.npz); its
  fitted grid starting at frame px (124, 81) (the c2 correction's origin, the approved run's crop origin);
- the sheets: Section 12 (1921/20180102100525362, 2.719 ft/px turned 89.64 degrees, page 4167 x 5400 px) and Bayview
  (1921/20180102094325427, 5.386 ft/px at -1.71 degrees, page 3307 x 2550 px) (data/place/warp-from-fingerprint/
  starts_1921.json and the frame cuts' shapes);
- the bend: a Matern 1.5 with the fitted sill 320.09 ft^2 and length 2590.89 ft (stitch/crossings/report.json hyper);
- the push: the stitch moved Bayview's south-east corner 221 ft from its stiff start.
"""
import json
import math
import multiprocessing
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import rasterio
from scipy.spatial.distance import cdist

from sfzmaps.place import compose, composeworker
from sfzmaps.place.crossings import save_npz
from sfzmaps.place.similarity import Similarity
from sfzmaps.place.stitch import matern
from sfzmaps.place.whole import FrameGrid
from sfzmaps.sheetwarp import apply
from sfzmaps.sheetwarp.probabilistic import GRID_SPACING
from sfzmaps.transform import Correction, SheetTransform
from test_sheetwarp_apply import _place

FRAME_FT = 4.737820907627363                 # whole/frame.json grid ft
NODE_STEP = 4.057                            # whole/c2/correction.npz: p99 of the node-to-node steps, frame px
FIT_ORIGIN = (124.0, 81.0)                   # whole/c2/correction.npz origin: where the whole's fitted grid starts
SILL_FT2, ELL_FT, NU = 320.09, 2590.89, 1.5  # stitch/crossings/report.json hyper
PUSH_FT = 221.0                              # Bayview's south-east corner, stitch against stiff start
BAYVIEW = Similarity(5.386, math.radians(-1.71), np.array([6012875.2, 2102475.6]))
BAYVIEW_SHAPE = (3307, 2550)
SECTION12 = Similarity(2.719, math.radians(89.64), np.array([5997100.9, 2085071.1]))
SECTION12_SHAPE = (4167, 5400)
CORNER = (800, 1000)       # a corner of a sheet, where only the rule's per-cell behaviour is tested: the page's size
                           # enters only the number of cells (the tests' time)
ROUNDOFF_PX = 1e-6        # float roundoff of a point carried through world ft (~6e6 ft, ~1e-9 ft): "zero" below it
TARGET = compose.ERROR_TARGET_PX


# ------------------------------------------------------------------------------------------------ builders
no_bend = None             # a sheet whose stitch is its similarity alone (an untied sheet)


def smooth_bend(sim: Similarity, shape, sill_ft2=SILL_FT2, ell_ft=ELL_FT, seed=0, nu=NU):
    """a draw of the fitted bend: a Matern `nu` field of variance sill_ft2 and length ell_ft over the page, drawn at
    points every ell_ft page ft and read between them by the kernel (as the fit's own bend is a kernel sum over its
    tie ends: these points are its ends)"""
    h, w = shape
    s = sim.scale_ft_per_px
    xs = np.arange(0.0, w * s + ell_ft, ell_ft)
    ys = np.arange(0.0, h * s + ell_ft, ell_ft)
    X = np.array([(x, y) for y in ys for x in xs])
    K = matern(cdist(X, X), nu, ell_ft)
    f = np.linalg.cholesky(K + 1e-9 * np.eye(len(X))) @ np.random.default_rng(seed).normal(size=(len(X), 2))
    coef = np.linalg.solve(K + 1e-9 * np.eye(len(X)), np.sqrt(sill_ft2) * f)

    def bend(p):
        p = np.atleast_2d(np.asarray(p, float))
        return matern(cdist(p * s, X), nu, ell_ft) @ coef
    return compose.Bend(compose.in_blocks(bend), ell_ft, X / s)


def page_push(sim: Similarity, page_dir, ft: float):
    """a stitch that moves the whole page `ft` along the world direction the sim carries page direction `page_dir`
    (its length the fitted bend's: the stitch grid starts there, and a constant push is held at any spacing)"""
    d = sim.matrix() @ np.asarray(page_dir, float)
    d = ft * d / np.linalg.norm(d)
    return compose.Bend(lambda p: np.tile(d, (len(np.atleast_2d(p)), 1)), ELL_FT)


def frame_over(sim: Similarity, shape) -> FrameGrid:
    """a frame grid at the whole's ft per px whose px (0, 0) is the north-west corner of the page's world box"""
    h, w = shape
    c = sim.to_world(np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float))
    x0, y1 = c[:, 0].min(), c[:, 1].max()
    return FrameGrid(float(x0), float(y1), FRAME_FT, int(math.ceil((c[:, 0].max() - x0) / FRAME_FT)) + 1,
                     int(math.ceil((y1 - c[:, 1].min()) / FRAME_FT)) + 1)


def nodes_over(grid: FrameGrid, origin=(0.0, 0.0)) -> tuple[int, int]:
    return (int(math.ceil((grid.H - origin[1]) / GRID_SPACING)) + 1,
            int(math.ceil((grid.W - origin[0]) / GRID_SPACING)) + 1)


def zigzag(grid: FrameGrid, step=NODE_STEP, origin=(0.0, 0.0)) -> Correction:
    """the whole's correction with a kink at every node: each component steps by `step` frame px between neighbours"""
    rows, cols = nodes_over(grid, origin)
    r, c = np.mgrid[0:rows, 0:cols]
    G = np.stack([step * ((r + c) % 2), step * ((r + c + 1) % 2)]).astype(float)
    return Correction(G, float(GRID_SPACING), np.array(origin, float))


def columns_zigzag(grid: FrameGrid, step=NODE_STEP, origin=FIT_ORIGIN) -> Correction:
    """the whole's correction kinked at every node column, `step` frame px east at its first (west) column"""
    rows, cols = nodes_over(grid, origin)
    G = np.zeros((2, rows, cols))
    G[0] = step * (np.arange(cols) % 2 == 0)
    return Correction(G, float(GRID_SPACING), np.array(origin, float))


def constant(grid: FrameGrid, value) -> Correction:
    rows, cols = nodes_over(grid)
    G = np.zeros((2, rows, cols))
    G[0], G[1] = value
    return Correction(G, float(GRID_SPACING), np.zeros(2))


def composite(sim, shape, bend, whole_of, sid="1921/test"):
    grid = frame_over(sim, shape)
    return compose.Composite(sim, bend, grid, whole_of(grid), sid=sid)


def full_keep(shape):
    return np.ones(shape, bool)


def sample_page_px(shape, n=20000, seed=1):
    h, w = shape
    rng = np.random.default_rng(seed)
    return np.c_[rng.uniform(0, w - 1, n), rng.uniform(0, h - 1, n)]


class _Page:
    """a stand-in for data/work's sheet: only its page's shape is read"""

    def __init__(self, shape):
        self.page = np.zeros(shape, np.uint8)


def stub_warp(monkeypatch, shape):
    """write_sheet with the warp stubbed: the four warp files are written with fixed bytes"""
    def warp(sheet, correction, out_dir, base=None, pad=0):
        for f in apply.WARP_FILES:
            (Path(out_dir) / f).write_bytes(b"stub")
    monkeypatch.setattr(compose, "Sheet", lambda series, sheet: _Page(shape))
    monkeypatch.setattr(compose.apply, "warp_with_correction", warp)


STITCH = {"ties": 152, "group": ["1921/test"], "untied": False, "summed_weight": 140.5}
WHOLE = {"device": "mps", "stages": [{"stage": 0, "s": 9.358, "steps": 225, "eps": 0.09, "sigma": 2.58}],
         "settled": True, "floor_px": 1.0568680303006206, "probe": {"driver_allocated_bytes": 19873005568}}


def write(folder, comp, sc, monkeypatch):
    stub_warp(monkeypatch, sc.shape)
    compose.write_sheet(folder, "1921", "test", comp, sc, STITCH, WHOLE)
    return folder


def written_transform(folder, comp, sc, monkeypatch) -> SheetTransform:
    write(folder, comp, sc, monkeypatch)
    return SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder)


def scores_of(folder, comp, sc, monkeypatch) -> dict:
    write(folder, comp, sc, monkeypatch)
    return json.loads((folder / "scores.json").read_text())


@pytest.fixture(scope="module")
def bayview():
    """a corner of Bayview with the fitted bend and the whole's kinks at every node, and its correction"""
    comp = composite(BAYVIEW, CORNER, smooth_bend(BAYVIEW, CORNER), zigzag)
    sc = compose.sheet_correction(comp, CORNER, full_keep(CORNER), compose.start_spacing_px(comp))
    return comp, sc


# ------------------------------------------------------------------------------------------------ composition
def test_inside_the_grid_the_clamped_correction_is_the_correction_itself():
    grid = frame_over(BAYVIEW, BAYVIEW_SHAPE)
    corr = zigzag(grid, origin=FIT_ORIGIN)
    rows, cols = corr.grid.shape[1:]
    rng = np.random.default_rng(2)
    p = np.c_[rng.uniform(FIT_ORIGIN[0], FIT_ORIGIN[0] + (cols - 1) * GRID_SPACING, 5000),
              rng.uniform(FIT_ORIGIN[1], FIT_ORIGIN[1] + (rows - 1) * GRID_SPACING, 5000)]
    assert np.array_equal(compose.clamped_u(corr, p), corr.u(p))


def test_a_constant_whole_correction_moves_every_point_by_it():
    c = np.array([NODE_STEP, -NODE_STEP / 2])
    comp = composite(BAYVIEW, BAYVIEW_SHAPE, smooth_bend(BAYVIEW, BAYVIEW_SHAPE), lambda g: constant(g, c))
    q = sample_page_px(BAYVIEW_SHAPE, 2000)
    gb = comp.grid.base()
    # the whole's px q of a sheet's paper lies at frame px r with r + c = q: every point moves by -c frame px
    assert np.allclose(gb.to_page(comp.to_world(q)), gb.to_page(comp.to_frame(q)) - c, atol=ROUNDOFF_PX, rtol=0)


def test_a_zero_whole_correction_leaves_the_stitch_alone():
    comp = composite(BAYVIEW, BAYVIEW_SHAPE, smooth_bend(BAYVIEW, BAYVIEW_SHAPE), lambda g: constant(g, (0.0, 0.0)))
    p = sample_page_px(BAYVIEW_SHAPE, 2000)
    assert np.allclose(comp.to_world(p), comp.to_frame(p), atol=1e-6, rtol=0)


def test_the_order_is_told_apart(tmp_path, monkeypatch):
    # the stitch's push across Bayview (0 at its west edge to 221 ft at its east edge, on a corner of it) and the
    # whole's kinks: the whole's warp applied before the stitch lands the paper elsewhere by more than the file's error
    h, w = CORNER
    east = page_push(BAYVIEW, (1, 0), PUSH_FT)

    def ramp(p):
        p = np.atleast_2d(np.asarray(p, float))
        return east(p) * (p[:, :1] / (w - 1))
    comp = composite(BAYVIEW, CORNER, compose.Bend(ramp, ELL_FT), zigzag)
    sc = compose.sheet_correction(comp, CORNER, full_keep(CORNER), compose.start_spacing_px(comp))
    T = written_transform(tmp_path / "s", comp, sc, monkeypatch)
    q = sample_page_px(CORNER, 5000)

    def whole_then_stitch(p):          # the whole's placement of the sheet's stiff position, then the push
        return comp._whole.to_world(comp.gb.to_page(BAYVIEW.to_world(p))) + ramp(p)
    swapped = whole_then_stitch(q)
    assert np.abs(T.to_pixel(comp.to_world(q)) - q).max() <= TARGET               # the file holds the composite
    assert np.hypot(*(T.to_pixel(swapped) - q).T).max() > sc.error_px              # and not the other order


# ------------------------------------------------------------------------------------------------ continuation
def test_read_as_zero_past_the_whole_grid_a_sheet_is_held_only_at_the_one_px_floor(monkeypatch):
    # kept paper runs 124 frame px past the grid's west edge (the approved run's crop origin, (124, 81))
    comp = composite(BAYVIEW, BAYVIEW_SHAPE, no_bend, columns_zigzag)
    # the spacing rule is met over the whole sheet, beyond the grid too
    sc = compose.sheet_correction(comp, BAYVIEW_SHAPE, full_keep(BAYVIEW_SHAPE), compose.start_spacing_px(comp))
    assert sc.error_px <= TARGET

    # the same sheet the spike's way (the correction 0 past its grid): a step of the edge node's 4.057 frame px
    monkeypatch.setattr(compose, "clamped_u", lambda corr, q: corr.u(np.atleast_2d(np.asarray(q, float))))
    # no grid above the floor holds it; the floor's nodes sit on every whole px the tile warp reads, which is all
    # the floor judges (its lattice), so it is placed there
    sc0 = compose.sheet_correction(comp, BAYVIEW_SHAPE, full_keep(BAYVIEW_SHAPE), compose.start_spacing_px(comp))
    assert sc0.spacing_px == 1.0 and sc0.grid_error_px <= TARGET


# ------------------------------------------------------------------------------------------------ grid spacing
LARGEST_KINK = 18.888      # whole/c2/correction.npz: its largest second difference between nodes, frame px


def test_the_floor_is_an_attempt_at_exactly_one_px():
    # a corner of Bayview (400 x 500 px) under the whole's largest kink at every node: the last halving above one px
    # is start / 16 = 1.374 px; exactly one px passes, so the sheet is placed, not refused
    shape = (400, 500)
    comp = composite(BAYVIEW, shape, no_bend, lambda g: zigzag(g, step=LARGEST_KINK / 2))
    start = compose.start_spacing_px(comp)
    assert start / 16 >= 1.0 > start / 32
    sc = compose.sheet_correction(comp, shape, full_keep(shape), start)
    assert sc.spacing_px == 1.0 and sc.error_px <= TARGET


def _ridge_sheet(turn_deg=0.0):
    """a page (200 x 300 px) at the whole's own ft per px under one ridge of the whole's correction: a node column
    raised by half the largest kink (so its second difference is the largest measured), its kinks on the page at x
    1.5 and 51.5, between the first round's samples at 6.25 px spacing (the position found by trying offsets)"""
    sim = Similarity(FRAME_FT, math.radians(turn_deg), np.array([6.0e6, 2.1e6]))
    grid = FrameGrid(6.0e6, 2.1e6, FRAME_FT, 400, 300)
    G = np.zeros((2, 8, 9))
    G[0][:, 3] = LARGEST_KINK / 2
    return compose.Composite(sim, no_bend, grid, Correction(G, float(GRID_SPACING), np.array([-148.5, -100.0])))


def test_the_halvings_keep_the_first_spacing_that_passes():
    # the ridge sheet on its padded canvas (the ridge moves the paper at the page's west edge past it) passes at
    # 3.125 px: plain halving keeps 3.125
    shape = (200, 300)
    comp = _ridge_sheet()
    start = compose.start_spacing_px(comp)
    pad = math.ceil(max(compose.edge_shifts(comp, full_keep(shape), shape).values()))
    assert start == 25.0 and pad > 0
    sc = compose.sheet_correction(comp, shape, full_keep(shape), start)
    assert sc.spacing_px == start / 8 and sc.pad_px == pad and sc.error_px <= TARGET


# ------------------------------------------------------------------------------------------------ the stitch grid
STITCH_BOX = (np.array([-50.0, -50.0]), np.array([CORNER[1] + 99.0, CORNER[0] + 99.0]))   # a corner and round it


def _exact_d(comp, v):
    return v - comp._stitch.to_page(comp.sim.to_world(v))


@pytest.mark.parametrize("nu", [1.5, 0.5], ids=["smooth", "cones"])
def test_the_stitch_grids_measured_error_holds_anywhere_in_its_box(nu):
    # a corner of Bayview with the fitted bend, of the joint fit's smoothest chosen family (1.5) and of its roughest
    # (0.5: cones with their apexes at the tie ends): the grid's measured error is its largest, against random points
    comp = composite(BAYVIEW, CORNER, smooth_bend(BAYVIEW, CORNER, nu=nu), zigzag)
    levels = compose.stitch_levels(comp, *STITCH_BOX)
    rng = np.random.default_rng(3)
    origin, span = STITCH_BOX
    v = origin + rng.uniform(0, 1, (20000, 2)) * span
    v = np.r_[v, levels.apex_v]                          # and the apexes themselves
    exact = _exact_d(comp, v)
    for j in (3, 4, 5):                                  # 60, 30 and 15 px: where the 1921 sheets' grids came out
        sg = levels.at(j)
        assert np.hypot(*(compose.clamped_u(sg.grid, v) - exact).T).max() <= sg.error_px + ROUNDOFF_PX, j


def test_without_the_tie_ends_a_cone_bends_error_is_missed():
    # the same cones measured at the cell centres and edge midpoints alone: their apexes' error is not seen
    bend = smooth_bend(BAYVIEW, CORNER, nu=0.5)
    comp = composite(BAYVIEW, CORNER, bend, zigzag)
    blind = composite(BAYVIEW, CORNER, compose.Bend(bend.f, bend.length_ft, None), zigzag)
    seen, unseen = compose.stitch_levels(comp, *STITCH_BOX).at(3), compose.stitch_levels(blind, *STITCH_BOX).at(3)
    assert unseen.error_px < seen.error_px


def test_each_stitch_node_is_evaluated_once(monkeypatch):
    comp = composite(BAYVIEW, CORNER, smooth_bend(BAYVIEW, CORNER), zigzag)
    real = comp._stitch.to_page
    evaluated = []
    monkeypatch.setattr(comp._stitch, "to_page", lambda f: (evaluated.append(len(f)), real(f))[1])
    levels = compose.stitch_levels(comp, *STITCH_BOX)
    for j in range(4):
        levels.at(j)
    origin, span = STITCH_BOX
    start = ELL_FT / BAYVIEW.scale_ft_per_px
    rows0, cols0 = (math.ceil(span[1] / start) + 1, math.ceil(span[0] / start) + 1)
    v = comp.sim.to_page(comp.to_frame(comp.bend.ends_px))
    outside = int((~((v >= origin) & (v <= origin + span)).all(axis=1)).sum())     # measured at their nearest box point
    assert outside > 0
    # up to grid 4 (read by grid 3's check), and each tie end's image outside the box once
    assert sum(evaluated) == ((rows0 - 1) * 2 ** 4 + 1) * ((cols0 - 1) * 2 ** 4 + 1) + outside


def test_the_correction_grid_goes_finer_only_when_the_stitch_grid_cannot_take_the_excess(monkeypatch):
    # Bayview's corner with the fitted bend: the stitch grid starts coarse (481 px), so where the correction grid's own
    # error fits, the stitch grid is refined; the correction spacing kept is the coarsest whose own error (with the
    # stitch's bound) fits at all
    comp = composite(BAYVIEW, CORNER, smooth_bend(BAYVIEW, CORNER), zigzag)
    asked = []
    real = compose._StitchLevels.at

    def at(self, j):
        asked.append(j)
        return real(self, j)
    monkeypatch.setattr(compose._StitchLevels, "at", at)
    start = compose.start_spacing_px(comp)
    sc = compose.sheet_correction(comp, CORNER, full_keep(CORNER), start)
    assert max(asked) > 0                                                  # the stitch grid was refined
    assert sc.error_px == sc.stitch_error_px + sc.grid_error_px <= TARGET


def test_the_stitch_grid_is_never_finer_than_the_correction_grid(monkeypatch):
    # a stitch whose error never fits the rest (held at half the target whatever its spacing): it is refined only down
    # to the correction grid's spacing in force, and past that the correction grid is halved instead (not the stitch
    # grid on to its floor)
    comp = composite(BAYVIEW, CORNER, smooth_bend(BAYVIEW, CORNER), zigzag)
    log = []
    real_at, real_corr = compose._StitchLevels.at, compose._Halvings.correction

    def at(self, j):
        log.append(("stitch", self.spacing(j)))
        sg = real_at(self, j)
        return compose.StitchGrid(sg.grid, max(sg.error_px, TARGET / 2), sg.slope_jump)

    def correction(self, k, dtype=np.float32):
        if dtype == np.float32:
            log.append(("grid", self.spacing(k)))
        return real_corr(self, k, dtype)
    monkeypatch.setattr(compose._StitchLevels, "at", at)
    monkeypatch.setattr(compose._Halvings, "correction", correction)
    sc = compose.sheet_correction(comp, CORNER, full_keep(CORNER), compose.start_spacing_px(comp))
    grid = math.inf
    for kind, s in log:
        if kind == "grid":
            grid = s
        else:
            assert s >= grid or s == ELL_FT / BAYVIEW.scale_ft_per_px, (s, grid)      # the start is asked first
    stitches = [s for kind, s in log if kind == "stitch"]
    assert min(stitches) >= sc.spacing_px and sc.error_px <= TARGET
    assert sc.grid_error_px + sc.stitch_error_px == sc.error_px


def test_a_sheet_with_no_bend_builds_no_stitch_grid(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a stitch grid was built for a sheet with no bend")
    monkeypatch.setattr(compose, "stitch_levels", refuse)
    comp = composite(BAYVIEW, CORNER, no_bend, zigzag)
    sc = compose.sheet_correction(comp, CORNER, full_keep(CORNER), compose.start_spacing_px(comp))
    assert sc.stitch_error_px == 0.0 and sc.error_px == sc.grid_error_px <= TARGET


def test_the_error_rule_counts_the_stitch_grid_and_the_correction_grid(bayview):
    comp, sc = bayview
    assert sc.stitch_error_px > 0.0 and sc.grid_error_px > 0.0
    assert sc.error_px == sc.stitch_error_px + sc.grid_error_px <= TARGET


def test_evaluating_in_bands_gives_the_values_of_one_call(bayview, monkeypatch):
    comp, sc = bayview
    monkeypatch.setattr(compose, "BAND_NODES", 997)                   # many bands, not a whole number of rows
    banded = compose.sheet_correction(comp, CORNER, full_keep(CORNER), compose.start_spacing_px(comp))
    monkeypatch.setattr(compose, "BAND_NODES", 10 ** 12)              # one band per grid
    whole = compose.sheet_correction(comp, CORNER, full_keep(CORNER), compose.start_spacing_px(comp))
    for a in (banded, whole):
        assert np.array_equal(a.correction.grid, sc.correction.grid)
        assert (a.spacing_px, a.error_px, a.stitch_error_px) == (sc.spacing_px, sc.error_px, sc.stitch_error_px)


def _corner_correction(_=None):
    """the bayview fixture's correction, made afresh (in whatever process calls it)"""
    comp = composite(BAYVIEW, CORNER, smooth_bend(BAYVIEW, CORNER), zigzag)
    sc = compose.sheet_correction(comp, CORNER, full_keep(CORNER), compose.start_spacing_px(comp))
    return sc.correction.grid, sc.spacing_px, sc.error_px, sc.stitch_error_px


# the environment the stage gives its worker processes: one BLAS thread each
WORKER_ENV = {k: "1" for k in composeworker.THREAD_ENV}


def test_a_sheets_correction_is_the_same_in_any_process(bayview, monkeypatch):
    # the stage composes sheets side by side in spawned worker processes, one BLAS thread each: each gives the bytes
    # this process gives with its own threads
    _, sc = bayview
    for k, v in WORKER_ENV.items():
        monkeypatch.setenv(k, v)
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn")) as pool:
        for grid, spacing, err, stitch_err in pool.map(_corner_correction, range(2)):
            assert np.array_equal(grid, sc.correction.grid) and grid.dtype == sc.correction.grid.dtype
            assert (spacing, err, stitch_err) == (sc.spacing_px, sc.error_px, sc.stitch_error_px)


# ------------------------------------------------------------------------------------------------ the reader
def test_a_grid_whose_last_node_is_the_last_canvas_px_holds_there_for_the_reader():
    # nodes 2.5 px apart from -3: the 11th lies at 22, the last canvas px of a 20 x 20 page padded by 3
    grid = np.random.default_rng(5).normal(size=(2, 11, 11)).astype(np.float32)
    corr = Correction(grid, 2.5, np.array([-3.0, -3.0]))
    apply._require_covers(corr, (20, 20), 3)
    corner = np.array([[22.0, 22.0]])
    assert np.array_equal(corr.u(corner)[0], grid[:, 10, 10].astype(float))        # the tile warp's own reading
    assert compose.lattice_error_px(corr, corner, grid[:, 10, 10][None, :].astype(float)) == 0.0


# ------------------------------------------------------------------------------------------------ the npz writer
def _frozen_save_npz(f, **arrays):
    """place.crossings.save_npz as committed before its `compressed` argument (ece86b9)"""
    with zipfile.ZipFile(f, "w", zipfile.ZIP_STORED) as z:
        for name, a in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", (1980, 1, 1, 0, 0, 0))
            with z.open(info, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(a), allow_pickle=False)


def _correction_arrays():
    grid = np.random.default_rng(4).normal(size=(2, 30, 40)).astype(np.float32)
    return dict(Gc=grid, spacing=np.float64(2.5), origin=np.array([-3.0, -3.0]), kind=np.str_(compose.KIND))


def test_the_npz_writer_by_default_writes_todays_bytes(tmp_path):
    arrays = _correction_arrays()
    save_npz(tmp_path / "now.npz", **arrays)
    _frozen_save_npz(tmp_path / "before.npz", **arrays)
    assert (tmp_path / "now.npz").read_bytes() == (tmp_path / "before.npz").read_bytes()


def test_a_compressed_correction_is_byte_stable_and_loads_as_todays(tmp_path):
    arrays = _correction_arrays()
    for n in (1, 2):
        save_npz(tmp_path / f"{n}.npz", compressed=True, **arrays)
    assert (tmp_path / "1.npz").read_bytes() == (tmp_path / "2.npz").read_bytes()
    with zipfile.ZipFile(tmp_path / "1.npz") as z:
        assert {(i.compress_type, i.date_time) for i in z.infolist()} == {(zipfile.ZIP_DEFLATED, (1980, 1, 1, 0, 0, 0))}
    got = Correction.load(tmp_path / "1.npz")
    assert np.array_equal(got.grid, arrays["Gc"]) and got.grid.dtype == np.float32
    assert got.spacing == 2.5 and np.array_equal(got.origin, arrays["origin"])
    Correction(arrays["Gc"], 2.5, arrays["origin"]).save(tmp_path / "today.npz", kind=compose.KIND)
    with np.load(tmp_path / "1.npz") as a, np.load(tmp_path / "today.npz") as b:
        assert sorted(a.files) == sorted(b.files)
        assert all(a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a.files)


# ------------------------------------------------------------------------------------------------ edges and pad
def test_paper_pushed_past_an_edge_sets_the_pad_and_is_recorded(tmp_path, monkeypatch):
    comp = composite(BAYVIEW, BAYVIEW_SHAPE, page_push(BAYVIEW, (1, 0), PUSH_FT), lambda g: constant(g, (0, 0)))
    sc = compose.sheet_correction(comp, BAYVIEW_SHAPE, full_keep(BAYVIEW_SHAPE), compose.start_spacing_px(comp))
    # the push is the same along the whole right edge and the outline's px are sampled, so the shift is exact
    assert sc.edge_shift_px["right"] == pytest.approx(PUSH_FT / 5.386, rel=1e-9) and sc.pad_px == 42
    assert all(sc.edge_shift_px[k] == pytest.approx(0.0, abs=ROUNDOFF_PX) for k in ("top", "bottom", "left"))
    assert scores_of(tmp_path / "s", comp, sc, monkeypatch)["pad_px"] == 42
    lo, rows_cols = sc.correction.origin, np.array(sc.correction.grid.shape[:0:-1])
    hi = lo + (rows_cols - 1) * sc.correction.spacing
    assert (lo <= -42).all() and (hi >= np.array([2550 - 1 + 42, 3307 - 1 + 42])).all()     # it covers the canvas


def test_a_sideways_sheet_reports_the_push_on_its_own_page_edge():
    # Section 12 is turned 89.64 degrees: the page edge whose outward normal the sim carries nearest east is its
    # bottom edge (map east is the page's down)
    normals = {"top": (0, -1), "bottom": (0, 1), "left": (-1, 0), "right": (1, 0)}
    carried = {k: SECTION12.matrix() @ np.array(n, float) for k, n in normals.items()}
    east_edge = max(carried, key=lambda k: carried[k][0] / np.linalg.norm(carried[k]))
    assert east_edge == "bottom"
    comp = composite(SECTION12, SECTION12_SHAPE, page_push(SECTION12, normals[east_edge], PUSH_FT),
                     lambda g: constant(g, (0, 0)))
    shifts = compose.edge_shifts(comp, full_keep(SECTION12_SHAPE), SECTION12_SHAPE)
    assert shifts["bottom"] == pytest.approx(PUSH_FT / 2.719, rel=1e-9)
    assert all(shifts[k] == pytest.approx(0.0, abs=ROUNDOFF_PX) for k in ("top", "left", "right"))


def test_only_kept_paper_sets_the_pad_and_every_piece_counts():
    h, w = BAYVIEW_SHAPE
    comp = composite(BAYVIEW, BAYVIEW_SHAPE, page_push(BAYVIEW, (1, 0), PUSH_FT), lambda g: constant(g, (0, 0)))
    big = np.zeros(BAYVIEW_SHAPE, bool)
    big[100:h - 100, 100:w - 100] = True               # the main map area, its right side 100 px short of the edge
    small = np.zeros(BAYVIEW_SHAPE, bool)
    small[200:400, w - 60:] = True                      # a second, smaller kept piece touching the right edge
    both = compose.sheet_correction(comp, BAYVIEW_SHAPE, big | small, compose.start_spacing_px(comp))
    assert both.pad_px == 42 and both.edge_shift_px["right"] == pytest.approx(PUSH_FT / 5.386, rel=1e-9)
    alone = compose.sheet_correction(comp, BAYVIEW_SHAPE, big, compose.start_spacing_px(comp))
    assert alone.pad_px == 0 and set(alone.edge_shift_px.values()) == {0.0}


# ------------------------------------------------------------------------------------------------ files
def _similarity_of(t: SheetTransform) -> Similarity:
    """the similarity a placement is (the synthetic sheet's own placement is one)"""
    o, e = t.to_world(np.array([[0.0, 0.0], [1.0, 0.0]]))
    d = e - o
    return Similarity(float(np.hypot(*d)), float(math.atan2(d[1], d[0])), o)


def test_writing_a_sheet_twice_gives_the_same_bytes_and_no_time(tmp_path, monkeypatch):
    # a synthetic sheet in data/work warped for real (gdalwarp), its correction computed and written twice
    sheet, right, _, _ = _place(tmp_path, monkeypatch)
    sim = _similarity_of(right)
    shape = sheet.page.shape[:2]
    assert np.allclose(sim.to_world(np.array([[shape[1] - 1.0, shape[0] - 1.0]])),
                       right.to_world(np.array([[shape[1] - 1.0, shape[0] - 1.0]])), atol=1e-6)
    folders = []
    for n in (1, 2):
        comp = composite(sim, shape, page_push(sim, (1, 0), PUSH_FT), zigzag, sid="s/a")
        sc = compose.sheet_correction(comp, shape, full_keep(shape), compose.start_spacing_px(comp))
        folders.append(tmp_path / f"run{n}" / "a")
        compose.write_sheet(folders[-1], "s", "a", comp, sc, STITCH, WHOLE)
    names = sorted(f.name for f in folders[0].iterdir())
    assert names == sorted(["correction.npz", "scores.json", "transform.json", *apply.WARP_FILES])
    assert names == sorted(f.name for f in folders[1].iterdir())
    for f in names:
        a = (folders[0] / f).read_bytes()
        assert a == (folders[1] / f).read_bytes(), f
        assert str(tmp_path).encode() not in a and b"/Users/" not in a, f            # no path
    with zipfile.ZipFile(folders[0] / "correction.npz") as z:
        assert {i.date_time for i in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}     # no time in the npz
    for f in ("warped.tif", "warped_paper.tif"):
        with rasterio.open(folders[0] / f) as ds:
            assert not any("DATETIME" in k for k in ds.tags()), f                  # no time in the tifs
    scores = json.loads((folders[0] / "scores.json").read_text())
    assert "probe" not in json.dumps(scores) and "seconds" not in json.dumps(scores)


def test_the_written_files_load_and_hold_the_designs_keys(bayview, tmp_path, monkeypatch):
    comp, sc = bayview
    folder = tmp_path / "s"
    T = written_transform(folder, comp, sc, monkeypatch)
    doc = json.loads((folder / "transform.json").read_text())
    assert set(doc) == {"smoothing", "gcps", "correction", "placement"}
    assert doc["correction"] == {"file": "correction.npz"} and doc["placement"] == "stitch and whole warp"
    assert len(T.gcps) == 4 and {g.source for g in T.gcps} == {"auto"}
    corners = np.array([[g.px, g.py] for g in T.gcps])
    assert np.allclose(T.uncorrected().to_world(corners), comp.sim.to_world(corners), atol=1e-6, rtol=0)
    with np.load(folder / "correction.npz") as z:
        assert sorted(z.files) == ["Gc", "kind", "origin", "spacing"] and str(z["kind"]) == "stitch and whole warp"
    scores = json.loads((folder / "scores.json").read_text())
    assert set(scores) == {"chosen", "device", "grid_spacing_px", "grid_error_px", "stitch_error_px", "error_px",
                           "edge_shift_px", "pad_px", "stitch", "whole_warp"}
    assert scores["chosen"] == "stitched whole" and scores["device"] == "mps"
    assert set(scores["edge_shift_px"]) == {"top", "bottom", "left", "right"}
    assert scores["stitch"] == STITCH
    assert scores["whole_warp"] == {k: WHOLE[k] for k in ("stages", "settled", "floor_px")}
    assert scores["grid_spacing_px"] == sc.spacing_px and scores["grid_error_px"] == sc.grid_error_px
    assert scores["stitch_error_px"] == sc.stitch_error_px and scores["error_px"] == sc.error_px
    with pytest.raises(ValueError, match="not a fresh folder"):
        compose.write_sheet(folder, "1921", "test", comp, sc, STITCH, WHOLE)
