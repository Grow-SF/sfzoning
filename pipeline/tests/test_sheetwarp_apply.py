import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import rasterio
import shapely

from sfzmaps import config, warp
from sfzmaps import warp as apply
from sfzmaps.transform import GCP, Correction, SheetTransform
from sfzmaps.warp import Sheet
from synthetic import make_sheet
from test_warp import (PUSH_PX, PX_PER_FT, _blocks, _outside_with_corner, alpha_at,
                       cut_through_the_last_blocks, push_correction)

# How far a sheet's placement in data/work can be from the one a base carries: the stitch moves Bayview 325427's
# south-east corner 221 ft from its stiff start.
WRONG_BY_FT = 221.0


def _place(tmp_path, monkeypatch, cut=False):
    """A placed sheet "s"/"a" whose transform.json is WRONG_BY_FT east of where the page truly lies."""
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    sheet = make_sheet(_blocks(), px_per_ft=PX_PER_FT, rotation_deg=3.0, distortion=lambda p: p, style="filled",
                       seed=1)
    img, x_last, rows = sheet.img, None, None
    if cut:
        img, x_last, rows = cut_through_the_last_blocks(img, sheet.world_to_px)
    h, w = img.shape
    P = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    W = sheet.true_px_to_world(P)
    right = SheetTransform([GCP(*p, *q, "auto") for p, q in zip(P, W)], smoothing=1.0).fit()
    wrong = SheetTransform([GCP(*p, q[0] + WRONG_BY_FT, q[1], "auto") for p, q in zip(P, W)], smoothing=1.0)
    folder = config.WORK_DIR / "s" / "a"
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "page.png"), img)
    (folder / "transform.json").write_text(json.dumps(wrong.to_json()))
    return Sheet("s", "a"), right, x_last, rows


@pytest.fixture
def placed(tmp_path, monkeypatch):
    return _place(tmp_path, monkeypatch)[:2]


@pytest.fixture
def placed_cut(tmp_path, monkeypatch):
    return _place(tmp_path, monkeypatch, cut=True)


def _stretch(shape):
    grid = np.zeros((2, 2, 2))
    grid[0, :, 1] = -PUSH_PX
    grid[1, 1, :] = -PUSH_PX
    return Correction(grid=grid, spacing=float(max(shape) - 1), origin=np.array([0.0, 0.0]))


def _zero(shape):
    h, w = shape
    return Correction(grid=np.zeros((2, 2, 2)), spacing=float(max(h, w)), origin=np.array([0.0, 0.0]))


def _bounds_ft(path):
    with rasterio.open(path) as ds:
        return np.array(ds.bounds)


def _footprint_bounds_ft(path):
    return np.array(shapely.from_geojson(Path(path).read_text()).bounds)


def test_a_given_base_is_the_placement_the_correction_is_laid_over(placed, tmp_path):
    sheet, right = placed
    outside = _outside_with_corner(sheet.page.shape)
    zero = _zero(sheet.page.shape)
    apply.warp_with_correction(sheet, zero, tmp_path / "based", outside, base=right)
    apply.warp_with_correction(sheet, zero, tmp_path / "not based", outside)
    want = warp.warp_sheet(sheet.folder / "page.png", right, outside, tmp_path / "right.tif")
    res = float(np.diff(_bounds_ft(want)[[0, 2]])[0]) / sheet.page.shape[1]
    assert np.array_equal(_bounds_ft(tmp_path / "based" / "warped.tif"), _bounds_ft(want))
    assert np.allclose(_footprint_bounds_ft(tmp_path / "based" / "warped.footprint.geojson"),
                       _footprint_bounds_ft(tmp_path / "right.footprint.geojson"))
    # the sheet folder's own placement is the wrong one: without a base the warp lies WRONG_BY_FT east
    off = _bounds_ft(tmp_path / "not based" / "warped.tif") - _bounds_ft(want)
    assert np.allclose(off[[0, 2]], WRONG_BY_FT, atol=2 * res) and np.allclose(off[[1, 3]], 0.0, atol=2 * res)


@pytest.mark.parametrize("interpolation", [cv2.INTER_LINEAR, cv2.INTER_CUBIC])
def test_on_a_padded_canvas_each_pixel_takes_the_scan_where_the_correction_at_its_page_px_points(interpolation):
    h, w, pad = 20, 30, 5
    rng = np.random.default_rng(1)
    grid = rng.integers(-2, 3, (2, h + 2 * pad, w + 2 * pad)).astype(float)
    correction = Correction(grid=grid, spacing=1.0, origin=np.array([-pad, -pad], float))
    canvas = np.pad(rng.integers(1, 256, (h, w, 4), dtype=np.uint8), ((pad, pad), (pad, pad), (0, 0)))
    got = apply._resampled_by(correction, interpolation, pad)(canvas)
    cy, cx = np.mgrid[0:h + 2 * pad, 0:w + 2 * pad]
    sy, sx = cy + grid[1].astype(int), cx + grid[0].astype(int)
    on = (sy >= 0) & (sy < canvas.shape[0]) & (sx >= 0) & (sx < canvas.shape[1])
    want = np.zeros_like(canvas)
    want[on] = canvas[sy[on], sx[on]]
    assert np.array_equal(got, want)


def test_a_pad_keeps_the_paper_a_correction_pushes_past_the_page_edge_in_the_sheet_warp(placed_cut, tmp_path):
    sheet, right, x_last, rows = placed_cut
    pad = math.ceil(PUSH_PX)
    correction = push_correction(sheet.page.shape, pad)
    outside = _outside_with_corner(sheet.page.shape)
    pushed = right.to_world(np.c_[np.full(len(rows), x_last + PUSH_PX), rows])      # where the push puts them
    apply.warp_with_correction(sheet, correction, tmp_path / "padded", outside, base=right, pad=pad)
    apply.warp_with_correction(sheet, correction, tmp_path / "not padded", outside, base=right)
    for f in ("warped.tif", "warped_paper.tif"):
        kept = alpha_at(tmp_path / "padded" / f, pushed)
        assert (kept > 0).all() and np.median(kept) == 255, f      # the last ink column, pushed past the edge, kept
        assert (alpha_at(tmp_path / "not padded" / f, pushed) == 0).all(), f      # with no pad it is lost


@pytest.mark.parametrize("short", ["left", "top", "right", "bottom"])
def test_a_pad_with_a_correction_that_stops_short_of_the_canvas_is_refused(placed, tmp_path, short):
    sheet, right = placed
    pad = math.ceil(PUSH_PX)
    reaching = push_correction(sheet.page.shape, pad)
    apply._require_covers(reaching, sheet.page.shape, pad)               # reaching every side of the canvas: taken
    origin, grid = reaching.origin.copy(), reaching.grid
    if short in ("left", "top"):
        origin[0 if short == "left" else 1] += 1
    else:
        grid = grid[:, :, :1] if short == "right" else grid[:, :1, :]
    stopping = Correction(grid=grid, spacing=reaching.spacing, origin=origin)
    with pytest.raises(ValueError, match="pad of 42 px needs"):
        apply.warp_with_correction(sheet, stopping, tmp_path / "out", np.zeros(sheet.page.shape, bool),
                                   base=right, pad=pad)
    assert not (tmp_path / "out").exists()


def test_a_negative_pad_is_refused(placed, tmp_path):
    sheet, right = placed
    with pytest.raises(ValueError, match="negative pad"):
        apply.warp_with_correction(sheet, _zero(sheet.page.shape), tmp_path / "out",
                                   np.zeros(sheet.page.shape, bool), base=right, pad=-1)
    assert not (tmp_path / "out").exists()


def test_a_base_carrying_its_own_correction_is_refused(placed, tmp_path):
    sheet, right = placed
    corrected = SheetTransform(right.gcps, right.smoothing, _stretch(sheet.page.shape))
    with pytest.raises(ValueError, match="correction of its own"):
        apply.warp_with_correction(sheet, _zero(sheet.page.shape), tmp_path / "out",
                                   np.zeros(sheet.page.shape, bool), base=corrected)
    assert not (tmp_path / "out").exists()


def test_wrong_outside_mask_shape_is_refused(placed, tmp_path):
    sheet, right = placed
    with pytest.raises(ValueError, match="outside mask shape"):
        apply.warp_with_correction(sheet, _zero(sheet.page.shape), tmp_path / "out",
                                   np.zeros((10, 10), bool), base=right)
    assert not (tmp_path / "out").exists()
