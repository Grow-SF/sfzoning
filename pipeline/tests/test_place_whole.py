"""The stitched series as one page (the whole), its memory check, and the warp of it.

Numbers: the 1921 whole's grid (8340 x 9807 px at 4.737820907627363 ft/px) is data/place/stitch-first/whole/frame.json
(the approved run); its crop (8080 x 9683 px) and the spike's rule's 28.85 GiB for it are whole/c2/fit.json
(inputs.crop_hw, inputs.fit_bytes: the spike's formula 18 x h x w x 22 bytes, not a measurement).  What was measured
is the probe: one blur on that crop left the device holding 19,873,005,568 B (driver) and 8,455,716,864 B (tensors)
(data/place/stitch-pipeline/port-check/whole.json, runs 1 and 2, info.probe; the same in whole/c2/fit.json probe)."""
import numpy as np
import pytest
import shapely

from sfzmaps.place import pairs, stitched, whole
from sfzmaps.place.similarity import Similarity
from sfzmaps.transform import Correction

H, W = 8340, 9807          # the 1921 stitched whole (data/place/stitch-first/whole/frame.json grid)
FT = 4.737820907627363     # its ft per frame px (frame.json grid ft)
X0, Y1 = 5978586.751816569, 2124251.4658171553      # its top-left corner (frame.json grid x0, y1)


def grid_of(h: int, w: int) -> whole.FrameGrid:
    return whole.FrameGrid(X0, Y1, FT, w, h)


def fail_if_called(*args, **kwargs):
    raise AssertionError("allocated before the memory check refused")


def _sheet_covering_the_1921_whole():
    """one sheet placed on the 1921 whole's own grid (its stiff start = the grid's base, no bend) whose kept paper
    spans the whole: frame_grid gives the 1921 whole's H x W"""
    sim = Similarity(FT, 0.0, np.array([X0, Y1]))
    kept = shapely.box(0.0, 0.0, W - 1.5, H - 1.5)            # ceil of the span, plus the grid's end px: W, H
    shape = (H, W)
    sheet = pairs.SheetIn("1921/s", np.zeros((0, 2)), sim, shape, kept)
    placed = stitched.Stitched(sim, Correction(np.zeros((2, 2, 2)), 50.0, np.zeros(2)), shape)
    return {"1921/s": placed}, {"1921/s": sheet}


def test_a_whole_needing_more_than_the_machine_is_refused_before_anything_is_allocated(monkeypatch):
    need = whole.memory_need(H, W)
    # the steps that allocate the whole (the mosaic) and the warp's inputs are set to fail if they are reached
    monkeypatch.setattr(whole, "mosaic", fail_if_called)
    monkeypatch.setattr(whole.targets, "block_side_points", fail_if_called)
    monkeypatch.setattr(whole.targets, "fit_targets", fail_if_called)
    monkeypatch.setattr(whole, "machine_bytes", lambda: need["total"] - 1)
    placed, sheets = _sheet_covering_the_1921_whole()
    with pytest.raises(whole.WholeTooBig, match=r"warp-1921: the stitched whole is 8340 x 9807 px.*overlapping pieces"):
        whole.fit_whole("1921", placed, sheets, stretch_spread=0.0092)
    with pytest.raises(whole.WholeTooBig, match=r"8340 x 9807 px.*overlapping pieces"):
        whole.check_memory("1921", grid_of(H, W), need, machine=need["total"] - 1)
    whole.check_memory("1921", grid_of(H, W), need, machine=need["total"])          # fits: no refusal


def test_the_mosaic_lays_each_sheet_where_its_stitch_puts_it(monkeypatch):
    """a sheet whose stitch puts it 3 frame px right and 2 down on a grid at its own scale: the whole holds its page
    there, white and not kept elsewhere"""
    rng = np.random.default_rng(0)
    page = rng.integers(0, 256, (40, 50)).astype(np.uint8)
    cut = np.ones(page.shape, bool)
    cut[:, :5] = False                                         # a strip of the page cut away by the frame cut
    monkeypatch.setattr(whole.place_inputs, "erased_page", lambda series, sheet: page)
    monkeypatch.setattr(whole.place_inputs, "frame_cut", lambda series, sheet: cut)
    grid = whole.FrameGrid(X0, Y1, FT, 60, 50)
    sim = Similarity(FT, 0.0, np.array([X0 + 3 * FT, Y1 - 2 * FT]))
    st = stitched.Stitched(sim, Correction(np.zeros((2, 2, 2)), 50.0, np.zeros(2)), page.shape)
    sheet = pairs.SheetIn("1921/s", np.zeros((0, 2)), sim, page.shape, shapely.box(0, 0, 49, 39))
    grey, keep = whole.mosaic({"1921/s": st}, grid, {"1921/s": sheet})
    assert np.array_equal(grey[2:42, 8:53], page[:, 5:])
    assert keep[2:42, 8:53].all() and keep.sum() == cut.sum()
    assert (grey[~keep] == 255).all()                         # off kept paper (the cut strip too) the whole is white
