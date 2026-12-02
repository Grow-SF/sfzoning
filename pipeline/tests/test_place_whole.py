"""The stitched series as one page (the whole), its memory check, and the warp of it.

Numbers: the 1921 whole's grid (8340 x 9807 px at 4.737820907627363 ft/px) is data/place/stitch-first/whole/frame.json
(the approved run); its crop (8080 x 9683 px) and the spike's rule's 28.85 GiB for it are whole/c2/fit.json
(inputs.crop_hw, inputs.fit_bytes: the spike's formula 18 x h x w x 22 bytes, not a measurement).  What was measured
is the probe: one blur on that crop left the device holding 19,873,005,568 B (driver) and 8,455,716,864 B (tensors)
(data/place/stitch-pipeline/port-check/whole.json, runs 1 and 2, info.probe; the same in whole/c2/fit.json probe)."""
import json
from types import SimpleNamespace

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


def test_the_device_need_equals_the_spike_s_rule_on_the_1921_crop():
    # the spike's rule on the approved run's crop, 8080 x 9683 px: 28.85 GiB (whole/c2/fit.json inputs.fit_bytes).
    # A formula's earlier output, not a measurement: the probe (module docstring) is what was measured.
    assert whole.memory_need(8080, 9683)["device"] / 2**30 == pytest.approx(28.85470300912857, rel=1e-12)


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


PROBE = {"device": "mps", "blur_px": 6.966247129416001, "driver_allocated_bytes": 19873005568,
         "current_allocated_bytes": 8455716864}       # run 1's probe (port-check/whole.json)
MACHINE = 68719476736                                # run 1's machine_bytes (port-check/whole.json)


def test_the_record_for_saving_holds_nothing_of_this_machine_or_this_run_s_allocator(monkeypatch):
    """fit_whole with every heavy step stubbed: the probe's device bytes and the machine's memory are returned for the
    log only; `info` keeps what compose writes"""
    from sfzmaps.place import compose
    from sfzmaps.sheetwarp.probabilistic import StageRecord
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "cpu")
    placed, sheets = _sheet_covering_the_1921_whole()
    aim = SimpleNamespace(maps=np.zeros((18, 4, 5), np.uint8), origin=np.array([124, 81]),
                          ink_centres=SimpleNamespace(half_width=np.ones(3)))

    def fit(fi, aim, weights, schedule):
        s, last = schedule.start(fi.street_px, 9.358464368156277)
        for k in range(20):
            schedule.after(StageRecord(k, s, 75, 0.27, 1.13))
            if last:
                break
            s, last = schedule.next()
        return Correction(np.zeros((2, 2, 2), np.float32), 50.0, np.array([124.0, 81.0]))

    monkeypatch.setattr(whole, "machine_bytes", lambda: MACHINE)
    monkeypatch.setattr(whole, "mosaic", lambda placed, grid, sheets: (np.full((4, 5), 255, np.uint8),
                                                                       np.ones((4, 5), bool)))
    monkeypatch.setattr(whole.targets, "block_side_points", lambda s: None)
    monkeypatch.setattr(whole.targets, "fit_targets", lambda s: aim)
    monkeypatch.setattr(whole.finefit, "fine_inputs", lambda s, sides, aim, spread: SimpleNamespace(
        street_px=13.932494258832001, P=np.zeros((3, 2), np.float32)))
    monkeypatch.setattr(whole.probabilistic, "block_line_weights", lambda s, aim: np.zeros((18, 4, 5), np.float16))
    monkeypatch.setattr(whole.probabilistic, "stroke_width_groups",
                        lambda widths: (None, 3.661098250751837, 12.147970667332714, 0.7))
    monkeypatch.setattr(whole.probabilistic, "probabilistic_correction", fit)
    monkeypatch.setattr(whole, "_probe", lambda weights, street_px, device: dict(PROBE))
    got = whole.fit_whole("1921", placed, sheets, stretch_spread=0.0092)
    saved = json.dumps(got.info)
    assert "allocated" not in saved and "probe" not in saved and "machine" not in saved
    assert str(MACHINE) not in saved and str(PROBE["driver_allocated_bytes"]) not in saved
    assert got.for_the_log == {"machine_bytes": MACHINE, "probe": PROBE}
    assert all(k in got.info for k in ("device", *compose.WHOLE_KEYS))      # what compose.write_sheet reads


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


def test_the_whole_s_grid_is_its_own_unless_a_trial_names_a_resolution(monkeypatch):
    """`whole_grid` (the trial argument of 2026-12-01; the build never passes it): with None, exactly `frame_grid` at
    `frame_ft`; with a resolution, the same top-left corner over the same ground at that resolution, nothing else
    changed; and `fit_whole` checks the memory of that grid"""
    placed, sheets = _sheet_covering_the_1921_whole()
    own = whole.whole_grid(placed, sheets)
    assert own == whole.frame_grid(placed, sheets, whole.frame_ft(sheets))
    assert (own.H, own.W, own.ft) == (H, W, FT)
    coarse = 2 * FT                                            # test-only: any other resolution
    trial = whole.whole_grid(placed, sheets, coarse)
    assert trial == whole.frame_grid(placed, sheets, coarse)
    assert (trial.x0, trial.y1, trial.ft) == (own.x0, own.y1, coarse)
    assert (trial.W - 1) * coarse >= (own.W - 1) * FT - coarse and (trial.H - 1) * coarse >= (own.H - 1) * FT - coarse
    assert trial.W < own.W and trial.H < own.H
    grids = []

    def stop(series, grid, need, machine):
        grids.append(grid)
        raise whole.WholeTooBig("stopped by the test")
    monkeypatch.setattr(whole, "check_memory", stop)
    monkeypatch.setattr(whole, "mosaic", fail_if_called)
    for ft in (None, coarse):
        with pytest.raises(whole.WholeTooBig):
            whole.fit_whole("1921", placed, sheets, stretch_spread=0.0092, ft=ft)
    assert grids == [own, trial]
