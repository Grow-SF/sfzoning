import logging
import re
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
from scipy import ndimage
from skimage.morphology import skeletonize

from sfzmaps.sheetwarp import device, probabilistic
from sfzmaps.sheetwarp.probabilistic import (GRID_SPACING, ITERS, SIGMA_FLOOR_PX, ProbabilisticInputs, StageRecord,
                                             StopWhenSettled, ThinLineFloor, block_line_weights, observation_count,
                                             probabilistic_correction)
from sfzmaps.sheetwarp.street_edges_and_later_blocks import unexplained_weight
from sfzmaps.sheetwarp.sheet import NothingToFit
from sfzmaps.sheetwarp.targets import Targets, ink_centres
from sfzmaps.transform import Correction

# the CPU everywhere (CI's path); the Mac's GPU too where there is one
DEVICES = ["cpu", pytest.param("mps", marks=[pytest.mark.mps,
                                              pytest.mark.skipif(not torch.backends.mps.is_available(),
                                                                 reason="no GPU (mps) here")])]
OFF_THE_PRINT = 1.5          # px: how far today's placement puts the synthetic sheet's block sides off their lines


def _synthetic_sheet(off_the_print=OFF_THE_PRINT, either_side_px=0.8):
    """A 200 px crop printed with 1 px block lines every 50 px each way; its block-side points, every 2 px along
    them and up to `either_side_px` either side of them (a print is never exact), and three control points, all
    placed `off_the_print` px right of and below where the print has them: the inputs of a probabilistic
    correction, its targets and block-line weights."""
    h = w = 200
    lines = (50, 100, 150)
    along = np.arange(14, 187, 2.0)
    running_down = np.zeros((h, w), bool)        # ink running at 90 degrees: map 9
    running_down[10:190, list(lines)] = True
    running_across = running_down.T.copy()       # ink running at 0 degrees: map 0
    weights = np.zeros((18, h, w), np.float16)
    weights[9][running_down], weights[0][running_across] = 1, 1
    maps = np.full((18, h, w), 255, np.uint8)
    for b, centres in ((9, running_down), (0, running_across)):
        maps[b] = np.minimum(ndimage.distance_transform_edt(~centres), 255).astype(np.uint8)
    either_side = np.random.default_rng(5).uniform(-either_side_px, either_side_px, len(lines) * len(along) * 2)
    down = np.array([(x, y) for x in lines for y in along], float)
    across = np.array([(x, y) for y in lines for x in along], float)
    down[:, 0] += either_side[:len(down)]
    across[:, 1] += either_side[len(down):]
    points = np.concatenate([down, across]) + off_the_print
    bins = np.repeat([9, 0], [len(down), len(across)])
    control_on_the_print = np.array([[50.0, 50.0], [150.0, 50.0], [100.0, 150.0]], np.float32)
    inputs = ProbabilisticInputs(P=points.astype(np.float32), bin=bins, street_px=20.0, origin=np.array([0, 0]),
                                 gbase=control_on_the_print + off_the_print, gpx=control_on_the_print, tau_j=0.01)
    return inputs, Targets(maps=maps, origin=np.array([0, 0]), page_shape=(h, w)), weights


@pytest.mark.parametrize("device", DEVICES)
def test_the_probabilistic_correction_repeats_bit_for_bit(device, monkeypatch):
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", device)
    inputs, targets, weights = _synthetic_sheet()
    first_run = probabilistic_correction(inputs, targets, weights)
    second_run = probabilistic_correction(inputs, targets, weights)
    assert isinstance(first_run.grid, np.ndarray) and first_run.grid.dtype == np.float32
    assert first_run.grid.shape == (2, 5, 5) and np.isfinite(first_run.grid).all()
    assert np.array_equal(first_run.grid, second_run.grid)

    # and it is a correction: it brings every block-side point within 1 px of its printed line
    def within_1px(points):
        col, row = np.round(points).astype(int).T
        return targets.maps[inputs.bin, row, col] <= 1

    corrected = inputs.P + Correction(first_run.grid, first_run.spacing, first_run.origin).u(inputs.P)
    assert within_1px(inputs.P).mean() < 0.6 and within_1px(corrected).all()


def test_a_stage_stops_when_its_loss_settles(monkeypatch, caplog):
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "cpu")
    inputs, targets, weights = _synthetic_sheet()
    with caplog.at_level(logging.INFO, logger=probabilistic.__name__):
        probabilistic_correction(inputs, targets, weights)
    steps = [int(m) for m in re.findall(r"stage \d+: .*?steps (\d+)", caplog.text)]
    assert len(steps) >= 3                                   # every stage, from half a street width to sigma
    # the synthetic sheet's loss flattens soon in every stage: each stops when it has settled, not at the cap
    assert all(50 <= n < ITERS for n in steps), steps


def test_without_the_stop_rule_every_stage_runs_the_full_cap(monkeypatch, caplog):
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "cpu")
    inputs, targets, weights = _synthetic_sheet()
    with caplog.at_level(logging.INFO, logger=probabilistic.__name__):
        probabilistic_correction(inputs, targets, weights, stop_when_settled=False)
    steps = [int(m) for m in re.findall(r"stage \d+: .*?steps (\d+)", caplog.text)]
    assert len(steps) >= 3 and all(n == ITERS for n in steps), steps


def test_the_stop_rule_compares_the_loss_every_25_steps_from_50_on():
    def stop_step(loss_after):
        """the step a stage stops at, given its loss after each step"""
        rule = StopWhenSettled()
        return next((step for step in range(ITERS) if rule.settled(step, loss_after(step))), ITERS)

    assert stop_step(lambda step: 3.0) == 50                          # flat from the start: not before step 50
    assert stop_step(lambda step: -2.0) == 50                         # relative to the loss's size, whatever its sign
    assert stop_step(lambda step: 1.0 + max(0, 100 - step)) == 125   # falls until step 100, flat after
    assert stop_step(lambda step: 1.0 - 3e-6 * step) == 50            # falls 7.5e-5 of itself every 25 steps: settled
    assert stop_step(lambda step: np.exp(-1e-5 * step)) == ITERS      # falls 2.5e-4 of itself every 25 steps: never
    assert stop_step(lambda step: 1.0 + 0.01 * step) == 50            # rising: it fell by less than 1e-4


def test_block_line_weights_favour_the_thin_strokes():
    page = np.full((200, 200), 255, np.uint8)
    for x in (30, 60, 90, 120):          # thin vertical lines, 1 px
        page[10:190, x] = 0
    for y in (40, 100, 160):             # heavy horizontal bars, 6 px
        page[y - 3:y + 3, 10:190] = 0
    targets = Targets(maps=np.zeros((18, 200, 200), np.uint8), origin=np.array([0, 0]), page_shape=(200, 200),
                      ink_centres=ink_centres(page < 128))
    weights = block_line_weights(SimpleNamespace(series="s", name="n"), targets)
    assert weights.shape == (18, 200, 200) and weights.dtype == np.float16
    # thin centres: the vertical lines' columns, between the bars; vertical ink is 90 degrees, map 9
    thin_centres = weights[9][50:90, [30, 60, 90, 120]].astype(float)
    # heavy centres: the bars' middle rows (an even width has two), away from the lines; horizontal ink is map 0
    heavy_centres = np.stack([weights[0][y - 1:y + 1, 40:80].max(axis=0) for y in (40, 100, 160)]).astype(float)
    assert thin_centres.mean() > heavy_centres.mean()
    assert thin_centres.mean() - heavy_centres.mean() > 0.5
    assert (thin_centres > 0).all()            # every thin centre pixel is there to be compared


def test_street_edge_points_count_by_how_little_blocks_explain_them():
    s = 30.0
    w = unexplained_weight(np.array([0.0, 5.0, 300.0]), s)
    assert w[0] == 0
    assert 0 < w[1] < 0.1
    assert w[2] > 0.999


def _todays_stroke_width_fit(widths):
    """the stroke-width EM as block_line_weights ran it on every centre pixel: each one's chance of the thin group"""
    m = np.array([np.percentile(widths, 25), np.percentile(widths, 95)])
    s = np.array([1.0, 1.0])
    pi = np.array([0.7, 0.3])
    for _ in range(200):
        lk = pi[None] * np.exp(-(widths[:, None] - m[None]) ** 2 / (2 * s[None] ** 2)) / (np.sqrt(2 * np.pi) * s[None])
        r = lk / np.maximum(lk.sum(1, keepdims=True), 1e-300)
        pi = r.mean(0)
        m = (r * widths[:, None]).sum(0) / r.sum(0)
        s = np.sqrt((r * (widths[:, None] - m[None]) ** 2).sum(0) / r.sum(0)) + 1e-3
    thin = int(np.argmin(m))
    return r[:, thin], m[thin], m[1 - thin], pi[thin]


def test_the_stroke_width_fit_on_the_histogram_equals_the_fit_on_every_pixel():
    # widths as an ink skeleton has them: twice the distance to the paper, sqrt of whole numbers; mostly thin lines
    rng = np.random.default_rng(11)
    widths = 2.0 * np.sqrt(np.r_[rng.choice([1, 2, 4, 5], 30000, p=[0.5, 0.3, 0.15, 0.05]),
                                 rng.choice([9, 10, 13, 16, 18, 25], 6000)].astype(float))
    thin_share, *groups = probabilistic.stroke_width_groups(widths)
    todays_share, *todays_groups = _todays_stroke_width_fit(widths)
    # the same fit summed in another order: alike to 1e-11 of each chance (the far tail's tiny chances included)
    assert np.allclose(thin_share, todays_share, rtol=1e-9, atol=0)
    assert np.allclose(groups, todays_groups, rtol=1e-12)
    # what the weights keep of it: float16 by way of float32, as they are stored
    assert np.array_equal(thin_share.astype(np.float32).astype(np.float16),
                          todays_share.astype(np.float32).astype(np.float16))


def _todays_block_line_weights(ink):
    """block_line_weights as it was before the ink centres were shared: per pixel, scipy's distances"""
    half = ndimage.distance_transform_edt(ink)
    sk = skeletonize(ink)
    weight = np.zeros(ink.shape, np.float32)
    weight[sk] = _todays_stroke_width_fit(2.0 * half[sk])[0]
    f = ndimage.gaussian_filter(ink.astype(np.float32), 1.0)
    gx, gy = ndimage.sobel(f, 1), ndimage.sobel(f, 0)
    Jxx, Jxy, Jyy = (ndimage.gaussian_filter(v, 2.0) for v in (gx * gx, gx * gy, gy * gy))
    cdir = (0.5 * np.degrees(np.arctan2(2 * Jxy, Jxx - Jyy)) + 90.0) % 180
    W8 = np.zeros((18, *ink.shape), np.float16)
    for i, b in enumerate(np.arange(0, 180, 10.0)):
        W8[i] = (weight * (np.abs((cdir - b + 90) % 180 - 90) <= 20.0)).astype(np.float16)
    return W8


def test_block_line_weights_from_the_shared_ink_centres_equal_todays():
    page = np.full((260, 400), 255, np.uint8)
    for k, width in enumerate((1, 1, 2, 3, 6)):
        cv2.line(page, (15, 20 + 45 * k), (385, 40 + 45 * k), 0, width)
        cv2.line(page, (30 + 75 * k, 10), (20 + 75 * k, 250), 0, width)
    cv2.circle(page, (200, 130), 60, 0, 2)
    cv2.putText(page, "R-4 C-2", (60, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 4)
    ink = page < 128
    targets = Targets(maps=np.zeros((18, *ink.shape), np.uint8), origin=np.array([0, 0]), page_shape=ink.shape,
                      ink_centres=ink_centres(ink))
    weights = block_line_weights(SimpleNamespace(series="s", name="n"), targets)
    assert weights.dtype == np.float16 and (weights > 0).any()
    assert np.array_equal(weights, _todays_block_line_weights(ink))


def test_a_spread_that_collapses_to_zero_still_ends_the_fit(monkeypatch):
    # every block-side point exactly on its printed line and every control point on its match: every distance is 0,
    # so both EMs' sigma fall to 0 and their next round divides 0 by 0.  The points' NaN sigma never let the stages
    # reach it (the fit ran forever); the control points' made the correction NaN.
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "cpu")
    inputs, targets, weights = _synthetic_sheet(off_the_print=0.0, either_side_px=0.0)
    stages = []
    todays_blur = device.blur

    def blur_counting_stages(maps, s, on):
        stages.append(s)
        assert len(stages) <= 40, "the stages never end"
        return todays_blur(maps, s, on)

    monkeypatch.setattr(device, "blur", blur_counting_stages)
    correction = probabilistic_correction(inputs, targets, weights)
    assert np.isfinite(correction.grid).all()
    assert len(stages) <= 6                # from half the street width (10 px) down to sigma, halving


@pytest.mark.filterwarnings("ignore::RuntimeWarning")          # the mean of no distances
def test_a_spread_that_cannot_be_estimated_has_nothing_to_fit(monkeypatch):
    # no block-side point (kind 0) to measure the spread on: its estimate is not a number
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "cpu")
    inputs, targets, weights = _synthetic_sheet()
    inputs.wt, inputs.kind = np.ones(len(inputs.P), np.float32), np.full(len(inputs.P), 2)
    with pytest.raises(NothingToFit, match="spread"):
        probabilistic_correction(inputs, targets, weights)


def test_the_observation_count_does_not_depend_on_torch_s_threads():
    wt = np.random.default_rng(1).uniform(0, 1, 40_000).astype(np.float32) ** 3    # torch's float32 sum of these
    counts, threads_before = set(), torch.get_num_threads()                        # differs by its thread count
    for threads in (1, 2, 3, 5, 8, 10):
        torch.set_num_threads(threads)
        counts.add(probabilistic.observation_count(wt, len(wt), 4))
    torch.set_num_threads(threads_before)
    assert len(counts) == 1
    assert counts.pop() == float(np.sum(wt, dtype=np.float64)) + 4
    assert probabilistic.observation_count(None, 1000, 4) == 1004


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no GPU (mps) here")
def test_a_fit_gives_back_the_gpu_memory_it_used(monkeypatch):
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "mps")
    inputs, targets, weights = _synthetic_sheet()
    torch.zeros(1, device="mps").cpu()                             # the framework's own start-up buffers
    before = torch.mps.driver_allocated_memory()
    probabilistic_correction(inputs, targets, weights)
    assert torch.mps.current_allocated_memory() <= 1_000_000
    assert torch.mps.driver_allocated_memory() <= before + 1_000_000


def test_a_fit_still_runs_on_the_cpu_after_giving_back_memory(monkeypatch):
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "cpu")
    inputs, targets, weights = _synthetic_sheet()
    assert np.isfinite(probabilistic_correction(inputs, targets, weights).grid).all()


# sha256 of the returned grid's bytes on the synthetic sheet, recorded before zero control points were allowed
# (2026-11-23, Apple silicon macOS, the locked torch): the change leaves a fit with control points bit for bit as it was
GRID_SHA256_BEFORE_ZERO_CONTROL_POINTS = {
    "cpu": "2e8980a5c9687795b9736d5a66bdbc038ec218745ffb32ec259aece2e72d0609",
    "mps": "0fef42ebcd5d47d1d504486bfc7ab52c2daf53f2e446a31711a703504b1b7cec"}


@pytest.mark.parametrize("device", DEVICES)
def test_probabilistic_zero_control_points(device, monkeypatch):
    import hashlib
    import platform
    import sys

    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", device)
    inputs, targets, weights = _synthetic_sheet()
    with_control_points = probabilistic_correction(inputs, targets, weights)
    if sys.platform == "darwin" and platform.machine() == "arm64":      # where the reference bytes were recorded
        assert (hashlib.sha256(with_control_points.grid.tobytes()).hexdigest()
                == GRID_SHA256_BEFORE_ZERO_CONTROL_POINTS[device])

    inputs.gbase, inputs.gpx = np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    without = probabilistic_correction(inputs, targets, weights)
    assert np.isfinite(without.grid).all()
    col, row = np.round(inputs.P + without.u(inputs.P)).astype(int).T
    assert (targets.maps[inputs.bin, row, col] <= 1).all()               # still a correction, on the print alone
    assert probabilistic.observation_count(None, 1000, 0) == 1000


# ------------------------------------------------------------------------------------- the schedule of blurs (c2)
# the approved whole fit's own numbers, from its record: data/place/stitch-first/whole/c2/fit.json (the 1921 whole
# warped with c2 on mps, 2026-11-28): the street width (inputs.street_px), the first sigma (start.sig), the thin-line
# width w on the whole page (inputs.thin_width_px), and each of its five stages as recorded (blur_px, sigma_px,
# steps, eps)
SW, SIG0, W = 13.932494258832001, 9.358464368156277, 3.661098250751837
RUN_STAGES = [(9.358464368156277, 2.583956289178034, 225, 0.2079400271601144),
              (4.679232184078138, 1.7928689041283308, 75, 0.23550510634118138),
              (2.339616092039069, 1.4198434388150682, 75, 0.248872290434897),
              (1.1698080460195346, 1.1515616670025426, 75, 0.2668632258975332),
              (1.0568680303006206, 1.1252233938866376, 75, 0.2694695263746104)]
BLURS = [blur_px for blur_px, *_ in RUN_STAGES]


def _sequence(sched, stages):
    """the blurs a schedule asks for, told after each stage what the run recorded for it (its sigma, steps, eps)"""
    s, last = sched.start(SW, SIG0)
    seq = [s]
    for k, (_, sig, steps, eps) in enumerate(stages):
        sched.after(StageRecord(k, s, steps, eps, sig))
        if last:
            break
        s, last = sched.next()
        seq.append(s)
    return seq


def test_the_thin_line_floor_halves_from_the_larger_of_half_a_street_and_sigma_down_to_w_over_root_12():
    assert _sequence(ThinLineFloor(W), RUN_STAGES) == BLURS


def test_the_floor_never_stops_because_the_blur_reached_sigma():
    # a sigma above every blur the run used (its first, 9.36 px, is the largest) changes nothing
    assert _sequence(ThinLineFloor(W), [(s, 20.0, steps, eps) for s, _, steps, eps in RUN_STAGES]) == BLURS


def test_every_stage_is_recorded():
    sched = ThinLineFloor(W)
    _sequence(sched, RUN_STAGES)
    assert [r.s for r in sched.stages] == BLURS
    assert [(r.stage, r.sigma, r.steps, r.eps) for r in sched.stages] == [
        (k, sig, steps, eps) for k, (_, sig, steps, eps) in enumerate(RUN_STAGES)]


@pytest.mark.parametrize("w", [float("nan"), float("inf"), 0.0, -W])
def test_the_thin_line_floor_refuses_a_width_that_is_not_a_positive_number(w):
    # a NaN width never stops; a width of 0 or less halves for about a thousand stages
    with pytest.raises(ValueError, match="thin_width_px"):
        ThinLineFloor(w)


def test_a_given_schedule_decides_every_blur_of_the_fit(monkeypatch):
    # the synthetic sheet prints 1 px lines: its thin-line width w is 1 px
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "cpu")
    inputs, targets, weights = _synthetic_sheet()
    blurs = []
    todays_blur = device.blur

    def blur_recording(maps, s, on):
        blurs.append(s)
        return todays_blur(maps, s, on)

    monkeypatch.setattr(device, "blur", blur_recording)
    sched = ThinLineFloor(1.0)
    correction = probabilistic_correction(inputs, targets, weights, schedule=sched)
    assert np.isfinite(correction.grid).all()
    assert blurs == [r.s for r in sched.stages]                       # every stage ran at the schedule's blur, and
    assert [r.stage for r in sched.stages] == list(range(len(blurs)))  # was told back, the last one too
    assert blurs[-1] == 1.0 / np.sqrt(12.0) and len(blurs) >= 3
    assert all(b == a / 2 for a, b in zip(blurs[:-2], blurs[1:-1]))   # halving until the floor


@pytest.mark.parametrize("stop_when_settled", [True, False])
def test_no_schedule_is_bit_identical_to_the_frozen_loop(stop_when_settled, monkeypatch):
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "cpu")
    inputs, aim, weights = _synthetic_sheet()
    got = probabilistic.probabilistic_correction(inputs, aim, weights, stop_when_settled)
    frozen = _frozen_fit_probabilistic(inputs, aim, weights, stop_when_settled)
    assert np.array_equal(got.grid, frozen.grid)
    assert got.spacing == frozen.spacing and np.array_equal(got.origin, frozen.origin)


log = logging.getLogger(__name__)


# A verbatim copy of `sfzmaps.sheetwarp.probabilistic._fit_probabilistic` as committed at 1f27533 (before the schedule
# argument), only renamed: the fit with no schedule is compared with the code as it was, not with itself.  Do not edit.
def _frozen_fit_probabilistic(inputs: ProbabilisticInputs, targets: Targets, weights: np.ndarray,
                              stop_when_settled: bool = True) -> Correction:
    import torch

    from sfzmaps.sheetwarp.device import MapSampler, PointField, blur, fit_device

    device = fit_device()
    if device.type == "cpu":
        torch.set_num_threads(3)       # fixed: the same threads every run
    T8 = targets.maps
    B, h, w = T8.shape
    Pp, PB, SW = inputs.P.astype(np.float32), inputs.bin, float(inputs.street_px)
    N = len(Pp)
    GB_, GX_ = inputs.gbase.astype(np.float32), inputs.gpx.astype(np.float32)
    NG = len(GB_)
    x0, y0 = (int(v) for v in inputs.origin)
    # every point is one observation, counted by its weight; only the block sides (kind 0) measure how well the print
    # is fitted
    WPT = torch.from_numpy(inputs.wt.astype(np.float32)) if inputs.wt is not None else torch.ones(N)
    NOBS = observation_count(inputs.wt, N, NG)
    WPT = WPT.to(device)
    BASE = (inputs.kind == 0) if inputs.kind is not None else np.ones(N, bool)
    DMAX = float(T8.max())
    SP = GRID_SPACING
    gh, gw = int(np.ceil((h - 1) / SP)) + 1, int(np.ceil((w - 1) / SP)) + 1
    field_at_points = PointField(Pp, (gh, gw), SP, device)
    # no control points (a placement that has none): their term, and their EM, are left out
    field_at_control_points = PointField(GB_, (gh, gw), SP, device) if NG else None
    on_maps = MapSampler(PB, h, w, device)     # each point's value on the density map of its direction

    def jdet(G):
        """determinant of the map p -> p + u(p) on each grid cell (forward differences averaged over the cell's
        sides): below 0 the scan folds over itself"""
        ux_x = (G[0, 0, :, 1:] - G[0, 0, :, :-1]) / SP
        uy_x = (G[0, 1, :, 1:] - G[0, 1, :, :-1]) / SP
        ux_y = (G[0, 0, 1:, :] - G[0, 0, :-1, :]) / SP
        uy_y = (G[0, 1, 1:, :] - G[0, 1, :-1, :]) / SP
        ax, ay = 0.5 * (ux_x[1:, :] + ux_x[:-1, :]), 0.5 * (uy_x[1:, :] + uy_x[:-1, :])
        bx, by = 0.5 * (ux_y[:, 1:] + ux_y[:, :-1]), 0.5 * (uy_y[:, 1:] + uy_y[:, :-1])
        return (1 + ax) * (1 + by) - bx * ay

    def nearest_d(xy, m=None):
        xi = np.clip(np.round(xy[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(xy[:, 1]).astype(int), 0, h - 1)
        return T8[PB if m is None else PB[m], yi, xi].astype(np.float64)

    def em(d, eps, sig, rounds=50):
        """eps, sigma of the two-part model on the distances d to the nearest same-way centre (half-normal + uniform
        over 0..DMAX)"""
        for _ in range(rounds):
            pl = (1 - eps) * 2 * np.exp(-d * d / (2 * sig * sig)) / (np.sqrt(2 * np.pi) * sig)
            pu = eps / DMAX
            r = pl / np.maximum(pl + pu, 1e-300)
            eps = float(1 - r.mean())
            sig = max(float(np.sqrt((r * d * d).sum() / max(r.sum(), 1e-9))), SIGMA_FLOOR_PX)
        return eps, max(sig, 0.5)

    def estimate(d, eps, sig):
        """`em`, or NothingToFit where its estimate isn't a number (no point to measure on): a sigma that isn't a
        number never lets the stages reach it"""
        eps, sig = em(d, eps, sig)
        if not (np.isfinite(eps) and np.isfinite(sig)):
            raise NothingToFit(f"the points' spread from the printed lines can't be estimated (eps {eps}, sigma "
                               f"{sig})")
        return eps, sig

    def share(xy):
        d = nearest_d(xy[BASE], BASE)
        return np.mean(d <= 1), np.mean(d <= 2), np.mean(d <= 4)

    eps, sig = estimate(nearest_d(Pp[BASE], BASE), 0.5, SW / 4)
    TAU = sig          # prior on the correction: today's fit is believed close; spread = today's measured misfit
    AREA = float(h * w)

    def em2(r, eps, sig, rounds=50):
        """control points: 2-D Gaussian of spread sig around their matched px, or anywhere in the crop (eps)"""
        for _ in range(rounds):
            pl = (1 - eps) * np.exp(-r * r / (2 * sig * sig)) / (2 * np.pi * sig * sig)
            pu = eps / AREA
            q = pl / np.maximum(pl + pu, 1e-300)
            eps = float(np.clip(1 - q.mean(), 1e-4, 0.5))
            sig = max(float(np.sqrt((q * r * r).sum() / max(2 * q.sum(), 1e-9))), SIGMA_FLOOR_PX)
        return eps, max(sig, 0.25)

    if NG:
        geps, gsig = em2(np.linalg.norm(GB_ - GX_, axis=1), 0.05, 2.0)
        log.info("control points %d: today eps %.3f, sigma %.2f px", NG, geps, gsig)
    else:
        log.info("no control points: the points alone")
    log.info("points %d; street width %.1f px; grid %d px; start (today): eps %.2f, sigma %.2f px; within 1/2/4 px "
             "%.1f%% %.1f%% %.1f%%", N, SW, SP, eps, sig, *(100 * a for a in share(Pp)))
    TAU_J = float(inputs.tau_j)         # how much today's placement stretches and shears across the sheet
    G = torch.zeros(1, 2, gh, gw, device=device, requires_grad=True)
    GBt, GXt = torch.from_numpy(GB_).to(device), torch.from_numpy(GX_).to(device)
    Pt = torch.from_numpy(Pp).to(device)
    weights_on_device = torch.from_numpy(np.ascontiguousarray(weights)).to(device)    # uploaded once; each stage blurs

    def loss(G, maps, s):
        v = on_maps.sample(maps, Pt + field_at_points.field(G))
        nll = -torch.log((1 - eps) * torch.clamp(v, min=0) + eps / DMAX)
        if NG:
            rg = torch.sum((GBt + field_at_control_points.field(G) - GXt) ** 2, dim=1)
            nllg = -torch.log((1 - geps) * torch.exp(-rg / (2 * gsig * gsig)) / (2 * np.pi * gsig * gsig) + geps / AREA)
            data = (torch.sum(nll * WPT) + torch.sum(nllg)) / NOBS * 2 * s * s
        else:
            data = torch.sum(nll * WPT) / NOBS * 2 * s * s
        prior = torch.sum(G ** 2) / (2 * TAU * TAU) / NOBS * 2 * s * s
        fold = torch.sum(torch.relu(-jdet(G)) ** 2) * 1e6
        ux_x = (G[0, 0, :, 1:] - G[0, 0, :, :-1]) / SP
        uy_x = (G[0, 1, :, 1:] - G[0, 1, :, :-1]) / SP
        ux_y = (G[0, 0, 1:, :] - G[0, 0, :-1, :]) / SP
        uy_y = (G[0, 1, 1:, :] - G[0, 1, :-1, :]) / SP
        shape = (torch.sum(ux_x ** 2) + torch.sum(uy_x ** 2) + torch.sum(ux_y ** 2) + torch.sum(uy_y ** 2)) / (2 * TAU_J ** 2) / NOBS * 2 * s * s
        return data + prior + shape + fold

    log.info("fitting on %s", device)
    t0 = time.time()
    s = SW / 2          # the two printed edges of a street (one street width apart) stay two ridges, not one
    stage = 0
    while True:
        last = s <= sig
        if last:
            s = sig
        maps = blur(weights_on_device, s, device)       # summed 2-D Gaussians: along a line, N(d; 0, s)
        opt = torch.optim.Adam([G], lr=0.25)
        stop = StopWhenSettled()
        steps = 0
        while steps < ITERS:
            opt.zero_grad()
            stage_loss = loss(G, maps, s)
            if stop_when_settled and stop.settled(steps, stage_loss.detach()):
                break
            stage_loss.backward()
            opt.step()
            steps += 1
        del maps
        with torch.no_grad():
            u = field_at_points.field(G).cpu().numpy()
            umax = float(torch.linalg.norm(G[0], dim=0).max())
            dmin = float(jdet(G).min())
            ug = field_at_control_points.field(G).cpu().numpy() if NG else np.zeros((0, 2), np.float32)
        eps, sig = estimate(nearest_d((Pp + u)[BASE], BASE), eps, sig)
        a1, a2, a4 = share(Pp + u)
        log.info("  stage %d: s %.2f px; steps %d; within 1/2/4 px %.1f%% %.1f%% %.1f%%; eps %.2f, sigma %.2f px; "
                 "control points off p99 %.1f px; moved p50 %.1f p90 %.1f px, biggest correction %.1f px; smallest "
                 "cell determinant %.2f; %.0fs", stage, s, steps, 100 * a1, 100 * a2, 100 * a4, eps, sig,
                 np.percentile(np.linalg.norm(GB_ + ug - GX_, axis=1), 99) if NG else float("nan"), np.median(np.linalg.norm(u, axis=1)),
                 np.percentile(np.linalg.norm(u, axis=1), 90), umax, dmin, time.time() - t0)
        stage += 1
        if last:
            break
        s = s / 2
    return Correction(grid=G.detach().cpu().numpy()[0], spacing=SP, origin=np.array([x0, y0]))
