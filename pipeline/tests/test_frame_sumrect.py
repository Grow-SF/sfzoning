"""The frame rectangle from the network's output alone (`frame.sumrect`)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from sfzmaps.frame import corners, learned, shape, sumrect
from sfzmaps.frame.geometry import Canvas


def _brute(L):
    """(best sum, smallest area among the rectangles with it) over every sub-rectangle."""
    R, C = L.shape
    best, area = -math.inf, None
    for r0, r1 in itertools.combinations_with_replacement(range(R), 2):
        for c0, c1 in itertools.combinations_with_replacement(range(C), 2):
            s, a = L[r0:r1 + 1, c0:c1 + 1].sum(), (r1 - r0 + 1) * (c1 - c0 + 1)
            if s > best or (s == best and a < area):
                best, area = s, a
    return best, area


@pytest.mark.parametrize("seed", range(4))
def test_the_search_is_the_brute_force_best_and_the_smallest_of_ties(seed):
    # whole-number cells (exact sums) with a margin of cells off the page (0), so larger rectangles tie the best
    L = np.pad(np.random.default_rng(seed).integers(-3, 4, (5, 5)).astype(np.float64), 1)
    sc, r0, r1, c0, c1 = sumrect.max_sum_rect(L)
    assert (sc, (r1 - r0 + 1) * (c1 - c0 + 1)) == _brute(L)


H, W, ROWS, COLS = 300, 240, 30, 24      # a small page on a coarse network grid (10 px patches)


def _logits(phi, beta):
    """One head's patch logits of a page whose frame is the rectangle (phi, beta): class 0 inside, class 1
    outside, a soft edge one patch wide."""
    cv = Canvas.page(phi, H, W)
    y, x = np.mgrid[0:ROWS, 0:COLS]
    u, v = cv.uv((x + 0.5) * W / COLS - 0.5, (y + 0.5) * H / ROWS - 0.5)
    d = np.minimum.reduce([v - beta["top"], -v - beta["bottom"], u - beta["left"], -u - beta["right"]])
    inside = np.clip(d / (W / COLS), -1, 1)
    return [np.stack([6 * inside, -6 * inside, np.full(inside.shape, -6.0)]).astype(np.float32)]


def test_a_tilted_frame_is_found():
    beta = {"top": -130.0, "bottom": -135.0, "left": -100.0, "right": -105.0}
    got = sumrect.fit(_logits(0.7, beta), 1.0, (H, W)).rect
    assert max(abs(got.beta[s] - beta[s]) for s in beta) < W / COLS        # within a patch
    assert abs(got.phi - 0.7) < math.degrees(math.atan(W / COLS / (H / 2)))  # within the tilt one patch moves


def test_a_side_cut_off_by_the_page_is_the_page_edge():
    beta = {"top": -130.0, "bottom": -170.0, "left": -100.0, "right": -105.0}   # bottom 20 px past the page
    got = sumrect.fit(_logits(0.7, beta), 1.0, (H, W)).rect
    frame = shape.frame_of(got)
    assert not frame.framed("bottom") and all(frame.framed(s) for s in ("top", "left", "right"))


def test_frame_log_odds_cuts_a_frame_bar_that_raw_logits_leave_in():
    # A 3-px black frame bar sits just inside the boundary patch; the boundary patch predicts p_out ~0.7 while
    # interior patches are confident (L = +8). Bilinear logit interpolation pulls L=0 outward past the bar, leaving
    # the bar inside the raw cut; the calibrated frame_log_odds cuts the entire bar while keeping the blank margin
    # paper and map ink inside it.
    beta = {"top": -111.0, "bottom": -111.0, "left": -81.0, "right": -81.0}
    phi = 0.5
    cv = Canvas.page(phi, H, W)
    y, x = np.mgrid[0:H, 0:W]
    u, v = cv.uv(x, y)
    d_px = np.minimum.reduce([v - beta["top"], -v - beta["bottom"], u - beta["left"], -u - beta["right"]])
    bar = (d_px >= -3.0) & (d_px < 0.0)
    map_ink = d_px >= 20.0
    lum = np.where(bar | map_ink, 0.0, 1.0).astype(np.float32)

    py, px = np.mgrid[0:ROWS, 0:COLS]
    pu, pv = cv.uv((px + 0.5) * W / COLS - 0.5, (py + 0.5) * H / ROWS - 0.5)
    d_p = np.minimum.reduce([pv - beta["top"], -pv - beta["bottom"], pu - beta["left"], -pu - beta["right"]])
    # Boundary patch contains the bar near its inner edge (centre at d_p ~ -4 -> p_out ~0.70, L ~ -0.85),
    # while the next patch inward is fully inside (L = +8) and outer patches are fully outside (L = -8).
    logit_diff = np.where(d_p > 0.0, 8.0, np.where(d_p < -10.0, -8.0, -0.85))
    z = np.stack([0.5 * logit_diff, -0.5 * logit_diff, np.full(d_p.shape, -12.0)]).astype(np.float32)

    raw_fit = sumrect.fit([z], 1.0, (H, W))
    raw_kept = shape.frame_of(raw_fit.rect).mask((H, W))
    assert (bar & raw_kept).sum() > 0.5 * bar.sum()    # raw logits leave most of the frame bar in the crop

    ch = learned.Chances(ink=(0.0, 1.0), frame_ink=(2.0, 2.0))
    cal_fit = sumrect.fit([z], 1.0, (H, W), lum=lum, chances=ch)
    cal_kept = shape.frame_of(cal_fit.rect).mask((H, W))
    assert cal_fit.rect.beta == beta                   # calibrated frame_log_odds lands on the inner edge of the bar
    assert (bar & cal_kept).sum() < 0.1 * bar.sum()    # cutting >90% of the 0.5-deg tilted bar (raw leaves >90%)
    assert (map_ink & ~cal_kept).sum() == 0            # and cuts none of the map ink
    blank_inside = (d_px >= 2.0) & (d_px < 20.0)
    assert cal_kept[blank_inside].mean() > 0.95        # and keeps the blank margin paper inside the frame


def test_frame_log_odds_keeps_a_page_edge_side_unframed_and_validates_args():
    beta = {"top": -130.0, "bottom": -170.0, "left": -100.0, "right": -105.0}
    lum = np.full((H, W), 0.9, np.float32)
    ch = learned.Chances(ink=(0.0, 1.0), frame_ink=(2.0, 2.0))
    got = sumrect.fit(_logits(0.7, beta), 1.0, (H, W), lum=lum, chances=ch).rect
    frame = shape.frame_of(got)
    assert not frame.framed("bottom") and all(frame.framed(s) for s in ("top", "left", "right"))
    with pytest.raises(ValueError, match="both lum and chances"):
        sumrect.fit(_logits(0.7, beta), 1.0, (H, W), lum=lum)
    with pytest.raises(ValueError, match="does not match"):
        sumrect.fit(_logits(0.7, beta), 1.0, (H, W), lum=np.ones((10, 10), np.float32), chances=ch)


def test_corners_cut_a_corner_box_on_the_calibrated_frame_log_odds_field():
    # A framed page with a 60x70 px corner legend box at bottom-right (outside in the patch logits): corners.decide
    # on fit.L from calibrated frame_log_odds cuts the corner box while leaving the other three corners square.
    beta = {"top": -120.0, "bottom": -120.0, "left": -90.0, "right": -90.0}
    z = _logits(0.0, beta)[0].copy()
    py, px = np.mgrid[0:ROWS, 0:COLS]
    y_c, x_c = (py + 0.5) * H / ROWS, (px + 0.5) * W / COLS
    # Bottom-right corner of the frame is at (x = W/2 + 90 = 210, y = H/2 + 120 = 270); box covers 60x70 px inward
    in_box = (y_c >= 210.0) & (y_c <= 270.0) & (x_c >= 140.0) & (x_c <= 210.0)
    z[0, in_box] = -6.0
    z[1, in_box] = 6.0
    y, x = np.mgrid[0:H, 0:W]
    lum = np.where((x >= 40) & (x <= 200) & (y >= 40) & (y <= 260), 0.7, 1.0).astype(np.float32)
    ch = learned.Chances(ink=(0.0, 1.0), frame_ink=(2.0, 2.0))
    fit = sumrect.fit([z], 1.0, (H, W), lum=lum, chances=ch)
    bounds = corners.CornerBounds(min_short_frac=0.2, max_aspect=1.8)
    got = corners.decide(fit, shape.frame_of(fit.rect), bounds=bounds)
    assert got[("bottom", "right")].kind == "box"
    assert abs(got[("bottom", "right")].size[0] - 60.0) <= H / ROWS
    assert abs(got[("bottom", "right")].size[1] - 70.0) <= W / COLS
    assert all(got[c].kind == "square" for c in got if c != ("bottom", "right"))


def test_frame_log_odds_handles_large_tilt_rotation():
    # Exercises non-trivial affine rotations in M_p and M_l (phi = 20 deg) on a non-square page.
    beta = {"top": -75.0, "bottom": -70.0, "left": -55.0, "right": -60.0}
    phi = 20.0
    cv = Canvas.page(phi, H, W)
    y, x = np.mgrid[0:H, 0:W]
    u, v = cv.uv(x, y)
    inside = (v >= beta["top"]) & (-v >= beta["bottom"]) & (u >= beta["left"]) & (-u >= beta["right"])
    lum = np.where(inside, 0.85, 0.2).astype(np.float32)
    ch = learned.Chances(ink=(0.0, 1.0), frame_ink=(1.5, 1.5))
    fit = sumrect.fit(_logits(phi, beta), 1.0, (H, W), lum=lum, chances=ch)
    assert abs(fit.rect.phi - phi) < 1.0
    assert all(abs(fit.rect.beta[s] - beta[s]) <= 10.0 for s in beta)
