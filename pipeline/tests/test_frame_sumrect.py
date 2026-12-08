"""The frame rectangle from the network's output alone (`frame.sumrect`)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from sfzmaps.frame import shape, sumrect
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
