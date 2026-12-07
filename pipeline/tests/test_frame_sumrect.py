"""The frame rectangle from the network's output alone (`frame.sumrect`)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from sfzmaps.frame import sumrect
from sfzmaps.frame.geometry import Canvas


def _brute(L):
    """Every sub-rectangle's sum: (best sum, smallest area among the best)."""
    R, C = L.shape
    best, area = -math.inf, None
    for r0, r1 in itertools.combinations_with_replacement(range(R), 2):
        for c0, c1 in itertools.combinations_with_replacement(range(C), 2):
            s = L[r0:r1 + 1, c0:c1 + 1].sum()
            a = (r1 - r0 + 1) * (c1 - c0 + 1)
            if s > best + 1e-12 or (abs(s - best) <= 1e-12 and a < area):
                best, area = s, a
    return best, area


@pytest.mark.parametrize("seed", range(12))
def test_max_sum_rect_is_the_brute_force_best(seed):
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(rng.integers(1, 7), rng.integers(1, 7)))
    sc, r0, r1, c0, c1 = sumrect.max_sum_rect(L)
    best, _ = _brute(L)
    assert sc == pytest.approx(best)
    assert L[r0:r1 + 1, c0:c1 + 1].sum() == pytest.approx(best)


def test_ties_go_to_the_smallest_rectangle():
    L = np.zeros((6, 7))
    L[2:4, 1:5] = 1.0           # the map
    L[1, 1:5] = 0.0             # a row that adds nothing (off the page)
    sc, r0, r1, c0, c1 = sumrect.max_sum_rect(L)
    assert (sc, r0, r1, c0, c1) == (8.0, 2, 3, 1, 4)


def test_ascent_reaches_the_best_from_a_start_inside_it():
    rng = np.random.default_rng(3)
    L = -np.abs(rng.normal(size=(20, 30)))
    L[4:15, 6:25] = np.abs(rng.normal(size=(11, 19)))
    sc, *idx = sumrect.ascend(L, 8, 10, 10, 12)
    assert tuple(idx) == (4, 14, 6, 24)
    assert sc == pytest.approx(L[4:15, 6:25].sum())


def _logits(h, w, phi, beta, rows, cols, strength=6.0, edge_cut=()):
    """Three heads' patch logits of a page whose frame is the rectangle (phi, beta): class 0 inside, class 1 outside.
    Sides in `edge_cut` run past the page (the scan cut them off)."""
    cv = Canvas.page(phi, h, w)
    y, x = np.mgrid[0:rows, 0:cols]
    u, v = cv.uv((x + 0.5) * w / cols - 0.5, (y + 0.5) * h / rows - 0.5)
    d = np.minimum.reduce([v - beta["top"], -v - beta["bottom"], u - beta["left"], -u - beta["right"]])
    inside = np.clip(d / (w / cols), -1, 1)       # a soft edge one patch wide
    z = np.stack([strength * inside, -strength * inside, np.full(inside.shape, -strength)]).astype(np.float32)
    return [z + np.float32(0.1 * k) for k in range(3)]


def _side_error(fit_rect, beta, phi):
    """Largest |beta difference| (px) and the tilt difference (degrees)."""
    return max(abs(fit_rect.beta[s] - beta[s]) for s in beta), abs(fit_rect.phi - phi)


@pytest.mark.parametrize("phi", [0.0, 0.7, -1.9])
def test_fit_recovers_a_tilted_frame(phi):
    h, w = 900, 700
    beta = {"top": -380.0, "bottom": -390.0, "left": -290.0, "right": -300.0}
    zs = _logits(h, w, phi, beta, 111, 86)
    got = sumrect.fit(zs, 1.0, (h, w))
    err, tilt = _side_error(got.rect, beta, phi)
    assert err < w / 86 / 2 + 1          # within half a patch: the logits' own resolution
    assert tilt < math.degrees(math.atan(1 / (h / 2))) * 2


def test_a_side_the_scan_cut_off_runs_past_the_page():
    h, w = 900, 700
    beta = {"top": -380.0, "bottom": -500.0, "left": -290.0, "right": -300.0}   # bottom 50 px past the page
    zs = _logits(h, w, 0.0, beta, 111, 86)
    got = sumrect.fit(zs, 1.0, (h, w))
    assert -got.rect.beta["bottom"] == pytest.approx(h / 2)    # stops at the page's edge, not past it


def test_a_page_with_no_map_has_no_rectangle():
    zs = [np.stack([np.full((20, 15), -5.0), np.full((20, 15), 5.0), np.full((20, 15), -5.0)]).astype(np.float32)]
    assert sumrect.fit(zs, 1.0, (400, 300)) is None


def test_log_odds_is_the_mean_over_heads_in_logs():
    rng = np.random.default_rng(0)
    zs = [rng.normal(size=(3, 4, 5)).astype(np.float32) for _ in range(3)]
    lat = sumrect.Lattice.of(0.0, 10.0, 10.0, (40, 50))     # one cell per patch, centres on the patch centres
    L = sumrect.log_odds(zs, 1.3, lat)[:4, :5]
    p = np.mean([np.exp(z / 1.3) / np.exp(z / 1.3).sum(0) for z in np.asarray(zs, np.float64)], axis=0)
    np.testing.assert_allclose(L, np.log(p[0] + p[2]) - np.log(p[1]), rtol=1e-5, atol=1e-5)
