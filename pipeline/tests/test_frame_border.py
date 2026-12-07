"""The network's border, a label's fitted rectangle and the border points' shares about a rectangle (`border`).
Numbers come from the measured-values table (`synthetic_frame`) unless a comment says otherwise."""
import math

import numpy as np
import pytest

from sfzmaps.frame import border
from sfzmaps.frame.layout import LONG_PATCHES

from synthetic_frame import SIDES, WOBBLE_RUN_P95, draw, make_border_page, point_side_family

# frame offsets (px): top 81 (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFSETS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # fitted side about the labelled side: median +1.9 px inward, sd 9.5 px


def _xy(phi, h, w, side, e, along):
    """Page px (column, row) whose centre is at (e, along) from `side`, frame turned `phi` degrees about the page
    centre; written independently of `geometry`."""
    u, v = {"top": (along, e), "bottom": (along, -e), "left": (e, along), "right": (-e, along)}[side]
    t = math.radians(phi)
    return w / 2 + math.cos(t) * u - math.sin(t) * v - 0.5, h / 2 + math.sin(t) * u + math.cos(t) * v - 0.5


def synthetic_points(phi, h, w, rng, family):
    """Border points of the `OFFSETS` rectangle, one per px along each side, offset inward by draws from `family`.

    Plus a bottom-right box piece (typed: 262 px along the bottom, 281 up the right, 0.109 and 0.117 of the long
    side) whose inner edges replace the sides' points there, with the same spread; and on the left a sinusoidal
    wobble 0 to 22.5 px deep over the p95 unheld run (`WOBBLE_RUN_P95` patches of long side / `LONG_PATCHES`).
    Returns (points, truth: betas, share of points on the box edges)."""
    c = math.cos(math.radians(phi))
    half = {"top": h / 2, "bottom": h / 2, "left": w / 2, "right": w / 2}
    beta = {s: OFFSETS[s] - c * half[s] for s in SIDES}
    du, dv = round(0.109 * max(h, w)), round(0.117 * max(h, w))
    span = {"top": (beta["left"], -beta["right"]), "bottom": (beta["left"], -beta["right"] - du),
            "left": (beta["top"], -beta["bottom"]), "right": (beta["top"], -beta["bottom"] - dv)}
    pts, n_else = [], 0
    for s in SIDES:
        along = np.arange(math.ceil(span[s][0]), math.floor(span[s][1]) + 1, dtype=np.float64)
        off = draw(family, len(along), rng)
        if s == "left":
            length = WOBBLE_RUN_P95 * max(h, w) / LONG_PATCHES
            a0 = (span[s][0] + span[s][1] - length) / 2
            t = (along - a0) / length
            inside = (t >= 0) & (t <= 1)
            off[inside] += 22.5 * (1 - np.cos(2 * np.pi * t[inside])) / 2
        pts.append(np.column_stack(_xy(phi, h, w, s, beta[s] + off, along)))
    along_v = np.arange(math.ceil(-beta["bottom"] - dv), math.floor(-beta["bottom"]) + 1, dtype=np.float64)
    along_u = np.arange(math.ceil(-beta["right"] - du), math.floor(-beta["right"]) + 1, dtype=np.float64)
    for s, depth, along in (("right", du, along_v), ("bottom", dv, along_u)):
        pts.append(np.column_stack(_xy(phi, h, w, s, beta[s] + depth + draw(family, len(along), rng), along)))
        n_else += len(along)
    pts = np.concatenate(pts)
    return pts, dict(beta=beta, elsewhere_share=n_else / len(pts))


def test_kept_region_is_the_largest_map_region():
    lum, p, tr = make_border_page(900, 1200, 0.0, OFFSETS)
    p[:, 10:30, 10:30] = np.array([0.9, 0.1, 0.0])[:, None, None]     # a map-read island in the margin
    kept = border.network_kept(p)
    assert not kept[10:30, 10:30].any() and (kept == (tr["called"] == 0)).mean() > 0.999


def test_border_points_are_the_kept_regions_outer_contour():
    kept = np.zeros((60, 80), bool)
    kept[10:50, 20:70] = True
    kept[25:35, 40:50] = False                      # a hole: not part of the border
    pts = border.border_points(kept)
    ring = np.zeros_like(kept)
    ring[10:50, 20:70] = True
    ring[11:49, 21:69] = False
    assert len(pts) == ring.sum()
    assert ring[pts[:, 1].astype(int), pts[:, 0].astype(int)].all()


def test_the_shares_about_the_frame_find_the_corner_piece_as_elsewhere():
    fam = point_side_family()
    rng = np.random.default_rng(0)
    pts, truth = synthetic_points(phi=1.2, h=1800, w=2400, rng=rng, family=fam)
    rect = border.Rect(1.2, truth["beta"], (1800, 2400))
    got = border.side_shares(pts, rect, fam)
    assert got.rect is rect
    assert abs(got.elsewhere_share - truth["elsewhere_share"]) < 0.05
    assert got.resp.shape == (len(pts), 5) and np.allclose(got.resp.sum(axis=1), 1.0)


def test_a_labels_rectangle_of_a_drawn_page_border():
    rng = np.random.default_rng(1)
    drawn = dict(zip(SIDES, rng.normal(SIDE_MEAN, SIDE_SD, 4)))
    lum, p, tr = make_border_page(1800, 2400, 0.7, OFFSETS, border=drawn)
    got = border.fit_rectangle(border.border_points(border.network_kept(p)), (1800, 2400))
    assert abs(got.rect.phi - 0.7) < 0.05
    assert all(abs(got.rect.beta[s] - (tr["beta"][s] + drawn[s])) < 1.5 for s in SIDES)


@pytest.mark.parametrize("rows, cols", [(5, 5), (20, 20), (8, 400), (400, 8)])
def test_small_and_narrow_regions_stay_bounded_and_upright(rows, cols):
    # the along density must not grow as a side shrinks, or every likelihood is unbounded at zero area
    kept = np.zeros((1800, 2400), bool)
    kept[700:700 + rows, 1000:1000 + cols] = True
    rect = border.fit_rectangle(border.border_points(kept), (1800, 2400)).rect
    b = rect.beta
    assert abs(rect.phi) < 1e-9
    assert abs(-b["bottom"] - b["top"] - (rows - 1)) < 1e-6 and abs(-b["right"] - b["left"] - (cols - 1)) < 1e-6


def test_no_points_is_an_error():
    with pytest.raises(ValueError):
        border.fit_rectangle(np.zeros((0, 2)), (100, 100))


def test_a_quarter_turn_renames_the_sides():
    rect = border.Rect(-53.0, {"top": -300.0, "bottom": -320.0, "left": -500.0, "right": -480.0}, (900, 1200))
    back = border._upright(border.RectFit(rect, 0.0, np.zeros((3, 5)))).rect
    rng = np.random.default_rng(4)
    x, y = rng.uniform(0, 1200, 50), rng.uniform(0, 900, 50)
    d0, d1 = rect.distances(x, y), back.distances(x, y)
    assert -45.0 < back.phi <= 45.0
    assert sorted(np.round(np.concatenate([d0[s] for s in SIDES]), 6)) == \
        sorted(np.round(np.concatenate([d1[s] for s in SIDES]), 6))
