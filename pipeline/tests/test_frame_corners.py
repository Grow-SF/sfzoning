"""`corners`: square, a legend box from the corner piece, or a fillet on the innermost printed arc; a year shares
its style. Numbers are the measured values in `synthetic_frame` unless a comment says otherwise."""
import math

import numpy as np

from sfzmaps.frame import border, corners, geometry, shape
from synthetic_frame import RULE_READING, SIDES, make_border_page, measured_model

# frame offsets (px): top 81 (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # the network's border about the labelled side: median +1.9 px inward, sd 9.5 px


def _drawn(seed):
    """Four border offsets (px inward of each side) drawn from the side spread."""
    return dict(zip(SIDES, np.random.default_rng(seed).normal(SIDE_MEAN, SIDE_SD, 4)))


def _corners(lum, p):
    """The four corners decided from the network's chances: the rectangle of the network's border at page px
    (`border.fit_rectangle`, standing in for `sumrect`, whose patch logits these page chances do not have) as the
    frame, the points' shares about it, arc strokes read on `p`."""
    model = measured_model()
    pts = border.border_points(border.network_kept(p))
    rect = border.fit_rectangle(pts, lum.shape).rect
    fit = border.side_shares(pts, rect, model.point_side)
    return corners.decide_corners(shape.frame_of(rect), fit, p[0] < p[1] + p[2], pts, lum, p, model, lum.shape)


def test_side_strips_are_square_corners():
    lum, p, _ = make_border_page(1800, 2400, 0.2, OFFS, border=dict.fromkeys(SIDES, 22.5))
    assert all(c.kind == "square" for c in _corners(lum, p).values())


def test_a_corner_box_edge_is_the_corner_pieces():
    # a legend box at the bottom right, 262 x 281 px, a double rule on its map side; the network's outside runs to the
    # box's edge moved by its side's drawn border offset: the box's edges are the piece's, wherever its rules are
    drawn = _drawn(5)
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=drawn, rule_reading=RULE_READING,
                                  box=dict(corner=("bottom", "right"), du=262, dv=281, double=True))
    ch = _corners(lum, p)[("bottom", "right")]
    assert ch.kind == "box"
    edge = {s: ch.box.inner[s] + math.cos(math.radians(ch.box.phi)) * geometry.half(s, 1800, 2400) for s in ch.box.inner}
    assert all(abs(edge[s] - (tr["box_inner"][s] + drawn[s])) <= 2 for s in ("bottom", "right"))


def test_a_fillet_lies_on_the_innermost_printed_arc():
    # radius 105 px and a second 4 px ring 10 px nearer the corner: every corner a fillet on the inner ring
    gap = 10
    lum, p, _ = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=2, gap=gap),
                                 rule_reading=RULE_READING)
    assert all(c.kind == "fillet" and abs(c.radius - 105) < (4 + gap) / 2 for c in _corners(lum, p).values())


def _flat_page(L, u0, model, L_max):
    """`PageCorners` of a frame 0.75 L by L (long side L) whose corners' points peak at a fillet of log share u0
    (0.01 wide), every arc covered whole and no stroke kept."""
    radii = np.arange(1.0, math.floor(0.75 * L) + 1)
    ll = -0.5 * ((np.log(radii / L) - u0) / 0.01) ** 2
    lr = corners._cover_lr(1.0, model)
    ev = {c: corners._CornerEvidence(float(ll.max()), None, ll.copy(), None, lr) for c in geometry.CORNERS}
    return corners._page_corners(ev, radii, float(L), model, L_max)


def test_a_year_shares_its_rounded_style():
    # pages 4,000 and 6,000 px long whose points give a radius of 0.06 of the frame: both decided rounded in the year
    m = measured_model()
    pages = [_flat_page(L, math.log(0.06), m, 6000.0) for L in (4000.0, 6000.0)]
    year = corners.year_corners(pages, m)
    assert year.p_round > 0.5
    assert all(c.kind == "fillet" for pg in pages for c in corners._decide_page(pg, year, m).values())
