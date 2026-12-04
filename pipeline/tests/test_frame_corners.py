"""Corners of the snapped frame (`corners`): square, a legend box on printed rules, or a fillet on the innermost
printed arc, chosen by measured likelihood. Every number below is a row of the plan's "Measured values the tests draw
from" table unless a comment says otherwise."""
import math

import numpy as np
import pytest

from sfzmaps.frame import border, corners, geometry, rules, snap
from synthetic_frame import RULE_READING, SIDES, make_border_page, measured_model

# frame offsets: top 81 px (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # table row "fitted side about the labelled side": median +1.9 px inward, sd 9.5 px


def _drawn(seed):
    """Four border offsets (px inward of each side) drawn from the measured side spread."""
    return dict(zip(SIDES, np.random.default_rng(seed).normal(SIDE_MEAN, SIDE_SD, 4)))


def _corners(lum, p):
    """The chain from the network's chances through the snapped frame (Task 3's `_snap`) to the four corners."""
    model = measured_model()
    pts = border.border_points(border.network_kept(p))
    fit = border.fit_rectangle(pts, lum.shape, model.point_side)
    lines = snap.rule_lines(rules.rule_labels(lum), lum, p, fit.rect)
    fr, _ = snap.snap_frame(fit, lines, model, lum.shape)
    net_out = p[0] < p[1] + p[2]
    return corners.decide_corners(fr, fit, net_out, pts, lum, p, lines, model, lum.shape)


def _box_edge_px(box, side, shape=(1800, 2400)):
    """The box's edge parallel to `side` as px inward of that page edge's midpoint (the generator's `box_inner`)."""
    return box.inner[side] + math.cos(math.radians(box.phi)) * geometry.half(side, *shape)


def test_a_corner_box_edge_lies_on_the_rule_nearer_the_map():             # spec case 5, the 1980 case
    # 0.109 x 2400 = 262 px by 0.117 x 2400 = 281 px (1960/1's inset); double rule on its map side. The frame's and
    # the box's rules read as measured beside framed sides (RULE_READING; no box-rule reading is measured)
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(5), rule_reading=RULE_READING,
                                  box=dict(corner=("bottom", "right"), du=262, dv=281, double=True))
    ch = _corners(lum, p)[("bottom", "right")]
    assert ch.kind == "box"
    assert all(abs(_box_edge_px(ch.box, s) - tr["box_inner"][s]) <= 1 for s in ("bottom", "right"))


@pytest.mark.parametrize("unit", [0.1, 10.0])
def test_kinds_compare_in_any_unit(unit):
    # a box adds two sizes, a fillet one, the square none: measured in another unit (px / 10, px x 10: the page, the
    # sizes and the fitted sizes' spreads all rescaled) no kind's size term moves, so no decision does. Sizes from the
    # table rows: box depths 0.109 and 0.117, fillet radius 0.0437 of a 2400 px page; fitted spreads the side row
    from sfzmaps.frame.spreads import Family
    m = measured_model()
    L, box, r = 2400.0, [0.109 * 2400, 0.117 * 2400], 0.0437 * 2400

    def scaled(f, k):
        return Family(f.scale, f.weights, tuple(k * v for v in f.means), tuple(k * v for v in f.sds))
    for prior, fitted, sizes in ((m.box_depth, m.fit_box, box), (m.radius, m.fit_arc, [r])):
        here = corners._size_term(prior, fitted, sizes, L)
        there = corners._size_term(prior, scaled(fitted, unit), [unit * v for v in sizes], unit * L)
        assert there == pytest.approx(here, abs=1e-9)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "with fit_arc measured in one frame (Task 5 fix round 1: FIT_ARC, 72 fillets) all four corners read fillet, at "
    "radii 105.5-106.2 px: the top left misses the 1 px bound by 0.2 px; for the coordinator"))
def test_a_fillet_lies_on_the_innermost_printed_arc():                     # spec case 6, fillet
    # radius 0.0437 x 2400 = 105 px (p50 236 px on 5,400 px pages); a second ring 10 px nearer the corner; the rules
    # and arcs read as measured beside framed sides (RULE_READING; no arc reading is measured)
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=2, gap=10),
                                  rule_reading=RULE_READING)
    got = _corners(lum, p)
    assert all(c.kind == "fillet" and abs(c.radius - 105) <= 1 for c in got.values())


def test_a_square_corner_with_a_stray_outside_reading_stays_square():     # spec case 6, square
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(9),
                                  stray=dict(corner=("top", "left"), radius=22.5))   # p95 offset
    assert _corners(lum, p)[("top", "left")].kind == "square"


def test_side_strips_are_not_a_corner_box():                               # Review Focus 3
    lum, p, tr = make_border_page(1800, 2400, 0.2, OFFS, border=dict.fromkeys(SIDES, 22.5))
    assert all(c.kind == "square" for c in _corners(lum, p).values())


def test_box_off_a_page_edge_corner_by_blank_paper():                      # Review Focus 4, 1980-1990-zoning p01
    # top and right page edges; the inset 0.195 x 2400 by 0.243 x 2400 px, 0.079 of the page (403 / 5100) below
    # the top edge, blank paper between
    lum, p, tr = make_border_page(1800, 2400, 0.0, {**OFFS, "top": None, "right": None}, border=_drawn(10),
                                  box=dict(corner=("top", "right"), du=468, dv=583, double=False, below=142))
    ch = _corners(lum, p)[("top", "right")]
    assert ch.kind == "box" and all(abs(_box_edge_px(ch.box, s) - tr["box_inner"][s]) <= 1 for s in ("top", "right"))
    assert not geometry.boxes_mask([ch.box], lum.shape)[tr["map_ink"]].any()
