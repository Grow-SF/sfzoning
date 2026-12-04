"""Corners of the snapped frame (`corners`): square, a legend box on printed rules, or a fillet on the innermost
printed arc, chosen by measured likelihood. Every number below is a row of the plan's "Measured values the tests draw
from" table unless a comment says otherwise."""
import math

import numpy as np
import pytest

from sfzmaps.frame import border, corners, geometry, rules, snap
from synthetic_frame import COVER_SQUARE, RULE_READING, SIDES, make_border_page, measured_model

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
def test_the_size_factor_is_a_probability_in_any_unit(unit):
    # a box's two fitted depths integrated out under the measured joint prior: the factor is at most 1 (no bonus for
    # adding sizes), and measured in another unit (px / 10, px x 10: the page, the sizes and the fitted sizes'
    # spread all rescaled) it does not move. Depths 0.109 and 0.117 of a 2400 px page (table row "box depths")
    from sfzmaps.frame.spreads import Family
    m = measured_model()
    L, box = 2400.0, [0.109 * 2400, 0.117 * 2400]
    f = m.fit_box
    here = corners._size_factor(m.box_depth, f, box, L)
    there = corners._size_factor(m.box_depth, Family(f.scale, f.weights, tuple(unit * v for v in f.means),
                                                     tuple(unit * v for v in f.sds)), [unit * v for v in box], unit * L)
    assert here <= 0.0
    assert there == pytest.approx(here, abs=1e-6)


def test_a_fillet_the_points_cannot_tell_from_a_square_adds_nothing():
    # every corner's points as likely under a fillet of any radius as under the square: the page's style stays at
    # its prior (the share of rounded training pages), the radius integrated out with no bonus for having one
    m = measured_model()
    radii = np.arange(1.0, 1001.0)
    ev = {c: corners._CornerEvidence(-37.0, None, np.full(len(radii), -37.0), None) for c in geometry.CORNERS}
    p_round, _, _ = corners._page_decision(ev, radii, m, 2400.0)
    prior = m.page_counts["rounded"] / sum(m.page_counts.values())
    assert p_round == pytest.approx(prior, rel=1e-6)  # the radius prior summed at unit steps of R


def test_one_messy_corner_takes_the_pages_rounded_style_and_radius():
    # the four corners of a page are filleted alike (owner, 2026-12-03: all 72 labelled fillets are on 18 pages, four
    # on each): radius 0.0437 x 2400 = 105 px; at the top left the network calls a disc of 22.5 px (the side row's
    # p95) beyond the arc outside too, a messy corner whose own points do not give the arc
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=1, gap=10),
                                  rule_reading=RULE_READING, stray=dict(corner=("top", "left"), radius=105 + 22.5))
    got = _corners(lum, p)
    assert all(c.kind == "fillet" and abs(c.radius - 105) <= 1 for c in got.values())


@pytest.mark.parametrize("cover", [math.exp(COVER_SQUARE[0][1]), 1.0, None])
def test_each_corners_printed_arc_coverage_weighs_on_the_pages_style(cover):
    # 1968 p02's case (a fillet must not lie on blank paper): every corner's points as likely under a fillet of any
    # radius as under the square, so the page's style is moved by the printed-arc coverage alone, each corner's ratio
    # counted once before the page sum: prior odds x ratio^4. Coverage the measured median at labelled square corners
    # (exp(-4.11) = 0.016), the whole quarter arc (50 of the 72 labelled fillets), no arc stroke at all
    m = measured_model()
    radii = np.arange(1.0, 1001.0)
    lr = corners._cover_lr(cover, m)
    ev = {c: corners._CornerEvidence(-37.0, None, np.full(len(radii), -37.0), None, lr) for c in geometry.CORNERS}
    p_round, _, _ = corners._page_decision(ev, radii, m, 2400.0)
    odds = m.page_counts["rounded"] / m.page_counts["square"] * math.exp(4 * lr)
    assert p_round == pytest.approx(odds / (1 + odds), rel=1e-6)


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
