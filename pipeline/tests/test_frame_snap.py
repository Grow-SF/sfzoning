"""Sides onto printed rules or the page edge (`snap`): from the network's border, through the fitted rectangle, each
side lands on the printed rule (or the page edge) with the highest measured posterior and follows that rule's inner
edge. Every number below is a row of the plan's "Measured values the tests draw from" table unless a comment says
otherwise."""
import numpy as np
import pytest

from sfzmaps.frame import border, rules, snap
from sfzmaps.frame.geometry import Lines
from synthetic_frame import RULE_READING, RULE_READING_INNER_P25, SIDES, _turn, make_border_page, measured_model

# frame offsets: top 81 px (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # table row "fitted side about the labelled side": median +1.9 px inward, sd 9.5 px


def _drawn(seed):
    """Four border offsets (px inward of each side) drawn from the measured side spread."""
    return dict(zip(SIDES, np.random.default_rng(seed).normal(SIDE_MEAN, SIDE_SD, 4)))


def _snap(lum, p):
    """The chain from the network's chances to the snapped frame: (frame, choices, kept by the frame)."""
    model = measured_model()
    fit = border.fit_rectangle(border.border_points(border.network_kept(p)), lum.shape, model.point_side)
    lines = snap.rule_lines(rules.rule_labels(lum), lum, p, fit.rect)
    fr, ch = snap.snap_frame(fit, lines, model, lum.shape)
    return fr, ch, fr.mask(lum.shape)


def _side_px(fr, side, shape=(1800, 2400)):
    """The side's offset (px inward of the page edge) at its middle, from `Lines.bound`."""
    g = Lines(fr, *shape)
    lo, hi = g.ends(side)
    return g.offset_of(side, g.bound(side, (lo + hi) / 2.0))


def test_the_network_class_of_an_inner_line_follows_its_reading():
    # the generator's `called` must be the even-odds class of its own chances on an inner line too: the 1964 line's
    # raw reading 0.225 is map, the long-line curve's 0.93 for it (spec "Why", item 2) is outside
    for reading in (0.225, 0.93):
        lum, p, tr = make_border_page(900, 1200, 0.4, {"top": 40.0, "bottom": 70.0, "left": 90.0, "right": 75.0},
                                      inner_line=dict(share_from_edge=0.090, length_share=0.414, start_share=0.256,
                                                      thick=11, reading=reading))
        assert tr["inner_line"].any()
        assert np.array_equal(tr["called"] == 0, p[0] >= p[1] + p[2])


def test_a_long_line_inside_the_map_is_not_a_side():                       # spec case 1, the 1964 line
    lum, p, tr = make_border_page(1800, 2400, 0.4, OFFS, border=_drawn(1), inner_line=dict(
        share_from_edge=0.090, length_share=0.414, start_share=0.256, thick=11, reading=0.225))
    fr, ch, kept = _snap(lum, p)
    assert ch["top"].kind == "rule" and abs(_side_px(fr, "top") - tr["offset"]["top"]) <= 1
    assert kept[tr["inner_line"]].all()


def test_a_double_frame_rule_puts_the_side_on_the_inner_rule():         # spec case 2
    # every side has a 5 px rule and a 15 px bar 10 px further out, read as measured on the training pages (inner
    # rule 0.680, bar 0.859: both outside at even odds). The left border is drawn at the measured p5 (-20.4 px), but
    # with the rule read outside the network's kept region stops at the rule's inner face (the map-read gap beyond
    # it is cut off by the rule), so what this tests is the choice between the inner rule and the outer bar when
    # both read outside: the offset likelihood and the inward-rule factor put every side on the inner rule.
    lum, p, tr = make_border_page(1800, 2400, -0.7, OFFS, border={**_drawn(2), "left": -20.4},
                                  rule_reading=RULE_READING)
    fr, ch, _ = _snap(lum, p)
    assert all(abs(_side_px(fr, s) - tr["offset"][s]) <= 1 for s in SIDES)


@pytest.mark.xfail(strict=True, reason=(
    "known limit, for the owner: an inner frame rule read as map (27% of the 177 measured innermost rules read at or "
    "below even odds, see RULE_READING) leaves the border outward of it, and the score then prefers the outer bar "
    "(left side 15 px out, certainty 0.70)"))
def test_a_double_frame_rule_read_as_map_inside_still_puts_the_side_on_the_inner_rule():
    # the inner rule at the measured p25 reading (0.448, map at even odds), the bar at its median (0.859); the left
    # border at the measured p5 (-20.4 px), so the kept region reaches over the rule and the gap to the bar
    lum, p, tr = make_border_page(1800, 2400, -0.7, OFFS, border={**_drawn(2), "left": -20.4},
                                  rule_reading=(RULE_READING_INNER_P25, RULE_READING[1]))
    fr, ch, _ = _snap(lum, p)
    assert abs(_side_px(fr, "left") - tr["offset"]["left"]) <= 1


def test_a_side_with_no_printed_rule_is_the_page_edge():                # spec case 3, test 1929 p14 left
    lum, p, tr = make_border_page(1800, 2400, 0.0, {**OFFS, "left": 12.0}, border=_drawn(3), unruled=("left",))
    fr, ch, _ = _snap(lum, p)
    assert ch["left"].kind == "page edge" and fr.offset["left"] == 0.0
    assert all(ch[s].kind == "rule" for s in ("top", "bottom", "right"))


def test_every_candidate_impossible_is_the_page_edge_at_its_share_not_nan():
    # a border model whose page-edge share is 0 (as the raw count gave on a label set with no page-edge side) and a
    # side with no rule in its span: the page edge, its only candidate, is impossible; the choice must still be a
    # number, the page edge at its share with nothing weighed against it
    fam = measured_model().fit_side
    ch = snap.snap_edge(-880.0, 1, (-1000.0, 1000.0), [], True, fam, -900.0, 0.0)
    assert ch.kind == "page edge" and ch.position == -900.0 and ch.line is None
    assert ch.certainty == 0.0 and ch.log_odds is None and ch.offset == 20.0
    # a box edge (no page edge offered) whose only rule is impossible (so far off that its likelihood underflows to
    # 0 in float64): no choice, as with no candidate
    cols = np.arange(-1000, 1001)
    rule = snap.RuleLine(True, cols, np.full(len(cols), -890.0), np.full(len(cols), -885.0), 0.5, 1e4)
    with np.errstate(over="ignore"):
        assert snap.snap_edge(1e200, 1, (-1000.0, 1000.0), [rule], True, fam, None, 30 / 204) is None


def test_a_frameless_page_is_four_page_edges():                         # spec case 4
    lum, p, tr = make_border_page(1800, 2400, 0.0, dict.fromkeys(SIDES))
    fr, ch, kept = _snap(lum, p)
    assert all(ch[s].kind == "page edge" for s in SIDES) and fr.phi == 0.0 and kept.all()


def test_a_wobbly_border_over_blank_paper_keeps_the_side_on_its_rule():  # spec case 7
    lum, p, tr = make_border_page(1800, 2400, 0.9, OFFS, border=_drawn(7), wobble=("left", 22.5),  # p95
                                  rule_reading=RULE_READING)
    fr, ch, kept = _snap(lum, p)
    # the strip's px more than 1 px inside the true side: a side fitted to the rule's ink lands within a small part
    # of a px of the truth, either way, so px nearer than that go with the rounding, not with the wobble
    Y, X = np.mgrid[0:1800, 0:2400]
    inside = _turn(0.9, X, Y, 1200, 900)[0] - tr["beta"]["left"] > 1
    assert abs(_side_px(fr, "left") - tr["offset"]["left"]) <= 1 and kept[tr["wobble_strip"] & inside].all()


def test_side_follows_its_rule_bow():
    lum, p, tr = make_border_page(1800, 2400, 0.3, OFFS, border=_drawn(8), bow_top=6.5)   # frame-facts |bow| p95
    fr, _, _ = _snap(lum, p)
    assert abs(fr.bow["top"] - 6.5) <= 1


def test_rules_read_exactly_outside_still_snap_onto_the_frame():
    # every frame rule and bar read exactly 1.0 (p = (0, 1, 0), as a float32 chance rounds there): the bottom rule,
    # inward of every top candidate and covering the top's whole span, must not veto them all (a factor 1 - cov r of
    # exactly 0 made a side jump to the opposite rule and the page grey, Task 5's pictures)
    lum, p, tr = make_border_page(1800, 2400, 0.3, OFFS, border=_drawn(11), rule_reading=(1.0, 1.0))
    assert (p[1][lum < 0.5] == 1.0).any()
    fr, ch, _ = _snap(lum, p)
    assert all(ch[s].kind == "rule" and abs(_side_px(fr, s) - tr["offset"][s]) <= 1 for s in SIDES)


def test_a_rule_side_beyond_the_page_edge_is_the_page_edge():
    # a full-length top rule whose inner face lies 2 px beyond the page's top edge (a page cropped through its rule):
    # the rule outscores the page edge, but `Frame` cuts nothing there, so the choice must say "page edge" too
    h, w = 1800, 2400
    rect = border.Rect(0.0, {"top": -h / 2 + 5, "bottom": -h / 2 + 140, "left": -w / 2 + 180, "right": -w / 2 + 150},
                       (h, w))
    fit = border.RectFit(rect, dict.fromkeys(SIDES, 0.25), 0.0, np.zeros((0, 5)))
    cols = np.arange(-w // 2, w // 2)
    top = snap.RuleLine(True, cols, np.full(len(cols), -h / 2 - 7.0), np.full(len(cols), -h / 2 - 2.0), 0.9, 1e4)
    fr, ch = snap.snap_frame(fit, [top], measured_model(), (h, w))
    assert ch["top"].kind == "page edge" and ch["top"].line is None and ch["top"].position == -h / 2
    assert fr.offset["top"] == 0.0 and not fr.framed("top")
    assert all(ch[s].kind == "page edge" for s in ("bottom", "left", "right"))
