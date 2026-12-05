"""Sides onto printed rules or the page edge (`snap`): from the network's border, through the fitted rectangle, each
side lands on the printed rule (or the page edge) with the highest measured posterior and follows that rule's inner
edge. Every number below is a row of the plan's "Measured values the tests draw from" table unless a comment says
otherwise."""
import numpy as np
import pytest
from scipy.special import logsumexp

from sfzmaps.frame import border, learned, rules, snap, spreads
from sfzmaps.frame.geometry import Lines, half
from synthetic_frame import RULE_READING, RULE_READING_INNER_P25, SIDES, _turn, make_border_page, measured_model

# frame offsets: top 81 px (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # table row "fitted side about the labelled side": median +1.9 px inward, sd 9.5 px


def _drawn(seed):
    """Four border offsets (px inward of each side) drawn from the measured side spread."""
    return dict(zip(SIDES, np.random.default_rng(seed).normal(SIDE_MEAN, SIDE_SD, 4)))


def _snap(lum, p):
    """The chain from the network's chances to the snapped frame: (frame, choices, kept by the frame). The rule lines
    are read on `p` itself (in the pipeline, the learned chances), so their readings are the page's own."""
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
    ch = snap.snap_edge(-880.0, 1, (-1000.0, 1000.0), [], True, fam, -900.0, 0.0, opposite=900.0)  # 1800 px page
    assert ch.kind == "page edge" and ch.position == -900.0 and ch.line is None
    assert ch.certainty == 0.0 and ch.log_odds is None and ch.offset == 20.0
    # a box edge (no page edge offered) whose only rule is impossible (so far off that its likelihood underflows to
    # 0 in float64): no choice, as with no candidate
    cols = np.arange(-1000, 1001)
    rule = snap.RuleLine(True, cols, np.full(len(cols), -890.0), np.full(len(cols), -885.0), 0.5, 1e4)
    with np.errstate(over="ignore"):
        assert snap.snap_edge(1e200, 1, (-1000.0, 1000.0), [rule], True, fam, None, 30 / 204, opposite=900.0) is None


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


def _lines_of(lum, p):
    model = measured_model()
    fit = border.fit_rectangle(border.border_points(border.network_kept(p)), lum.shape, model.point_side)
    return model, fit, snap.rule_lines(rules.rule_labels(lum), lum, p, fit.rect)


def test_candidates_reproduce_todays_choice():
    # with the network's edge never off (off_share 0, today's model) the best of every side's candidates is the side's
    # choice, to the last bit: the double frame rule page (rule, bar and page edge on every side) and the 1964 line
    for lum, p, _ in (make_border_page(1800, 2400, -0.7, OFFS, border={**_drawn(2), "left": -20.4},
                                       rule_reading=RULE_READING),
                      make_border_page(1800, 2400, 0.4, OFFS, border=_drawn(1), inner_line=dict(
                          share_from_edge=0.090, length_share=0.414, start_share=0.256, thick=11, reading=0.225))):
        model, fit, lines = _lines_of(lum, p)
        rect = fit.rect
        for s in SIDES:
            inward, span = snap.INWARD[s], rect.ends(s)
            edge = snap.page_edge_across(rect, s, span)
            args = (inward * rect.beta[s], inward, span, lines, s in ("top", "bottom"), model.fit_side, edge,
                    model.edge_share)
            o = snap.OPPOSITE[s]
            kw = dict(opposite=snap.INWARD[o] * rect.beta[o])  # the fitted rectangle's opposite side
            cands = snap.side_candidates(*args, 0.0, 3300.0, **kw)
            ch = snap.snap_edge(*args, **kw)
            assert len(cands) >= 2 and snap.snap_edge(*args, off_share=0.0, extent=3300.0, **kw) == ch
            score = np.array([c.score for c in cands])
            best = int(np.argmax(score))
            c = cands[best]
            assert (c.kind, c.inner, c.line, c.offset, c.coverage) == (
                ch.kind, ch.position, ch.line, ch.offset, ch.coverage)
            assert ch.certainty == float(np.exp(score[best] - logsumexp(score)))
            assert ch.log_odds == float(score[best] - np.max(np.delete(score, best)))


def test_full_rule_far_from_the_network_edge_is_within_reach():
    # the network's fitted side spilled 250 px outward of a full-length rule (trace report: 19-25 nats below the page
    # edge with the fitted spread alone). fit_side N(0, 10), the edge off with chance 0.01 over a 3300 px page (the
    # brief's numbers for this case); the rule covers 99% of the side, the page edge lies 294 px outward of the side
    fam = spreads.Family.gaussian("px", 0.0, 10.0)
    cols = np.arange(-990, 991)  # 1981 of the span's 2001 columns: 99%
    rule = snap.RuleLine(True, cols, np.full(len(cols), 245.0), np.full(len(cols), 250.0), RULE_READING[0], 1e4)
    edge_share = measured_model().edge_share
    args = (0.0, 1, (-1000.0, 1000.0), [rule], True, fam, -294.0, edge_share)
    kw = dict(opposite=3300.0 - 294.0)  # the page's far edge
    by = {c.kind: c for c in snap.side_candidates(*args, 0.01, 3300.0, **kw)}
    assert by["rule"].offset == -250.0 and by["page edge"].offset == 294.0
    assert by["rule"].score > by["page edge"].score
    assert snap.snap_edge(*args, off_share=0.01, extent=3300.0, **kw).kind == "rule"
    # 250 px out the fitted spread is ~e^-315: the rule's score is the edge-off level, prior x coverage x 0.01 / 3300
    # (no line inward of it), where the fitted spread alone puts it some 300 nats lower
    off_level = np.log1p(-edge_share) + np.log(1981 / 2001) + np.log(0.01) - np.log(3300.0)
    assert by["rule"].score == pytest.approx(off_level, abs=1e-9)
    alone = {c.kind: c for c in snap.side_candidates(*args, 0.0, 3300.0, **kw)}
    assert alone["rule"].score < off_level - 300


def test_spacing_of_page_edges_is_the_page_size():
    # an upright rect with no printed rule: each side's only candidate is the page edge, whose spacing is the page's
    h, w = 500, 800
    rect = border.Rect(0.0, {"top": -h / 2 + 40, "bottom": -h / 2 + 60, "left": -w / 2 + 70, "right": -w / 2 + 50},
                       (h, w))
    fit = border.RectFit(rect, dict.fromkeys(SIDES, 0.25), 0.0, np.zeros((0, 5)))
    cands = snap.candidates_of(fit, [], measured_model(), (h, w))
    assert all(len(cands[s]) == 1 and cands[s][0].kind == "page edge" for s in SIDES)
    assert snap.spacing(cands["left"][0], cands["right"][0], "left", rect) == 800.0
    assert snap.spacing(cands["right"][0], cands["left"][0], "right", rect) == 800.0
    assert snap.spacing(cands["top"][0], cands["bottom"][0], "top", rect) == 500.0


def test_snap_frame_takes_the_chosen_sides():
    # the double frame rule page, each side given its runner-up (the outer bar or the page edge): the frame sits on it
    lum, p, _ = make_border_page(1800, 2400, -0.7, OFFS, border={**_drawn(2), "left": -20.4},
                                 rule_reading=RULE_READING)
    model, fit, lines = _lines_of(lum, p)
    cands = snap.candidates_of(fit, lines, model, lum.shape)
    chosen = {}
    for s in SIDES:
        c = sorted(cands[s], key=lambda c: c.score)[-2]
        chosen[s] = snap.EdgeChoice(c.kind, c.inner, c.line, 0.5, None, c.offset, c.coverage)
    own, _ = snap.snap_frame(fit, lines, model, lum.shape)
    fr, ch = snap.snap_frame(fit, lines, model, lum.shape, chosen=chosen)
    g = Lines(fr, *lum.shape)
    assert any(chosen[s].kind == "rule" for s in SIDES)
    for s in SIDES:
        assert ch[s] == chosen[s] and _side_px(fr, s) != _side_px(own, s)
        if chosen[s].kind == "rule":
            lo, hi = g.ends(s)
            assert abs(snap.INWARD[s] * g.bound(s, (lo + hi) / 2.0) - chosen[s].position) <= 1
        else:
            assert not fr.framed(s)


def test_a_long_rule_read_low_charges_the_candidates_outward_of_it_by_its_learned_chance():
    # the network under-reads whole printed rules (`learned`): a long rule it reads at 0.3 is frame or box nearly nine
    # times in ten. The rule lines are read on the learned chances, so a frame rule outward of that long rule is
    # charged log(1 - cov x the learned chance), not log(1 - cov x 0.3). The test's curve is the measured fit
    # (amendment 6, as `test_frame_learned`'s MEASURED), chosen for this test; the page is a blank 200 x 1001 px with
    # two 3-px rules 800 px long, the frame rule (read 0.9) above the long rule (read 0.3), the rest read as map (an
    # odd width, so that the level rectangle's px centres fall on whole along coordinates)
    curve = learned.Chances(rule=(-6.03, 2.17, 1.46), ink=(0.16, 1.0))
    h, w = 200, 1001
    lum = np.ones((h, w), np.float32)
    p = np.zeros((3, h, w), np.float32)
    p[0], p[1] = 0.98, 0.02
    for rows, reading in ((slice(20, 23), 0.9), (slice(100, 103), 0.3)):
        lum[rows, 100:900] = 0.0
        p[0, rows, 100:900], p[1, rows, 100:900] = 1.0 - reading, reading
    labels = rules.rule_labels(lum)
    p_learned = learned.apply(p, lum, curve, labels)
    chance = float(p_learned[1, 101, 500] + p_learned[2, 101, 500])            # the long rule's learned chance
    assert chance == pytest.approx(1 / (1 + np.exp(6.03 - 2.17 * np.log(0.3 / 0.7) - 1.46 * np.log(800))), abs=1e-5)
    assert chance > 0.85
    rect = border.Rect(0.0, {s: -half(s, h, w) for s in SIDES}, (h, w))
    lines = snap.rule_lines(labels, lum, p_learned, rect)
    assert [ln.horizontal for ln in lines] == [True, True]
    frame_rule, long_rule = lines                                           # in across order: the frame rule first
    assert long_rule.reading == pytest.approx(chance, abs=1e-6)
    assert snap.rule_lines(labels, lum, p, rect)[1].reading == pytest.approx(0.3, abs=1e-6)   # the raw reading
    # the top side, fitted on the long rule's inner face: the frame rule's score with the long rule inward of it, less
    # its score with no line inward of it, is the long rule's charge
    fam = spreads.Family.gaussian("px", 0.0, 10.0)
    args = (float(np.median(long_rule.inner_max)), 1, rect.ends("top"))
    rest = (True, fam, snap.page_edge_across(rect, "top", rect.ends("top")), measured_model().edge_share, 0.0, 1.0)
    kw = dict(opposite=-rect.beta["bottom"])  # the bottom side, at the page's bottom edge
    both = snap.side_candidates(*args, lines, *rest, **kw)
    alone = snap.side_candidates(*args, [frame_rule], *rest, **kw)
    cov = next(c.coverage for c in both if c.kind == "rule" and c.line == 1)
    charge = next(c.score for c in both if c.line == 0) - next(c.score for c in alone if c.line == 0)
    assert cov == pytest.approx(800 / 1001)
    assert charge == pytest.approx(np.log1p(-cov * chance), abs=1e-9)
    assert charge < np.log1p(-cov * 0.3) - 0.5                       # -1.19 nats, the raw reading's -0.27


def test_the_opposite_sides_frame_rule_does_not_charge_a_side():
    # 1935 p06: with the learned chances a frame rule reads about 1 (its outer top rule 0.99996), and a top candidate
    # charged for the bottom frame rule paid about 10 nats for it. The map ends at the opposite side, so a rule there
    # or beyond is not between the candidate and the map: adding the bottom frame rule read as outside to the float's
    # last bit leaves every top candidate's score as it was, while a long line inside the map (read as the 1964 line,
    # 0.225) still charges the top frame rule outward of it. Offsets as OFFS; the fitted rectangle on the rules' inner
    # faces
    h, w = 1800, 2400
    beta = {s: OFFS[s] - half(s, h, w) for s in SIDES}
    rect = border.Rect(0.0, beta, (h, w))
    fit = border.RectFit(rect, dict.fromkeys(SIDES, 0.25), 0.0, np.zeros((0, 5)))
    cols = np.arange(-w // 2 + 180, w // 2 - 150)
    one = float(snap.open_chance(np.array(1.0), np.float64))

    def rule(v_inner, thick, reading, inward):
        """A horizontal rule `thick` px across whose inner face (toward the map, `inward`) lies at `v_inner`."""
        lo, hi = (v_inner - thick, v_inner) if inward > 0 else (v_inner, v_inner + thick)
        return snap.RuleLine(True, cols, np.full(len(cols), lo), np.full(len(cols), hi), reading, 1e4)

    top = rule(-h / 2 + OFFS["top"], 5, 0.9996, 1)              # p06's top frame rule
    bottom = rule(h / 2 - OFFS["bottom"], 5, one, -1)            # the bottom frame rule, read 1
    inner = rule(-h / 2 + 0.090 * h, 11, 0.225, -1)              # the 1964 line, inside the map
    model = measured_model()
    alone = snap.candidates_of(fit, [top], model, (h, w))["top"]
    with_bottom = snap.candidates_of(fit, [top, bottom], model, (h, w))["top"]
    near = [c for c in with_bottom if c.kind == "page edge" or c.line == 0]
    assert [c.score for c in near] == [c.score for c in alone]
    with_line = snap.candidates_of(fit, [top, bottom, inner], model, (h, w))["top"]
    charge = with_line[0].score - alone[0].score
    assert charge == pytest.approx(np.log1p(-with_line[2].coverage * 0.225), abs=1e-12) and charge < 0
