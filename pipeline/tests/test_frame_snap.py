"""Snapping sides onto printed rules or the page edge (`snap`). Numbers come from the measured-values table
(`synthetic_frame`) unless a comment says otherwise."""
import dataclasses
import math

import numpy as np
import pytest
from scipy.special import logsumexp

from sfzmaps.frame import border, rules, shape, snap, year
from sfzmaps.frame.geometry import Lines, half
from synthetic_frame import RULE_READING, SIDES, _turn, gaussian, make_border_page, measured_model

# frame offsets (px): top 81 (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # fitted side about the labelled side: median +1.9 px inward, sd 9.5 px


def _drawn(seed):
    """Four border offsets (px inward of each side) drawn from the side spread."""
    return dict(zip(SIDES, np.random.default_rng(seed).normal(SIDE_MEAN, SIDE_SD, 4)))


def _snap(lum, p):
    """(frame, choices, kept mask) from `shape.sides_pass` on the page's own choice; rule lines read on `p`."""
    model = measured_model()
    fr, ch = shape._framed(shape.sides_pass(p, lum, model), model, None)
    return fr, ch, fr.mask(lum.shape)


def _own(fit, lines, model, shape_):
    """`year.own_choice` on the fitted rectangle `fit` and rule `lines`."""
    return year.own_choice(year.sheet_sides((), shape_, snap.candidates_of(fit, lines, model, shape_)),
                           model)


def _side_px(fr, side, shape=(1800, 2400)):
    """The side's offset (px inward of the page edge) at its middle."""
    g = Lines(fr, *shape)
    lo, hi = g.ends(side)
    return g.offset_of(side, g.bound(side, (lo + hi) / 2.0))


def test_a_long_line_inside_the_map_is_not_a_side():                       # the 1964 line
    lum, p, tr = make_border_page(1800, 2400, 0.4, OFFS, border=_drawn(1), inner_line=dict(
        share_from_edge=0.090, length_share=0.414, start_share=0.256, thick=11, reading=0.225))
    fr, ch, kept = _snap(lum, p)
    assert ch["top"].kind == "rule" and abs(_side_px(fr, "top") - tr["offset"]["top"]) <= 1
    assert kept[tr["inner_line"]].all()


def test_a_double_frame_rule_puts_the_side_on_the_inner_rule():
    # each side: a 5 px rule and a 15 px bar 10 px further out, both read outside (RULE_READING); the left border at
    # the p5 offset (-20.4 px). The kept region stops at the inner rule, so this tests inner rule vs outer bar.
    lum, p, tr = make_border_page(1800, 2400, -0.7, OFFS, border={**_drawn(2), "left": -20.4},
                                  rule_reading=RULE_READING)
    fr, ch, _ = _snap(lum, p)
    assert all(abs(_side_px(fr, s) - tr["offset"][s]) <= 1 for s in SIDES)


def test_a_side_with_no_printed_rule_is_the_page_edge():                # as 1929 p14 left
    lum, p, tr = make_border_page(1800, 2400, 0.0, {**OFFS, "left": 12.0}, border=_drawn(3), unruled=("left",))
    fr, ch, _ = _snap(lum, p)
    assert ch["left"].kind == "page edge" and fr.offset["left"] == 0.0
    assert all(ch[s].kind == "rule" for s in ("top", "bottom", "right"))


def test_a_box_edge_whose_every_rule_is_impossible_has_no_choice():
    # the only rule so far off its likelihood underflows to 0: None, never NaN; likewise with no rule
    model = measured_model()
    cols = np.arange(-1000, 1001)
    rule = snap.RuleLine(True, cols, np.full(len(cols), -890.0), np.full(len(cols), -885.0), 0.5)
    with np.errstate(over="ignore"):
        assert snap.snap_edge(1e200, 1, (-1000.0, 1000.0), [rule], True, model.fit_side, model) is None
    assert snap.snap_edge(-880.0, 1, (-1000.0, 1000.0), [], True, model.fit_side, model) is None


def test_a_frameless_page_is_four_page_edges():
    lum, p, tr = make_border_page(1800, 2400, 0.0, dict.fromkeys(SIDES))
    fr, ch, kept = _snap(lum, p)
    assert all(ch[s].kind == "page edge" for s in SIDES) and fr.phi == 0.0 and kept.all()


def test_a_wobbly_border_over_blank_paper_keeps_the_side_on_its_rule():
    lum, p, tr = make_border_page(1800, 2400, 0.9, OFFS, border=_drawn(7), wobble=("left", 22.5),  # p95 depth
                                  rule_reading=RULE_READING)
    fr, ch, kept = _snap(lum, p)
    # only strip px more than 1 px inside the true side: nearer ones follow rounding, not the wobble
    Y, X = np.mgrid[0:1800, 0:2400]
    inside = _turn(0.9, X, Y, 1200, 900)[0] - tr["beta"]["left"] > 1
    assert abs(_side_px(fr, "left") - tr["offset"]["left"]) <= 1 and kept[tr["wobble_strip"] & inside].all()


def test_side_follows_its_rule_bow():
    # a sheet's long side (6600 px page, the top rule ~6270 columns): the rule's own bow is measured well enough
    # (`PIECE_BOW` ~1.2 px there against `SIDE_BOW`'s 3.9) that the side follows it. Typed synthetic bow.
    lum, p, tr = make_border_page(1200, 6600, 0.3, OFFS, border=_drawn(8), bow_top=6.5)
    fr, _, _ = _snap(lum, p)
    assert abs(fr.bow["top"] - 6.5) <= 1


def _top_rule(cols, slope, bow=0.0, at=-2000.0, span=(-3000.0, 3000.0)):
    """A 5 px horizontal top rule over `cols`, inner face (inner_max) at `at` + slope a + a bow parabola zero at the
    span's ends."""
    a = cols.astype(np.float64)
    hw = (span[1] - span[0]) / 2
    face = np.round(at + slope * a + bow * (1 - (a / hw) ** 2))
    return snap.RuleLine(True, cols, face - 5.0, face, RULE_READING[0])


def _slope_at_middle(q, span=(-3000.0, 3000.0)):
    """The side's slope at the span's middle from `fit_rule_edge`'s (c0, c1, c2)."""
    c0, c1, c2 = q
    return c1 + 2 * c2 * (span[0] + span[1]) / 2


def test_a_short_slanted_piece_keeps_the_rectangles_slope_and_a_long_rule_its_own():
    # a 6001-column side (a sheet's long side). A 200-column scrap slanting 0.02 (1.1 degrees, as the slanted tops of
    # 1929 p09 and 1935 p05) measures its slope with sd(200) ~0.009 (`PIECE_SLOPE`) against the labelled sides'
    # 0.0036 (`SIDE_SLOPE`): the side stays near the rectangle's slope. A whole rule tilted 0.005 measures it with
    # sd(6001) ~0.0006: the side keeps it. Either way the side runs through the rule's face.
    model = measured_model()
    span = (-3000.0, 3000.0)
    short = _top_rule(np.arange(1000, 1200), 0.02)
    q = snap.fit_rule_edge(short, 1, span, model)
    assert abs(_slope_at_middle(q, span)) < 0.2 * 0.02
    a_bar = short.cols.mean()
    assert np.polyval(q[::-1], a_bar) == pytest.approx(short.inner_max.mean(), abs=1e-6)
    whole = _top_rule(np.arange(-3000, 3001), 0.005)
    assert _slope_at_middle(snap.fit_rule_edge(whole, 1, span, model), span) == pytest.approx(0.005, rel=0.05)


def test_a_full_frame_rule_far_from_the_network_edge_beats_a_scrap_at_the_edge():
    # 1935 p05's top (page 4140 x 5400, frame ~4700 wide): the network's edge sits in the blank margin, 130 px
    # outward of the full-length frame rule, on a scrap covering 4% of the span. side_off 0.0305: the recorded frame
    # model's (54 training labels). The frame rule reads `RULE_READING`'s innermost 0.680 and charges the scrap
    # outward of it. By coverage odds (P1(k | n) / P0(k | n)) the rule wins; by the old log(coverage) the scrap did.
    model = dataclasses.replace(measured_model(), side_off=0.0305)
    n, h = 4701, 4140.0
    span = (-(n - 1) / 2, (n - 1) / 2)
    cols = np.arange(-(n - 1) // 2, (n - 1) // 2 + 1)
    frame = snap.RuleLine(True, cols, np.full(n, 125.0), np.full(n, 130.0), RULE_READING[0])
    scrap_cols = cols[:round(0.04 * n)]
    scrap = snap.RuleLine(True, scrap_cols, np.full(len(scrap_cols), -5.0), np.zeros(len(scrap_cols)), 0.5)
    cands = snap.side_candidates(0.0, 1, span, [frame, scrap], True, model, -300.0, h)
    by = {c.line: c for c in cands}
    assert by[0].offset == -130.0 and by[1].offset == 0.0 and by[1].coverage == pytest.approx(0.04, abs=1 / n)
    assert max(cands, key=lambda c: c.score).line == 0

    def odds(c):
        return snap.cover_ratio(round(c.coverage * n), n, model, snap.near_share(model.fit_side, model.side_off,
                                                                                 c.offset, h))
    old = {k: c.score - odds(c) + np.log(c.coverage) for k, c in by.items() if k is not None}
    assert old[1] > old[0]


def test_coverage_odds_are_shares_near_the_network_side_and_lengths_far_from_it():
    # the measured mixtures: near the network's side another line's coverage is a share, so a share scores the same
    # at spans of 500 .. 5000 columns (measured: within 0.01 nats for 2% .. 90%) and falls with it (90% 4.4, half
    # -0.4, 10% -2.9, 4% -3.6, 2% -4.0); far from it another line is a length, so a whole line's odds rise with the
    # span (0.4, 1.1, 2.3, 4.5 nats at 500, 1000, 2000, 5000)
    model = measured_model()
    spans = (500, 1000, 2000, 5000)
    near = {s: [snap.cover_ratio(round(s * n), n, model, 1.0) for n in spans] for s in (0.9, 0.5, 0.1, 0.04, 0.02)}
    assert all(max(v) - min(v) < 0.2 for v in near.values())
    assert all(a > b for v in zip(*near.values()) for a, b in zip(v, v[1:]))
    far = [snap.cover_ratio(n, n, model, 0.0) for n in spans]
    assert all(a < b for a, b in zip(far, far[1:]))


def test_rules_read_exactly_outside_still_snap_onto_the_frame():
    # rules read exactly 1.0 (float32 rounding): the bottom rule, inward of every top candidate, must not veto them
    lum, p, tr = make_border_page(1800, 2400, 0.3, OFFS, border=_drawn(11), rule_reading=(1.0, 1.0))
    assert (p[1][lum < 0.5] == 1.0).any()
    fr, ch, _ = _snap(lum, p)
    assert all(ch[s].kind == "rule" and abs(_side_px(fr, s) - tr["offset"][s]) <= 1 for s in SIDES)


def test_a_rule_side_beyond_the_page_edge_is_the_page_edge():
    # top rule's inner face 2 px beyond the page's top edge (page cropped through its rule): the rule wins, but
    # `Frame` cuts nothing there, so the choice must read "page edge"
    h, w = 1800, 2400
    rect = border.Rect(0.0, {"top": -h / 2 + 5, "bottom": -h / 2 + 140, "left": -w / 2 + 180, "right": -w / 2 + 150},
                       (h, w))
    fit = border.RectFit(rect, 0.0, np.zeros((0, 5)))
    cols = np.arange(-w // 2, w // 2)
    top = snap.RuleLine(True, cols, np.full(len(cols), -h / 2 - 7.0), np.full(len(cols), -h / 2 - 2.0), 0.9)
    own = _own(fit, [top], measured_model(), (h, w))
    assert own["top"].kind == "rule"
    fr, ch = snap.snap_frame(fit, [top], (h, w), own, measured_model())
    assert ch["top"].kind == "page edge" and ch["top"].line is None and ch["top"].position == -h / 2
    assert fr.offset["top"] == 0.0 and not fr.framed("top")
    assert all(ch[s].kind == "page edge" for s in ("bottom", "left", "right"))


def _lines_of(lum, p):
    model = measured_model()
    fit = border.fit_rectangle(border.border_points(border.network_kept(p)), lum.shape, model.point_side)
    return model, fit, snap.rule_lines(rules.rule_labels(lum), lum, p, fit.rect)


def test_a_box_edge_takes_its_best_candidate_and_its_posterior():
    # snap_edge = argmax of side_candidates (no page edge, side_off 0), certainty its posterior, log odds against
    # the runner-up, exactly; on the double-rule page and the 1964 line page
    for lum, p, _ in (make_border_page(1800, 2400, -0.7, OFFS, border={**_drawn(2), "left": -20.4},
                                       rule_reading=RULE_READING),
                      make_border_page(1800, 2400, 0.4, OFFS, border=_drawn(1), inner_line=dict(
                          share_from_edge=0.090, length_share=0.414, start_share=0.256, thick=11, reading=0.225))):
        model, fit, lines = _lines_of(lum, p)
        rect = fit.rect
        for s in SIDES:
            inward, span = snap.INWARD[s], rect.ends(s)
            args = (inward * rect.beta[s], inward, span, lines, s in ("top", "bottom"))
            cands = snap.side_candidates(*args, model, None, 1.0, family=model.fit_box, off_share=0.0)
            ch = snap.snap_edge(*args, model.fit_box, model)
            assert len(cands) >= 2
            score = np.array([c.score for c in cands])
            best = int(np.argmax(score))
            c = cands[best]
            assert (c.kind, c.inner, c.line, c.offset, c.coverage) == (
                ch.kind, ch.position, ch.line, ch.offset, ch.coverage)
            assert ch.certainty == float(np.exp(score[best] - logsumexp(score)))
            assert ch.log_odds == float(score[best] - np.max(np.delete(score, best)))


def test_full_rule_far_from_the_network_edge_is_within_reach():
    # fitted side 250 px outward of a rule covering 99% of the span; page edge 294 px outward of the side; extent
    # 3300 px; the measured model without readings (tested apart). The network's edge says nothing about either
    # (each at its own off level), and the rule beats the page edge
    reads = dict.fromkeys(("read_inside_net_in", "read_outside_net_in", "read_inside_net_out", "read_outside_net_out"))
    model = dataclasses.replace(measured_model(), **reads)
    cols = np.arange(-990, 991)  # 1981 of the span's 2001 columns
    rule = snap.RuleLine(True, cols, np.full(len(cols), 245.0), np.full(len(cols), 250.0), RULE_READING[0])
    args = (0.0, 1, (-1000.0, 1000.0), [rule], True)
    by = {c.kind: c for c in snap.side_candidates(*args, model, -294.0, 3300.0)}
    assert by["rule"].offset == -250.0 and by["page edge"].offset == 294.0
    assert by["rule"].score > by["page edge"].score
    # rule: log((1 - e) / 3300 / rate P1/P0(1981 of 2001) side_off / 3300), the line far from the network's side
    # (near 0); with side_off 0 it is ~300 nats lower
    off_level = (np.log1p(-model.edge_share) - np.log(3300.0) - np.log(model.line_rate)
                 + snap.cover_ratio(1981, 2001, model, 0.0) + np.log(model.side_off) - np.log(3300.0))
    assert snap.near_share(model.fit_side, model.side_off, -250.0, 3300.0) < 1e-100
    assert by["rule"].score == pytest.approx(off_level, abs=1e-9)
    assert by["page edge"].score == pytest.approx(np.log(model.edge_share) + np.log(model.edge_off) - np.log(3300.0),
                                                  abs=1e-9)
    alone = {c.kind: c for c in snap.side_candidates(*args, dataclasses.replace(model, side_off=0.0), -294.0,
                                                     3300.0)}
    assert alone["rule"].score < off_level - 300


def test_spacing_of_page_edges_is_the_page_size():
    h, w = 500, 800
    rect = border.Rect(0.0, {"top": -h / 2 + 40, "bottom": -h / 2 + 60, "left": -w / 2 + 70, "right": -w / 2 + 50},
                       (h, w))
    fit = border.RectFit(rect, 0.0, np.zeros((0, 5)))
    cands = snap.candidates_of(fit, [], measured_model(), (h, w))
    assert all(len(cands[s]) == 1 and cands[s][0].kind == "page edge" for s in SIDES)
    assert snap.spacing(cands["left"][0], cands["right"][0], "left") == 800.0
    assert snap.spacing(cands["right"][0], cands["left"][0], "right") == 800.0
    assert snap.spacing(cands["top"][0], cands["bottom"][0], "top") == 500.0


def test_snap_frame_takes_the_chosen_sides():
    # double-rule page, each side given its runner-up (outer bar or page edge): the frame sits on it
    lum, p, _ = make_border_page(1800, 2400, -0.7, OFFS, border={**_drawn(2), "left": -20.4},
                                 rule_reading=RULE_READING)
    model, fit, lines = _lines_of(lum, p)
    cands = snap.candidates_of(fit, lines, model, lum.shape)
    chosen = {}
    for s in SIDES:
        c = sorted(cands[s], key=lambda c: c.score)[-2]
        chosen[s] = snap.EdgeChoice(c.kind, c.inner, c.line, 0.5, None, c.offset, c.coverage)
    own, _ = snap.snap_frame(fit, lines, lum.shape, _own(fit, lines, model, lum.shape), model)
    fr, ch = snap.snap_frame(fit, lines, lum.shape, chosen, model)
    g = Lines(fr, *lum.shape)
    assert any(chosen[s].kind == "rule" for s in SIDES)
    for s in SIDES:
        assert ch[s] == chosen[s] and _side_px(fr, s) != _side_px(own, s)
        if chosen[s].kind == "rule":
            lo, hi = g.ends(s)
            assert abs(snap.INWARD[s] * g.bound(s, (lo + hi) / 2.0) - chosen[s].position) <= 1
        else:
            assert not fr.framed(s)


def _horizontal(face, reading, n=801):
    """A 3 px top-family line over `n` columns about 0, inner face (inner_max) at across `face`, read `reading`."""
    cols = np.arange(-(n // 2), n // 2 + 1)
    return snap.RuleLine(True, cols, np.full(len(cols), face - 3.0), np.full(len(cols), float(face)), reading)


def test_a_line_adds_its_reading_odds_to_every_candidate_inward_of_or_on_it():
    # top side, network's side at across 60, paper edge at 0; lines at 20 (read 0.9), 120 (0.3), 400 (0.2). Adding a
    # line at 10 read 0.8 moves each rule candidate inward of it by its reading odds (outward of the network's side)
    # and leaves the page edge alone; adding a line at 700 moves only itself
    model = measured_model()
    span, extent = (-400.0, 400.0), 3300.0
    base = [_horizontal(20.0, 0.9), _horizontal(120.0, 0.3), _horizontal(400.0, 0.2)]

    def scores(lines):
        cands = snap.side_candidates(60.0, 1, span, lines, True, model, 0.0, extent)
        return {(c.kind, c.inner): c.score for c in cands}
    before = scores(base)
    outward = scores([_horizontal(10.0, 0.8)] + base)
    step = snap.reading_ratio(0.8, False, model)
    for key, sc in before.items():
        assert outward[key] == pytest.approx(sc + (step if key[0] == "rule" else 0.0), abs=1e-9)
    inward = scores(base + [_horizontal(700.0, 0.6)])
    assert all(inward[key] == pytest.approx(sc, abs=1e-12) for key, sc in before.items())
    # each candidate's own reading counts as outside: the line at 120 (inward of the network's side) by its odds
    # given net_in, each family beside its uniform over every logit, times the measured power
    x = np.log(0.3 / 0.7)

    def g(name):
        s = model.read_off[name]
        return (1 - s) * float(np.exp(getattr(model, name).logpdf(x))) + s / snap.LOGIT_SPAN
    assert snap.reading_ratio(0.3, True, model) == pytest.approx(
        model.reading_power * math.log(g("read_outside_net_in") / g("read_inside_net_in")), abs=1e-12)


def test_rule_lines_carry_the_networks_reading():
    # two 3 px rules 800 px long on a blank 200 x 1001 page, read 0.9 and 0.3 by the network: each line's reading
    # is the network's p1 + p2 over its ink, as `measure.side_rows` measured them
    h, w = 200, 1001
    lum = np.ones((h, w), np.float32)
    p = np.zeros((3, h, w), np.float32)
    p[0], p[1] = 0.98, 0.02
    for rows, reading in ((slice(20, 23), 0.9), (slice(100, 103), 0.3)):
        lum[rows, 100:900] = 0.0
        p[0, rows, 100:900], p[1, rows, 100:900] = 1.0 - reading, reading
    rect = border.Rect(0.0, {s: -half(s, h, w) for s in SIDES}, (h, w))
    lines = snap.rule_lines(rules.rule_labels(lum), lum, p, rect)
    assert [round(ln.reading, 6) for ln in lines] == [0.9, 0.3]


def test_the_opposite_sides_frame_rule_does_not_move_a_sides_candidates():
    # as 1935 p06: the bottom frame rule lies inward of every top candidate, so it leaves their scores unchanged;
    # the 1964 line inside the map, inward of the top rule, leaves the top rule's score unchanged too. Fitted
    # rectangle on the rules' inner faces.
    h, w = 1800, 2400
    beta = {s: OFFS[s] - half(s, h, w) for s in SIDES}
    rect = border.Rect(0.0, beta, (h, w))
    fit = border.RectFit(rect, 0.0, np.zeros((0, 5)))
    cols = np.arange(-w // 2 + 180, w // 2 - 150)
    one = float(snap.open_chance(np.array(1.0), np.float64))

    def rule(v_inner, thick, reading, inward):
        """A horizontal rule `thick` px across, inner face (toward the map, `inward`) at `v_inner`."""
        lo, hi = (v_inner - thick, v_inner) if inward > 0 else (v_inner, v_inner + thick)
        return snap.RuleLine(True, cols, np.full(len(cols), lo), np.full(len(cols), hi), reading)

    top = rule(-h / 2 + OFFS["top"], 5, 0.9996, 1)              # p06's top frame rule
    bottom = rule(h / 2 - OFFS["bottom"], 5, one, -1)
    inner = rule(-h / 2 + 0.090 * h, 11, 0.225, -1)              # the 1964 line
    model = measured_model()
    alone = snap.candidates_of(fit, [top], model, (h, w))["top"]
    with_bottom = snap.candidates_of(fit, [top, bottom], model, (h, w))["top"]
    near = [c for c in with_bottom if c.kind == "page edge" or c.line == 0]
    assert [c.score for c in near] == [c.score for c in alone]
    with_line = snap.candidates_of(fit, [top, bottom, inner], model, (h, w))["top"]
    assert [c.score for c in with_line if c.kind == "page edge" or c.line == 0] == [c.score for c in alone]


def test_the_page_edge_sits_at_the_papers_edge():
    # a page with 30 px of dark scanner bed along its top: the top page edge candidate sits 30 px in, at the paper
    h, w = 400, 600
    lum = np.ones((h, w), np.float32)
    lum[:30] = 0.05
    rect = border.Rect(0.0, {s: -half(s, h, w) + 60 for s in SIDES}, (h, w))
    runs = snap.paper_runs(lum, (h, w))
    assert snap.paper_edge_across(rect, "top", rect.ends("top"), runs) == pytest.approx(-h / 2 + 30)
    assert snap.paper_edge_across(rect, "bottom", rect.ends("bottom"), runs) == pytest.approx(h / 2)
    fit = border.RectFit(rect, 0.0, np.zeros((0, 5)))
    cands = snap.candidates_of(fit, [], measured_model(), (h, w), runs)
    assert cands["top"][0].kind == "page edge" and cands["top"][0].inner == pytest.approx(-h / 2 + 30)
