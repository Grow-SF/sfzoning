"""The whole frame decision (`shape.decide`): the network's border, the rectangle, the sides on printed rules or the
page edge, the corners, then today's removed blocks inside the cut. Every number below is a row of the plan's
"Measured values the tests draw from" table unless a comment says otherwise."""
import dataclasses
import math

import numpy as np
import pytest
from scipy import ndimage as ndi
from synthetic_frame import RULE_READING, SIDES, make_border_page, make_page, measured_model

from sfzmaps.frame import corners, learned, rules, shape, snap, spreads, year
from sfzmaps.frame import decide as pixel
from sfzmaps.frame.blocks import BlockBounds

# frame offsets: top 81 px (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # table row "fitted side about the labelled side": median +1.9 px inward, sd 9.5 px
# the generators' legend is 150 x 110 px and their badge 60 across: the labels' largest, widened by half
BOUNDS = BlockBounds(rect_max=(225.0, 165.0), ellipse_max=(90.0, 90.0))
PARAMS = shape.Params(lam_block=1e3)  # today's block cost (`run.PARAMS`)
# the learned long-line curve as measured (amendment 6), which the block step still reads
MEASURED_CURVE = learned.Chances(rule=(-6.03, 2.17, 1.46), ink=(0.16, 1.0))
# the year's measured numbers (the Task 1 report's "Measured values", as `test_frame_year` takes them): `year_size`'s
# two components, the free sizes (log share of the page's side), the exception share 0.5 / 52 and the network-off
# share 0.5 / 176 (the coordinator's Jeffreys ruling)
YEAR_MODEL = dataclasses.replace(
    measured_model(), side_off=0.5 / 176, exception_share=0.5 / 52,
    year_size=spreads.Family("px", (0.6157, 0.3843), (0.75, -1.19), (7.21, 162.20)),
    free_width=spreads.Predictive("log share", 41.0, (-0.1513,), ((0.1769 ** 2,),)),
    free_height=spreads.Predictive("log share", 43.0, (-0.2217,), ((0.1126 ** 2,),)))


def _drawn(seed):
    """Four border offsets (px inward of each side) drawn from the measured side spread."""
    return dict(zip(SIDES, np.random.default_rng(seed).normal(SIDE_MEAN, SIDE_SD, 4)))


def _learned(p_net, lum):
    """The learned chances the block step reads: `learned.apply` with the measured curve."""
    return learned.apply(p_net, lum, MEASURED_CURVE)


def test_1964_like_page_keeps_the_ocean_band_upright():          # goal 2, on one page: line + double rule + blocks
    # the 1964 sheet 4 line (raw reading 0.225, 0.414 of the span, 0.090 of the page in): the learned curve calls it
    # frame, so it must not reach the frame decision; the blocks are still removed from the learned chances
    lum, p_net, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(11), blocks=True,
                                      inner_line=dict(share_from_edge=0.090, length_share=0.414, start_share=0.256,
                                                      thick=11, reading=0.225))
    p_learned = _learned(p_net, lum)
    assert (p_learned[1:].sum(0)[tr["inner_line"]] > 0.5).all()   # the curve reads the line as frame
    dec, cut = shape.decide(p_net, p_learned, lum, measured_model(), PARAMS, BOUNDS)
    assert abs(cut.frame.phi) < 0.05 and ((~dec.deleted) ^ (tr["cls"] == 0)).mean() < 0.002
    assert not dec.deleted[tr["inner_line"]].any()
    assert sorted(b.kind for b in cut.blocks) == ["ellipse", "rect"]


def test_decision_is_one_region_with_only_block_holes():
    lum, p, tr = make_border_page(1800, 2400, 0.4, OFFS, border=_drawn(12), blocks=True)
    dec, cut = shape.decide(p, p, lum, measured_model(), PARAMS, BOUNDS)
    assert sorted(b.kind for b in cut.blocks) == ["ellipse", "rect"]
    kept = ~dec.deleted
    assert not (dec.outside & dec.removed).any()
    _, n = ndi.label(kept, structure=np.ones((3, 3)))
    assert n == 1

    def border_pieces(m):  # 4-connected pieces of m: (labels, count, the labels touching the page's border)
        lab, n = ndi.label(m)
        return lab, n, set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}

    lab, n, border = border_pieces(dec.outside)
    assert border == set(range(1, n + 1))  # outside reaches the page's border
    lab, n, border = border_pieces(dec.deleted)
    holes = np.isin(lab, [k for k in range(1, n + 1) if k not in border])
    assert holes.any() and (holes <= dec.removed).all()  # the kept region's only holes are removed blocks
    assert (kept ^ (tr["cls"] == 0)).mean() < 0.002
    assert dec.filled_ink == 0.0 and dec.dropped_ink == 0.0
    assert dec.removed_ink == pytest.approx(float((1 - lum)[dec.removed].sum()), rel=1e-6)


def _two_panel_page():
    """Two framed maps side by side on one page (as on a sheet of several small maps): (lum, p, each panel's kept
    region on the whole page)."""
    edge = {"top": 30.0, "bottom": 30.0, "left": 30.0, "right": 30.0}
    a, b = make_page(300, 400, phi=0.5, offset=edge, seed=8), make_page(300, 400, phi=-0.3, offset=edge, seed=9)
    lum, p = np.hstack([a[0], b[0]]), np.concatenate([a[1], b[1]], axis=2)
    left, right = np.zeros(lum.shape, bool), np.zeros(lum.shape, bool)
    left[:, :400], right[:, 400:] = a[2]["K"], b[2]["K"]
    return lum, p, (left, right)


def test_multi_map_page_keeps_the_per_pixel_decision():
    # the network's chances decide (rules shared, amendment 5), not the learned ones: those read every px map here
    lum, p_net, panels = _two_panel_page()
    p_learned = np.broadcast_to(np.array([0.9, 0.1, 0.0], np.float32)[:, None, None], p_net.shape).copy()
    dec, cut = shape.decide(p_net, p_learned, lum, measured_model(), PARAMS, BOUNDS, maps=2)
    want = pixel.decide(rules.share(p_net, lum), lum, 2)
    assert cut is None and (dec.outside == want.outside).all() and (dec.removed == want.removed).all()
    assert (want.outside != pixel.decide(rules.share(p_learned, lum), lum, 2).outside).any()
    kept = ~dec.deleted
    for K in panels:                                   # both maps kept, the frames between them deleted
        assert (kept & K).sum() >= 0.999 * K.sum()
    assert not (kept & ~(panels[0] | panels[1])).any()


def test_a_frame_rule_half_read_as_map_does_not_tilt_the_cut():  # Review Focus 1 (2000-digital-su p11 readings)
    # a level frame; the network reads the right half of the top rule as map (on 2000-digital-su p11 its chance of
    # deletion along the top rule fell from 0.97 at its left to 0.17-0.38 at its right), so its border bulges out by
    # the rule's width along that half
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(13))
    top = int(tr["offset"]["top"])
    rule = np.zeros(lum.shape, bool)
    rule[top - 5:top] = lum[top - 5:top] < 0.5  # the 5-px rule just outside the kept region
    right = rule.copy()
    right[:, : lum.shape[1] // 2] = False
    p[:, right] = np.array([0.8, 0.18, 0.02], np.float32)[:, None]
    dec, cut = shape.decide(p, p, lum, measured_model(), PARAMS, BOUNDS)
    assert abs(cut.frame.phi) <= 0.05 and abs(cut.frame.tilt["top"]) <= 0.05
    assert dec.deleted[rule].all(), (~dec.deleted[rule]).sum()  # the whole top rule


def test_a_page_read_all_outside_keeps_the_page_and_ranks_first():  # Review Focus 2
    lum, _, _ = make_border_page(900, 1200, 0.0, OFFS)
    p = np.broadcast_to(np.array([0.1, 0.9, 0.0], np.float32)[:, None, None], (3, 900, 1200)).copy()
    model = measured_model()
    dec, cut = shape.decide(p, p, lum, model, PARAMS, BOUNDS)
    assert not dec.outside.any() and all(cut.sides[s].certainty == model.edge_share for s in SIDES)
    assert all(cut.sides[s].kind == "page edge" and cut.sides[s].log_odds is None for s in SIDES)
    what, log_odds, certainty = cut.least()
    assert what in SIDES and log_odds is None and certainty == model.edge_share


def test_the_least_certain_is_by_log_odds_else_logit():          # coordinator ruling A
    # a side won by log odds 0.5 and a corner with no runner-up at certainty 0.6 (logit 0.41): the corner is less
    # certain; sole candidates (certainty 1, no log odds) never are
    def side(log_odds, certainty):
        return snap.EdgeChoice("rule", 0.0, 0, certainty, log_odds, 0.0, 1.0)

    def corner(k, certainty):
        return corners.CornerChoice(k, "square", certainty, None, None, 0.0)

    sides = {"top": side(0.5, 0.62), "bottom": side(None, 1.0), "left": side(3.0, 0.95), "right": side(None, 1.0)}
    cs = {k: corner(k, 1.0) for k in shape.CORNERS} | {("bottom", "left"): corner(("bottom", "left"), 0.6)}
    cut = shape.Cut(shape.Frame(), [], [], sides, cs, None, 0.0)
    assert cut.least() == ("bottom left", None, 0.6)
    cs[("bottom", "left")] = corner(("bottom", "left"), 1.0)
    assert cut.least() == ("top", 0.5, 0.62)


def test_a_side_or_corner_with_no_posterior_is_the_least_certain():
    # a NaN certainty or log odds (no posterior) after finite ones: `min` over NaN keys would skip it
    def side(log_odds, certainty):
        return snap.EdgeChoice("rule", 0.0, 0, certainty, log_odds, 0.0, 1.0)

    sides = {"top": side(0.5, 0.62), "bottom": side(None, 1.0), "left": side(3.0, 0.95), "right": side(None, math.nan)}
    cs = {k: corners.CornerChoice(k, "square", 1.0, None, None, 0.0) for k in shape.CORNERS}
    cut = shape.Cut(shape.Frame(), [], [], sides, cs, None, 0.0)
    what, log_odds, certainty = cut.least()
    assert what == "right" and log_odds is None and math.isnan(certainty)
    sides["right"] = side(None, 1.0)
    sides["left"] = side(math.nan, 0.95)
    assert cut.least()[0] == "left"


def test_all_ink_page_does_not_crash():
    rng = np.random.default_rng(4)
    p = rng.dirichlet((1.0, 1.0, 1.0), (900, 1200)).transpose(2, 0, 1).astype(np.float32)
    lum = np.zeros((900, 1200), np.float32)
    dec, cut = shape.decide(p, p, lum, measured_model(), PARAMS, BOUNDS)
    # solid ink holds no thin straight rule (`rules.rule_labels`), so every side is the page edge, the page upright
    assert all(cut.sides[s].kind == "page edge" for s in SIDES) and cut.frame.phi == 0.0
    assert dec.outside.shape == lum.shape


def test_frameless_page_only_loses_its_blocks():
    lum, p, tr = make_page(offset=dict.fromkeys(SIDES), blocks=True)
    dec, cut = shape.decide(p, p, lum, measured_model(), PARAMS, BOUNDS)
    assert all(cut.frame.offset[s] == 0.0 for s in SIDES) and cut.boxes == []
    assert not dec.outside.any()
    truth = tr["cls"] == 2
    assert (dec.removed & truth).sum() >= 0.999 * truth.sum()
    assert (dec.removed & ~truth).sum() <= 0.05 * truth.sum()


@pytest.fixture(scope="module")
def synthetic_page():
    """A level page with filleted corners (radius 105 px, one printed arc ring, as `test_frame_corners`' fillet page)
    whose frame's rules read as measured beside framed sides (`RULE_READING`): (lum, p)."""
    lum, p, _ = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=1, gap=10),
                                 rule_reading=RULE_READING)
    return lum, p


def _in_passes(lum, p, model, sheet_year=None, rec=None):
    """The page through the passes as the one sheet of its year: (record, year, the sheet's `SheetYear`, its page
    corners, the year's corners); `sheet_year` stands in for the year's choice when given, `rec` for the page's
    sides pass."""
    rec = shape.sides_pass(p, p, lum, model, sid=("synthetic", 1)) if rec is None else rec
    yr = year.infer_year([rec.sheet], model)
    sy = yr.sheets[rec.sheet.sid] if sheet_year is None else sheet_year
    page = shape.corners_pass(rec, p, p, lum, model, sy, L_max=float(max(lum.shape)))
    return rec, yr, sy, page, corners.year_corners([page], model)


def test_decide_in_passes_with_a_one_sheet_year_equals_decide_alone(synthetic_page):
    # sides_pass -> infer_year([that sheet]) -> corners_pass -> year_corners([it]) -> decide(...): the deletion of
    # `decide` with no year. A lone sheet shares at the prior 1 - e and takes its own choice (`year.infer_year`), and
    # one page's year corners are its own (`corners.year_corners`), so both paths cut the same
    lum, p = synthetic_page
    rec, yr, sy, page, yc = _in_passes(lum, p, YEAR_MODEL)
    assert sy.shares > 0.5 and yc.post_u is not None  # the sharing path, with a radius posterior
    dec, cut = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, record=rec, sheet_year=sy, year_corners=yc,
                            page_corners=page, year_frame=yr)
    dec0, cut0 = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS)
    assert (dec.outside == dec0.outside).all() and (dec.removed == dec0.removed).all()
    assert cut.sides == cut0.sides == year.own_choice(rec.sheet, YEAR_MODEL)  # ruling R1: the best pair, alone too
    assert {c: (g.kind, g.box, g.radius) for c, g in cut.corners.items()} == {
        c: (g.kind, g.box, g.radius) for c, g in cut0.corners.items()}
    assert all(g.kind == "fillet" for g in cut.corners.values())
    assert cut.shares == sy.shares and cut0.shares is None and cut0.year is None
    assert cut.year == dict(w=yr.w, h=yr.h, w_sd=yr.w_sd, h_sd=yr.h_sd, w_lower_only=yr.w_lower_only,
                            h_lower_only=yr.h_lower_only, p_round=yc.p_round)


def test_decide_takes_the_years_sides(synthetic_page):
    # a SheetYear choosing each side's runner-up candidate (the second best by its own score among the candidates on
    # its own half of the page: here each side's outer bar; with the network's edge allowed to be off, a side's
    # runner-up over the whole page can be a rule of the opposite side): the cut sits on it, at the page's middle row
    # and column (the page is level, so a side's across coordinate is its px row or column less the page's half size)
    lum, p = synthetic_page
    rec = shape.sides_pass(p, p, lum, YEAR_MODEL, sid=("synthetic", 1))
    runner = {s: sorted((c for c in rec.cands[s] if snap.INWARD[s] * c.inner < 0), key=lambda c: -c.score)[1]
              for s in SIDES}
    sides = {s: snap.EdgeChoice(c.kind, c.inner, c.line, 0.9, 1.0, c.offset, c.coverage) for s, c in runner.items()}
    rec, yr, sy, page, yc = _in_passes(lum, p, YEAR_MODEL, year.SheetYear(0.99, sides), rec=rec)
    dec, cut = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, record=rec, sheet_year=sy, year_corners=yc,
                            page_corners=page, year_frame=yr)
    own = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS)[1].sides
    with pytest.raises(ValueError):  # page corners from the runner-up frame, decided on the sheet's own sides
        shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, record=rec,
                     sheet_year=year.SheetYear(0.99, year.own_choice(rec.sheet, YEAR_MODEL)), year_corners=yc,
                     page_corners=page, year_frame=yr)
    h, w = lum.shape
    rows = np.flatnonzero(~dec.deleted[:, w // 2])
    cols = np.flatnonzero(~dec.deleted[h // 2])
    kept = {"top": rows[0], "bottom": rows[-1] + 1, "left": cols[0], "right": cols[-1] + 1}  # the cut's faces
    centre = {"top": h / 2, "bottom": h / 2, "left": w / 2, "right": w / 2}
    for s in SIDES:
        assert (cut.sides[s].kind, cut.sides[s].line) == (runner[s].kind, runner[s].line)
        assert cut.sides[s].position != own[s].position
        assert abs(kept[s] - (centre[s] + runner[s].inner)) <= 1.0, (s, kept[s], centre[s] + runner[s].inner)


def test_an_exception_sheet_decides_its_corners_alone(synthetic_page):
    # a sheet the year calls an exception (P(shares) 0.3) on its own sides, its page corners on a larger page's grid
    # (L_max 3000 > its 2400), and a year unlike the page: square (P(rounded) 0) with its radius posterior at 300 px
    # on this page (the page's fillets are 105 px): its cut is the page alone's (the corners on its own evidence
    # whatever the grid); the same sheet sharing that year cuts otherwise. (Its fillets have printed arcs, which set
    # their radii from the page's own strokes, ruling R8, so the year's style, not its radius, is what shows here)
    lum, p = synthetic_page
    rec = shape.sides_pass(p, p, lum, YEAR_MODEL, sid=("synthetic", 1))
    own = year.own_choice(rec.sheet, YEAR_MODEL)
    exc = year.SheetYear(0.3, own)
    page = shape.corners_pass(rec, p, p, lum, YEAR_MODEL, exc, L_max=3000.0)
    assert page.L == 2400.0 and page.L_max == 3000.0
    yc = corners.year_corners([page], YEAR_MODEL)
    at = np.zeros(len(yc.u))
    at[int(np.argmin(np.abs(np.exp(yc.u) * page.L - 300.0)))] = 1.0  # the year's radius: 300 px on this page
    other = dataclasses.replace(yc, log_round=-math.inf, log_square=0.0, post_u=at)
    dec, cut = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, record=rec, sheet_year=exc, year_corners=other,
                            page_corners=page)
    dec0, cut0 = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS)
    assert (dec.outside == dec0.outside).all() and (dec.removed == dec0.removed).all()
    assert cut.sides == cut0.sides and cut.corners == cut0.corners and cut.shares == 0.3
    shared = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, record=rec, sheet_year=year.SheetYear(0.9, own),
                          year_corners=other, page_corners=page)[1]
    assert all(c.kind == "fillet" for c in cut0.corners.values())
    assert all(c.kind != "fillet" for c in shared.corners.values())


def test_a_page_with_no_map_region_has_no_year():
    # a page read all outside has no sides pass (no map region): given a year, its cut records neither P(shares) nor
    # the year (it stays out of the year)
    lum, _, _ = make_border_page(900, 1200, 0.0, OFFS)
    p = np.broadcast_to(np.array([0.1, 0.9, 0.0], np.float32)[:, None, None], (3, 900, 1200)).copy()
    assert shape.sides_pass(p, p, lum, YEAR_MODEL) is None
    yr = year.infer_year([], YEAR_MODEL)
    _, cut = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, year_corners=corners.year_corners([], YEAR_MODEL),
                          year_frame=yr)
    assert cut.shares is None and cut.year is None
