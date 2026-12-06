"""`shape.decide` end to end. Numbers come from the "Measured values the tests draw from" table of
docs/superpowers/plans/2026-12-03-frame-from-network-border.md unless a comment says otherwise."""
import dataclasses
import math

import numpy as np
import pytest
from scipy import ndimage as ndi
from synthetic_frame import RULE_READING, SIDES, make_border_page, make_page, measured_model

from sfzmaps.frame import corners, learned, rules, shape, snap, spreads, year
from sfzmaps.frame import decide as pixel
from sfzmaps.frame.blocks import BlockBounds

# frame offsets, px: top 81 (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # "fitted side about the labelled side": median +1.9 px inward, sd 9.5 px
# the generators' legend (150 x 110 px) and badge (60 px across), widened by half
BOUNDS = BlockBounds(rect_max=(225.0, 165.0), ellipse_max=(90.0, 90.0))
PARAMS = shape.Params(lam_block=1e3)  # `run.PARAMS`
# the measured learned long-line curve
MEASURED_CURVE = learned.Chances(rule=(-6.03, 2.17, 1.46), ink=(0.16, 1.0))
# the year's measured numbers (as `test_frame_year`): `year_size`'s two components, the free sizes (log share of the
# page side) and network-off share 0.5 / 176 (Jeffreys predictive)
YEAR_MODEL = dataclasses.replace(
    measured_model(), side_off=0.5 / 176,
    year_size=spreads.Family("px", (0.6157, 0.3843), (0.75, -1.19), (7.21, 162.20)),
    free_width=spreads.Predictive("log share", 41.0, (-0.1513,), ((0.1769 ** 2,),)),
    free_height=spreads.Predictive("log share", 43.0, (-0.2217,), ((0.1126 ** 2,),)))


def _drawn(seed):
    """Four border offsets (px inward of each side) drawn from the measured side spread."""
    return dict(zip(SIDES, np.random.default_rng(seed).normal(SIDE_MEAN, SIDE_SD, 4)))


def _learned(p_net, lum):
    """`learned.apply` with the measured curve."""
    return learned.apply(p_net, lum, MEASURED_CURVE)


def test_1964_like_page_keeps_the_ocean_band_upright():
    # 1964 sheet 4's inner line (reading 0.225, 0.414 of the span, 0.090 of the page in): the learned curve calls it
    # frame, but the frame is decided on the network's chances; blocks still go on the learned ones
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

    def border_pieces(m):  # 4-connected pieces of m: (labels, count, labels touching the page border)
        lab, n = ndi.label(m)
        return lab, n, set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}

    lab, n, border = border_pieces(dec.outside)
    assert border == set(range(1, n + 1))  # every outside piece reaches the page border
    lab, n, border = border_pieces(dec.deleted)
    holes = np.isin(lab, [k for k in range(1, n + 1) if k not in border])
    assert holes.any() and (holes <= dec.removed).all()  # the only holes are removed blocks
    assert (kept ^ (tr["cls"] == 0)).mean() < 0.002
    assert dec.filled_ink == 0.0 and dec.dropped_ink == 0.0
    assert dec.removed_ink == pytest.approx(float((1 - lum)[dec.removed].sum()), rel=1e-6)


def _two_panel_page():
    """Two framed maps side by side: (lum, p, each panel's kept region on the whole page)."""
    edge = {"top": 30.0, "bottom": 30.0, "left": 30.0, "right": 30.0}
    a, b = make_page(300, 400, phi=0.5, offset=edge, seed=8), make_page(300, 400, phi=-0.3, offset=edge, seed=9)
    lum, p = np.hstack([a[0], b[0]]), np.concatenate([a[1], b[1]], axis=2)
    left, right = np.zeros(lum.shape, bool), np.zeros(lum.shape, bool)
    left[:, :400], right[:, 400:] = a[2]["K"], b[2]["K"]
    return lum, p, (left, right)


def test_multi_map_page_keeps_the_per_pixel_decision():
    # the network's chances decide (rules shared); the learned ones, all map here, would cut otherwise
    lum, p_net, panels = _two_panel_page()
    p_learned = np.broadcast_to(np.array([0.9, 0.1, 0.0], np.float32)[:, None, None], p_net.shape).copy()
    dec, cut = shape.decide(p_net, p_learned, lum, measured_model(), PARAMS, BOUNDS, maps=2)
    want = pixel.decide(rules.share(p_net, lum), lum, 2)
    assert cut is None and (dec.outside == want.outside).all() and (dec.removed == want.removed).all()
    assert (want.outside != pixel.decide(rules.share(p_learned, lum), lum, 2).outside).any()
    kept = ~dec.deleted
    for K in panels:                                   # both maps kept, the frames deleted
        assert (kept & K).sum() >= 0.999 * K.sum()
    assert not (kept & ~(panels[0] | panels[1])).any()


def test_a_frame_rule_half_read_as_map_does_not_tilt_the_cut():
    # a level frame whose top rule's right half reads as map (2000-digital-su p11: deletion chance 0.97 at the left,
    # 0.17-0.38 at the right), so the border bulges out by the rule's width there
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(13))
    top = int(tr["offset"]["top"])
    rule = np.zeros(lum.shape, bool)
    rule[top - 5:top] = lum[top - 5:top] < 0.5  # the 5 px rule just outside the kept region
    right = rule.copy()
    right[:, : lum.shape[1] // 2] = False
    p[:, right] = np.array([0.8, 0.18, 0.02], np.float32)[:, None]
    dec, cut = shape.decide(p, p, lum, measured_model(), PARAMS, BOUNDS)
    assert abs(cut.frame.phi) <= 0.05 and abs(cut.frame.tilt["top"]) <= 0.05
    # the rule is cut away but for its innermost row: on a 2400 px side the straight rule's own bow is measured to
    # ~9 px (`PIECE_BOW`), so the side takes most of the labelled sides' +1 px bow prior (`SIDE_BOW`) and its middle
    # sits up to 1 px outward of the rule's face; the bulge this test guards against is the rule's whole 5 px
    inner = np.zeros(lum.shape, bool)
    inner[top - 1] = True
    assert dec.deleted[rule & ~inner].all(), (~dec.deleted[rule & ~inner]).sum()


def test_a_page_read_all_outside_keeps_the_page_and_ranks_first():
    lum, _, _ = make_border_page(900, 1200, 0.0, OFFS)
    p = np.broadcast_to(np.array([0.1, 0.9, 0.0], np.float32)[:, None, None], (3, 900, 1200)).copy()
    model = measured_model()
    dec, cut = shape.decide(p, p, lum, model, PARAMS, BOUNDS)
    assert not dec.outside.any() and all(cut.sides[s].certainty == model.edge_share for s in SIDES)
    assert all(cut.sides[s].kind == "page edge" and cut.sides[s].log_odds is None for s in SIDES)
    what, log_odds, certainty = cut.least()
    assert what in SIDES and log_odds is None and certainty == model.edge_share


def test_the_least_certain_is_by_log_odds_else_logit():
    # a side at log odds 0.5 vs a corner with no log odds at certainty 0.6 (logit 0.41): the corner is less certain;
    # sole candidates (certainty 1, no log odds) never are
    def side(log_odds, certainty):
        return snap.EdgeChoice("rule", 0.0, 0, certainty, log_odds, 0.0, 1.0)

    def corner(k, certainty):
        return corners.CornerChoice(k, "square", certainty, None, None, 0.0)

    sides = {"top": side(0.5, 0.62), "bottom": side(None, 1.0), "left": side(3.0, 0.95), "right": side(None, 1.0)}
    cs = {k: corner(k, 1.0) for k in shape.CORNERS} | {("bottom", "left"): corner(("bottom", "left"), 0.6)}
    cut = shape.Cut(shape.Frame(), [], [], sides, cs)
    assert cut.least() == ("bottom left", None, 0.6)
    cs[("bottom", "left")] = corner(("bottom", "left"), 1.0)
    assert cut.least() == ("top", 0.5, 0.62)


def test_a_side_or_corner_with_no_posterior_is_the_least_certain():
    # a NaN after finite values: a plain `min` over NaN keys would skip it
    def side(log_odds, certainty):
        return snap.EdgeChoice("rule", 0.0, 0, certainty, log_odds, 0.0, 1.0)

    sides = {"top": side(0.5, 0.62), "bottom": side(None, 1.0), "left": side(3.0, 0.95), "right": side(None, math.nan)}
    cs = {k: corners.CornerChoice(k, "square", 1.0, None, None, 0.0) for k in shape.CORNERS}
    cut = shape.Cut(shape.Frame(), [], [], sides, cs)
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
    # solid ink holds no thin rule (`rules.rule_labels`): every side the page edge, the page upright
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
    """(lum, p) of a level page with 105 px fillets (one printed arc ring) and rules read at `RULE_READING`."""
    lum, p, _ = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=1, gap=10),
                                 rule_reading=RULE_READING)
    return lum, p


def _in_passes(lum, p, model, sheet_year=None, rec=None):
    """The page through the passes as its year's only sheet: (record, year, `SheetYear`, page corners, year
    corners). `sheet_year` and `rec` replace the inferred ones when given."""
    rec = shape.sides_pass(p, p, lum, model, sid=("synthetic", 1)) if rec is None else rec
    yr = year.infer_year([rec.sheet], model)
    sy = yr.sheets[rec.sheet.sid] if sheet_year is None else sheet_year
    page = shape.corners_pass(rec, p, p, lum, model, sy, L_max=float(max(lum.shape)))
    return rec, yr, sy, page, corners.year_corners([page], model)


def test_decide_in_passes_with_a_one_sheet_year_equals_decide_alone(synthetic_page):
    # a lone sheet weighs its pairs on the prior, and its year corners are its own: the passes cut as `decide` alone
    # does
    lum, p = synthetic_page
    rec, yr, sy, page, yc = _in_passes(lum, p, YEAR_MODEL)
    assert sy.in_year and yc.post_u is not None
    dec, cut = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, record=rec, sheet_year=sy, year_corners=yc,
                            page_corners=page, year_frame=yr)
    dec0, cut0 = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS)
    assert (dec.outside == dec0.outside).all() and (dec.removed == dec0.removed).all()
    assert {s: c.position for s, c in cut.sides.items()} == {s: c.position for s, c in cut0.sides.items()}
    assert {c: (g.kind, g.box, g.radius) for c, g in cut.corners.items()} == {
        c: (g.kind, g.box, g.radius) for c, g in cut0.corners.items()}
    assert all(g.kind == "fillet" for g in cut.corners.values())
    assert cut0.year is None
    assert cut.year == dict(w=yr.w, h=yr.h, w_sd=yr.w_sd, h_sd=yr.h_sd, w_lower_only=yr.w_lower_only,
                            h_lower_only=yr.h_lower_only, p_round=yc.p_round)


def test_decide_takes_the_years_sides(synthetic_page):
    # a SheetYear giving each side its runner-up candidate on its own half of the page (the outer bar): the cut sits
    # there at the middle row and column (level page: across = px row or column less half the page size)
    lum, p = synthetic_page
    rec = shape.sides_pass(p, p, lum, YEAR_MODEL, sid=("synthetic", 1))
    runner = {s: sorted((c for c in rec.cands[s] if snap.INWARD[s] * c.inner < 0), key=lambda c: -c.score)[1]
              for s in SIDES}
    sides = {s: snap.EdgeChoice(c.kind, c.inner, c.line, 0.9, 1.0, c.offset, c.coverage) for s, c in runner.items()}
    rec, yr, sy, page, yc = _in_passes(lum, p, YEAR_MODEL, year.SheetYear(True, sides), rec=rec)
    dec, cut = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, record=rec, sheet_year=sy, year_corners=yc,
                            page_corners=page, year_frame=yr)
    own = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS)[1].sides
    with pytest.raises(ValueError):  # page corners from another frame
        shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, record=rec,
                     sheet_year=year.SheetYear(True, year.own_choice(rec.sheet, YEAR_MODEL)), year_corners=yc,
                     page_corners=page, year_frame=yr)
    h, w = lum.shape
    rows = np.flatnonzero(~dec.deleted[:, w // 2])
    cols = np.flatnonzero(~dec.deleted[h // 2])
    kept = {"top": rows[0], "bottom": rows[-1] + 1, "left": cols[0], "right": cols[-1] + 1}
    centre = {"top": h / 2, "bottom": h / 2, "left": w / 2, "right": w / 2}
    for s in SIDES:
        assert (cut.sides[s].kind, cut.sides[s].line) == (runner[s].kind, runner[s].line)
        assert cut.sides[s].position != own[s].position
        assert abs(kept[s] - (centre[s] + runner[s].inner)) <= 1.0, (s, kept[s], centre[s] + runner[s].inner)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "open (2026-12-05): the year moves the short sheet's top to the outer line of its double frame rule, 15 px out "
    "(certainty 0.61), toward the year's size; at 20 px short it keeps its own"))
def test_a_sheet_40_px_short_takes_the_years_corners_and_its_own_rules(synthetic_page):
    # five sheets whose frames are 40 px taller than this page's rule pair (as 1972 p17 measures against its year)
    # and a square year (radius 300 px vs the page's 105 px fillets): the page is in the year, loses its fillets and
    # keeps its own printed rules
    lum, p = synthetic_page
    rec = shape.sides_pass(p, p, lum, YEAR_MODEL, sid=("synthetic", 1))
    taller = {**rec.cands, "bottom": [dataclasses.replace(c, inner=c.inner + 40.0) for c in rec.cands["bottom"]]}
    yr = year.infer_year([rec.sheet] + [year.sheet_sides(("synthetic", k), rec.shape, taller) for k in range(2, 7)],
                         YEAR_MODEL)
    sy = yr.sheets[rec.sheet.sid]
    assert sy.in_year
    page = shape.corners_pass(rec, p, p, lum, YEAR_MODEL, sy, L_max=float(max(lum.shape)))
    yc = corners.year_corners([page], YEAR_MODEL)
    at = np.zeros(len(yc.u))
    at[int(np.argmin(np.abs(np.exp(yc.u) * page.L - 300.0)))] = 1.0
    square = dataclasses.replace(yc, log_round=-math.inf, log_square=0.0, post_u=at)
    _, cut = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, record=rec, sheet_year=sy, year_corners=square,
                          page_corners=page, year_frame=yr)
    _, alone = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS)
    assert all(c.kind == "fillet" for c in alone.corners.values())
    assert all(c.kind != "fillet" for c in cut.corners.values())
    assert {s: (c.kind, c.position) for s, c in cut.sides.items()} == {
        s: (c.kind, c.position) for s, c in alone.sides.items()}


def test_a_page_with_no_map_region_has_no_year():
    # no map region: no sides pass, and given a year its cut records none
    lum, _, _ = make_border_page(900, 1200, 0.0, OFFS)
    p = np.broadcast_to(np.array([0.1, 0.9, 0.0], np.float32)[:, None, None], (3, 900, 1200)).copy()
    assert shape.sides_pass(p, p, lum, YEAR_MODEL) is None
    yr = year.infer_year([], YEAR_MODEL)
    _, cut = shape.decide(p, p, lum, YEAR_MODEL, PARAMS, BOUNDS, year_corners=corners.year_corners([], YEAR_MODEL),
                          year_frame=yr)
    assert cut.year is None
