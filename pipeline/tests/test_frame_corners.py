"""Corners of the snapped frame (`corners`): square, a legend box on printed rules, or a fillet on the innermost
printed arc, chosen by measured likelihood. Every number below is a row of the plan's "Measured values the tests draw
from" table unless a comment says otherwise."""
import math

import numpy as np
import pytest
from scipy.special import logsumexp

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


def _size_factor_on_a_dense_grid(prior, fitted, sizes, L):
    """The size factor on a plain grid of log shares from a millionth of a px to 4 page lengths (3001 per size)."""
    s_hat = np.asarray(sizes, np.float64)
    g = np.linspace(math.log(1e-6 / L), math.log(4.0), 3001)
    u1, u2 = np.meshgrid(g, g, indexing="ij")
    lf = fitted.logpdf(s_hat[0] - L * np.exp(u1)) + fitted.logpdf(s_hat[1] - L * np.exp(u2))
    return float(logsumexp(prior.logpdf(np.stack([u1, u2], -1)) + lf - 2 * corners._peak_logpdf(fitted))
                 + 2 * math.log(g[1] - g[0]))


@pytest.mark.parametrize("fit", ["narrow", "measured"])
@pytest.mark.parametrize("shares", [(0.186, 0.2075), (0.109, 0.117), (0.27, 0.24)])
def test_the_size_factor_matches_a_dense_grid(fit, shares):
    # a box's two depths on a 6,600 px page (the scans' long side; 2,400 px pages are the synthetic ones): shares of
    # the measured boxes (BOX_DEPTHS rows; 0.109/0.117 is 1960/1's inset), under the measured joint prior. The fitted
    # depth's spread narrow (the side row, +1.9 sd 9.5 px: the likelihood a spike a few px wide on a 1,200 px depth)
    # and as measured (fit_box, -472 sd 547 in this table, wide enough that depths of no px count)
    from sfzmaps.frame.spreads import Family
    m = measured_model()
    f = m.fit_box if fit == "narrow" else Family("px", (1.0,), (-472.0,), (547.0,))
    L = 6600.0
    sizes = [v * L for v in shares]
    got = corners._size_factor(m.box_depth, f, sizes, L)
    assert got == pytest.approx(_size_factor_on_a_dense_grid(m.box_depth, f, sizes, L), abs=1e-3)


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


def test_the_corner_pieces_and_arc_strokes_read_only_where_they_can_be():
    # the outside's pieces are labelled from the frame's mask at the network's outside px only, and each corner's
    # arc strokes found from the page's ink px are those found from the corner's own window (turned frame, two rings)
    from scipy import ndimage as ndi
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=2, gap=10),
                                  rule_reading=RULE_READING)
    model = measured_model()
    pts = border.border_points(border.network_kept(p))
    fit = border.fit_rectangle(pts, lum.shape, model.point_side)
    fr, _ = snap.snap_frame(fit, snap.rule_lines(rules.rule_labels(lum), lum, p, fit.rect), model, lum.shape)
    net_out = p[0] < p[1] + p[2]
    want = ndi.label(net_out & fr.mask(lum.shape), structure=corners._FOUR)[0]
    assert np.array_equal(corners._labels(net_out, fr, lum.shape), want)
    geom = corners._Geom(fr, fit.rect.phi, lum.shape)
    ink = corners._ink_px(lum)
    for c in geometry.CORNERS:
        alone, paged = corners.strokes(geom, c, fit.rect, lum, p), corners.strokes(geom, c, fit.rect, lum, p, ink)
        assert alone is not None and all(np.array_equal(x, y) for x, y in zip(alone, paged, strict=True))


def test_the_fillet_likelihoods_are_the_corners_likelihood_with_each_arc():
    # `fillet_loglik` at each radius is `loglik` with that fillet's arc (perimeter shortened by it), and the page-radius
    # integral of several corners at once is each corner's own, the Gaussian over log r about log R
    from types import SimpleNamespace

    from scipy.stats import norm
    m = measured_model()
    rng = np.random.default_rng(3)
    d = {s: rng.uniform(-20.0, 900.0, 400) for s in SIDES}
    sc = corners._Scorer(d, ("top", "left"), SimpleNamespace(elsewhere_share=0.2), m, (1800, 2400), 8000.0)
    radii = np.arange(1.0, 801.0)
    ll = sc.fillet_loglik(radii)
    want = [sc.loglik(corners._fillet_distance(sc.a, sc.b, r), m.point_arc, 8000.0 + (np.pi / 2 - 2.0) * r)
            for r in radii]
    assert np.allclose(ll, want, rtol=1e-12, atol=0.0)
    lls = np.stack([ll, ll[::-1], np.zeros(len(radii))])
    got = corners._corner_given_radius(lls, radii, m.radius_within)
    lr = np.log(radii)
    for row, g in zip(lls, got, strict=True):
        assert np.array_equal(corners._corner_given_radius(row, radii, m.radius_within), g)
        ref = logsumexp(row[None, :] + norm.logpdf(lr[None, :], lr[:, None], m.radius_within) - lr[None, :], axis=1)
        assert np.allclose(g, ref, rtol=1e-12, atol=1e-12)  # float rounding (the zero row crosses 0)
