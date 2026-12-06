"""Tests for `corners`: square, a legend box on printed rules, or a fillet on the innermost printed arc. Numbers are the
measured values in `synthetic_frame` unless a comment says otherwise."""
import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage as ndi
from scipy.special import logsumexp
from scipy.stats import norm
from scipy.stats import t as student_t

from sfzmaps.frame import corners, geometry, shape, snap
from sfzmaps.frame.spreads import Family
from synthetic_frame import COVER_SQUARE, RULE_READING, SIDES, gaussian, make_border_page, measured_model

# frame offsets (px): top 81 (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # fitted side about the labelled side: median +1.9 px inward, sd 9.5 px
FIT_BOX_MEASURED = (-472.0, 547.0)  # the measured box-edge spread (fit_box): mean, sd px
P06_READING = (0.9996, 0.99996)  # 1935 p06's top frame rule and the rule outward of it, on the learned chances


def _drawn(seed):
    """Four border offsets (px inward of each side) drawn from the measured side spread."""
    return dict(zip(SIDES, np.random.default_rng(seed).normal(SIDE_MEAN, SIDE_SD, 4)))


def _chain(lum, p):
    """`corners.decide_corners`'s arguments from the network's chances, through the snapped frame on the page's own
    choice of sides. Rule lines and arc strokes are read on `p` (the learned chances in the pipeline)."""
    model = measured_model()
    rec = shape.sides_pass(p, lum, model)
    fr, _ = shape._framed(rec, model, None)
    net_out = p[0] < p[1] + p[2]
    return fr, rec.fit, net_out, rec.points, lum, p, rec.lines, model, lum.shape


def _corners(lum, p):
    """The four corners decided from the network's chances."""
    return corners.decide_corners(*_chain(lum, p))


def _box_edge_px(box, side, shape=(1800, 2400)):
    """The box's edge parallel to `side`, as px inward of that page edge's midpoint (the generator's `box_inner`)."""
    return box.inner[side] + math.cos(math.radians(box.phi)) * geometry.half(side, *shape)


def test_a_corner_box_edge_lies_on_the_rule_nearer_the_map():
    # a synthetic legend box at the bottom right, 262 x 281 px (0.109 x 0.117 of 2400), a double rule on its map side;
    # rules read as measured beside framed sides
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(5), rule_reading=RULE_READING,
                                  box=dict(corner=("bottom", "right"), du=262, dv=281, double=True))
    ch = _corners(lum, p)[("bottom", "right")]
    assert ch.kind == "box"
    assert all(abs(_box_edge_px(ch.box, s) - tr["box_inner"][s]) <= 1 for s in ("bottom", "right"))


@pytest.mark.parametrize("unit", [0.1, 10.0])
def test_the_size_factor_is_a_probability_in_any_unit(unit):
    # at most 0 in log, and unchanged when the page, the sizes and the fitted spread are all rescaled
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
    # a 6,600 px page (the scans' long side); depths of 1960/1's labelled box, a small synthetic box and about
    # 1980-1990-zoning p01's. Fitted spread narrow (the side spread, sd 9.5 px: a spike on a 1,200 px depth) or as
    # measured (wide enough that depths of no px count)
    m = measured_model()
    f = m.fit_box if fit == "narrow" else gaussian("px", *FIT_BOX_MEASURED)
    L = 6600.0
    sizes = [v * L for v in shares]
    got = corners._size_factor(m.box_depth, f, sizes, L)
    assert got == pytest.approx(_size_factor_on_a_dense_grid(m.box_depth, f, sizes, L), abs=1e-3)


def test_a_fillet_the_points_cannot_tell_from_a_square_adds_nothing():
    # every corner as likely under any fillet as under the square: the page's style stays at its prior
    m = measured_model()
    radii = np.arange(1.0, 1001.0)
    ev = {c: corners._CornerEvidence(-37.0, None, np.full(len(radii), -37.0), None) for c in geometry.CORNERS}
    p_round, _, _ = corners._page_decision(ev, radii, m, 2400.0)
    prior = m.page_counts["rounded"] / sum(m.page_counts.values())
    assert p_round == pytest.approx(prior, rel=1e-6)


def test_one_messy_corner_takes_the_pages_rounded_style_and_radius():
    # radius 105 px (0.0437 x 2400); at the top left the network also calls a disc 22.5 px (the side spread's p95)
    # beyond the arc outside, so that corner's own points do not give the arc
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=1, gap=10),
                                  rule_reading=RULE_READING, stray=dict(corner=("top", "left"), radius=105 + 22.5))
    # The radii are read about the snapped sides. On this 2400 px page each straight side takes part of the measured
    # bow prior (`SIDE_BOW`, +1 px; a 2000-column rule's own bow is measured to ~9 px, `PIECE_BOW`), so its ends sit
    # up to ~1 px outward of the rule and every fillet reads ~3.4 px per px wider (1 / (1 - 1/sqrt 2)); on a sheet's
    # 5000-6600 px sides the rule's own bow dominates. The messy corner takes the page's style and radius.
    got = _corners(lum, p)
    assert all(c.kind == "fillet" for c in got.values())
    others = [c.radius for k, c in got.items() if k != ("top", "left")]
    assert min(others) - 1 <= got[("top", "left")].radius <= max(others) + 1
    assert all(105 <= c.radius for c in got.values())


@pytest.mark.parametrize("cover", [math.exp(COVER_SQUARE[0][1]), 1.0, None])
def test_each_corners_printed_arc_coverage_weighs_on_the_pages_style(cover):
    # 1968 p02: with points that cannot tell a fillet from a square, the style moves by the coverage alone,
    # prior odds x ratio^4. Coverage: the median at labelled square corners, the whole quarter arc, no stroke
    m = measured_model()
    radii = np.arange(1.0, 1001.0)
    lr = corners._cover_lr(cover, m)
    ev = {c: corners._CornerEvidence(-37.0, None, np.full(len(radii), -37.0), None, lr) for c in geometry.CORNERS}
    p_round, _, _ = corners._page_decision(ev, radii, m, 2400.0)
    odds = m.page_counts["rounded"] / m.page_counts["square"] * math.exp(4 * lr)
    assert p_round == pytest.approx(odds / (1 + odds), rel=1e-6)


def test_a_fillet_lies_on_the_innermost_printed_arc():
    # radius 105 px and a second 4 px ring 10 px nearer the corner: every corner a fillet on the inner ring
    gap = 10
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=2, gap=gap),
                                  rule_reading=RULE_READING)
    got = _corners(lum, p)
    assert all(c.kind == "fillet" and abs(c.radius - 105) < (4 + gap) / 2 for c in got.values())


def test_a_square_corner_with_a_stray_outside_reading_stays_square():
    lum, p, tr = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(9),
                                  stray=dict(corner=("top", "left"), radius=22.5))  # the side spread's p95
    assert _corners(lum, p)[("top", "left")].kind == "square"


def test_side_strips_are_not_a_corner_box():
    lum, p, tr = make_border_page(1800, 2400, 0.2, OFFS, border=dict.fromkeys(SIDES, 22.5))
    assert all(c.kind == "square" for c in _corners(lum, p).values())


@pytest.mark.xfail(strict=True, reason="round 3: the right side takes the left frame rule (11 px inward of the "
                   "left network side, so short of it) over the page edge: the page's network edge sits on the "
                   "paper, 14 sds off the measured fit_edge (-2.27 px sd 0.16), and the rule's offset falls to "
                   "the uniform floor; untempered readings kept it out")
def test_box_off_a_page_edge_corner_by_blank_paper():
    # 1980-1990-zoning p01: top and right are page edges; an inset box 468 x 583 px, 142 px below the top edge
    # (0.079 of the page), blank paper between
    lum, p, tr = make_border_page(1800, 2400, 0.0, {**OFFS, "top": None, "right": None}, border=_drawn(10),
                                  box=dict(corner=("top", "right"), du=468, dv=583, double=False, below=142))
    ch = _corners(lum, p)[("top", "right")]
    assert ch.kind == "box" and all(abs(_box_edge_px(ch.box, s) - tr["box_inner"][s]) <= 1 for s in ("top", "right"))
    assert not geometry.boxes_mask([ch.box], lum.shape)[tr["map_ink"]].any()


def test_the_corner_pieces_and_arc_strokes_read_only_where_they_can_be():
    # pieces labelled at the outside px only equal those of the full frame mask; strokes from the page's ink px equal
    # those from each corner's own window (turned frame, two rings)
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=2, gap=10),
                                  rule_reading=RULE_READING)
    fr, fit, net_out, *_ = _chain(lum, p)
    want = ndi.label(net_out & fr.mask(lum.shape), structure=corners._FOUR)[0]
    assert np.array_equal(corners._labels(net_out, fr, lum.shape), want)
    geom = corners._Geom(fr, fit.rect.phi, lum.shape)
    ink = corners._ink_px(lum)
    for c in geometry.CORNERS:
        alone, paged = corners.strokes(geom, c, fit.rect, lum, p), corners.strokes(geom, c, fit.rect, lum, p, ink)
        assert alone is not None and all(np.array_equal(x, y) for x, y in zip(alone, paged, strict=True))


def _fillet_distance(a, b, r):
    """Signed inward distance to a fillet arc of radius r; inf beyond the arc's square (a or b >= r)."""
    near = (a < r) & (b < r)
    return np.where(near, r - np.hypot(a - r, b - r), np.inf)


def test_the_fillet_likelihoods_are_the_corners_likelihood_with_each_arc():
    # `fillet_loglik` equals `loglik` with each arc (perimeter shortened by it); `_corner_given_radius` on several
    # corners equals each alone and a plain sum over unit cells of N(log R, within) (CDF difference below the centre,
    # survival difference above)
    m = measured_model()
    rng = np.random.default_rng(3)
    d = {s: rng.uniform(-20.0, 900.0, 400) for s in SIDES}
    sc = corners._Scorer(d, ("top", "left"), SimpleNamespace(elsewhere_share=0.2), m, (1800, 2400), 8000.0)
    radii = np.arange(1.0, 801.0)
    ll = sc.fillet_loglik(radii)
    want = [sc.loglik(_fillet_distance(sc.a, sc.b, r), m.point_arc, 8000.0 + (np.pi / 2 - 2.0) * r)
            for r in radii]
    assert np.allclose(ll, want, rtol=1e-12, atol=0.0)
    lls = np.stack([ll, ll[::-1], np.zeros(len(radii))])
    got = corners._corner_given_radius(lls, radii, m.radius_within)
    lr, w = np.log(radii), m.radius_within
    lo = (np.log(radii - 0.5)[None, :] - lr[:, None]) / w
    hi = (np.log(radii + 0.5)[None, :] - lr[:, None]) / w
    with np.errstate(divide="ignore"):
        cells = np.where(lo > 0, np.log(norm.sf(lo) - norm.sf(hi)), np.log(norm.cdf(hi) - norm.cdf(lo)))
    for row, g in zip(lls, got, strict=True):
        assert np.array_equal(corners._corner_given_radius(row, radii, m.radius_within), g)
        ref = logsumexp(row[None, :] + cells, axis=1)
        assert np.allclose(g, ref, rtol=1e-12, atol=1e-12)  # the zero row crosses 0


# ---- one corner style and radius per year ----

@pytest.fixture(scope="module")
def messy_fillet_page():
    """The chain of `test_one_messy_corner_takes_the_pages_rounded_style_and_radius`'s page."""
    lum, p, _ = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=1, gap=10),
                                 rule_reading=RULE_READING, stray=dict(corner=("top", "left"), radius=105 + 22.5))
    return _chain(lum, p)


@pytest.fixture(scope="module")
def box_page():
    """The chain of `test_a_corner_box_edge_lies_on_the_rule_nearer_the_map`'s page."""
    lum, p, _ = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(5), rule_reading=RULE_READING,
                                 box=dict(corner=("bottom", "right"), du=262, dv=281, double=True))
    return _chain(lum, p)


@pytest.mark.parametrize("fixture", ["box_page", "messy_fillet_page"])
def test_a_one_sheet_year_decides_its_page_as_alone(fixture, request):
    # a one-page year gives the page-alone kinds, boxes, radii and style probability (bit-equal here; rel 1e-12 for
    # float rounding)
    args = request.getfixturevalue(fixture)
    alone = corners.decide_corners(*args)
    page = corners.corner_evidence(*args)
    year = corners.year_corners([page], args[7])
    got = corners.decide_corners(*args, year=year, page=page)
    assert {c: (g.kind, g.box, g.radius) for c, g in got.items()} == {c: (a.kind, a.box, a.radius)
                                                                     for c, a in alone.items()}
    p_alone = corners._page_decision(page.ev, page.radii, args[7], page.L)[0]
    assert year.p_round == pytest.approx(p_alone, rel=1e-12, abs=0.0)


def test_three_square_pages_outvote_one_pages_rounded_points():
    # 4 pages with square printed corners; the fourth's network border is rounded (radius 105 px). Alone it reads
    # rounded; in the year its corners are square
    m = measured_model()
    pages, chains = [], []
    for seed in (11, 12, 13, 14):
        lum, p, _ = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(seed), rule_reading=RULE_READING,
                                     seed=seed)
        if seed == 14:
            _, p, _ = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(seed), rule_reading=RULE_READING,
                                       arcs=dict(radius=105, rings=1, gap=10), seed=seed)
        chains.append(_chain(lum, p))
        pages.append(corners.corner_evidence(*chains[-1], L_max=2400.0))
    assert all(c.kind == "fillet" for c in corners.decide_corners(*chains[3]).values())
    year = corners.year_corners(pages, m)
    got = corners.decide_corners(*chains[3], year=year, page=pages[3])
    assert all(c.kind == "square" for c in got.values())


def _flat_page(L, u0, model, L_max):
    """`PageCorners` of a frame 0.75 L by L (long side L) whose corners' points peak at a fillet of log
    share u0 (0.01 wide), every arc covered whole and no stroke kept."""
    radii = np.arange(1.0, math.floor(0.75 * L) + 1)
    ll = -0.5 * ((np.log(radii / L) - u0) / 0.01) ** 2
    lr = corners._cover_lr(1.0, model)
    ev = {c: corners._CornerEvidence(float(ll.max()), None, ll.copy(), None, lr) for c in geometry.CORNERS}
    return corners._page_corners(ev, radii, float(L), model, L_max)


def test_year_radius_is_a_share_of_each_page():
    # pages 4,000 and 6,000 px long whose points give a share 0.06: the year's radius scales with each page's L
    m = measured_model()
    pages = [_flat_page(L, math.log(0.06), m, 6000.0) for L in (4000.0, 6000.0)]
    year = corners.year_corners(pages, m)
    assert year.p_round > 0.5
    R4, R6 = (corners._year_radius(pg, year, m) for pg in pages)
    assert R4 / 4000.0 == pytest.approx(R6 / 6000.0, rel=1e-12)
    r = [corners._decide_page(pg, year, m) for pg in pages]
    assert all(c.kind == "fillet" for got in r for c in got.values())
    r4, r6 = r[0][("top", "left")].radius, r[1][("top", "left")].radius
    assert abs(r6 / 6000.0 - r4 / 4000.0) <= 1.0 / 4000.0
    assert abs(r4 / 4000.0 - 0.06) < 0.005  # pulled toward the measured prior's mode 0.041


def test_year_grids_and_an_empty_year():
    # pages on different grids cannot be summed; a year with no page is the style prior alone
    m = measured_model()
    a = _flat_page(4000.0, math.log(0.06), m, 4000.0)
    b = _flat_page(6000.0, math.log(0.06), m, 6000.0)
    with pytest.raises(ValueError):
        corners.year_corners([a, b], m)
    empty = corners.year_corners([], m)
    assert empty.p_round == pytest.approx(m.page_counts["rounded"] / sum(m.page_counts.values()), rel=1e-12)
    assert empty.post_u is None


# ---- a unit cell of radius holds the density's mass, not its value ----

def test_the_radius_priors_cells_are_its_mass_over_each_unit_cell():
    # against scipy's Student-t over [log((R - 1/2) / L), log((R + 1/2) / L)], CDF difference below the centre and
    # survival difference above, R from 1 px to the side of a 6,600 px frame: both far tails within the support,
    # -inf outside it (`_k_range`)
    m = measured_model()
    L = 6600.0
    R = np.arange(1.0, L + 1)
    d = student_t(m.radius.df, m.radius.mean[0], math.sqrt(m.radius.cov[0][0]))
    lo, hi = np.log((R - 0.5) / L), np.log((R + 0.5) / L)
    up = lo > m.radius.mean[0]
    with np.errstate(divide="ignore"):
        ref = np.log(np.where(up, d.sf(lo) - d.sf(hi), d.cdf(hi) - d.cdf(lo)))
    got = corners._radius_prior_cells(m, R, L)
    k_lo, k_hi = corners._k_range(L, m)
    on = (R >= k_lo) & (R <= k_hi)
    assert 1 < k_lo < k_hi < L and np.isfinite(ref[on]).all()
    assert np.allclose(got[on], ref[on], rtol=1e-12, atol=1e-12) and np.isneginf(got[~on]).all()


def _square_page(L, covers, model):
    """`PageCorners` of a page with long side L (frame 0.75 L by L) whose corners' points are as likely under any
    fillet as under the square, each corner's cover ratio from `covers`."""
    radii = np.arange(1.0, math.floor(0.75 * L) + 1)
    ev = {c: corners._CornerEvidence(-37.0, None, np.full(len(radii), -37.0), None, lr)
          for c, lr in zip(geometry.CORNERS, covers, strict=True)}
    return corners._page_corners(ev, radii, float(L), model, float(L))


def test_a_one_px_fillet_gains_nothing_over_a_square_corner():
    # read as a density on unit steps, the log-normal about R = 1 px (sd 0.045) would give a fillet that is a square
    # corner +2.188 nats per corner; as cell masses the rounded evidence at R = 1 px, and at the year grid's smallest
    # radius, is no larger than the square's
    m = measured_model()
    page = _square_page(2400.0, [0.0] * 4, m)
    assert page.joint_u[0] - page.e_sq <= 4 * np.finfo(np.float64).eps * abs(page.e_sq)
    radii = page.radii
    for c, e in page.ev.items():
        given = corners._corner_given_radius(e.fillet, radii, m.radius_within, np.array([1.0]))
        assert given[0] <= e.fillet.max() + 4 * np.finfo(np.float64).eps * abs(e.fillet.max())


def test_a_year_of_square_corners_stays_square():
    # 1996-2000-su: 18 pages whose points cannot tell a fillet from a square, five corners with the whole quarter arc
    # covered and the rest with no stroke. The rounded evidence is at most the cover ratios' sum, so the year is square
    m = measured_model()
    full, none = corners._cover_lr(1.0, m), corners._cover_lr(None, m)
    covers = [[full if 4 * i + j < 5 else none for j in range(4)] for i in range(18)]
    year = corners.year_corners([_square_page(2400.0, cv, m) for cv in covers], m)
    odds = m.page_counts["rounded"] / m.page_counts["square"] * math.exp(sum(map(sum, covers)))
    assert year.p_round < 0.5
    assert year.p_round <= odds / (1 + odds) * (1 + 1e-12)


# ---- a box lies inside the frame (1935 p06's bottom right) ----

def _wide_box_chain(lum, p):
    """`_chain` with the measured box-edge spread, wide enough to reach a rule across the page."""
    fr, fit, net_out, pts, lum, p, lines, model, shape = _chain(lum, p)
    model = dataclasses.replace(model, fit_box=gaussian("px", *FIT_BOX_MEASURED))
    return fr, fit, net_out, pts, lum, p, lines, model, shape


def test_a_corner_piece_with_no_printed_box_rule_gets_no_box():
    # 1935 p06: a legend in the bottom right with no rule on its top or left; the outside there is a disc reaching
    # 0.246 of the frame's height (887 of 3,612 px on p06). The frame rules read about 1, but the far ones are not box
    # edges: no box
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(5), rule_reading=P06_READING,
                                  stray=dict(corner=("bottom", "right"), radius=0.246 * (1800 - 81 - 140)))
    fr, fit, net_out, pts, lum, p, lines, model, shape = _wide_box_chain(lum, p)
    geom = corners._Geom(fr, fit.rect.phi, shape)
    piece = corners._piece(corners._labels(net_out, fr, shape), geom, ("bottom", "right"))
    assert piece is not None and piece.sum() > 0
    assert corners._box(geom, ("bottom", "right"), piece, lines, model) is None
    got = corners.decide_corners(fr, fit, net_out, pts, lum, p, lines, model, shape)
    assert got[("bottom", "right")].kind != "box"


@pytest.mark.xfail(strict=True, reason="round 3: the box's bottom edge takes the outer line of its double rule "
                   "by 0.03 nats: box edges use the frame sides' families, never measured on box edges "
                   "(side-model review)")
def test_a_box_on_its_printed_rules_is_found_with_the_frame_rules_read_about_one():
    # the box of `test_a_corner_box_edge_lies_on_the_rule_nearer_the_map` with every rule read as p06's: its edges
    # land on its own inner rules, not the far frame rules
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(5), rule_reading=P06_READING,
                                  box=dict(corner=("bottom", "right"), du=262, dv=281, double=True))
    fr, fit, net_out, pts, lum, p, lines, model, shape = _wide_box_chain(lum, p)
    geom = corners._Geom(fr, fit.rect.phi, shape)
    piece = corners._piece(corners._labels(net_out, fr, shape), geom, ("bottom", "right"))
    box, d1, d2 = corners._box(geom, ("bottom", "right"), piece, lines, model)
    assert all(abs(_box_edge_px(box, s) - tr["box_inner"][s]) <= 1 for s in ("bottom", "right"))


def test_the_opposite_sides_rule_is_no_box_edge_where_it_wobbles_inward_of_the_side():
    # 1935 p06's right frame rule wobbles about its fitted side: inner face -3 px at the top to +3 at the bottom, so
    # over a top-left box's span it lies inward of the side. Judged over its whole length it straddles the side and
    # is not a box edge; a rule inside the map is, and the left frame rule (outward of the left side) is not
    h, w = 1800, 2400
    fr = geometry.Frame(0.0)
    for s in SIDES:
        fr.offset[s] = OFFS[s]
    geom = corners._Geom(fr, 0.0, (h, w))
    side_u = w / 2 - OFFS["right"]
    v = np.arange(-h // 2 + OFFS["top"], h // 2 - OFFS["bottom"] + 1)
    wobble = -3.0 + 6.0 * (v - v[0]) / (v[-1] - v[0])

    def vline(inner_min, thick):
        return snap.RuleLine(False, v, inner_min, inner_min + thick, 0.9996)

    right = vline(side_u + wobble, 2.0)
    top_span = v < v[0] + 300
    assert np.median(right.inner_max[top_span]) < side_u  # inward of the side over the box's span
    inner = vline(np.full(len(v), -500.0), 3.0)  # a box's rule, inside the map
    left = vline(np.full(len(v), -w / 2 + OFFS["left"] - 5.0), 5.0)  # the left frame rule, outward of the left side
    for side in ("left", "right"):
        assert [ln is inner for ln in corners._inside(geom, side, [right, inner, left])] == [True]
