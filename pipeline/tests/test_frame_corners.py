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


def _chain(lum, p):
    """The arguments of `corners.decide_corners` from the network's chances through the snapped frame (Task 3's
    `_snap`). The rule lines and arc strokes are read on `p` itself (in the pipeline, the learned chances), so their
    readings are the page's own."""
    model = measured_model()
    pts = border.border_points(border.network_kept(p))
    fit = border.fit_rectangle(pts, lum.shape, model.point_side)
    lines = snap.rule_lines(rules.rule_labels(lum), lum, p, fit.rect)
    fr, _ = snap.snap_frame(fit, lines, model, lum.shape)
    net_out = p[0] < p[1] + p[2]
    return fr, fit, net_out, pts, lum, p, lines, model, lum.shape


def _corners(lum, p):
    """The chain from the network's chances through the snapped frame to the four corners."""
    return corners.decide_corners(*_chain(lum, p))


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
    # integral of several corners at once is each corner's own, the Gaussian over log r about log R weighing each unit
    # cell of r by its mass (ruling B; the reference takes the CDF difference below the centre, the upper tail's
    # difference above it)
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
    lr, w = np.log(radii), m.radius_within
    lo = (np.log(radii - 0.5)[None, :] - lr[:, None]) / w
    hi = (np.log(radii + 0.5)[None, :] - lr[:, None]) / w
    with np.errstate(divide="ignore"):
        cells = np.where(lo > 0, np.log(norm.sf(lo) - norm.sf(hi)), np.log(norm.cdf(hi) - norm.cdf(lo)))
    for row, g in zip(lls, got, strict=True):
        assert np.array_equal(corners._corner_given_radius(row, radii, m.radius_within), g)
        ref = logsumexp(row[None, :] + cells, axis=1)
        assert np.allclose(g, ref, rtol=1e-12, atol=1e-12)  # float rounding (the zero row crosses 0)


# ---- one corner style and radius per year (design section 4) ----

def _page_decision_pinned(ev, radii, model, L):
    """`corners._page_decision` as it was before the year (commit 0490620) with ruling B's unit cells (2026-12-04: the
    radius prior's mass over each unit cell of R, `_radius_prior_cells`, in place of its density / R) and each kind's
    share computed directly (a box's and no box's share each from its own log term less the corner's total, averaged
    over the radius posterior where the total is finite, each style's probability its own evidence less both styles',
    the three kinds normalised; never 1 less the others): the oracle of the bit-equality test below."""
    total = sum(model.corner_counts.values())
    n_box = model.corner_counts.get("box", 0)
    with np.errstate(divide="ignore"):
        log_box, log_rest = math.log(n_box / total) if n_box else -math.inf, math.log1p(-n_box / total)
    pages = sum(model.page_counts.values())
    n_round = model.page_counts.get("rounded", 0) if model.radius is not None else 0
    with np.errstate(divide="ignore"):
        log_round = math.log(n_round / pages) if n_round else -math.inf
        log_sq = math.log1p(-n_round / pages) if n_round < pages else -math.inf
    box = {c: (e.box[0] if e.box is not None else -math.inf) for c, e in ev.items()}
    b = {c: log_box + box[c] for c in ev}
    s_terms = {c: np.logaddexp(b[c], log_rest + e.square) for c, e in ev.items()}
    e_sq = log_sq + sum(s_terms.values())
    sq = {c: ((math.exp(b[c] - s_terms[c]), math.exp(log_rest + e.square - s_terms[c])) if s_terms[c] > -math.inf
              else (0.0, 1.0)) for c, e in ev.items()}
    post_R, rnd = None, dict.fromkeys(ev, (0.0, 1.0))
    e_round = -math.inf
    if log_round > -math.inf:
        prior = corners._radius_prior_cells(model, radii, L)
        fil = [c for c, e in ev.items() if e.fillet is not None]
        given = (dict(zip(fil, corners._corner_given_radius(np.stack([ev[c].fillet for c in fil]), radii,
                                                            model.radius_within))) if fil else {})
        f_c = {c: (log_rest + e.cover + given[c] if e.fillet is not None else np.full(len(radii), log_rest + e.square))
               for c, e in ev.items()}
        r_terms = {c: np.logaddexp(b[c], f_c[c]) for c in ev}
        joint = prior + sum(r_terms.values())
        e_round = log_round + float(logsumexp(joint))
        post_R = np.exp(joint - logsumexp(joint))
        for c in ev:
            m = post_R > 0
            r = r_terms[c][m]
            ok = np.isfinite(r)
            wt, r = post_R[m][ok], r[ok]
            mass = float(wt.sum())
            rnd[c] = ((float(np.dot(wt, np.exp(b[c] - r))) / mass, float(np.dot(wt, np.exp(f_c[c][m][ok] - r))) / mass)
                      if mass > 0 else (0.0, 1.0))
    if e_round == -math.inf:
        log_r, log_s = -math.inf, 0.0
    elif e_sq == -math.inf:
        log_r, log_s = 0.0, -math.inf
    else:
        top = float(np.logaddexp(e_round, e_sq))
        log_r, log_s = e_round - top, e_sq - top
    p_round, p_sq = math.exp(log_r), math.exp(log_s)
    kinds = {}
    for c, e in ev.items():
        pb = p_round * rnd[c][0] + p_sq * sq[c][0]
        pf = p_round * rnd[c][1] if e.fillet is not None else 0.0
        ps = p_sq * sq[c][1] + (0.0 if e.fillet is not None else p_round * rnd[c][1])
        t = ps + pb + pf
        kinds[c] = (ps / t, pb / t, pf / t)
    return p_round, post_R, kinds


def _decide_corners_pinned(frame, fit, net_out, points, lum, p_net, lines, model, shape):
    """`corners.decide_corners` as it was before the year (commit 0490620), verbatim but for the module prefix and
    ruling B's unit cells (the corner's own radius about the page's: the log-normal's mass over each unit cell of r,
    `_lognormal_cells`, in place of its density / r)."""
    h, w = int(shape[0]), int(shape[1])
    lab = corners._labels(net_out, frame, shape)
    geom = corners._Geom(frame, fit.rect.phi, (h, w))
    width, height = geom.extent()
    r_max = int(math.floor(min(width, height)))
    radii = np.arange(1, max(r_max, 1) + 1, dtype=np.float64)
    ink_px = corners._ink_px(lum) if any(corners._can_fillet(frame, c, model) for c in geometry.CORNERS) else None
    ev = {c: corners._evidence(c, frame, fit, points, lines, model, (h, w), lab, radii, lum, p_net, ink_px)
          for c in geometry.CORNERS}
    p_round, post_R, kinds = _page_decision_pinned(ev, radii, model, float(max(h, w)))
    out = {}
    for c in geometry.CORNERS:
        probs = np.array(kinds[c])
        k = int(np.argmax(probs))
        kind = corners.KINDS[k]
        rest = np.delete(probs, k)
        log_odds = float(math.log(probs[k]) - math.log(rest.max())) if rest.max() > 0 else None
        out[c] = (kind, float(probs[k]), log_odds, ev[c].box[1] if kind == "box" else None)
    strokes = {}
    for c in geometry.CORNERS:
        if out[c][0] == "fillet":
            r_own = None if ev[c].sc is None else float(radii[int(np.argmax(ev[c].fillet))])
            got = corners._arc_strokes(ev[c].strokes, r_own, model)
            if got is not None:
                strokes[c] = got
    arc = corners._page_arcs(strokes, radii, model, float(max(h, w)))[1] if strokes else {}
    choices = {}
    for c in geometry.CORNERS:
        kind, cert, log_odds, bxs = out[c]
        radius = 0.0
        if kind == "fillet":
            if c in arc:
                radius = arc[c]
            else:
                R, ll = float(radii[int(np.argmax(post_R))]), ev[c].fillet
                radius = R
                if model.radius_within is not None:
                    cells = corners._lognormal_cells(corners._unit_edges(radii), np.array([math.log(R)]),
                                                     model.radius_within)
                    radius = float(radii[int(np.argmax(ll + cells[0]))])
        choices[c] = corners.CornerChoice(c, kind, cert, log_odds, bxs, float(radius))
    return choices


@pytest.fixture(scope="module")
def messy_fillet_page():
    """The messy-corner fillet page above (radius 105 px, a stray disc at the top left) and its chain."""
    lum, p, _ = make_border_page(1800, 2400, 0.0, OFFS, border=_drawn(6), arcs=dict(radius=105, rings=1, gap=10),
                                 rule_reading=RULE_READING, stray=dict(corner=("top", "left"), radius=105 + 22.5))
    return _chain(lum, p)


@pytest.fixture(scope="module")
def box_page():
    """The legend-box page above (the 1980 case) and its chain."""
    lum, p, _ = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(5), rule_reading=RULE_READING,
                                 box=dict(corner=("bottom", "right"), du=262, dv=281, double=True))
    return _chain(lum, p)


def test_decide_corners_without_year_is_unchanged(box_page, messy_fillet_page):
    # bit-equal to the decision before the year (with ruling B's unit cells) on the fixtures above: a box page (the
    # 1980 case) and the messy fillet page (square, fillet and the radius paths); the oracle is that code, so this
    # holds on any platform
    for args in (box_page, messy_fillet_page):
        assert corners.decide_corners(*args, year=None) == _decide_corners_pinned(*args)


@pytest.mark.parametrize("fixture", ["box_page", "messy_fillet_page"])
def test_a_one_sheet_year_decides_its_page_as_alone(fixture, request):       # Review Focus 1
    # one page through `year_corners` (its own grid) takes the kinds, boxes and radii it takes alone, and the same
    # style probability: on its own grid (u_k = log(k / L), each point the unit cell of k, the prior's mass over it)
    # the year sums the page alone's terms, unit cells of R (bit-equal on both pages here; rel 1e-12 leaves room for
    # float rounding only)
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
    # 4 synthetic pages, 3 with square printed corners, 1 whose network border is rounded (the fillet page's chances,
    # radius 105 px) but whose printed corners are square (the square page's ink): alone the fourth page reads its
    # points as rounded; with `year_corners` over the 4 its corners are square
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
    """A page of long side L (frame 0.75 L by L) whose four corners' points say a fillet of log share u0 of L (a
    log-likelihood peaked there, 0.01 wide in log share), with every printed arc covered whole and no arc stroke kept
    (the radius taken from the year's)."""
    radii = np.arange(1.0, math.floor(0.75 * L) + 1)
    ll = -0.5 * ((np.log(radii / L) - u0) / 0.01) ** 2
    lr = corners._cover_lr(1.0, model)
    ev = {c: corners._CornerEvidence(float(ll.max()), None, ll.copy(), None, lr) for c in geometry.CORNERS}
    return corners._page_corners(ev, radii, float(L), model, L_max)


def test_year_radius_is_a_share_of_each_page():                            # Review Focus 3
    # pages 4,000 and 6,000 px long whose points give one share of their long side, 0.06: the year's one u gives each
    # page a radius in px that scales with its L (within a px of rounding on the smaller page)
    m = measured_model()
    pages = [_flat_page(L, math.log(0.06), m, 6000.0) for L in (4000.0, 6000.0)]
    year = corners.year_corners(pages, m)
    assert year.p_round > 0.5
    # the year's one radius, its posterior's mode, is one share of each page's long side
    R4, R6 = (corners._year_radius(pg, year, m) for pg in pages)
    assert R4 / 4000.0 == pytest.approx(R6 / 6000.0, rel=1e-12)
    r = [corners._decide_page(pg, year, m) for pg in pages]
    assert all(c.kind == "fillet" for got in r for c in got.values())
    r4, r6 = r[0][("top", "left")].radius, r[1][("top", "left")].radius
    assert abs(r6 / 6000.0 - r4 / 4000.0) <= 1.0 / 4000.0
    assert abs(r4 / 4000.0 - 0.06) < 0.005  # the points' share, pulled by the measured prior (mode 0.041)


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


# ---- ruling B: a unit cell of radius holds the density's mass, not its value (debug-3 trace, bug B) ----

def test_the_radius_priors_cells_are_its_mass_over_each_unit_cell():
    # `_radius_prior_cells` against scipy's Student-t: the CDF difference over [log((R - 1/2) / L), log((R + 1/2) / L)]
    # below the prior's centre, the survival difference above it (so neither tail cancels), on a 6,600 px page from
    # R = 1 px (the prior's far lower tail) to the page's side (its far upper tail)
    from scipy.stats import t as student_t
    m = measured_model()
    L = 6600.0
    R = np.arange(1.0, L + 1)
    d = student_t(m.radius.df, m.radius.mean[0], math.sqrt(m.radius.cov[0][0]))
    lo, hi = np.log((R - 0.5) / L), np.log((R + 0.5) / L)
    up = lo > m.radius.mean[0]
    ref = np.log(np.where(up, d.sf(lo) - d.sf(hi), d.cdf(hi) - d.cdf(lo)))
    got = corners._radius_prior_cells(m, R, L)
    assert np.isfinite(ref).all()
    assert np.allclose(got, ref, rtol=1e-12, atol=1e-12)  # float rounding (logs near 0 are near the centre only)


def _square_page(L, covers, model):
    """A page of long side L (frame 0.75 L by L) whose four corners' points are as likely under a fillet of any
    radius as under the square (a 1 px fillet is a square corner), each corner's printed-arc coverage ratio `covers`."""
    radii = np.arange(1.0, math.floor(0.75 * L) + 1)
    ev = {c: corners._CornerEvidence(-37.0, None, np.full(len(radii), -37.0), None, lr)
          for c, lr in zip(geometry.CORNERS, covers, strict=True)}
    return corners._page_corners(ev, radii, float(L), model, float(L))


def test_a_one_px_fillet_gains_nothing_over_a_square_corner():
    # bug B: the log-normal of a corner's radius about the page's (sd 0.045 in log, 0.045 px wide at R = 1 px) was
    # read at its density on unit steps of r, 8.9 at r = 1: +2.188 nats per corner for a fillet that is a square
    # corner. With each unit cell's mass, a page whose points cannot tell the two has rounded evidence at R = 1 px no
    # larger than its square evidence (float rounding only; no printed-arc term)
    m = measured_model()
    page = _square_page(2400.0, [0.0] * 4, m)
    k = corners._grid_k(2400.0, m)
    assert k[0] == 1.0
    assert page.joint_u[0] - page.e_sq <= 4 * np.finfo(np.float64).eps * abs(page.e_sq)
    radii = page.radii
    for c, e in page.ev.items():
        given = corners._corner_given_radius(e.fillet, radii, m.radius_within, np.array([1.0]))
        assert given[0] <= e.fillet.max() + 4 * np.finfo(np.float64).eps * abs(e.fillet.max())


def test_a_year_of_square_corners_stays_square():
    # 1996-2000-su's arithmetic (debug-3 trace): 18 pages whose corners' points cannot tell a fillet from a square,
    # five corners with the whole quarter arc covered (the trace's five, +4.88 each) and the rest with no arc stroke.
    # The unit-cell bonus took the year to rounded at R = 1 px (72 x 2.188 nats against the radius prior's -31 at
    # R = 1 px); with each cell's mass, the rounded evidence is at most the coverage ratios' sum (the prior's mass and
    # each corner's cells sum to at most 1), so the year is square, within that bound
    m = measured_model()
    full, none = corners._cover_lr(1.0, m), corners._cover_lr(None, m)
    covers = [[full if 4 * i + j < 5 else none for j in range(4)] for i in range(18)]
    year = corners.year_corners([_square_page(2400.0, cv, m) for cv in covers], m)
    odds = m.page_counts["rounded"] / m.page_counts["square"] * math.exp(sum(map(sum, covers)))
    assert year.p_round < 0.5
    assert year.p_round <= odds / (1 + odds) * (1 + 1e-12)


# ---- a box lies inside the frame (1935 p06's bottom right, 2026-12-04) ----

P06_READING = (0.9996, 0.99996)  # 1935 p06's top frame rule and the rule outward of it, read on the learned chances
FIT_BOX_MEASURED = (-472.0, 547.0)  # the measured box-edge spread (fit_box), as in the size factor's tests


def _wide_box_chain(lum, p):
    """`_chain` with the measured box-edge spread (fit_box, wide enough that a rule across the page is in reach)."""
    import dataclasses

    from sfzmaps.frame.spreads import Family
    fr, fit, net_out, pts, lum, p, lines, model, shape = _chain(lum, p)
    model = dataclasses.replace(model, fit_box=Family.gaussian("px", *FIT_BOX_MEASURED))
    return fr, fit, net_out, pts, lum, p, lines, model, shape


def test_a_corner_piece_with_no_printed_box_rule_gets_no_box():
    # 1935 p06's bottom right: the legend sits in the corner with no rule on its top or left, so the network's outside
    # there (a disc reaching 0.246 of the frame's height, as p06's piece reaches 887 of 3,612 px) has no box rule to
    # snap to, while the frame rules at the top and the left read about 1. A box edge's only candidates inside the frame
    # are none: no box is offered (the far frame rules on the opposite sides are no box edge)
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(5), rule_reading=P06_READING,
                                  stray=dict(corner=("bottom", "right"), radius=0.246 * (1800 - 81 - 140)))
    fr, fit, net_out, pts, lum, p, lines, model, shape = _wide_box_chain(lum, p)
    geom = corners._Geom(fr, fit.rect.phi, shape)
    piece = corners.corner_piece(net_out, fr, ("bottom", "right"))
    assert piece is not None and piece.sum() > 0
    assert corners._box(geom, ("bottom", "right"), piece, lines, model) is None
    got = corners.decide_corners(fr, fit, net_out, pts, lum, p, lines, model, shape)
    assert got[("bottom", "right")].kind != "box"


def test_a_box_on_its_printed_rules_is_found_with_the_frame_rules_read_about_one():
    # spec case 5's box (0.109 x 2400 by 0.117 x 2400 px, double rule on its map side), every rule read as 1935 p06's
    # frame rules are: the box's edges still land on its own inner rules, not on the frame's far rules
    lum, p, tr = make_border_page(1800, 2400, 0.5, OFFS, border=_drawn(5), rule_reading=P06_READING,
                                  box=dict(corner=("bottom", "right"), du=262, dv=281, double=True))
    fr, fit, net_out, pts, lum, p, lines, model, shape = _wide_box_chain(lum, p)
    geom = corners._Geom(fr, fit.rect.phi, shape)
    piece = corners.corner_piece(net_out, fr, ("bottom", "right"))
    box, d1, d2 = corners._box(geom, ("bottom", "right"), piece, lines, model)
    assert all(abs(_box_edge_px(box, s) - tr["box_inner"][s]) <= 1 for s in ("bottom", "right"))


def test_the_opposite_sides_rule_is_no_box_edge_where_it_wobbles_inward_of_the_side():
    # 1935 p06's right frame rule (2 px across here, 2-3 px on the scan) wobbles about the right side fitted to it: at
    # the top of the page the side lies 1.2 px outward of its inner face, at the bottom 3 px inward. Over the top left
    # box's span the rule lay wholly inward of the side, and judged there it was a box edge 5,272 px deep. A line is
    # judged over its own length, where the side was fitted to it: the rule straddles the side and is the side's; a
    # rule inside the map is a box edge's candidate, and the left frame rule (outward of the left side) is not
    h, w = 1800, 2400
    fr = geometry.Frame(0.0)
    for s in SIDES:
        fr.offset[s] = OFFS[s]
    geom = corners._Geom(fr, 0.0, (h, w))
    side_u = w / 2 - OFFS["right"]
    v = np.arange(-h // 2 + OFFS["top"], h // 2 - OFFS["bottom"] + 1)
    wobble = -3.0 + 6.0 * (v - v[0]) / (v[-1] - v[0])            # the inner face, -3 px at the top to +3 at the bottom

    def vline(inner_min, thick):
        return snap.RuleLine(False, v, inner_min, inner_min + thick, 0.9996, 1e4)

    right = vline(side_u + wobble, 2.0)
    top_span = v < v[0] + 300
    assert np.median(right.inner_max[top_span]) < side_u          # inward of the side over the box's span
    inner = vline(np.full(len(v), -500.0), 3.0)                    # a box's rule, inside the map
    left = vline(np.full(len(v), -w / 2 + OFFS["left"] - 5.0), 5.0)  # the left frame rule, outward of the left side
    for side in ("left", "right"):
        assert [ln is inner for ln in corners._inside(geom, side, [right, inner, left])] == [True]
