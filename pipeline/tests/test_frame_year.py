"""The year's frame size (`year`): from every sheet's side candidates, the year's (W, H) posterior and each sheet's
P(shares) and chosen pair (design spec sections 2 and 3). Sheets are built directly as candidate lists (no images).

Numbers: the year's spreads are the training frames' (Task 1 report, "Measured values"): `year_size` 2 components
(w 0.6157 mean +0.75 sd 7.21; w 0.3843 mean -1.19 sd 162.20, px), `free_width` df 41 mean -0.1513 scale 0.1769,
`free_height` df 43 mean -0.2217 scale 0.1126 (log share of the page's side), `exception_share` 0.5 / 52, and the
network-off share under the coordinator's ruling 0.5 / 176. A candidate's score is `snap`'s rule or page-edge score
(edge share x coverage x the distance mixture) with no lines inward of it."""
import dataclasses
import math

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm, t

from sfzmaps.frame import snap, spreads, year
from synthetic_frame import measured_model

YEAR_SIZE = spreads.Family("px", (0.6157, 0.3843), (0.75, -1.19), (7.21, 162.20))
FREE_W = spreads.Predictive("log share", 41.0, (-0.1513,), ((0.1769 ** 2,),))
FREE_H = spreads.Predictive("log share", 43.0, (-0.2217,), ((0.1126 ** 2,),))
SIDE_OFF = 0.5 / 176  # the ruling's Jeffreys predictive on the real frames (~0.5 / 176 framed sides)
SIZE = 1000.0  # the year's frame width and height (px)
PAGE = (1250, 1160)  # (h, w): the frame's free share of the page about the measured means (0.80, 0.86)


def _model():
    return dataclasses.replace(measured_model(), side_off=SIDE_OFF, year_size=YEAR_SIZE, free_width=FREE_W,
                               free_height=FREE_H, exception_share=0.5 / 52)


def _score(model, kind, off, cov, extent):
    """`snap`'s score of a candidate the fitted side lies `off` px inward of, with no lines inward of it."""
    prior = math.log(model.edge_share) if kind == "page edge" else math.log1p(-model.edge_share) + math.log(cov)
    return prior + snap._distance(model.fit_side, off, model.side_off, extent)


def _cand(model, kind, inner, fitted, inward, extent, line=None, cov=1.0, score=None):
    off = inward * (fitted - inner)
    s = _score(model, kind, off, cov, extent) if score is None else score
    return snap.Candidate(kind, float(inner), line, cov if kind == "rule" else 1.0, float(off), float(s))


def _sheet(sid, width, height, page=PAGE, rules=True, model=None):
    """A sheet whose frame (`width` x `height`) is centred on its `page` (h, w), the network's edge on each frame rule:
    each side a rule (line 0) where `rules` is True (or names the side) and the page edge."""
    model = model or _model()
    h, w = page
    pos = {"left": (w - width) / 2, "right": (w + width) / 2, "top": (h - height) / 2, "bottom": (h + height) / 2}
    edge = {"left": 0.0, "right": float(w), "top": 0.0, "bottom": float(h)}
    cands = {}
    for s, p in pos.items():
        inward, extent = snap.INWARD[s], float(h if s in ("top", "bottom") else w)
        cs = []
        if rules is True or s in rules:
            cs.append(_cand(model, "rule", p, p, inward, extent, line=0))
        cs.append(_cand(model, "page edge", edge[s], p, inward, extent))
        cands[s] = cs
    return year.sheet_sides(sid, page, cands, None)


def _year_sheets(n=6, jitter=(0.0, 2.0, -2.0, 1.0, -1.0, 0.5)):
    return [_sheet(("y", f"p{k:02d}"), SIZE + jitter[k], SIZE - jitter[k]) for k in range(n)]


def _kinds(sy):
    return {s: (c.kind, c.position) for s, c in sy.sides.items()}


def test_all_sheets_share_the_same_frame():
    sheets = _year_sheets()
    y = year.infer_year(sheets, _model())
    assert abs(y.w - SIZE) < 3 and abs(y.h - SIZE) < 3
    assert 0 < y.w_sd < 7.21 and 0 < y.h_sd < 7.21
    for sh in sheets:
        sy = y.sheets[sh.sid]
        assert sy.shares > 0.5 and sy.sides is not None
        assert all(c.kind == "rule" for c in sy.sides.values())
        # each axis' chosen pair is the sheet's ruled pair
        assert sy.sides["right"].position - sy.sides["left"].position == pytest.approx(
            sh.cands["right"][0].inner - sh.cands["left"][0].inner)


def _spilled(model):
    """Sheet 6: a ruled pair 1001 px apart (left 150, right 1151) on a 1300 px wide page, and the page edges (1300
    apart) ahead of it by 19 nats over the pair (the trace's spilled network edge), 9.5 per side."""
    h, w = PAGE[0], 1300
    rule_s = _score(model, "rule", 0.0, 1.0, float(w)) - 30.0  # any rule score: the pair gap is what matters
    cands = {
        "left": [snap.Candidate("rule", 150.0, 0, 1.0, 0.0, rule_s),
                 snap.Candidate("page edge", 0.0, None, 1.0, 150.0, rule_s + 9.5)],
        "right": [snap.Candidate("rule", 1151.0, 0, 1.0, 0.0, rule_s),
                  snap.Candidate("page edge", 1300.0, None, 1.0, 149.0, rule_s + 9.5)],
    }
    tb = _sheet(("y", "p06"), SIZE, SIZE, page=(h, w), model=model).cands
    cands.update(top=tb["top"], bottom=tb["bottom"])
    return year.sheet_sides(("y", "p06"), (h, w), cands, None)


@pytest.mark.xfail(strict=True, reason=(
    "design conflict, for the coordinator (task-3 report): under spec section 2 a 19-nat lead cannot be overturned. "
    "With the measured year_size (38% at sd 162 px) the sheet shares but its censored page-edge pair keeps the "
    "lead (log sf(300) = -4.4 against log f(1) = -3.4; a mixed pair's log sf(150) = -2.7 beats the ruled pair even "
    "at equal scores); with the narrow component alone the sheet is an exception (largest lead overturned 5.5 nats)"))
def test_spilled_sheet_takes_the_years_pair():
    model = _model()
    sheets = _year_sheets(5) + [_spilled(model)]
    y = year.infer_year(sheets, model)
    sy = y.sheets[("y", "p06")]
    assert sy.shares > 0.5
    assert sy.sides["left"].kind == "rule" and sy.sides["right"].kind == "rule"
    assert sy.sides["right"].position - sy.sides["left"].position == 1001.0


def test_odd_sheet_is_an_exception():
    # sheet 6: a frame 1500 x 1500 (500 px off the year on both axes) on a page sized to the free shares
    model = _model()
    odd = _sheet(("y", "p06"), 1500.0, 1500.0, page=(1875, 1745), model=model)
    sheets = _year_sheets(5) + [odd]
    y = year.infer_year(sheets, model)
    assert y.sheets[("y", "p06")].shares < 0.5 and y.sheets[("y", "p06")].sides is None
    assert abs(y.w - SIZE) < 3 and abs(y.h - SIZE) < 3
    assert all(y.sheets[s.sid].shares > 0.5 for s in sheets[:5])


def test_censored_pairs_bound_from_below_only():
    # a sheet cut inside its frame on width: only the page edges, 950 px apart (the frame is at least 950 wide)
    model = _model()
    cut = _sheet(("y", "p06"), 950.0, SIZE, page=(PAGE[0], 950), rules=("top", "bottom"), model=model)
    assert cut.width.censored.all() and len(cut.width.d) == 1 and cut.width.d[0] == 950.0
    y = year.infer_year(_year_sheets(5) + [cut], model)
    assert abs(y.w - SIZE) < 3
    sy = y.sheets[("y", "p06")]
    assert sy.shares > 0.5 and sy.sides["left"].kind == "page edge" and sy.sides["right"].kind == "page edge"


def _own_choice(sh):
    """The per-page choice: each side's best candidate (`snap_edge`: the highest score, ties to the first)."""
    return {s: (cs[int(np.argmax([c.score for c in cs]))].kind, cs[int(np.argmax([c.score for c in cs]))].inner)
            for s, cs in sh.cands.items()}


def test_one_sheet_year_gives_its_own_choice():
    # a lone sheet whose own choice mixes a rule pair (width) and a page edge beating a rule (top), so a censored and
    # an uncensored pair are both chosen: with no other sheet the year says nothing about which pair is right
    model = _model()
    sh = _sheet(("z", "p01"), 1010.0, 990.0, model=model)
    top = [dataclasses.replace(sh.cands["top"][0], score=sh.cands["top"][1].score - 3.0), sh.cands["top"][1]]
    sh = year.sheet_sides(sh.sid, sh.shape, {**sh.cands, "top": top}, None)
    own = _own_choice(sh)
    assert own["top"][0] == "page edge" and own["left"][0] == "rule"
    y = year.infer_year([sh], model)
    sy = y.sheets[sh.sid]
    assert sy.sides is None or _kinds(sy) == own


def test_only_page_edges_on_an_axis_does_not_crash():
    # every sheet's height has only the page edges (the 1921-1935 scans cropped inside the frame)
    model = _model()
    sheets = [_sheet(("y", f"p{k:02d}"), SIZE + d, SIZE, page=(1000 + 3 * k, PAGE[1]), rules=("left", "right"),
                     model=model) for k, d in enumerate((0.0, 2.0, -2.0, 1.0, -1.0, 0.5))]
    y = year.infer_year(sheets, model)
    assert np.isfinite([y.w, y.h, y.w_sd, y.h_sd]).all()
    assert abs(y.w - SIZE) < 3 and 1000 <= y.h <= 1015
    for sh in sheets:
        sy = y.sheets[sh.sid]
        assert 0.0 <= sy.shares <= 1.0
        if sy.sides is not None:
            assert sy.sides["top"].kind == "page edge" and sy.sides["bottom"].kind == "page edge"
            assert sy.sides["left"].kind == "rule"


def test_grid_step_halving_changes_no_choice():
    model = _model()
    fixtures = [
        _year_sheets(),
        _year_sheets(5) + [_spilled(model)],
        _year_sheets(5) + [_sheet(("y", "p06"), 1500.0, 1500.0, page=(1875, 1745), model=model)],
        _year_sheets(5) + [_sheet(("y", "p06"), 950.0, SIZE, page=(PAGE[0], 950), rules=("top", "bottom"),
                                  model=model)],
    ]
    for sheets in fixtures:
        a = year.infer_year(sheets, model)
        b = year.infer_year(sheets, model, step=min(YEAR_SIZE.sds) / 4)
        for sh in sheets:
            sa, sb = a.sheets[sh.sid], b.sheets[sh.sid]
            assert (sa.sides is None) == (sb.sides is None)
            if sa.sides is not None:
                assert _kinds(sa) == _kinds(sb)


def test_family_and_predictive_logsf_match_scipy():
    x = np.linspace(-900.0, 900.0, 181)
    ref = logsumexp(np.stack([math.log(w) + norm.logsf(x, m, s) for w, m, s in
                              zip(YEAR_SIZE.weights, YEAR_SIZE.means, YEAR_SIZE.sds)]), axis=0)
    np.testing.assert_allclose(YEAR_SIZE.logsf(x), ref, rtol=1e-12, atol=1e-12)
    g = spreads.Family.gaussian("px", 2.0, 9.5)
    np.testing.assert_allclose(g.logsf(x), norm.logsf(x, 2.0, 9.5), rtol=1e-12, atol=1e-12)
    assert np.ndim(YEAR_SIZE.logsf(3.0)) == 0
    z = np.linspace(-1.5, 1.0, 51)
    np.testing.assert_allclose(FREE_W.logsf(z), t.logsf(z, 41.0, -0.1513, 0.1769), rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError):
        spreads.Predictive("log share", 3.0, (0.0, 0.0), ((1.0, 0.0), (0.0, 1.0))).logsf(np.zeros((2, 2)))


def test_windowed_and_pruned_sums_equal_the_plain_sums():
    # the computational shortcuts (a narrow component summed within its float64 reach, pairs scored in bound order)
    # give the plain sums: spacings 3000-7000 px, a grid at half the narrow sd, pair scores spread widely
    rng = np.random.default_rng(1)
    d = rng.uniform(3000, 7000, 3000)
    lw = rng.normal(-60, 25, 3000)
    grid = np.arange(2900.0, 7100.0, 3.6)
    plain = logsumexp(lw[:, None] + YEAR_SIZE.logpdf(d[:, None] - grid[None, :]), axis=0)
    np.testing.assert_allclose(year._lse_density(lw, d, grid, YEAR_SIZE, 1.0), plain, rtol=1e-12)
    m = -0.5 * ((grid - 5000.0) / 3.0) ** 2
    plain_t = logsumexp(m[None, :] + YEAR_SIZE.logpdf(d[:, None] - grid[None, :]), axis=1)
    np.testing.assert_allclose(year._lse_density(m, grid, d, YEAR_SIZE, -1.0), plain_t, rtol=1e-12)
    cens = rng.random(3000) < 0.05
    p = year.AxisPairs(d, lw, cens, np.arange(3000), np.arange(3000))
    full = lw + np.where(cens, logsumexp(m[None, :] + YEAR_SIZE.logsf(d[:, None] - grid[None, :]), axis=1),
                         plain_t)
    r = year._pair_given_year(p, grid, m, YEAR_SIZE)
    top = np.argsort(-full)[:2]
    assert list(np.argsort(-r)[:2]) == list(top)
    np.testing.assert_allclose(r[top], full[top], rtol=1e-12)
    assert logsumexp(r) == pytest.approx(logsumexp(full), rel=1e-14)
    assert np.isinf(r).sum() > 2000  # most pairs never needed their exact score
