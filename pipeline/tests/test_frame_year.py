"""The year's frame size (`year`): from every sheet's side candidates, the year's (k_w, k_h, W, H) posterior and each
sheet's P(shares) and chosen pair, and a sheet's own choice with no year (design spec sections 2 and 3). Sheets are
built directly as candidate lists (no images).

Numbers: the year's spreads are the training frames' (Task 1 report, "Measured values"): `year_size` 2 components
(w 0.6157 mean +0.75 sd 7.21; w 0.3843 mean -1.19 sd 162.20, px), `free_width` df 41 mean -0.1513 scale 0.1769,
`free_height` df 43 mean -0.2217 scale 0.1126 (log share of the page's side), `exception_share` 0.5 / 52, the
network-off share under the coordinator's ruling 0.5 / 176, and `overhang` df 9 mean 3.7994 scale 1.8013 (log px;
ruling C: the ten positive overhangs of the training labels, all 1948 sheets against its one ruled labelled sheet). A
candidate's score is `snap`'s rule or page-edge score (edge share x coverage x the distance mixture) with no lines
inward of it, or a side score the debug-2 leads table measured
(`.superpowers/sdd/2026-12-03-frame-year-level/debug-2-leads.md`) where a test says so."""
import dataclasses
import math
import warnings

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm, t

from sfzmaps.frame import measure, snap, spreads, year
from synthetic_frame import measured_model

YEAR_SIZE = spreads.Family("px", (0.6157, 0.3843), (0.75, -1.19), (7.21, 162.20))
FREE_W = spreads.Predictive("log share", 41.0, (-0.1513,), ((0.1769 ** 2,),))
FREE_H = spreads.Predictive("log share", 43.0, (-0.2217,), ((0.1126 ** 2,),))
OVERHANG = spreads.Predictive("log px", 9.0, (3.7994447140441316,), ((3.244549493755933,),))
SIDE_OFF = 0.5 / 176  # the ruling's Jeffreys predictive on the real frames (~0.5 / 176 framed sides)
SIZE = 1000.0  # the year's frame width and height (px)
PAGE = (1250, 1160)  # (h, w): the frame's free share of the page about the measured means (0.80, 0.86)
JITTER = (0.0, 5.0, -5.0, 2.5, -2.5, 1.0)  # a tight year's sheets: within +- 5 px (the debug-2 table's 6216 +- 5)


def _model():
    return dataclasses.replace(measured_model(), side_off=SIDE_OFF, year_size=YEAR_SIZE, free_width=FREE_W,
                               free_height=FREE_H, exception_share=0.5 / 52, overhang=OVERHANG)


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


def _year_sheets(n=6, jitter=(0.0, 2.0, -2.0, 1.0, -1.0, 0.5), size=(SIZE, SIZE), page=PAGE):
    return [_sheet(("y", f"p{k:02d}"), size[0] + jitter[k], size[1] - jitter[k], page=page) for k in range(n)]


def _kinds(sides):
    return {s: (c.kind, c.position) for s, c in sides.items()}


def _with(sh, **cands):
    """The sheet with some sides' candidates replaced."""
    return year.sheet_sides(sh.sid, sh.shape, {**sh.cands, **cands}, None)


def test_all_sheets_share_the_same_frame():
    sheets = _year_sheets()
    y = year.infer_year(sheets, _model())
    assert abs(y.w - SIZE) < 3 and abs(y.h - SIZE) < 3
    assert 0 < y.w_sd < 7.21 and 0 < y.h_sd < 7.21
    for sh in sheets:
        sy = y.sheets[sh.sid]
        assert sy.shares > 0.5
        assert all(c.kind == "rule" for c in sy.sides.values())
        # each axis' chosen pair is the sheet's ruled pair
        assert sy.sides["right"].position - sy.sides["left"].position == pytest.approx(
            sh.cands["right"][0].inner - sh.cands["left"][0].inner)


# 1948 sheet 1 (debug-2 leads): frame 4807 x 6216 px; the scan's dark outer edge scores best alone on top and bottom
H48, W48, PAGE48 = 6216.0, 4807.0, (7770, 5590)


def _year_1948(model):
    return [_sheet(("y", f"p{k:02d}"), W48 + j / 2, H48 + j, page=PAGE48, model=model) for k, j in enumerate(JITTER)]


def _spilled_1948(model):
    """Sheet 7 of a year sharing 6216 +- 5 px heights: its best height pair is two ruled lines 980 px over the year
    (the dark outer edge: top -10.80, bottom -11.82, measured), 8.89 nats ahead of its frame rules at 6216 px (top
    -15.72, bottom -15.79, measured); the page edges scored by `snap` with the network's edge on the outer lines."""
    h = float(PAGE48[0])
    sh = _sheet(("y", "p06"), W48, H48, page=PAGE48, model=model)
    top_f, bot_f = (h - H48) / 2, (h + H48) / 2
    top_o, bot_o = top_f - 490.0, bot_f + 490.0
    top = [snap.Candidate("rule", top_o, 0, 0.284, 0.0, -10.80),
           snap.Candidate("rule", top_f, 1, 0.935, -490.0, -15.72),
           _cand(model, "page edge", 0.0, top_o, 1, h)]
    bottom = [snap.Candidate("rule", bot_f, 2, 0.937, -490.0, -15.79),
              snap.Candidate("rule", bot_o, 3, 0.140, 0.0, -11.82),
              _cand(model, "page edge", h, bot_o, -1, h)]
    return _with(sh, top=top, bottom=bottom)


def test_spilled_sheet_takes_the_years_pair():
    model = _model()
    odd = _spilled_1948(model)
    own = year.own_choice(odd, model)
    assert own["top"].line == 0  # alone, the sheet takes the outer edge
    y = year.infer_year(_year_1948(model) + [odd], model)
    sy = y.sheets[odd.sid]
    assert sy.shares > 0.5
    assert sy.sides["top"].line == 1 and sy.sides["bottom"].line == 2
    assert sy.sides["bottom"].position - sy.sides["top"].position == H48


def test_censored_page_edges_just_over_a_tight_year_take_the_ruled_pair():
    # 1929 p10 (debug-2 leads): the page edges, 150 px over a tight year's 5280 px width, lead the frame rules by 3.4
    # nats (left rule -8.58, page edge -6.93; right rule -9.38, page edge -7.63)
    model = _model()
    page = (4480, 5600)
    sheets = _year_sheets(size=(5280.0, 3587.0), page=page, jitter=JITTER)
    sh = _sheet(("y", "p06"), 5280.0, 3587.0, page=(page[0], 5430), model=model)
    left = [snap.Candidate("rule", 75.0, 0, 0.999, -34.3, -8.58),
            snap.Candidate("page edge", 0.0, None, 1.0, 11.0, -6.93)]
    right = [snap.Candidate("rule", 5355.0, 1, 0.999, -60.5, -9.38),
             snap.Candidate("page edge", 5430.0, None, 1.0, 14.7, -7.63)]
    sh = _with(sh, left=left, right=right)
    assert sh.width.q.max() - sh.width.q[(sh.width.a == 0) & (sh.width.b == 0)][0] == pytest.approx(3.4)
    y = year.infer_year(sheets + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.shares > 0.5
    assert sy.sides["left"].kind == "rule" and sy.sides["right"].kind == "rule"
    assert abs(y.w - 5280.0) < 3


def _short_1948(model):
    """A 1948 sheet (ruling C's Bug A, 1948/1): the top page edge and a stray rule 462 px below it make a censored pair
    4.6 nats ahead of the frame rules 6216 apart (scores chosen so; the page edge with the frame's bottom rule is
    ahead too, but longer than the year)."""
    h = float(PAGE48[0])
    sh = _sheet(("y", "p06"), W48, H48, page=PAGE48, model=model)
    top_f, bot_f = (h - H48) / 2, (h + H48) / 2
    top = [snap.Candidate("rule", top_f, 1, 0.935, 0.0, -15.0), snap.Candidate("page edge", 0.0, None, 1.0, 0.0, -12.4)]
    bottom = [snap.Candidate("rule", bot_f, 2, 0.937, 0.0, -12.0), snap.Candidate("rule", 462.0, 3, 0.3, 0.0, -10.0)]
    return _with(sh, top=top, bottom=bottom)


def test_a_short_page_edge_pair_does_not_take_the_year():
    # under a survival a page-edge pair 462 px apart bounded a 6216 px frame at almost no cost and won by its score;
    # under the overhang it must explain 5754 px cut off by the page edge, against the frame rules at the year's size
    model = _model()
    sh = _short_1948(model)
    p = sh.height
    short = p.q[np.isclose(p.d, 462.0)][0]
    right = p.q[np.isclose(p.d, H48) & ~p.censored][0]
    assert short - right == pytest.approx(4.6)
    y = year.infer_year(_year_1948(model) + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.shares > 0.5
    assert sy.sides["top"].line == 1 and sy.sides["bottom"].line == 2
    assert abs(y.h - H48) < 3


def test_a_cropped_sheet_shares_and_keeps_its_page_edge():
    # the page cuts 45 px off the left of a 1000 px frame (about the measured overhang's median, 45 px): the page edge
    # with the right rule shares the year and keeps the page edge; both page edges (1055 apart) are longer than the
    # year, no overhang
    model = _model()
    w = 1055.0
    sh = _sheet(("y", "p06"), SIZE, SIZE, page=(PAGE[0], int(w)), model=model)
    sh = _with(sh, left=[_cand(model, "page edge", 0.0, 0.0, 1, w)],
               right=[_cand(model, "rule", 955.0, 955.0, -1, w, line=0), _cand(model, "page edge", w, 955.0, -1, w)])
    y = year.infer_year(_year_sheets(5) + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.shares > 0.5
    assert sy.sides["left"].kind == "page edge" and sy.sides["right"].kind == "rule"
    assert sy.sides["right"].position == 955.0
    assert abs(y.w - SIZE) < 3


def test_a_sheet_wider_than_a_tight_year_is_an_exception():
    # 1929 p10-like: a frame 531 px wider than a tight year's 5280; its page edges, 606 px over the year, would need
    # an overhang of -606 px, which no overhang is: the sheet is an exception and takes its own choice
    model = _model()
    page = (4480, 5600)
    sheets = _year_sheets(size=(5280.0, 3587.0), page=page, jitter=JITTER)
    sh = _sheet(("y", "p06"), 5811.0, 3587.0, page=(page[0], 5886), model=model)
    assert sh.width.d[sh.width.censored].max() - 5280.0 == pytest.approx(606.0)
    y = year.infer_year(sheets + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.shares < 0.5
    assert sy.sides == year.own_choice(sh, model)
    assert abs(y.w - 5280.0) < 3


def _odd(model):
    # the brief's case: a frame 1300 x 1300 (no pair within 300 px of the year's 1000 on either axis) on a page sized
    # to the free shares
    return _sheet(("y", "p06"), 1300.0, 1300.0, page=(1625, 1512), model=model)


def test_odd_sheet_is_an_exception():
    model = _model()
    odd = _odd(model)
    sheets = _year_sheets(5) + [odd]
    y = year.infer_year(sheets, model)
    assert y.sheets[odd.sid].shares < 0.5
    assert y.sheets[odd.sid].sides == year.own_choice(odd, model)
    assert abs(y.w - SIZE) < 3 and abs(y.h - SIZE) < 3
    assert all(y.sheets[s.sid].shares > 0.5 for s in sheets[:5])


def test_censored_pairs_bound_from_below_only():
    # a sheet cut inside its frame on width: only the page edges, 950 px apart (the frame is at least 950 wide)
    model = _model()
    cut = _sheet(("y", "p06"), 950.0, SIZE, page=(PAGE[0], 950), rules=("top", "bottom"), model=model)
    assert cut.width.censored.all() and len(cut.width.d) == 1 and cut.width.d[0] == 950.0
    y = year.infer_year(_year_sheets(5) + [cut], model)
    assert abs(y.w - SIZE) < 3
    sy = y.sheets[cut.sid]
    assert sy.shares > 0.5 and sy.sides["left"].kind == "page edge" and sy.sides["right"].kind == "page edge"


def test_a_page_edge_only_axis_with_no_free_size_shares():
    # the review's case: with no free predictive on the width no exception is possible (x = -inf), and the cut sheet's
    # width terms are impossible wherever W <= 950: its leave-one-out takes those terms out without -inf - -inf, and
    # it shares (P(shares) 1: the exception branch is impossible), with no float warning
    model = dataclasses.replace(_model(), free_width=None)
    cut = _sheet(("y", "p06"), 950.0, SIZE, page=(PAGE[0], 950), rules=("top", "bottom"), model=model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = year.infer_year(_year_sheets(5) + [cut], model)
    assert y.sheets[cut.sid].shares == 1.0
    assert y.sheets[cut.sid].sides["left"].kind == y.sheets[cut.sid].sides["right"].kind == "page edge"
    assert abs(y.w - SIZE) < 3


def _cells_of(model, ds, page):
    return year._axis_cells([np.asarray(ds, float)], model.year_size, model.free_width, model.overhang, page,
                            min(model.year_size.sds) / 2, 0.0)


def test_the_mode_is_read_above_the_lattice_and_raised_in_the_tail_cell():
    # a posterior uniform per px but for one cell pair: the mode is that cell's point, also in the log-even cells
    # above the lattice (never the lattice's top cell), and a mode in the lower tail cell (no position) raises
    model = _model()
    cw, ch = _cells_of(model, [900.0, 1000.0], PAGE[1]), _cells_of(model, [900.0, 1000.0], PAGE[1])
    assert cw.lattice.stop < len(cw.pts)  # log-even cells above the lattice
    flat = np.log(np.diff(cw.edges))[:, None] + np.log(np.diff(ch.edges))[None, :]
    up = cw.lattice.stop + 2
    bump = flat.copy()
    bump[up, 40] += 5.0
    w, h, _, _ = year._mode_sd(bump, cw, ch)
    assert (w, h) == (cw.pts[up], ch.pts[40]) and w > cw.hi[cw.lattice.stop - 1]
    bump = flat.copy()
    bump[0, 40] += 50.0
    with pytest.raises(ValueError, match="below the lattice"):
        year._mode_sd(bump, cw, ch)


def test_one_sheet_year_gives_its_own_choice():
    # a lone sheet whose sides mix a ruled pair (width) and a pair with a page edge (top beats its rule by 3): with no
    # other sheet the year says nothing, so it takes `own_choice`, at the prior P(shares) = 1 - e
    model = _model()
    sh = _sheet(("z", "p01"), 1010.0, 990.0, model=model)
    sh = _with(sh, top=[dataclasses.replace(sh.cands["top"][0], score=sh.cands["top"][1].score - 3.0),
                        sh.cands["top"][1]])
    y = year.infer_year([sh], model)
    sy = y.sheets[sh.sid]
    assert sy.shares == pytest.approx(1 - model.exception_share)
    assert sy.sides == year.own_choice(sh, model)


def test_own_choice_never_takes_a_crossed_pair():
    # the network's left edge spilled to 300 px: the frame rule at 80 (coverage 0.9) and a rule on the far side at
    # 1100 (coverage 1) both sit at the network-off floor, so the far rule scores best on the left side alone
    model = _model()
    w = float(PAGE[1])
    sh = _sheet(("z", "p01"), SIZE, SIZE, model=model)
    left = [_cand(model, "rule", 80.0, 300.0, 1, w, line=0, cov=0.9),
            _cand(model, "rule", 1100.0, 300.0, 1, w, line=1, cov=1.0),
            _cand(model, "page edge", 0.0, 300.0, 1, w)]
    right = [_cand(model, "rule", 1080.0, 1080.0, -1, w, line=2),
             _cand(model, "page edge", w, 1080.0, -1, w)]
    sh = _with(sh, left=left, right=right)
    assert int(np.argmax([c.score for c in left])) == 1  # alone, the left side takes the far rule
    own = year.own_choice(sh, model)
    assert own["left"].position != 1100.0
    assert own["right"].position - own["left"].position > 0
    assert set(own) == {"top", "bottom", "left", "right"}


def test_own_choice_weighs_page_edges_and_rules_alike():
    # a full ruled pair and the page edges at equal per-side scores: alone, every pair is weighed by the free size's
    # density at its spacing (ruling R4), so the ruled frame, at the measured usual share of its page, wins; under
    # g's survival the censored page-edge pair would win by units alone
    model = _model()
    sh = _sheet(("z", "p01"), SIZE, SIZE, model=model)
    sh = _with(sh, **{s: [dataclasses.replace(c, score=-8.0) for c in cs] for s, cs in sh.cands.items()})
    own = year.own_choice(sh, model)
    assert all(c.kind == "rule" for c in own.values())
    assert year.infer_year([sh], model).sheets[sh.sid].sides == own


def test_no_free_size_means_no_exception():
    # with no free predictive on an axis no exception is possible: even the odd sheet shares, and its own choice
    # weighs its pairs by their scores alone on that axis
    model = dataclasses.replace(_model(), free_width=None)
    odd = _odd(model)
    y = year.infer_year(_year_sheets(5) + [odd], model)
    assert y.sheets[odd.sid].shares == 1.0
    own = year.own_choice(odd, model)
    k = int(np.argmax(odd.width.q))
    assert own["left"].position == odd.cands["left"][odd.width.a[k]].inner
    assert own["right"].position == odd.cands["right"][odd.width.b[k]].inner


def test_no_year_size_means_every_sheet_takes_its_own_choice():
    model = dataclasses.replace(_model(), year_size=None)
    sheets = _year_sheets()
    y = year.infer_year(sheets, model)
    assert np.isnan([y.w, y.h, y.w_sd, y.h_sd]).all()
    for sh in sheets:
        assert y.sheets[sh.sid].shares == 0.0 and y.sheets[sh.sid].sides == year.own_choice(sh, model)


def test_only_page_edges_on_an_axis_does_not_crash():
    # every sheet's height has only the page edges (the 1921-1935 scans cropped inside the frame)
    model = _model()
    sheets = [_sheet(("y", f"p{k:02d}"), SIZE + d, SIZE, page=(1000 + 3 * k, PAGE[1]), rules=("left", "right"),
                     model=model) for k, d in enumerate((0.0, 2.0, -2.0, 1.0, -1.0, 0.5))]
    y = year.infer_year(sheets, model)
    assert np.isfinite([y.w, y.h, y.w_sd]).all() and abs(y.w - SIZE) < 3 and not y.w_lower_only
    # the height is bounded from below only: flagged, the largest sharing cut, no sd
    assert y.h_lower_only and np.isnan(y.h_sd)
    cuts = [sy.sides["bottom"].position - sy.sides["top"].position for sy in y.sheets.values() if sy.shares > 0.5]
    assert cuts and y.h == max(cuts)
    for sh in sheets:
        sy = y.sheets[sh.sid]
        assert 0.0 <= sy.shares <= 1.0
        assert sy.sides["top"].kind == "page edge" and sy.sides["bottom"].kind == "page edge"
        assert sy.sides["left"].kind == "rule"


def test_padding_the_grid_moves_nothing():
    # the grid's range is computational: padding it (2,000 or 8,000 px past f's reach) moves no P(shares), no mode,
    # no choice; a two-sheet year (its prior matters most), the odd-sheet year and a page-edge-only height
    model = _model()
    fixtures = [
        _year_sheets(2),
        _year_sheets(5) + [_odd(model)],
        [_sheet(("y", f"p{k:02d}"), SIZE + d, SIZE, page=(1000 + 3 * k, PAGE[1]), rules=("left", "right"),
                model=model) for k, d in enumerate((0.0, 2.0, -2.0))],
    ]
    for sheets in fixtures:
        a = year.infer_year(sheets, model)
        for pad in (2000.0, 8000.0):
            b = year.infer_year(sheets, model, pad=pad)
            assert (b.w, b.h, b.w_lower_only, b.h_lower_only) == (a.w, a.h, a.w_lower_only, a.h_lower_only)
            for sh in sheets:
                assert b.sheets[sh.sid].shares == pytest.approx(a.sheets[sh.sid].shares, rel=1e-9, abs=1e-12)
                assert _kinds(b.sheets[sh.sid].sides) == _kinds(a.sheets[sh.sid].sides)


SMALL = spreads.Family("px", (0.6, 0.4), (0.0, 0.0), (2.0, 20.0))  # a small-scale spread, so a plain grid is cheap


def _small_year(model):
    """Four sheets on ~120 px pages: two ruled at 100 +- 1, one cut inside its frame on width (page edges 98 apart,
    censored) and one 8 px off on both axes (P(shares) between 0 and 1: under the overhang a page-edge pair longer
    than the year is no share evidence, so 20 px off, as before ruling C, is a plain exception)."""
    return [_sheet(("s", "p0"), 100.0, 100.0, page=(125, 116), model=model),
            _sheet(("s", "p1"), 101.0, 99.0, page=(125, 116), model=model),
            _sheet(("s", "p2"), 98.0, 100.0, page=(125, 98), rules=("top", "bottom"), model=model),
            _sheet(("s", "p3"), 108.0, 108.0, page=(135, 124), model=model)]


def _tmass(za, zb, df):
    """P(za < T < zb) of a Student-t, from the nearer tail (scipy.stats)."""
    return np.where(za > 0, t.sf(za, df) - t.sf(zb, df), t.cdf(zb, df) - t.cdf(za, df))


# a mixture overhang (`Family` on log px, the form the year model's posterior predictive takes): three normals on
# log o about the measured Student-t's centre and scale (illustrative: the tests check the arithmetic of the form)
OVERHANG_MIX = spreads.Family("log px", (0.5, 0.3, 0.2), (3.8, 4.4, 3.0), (1.2, 0.9, 1.9))


def _h_parts(hp):
    """h as (weight, mean, scale, df) parts on u = log o: the Student-t one part, the mixture one per normal (df
    None)."""
    if isinstance(hp, spreads.Predictive):
        return [(1.0, hp.mean[0], math.sqrt(hp.cov[0][0]), hp.df)]
    return [(w, m, s, None) for w, m, s in zip(hp.weights, hp.means, hp.sds)]


def _hbar(d, lo, hi, hp):
    """h's mass over the overhangs o = W - d of each cell [lo, hi] of W (o > 0 only), over the cell's width:
    (len(d), cells)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = lo[None, :] - d[:, None], hi[None, :] - d[:, None]
        mass = 0.0
        for w, mu, sc, df in _h_parts(hp):
            za = np.where(a > 0, (np.log(np.maximum(a, 1e-300)) - mu) / sc, -np.inf)
            zb = np.where(b > 0, (np.log(np.maximum(b, 1e-300)) - mu) / sc, -np.inf)
            part = (_tmass(za, zb, df) if df is not None
                    else np.where(za > 0, norm.sf(za) - norm.sf(zb), norm.cdf(zb) - norm.cdf(za)))
            mass = mass + w * part
        return np.log(np.where(b > 0, mass, 0.0)) - np.log(hi - lo)[None, :]


def _plain_conv(x, m, s, hp):
    """log (f * h)(x) = log of the integral over o > 0 of h(o) N(o - x; m, s), by a plain sum over u = log o
    (h(o) do = t(u) du, or the mixture's density on u) on a fine grid; x any shape."""
    parts = _h_parts(hp)
    lo_u = min(mu - 40 * sc for _, mu, sc, _ in parts)
    u = np.arange(lo_u, math.log(max(float(np.max(x)) + m + 12 * s, 1.0)) + 1e-3, 2e-4)
    lt = logsumexp([math.log(w) + (t.logpdf(u, df, mu, sc) if df is not None else norm.logpdf(u, mu, sc))
                    for w, mu, sc, df in parts], axis=0) + math.log(2e-4)
    xs, inv = np.unique(np.asarray(x, float), return_inverse=True)
    out = np.empty(len(xs))
    for i0 in range(0, len(xs), 64):
        xb = xs[i0:i0 + 64, None]
        out[i0:i0 + 64] = logsumexp(lt[None, :] + norm.logpdf(np.exp(u)[None, :] - xb, m, s), axis=1)
    return out[inv].reshape(np.shape(x))


def _plain_shares(sheets, model):
    """P(shares) of each sheet from the module's formulas by plain scipy sums on 1 px cells centred on whole px,
    5-1000 px (the prior's mass beyond is under 1e-15): the prior and the free size g as each cell's mass, f at the
    cell's point, h as its mean density over the cell."""
    fam, e, hp = model.year_size, model.exception_share, model.overhang
    grid = np.arange(5.0, 1001.0, 1.0)
    lo, hi = grid - 0.5, grid + 0.5
    pw, ph = np.median([s.shape[1] for s in sheets]), np.median([s.shape[0] for s in sheets])

    def gmass(free, page):
        sc = math.sqrt(free.cov[0][0])
        return np.log(_tmass((np.log(lo / page) - free.mean[0]) / sc, (np.log(hi / page) - free.mean[0]) / sc,
                             free.df))

    def share(p):  # (k, grid)
        rows = []
        for m, s in zip(fam.means, fam.sds):
            ruled = logsumexp(p.q[~p.censored][:, None]
                              + norm.logpdf(p.d[~p.censored][:, None] - grid[None, :], m, s), axis=0)
            if p.censored.any():
                x = grid[None, :] - p.d[p.censored][:, None]
                cens = logsumexp(p.q[p.censored][:, None] + _plain_conv(x, m, s, hp), axis=0)
                ruled = np.logaddexp(ruled, cens)
            rows.append(ruled)
        return np.array(rows)

    def free(p, page, f):
        sc = math.sqrt(f.cov[0][0])
        dens = t.logpdf(np.log(p.d / page), f.df, f.mean[0], sc) - np.log(p.d)
        conv = logsumexp(gmass(f, page)[None, :] + _hbar(p.d, lo, hi, hp), axis=1)
        return logsumexp(p.q + np.where(p.censored, conv, dens))

    terms = [(share(s.width), share(s.height),
              math.log(e) + free(s.width, s.shape[1], model.free_width) + free(s.height, s.shape[0], model.free_height))
             for s in sheets]
    lpi = np.log(fam.weights)
    T = [np.array([[np.logaddexp(math.log1p(-e) + a[kw][:, None] + b[kh][None, :], x) for kh in range(2)]
                   for kw in range(2)]) for a, b, x in terms]
    lp = (lpi[:, None, None, None] + lpi[None, :, None, None] + gmass(model.free_width, pw)[:, None]
          + gmass(model.free_height, ph)[None, :] + sum(T))
    out = []
    for (a, b, x), Ts in zip(terms, T):
        loo = lp - Ts
        s1 = math.log1p(-e) + logsumexp(a[:, None, :, None] + b[None, :, None, :] + loo) - logsumexp(loo)
        out.append(float(np.exp(s1 - np.logaddexp(s1, x))))
    return out


def test_shares_match_a_plain_computation(monkeypatch):
    model = dataclasses.replace(_model(), year_size=SMALL)
    sheets = _small_year(model)
    plain = _plain_shares(sheets, model)
    assert 0.01 < plain[3] < 0.99  # the off sheet is a real question
    # the censored pair's (f_k * h) is a table (ruling D), first order in its step: measured 4.1e-5 off the plain sum
    # at the default step, 1.1e-5 at a quarter of it; the rest of the sums are exact
    y = year.infer_year(sheets, model)
    got = np.array([y.sheets[s.sid].shares for s in sheets])
    np.testing.assert_allclose(got, plain, atol=1e-4)
    fine = year.infer_year(sheets, model, conv_fine=4.0)
    got4 = np.array([fine.sheets[s.sid].shares for s in sheets])
    assert np.abs(got4 - plain).max() < np.abs(got - plain).max() / 2  # converging on the plain sum
    monkeypatch.setattr(year, "_TINY_SUM", math.inf)  # every leave-one-out sum redone in logs
    y = year.infer_year(sheets, model)
    np.testing.assert_allclose([y.sheets[s.sid].shares for s in sheets], got, rtol=1e-10)


def test_shares_match_a_plain_computation_with_a_mixture_overhang():
    # the overhang as a mixture of normals on log o (the year model's posterior predictive form): the same sums
    model = dataclasses.replace(_model(), year_size=SMALL, overhang=OVERHANG_MIX)
    sheets = _small_year(model)
    plain = _plain_shares(sheets, model)
    assert 0.01 < plain[3] < 0.99
    y = year.infer_year(sheets, model)
    np.testing.assert_allclose([y.sheets[s.sid].shares for s in sheets], plain, atol=1e-4)


def test_the_mixture_overhangs_cell_masses_are_exact_in_both_tails():
    # h's mass over spans of o, from 1e-40 px to 1e45 px (beyond float64's range of a plain tail at both ends),
    # against plain normal distribution differences summed over the components where those are in range; spans at
    # o <= 0 hold nothing
    o = np.r_[-5.0, 0.0, np.geomspace(1e-40, 1e45, 600)]
    got = year._h_log_mass(OVERHANG_MIX, o)
    lo = np.log(np.maximum(o, 1e-300))
    want = np.zeros(len(o) - 1)
    for w, m, s in zip(OVERHANG_MIX.weights, OVERHANG_MIX.means, OVERHANG_MIX.sds):
        za, zb = (lo[:-1] - m) / s, (lo[1:] - m) / s
        want += w * np.where(za > 0, norm.sf(za) - norm.sf(zb), norm.cdf(zb) - norm.cdf(za))
    with np.errstate(divide="ignore"):
        want = np.where(o[1:] > 0, np.log(want), -np.inf)
    assert np.isneginf(got[0]) and np.isneginf(want[0])
    assert np.isfinite(got[1:]).all()  # every span of o > 0 holds mass, in logs, never rounded to 0
    fin = np.isfinite(want) & (want > -700)
    np.testing.assert_allclose(got[fin], want[fin], rtol=1e-12, atol=1e-9)
    assert got[1] < -745 and got[-1] < -745  # beyond float64's range of a plain tail at both ends
    # a Student-t overhang goes through the same helper unchanged
    z = np.full(len(o), -np.inf)
    z[o > 0] = (np.log(o[o > 0]) - OVERHANG.mean[0]) / math.sqrt(OVERHANG.cov[0][0])
    assert np.array_equal(year._h_log_mass(OVERHANG, o), year._log_cell_mass(z, OVERHANG.df))


def test_own_choice_without_a_valid_pair_takes_the_page_edges():
    # every width pair crosses or is impossible: the axis takes its page edges, never each side's best alone
    model = _model()
    sh = _sheet(("z", "p01"), SIZE, SIZE, model=model)
    left = [snap.Candidate("rule", 900.0, 0, 1.0, 0.0, -3.0),
            snap.Candidate("page edge", 0.0, None, 1.0, 0.0, -math.inf)]
    right = [snap.Candidate("rule", 100.0, 1, 1.0, 0.0, -3.0),
             snap.Candidate("page edge", float(PAGE[1]), None, 1.0, 0.0, -math.inf)]
    sh = _with(sh, left=left, right=right)
    assert len(sh.width.d) == 0
    own = year.own_choice(sh, model)
    assert own["left"].kind == own["right"].kind == "page edge" and own["left"].certainty == 1.0


def test_grid_step_halving_changes_no_choice():
    # the cell-mass rule (ruling C): halving the lattice step refines every cell and moves no choice, and P(shares)
    # by under 1e-6 (measured: at most 1.1e-7, on the page-edge-only width; halving again moves it under 1e-8 more)
    model = _model()
    fixtures = [
        _year_sheets(),
        _year_1948(model) + [_spilled_1948(model)],
        _year_1948(model) + [_short_1948(model)],
        _year_sheets(5) + [_odd(model)],
        _year_sheets(5) + [_sheet(("y", "p06"), 950.0, SIZE, page=(PAGE[0], 950), rules=("top", "bottom"),
                                  model=model)],
    ]
    for sheets in fixtures:
        a = year.infer_year(sheets, model)
        b = year.infer_year(sheets, model, step=min(YEAR_SIZE.sds) / 4)
        for sh in sheets:
            sa, sb = a.sheets[sh.sid], b.sheets[sh.sid]
            assert (sa.shares > 0.5) == (sb.shares > 0.5)
            assert sb.shares == pytest.approx(sa.shares, abs=1e-6)
            assert _kinds(sa.sides) == _kinds(sb.sides)


def test_component_sums_and_pruned_pair_scores_equal_the_plain_sums():
    # the computational forms (lines in W about each block, pairs scored in bound order) give the plain sums:
    # spacings 3000-7000 px, a grid at half the narrow sd, pair scores spread widely
    rng = np.random.default_rng(1)
    d = rng.uniform(3000, 7000, 3000)
    lw = rng.normal(-60, 25, 3000)
    grid = np.arange(2900.0, 7100.0, 3.6)
    for m, s in zip(YEAR_SIZE.means, YEAR_SIZE.sds):
        plain = logsumexp(lw[:, None] + norm.logpdf(d[:, None] - grid[None, :], m, s), axis=0)
        np.testing.assert_allclose(year._lse_gauss(lw, d, grid, m, s, 1.0), plain, rtol=1e-12, atol=1e-10)
    mk = np.stack([-0.5 * ((grid - 5000.0) / 3.0) ** 2, -0.5 * ((grid - 5200.0) / 50.0) ** 2 - 4.0])
    cens = rng.random(3000) < 0.05
    lo, hi = grid - 1.8, grid + 1.8
    dens = logsumexp(np.stack([logsumexp(mk[k][None, :] + norm.logpdf(d[:, None] - grid[None, :], m, s), axis=1)
                               for k, (m, s) in enumerate(zip(YEAR_SIZE.means, YEAR_SIZE.sds))]), axis=0)
    conv = year._conv_table(YEAR_SIZE, OVERHANG, float(grid.min() - d.max()), float(grid.max() - d.min()))
    over = logsumexp(np.stack([logsumexp(mk[k][None, :] + conv(k, grid[None, :] - d[:, None]), axis=1)
                               for k in range(2)]), axis=0)
    full = lw + np.where(cens, over, dens)
    p = year.AxisPairs(d, lw, cens, np.arange(3000), np.arange(3000))
    cells = year._Cells(grid, np.r_[lo, hi[-1]], np.zeros(len(grid)), slice(0, len(grid)))
    r = year._pair_given_year(p, cells, mk, YEAR_SIZE, conv)
    top = np.argsort(-full)[:2]
    assert list(np.argsort(-r)[:2]) == list(top)
    np.testing.assert_allclose(r[top], full[top], rtol=1e-12)
    assert logsumexp(r) == pytest.approx(logsumexp(full), rel=1e-14)
    assert np.isinf(r).sum() > 2000  # most pairs never needed their exact score


def test_the_convolution_table_matches_a_plain_integral_and_converges():
    # (f_k * h)(x), x = W - d, on both measured components, from a sheet 1500 px wider than its year to one cut 3000
    # px inside it: the table (interpolated) against a plain sum over log o, and against itself at half the steps
    x = np.r_[np.linspace(-1500.0, 3000.0, 451), -400.0, -0.5, 0.0, 0.5, 45.0]
    conv = year._conv_table(YEAR_SIZE, OVERHANG, -1600.0, 3100.0)
    fine = year._conv_table(YEAR_SIZE, OVERHANG, -1600.0, 3100.0, fine=2.0)
    for k, (m, s) in enumerate(zip(YEAR_SIZE.means, YEAR_SIZE.sds)):
        got = conv(k, x)
        assert np.isfinite(got).all()  # nothing is impossible: a cropped sheet may be wider than its year
        plain = _plain_conv(x, m, s, OVERHANG)
        # measured: at most 0.019 nats off the plain integral (the narrow component, where a cell of o is wider than
        # its sd), and the table at half its steps closer still
        np.testing.assert_allclose(got, plain, atol=0.03)
        assert np.abs(fine(k, x) - plain).max() < np.abs(got - plain).max()
        assert conv.peak[k] <= -math.log(s) - 0.5 * math.log(2 * math.pi) + 1e-9  # at most f_k's peak


def test_the_convolution_table_with_a_mixture_overhang_matches_a_plain_integral():
    # (f_k * h)(x) with h a mixture of normals on log o: the table against a plain sum over log o, and converging
    x = np.r_[np.linspace(-1500.0, 3000.0, 451), -400.0, -0.5, 0.0, 0.5, 45.0]
    conv = year._conv_table(YEAR_SIZE, OVERHANG_MIX, -1600.0, 3100.0)
    fine = year._conv_table(YEAR_SIZE, OVERHANG_MIX, -1600.0, 3100.0, fine=2.0)
    for k, (m, s) in enumerate(zip(YEAR_SIZE.means, YEAR_SIZE.sds)):
        got = conv(k, x)
        assert np.isfinite(got).all()
        plain = _plain_conv(x, m, s, OVERHANG_MIX)
        np.testing.assert_allclose(got, plain, atol=0.03)
        assert np.abs(fine(k, x) - plain).max() < np.abs(got - plain).max()
        assert conv.peak[k] <= -math.log(s) - 0.5 * math.log(2 * math.pi) + 1e-9


def test_a_cropped_sheet_wider_than_a_loose_year_keeps_its_frame():
    # 1935 p02: the scan cuts the frame's left side off (left: the page edge) and its right frame rule is 17 px in
    # from the page's right edge, about 400 px wider than its year; a rule inside the map (the Marina's edge, 392 px
    # inward) would fit the year's width. The year's widths vary as 1929's do (ruled frames 4639-5373 px; heights
    # within 20 px). Before ruling D the frame rule was impossible (an overhang of -400 px) and the inner rule won.
    model = _model()
    page = (4140, 5400)
    widths = (4707.0, 4863.0, 4752.0, 4811.0, 4841.0, 4639.0, 4641.0, 5373.0, 5272.0)
    sheets = [_sheet(("y", f"p{k:02d}"), w, 3590.0 + (k % 3) * 4 - 4, page=page, model=model)
              for k, w in enumerate(widths)]
    sh = _sheet(("y", "p20"), 5383.0, 3590.0, page=page, model=model)
    w = float(page[1])
    sh = _with(sh, left=[_cand(model, "page edge", 0.0, 0.0, 1, w)],
               right=[_cand(model, "rule", 5383.0, 5383.0, -1, w, line=0),
                      _cand(model, "rule", 4991.0, 5383.0, -1, w, line=5),
                      _cand(model, "page edge", w, 5383.0, -1, w)])
    y = year.infer_year(sheets + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.shares > 0.5
    assert sy.sides["left"].kind == "page edge"
    assert sy.sides["right"].kind == "rule" and sy.sides["right"].position == 5383.0


def test_the_convolution_table_survives_a_heavy_tailed_overhang():
    # a dev fold's overhang (df 7, scale 1.92: fold 1's model): h's eps lower tail lies below float64's range, and the
    # table must still be finite everywhere
    hp = spreads.Predictive("log px", 7.0, (3.871809537023653,), ((3.6873179090630983,),))
    conv = year._conv_table(YEAR_SIZE, hp, -2000.0, 6000.0)
    assert all(np.isfinite(t).all() for t in conv.logl)


# ------------------------------------------------------------------- the overhang on fixed cells of o (OverhangTable)

def test_a_table_overhangs_spans_are_its_cells_split_evenly():
    # spans at the table's edges are its cells' masses, and runs of whole cells their sums in logs (two cells far
    # below float64's range of a plain sum, between larger ones); a span inside the first cell takes its share in o,
    # inside another its share in log o; o <= 0 and o past the last edge (the mass beyond the page) hold nothing
    lm = (-2.0, -1000.0, -1000.5, -0.7, -1.5)
    tab = spreads.OverhangTable((0.0, 1.0, 2.0, 4.0, 8.0, 64.0), lm, -3.0)
    got = year._h_log_mass(tab, np.array([-1.0, 0.0, 1.0, 2.0, 4.0, 8.0, 64.0, 100.0]))
    assert np.isneginf(got[0]) and np.isneginf(got[-1])
    np.testing.assert_allclose(got[1:-1], lm, rtol=1e-15)
    assert year._h_log_mass(tab, np.array([1.0, 4.0]))[0] == pytest.approx(np.logaddexp(-1000.0, -1000.5), rel=1e-15)
    part = year._h_log_mass(tab, np.array([0.25, 0.75, 8.0, 16.0, 24.0]))
    want = [-2.0 + math.log(0.5), np.logaddexp.reduce([-2.0 + math.log(0.25), *lm[1:4]]),
            -1.5 + math.log(1 / 3), -1.5 + math.log(math.log(1.5) / math.log(8))]
    np.testing.assert_allclose(part, want, rtol=1e-14)
    o = np.geomspace(0.5, 50.0, 200)  # spans add up to the whole
    assert np.logaddexp.reduce(year._h_log_mass(tab, o)) == pytest.approx(
        year._h_log_mass(tab, np.array([0.5, 50.0]))[0], rel=1e-13)


def test_a_table_overhang_needs_no_grid_finer_than_its_cells():
    # the year's log cells follow a table's own cell width, not the narrowest normal of the mixture it came from
    narrow = spreads.Family("log px", (0.5, 0.5), (3.8, 4.4), (1.2, 1e-3))
    tab = measure.overhang_table(narrow, YEAR_SIZE, float(max(PAGE)))
    assert year._h_log_scale(narrow) == 1e-3
    assert year._h_log_scale(tab) == pytest.approx(measure._OH_DLOG, rel=1e-9)


def test_shares_with_a_table_overhang_match_its_mixture_and_converge():
    # the mixture on fixed cells of o (the form the border model stores) against the plain sums under the mixture
    # itself. Measured on the small year: the table 2.9e-6 off the mixture's own shares (the mixture 2.6e-5 off the
    # plain sums); halving its cells moves P(shares) by 2.4e-6; lowering its first edge 1000 times adds cells below and
    # moves nothing, a top 4 times higher 2e-13. On the real labels halving the cells moves the labelled sheets'
    # P(shares) by 3.1e-6 at most (`measure.overhang_table`): computational accuracy, below any cut's move
    model = dataclasses.replace(_model(), year_size=SMALL, overhang=OVERHANG_MIX)
    sheets = _small_year(model)
    plain = _plain_shares(sheets, model)

    def shares(**kw):
        page = kw.pop("page", 135.0)
        m = dataclasses.replace(model, overhang=measure.overhang_table(OVERHANG_MIX, SMALL, page, **kw))
        y = year.infer_year(sheets, m)
        return np.array([y.sheets[s.sid].shares for s in sheets])

    got = shares()
    mix = year.infer_year(sheets, model)
    np.testing.assert_allclose(got, [mix.sheets[s.sid].shares for s in sheets], atol=1e-5)
    np.testing.assert_allclose(got, plain, atol=1e-4)
    assert np.abs(shares(fine=2.0) - got).max() < 1e-5
    assert np.array_equal(shares(low=1e3), got)
    np.testing.assert_allclose(shares(page=540.0), got, atol=1e-12)


def test_the_convolution_table_with_a_table_overhang_matches_a_plain_integral():
    # (f_k * h)(x) with h the mixture on fixed cells of o: against the mixture's plain integral, and converging
    x = np.r_[np.linspace(-1500.0, 3000.0, 451), -400.0, -0.5, 0.0, 0.5, 45.0]
    tabs = [measure.overhang_table(OVERHANG_MIX, YEAR_SIZE, 5400.0, fine) for fine in (1.0, 4.0)]
    conv = year._conv_table(YEAR_SIZE, tabs[0], -1600.0, 3100.0)
    fine = year._conv_table(YEAR_SIZE, tabs[1], -1600.0, 3100.0, fine=2.0)
    for k, (m, s) in enumerate(zip(YEAR_SIZE.means, YEAR_SIZE.sds)):
        got = conv(k, x)
        assert np.isfinite(got).all()
        plain = _plain_conv(x, m, s, OVERHANG_MIX)
        np.testing.assert_allclose(got, plain, atol=0.03)
        assert np.abs(fine(k, x) - plain).max() < np.abs(got - plain).max()
    past = tabs[0].edges[-1] + 20 * max(YEAR_SIZE.sds)  # beyond every page: f_k sees none of the table's mass
    assert all(np.isneginf(year._conv_table(YEAR_SIZE, tabs[0], -10.0, past + 10)(k, np.array([past])))[0]
               for k in range(2))
