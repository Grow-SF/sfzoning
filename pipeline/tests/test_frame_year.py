"""The year's frame (`year`): the year's size, each sheet's pair, and `own_choice`. Sheets are candidate lists (no
images).

`year_size`, `free_width`, `free_height` and `side_off` are as `measure.fit_border_model` fits them
on the training frames. The overhang is illustrative: three normals on log o (median about 45 px) on fixed cells
(`measure.overhang_table`). Candidate scores are `snap`'s with no lines inward, or measured on a real sheet where a
test says so."""
import dataclasses
import math
import warnings

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm

from sfzmaps.frame import measure, snap, spreads, year
from synthetic_frame import measured_model

YEAR_SIZE = spreads.Family("px", (0.6157, 0.3843), (0.75, -1.19), (7.21, 162.20))
FREE_W = spreads.Predictive("log share", 41.0, (-0.1513,), ((0.1769 ** 2,),))
FREE_H = spreads.Predictive("log share", 43.0, (-0.2217,), ((0.1126 ** 2,),))
OVERHANG_MIX = spreads.Family("log px", (0.5, 0.3, 0.2), (3.8, 4.4, 3.0), (1.2, 0.9, 1.9))  # h on log o
OVERHANG = measure.overhang_table(OVERHANG_MIX, YEAR_SIZE, 8000.0)  # cells past the tests' largest page side
SIDE_OFF = 0.5 / 176  # Jeffreys predictive of a zero count over 176 framed sides
SIZE = 1000.0  # the year's frame width and height (px)
PAGE = (1250, 1160)  # (h, w): frame / page near the measured mean shares (0.80, 0.86)
JITTER = (0.0, 5.0, -5.0, 2.5, -2.5, 1.0)  # a tight year: sheets within +- 5 px


def _model():
    """The measured model with the year's numbers above, one component per year axis (as these tests were written)
    and no line rates or readings (`snap`'s tests cover them; here a candidate's score is its own)."""
    reads = dict.fromkeys(("read_inside_net_in", "read_outside_net_in", "read_inside_net_out", "read_outside_net_out"))
    return dataclasses.replace(measured_model(), side_off=SIDE_OFF, year_size=YEAR_SIZE, free_width=FREE_W,
                               free_height=FREE_H, overhang=OVERHANG, year_sharing="year", line_rate=None, **reads)


def _score(model, kind, off, cov, extent, n):
    """`snap`'s score of a candidate the fitted side lies `off` px inward of, alone (no other line, no line rates or
    readings); a rule covers `cov` of the side's `n` span columns."""
    if kind == "page edge":
        return math.log(model.edge_share) + snap._distance(model.fit_edge, off, model.edge_off, extent)
    near = snap.near_share(model.fit_side, model.side_off, off, extent)
    return (math.log1p(-model.edge_share) - math.log(extent) + snap.cover_ratio(round(cov * n), n, model, near)
            + snap._distance(model.fit_side, off, model.side_off, extent))


def _cand(model, kind, inner, fitted, inward, extent, line=None, cov=1.0, score=None, n=int(SIZE)):
    """A candidate scored as `snap` (`_score`); `n`: the side's span in columns (default the year's frame size)."""
    off = inward * (fitted - inner)
    s = _score(model, kind, off, cov, extent, n) if score is None else score
    return snap.Candidate(kind, float(inner), line, cov if kind == "rule" else 1.0, float(off), float(s))


def _sheet(sid, width, height, page=PAGE, rules=True, model=None):
    """A sheet with a `width` x `height` frame centred on its `page` (h, w), the network's edge on the frame: each side
    has a rule (line 0) where `rules` is True or names it, and the page edge."""
    model = model or _model()
    h, w = page
    pos = {"left": (w - width) / 2, "right": (w + width) / 2, "top": (h - height) / 2, "bottom": (h + height) / 2}
    edge = {"left": 0.0, "right": float(w), "top": 0.0, "bottom": float(h)}
    cands = {}
    for s, p in pos.items():
        inward, extent = snap.INWARD[s], float(h if s in ("top", "bottom") else w)
        n = int(width if s in ("top", "bottom") else height)
        cs = []
        if rules is True or s in rules:
            cs.append(_cand(model, "rule", p, p, inward, extent, line=0, n=n))
        cs.append(_cand(model, "page edge", edge[s], p, inward, extent))
        cands[s] = cs
    return year.sheet_sides(sid, page, cands)


def _year_sheets(n=6, jitter=(0.0, 2.0, -2.0, 1.0, -1.0, 0.5), size=(SIZE, SIZE), page=PAGE):
    return [_sheet(("y", f"p{k:02d}"), size[0] + jitter[k], size[1] - jitter[k], page=page) for k in range(n)]


def _kinds(sides):
    return {s: (c.kind, c.position) for s, c in sides.items()}


def _with(sh, **cands):
    """The sheet with some sides' candidates replaced."""
    return year.sheet_sides(sh.sid, sh.shape, {**sh.cands, **cands})


def test_all_sheets_share_the_same_frame():
    sheets = _year_sheets()
    y = year.infer_year(sheets, _model())
    assert abs(y.w - SIZE) < 3 and abs(y.h - SIZE) < 3
    assert 0 < y.w_sd < 7.21 and 0 < y.h_sd < 7.21
    for sh in sheets:
        sy = y.sheets[sh.sid]
        assert sy.in_year
        assert all(c.kind == "rule" for c in sy.sides.values())
        assert sy.sides["right"].position - sy.sides["left"].position == pytest.approx(
            sh.cands["right"][0].inner - sh.cands["left"][0].inner)


def test_a_turned_sheet_takes_the_years_frame_turned():
    # five upright sheets of a 1000 x 760 px frame and one scan of the same frame lying on its side (760 wide, 1000
    # tall, its page turned too). On its left and right a decoy rule pair 1000 px apart scores 2 nats over its frame
    # rules (scores chosen so): read as upright it matches the year's width; read turned (way_up 90) its left/right
    # pairs measure the year's height, so it keeps its 760 px frame rules
    model = _model()
    W, H = 1000.0, 760.0
    sheets = [_sheet(("y", f"p{k:02d}"), W + j, H - j, model=model) for k, j in enumerate((0.0, 2.0, -2.0, 1.0, -1.0))]
    page = (PAGE[1], PAGE[0])
    sh = _sheet(("y", "p05"), H, W, page=page, model=model)
    h, w = page
    decoy = {"left": (w - W) / 2, "right": (w + W) / 2}
    cands = {**sh.cands}
    for s, p in decoy.items():
        frame = next(c for c in cands[s] if c.kind == "rule")
        cands[s] = [*cands[s], dataclasses.replace(frame, inner=p, line=1, score=frame.score + 2.0)]
    upright = year.infer_year(sheets + [year.sheet_sides(sh.sid, page, cands)], model)
    turned = year.infer_year(sheets + [year.sheet_sides(sh.sid, page, cands, turned=True)], model)
    assert upright.sheets[sh.sid].sides["left"].line == 1          # the decoy, matching the year's width
    sy = turned.sheets[sh.sid]
    assert sy.in_year
    assert sy.sides["left"].line == 0 and sy.sides["right"].line == 0
    assert sy.sides["right"].position - sy.sides["left"].position == H
    assert sy.sides["bottom"].position - sy.sides["top"].position == W
    assert abs(turned.w - W) < 3 and abs(turned.h - H) < 3


# 1948 sheet 1: frame 4807 x 6216 px
H48, W48, PAGE48 = 6216.0, 4807.0, (7770, 5590)


def _year_1948(model):
    return [_sheet(("y", f"p{k:02d}"), W48 + j / 2, H48 + j, page=PAGE48, model=model) for k, j in enumerate(JITTER)]


def _spilled_1948(model):
    """A 7th 1948 sheet whose best height pair is the scan's dark outer edge, 980 px over the year, 8.89 nats ahead of
    its frame rules at 6216 px (scores measured: outer top -10.80, bottom -11.82; frame top -15.72, bottom -15.79)."""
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
    assert own["top"].line == 0  # the outer edge
    y = year.infer_year(_year_1948(model) + [odd], model)
    sy = y.sheets[odd.sid]
    assert sy.in_year
    assert sy.sides["top"].line == 1 and sy.sides["bottom"].line == 2
    assert sy.sides["bottom"].position - sy.sides["top"].position == H48


def test_censored_page_edges_just_over_a_tight_year_take_the_ruled_pair():
    # 1929 p10: the page edges, 150 px over a tight year's 5280 px width, lead the frame rules by 3.4 nats (as
    # measured there; the rules' scores lowered by half the log X their pair gains, `year._pairs`, to keep that lead)
    model = _model()
    page = (4480, 5600)
    sheets = _year_sheets(size=(5280.0, 3587.0), page=page, jitter=JITTER)
    sh = _sheet(("y", "p06"), 5280.0, 3587.0, page=(page[0], 5430), model=model)
    half_x = math.log(5430.0) / 2
    left = [snap.Candidate("rule", 75.0, 0, 0.999, -34.3, -8.58 - half_x),
            snap.Candidate("page edge", 0.0, None, 1.0, 11.0, -6.93)]
    right = [snap.Candidate("rule", 5355.0, 1, 0.999, -60.5, -9.38 - half_x),
             snap.Candidate("page edge", 5430.0, None, 1.0, 14.7, -7.63)]
    sh = _with(sh, left=left, right=right)
    q = {(int(a), int(b)): v for a, b, v in zip(sh.width.a, sh.width.b, sh.width.q)}
    assert q[1, 1] - q[0, 0] == pytest.approx(3.4)
    y = year.infer_year(sheets + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.in_year
    assert sy.sides["left"].kind == "rule" and sy.sides["right"].kind == "rule"
    assert abs(y.w - 5280.0) < 3


def _short_1948(model):
    """A 1948 sheet where the top page edge and a stray rule 462 px below it score 4.6 nats over the frame rules
    (scores chosen so)."""
    h = float(PAGE48[0])
    sh = _sheet(("y", "p06"), W48, H48, page=PAGE48, model=model)
    top_f, bot_f = (h - H48) / 2, (h + H48) / 2
    top = [snap.Candidate("rule", top_f, 1, 0.935, 0.0, -15.0), snap.Candidate("page edge", 0.0, None, 1.0, 0.0, -12.4)]
    bottom = [snap.Candidate("rule", bot_f, 2, 0.937, 0.0, -12.0), snap.Candidate("rule", 462.0, 3, 0.3, 0.0, -10.0)]
    return _with(sh, top=top, bottom=bottom)


def test_a_short_page_edge_pair_does_not_take_the_year():
    # the 462 px page-edge pair would need 5754 px cut off by the page edge
    model = _model()
    sh = _short_1948(model)
    p = sh.height
    short = p.q[np.isclose(p.d, 462.0)][0]
    right = p.q[np.isclose(p.d, H48) & ~p.censored][0]
    assert short - right == pytest.approx(4.6)
    y = year.infer_year(_year_1948(model) + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.in_year
    assert sy.sides["top"].line == 1 and sy.sides["bottom"].line == 2
    assert abs(y.h - H48) < 3


def test_a_cropped_sheet_is_in_the_year_and_keeps_its_page_edge():
    # the page cuts 45 px (about the overhang's median) off the left of a 1000 px frame
    model = _model()
    w = 1055.0
    sh = _sheet(("y", "p06"), SIZE, SIZE, page=(PAGE[0], int(w)), model=model)
    sh = _with(sh, left=[_cand(model, "page edge", 0.0, 0.0, 1, w)],
               right=[_cand(model, "rule", 955.0, 955.0, -1, w, line=0), _cand(model, "page edge", w, 955.0, -1, w)])
    y = year.infer_year(_year_sheets(5) + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.in_year
    assert sy.sides["left"].kind == "page edge" and sy.sides["right"].kind == "rule"
    assert sy.sides["right"].position == 955.0
    assert abs(y.w - SIZE) < 3


def _odd(model):
    # a 1300 x 1300 frame, 300 px off the year on both axes
    return _sheet(("y", "p06"), 1300.0, 1300.0, page=(1625, 1512), model=model)


def test_censored_pairs_bound_from_below_only():
    # a sheet cut inside its frame on width: only the page edges, 950 px apart
    model = _model()
    cut = _sheet(("y", "p06"), 950.0, SIZE, page=(PAGE[0], 950), rules=("top", "bottom"), model=model)
    assert cut.width.censored.all() and len(cut.width.d) == 1 and cut.width.d[0] == 950.0
    y = year.infer_year(_year_sheets(5) + [cut], model)
    assert abs(y.w - SIZE) < 3
    sy = y.sheets[cut.sid]
    assert sy.in_year and sy.sides["left"].kind == "page edge" and sy.sides["right"].kind == "page edge"


def test_a_page_edge_only_axis_with_no_free_size_is_in_the_year():
    # no free width: the cut sheet's terms are -inf wherever W <= 950; its leave-one-out must not compute -inf - -inf
    # (no float warning)
    model = dataclasses.replace(_model(), free_width=None)
    cut = _sheet(("y", "p06"), 950.0, SIZE, page=(PAGE[0], 950), rules=("top", "bottom"), model=model)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = year.infer_year(_year_sheets(5) + [cut], model)
    assert y.sheets[cut.sid].in_year
    assert y.sheets[cut.sid].sides["left"].kind == y.sheets[cut.sid].sides["right"].kind == "page edge"
    assert abs(y.w - SIZE) < 3


def _cells_of(model, ds, page):
    return year._axis_cells([np.asarray(ds, float)], model.year_size, model.free_width, model.overhang, page,
                            min(model.year_size.sds) / 2, 0.0)


def test_the_mode_is_read_above_the_lattice_and_raised_in_the_tail_cell():
    # a posterior flat per px but for one cell pair: the mode is that pair's points, including above the lattice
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


def test_one_sheet_year_weighs_its_pairs_on_the_prior():
    # a lone sheet (its top page edge beats its rule by 3 nats) is in the year, its pairs weighed on the prior: the
    # same sides as `own_choice`
    model = _model()
    sh = _sheet(("z", "p01"), 1010.0, 990.0, model=model)
    sh = _with(sh, top=[dataclasses.replace(sh.cands["top"][0], score=sh.cands["top"][1].score - 3.0),
                        sh.cands["top"][1]])
    y = year.infer_year([sh], model)
    sy = y.sheets[sh.sid]
    assert sy.in_year
    assert _kinds(sy.sides) == _kinds(year.own_choice(sh, model))


def test_own_choice_never_takes_a_crossed_pair():
    # the network's left edge at 300 px is far from both the frame rule at 80 (coverage 0.9) and a rule at 1100
    # (coverage 1), past the right side, which scores best alone (1 nat over the page edge: chosen so)
    model = _model()
    w = float(PAGE[1])
    sh = _sheet(("z", "p01"), SIZE, SIZE, model=model)
    edge = _cand(model, "page edge", 0.0, 300.0, 1, w)
    left = [_cand(model, "rule", 80.0, 300.0, 1, w, line=0, cov=0.9),
            _cand(model, "rule", 1100.0, 300.0, 1, w, line=1, cov=1.0, score=edge.score + 1.0), edge]
    right = [_cand(model, "rule", 1080.0, 1080.0, -1, w, line=2),
             _cand(model, "page edge", w, 1080.0, -1, w)]
    sh = _with(sh, left=left, right=right)
    assert int(np.argmax([c.score for c in left])) == 1
    own = year.own_choice(sh, model)
    assert own["left"].position != 1100.0
    assert own["right"].position - own["left"].position > 0
    assert set(own) == {"top", "bottom", "left", "right"}


def test_own_choice_weighs_page_edges_and_rules_alike():
    # rules and page edges at equal scores: g's density decides, and the rules sit at the usual frame / page share
    model = _model()
    sh = _sheet(("z", "p01"), SIZE, SIZE, model=model)
    sh = _with(sh, **{s: [dataclasses.replace(c, score=-8.0) for c in cs] for s, cs in sh.cands.items()})
    own = year.own_choice(sh, model)
    assert all(c.kind == "rule" for c in own.values())
    assert _kinds(year.infer_year([sh], model).sheets[sh.sid].sides) == _kinds(own)


def test_own_choice_with_no_free_size_takes_the_best_score():
    # no free width: the odd sheet's own width pair is the best by score alone
    model = dataclasses.replace(_model(), free_width=None)
    odd = _odd(model)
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
        assert not y.sheets[sh.sid].in_year and y.sheets[sh.sid].sides == year.own_choice(sh, model)


def test_only_page_edges_on_an_axis_does_not_crash():
    # every sheet's height has only page edges (as 1921-1935 scans cropped inside the frame)
    model = _model()
    sheets = [_sheet(("y", f"p{k:02d}"), SIZE + d, SIZE, page=(1000 + 3 * k, PAGE[1]), rules=("left", "right"),
                     model=model) for k, d in enumerate((0.0, 2.0, -2.0, 1.0, -1.0, 0.5))]
    y = year.infer_year(sheets, model)
    assert np.isfinite([y.w, y.h, y.w_sd]).all() and abs(y.w - SIZE) < 3 and not y.w_lower_only
    assert y.h_lower_only and np.isnan(y.h_sd)
    assert y.h == max(sy.sides["bottom"].position - sy.sides["top"].position for sy in y.sheets.values())
    for sh in sheets:
        sy = y.sheets[sh.sid]
        assert sy.in_year
        assert sy.sides["top"].kind == "page edge" and sy.sides["bottom"].kind == "page edge"
        assert sy.sides["left"].kind == "rule"


def test_padding_the_grid_moves_nothing():
    # a two-sheet year (where the prior matters most), the odd-sheet year and a page-edge-only height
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
                assert _kinds(b.sheets[sh.sid].sides) == _kinds(a.sheets[sh.sid].sides)


SMALL = spreads.Family("px", (0.6, 0.4), (0.0, 0.0), (2.0, 20.0))  # small, so the grid is cheap


def _small_year(model):
    """Four sheets on ~120 px pages: two ruled at 100 +- 1, one with only page edges 98 apart on width, and one 8 px
    off on both axes."""
    return [_sheet(("s", "p0"), 100.0, 100.0, page=(125, 116), model=model),
            _sheet(("s", "p1"), 101.0, 99.0, page=(125, 116), model=model),
            _sheet(("s", "p2"), 98.0, 100.0, page=(125, 98), rules=("top", "bottom"), model=model),
            _sheet(("s", "p3"), 108.0, 108.0, page=(135, 124), model=model)]


def _plain_conv(x, m, s, hp):
    """log (f * h)(x) = log integral over o > 0 of h(o) N(o - x; m, s), a plain sum on a fine grid in log o."""
    lo_u = min(mu - 40 * sc for mu, sc in zip(hp.means, hp.sds))
    u = np.arange(lo_u, math.log(max(float(np.max(x)) + m + 12 * s, 1.0)) + 1e-3, 2e-4)
    lt = logsumexp([math.log(w) + norm.logpdf(u, mu, sc) for w, mu, sc in zip(hp.weights, hp.means, hp.sds)],
                   axis=0) + math.log(2e-4)
    xs, inv = np.unique(np.asarray(x, float), return_inverse=True)
    out = np.empty(len(xs))
    for i0 in range(0, len(xs), 64):
        xb = xs[i0:i0 + 64, None]
        out[i0:i0 + 64] = logsumexp(lt[None, :] + norm.logpdf(np.exp(u)[None, :] - xb, m, s), axis=1)
    return out[inv].reshape(np.shape(x))


def _small_model():
    """The model with `SMALL` as `year_size` and the overhang tabulated for it."""
    return dataclasses.replace(_model(), year_size=SMALL, overhang=measure.overhang_table(OVERHANG_MIX, SMALL, 135.0))


def test_own_choice_without_a_valid_pair_takes_the_page_edges():
    # every width pair crosses or is impossible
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
    # halving the lattice step moves no choice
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
            assert _kinds(a.sheets[sh.sid].sides) == _kinds(b.sheets[sh.sid].sides)


def test_component_sums_and_pruned_pair_scores_equal_the_plain_sums():
    # `_lse_gauss` and `_pair_given_year` against plain logsumexp: 3000 pairs at 3000-7000 px, widely spread scores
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
    assert np.isinf(r).sum() > 2000  # most pairs pruned


def test_a_cropped_sheet_wider_than_a_loose_year_keeps_its_frame():
    # 1935 p02: left is the page edge; the right frame rule makes it about 400 px wider than its year, while a rule
    # 392 px inward (the Marina's edge) would fit. Year widths vary as 1929's (4639-5373 px).
    model = _model()
    page = (4140, 5400)
    widths = (4707.0, 4863.0, 4752.0, 4811.0, 4841.0, 4639.0, 4641.0, 5373.0, 5272.0)
    sheets = [_sheet(("y", f"p{k:02d}"), w, 3590.0 + (k % 3) * 4 - 4, page=page, model=model)
              for k, w in enumerate(widths)]
    sh = _sheet(("y", "p20"), 5383.0, 3590.0, page=page, model=model)
    w = float(page[1])
    sh = _with(sh, left=[_cand(model, "page edge", 0.0, 0.0, 1, w)],
               right=[_cand(model, "rule", 5383.0, 5383.0, -1, w, line=0, n=3590),
                      _cand(model, "rule", 4991.0, 5383.0, -1, w, line=5, n=3590),
                      _cand(model, "page edge", w, 5383.0, -1, w)])
    y = year.infer_year(sheets + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.in_year
    assert sy.sides["left"].kind == "page edge"
    assert sy.sides["right"].kind == "rule" and sy.sides["right"].position == 5383.0


def test_a_table_overhangs_spans_are_its_cells_split_evenly():
    # whole cells (two far below float64's plain-sum range), part cells (even in o in the first, log o after), and
    # nothing at o <= 0 or past the last edge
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
    o = np.geomspace(0.5, 50.0, 200)  # spans sum to the whole
    assert np.logaddexp.reduce(year._h_log_mass(tab, o)) == pytest.approx(
        year._h_log_mass(tab, np.array([0.5, 50.0]))[0], rel=1e-13)


def test_the_table_overhangs_cells_converge():
    # halving the cells moves the sides' certainties under 1e-4 and halving them again over 4x less (converging), a
    # first edge 1000x lower nothing, a top 4x higher under 1e-12
    model = _small_model()
    sheets = _small_year(model)

    def certainties(**kw):
        page = kw.pop("page", 135.0)
        m = dataclasses.replace(model, overhang=measure.overhang_table(OVERHANG_MIX, SMALL, page, **kw))
        y = year.infer_year(sheets, m)
        return np.array([y.sheets[s.sid].sides[k].certainty for s in sheets for k in year.SIDE_ORDER])

    got = certainties()
    step = np.abs(certainties(fine=2.0) - got).max()
    assert step < 1e-4 and np.abs(certainties(fine=4.0) - certainties(fine=2.0)).max() < step / 4
    assert np.array_equal(certainties(low=1e3), got)
    np.testing.assert_allclose(certainties(page=540.0), got, atol=1e-12)


def test_the_convolution_table_matches_a_plain_integral_and_converges():
    # x = W - d from -1500 (sheet wider than its year) to 3000 px, against `_plain_conv` and at finer steps
    x = np.r_[np.linspace(-1500.0, 3000.0, 451), -400.0, -0.5, 0.0, 0.5, 45.0]
    tabs = [measure.overhang_table(OVERHANG_MIX, YEAR_SIZE, 5400.0, fine) for fine in (1.0, 4.0)]
    conv = year._conv_table(YEAR_SIZE, tabs[0], -1600.0, 3100.0)
    fine = year._conv_table(YEAR_SIZE, tabs[1], -1600.0, 3100.0, fine=2.0)
    for k, (m, s) in enumerate(zip(YEAR_SIZE.means, YEAR_SIZE.sds)):
        got = conv(k, x)
        assert np.isfinite(got).all()  # a cropped sheet may be wider than its year
        plain = _plain_conv(x, m, s, OVERHANG_MIX)
        np.testing.assert_allclose(got, plain, atol=0.03)
        assert np.abs(fine(k, x) - plain).max() < np.abs(got - plain).max()
        assert conv.peak[k] <= -math.log(s) - 0.5 * math.log(2 * math.pi) + 1e-9  # at most f_k's peak
    past = tabs[0].edges[-1] + 20 * max(YEAR_SIZE.sds)
    assert all(np.isneginf(year._conv_table(YEAR_SIZE, tabs[0], -10.0, past + 10)(k, np.array([past])))[0]
               for k in range(2))


def test_a_log_ratio_year_reads_as_its_px_form_at_the_years_size():
    # `YEAR_SIZE` over the 1000 px frame as a "log ratio" family: the year's size and every sheet's sides are those
    # of the px family it reads as there (`Family.px`), under either sharing
    sheets = _year_sheets()
    ratio = spreads.Family("log ratio", YEAR_SIZE.weights, tuple(m / SIZE for m in YEAR_SIZE.means),
                           tuple(s / SIZE for s in YEAR_SIZE.sds))
    for sharing in spreads.BorderModel.SHARINGS:
        px = year.infer_year(sheets, dataclasses.replace(_model(), year_sharing=sharing))
        got = year.infer_year(sheets, dataclasses.replace(_model(), year_size=ratio, year_sharing=sharing))
        assert abs(got.w - px.w) < 1 and abs(got.h - px.h) < 1
        assert {k: _kinds(v.sides) for k, v in got.sheets.items()} == {k: _kinds(v.sides) for k, v in px.sheets.items()}


def test_each_sheet_draws_its_own_component_when_shared_per_sheet():
    # five sheets within 2 px and one 40 px short on its height (a scan's size gap, as 1972 p17), its bottom rule's
    # outer neighbour 15 px further out scoring 1 nat below it (scores chosen so): one component per year axis takes
    # the tight one and pulls the short sheet onto the outer line; drawn per sheet, the short sheet takes the wide
    # component and keeps its own rule
    model = _model()
    sheets = _year_sheets(5)
    sh = _sheet(("y", "p05"), SIZE, SIZE - 40.0, model=model)
    bottom = next(c for c in sh.cands["bottom"] if c.kind == "rule")
    outer = dataclasses.replace(bottom, inner=bottom.inner + 15.0, line=1, score=bottom.score - 1.0)
    sh = year.sheet_sides(sh.sid, sh.shape, {**sh.cands, "bottom": [*sh.cands["bottom"], outer]})
    per_year = year.infer_year(sheets + [sh], dataclasses.replace(model, year_sharing="year"))
    per_sheet = year.infer_year(sheets + [sh], dataclasses.replace(model, year_sharing="sheet"))
    assert per_year.sheets[sh.sid].sides["bottom"].line == 1
    assert per_sheet.sheets[sh.sid].sides["bottom"].line == 0
