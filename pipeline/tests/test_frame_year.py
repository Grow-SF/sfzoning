"""The year's frame shape (`year`): the year's aspect, each sheet's pairs, and `own_choice`. Sheets are candidate
lists (no images).

`sheet_aspect`, `year_aspect` and the sharing are as `measure.fit_border_model` fits them on the training frames
(`synthetic_frame.year_model`); tests that pin one component per year say so. Candidate scores are `snap`'s with no
lines inward, or measured on a real sheet where a test says so."""
import dataclasses
import math
import warnings

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm

from sfzmaps.frame import snap, year
from synthetic_frame import year_model

SIZE = 1000.0  # the year's frame width and height (px)
PAGE = (1250, 1160)  # (h, w): frame / page near the measured mean shares (0.80, 0.86)
JITTER = (0.0, 5.0, -5.0, 2.5, -2.5, 1.0)  # a tight year: sheets within +- 5 px


def _model(sharing="year"):
    """The measured model and year shape, one component per year unless `sharing` says otherwise, and no line rates
    or readings (`snap`'s tests cover them; here a candidate's score is its own)."""
    reads = dict.fromkeys(("read_inside_net_in", "read_outside_net_in", "read_inside_net_out", "read_outside_net_out"))
    return dataclasses.replace(year_model(sharing), line_rate=None, **reads)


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


def _sheet(sid, width, height, page=PAGE, rules=True, model=None, turned=False):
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
    return year.sheet_sides(sid, page, cands, turned)


def _year_sheets(n=6, jitter=(0.0, 2.0, -2.0, 1.0, -1.0, 0.5), size=(SIZE, SIZE), page=PAGE, model=None):
    return [_sheet(("y", f"p{k:02d}"), size[0] + jitter[k], size[1] - jitter[k], page=page, model=model)
            for k in range(n)]


def _kinds(sides):
    return {s: (c.kind, c.position) for s, c in sides.items()}


def _with(sh, **cands):
    """The sheet with some sides' candidates replaced."""
    return year.sheet_sides(sh.sid, sh.shape, {**sh.cands, **cands}, sh.turned)


def _spacing(sides, axis):
    a, b, _ = year.AXES[axis]
    return sides[b].position - sides[a].position


@pytest.mark.parametrize("sharing", ["year", "sheet"])
def test_all_sheets_share_the_frames_shape(sharing):
    model = _model(sharing)
    sheets = _year_sheets(model=model)
    y = year.infer_year(sheets, model)
    aspects = [math.log((SIZE + j) / (SIZE - j)) for j in (0.0, 2.0, -2.0, 1.0, -1.0, 0.5)]
    assert abs(y.aspect - np.mean(aspects)) < 0.003 and 0 < y.aspect_sd < 0.01
    for sh in sheets:
        sy = y.sheets[sh.sid]
        assert sy.in_year and all(c.kind == "rule" for c in sy.sides.values())
        assert _spacing(sy.sides, "width") == pytest.approx(sh.cands["right"][0].inner - sh.cands["left"][0].inner)


@pytest.mark.parametrize("sharing", ["year", "sheet"])
def test_a_sheet_scanned_at_twice_the_resolution_keeps_its_own_frame(sharing):
    # 1921 Section 12: five sheets of a 1000 x 760 px frame and one scan of the same frame at twice the resolution
    # (2000 x 1520 on a 2500 x 2320 px page). A rule pair inside it 1000 px apart on left and right scores 2 nats over
    # its frame rules (scores chosen so): it matches the others' px width but not their shape, so the sheet keeps its
    # own frame
    model = _model(sharing)
    W, H = 1000.0, 760.0
    sheets = [_sheet(("y", f"p{k:02d}"), W + j, H - j, model=model) for k, j in enumerate((0.0, 2.0, -2.0, 1.0, -1.0))]
    page = (2 * PAGE[0], 2 * PAGE[1])
    sh = _sheet(("y", "p05"), 2 * W, 2 * H, page=page, model=model)
    cands = {**sh.cands}
    for s, p in {"left": (page[1] - W) / 2, "right": (page[1] + W) / 2}.items():
        frame = next(c for c in cands[s] if c.kind == "rule")
        cands[s] = [*cands[s], dataclasses.replace(frame, inner=p, line=1, score=frame.score + 2.0)]
    sh = year.sheet_sides(sh.sid, page, cands)
    assert year.own_choice(sh, model)["left"].line == 1  # alone, the inner pair
    y = year.infer_year(sheets + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.in_year and sy.sides["left"].line == 0 and sy.sides["right"].line == 0
    assert _spacing(sy.sides, "width") == 2 * W and _spacing(sy.sides, "height") == 2 * H
    assert abs(y.aspect - math.log(W / H)) < 0.003


def test_a_turned_sheet_takes_the_years_frame_turned():
    # five upright sheets of a 1000 x 760 px frame and one scan of the same frame lying on its side (760 wide, 1000
    # tall, its page turned too). On its left and right a decoy rule pair 1000 px apart scores 2 nats over its frame
    # rules (scores chosen so): read as upright its 760 x 1000 frame is the year's shape turned, and it leaves its
    # frame rules; read turned (way_up 90) its left/right pairs measure the year's height, so it keeps them
    model = _model()
    W, H = 1000.0, 760.0
    sheets = [_sheet(("y", f"p{k:02d}"), W + j, H - j, model=model) for k, j in enumerate((0.0, 2.0, -2.0, 1.0, -1.0))]
    page = (PAGE[1], PAGE[0])
    sh = _sheet(("y", "p05"), H, W, page=page, model=model)
    h, w = page
    cands = {**sh.cands}
    for s, p in {"left": (w - W) / 2, "right": (w + W) / 2}.items():
        frame = next(c for c in cands[s] if c.kind == "rule")
        cands[s] = [*cands[s], dataclasses.replace(frame, inner=p, line=1, score=frame.score + 2.0)]
    upright = year.infer_year(sheets + [year.sheet_sides(sh.sid, page, cands)], model)
    turned = year.infer_year(sheets + [year.sheet_sides(sh.sid, page, cands, turned=True)], model)
    assert upright.sheets[sh.sid].sides["left"].line != 0
    sy = turned.sheets[sh.sid]
    assert sy.in_year
    assert sy.sides["left"].line == 0 and sy.sides["right"].line == 0
    assert _spacing(sy.sides, "width") == H and _spacing(sy.sides, "height") == W
    assert abs(turned.aspect - math.log(W / H)) < 0.003


# 1948 sheet 1: frame 4807 x 6216 px
H48, W48, PAGE48 = 6216.0, 4807.0, (7770, 5590)


def _year_1948(model):
    return [_sheet(("y", f"p{k:02d}"), W48 + j / 2, H48 + j, page=PAGE48, model=model) for k, j in enumerate(JITTER)]


def _spilled_1948(model):
    """A 7th 1948 sheet whose best height pair is the scan's dark outer edge, 980 px over its frame, 8.89 nats ahead
    of its frame rules at 6216 px (scores measured: outer top -10.80, bottom -11.82; frame top -15.72, bottom
    -15.79)."""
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


def test_spilled_sheet_takes_the_years_shape():
    # one component per year: a tight year holds the spilled sheet to its shape
    model = _model()
    odd = _spilled_1948(model)
    assert year.own_choice(odd, model)["top"].line == 0  # the outer edge
    y = year.infer_year(_year_1948(model) + [odd], model)
    sy = y.sheets[odd.sid]
    assert sy.in_year
    assert sy.sides["top"].line == 1 and sy.sides["bottom"].line == 2
    assert _spacing(sy.sides, "height") == H48


def test_a_short_page_edge_pair_loses_to_the_years_ruled_frame():
    # a 1948 sheet where the top page edge and a stray rule 462 px below it score 4.6 nats over the frame rules
    # (scores chosen so); a cut pair only says the frame is taller than 462 px, while the ruled pair matches the year's
    # shape
    model = _model()
    h = float(PAGE48[0])
    sh = _sheet(("y", "p06"), W48, H48, page=PAGE48, model=model)
    top_f, bot_f = (h - H48) / 2, (h + H48) / 2
    top = [snap.Candidate("rule", top_f, 1, 0.935, 0.0, -15.0), snap.Candidate("page edge", 0.0, None, 1.0, 0.0, -12.4)]
    bottom = [snap.Candidate("rule", bot_f, 2, 0.937, 0.0, -12.0), snap.Candidate("rule", 462.0, 3, 0.3, 0.0, -10.0)]
    sh = _with(sh, top=top, bottom=bottom)
    p = sh.height
    assert p.q[np.isclose(p.d, 462.0)][0] - p.q[np.isclose(p.d, H48) & ~p.censored][0] == pytest.approx(4.6)
    y = year.infer_year(_year_1948(model) + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.in_year and sy.sides["top"].line == 1 and sy.sides["bottom"].line == 2


def test_a_cropped_sheet_keeps_its_page_edge_where_its_height_and_the_shape_reach_past_it():
    # the page cuts 45 px off the left of a 1000 px frame; its height is ruled. The year's shape and its height put the
    # frame's width near 1000: past the 955 px visible from the page edge to the rule, not past the 1055 px page
    model = _model()
    w = 1055.0
    sh = _sheet(("y", "p06"), SIZE, SIZE, page=(PAGE[0], int(w)), model=model)
    sh = _with(sh, left=[_cand(model, "page edge", 0.0, 0.0, 1, w)],
               right=[_cand(model, "rule", 955.0, 955.0, -1, w, line=0), _cand(model, "page edge", w, 955.0, -1, w)])
    y = year.infer_year(_year_sheets(5, model=model) + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.in_year
    assert sy.sides["left"].kind == "page edge" and sy.sides["right"].kind == "rule"
    assert sy.sides["right"].position == 955.0
    assert abs(y.aspect) < 0.003


def test_a_cut_axis_is_predicted_from_the_other_and_the_shape():
    # the page cuts a 1000 px square frame 40 px inside its left rule (the page edge 960 px from its right rule; its
    # height ruled at 1000). An outer rule 30 px right of the frame's scores 2 nats over it (chosen so): from the left
    # page edge it would make the frame at least 1030 px wide, past what its height and the year's square shape allow,
    # so the sheet keeps its frame rule
    model = _model()
    w = 1100.0
    sh = _sheet(("y", "p06"), SIZE, SIZE, page=(PAGE[0], int(w)), model=model)
    rule = next(c for c in sh.cands["right"] if c.kind == "rule")
    edge_l = next(c for c in sh.cands["left"] if c.kind == "page edge")
    right = [dataclasses.replace(rule, inner=960.0), dataclasses.replace(rule, inner=1030.0, line=1,
                                                                          score=rule.score + 2.0),
             next(c for c in sh.cands["right"] if c.kind == "page edge")]
    sh = _with(sh, left=[edge_l], right=right)
    assert year.own_choice(sh, model)["right"].line == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = year.infer_year(_year_sheets(5, model=model) + [sh], model)
    sy = y.sheets[sh.sid]
    assert sy.in_year and sy.sides["left"].kind == "page edge"
    assert sy.sides["right"].kind == "rule" and sy.sides["right"].line == 0
    assert abs(y.aspect) < 0.003


def test_a_lone_sheet_is_weighed_on_the_years_prior():
    # a year of one sheet, of the measured mean shape: in the year, on its frame rules
    model = _model()
    W = 1000.0
    H = W / math.exp(model.year_aspect.mean[0])
    sh = _sheet(("z", "p01"), W, H, page=(int(H * 1.25), 1160), model=model)
    y = year.infer_year([sh], model)
    assert y.sheets[sh.sid].in_year and all(c.kind == "rule" for c in y.sheets[sh.sid].sides.values())


def test_own_choice_never_takes_a_crossed_pair():
    # the network's left edge at 300 px is far from both the frame rule at 80 (coverage 0.9) and a rule at 1100
    # (coverage 1), past the right side, which scores best alone (1 nat over the page edge: chosen so)
    model = _model()
    w = float(PAGE[1])
    sh = _sheet(("z", "p01"), SIZE, SIZE, model=model)
    edge = _cand(model, "page edge", 0.0, 300.0, 1, w)
    left = [_cand(model, "rule", 80.0, 300.0, 1, w, line=0, cov=0.9),
            _cand(model, "rule", 1100.0, 300.0, 1, w, line=1, cov=1.0, score=edge.score + 1.0), edge]
    right = [_cand(model, "rule", 1080.0, 1080.0, -1, w, line=2), _cand(model, "page edge", w, 1080.0, -1, w)]
    sh = _with(sh, left=left, right=right)
    assert int(np.argmax([c.score for c in left])) == 1
    own = year.own_choice(sh, model)
    assert own["left"].position != 1100.0 and own["right"].position - own["left"].position > 0
    assert set(own) == {"top", "bottom", "left", "right"}


def test_own_choice_takes_the_best_score():
    model = _model()
    sh = _sheet(("z", "p01"), 1300.0, 1300.0, page=(1625, 1512), model=model)
    own = year.own_choice(sh, model)
    k = int(np.argmax(sh.width.q))
    assert own["left"].position == sh.cands["left"][sh.width.a[k]].inner
    assert own["right"].position == sh.cands["right"][sh.width.b[k]].inner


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
    y = year.infer_year([sh, *_year_sheets(3, model=model)], model)
    assert not y.sheets[sh.sid].in_year and y.sheets[sh.sid].sides == own


@pytest.mark.parametrize("field", ["sheet_aspect", "year_aspect"])
def test_no_measured_shape_means_every_sheet_takes_its_own_choice(field):
    model = dataclasses.replace(_model(), **{field: None})
    sheets = _year_sheets(model=model)
    y = year.infer_year(sheets, model)
    assert np.isnan([y.aspect, y.aspect_sd]).all()
    for sh in sheets:
        assert not y.sheets[sh.sid].in_year and y.sheets[sh.sid].sides == year.own_choice(sh, model)


def test_only_page_edges_on_an_axis_bounds_the_shape_from_one_side():
    # every sheet's height has only page edges (as 1921-1935 scans cropped inside the frame): each says the frame is
    # taller than its cut, so the year's aspect lies below every sheet's width / cut
    model = _model()
    sheets = [_sheet(("y", f"p{k:02d}"), SIZE + d, SIZE, page=(1000 + 3 * k, PAGE[1]), rules=("left", "right"),
                     model=model) for k, d in enumerate((0.0, 2.0, -2.0, 1.0, -1.0, 0.5))]
    y = year.infer_year(sheets, model)
    assert np.isfinite([y.aspect, y.aspect_sd]).all()
    assert y.aspect < min(math.log(sh.width.d[~sh.width.censored].max() / sh.height.d.max()) for sh in sheets)
    for sh in sheets:
        sy = y.sheets[sh.sid]
        assert sy.in_year
        assert sy.sides["top"].kind == "page edge" and sy.sides["bottom"].kind == "page edge"
        assert sy.sides["left"].kind == "rule"


def test_each_sheet_draws_its_own_component_when_shared_per_sheet():
    # five sheets within 2 px and one 40 px short on its height (a scan's size gap, as 1972 p17), its bottom rule's
    # outer neighbour 15 px further out scoring 1 nat below it (scores chosen so): one component per year takes the
    # tight one and pulls the short sheet onto the outer line; drawn per sheet, the short sheet takes a wider
    # component and keeps its own rule
    out = {}
    for sharing in ("year", "sheet"):
        model = _model(sharing)
        sh = _sheet(("y", "p05"), SIZE, SIZE - 40.0, model=model)
        bottom = next(c for c in sh.cands["bottom"] if c.kind == "rule")
        outer = dataclasses.replace(bottom, inner=bottom.inner + 15.0, line=1, score=bottom.score - 1.0)
        sh = _with(sh, bottom=[*sh.cands["bottom"], outer])
        out[sharing] = year.infer_year(_year_sheets(5, model=model) + [sh], model).sheets[sh.sid]
    assert out["year"].sides["bottom"].line == 1
    assert out["sheet"].sides["bottom"].line == 0


def _fixtures(model):
    return [
        _year_sheets(model=model),
        _year_1948(model) + [_spilled_1948(model)],
        _year_sheets(5, model=model) + [_sheet(("y", "p06"), 950.0, SIZE, page=(PAGE[0], 950), rules=("top", "bottom"),
                                               model=model)],
        _year_sheets(2, model=model),
    ]


@pytest.mark.parametrize("sharing", ["year", "sheet"])
def test_grid_step_halving_changes_no_choice(sharing):
    model = _model(sharing)
    for sheets in _fixtures(model):
        a = year.infer_year(sheets, model)
        b = year.infer_year(sheets, model, step=min(model.sheet_aspect.sds) / year._STEPS_PER_SD / 2)
        assert abs(a.aspect - b.aspect) < 2 * min(model.sheet_aspect.sds) / year._STEPS_PER_SD
        for sh in sheets:
            assert _kinds(a.sheets[sh.sid].sides) == _kinds(b.sheets[sh.sid].sides)
            for s in year.SIDE_ORDER:
                assert a.sheets[sh.sid].sides[s].certainty == pytest.approx(b.sheets[sh.sid].sides[s].certainty,
                                                                            abs=1e-3)


def _plain_terms(sh, model, a):
    """L^k(a) by a plain sum over every combo (`year` module docstring)."""
    pw, ph = sh.on("width"), sh.on("height")
    X, Y = sh.page_side("width"), sh.page_side("height")
    e = np.log(pw.d)[:, None] - np.log(ph.d)[None, :]
    q = pw.q[:, None] + ph.q[None, :]
    cw, ch = pw.censored[:, None], ph.censored[None, :]
    rr_extra = 0.5 * (np.log(X / pw.d)[:, None] + np.log(Y / ph.d)[None, :])
    out = []
    for s in model.sheet_aspect.sds:
        x = e[..., None] - a
        t = np.where((~cw & ~ch)[..., None], norm.logpdf(x, 0.0, s) + rr_extra[..., None],
                     np.where((cw & ~ch)[..., None], norm.logcdf(-x / s),
                              np.where((~cw & ch)[..., None], norm.logcdf(x / s), 0.0)))
        out.append(logsumexp((q[..., None] + t).reshape(-1, len(a)), axis=0))
    return np.array(out)


def test_binned_sheet_terms_match_the_plain_sums():
    # the spilled 1948 sheet (both-ruled, cut and doubly cut combos), at the lattice points within 6 sds of the
    # combos' aspects; and halving the step moves them toward the plain sums
    model = _model()
    sh = _spilled_1948(model)
    c = year._combos(sh)
    errs = []
    for f in (1, 2):
        lat = year._lattice([c.e_range()], model.year_aspect, model.sheet_aspect,
                            min(model.sheet_aspect.sds) / year._STEPS_PER_SD / f)
        got = year._sheet_terms(c, lat, model.sheet_aspect)[:, 1 if lat.low else 0:][:, :lat.n]
        pts = lat.pts
        want = _plain_terms(sh, model, pts)
        near = np.abs(pts[:, None] - np.log(sh.width.d[0] / sh.height.d)[None, :]).min(axis=1) < 6 * max(
            model.sheet_aspect.sds)
        errs.append(np.abs(got[:, near] - want[:, near]).max())
    assert errs[0] < 0.02 and errs[1] < errs[0]


def test_choice_tables_match_plain_integrals():
    # the tables against plain sums over the lattice cells (tail cells: their limits), at e between their points,
    # within 30 nats of each table's largest value: close at the default step and closer at half of it
    model = _model()
    sheets = _year_sheets(model=model)
    combos = [year._combos(sh) for sh in sheets]
    fam = model.sheet_aspect
    e = np.linspace(-0.04, 0.04, 37)
    errs = []
    for f in (1, 2):
        lat = year._lattice([c.e_range() for c in combos], model.year_aspect, fam,
                            min(fam.sds) / year._STEPS_PER_SD / f)
        lw = (np.log(fam.weights)[:, None] + lat.lprior[None, :]
              + sum(year._sheet_terms(c, lat, fam) for c in combos[1:]))
        tab = year._choice_tables(lw, lat, fam, -0.05, 0.05)
        a, on = year._cells_a(lat)
        err = 0.0
        for kind, kern in (("rr", lambda x, s: norm.logpdf(x, 0, s)), ("cr", lambda x, s: norm.logcdf(-x / s)),
                           ("rc", lambda x, s: norm.logcdf(x / s))):
            want = logsumexp([lw[k][None, on] + kern(e[:, None] - a[None, on], s) for k, s in enumerate(fam.sds)],
                             axis=(0, 2))
            tails = [lw[:, 0]] if kind == "rc" and lat.low else [lw[:, -1]] if kind == "cr" and lat.high else []
            want = np.logaddexp(want, logsumexp(tails)) if tails else want
            got = year._interp_log(e, *tab[kind])
            near = want > want.max() - 30
            err = max(err, float(np.abs(got - want)[near].max()))
        errs.append(err)
    assert errs[0] < 0.05 and errs[1] < errs[0]
