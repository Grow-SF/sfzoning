"""What the training frames measure (`measure`): a label's own rectangle, page edges and corner kinds, and from the
network's held-out border on labelled pages the spreads, shares, counts and sizes the frame decision uses. Every
number below is a row of the plan's "Measured values the tests draw from" table unless a comment says otherwise."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import norm
from scipy.stats import t as t_dist

from sfzmaps.frame import measure, spreads, year
from synthetic_frame import LABEL_SCATTER, SIDES, make_border_page, synthetic_label

# frame offsets: top 81 px (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # table row "fitted side about the labelled side": median +1.9 px inward, sd 9.5 px

# the measured pages: 900 x 1200 px (make_page's size) with make_page's frame offsets
SMALL = (900, 1200)
SMALL_OFFS = {"top": 40.0, "bottom": 70.0, "left": 90.0, "right": 75.0}
RADIUS = round(0.0437 * 1200)                       # table row "fillet radius": share 0.0437 of the long side
BOX = (round(0.109 * 1200), round(0.117 * 1200))    # table row "box depths": 0.109 and 0.117 of the long side

# the pages' kinds, each drawn on pages of several folds: 0 four fillets; 1 a box at the bottom right; 2 the right side
# the page edge; 3 the top side the page edge, with a box at the top right
_KINDS = (
    dict(page=dict(arcs=dict(radius=RADIUS, rings=1, gap=10)),
         label=dict(top_left="fillet", top_right="fillet", bottom_left="fillet", bottom_right="fillet", r=RADIUS),
         edges=(), corners={"fillet": 4}),
    dict(page=dict(box=dict(corner=("bottom", "right"), du=BOX[0], dv=BOX[1], double=True)),
         label=dict(bottom_right=("box", *BOX)), edges=(), corners={"box": 1, "square": 3}),
    dict(page={}, label={}, edges=("right",), corners={"square": 4}),
    dict(page=dict(box=dict(corner=("top", "right"), du=BOX[0], dv=BOX[1], double=False)),
         label=dict(top_right=("box", *BOX)), edges=("top",), corners={"box": 1, "square": 3}),
)


def _kind(k):
    """Page k's kind: every kind on pages of every fold (folds are k % 4)."""
    return _KINDS[(k + k // 4) % 4]


def _pages(n):
    """n synthetic labelled pages (sid, lum, p, label polygon): the network's border drawn per framed side from the
    measured side spread (+1.9, 9.5), the label drawn on the page's own frame by the label rules."""
    out = []
    h, w = SMALL
    for k in range(n):
        kind = _kind(k)
        offs = {s: (None if s in kind["edges"] else SMALL_OFFS[s]) for s in SIDES}
        drawn = dict(zip(SIDES, np.random.default_rng(k).normal(SIDE_MEAN, SIDE_SD, 4)))
        lum, p, _ = make_border_page(h, w, 0.5, offs, border=drawn, seed=k, **kind["page"])
        poly = synthetic_label(w, h, 0.5, offs, scatter=LABEL_SCATTER, seed=k, **kind["label"])
        out.append((("synthetic", f"p{k:02d}"), lum, p, poly))
    return out


@pytest.fixture(scope="module")
def pages12():
    """12 synthetic labelled pages in 4 folds, border offsets drawn per side from N(+1.9, 9.5), measured."""
    return [measure.page_measure(sid, k % 4, p, poly, lum) for k, (sid, lum, p, poly) in enumerate(_pages(12))]


def _edge_sides(n):
    return sum(len(_kind(k)["edges"]) for k in range(n))


def _drawn_corner_counts(n):
    counts = dict.fromkeys(("square", "box", "fillet"), 0)
    for k in range(n):
        for kind, m in _kind(k)["corners"].items():
            counts[kind] += m
    return counts


def test_label_frame_reads_square_box_fillet_and_page_edges():
    poly = synthetic_label(2400, 1800, phi=0.5, offsets=OFFS, top_left="fillet", r=105,
                           bottom_right=("box", 262, 281), right_page_edge=True)     # vertices every ~30 px on arcs
    lf = measure.label_frame(poly, (1800, 2400))
    assert lf.edge == {"top": False, "bottom": False, "left": False, "right": True}
    assert lf.corners[("top", "left")].kind == "fillet" and abs(lf.corners[("top", "left")].radius - 105) <= 1
    assert lf.corners[("bottom", "right")].kind == "box"
    assert lf.corners[("top", "right")].kind == lf.corners[("bottom", "left")].kind == "square"


@pytest.mark.parametrize("seed", range(3))
def test_label_kinds_hold_under_a_hands_vertex_scatter(seed):
    # vertices moved by a hand's scatter (LABEL_SCATTER, a chosen synthetic value): a jittered square corner is not a
    # tiny box or fillet, and the box and the fillet are still read (the radius is not asserted: at mid-arc the
    # fitted radius moves ~2.4x a vertex's radial error)
    poly = synthetic_label(1200, 900, phi=0.5, offsets=SMALL_OFFS, top_left="fillet", r=RADIUS,
                           bottom_right=("box", *BOX), right_page_edge=True, scatter=LABEL_SCATTER, seed=seed)
    lf = measure.label_frame(poly, SMALL)
    assert {c: lf.corners[c].kind for c in lf.corners} == {
        ("top", "left"): "fillet", ("top", "right"): "square", ("bottom", "left"): "square",
        ("bottom", "right"): "box"}


def test_label_bow_points_are_not_a_fillet():
    poly = synthetic_label(2400, 1800, phi=0.0, offsets=OFFS, bow_points=6.5)          # rule 8 points, bow p95
    assert all(c.kind == "square" for c in measure.label_frame(poly, (1800, 2400)).corners.values())


def test_a_box_standing_off_a_page_edge_corner_is_a_box():                 # 1980-1990-zoning p01's inset
    # an inset touching the right page edge, 0.079 of the page (403 / 5100) below the top page edge, 0.195 x 0.243 of
    # the long side (996 x 1237 / 5100), with the blank paper above it kept as map (the label as drawn): its corner
    # box takes that paper too (the decision cuts the box from the corner, spec section 4)
    h, w = 1800, 2400
    below, along, deep = round(0.079 * w), round(0.195 * w), round(0.243 * w)   # written on whole px, as the label
    poly = [(0.0, 0.0), (w, 0.0), (w, below), (w - deep, below), (w - deep, below + along), (w, below + along),
            (w, h), (0.0, h)]
    lf = measure.label_frame(poly, (h, w))
    got = lf.corners[("top", "right")]
    assert got.kind == "box"
    depth = {s: got.box.inner[s] - lf.rect.beta[s] for s in ("top", "right")}
    assert abs(depth["top"] - (below + along)) <= 1 and abs(depth["right"] - deep) <= 1


def test_a_label_along_a_slanted_paper_edge_is_a_square_corner():         # 1948/8's top right
    # label rule 5: with scanner background beyond the paper the outline runs along the paper's edge. 1948/8 (6204 x
    # 4763 px): the paper's edge at the top runs from the scan's edge at x = 2480 to 8 px down at its right edge
    # (background rows read at x = 3300, 3900, 4700: 3, 6, 8), and the hand's top side follows it 4-7 px inside it
    # (its vertices, as written); every other side is the scan's own edge
    h, w = 6204, 4763
    xs = np.arange(w)
    paper = np.ceil(np.clip((xs - 2480) / (4700 - 2480), 0, None) * 8).astype(int)
    lum = np.full((h, w), 0.93, np.float32)
    lum[np.arange(h)[:, None] < paper[None, :]] = 0.09
    poly = [(0, 0), (2480, 0), (2600, 4), (2700, 6), (3300, 10), (3900, 14), (w, 15), (w, h), (0, h)]
    lf = measure.label_frame(poly, (h, w), lum)
    assert all(lf.edge.values())
    assert all(c.kind == "square" for c in lf.corners.values())


def test_page_edge_sides_do_not_fit_the_side_points(pages12):
    # a page-edge side's border points are the network's region running out to the scan's edge, where the label puts
    # the side: whatever they read, the point family is the framed sides'
    ms = pages12
    moved = []
    for m in ms:
        edge = np.array([m.label.edge[s] for s in SIDES] + [False])
        resid = np.where((m.part == 0) & edge[m.side], np.float32(1000.0), m.resid)
        moved.append(measure.PageMeasure(m.sid, m.fold, m.shape, m.label, m.points, m.part, m.side, resid,
                                         m.outline_len, m.pieces, m.outline, m.strokes))
    assert any((m.resid != q.resid).any() for m, q in zip(ms, moved))
    assert measure.fit_border_model(moved).point_side == measure.fit_border_model(ms).point_side


def test_border_model_recovers_the_drawn_spreads(pages12):
    m = measure.fit_border_model(pages12)
    assert abs(m.fit_side.means[0] - 1.9) < 3 * 9.5 / np.sqrt(48) and 0.6 * 9.5 < m.fit_side.sds[0] < 1.4 * 9.5
    assert m.edge_share == pytest.approx((_edge_sides(12) + 0.5) / 49)          # Jeffreys predictive of the count
    assert m.corner_counts == _drawn_corner_counts(12)
    rounded = sum(_kind(k) is _KINDS[0] for k in range(12))       # kind 0: four fillets of one radius
    assert m.page_counts == {"rounded": rounded, "square": 12 - rounded}
    # one drawn radius per page, read back from labels drawn with the label scatter: the page's radius about it
    assert abs(m.radius.mean[0] - np.log(RADIUS / 1200)) < m.radius_within


def test_a_heavy_tailed_point_family_is_centred_on_its_core():
    # the training pages' side points (scripts/frame_border_measure.py, 2026-12-03): a sharp core of sd 0.58 px holding
    # 17% of the points, and 3.6% of them in a component 210 px inside the map; the mean of such a mixture lies about
    # 8 px off the core, its median on it
    fam = measure.Family("px", (0.167, 0.42, 0.21, 0.036, 0.167), (0.45, 5.3, -10.1, 218.7, 27.2),
                         (0.58, 7.97, 6.67, 152.33, 90.98))
    got, m = measure._centred(fam)
    below = sum(w * norm.cdf(-mu / sd) for w, mu, sd in zip(got.weights, got.means, got.sds))
    assert below == pytest.approx(0.5, abs=1e-9)
    assert abs(got.means[0]) < got.sds[1]                       # the core stays within the bulk's spread of 0


def test_measures_round_trip(tmp_path):
    sid, lum, p, poly = _pages(1)[0]
    ms = [measure.page_measure(sid, 0, p, poly, lum)]
    measure.save_measures(tmp_path / "m.npz", ms)
    assert measure.fit_border_model(measure.load_measures(tmp_path / "m.npz")) == measure.fit_border_model(ms)


# ----------------------------------------------------------------------------------------------- the year's frame size

# three series' frames on pages of make_page's size: A the measured pages' frame (1035 x 790 px), B 400 px narrower
# and 220 px lower, C 200 px narrower and 40 px lower; each sheet's sides drawn about its series' by YEAR_JITTER px
# (the test asks only that the spread is the one within series, a few px, not the hundreds between them)
SERIES_OFFS = {"A": SMALL_OFFS, "B": {"top": 150.0, "bottom": 180.0, "left": 290.0, "right": 275.0},
               "C": {"top": 60.0, "bottom": 90.0, "left": 190.0, "right": 175.0}}
YEAR_JITTER = 3.0
# A and B four sheets each, every side ruled
RULED = [("A", ())] * 4 + [("B", ())] * 4
# A's first sheet has its right side the page edge, B's second its top; C two sheets, one with its left the page
# edge: widths A 3, B 4, C 1 (one ruled width carries no spread), heights A 4, B 3, C 2
WITH_EDGE = ([("A", ("right",))] + [("A", ())] * 3 + [("B", ()), ("B", ("top",))] + [("B", ())] * 2
             + [("C", ("left",)), ("C", ())])
EXPECTED_RULED_VALUES = 3 + 4 + 4 + 3 + 2


def _series_pages(spec):
    """Measured synthetic pages of `spec` ((series, page-edge sides) per page, folds k % 4): each a square-cornered
    frame at its series' offsets, every side moved by a normal draw of `YEAR_JITTER` px."""
    h, w = SMALL
    out = []
    for k, (series, edges) in enumerate(spec):
        rng = np.random.default_rng(100 + k)
        offs = {s: (None if s in edges else SERIES_OFFS[series][s] + rng.normal(0.0, YEAR_JITTER)) for s in SIDES}
        drawn = dict(zip(SIDES, rng.normal(SIDE_MEAN, SIDE_SD, 4)))
        lum, p, _ = make_border_page(h, w, 0.5, offs, border=drawn, seed=k)
        poly = synthetic_label(w, h, 0.5, offs, scatter=LABEL_SCATTER, seed=k)
        out.append(measure.page_measure((series, f"p{k:02d}"), k % 4, p, poly, lum))
    return out


@pytest.fixture(scope="module")
def synthetic_series_measures():
    return _series_pages(RULED)


@pytest.fixture(scope="module")
def synthetic_series_measures_with_edge():
    return _series_pages(WITH_EDGE)


def test_fit_side_has_a_measured_off_share(pages12):
    # the uniform's count's Jeffreys predictive: never below 1/2 over the sides + 1, even with no side off
    m = measure.fit_border_model(pages12)
    n = m.fitted_on["framed_sides_measured"]
    assert 0.5 / (n + 1) <= m.side_off < 1.0


def test_the_off_share_counts_the_sides_the_uniform_takes():
    # 200 sides at the measured side spread and 20 anywhere across a 900 px page: the predictive count is about 20
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, 200), rng.uniform(-450, 450, 20)]
    bg = np.full(len(x), 1 / 900)
    fam, share = measure.fit_family(x, np.arange(len(x)) % 4, "px", bg)
    off = measure._off_share(fam, share, x, bg)
    assert abs(off * (len(x) + 1) - 0.5 - 20) < 5


def test_year_size_is_the_spread_within_series(synthetic_series_measures):
    # two series 400 x 220 px apart, each sheet's sides +-3 px: the spread is a few px, not the hundreds between
    m = measure.fit_border_model(synthetic_series_measures)
    assert max(m.year_size.sds) < 20
    assert m.fitted_on["year_size"]["series"] == {"A": {"width": 4, "height": 4}, "B": {"width": 4, "height": 4}}


def test_year_size_leaves_out_page_edge_axes(synthetic_series_measures_with_edge):
    m = measure.fit_border_model(synthetic_series_measures_with_edge)
    assert m.fitted_on["year_size"]["values"] == EXPECTED_RULED_VALUES
    assert m.fitted_on["year_size"]["series"] == {"A": {"width": 3, "height": 4}, "B": {"width": 4, "height": 3},
                                                  "C": {"width": 1, "height": 2}}


def test_free_size_and_exception_share(synthetic_series_measures_with_edge):
    # the free size: log(frame / page side) over the frames ruled on both sides of the axis. The exception share and
    # the overhang are the year model's joint fit: here the three page-edge sheets run their frame out to the page
    # edge, 70-180 px past their series' frame (x = W_ref - d < 0, kept as data), so h is fitted on them and they
    # are exceptions, as is C's other sheet (its year seen only through the far-off p08); A's and B's
    # ruled sheets share, and e is the expected count's Jeffreys predictive at its fixed point
    ms = synthetic_series_measures_with_edge
    m = measure.fit_border_model(ms)
    widths = [-(q.label.rect.beta["left"] + q.label.rect.beta["right"]) for q in ms
              if not (q.label.edge["left"] or q.label.edge["right"])]
    assert m.free_width.df == len(widths) - 1
    assert m.free_width.mean[0] == pytest.approx(np.mean(np.log(np.array(widths) / SMALL[1])))
    assert m.free_height.df == sum(not (q.label.edge["top"] or q.label.edge["bottom"]) for q in ms) - 1
    on = m.fitted_on["exception_share"]
    edged = {f"{q.sid[0]}/{q.sid[1]}" for q in ms if any(q.label.edge.values())}
    assert isinstance(m.overhang, spreads.OverhangTable) and len(edged) == 3
    assert m.fitted_on["overhang"]["values"] == 3 and all(v[3] < 0 for v in m.fitted_on["overhang"]["by_value"])
    assert edged <= set(on["exceptions (P(shares) < 1/2)"])
    assert all(p > 0.99 for sid, p in on["p_shares"].items() if sid[0] in "AB" and sid not in edged)
    n = on["sheets"]
    assert n == len(on["p_shares"]) == len(ms)
    assert m.exception_share == pytest.approx((sum(1 - p for p in on["p_shares"].values()) + 0.5) / (n + 1),
                                              abs=1e-11)


def test_exception_share_is_the_zero_count_value_when_every_sheet_shares(synthetic_series_measures):
    # every labelled sheet within a few px of its series' frame: the expected count is ~0 and e its Jeffreys value
    m = measure.fit_border_model(synthetic_series_measures)
    n = len(synthetic_series_measures)
    assert m.fitted_on["exception_share"]["sheets"] == n
    assert m.fitted_on["exception_share"]["exceptions (P(shares) < 1/2)"] == []
    assert 0.0 <= m.exception_share * (n + 1) - 0.5 < 0.01  # an expected count of exceptions under 1/100


def _axes_measure(sid, width, width_edge=False, height=1000.0, page=(1300, 1300)):
    """A stand-in for a labelled page's measure: only what the year fields read (sid, the label's beta and edges, the
    page's shape)."""
    beta = {"left": -width / 2, "right": -width / 2, "top": -height / 2, "bottom": -height / 2}
    edge = {"left": width_edge, "right": False, "top": False, "bottom": False}
    return SimpleNamespace(sid=sid, shape=page, label=SimpleNamespace(rect=SimpleNamespace(beta=beta), edge=edge))


TIGHT = spreads.Family("px", (1.0,), (0.0,), (3.0,))  # a tight year: sheets within a few px of its frame
FREE = {"width": spreads.Predictive("log share", 41.0, (math.log(1000 / 1300),), ((0.18 ** 2,),)),
        "height": spreads.Predictive("log share", 43.0, (math.log(1000 / 1300),), ((0.11 ** 2,),))}


def _shares_series(off=None):
    """Two series of labelled sheets at 1000 x 1000 px +- 2, S with six sheets and T with four; `off`: S's last
    sheet's width instead."""
    jit = (0.0, 2.0, -2.0, 1.0, -1.0, 0.5)
    ms = [_axes_measure(("S", f"p{k}"), 1000.0 + jit[k], height=1000.0 - jit[k]) for k in range(6)]
    ms += [_axes_measure(("T", f"p{k}"), 1000.0 - jit[k], height=1000.0 + jit[k]) for k in range(4)]
    if off is not None:
        ms[5] = _axes_measure(("S", "p5"), off)
    return ms


def test_exception_share_counts_a_sheet_far_off_its_year():
    # S's sixth sheet 300 px wider than its year (a tight one): an exception, counted; the rest share
    ms = _shares_series(off=1300.0)
    e, on = measure.exception_share_field(ms, TIGHT, FREE, None)
    zero = 0.5 / (len(ms) + 1)
    assert on["exceptions (P(shares) < 1/2)"] == ["S/p5"]
    assert e == pytest.approx((1 + 0.5) / (len(ms) + 1), rel=1e-3)  # one exception, all others sharing
    assert e > 2 * zero
    assert e == pytest.approx((sum(1 - p for p in on["p_shares"].values()) + 0.5) / (len(ms) + 1), abs=1e-11)


def test_exception_share_where_all_share_and_a_lone_sheet_changes_nothing():
    ms = _shares_series()
    e, on = measure.exception_share_field(ms, TIGHT, FREE, None)
    assert 0.0 <= e * (len(ms) + 1) - 0.5 < 0.01  # the zero-count value, an expected count under 1/100
    assert on["exceptions (P(shares) < 1/2)"] == []
    e2, on2 = measure.exception_share_field(ms + [_axes_measure(("U", "p0"), 900.0)], TIGHT, FREE, None)
    assert on2["sheets"] == len(ms) and e2 == e  # a lone sheet is left out: it would leave the fixed point as it is


# ------------------------------------------------------------------------------------ the overhang under the year model

def test_overhang_values_keep_every_page_edge_axis():
    # x = W_ref - d is data however it falls; 1100 px is 95 px wider than S's ruled sheets (x <= 0), kept
    ms = [_axes_measure(("S", "p0"), 1000.0), _axes_measure(("S", "p1"), 1010.0),
          _axes_measure(("S", "p2"), 960.0, True), _axes_measure(("S", "p3"), 900.0, True),
          _axes_measure(("S", "p4"), 1100.0, True), _axes_measure(("T", "p0"), 700.0, True)]
    vals, no_ref = measure._overhang_values(ms)
    assert [(v.sid, v.axis, v.n_ref) for v in vals] == [("p2", "width", 2), ("p3", "width", 2), ("p4", "width", 2)]
    np.testing.assert_allclose([v.x for v in vals], [45.0, 105.0, -95.0])
    assert no_ref == [["T", "p0", "width"]]


MU, SIGMA = math.log(60.0), 0.8  # the drawn overhang: median 60 px, log sd 0.8
OH_YEAR = spreads.Family("px", (1.0,), (0.0,), (4.0,))  # the drawn year: sheets 4 px about its frame
OH_FREE = {"width": spreads.Predictive("log share", 41.0, (math.log(4000 / 5000),), ((0.18 ** 2,),)),
           "height": spreads.Predictive("log share", 43.0, (math.log(4000 / 5000),), ((0.11 ** 2,),))}


def _drawn_values(n_groups=10, per=3, seed=7, extra=()):
    """Overhang values drawn from the model: per series one width group of `per` page-edge sheets, o ~ log-normal
    (MU, SIGMA), each sheet's frame its year's plus eps, x = o - eps with eps ~ OH_YEAR's sd sqrt(1 + 1/3) (W_ref the
    mean of three ruled sheets), d = 4000 - x on a 5000 px page; `extra` values appended as (series, x)."""
    rng = np.random.default_rng(seed)
    out = []
    sp = OH_YEAR.sds[0] * math.sqrt(1 + 1 / 3)
    for g in range(n_groups):
        for k in range(per):
            x = float(np.exp(rng.normal(MU, SIGMA)) - rng.normal(0.0, sp))
            out.append(measure.OverhangValue(f"s{g}", f"p{k}", "width", x, 4000.0 - x, 3, 5000.0))
    out += [measure.OverhangValue(name, "px", "width", x, 4000.0 - x, 3, 5000.0) for name, x in extra]
    return out


@pytest.fixture(scope="module")
def drawn_fit():
    vals = _drawn_values(extra=(("s0", -3.0),))  # one sheet 3 px wider than W_ref: x <= 0, a value like any other
    return vals, measure.overhang_posterior(vals, OH_YEAR, OH_FREE, 0.02)


def test_overhang_posterior_recovers_the_drawn_overhang(drawn_fit):
    vals, (h, info, grid, lik) = drawn_fit
    assert any(v.x <= 0 for v in vals) and info["values"] == len(vals)  # no value dropped
    (m_mu, m_ls), (s_mu, s_ls) = info["posterior_mean (mu, log sigma)"], info["posterior_sd (mu, log sigma)"]
    assert abs(m_mu - MU) < 2 * s_mu and abs(m_ls - math.log(SIGMA)) < 2 * s_ls
    assert h.scale == "log px" and len(h.weights) == info["components"] > 1
    assert sum(h.weights) == pytest.approx(1.0, abs=1e-12)
    q10, q50, q90 = info["o_quantiles (10, 50, 90)"]
    assert q10 < 60.0 < q90 and q50 == pytest.approx(60.0, rel=0.3)
    assert max(info["edge_cells_over_largest (mu down, mu up, log sigma down, log sigma up)"]) < measure.year._EPS


def test_overhang_posterior_grid_refinement_and_padding_move_nothing(drawn_fit):
    # computational: halving every step (o-cells, x-cells, the locating grids, the final grid) moves h's quantiles by
    # under 1e-4 of their value (measured: 4.9e-5, and 1.4e-5 at the next halving; on the real labels each of the
    # x-cells and o-cells moved them ~5e-4 a halving), and padding the final grid by three sds each side (a superset
    # of its points) by nothing
    vals, (h, info, _, _) = drawn_fit
    q = np.array(info["o_quantiles (10, 50, 90)"])
    _, fine, _, _ = measure.overhang_posterior(vals, OH_YEAR, OH_FREE, 0.02, fine=2.0)
    np.testing.assert_allclose(fine["o_quantiles (10, 50, 90)"], q, rtol=1e-4)
    _, padded, _, _ = measure.overhang_posterior(vals, OH_YEAR, OH_FREE, 0.02, pad=3.0)
    np.testing.assert_allclose(padded["o_quantiles (10, 50, 90)"], q, rtol=1e-12)
    assert padded["components"] == info["components"]


@pytest.mark.parametrize("mu, ls", [(4.1, -0.2), (2.0, 1.5), (-30.0, 3.5), (4.0, 12.0)])
def test_the_jeffreys_prior_matches_a_plain_fisher_information(drawn_fit, mu, ls):
    # sqrt det I(mu, log sigma) against I taken plainly: each x-cell's chance from h's o-cell masses (norm.cdf
    # differences) and its derivatives by central differences in (c, t) = (-mu / S, log sigma), S = sqrt(sigma^2 + 1)
    # (I(mu, log sigma)'s determinant is I(c, t)'s over the Jacobian S squared; in (mu, log sigma) central differences
    # cannot resolve the nearly rank-one I far out), at the peak, wider, far down a ridge (mu -> -inf with sigma ~
    # |mu|) and far up in sigma
    _, (_, _, _, lik) = drawn_fit
    e = 0.02
    lo = np.log(lik.edges[1:])

    def chances(c, t):
        sig = math.exp(t)
        cdf = norm.cdf((lo + c * math.sqrt(sig * sig + 1)) / sig)
        mass = np.r_[cdf[0], np.diff(cdf)]
        return [mass @ ((1 - e) * kf + e * kg) for kf, kg in zip(lik.kf, lik.kg)]

    c0 = -mu / math.sqrt(math.exp(2 * ls) + 1)
    d = 1e-6
    i = np.zeros((2, 2))
    for p, cm, cp, tm, tp in zip(chances(c0, ls), chances(c0 - d, ls), chances(c0 + d, ls), chances(c0, ls - d),
                                 chances(c0, ls + d)):
        g = np.stack([(cp - cm) / (2 * d), (tp - tm) / (2 * d)])
        ok = p > 1e-12
        i += (g[:, ok] / p[ok]) @ g[:, ok].T
    plain = 0.5 * math.log(np.linalg.det(i)) - 0.5 * math.log(math.exp(2 * ls) + 1)
    assert lik.log_prior(np.array([mu]), np.array([ls]), e)[0] == pytest.approx(plain, abs=1e-3)


def test_overhang_posterior_sums_match_a_plain_integral(drawn_fit):
    # the o-cell sums of (f' * h)(x) and (g * h)(d) at the posterior mean against plain sums over log o
    vals, (h, info, grid, lik) = drawn_fit
    mu, ls = info["posterior_mean (mu, log sigma)"]
    t = lik.terms(np.array([mu]), np.array([ls]))[0]
    u = np.arange(mu - 12 * math.exp(ls), mu + 12 * math.exp(ls), 1e-4)
    lh = norm.logpdf(u, mu, math.exp(ls)) + math.log(1e-4)
    sp = OH_YEAR.sds[0] * math.sqrt(1 + 1 / 3)
    f = OH_FREE["width"]
    for i in (0, 7, len(vals) - 1):
        v = vals[i]
        share = logsumexp(lh + norm.logpdf(np.exp(u) - v.x, 0.0, sp))
        s = np.log((v.d + np.exp(u)) / v.page)
        exc = logsumexp(lh + t_dist.logpdf(s, f.df, f.mean[0], math.sqrt(f.cov[0][0])) - np.log(v.d + np.exp(u)))
        np.testing.assert_allclose(t[i], [share, exc], atol=2e-3)


def _grid_log_mass(lik, grid, e):
    return float(logsumexp(measure._oh_post(lik, grid, e) + grid.lj))


@pytest.mark.parametrize("case", ["drawn", "loose"])
def test_overhang_posterior_is_proper_as_its_grid_widens(drawn_fit, case):
    # the posterior's mass beyond its grid is negligible: widening the grid six units each side (each parameter's
    # reach from the peak about e^6 = 400 times further) adds under 1e-12 of it. "loose": a loose year (sd 160 px)
    # explains overhangs of 35-250 px with no overhang at all, so the likelihood keeps a sizeable plateau where h
    # degenerates (a 1/sigma prior's posterior is improper there); the Jeffreys prior of the observation vanishes there
    if case == "drawn":
        vals, (_, info, grid, lik) = drawn_fit
        year_size = OH_YEAR
    else:
        year_size = spreads.Family("px", (1.0,), (0.0,), (160.0,))
        vals = [measure.OverhangValue("s", f"p{k}", "width", x, 4000.0 - x, 1, 5000.0)
                for k, x in enumerate((250.0, 90.0, 120.0, 35.0, 145.0))]
        _, info, grid, lik = measure.overhang_posterior(vals, year_size, OH_FREE, 0.02)
        assert info["likelihood_plateau_over_its_peak_on_the_grid"] > 1e-3
    _, _, wide, _ = measure.overhang_posterior(vals, year_size, OH_FREE, 0.02, pad=6.0, lik=lik)
    assert set(zip(grid.mu, grid.ls)) <= set(zip(wide.mu, wide.ls))
    assert _grid_log_mass(lik, wide, 0.02) - _grid_log_mass(lik, grid, 0.02) < 1e-12


def _total(tab):
    """A table's total mass: its cells' and the mass beyond them."""
    return math.exp(np.logaddexp(logsumexp(tab.log_masses), tab.log_beyond))


def test_year_share_fit_reaches_the_joint_fixed_point():
    # three series of ruled sheets and page-edge sheets cropped 20-120 px inside their year's frame: e and h together
    jit = (0.0, 2.0, -2.0, 1.0)
    ms = [_axes_measure((s, f"p{k}"), 1000.0 + jit[k], height=1000.0 - jit[k]) for s in "STU" for k in range(4)]
    crops = {"S": (20.0, 45.0, 80.0, 35.0, 60.0), "T": (30.0, 60.0, 110.0, 50.0, 90.0),
             "U": (25.0, 70.0, 120.0, 40.0, 55.0)}
    ms += [_axes_measure((s, f"c{k}"), 1000.0 - o, True) for s in crops for k, o in enumerate(crops[s])]
    e, h, on_e, on_h = measure.year_share_fit(ms, TIGHT, FREE)
    assert isinstance(h, spreads.OverhangTable) and on_h["values"] == 15
    assert _total(h) == pytest.approx(1.0, abs=1e-12) and on_h["table_halving_move"] < 1e-5
    assert on_e["exceptions (P(shares) < 1/2)"] == [] and on_e["steps"] < measure._FIXED_POINT_CAP
    step, _ = measure._share_step(measure._labelled_series(ms), len(ms), TIGHT, FREE, h, e)
    assert e == pytest.approx(step, abs=1e-11)  # e is its own step's value given h
    assert 20.0 < on_h["o_quantiles (10, 50, 90)"][1] < 110.0


def test_the_overhang_table_holds_the_mixtures_exact_masses_on_fixed_cells(drawn_fit):
    # the posterior predictive on fixed cells of o: each cell h's mass, against plain normal distribution differences
    # summed over the components (in range); h's total, the mass beyond the page included, is 1; the cells come from
    # the year's spread and the pages, never from h; the first edge is far below a px, the last past the page side
    # plus the year's reach
    _, (h, _, _, _) = drawn_fit
    tab = measure.overhang_table(h, OH_YEAR, 5000.0)
    e = np.asarray(tab.edges)
    want = np.zeros(len(e) - 1)
    lo = np.log(np.maximum(e, 1e-300))
    for w, m, s in zip(h.weights, h.means, h.sds):
        za, zb = (lo[:-1] - m) / s, (lo[1:] - m) / s
        want += w * np.where(za > 0, norm.sf(za) - norm.sf(zb), norm.cdf(zb) - norm.cdf(za))
    want[0] = sum(w * norm.cdf((lo[1] - m) / s) for w, m, s in zip(h.weights, h.means, h.sds))
    fin = want > 1e-300
    np.testing.assert_allclose(np.asarray(tab.log_masses)[fin], np.log(want[fin]), rtol=1e-10, atol=1e-10)
    assert _total(tab) == pytest.approx(1.0, abs=1e-12)
    other = measure.overhang_table(spreads.Family("log px", (1.0,), (2.0,), (0.3,)), OH_YEAR, 5000.0)
    assert other.edges == tab.edges
    reach = max(abs(m) + s * year._Z_EPS for m, s in zip(OH_YEAR.means, OH_YEAR.sds))
    assert e[1] < 1e-12 and e[-1] >= 5000.0 + reach
    assert np.allclose(np.diff(np.log(e[1:])), measure._OH_DLOG, rtol=1e-9)


def test_the_mixtures_masses_are_exact_in_both_tails():
    # h's mass over spans of o, from 1e-40 px to 1e45 px (beyond float64's range of a plain tail at both ends),
    # against plain normal distribution differences summed over the components where those are in range; spans at
    # o <= 0 hold nothing
    h = spreads.Family("log px", (0.5, 0.3, 0.2), (3.8, 4.4, 3.0), (1.2, 0.9, 1.9))
    o = np.r_[-5.0, 0.0, np.geomspace(1e-40, 1e45, 600)]
    got = measure._mix_log_mass(h, o)
    lo = np.log(np.maximum(o, 1e-300))
    want = np.zeros(len(o) - 1)
    for w, m, s in zip(h.weights, h.means, h.sds):
        za, zb = (lo[:-1] - m) / s, (lo[1:] - m) / s
        want += w * np.where(za > 0, norm.sf(za) - norm.sf(zb), norm.cdf(zb) - norm.cdf(za))
    with np.errstate(divide="ignore"):
        want = np.where(o[1:] > 0, np.log(want), -np.inf)
    assert np.isneginf(got[0]) and np.isneginf(want[0])
    assert np.isfinite(got[1:]).all()  # every span of o > 0 holds mass, in logs, never rounded to 0
    fin = np.isfinite(want) & (want > -700)
    np.testing.assert_allclose(got[fin], want[fin], rtol=1e-12, atol=1e-9)
    assert got[1] < -745 and got[-1] < -745  # beyond float64's range of a plain tail at both ends
