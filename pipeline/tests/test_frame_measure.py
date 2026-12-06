"""Tests for `measure`: reading labels, the border model's families and counts, and the year's frame shape (aspect
spread, the years' aspects). "Table row" numbers come from "Measured values the tests draw from" in
docs/superpowers/plans/2026-12-03-frame-from-network-border.md."""
import dataclasses
import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import approx_fprime
from scipy.special import logsumexp
from scipy.stats import norm

from sfzmaps.frame import measure, spreads
from synthetic_frame import LABEL_SCATTER, SIDES, gaussian, make_border_page, measured_model, synthetic_label

# frame offsets: top 81 px (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # table row "fitted side about the labelled side": median +1.9 px inward, sd 9.5 px

# measured pages: 900 x 1200 px with make_page's frame offsets
SMALL = (900, 1200)
SMALL_OFFS = {"top": 40.0, "bottom": 70.0, "left": 90.0, "right": 75.0}
RADIUS = round(0.0437 * 1200)                       # table row "fillet radius": share 0.0437 of the long side
BOX = (round(0.109 * 1200), round(0.117 * 1200))    # a synthetic box, smaller than the labelled ones (BOX_DEPTHS)

# page kinds: 0 four fillets; 1 a box at the bottom right; 2 the right side the page edge; 3 the top side the page
# edge with a box at the top right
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
    """Page k's kind, cycled so every kind falls in every fold (fold k % 4)."""
    return _KINDS[(k + k // 4) % 4]


def _pages(n):
    """n synthetic labelled pages (sid, lum, p, label polygon): each side's border offset drawn from N(+1.9, 9.5)."""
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


def _measured(pages, folds=None):
    """`measure.page_measure` of (sid, lum, p, polygon) pages (fold k % 4 unless `folds`), with their side rows about
    the network's rectangle under the pages' fitted `point_side` (as `run.fit_border`)."""
    ms = [measure.page_measure(sid, k % 4 if folds is None else folds[k], p, poly, lum)
          for k, (sid, lum, p, poly) in enumerate(pages)]
    ps = measure.fit_point_side(ms).point_side
    return [measure.with_side_rows(m, lum, p, ps) for m, (_, lum, p, _) in zip(ms, pages)]


@pytest.fixture(scope="module")
def pages12():
    """12 measured synthetic pages in 4 folds."""
    return _measured(_pages(12))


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
    # vertices jittered by LABEL_SCATTER: square corners stay square, the box and fillet are still read (the radius
    # is not asserted: it moves ~2.4x a vertex's radial error)
    poly = synthetic_label(1200, 900, phi=0.5, offsets=SMALL_OFFS, top_left="fillet", r=RADIUS,
                           bottom_right=("box", *BOX), right_page_edge=True, scatter=LABEL_SCATTER, seed=seed)
    lf = measure.label_frame(poly, SMALL)
    assert {c: lf.corners[c].kind for c in lf.corners} == {
        ("top", "left"): "fillet", ("top", "right"): "square", ("bottom", "left"): "square",
        ("bottom", "right"): "box"}


def test_label_bow_points_are_not_a_fillet():
    poly = synthetic_label(2400, 1800, phi=0.0, offsets=OFFS, bow_points=6.5)          # points along a 95th-pct bow
    assert all(c.kind == "square" for c in measure.label_frame(poly, (1800, 2400)).corners.values())


def test_a_box_standing_off_a_page_edge_corner_is_a_box():                 # 1980-1990-zoning p01's inset
    # an inset on the right page edge, 0.079 of the long side below the top, 0.195 x 0.243 of it (p01: 403, 996 x 1237
    # of 5100), the blank paper above it labelled as map: the corner box takes that paper too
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
    # 1948/8 (6204 x 4763 px): the paper's top edge slants from the scan's edge at x = 2480 to 8 px down at the right
    # (background 3, 6, 8 rows at x = 3300, 3900, 4700); the hand's top side follows it 4-7 px inside; every other
    # side is the scan's edge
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
    # moving the page-edge sides' points does not change point_side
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
    # the drawn radius as a share of the frame's long side (its width), within the within-page spread
    assert abs(m.radius.mean[0] - np.log(RADIUS / (SMALL[1] - SMALL_OFFS["left"] - SMALL_OFFS["right"]))) \
        < m.radius_within


def test_a_heavy_tailed_point_family_is_centred_on_its_core():
    # a sharp core (sd 0.58 px, 17%) with 3.6% of the weight 219 px inside the map: the mean lies ~12 px off the
    # core, the median within 0.3 px
    fam = measure.Family("px", (0.167, 0.42, 0.21, 0.036, 0.167), (0.45, 5.3, -10.1, 218.7, 27.2),
                         (0.58, 7.97, 6.67, 152.33, 90.98))
    got, m = measure._centred(fam)
    below = sum(w * norm.cdf(-mu / sd) for w, mu, sd in zip(got.weights, got.means, got.sds))
    assert below == pytest.approx(0.5, abs=1e-9)
    assert abs(got.means[0]) < got.sds[1]                       # the core stays within the bulk's spread of 0


def test_measures_round_trip(tmp_path, pages12):
    sid, lum, p, poly = _pages(1)[0]
    m = measure.page_measure(sid, 0, p, poly, lum, turned=True)
    ms = [measure.with_side_rows(m, lum, p, measure.fit_point_side(pages12).point_side)]
    measure.save_measures(tmp_path / "m.npz", ms)
    got = measure.load_measures(tmp_path / "m.npz")
    assert got[0].turned and set(got[0].rule_sides) == set(ms[0].rule_sides) == set(SIDES)  # page 0: four rules
    for s, r in ms[0].rule_sides.items():
        q = got[0].rule_sides[s]
        assert (q.n_span, q.frame) == (r.n_span, r.frame) and len(r.piece_len) > 0
        for key in ("piece_len", "piece_slope", "piece_bow"):
            np.testing.assert_array_equal(getattr(q, key), getattr(r, key))
    assert set(got[0].side_rows) == set(SIDES)
    for s, r in ms[0].side_rows.items():
        q = got[0].side_rows[s]
        assert (q.n_span, q.extent, q.net, q.label, q.edge, q.paper) == (r.n_span, r.extent, r.net, r.label, r.edge,
                                                                         r.paper)
        for key in ("k", "face", "reading"):
            np.testing.assert_array_equal(getattr(q, key), getattr(r, key))
    assert measure.fit_border_model(got) == measure.fit_border_model(ms)


def test_rule_sides_find_each_side_s_frame_rule():
    # the synthetic page's 5 px frame rule just outside each side covers its span; the 15 px bar further out is
    # among the other lines; a full-length straight rule's pieces lie along it
    sid, lum, p, poly = _pages(4)[2]                       # kind 2: the right side on the page edge, square corners
    lf = measure.label_frame(poly, SMALL, lum)
    rs = measure.rule_sides(lf, lum)
    assert set(rs) == {"top", "bottom", "left"}
    for r in rs.values():
        assert r.frame / r.n_span > 0.99
        assert np.all(np.abs(r.piece_slope) < 0.05)


# ---------------------------------------------------------------------------------------------- the year's frame shape

# three series' frames on 900 x 1200 px pages: A 1035 x 790 px, B 400 px narrower and 220 px lower, C 200 px
# narrower and 40 px lower; each sheet's sides moved by N(0, YEAR_JITTER) px
SERIES_OFFS = {"A": SMALL_OFFS, "B": {"top": 150.0, "bottom": 180.0, "left": 290.0, "right": 275.0},
               "C": {"top": 60.0, "bottom": 90.0, "left": 190.0, "right": 175.0}}
YEAR_JITTER = 3.0
OVERHANG = 35.0  # px a page edge cuts into its frame: the labelled overhang's median (model.json, 2026-12-05)
# A and B four sheets each, every side ruled
RULED = [("A", ())] * 4 + [("B", ())] * 4
# page edges: A's first sheet on the right, B's second on top, C's first on the left. Sheets with no page edge: A 3,
# B 3, C 1
WITH_EDGE = ([("A", ("right",))] + [("A", ())] * 3 + [("B", ()), ("B", ("top",))] + [("B", ())] * 2
             + [("C", ("left",)), ("C", ())])


def _series_pages(spec):
    """Measured square-cornered pages of `spec` ((series, page-edge sides) per page, fold k % 4); a page-edge side's
    page ends `OVERHANG` px inside where its frame rule would lie."""
    out = []
    for k, (series, edges) in enumerate(spec):
        rng = np.random.default_rng(100 + k)
        offs = {s: (None if s in edges else SERIES_OFFS[series][s] + rng.normal(0.0, YEAR_JITTER)) for s in SIDES}
        h, w = SMALL
        for s in edges:
            cut = round(SERIES_OFFS[series][s] + OVERHANG)
            h, w = (h - cut, w) if s in ("top", "bottom") else (h, w - cut)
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
    # Jeffreys predictive: at least 1/2 / (n + 1) even with no side off, n the frame rules' summed match weight
    m = measure.fit_border_model(pages12)
    n = m.fitted_on["side_picking"]["frame_weight"]
    assert 0.5 / (n + 1) <= m.side_off < 1.0


def test_the_off_share_counts_the_sides_the_uniform_takes():
    # 200 sides at the measured spread and 20 uniform across 900 px: the predictive count is about 20
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(SIDE_MEAN, SIDE_SD, 200), rng.uniform(-450, 450, 20)]
    bg = np.full(len(x), 1 / 900)
    fam, share = measure.fit_family(x, np.arange(len(x)) % 4, "px", bg)
    off = measure._off_share(fam, share, x, bg)
    assert abs(off * (len(x) + 1) - 0.5 - 20) < 5


def _label_aspect(m):
    b = m.label.rect.beta
    return math.log((b["left"] + b["right"]) / (b["top"] + b["bottom"]))


def test_sheet_aspect_is_the_spread_within_series(synthetic_series_measures):
    # the spread within series (3 px of ~800-1000 on each side: under 2% in log aspect), not between them (A and B
    # differ by 0.2); year_aspect the predictive of the two series' mean log aspects
    ms = synthetic_series_measures
    m = measure.fit_border_model(ms)
    assert m.sheet_aspect.scale == "log ratio" and set(m.sheet_aspect.means) == {0.0}
    assert max(m.sheet_aspect.sds) < 0.02 and m.year_sharing in spreads.BorderModel.SHARINGS
    assert m.fitted_on["year"]["series"] == {"A": 4, "B": 4} and m.fitted_on["year"]["values"] == 8
    means = [np.mean([_label_aspect(q) for q in ms if q.sid[0] == s]) for s in ("A", "B")]
    assert m.year_aspect.scale == "log ratio" and m.year_aspect.df == 1.0
    assert m.year_aspect.mean[0] == pytest.approx(np.mean(means))


def test_year_aspect_leaves_out_page_edge_sheets(synthetic_series_measures_with_edge):
    m = measure.fit_border_model(synthetic_series_measures_with_edge)
    assert m.fitted_on["year"]["series"] == {"A": 3, "B": 3, "C": 1}
    assert m.fitted_on["year"]["values"] == 6  # series with two or more sheets
    assert m.year_aspect.df == 2.0


def _axes_measure(sid, width, height, turned=False, fold=0, width_edge=False):
    """A stand-in measure with only what the year code reads: sid, fold, the label's beta and edges, whether the scan
    lies on its side."""
    beta = {"left": -width / 2, "right": -width / 2, "top": -height / 2, "bottom": -height / 2}
    edge = {"left": width_edge, "right": False, "top": False, "bottom": False}
    return SimpleNamespace(sid=sid, fold=fold, turned=turned,
                           label=SimpleNamespace(rect=SimpleNamespace(beta=beta), edge=edge))


def test_a_turned_page_counts_its_upright_aspect():
    # four upright sheets of a ~1000 x 700 px frame and one scan of the same frame lying on its side (699 wide, 998
    # tall): its aspect is the upright frame's, so the spread within the series stays a few px in 700
    ms = [_axes_measure(("S", f"p{k}"), 1000.0 + j, 700.0 - j, fold=k) for k, j in enumerate((0.0, 4.0, -3.0, 2.0))]
    ms.append(_axes_measure(("S", "p4"), 699.0, 998.0, turned=True, fold=4))
    assert measure._aspect(ms[-1]) == pytest.approx(math.log(998.0 / 699.0))
    fam, _, year_aspect, on = measure._year_fields(ms)
    assert on["series"] == {"S": 5} and max(fam.sds) < 0.02
    assert year_aspect is None  # one series: no spread between years


def test_a_scan_at_twice_the_resolution_adds_no_spread():
    # 1921 Section 12: one sheet of a series scanned at twice the resolution of the rest. Its frame is twice as many
    # px each way, its aspect the others': the fit is the same as with it at their resolution
    sizes = [(2154.0, 2788.0), (2150.0, 2790.0), (2157.0, 2785.0), (2152.0, 2791.0)]
    one = [_axes_measure(("S", f"p{k}"), w, h, fold=k) for k, (w, h) in enumerate(sizes)]
    one.append(_axes_measure(("S", "p4"), 2153.0, 2787.0, fold=4))
    two = one[:4] + [_axes_measure(("S", "p4"), 2 * 2153.0, 2 * 2787.0, fold=4)]
    other = [_axes_measure(("T", f"p{k}"), w, h, fold=k) for k, (w, h) in enumerate([(3600, 4800), (3610, 4790)])]
    a, b = measure._year_fields(one + other), measure._year_fields(two + other)
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]


def test_a_page_edge_sheet_has_no_aspect():
    assert measure._aspect(_axes_measure(("S", "p0"), 1000.0, 700.0, width_edge=True)) is None


@pytest.mark.parametrize("sds", [(0.000288, 0.000953, 0.00206, 0.00852, 0.0809),
                                 (1e-8, 0.000953, 0.00206, 0.00852, 1e8)])
def test_a_sheet_shared_size_likelihood_is_the_sum_over_every_assignment(sds):
    # five log sizes: the integral over the year's log size is the exact sum over the 5^5 component assignments (each
    # a Gaussian integral), and its gradient is the likelihood's; at the measured year-size spreads (`_w_grid`) and
    # at spreads an optimiser's line search can try (1e-8 .. 1e8: adaptive, `_size_ll_quad`)
    sds = np.array(sds)
    lw = np.log(np.array([0.12, 0.2, 0.3, 0.25, 0.13]))
    x = np.array([0.0012, -0.0005, 0.0003, 0.021, -0.0009])
    total = []
    for a in itertools.product(range(len(sds)), repeat=len(x)):
        p = 1 / sds[list(a)] ** 2
        m = (p * x).sum() / p.sum()
        total.append(lw[list(a)].sum() - 2 * math.log(2 * math.pi) + 0.5 * np.log(p).sum() - 0.5 * math.log(p.sum())
                     - 0.5 * (p * (x - m) ** 2).sum())
    got, grad = measure._size_ll(x, lw, sds, "sheet", grad=True)
    assert got == pytest.approx(float(logsumexp(total)), abs=1e-11)
    th = np.r_[lw, np.log(sds)]
    num = approx_fprime(th, lambda t: measure._size_ll(x, t[:5] - logsumexp(t[:5]), np.exp(t[5:]), "sheet"), 1e-6)
    np.testing.assert_allclose(grad, num, atol=1e-4)


def _draw(fam, rng):
    j = rng.choice(len(fam.weights), p=fam.weights)
    return rng.normal(fam.means[j], fam.sds[j])


def _reading_sides(model, copies, n_sides=60, seed=0):
    """Ruled sides about a network side at 0 (no paper edge): the frame rule at the label, net - label ~ fit_side;
    other lines inward at the measured line rate and a few outward; readings drawn from the measured families by
    where each line lies; every line repeated `copies` times."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_sides):
        label = -_draw(model.fit_side, rng)
        face = np.r_[label, label + rng.uniform(1, 1500, rng.poisson(model.line_rate * 1500)),
                     label - rng.uniform(1, 300, 3)]
        x = [_draw(getattr(model, f"read_{'inside' if f > label else 'outside'}_net_{'in' if f > 0 else 'out'}"),
                   rng) for f in face]
        reading = np.clip(1 / (1 + np.exp(-np.array(x))), 1e-6, 1 - 1e-6)
        k = np.r_[4000, rng.integers(1, 4001, len(face) - 1)]
        rows = measure.SideRows(4000, 6000.0, 0.0, float(label), False, None, np.repeat(k, copies),
                                np.repeat(face, copies), np.repeat(reading, copies))
        out.append(SimpleNamespace(side_rows={"top": rows}))
    return out


def test_the_reading_power_discounts_lines_that_repeat_one_reading():
    # every line twice (one printed feature read as two lines): the summed reading ratio doubles and the measured
    # power halves, so the side picking is unchanged
    model = dataclasses.replace(measured_model(), reading_power=None, fitted_on={"side_picking": {
        "match": gaussian("px", 0.0, 2.0).to_json(), "match_uniform_share": 0.0}})
    one, rec = measure._reading_power(_reading_sides(model, 1), model)
    two, _ = measure._reading_power(_reading_sides(model, 2), model)
    assert one > 0 and rec["sides"] == 60
    assert two == pytest.approx(one / 2, rel=1e-4)
