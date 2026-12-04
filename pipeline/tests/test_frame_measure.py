"""What the training frames measure (`measure`): a label's own rectangle, page edges and corner kinds, and from the
network's held-out border on labelled pages the spreads, shares, counts and sizes the frame decision uses. Every
number below is a row of the plan's "Measured values the tests draw from" table unless a comment says otherwise."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from sfzmaps.frame import measure, spreads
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
    # vertices moved by the measured hand scatter (LABEL_SCATTER, frame-facts 4b): a jittered square corner is not a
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


def test_measures_saved_without_the_arc_strokes_are_refused(tmp_path):
    """Measures saved before the printed-arc strokes were measured would fit both coverage families as None: an
    error, not a silent model."""
    import json

    sid, lum, p, poly = _pages(1)[0]
    measure.save_measures(tmp_path / "m.npz", [measure.page_measure(sid, 0, p, poly, lum)])
    with np.load(tmp_path / "m.npz") as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))
    for d in meta:
        del d["strokes"]                                        # as the round-1 measures were saved
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(tmp_path / "old.npz", **arrays)
    with pytest.raises(ValueError, match="strokes"):
        measure.load_measures(tmp_path / "old.npz")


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
    # the free size: log(frame / page side) over the frames ruled on both sides of the axis; no labelled sheet differs
    # from its year's frame: the Jeffreys predictive of a count of 0
    ms = synthetic_series_measures_with_edge
    m = measure.fit_border_model(ms)
    widths = [-(q.label.rect.beta["left"] + q.label.rect.beta["right"]) for q in ms
              if not (q.label.edge["left"] or q.label.edge["right"])]
    assert m.free_width.df == len(widths) - 1
    assert m.free_width.mean[0] == pytest.approx(np.mean(np.log(np.array(widths) / SMALL[1])))
    assert m.free_height.df == sum(not (q.label.edge["top"] or q.label.edge["bottom"]) for q in ms) - 1
    assert m.exception_share == pytest.approx(0.5 / (len(ms) + 1))


def _axes_measure(sid, width, width_edge=False):
    """A stand-in for a labelled page's measure: only what the year fields read (sid, the label's beta and edges)."""
    beta = {"left": -width / 2, "right": -width / 2, "top": -500.0, "bottom": -500.0}
    edge = {"left": width_edge, "right": False, "top": False, "bottom": False}
    return SimpleNamespace(sid=sid, label=SimpleNamespace(rect=SimpleNamespace(beta=beta), edge=edge))


def test_overhang_is_the_series_size_less_a_page_edge_spacing():
    # ruling C: series S ruled at 1000 and 1010 px (mean 1005); its page-edge widths 960 and 900 cut 45 and 105 px
    # off, 1100 is wider than the series (no overhang: outside the support); T's page-edge width has no ruled sheet
    ms = [_axes_measure(("S", "p0"), 1000.0), _axes_measure(("S", "p1"), 1010.0),
          _axes_measure(("S", "p2"), 960.0, True), _axes_measure(("S", "p3"), 900.0, True),
          _axes_measure(("S", "p4"), 1100.0, True), _axes_measure(("T", "p0"), 700.0, True)]
    p, on = measure.overhang_field(ms)
    ref = spreads.Predictive.of(np.log([45.0, 105.0]), "log px")
    assert p.scale == "log px" and p.df == ref.df
    np.testing.assert_allclose([p.mean[0], p.cov[0][0]], [ref.mean[0], ref.cov[0][0]], rtol=1e-12)
    assert on["values"] == 2
    assert [o[:3] for o in on["outside_support (o <= 0)"]] == [["S", "p4", "width"]]
    assert on["no_reference_sheet"] == [["T", "p0", "width"]]
    assert measure.overhang_field(ms[:3])[0] is None  # one value: no spread to fit
