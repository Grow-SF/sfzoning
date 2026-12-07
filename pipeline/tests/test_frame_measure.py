"""Tests for `measure`: reading labels, the border model's families and counts. "Table row" numbers come from
"Measured values the tests draw from" in docs/superpowers/plans/2026-12-03-frame-from-network-border.md."""
import cv2
import numpy as np
import pytest
from scipy.stats import norm

from sfzmaps.frame import layout, measure, sumrect
from synthetic_frame import LABEL_SCATTER, SIDES, make_border_page, synthetic_label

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


def _rect(p):
    """The page's rectangle (`sumrect.fit`) from one head's patch logits: log of each patch's mean chances."""
    rows, cols = layout.grid(p.shape[1:])
    z = np.log(np.stack([cv2.resize(np.ascontiguousarray(c), (cols, rows), interpolation=cv2.INTER_AREA) for c in p]))
    return sumrect.fit([z.astype(np.float32)], 1.0, p.shape[1:]).rect


def _measured(pages, folds=None):
    """`measure.page_measure` of (sid, lum, p, polygon) pages (fold k % 4 unless `folds`), each with its rectangle
    from its chances (as `run.border_measure`)."""
    return [measure.page_measure(sid, k % 4 if folds is None else folds[k], p, poly, lum, _rect(p))
            for k, (sid, lum, p, poly) in enumerate(pages)]


@pytest.fixture(scope="module")
def pages12():
    """12 measured synthetic pages in 4 folds."""
    return _measured(_pages(12))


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
                                         m.outline_len, m.pieces, m.outline, m.strokes, m.rect))
    assert any((m.resid != q.resid).any() for m, q in zip(ms, moved))
    assert measure.fit_border_model(moved).point_side == measure.fit_border_model(ms).point_side


def test_border_model_recovers_the_drawn_spreads(pages12):
    m = measure.fit_border_model(pages12)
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
    ms = pages12[:3] + [measure.PageMeasure(*[getattr(pages12[3], f) for f in ("sid", "fold", "shape", "label",
                                                                            "points", "part", "side", "resid",
                                                                            "outline_len", "pieces", "outline",
                                                                            "strokes")], None)]
    measure.save_measures(tmp_path / "m.npz", ms)
    got = measure.load_measures(tmp_path / "m.npz")
    assert [g.rect for g in got] == [m.rect for m in ms] and got[3].rect is None
    assert measure.fit_border_model(got) == measure.fit_border_model(ms)
