"""`shape`: the frame from the network's rectangle, its corners and blocks, end to end on synthetic pages. Numbers come
from the measured-values table (`synthetic_frame`) unless a comment says otherwise."""
import math

import cv2
import numpy as np
import pytest
from scipy import ndimage as ndi
from synthetic_frame import SIDES, make_border_page, make_page, measured_model

from sfzmaps.frame import corners, layout, shape, sumrect
from sfzmaps.frame import decide as pixel
from sfzmaps.frame.blocks import BlockBounds
from sfzmaps.frame.border import Rect

# frame offsets, px: top 81 (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
# the generators' legend (150 x 110 px) and badge (60 px across), widened by half
BOUNDS = BlockBounds(rect_max=(225.0, 165.0), ellipse_max=(90.0, 90.0))
PARAMS = shape.Params(lam_block=1e3)  # `run.PARAMS`


def _patch_logits(p):
    """One head's patch logits of page chances `p`: log of each patch's mean chances on the network's grid."""
    rows, cols = layout.grid(p.shape[1:])
    return [np.log(np.stack([cv2.resize(np.ascontiguousarray(c), (cols, rows), interpolation=cv2.INTER_AREA)
                             for c in p])).astype(np.float32)]


def _cut(lum, p, model=None, maps=1):
    """`shape.decide` after `shape.page_pass` on the rectangle of `p`'s patch logits, the learned chances = `p`."""
    model = model or measured_model()
    got = sumrect.fit(_patch_logits(p), 1.0, lum.shape)
    page = shape.page_pass(None if got is None else got.rect, p, p, lum, model)
    return shape.decide(p, p, lum, model, PARAMS, BOUNDS, maps, page=page)


def test_a_tilted_frame_is_cut_with_one_region_and_only_block_holes():
    lum, p, tr = make_border_page(1800, 2400, 0.4, OFFS, blocks=True)
    dec, cut = _cut(lum, p)
    assert sorted(b.kind for b in cut.blocks) == ["ellipse", "rect"]
    kept = ~dec.deleted
    assert not (dec.outside & dec.removed).any()
    assert ndi.label(kept, structure=np.ones((3, 3)))[1] == 1
    lab, n = ndi.label(dec.deleted)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])) - {0}
    holes = np.isin(lab, [k for k in range(1, n + 1) if k not in border])
    assert holes.any() and (holes <= dec.removed).all()        # the only holes are removed blocks
    # within the network's own resolution: a patch is 2400 / 111 = 21.6 px
    assert (kept ^ (tr["cls"] == 0)).mean() < 0.01
    assert abs(cut.frame.phi - 0.4) < math.degrees(math.atan(1 / 1200)) * 4


def test_the_frame_of_a_rectangle():
    # a side outside the page at its edge's middle is the page edge; a rectangle with no side on the page is the page
    h, w = 900, 1200
    r = Rect(0.3, {"top": -400.0, "bottom": -460.0, "left": -550.0, "right": -500.0}, (h, w))
    fr = shape.frame_of(r)
    c = math.cos(math.radians(0.3))
    assert fr.phi == 0.3 and fr.offset["top"] == pytest.approx(-400 + c * 450)
    assert not fr.framed("bottom") and fr.offset["bottom"] == 0.0
    whole = shape.frame_of(Rect(20.0, {s: -2000.0 for s in SIDES}, (h, w)))
    assert whole.phi == 0.0 and not any(whole.framed(s) for s in SIDES)


def _two_panel_page():
    """Two framed maps side by side: (lum, p, each panel's kept region on the whole page)."""
    edge = {"top": 30.0, "bottom": 30.0, "left": 30.0, "right": 30.0}
    a, b = make_page(300, 400, phi=0.5, offset=edge, seed=8), make_page(300, 400, phi=-0.3, offset=edge, seed=9)
    lum, p = np.hstack([a[0], b[0]]), np.concatenate([a[1], b[1]], axis=2)
    left, right = np.zeros(lum.shape, bool), np.zeros(lum.shape, bool)
    left[:, :400], right[:, 400:] = a[2]["K"], b[2]["K"]
    return lum, p, (left, right)


def test_multi_map_page_keeps_the_per_pixel_decision():
    lum, p_net, panels = _two_panel_page()
    dec, cut = shape.decide(p_net, p_net, lum, measured_model(), PARAMS, BOUNDS, maps=2)
    want = pixel.decide(p_net, lum, 2)
    assert cut is None and (dec.outside == want.outside).all() and (dec.removed == want.removed).all()
    kept = ~dec.deleted
    for K in panels:                                   # both maps kept, the frames deleted
        assert (kept & K).sum() >= 0.999 * K.sum()


def test_a_page_read_all_outside_keeps_the_page():
    lum, _, _ = make_border_page(900, 1200, 0.0, OFFS)
    p = np.broadcast_to(np.array([0.1, 0.9, 0.0], np.float32)[:, None, None], (3, 900, 1200)).copy()
    dec, cut = _cut(lum, p)
    assert not dec.outside.any() and not any(cut.frame.framed(s) for s in SIDES)
    assert all(c.kind == "square" for c in cut.corners.values())


def test_the_least_certain_corner_is_by_log_odds_else_logit():
    # a corner at log odds 0.5 against one with no log odds at certainty 0.6 (logit 0.41); NaN comes first
    def corner(k, certainty, log_odds=None):
        return corners.CornerChoice(k, "square", certainty, log_odds, None, 0.0)

    cs = {k: corner(k, 1.0) for k in shape.CORNERS} | {("top", "left"): corner(("top", "left"), 0.62, 0.5),
                                                       ("bottom", "left"): corner(("bottom", "left"), 0.6)}
    cut = shape.Cut(shape.Frame(), [], [], cs)
    assert cut.least() == ("bottom left", None, 0.6)
    cs[("top", "right")] = corner(("top", "right"), math.nan)
    assert cut.least()[0] == "top right"


def test_frameless_page_only_loses_its_blocks():
    lum, p, tr = make_page(offset=dict.fromkeys(SIDES), blocks=True)
    dec, cut = _cut(lum, p)
    assert not any(cut.frame.framed(s) for s in SIDES) and cut.boxes == []
    assert not dec.outside.any()
    truth = tr["cls"] == 2
    assert (dec.removed & truth).sum() >= 0.999 * truth.sum()
    assert (dec.removed & ~truth).sum() <= 0.05 * truth.sum()


def test_a_one_page_year_decides_its_corners_as_alone():
    lum, p, _ = make_border_page(1800, 2400, 0.0, OFFS, arcs=dict(radius=105, rings=1, gap=10))
    model = measured_model()
    page = shape.page_pass(sumrect.fit(_patch_logits(p), 1.0, lum.shape).rect, p, p, lum, model)
    year = corners.year_corners([page.corners], model)
    _, alone = shape.decide(p, p, lum, model, PARAMS, BOUNDS, page=page)
    _, in_year = shape.decide(p, p, lum, model, PARAMS, BOUNDS, page=page, year_corners=year)
    assert {c: (g.kind, g.radius) for c, g in alone.corners.items()} == \
        {c: (g.kind, g.radius) for c, g in in_year.corners.items()}
    assert in_year.year == {"p_round": year.p_round} and alone.year is None
