"""`corners`: each corner square, rounded or a box, whichever keeps the most log odds."""
import itertools

import numpy as np
import pytest

from sfzmaps.frame import corners
from sfzmaps.frame.geometry import Frame
from sfzmaps.frame.sumrect import Fit, Lattice

H, W = 120, 100     # page px


def _fit(L, patch=1.0):
    """A `sumrect.Fit` whose rectangle is the whole page lattice of L (cell = page px, tilt 0), network patches
    `patch` px."""
    lat = Lattice.of(0.0, 1.0, 1.0, L.shape)
    cells = (0, lat.nj - 1, 0, lat.ni - 1)
    return Fit(lat.rect(*cells), float(L.sum()), lat, L, cells, (patch, patch))


def _page(cut):
    """L of a map (+1 a cell) whose top-left corner holds the cells `cut(a, b)` (a, b cell centres in px from the top
    and left sides) read as outside (-1)."""
    a = np.arange(H)[:, None] + 0.5
    b = np.arange(W)[None, :] + 0.5
    return np.where(cut(a, b), -1.0, 1.0)


FRAMED = Frame(0.0, {"top": 1.0, "bottom": 1.0, "left": 1.0, "right": 1.0})


def test_a_square_corner_stays_square():
    got = corners.decide(_fit(np.ones((H, W))), FRAMED)
    assert all(c.kind == "square" and c.cut == 0.0 for c in got.values())
    # a dark strip along a side thinner than a network patch: not something the network says, still square
    strip = _page(lambda a, b: (a < 60) & (b < 5))
    assert corners.decide(_fit(strip, patch=10.0), FRAMED)[("top", "left")].kind == "square"
    assert corners.decide(_fit(strip), FRAMED)[("top", "left")].kind == "box"


def test_a_dark_wedge_is_a_rounded_corner_of_its_radius():
    r = 30
    got = corners.decide(_fit(_page(lambda a, b: a + b + np.sqrt(2 * a * b) < r)), FRAMED)[("top", "left")]
    assert got.kind == "rounded" and got.radius == r


def test_a_dark_box_is_a_box():
    got = corners.decide(_fit(_page(lambda a, b: (a < 25) & (b < 40))), FRAMED)[("top", "left")]
    assert got.kind == "box" and got.size == (25.0, 40.0)


@pytest.mark.parametrize("seed", range(3))
def test_the_searches_are_the_brute_force_best(seed):
    q = np.random.default_rng(seed).integers(-3, 4, (8, 8)).astype(np.float64)
    a = np.arange(8) + 0.5
    rho = a[:, None] + a[None, :] + np.sqrt(2 * a[:, None] * a[None, :])
    boxes = min((q[:i, :j].sum(), i * j, i, j) for i, j in itertools.product(range(1, 9), range(1, 9)))
    rounds = min((q[rho < r].sum(), r) for r in range(1, 9))
    assert corners.best_box(q) == (boxes[0], boxes[2], boxes[3])
    assert corners.best_round(q) == rounds


def test_corner_bounds_reject_thin_edge_jogs_and_tiny_nibbles_but_keep_legend_boxes():
    bounds = corners.CornerBounds(min_short_frac=0.2, max_aspect=1.8)
    one_side = Frame(0.0, {"top": 1.0, "bottom": 0.0, "left": 0.0, "right": 0.0})
    # A thin wide jog along the top edge (8 x 80 on a 120 x 100 frame, depth 0.08 < 0.2) is rejected by min_short_frac
    thin_jog = _page(lambda a, b: (a < 8) & (b < 80))
    assert corners.decide(_fit(thin_jog, patch=5.0), one_side)[("top", "left")].kind == "box"
    assert corners.decide(_fit(thin_jog, patch=5.0), one_side, bounds=bounds)[("top", "left")].kind == "square"
    # A wide strip only negative far from the corner (22 x 80, aspect 3.6 > 1.8) is rejected by max_aspect
    a = np.arange(H)[:, None] + 0.5
    b = np.arange(W)[None, :] + 0.5
    wide_jog = np.where((a < 22) & (b >= 40) & (b < 80), -2.0, 1.0)
    assert corners.decide(_fit(wide_jog, patch=5.0), one_side)[("top", "left")].kind == "box"
    assert corners.decide(_fit(wide_jog, patch=5.0), one_side, bounds=bounds)[("top", "left")].kind == "square"
    # A tiny 1-patch 10 x 10 corner nibble (short_frac 0.10 < 0.2) is rejected by min_short_frac
    nibble = _page(lambda a, b: (a < 10) & (b < 10))
    assert corners.decide(_fit(nibble, patch=10.0), FRAMED)[("top", "left")].kind == "box"
    assert corners.decide(_fit(nibble, patch=10.0), FRAMED, bounds=bounds)[("top", "left")].kind == "square"
    # A real corner legend box (30 x 35, short_frac=0.30, aspect=1.17) is cut accurately
    legend = _page(lambda a, b: (a < 30) & (b < 35))
    got = corners.decide(_fit(legend, patch=5.0), FRAMED, bounds=bounds)[("top", "left")]
    assert got.kind == "box" and got.size == (30.0, 35.0)


def test_corner_bounds_measured_from_labelled_polygons(tmp_path):
    import json
    from shapely import affinity
    from shapely.geometry import Polygon
    from sfzmaps.frame import blocks

    labels = tmp_path / "labels"
    kinds = tmp_path / "page_kinds.csv"
    sids = [("s", "plain"), ("s", "fillet"), ("s", "mid_notch"), ("s", "box")]
    kinds.write_text("series,sheet,kind,maps\n" + "\n".join(f"{s},{h},map,1" for s, h in sids) + "\n")

    # Plain rectangle, rounded-corner polygon, elongated mid-side notch (must be ignored!), and tilted corner box
    plain = Polygon([(0, 0), (1200, 0), (1200, 1000), (0, 1000)])
    arc = [(100 - 100 * np.cos(t), 100 - 100 * np.sin(t)) for t in np.linspace(0, np.pi / 2, 16)]
    fillet = Polygon(arc + [(1200, 0), (1200, 1000), (0, 1000)])
    # Mid-side notch along right edge (x=1050..1200, y=250..750; aspect 3.33, short_frac 0.15) — NOT at a corner
    mid_notch = Polygon([(0, 0), (1200, 0), (1200, 250), (1050, 250), (1050, 750), (1200, 750), (1200, 1000), (0, 1000)])
    with_box = Polygon([(0, 0), (1200, 0), (1200, 700), (840, 700), (840, 1000), (0, 1000)])
    with_box = affinity.rotate(with_box, 0.8, origin="centroid")

    for sid, poly in zip(sids, [plain, fillet, mid_notch, with_box]):
        p = labels / sid[0] / f"{sid[1]}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"polygons": [[list(pt) for pt in poly.exterior.coords]]}))

    got = corners.corner_bounds(sids, root=labels, page_kinds=kinds)
    assert abs(got.min_short_frac - (0.30 / blocks.WIDEN)) < 0.01
    assert got.max_aspect is not None and abs(got.max_aspect - (1.20 * blocks.WIDEN)) < 0.05
    # Plain, fillet, and mid-side notch alone produce unconstrained defaults (no corner boxes)
    empty = corners.corner_bounds(sids[:3], root=labels, page_kinds=kinds)
    assert empty == corners.CornerBounds(0.0, None)
