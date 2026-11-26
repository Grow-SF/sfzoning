"""Spike tests (synthetic): crossings from block outlines.  Run: uv run pytest scripts/spikes/corner-placement-2026-11-25 -q"""
import math
import sys
from pathlib import Path

import numpy as np
from shapely.affinity import scale as shp_scale
from shapely.geometry import LineString, Point, Polygon, box, mapping
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).parent))
import crossings  # noqa: E402

W = 60.0  # street width, px


def blocks_file(polys_yup):
    """A blocks file in page px (y down) from polygons drawn with y up."""
    return {"features": [{"geometry": mapping(shp_scale(p, 1, -1, origin=(0, 0)))} for p in polys_yup]}


def grid(n=3, side=300.0):
    step = side + W
    return [box(i * step, j * step, i * step + side, j * step + side) for i in range(n) for j in range(n)]


def wedges(arm_deg, R=8 * W, w=W):
    """Blocks between streets of width w leaving the origin at the given angles, out to radius R."""
    streets = unary_union([LineString([(0, 0), (R * 1.5 * math.cos(math.radians(a)),
                                                R * 1.5 * math.sin(math.radians(a)))]).buffer(w / 2, cap_style=2)
                           for a in arm_deg])
    disc = Point(0, 0).buffer(R, 64)
    rest = disc.difference(streets).difference(Point(0, 0).buffer(w / 2))
    return [g for g in getattr(rest, "geoms", [rest]) if g.area > 1000]


def near(found, pt, tol):
    d = np.hypot(*(found["xy"] - pt).T)
    return int(np.argmin(d)) if len(d) and d.min() <= tol else None


def test_grid_crossing_is_one_with_four_arms():
    c = crossings.scan_crossings(blocks_file(grid()))
    step = 300.0 + W
    inner = [(step * i - W / 2, step * j - W / 2) for i in (1, 2) for j in (1, 2)]
    for pt in inner:
        k = near(c, pt, 1.0)
        assert k is not None, pt
        assert len(c["arms"][k]) == 4
    assert abs(c["street_px"] - W) < 1.0


def test_t_and_bend():
    # T: a through street along y = 0 (blocks above it: one long block; below: two blocks either side of a stem)
    T = [box(-700, W / 2, 700, 400), box(-700, -400, -W / 2, -W / 2), box(W / 2, -400, 700, -W / 2)]
    c = crossings.scan_crossings(blocks_file(T))
    k = near(c, (0, 0), 1.0)
    assert k is not None and len(c["arms"][k]) == 3
    # a bend: one street turning 60 deg, blocks on both sides; no crossing there (2 arms are not a crossing)
    bend = wedges([0, 120])
    c = crossings.scan_crossings(blocks_file(bend))
    assert near(c, (0, 0), 3 * W) is None


def test_market_five_way():
    c = crossings.scan_crossings(blocks_file(wedges([0, 72, 144, 216, 288])))
    k = near(c, (0, 0), 2.0)
    assert k is not None
    assert len(c["arms"][k]) == 5
    assert (np.hypot(*c["xy"].T) < 3 * W).sum() == 1   # one crossing, not several


def test_joined_outline_is_its_own_facing_block():
    # #76 joins blocks where its read breaks a street: A and B, across a street, are one U-shaped outline
    A, B = box(0, 0, 300, 300), box(0, W + 300, 300, W + 600)
    U = unary_union([A, B, box(0, 300, 40, 300 + W)])
    C_, D = box(300 + W, 0, 600 + W, 300), box(300 + W, W + 300, 600 + W, W + 600)
    c = crossings.scan_crossings(blocks_file([U, C_, D]))
    k = near(c, (300 + W / 2, 300 + W / 2), 1.0)
    assert k is not None and len(c["arms"][k]) == 4


def test_no_facing_block_no_centre():
    c = crossings.scan_crossings(blocks_file([box(0, 0, 300, 300)]))
    assert len(c["xy"]) == 0
