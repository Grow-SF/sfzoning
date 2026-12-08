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
