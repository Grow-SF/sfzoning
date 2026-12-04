"""The network's border and the one rectangle fitted to it (`border`): the kept region is the largest map region, and
the rectangle comes through corner pieces and wobbles because each border point is on a side or elsewhere, the share
of each estimated per page. Every number below is a row of the plan's "Measured values the tests draw from" table
unless a comment says otherwise."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from sfzmaps.frame import border
from sfzmaps.frame.layout import LONG_PATCHES
from scipy import integrate, stats
from scipy.special import logsumexp

from synthetic_frame import SIDES, WOBBLE_RUN_P95, draw, make_border_page, measured_model, point_side_family

# frame offsets of the snap tests: top 81 px (0.045 of 1800, the 1964 frame rule), bottom 140, left 180, right 150
OFFSETS = {"top": 81.0, "bottom": 140.0, "left": 180.0, "right": 150.0}
SIDE_MEAN, SIDE_SD = 1.9, 9.5  # table row "fitted side about the labelled side": median +1.9 px inward, sd 9.5 px
# border points about a side: the point family of `measured_model()` (the row's sd about mean 0; see its docstring)
POINT_MEAN, POINT_SD = measured_model().point_side.means[0], measured_model().point_side.sds[0]


def _xy(phi, h, w, side, e, along):
    """Page pixel (column, row) whose centre has inward coordinate `e` and coordinate `along` seen from `side`, on the
    frame turned by `phi` degrees about the page centre (written out here, independently of `geometry`)."""
    u, v = {"top": (along, e), "bottom": (along, -e), "left": (e, along), "right": (-e, along)}[side]
    t = math.radians(phi)
    return w / 2 + math.cos(t) * u - math.sin(t) * v - 0.5, h / 2 + math.sin(t) * u + math.cos(t) * v - 0.5


def synthetic_points(phi, h, w, rng, family=None):
    """Border points of a known rectangle (`OFFSETS`), one per px of each side, each offset inward from its side by a
    draw from the point `family` (default N(POINT_MEAN, POINT_SD)); a corner box piece at the bottom right whose two inner edges (262 px along
    the bottom, 281 px up the right: box depth shares 0.109 and 0.117 of the 2400 px long side, 1960/1's inset)
    replace the sides' points there, their points offset from the box edges by the same spread; and a wobble on the
    left: a stretch whose offsets gain a sinusoidal depth from 0 to 22.5 px (the side row's p95) and back.

    The wobble's length is the measured p95 run of a framed side the network's border does not hold
    (`WOBBLE_RUN_P95` network patches, page long side / `LONG_PATCHES` each; table row "runs of a framed side the
    border does not hold"). Truth: the rectangle's betas, the share of points not drawn about a side (the box
    edges) and each side's count of points."""
    c = math.cos(math.radians(phi))
    half = {"top": h / 2, "bottom": h / 2, "left": w / 2, "right": w / 2}
    beta = {s: OFFSETS[s] - c * half[s] for s in SIDES}
    du, dv = round(0.109 * max(h, w)), round(0.117 * max(h, w))           # 262 x 281 px
    span = {"top": (beta["left"], -beta["right"]), "bottom": (beta["left"], -beta["right"] - du),
            "left": (beta["top"], -beta["bottom"]), "right": (beta["top"], -beta["bottom"] - dv)}
    def offsets(n):
        return rng.normal(POINT_MEAN, POINT_SD, n) if family is None else draw(family, n, rng)

    pts, n_else, count = [], 0, {}
    for s in SIDES:
        along = np.arange(math.ceil(span[s][0]), math.floor(span[s][1]) + 1, dtype=np.float64)
        off = offsets(len(along))
        count[s] = len(along)
        if s == "left":
            length = WOBBLE_RUN_P95 * max(h, w) / LONG_PATCHES
            a0 = (span[s][0] + span[s][1] - length) / 2
            t = (along - a0) / length
            inside = (t >= 0) & (t <= 1)
            off[inside] += 22.5 * (1 - np.cos(2 * np.pi * t[inside])) / 2
        pts.append(np.column_stack(_xy(phi, h, w, s, beta[s] + off, along)))
    # the box's inner edges: parallel to the right side (u = -beta_right - du) and to the bottom (v = -beta_bottom - dv)
    along_v = np.arange(math.ceil(-beta["bottom"] - dv), math.floor(-beta["bottom"]) + 1, dtype=np.float64)
    along_u = np.arange(math.ceil(-beta["right"] - du), math.floor(-beta["right"]) + 1, dtype=np.float64)
    for s, depth, along in (("right", du, along_v), ("bottom", dv, along_u)):
        off = offsets(len(along))
        pts.append(np.column_stack(_xy(phi, h, w, s, beta[s] + depth + off, along)))
        n_else += len(along)
    pts = np.concatenate(pts)
    return pts, dict(beta=beta, elsewhere_share=n_else / len(pts), count=count)


def least_squares_rectangle(pts, phi0=0.0, h=1800, w=2400):
    """The test's own plain fit: each point on its nearest side, the rectangle by least squares on the points' offsets
    less the family's mean (so the only difference from `border.fit_rectangle` is the missing elsewhere component),
    repeated until the assignment stops changing."""
    x, y = pts[:, 0] + 0.5 - w / 2, pts[:, 1] + 0.5 - h / 2
    phi = phi0
    t = math.radians(phi)
    u, v = math.cos(t) * x + math.sin(t) * y, -math.sin(t) * x + math.cos(t) * y
    beta = {"top": v.min(), "bottom": -v.max(), "left": u.min(), "right": -u.max()}
    side = None
    for _ in range(100):                            # the test's own bound on reassignment rounds (it settles in few)
        t = math.radians(phi)
        u, v = math.cos(t) * x + math.sin(t) * y, -math.sin(t) * x + math.cos(t) * y
        e = np.column_stack([v, -v, u, -u])
        r = e - np.array([beta[s] for s in SIDES])
        new = np.argmin(np.abs(r - POINT_MEAN), axis=1)
        if side is not None and (new == side).all():
            break
        side = new
        for _ in range(20):                         # Gauss-Newton on the fixed assignment (near linear: converged)
            t = math.radians(phi)
            u, v = math.cos(t) * x + math.sin(t) * y, -math.sin(t) * x + math.cos(t) * y
            e = np.column_stack([v, -v, u, -u])
            de = np.column_stack([-u, u, v, -v])[np.arange(len(x)), side] * math.pi / 180
            res = e[np.arange(len(x)), side] - np.array([beta[s] for s in SIDES])[side] - POINT_MEAN
            J = np.zeros((len(x), 5))
            J[:, 0] = de
            J[np.arange(len(x)), 1 + side] = -1.0
            d, *_ = np.linalg.lstsq(J, -res, rcond=None)
            phi += d[0]
            beta = {s: beta[s] + d[1 + i] for i, s in enumerate(SIDES)}
    return SimpleNamespace(phi=phi, beta=beta)


def test_kept_region_is_the_largest_map_region():
    lum, p, tr = make_border_page(900, 1200, 0.0, OFFSETS)
    p[:, 10:30, 10:30] = np.array([0.9, 0.1, 0.0])[:, None, None]     # a map-read island in the margin
    kept = border.network_kept(p)
    assert not kept[10:30, 10:30].any() and (kept == (tr["called"] == 0)).mean() > 0.999


def test_border_points_are_the_kept_regions_outer_contour():
    kept = np.zeros((60, 80), bool)
    kept[10:50, 20:70] = True
    kept[25:35, 40:50] = False                      # a hole: not part of the border
    pts = border.border_points(kept)
    ring = np.zeros_like(kept)
    ring[10:50, 20:70] = True
    ring[11:49, 21:69] = False
    assert pts.dtype == np.float64 and len(pts) == ring.sum()
    assert ring[pts[:, 1].astype(int), pts[:, 0].astype(int)].all()


K_SE = 3.0  # test tolerance: a fitted side within this many standard errors of the truth


def _location_se(family, n):
    """The standard error of a side's position from `n` independent points of `family` (the Cramer-Rao bound,
    1 / sqrt(n I), I the family's Fisher information about its location)."""
    w, mu, sd = (np.asarray(t, np.float64) for t in (family.weights, family.means, family.sds))

    def info(x):  # f(x) times the squared score d/dx log f, the components' responsibilities taken in logs
        lj = np.log(w) + stats.norm.logpdf(x, mu, sd)
        lf = logsumexp(lj)
        return math.exp(lf) * float(np.dot(np.exp(lj - lf), (mu - x) / sd ** 2)) ** 2
    return 1.0 / math.sqrt(n * integrate.quad(info, -np.inf, np.inf, limit=200)[0])


def test_the_rectangle_comes_through_corner_pieces_and_wobbles():
    # border offsets per point drawn from the measured point family (`POINT_SIDE`, heavy tails included); a
    # 262 x 281 px box piece at one corner (box depth shares 0.109 / 0.117 of a 2400 px page) and a wobble of depth
    # 22.5 px (p95) on the left, the measured p95 run long. Each side is held to K_SE standard errors of its
    # position at one independent reading per network patch (the page's long side / LONG_PATCHES px)
    fam = point_side_family()
    rng = np.random.default_rng(0)
    pts, truth = synthetic_points(phi=1.2, h=1800, w=2400, rng=rng, family=fam)
    got = border.fit_rectangle(pts, (1800, 2400), fam)
    patch = 2400 / LONG_PATCHES
    assert abs(got.rect.phi - 1.2) < 0.05
    assert all(abs(got.rect.beta[s] - truth["beta"][s]) < K_SE * _location_se(fam, truth["count"][s] / patch)
               for s in SIDES)
    plain = least_squares_rectangle(pts)                # the test's own nearest-side fit, no elsewhere component
    assert max(abs(plain.beta[s] - truth["beta"][s]) for s in SIDES) > 5
    assert abs(got.elsewhere_share - truth["elsewhere_share"]) < 0.05
    assert got.resp.shape == (len(pts), 5) and np.allclose(got.resp.sum(axis=1), 1.0)


def test_the_rectangle_of_a_drawn_page_border():
    # the whole chain on a page: the network's border sits a drawn offset inward of each side
    rng = np.random.default_rng(1)
    drawn = dict(zip(SIDES, rng.normal(SIDE_MEAN, SIDE_SD, 4)))
    lum, p, tr = make_border_page(1800, 2400, 0.7, OFFSETS, border=drawn)
    got = border.fit_rectangle(border.border_points(border.network_kept(p)), (1800, 2400), None)
    assert abs(got.rect.phi - 0.7) < 0.05
    assert all(abs(got.rect.beta[s] - (tr["beta"][s] + drawn[s])) < 1.5 for s in SIDES)


def test_a_map_read_reach_to_the_page_edge_does_not_hold_a_side():
    # the network reads map in a strip from the top side to the page's top edge, as wide as the measured p95 run of
    # a framed side the border does not hold (`WOBBLE_RUN_P95` patches): the extremes start puts the top side on the
    # page edge
    rng = np.random.default_rng(2)
    drawn = dict(zip(SIDES, rng.normal(SIDE_MEAN, SIDE_SD, 4)))
    lum, p, tr = make_border_page(1800, 2400, 0.7, OFFSETS, border=drawn)
    reach = round(WOBBLE_RUN_P95 * 2400 / LONG_PATCHES)
    p[:, :120, 1000:1000 + reach] = np.array([0.9, 0.1, 0.0], np.float32)[:, None, None]
    got = border.fit_rectangle(border.border_points(border.network_kept(p)), (1800, 2400),
                               measured_model().point_side)
    # the page border has no spread of its own: its px sit half a px inward of the drawn border (the point family is
    # centred)
    assert all(abs(got.rect.beta[s] - (tr["beta"][s] + drawn[s] + 0.5 - POINT_MEAN)) < 1.0 for s in SIDES)


def _fit_region(rows, cols, family, shape=(1800, 2400)):
    kept = np.zeros(shape, bool)
    kept[700:700 + rows, 1000:1000 + cols] = True
    rect = border.fit_rectangle(border.border_points(kept), shape, family).rect
    b = rect.beta
    return rect, -b["bottom"] - b["top"], -b["right"] - b["left"]


def test_small_and_narrow_regions_stay_bounded_and_upright():
    # a side's along density must not grow as the side shrinks: that made every page's likelihood unbounded at a
    # rectangle of no area (5 x 5 to 40 x 40 regions came out 1e-14 px tall, turned by up to 120 degrees)
    for rows, cols in ((5, 5), (20, 20), (8, 400), (400, 8)):
        rect, height, width = _fit_region(rows, cols, None)
        # one Gaussian with its own sd: the sides on the contour px centres
        assert abs(rect.phi) < 1e-9 and abs(height - (rows - 1)) < 1e-6 and abs(width - (cols - 1)) < 1e-6
        rect, height, width = _fit_region(rows, cols, measured_model().point_side)
        # the point family (mean 0, sd 9.5 px) cannot tell two sides apart closer than its spread: across a region
        # narrower than that they meet in its middle, a bounded optimum inside the region (not the unbounded
        # collapse above, which also turned the rectangle); along an elongated region the sides stay apart and keep
        # most of its length (more than half; a region this narrow has only its two short ends to hold them)
        assert abs(rect.phi) < 1e-9
        assert 0 <= height <= rows - 1 and 0 <= width <= cols - 1
        if rows != cols:
            assert max(height, width) > (max(rows, cols) - 1) / 2 > min(height, width)


def test_a_region_a_few_spreads_across_keeps_its_area():
    # regression for the side density: a 40 x 40 region (four point-family sds across) fitted with that fixed
    # spread keeps both sides of each pair apart (29.7 x 28.3 px today); with each side's along density 1 / its own
    # length (commit 0a2bd69) the same fit collapses to 2.5e-9 x 5.7e-14 px, the likelihood growing without bound
    rect, height, width = _fit_region(40, 40, measured_model().point_side)
    assert abs(rect.phi) < 1e-9 and height > (40 - 1) / 2 and width > (40 - 1) / 2


def test_an_all_map_page_puts_the_sides_on_its_edges():
    # every px read map: the border is the page's own edge px; the sides sit on them (the point family is centred),
    # less the corners' pull (neighbouring sides' points within the spread), under 0.1 px on a page this size
    got = border.fit_rectangle(border.border_points(np.ones((1800, 2400), bool)), (1800, 2400),
                               measured_model().point_side)
    want = {"top": 0.5 - 900, "bottom": 0.5 - 900, "left": 0.5 - 1200, "right": 0.5 - 1200}
    assert abs(got.rect.phi) < 1e-9
    assert all(abs(got.rect.beta[s] - (want[s] - POINT_MEAN)) < 0.1 for s in SIDES)


def test_no_points_is_an_error():
    with pytest.raises(ValueError):
        border.fit_rectangle(np.zeros((0, 2)), (100, 100), None)


def test_the_tilt_comes_out_within_a_quarter_turn_with_the_sides_renamed():
    # a speckle border (a page read all but outside: Dirichlet(1, 1, 1) chances, the largest map region 115 px) let
    # the EM turn the rectangle to -53 degrees, its "top" facing the page's left: the same rectangle comes out at
    # +37 degrees with each side named by the page edge it faces
    rng = np.random.default_rng(4)
    p = rng.dirichlet((1.0, 1.0, 1.0), (900, 1200)).transpose(2, 0, 1)
    pts = border.border_points(border.network_kept(p))
    fit = border.fit_rectangle(pts, (900, 1200), measured_model().point_side)
    assert -45.0 < fit.rect.phi <= 45.0
    b = fit.rect.beta
    turned = border.RectFit(border.Rect(fit.rect.phi - 90.0, {"top": b["left"], "bottom": b["right"],
                                                              "left": b["bottom"], "right": b["top"]}, (900, 1200)),
                            dict.fromkeys(SIDES, 0.25), 0.0, np.zeros((len(pts), 5)))
    back = border._upright(turned).rect
    d0, d1 = fit.rect.distances(pts[:, 0], pts[:, 1]), back.distances(pts[:, 0], pts[:, 1])
    assert back.phi == pytest.approx(fit.rect.phi) and all(np.allclose(d0[s], d1[s]) for s in SIDES)
