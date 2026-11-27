"""Tests for the fingerprint spike's own steps on a made-up city (the earlier spike's generator)."""
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import shapely
import shapely.affinity
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402,F401  (puts the earlier spike's folder on the path)
import agree  # noqa: E402
import eigen  # noqa: E402
import fingerprint as fp  # noqa: E402
import geom  # noqa: E402
import seams  # noqa: E402
from sfzmaps import config  # noqa: E402
from sfzmaps.transform import GCP, SheetTransform  # noqa: E402
from test_spike import _synthetic_city  # noqa: E402


def _sheet(rng):
    """A crop of the city: 35% of its crossings missed, 5 ft drawing error, 40% of the found ones false."""
    city = _synthetic_city()
    lo = city.min(0)
    inside = city[(city[:, 0] < lo[0] + 6000) & (city[:, 1] < lo[1] + 5000)]
    real = inside[rng.random(len(inside)) > 0.35]
    false = rng.random((int(0.4 / 0.6 * len(real)), 2)) * [6000, 5000] + lo
    return city, real, np.vstack([real + rng.normal(0, 5.0, real.shape), false])


def test_vote_top_spike_is_the_true_shift():
    rng = np.random.default_rng(11)
    city, real, pts = _sheet(rng)
    shift = np.array([-41234.0, 17321.0])
    district = fp.District(city, np.array([city.min(0), city.max(0)]), fp.zone_ft(city))
    peaks, info = fp.vote(pts - shift, district, tol=3 * math.sqrt(2) * 5.0)
    assert info["votes"] > 0
    assert math.dist(peaks[0][1], shift) < fp.BIN_FT


def test_eigenvector_keeps_real_matches_and_drops_false_crossings():
    rng = np.random.default_rng(12)
    city, real, pts = _sheet(rng)
    truth = (1 / 4.0, math.radians(3.0), np.array([120.0, -80.0]))
    scan = geom.apply(*truth, pts)
    pl = geom.similarity(scan[:len(real)], real)
    cvec = lambda r: (np.full(len(r), 5.0), np.full(len(r), 20.0), np.full(len(r), 0.2))
    res = eigen.match(scan, pl, city, cKDTree(city), cvec)
    right = sum(i < len(real) and math.dist(city[a], real[i]) < 1e-6 for i, a in res["pairs"])
    assert right >= 0.9 * len(real)
    assert len(res["pairs"]) - right <= 0.1 * len(real)


def test_fast_surface_equals_slow():
    import spectrum
    rng = np.random.default_rng(13)
    LPs, LPm = rng.random((90, 72)), rng.random((40, 72))
    assert np.allclose(spectrum.surface(LPs, LPm), spectrum.surface_slow(LPs, LPm))


def _cand(ev, box, g_ft):
    return agree.Cand(ev, shapely.box(*box), math.log(g_ft))


# Numbers measured on 1921 (spec, "What was measured"): a kept area covers about 9,850 x 13,000 ft; the right picks'
# G is 9,638-10,050 ft; Bayview's step 3 pick has evidence sqrt(2 x 13,696) = 165.5 and lies 69% over its neighbours,
# its right candidate sqrt(2 x 5,574) = 105.6 and 27-29%.
_FAR = [10026.0, 9892.0, 9846.0, 9738.0]            # right picks' G of four sheets elsewhere


def _series(c_cands):
    s = {"A": [_cand(246.0, (0, 0, 9850, 13000), 9866.0)],
         "B": [_cand(566.0, (6700, 0, 16550, 13000), 9877.0)],
         "C": c_cands}
    for k, g in enumerate(_FAR):                     # far off: no overlap, they give the scale's spread
        s[f"F{k}"] = [_cand(300.0, (60000 + 20000 * k, 60000, 69850 + 20000 * k, 73000), g)]
    return s


def test_pick_moves_a_sheet_off_its_neighbours_ground():
    over = _cand(165.5, (3000, -4000, 12850, 9000), 9816.0)      # step 3's pick: lies over A and B
    own = _cand(105.6, (3000, -9500, 12850, 3500), 9783.0)       # on its own ground
    s = _series([over, own])
    ab = [s["A"][0].foot, s["B"][0].foot]
    assert agree.new_share(over.foot, ab) == pytest.approx(4000 / 13000, abs=1e-6)
    assert agree.new_share(own.foot, ab) == pytest.approx(9500 / 13000, abs=1e-6)
    pick, passes, _ = agree.pick_sheets(s)
    assert pick["C"] == 1 and passes is not None
    assert all(pick[k] == 0 for k in s if k != "C")
    again, _, _ = agree.pick_sheets(s, start={**{k: 0 for k in s}, "C": 1})
    assert again == pick


def test_scale_far_from_the_series_loses_to_a_weaker_candidate():
    g = 9912.0                                                    # Lake Merced's right G
    big = _cand(165.5, (3000, -30000, 12850, -17000), 2.19 * g)   # 11.343 / 5.175 ft per px: the wrong scale seen
    right = _cand(105.6, (3000, -30000, 12850, -17000), g)        # same ground: only the scale differs
    pick, _, info = agree.pick_sheets(_series([big, right]))
    assert pick["C"] == 1
    assert info["w"]["C"][0] < 1e-6 < 0.5 < info["w"]["C"][1]
    assert all(np.isfinite(v) for v in info["log_values"]["C"])


def test_no_scale_evidence_without_two_other_sheets_and_no_ground_without_area():
    s = {"A": [_cand(246.0, (0, 0, 9850, 13000), 9866.0)],
         "B": [_cand(165.5, (0, 0, 9850, 13000), 21700.0), _cand(105.6, (20000, 0, 29850, 13000), 9783.0)]}
    w, _ = agree.scale_fit(s, {"A": 0, "B": 0})
    assert w == {"A": [1.0], "B": [1.0, 1.0]}
    assert agree.new_share(shapely.Polygon(), [s["A"][0].foot]) == 0.0
    pick, _, _ = agree.pick_sheets(s)
    assert pick["B"] == 1                                          # candidate 0 lies wholly on A's ground


def _rotated_sheets(rng, n):
    """n sheet-sized areas, each turned a few degrees and moved, so their union has slanted edges."""
    return [shapely.affinity.translate(shapely.affinity.rotate(shapely.box(0, 0, 9850, 13000), rng.uniform(-5, 5), origin=(0, 0)),
                               rng.uniform(0, 9000), rng.uniform(0, 13000)) for _ in range(n)]


def test_new_share_is_a_share_and_a_footprint_on_others_ground_never_wins():
    rng = np.random.default_rng(1)
    for _ in range(300):
        a, b, c = _rotated_sheets(rng, 3)
        assert 0.0 <= agree.new_share(a, [a, b, c]) <= 1.0     # a is among the others: wholly covered
    # three rotated, overlapping neighbours; C's step 3 pick lies wholly on them, its other candidate on its own ground
    for _ in range(100):
        a, b, c = _rotated_sheets(rng, 3)
        s = {"A": [agree.Cand(246.0, a, math.log(9866.0))], "B": [agree.Cand(566.0, b, math.log(9877.0))],
             "C": [agree.Cand(165.5, shapely.union_all([a, b]), math.log(9816.0)),
                   agree.Cand(105.6, shapely.affinity.translate(c, 90000, 0), math.log(9783.0))]}
        with warnings.catch_warnings():
            warnings.simplefilter("error")                      # a NaN from a negative share would warn in log
            pick, _, info = agree.pick_sheets(s)
        assert not any(np.isnan(v) for vs in info["log_values"].values() for v in vs)
        assert all(0.0 <= x <= 1.0 for xs in info["shares"].values() for x in xs)
        assert pick["C"] == 1


def test_short_side_of_a_pixel_outline_is_right_and_quiet():
    mask = np.zeros((50, 80), bool)
    mask[10:40, 5:75] = True                                      # 70 wide, 30 high: axis-aligned edges
    mask[10:20, 5:15] = False                                     # a notch; the rectangle around it is the same
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert agree.short_side_px(agree.kept_outline(mask)) == pytest.approx(30.0)


def test_sheet_wholly_on_other_ground_keeps_its_pick():
    s = _series([_cand(165.5, (0, 0, 9850, 13000), 9816.0), _cand(105.6, (6700, 0, 16550, 13000), 9783.0)])
    pick, passes, _ = agree.pick_sheets(s)
    assert pick["C"] == 0 and passes is not None


def _cvec(r):
    """The allowance table's first cell (measured): core 10.2 ft, broad 30.6 ft."""
    n = len(np.atleast_1d(r))
    return np.full(n, 10.2), np.full(n, 30.6), np.full(n, 0.2)


def test_shared_crossings_pair_the_same_printed_crossing():
    rng = np.random.default_rng(21)
    city = _synthetic_city()
    lo = city.min(0)
    strip = city[(city[:, 0] > lo[0] + 2000) & (city[:, 0] < lo[0] + 3200)]
    ia = np.flatnonzero(rng.random(len(strip)) > 0.35)            # the finder misses 35% (as in _sheet)
    ib = np.flatnonzero(rng.random(len(strip)) > 0.35)
    Wa = strip[ia] + rng.normal(0, 10.2, (len(ia), 2))             # core of a well drawn crossing
    Wb = strip[ib] + [30.0, 0.0] + rng.normal(0, 10.2, (len(ib), 2))   # 1921 "neither" ties: 30 ft apart (median)
    overlap = shapely.box(lo[0] + 1900, lo[1] - 100, lo[0] + 3300, city[:, 1].max() + 100)
    pairs = seams.shared_crossings(Wa, Wb, overlap, _cvec)
    common = len(np.intersect1d(ia, ib))
    right = sum(ia[i] == ib[j] for i, j in pairs)
    assert right >= 0.9 * common
    assert len(pairs) - right <= 0.1 * common


def _seam_pair():
    """Two sheets at 5 ft per px over a 400 ft grid. a is pinned by today's crossings west of x = 1,600 ft, b east
    of 2,400; both draw the strip between, where today's map has nothing, and b draws it 30 ft east (the measured
    median gap of such crossings on 1921)."""
    O = np.array([6.0e6, 2.1e6])
    grid = np.array([(x, y) for x in np.arange(0, 4001, 400.0) for y in np.arange(0, 4001, 400.0)]) + O
    out = {}
    for name, x0, sel, pinned in (("a", 0.0, lambda x: x <= 2400, lambda x: x < 1600),
                                  ("b", 1600.0, lambda x: x >= 1600, lambda x: x > 2400)):
        idx = np.flatnonzero(sel(grid[:, 0] - O[0]))
        x = grid[idx, 0] - O[0]
        pin = pinned(x)
        east = np.where(~pin, 30.0, 0.0) if name == "b" else np.zeros(len(idx))
        page = np.c_[(x - x0 + east) / 5.0, (O[1] + 4000 - grid[idx, 1]) / 5.0]
        T = SheetTransform([GCP(*page[k], *grid[idx[k]], "auto") for k in np.flatnonzero(pin)],
                           config.TPS_SMOOTHING)
        foot = shapely.box(O[0] + x0 - 200, O[1] - 200, O[0] + x0 + 2600, O[1] + 4200)
        out[name] = seams.Sheet(page=page, T=T, foot=foot,
                                today={int(k): int(idx[k]) for k in np.flatnonzero(pin)}, ft_per_px=5.0)
    return out, grid


def test_ties_close_the_seam_and_leave_pinned_crossings():
    sheets, grid = _seam_pair()
    ties = seams.ties(sheets, grid, _cvec)
    assert len(ties) == 33 and all(t.kind == "neither" for t in ties)
    before = seams.apart({k: s.T for k, s in sheets.items()}, sheets, ties)
    T2 = seams.with_ties(sheets, ties)
    after = seams.apart(T2, sheets, ties)
    assert np.median(after) < 0.2 * np.median(before)               # plan-scratch m7: 30.0 -> 2.5 ft
    for k, s in sheets.items():
        pins = np.array([[g.px, g.py] for g in s.T.gcps])
        moved = np.hypot(*(T2[k].to_world(pins) - s.T.to_world(pins)).T)
        assert np.median(moved) < 1.0                                # m7: 0.35 ft


def test_a_crossing_tied_to_two_sheets_gets_one_control_point():
    sheets, _ = _seam_pair()
    a = sheets["a"]
    assert 50 not in a.today                                         # a strip crossing (x = 1,600 ft)
    t1 = seams.Tie("a", 50, "b", 0, "neither", np.array([6.0e6 + 2000.0, 2.1e6 + 2000.0]))
    t2 = seams.Tie("a", 50, "c", 0, "neither", np.array([6.0e6 + 2010.0, 2.1e6 + 2004.0]))
    T2 = seams.with_ties({"a": a}, [t1, t2])
    new = T2["a"].gcps[len(a.T.gcps):]
    assert len(new) == 1
    assert (new[0].wx, new[0].wy) == pytest.approx((6.0e6 + 2005.0, 2.1e6 + 2002.0))
    assert (new[0].px, new[0].py) == pytest.approx(tuple(a.page[50]))


def test_no_ties_between_sheets_that_do_not_overlap():
    sheets, grid = _seam_pair()
    sheets["b"].foot = shapely.affinity.translate(sheets["b"].foot, 50000.0, 0.0)
    assert seams.ties(sheets, grid, _cvec) == []
