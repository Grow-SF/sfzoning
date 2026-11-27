"""Tests for the fingerprint spike's own steps on a made-up city (the earlier spike's generator)."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import shapely
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402,F401  (puts the earlier spike's folder on the path)
import agree  # noqa: E402
import eigen  # noqa: E402
import fingerprint as fp  # noqa: E402
import geom  # noqa: E402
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


def test_sheet_wholly_on_other_ground_keeps_its_pick():
    s = _series([_cand(165.5, (0, 0, 9850, 13000), 9816.0), _cand(105.6, (6700, 0, 16550, 13000), 9783.0)])
    pick, passes, _ = agree.pick_sheets(s)
    assert pick["C"] == 0 and passes is not None
