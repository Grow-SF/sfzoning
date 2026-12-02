"""sfzmaps.place.fingerprint: the rough start's machinery (which crossing is which from the eigenvector, the trimmed
crossing fit), on a made-up city."""
import math

import numpy as np
from scipy.spatial import cKDTree

from sfzmaps.place import fingerprint


def _synthetic_city(seed=7):
    """A 22 x 22 grid of 400 ft blocks, a diagonal street and a crooked district: crossings (ft)."""
    rng = np.random.default_rng(seed)
    g = [(i * 400.0, j * 400.0) for i in range(22) for j in range(22)]
    diag = [(k * 283.0 + 40, k * 283.0 + 190) for k in range(28)]
    crooked = [(5200 + 260 * i + 40 * j, 300 + 310 * j - 30 * i) for i in range(8) for j in range(8)]
    xy = np.array(g + diag + crooked) + [6e6, 2.1e6]
    return xy + rng.normal(0, 0.5, xy.shape)


def _sheet(rng):
    """A crop of the city: 35% of its crossings missed, 5 ft drawing error, 40% of the found ones false."""
    city = _synthetic_city()
    lo = city.min(0)
    inside = city[(city[:, 0] < lo[0] + 6000) & (city[:, 1] < lo[1] + 5000)]
    real = inside[rng.random(len(inside)) > 0.35]
    false = rng.random((int(0.4 / 0.6 * len(real)), 2)) * [6000, 5000] + lo
    return city, real, np.vstack([real + rng.normal(0, 5.0, real.shape), false])


def test_eigenvector_keeps_real_matches_and_drops_false_crossings():
    rng = np.random.default_rng(12)
    city, real, pts = _sheet(rng)
    truth = (1 / 4.0, math.radians(3.0), np.array([120.0, -80.0]))
    scan = fingerprint.apply(*truth, pts)
    pl = fingerprint.similarity(scan[:len(real)], real)
    cvec = lambda r: (np.full(len(r), 5.0), np.full(len(r), 20.0), np.full(len(r), 0.2))
    res = fingerprint.match(scan, pl, city, cKDTree(city), cvec)
    right = sum(i < len(real) and math.dist(city[a], real[i]) < 1e-6 for i, a in res["pairs"])
    assert right >= 0.9 * len(real)
    assert len(res["pairs"]) - right <= 0.1 * len(real)


def test_trimmed_icp_comes_back_from_a_rough_start():
    # a sheet's crossings (5 ft drawing error) plus 30% that are no crossing; the start is 100 ft off and 1% too
    # large (both inside what came back on all 8 real sheets): the page centre returns to within a street width
    rng = np.random.default_rng(9)
    city = _synthetic_city()
    lo = city.min(0)
    sheet = city[(city[:, 0] < lo[0] + 6000) & (city[:, 1] < lo[1] + 5000)]
    truth = (1 / 4.7, math.radians(2.0), np.array([-1.3e6, -4.0e5]))
    extras = rng.random((int(0.3 / 0.7 * len(sheet)), 2)) * [6000, 5000] + lo
    scan = fingerprint.apply(*truth, np.vstack([sheet + rng.normal(0, 5.0, sheet.shape), extras]))
    s, th, t = fingerprint.similarity(scan[:len(sheet)], sheet)
    centre = scan.mean(0)[None]
    home = fingerprint.apply(s, th, t, centre)[0]
    start = (s * 1.01, th, home + [70.0, 70.0] - fingerprint.apply(s * 1.01, th, np.zeros(2), centre)[0])
    pl, idx, jdx, rounds = fingerprint.tricp(scan, start, city, cKDTree(city), keep_share=0.7)
    assert rounds < fingerprint.MAX_ITER
    assert math.dist(fingerprint.apply(*pl, centre)[0], home) < 64.0
