"""Tests for the fingerprint spike's own steps on a made-up city (the earlier spike's generator)."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402,F401  (puts the earlier spike's folder on the path)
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
