"""Spike tests (synthetic).  Run: uv run --with skan==0.12.2 pytest scripts/spikes/corner-placement-2026-11-25 -q"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import allowances  # noqa: E402
import geom  # noqa: E402


def test_pair_arms_one_to_one():
    a = np.radians([0.0, 90.0, 180.0])
    b = np.radians([92.0, 1.0])
    pairs = sorted((i, j) for i, j, _ in geom.pair_arms(a, b))
    assert pairs == [(0, 1), (1, 0)]


def test_fit_distances_recovers_drawn_spread():
    rng = np.random.default_rng(1)
    n, sigma, e, rho = 4000, 3.0, 0.30, 6e-6
    real = rng.random(n) >= e
    d = np.where(real, sigma * np.sqrt(-2 * np.log(rng.random(n))),        # Rayleigh(sigma)
                 np.sqrt(-np.log(rng.random(n)) / (math.pi * rho)))         # nearest neighbour at density rho
    s, extra, resp = allowances.fit_distances(d, np.full(n, rho))
    assert abs(s - sigma) / sigma < 0.10
    assert abs(extra - e) < 0.03
    assert resp.shape == (n,)


def test_fit_distances_with_badly_drawn_crossings():
    rng = np.random.default_rng(4)
    n, rho = 6000, 6e-6
    kind = rng.choice(3, n, p=[0.55, 0.15, 0.30])            # well drawn, badly drawn, nothing there
    ray = lambda s, k: s * np.sqrt(-2 * np.log(rng.random(k)))
    d = np.where(kind == 0, ray(4.0, n), np.where(kind == 1, ray(18.0, n),
                                                    np.sqrt(-np.log(rng.random(n)) / (math.pi * rho))))
    fit = allowances.fit_distances3(d, np.full(n, rho))
    assert abs(fit["core"] - 4.0) / 4.0 < 0.1
    assert abs(fit["broad"] - 18.0) / 18.0 < 0.15
    assert abs(fit["extra"] - 0.30) < 0.03
    assert abs(fit["broad_share_of_real"] - 0.15 / 0.70) < 0.04


def test_fit_variogram_recovers_drawn_bending():
    r = np.linspace(300, 10000, 20)
    sigma, tau, L = 6.0, 9.0, 1800.0
    v = 2 * sigma ** 2 + 2 * tau ** 2 * (1 - np.exp(-r / L))           # exponential family, exact
    fit = allowances.fit_variogram(r, v, np.full(len(r), 100.0))
    assert fit["family"] == "exponential"
    assert abs(fit["sigma_ft"] - sigma) / sigma < 0.05
    assert abs(fit["tau_ft"] - tau) / tau < 0.05
    assert abs(fit["corr_len_ft"] - L) / L < 0.05


def test_fit_field_recovers_two_group_noise_and_bending():
    # 400 crossings on a 2-D patch; bending: a Matern-3/2 field (tau 10 ft, L 2,000 ft); each crossing drawn well
    # (sd 4 ft) or badly (sd 18 ft, 15% of them): the pair fit recovers all five
    rng = np.random.default_rng(3)
    n = 400
    X = rng.random((n, 2)) * 8000
    D = np.hypot(*(X[:, None] - X[None]).transpose(2, 0, 1))
    C = 100.0 * allowances.FAMILIES["matern32"](D, 2000.0) + 1e-6 * np.eye(n)
    Lc = np.linalg.cholesky(C)
    field = np.stack([Lc @ rng.normal(size=n), Lc @ rng.normal(size=n)], 1)
    bad = rng.random(n) < 0.15
    noise = rng.normal(size=(n, 2)) * np.where(bad, 18.0, 4.0)[:, None]
    fit = allowances.fit_field(X, X + field + noise, family="matern32")
    assert abs(fit["core_ft"] - 4.0) / 4.0 < 0.2
    assert abs(fit["broad_ft"] - 18.0) / 18.0 < 0.2
    assert abs(fit["broad_share"] - 0.15) < 0.05
    assert abs(fit["tau_ft"] - 10.0) / 10.0 < 0.25
    assert abs(fit["corr_len_ft"] - 2000.0) / 2000.0 < 0.35


def test_fit_arms_recovers_spread_and_misses():
    rng = np.random.default_rng(2)
    sig, miss, extra = math.radians(3.0), 0.15, 0.10
    diffs, n_today, n_scan, n_dropped, n_added = [], 0, 0, 0, 0
    for _ in range(1500):
        k = rng.integers(3, 6)
        today = np.sort(rng.random() * 2 * math.pi + np.arange(k) * 2 * math.pi / k + rng.normal(0, 0.2, k))
        keep = rng.random(k) >= miss
        scan = today[keep] + rng.normal(0, sig, keep.sum())
        n_extra = rng.binomial(len(scan) + 1, extra / (1 - extra)) if len(scan) else 0
        scan = np.r_[scan, rng.random(n_extra) * 2 * math.pi]
        n_today += k
        n_scan += len(scan)
        n_dropped += int((~keep).sum())
        n_added += n_extra
        diffs += [d for _, _, d in geom.pair_arms(today, scan)]
    s, m, x = allowances.fit_arms(np.array(diffs), n_today, n_scan)
    assert abs(s - sig) / sig < 0.15
    assert abs(m - n_dropped / n_today) < 0.03           # the shares actually drawn
    assert abs(x - n_added / n_scan) < 0.03
