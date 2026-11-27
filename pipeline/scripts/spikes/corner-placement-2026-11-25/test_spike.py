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


def _synthetic_sheet(n=400, sd=5.0, seed=5):
    rng = np.random.default_rng(seed)
    W = rng.random((n, 2)) * 8000 + [6e6, 2.1e6]
    s, th, t = 1 / 4.0, math.radians(2.0), np.array([300.0, -900.0])       # map ft -> scan px (y up)
    P = geom.apply(s, th, t, W + rng.normal(0, sd, (n, 2)))
    return P, W


def test_allowance_table_recovers_known_spread():
    import direct
    bands = [(800.0, 1131.0), (1600.0, 2263.0)]
    tab = lambda sd: direct.allowance_table(*_synthetic_sheet(sd=sd), bands_ft=bands, r_bins=6, codes_per_band=300,
                                            rng=np.random.default_rng(0), adaptive=False)
    t0, t5, t10 = tab(0.0), tab(5.0), tab(10.0)
    noise_median = 5.0 * math.sqrt(2 * math.log(2))           # one crossing's own error, no code-fit error
    for b0, b5, b10 in zip(t0["bands"], t5["bands"], t10["bands"]):
        cells = [c for c in b5["cells"] if c["n"] >= 200]
        assert cells
        assert all(c["median"] < 1e-6 for c in b0["cells"] if "median" in c)       # perfect data: no error
        assert all(c["median"] >= noise_median - (c["median_hi"] - c["median_lo"]) for c in cells)
        assert cells[-1]["median"] > cells[0]["median"]       # the code's fit error grows with distance
        for c5, c10 in zip(b5["cells"], b10["cells"]):        # errors scale with the drawing error
            if "median" in c5:
                assert abs(c10["median"] / c5["median"] - 2) < 0.05


def test_one_block_shift_scores_below_right():
    import calibrate
    rng = np.random.default_rng(6)
    blk = 400.0
    g = np.array([(i * blk, j * blk) for i in range(15) for j in range(15)], float)
    diag = np.array([(k * 283.0, k * 283.0 + 150.0) for k in range(20)])           # a diagonal street's crossings
    city = np.vstack([g, diag]) + [6e6, 2.1e6]
    sheet = city[(city[:, 0] < 6e6 + 4000) & (city[:, 1] < 2.1e6 + 4000)]
    truth = (1 / 4.0, math.radians(1.5), np.array([100.0, 50.0]))                   # map -> scan
    scan = geom.apply(*truth, sheet + rng.normal(0, 5.0, sheet.shape))
    s, th, t = geom.similarity(scan, sheet)                                         # scan -> map, the right one
    cells = lambda r: (5.0, 20.0, 0.1)
    page = np.array([[scan[:, 0].min(), scan[:, 1].min()], [scan[:, 0].max(), scan[:, 1].max()]])
    right = calibrate.check_score(scan, (s, th, t), sheet.mean(0), cells, city, 0.3, page)
    for dx, dy in ((blk, 0), (-blk, 0), (0, blk), (0, -blk)):
        wrong = calibrate.check_score(scan, (s, th, t + [dx, dy]), sheet.mean(0) + [dx, dy], cells, city, 0.3, page)
        assert right > wrong


def _synthetic_city(seed=7):
    """A 22 x 22 grid of 400 ft blocks, a diagonal street and a crooked district: crossings (ft)."""
    rng = np.random.default_rng(seed)
    g = [(i * 400.0, j * 400.0) for i in range(22) for j in range(22)]
    diag = [(k * 283.0 + 40, k * 283.0 + 190) for k in range(28)]
    crooked = [(5200 + 260 * i + 40 * j, 300 + 310 * j - 30 * i) for i in range(8) for j in range(8)]
    xy = np.array(g + diag + crooked) + [6e6, 2.1e6]
    return xy + rng.normal(0, 0.5, xy.shape)


def test_locate_turned_scaled_crop():
    import locate
    rng = np.random.default_rng(8)
    city = _synthetic_city()
    lo = city.min(0)
    sheet = city[(city[:, 0] < lo[0] + 6000) & (city[:, 1] < lo[1] + 5000)]
    truth = (1 / 4.7, math.radians(2.0), np.array([-1.3e6, -4.0e5]))             # map -> scan
    scan = geom.apply(*truth, sheet + rng.normal(0, 5.0, sheet.shape))
    scan = np.vstack([scan, geom.apply(*truth, sheet[:25] + [131.0, 77.0])])     # extras
    cells = lambda bi: (lambda r: (6.0, 25.0, 0.15))
    idx = locate.build_index(city, locate.bands_for_map(city), cells)
    page_box = np.array([scan.min(0) - 50, scan.max(0) + 50])
    res = locate.locate(scan, None, page_box, city, idx, cells, extra=0.3, gate=0.0, tau=20.0, time_cap_s=300)
    assert res is not None
    inv = geom.similarity(scan[:len(sheet)], sheet)                               # scan -> map, the truth
    centre = page_box.mean(0)[None]
    assert math.dist(geom.apply(*res["placement"], centre)[0], geom.apply(*inv, centre)[0]) < 30.0


def test_locate_too_few_crossings_is_none():
    import locate
    city = _synthetic_city()
    cells = lambda bi: (lambda r: (6.0, 25.0, 0.15))
    idx = locate.build_index(city, locate.bands_for_map(city), cells)
    scan = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0]])
    assert locate.locate(scan, None, np.array([[-10, -10], [110, 110]]), city, idx, cells, extra=0.3,
                         gate=0.0, tau=20.0, time_cap_s=30) is None


def test_grow_follows_shifted_patch_and_says_neither():
    import locate
    rng = np.random.default_rng(9)
    city = _synthetic_city()
    lo = city.min(0)
    sheet = city[(city[:, 0] < lo[0] + 6000) & (city[:, 1] < lo[1] + 5000)]
    moved = sheet.copy()
    quad = (sheet[:, 0] > lo[0] + 3000) & (sheet[:, 1] > lo[1] + 2500)
    moved[quad] += [40.0, 0.0]                                                    # a patch of paper bent its own way
    truth = (1 / 4.7, math.radians(2.0), np.array([-1.3e6, -4.0e5]))
    scan = geom.apply(*truth, moved + rng.normal(0, 5.0, moved.shape))
    lonely = geom.apply(*truth, np.array([[lo[0] + 1250.0, lo[1] + 1230.0]]))      # a crossing in no map
    scan = np.vstack([scan, lonely])
    inv = geom.similarity(scan[:len(sheet)][~quad], sheet[~quad])
    status = np.array(["today"] * len(city))
    out = locate.grow(scan, inv, city, status, lambda r: (6.0, 25.0, 0.15), extra=0.3, k=7)
    lab = out["labels"]
    right = [out["partner"][i] is not None and np.allclose(city[out["partner"][i]], sheet[i])
             for i in np.flatnonzero(quad)]
    assert np.mean(right) >= 0.9
    assert lab[-1] == "neither"


def test_fast_score_equals_slow_score():
    import calibrate
    import vote
    rng = np.random.default_rng(10)
    city = _synthetic_city()
    lo = city.min(0)
    sheet = city[(city[:, 0] < lo[0] + 6000) & (city[:, 1] < lo[1] + 5000)]
    truth = (1 / 4.7, math.radians(2.0), np.array([-1.3e6, -4.0e5]))
    scan = geom.apply(*truth, sheet + rng.normal(0, 5.0, sheet.shape))
    pl = geom.similarity(scan, sheet)
    page_box = np.array([scan.min(0) - 50, scan.max(0) + 50])
    cells = lambda r: (6.0 + 0.001 * r, 25.0, 0.15)
    cc = sheet.mean(0)
    for shift in (np.zeros(2), np.array([400.0, 0.0])):
        p2 = (pl[0], pl[1], pl[2] + shift)
        slow = calibrate.check_score(scan, p2, cc, cells, city, 0.3, page_box, exclude=(0, 1))
        fast = vote.score_points(scan, p2, cc, vote.cells_vec(cells), city, cKDTree_of(city), 0.3, page_box,
                                 exclude=(0, 1))
        assert abs(fast - slow) < 1e-6 * max(1.0, abs(slow))


def cKDTree_of(xy):
    from scipy.spatial import cKDTree
    return cKDTree(xy)


def test_vote_locates_turned_scaled_crop():
    import vote
    rng = np.random.default_rng(8)
    city = _synthetic_city()
    lo = city.min(0)
    sheet = city[(city[:, 0] < lo[0] + 6000) & (city[:, 1] < lo[1] + 5000)]
    truth = (1 / 4.7, math.radians(2.0), np.array([-1.3e6, -4.0e5]))
    scan = geom.apply(*truth, sheet + rng.normal(0, 5.0, sheet.shape))
    scan = np.vstack([scan, geom.apply(*truth, sheet[:25] + [131.0, 77.0])])
    import locate
    cells = lambda bi: (lambda r: (6.0, 25.0, 0.15))
    idx = locate.build_index(city, locate.bands_for_map(city), cells)
    page_box = np.array([scan.min(0) - 50, scan.max(0) + 50])
    res = vote.locate(scan, None, page_box, city, idx, cells, extra=0.3, tau=20.0)
    assert res is not None and res["result"] == "placed"
    inv = geom.similarity(scan[:len(sheet)], sheet)
    centre = page_box.mean(0)[None]
    assert math.dist(geom.apply(*res["placement"], centre)[0], geom.apply(*inv, centre)[0]) < 60.0


def test_pick_k_smallest_equivalent():
    import direct
    curve = {2: {"median": 9, "lo": 8, "hi": 10}, 3: {"median": 7, "lo": 6.5, "hi": 7.5},
             4: {"median": 6.1, "lo": 5.6, "hi": 6.6}, 5: {"median": 6.0, "lo": 5.5, "hi": 6.5},
             6: {"median": 6.05, "lo": 5.6, "hi": 6.5}}
    assert direct.pick_k(curve) == 4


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


def test_trimmed_icp_comes_back_from_a_rough_start():
    # a sheet's crossings (5 ft drawing error) plus 30% that are no crossing; the start is 100 ft off and 1% too
    # large (both inside what came back on all 8 real sheets): the page centre returns to within a street width
    import seeded
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(9)
    city = _synthetic_city()
    lo = city.min(0)
    sheet = city[(city[:, 0] < lo[0] + 6000) & (city[:, 1] < lo[1] + 5000)]
    truth = (1 / 4.7, math.radians(2.0), np.array([-1.3e6, -4.0e5]))
    extras = rng.random((int(0.3 / 0.7 * len(sheet)), 2)) * [6000, 5000] + lo
    scan = geom.apply(*truth, np.vstack([sheet + rng.normal(0, 5.0, sheet.shape), extras]))
    s, th, t = geom.similarity(scan[:len(sheet)], sheet)
    centre = scan.mean(0)[None]
    home = geom.apply(s, th, t, centre)[0]
    start = (s * 1.01, th, home + [70.0, 70.0] - geom.apply(s * 1.01, th, np.zeros(2), centre)[0])
    pl, idx, jdx, rounds = seeded.tricp(scan, start, city, cKDTree(city), keep_share=0.7)
    assert rounds < seeded.MAX_ITER
    assert math.dist(geom.apply(*pl, centre)[0], home) < 64.0
