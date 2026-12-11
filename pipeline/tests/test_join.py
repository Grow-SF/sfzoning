"""Unit tests for neighbour sheet joining (`sfzmaps.place.join`).

Focused, breakage-detecting tests (no `data/` files required) covering Steps 1-4, the `today.npz` coarse prior
(`anchor.py`), and `inputs/sheet_neighbours.csv` integrity.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from sfzmaps import config
from sfzmaps.place import fingerprint
from sfzmaps.place import streets as place_streets
from sfzmaps.place.join import anchor
from sfzmaps.place.join import crossings as s2_year
from sfzmaps.place.join import fourier as join
from sfzmaps.place.join import mixture
from sfzmaps.place.join import sheets as run_year
from sfzmaps.place.join import solve as run_nosweep


# ---------------------------------------------------------------- synthetic helpers

def _grid_image(h: int, w: int, xs: list[int], ys: list[int], width: int = 3) -> np.ndarray:
    img = np.zeros((h, w), np.float32)
    half = width // 2
    for x in xs:
        img[:, max(0, x - half):min(w, x + half + 1)] = 1.0
    for y in ys:
        img[max(0, y - half):min(h, y + half + 1), :] = 1.0
    return img


def _rotate_image(img: np.ndarray, deg_ccw: float) -> tuple[np.ndarray, np.ndarray]:
    mask = np.ones_like(img, dtype=np.float32)
    pw, mw, _ = join.warp(img, mask, 1.0, -math.radians(deg_ccw))
    return pw.astype(np.float32), (mw > 0.5).astype(np.float32)


def _curve_with_peaks(peaks: list[tuple[float, float]], bg: float = 0.05, width_deg: float = 1.5) -> np.ndarray:
    dth = fingerprint.D_THETA
    nt = int(round(180.0 / dth))
    angs = (np.arange(nt) * dth + 90.0) % 180.0 - 90.0
    row = np.full(nt, bg, dtype=np.float64)
    for deg, h in peaks:
        diff = ((angs - deg + 90.0) % 180.0) - 90.0
        row = np.maximum(row, bg + (h - bg) * np.exp(-0.5 * (diff / width_deg) ** 2))
    return row


def _make_score_map(
    h: int,
    w: int,
    off: np.ndarray,
    o: np.ndarray,
    peaks: list[tuple[np.ndarray, float]],
    bg: float = 1e-4,
    sigma: float = 1.0,
) -> dict:
    score = np.full((h, w), bg, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for t_sim, val in peaks:
        ij = (t_sim - o) + off
        r2 = (xx - ij[0]) ** 2 + (yy - ij[1]) ** 2
        bump = bg + (val - bg) * np.exp(-0.5 * r2 / (sigma ** 2))
        score = np.maximum(score, bump.astype(np.float32))
    return {
        "score": score,
        "hp": np.ones((h, w), dtype=bool),
        "off": off.astype(float),
        "o": o.astype(float),
        "depth_par": (np.array([1.0, 0.0]), 0.0, float(w), 0.0, float(w)),
    }


class _DummyYear:
    def __init__(self, edges: list[dict]):
        self._edges = edges

    def edges(self) -> list[dict]:
        return list(self._edges)


def _synthetic_city_crossings(rng: np.random.Generator) -> np.ndarray:
    """Synthetic SF-extent street crossing cloud (EPSG:2227 ft, y up) with dense NW, SW, and far-east clusters."""
    pts = []
    for x in np.cumsum([5982000.0] + list(rng.uniform(220.0, 380.0, 42))):
        for y in np.cumsum([2105000.0] + list(rng.uniform(240.0, 420.0, 35))):
            pts.append((x + rng.normal(0, 12), y + rng.normal(0, 12)))
    for x in np.cumsum([6013000.0] + list(rng.uniform(280.0, 520.0, 22))):
        for y in np.cumsum([2087000.0] + list(rng.uniform(260.0, 480.0, 26))):
            pts.append((x + rng.normal(0, 15), y + rng.normal(0, 15)))
    for x in np.cumsum([5984000.0] + list(rng.uniform(260.0, 480.0, 32))):
        for y in np.cumsum([2088000.0] + list(rng.uniform(260.0, 460.0, 26))):
            pts.append((x + rng.normal(0, 14), y + rng.normal(0, 14)))
    return np.asarray(pts, dtype=np.float64)


def _cut_sheet_from_city(
    t_xy_down: np.ndarray,
    box_ft: tuple[float, float, float, float],
    scale: float,
    ang_deg: float,
    shape: tuple[int, int],
    rng: np.random.Generator,
    noise_ft: float = 8.0,
    extra_n: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    x0, x1, y0, y1 = box_ft
    m = (t_xy_down[:, 0] >= x0) & (t_xy_down[:, 0] <= x1) & (t_xy_down[:, 1] >= y0) & (t_xy_down[:, 1] <= y1)
    pts = t_xy_down[m] + rng.normal(0.0, noise_ft, size=(int(m.sum()), 2))
    cen_ft = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float64)
    c0 = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)
    R = join.rot(math.radians(ang_deg))
    cr = ((pts - cen_ft) @ R) / scale + c0
    if extra_n > 0:
        extra = np.column_stack([
            rng.uniform(200.0, shape[1] - 200.0, extra_n),
            rng.uniform(200.0, shape[0] - 200.0, extra_n),
        ])
        cr = np.vstack([cr, extra])
    M_true = np.eye(3, dtype=np.float64)
    M_true[:2, :2] = scale * R
    M_true[:2, 2] = cen_ft - scale * (R @ c0)
    return cr, M_true


# ---------------------------------------------------------------- Step 1 tests

def test_sheet_turn_unit_scale_and_diagonal():
    """`sheet_turn` returns unit scale and recovers both small (+6 deg) and diagonal (-48 deg) rotations."""
    base = _grid_image(200, 200, xs=[20, 45, 70, 95, 120, 145, 170], ys=[25, 65, 105, 145, 185], width=3)
    mask = np.ones_like(base)

    b_small, mb_small = _rotate_image(base, -6.0)
    th, r, info = join.sheet_turn(base, mask, 0.0, b_small, mb_small, 0.0, "E", "W")
    assert r == 1.0 and info["height"] > 0.0
    assert abs(-math.degrees(th) - 6.0) < 1.0

    b_diag, mb_diag = _rotate_image(base, 48.0)
    th_d, r_d, _ = join.sheet_turn(base, mask, 0.0, b_diag, mb_diag, 0.0, "S", "N")
    assert r_d == 1.0
    assert abs(-math.degrees(th_d) - (-48.0)) < 1.5


def test_solve_turns_outlier_curvature_and_diagonal_consensus():
    """`solve_turns` rejects gross outliers, downweights broad flat-tabletop spectra relative to sharp grid seams,
    and resolves a tilted diagonal section (~-54.5 deg) whose top peaks include 90-deg aliases."""
    # (a) Curvature weighting: broad flat tabletop on 6-12 must not pull sheet 12 off sharp grid seams
    g_c = ["5", "6", "12", "13"]
    meas_c = {
        ("5", "6"): (-math.radians(-0.4), 0.70, _curve_with_peaks([(-0.4, 0.70)], width_deg=1.2)),
        ("5", "13"): (-math.radians(-2.8), 0.85, _curve_with_peaks([(-2.8, 0.85)], width_deg=1.0)),
        ("12", "13"): (-math.radians(0.2), 0.65, _curve_with_peaks([(0.2, 0.65)], width_deg=1.3)),
        ("6", "12"): (-math.radians(-4.2), 0.58, _curve_with_peaks([(-4.2, 0.58)], bg=0.25, width_deg=12.0)),
    }
    out_c, _, _, _ = run_nosweep.solve_turns(g_c, meas_c, {s: s for s in g_c})
    assert abs(-math.degrees(out_c["12"][1]) - (-3.0)) < 0.3

    # (b) Anchored 1-D consensus: resolves tilted diagonal sheet 8 (-54.5 deg) despite bogus top peaks on 1-8 & 7-8
    g_d = ["1", "2", "6", "7", "8", "9", "12"]
    meas_d = {
        ("1", "2"): (-math.radians(0.3), 0.70, _curve_with_peaks([(0.3, 0.70)])),
        ("2", "6"): (-math.radians(-6.3), 0.55, _curve_with_peaks([(-6.3, 0.55)])),
        ("2", "7"): (-math.radians(-5.2), 0.45, _curve_with_peaks([(-5.2, 0.45), (-0.2, 0.40)])),
        ("6", "7"): (-math.radians(1.1), 0.45, _curve_with_peaks([(1.1, 0.45), (6.1, 0.40)])),
        ("6", "12"): (-math.radians(-1.5), 0.50, _curve_with_peaks([(-1.5, 0.50), (3.5, 0.35)])),
        ("7", "12"): (-math.radians(-2.6), 0.60, _curve_with_peaks([(-2.6, 0.60)])),
        ("1", "8"): (-math.radians(0.0), 0.38, _curve_with_peaks([(0.0, 0.38), (-54.5, 0.32)])),
        ("7", "8"): (-math.radians(40.6), 0.42, _curve_with_peaks([(40.6, 0.42), (-49.6, 0.34)])),
        ("7", "9"): (-math.radians(0.1), 0.48, _curve_with_peaks([(0.1, 0.48)])),
        ("8", "9"): (-math.radians(49.7), 0.46, _curve_with_peaks([(49.7, 0.46)])),
    }
    out_d, _, rot_w, _ = run_nosweep.solve_turns(g_d, meas_d, {s: s for s in g_d})
    expected = {"1": 0.0, "2": 0.3, "6": -6.0, "7": -4.9, "8": -54.5, "9": -4.8, "12": -7.5}
    for s, want in expected.items():
        assert abs(-math.degrees(out_d[s][1]) - want) < 0.8
    assert rot_w[("1", "8")] > 0.9 and rot_w[("7", "8")] > 0.9 and rot_w[("8", "9")] > 0.9


# ---------------------------------------------------------------- Step 2 tests

def test_frontier_and_lines_matching_with_rotated_abutting_seams():
    """Real-image Step 2 test: `frontier_surface` matches abutting sheets, breaks straight-seam plateaus via 2-channel
    `(F, T)`, recovers tilted N/S seams, keeps full-overlap `allowed_n` on sparse sheets, and feeds cleanly into
    `mixture.solve` while overlapping sheets prefer `lines`."""
    world = _grid_image(180, 320, xs=[20, 48, 82, 110, 145, 160, 185, 218, 250, 285],
                        ys=[20, 46, 84, 114, 152], width=3)
    a_abut = np.zeros((180, 200), np.float32)
    a_abut[:, :162] = world[:, :162]
    b_abut = np.zeros((180, 200), np.float32)
    b_abut[:, 38:200] = world[:, 158:320]
    ma, mb = np.ones_like(a_abut), np.ones_like(b_abut)

    res_f = join.pair_at(join.frontier_pics(a_abut, ma, 3)["E"], ma,
                         join.frontier_pics(b_abut, mb, 3)["W"], mb,
                         "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    res_l = join.pair_at(a_abut, ma, b_abut, mb, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True)
    dx_f, dy_f = res_f["peaks"][0]["sim"][2]
    assert abs(dx_f - 120.0) <= 2.0 and abs(dy_f) <= 2.0
    assert res_f["peaks"][0]["agree"] > res_l["peaks"][0]["agree"]

    # Overlapping sheets prefer `lines`
    a_ov, b_ov = world[:, :200].copy(), world[:, 120:320].copy()
    res_ov_l = join.pair_at(a_ov, ma, b_ov, mb, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True)
    res_ov_f = join.pair_at(join.frontier_pics(a_ov, ma, 3)["E"], ma,
                            join.frontier_pics(b_ov, mb, 3)["W"], mb,
                            "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    assert abs(res_ov_l["peaks"][0]["sim"][2][0] - 120.0) <= 1.5
    assert res_ov_l["peaks"][0]["agree"] > res_ov_f["peaks"][0]["agree"]

    # Straight horizontal boundary street with a unique double-width boulevard (Ulloa St analogue): 2-ch `(F, T)` locks
    w_str = _grid_image(220, 360, xs=[30, 54, 78, 102, 126, 150, 174, 184, 210, 234, 258, 282, 306, 330],
                        ys=[20, 60, 110, 160, 200], width=3)
    sa = np.zeros((150, 360), np.float32)
    sa[:112, 40:320] = w_str[:112, 40:320]
    sb = np.zeros((150, 360), np.float32)
    sb[28:140, 20:340] = w_str[108:220, 20:340]
    m_str = np.ones_like(sa)
    res_str = join.pair_at(join.frontier_pics(sa, m_str, 3)["S"], m_str,
                           join.frontier_pics(sb, m_str, 3)["N"], m_str,
                           "S", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    dx_s, dy_s = res_str["peaks"][0]["sim"][2]
    assert abs(dx_s) <= 2.0 and abs(dy_s - 80.0) <= 2.0

    # Tilted N/S abutting seam (+5 deg ccw): exercises non-zero rotation warping of both F and T
    w_v = _grid_image(260, 180, xs=[20, 48, 86, 122, 156], ys=[20, 55, 92, 130, 168, 205, 240], width=3)
    a_s, b_n = np.zeros((160, 180), np.float32), np.zeros((160, 180), np.float32)
    a_s[:132, :], b_n[28:158, :] = w_v[:132, :], w_v[128:258, :]
    b_rot, mb_rot = _rotate_image(b_n, 5.0)
    res_ns = join.pair_at(join.frontier_pics(a_s, np.ones_like(a_s), 3)["S"], np.ones_like(a_s),
                          join.frontier_pics(b_rot, mb_rot, 3)["N"], mb_rot,
                          "S", 3, math.radians(5.0), 1.0, 0.0, ev="frontier", keep_map=True)
    cx, cy = res_ns["peaks"][0]["centre"]
    assert abs(cx - 90.0) <= 3.0 and abs(cy - 180.0) <= 3.0

    # Sparse corner pair preserves full kept-frame `allowed_n` and is rejected as an outlier in real `mixture.solve`
    a_sp = np.zeros((180, 200), np.float32)
    b_sp = np.zeros((180, 200), np.float32)
    a_sp[140:160, 178:181] = 1.0
    b_sp[12:15, 10:35] = 1.0
    res_sp = join.pair_at(join.frontier_pics(a_sp, ma, 3)["E"], ma,
                          join.frontier_pics(b_sp, mb, 3)["W"], mb,
                          "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    assert res_sp["allowed_n"] > 20_000
    res_all = {("1", "2"): res_f, ("2", "3"): res_f, ("1", "3"): res_sp}
    edges = [{"a": a, "b": b, "sim": res_all[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res_all]
    P = {"d": 10, "sheets": ["1", "2", "3"], "rs": {s: (1.0, 0.0) for s in ("1", "2", "3")}, "results": res_all}
    world_sol, w_sol, *_ = mixture.solve(_DummyYear(edges), P, peak_r=3)
    assert w_sol[("1", "2")] > 0.95 and w_sol[("2", "3")] > 0.95 and w_sol[("1", "3")] < 0.05
    assert abs(world_sol["3"][2][0] - 240.0) <= 4.0


def test_depth_weight_no_breadth_penalty():
    """`depth_weight` penalizes depth across the joining side only, never along-side stagger."""
    ma = np.ones((60, 60), np.float32)
    mb = np.ones((60, 60), np.float32)
    s = join.Overlap(np.random.default_rng(0).random((60, 60)), ma, np.random.default_rng(1).random((60, 60)), mb)
    f, _ = join.depth_weight(s, ma, mb, 0.0, "S")
    row = int(45 + s.off[1])
    assert f[row, int(s.off[0])] == pytest.approx(f[row, int(35 + s.off[0])], abs=1e-6)
    assert f[row, int(s.off[0])] > f[int(10 + s.off[1]), int(s.off[0])]


# ---------------------------------------------------------------- Step 3 tests

def test_mixture_periodic_aliases_and_consensus_2d():
    """`mixture.solve` resists tied periodic top peaks in Phase 1 and genuinely relies on `_consensus_2d` to rescue a
    conflicted degree-2 sheet (`"7"`) whose incident top peaks disagree and whose true peaks sit 2.5 px apart."""
    sheets = ["1", "2", "3", "4", "5", "6", "7"]
    true_t = {
        "1": np.array([0.0, 0.0]), "2": np.array([100.0, 0.0]), "3": np.array([200.0, 0.0]),
        "4": np.array([0.0, 100.0]), "5": np.array([100.0, 100.0]), "6": np.array([200.0, 100.0]),
        "7": np.array([-100.0, 0.0]),
    }
    rs = {s: (1.0, 0.0) for s in sheets}
    cb, off, o = np.array([25.0, 25.0]), np.array([150.0, 150.0]), np.zeros(2)

    def make_res(peaks, bg=0.01, sigma=1.1):
        mp = _make_score_map(300, 300, off, o, peaks, bg=bg, sigma=sigma)
        pks = [{"sim": (1.0, 0.0, t.copy()), "score": sc, "centre": t + cb} for t, sc in peaks]
        return {"ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 300 * 300, "peaks": pks, "map": mp}

    res = {
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.30), (np.array([40.0, 0.0]), 0.12)]),
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.28), (np.array([40.0, 0.0]), 0.11)]),
        ("1", "4"): make_res([(true_t["4"] - true_t["1"], 0.26), (np.array([0.0, 40.0]), 0.10)]),
        ("4", "5"): make_res([(true_t["5"] - true_t["4"], 0.25), (np.array([40.0, 0.0]), 0.11)]),
        ("5", "6"): make_res([(true_t["6"] - true_t["5"], 0.25), (np.array([40.0, 0.0]), 0.10)]),
        # Tied periodic seams shifted 1 block (+45 px) at top peak, true shift as runner-up
        ("2", "5"): make_res([(true_t["5"] - true_t["2"] + np.array([45.0, 0.0]), 0.72),
                              (true_t["5"] - true_t["2"], 0.71)]),
        ("3", "6"): make_res([(true_t["6"] - true_t["3"] + np.array([45.0, 0.0]), 0.70),
                              (true_t["6"] - true_t["3"], 0.69)]),
        # Conflicted degree-2 corner sheet "7": bogus top peak on 1-7 (+70 px east) and true 2.5-px-offset secondary
        # peak vs true top peak on 4-7 — requires `_consensus_2d` (fails if `_consensus_2d` is disabled).
        ("1", "7"): make_res([(np.array([-30.0, 0.0]), 0.045), (np.array([-97.5, 0.0]), 0.032)], bg=1e-4, sigma=0.8),
        ("4", "7"): make_res([(true_t["7"] - true_t["4"], 0.048), (np.array([-55.0, -100.0]), 0.035)], bg=1e-4, sigma=0.8),
    }
    edges = [{"a": a, "b": b, "sim": res[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res]
    P = {"d": 10, "sheets": sheets, "rs": rs, "results": res}
    world, w, _, _, rounds, *_ = mixture.solve(_DummyYear(edges), P, peak_r=3)
    assert rounds < 25
    for s in sheets:
        assert np.hypot(*(world[s][2] - true_t[s])) < 3.0
    assert all(wv > 0.95 for wv in w.values())


def test_mixture_consensus_cuts_repairs_bridged_rigid_blocks():
    """`_consensus_cuts` shifts an entire multi-sheet Phase-1 rigid block bridged by a bogus edge when 2+ outlier cut
    edges agree on the true block shift."""
    sheets = ["1", "2", "3", "4"]
    true_t = {
        "1": np.array([0.0, 0.0]), "2": np.array([100.0, 0.0]),
        "3": np.array([100.0, 100.0]), "4": np.array([0.0, 100.0]),
    }
    rs = {s: (1.0, 0.0) for s in sheets}
    cb, off, o = np.array([25.0, 25.0]), np.array([250.0, 250.0]), np.zeros(2)

    def make_res(peaks):
        mp = _make_score_map(500, 500, off, o, peaks, bg=1e-4, sigma=1.0)
        pks = [{"sim": (1.0, 0.0, t.copy()), "score": sc, "centre": t + cb} for t, sc in peaks]
        return {"ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 500 * 500, "peaks": pks, "map": mp}

    res = {
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.60)]),
        ("3", "4"): make_res([(true_t["4"] - true_t["3"], 0.60)]),
        ("1", "4"): make_res([(true_t["4"] - true_t["1"] + np.array([0.0, -70.0]), 0.30),
                              (true_t["4"] - true_t["1"], 0.20)]),
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.45),
                              (true_t["3"] - true_t["2"] + np.array([40.0, 0.0]), 0.44)]),
        ("1", "3"): make_res([(true_t["3"] - true_t["1"], 0.40),
                              (true_t["3"] - true_t["1"] + np.array([40.0, 0.0]), 0.39)]),
    }
    edges = [{"a": a, "b": b, "sim": res[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res]
    P = {"d": 10, "sheets": sheets, "rs": rs, "results": res}
    world, w, *_ = mixture.solve(_DummyYear(edges), P, peak_r=3)
    for s in sheets:
        assert np.hypot(*(world[s][2] - true_t[s])) < 2.0
    assert w[("2", "3")] > 0.99 and w[("1", "3")] > 0.99 and w[("1", "4")] > 0.99


# ---------------------------------------------------------------- Step 4 & inputs tests

def test_solve_held_outlier_crossings_and_mixed_dpi():
    """`solve_held` resists gross outlier crossings via Gaussian + uniform-disc mixture weighting and accurately solves
    a mixed-DPI 3-sheet graph matching `page_matrix` half-pixel scaling."""
    # Mixed-DPI page_matrix convention check
    M_pm = run_year.page_matrix((1.0, 0.0, np.array([10.0, 20.0])), d=6, d_s=10)
    assert join.matrix_sim(M_pm)[0] == pytest.approx(0.6)
    assert (M_pm @ np.array([4.5, 4.5, 1.0]))[:2] == pytest.approx([62.5, 122.5])

    rng = np.random.default_rng(42)
    M_true = {
        "1": np.eye(3),
        "2": join.sim_matrix((1.005, 0.004, np.array([1200.0, 20.0]))),
        "3": join.sim_matrix((0.602, -0.008, np.array([600.0, 1100.0]))),
    }

    def make_corr(a, b, n=24, n_out=0):
        pb = rng.uniform(200.0, 1800.0, size=(n, 2))
        M_ba = np.linalg.inv(M_true[a]) @ M_true[b]
        pa = pb @ M_ba[:2, :2].T + M_ba[:2, 2] + rng.normal(0.0, 1.0, size=(n, 2))
        if n_out:
            pa[:n_out] += np.array([45.0, -35.0])
        return pa, pb, np.ones(n)

    corr = {
        ("1", "2"): make_corr("1", "2", n_out=4),
        ("1", "3"): make_corr("1", "3"),
        ("2", "3"): make_corr("2", "3"),
    }
    M_init = {
        "1": np.eye(3),
        "2": join.sim_matrix((1.0, 0.0, np.array([1190.0, 28.0]))),
        "3": join.sim_matrix((0.6, 0.0, np.array([612.0, 1088.0]))),
    }
    hold = {"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (0.6, 0.0)}
    sig2 = s2_year.crossing_sigma2(corr, M_init)
    M_rob = s2_year.solve_held(["1", "2", "3"], corr, "1", M_init, hold, s_rot=0.02, s_size=0.02, sigma2_c=sig2,
                               radii={k: 60 for k in corr})
    M_pln = s2_year.solve_held(["1", "2", "3"], corr, "1", M_init, hold, s_rot=0.02, s_size=0.02, sigma2_c=sig2,
                               radii=None)

    pa12, pb12, _ = corr[("1", "2")]
    err_rob = np.median(np.hypot(*(pa12[4:] - (pb12[4:] @ M_rob["2"][:2, :2].T + M_rob["2"][:2, 2])).T))
    err_pln = np.median(np.hypot(*(pa12[4:] - (pb12[4:] @ M_pln["2"][:2, :2].T + M_pln["2"][:2, 2])).T))
    assert err_rob < 2.0 and err_rob < 0.5 * err_pln
    r3, th3, t3 = join.matrix_sim(M_rob["3"])
    assert abs(r3 - 0.602) < 0.005 and abs(th3 - (-0.008)) < 0.005
    assert np.hypot(*(t3 - np.array([600.0, 1100.0]))) < 5.0

    # `bbox_overlap` 8x coarse warp (rotated + scaled) and `repeat_r` mirror-tail guard on narrow overlaps
    ka = np.zeros((200, 200), dtype=bool)
    ka[20:180, 20:180] = True
    kb = np.zeros((160, 160), dtype=bool)
    kb[10:150, 10:150] = True
    box = s2_year.bbox_overlap(ka, kb, join.sim_matrix((1.1, math.radians(5.0), np.array([70.0, 25.0]))))
    assert box is not None and 60 <= box[0] <= 90 and 165 <= box[2] <= 190
    narrow = np.zeros((40, 24), dtype=np.float32)
    narrow[:, 12] = 1.0
    R_nar, reps_nar = s2_year.repeat_r(narrow, (0, 0, 24, 40), scale=6)
    assert reps_nar[0] <= 24 * 6 and R_nar <= 12 * 6


def test_sheet_neighbours_csv_integrity(monkeypatch):
    """Every series in `inputs/sheet_neighbours.csv` references valid sheets, has reciprocal non-duplicate rows with
    consistent cardinal sides, forms a single connected component, and covers all 22 pre- and post-1980 series."""
    monkeypatch.setattr(config, "INPUTS_DIR", Path(__file__).resolve().parents[1] / "inputs")
    valid_sides = set(join.OPP)
    by_series: dict[str, list[dict[str, str]]] = {}
    with open(config.INPUTS_DIR / "sheet_neighbours.csv", newline="") as f:
        for row in csv.DictReader(f):
            assert row["side"] in valid_sides and row["sheet"] != row["neighbour"]
            by_series.setdefault(row["series"], []).append(row)

    expected_series = {
        "1921", "1929", "1935", "1948", "1960", "1964", "1968", "1972", "1975", "1980",
        "1980-1990-zoning", "1980-1990-height", "1980-1990-su",
        "1990-1996-zoning", "1990-1996-height", "1990-1996-su",
        "1996-2000-zoning", "1996-2000-height", "1996-2000-su",
        "2000-digital-zoning", "2000-digital-height", "2000-digital-su",
    }
    assert expected_series.issubset(by_series)

    for series, rows in sorted(by_series.items()):
        edges = run_year.neighbour_edges(series, place_streets.series_sheets(series))
        assert edges
        seen: dict[tuple[str, str], str] = {}
        for r in rows:
            pair = (r["sheet"], r["neighbour"])
            assert pair not in seen
            seen[pair] = r["side"]
        for (a, b), side in seen.items():
            assert (b, a) in seen
            if series not in {"1921", "1929", "1935", "1948"}:
                assert seen[(b, a)] == join.OPP[side]
        used = sorted({x for a, b, _, _ in edges for x in (a, b)}, key=run_year.nat)
        assert len(run_year.groups(used, edges)) == 1


# ---------------------------------------------------------------- today.npz coarse prior (`anchor.py`) tests

def test_anchor_city_index_propagation_paper_streets_and_compass_guard():
    """Real Chamfer FFT + ICP test: `CityIndex` unwraps far-east sheets past `Nx // 2`; `_anchor_group` propagates
    across photocopy-zoomed (1.12x), diagonal (+48 deg), and >50%-unmatched paper-street sheets (`med_ft > 80`,
    `inlier_med_ft <= 45`), rejects wrong-side compass jumps, leaves ultra-sparse sheets unanchored, and `anchor_rs`
    preserves crisp Step-1 rotations within +-2.5 deg while overriding a 45-deg outlier via circular median."""
    rng = np.random.default_rng(202)
    idx = anchor.CityIndex.from_points(_synthetic_city_crossings(rng))
    shape = (3600, 3000)
    c0 = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)

    # Far-east sheet (past Nx // 2 FFT wrap) with 25% spurious crossings
    cr_e, M_e = _cut_sheet_from_city(
        idx.t_xy, (6015000.0, 6022000.0, -2098000.0, -2089000.0),
        scale=3.95, ang_deg=2.5, shape=shape, rng=rng, extra_n=50,
    )
    cs_e = anchor.search_sheet(idx, cr_e, c0, 3.80, 0.0, np.linspace(0.84, 1.20, 8), (-4.0, 0.0, 4.0))
    assert cs_e and cs_e[0][1].hit80 >= 0.65 and cs_e[0][1].med_ft < 25.0
    assert abs(cs_e[0][1].scale - 3.95) / 3.95 < 0.015
    assert float(np.hypot(*(cs_e[0][1].centre_ft - (c0 @ M_e[:2, :2].T + M_e[:2, 2])))) < 40.0

    # Group propagation: "1" seed, "2" 1.12x photocopy zoom, "3" +47.25 deg off-grid diagonal, "5" paper-street sheet
    cr1, _ = _cut_sheet_from_city(idx.t_xy, (5985000.0, 5995000.0, -2118000.0, -2105000.0), 3.60, -2.0, shape, rng)
    cr2, _ = _cut_sheet_from_city(idx.t_xy, (5993000.0, 6002000.0, -2118000.0, -2107000.0), 3.60 * 1.12, -1.5, shape, rng)
    cr3, _ = _cut_sheet_from_city(idx.t_xy, (5993000.0, 6002000.0, -2108000.0, -2097000.0), 3.60, 47.25, shape, rng)
    cr5_base, M5 = _cut_sheet_from_city(idx.t_xy, (5985000.0, 5995000.0, -2098000.0, -2088000.0), 3.60, -1.0, shape, rng)
    cand_ft = np.column_stack([rng.uniform(5985000.0, 5995000.0, 60000), rng.uniform(-2098000.0, -2088000.0, 60000)])
    d_cand, _ = idx.tree.query(cand_ft)
    mid_ft = cand_ft[(d_cand >= 90.0) & (d_cand <= 102.0)][: int(len(cr5_base) * 1.15)]
    spurious = ((mid_ft - np.array([5990000.0, -2093000.0])) @ join.rot(math.radians(-1.0))) / 3.60 + c0
    cr5 = np.vstack([cr5_base, spurious])

    cr_by = {"1": cr1, "2": cr2, "3": cr3, "4": np.zeros((5, 2)), "5": cr5}
    c0_by = {s: c0 for s in cr_by}
    span_by = {s: max(float(np.max(np.ptp(cr_by[s], axis=0))) if len(cr_by[s]) > 5 else 0.0, 0.5 * max(shape))
               for s in cr_by}
    ds = {s: 8 for s in cr_by}

    # Wrong compass side ("5" claimed NORTH of "1") must reject the non-seed sheet
    anc_bad = anchor._anchor_group(["1", "5"], [("1", "5", "N", "S")], cr_by, c0_by, span_by, 8, ds, 22.5, None, idx)
    assert len(anc_bad) == 1, "wrong compass side must reject propagation to the neighbour"

    # Full group with Step-1 outlier on off-grid diagonal "3" (0 deg instead of +49.25 deg) and crisp Step-1 on "2".
    edges = [("1", "2", "E", "W"), ("2", "3", "S", "N"), ("1", "4", "S", "N"), ("1", "5", "S", "N")]
    rs_rot = {"1": (1.0, 0.0), "2": (1.0, math.radians(0.5)), "3": (1.0, 0.0),
              "4": (1.0, math.radians(1.0)), "5": (1.0, math.radians(1.0))}
    anchors = anchor._anchor_group(["1", "2", "3", "4", "5"], edges, cr_by, c0_by, span_by, 8, ds, 16.0, rs_rot, idx)
    assert set(anchors) == {"1", "2", "3", "5"}
    assert abs(anchors["2"].scale / anchors["1"].scale - 1.12) < 0.02
    assert abs(math.degrees(anchors["3"].angle_rad) - 47.25) < 1.0
    assert 70.0 < anchors["5"].med_ft <= 0.5 * idx.d_block and anchors["5"].inlier_med_ft < 0.5 * idx.r_in
    assert anchors["5"].llr > 20.0
    assert float(np.hypot(*(anchors["5"].centre_ft - (c0 @ M5[:2, :2].T + M5[:2, 2])))) < 60.0

    # `_top_peaks_sub` must suppress cut-rim shoulders when `mask_window` clips an outside peak's slope
    yy, xx = np.mgrid[0:60, 0:60]
    slope = np.exp(-0.5 * (((xx - 10.0) ** 2 + (yy - 30.0) ** 2) / 36.0)).astype(np.float32)
    mask_cut = xx >= 16
    assert anchor._top_peaks_sub(slope, None, None, 60, 60, k=3, min_sep=6, mask_window=mask_cut) == []

    # `anchor_rs` keeps Step-1 rotation within measured 5*hypot(s_rot, s_icp), overrides diagonal outlier on "3"
    rs_out = anchor.anchor_rs(
        ["1", "2", "3", "4", "5"], anchors, rs_rot, d_base=8, ds=ds,
        s_rot=math.radians(0.25), d_block=idx.d_block,
    )
    assert rs_out["1"] == (1.0, 0.0)
    assert abs(rs_out["2"][0] - 1.12) < 0.02
    assert abs(math.degrees(rs_out["2"][1]) - 0.5) < 1e-6
    assert abs(math.degrees(rs_out["3"][1]) - 49.25) < 1.5
    assert abs(math.degrees(rs_out["4"][1]) - 1.0) < 1e-6


def test_pair_prior_window_breaks_alias_and_widens_on_rim_shoulder():
    """`pair_prior` computes exact mixed-DPI & centre-anchored rotated translations; `window_pair_res` strips a
    stronger periodic alias outside the window while preserving `bg_full` & local `agree` and suppressing clipped rim
    shoulders so `_window_one` widens 2x to capture a true peak just outside `rad_wpx`."""
    M_a = np.eye(3, dtype=np.float64)
    M_a[:2, :2] = 4.0 * np.eye(2)
    M_b = np.eye(3, dtype=np.float64)
    M_b[:2, :2] = 4.0 * 0.6 * np.eye(2)
    M_b[:2, 2] = 4.0 * np.array([600.0, 120.0])
    cen_b_ft = np.array([1000.0, 1000.0]) @ M_b[:2, :2].T + M_b[:2, 2]
    ancs = {
        "a": anchor.SheetAnchor(M=M_a, scale=4.0, angle_rad=0.0, centre_ft=np.zeros(2), med_ft=25.0, hit80=0.9, n_in=400),
        "b": anchor.SheetAnchor(M=M_b, scale=2.4, angle_rad=0.0, centre_ft=cen_b_ft, med_ft=30.0, hit80=0.9, n_in=400),
    }
    t_prior, rad_wpx = anchor.pair_prior(ancs, "a", "b", d_a=6, d_b=10)
    assert t_prior == pytest.approx([600.2 / 6.0, 120.2 / 6.0], abs=1e-6) and rad_wpx >= 6.0
    # Re-centring around B's working centre preserves B's mapped centre when Step-1 rotation differs slightly
    t_rot, _ = anchor.pair_prior(ancs, "a", "b", d_a=6, d_b=10, th_ba=math.radians(1.0), r_ba=1.0)
    cb_w = (np.array([1000.0, 1000.0]) - 4.5) / 10.0
    assert np.allclose(1.0 * (join.rot(math.radians(1.0)) @ cb_w) + t_rot, cb_w + t_prior, atol=1e-6)

    # Window breaks stronger periodic alias at (145, 20) in favour of true (100, 20)
    off = np.array([50.0, 50.0])
    mp = _make_score_map(120, 240, off, np.zeros(2),
                         [(np.array([145.0, 20.0]), 0.80), (np.array([100.0, 20.0]), 0.72)], bg=0.01, sigma=1.2)
    mp["agree"] = np.full(mp["score"].shape, 0.10, dtype=np.float32)
    mp["agree"][70, 150] = 0.62
    res = {"ratio": 1.0, "turn": 0.0, "cb": np.array([25.0, 25.0]), "allowed_n": mp["score"].size,
           "peaks": [{"sim": (1.0, 0.0, np.array([145.0, 20.0])), "score": 0.80, "agree": 0.15, "N": 100.0,
                      "centre": np.array([170.0, 45.0])}], "map": mp}
    rw = anchor.window_pair_res(res, np.array([101.0, 20.0]), rad_wpx=15.0, peak_r=3)
    assert np.hypot(*(rw["peaks"][0]["sim"][2] - np.array([100.0, 20.0]))) < 0.6
    assert rw["peaks"][0]["agree"] == pytest.approx(0.62, abs=1e-5) and rw["bg_full"] > 0.009 and "agree" not in rw["map"]

    # Clipped rim shoulder at r=14 for true peak at (17, 0) is suppressed, triggering `_window_one` 2x widening
    t_true = np.array([17.0, 0.0])
    mp_rim = _make_score_map(200, 200, np.array([100.0, 100.0]), np.zeros(2), [(t_true, 0.80)], bg=0.005, sigma=3.5)
    mp_rim["agree"] = np.full(mp_rim["score"].shape, 0.60, dtype=np.float32)
    res_rim = {"ratio": 1.0, "turn": 0.0, "cb": np.zeros(2), "allowed_n": mp_rim["score"].size,
               "peaks": [{"sim": (1.0, 0.0, t_true.copy()), "score": 0.80, "agree": 0.60, "N": 50.0, "centre": t_true}],
               "map": mp_rim}
    rw_tight = anchor.window_pair_res(res_rim, np.zeros(2), rad_wpx=14.0, peak_r=3)
    assert not rw_tight["peaks"] or rw_tight["peaks"][0]["score"] <= 0.01
    rw_wide = run_nosweep._window_one(res_rim, np.zeros(2), rad_wpx=14.0)
    assert rw_wide["peaks"] and np.hypot(*(rw_wide["peaks"][0]["sim"][2] - t_true)) < 0.6


def test_anchored_evidence_hybrid_balancing_and_contradiction_pruning():
    """`_prune_contradicted_priors` drops a bad hub (even against degree-1 leaf neighbours) when print-to-print `lines`
    contradicts its window; `_select_anchored_evidence` gates spurious `lines` on abutting seams, balances hybrid maps
    onto the majority `bg_full`, and solves cleanly through `mixture.solve`."""
    def _mk(t_pk, sc, bg, agree_v, bg_agree=0.12):
        mp = _make_score_map(240, 240, np.array([120.0, 120.0]), np.zeros(2), [(t_pk, sc)], bg=bg, sigma=1.2)
        mp["agree"] = np.full(mp["score"].shape, bg_agree, dtype=np.float32)
        py, px = int(round(120 + t_pk[1])), int(round(120 + t_pk[0]))
        mp["agree"][max(0, py - 2):py + 3, max(0, px - 2):px + 3] = agree_v
        return {
            "ratio": 1.0, "turn": 0.0, "cb": np.array([10.0, 10.0]), "allowed_n": mp["score"].size,
            "peaks": [{"sim": (1.0, 0.0, t_pk.copy()), "score": sc, "agree": agree_v, "N": 50.0, "centre": t_pk + 10.0}],
            "map": mp,
        }

    # (a) Contradiction pruning: degree-1 leaves A, B must not shield bad hub X (un-windowing weak edge (X, C) too),
    # while keeping unrelated consistent edge (C, D).
    t_bad, t_real = np.array([-40.0, -40.0]), np.array([50.0, 50.0])
    anc_ok = anchor.SheetAnchor(M=np.eye(3), scale=2.15, angle_rad=0.0, centre_ft=np.zeros(2), med_ft=20.0, hit80=0.9, n_in=300)
    res_hub = {("A", "X"): _mk(t_real, 0.20, 0.002, 0.75), ("B", "X"): _mk(t_real, 0.20, 0.002, 0.75),
               ("X", "C"): _mk(t_real, 0.02, 0.002, 0.20), ("C", "D"): _mk(t_real, 0.20, 0.002, 0.75)}
    pr_hub = {("A", "X"): (t_bad, 12.0), ("B", "X"): (t_bad, 12.0),
              ("X", "C"): (t_bad, 12.0), ("C", "D"): (t_real, 12.0)}
    pruned = run_nosweep._prune_contradicted_priors(
        res_hub, pr_hub, {s: anc_ok for s in "ABCDX"}, {s: s for s in "ABCDX"},
    )
    assert set(pruned) == {("C", "D")}

    # (b) Hybrid windowed 3-sheet loop + abutting seam gating -> `mixture.solve`, plus `--no-prior` `_select_auto_evidence`
    t12, t23, t13 = np.array([60.0, 0.0]), np.array([0.0, 50.0]), np.array([60.0, 50.0])
    res_l = {
        ("1", "2"): _mk(t12, 0.10, 0.002, 0.60),  # overlapping -> lines
        ("2", "3"): _mk(t23, 0.06, 0.002, 0.05),  # higher SBR in lines (30 vs 25) but agree 0.05 -> MUST pick frontier
        ("1", "3"): _mk(t13, 0.10, 0.002, 0.60),  # overlapping -> lines
    }
    res_f = {
        ("1", "2"): _mk(t12, 0.12, 0.010, 0.30),
        ("2", "3"): _mk(t23, 0.25, 0.010, 0.55),
        ("1", "3"): _mk(t13, 0.12, 0.010, 0.30),
    }
    ev_auto, picked_auto, failed_auto = run_nosweep._select_auto_evidence(
        {("1", "2"): res_l[("1", "2")], ("1", "3"): res_l[("1", "3")]}, {("2", "3"): "empty"},
        res_f, {}, {"1": "1", "2": "2", "3": "3"},
    )
    assert ev_auto == "lines" and not failed_auto and picked_auto[("2", "3")]["ev"] == "frontier"
    priors = {("1", "2"): (t12, 15.0), ("2", "3"): (t23, 15.0), ("1", "3"): (t13, 15.0)}
    ev, picked, failed = run_nosweep._select_anchored_evidence(res_l, {}, res_f, {}, priors, {"1": "1", "2": "2", "3": "3"})
    assert ev == "hybrid" and not failed
    assert picked[("1", "2")]["ev"] == "lines" and picked[("2", "3")]["ev"] == "frontier"
    assert picked[("2", "3")]["bg_full"] == pytest.approx(picked[("1", "2")]["bg_full"], rel=0.15)
    edges = [{"a": a, "b": b, "sim": picked[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in picked]
    P = {"d": 10, "sheets": ["1", "2", "3"], "rs": {s: (1.0, 0.0) for s in ("1", "2", "3")}, "results": picked}
    world, w, *_ = mixture.solve(_DummyYear(edges), P, peak_r=3)
    assert np.hypot(*(world["2"][2] - t12)) < 1.0 and np.hypot(*(world["3"][2] - t13)) < 1.0
    assert all(wv > 0.90 for wv in w.values())

    # (c) Real `fourier.pair_at` abutting maps: `frontier` must beat spurious whitened-phase `lines` inside the window
    full = np.zeros((240, 320), np.float32)
    for x in (25, 65, 110, 155, 195, 240, 285):
        full[:, x - 1:x + 2] = 1.0
    for y in (20, 60, 105, 155, 200):
        full[y - 1:y + 2, :] = 1.0
    a_ab, b_ab = full[:, :156].copy(), full[:, 155:].copy()
    ma_ab, mb_ab = np.ones_like(a_ab), np.ones_like(b_ab)
    fa_ab = join.frontier_pics(a_ab, ma_ab, 3)["E"]
    fb_ab = join.frontier_pics(b_ab, mb_ab, 3)["W"]
    rl_ab = join.pair_at(a_ab, ma_ab, b_ab, mb_ab, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True)
    rf_ab = join.pair_at(fa_ab, ma_ab, fb_ab, mb_ab, "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    ev_ab, pk_ab, fail_ab = run_nosweep._select_anchored_evidence(
        {("A", "B"): rl_ab}, {}, {("A", "B"): rf_ab}, {},
        {("A", "B"): (np.array([155.0, 0.0]), 15.0)}, {"A": "A", "B": "B"},
    )
    assert not fail_ab and ev_ab == "frontier" and pk_ab[("A", "B")]["ev"] == "frontier"
    assert np.hypot(*(pk_ab[("A", "B")]["peaks"][0]["sim"][2] - np.array([155.0, 0.0]))) < 2.5
