"""Unit tests for neighbour sheet joining (`sfzmaps.place.join`).

Breakage-detecting tests (no `data/` files required) covering pairwise matching, global solvers,
the `today.npz` coarse prior, and `inputs/sheet_neighbours.csv` integrity.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest

from sfzmaps import config
from sfzmaps.place import join as anchor, join as match, join as run, join as solve, streets as place_streets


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
    pw, mw, _ = match.warp(img, np.ones_like(img, dtype=np.float32), 1.0, -math.radians(deg_ccw))
    return pw.astype(np.float32), (mw > 0.5).astype(np.float32)


def _curve_with_peaks(peaks: list[tuple[float, float]], bg: float = 0.05, width_deg: float = 1.5) -> np.ndarray:
    dth = match.D_THETA
    nt = int(round(180.0 / dth))
    angs = (np.arange(nt) * dth + 90.0) % 180.0 - 90.0
    row = np.full(nt, bg, dtype=np.float64)
    for deg, h in peaks:
        diff = ((angs - deg + 90.0) % 180.0) - 90.0
        row = np.maximum(row, bg + (h - bg) * np.exp(-0.5 * (diff / width_deg) ** 2))
    return row


def _make_score_map(h: int, w: int, off: np.ndarray, o: np.ndarray,
                    peaks: list[tuple[np.ndarray, float]], bg: float = 1e-4, sigma: float = 1.0) -> dict:
    score = np.full((h, w), bg, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for t_sim, val in peaks:
        ij = (t_sim - o) + off
        bump = bg + (val - bg) * np.exp(-0.5 * ((xx - ij[0]) ** 2 + (yy - ij[1]) ** 2) / (sigma ** 2))
        score = np.maximum(score, bump.astype(np.float32))
    return {"score": score, "hp": np.ones((h, w), dtype=bool), "off": off.astype(float), "o": o.astype(float)}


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


def _cut_sheet_from_city(t_xy_down: np.ndarray, box_ft: tuple[float, float, float, float],
                         scale: float, ang_deg: float, shape: tuple[int, int],
                         rng: np.random.Generator, noise_ft: float = 8.0, extra_n: int = 0):
    x0, x1, y0, y1 = box_ft
    m = (t_xy_down[:, 0] >= x0) & (t_xy_down[:, 0] <= x1) & (t_xy_down[:, 1] >= y0) & (t_xy_down[:, 1] <= y1)
    pts = t_xy_down[m] + rng.normal(0.0, noise_ft, size=(int(m.sum()), 2))
    cen_ft = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float64)
    c0 = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)
    R = match.rot(math.radians(ang_deg))
    cr = ((pts - cen_ft) @ R) / scale + c0
    if extra_n > 0:
        cr = np.vstack([cr, np.column_stack([rng.uniform(200.0, shape[1] - 200.0, extra_n),
                                             rng.uniform(200.0, shape[0] - 200.0, extra_n)])])
    M_true = np.eye(3, dtype=np.float64)
    M_true[:2, :2], M_true[:2, 2] = scale * R, cen_ft - scale * (R @ c0)
    return cr, M_true


# ---------------------------------------------------------------- Step 1 tests

def test_sheet_turn_unit_scale_and_diagonal():
    """`sheet_turn` recovers both small (+6 deg) and diagonal (-48 deg) rotations at unit working scale."""
    base = _grid_image(200, 200, xs=[20, 45, 70, 95, 120, 145, 170], ys=[25, 65, 105, 145, 185], width=3)
    mask = np.ones_like(base)

    b_small, mb_small = _rotate_image(base, -6.0)
    th, info = match.sheet_turn(base, mask, 0.0, b_small, mb_small, 0.0, "E", "W")
    assert info["height"] > 0.0 and abs(-math.degrees(th) - 6.0) < 1.0

    b_diag, mb_diag = _rotate_image(base, 48.0)
    th_d, _ = match.sheet_turn(base, mask, 0.0, b_diag, mb_diag, 0.0, "S", "N")
    assert abs(-math.degrees(th_d) - (-48.0)) < 1.5


def test_solve_turns_outlier_curvature_and_diagonal_consensus():
    """`solve_turns` downweights broad flat-tabletop spectra and resolves a diagonal sheet via 1-D consensus."""
    g_c = ["5", "6", "12", "13"]
    meas_c = {
        ("5", "6"): (-math.radians(-0.4), 0.70, _curve_with_peaks([(-0.4, 0.70)], width_deg=1.2)),
        ("5", "13"): (-math.radians(-2.8), 0.85, _curve_with_peaks([(-2.8, 0.85)], width_deg=1.0)),
        ("12", "13"): (-math.radians(0.2), 0.65, _curve_with_peaks([(0.2, 0.65)], width_deg=1.3)),
        ("6", "12"): (-math.radians(-4.2), 0.58, _curve_with_peaks([(-4.2, 0.58)], bg=0.25, width_deg=12.0)),
    }
    out_c, _, _, _ = solve.solve_turns(g_c, meas_c, {s: s for s in g_c})
    assert abs(-math.degrees(out_c["12"][1]) - (-3.0)) < 0.3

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
    out_d, _, rot_w, _ = solve.solve_turns(g_d, meas_d, {s: s for s in g_d})
    for s, want in {"1": 0.0, "2": 0.3, "6": -6.0, "7": -4.9, "8": -54.5, "9": -4.8, "12": -7.5}.items():
        assert abs(-math.degrees(out_d[s][1]) - want) < 0.8
    assert rot_w[("1", "8")] > 0.9 and rot_w[("7", "8")] > 0.9 and rot_w[("8", "9")] > 0.9


# ---------------------------------------------------------------- Step 3 tests

def test_frontier_and_lines_matching_with_rotated_abutting_seams():
    """`frontier` matches abutting and tilted N/S seams and breaks straight-seam plateaus; `lines` wins on overlaps."""
    world = _grid_image(180, 320, xs=[20, 48, 82, 110, 145, 160, 185, 218, 250, 285],
                        ys=[20, 46, 84, 114, 152], width=3)
    a_abut, b_abut = np.zeros((180, 200), np.float32), np.zeros((180, 200), np.float32)
    a_abut[:, :162], b_abut[:, 38:200] = world[:, :162], world[:, 158:320]
    ma, mb = np.ones_like(a_abut), np.ones_like(b_abut)

    res_f = match.pair_at(match.frontier_pics(a_abut, ma, 3)["E"], ma,
                          match.frontier_pics(b_abut, mb, 3)["W"], mb,
                          "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    res_l = match.pair_at(a_abut, ma, b_abut, mb, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True)
    dx_f, dy_f = res_f["peaks"][0]["sim"][2]
    assert abs(dx_f - 120.0) <= 2.0 and abs(dy_f) <= 2.0 and res_f["peaks"][0]["agree"] > res_l["peaks"][0]["agree"]

    a_ov, b_ov = world[:, :200].copy(), world[:, 120:320].copy()
    res_ov_l = match.pair_at(a_ov, ma, b_ov, mb, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True)
    res_ov_f = match.pair_at(match.frontier_pics(a_ov, ma, 3)["E"], ma,
                             match.frontier_pics(b_ov, mb, 3)["W"], mb,
                             "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    assert abs(res_ov_l["peaks"][0]["sim"][2][0] - 120.0) <= 1.5
    assert res_ov_l["peaks"][0]["agree"] > res_ov_f["peaks"][0]["agree"]

    # Straight horizontal seam with unique double-width boulevard: 2-channel `(F, T)` locks along-seam shift
    w_str = _grid_image(220, 360, xs=[30, 54, 78, 102, 126, 150, 174, 184, 210, 234, 258, 282, 306, 330],
                        ys=[20, 60, 110, 160, 200], width=3)
    sa, sb = np.zeros((150, 360), np.float32), np.zeros((150, 360), np.float32)
    sa[:112, 40:320], sb[28:140, 20:340] = w_str[:112, 40:320], w_str[108:220, 20:340]
    m_str = np.ones_like(sa)
    res_str = match.pair_at(match.frontier_pics(sa, m_str, 3)["S"], m_str,
                            match.frontier_pics(sb, m_str, 3)["N"], m_str,
                            "S", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    assert abs(res_str["peaks"][0]["sim"][2][0]) <= 2.0 and abs(res_str["peaks"][0]["sim"][2][1] - 80.0) <= 2.0

    # Tilted N/S abutting seam (+5 deg ccw)
    w_v = _grid_image(260, 180, xs=[20, 48, 86, 122, 156], ys=[20, 55, 92, 130, 168, 205, 240], width=3)
    a_s, b_n = np.zeros((160, 180), np.float32), np.zeros((160, 180), np.float32)
    a_s[:132, :], b_n[28:158, :] = w_v[:132, :], w_v[128:258, :]
    b_rot, mb_rot = _rotate_image(b_n, 5.0)
    res_ns = match.pair_at(match.frontier_pics(a_s, np.ones_like(a_s), 3)["S"], np.ones_like(a_s),
                           match.frontier_pics(b_rot, mb_rot, 3)["N"], mb_rot,
                           "S", 3, math.radians(5.0), 1.0, 0.0, ev="frontier", keep_map=True)
    cx, cy = res_ns["peaks"][0]["centre"]
    assert abs(cx - 90.0) <= 3.0 and abs(cy - 180.0) <= 3.0

    # Sparse corner seam keeps full `allowed_n` and is downweighted as an outlier in `solve_mixture`
    a_sp, b_sp = np.zeros((180, 200), np.float32), np.zeros((180, 200), np.float32)
    a_sp[140:160, 178:181], b_sp[12:15, 10:35] = 1.0, 1.0
    res_sp = match.pair_at(match.frontier_pics(a_sp, ma, 3)["E"], ma,
                           match.frontier_pics(b_sp, mb, 3)["W"], mb,
                           "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    assert res_sp["allowed_n"] > 20_000
    res_all = {("1", "2"): res_f, ("2", "3"): res_f, ("1", "3"): res_sp}
    world_sol, w_sol, *_ = solve.solve_mixture(["1", "2", "3"], list(res_all), res_all,
                                               {s: (1.0, 0.0) for s in ("1", "2", "3")}, d_root=10, peak_r=3)
    assert w_sol[("1", "2")] > 0.95 and w_sol[("2", "3")] > 0.95 and w_sol[("1", "3")] < 0.05
    assert abs(world_sol["3"][2][0] - 240.0) <= 4.0


def test_depth_weight_no_breadth_penalty():
    """`depth_weight` penalizes depth across the joining side only, never along-side stagger."""
    ma, mb = np.ones((60, 60), np.float32), np.ones((60, 60), np.float32)
    s = match.Overlap(np.random.default_rng(0).random((60, 60)), ma, np.random.default_rng(1).random((60, 60)), mb)
    f = match.depth_weight(s.N.shape, s.off, ma, mb, 0.0, "S")
    row = int(45 + s.off[1])
    assert f[row, int(s.off[0])] == pytest.approx(f[row, int(35 + s.off[0])], abs=1e-6)
    assert f[row, int(s.off[0])] > f[int(10 + s.off[1]), int(s.off[0])]


# ---------------------------------------------------------------- Step 4 tests

def test_mixture_periodic_aliases_and_consensus_2d():
    """`solve_mixture` resists tied periodic aliases and relies on `_consensus_2d` to rescue conflicted sheet `"7"`."""
    sheets = ["1", "2", "3", "4", "5", "6", "7"]
    true_t = {"1": np.array([0.0, 0.0]), "2": np.array([100.0, 0.0]), "3": np.array([200.0, 0.0]),
              "4": np.array([0.0, 100.0]), "5": np.array([100.0, 100.0]), "6": np.array([200.0, 100.0]),
              "7": np.array([-100.0, 0.0])}
    cb, off, o = np.array([25.0, 25.0]), np.array([150.0, 150.0]), np.zeros(2)

    def make_res(peaks, bg=0.01, sigma=1.1):
        mp = _make_score_map(300, 300, off, o, peaks, bg=bg, sigma=sigma)
        return {"ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 300 * 300,
                "peaks": [{"sim": (1.0, 0.0, t.copy()), "score": sc, "centre": t + cb} for t, sc in peaks], "map": mp}

    res = {
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.30), (np.array([40.0, 0.0]), 0.12)]),
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.28), (np.array([40.0, 0.0]), 0.11)]),
        ("1", "4"): make_res([(true_t["4"] - true_t["1"], 0.26), (np.array([0.0, 40.0]), 0.10)]),
        ("4", "5"): make_res([(true_t["5"] - true_t["4"], 0.25), (np.array([40.0, 0.0]), 0.11)]),
        ("5", "6"): make_res([(true_t["6"] - true_t["5"], 0.25), (np.array([40.0, 0.0]), 0.10)]),
        ("2", "5"): make_res([(true_t["5"] - true_t["2"] + np.array([45.0, 0.0]), 0.72), (true_t["5"] - true_t["2"], 0.71)]),
        ("3", "6"): make_res([(true_t["6"] - true_t["3"] + np.array([45.0, 0.0]), 0.70), (true_t["6"] - true_t["3"], 0.69)]),
        ("1", "7"): make_res([(np.array([-30.0, 0.0]), 0.045), (np.array([-97.5, 0.0]), 0.032)], bg=1e-4, sigma=0.8),
        ("4", "7"): make_res([(true_t["7"] - true_t["4"], 0.048), (np.array([-55.0, -100.0]), 0.035)], bg=1e-4, sigma=0.8),
    }
    world, w, _, rounds, *_ = solve.solve_mixture(sheets, list(res), res, {s: (1.0, 0.0) for s in sheets}, d_root=10, peak_r=3)
    assert rounds < 25 and all(wv > 0.95 for wv in w.values())
    for s in sheets:
        assert np.hypot(*(world[s][2] - true_t[s])) < 3.0


def test_mixture_consensus_cuts_repairs_bridged_rigid_blocks():
    """`_consensus_cuts` shifts a bridged multi-sheet block when 2+ cut edges agree on the true shift."""
    sheets = ["1", "2", "3", "4"]
    true_t = {"1": np.array([0.0, 0.0]), "2": np.array([100.0, 0.0]), "3": np.array([100.0, 100.0]), "4": np.array([0.0, 100.0])}
    cb, off, o = np.array([25.0, 25.0]), np.array([250.0, 250.0]), np.zeros(2)

    def make_res(peaks):
        mp = _make_score_map(500, 500, off, o, peaks, bg=1e-4, sigma=1.0)
        return {"ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 500 * 500,
                "peaks": [{"sim": (1.0, 0.0, t.copy()), "score": sc, "centre": t + cb} for t, sc in peaks], "map": mp}

    res = {
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.60)]),
        ("3", "4"): make_res([(true_t["4"] - true_t["3"], 0.60)]),
        ("1", "4"): make_res([(true_t["4"] - true_t["1"] + np.array([0.0, -70.0]), 0.30), (true_t["4"] - true_t["1"], 0.20)]),
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.45), (true_t["3"] - true_t["2"] + np.array([40.0, 0.0]), 0.44)]),
        ("1", "3"): make_res([(true_t["3"] - true_t["1"], 0.40), (true_t["3"] - true_t["1"] + np.array([40.0, 0.0]), 0.39)]),
    }
    world, w, *_ = solve.solve_mixture(sheets, list(res), res, {s: (1.0, 0.0) for s in sheets}, d_root=10, peak_r=3)
    for s in sheets:
        assert np.hypot(*(world[s][2] - true_t[s])) < 2.0
    assert w[("2", "3")] > 0.99 and w[("1", "3")] > 0.99 and w[("1", "4")] > 0.99


# ---------------------------------------------------------------- Step 5 & inputs tests

def test_solve_held_outlier_crossings_and_mixed_dpi():
    """`solve_held` resists outlier crossings, handles mixed-DPI `page_matrix`, and `bbox_overlap`/`repeat_r` align."""
    M_pm = run.page_matrix((1.0, 0.0, np.array([10.0, 20.0])), d_root=6, d_s=10)
    assert match.matrix_sim(M_pm)[0] == pytest.approx(0.6)
    assert (M_pm @ np.array([4.5, 4.5, 1.0]))[:2] == pytest.approx([62.5, 122.5])

    rng = np.random.default_rng(42)
    M_true = {
        "1": np.eye(3),
        "2": match.sim_matrix((1.005, 0.004, np.array([1200.0, 20.0]))),
        "3": match.sim_matrix((0.602, -0.008, np.array([600.0, 1100.0]))),
    }

    def make_corr(a, b, n=24, n_out=0):
        pb = rng.uniform(200.0, 1800.0, size=(n, 2))
        M_ba = np.linalg.inv(M_true[a]) @ M_true[b]
        pa = pb @ M_ba[:2, :2].T + M_ba[:2, 2] + rng.normal(0.0, 1.0, size=(n, 2))
        if n_out:
            pa[:n_out] += np.array([45.0, -35.0])
        return pa, pb

    corr = {("1", "2"): make_corr("1", "2", n_out=4), ("1", "3"): make_corr("1", "3"), ("2", "3"): make_corr("2", "3")}
    M_init = {"1": np.eye(3), "2": match.sim_matrix((1.0, 0.0, np.array([1190.0, 28.0]))),
              "3": match.sim_matrix((0.6, 0.0, np.array([612.0, 1088.0])))}
    hold = {"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (0.6, 0.0)}
    sig2 = match.crossing_sigma2(corr, M_init)
    M_rob = solve.solve_held(["1", "2", "3"], corr, "1", M_init, hold, 0.02, 0.02, sig2, radii={k: 60 for k in corr})
    M_pln = solve.solve_held(["1", "2", "3"], corr, "1", M_init, hold, 0.02, 0.02, sig2, radii=None)

    pa12, pb12 = corr[("1", "2")]
    err_rob = np.median(np.hypot(*(pa12[4:] - (pb12[4:] @ M_rob["2"][:2, :2].T + M_rob["2"][:2, 2])).T))
    err_pln = np.median(np.hypot(*(pa12[4:] - (pb12[4:] @ M_pln["2"][:2, :2].T + M_pln["2"][:2, 2])).T))
    assert err_rob < 2.0 and err_rob < 0.5 * err_pln
    r3, th3, t3 = match.matrix_sim(M_rob["3"])
    assert abs(r3 - 0.602) < 0.005 and abs(th3 - (-0.008)) < 0.005 and np.hypot(*(t3 - np.array([600.0, 1100.0]))) < 5.0

    ka, kb = np.zeros((200, 200), dtype=bool), np.zeros((160, 160), dtype=bool)
    ka[20:180, 20:180], kb[10:150, 10:150] = True, True
    box = match.bbox_overlap(ka, kb, match.sim_matrix((1.1, math.radians(5.0), np.array([70.0, 25.0]))))
    assert box is not None and 60 <= box[0] <= 90 and 165 <= box[2] <= 190
    narrow = np.zeros((40, 24), dtype=np.float32)
    narrow[:, 12] = 1.0
    R_nar, reps_nar = match.repeat_r(narrow, (0, 0, 24, 40), scale=6)
    assert reps_nar[0] <= 24 * 6 and R_nar <= 12 * 6


def test_sheet_neighbours_csv_integrity(monkeypatch):
    """`inputs/sheet_neighbours.csv` covers all 22 series with valid, reciprocal, same-`map_type` layer graphs."""
    from sfzmaps import inputs as sfz_inputs

    monkeypatch.setattr(config, "INPUTS_DIR", Path(__file__).resolve().parents[1] / "inputs")
    by_series: dict[str, list[dict[str, str]]] = {}
    with open(config.INPUTS_DIR / "sheet_neighbours.csv", newline="") as f:
        for row in csv.DictReader(f):
            assert row["side"] in match.OPP and row["sheet"] != row["neighbour"]
            by_series.setdefault(row["series"], []).append(row)

    expected = {
        "1921", "1929", "1935", "1948", "1960", "1964", "1968", "1972", "1975", "1980",
        "1980-1990-zoning", "1980-1990-height", "1980-1990-su",
        "1990-1996-zoning", "1990-1996-height", "1990-1996-su",
        "1996-2000-zoning", "1996-2000-height", "1996-2000-su",
        "2000-digital-zoning", "2000-digital-height", "2000-digital-su",
    }
    assert expected.issubset(set(by_series))
    # 1968 height has two geographically disconnected special-height regions (NE 1SH-2SH and West 4SH-5SH-13SH)
    expected_layer_groups = {("1968", "height"): 2}
    for series, rows in by_series.items():
        valid_sheets = place_streets.series_sheets(series)
        mt = sfz_inputs.map_types(series)
        seen_pairs: dict[tuple[str, str], str] = {}
        for row in rows:
            pair = (row["sheet"], row["neighbour"])
            assert pair not in seen_pairs
            assert mt[row["sheet"]] == mt[row["neighbour"]], f"{series}: cross-layer edge {pair}"
            seen_pairs[pair] = row["side"]
        for (a, b), sa in seen_pairs.items():
            assert (b, a) in seen_pairs
            if series not in {"1921", "1929", "1935", "1948"}:
                assert seen_pairs[(b, a)] == match.OPP[sa]
        edges = run.neighbour_edges(series, valid_sheets)
        by_type: dict[str, list] = {}
        for e in edges:
            by_type.setdefault(mt[e[0]], []).append(e)
        for layer, layer_edges in by_type.items():
            layer_sheets = [s for s in valid_sheets if s in {x for e in layer_edges for x in e[:2]}]
            want = expected_layer_groups.get((series, layer), 1)
            assert len(run.groups(layer_sheets, layer_edges)) == want, (series, layer)
        singletons, reasons = run.singleton_sheets(series, valid_sheets, {x for e in edges for x in e[:2]})
        if series == "1964":
            assert singletons == ["20180102105639444-p15"]
        elif series == "1968":
            assert singletons == ["20180102110513967-p16"]
            assert "multi-map" in reasons["20180102110513967-p15"]
        else:
            assert singletons == [], (series, singletons)


# ---------------------------------------------------------------- today.npz coarse prior tests

def test_anchor_city_index_propagation_paper_streets_and_compass_guard():
    """`CityIndex` unwraps far-east sheets; `_anchor_group` handles zoom, off-grid diagonals, paper streets,
    rim-shoulder rejection, compass guards, and measured `anchor_rs` rotation tolerances."""
    rng = np.random.default_rng(202)
    idx = anchor.CityIndex.from_points(_synthetic_city_crossings(rng))
    shape = (3600, 3000)
    c0 = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)

    cr_e, M_e = _cut_sheet_from_city(idx.t_xy, (6015000.0, 6022000.0, -2098000.0, -2089000.0), 3.95, 2.5, shape, rng, extra_n=50)
    cs_e = anchor.search_sheet(idx, cr_e, c0, 3.80, 0.0, np.linspace(0.84, 1.20, 8), (-4.0, 0.0, 4.0))
    assert cs_e and cs_e[0][1].hit80 >= 0.65 and cs_e[0][1].med_ft < 25.0 and abs(cs_e[0][1].scale - 3.95) / 3.95 < 0.015
    assert float(np.hypot(*(cs_e[0][1].centre_ft - (c0 @ M_e[:2, :2].T + M_e[:2, 2])))) < 40.0

    cr1, _ = _cut_sheet_from_city(idx.t_xy, (5985000.0, 5995000.0, -2118000.0, -2105000.0), 3.60, -2.0, shape, rng)
    cr2, _ = _cut_sheet_from_city(idx.t_xy, (5993000.0, 6002000.0, -2118000.0, -2107000.0), 3.60 * 1.12, -1.5, shape, rng)
    cr3, _ = _cut_sheet_from_city(idx.t_xy, (5993000.0, 6002000.0, -2108000.0, -2097000.0), 3.60, 47.25, shape, rng)
    cr5_base, M5 = _cut_sheet_from_city(idx.t_xy, (5985000.0, 5995000.0, -2098000.0, -2088000.0), 3.60, -1.0, shape, rng)
    cand_ft = np.column_stack([rng.uniform(5985000.0, 5995000.0, 60000), rng.uniform(-2098000.0, -2088000.0, 60000)])
    d_cand, _ = idx.tree.query(cand_ft)
    mid_ft = cand_ft[(d_cand >= 90.0) & (d_cand <= 102.0)][: int(len(cr5_base) * 1.15)]
    cr5 = np.vstack([cr5_base, ((mid_ft - np.array([5990000.0, -2093000.0])) @ match.rot(math.radians(-1.0))) / 3.60 + c0])

    cr_by = {"1": cr1, "2": cr2, "3": cr3, "4": np.zeros((5, 2)), "5": cr5}
    c0_by = {s: c0 for s in cr_by}
    span_by = {s: max(float(np.max(np.ptp(cr_by[s], axis=0))) if len(cr_by[s]) > 5 else 0.0, 0.5 * max(shape)) for s in cr_by}
    ds = {s: 8 for s in cr_by}

    assert len(anchor._anchor_group(["1", "5"], [("1", "5", "N", "S")], cr_by, c0_by, span_by, 8, ds, 22.5, None, idx)) == 1

    edges = [("1", "2", "E", "W"), ("2", "3", "S", "N"), ("1", "4", "S", "N"), ("1", "5", "S", "N")]
    rs_rot = {"1": (1.0, 0.0), "2": (1.0, math.radians(0.5)), "3": (1.0, 0.0),
              "4": (1.0, math.radians(1.0)), "5": (1.0, math.radians(1.0))}
    anchors = anchor._anchor_group(["1", "2", "3", "4", "5"], edges, cr_by, c0_by, span_by, 8, ds, 16.0, rs_rot, idx)
    assert set(anchors) == {"1", "2", "3", "5"}
    assert abs(anchors["2"].scale / anchors["1"].scale - 1.12) < 0.02
    assert abs(math.degrees(anchors["3"].angle_rad) - 47.25) < 1.0
    assert 70.0 < anchors["5"].med_ft <= 0.5 * idx.d_block and anchors["5"].inlier_med_ft < 0.5 * idx.r_in and anchors["5"].llr > 20.0
    assert float(np.hypot(*(anchors["5"].centre_ft - (c0 @ M5[:2, :2].T + M5[:2, 2])))) < 60.0

    yy, xx = np.mgrid[0:60, 0:60]
    slope = np.exp(-0.5 * (((xx - 10.0) ** 2 + (yy - 30.0) ** 2) / 36.0)).astype(np.float32)
    assert anchor._top_peaks_sub(slope, None, None, k=3, min_sep=6, mask_window=(xx >= 16)) == []

    rs_out = anchor.anchor_rs(["1", "2", "3", "4", "5"], anchors, rs_rot, d_base=8, ds=ds,
                              s_rot=math.radians(0.25), d_block=idx.d_block)
    assert rs_out["1"] == (1.0, 0.0) and abs(rs_out["2"][0] - 1.12) < 0.02
    # Precision-weighted Bayesian posterior smoothly fuses Step-1 prior & direct ICP (no binary cliff)
    assert abs(math.degrees(rs_out["2"][1]) - 0.5) < 0.05 and abs(math.degrees(rs_out["3"][1]) - 49.25) < 1.5
    assert abs(math.degrees(rs_out["4"][1]) - 1.0) < 0.05

    # When Step-1 is noisy (e.g. s_rot = 0.75 deg) and a sheet deviates by 3 deg, Student-t Bayesian fusion
    # trusts the sharp ICP angle instead of keeping the noisy Step-1 angle.
    assert anchors["1"].rms_ft > 0.0
    rs_noisy = dict(rs_rot, **{"2": (1.0, math.radians(-2.5))})
    rs_post = anchor.anchor_rs(["1", "2", "3", "4", "5"], anchors, rs_noisy, d_base=8, ds=ds,
                               s_rot=math.radians(0.75), d_block=idx.d_block)
    assert abs(math.degrees(rs_post["2"][1]) - 0.5) < 0.20

    # Conversely, when Step-1 is tight (s_rot = 0.25 deg) and a sparse coastal sheet's ICP is noisy
    # and 5 deg off, exact 1-D MAP optimization reaches the Step-1 basin (1-step IRLS stalls ~3 deg off).
    anc_sparse = anchor.SheetAnchor(
        M=np.eye(3), scale=anchors["1"].scale, angle_rad=anchors["1"].angle_rad + math.radians(5.0),
        centre_ft=np.zeros(2), med_ft=60.0, hit80=0.4, n_in=16, inlier_med_ft=45.0, llr=40.0, rms_ft=600.0,
    )
    rs_bimodal = anchor.anchor_rs(
        ["1", "2", "sparse"],
        {"1": anchors["1"], "2": anchors["2"], "sparse": anc_sparse},
        {"1": (1.0, 0.0), "2": (1.0, math.radians(0.5)), "sparse": (1.0, 0.0)},
        d_base=8, ds={"1": 8, "2": 8, "sparse": 8}, s_rot=math.radians(0.25), d_block=idx.d_block,
    )
    assert abs(math.degrees(rs_bimodal["sparse"][1])) < 0.50


def test_pair_prior_window_breaks_alias_and_widens_on_rim_shoulder():
    """`pair_prior` handles mixed DPI & re-centring; `window_pair_res` strips aliases and triggers 2x widening."""
    M_a, M_b = np.eye(3), np.eye(3)
    M_a[:2, :2], M_b[:2, :2], M_b[:2, 2] = 4.0 * np.eye(2), 2.4 * np.eye(2), 4.0 * np.array([600.0, 120.0])
    cen_b_ft = np.array([1000.0, 1000.0]) @ M_b[:2, :2].T + M_b[:2, 2]
    ancs = {
        "a": anchor.SheetAnchor(M=M_a, scale=4.0, angle_rad=0.0, centre_ft=np.zeros(2), med_ft=25.0, hit80=0.9, n_in=400),
        "b": anchor.SheetAnchor(M=M_b, scale=2.4, angle_rad=0.0, centre_ft=cen_b_ft, med_ft=30.0, hit80=0.9, n_in=400),
    }
    t_prior, rad_wpx = anchor.pair_prior(ancs, "a", "b", d_a=6, d_b=10)
    assert t_prior == pytest.approx([600.2 / 6.0, 120.2 / 6.0], abs=1e-6) and rad_wpx >= 6.0
    t_rot, _ = anchor.pair_prior(ancs, "a", "b", d_a=6, d_b=10, th_ba=math.radians(1.0), r_ba=1.0)
    cb_w = (np.array([1000.0, 1000.0]) - 4.5) / 10.0
    assert np.allclose(1.0 * (match.rot(math.radians(1.0)) @ cb_w) + t_rot, cb_w + t_prior, atol=1e-6)

    mp = _make_score_map(120, 240, np.array([50.0, 50.0]), np.zeros(2),
                         [(np.array([145.0, 20.0]), 0.80), (np.array([100.0, 20.0]), 0.72)], bg=0.01, sigma=1.2)
    mp["agree"] = np.full(mp["score"].shape, 0.10, dtype=np.float32)
    mp["agree"][70, 150] = 0.62
    res = {"ratio": 1.0, "turn": 0.0, "cb": np.array([25.0, 25.0]), "allowed_n": mp["score"].size,
           "peaks": [{"sim": (1.0, 0.0, np.array([145.0, 20.0])), "score": 0.80, "agree": 0.15, "N": 100.0, "centre": np.array([170.0, 45.0])}],
           "map": mp}
    rw = anchor.window_pair_res(res, np.array([101.0, 20.0]), rad_wpx=15.0, peak_r=3)
    assert np.hypot(*(rw["peaks"][0]["sim"][2] - np.array([100.0, 20.0]))) < 0.6
    assert rw["peaks"][0]["agree"] == pytest.approx(0.62, abs=1e-5) and rw["bg_full"] > 0.009 and "agree" not in rw["map"]

    t_true = np.array([17.0, 0.0])
    mp_rim = _make_score_map(200, 200, np.array([100.0, 100.0]), np.zeros(2), [(t_true, 0.80)], bg=0.005, sigma=3.5)
    mp_rim["agree"] = np.full(mp_rim["score"].shape, 0.60, dtype=np.float32)
    res_rim = {"ratio": 1.0, "turn": 0.0, "cb": np.zeros(2), "allowed_n": mp_rim["score"].size,
               "peaks": [{"sim": (1.0, 0.0, t_true.copy()), "score": 0.80, "agree": 0.60, "N": 50.0, "centre": t_true}], "map": mp_rim}
    rw_tight = anchor.window_pair_res(res_rim, np.zeros(2), rad_wpx=14.0, peak_r=3)
    assert not rw_tight["peaks"] or rw_tight["peaks"][0]["score"] <= 0.01
    rw_wide = solve.window_one(res_rim, np.zeros(2), rad_wpx=14.0)
    assert rw_wide["peaks"] and np.hypot(*(rw_wide["peaks"][0]["sim"][2] - t_true)) < 0.6


def test_anchored_evidence_hybrid_balancing_and_contradiction_pruning():
    """Contradiction pruning drops a bad hub; `select_anchored_evidence` picks `frontier` on real abutting maps."""
    def _mk(t_pk, sc, bg, agree_v, bg_agree=0.12):
        mp = _make_score_map(240, 240, np.array([120.0, 120.0]), np.zeros(2), [(t_pk, sc)], bg=bg, sigma=1.2)
        mp["agree"] = np.full(mp["score"].shape, bg_agree, dtype=np.float32)
        py, px = int(round(120 + t_pk[1])), int(round(120 + t_pk[0]))
        mp["agree"][max(0, py - 2):py + 3, max(0, px - 2):px + 3] = agree_v
        return {"ratio": 1.0, "turn": 0.0, "cb": np.array([10.0, 10.0]), "allowed_n": mp["score"].size,
                "peaks": [{"sim": (1.0, 0.0, t_pk.copy()), "score": sc, "agree": agree_v, "N": 50.0, "centre": t_pk + 10.0}], "map": mp}

    t_bad, t_real = np.array([-40.0, -40.0]), np.array([50.0, 50.0])
    anc_ok = anchor.SheetAnchor(M=np.eye(3), scale=2.15, angle_rad=0.0, centre_ft=np.zeros(2), med_ft=20.0, hit80=0.9, n_in=300, llr=400.0)
    res_hub = {("A", "X"): _mk(t_real, 0.20, 0.002, 0.75), ("B", "X"): _mk(t_real, 0.20, 0.002, 0.75),
               ("X", "C"): _mk(t_real, 0.02, 0.002, 0.20), ("C", "D"): _mk(t_real, 0.20, 0.002, 0.75)}
    pr_hub = {("A", "X"): (t_bad, 12.0), ("B", "X"): (t_bad, 12.0), ("X", "C"): (t_bad, 12.0), ("C", "D"): (t_real, 12.0)}
    assert set(solve.prune_contradicted_priors(res_hub, pr_hub, {s: anc_ok for s in "ABCDX"}, {s: s for s in "ABCDX"})) == {("C", "D")}

    t12, t23, t13 = np.array([60.0, 0.0]), np.array([0.0, 50.0]), np.array([60.0, 50.0])
    res_l = {("1", "2"): _mk(t12, 0.10, 0.002, 0.60), ("2", "3"): _mk(t23, 0.06, 0.002, 0.05), ("1", "3"): _mk(t13, 0.10, 0.002, 0.60)}
    res_f = {("1", "2"): _mk(t12, 0.12, 0.010, 0.30), ("2", "3"): _mk(t23, 0.25, 0.010, 0.55), ("1", "3"): _mk(t13, 0.12, 0.010, 0.30)}

    ev, picked, failed = solve.select_anchored_evidence(
        res_l, {}, res_f, {}, {("1", "2"): (t12, 15.0), ("2", "3"): (t23, 15.0), ("1", "3"): (t13, 15.0)},
    )
    assert ev == "hybrid" and not failed and picked[("1", "2")]["ev"] == "lines" and picked[("2", "3")]["ev"] == "frontier"
    assert picked[("2", "3")]["bg_full"] == pytest.approx(picked[("1", "2")]["bg_full"], rel=0.15)
    world, w, *_ = solve.solve_mixture(["1", "2", "3"], list(picked), picked, {s: (1.0, 0.0) for s in ("1", "2", "3")}, d_root=10, peak_r=3)
    assert np.hypot(*(world["2"][2] - t12)) < 1.0 and np.hypot(*(world["3"][2] - t13)) < 1.0 and all(wv > 0.90 for wv in w.values())

    # Real `match.pair_at` abutting maps: `frontier` must beat spurious whitened-phase `lines`
    full = _grid_image(240, 320, xs=[25, 65, 110, 155, 195, 240, 285], ys=[20, 60, 105, 155, 200], width=3)
    a_ab, b_ab = full[:, :156].copy(), full[:, 155:].copy()
    ma_ab, mb_ab = np.ones_like(a_ab), np.ones_like(b_ab)
    rl_ab = match.pair_at(a_ab, ma_ab, b_ab, mb_ab, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True)
    rf_ab = match.pair_at(match.frontier_pics(a_ab, ma_ab, 3)["E"], ma_ab,
                          match.frontier_pics(b_ab, mb_ab, 3)["W"], mb_ab, "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    ev_ab, pk_ab, fail_ab = solve.select_anchored_evidence(
        {("A", "B"): rl_ab}, {}, {("A", "B"): rf_ab}, {}, {("A", "B"): (np.array([155.0, 0.0]), 15.0)},
    )
    assert not fail_ab and ev_ab == "frontier" and pk_ab[("A", "B")]["ev"] == "frontier"
    assert np.hypot(*(pk_ab[("A", "B")]["peaks"][0]["sim"][2] - np.array([155.0, 0.0]))) < 2.5


def test_run_helpers_group_split_and_empty_guards(tmp_path):
    """`points_north_up`, `working_scales`, `match_crossings`, group-split re-normalization, and empty-edge guards."""
    from concurrent.futures import ThreadPoolExecutor

    # 1. `points_north_up` matches `north_up` across all 4 quarter turns
    arr = np.zeros((40, 60), dtype=np.uint8)
    arr[11, 23] = 1
    for k in range(4):
        rot_arr = run.north_up(arr, k)
        xy = run.points_north_up(np.array([[23.0, 11.0]]), arr.shape, k)[0]
        assert rot_arr[int(round(xy[1])), int(round(xy[0]))] == 1

    # 2. `working_scales` gives a mixed-DPI sheet its own working pixel size
    sd_dpi = {
        "a": (np.ones((1000, 800), bool), None, None, 18.0, np.full(20, 18.0), 0),
        "b": (np.ones((1000, 800), bool), None, None, 18.0, np.full(20, 18.0), 0),
        "c": (np.ones((2000, 1600), bool), None, None, 36.0, np.full(20, 36.0), 0),
    }
    d_base, ds_dpi, _ = run.working_scales(["a", "b", "c"], sd_dpi)
    assert d_base == 6 and ds_dpi == {"a": 6, "b": 6, "c": 12}

    # 3. `match_crossings` recovers true mutual-nearest correspondences on an overlapping street grid
    xs_w, ys_w = [40, 100, 160, 200, 240, 300, 360], [40, 100, 160, 220, 280]
    world_img = _grid_image(320, 440, xs_w, ys_w, width=5)
    keep_a, keep_b = np.ones((320, 280), bool), np.ones((320, 280), bool)
    pts_w = np.array([(x, y) for x in xs_w for y in ys_w], float)
    cr_a = pts_w[pts_w[:, 0] < 270]
    cr_b = pts_w[pts_w[:, 0] >= 165] - np.array([160.0, 0.0])
    pic_a, _ = match.block_mean((world_img[:, :280] * 255).astype(np.uint8), keep_a, 4)
    Mab_true = match.sim_matrix((1.0, 0.0, np.array([160.0, 0.0])))
    pa, pb, R = match.match_crossings(pic_a, 4, keep_a, cr_a, keep_b, cr_b, Mab_true)
    assert R is not None and len(pa) >= 8 and np.max(np.hypot(*(pa - (pb + np.array([160.0, 0.0]))).T)) < 1e-6

    # 4. `_join_group` re-normalizes `P["rs"]` when a split component's root had non-identity `(r, th)`
    t_w = np.array([40.0, 0.0])  # 160 px / 4 working scale
    mp = _make_score_map(120, 120, np.array([60.0, 60.0]), np.zeros(2), [(t_w, 0.50)], bg=1e-3, sigma=1.0)
    res_bc = {"ratio": 1.0, "turn": 0.0, "cb": np.array([35.0, 40.0]), "allowed_n": mp["score"].size,
              "peaks": [{"sim": (1.0, 0.0, t_w.copy()), "score": 0.50, "centre": t_w + np.array([35.0, 40.0])}], "map": mp}
    P_split = {
        "edges": [("a", "b", "E", "W"), ("b", "c", "E", "W")],
        "ds": {"b": 4, "c": 4},
        "pics": {"b": (pic_a, np.ones_like(pic_a), 0), "c": (pic_a, np.ones_like(pic_a), 0)},
        "results": {("b", "c"): res_bc},
        "rs": {"a": (1.0, 0.0), "b": (1.25, math.radians(-30.0)), "c": (1.25, math.radians(-30.0))},
        "s_rot": 0.02, "s_size": 0.02,
    }
    sd_bc = {"b": (keep_a, cr_a, None, 5.0, np.array([5.0]), 0), "c": (keep_b, cr_b, None, 5.0, np.array([5.0]), 0)}
    with ThreadPoolExecutor(2) as ex:
        grp = run._join_group(["b", "c"], P_split, sd_bc, ex, {})
    assert np.allclose(grp["M"]["b"], np.eye(3), atol=1e-9)
    assert np.allclose(grp["M"]["c"], Mab_true, atol=1.0)

    # 5. Empty-edge / 1-sheet guards do not crash or zero translations
    assert match.solve_shift(["a", "b"], [], "a", {"a": (1.0, 0.0), "b": (1.0, 0.0)})["a"][2].shape == (2,)
    w0, *_ = solve.solve_mixture(["a"], [], {}, {"a": (1.0, 0.0)}, d_root=4)
    assert np.allclose(w0["a"][2], 0.0)
    M_in = {"a": np.eye(3), "b": match.sim_matrix((1.0, 0.0, np.array([123.0, 45.0])))}
    M_out = solve.solve_held(["a", "b"], {}, "a", M_in, {"a": (1.0, 0.0), "b": (1.0, 0.0)}, 0.02, 0.02, 4.0, radii={})
    assert np.allclose(M_out["b"], M_in["b"])


def test_place_group_world_similarity_and_roundtrip(tmp_path):
    """`place_group` fits one citywide `Similarity` (including rotated scans) and round-trips `placement-<S>.json`."""
    rng = np.random.default_rng(303)
    idx = anchor.CityIndex.from_points(_synthetic_city_crossings(rng))

    # Verify `north_up_matrix` matches `points_north_up` across all 4 quarter turns
    pts_test = np.array([[23.0, 11.0], [5.0, 38.0]])
    for k in range(4):
        U = anchor.north_up_matrix((40, 60), k)
        got = pts_test @ U[:2, :2].T + U[:2, 2]
        assert np.allclose(got, run.points_north_up(pts_test, (40, 60), k))

    # Cut two sheets in north-up coords; pretend sheet "2" was scanned rotated k=1 (90 deg CCW to reach north-up)
    shp_nu = (3600, 3000)
    cr1, M1_ft = _cut_sheet_from_city(idx.t_xy, (5985000.0, 5995000.0, -2118000.0, -2105000.0), 3.60, -2.0, shp_nu, rng)
    cr2, M2_ft = _cut_sheet_from_city(idx.t_xy, (5993000.0, 6002000.0, -2118000.0, -2105000.0), 3.60, -2.0, shp_nu, rng)
    M_join = {"1": np.eye(3), "2": np.linalg.inv(M1_ft) @ M2_ft}
    keep_by = {"1": np.ones(shp_nu, bool), "2": np.ones(shp_nu, bool)}
    k_by = {"1": 0, "2": 1}

    # Perturb sheet "1" anchor slightly and poison sheet "2" anchor to confirm whole-city selection + ICP polishing
    M1_noisy = M1_ft.copy()
    M1_noisy[:2, 2] += np.array([65.0, -50.0])
    M2_bad = M2_ft.copy()
    M2_bad[:2, 2] += np.array([4000.0, 4000.0])
    ancs = {
        "1": anchor.SheetAnchor(M=M1_noisy, scale=3.60, angle_rad=math.radians(-2.0), centre_ft=np.zeros(2), med_ft=25.0, hit80=0.9, n_in=300),
        "2": anchor.SheetAnchor(M=M2_bad, scale=3.60, angle_rad=math.radians(-2.0), centre_ft=np.zeros(2), med_ft=25.0, hit80=0.9, n_in=300),
    }

    wg = anchor.place_group(["1", "2"], M_join, {"1": cr1, "2": cr2}, keep_by, k_by, ancs, idx)
    assert wg["med_ft"] < 20.0 and wg["hit_in"] > 0.90

    # Check original scan pixels -> y-up EPSG:2227 ft for both k=0 and k=1 sheets
    orig2 = (shp_nu[1], shp_nu[0])  # (3000, 3600) before np.rot90(..., 1)
    inv_u2 = np.linalg.inv(anchor.north_up_matrix(orig2, 1))
    cr2_scan = cr2 @ inv_u2[:2, :2].T + inv_u2[:2, 2]
    pred1 = wg["world"]["1"].to_world(cr1)
    pred2 = wg["world"]["2"].to_world(cr2_scan)
    true1_up = (cr1 @ M1_ft[:2, :2].T + M1_ft[:2, 2]) * np.array([1.0, -1.0])
    true2_up = (cr2 @ M2_ft[:2, :2].T + M2_ft[:2, 2]) * np.array([1.0, -1.0])
    assert float(np.median(np.hypot(*(pred1 - true1_up).T))) < 20.0
    assert float(np.median(np.hypot(*(pred2 - true2_up).T))) < 20.0

    # Verify placement-<series>.json round-trip via load_placement
    grp = {"sheets": ["1", "2"], "edges": [], "M": M_join, "world": wg, "stats": {}}
    S_w = {"series": "synw", "M": M_join, "world": wg["world"], "groups": [grp], "not_joined": {},
           "failed_pairs": {}, "labels": {"1": "1", "2": "2"}, "evidence": "lines"}
    run.write_placement(tmp_path, S_w)
    loaded = run.load_placement("synw", out=tmp_path)
    for s in ("1", "2"):
        assert loaded[s].scale_ft_per_px == pytest.approx(wg["world"][s].scale_ft_per_px, rel=1e-6)
        assert loaded[s].rotation_rad == pytest.approx(wg["world"][s].rotation_rad, abs=1e-6)
        assert np.allclose(loaded[s].shift_ft, wg["world"][s].shift_ft, atol=1e-4)

    # Empty-anchors fallback on a 47.25-deg rotated sheet + a 0-crossing sheet recovers the whole group
    cr_rot, M_rot = _cut_sheet_from_city(idx.t_xy, (5985000.0, 5994000.0, -2117000.0, -2106000.0), 3.60, 47.25, shp_nu, rng)
    wg_fb = anchor.place_group(
        ["r", "empty"], {"r": np.eye(3), "empty": np.eye(3)},
        {"r": cr_rot, "empty": np.zeros((0, 2))},
        {"r": np.ones(shp_nu, bool), "empty": np.ones(shp_nu, bool)},
        {"r": 0, "empty": 0}, {}, idx,
    )
    assert wg_fb["med_ft"] < 20.0 and wg_fb["per_sheet"]["empty"]["n"] == 0 and "empty" in wg_fb["world"]

    # `write_placement` handles NaN per-sheet med_ft (0 crossings) + non-empty not_joined/failed_pairs with allow_nan=False
    import json
    grp_fb = {"sheets": ["r", "empty"], "edges": [], "M": {"r": np.eye(3), "empty": np.eye(3)}, "world": wg_fb, "stats": {}}
    S_fb = {"series": "synfb", "M": grp_fb["M"], "world": wg_fb["world"], "groups": [grp_fb],
            "not_joined": {"x": "no neighbour"}, "failed_pairs": {("r", "x"): "empty"},
            "labels": {"r": "R", "empty": "E", "x": "X"}, "evidence": "hybrid"}
    p_fb = run.write_placement(tmp_path, S_fb)
    doc_fb = json.loads(p_fb.read_text())
    assert doc_fb["sheets"]["empty"]["med_ft"] is None and doc_fb["not_joined"] == {"x": "no neighbour"}
    assert doc_fb["failed_pairs"] == {"r/x": "empty"}


def test_sheet_turn_scale_ratio_and_anchor_rs_pair_scale_fallback():
    """`sheet_turn` measures a 12% mixed-DPI scale ratio, returns 1.0 at unit scale, and `anchor_rs` propagates it."""
    base = _grid_image(240, 240, xs=[20, 48, 76, 104, 132, 160, 188, 216], ys=[25, 65, 105, 145, 185, 220], width=3)
    mask = np.ones_like(base)
    # Unit-scale pair must stay at ratio == 1.0 (not leak off-scale noise)
    b_unit, mb_unit = _rotate_image(base, -4.0)
    _, info_unit = match.sheet_turn(base, mask, 0.0, b_unit, mb_unit, 0.0, "E", "W")
    assert info_unit["ratio"] == pytest.approx(1.0)
    # Scale B down by 1/1.12 so B needs r=1.12 to match A on the working grid
    b_scaled, mb_scaled, _ = match.warp(base, mask, 1.0 / 1.12, math.radians(-4.0))
    th, info = match.sheet_turn(base, mask, 0.0, b_scaled.astype(np.float32), (mb_scaled > 0.5).astype(np.float32),
                                0.0, "E", "W")
    assert abs(-math.degrees(th) - (-4.0)) < 1.5
    assert abs(info["ratio"] - 1.12) < 0.03

    anc_ok = lambda sc: anchor.SheetAnchor(np.eye(3), sc, 0.0, np.zeros(2), 20.0, 0.9, 200, 10.0, 300.0, 5000.0)
    anchors = {"a": anc_ok(4.0), "b": anc_ok(4.0)}
    rs_rot = {"a": (1.0, 0.0), "b": (1.0, 0.0), "c": (1.0, 0.0)}
    ds = {"a": 8, "b": 8, "c": 8}
    rs_out = anchor.anchor_rs(
        ["a", "b", "c"], anchors, rs_rot, d_base=8, ds=ds,
        pair_scales={("b", "c"): (1.12, 0.7)},
    )
    assert abs(rs_out["c"][0] - 1.12) < 0.02


def test_bidir_score_penalizes_sparse_sheet_sliding_onto_dense_grid():
    """`_bidir_score` ranks a sparse coastal sheet's true position above sliding onto a denser interior grid."""
    # Dense interior block (400 crossings) + sparse coastal strip (24 crossings)
    gx, gy = np.meshgrid(np.arange(20) * 250.0, np.arange(20) * 250.0)
    dense = np.c_[gx.ravel(), gy.ravel()]
    gx_c, gy_c = np.meshgrid(np.arange(6) * 250.0, np.arange(4) * 250.0)
    coast = np.c_[gx_c.ravel() - 6000.0, gy_c.ravel()]
    idx = anchor.CityIndex(np.vstack([dense, coast]))

    # Sheet covers a 5000x5000 ft box with only the 24 coastal crossings
    shape = (1000, 1000)
    keep = np.ones(shape, dtype=bool)
    cr_coast = (coast - np.array([-6000.0, 0.0])) / 5.0 + np.array([100.0, 100.0])
    s, R = 5.0, np.eye(2)
    t_true = np.array([-6000.0, 0.0]) - s * np.array([100.0, 100.0])
    t_dense = np.array([0.0, 0.0]) - s * np.array([100.0, 100.0])

    # Even if forward LLR were slightly higher on the dense grid, bidirectional scoring must prefer truth
    sc_true = anchor._bidir_score(idx, cr_coast, s, R, t_true, llr_fwd=70.0, hit_fwd=0.80, keep_mask=keep)
    sc_dense = anchor._bidir_score(idx, cr_coast, s, R, t_dense, llr_fwd=95.0, hit_fwd=0.90, keep_mask=keep)
    assert sc_true > 2.0 * sc_dense

    # Uniform-in-disc false overlaps on dense neighborhoods (hit > p0, but d^2 ~ r_in^2 / 2) must not
    # accumulate spurious positive GLRT evidence (negative spatial LLR offsets the binomial term).
    r_in, d_blk = 73.0, 219.0
    rng = np.random.default_rng(11)
    d_uniform_disc = r_in * np.sqrt(rng.uniform(0.0, 1.0, size=200))
    d_outside = rng.uniform(r_in + 1.0, 2.0 * d_blk, size=500)
    llr_noise, _, _, _ = anchor._glrt_evidence(np.concatenate([d_uniform_disc, d_outside]), r_in, 0.17, d_blk)
    assert llr_noise == 0.0
    d_concentrated = rng.normal(0.0, 20.0, size=(200, 2))
    d_conc = np.hypot(d_concentrated[:, 0], d_concentrated[:, 1])
    llr_real, _, _, _ = anchor._glrt_evidence(np.concatenate([d_conc, d_outside]), r_in, 0.17, d_blk)
    assert llr_real > 100.0


def test_cycle_consistent_prior_pruning_and_step5_bridge_and_frontier_skip():
    """Multi-edge cycle-consistent pruning drops periodic-grid aliases; Step 5 skips `frontier` edges and bridges."""
    from concurrent.futures import ThreadPoolExecutor

    # 1) Periodic-grid 1-block alias: sc1/sc2 = 1.4 (< 1.8) and sc1/sc_win = 1.4 (< 3.0),
    # yet two neighbours ("A" and "B") agree on the exact same shift vector (+30, 0) for victim "X".
    def _mk_periodic(t_raw, t_win, sc_raw=0.28, sc_win=0.20):
        mp = _make_score_map(200, 200, np.array([100.0, 100.0]), np.zeros(2),
                             [(t_raw, sc_raw), (t_win, sc_win)], bg=0.002, sigma=1.2)
        mp["agree"] = np.full(mp["score"].shape, 0.70, dtype=np.float32)
        return {"ratio": 1.0, "turn": 0.0, "cb": np.zeros(2), "allowed_n": mp["score"].size,
                "peaks": [
                    {"sim": (1.0, 0.0, t_raw.copy()), "score": sc_raw, "agree": 0.70, "centre": t_raw},
                    {"sim": (1.0, 0.0, t_win.copy()), "score": sc_win, "agree": 0.65, "centre": t_win},
                ], "map": mp}

    M_anc = np.diag([4.0, 4.0, 1.0])
    anc = anchor.SheetAnchor(M=M_anc, scale=4.0, angle_rad=0.0, centre_ft=np.zeros(2), med_ft=15.0, hit80=0.9, n_in=200, llr=300.0)
    res_l = {
        ("A", "X"): _mk_periodic(np.array([50.0, 0.0]), np.array([20.0, 0.0])),
        ("X", "B"): _mk_periodic(np.array([-50.0, 0.0]), np.array([-20.0, 0.0])),
        ("A", "C"): _mk_periodic(np.array([10.0, 0.0]), np.array([10.0, 0.0])),
    }
    priors = {
        ("A", "X"): (np.array([20.0, 0.0]), 8.0),
        ("X", "B"): (np.array([-20.0, 0.0]), 8.0),
        ("A", "C"): (np.array([10.0, 0.0]), 8.0),
    }
    kept, dropped = solve._prune_contradicted_priors_with_dropped(
        res_l, priors, {s: anc for s in "ABCX"}, {s: s for s in "ABCX"},
        peak_r=2, ds={s: 8 for s in "ABCX"}, d_block=220.0,
    )
    assert set(kept) == {("A", "C")} and dropped == {"X"}

    # Star topology A - X - B where only hub X is contradicted: `dropped` must be ONLY `{"X"}`
    # (never falsely dropping innocent leaves A and B even though no edges remain in `kept`).
    kept_star, dropped_star = solve._prune_contradicted_priors_with_dropped(
        {("A", "X"): res_l[("A", "X")], ("X", "B"): res_l[("X", "B")]},
        {("A", "X"): priors[("A", "X")], ("X", "B"): priors[("X", "B")]},
        {s: anc for s in "ABX"}, {s: s for s in "ABX"},
        peak_r=2, ds={s: 8 for s in "ABX"}, d_block=220.0,
    )
    assert kept_star == {} and dropped_star == {"X"}

    # 2) `_join_group` refines overlapping `lines` component (a-b) via Step 5 while preserving an abutting `frontier`
    # bridge edge (b-c) instead of aborting Step 5 for the whole group.
    xs_w, ys_w = [40, 100, 160, 200, 240, 300, 360], [40, 100, 160, 220, 280]
    world_img = _grid_image(320, 440, xs_w, ys_w, width=5)
    keep_a, keep_b = np.ones((320, 280), bool), np.ones((320, 280), bool)
    pts_w = np.array([(x, y) for x in xs_w for y in ys_w], float)
    cr_a = pts_w[pts_w[:, 0] < 270]
    cr_b = pts_w[pts_w[:, 0] >= 165] - np.array([160.0, 0.0])
    pic_a, _ = match.block_mean((world_img[:, :280] * 255).astype(np.uint8), keep_a, 4)

    t_ab, t_bc = np.array([40.0, 0.0]), np.array([70.0, 0.0])
    mp_ab = _make_score_map(200, 200, np.array([100.0, 100.0]), np.zeros(2), [(t_ab, 0.50)], bg=1e-3, sigma=1.0)
    mp_bc = _make_score_map(200, 200, np.array([100.0, 100.0]), np.zeros(2), [(t_bc, 0.50)], bg=1e-3, sigma=1.0)
    P_hyb = {
        "edges": [("a", "b", "E", "W"), ("b", "c", "E", "W")],
        "ds": {"a": 4, "b": 4, "c": 4},
        "pics": {"a": (pic_a, np.ones_like(pic_a), 0), "b": (pic_a, np.ones_like(pic_a), 0), "c": (pic_a, np.ones_like(pic_a), 0)},
        "results": {
            ("a", "b"): {"ev": "lines", "ratio": 1.0, "turn": 0.0, "cb": np.array([35.0, 40.0]), "allowed_n": mp_ab["score"].size,
                         "peaks": [{"sim": (1.0, 0.0, t_ab.copy()), "score": 0.50, "centre": t_ab + np.array([35.0, 40.0])}], "map": mp_ab},
            ("b", "c"): {"ev": "frontier", "ratio": 1.0, "turn": 0.0, "cb": np.array([35.0, 40.0]), "allowed_n": mp_bc["score"].size,
                         "peaks": [{"sim": (1.0, 0.0, t_bc.copy()), "score": 0.50, "centre": t_bc + np.array([35.0, 40.0])}], "map": mp_bc},
        },
        "rs": {"a": (1.0, 0.0), "b": (1.0, 0.0), "c": (1.0, 0.0)},
        "s_rot": 0.02, "s_size": 0.02,
    }
    sd_hyb = {
        "a": (keep_a, cr_a, None, 5.0, np.array([5.0]), 0),
        "b": (keep_b, cr_b, None, 5.0, np.array([5.0]), 0),
        "c": (keep_b, np.zeros((0, 2)), None, 5.0, np.array([5.0]), 0),
    }
    with ThreadPoolExecutor(2) as ex:
        grp = run._join_group(["a", "b", "c"], P_hyb, sd_hyb, ex, {})
    assert grp["skipped"] is None and len(grp["sigma_c"]) >= 2
    assert np.allclose(grp["M"]["b"][:2, 2], [160.0, 0.0], atol=1.5)
    assert np.allclose(grp["M"]["c"][:2, 2], [440.0, 0.0], atol=2.0)


def test_place_group_global_affine_and_load_placement_affines_roundtrip(tmp_path):
    """`place_group` fits a global 6-DOF affine on a stretched mosaic and round-trips `affine_ft`."""
    rng = np.random.default_rng(505)
    idx = anchor.CityIndex.from_points(_synthetic_city_crossings(rng))
    shp_nu = (3600, 3000)
    cr1, M1 = _cut_sheet_from_city(idx.t_xy, (5985000.0, 5995000.0, -2118000.0, -2105000.0), 3.60, -1.0, shp_nu, rng)
    cr2, M2 = _cut_sheet_from_city(idx.t_xy, (5993000.0, 6002000.0, -2118000.0, -2105000.0), 3.60, -1.0, shp_nu, rng)
    # Apply a 1.5% global X stretch across the joined mosaic (~130 ft edge bow over 17,000 ft, like real SF atlases)
    stretch = np.diag([1.0 / 1.015, 1.0, 1.0])
    M_join = {"1": stretch.copy(), "2": stretch @ np.linalg.inv(M1) @ M2}
    anc1 = anchor.SheetAnchor(M=M1, scale=3.60, angle_rad=math.radians(-1.0), centre_ft=np.zeros(2), med_ft=25.0, hit80=0.9, n_in=300)
    wg = anchor.place_group(
        ["1", "2"], M_join, {"1": cr1, "2": cr2},
        {"1": np.ones(shp_nu, bool), "2": np.ones(shp_nu, bool)}, {"1": 0, "2": 0}, {"1": anc1}, idx,
    )
    assert "affines" in wg and set(wg["affines"]) == {"1", "2"}
    # Global 6-DOF affine recovers the 1.5% mosaic stretch to well below 20 ft (rigid similarity leaves ~50+ ft)
    pred1 = cr1 @ wg["affines"]["1"][:2, :] + wg["affines"]["1"][2, :]
    true1_up = (cr1 @ M1[:2, :2].T + M1[:2, 2]) * np.array([1.0, -1.0])
    assert float(np.median(np.hypot(*(pred1 - true1_up).T))) < 20.0

    grp = {"sheets": ["1", "2"], "edges": [], "M": M_join, "world": wg, "stats": {}}
    S_w = {"series": "synaff", "M": M_join, "world": wg["world"], "affines": wg["affines"],
           "groups": [grp], "not_joined": {}, "failed_pairs": {}, "labels": {"1": "1", "2": "2"}, "evidence": "lines"}
    run.write_placement(tmp_path, S_w)
    loaded_aff = run.load_placement_affines("synaff", out=tmp_path)
    for s in ("1", "2"):
        assert np.allclose(loaded_aff[s], wg["affines"][s], atol=1e-5)


def test_place_group_anchor_consensus_global_affine_avoids_periodic_alias():
    """Student-t anchor consensus recovers a 5% mosaic X-stretch across a periodic grid and rejects an outlier anchor."""
    # Regular 300 ft x 250 ft periodic avenue grid (25,000 ft wide) where a 5% rigid-similarity error (~625 ft
    # at the outer edge) aliases edge sheets onto an adjacent avenue block under crossing-only ICP.
    xs = np.arange(0, 85) * 300.0 + 5_980_000.0
    ys = np.arange(0, 50) * 250.0 + 2_105_000.0
    gx, gy = np.meshgrid(xs, ys)
    city = np.c_[gx.ravel(), gy.ravel()].astype(np.float64)
    idx = anchor.CityIndex.from_points(city)

    shp_nu = (2400, 2400)
    rng = np.random.default_rng(707)
    boxes = {
        "w1": (5_980_500.0, 5_987_000.0, -2_117_000.0, -2_110_000.0),
        "m1": (5_986_500.0, 5_993_000.0, -2_112_000.0, -2_105_500.0),
        "e1": (5_992_500.0, 5_999_000.0, -2_117_000.0, -2_110_000.0),
        "e2": (5_998_500.0, 6_005_000.0, -2_112_000.0, -2_105_500.0),
    }
    cr_by, M_true = {}, {}
    for s, bx in boxes.items():
        cr_by[s], M_true[s] = _cut_sheet_from_city(idx.t_xy, bx, 3.5, 0.0, shp_nu, rng)

    # Stitched mosaic has a 5% X-stretch (~1,250 ft E-W discrepancy across 4 sheets)
    stretch = np.diag([1.05, 1.0, 1.0])
    M_join = {s: stretch @ np.linalg.inv(M_true["m1"]) @ M_true[s] for s in boxes}
    keep_by = {s: np.ones(shp_nu, dtype=bool) for s in boxes}
    k_by = {s: 0 for s in boxes}
    c_px = np.array([shp_nu[1] * 0.5, shp_nu[0] * 0.5], dtype=np.float64)

    ancs = {}
    for s in boxes:
        cen = c_px @ M_true[s][:2, :2].T + M_true[s][:2, 2]
        M_a = M_true[s].copy()
        if s == "e2":
            # Poison one anchor by 2,500 ft to verify heavy-tailed Student-t outlier rejection
            cen = cen + np.array([2500.0, -1800.0])
            M_a[:2, 2] += np.array([2500.0, -1800.0])
        ancs[s] = anchor.SheetAnchor(
            M=M_a, scale=3.5, angle_rad=0.0, centre_ft=cen,
            med_ft=15.0, hit80=0.9, n_in=250, inlier_med_ft=10.0, llr=400.0,
        )

    wg = anchor.place_group(list(boxes), M_join, cr_by, keep_by, k_by, ancs, idx)
    for s in boxes:
        pred = cr_by[s] @ wg["affines"][s][:2, :] + wg["affines"][s][2, :]
        true_up = (cr_by[s] @ M_true[s][:2, :2].T + M_true[s][:2, 2]) * np.array([1.0, -1.0])
        err = float(np.median(np.hypot(*(pred - true_up).T)))
        assert err < 20.0, f"sheet {s} aliased (median error {err:.1f} ft)"
    # Reported polar similarity must stay centred with the winning anchor-consensus affine
    assert abs(wg["world"]["m1"].scale_ft_per_px - 3.5) < 0.15

    # Adversarial check: on an UN-stretched 4-sheet strip with a 1-block (300 ft) outlier anchor on `e2`,
    # Student-t + anisotropy prior must NOT warp the strip to absorb the 1-block outlier.
    M_unstretched = {s: np.linalg.inv(M_true["m1"]) @ M_true[s] for s in boxes}
    ancs_1blk = {}
    for s in boxes:
        cen = c_px @ M_true[s][:2, :2].T + M_true[s][:2, 2]
        M_a = M_true[s].copy()
        if s == "e2":
            cen = cen + np.array([300.0, 0.0])
            M_a[:2, 2] += np.array([300.0, 0.0])
        ancs_1blk[s] = anchor.SheetAnchor(
            M=M_a, scale=3.5, angle_rad=0.0, centre_ft=cen,
            med_ft=15.0, hit80=0.9, n_in=250, inlier_med_ft=10.0, llr=400.0,
        )
    wg_clean = anchor.place_group(list(boxes), M_unstretched, cr_by, keep_by, k_by, ancs_1blk, idx)
    for s in boxes:
        pred = cr_by[s] @ wg_clean["affines"][s][:2, :] + wg_clean["affines"][s][2, :]
        true_up = (cr_by[s] @ M_true[s][:2, :2].T + M_true[s][:2, 2]) * np.array([1.0, -1.0])
        err = float(np.median(np.hypot(*(pred - true_up).T)))
        assert err < 20.0, f"1-block outlier warped sheet {s} (median error {err:.1f} ft)"
