"""Unit tests for print-to-print neighbour sheet joining (`sfzmaps.place.join`).

Pure synthetic tests (no data/ files required) covering Steps 1-4:
- Step 1: unit working scale, diagonal turn recovery inside TURN_MAX_DEG, curvature-weighted EM with clamped variance,
  and anchored-neighbour 1-D curve consensus on multi-peak aliases;
- Step 2: 2-channel frontier extraction & unit-norm FFT matching on abutting sheets, lines vs frontier auto-detection,
  depth-only weighting (no along-side breadth penalty), and sparse-T / mixed-input / tiny-sheet guards;
- Step 3: scale-invariant peak-strength priors, Phase 1 distinctness weighting, outlier rejection for empty seams, and
  dilated 2-D excess-score map consensus rescuing degree-2 sheets and multi-hop chains;
- Step 4: per-crossing Gaussian + uniform-disc mixture weighting in `solve_held`, and mixed-DPI `page_matrix`.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from sfzmaps.place import fingerprint
from sfzmaps.place.join import anchor
from sfzmaps.place.join import crossings as s2_year
from sfzmaps.place.join import fourier as join
from sfzmaps.place.join import mixture
from sfzmaps.place.join import sheets as run_year
from sfzmaps.place.join import solve as run_nosweep


# ---------------------------------------------------------------- synthetic helpers

def _grid_image(h: int, w: int, xs: list[int], ys: list[int], width: int = 3) -> np.ndarray:
    """Draw horizontal and vertical streets of thickness `width` on an (h, w) float32 canvas."""
    img = np.zeros((h, w), np.float32)
    half = width // 2
    for x in xs:
        img[:, max(0, x - half):min(w, x + half + 1)] = 1.0
    for y in ys:
        img[max(0, y - half):min(h, y + half + 1), :] = 1.0
    return img


def _rotate_image(img: np.ndarray, deg_ccw: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate a synthetic image + full mask by `deg_ccw` degrees ccw, returning (pic, mask)."""
    mask = np.ones_like(img, dtype=np.float32)
    # join.warp rotates by th clockwise in image coords => ccw = -th
    pw, mw, _ = join.warp(img, mask, 1.0, -math.radians(deg_ccw))
    return pw.astype(np.float32), (mw > 0.5).astype(np.float32)


def _curve_with_peaks(peaks: list[tuple[float, float]], bg: float = 0.05, width_deg: float = 1.5) -> np.ndarray:
    """Build a synthetic 1-D angle correlation curve C[0] on fingerprint.D_THETA grid with Gaussian peaks."""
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
    """Build a synthetic 2-D match map dict matching `join.pair_at(..., keep_map=True)['map']`."""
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
    """Minimal Year stub for `mixture.solve` unit tests."""

    def __init__(self, edges: list[dict]):
        self._edges = edges

    def edges(self) -> list[dict]:
        return list(self._edges)


# ---------------------------------------------------------------- Step 1 tests

def test_sheet_turn_unit_scale_and_diagonal():
    """`sheet_turn` returns unit scale, no border flag, and recovers both small and diagonal (~48 deg) turns."""
    # Asymmetric street grid so 0 deg vs 90 deg is distinguishable
    base = _grid_image(200, 200, xs=[20, 45, 70, 95, 120, 145, 170], ys=[25, 65, 105, 145, 185], width=3)
    mask = np.ones_like(base)

    # Small rotation: B turned +6 deg ccw relative to A
    b_small, mb_small = _rotate_image(base, -6.0)
    th, r, info = join.sheet_turn(base, mask, 0.0, b_small, mb_small, 0.0, "E", "W")
    assert r == 1.0
    assert info["border"] is False
    assert abs(-math.degrees(th) - 6.0) < 1.0

    # Diagonal section (~-48 deg ccw, like Section 8)
    b_diag, mb_diag = _rotate_image(base, 48.0)
    th_d, r_d, info_d = join.sheet_turn(base, mask, 0.0, b_diag, mb_diag, 0.0, "S", "N")
    assert r_d == 1.0
    assert abs(-math.degrees(th_d)) <= join.TURN_MAX_DEG + 0.5
    assert abs(-math.degrees(th_d) - (-48.0)) < 1.5


def test_solve_turns_downweights_outlier():
    """Gaussian + uniform mixture EM in `solve_turns` rejects a single gross rotation outlier on a 2-loop graph."""
    g = ["1", "2", "3", "4"]
    lab = {s: s for s in g}
    # True ccw turns: 1=0, 2=+2, 3=-4, 4=-3  (th = -radians(ccw))
    true_ccw = {"1": 0.0, "2": 2.0, "3": -4.0, "4": -3.0}
    meas = {
        ("1", "2"): (-math.radians(true_ccw["2"] - true_ccw["1"]), 0.8),
        ("2", "3"): (-math.radians(true_ccw["3"] - true_ccw["2"]), 0.8),
        ("1", "3"): (-math.radians(true_ccw["3"] - true_ccw["1"]), 0.8),
        ("3", "4"): (-math.radians(true_ccw["4"] - true_ccw["3"]), 0.8),
        ("2", "4"): (-math.radians(true_ccw["4"] - true_ccw["2"]), 0.8),
        # Gross outlier on 1-4 (+35 deg instead of -3 deg)
        ("1", "4"): (-math.radians(35.0), 0.7),
    }
    out, s_rot, rot_w, notes = run_nosweep.solve_turns(g, meas, lab)
    assert rot_w[("1", "4")] < 0.05
    assert len(notes) == 1
    for s in g:
        assert abs(-math.degrees(out[s][1]) - true_ccw[s]) < 0.1
    assert s_rot <= math.radians(fingerprint.D_THETA)


# ---------------------------------------------------------------- Step 2 tests

def test_frontier_matches_abutting_sheets_and_auto_detects():
    """Abutting sheets (zero block overlap, shared boundary street only) are matched cleanly by `frontier_surface`
    and win the auto-evidence comparison (`agree_frontier > agree_lines`), while overlapping sheets pick `lines`."""
    # World canvas 180 x 320 with irregular street spacings (unique boundary signature)
    world_xs = [20, 48, 82, 110, 145, 160, 185, 218, 250, 285]
    world_ys = [20, 46, 84, 114, 152]
    world = _grid_image(180, 320, xs=world_xs, ys=world_ys, width=3)

    # Abutting split at x = 160 (both drawings end right at the shared boundary street x=160, surrounded by blank
    # margin inside each sheet's frame, just like 1980)
    a_abut = np.zeros((180, 200), np.float32)
    a_abut[:, :162] = world[:, :162]
    b_abut = np.zeros((180, 200), np.float32)
    b_abut[:, 38:200] = world[:, 158:320]
    # True shift of B on A: B col 38 corresponds to A col 158 => dx = 120, dy = 0
    ma, mb = np.ones_like(a_abut), np.ones_like(b_abut)

    fa = join.frontier_pics(a_abut, ma, 3)["E"]
    fb = join.frontier_pics(b_abut, mb, 3)["W"]
    res_f = join.pair_at(fa, ma, fb, mb, "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    res_l = join.pair_at(a_abut, ma, b_abut, mb, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True)
    assert res_f["peaks"], "frontier should find the abutting seam"
    dx_f, dy_f = res_f["peaks"][0]["sim"][2]
    assert abs(dx_f - 120.0) <= 2.0 and abs(dy_f - 0.0) <= 2.0
    assert res_f["peaks"][0]["agree"] > res_l["peaks"][0]["agree"]
    assert "map" in res_f and res_f["map"]["score"].dtype == np.float32

    # Overlapping split: A covers [0, 200), B covers [120, 320) (80 px overlap -> dx = 120, dy = 0)
    a_ov = world[:, :200].copy()
    b_ov = world[:, 120:320].copy()
    fa_ov = join.frontier_pics(a_ov, ma, 3)["E"]
    fb_ov = join.frontier_pics(b_ov, mb, 3)["W"]
    res_ov_l = join.pair_at(a_ov, ma, b_ov, mb, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True)
    res_ov_f = join.pair_at(fa_ov, ma, fb_ov, mb, "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    dx_l, dy_l = res_ov_l["peaks"][0]["sim"][2]
    assert abs(dx_l - 120.0) <= 1.5 and abs(dy_l - 0.0) <= 1.5
    assert res_ov_l["peaks"][0]["agree"] > res_ov_f["peaks"][0]["agree"]


def test_depth_weight_no_breadth_penalty():
    """`depth_weight` penalizes depth across the joining side only, never along-side stagger."""
    ma = np.ones((60, 60), np.float32)
    mb = np.ones((60, 60), np.float32)
    s = join.Overlap(np.random.default_rng(0).random((60, 60)), ma, np.random.default_rng(1).random((60, 60)), mb)
    f, _ = join.depth_weight(s, ma, mb, 0.0, "S")
    # At fixed ty = +45 (B's top 15 px inside A's south edge), shifting tx along E/W must not change f
    row = int(45 + s.off[1])
    c_aligned = int(0 + s.off[0])
    c_staggered = int(35 + s.off[0])
    assert f[row, c_aligned] == pytest.approx(f[row, c_staggered], abs=1e-6)
    # Deeper overlap (ty = +10) must strictly have smaller depth_weight than shallow overlap (ty = +45)
    row_deep = int(10 + s.off[1])
    assert f[row, c_aligned] > f[row_deep, c_aligned]


# ---------------------------------------------------------------- Step 3 tests

def test_mixture_consensus_rescues_degree2_sheet_with_offset_periodic_peaks():
    """Smoothed 2-D excess-score consensus rescues a degree-2 sheet whose two incident maps disagree on top peaks
    and whose true 1-px peaks sit ~2.5 px apart (1960 sheet 4 / 1929 sheet 9 analogue)."""
    # 5-sheet graph: anchored 2x2 core (1,2,3,4) plus degree-2 corner sheet 5 linked to 1 and 4
    sheets = ["1", "2", "3", "4", "5"]
    true_t = {
        "1": np.array([0.0, 0.0]),
        "2": np.array([100.0, 0.0]),
        "3": np.array([100.0, 100.0]),
        "4": np.array([0.0, 100.0]),
        "5": np.array([-100.0, 0.0]),
    }
    rs = {s: (1.0, 0.0) for s in sheets}
    cb = np.array([25.0, 25.0])
    off = np.array([150.0, 150.0])
    o = np.zeros(2)

    def make_res(peaks):
        mp = _make_score_map(300, 300, off, o, peaks, bg=1e-4, sigma=0.8)
        top_t, top_sc = peaks[0]
        sim = (1.0, 0.0, top_t.copy())
        return {
            "ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 300 * 300,
            "peaks": [{"sim": sim, "score": top_sc, "centre": top_t + cb}],
            "map": mp,
        }

    # Sheet 5 is degree 2 (edges 1-5 and 4-5), mirroring 1960 sheet 4 linked to 3 and 5:
    # - 1-5 has bogus periodic top peak (+70 px east, score 0.0038) and true secondary peak offset by 2.5 px (0.0029)
    # - 4-5 has true top peak (0.0042) and a periodic secondary peak 25 px away from 1-5's bogus peak (0.0031)
    res = {
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.015)]),
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.015)]),
        ("3", "4"): make_res([(true_t["4"] - true_t["3"], 0.015)]),
        ("1", "4"): make_res([(true_t["4"] - true_t["1"], 0.015)]),
        ("1", "5"): make_res([(np.array([-30.0, 0.0]), 0.0038), (np.array([-97.5, 0.0]), 0.0029)]),
        ("4", "5"): make_res([(true_t["5"] - true_t["4"], 0.0042), (np.array([-55.0, -100.0]), 0.0031)]),
    }
    edges = [{"a": a, "b": b, "sim": res[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res]
    P = {"d": 10, "sheets": sheets, "rs": rs, "results": res}
    world, w, _, _, _, _, _, _, _ = mixture.solve(_DummyYear(edges), P, peak_r=3)

    assert np.hypot(*(world["5"][2] - true_t["5"])) < 3.0
    assert w[("4", "5")] > 0.99
    assert w[("1", "5")] > 0.99


# ---------------------------------------------------------------- Step 4 tests

def test_solve_held_mixture_downweights_outlier_crossings():
    """Per-crossing Gaussian + uniform-disc mixture weighting in `s2_year.solve_held` resists gross outlier
    crossings without any hand-picked robust cutoff."""
    rng = np.random.default_rng(42)
    sheets = ["1", "2"]
    # True transform of sheet 2 onto sheet 1: r=1.01, th=+0.01 rad, t=(1000, 50)
    M_true = join.sim_matrix((1.01, 0.01, np.array([1000.0, 50.0])))
    pb = rng.uniform(200.0, 1800.0, size=(24, 2))
    pa = pb @ M_true[:2, :2].T + M_true[:2, 2] + rng.normal(0.0, 1.0, size=(24, 2))
    # Corrupt 4 crossings by +45 px (still inside R = 60 px acceptance radius)
    pa[:4] += np.array([45.0, -35.0])

    M_init = {"1": np.eye(3), "2": join.sim_matrix((1.01, 0.01, np.array([995.0, 48.0])))}
    hold = {"1": (1.0, 0.0), "2": (1.01, 0.01)}
    corr = {("1", "2"): (pa, pb, np.ones(len(pa)))}
    sig2 = s2_year.crossing_sigma2(corr, M_init)

    M_robust = s2_year.solve_held(sheets, corr, "1", M_init, hold, s_rot=0.02, s_size=0.02, sigma2_c=sig2,
                                  radii={("1", "2"): 60})
    M_plain = s2_year.solve_held(sheets, corr, "1", M_init, hold, s_rot=0.02, s_size=0.02, sigma2_c=sig2,
                                 radii=None)

    # Check residual on the 20 true inlier crossings
    err_robust = np.median(np.hypot(*(pa[4:] - (pb[4:] @ M_robust["2"][:2, :2].T + M_robust["2"][:2, 2])).T))
    err_plain = np.median(np.hypot(*(pa[4:] - (pb[4:] @ M_plain["2"][:2, :2].T + M_plain["2"][:2, 2])).T))
    assert err_robust < 2.0
    assert err_robust < 0.35 * err_plain


def test_page_matrix_mixed_dpi_scale():
    """`run_year.page_matrix(sim, d_root, d_s)` maps mixed-DPI working similarities to exact page-px scales."""
    sim = (1.0, 0.0, np.array([10.0, 20.0]))
    M = run_year.page_matrix(sim, d=6, d_s=10)
    r, th, _ = join.matrix_sim(M)
    assert r == pytest.approx(0.6)
    assert th == pytest.approx(0.0)
    # Working pixel (0, 0) center of sheet s is at page px (4.5, 4.5); maps to working (10, 20) of root = (62.5, 122.5)
    p = M @ np.array([4.5, 4.5, 1.0])
    assert p[:2] == pytest.approx([62.5, 122.5])


# ---------------------------------------------------------------- Regression tests (PR #85 review fixes)

def test_frontier_sparse_allowed_n_rotated_and_end_to_end_mixture():
    """`frontier_surface` computes `allowed_n` from kept-frame overlap (not sparse non-zero frontier support), works on
    N/S sides and tilted sheets, and plugs cleanly into `mixture.solve` without collapsing outlier area `A_w`."""
    # Sparse 140x140 sheets with mismatched tiny patches of ink (simulating an open-water corner like 1980 8-9)
    a_sparse = np.zeros((140, 140), np.float32)
    b_sparse = np.zeros((140, 140), np.float32)
    a_sparse[110:130, 118:121] = 1.0
    b_sparse[12:15, 10:35] = 1.0
    ma = np.ones((140, 140), np.float32)
    mb = np.ones((140, 140), np.float32)
    fa = join.frontier_pics(a_sparse, ma, 3)["E"]
    fb = join.frontier_pics(b_sparse, mb, 3)["W"]
    res_sparse = join.pair_at(fa, ma, fb, mb, "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    # Full half-plane overlap area of two 140x140 sheets is ~38k px^2; sparse cc > 0 alone would be < 2k px^2
    assert res_sparse["allowed_n"] > 15_000

    # End-to-end: plug real `pair_at(..., ev="frontier", keep_map=True)` results into `mixture.solve`
    # 3-sheet triangle where 1-2 and 2-3 are strong real abutting seams and 1-3 is the weak sparse corner pair
    world_h = _grid_image(140, 260, xs=[20, 46, 78, 110, 130, 154, 188, 224], ys=[20, 52, 86, 118], width=3)
    s1 = np.zeros((140, 140), np.float32)
    s1[:, :132] = world_h[:, :132]
    s2 = np.zeros((140, 140), np.float32)
    s2[:, 8:140] = world_h[:, 128:260]
    res_12 = join.pair_at(join.frontier_pics(s1, ma, 3)["E"], ma, join.frontier_pics(s2, mb, 3)["W"], mb,
                          "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    # N/S abutting sheets with a 5 deg tilt on B
    world_v = _grid_image(260, 180, xs=[20, 48, 86, 122, 156], ys=[20, 55, 92, 130, 168, 205, 240], width=3)
    a_s = np.zeros((160, 180), np.float32)
    a_s[:132, :] = world_v[:132, :]
    b_n = np.zeros((160, 180), np.float32)
    b_n[28:158, :] = world_v[128:258, :]
    # Rotate B by +5 deg ccw (`join.warp` by -5 deg), so `th = +5 deg` warps B back onto A
    b_rot, mb_rot = _rotate_image(b_n, 5.0)
    fa_s = join.frontier_pics(a_s, np.ones_like(a_s), 3)["S"]
    fb_n = join.frontier_pics(b_rot, mb_rot, 3)["N"]
    res_ns = join.pair_at(fa_s, np.ones_like(a_s), fb_n, mb_rot, "S", 3, math.radians(5.0), 1.0, 0.0,
                          ev="frontier", keep_map=True)
    assert res_ns["peaks"], "frontier should recover tilted N/S abutting seam"
    cx, cy = res_ns["peaks"][0]["centre"]
    assert abs(cx - 90.0) <= 3.0 and abs(cy - 180.0) <= 3.0

    # Feed real pair_at outputs directly into mixture.solve (verifying map dict shape/keys and outlier rejection)
    res_23 = join.pair_at(join.frontier_pics(s1, ma, 3)["E"], ma, join.frontier_pics(s2, mb, 3)["W"], mb,
                          "E", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    res_all = {("1", "2"): res_12, ("2", "3"): res_23, ("1", "3"): res_sparse}
    edges = [{"a": a, "b": b, "sim": res_all[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res_all]
    P = {"d": 10, "sheets": ["1", "2", "3"], "rs": {"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (1.0, 0.0)},
         "results": res_all}
    world_sol, w_sol, _, _, _, _, _, _, _ = mixture.solve(_DummyYear(edges), P, peak_r=3)
    assert w_sol[("1", "2")] > 0.95 and w_sol[("2", "3")] > 0.95
    assert w_sol[("1", "3")] < 0.05
    # Sheet 3 sits ~240 px east of sheet 1 (two 120-px shifts)
    assert abs(world_sol["3"][2][0] - 240.0) <= 4.0


def test_mixture_13_sheet_stretched_grid_converges_and_guards_anchored_sheets():
    """13-sheet grid with 3.5-px paper stretch and periodic aliases converges cleanly (no Phase 2 oscillation), and an
    already-anchored sheet touching a wide outlier bump is not pulled off its sharp 1-px real peak."""
    # 3x4 grid (sheets 1..12) plus a degree-2 corner sheet 13 attached to 12 (strong sharp peak) and 8 (broad outlier)
    sheets = [str(i) for i in range(1, 14)]
    true_t = {}
    for idx in range(12):
        r, c = divmod(idx, 4)
        true_t[str(idx + 1)] = np.array([c * 100.0, r * 100.0])
    true_t["13"] = np.array([400.0, 200.0])
    rs = {s: (1.0, 0.0) for s in sheets}
    cb = np.array([25.0, 25.0])
    off = np.array([150.0, 150.0])
    o = np.zeros(2)

    def make_res(peaks, sigma=0.9):
        mp = _make_score_map(300, 300, off, o, peaks, bg=1e-4, sigma=sigma)
        top_t, top_sc = peaks[0]
        sim = (1.0, 0.0, top_t.copy())
        return {
            "ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 300 * 300,
            "peaks": [{"sim": sim, "score": top_sc, "centre": top_t + cb}],
            "map": mp,
        }

    res = {}
    # Build all horizontal & vertical edges of the 3x4 grid
    for r in range(3):
        for c in range(4):
            a = str(r * 4 + c + 1)
            if c + 1 < 4:
                b = str(r * 4 + c + 2)
                dt = true_t[b] - true_t[a]
                if (a, b) == ("6", "7"):
                    # Periodic bogus top peak + true sharp peak shifted 3.5 px by paper stretch
                    res[(a, b)] = make_res([(dt + np.array([45.0, 0.0]), 0.022), (dt + np.array([3.5, 0.0]), 0.019)])
                else:
                    res[(a, b)] = make_res([(dt, 0.025)])
            if r + 1 < 3:
                b = str((r + 1) * 4 + c + 1)
                res[(a, b)] = make_res([(true_t[b] - true_t[a], 0.025)])

    # Sheet 13: sharp 1-px real peak on 12-13, plus a wide sigma=8 outlier bump on 8-13 that would beat a 1-px peak
    # under Gaussian-blur attenuation (56x penalty) but loses under max-dilation + strong-support guard
    res[("12", "13")] = make_res([(true_t["13"] - true_t["12"], 0.020)], sigma=0.7)
    res[("8", "13")] = make_res([(np.array([30.0, 20.0]), 0.008)], sigma=8.0)

    edges = [{"a": a, "b": b, "sim": res[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res]
    P = {"d": 10, "sheets": sheets, "rs": rs, "results": res}
    world, w, _, _, rounds, _, _, _, _ = mixture.solve(_DummyYear(edges), P, peak_r=3)

    assert rounds < 25, f"Phase 2 should converge rapidly without oscillating (got {rounds} rounds)"
    assert w[("8", "13")] < 0.01
    assert w[("6", "7")] > 0.99
    assert w[("12", "13")] > 0.99
    for s in sheets:
        assert np.hypot(*(world[s][2] - true_t[s])) < 4.0, f"sheet {s} drifted: {world[s][2]} vs {true_t[s]}"


def test_solve_turns_boundary_climb_near_turn_max():
    """`solve_turns` climbs back to a true peak right inside `TURN_MAX_DEG` even when the initial consensus estimate
    overshoots `TURN_MAX_DEG` by a fraction of a degree."""
    g = ["1", "2", "3"]
    lab = {s: s for s in g}
    # True turns: 1=0, 2=+0.4, 3=-59.5 -> rel(2, 3) = -59.9 deg (right inside TURN_MAX_DEG=60)
    # Initial top peaks: 1-2 has +0.8 (slight noise), 1-3 has -59.5, 2-3 has bogus 0 deg top peak and true -59.9 peak
    # Initial implied rel(2, 3) = -59.5 - 0.8 = -60.3 deg (just outside 60 deg by 0.3 deg)
    c_12 = _curve_with_peaks([(0.8, 0.70)])
    c_13 = _curve_with_peaks([(-59.5, 0.75)])
    c_23 = _curve_with_peaks([(0.0, 0.35), (-59.9, 0.30)])
    meas = {
        ("1", "2"): (-math.radians(0.8), 0.70, c_12),
        ("1", "3"): (-math.radians(-59.5), 0.75, c_13),
        ("2", "3"): (-math.radians(0.0), 0.35, c_23),
    }
    out, _, rot_w, _ = run_nosweep.solve_turns(g, meas, lab)
    assert abs(-math.degrees(out["3"][1]) - (-59.5)) < 1.0
    assert rot_w[("2", "3")] > 0.9


def test_solve_held_mixed_dpi_three_sheet_graph():
    """`s2_year.solve_held` accurately solves a 3-sheet graph where sheet 3 is scanned at a different DPI (r=0.6)."""
    rng = np.random.default_rng(7)
    sheets = ["1", "2", "3"]
    M_true = {
        "1": np.eye(3),
        "2": join.sim_matrix((1.005, 0.004, np.array([1200.0, 20.0]))),
        "3": join.sim_matrix((0.602, -0.008, np.array([600.0, 1100.0]))),
    }

    def make_corr(a, b, n=18):
        # Points in b mapped to root, then inverse-mapped into a
        pb = rng.uniform(200.0, 2000.0, size=(n, 2))
        M_ba = np.linalg.inv(M_true[a]) @ M_true[b]
        pa = pb @ M_ba[:2, :2].T + M_ba[:2, 2] + rng.normal(0.0, 1.2, size=(n, 2))
        return pa, pb, np.ones(n)

    corr = {("1", "2"): make_corr("1", "2"), ("1", "3"): make_corr("1", "3"), ("2", "3"): make_corr("2", "3")}
    M_init = {
        "1": np.eye(3),
        "2": join.sim_matrix((1.0, 0.0, np.array([1190.0, 28.0]))),
        "3": join.sim_matrix((0.6, 0.0, np.array([612.0, 1088.0]))),
    }
    hold = {"1": (1.0, 0.0), "2": (1.0, 0.0), "3": (0.6, 0.0)}
    sig2 = s2_year.crossing_sigma2(corr, M_init)
    M_sol = s2_year.solve_held(sheets, corr, "1", M_init, hold, s_rot=0.02, s_size=0.02, sigma2_c=sig2,
                               radii={k: 60 for k in corr})
    r3, th3, t3 = join.matrix_sim(M_sol["3"])
    assert abs(r3 - 0.602) < 0.005
    assert abs(th3 - (-0.008)) < 0.005
    assert np.hypot(*(t3 - np.array([600.0, 1100.0]))) < 5.0


def test_reread_from_map_min_score_skips_shoulder_pixels():
    """`_reread_from_map` restricted by `min_score` lands on a valid nearby peak summit instead of picking a weak
    shoulder pixel closer to `implied_c` (which previously tripped the post-hoc gate and caused 2-cycle oscillation)."""
    off = np.array([50.0, 50.0])
    o = np.zeros(2)
    # Top peak far away at (40, 0) with score 1.0; true nearby peak at (4, 0) with score 0.65 and a shoulder at (2, 0)
    # with score 0.45 (below 0.5 * top = 0.50)
    mp = _make_score_map(100, 120, off, o, [(np.array([40.0, 0.0]), 1.0), (np.array([4.0, 0.0]), 0.65)],
                         bg=1e-4, sigma=0.7)
    # Explicitly place a shoulder pixel at (2, 0) -> col 52, row 50
    mp["score"][50, 52] = 0.45
    res = {
        "ratio": 1.0, "turn": 0.0, "cb": np.zeros(2),
        "peaks": [{"sim": (1.0, 0.0, np.array([40.0, 0.0])), "score": 1.0, "centre": np.array([40.0, 0.0])}],
        "map": mp,
    }
    sim, centre, sc = mixture._reread_from_map(res, np.array([0.0, 0.0]), sigma2_w=9.0, min_score=0.5)
    assert sc >= 0.5
    assert abs(centre[0] - 4.0) < 0.6 and abs(centre[1] - 0.0) < 0.6


def test_solve_turns_curvature_weights_down_flat_tabletop():
    """Curvature-weighted heteroscedastic EM in `solve_turns` gives low precision to a broad flat-tabletop spectrum
    (1980 6-12 analogue) so it cannot pull a sheet off the rotation pinned by sharp grid seams."""
    g = ["5", "6", "12", "13"]
    lab = {s: s for s in g}
    # True turns (ccw): 5=0, 6=-0.4, 13=-2.8, 12=-3.0 -> 5-6=-0.4, 5-13=-2.8, 12-13=+0.2, true 6-12=-2.6
    # 6-12 has a broad flat tabletop peaking at -4.2 deg (1.6 deg off) while 5-6, 5-13, 12-13 have sharp peaks
    c_56 = _curve_with_peaks([(-0.4, 0.70)], width_deg=1.2)
    c_513 = _curve_with_peaks([(-2.8, 0.85)], width_deg=1.0)
    c_1213 = _curve_with_peaks([(0.2, 0.65)], width_deg=1.3)
    c_612 = _curve_with_peaks([(-4.2, 0.58)], bg=0.25, width_deg=12.0)
    meas = {
        ("5", "6"): (-math.radians(-0.4), 0.70, c_56),
        ("5", "13"): (-math.radians(-2.8), 0.85, c_513),
        ("12", "13"): (-math.radians(0.2), 0.65, c_1213),
        ("6", "12"): (-math.radians(-4.2), 0.58, c_612),
    }
    out, _, _, _ = run_nosweep.solve_turns(g, meas, lab)
    deg12 = -math.degrees(out["12"][1])
    assert abs(deg12 - (-3.0)) < 0.3, f"flat tabletop pulled sheet 12 too far: {deg12:+.2f} deg (true -3.0)"


def test_frontier_2ch_breaks_straight_seam_translation_plateau():
    """2-channel frontier `(F, T)` breaks the flat along-seam plateau of a straight abutting boundary street
    (1980 5-13 Ulloa St analogue) by aligning zero-mean arriving perpendicular streets and a unique double-width
    boulevard."""
    # World canvas 220 x 360: uniform 24-px avenues PLUS a double-width boulevard at x=174..186
    xs = [30, 54, 78, 102, 126, 150, 174, 184, 210, 234, 258, 282, 306, 330]
    ys = [20, 60, 110, 160, 200]
    world = _grid_image(220, 360, xs=xs, ys=ys, width=3)
    # Abutting split along horizontal boundary street y = 110; give B a wider horizontal street span than A
    # (mimicking 1980 Sheet 13 extending slightly further along Ulloa St than Sheet 5's straight segment)
    a = np.zeros((150, 360), np.float32)
    a[:112, 40:320] = world[:112, 40:320]
    b = np.zeros((150, 360), np.float32)
    b[28:140, 20:340] = world[108:220, 20:340]
    # True shift of B on A: B row 28 -> A row 108 => dy = +80, dx = 0
    ma, mb = np.ones_like(a), np.ones_like(b)
    fa = join.frontier_pics(a, ma, 3)["S"]
    fb = join.frontier_pics(b, mb, 3)["N"]
    res = join.pair_at(fa, ma, fb, mb, "S", 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True)
    assert res["peaks"]
    dx, dy = res["peaks"][0]["sim"][2]
    assert abs(dx - 0.0) <= 2.0 and abs(dy - 80.0) <= 2.0, f"slipped along straight seam: ({dx:.1f}, {dy:.1f})"


def test_mixture_phase1_distinctness_resists_tied_periodic_aliases():
    """Phase 1 distinctness prior + Rayleigh median initial scale prevents high-score tied periodic aliases
    (1980 5-13 / 3-6 analogue) from outvoting lower-score unambiguous seams before Phase 2 re-reads."""
    sheets = ["1", "2", "3", "4", "5", "6"]
    true_t = {
        "1": np.array([0.0, 0.0]),
        "2": np.array([100.0, 0.0]),
        "3": np.array([200.0, 0.0]),
        "4": np.array([0.0, 100.0]),
        "5": np.array([100.0, 100.0]),
        "6": np.array([200.0, 100.0]),
    }
    rs = {s: (1.0, 0.0) for s in sheets}
    cb = np.array([25.0, 25.0])
    off = np.array([150.0, 150.0])
    o = np.zeros(2)

    def make_res(peaks):
        mp = _make_score_map(300, 300, off, o, peaks, bg=0.01, sigma=1.2)
        pks = [{"sim": (1.0, 0.0, t.copy()), "score": sc, "centre": t + cb} for t, sc in peaks]
        return {"ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 300 * 300, "peaks": pks, "map": mp}

    res = {
        # Unambiguous moderate-score seams (ratio > 2.0) at exact true shifts
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.30), (np.array([40.0, 0.0]), 0.12)]),
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.28), (np.array([40.0, 0.0]), 0.11)]),
        ("1", "4"): make_res([(true_t["4"] - true_t["1"], 0.26), (np.array([0.0, 40.0]), 0.10)]),
        ("4", "5"): make_res([(true_t["5"] - true_t["4"], 0.25), (np.array([40.0, 0.0]), 0.11)]),
        ("5", "6"): make_res([(true_t["6"] - true_t["5"], 0.25), (np.array([40.0, 0.0]), 0.10)]),
        # High-score tied periodic seams whose top peak is 1-block (+45 px) off and runner-up is the true shift
        ("2", "5"): make_res([(true_t["5"] - true_t["2"] + np.array([45.0, 0.0]), 0.72),
                              (true_t["5"] - true_t["2"], 0.71)]),
        ("3", "6"): make_res([(true_t["6"] - true_t["3"] + np.array([45.0, 0.0]), 0.70),
                              (true_t["6"] - true_t["3"], 0.69)]),
    }
    edges = [{"a": a, "b": b, "sim": res[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res]
    P = {"d": 10, "sheets": sheets, "rs": rs, "results": res}
    world, w, _, _, _, _, _, _, _ = mixture.solve(_DummyYear(edges), P, peak_r=3)

    for s in sheets:
        assert np.hypot(*(world[s][2] - true_t[s])) < 2.0, f"sheet {s} slipped: {world[s][2]} vs {true_t[s]}"
    for e in res:
        assert w[e] > 0.95, f"edge {e} failed to recover in Phase 2: w={w[e]}"


def test_solve_turns_anchored_consensus_ignores_unanchored_outliers():
    """1-D consensus in `solve_turns` resolves unanchored outlier sheets against anchored neighbours first,
    preventing unanchored garbage sheets (1929 sheets 8 & 9 analogue) from pulling an anchored hub (sheet 7)
    into a shifted alias basin."""
    g = ["1", "2", "6", "7", "8", "9", "12"]
    lab = {s: s for s in g}
    # True turns (ccw): 1=0, 2=+0.3, 6=-6.0, 7=-4.9, 12=-7.5, 8=-54.5 (tilted), 9=-4.8
    # Phase-1 top peaks: 1-8 has bogus 0 deg top peak, 7-8 has bogus +40.6 deg (90-deg alias of -49.6 deg),
    # 8-9 has true +49.7 deg, 7-9 has true +0.1 deg. 2-7 and 6-7 also carry a secondary +5 deg alias.
    meas = {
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
    out, _, rot_w, _ = run_nosweep.solve_turns(g, meas, lab)
    expected = {"1": 0.0, "2": 0.3, "6": -6.0, "7": -4.9, "8": -54.5, "9": -4.8, "12": -7.5}
    for s, want in expected.items():
        got = -math.degrees(out[s][1])
        assert abs(got - want) < 0.8, f"sheet {s} rotated to {got:+.2f} deg (expected {want:+.2f} deg)"
    assert rot_w[("7", "8")] > 0.9
    assert rot_w[("8", "9")] > 0.9
    assert rot_w[("1", "8")] > 0.9


def test_solve_turns_variance_clamp_root_outlier_and_zero_lift():
    """`solve_turns` clamps per-edge variance `var_e` to `[floor2, span^2/12]` (so sharp edges on a majority-broad
    graph and flat-top curves at zero residual stay inliers), resolves an all-outlier `g[0]` root via a consistent
    core, and never snaps flat zero-lift curves to 0 deg."""
    # (a) Majority-broad graph (3 broad curves + 2 sharp curves with 0.18 deg sub-bin jitter): sharp edges stay inliers
    g1 = ["1", "2", "3", "4"]
    lab1 = {s: s for s in g1}
    meas1 = {
        ("1", "2"): (-math.radians(0.0), 0.70, _curve_with_peaks([(0.0, 0.70)], width_deg=0.7)),
        ("2", "3"): (-math.radians(0.18), 0.70, _curve_with_peaks([(0.18, 0.70)], width_deg=0.7)),
        ("1", "3"): (-math.radians(0.0), 0.45, _curve_with_peaks([(0.0, 0.45)], bg=0.2, width_deg=18.0)),
        ("3", "4"): (-math.radians(0.0), 0.45, _curve_with_peaks([(0.0, 0.45)], bg=0.2, width_deg=18.0)),
        ("2", "4"): (-math.radians(0.0), 0.45, _curve_with_peaks([(0.0, 0.45)], bg=0.2, width_deg=18.0)),
    }
    _, _, w1, _ = run_nosweep.solve_turns(g1, meas1, lab1)
    assert w1[("1", "2")] > 0.9 and w1[("2", "3")] > 0.9

    # (b) Flat-top curve (curv == 0 -> clamped 1e-6) at zero residual on a 2-edge tree stays an inlier (w > 0.5)
    g2 = ["1", "2", "3"]
    lab2 = {s: s for s in g2}
    nt = int(round(180.0 / fingerprint.D_THETA))
    flat = np.full(nt, 0.40, float)
    meas2 = {
        ("1", "2"): (-math.radians(0.0), 0.70, _curve_with_peaks([(0.0, 0.70)], width_deg=1.0)),
        ("2", "3"): (-math.radians(5.0), 0.40, flat),
    }
    out2, _, w2, _ = run_nosweep.solve_turns(g2, meas2, lab2)
    assert w2[("2", "3")] > 0.5
    # Flat zero-lift curve must not snap sheet 3 to 0 deg
    assert abs(-math.degrees(out2["3"][1]) - 5.0) < 0.5

    # (c) Corner root `g[0]` whose two Phase-1 top peaks are both bogus gets pulled onto its true secondary peaks
    # by the consistent core {2, 3, 4}
    g3 = ["1", "2", "3", "4"]
    lab3 = {s: s for s in g3}
    # True turns: 1=0, 2=+10, 3=+10, 4=+10; 1-2 and 1-4 have bogus top peaks (-30, +25) and true secondary +10
    meas3 = {
        ("2", "3"): (-math.radians(0.0), 0.80, _curve_with_peaks([(0.0, 0.80)])),
        ("3", "4"): (-math.radians(0.0), 0.80, _curve_with_peaks([(0.0, 0.80)])),
        ("2", "4"): (-math.radians(0.0), 0.80, _curve_with_peaks([(0.0, 0.80)])),
        ("1", "2"): (-math.radians(-30.0), 0.45, _curve_with_peaks([(-30.0, 0.45), (10.0, 0.40)])),
        ("1", "4"): (-math.radians(25.0), 0.45, _curve_with_peaks([(25.0, 0.45), (10.0, 0.40)])),
    }
    out3, _, w3, _ = run_nosweep.solve_turns(g3, meas3, lab3)
    for s in ("2", "3", "4"):
        assert abs(-math.degrees(out3[s][1]) - 10.0) < 0.8
    assert w3[("1", "2")] > 0.9 and w3[("1", "4")] > 0.9


def test_mixture_periodic_strong_seam_beats_weak_empty_seam():
    """A corner sheet touching a strong periodic grid seam (`T=0.50, R=0.49`) and a weak empty seam (`T=0.20, R=0`)
    is not hijacked by the weak seam in Phase 1 / `_consensus_2d`."""
    sheets = ["1", "2", "3", "4", "5"]
    true_t = {
        "1": np.array([0.0, 0.0]),
        "2": np.array([100.0, 0.0]),
        "3": np.array([100.0, 100.0]),
        "4": np.array([0.0, 100.0]),
        "5": np.array([200.0, 100.0]),
    }
    rs = {s: (1.0, 0.0) for s in sheets}
    cb = np.array([25.0, 25.0])
    off = np.array([150.0, 150.0])
    o = np.zeros(2)

    def make_res(peaks):
        mp = _make_score_map(300, 300, off, o, peaks, bg=1e-4, sigma=1.2)
        pks = [{"sim": (1.0, 0.0, t.copy()), "score": sc, "centre": t + cb} for t, sc in peaks]
        return {"ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 300 * 300, "peaks": pks, "map": mp}

    res = {
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.60)]),
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.60)]),
        ("3", "4"): make_res([(true_t["4"] - true_t["3"], 0.60)]),
        ("1", "4"): make_res([(true_t["4"] - true_t["1"], 0.60)]),
        # Strong real periodic grid seam (3-5) with runner-up almost tied (0.49 vs 0.50)
        ("3", "5"): make_res([(true_t["5"] - true_t["3"], 0.50),
                              (true_t["5"] - true_t["3"] + np.array([40.0, 0.0]), 0.49)]),
        # Weak empty corner seam (2-5) with no close runner-up
        ("2", "5"): make_res([(np.array([15.0, 45.0]), 0.20)]),
    }
    edges = [{"a": a, "b": b, "sim": res[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res]
    P = {"d": 10, "sheets": sheets, "rs": rs, "results": res}
    world, w, _, _, _, _, _, _, _ = mixture.solve(_DummyYear(edges), P, peak_r=3)

    assert np.hypot(*(world["5"][2] - true_t["5"])) < 2.0
    assert w[("3", "5")] > 0.99
    assert w[("2", "5")] < 0.05


def test_mixture_consensus_propagates_long_unanchored_chain():
    """`_consensus_2d` propagates across an unanchored chain of >= 4 hops regardless of iteration order."""
    # Reverse-ordered chain 1 - 6 - 5 - 4 - 3 - 2 (root="1", 5 hops to "2") where `conflicted` iterates far-to-near
    sheets = ["1", "2", "3", "4", "5", "6"]
    chain = ["1", "6", "5", "4", "3", "2"]
    true_t = {s: np.array([i * 80.0, 0.0]) for i, s in enumerate(chain)}
    rs = {s: (1.0, 0.0) for s in sheets}
    cb = np.array([25.0, 25.0])
    off = np.array([150.0, 150.0])
    o = np.zeros(2)
    res, keys, mean_s = {}, [], {}
    for a, b in zip(chain[:-1], chain[1:]):
        dt = true_t[b] - true_t[a]
        mp = _make_score_map(300, 300, off, o, [(dt, 0.50)], bg=1e-4, sigma=1.0)
        res[(a, b)] = {
            "ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 300 * 300,
            "peaks": [{"sim": (1.0, 0.0, dt), "score": 0.50, "centre": dt + cb}],
            "map": mp,
        }
        keys.append((a, b))
        mean_s[(a, b)] = 1e-3
    # Start all non-root sheets unanchored (all edges w=0) at corrupted positions
    world0 = {s: (1.0, 0.0, np.array([0.0, 0.0]) if s == "1" else np.array([-40.0, 40.0])) for s in sheets}
    w0 = {k: 0.0 for k in keys}
    world_out, moved = mixture._consensus_2d(sheets, keys, world0, w0, res, mean_s, rs, blur_sigma=3.0)
    assert set(moved) == {"2", "3", "4", "5", "6"}
    for s in sheets:
        assert np.hypot(*(world_out[s][2] - true_t[s])) < 2.0, f"sheet {s} unplaced: {world_out[s][2]}"


def test_frontier_edge_cases_zero_ink_tiny_mixed_and_sparse_t_gate():
    """`frontier_pics` / `frontier_surface` handle zero-ink, tiny (< margin) sheets, constant-stub `T == 0` fallback,
    mixed 1-ch / 2-ch inputs, and gate out shifts with negligible frontier overlap `cc_f` even when `cc_t ~ 1`."""
    # (a) Zero-ink and tiny (< margin) sheets do not crash and return empty peaks
    z = np.zeros((2, 2), np.float32)
    mz = np.ones((2, 2), np.float32)
    fp_tiny = join.frontier_pics(z, mz, margin=3)
    res_tiny = join.pair_at(fp_tiny["E"], mz, fp_tiny["W"], mz, "E", 3, 0.0, 1.0, 0.0, ev="frontier")
    assert res_tiny["peaks"] == []

    # (b) Mixed 1-ch / 2-ch inputs (tuple vs ndarray in either order) fall back cleanly to 1-ch without crashing
    a = np.zeros((80, 80), np.float32)
    b = np.zeros((80, 80), np.float32)
    a[20:60, 74:77] = 1.0
    b[20:60, 3:6] = 1.0
    ma, mb = np.ones_like(a), np.ones_like(b)
    fa_2ch = join.frontier_pics(a, ma, 3)["E"]
    fb_2ch = join.frontier_pics(b, mb, 3)["W"]
    r_m1 = join.pair_at(fa_2ch, ma, fb_2ch[0], mb, "E", 3, 0.0, 1.0, 0.0, ev="frontier")
    r_m2 = join.pair_at(fa_2ch[0], ma, fb_2ch, mb, "E", 3, 0.0, 1.0, 0.0, ev="frontier")
    assert r_m1["peaks"] and r_m2["peaks"]

    # (c) Sparse T-spike with negligible frontier overlap `cc_f` is gated out by `cc_f > AGREE_FLOOR`
    fa_f = np.zeros((80, 80), np.float32)
    fb_f = np.zeros((80, 80), np.float32)
    # Put 50 frontier pixels on row 10 in A, and 50 on row 70 in B; put a lone matching T-spike at row 40
    fa_f[10, 20:70] = 1.0
    fb_f[70, 20:70] = 1.0
    fa_t = np.zeros((80, 80), np.float32)
    fb_t = np.zeros((80, 80), np.float32)
    fa_t[40, 75] = 1.0
    fb_t[40, 5] = 1.0
    surf, _, hp = join.frontier_surface((fa_f, fa_t), ma, (fb_f, fb_t), mb, "E", 0.0, 1.0, 0.0)
    # At shift (dx=+70, dy=0), T spikes coincide (cc_t=1.0) while F has zero overlap (cc_f=0.0): must be -inf
    iy, ix = int(round(surf.index_of(np.array([70.0, 0.0]))[0])), int(round(surf.index_of(np.array([70.0, 0.0]))[1]))
    assert not np.isfinite(surf.score[iy, ix])


def test_frame_angle_reads_angle_legacy_phi_and_null_shape(tmp_path, monkeypatch):
    """`sheets.frame_angle` reads current `shape.frame.angle`, legacy `shape.frame.phi` (on pre-recut outlines), and
    falls back to 0.0 when `shape` is null."""
    import json
    from sfzmaps import config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    for sheet, payload in (
        ("a", {"shape": {"frame": {"angle": 92.5}}}),
        ("b", {"shape": {"frame": {"phi": -88.0}}}),
        ("c", {"shape": None}),
    ):
        d = tmp_path / "frame" / "1921" / sheet
        d.mkdir(parents=True)
        (d / "outline.json").write_text(json.dumps(payload))

    assert run_year.frame_angle("1921", "a") == pytest.approx(2.5)
    assert run_year.frame_angle("1921", "b") == pytest.approx(2.0)
    assert run_year.frame_angle("1921", "c") == pytest.approx(0.0)


def test_solve_shift_and_stdlib_graph_helpers():
    """`fourier.solve_shift` handles edges with empty `pts`, and stdlib `groups`, `cycles`, `two_colours`, and
    `solvable` match expected graph connectivity and canonical cycle ordering without `networkx`."""
    rs = {"1": (1.0, 0.0), "2": (1.0, 0.0)}
    edges = [{"a": "1", "b": "2", "sim": (1.0, 0.0, np.array([50.0, -10.0])), "pts": np.zeros((0, 2)), "w": 1.0}]
    world, res = join.solve_shift(["1", "2"], edges, "1", rs)
    assert np.allclose(world["2"][2], [50.0, -10.0])
    assert math.isnan(res[0])

    g_edges = [("1", "2", "E", "W"), ("2", "3", "S", "N"), ("3", "4", "W", "E"), ("1", "4", "S", "N"),
               ("1", "3", "S", "N"), ("10", "11", "E", "W")]
    gs = run_year.groups(["1", "2", "3", "4", "10", "11"], g_edges)
    assert gs == [["1", "2", "3", "4"], ["10", "11"]]
    cycs = run_year.cycles(g_edges)
    assert cycs == [["1", "2", "3"], ["1", "2", "3", "4"], ["1", "3", "4"]]
    col, same = run_year.two_colours(gs, g_edges)
    assert col["1"] == 0 and col["10"] == 0 and set(same) == {("2", "3"), ("3", "4")}
    assert run_nosweep.solvable(["1", "2", "3"], {("1", "2"): (), ("2", "3"): ()}, {"1": "1", "2": "2", "3": "3"}) is None
    msg = run_nosweep.solvable(["1", "2", "3"], {("1", "2"): ()}, {"1": "1", "2": "2", "3": "3"})
    assert msg is not None and "3" in msg


def test_sheet_neighbours_csv_integrity(monkeypatch):
    """Every series in `inputs/sheet_neighbours.csv` references valid non-duplicate map sheets, has valid/consistent
    cardinal sides with no self-loops, forms a single connected component, and covers all pre- and post-1980 series."""
    import csv
    from pathlib import Path
    from sfzmaps import config
    from sfzmaps.place import streets as place_streets

    monkeypatch.setattr(config, "INPUTS_DIR", Path(__file__).resolve().parents[1] / "inputs")
    valid_sides = set(join.OPP)
    by_series: dict[str, list[dict[str, str]]] = {}
    with open(config.INPUTS_DIR / "sheet_neighbours.csv", newline="") as f:
        for row in csv.DictReader(f):
            assert row["side"] in valid_sides, f"invalid side in {row}"
            assert row["sheet"] != row["neighbour"], f"self-loop in {row}"
            by_series.setdefault(row["series"], []).append(row)

    expected_series = {
        "1921", "1929", "1935", "1948", "1960", "1964", "1968", "1972", "1975", "1980",
        "1980-1990-zoning", "1980-1990-height", "1980-1990-su",
        "1990-1996-zoning", "1990-1996-height", "1990-1996-su",
        "1996-2000-zoning", "1996-2000-height", "1996-2000-su",
        "2000-digital-zoning", "2000-digital-height", "2000-digital-su",
    }
    assert expected_series.issubset(by_series), f"missing series: {expected_series - set(by_series)}"

    for series, rows in sorted(by_series.items()):
        valid_sheets = place_streets.series_sheets(series)
        edges = run_year.neighbour_edges(series, valid_sheets)
        assert edges, f"{series}: empty edges"
        # Enforce zero duplicate (sheet, neighbour) rows and exact reciprocal rows across every series;
        # orthogonal grid series (1960+) also always have opposite cardinal sides on reciprocal rows, while
        # pre-1960 maps include diagonal sections (e.g. Section 8 at ~45 deg) that meet non-opposite sides.
        seen: dict[tuple[str, str], str] = {}
        for r in rows:
            pair = (r["sheet"], r["neighbour"])
            assert pair not in seen, f"{series}: duplicate neighbour row {pair}"
            seen[pair] = r["side"]
        for (a, b), side in seen.items():
            assert (b, a) in seen, f"{series}: missing reciprocal row for {a}->{b}"
            if series not in {"1921", "1929", "1935", "1948"}:
                assert seen[(b, a)] == join.OPP[side], (
                    f"{series}: inconsistent sides ({a}->{b}={side}, {b}->{a}={seen[(b, a)]})"
                )
        used = sorted({x for a, b, _, _ in edges for x in (a, b)}, key=run_year.nat)
        comps = run_year.groups(used, edges)
        assert len(comps) == 1, f"{series}: expected 1 connected component, got {len(comps)}: {comps}"


def test_mixture_consensus_rescues_conflicted_corner_root():
    """When `sheets[0]` (the gauge-fixing root, e.g. degree-2 corner Sheet 1 on 1990-1996-zoning) is pulled onto a
    bogus peak in Phase 1 while the remaining sheets form a consistent inlier core, `_consensus_2d` repositions the
    root onto the core and re-zeros the gauge at `sheets[0]`."""
    sheets = ["1", "2", "3", "4", "5", "6"]
    true_t = {
        "1": np.array([0.0, 0.0]),
        "2": np.array([-100.0, 0.0]),
        "3": np.array([-200.0, 0.0]),
        "4": np.array([-200.0, 100.0]),
        "5": np.array([-100.0, 100.0]),
        "6": np.array([0.0, 100.0]),
    }
    rs = {s: (1.0, 0.0) for s in sheets}
    cb = np.array([25.0, 25.0])
    off = np.array([250.0, 250.0])
    o = np.zeros(2)

    def make_res(peaks):
        mp = _make_score_map(500, 500, off, o, peaks, bg=1e-4, sigma=1.0)
        pks = [{"sim": (1.0, 0.0, t.copy()), "score": sc, "centre": t + cb} for t, sc in peaks]
        return {"ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 500 * 500, "peaks": pks, "map": mp}

    res = {
        # Consistent 5-sheet core {2, 3, 4, 5, 6}
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.50)]),
        ("3", "4"): make_res([(true_t["4"] - true_t["3"], 0.50)]),
        ("4", "5"): make_res([(true_t["5"] - true_t["4"], 0.50)]),
        ("5", "6"): make_res([(true_t["6"] - true_t["5"], 0.50)]),
        ("2", "5"): make_res([(true_t["5"] - true_t["2"], 0.50)]),
        # Corner root "1": strong periodic seam 1-2 (tight runner-up -> low Phase 1 distinctness) vs weak bogus 1-6
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.45),
                              (true_t["2"] - true_t["1"] + np.array([30.0, 0.0]), 0.44)]),
        ("1", "6"): make_res([(true_t["6"] - true_t["1"] + np.array([-80.0, 0.0]), 0.14),
                              (true_t["6"] - true_t["1"], 0.11)]),
    }
    edges = [{"a": a, "b": b, "sim": res[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res]
    P = {"d": 10, "sheets": sheets, "rs": rs, "results": res}
    world, w, _, _, _, _, _, _, _ = mixture.solve(_DummyYear(edges), P, peak_r=3)

    assert np.allclose(world["1"][2], [0.0, 0.0], atol=1e-6)
    for s in sheets:
        assert np.hypot(*(world[s][2] - true_t[s])) < 2.0, f"sheet {s} displaced: {world[s][2]} vs {true_t[s]}"
    assert w[("1", "2")] > 0.99 and w[("1", "6")] > 0.99


def test_sheet_turn_scale_profile_and_resolve_sheet_scales():
    """`sheet_turn` records a 1-D `scale_profile` peaking at the true photocopy/scan zoom factor while keeping `C[0]`
    on the full unit-scale band, and greedy `resolve_sheet_scales` recovers a zoomed sheet without double-counting."""
    # Build a synthetic overlapping street grid and zoom sheet B by 1.10x (so B-to-A scale = 1/1.10 = 0.909)
    world = _grid_image(260, 360, xs=[20, 48, 82, 114, 148, 178, 212, 246, 280, 318],
                        ys=[20, 52, 88, 126, 162, 198, 234], width=3)
    a = world[:, :220].copy()
    b_raw = world[:, 120:340].copy()
    b_zoom, mb_zoom, _ = join.warp(b_raw, np.ones_like(b_raw), 1.10, 0.0)
    b_zoom = (b_zoom > 0.3).astype(np.float32)
    mb_zoom = (mb_zoom > 0.5).astype(np.float32)
    ma = np.ones_like(a)

    th, r, info = join.sheet_turn(a, ma, 0.0, b_zoom, mb_zoom, 0.0, "E", "W")
    assert r == 1.0
    assert info["pad_k"] > 0 and len(info["scale_profile"]) == 2 * info["pad_k"] + 1
    pk = info["pad_k"]
    # For B zoomed by 1.10x, scale_B_to_A = 1/1.10 => profile[::-1] peaks at r_B = 1/1.10 (delta ~ -log(1.10)/D_RHO)
    sp_b = info["scale_profile"][::-1]
    bi = int(np.argmax(sp_b))
    r_est = math.exp((bi - pk) * fingerprint.D_RHO)
    assert abs(r_est - 1.0 / 1.10) < 0.03, f"expected ~0.909, got {r_est:.4f}"
    assert sp_b[bi] > sp_b[pk]

    # Build a 4-sheet chain A-B-C-D where B is zoomed by 1.10x and A, C, D are at 1.0x (so normal sheet C has
    # degree 2 and exercises `shifted_profile` preventing double-counting), plus a tiny-image guard check.
    tiny = np.zeros((8, 8), np.float32)
    th_tiny, r_tiny, info_tiny = join.sheet_turn(tiny, np.ones_like(tiny), 0.0, tiny, np.ones_like(tiny), 0.0, "E", "W")
    assert th_tiny == 0.0 and r_tiny == 1.0 and info_tiny["pad_k"] == 0

    c = world[:, 140:360].copy()
    d_img = world[:, 140:360].copy()
    mc, md = np.ones_like(c), np.ones_like(d_img)
    th_bc, _, info_bc = join.sheet_turn(b_zoom, mb_zoom, 0.0, c, mc, 0.0, "E", "W")
    th_cd, _, info_cd = join.sheet_turn(c, mc, 0.0, d_img, md, 0.0, "E", "W")
    edges = [("A", "B", "E", "W"), ("B", "C", "E", "W"), ("C", "D", "E", "W")]
    pics = {"A": (a, ma, 0), "B": (b_zoom, mb_zoom, 0), "C": (c, mc, 0), "D": (d_img, md, 0)}
    phi = {s: 0.0 for s in ("A", "B", "C", "D")}
    rs = {s: (1.0, 0.0) for s in ("A", "B", "C", "D")}
    meas = {("A", "B"): (th, 1.0, info), ("B", "C"): (th_bc, 1.0, info_bc), ("C", "D"): (th_cd, 1.0, info_cd)}
    results = {
        ("A", "B"): dict(join.pair_at(a, ma, b_zoom, mb_zoom, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True), ev="lines", score_scale=1.0),
        ("B", "C"): dict(join.pair_at(b_zoom, mb_zoom, c, mc, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True), ev="lines", score_scale=1.0),
        ("C", "D"): dict(join.pair_at(c, mc, d_img, md, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True), ev="lines", score_scale=1.0),
    }
    failed = {}

    class _SyncEx:
        def map(self, fn, iterable):
            return [fn(x) for x in iterable]

    updated = run_nosweep.resolve_sheet_scales(
        edges, ["A", "B", "C", "D"], rs, meas, "lines", pics, {}, phi, results, failed, _SyncEx(),
        {s: s for s in ("A", "B", "C", "D")},
    )
    assert updated == ["B"]
    assert abs(rs["B"][0] - 1.0 / 1.10) < 0.03
    assert rs["A"][0] == pytest.approx(1.0)
    assert rs["C"][0] == pytest.approx(1.0, abs=0.02) and rs["D"][0] == pytest.approx(1.0, abs=0.02)

    # When the first sheet in `nat` order (`"1"`) is the zoomed sheet, gauge renormalization keeps `rs[g[0]][0] == 1.0`
    edges_g0 = [("1", "2", "E", "W"), ("1", "3", "E", "W"), ("3", "4", "E", "W")]
    pics_g0 = {"1": (b_zoom, mb_zoom, 0), "2": (a, ma, 0), "3": (c, mc, 0), "4": (d_img, md, 0)}
    phi_g0 = {s: 0.0 for s in ("1", "2", "3", "4")}
    rs_g0 = {s: (1.0, 0.0) for s in ("1", "2", "3", "4")}
    th_12, _, info_12 = join.sheet_turn(b_zoom, mb_zoom, 0.0, a, ma, 0.0, "E", "W")
    meas_g0 = {("1", "2"): (th_12, 1.0, info_12), ("1", "3"): (th_bc, 1.0, info_bc), ("3", "4"): (th_cd, 1.0, info_cd)}
    results_g0 = {
        ("1", "2"): dict(join.pair_at(b_zoom, mb_zoom, a, ma, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True), ev="lines", score_scale=1.0),
        ("1", "3"): dict(join.pair_at(b_zoom, mb_zoom, c, mc, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True), ev="lines", score_scale=1.0),
        ("3", "4"): dict(join.pair_at(c, mc, d_img, md, "E", 3, 0.0, 1.0, 0.0, ev="lines", keep_map=True), ev="lines", score_scale=1.0),
    }
    updated_g0 = run_nosweep.resolve_sheet_scales(
        edges_g0, ["1", "2", "3", "4"], rs_g0, meas_g0, "lines", pics_g0, {}, phi_g0, results_g0, {}, _SyncEx(),
        {s: s for s in ("1", "2", "3", "4")},
    )
    assert updated_g0 == ["1"]
    assert rs_g0["1"][0] == pytest.approx(1.0)
    assert abs(rs_g0["2"][0] - 1.10) < 0.04 and abs(rs_g0["3"][0] - 1.10) < 0.04


def test_auto_evidence_sbr_and_mixed_pair_fallback():
    """`_select_auto_evidence` picks `lines` vs `frontier` by median SBR, rescues both weak and `fail_l` abutting
    pairs using `frontier` scaled by the series median `lines` mean (not the broken pair's noisy mean), and tags
    per-edge `ev` / `score_scale`."""
    off = np.array([100.0, 100.0])
    o = np.zeros(2)

    def _pair_res(peak_sc, bg, agree, ev_name):
        mp = _make_score_map(200, 200, off, o, [(np.array([10.0, 0.0]), peak_sc)], bg=bg, sigma=1.0)
        return {
            "peaks": [{"sim": (1.0, 0.0, np.array([10.0, 0.0])), "score": peak_sc, "agree": agree, "centre": np.zeros(2)}],
            "map": mp, "ev": ev_name, "score_scale": 1.0,
        }

    # 2 overlapping pairs ("0","1"), ("1","2") with strong lines SBR (~99) vs weak frontier SBR (~10),
    # 1 abutting pair ("2","3") with weak lines SBR (~10) vs strong frontier SBR (~59),
    # 1 abutting pair ("3","4") that failed in lines (fail_l) vs strong frontier SBR (~59).
    res_l = {
        ("0", "1"): _pair_res(0.40, 0.004, 0.72, "lines"),
        ("1", "2"): _pair_res(0.40, 0.004, 0.70, "lines"),
        ("2", "3"): _pair_res(0.08, 0.008, 0.20, "lines"),
    }
    fail_l = {("3", "4"): "no positive spot"}
    res_f = {
        ("0", "1"): _pair_res(0.10, 0.010, 0.28, "frontier"),
        ("1", "2"): _pair_res(0.10, 0.010, 0.30, "frontier"),
        ("2", "3"): _pair_res(0.30, 0.005, 0.65, "frontier"),
        ("3", "4"): _pair_res(0.30, 0.005, 0.65, "frontier"),
    }
    lab = {s: s for s in ("0", "1", "2", "3", "4")}
    ev, results, failed = run_nosweep._select_auto_evidence(res_l, fail_l, res_f, {}, lab)
    assert ev == "lines"
    assert results[("0", "1")]["ev"] == "lines" and results[("1", "2")]["ev"] == "lines"
    assert results[("2", "3")]["ev"] == "frontier" and results[("2", "3")]["score_scale"] > 0.0
    assert ("3", "4") in results and ("3", "4") not in failed and results[("3", "4")]["ev"] == "frontier"
    # Both rescued pairs share the same median-ml scaling factor (independent of ("2","3")'s noisy lines map)
    assert results[("2", "3")]["score_scale"] == pytest.approx(results[("3", "4")]["score_scale"])


def test_mixture_consensus_2d_does_not_strand_non_core_sheets():
    """An unconflicted sheet in a secondary Phase-1 component (`1-2` strong, detached from `core={3,4,5,6}`)
    propagates onto `core` through its boundary neighbour instead of being stranded at `[0, 0]`."""
    sheets = ["1", "2", "3", "4", "5", "6"]
    true_t = {
        "1": np.array([0.0, 0.0]),
        "2": np.array([100.0, 0.0]),
        "3": np.array([200.0, 0.0]),
        "4": np.array([300.0, 0.0]),
        "5": np.array([300.0, 100.0]),
        "6": np.array([200.0, 100.0]),
    }
    rs = {s: (1.0, 0.0) for s in sheets}
    cb = np.array([25.0, 25.0])
    off = np.array([250.0, 250.0])
    o = np.zeros(2)

    def make_res(peaks):
        mp = _make_score_map(500, 500, off, o, peaks, bg=1e-4, sigma=1.0)
        pks = [{"sim": (1.0, 0.0, t.copy()), "score": sc, "centre": t + cb} for t, sc in peaks]
        return {"ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 500 * 500, "peaks": pks, "map": mp}

    res = {
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.60)]),
        ("3", "4"): make_res([(true_t["4"] - true_t["3"], 0.60)]),
        ("4", "5"): make_res([(true_t["5"] - true_t["4"], 0.60)]),
        ("5", "6"): make_res([(true_t["6"] - true_t["5"], 0.60)]),
        ("3", "6"): make_res([(true_t["6"] - true_t["3"], 0.60)]),
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.50)]),
        ("2", "6"): make_res([(true_t["6"] - true_t["2"], 0.50)]),
    }
    keys = list(res)
    mean_s = {k: 1e-3 for k in keys}
    # Simulate Phase 1 leaving {1, 2} detached by 180 px from core {3, 4, 5, 6}, with w[(1,2)]=0.99 and cut edges <0.5
    world0 = {
        s: (1.0, 0.0, true_t[s].copy() if s in {"1", "2"} else true_t[s] + np.array([180.0, 0.0]))
        for s in sheets
    }
    w0 = {k: (0.05 if k in {("2", "3"), ("2", "6")} else 0.99) for k in keys}
    world_out, moved = mixture._consensus_2d(sheets, keys, world0, w0, res, mean_s, rs, blur_sigma=3.0)
    assert "1" in moved and "2" in moved
    assert np.allclose(world_out["1"][2], [0.0, 0.0], atol=1e-6)
    for s in sheets:
        assert np.hypot(*(world_out[s][2] - true_t[s])) < 2.0, f"sheet {s} stranded: {world_out[s][2]} vs {true_t[s]}"


def test_mixture_consensus_cuts_repairs_bridged_rigid_blocks():
    """When two multi-sheet Phase-1 rigid blocks are bridged by a single bogus inlier edge while 2+ outlier cut edges
    agree on the true rigid block shift, `_consensus_cuts` shifts the entire block cleanly (covering both `b in small`
    and `a in small` / `root in small` with non-unit `rs`, and ignoring unrelated disconnected components)."""
    sheets = ["1", "2", "3", "4"]
    true_t = {
        "1": np.array([0.0, 0.0]),
        "2": np.array([100.0, 0.0]),
        "3": np.array([100.0, 100.0]),
        "4": np.array([0.0, 100.0]),
    }
    rs = {s: (1.0, 0.0) for s in sheets}
    cb = np.array([25.0, 25.0])
    off = np.array([250.0, 250.0])
    o = np.zeros(2)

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
    world, w, _, _, _, _, _, _, _ = mixture.solve(_DummyYear(edges), P, peak_r=3)

    for s in sheets:
        assert np.hypot(*(world[s][2] - true_t[s])) < 2.0, f"sheet {s} displaced: {world[s][2]} vs {true_t[s]}"
    assert w[("2", "3")] > 0.99 and w[("1", "3")] > 0.99 and w[("1", "4")] > 0.99

    # Direct `_consensus_cuts` check with `root in small` (`a in small`), non-unit `rs`, AND a third disconnected
    # component `{6, 7}` 5000 px away linked by an outlier edge `(1, 6)` (must not blow the warp bounding box).
    sheets2 = ["1", "2", "3", "4", "5", "6", "7"]
    true2 = {
        "1": np.array([0.0, 0.0]), "2": np.array([80.0, 0.0]),
        "3": np.array([0.0, 90.0]), "4": np.array([80.0, 90.0]), "5": np.array([160.0, 90.0]),
        "6": np.array([5000.0, 5000.0]), "7": np.array([5080.0, 5000.0]),
    }
    rs2 = {s: (1.05, 0.0) if s in {"1", "2"} else (1.0, 0.0) for s in sheets2}
    res2 = {}
    for a, b, shift_err in [
        ("1", "2", np.zeros(2)), ("3", "4", np.zeros(2)), ("4", "5", np.zeros(2)), ("6", "7", np.zeros(2)),
        ("1", "3", np.array([0.0, -50.0])), ("2", "4", np.zeros(2)), ("1", "4", np.zeros(2)), ("1", "6", np.zeros(2)),
    ]:
        # local shift in A's coords = (t_b - t_a) / r_a
        d_local = (true2[b] - true2[a]) / rs2[a][0]
        pks = [(d_local + shift_err / rs2[a][0], 0.45)]
        if np.hypot(*shift_err) > 0:
            pks.append((d_local, 0.30))
        res2[(a, b)] = make_res(pks)
    # Place small={1, 2} 50 px higher (as bridged by bogus 1-3) while big={3, 4, 5} stays at true2
    world2 = {s: (rs2[s][0], 0.0, true2[s] + (np.array([0.0, 50.0]) if s in {"1", "2"} else np.zeros(2))) for s in sheets2}
    world2 = {s: (v[0], v[1], v[2] - world2["1"][2]) for s, v in world2.items()}
    w2 = {k: (0.99 if k in {("1", "2"), ("3", "4"), ("4", "5"), ("6", "7"), ("1", "3")} else 0.05) for k in res2}
    out2, moved2, rep2 = mixture._consensus_cuts(
        sheets2, list(res2), world2, w2, res2, {k: 1e-3 for k in res2}, rs2, blur_sigma=3.0,
    )
    assert set(moved2) == {"1", "2"} and ("2", "4") in rep2 and ("1", "4") in rep2
    assert np.allclose(out2["1"][2], [0.0, 0.0], atol=1e-6)
    for s in ("1", "2", "3", "4", "5"):
        assert np.hypot(*(out2[s][2] - true2[s])) < 2.0, f"sheet {s} displaced: {out2[s][2]} vs {true2[s]}"


def test_working_scales_distinguishes_wide_margins_from_mixed_dpi(monkeypatch):
    """`working_scales` keeps a same-DPI sheet with >20% wider photo margins at `d_base` (1948 analogue), while
    scaling a genuine mixed-DPI scan where both page height and street width diverge >20% (1921 sheet 12 analogue)."""
    monkeypatch.setattr(run_year, "quarter", lambda sid: 0)

    # Case 1: wide-margin sheet "4" is 40% taller but has the same 24 px street width -> all sheets stay at d_base
    shapes_margin = {"1": (600, 500), "2": (600, 500), "3": (600, 500), "4": (840, 500)}
    monkeypatch.setattr(run_year.place_inputs, "frame_cut", lambda series, s: np.ones(shapes_margin[s], dtype=bool))
    monkeypatch.setattr(run_year, "widths", lambda series, ss: {s: np.full(10, 24.0) for s in ss})
    d_base, ds, med = run_year.working_scales("1948", ["1", "2", "3", "4"])
    assert d_base == 8 and med == pytest.approx(24.0)
    assert ds == {"1": 8, "2": 8, "3": 8, "4": 8}

    # Case 2: mixed-DPI sheet "4" has BOTH 1.6x height AND 1.6x street width -> d_4 scaled by 1.6x
    shapes_dpi = {"1": (600, 500), "2": (600, 500), "3": (600, 500), "4": (960, 800)}
    widths_dpi = {s: np.full(10, 38.4 if s == "4" else 24.0) for s in shapes_dpi}
    monkeypatch.setattr(run_year.place_inputs, "frame_cut", lambda series, s: np.ones(shapes_dpi[s], dtype=bool))
    monkeypatch.setattr(run_year, "widths", lambda series, ss: widths_dpi)
    d_base2, ds2, med2 = run_year.working_scales("1921", ["1", "2", "3", "4"])
    assert d_base2 == 8 and med2 == pytest.approx(24.0)
    assert ds2 == {"1": 8, "2": 8, "3": 8, "4": 13}

    # Case 3: an empty-crossing sparse/water sheet ("5") must not poison w_med with NaN and disable the width guard
    shapes_sparse = {"1": (600, 500), "2": (600, 500), "3": (600, 500), "4": (840, 500), "5": (600, 500)}
    widths_sparse = {s: (np.array([], dtype=float) if s == "5" else np.full(10, 24.0)) for s in shapes_sparse}
    monkeypatch.setattr(run_year.place_inputs, "frame_cut", lambda series, s: np.ones(shapes_sparse[s], dtype=bool))
    monkeypatch.setattr(run_year, "widths", lambda series, ss: widths_sparse)
    d_base3, ds3, med3 = run_year.working_scales("1948", ["1", "2", "3", "4", "5"])
    assert d_base3 == 8 and med3 == pytest.approx(24.0)
    assert ds3 == {"1": 8, "2": 8, "3": 8, "4": 8, "5": 8}


def test_consensus_2d_sbr_excess_beats_high_background_periodic_alias():
    """`_consensus_2d` weights maps by dimensionless SBR excess `(score - mean) / mean` so a high-SBR low-amplitude
    diagonal seam (e.g. 1929/1935 Market St 1-8) outweighs a high-background periodic alias on a denser grid seam."""
    sheets = ["1", "2", "3", "4", "5"]
    true_t = {
        "1": np.array([0.0, 0.0]),
        "2": np.array([-100.0, 0.0]),
        "3": np.array([-100.0, 100.0]),
        "4": np.array([0.0, 100.0]),
        "5": np.array([0.0, 80.0]),
    }
    rs = {s: (1.0, 0.0) for s in sheets}
    cb = np.array([25.0, 25.0])
    off = np.array([200.0, 200.0])
    o = np.zeros(2)

    def make_res(peaks, bg):
        mp = _make_score_map(400, 400, off, o, peaks, bg=bg, sigma=1.0)
        pks = [{"sim": (1.0, 0.0, t.copy()), "score": sc, "centre": t + cb} for t, sc in peaks]
        return {"ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 400 * 400, "peaks": pks, "map": mp}

    # Edge (1, 2): dense grid with high background 0.010 -> bogus alias at +60 px has raw excess 0.060 (SBR 6.0)
    # vs true peak raw excess 0.030 (SBR 3.0).
    # Edge (1, 5): diagonal seam with low background 0.001 -> true peak has raw excess 0.014 (SBR 14.0).
    # Raw excess would pick bogus (0.060 > 0.030 + 0.014 = 0.044); SBR excess picks true (3.0 + 14.0 = 17.0 > 6.0).
    res = {
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.10)], bg=0.002),
        ("3", "4"): make_res([(true_t["4"] - true_t["3"], 0.10)], bg=0.002),
        ("4", "5"): make_res([(true_t["5"] - true_t["4"], 0.10)], bg=0.002),
        ("2", "5"): make_res([(true_t["5"] - true_t["2"], 0.10)], bg=0.002),
        ("1", "2"): make_res([
            (true_t["2"] - true_t["1"] + np.array([60.0, 0.0]), 0.070),
            (true_t["2"] - true_t["1"], 0.040),
        ], bg=0.010),
        ("1", "5"): make_res([(true_t["5"] - true_t["1"], 0.015)], bg=0.001),
    }
    keys = list(res)
    mean_s = {k: float(res[k]["map"]["score"].mean()) for k in keys}
    # Start sheet "1" displaced at the bogus alias (-60, 0) while core {2,3,4,5} sits at true_t
    world0 = {s: (1.0, 0.0, (np.array([-60.0, 0.0]) if s == "1" else true_t[s].copy())) for s in sheets}
    w0 = {k: (0.05 if k == ("1", "5") else 0.99) for k in keys}
    out, moved = mixture._consensus_2d(sheets, keys, world0, w0, res, mean_s, rs, blur_sigma=2.0)
    assert "1" in moved
    assert np.allclose(out["1"][2], [0.0, 0.0], atol=1e-6)
    for s in sheets:
        assert np.hypot(*(out[s][2] - true_t[s])) < 2.0, f"sheet {s} displaced: {out[s][2]} vs {true_t[s]}"


def test_irls_log_scales_turn_from_c2_and_all_scale_stages():
    """Tests `_irls_log_scales` (robustness + disconnected guard), `_turn_from_c2` rotation re-slicing, Stage 1
    global 2-D scale+rotation solve (`lines`), Stage 2 single-sheet outlier detection (`frontier`), and Stage 2b
    balanced 50/50 connected-cluster detection (`frontier`, verifying cut-relative gauge and `0->0` edge handling)."""
    # 1. `_irls_log_scales` on a 5-sheet graph with two scale clusters + 1 gross outlier edge
    g = ["1", "2", "3", "4", "5"]
    true_r = {"1": 1.0, "2": 1.0, "3": 1.0, "4": 1.12, "5": 1.12}
    edges_irls = [("1", "2", "E", "W"), ("2", "3", "E", "W"), ("1", "4", "S", "N"),
                  ("2", "4", "S", "N"), ("2", "5", "S", "N"), ("3", "5", "S", "N"), ("4", "5", "E", "W")]
    meas_irls = {}
    for a, b, _, _ in edges_irls:
        dlr = math.log(true_r[b] / true_r[a])
        if (a, b) == ("2", "4"):
            dlr = -0.35  # gross outlier
        meas_irls[(a, b)] = (0.0, 1.0, {"dlr_2d": dlr, "h_2d": 0.6, "pad_k": 32})
    got_r = run_nosweep._irls_log_scales(g, edges_irls, meas_irls)
    assert got_r is not None
    for s in g:
        assert got_r[s] == pytest.approx(true_r[s], rel=0.015)

    # Disconnected `pad_k > 0` subgraph must return None rather than minimum-norm artifact offsets
    meas_disc = {
        k: (0.0, 1.0, {"dlr_2d": 0.0, "h_2d": 0.6, "pad_k": (32 if k in {("1", "2"), ("4", "5")} else 0)})
        for k in meas_irls
    }
    assert run_nosweep._irls_log_scales(g, edges_irls, meas_disc) is None

    # 2. `_turn_from_c2` + Stage 1 global 2-D scale & rotation solve on a rotated, multi-sheet-scaled `lines` graph
    world = _grid_image(260, 360, xs=[20, 48, 82, 114, 148, 178, 212, 246, 280, 318],
                        ys=[20, 52, 88, 126, 162, 198, 234], width=3)
    a = world[:, :220].copy()
    b_raw = world[:, 120:340].copy()
    # Scale B by 1.12x and turn by -5 deg ccw => B-to-A has scale 1/1.12 and turn +5 deg ccw (th = -5 deg)
    b_zoom, mb_zoom, _ = join.warp(b_raw, np.ones_like(b_raw), 1.12, math.radians(5.0))
    b_zoom = (b_zoom > 0.3).astype(np.float32)
    mb_zoom = (mb_zoom > 0.5).astype(np.float32)
    ma = np.ones_like(a)
    th_ab, r_ab, info_ab = join.sheet_turn(a, ma, 0.0, b_zoom, mb_zoom, 0.0, "E", "W")
    assert "C2" in info_ab
    got_c2 = run_nosweep._turn_from_c2(info_ab, 1.0 / 1.12)
    assert got_c2 is not None
    th_c2, h_c2, curve_c2 = got_c2
    assert abs(-math.degrees(th_c2) - 5.0) < 1.2 and h_c2 > 0.3 and curve_c2.ndim == 1

    class _SyncEx:
        def map(self, fn, iterable):
            return [fn(x) for x in iterable]

    # 4-sheet `lines` graph: {A, D} at 1.0x / 0 deg, {B, C} at 1.12x / +5 deg (exercises Stage 1 + extra_jobs)
    c_raw = world[:, 140:360].copy()
    c_zoom, mc_zoom, _ = join.warp(c_raw, np.ones_like(c_raw), 1.12, math.radians(5.0))
    c_zoom = (c_zoom > 0.3).astype(np.float32)
    mc_zoom = (mc_zoom > 0.5).astype(np.float32)
    d_img = world[:, :220].copy()
    md = np.ones_like(d_img)
    pics_s1 = {"A": (a, ma, 0), "B": (b_zoom, mb_zoom, 0), "C": (c_zoom, mc_zoom, 0), "D": (d_img, md, 0)}
    edges_s1 = [("A", "B", "E", "W"), ("B", "C", "E", "W"), ("C", "D", "W", "E"), ("A", "D", "E", "W")]
    meas_s1, res_s1 = {}, {}
    for u, v, su, sv in edges_s1:
        pu, mu, _ = pics_s1[u]
        pv, mv, _ = pics_s1[v]
        th_uv, r_uv, inf_uv = join.sheet_turn(pu, mu, 0.0, pv, mv, 0.0, su, sv)
        inf_uv["curve"] = np.asarray(inf_uv.pop("C")[0], dtype=np.float32)
        meas_s1[(u, v)] = (th_uv, r_uv, inf_uv)
        res_s1[(u, v)] = dict(
            join.pair_at(pu, mu, pv, mv, su, 3, th_uv, 1.0, 0.0, ev="lines", keep_map=True),
            ev="lines", score_scale=1.0,
        )
    rs_s1 = {s: (1.0, 0.0) for s in pics_s1}
    upd_s1 = run_nosweep.resolve_sheet_scales(
        edges_s1, ["A", "B", "C", "D"], rs_s1, meas_s1, "lines", pics_s1, {},
        {s: 0.0 for s in pics_s1}, res_s1, {}, _SyncEx(), {s: s for s in pics_s1},
    )
    assert {"B", "C"}.issubset(upd_s1)
    assert rs_s1["A"][0] == pytest.approx(1.0) and rs_s1["D"][0] == pytest.approx(1.0, rel=0.03)
    assert rs_s1["B"][0] == pytest.approx(1.0 / 1.12, rel=0.03)
    assert rs_s1["C"][0] == pytest.approx(1.0 / 1.12, rel=0.03)
    assert abs(-math.degrees(rs_s1["B"][1]) - 5.0) < 1.5
    assert all("C2" not in info for _, _, info in meas_s1.values())

    # 3. Stage 2 greedy single-sheet outlier on `frontier` + Stage 2b balanced 50/50 cluster (3 vs 3) with a 0->0 cut edge
    w_big = _grid_image(300, 360, xs=[20, 48, 82, 114, 150, 180, 212, 248, 284, 322],
                        ys=[20, 52, 88, 124, 150, 182, 218, 254], width=3)
    top_l = np.zeros((170, 200), np.float32)
    top_l[:152, :182] = w_big[:152, :182]
    top_r = np.zeros((170, 200), np.float32)
    top_r[:152, 18:198] = w_big[:152, 178:358]
    bot_l = np.zeros((170, 200), np.float32)
    bot_l[18:168, :182] = w_big[148:298, :182]
    bot_r = np.zeros((170, 200), np.float32)
    bot_r[18:168, 18:198] = w_big[148:298, 178:358]
    m0 = np.ones((170, 200), np.float32)

    def _zoom(img, z):
        w, m, _ = join.warp(img, np.ones_like(img), z, 0.0)
        return (w > 0.3).astype(np.float32), (m > 0.5).astype(np.float32)

    # 3a. Stage 2 single-sheet `frontier` test: sheet "2" zoomed 1.15x (working scale 1/1.15 = 0.870)
    p2_s, m2_s = _zoom(top_r, 1.15)
    pics_f2 = {"1": (top_l, m0, 0), "2": (p2_s, m2_s, 0), "3": (bot_r, m0, 0)}
    fpics_f2 = {s: join.frontier_pics(p, m, 3) for s, (p, m, _) in pics_f2.items()}
    edges_f2 = [("1", "2", "E", "W"), ("2", "3", "S", "N")]
    meas_f2, res_f2 = {}, {}
    for u, v, su, sv in edges_f2:
        pu, mu, _ = pics_f2[u]
        pv, mv, _ = pics_f2[v]
        th_uv, r_uv, inf_uv = join.sheet_turn(pu, mu, 0.0, pv, mv, 0.0, su, sv)
        meas_f2[(u, v)] = (th_uv, r_uv, inf_uv)
        res_f2[(u, v)] = dict(
            join.pair_at(fpics_f2[u][su], mu, fpics_f2[v][sv], mv, su, 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True),
            ev="frontier", score_scale=1.0,
        )
    rs_f2 = {s: (1.0, 0.0) for s in pics_f2}
    upd_f2 = run_nosweep.resolve_sheet_scales(
        edges_f2, ["1", "2", "3"], rs_f2, meas_f2, "frontier", pics_f2, fpics_f2,
        {s: 0.0 for s in pics_f2}, res_f2, {}, _SyncEx(), {s: s for s in pics_f2},
    )
    assert upd_f2 == ["2"]
    assert rs_f2["2"][0] == pytest.approx(1.0 / 1.15, rel=0.04)
    assert rs_f2["1"][0] == pytest.approx(1.0) and rs_f2["3"][0] == pytest.approx(1.0)

    # 3b. Stage 2b balanced 50/50 split (3 sheets {1,2,3} zoomed 1.15x vs 3 sheets {4,5,6} at 1.0x),
    # PLUS a 0->0 failed cut edge (3, 6) so both the cut-relative gauge and `sc0 == sc1 == 0` guard are exercised.
    p1, m1 = _zoom(top_l, 1.15)
    p2, m2 = _zoom(top_r, 1.15)
    blank = np.zeros((170, 200), np.float32)
    pics_c = {
        "1": (p1, m1, 0), "2": (p2, m2, 0), "3": (p2, m2, 0),
        "4": (bot_l, m0, 0), "5": (bot_r, m0, 0), "6": (blank, m0, 0),
    }
    fpics_c = {s: join.frontier_pics(p, m, 3) for s, (p, m, _) in pics_c.items()}
    # 4 cut edges: (1,4), (2,5), (3,5) improve strongly; (3,6) is 0->0 (blank sheet)
    edges_c = [
        ("1", "2", "E", "W"), ("2", "3", "E", "W"),
        ("4", "5", "E", "W"), ("5", "6", "E", "W"),
        ("1", "4", "S", "N"), ("2", "5", "S", "N"), ("3", "5", "S", "N"), ("3", "6", "S", "N"),
    ]
    rs_c = {s: (1.0, 0.0) for s in pics_c}
    meas_c, res_c, fail_c = {}, {}, {}
    for u, v, su, sv in edges_c:
        pu, mu, _ = pics_c[u]
        pv, mv, _ = pics_c[v]
        th_uv, r_uv, inf_uv = join.sheet_turn(pu, mu, 0.0, pv, mv, 0.0, su, sv)
        inf_uv["scale_profile"] = None  # exercise Stage 2b directly
        inf_uv["pad_k"] = 32
        ru_t = 1.0 / 1.15 if u in {"1", "2", "3"} else 1.0
        rv_t = 1.0 / 1.15 if v in {"1", "2", "3"} else 1.0
        inf_uv["dlr_2d"] = math.log(rv_t / ru_t)
        inf_uv["h_2d"] = 0.7
        meas_c[(u, v)] = (th_uv, r_uv, inf_uv)
        r_uv_map = dict(
            join.pair_at(fpics_c[u][su], mu, fpics_c[v][sv], mv, su, 3, 0.0, 1.0, 0.0, ev="frontier", keep_map=True),
            ev="frontier", score_scale=1.0,
        )
        if r_uv_map["peaks"]:
            res_c[(u, v)] = r_uv_map
        else:
            fail_c[(u, v)] = "empty"

    upd_c = run_nosweep.resolve_sheet_scales(
        edges_c, ["1", "2", "3", "4", "5", "6"], rs_c, meas_c, "frontier", pics_c, fpics_c,
        {s: 0.0 for s in pics_c}, res_c, fail_c, _SyncEx(), {s: s for s in pics_c},
    )
    assert set(upd_c) == {"1", "2", "3"}
    assert rs_c["1"][0] == pytest.approx(1.0)
    assert rs_c["2"][0] == pytest.approx(1.0, rel=0.02) and rs_c["3"][0] == pytest.approx(1.0, rel=0.02)
    for s in ("4", "5"):
        assert rs_c[s][0] == pytest.approx(1.15, rel=0.04)
    assert all("C2" not in info for _, _, info in meas_c.values())


# ---------------------------------------------------------------- today.npz coarse prior (`anchor.py`) tests

def _synthetic_city_crossings(rng: np.random.Generator) -> np.ndarray:
    """Synthetic SF-extent street crossing cloud (EPSG:2227 ft, y up) with dense Downtown and irregular east-side grid."""
    pts = []
    # Dense Downtown cluster (northwest/northeast quadrant)
    for x in np.cumsum([5982000.0] + list(rng.uniform(220.0, 380.0, 42))):
        for y in np.cumsum([2105000.0] + list(rng.uniform(240.0, 420.0, 35))):
            pts.append((x + rng.normal(0, 12), y + rng.normal(0, 12)))
    # East-side Bayview cluster near x ~ 6021000 (tests wrap_x unwrapping past Nx // 2!)
    xs_east = np.cumsum([6013000.0] + list(rng.uniform(280.0, 520.0, 22)))
    ys_east = np.cumsum([2087000.0] + list(rng.uniform(260.0, 480.0, 26)))
    for x in xs_east:
        for y in ys_east:
            pts.append((x + rng.normal(0, 15), y + rng.normal(0, 15)))
    # Southwest cluster
    xs_sw = np.cumsum([5984000.0] + list(rng.uniform(260.0, 480.0, 32)))
    ys_sw = np.cumsum([2088000.0] + list(rng.uniform(260.0, 460.0, 26)))
    for x in xs_sw:
        for y in ys_sw:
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
    """Extract crossings inside `box_ft = (x0, x1, y0, y1)` (y-down ft) and invert into a north-up page."""
    x0, x1, y0, y1 = box_ft
    m = (t_xy_down[:, 0] >= x0) & (t_xy_down[:, 0] <= x1) & (t_xy_down[:, 1] >= y0) & (t_xy_down[:, 1] <= y1)
    pts = t_xy_down[m] + rng.normal(0.0, noise_ft, size=(int(m.sum()), 2))
    cen_ft = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0], dtype=np.float64)
    c0 = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)
    ang = math.radians(ang_deg)
    R = join.rot(ang)
    # Forward: q = s * R @ (p - c0) + cen_ft  =>  p = (1/s) * R.T @ (q - cen_ft) + c0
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


def test_anchor_city_index_east_side_unwrapping_and_icp_dedupe():
    """`CityIndex` + `search_sheet` recovers a far-east sheet (past `Nx // 2` FFT wrap, with 25% spurious crossings)
    at the true scale/angle without a wrong-scale FFT peak blocking ICP refinement."""
    rng = np.random.default_rng(101)
    xy_up = _synthetic_city_crossings(rng)
    idx = anchor.CityIndex.from_points(xy_up)

    shape = (4000, 3000)
    c0 = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)
    cr, M_true = _cut_sheet_from_city(
        idx.t_xy, (6015000.0, 6022000.0, -2098000.0, -2089000.0),
        scale=3.95, ang_deg=2.5, shape=shape, rng=rng, noise_ft=8.0, extra_n=50,
    )
    cs = anchor.search_sheet(
        idx, cr, c0, s_center=3.80, ang_center_deg=0.0,
        scale_mults=np.linspace(0.84, 1.20, 8), ang_offsets_deg=(-4.0, 0.0, 4.0),
    )
    assert cs, "east-side sheet should be found"
    _, anc, _ = cs[0]
    assert anc.hit80 >= 0.65
    assert anc.med_ft < 25.0
    assert abs(anc.scale - 3.95) / 3.95 < 0.015
    assert abs(math.degrees(anc.angle_rad) - 2.5) < 0.6
    true_cen = c0 @ M_true[:2, :2].T + M_true[:2, 2]
    assert float(np.hypot(*(anc.centre_ft - true_cen))) < 35.0


def test_anchor_group_diagonal_zoom_sparse_fallback_and_gauge():
    """`_anchor_group` + `anchor_rs` propagate across orthogonal, photocopy-zoomed (1.12x), and diagonal (+48 deg)
    sheets, leave an ultra-sparse sheet unanchored with clean `rs_rot` fallback, and normalize `rs[g[0]] == (1, 0)`."""
    rng = np.random.default_rng(202)
    xy_up = _synthetic_city_crossings(rng)
    idx = anchor.CityIndex.from_points(xy_up)

    shape = (3600, 3000)
    c0 = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)
    specs = {
        "1": ((5985000.0, 5994000.0, -2118000.0, -2107000.0), 3.60, -2.0),
        "2": ((5993000.0, 6002000.0, -2118000.0, -2107000.0), 3.60 * 1.12, -1.5),  # 1.12x photocopy zoom
        "3": ((5993000.0, 6002000.0, -2108000.0, -2097000.0), 3.60, 48.0),          # diagonal section
    }
    cr_by, c0_by, span_by = {}, {}, {}
    for sh, (box, sc, ang_d) in specs.items():
        cr, _ = _cut_sheet_from_city(idx.t_xy, box, sc, ang_d, shape, rng)
        cr_by[sh] = cr
        c0_by[sh] = c0
        span_by[sh] = max(float(np.max(np.ptp(cr, axis=0))), 0.5 * max(shape))
    # Ultra-sparse sheet "4" (< MIN_CROSSINGS): must stay unanchored and inherit scale/rot in `anchor_rs`
    cr_by["4"] = np.zeros((5, 2), dtype=np.float64)
    c0_by["4"] = c0
    span_by["4"] = float(max(shape))

    edges = [("1", "2", "E", "W"), ("2", "3", "S", "N"), ("1", "4", "S", "N")]
    rs_rot = {
        "1": (1.0, 0.0),
        "2": (1.0, math.radians(0.5)),
        "3": (1.0, math.radians(50.0)),
        "4": (1.0, math.radians(1.0)),
    }
    ds = {s: 8 for s in ("1", "2", "3", "4")}
    anchors = anchor._anchor_group(
        ["1", "2", "3", "4"], edges, cr_by, c0_by, span_by,
        d_base=8, ds=ds, med_w=22.5, rs_rot=rs_rot, index=idx,
    )
    assert set(anchors) == {"1", "2", "3"}
    assert abs(anchors["2"].scale / anchors["1"].scale - 1.12) < 0.02
    assert abs(math.degrees(anchors["3"].angle_rad) - 48.0) < 1.0

    rs_out = anchor.anchor_rs(["1", "2", "3", "4"], anchors, rs_rot, d_base=8, ds=ds)
    assert rs_out["1"] == (1.0, 0.0)
    assert abs(rs_out["2"][0] - 1.12) < 0.02
    assert abs(math.degrees(rs_out["3"][1]) - 50.0) < 1.0
    # Unanchored sheet "4" inherits ~median scale and Step-1 relative rotation (+1 deg)
    assert abs(math.degrees(rs_out["4"][1]) - 1.0) < 1.0


def test_pair_prior_mixed_dpi_and_window_breaks_periodic_alias():
    """`pair_prior` computes exact mixed-DPI working-px translation, and `window_pair_res` strips a stronger
    1-block periodic alias outside the window while preserving `bg_full` and exact local `agree`."""
    # Two anchored sheets with mixed working pixel sizes d_a=6, d_b=10
    M_a = np.eye(3, dtype=np.float64)
    M_a[:2, :2] = 4.0 * np.eye(2)
    M_b = np.eye(3, dtype=np.float64)
    # Page transform M_ba: x_a = 0.6 * x_b + (600, 120)
    M_b[:2, :2] = 4.0 * 0.6 * np.eye(2)
    M_b[:2, 2] = 4.0 * np.array([600.0, 120.0])
    ancs = {
        "a": anchor.SheetAnchor(M=M_a, scale=4.0, angle_rad=0.0, centre_ft=np.zeros(2), med_ft=25.0, hit80=0.9, n_in=400),
        "b": anchor.SheetAnchor(M=M_b, scale=2.4, angle_rad=0.0, centre_ft=np.zeros(2), med_ft=30.0, hit80=0.9, n_in=400),
    }
    got = anchor.pair_prior(ancs, "a", "b", d_a=6, d_b=10)
    assert got is not None
    t_prior, rad_wpx = got
    # Working pixel (0, 0) of B -> page (4.5, 4.5) -> A page (602.7, 122.7) -> A working ((602.7-2.5)/6, (122.7-2.5)/6)
    assert t_prior == pytest.approx([600.2 / 6.0, 120.2 / 6.0], abs=1e-6)
    assert rad_wpx >= 12.0

    # Synthetic score map: bogus periodic peak at (145, 20) with score 0.80, true peak at (100, 20) with score 0.72
    off = np.array([50.0, 50.0])
    o = np.zeros(2)
    mp = _make_score_map(120, 240, off, o, [(np.array([145.0, 20.0]), 0.80), (np.array([100.0, 20.0]), 0.72)],
                         bg=0.01, sigma=1.2)
    agree_map = np.full(mp["score"].shape, 0.10, dtype=np.float32)
    agree_map[70, 150] = 0.62  # at t = (100, 20) -> iy=70, ix=150
    mp["agree"] = agree_map
    res = {
        "ratio": 1.0, "turn": 0.0, "cb": np.array([25.0, 25.0]), "allowed_n": mp["score"].size,
        "peaks": [{"sim": (1.0, 0.0, np.array([145.0, 20.0])), "score": 0.80, "agree": 0.15, "N": 100.0,
                   "centre": np.array([170.0, 45.0])}],
        "map": mp,
    }
    rw = anchor.window_pair_res(res, np.array([101.0, 20.0]), rad_wpx=15.0, peak_r=3)
    assert rw["peaks"]
    assert np.hypot(*(rw["peaks"][0]["sim"][2] - np.array([100.0, 20.0]))) < 0.6
    assert rw["peaks"][0]["agree"] == pytest.approx(0.62, abs=1e-5)
    assert rw["bg_full"] > 0.009
    assert "agree" not in rw["map"]


def test_select_anchored_evidence_gates_lines_by_agreement_and_balances_hybrid():
    """`_select_anchored_evidence` picks `lines` for genuinely overlapping pairs (`agree >= 0.25`, `sl > sf`),
    rejects spurious `lines` peaks on abutting/open-water seams (`agree < 0.25`), keeps unanchored edges on the
    series majority evidence, and scales minority-evidence maps to the majority background."""
    off = np.array([100.0, 100.0])
    o = np.zeros(2)
    t0 = np.array([10.0, 0.0])

    def _mk(peak_sc, bg, agree_val):
        mp = _make_score_map(200, 200, off, o, [(t0, peak_sc)], bg=bg, sigma=1.0)
        mp["agree"] = np.full(mp["score"].shape, agree_val, dtype=np.float32)
        return {
            "ratio": 1.0, "turn": 0.0, "cb": np.zeros(2), "allowed_n": mp["score"].size,
            "peaks": [{"sim": (1.0, 0.0, t0.copy()), "score": peak_sc, "agree": agree_val, "N": 50.0, "centre": t0.copy()}],
            "map": mp,
        }

    # (0,1): truly overlapping (SBR_l=40, agree_l=0.55 vs SBR_f=12) -> lines
    # (1,2): abutting seam where lines has bogus higher SBR (25 vs 18) but low agree_l=0.08 -> MUST pick frontier!
    # (2,3) & (3,6): abutting / open-water seams -> frontier (giving a 3-vs-2 frontier majority)
    # (3,4): narrow-strip overlapping seam (`1980-1990-su` p02-p03 analogue: SBR_l=40, agree_l=0.20, SBR_f=1.0 < 5) -> lines!
    # (4,5): unanchored edge in frontier-majority series where unwindowed lines has high bogus SBR -> MUST pick frontier!
    res_l = {
        ("0", "1"): _mk(0.08, 0.002, 0.55),
        ("1", "2"): _mk(0.05, 0.002, 0.08),
        ("2", "3"): _mk(0.02, 0.002, 0.02),
        ("3", "6"): _mk(0.02, 0.002, 0.05),
        ("3", "4"): _mk(0.08, 0.002, 0.20),
        ("4", "5"): _mk(0.10, 0.002, 0.45),
    }
    res_f = {
        ("0", "1"): _mk(0.12, 0.010, 0.30),
        ("1", "2"): _mk(0.18, 0.010, 0.50),
        ("2", "3"): _mk(0.10, 0.010, 0.35),
        ("3", "6"): _mk(0.16, 0.010, 0.48),
        ("3", "4"): _mk(0.01, 0.010, 0.01),
        ("4", "5"): _mk(0.15, 0.010, 0.45),
    }
    priors = {
        ("0", "1"): (t0, 15.0), ("1", "2"): (t0, 15.0), ("2", "3"): (t0, 15.0),
        ("3", "6"): (t0, 15.0), ("3", "4"): (t0, 15.0),
    }
    lab = {s: s for s in ("0", "1", "2", "3", "4", "5", "6")}
    ev, picked, failed = run_nosweep._select_anchored_evidence(res_l, {}, res_f, {}, priors, lab)
    assert ev == "hybrid" and not failed
    assert picked[("0", "1")]["ev"] == "lines"
    assert picked[("1", "2")]["ev"] == "frontier"
    assert picked[("2", "3")]["ev"] == "frontier"
    assert picked[("3", "6")]["ev"] == "frontier"
    assert picked[("3", "4")]["ev"] == "lines"
    assert picked[("4", "5")]["ev"] == "frontier"
    # Minority `lines` edges should be scaled up ~5x to match `frontier`'s bg_full (~0.010 vs ~0.002)
    assert picked[("0", "1")]["score_scale"] > 3.0
    assert picked[("0", "1")]["bg_full"] == pytest.approx(picked[("1", "2")]["bg_full"], rel=0.15)


def test_anchor_inlier_gate_compass_guard_and_retry_on_new_neighbour():
    """`_anchor_group` accepts a sheet with >50% unmatched historic paper streets when inliers are tight (`inlier_med_ft
    <= 45 ft`, `hit80 >= 0.40`), rejects wrong-side jumps via neighbour-frame compass half-planes (even after ICP), and
    retries a previously skipped sheet once more of its neighbours anchor."""
    rng = np.random.default_rng(303)
    xy_up = _synthetic_city_crossings(rng)
    idx = anchor.CityIndex.from_points(xy_up)

    shape = (3600, 3000)
    c0 = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)
    # Sheet "1" (dense northwest seed) and Sheet "2" (SW cluster south of "1" with ~53% unmatched paper streets so
    # overall med_ft is ~85-100 ft while true inliers match within ~10-20 ft).
    cr1, _ = _cut_sheet_from_city(idx.t_xy, (5985000.0, 5995000.0, -2118000.0, -2105000.0), 3.60, 0.0, shape, rng)
    cr2_base, M2 = _cut_sheet_from_city(
        idx.t_xy, (5985000.0, 5995000.0, -2098000.0, -2088000.0), 3.60, 1.0, shape, rng, noise_ft=8.0,
    )
    # Add ~1.15x paper-street crossings at exact distance [90, 102] ft from every modern crossing so hit80 ~ 0.46 and
    # overall med_ft is ~90-100 ft (above 85 ft, below MAX_MED_FT=105) while true inliers match within ~10-20 ft.
    cand_ft = np.column_stack([
        rng.uniform(5985000.0, 5995000.0, 60000),
        rng.uniform(-2098000.0, -2088000.0, 60000),
    ])
    d_cand, _ = idx.tree.query(cand_ft)
    mid_ft = cand_ft[(d_cand >= 90.0) & (d_cand <= 102.0)][: int(len(cr2_base) * 1.15)]
    assert len(mid_ft) >= int(len(cr2_base) * 1.1)
    cen2_ft = np.array([5990000.0, -2093000.0], dtype=np.float64)
    spurious = ((mid_ft - cen2_ft) @ join.rot(math.radians(1.0))) / 3.60 + c0
    cr2 = np.vstack([cr2_base, spurious])

    # Wrong-side test: claim "2" is NORTH of "1" (wrong compass side!) — compass mask + post-ICP check must reject it
    cr_by = {"1": cr1, "2": cr2}
    c0_by = {"1": c0, "2": c0}
    span_by = {s: max(float(np.max(np.ptp(cr_by[s], axis=0))), 0.5 * max(shape)) for s in cr_by}
    ds = {"1": 8, "2": 8}
    bad_edges = [("1", "2", "N", "S")]
    anc_bad = anchor._anchor_group(
        ["1", "2"], bad_edges, cr_by, c0_by, span_by, d_base=8, ds=ds, med_w=22.5, rs_rot=None, index=idx,
    )
    assert "1" in anc_bad and "2" not in anc_bad, "wrong compass side must reject sheet 2"

    # Right-side test: claim "2" is SOUTH of "1" — paper-street sheet passes MAX_MED_FT + MAX_INLIER_MED_FT
    good_edges = [("1", "2", "S", "N")]
    anc_good = anchor._anchor_group(
        ["1", "2"], good_edges, cr_by, c0_by, span_by, d_base=8, ds=ds, med_w=22.5, rs_rot=None, index=idx,
    )
    assert "2" in anc_good
    assert anc_good["2"].hit80 >= anchor.MIN_HIT80
    assert anc_good["2"].med_ft > 80.0 and anc_good["2"].med_ft <= anchor.MAX_MED_FT
    assert anc_good["2"].inlier_med_ft <= anchor.MAX_INLIER_MED_FT
    true_cen2 = c0 @ M2[:2, :2].T + M2[:2, 2]
    assert float(np.hypot(*(anc_good["2"].centre_ft - true_cen2))) < 60.0

    # Retry-on-new-neighbour test: make "3" denser than "2" (so "3" is visited first when only seed "1" is anchored),
    # fail its initial 1-neighbour attempt, and verify anchoring "2" triggers a retry of "3" with 2 neighbours.
    cr2_sub = cr2_base[::5]
    cr3, _ = _cut_sheet_from_city(idx.t_xy, (5993000.0, 6003000.0, -2118000.0, -2105000.0), 3.60, 0.5, shape, rng)
    assert len(cr3) > len(cr2_sub) >= anchor.MIN_CROSSINGS
    cr_by3 = {"1": cr1, "2": cr2_sub, "3": cr3}
    c0_by3 = {s: c0 for s in cr_by3}
    span_by3 = {s: max(float(np.max(np.ptp(cr_by3[s], axis=0))), 0.5 * max(shape)) for s in cr_by3}
    ds3 = {s: 8 for s in cr_by3}
    edges3 = [("1", "2", "S", "N"), ("1", "3", "E", "W"), ("2", "3", "E", "W")]
    orig_search = anchor.search_sheet
    calls_on_3 = [0]

    def _flaky_first_on_3(index, cr, c0_arg, *args, **kwargs):
        if len(cr) == len(cr3) and np.allclose(cr[:3], cr3[:3]):
            # Only intercept propagation calls (compat_fn is not None), not seed selection
            if kwargs.get("compat_fn") is not None:
                calls_on_3[0] += 1
                if calls_on_3[0] <= 2:  # fail both primary and fallback on 1st neighbour visit
                    return []
        return orig_search(index, cr, c0_arg, *args, **kwargs)

    anchor.search_sheet = _flaky_first_on_3
    try:
        anc3 = anchor._anchor_group(
            ["1", "2", "3"], edges3, cr_by3, c0_by3, span_by3, d_base=8, ds=ds3, med_w=22.5, rs_rot=None, index=idx,
        )
    finally:
        anchor.search_sheet = orig_search
    assert calls_on_3[0] >= 3, "sheet 3 should be retried after sheet 2 anchors"
    assert set(anc3) == {"1", "2", "3"}


def test_anchor_edge_cases_rot_preservation_rim_widening_and_mixture_integration(tmp_path, monkeypatch):
    """Covers review edge cases: `load_city_index` missing/sparse (`None`), `anchor_rs` keeping crisp Step-1 rotations
    within +-2.5 deg while overriding a 45 deg outlier via circular median, `pair_prior` with rotation + centre-anchored
    `(th_ba, r_ba)` and half-anchored `None`, `window_pair_res` rim-shoulder suppression triggering `_window_one` 2x
    widening, empty/no-map windows, and end-to-end `mixture.solve` with windowed hybrid maps."""
    from sfzmaps import config

    # (a) Missing or <10-point `today.npz` returns None / {}
    assert anchor.load_city_index(tmp_path / "does-not-exist.npz") is None
    tiny_npz = tmp_path / "tiny.npz"
    np.savez(tiny_npz, xy=np.zeros((5, 2), dtype=np.float64))
    assert anchor.load_city_index(tiny_npz) is None
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert anchor.anchor_series("1980", ["1", "2"], [("1", "2", "E", "W")], 6, {"1": 6, "2": 6}, 18.0) == {}

    # (b) `anchor_rs` keeps Step-1 rotation within +-2.5 deg (ignoring 0.7 deg ICP noise), overrides a 45 deg Step-1
    # outlier on sheet "3", and uses circular median so the 45 deg outlier does not bias unanchored sheet "4".
    def _mk_anc(sc, ang_deg, cen=(0.0, 0.0)):
        R = join.rot(math.radians(ang_deg))
        M = np.eye(3, dtype=np.float64)
        M[:2, :2] = sc * R
        M[:2, 2] = np.array(cen, dtype=np.float64) - sc * (R @ np.array([1000.0, 1000.0]))
        return anchor.SheetAnchor(M=M, scale=sc, angle_rad=math.radians(ang_deg),
                                  centre_ft=np.array(cen, dtype=np.float64), med_ft=20.0, hit80=0.85, n_in=300)

    ancs = {
        "1": _mk_anc(4.0, -3.0, (0.0, 0.0)),
        "2": _mk_anc(4.4, -2.3, (8000.0, 0.0)),   # +0.7 deg ICP noise vs Step-1 0.0 deg relative to "1"
        "3": _mk_anc(4.0, 45.0, (8000.0, 8000.0)), # diagonal sheet where Step-1 missed (+0.0 deg)
    }
    rs_rot = {
        "1": (1.0, 0.0),
        "2": (1.0, 0.0),         # crisp Step-1 says 0.0 deg relative to "1"
        "3": (1.0, 0.0),         # Step-1 missed diagonal (+48 deg error)
        "4": (1.0, math.radians(1.0)),  # unanchored sheet
    }
    ds = {s: 8 for s in ("1", "2", "3", "4")}
    rs_out = anchor.anchor_rs(["1", "2", "3", "4"], ancs, rs_rot, d_base=8, ds=ds)
    assert rs_out["1"] == (1.0, 0.0)
    assert rs_out["2"][0] == pytest.approx(1.10, abs=1e-6)
    assert abs(math.degrees(rs_out["2"][1])) < 1e-6, "must preserve crisp Step-1 0.0 deg instead of +0.7 deg ICP noise"
    # Median of [-3.0, -2.3, +45.0] is -2.3 deg, so outlier "3" gets 45.0 - (-2.3) = 47.3 deg (unaffected by circular mean pull)
    assert abs(math.degrees(rs_out["3"][1]) - 47.3) < 1e-6, "must override Step-1 48 deg outlier with anchored angle"
    assert abs(math.degrees(rs_out["4"][1]) - 1.0) < 1e-6, "circular median must keep unanchored sheet unaffected"

    # (c) `pair_prior` returns None if either sheet is unanchored, and re-centres t_wpx around B's centre when rotated
    assert anchor.pair_prior(ancs, "1", "4", 8, 8) is None
    pr_raw = anchor.pair_prior(ancs, "1", "2", 8, 8)
    pr_rot = anchor.pair_prior(ancs, "1", "2", 8, 8, th_ba=rs_out["2"][1], r_ba=rs_out["2"][0])
    assert pr_raw is not None and pr_rot is not None
    # B's centre in working px (124.5625, 124.5625) must map to the SAME point in A under both transforms
    cb_w = (np.array([1000.0, 1000.0]) - 3.5) / 8.0
    r_raw = ancs["2"].scale / ancs["1"].scale
    th_raw = ancs["2"].angle_rad - ancs["1"].angle_rad
    p_raw = r_raw * (join.rot(th_raw) @ cb_w) + pr_raw[0]
    p_rot = rs_out["2"][0] * (join.rot(rs_out["2"][1]) @ cb_w) + pr_rot[0]
    assert np.allclose(p_raw, p_rot, atol=1e-6)

    # (d) `window_pair_res` suppresses rim-clipped shoulders so `_window_one` widens 2x to capture a true peak at r+2
    off = np.array([100.0, 100.0])
    o = np.zeros(2)
    t_true = np.array([17.0, 0.0])  # sits 17 wpx from t_prior=(0,0): outside rad=14, inside 2*rad=28
    mp_rim = _make_score_map(200, 200, off, o, [(t_true, 0.80)], bg=0.005, sigma=3.5)
    mp_rim["agree"] = np.full(mp_rim["score"].shape, 0.60, dtype=np.float32)
    res_rim = {
        "ratio": 1.0, "turn": 0.0, "cb": np.zeros(2), "allowed_n": mp_rim["score"].size,
        "peaks": [{"sim": (1.0, 0.0, t_true.copy()), "score": 0.80, "agree": 0.60, "N": 50.0, "centre": t_true.copy()}],
        "map": mp_rim,
    }
    rw_tight = anchor.window_pair_res(res_rim, np.array([0.0, 0.0]), rad_wpx=14.0, peak_r=3)
    # The clipped rim shoulder at (+14, 0) has score ~0.55; unmasked peak detection must suppress it, leaving only
    # <= bg background ripples so `_window_one` widens 2x and captures the true peak at (17, 0).
    assert not rw_tight["peaks"] or rw_tight["peaks"][0]["score"] <= 0.01
    rw_wide = run_nosweep._window_one(res_rim, np.array([0.0, 0.0]), rad_wpx=14.0)
    assert rw_wide["peaks"] and np.hypot(*(rw_wide["peaks"][0]["sim"][2] - t_true)) < 0.6

    # Empty window and `map=None` do not crash
    rw_empty = anchor.window_pair_res(res_rim, np.array([9999.0, 9999.0]), rad_wpx=10.0, peak_r=3)
    assert rw_empty["peaks"] == [] and rw_empty["sim"] is None and rw_empty["allowed_n"] == 1
    assert anchor.window_pair_res({"peaks": [], "map": None}, np.zeros(2), 10.0)["peaks"] == []

    # (e) End-to-end `window_pair_res` + `_select_anchored_evidence` -> `mixture.solve` places a 3-sheet loop cleanly
    # and all-empty anchored windows do NOT resurrect failed anchored edges as unwindowed maps.
    def _mk_ev(t_pk, sc, bg, agree_v):
        mp = _make_score_map(240, 240, np.array([120.0, 120.0]), np.zeros(2), [(t_pk, sc)], bg=bg, sigma=1.2)
        mp["agree"] = np.full(mp["score"].shape, agree_v, dtype=np.float32)
        return {
            "ratio": 1.0, "turn": 0.0, "cb": np.array([10.0, 10.0]), "allowed_n": mp["score"].size,
            "peaks": [{"sim": (1.0, 0.0, t_pk.copy()), "score": sc, "agree": agree_v, "N": 50.0, "centre": t_pk + 10.0}],
            "map": mp,
        }

    # All-empty anchored windows stay in `failed` rather than resurrecting unwindowed
    _, pk_fail, fl_fail = run_nosweep._select_anchored_evidence(
        {("1", "2"): _mk_ev(np.array([40.0, 0.0]), 0.5, 0.01, 0.6)}, {},
        {("1", "2"): _mk_ev(np.array([40.0, 0.0]), 0.5, 0.01, 0.6)}, {},
        {("1", "2"): (np.array([-9999.0, -9999.0]), 10.0)}, {"1": "1", "2": "2"},
    )
    assert ("1", "2") not in pk_fail and ("1", "2") in fl_fail

    # Hybrid windowed 3-sheet loop into `mixture.solve`
    t12, t23, t13 = np.array([60.0, 0.0]), np.array([0.0, 50.0]), np.array([60.0, 50.0])
    res_l3 = {
        ("1", "2"): _mk_ev(t12, 0.10, 0.002, 0.60),
        ("2", "3"): _mk_ev(t23, 0.04, 0.002, 0.05),  # low agree -> frontier
        ("1", "3"): _mk_ev(t13, 0.10, 0.002, 0.60),
    }
    res_f3 = {
        ("1", "2"): _mk_ev(t12, 0.12, 0.010, 0.30),
        ("2", "3"): _mk_ev(t23, 0.25, 0.010, 0.55),
        ("1", "3"): _mk_ev(t13, 0.12, 0.010, 0.30),
    }
    priors3 = {("1", "2"): (t12, 15.0), ("2", "3"): (t23, 15.0), ("1", "3"): (t13, 15.0)}
    ev3, picked3, failed3 = run_nosweep._select_anchored_evidence(res_l3, {}, res_f3, {}, priors3, {"1": "1", "2": "2", "3": "3"})
    assert ev3 == "hybrid" and not failed3
    edges3 = [{"a": a, "b": b, "sim": picked3[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in picked3]
    P3 = {"d": 10, "sheets": ["1", "2", "3"], "rs": {s: (1.0, 0.0) for s in ("1", "2", "3")}, "results": picked3}
    world3, w3, *_ = mixture.solve(_DummyYear(edges3), P3, peak_r=3)
    assert np.hypot(*(world3["2"][2] - t12)) < 1.0
    assert np.hypot(*(world3["3"][2] - t13)) < 1.0
    assert all(wv > 0.90 for wv in w3.values())

    # (f) `_prune_contradicted_priors` drops all incident priors for a sheet whose `today.npz` anchor is contradicted
    # by an unmistakable print-to-print `lines` overlap peak (`agree >= 0.50`, `sc1 >= 1.8*sc2`, `>= 3x` window peak),
    # while leaving good edges (where full peak is inside window or periodic/low-agree) untouched.
    t_bad_prior = np.array([-40.0, -40.0])
    t_real_10 = np.array([50.0, 50.0])
    res_l_p = {
        ("9", "10"): _mk_ev(t_real_10, 0.20, 0.002, 0.75),  # strong unique overlap far from t_bad_prior -> contradicted!
        ("9", "11"): _mk_ev(t12, 0.20, 0.002, 0.75),        # agrees with prior -> consistent
        ("10", "11"): _mk_ev(t_real_10, 0.02, 0.002, 0.20), # weak seam touching sheet 10 -> must also be dropped!
    }
    priors_p = {
        ("9", "10"): (t_bad_prior, 12.0),
        ("9", "11"): (t12, 12.0),
        ("10", "11"): (t_bad_prior, 12.0),
    }
    ancs_p = {
        "9": _mk_anc(2.15, -3.0),
        "10": anchor.SheetAnchor(M=np.eye(3), scale=2.43, angle_rad=0.0, centre_ft=np.zeros(2),
                                 med_ft=95.0, hit80=0.45, n_in=200),
        "11": _mk_anc(2.14, 1.0),
    }
    pruned = run_nosweep._prune_contradicted_priors(res_l_p, priors_p, ancs_p, {"9": "9", "10": "10", "11": "11"})
    assert ("9", "11") in pruned
    assert ("9", "10") not in pruned and ("10", "11") not in pruned

    # Degree-1 leaf neighbours A and B must not shield a bad hub X (2 contradicted edges + 1 weak edge to C)
    res_l_hub = {
        ("A", "X"): _mk_ev(t_real_10, 0.20, 0.002, 0.75),
        ("B", "X"): _mk_ev(t_real_10, 0.20, 0.002, 0.75),
        ("X", "C"): _mk_ev(t_real_10, 0.02, 0.002, 0.20),
    }
    priors_hub = {("A", "X"): (t_bad_prior, 12.0), ("B", "X"): (t_bad_prior, 12.0), ("X", "C"): (t_bad_prior, 12.0)}
    ancs_hub = {s: _mk_anc(2.15, 0.0) for s in ("A", "B", "C", "X")}
    pruned_hub = run_nosweep._prune_contradicted_priors(res_l_hub, priors_hub, ancs_hub, {s: s for s in ancs_hub})
    assert pruned_hub == {}, "bad hub X (not leaves A/B) must be dropped, un-windowing (X, C) too"









