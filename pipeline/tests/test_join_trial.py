"""Unit tests for the join-by-neighbours trial (Step 1-4 core algorithms).

Pure synthetic tests (no data/ files required) covering the failure modes audited and fixed on PR #85:
- Step 1: unit working scale, diagonal turn recovery inside TURN_MAX_DEG, 1-D curve consensus on multi-peak aliases;
- Step 2: frontier extraction & normalized FFT matching on abutting sheets, lines vs frontier auto-detection,
  depth-only weighting (no along-side breadth penalty);
- Step 3: scale-invariant peak-strength priors, outlier rejection for empty seams (1980 8-9), and smoothed 2-D
  excess-score map consensus rescuing degree-2 sheets with periodic/tied peaks (1960 sheet 4, 1929 sheet 9);
- Step 4: per-crossing Gaussian + uniform-disc mixture weighting in `solve_held`, and mixed-DPI `page_matrix`.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

SPIKE_DIR = Path(__file__).resolve().parents[1] / "scripts" / "spikes" / "join-by-neighbours-2026-12-09"
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

import join  # noqa: E402
import mixture  # noqa: E402
import run_nosweep  # noqa: E402
import run_year  # noqa: E402
import s2_year  # noqa: E402

from sfzmaps.place import fingerprint  # noqa: E402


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


def test_solve_turns_curve_consensus_resolves_multi_peak_alias():
    """1-D curve consensus rescues a sheet whose edge's top peak is a +45/+90 deg grid alias (1921 sheet 10,
    1929 sheet 8)."""
    # Degree-3 diagonal sheet 8 (true -54 deg) linked to 1 (0), 7 (-5), 9 (-5):
    # - 1-8 has bogus top peak 0 deg (0.35) and true peak -54 deg (0.24)
    # - 7-8 has bogus 90-deg alias +41 deg (0.35) and true peak -49 deg (0.33)
    # - 8-9 has true peak +49 deg (0.46)
    g = ["1", "7", "8", "9"]
    lab = {s: s for s in g}
    c_17 = _curve_with_peaks([(-5.0, 0.70)])
    c_79 = _curve_with_peaks([(0.0, 0.65)])
    c_18 = _curve_with_peaks([(0.0, 0.35), (-54.0, 0.24)])
    c_78 = _curve_with_peaks([(41.0, 0.35), (-49.0, 0.33)])
    c_89 = _curve_with_peaks([(49.0, 0.46), (0.0, 0.20)])
    meas = {
        ("1", "7"): (-math.radians(-5.0), 0.70, c_17),
        ("7", "9"): (-math.radians(0.0), 0.65, c_79),
        ("1", "8"): (-math.radians(0.0), 0.35, c_18),
        ("7", "8"): (-math.radians(41.0), 0.35, c_78),
        ("8", "9"): (-math.radians(49.0), 0.46, c_89),
    }
    out, _, rot_w, _ = run_nosweep.solve_turns(g, meas, lab)
    assert abs(-math.degrees(out["8"][1]) - (-54.0)) < 0.6
    assert abs(-math.degrees(out["7"][1]) - (-5.0)) < 0.5
    assert abs(-math.degrees(out["9"][1]) - (-5.0)) < 0.5
    assert all(w > 0.9 for w in rot_w.values())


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

def test_mixture_priors_scale_invariant_for_periodic_grids():
    """`mixture.priors` depends on top peak strength relative to median(T), not 1 - runner_up/top."""
    results = {
        ("1", "2"): {"peaks": [{"score": 0.50}, {"score": 0.499}]},  # sharp periodic grid
        ("2", "3"): {"peaks": [{"score": 0.50}, {"score": 0.100}]},  # unique seam
        ("3", "4"): {"peaks": [{"score": 0.10}, {"score": 0.020}]},  # weak seam
    }
    q, med_t = mixture.priors(results)
    assert med_t == pytest.approx(0.50)
    assert q[("1", "2")] == pytest.approx(0.50)
    assert q[("1", "2")] == pytest.approx(q[("2", "3")])
    assert q[("3", "4")] < q[("1", "2")]


def test_mixture_rejects_empty_seam_without_corrupting_neighbour():
    """Empty corner seam (1980 8-9 analogue) with a weak spurious peak is downweighted to w ~ 0 and cannot pull
    the corner sheet off its strong real seam."""
    # 5-sheet graph: well-constrained 2x2 core (1,2,3,4) plus degree-2 corner sheet 5 linked to 2 (empty seam) and
    # 3 (strong real seam), mirroring 1980 sheet 9 linked to 8 (empty ocean) and 10 (real Bayview frontier)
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
        mp = _make_score_map(300, 300, off, o, peaks, bg=0.02, sigma=2.0)
        top_t, top_sc = peaks[0]
        sim = (1.0, 0.0, top_t.copy())
        return {
            "ratio": 1.0, "turn": 0.0, "cb": cb, "allowed_n": 300 * 300,
            "peaks": [{"sim": sim, "score": top_sc, "centre": top_t + cb}],
            "map": mp,
        }

    res = {
        ("1", "2"): make_res([(true_t["2"] - true_t["1"], 0.60)]),
        ("2", "3"): make_res([(true_t["3"] - true_t["2"], 0.58)]),
        ("3", "4"): make_res([(true_t["4"] - true_t["3"], 0.55)]),
        ("1", "4"): make_res([(true_t["4"] - true_t["1"], 0.55)]),
        ("3", "5"): make_res([(true_t["5"] - true_t["3"], 0.50)]),
        # Weak empty seam ("2", "5") peaking 80 px off the true shift (true is [100, 100])
        ("2", "5"): make_res([(np.array([40.0, 30.0]), 0.20)]),
    }
    edges = [{"a": a, "b": b, "sim": res[(a, b)]["peaks"][0]["sim"], "pts": np.zeros((1, 2))} for a, b in res]
    P = {"d": 10, "sheets": sheets, "rs": rs, "results": res}
    world, w, _, _, _, _, _, _, _ = mixture.solve(_DummyYear(edges), P, peak_r=3)

    assert w[("2", "5")] < 0.01
    for e in [("1", "2"), ("2", "3"), ("3", "4"), ("1", "4"), ("3", "5")]:
        assert w[e] > 0.99
    for s in sheets:
        assert np.hypot(*(world[s][2] - true_t[s])) < 1.5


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
