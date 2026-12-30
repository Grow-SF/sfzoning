"""Tests for the coupled crossing-TPS warp (`sfzmaps.place.warp`) and join prior guards."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sfzmaps import warp as apply
from sfzmaps.place import join as anchor, join as solve, warp as cw
from sfzmaps.place.data import Similarity
from sfzmaps.transform import SheetTransform


def _synth_city_grid(nx: int = 24, ny: int = 24, d_block: float = 220.0) -> np.ndarray:
    """Slightly irregular 2-D street-crossing grid so periodic aliases don't have identical geometry."""
    rng = np.random.default_rng(7)
    gx, gy = np.meshgrid(np.arange(nx) * d_block, np.arange(ny) * d_block)
    pts = np.c_[gx.ravel(), gy.ravel()].astype(np.float64)
    pts += rng.normal(0.0, 12.0, size=pts.shape)
    return pts + np.array([6_000_000.0, 2_100_000.0])


def test_coupled_tps_recovers_anisotropic_stretch_bend_and_historic_outliers():
    """Coupled warp removes 4% aspect stretch + smooth paper curl, locks seams, and ignores moved historic streets."""
    city = _synth_city_grid(22, 22, d_block=220.0)
    rng = np.random.default_rng(42)
    shape = (2000, 2000)

    # True mappings (page px -> EPSG:2227 world ft, y-down page -> y-up Northing):
    # - Sheet A (left): 4% X stretch + smooth sinusoidal bend (up to 22 ft)
    # - Sheet B (middle, overlaps A and C): rotated 20 deg + gentle bend
    # - Sheet C (right, overlaps B): 60% of far-side crossings are moved historic streets
    def true_A(p):
        xn = (p[:, 0] - 1000.0) / 1000.0
        yn = (p[:, 1] - 1000.0) / 1000.0
        e = 6_000_200.0 + 1.15 * 0.96 * p[:, 0] + 18.0 * np.sin(math.pi * yn)
        n = 2_103_400.0 - 1.15 * p[:, 1] + 15.0 * (xn ** 2 - 0.3)
        return np.c_[e, n]

    th = math.radians(20.0)
    R_B = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])

    def true_B(p):
        xn = (p[:, 0] - 1000.0) / 1000.0
        q = np.c_[p[:, 0] - 1000.0, -(p[:, 1] - 1000.0)]
        w = 1.15 * (q @ R_B.T) + np.array([6_002_600.0, 2_102_250.0])
        w[:, 1] += 14.0 * np.cos(math.pi * xn)
        return w

    def true_C(p):
        e = 6_002_750.0 + 1.15 * p[:, 0]
        n = 2_103_400.0 - 1.15 * p[:, 1]
        return np.c_[e, n]

    # Sample crossings on each sheet from city crossings that fall inside the sheet's page box
    def sample_crossings(true_fn, inv_guess_fn, historic_frac=0.0):
        p = inv_guess_fn(city)
        for _ in range(5):
            # Numerical refinement for exact preimage of city crossings
            w_cur = true_fn(p)
            J_approx = (true_fn(p + [1.0, 0.0]) - w_cur), (true_fn(p + [0.0, 1.0]) - w_cur)
            det = J_approx[0][:, 0] * J_approx[1][:, 1] - J_approx[0][:, 1] * J_approx[1][:, 0]
            dw = city - w_cur
            dp_x = (J_approx[1][:, 1] * dw[:, 0] - J_approx[1][:, 0] * dw[:, 1]) / det
            dp_y = (-J_approx[0][:, 1] * dw[:, 0] + J_approx[0][:, 0] * dw[:, 1]) / det
            p = p + np.c_[dp_x, dp_y]
        inside = (p[:, 0] >= 50) & (p[:, 0] <= 1950) & (p[:, 1] >= 50) & (p[:, 1] <= 1950)
        p_in = p[inside] + rng.normal(0.0, 1.5, size=(int(inside.sum()), 2))
        if historic_frac > 0.0:
            # Shift right-side interior crossings (away from the B-C seam) to simulate moved historic streets
            far = p_in[:, 0] > 1100.0
            idx = np.flatnonzero(far)
            n_bad = int(len(idx) * historic_frac)
            if n_bad > 0:
                p_in[idx[:n_bad]] += np.array([95.0, -70.0])
        return p_in

    px_A = sample_crossings(true_A, lambda w: np.c_[(w[:, 0] - 6_000_200.0) / 1.104, (2_103_400.0 - w[:, 1]) / 1.15])
    def _inv_B(w):
        q = ((w - np.array([6_002_600.0, 2_102_250.0])) / 1.15) @ R_B
        return np.c_[q[:, 0] + 1000.0, 1000.0 - q[:, 1]]
    px_B = sample_crossings(true_B, _inv_B)
    px_C = sample_crossings(true_C, lambda w: np.c_[(w[:, 0] - 6_002_750.0) / 1.15, (2_103_400.0 - w[:, 1]) / 1.15],
                            historic_frac=0.6)

    # Deliberately degraded rigid similarity starts (wrong isotropic scale on A + 90 ft shift error)
    def fit_sim_with_noise(px, true_fn, shift_err):
        w = true_fn(px)
        s, R, t = anchor.fit_similarity(px, np.c_[w[:, 0], -w[:, 1]])
        # Convert y-down fit back to Similarity (y-up)
        rot = -math.atan2(R[1, 0], R[0, 0])
        return Similarity(s, rot, np.array([t[0], -t[1]]) + np.asarray(shift_err))

    sim_by = {
        "A": Similarity(1.15, 0.0, np.array([6_000_200.0 + 90.0, 2_103_400.0 - 45.0])),  # ignores 4% stretch + shifted!
        "B": fit_sim_with_noise(px_B, true_B, (-35.0, 40.0)),
        "C": fit_sim_with_noise(px_C, true_C, (50.0, -30.0)),
    }

    fit = cw.fit_coupled(
        sheets=["A", "B", "C"],
        edges=[("A", "B"), ("B", "C")],
        px_by={"A": px_A, "B": px_B, "C": px_C},
        sim_by=sim_by,
        shapes={"A": shape, "B": shape, "C": shape},
        city_xy=city,
    )

    # Evaluate on dense held-out test grid (not training crossings!)
    gy, gx = np.mgrid[200:1800:150, 200:1800:150]
    probe = np.c_[gx.ravel(), gy.ravel()].astype(np.float64)
    for name, fn in (("A", true_A), ("B", true_B), ("C", true_C)):
        err = np.hypot(*(fit.warps[name].to_world(probe) - fn(probe)).T)
        assert float(np.median(err)) < 7.0, f"sheet {name} median error {np.median(err):.2f} ft"
        assert float(np.percentile(err, 90)) < 12.0, f"sheet {name} p90 error {np.percentile(err, 90):.2f} ft"
    assert fit.stats["seam_med_ft"] < 3.5


def test_sheet_correction_roundtrip_pad_and_fold_guard():
    """`sheet_correction` round-trips through `SheetTransform` + `Correction`, pads edge shifts, and rejects folds."""
    shape = (1000, 1200)
    affine = np.array([[2.0, 0.0], [0.0, -2.0], [6_000_000.0, 2_102_000.0]])
    grid = cw.SheetGrid.for_page(shape, spacing=250.0)
    # Smooth bend pushing right-edge paper slightly past x = 1199
    xs = grid.origin[0] + np.arange(grid.nx) * grid.spacing
    ys = grid.origin[1] + np.arange(grid.ny) * grid.spacing
    gx, gy = np.meshgrid(xs, ys)
    delta = np.c_[18.0 * (gx.ravel() / 1200.0) ** 2, 12.0 * np.sin(math.pi * gy.ravel() / 1000.0)]
    w = cw.SheetWarp("s1", shape, affine, grid, delta)
    keep = np.ones(shape, dtype=bool)

    base, corr, pad, shifts = cw.sheet_correction(w, keep)
    assert pad > 0 and shifts["right"] > 5.0
    apply._require_covers(corr, shape, pad)

    # Verify SheetTransform with Correction reproduces warp.to_world to sub-pixel (< 0.5 ft) accuracy
    corrected = SheetTransform(base.gcps, base.smoothing, corr)
    pts = np.array([[100.0, 100.0], [600.0, 500.0], [1100.0, 850.0], [300.0, 900.0]])
    err = np.hypot(*(corrected.to_world(pts) - w.to_world(pts)).T)
    assert float(err.max()) < 0.5, f"round-trip error {err.max():.3f} ft"

    # Folded displacement (negative Jacobian determinant) must be refused
    folded_delta = delta.copy()
    folded_delta[:, 0] = -4.0 * gx.ravel()   # reverses x orientation -> det < 0
    folded = cw.SheetWarp("s1", shape, affine, grid, folded_delta)
    with pytest.raises(ValueError, match="folds over itself"):
        cw.sheet_correction(folded, keep)

    # Bowtie cell: center Jacobian is +1.0 > 0, but top-edge corners fold (J_x < 0) -> must still be refused
    bow_grid = cw.SheetGrid(origin=np.array([0.0, 0.0]), spacing=100.0, ny=2, nx=2)
    bow_affine = np.array([[1.0, 0.0], [0.0, -1.0], [6_000_000.0, 2_100_000.0]])
    bow_delta = np.array([[250.0, 0.0], [0.0, 0.0], [0.0, 0.0], [250.0, 0.0]])
    bow = cw.SheetWarp("s1", (100, 100), bow_affine, bow_grid, bow_delta)
    with pytest.raises(ValueError, match="folds over itself"):
        cw.sheet_correction(bow, np.ones((100, 100), dtype=bool))


def test_to_page_newton_converges_on_steep_nonfolding_warps():
    """Damped Newton `to_page` converges accurately on both 0.4x compression and 2.2x stretch (fixed-point diverges)."""
    shape = (400, 400)
    affine = np.array([[2.0, 0.0], [0.0, -2.0], [6_000_000.0, 2_101_000.0]])
    grid = cw.SheetGrid.for_page(shape, spacing=200.0)
    xs = grid.origin[0] + np.arange(grid.nx) * grid.spacing
    ys = grid.origin[1] + np.arange(grid.ny) * grid.spacing
    gx, gy = np.meshgrid(xs, ys)
    probe = np.array([[50.0, 60.0], [200.0, 200.0], [340.0, 310.0], [120.0, 350.0]])

    for scale_factor in (0.4, 2.2):
        # Total x-slope = scale_factor * 2.0 (strictly positive Jacobian everywhere)
        delta = np.c_[(scale_factor - 1.0) * 2.0 * gx.ravel(), np.zeros(grid.n_nodes)]
        w = cw.SheetWarp("s1", shape, affine, grid, delta)
        back = w.to_page(w.to_world(probe))
        err_px = float(np.hypot(*(back - probe).T).max())
        assert err_px < 1e-3, f"scale {scale_factor}x failed to invert cleanly (err {err_px:.4f} px)"


def test_single_sheet_and_input_validation():
    """A single sheet with no neighbour edges fits cleanly; empty inputs raise ValueError."""
    city = _synth_city_grid(12, 12, d_block=220.0)
    shape = (1000, 1000)
    px = np.c_[(city[:40, 0] - 6_000_000.0) / 2.5, (2_102_500.0 - city[:40, 1]) / 2.5]
    px = px[(px[:, 0] > 0) & (px[:, 0] < 1000) & (px[:, 1] > 0) & (px[:, 1] < 1000)]
    sim = Similarity(2.5, 0.0, np.array([6_000_000.0 + 25.0, 2_102_500.0 - 20.0]))

    fit = cw.fit_coupled(["only"], [], {"only": px}, {"only": sim}, {"only": shape}, city)
    assert fit.stats["n_sheets"] == 1 and fit.stats["n_seam_ties"] == 0
    want = np.c_[6_000_000.0 + px[:, 0] * 2.5, 2_102_500.0 - px[:, 1] * 2.5]
    err = np.hypot(*(fit.warps["only"].to_world(px) - want).T)
    assert float(np.median(err)) < 1.5

    # Empty crossing array on one sheet must not crash or corrupt the other sheet
    fit_empty = cw.fit_coupled(
        ["only", "blank"], [("only", "blank")],
        {"only": px, "blank": np.empty((0, 2), dtype=np.float64)},
        {"only": sim, "blank": sim},
        {"only": shape, "blank": shape},
        city,
    )
    assert float(np.hypot(*(fit_empty.warps["only"].to_world(px) - want).T).mean()) < 2.0

    with pytest.raises(ValueError, match="at least one sheet"):
        cw.fit_coupled([], [], {}, {}, {}, city)
    with pytest.raises(ValueError, match="at least 10 reference"):
        cw.fit_coupled(["only"], [], {"only": px}, {"only": sim}, {"only": shape}, city[:5])


def test_join_prior_guards_blame_weaker_anchor_and_protect_windowed_sheets():
    """Regression tests for 1948/1968/post-1980 join fixes: corner-sheet tie-break and consensus window guards."""
    # 1) prune_contradicted_priors: corner sheet '4' (deg 2, high LLR=600) vs interior '5a' (deg 3, low LLR=200)
    def _anc(llr):
        return anchor.SheetAnchor(np.eye(3), 2.0, 0.0, np.zeros(2), 30.0, 0.6, 100, 15.0, llr, 5000.0)

    anchors = {"3": _anc(800.0), "4": _anc(600.0), "5a": _anc(200.0), "6a": _anc(500.0), "14": _anc(400.0)}
    priors = {
        ("3", "4"): (np.zeros(2), 10.0),
        ("4", "5a"): (np.zeros(2), 10.0),
        ("5a", "6a"): (np.zeros(2), 10.0),
        ("5a", "14"): (np.zeros(2), 10.0),
    }
    # Contradict only ('4', '5a'): unmistakable peak well outside even widened 2*rad=20 window
    sc = np.zeros((61, 61), np.float32)
    sc[30, 55] = 100.0  # offset (+25, 0) outside 2*rad=20
    hp = np.ones((61, 61), bool)
    res_l = {
        ("4", "5a"): {
            "ratio": 1.0, "turn": 0.0, "cb": np.zeros(2), "allowed_n": 61 * 61,
            "peaks": [
                {"sim": (1.0, 0.0, np.array([25.0, 0.0])), "score": 100.0, "agree": 0.9, "centre": np.zeros(2)},
                {"sim": (1.0, 0.0, np.array([0.0, 0.0])), "score": 10.0, "agree": 0.2, "centre": np.zeros(2)},
            ],
            "map": {"score": sc, "hp": hp, "off": np.array([30, 30]), "o": np.zeros(2)},
        }
    }
    kept = solve.prune_contradicted_priors(res_l, priors, anchors, {s: s for s in anchors}, peak_r=2)
    assert ("3", "4") in kept and ("4", "5a") not in kept and ("5a", "6a") not in kept

    # 2) select_anchored_evidence -> _consensus_2d: un-windowed sheets ARE rescued (even though bg_full is set),
    # while sheets carrying today.npz prior windows (`windowed=True`) are protected from coarse 2-D moves.
    sc = np.full((25, 25), 0.1, np.float32)
    sc[12, 22] = 50.0  # true shift (+10, 0)
    hp = np.ones((25, 25), bool)
    base_res = {
        "ratio": 1.0, "turn": 0.0, "cb": np.zeros(2), "allowed_n": 25 * 25,
        "sim": (1.0, 0.0, np.array([10.0, 0.0])),
        "peaks": [{"sim": (1.0, 0.0, np.array([10.0, 0.0])), "score": 50.0, "agree": 0.9, "centre": np.zeros(2)}],
        "map": {"score": sc.copy(), "hp": hp.copy(), "off": np.array([12, 12]), "o": np.zeros(2)},
    }
    res_l_full = {("a", "b"): base_res, ("b", "c"): base_res}
    world_bad = {"a": (1.0, 0.0, np.zeros(2)), "b": (1.0, 0.0, np.array([10.0, 0.0])), "c": (1.0, 0.0, np.array([12.0, 0.0]))}
    rs = {s: (1.0, 0.0) for s in ("a", "b", "c")}

    # Un-windowed (priors={}): select_anchored_evidence sets bg_full, NOT windowed -> _consensus_2d rescues sheet 'c'
    _, picked_unwin, _ = solve.select_anchored_evidence(res_l_full, {}, {}, {}, priors={}, peak_r=2)
    assert all("bg_full" in r and not r.get("windowed") for r in picked_unwin.values())
    w_unwin, moved_unwin = solve._consensus_2d(
        ["a", "b", "c"], list(picked_unwin), dict(world_bad),
        {("a", "b"): 1.0, ("b", "c"): 0.0}, picked_unwin, {k: 1.0 for k in picked_unwin}, rs, blur_sigma=1.5,
    )
    assert "c" in moved_unwin and abs(w_unwin["c"][2][0] - 20.0) < 1.5

    # Windowed (priors on both edges): select_anchored_evidence marks windowed=True -> _consensus_2d leaves 'c' alone
    priors_win = {("a", "b"): (np.array([10.0, 0.0]), 5.0), ("b", "c"): (np.array([10.0, 0.0]), 5.0)}
    _, picked_win, _ = solve.select_anchored_evidence(res_l_full, {}, {}, {}, priors=priors_win, peak_r=2)
    assert all(r.get("windowed") for r in picked_win.values())
    w_win, moved_win = solve._consensus_2d(
        ["a", "b", "c"], list(picked_win), dict(world_bad),
        {("a", "b"): 1.0, ("b", "c"): 0.0}, picked_win, {k: 1.0 for k in picked_win}, rs, blur_sigma=1.5,
    )
    assert moved_win == [] and all(np.allclose(w_win[s][2], world_bad[s][2]) for s in world_bad)

    # Partially windowed ('a'-'b' and 'b'-'c' windowed with 'c' conflicted on unwindowed 'a'-'c'):
    # `_consensus_2d` rescues 'c' when its windowed edge is an outlier, and refuses to move 'c' if it would break an inlier windowed edge.
    sc_ac = np.full((35, 35), 0.1, np.float32)
    sc_ac[17, 32] = 50.0  # shift (+15, 0) for c on a
    res_part = {
        ("a", "b"): dict(picked_win[("a", "b")]),
        ("b", "c"): dict(picked_win[("b", "c")]),  # windowed peak at (+10, 0) -> c at (20, 0)
        ("a", "c"): {
            "ratio": 1.0, "turn": 0.0, "cb": np.zeros(2), "allowed_n": 35 * 35,
            "sim": (1.0, 0.0, np.array([15.0, 0.0])),
            "peaks": [{"sim": (1.0, 0.0, np.array([15.0, 0.0])), "score": 50.0, "agree": 0.9, "centre": np.zeros(2)}],
            "map": {"score": sc_ac, "hp": np.ones((35, 35), bool), "off": np.array([17, 17]), "o": np.zeros(2)},
        },
    }
    w_part_ok = {"a": (1.0, 0.0, np.zeros(2)), "b": (1.0, 0.0, np.array([10.0, 0.0])), "c": (1.0, 0.0, np.array([20.0, 0.0]))}
    # Windowed ('b','c') is an inlier (w=1.0); unwindowed ('a','c') disagrees -> must NOT break inlier windowed edge
    w_hold, moved_hold = solve._consensus_2d(
        ["a", "b", "c"], list(res_part), dict(w_part_ok),
        {("a", "b"): 1.0, ("b", "c"): 1.0, ("a", "c"): 0.0}, res_part, {k: 1.0 for k in res_part}, rs, blur_sigma=1.5,
    )
    assert moved_hold == [] and np.allclose(w_hold["c"][2], [20.0, 0.0])


def test_sparse_abutting_sheet_stays_locked_and_affine_by_passthrough():
    """A sparse abutting sheet (`< 40` crossings) stays locked via virtual seam ties and never slides onto a dense grid."""
    city = _synth_city_grid(18, 18, d_block=220.0)
    shape = (1000, 1000)
    # Sheet A (north, dense) sits on rows y = 2_101_980..2_103_960; Sheet B (south, abutting, sparse) sits on
    # y = 2_100_000..2_101_980 with only 15 crossings along its top edge.
    A_true = np.array([[2.0, 0.0], [0.0, -2.0], [6_000_200.0, 2_103_960.0]])
    B_true = np.array([[2.0, 0.0], [0.0, -2.0], [6_000_200.0, 2_101_960.0]])

    def _px_in(A_mat, limit=None):
        p = (city - A_mat[2, :]) @ np.linalg.inv(A_mat[:2, :])
        m = (p[:, 0] >= 20) & (p[:, 0] <= 980) & (p[:, 1] >= 20) & (p[:, 1] <= 980)
        pts = p[m]
        if limit is not None and len(pts) > limit:
            pts = pts[np.argsort(pts[:, 1])[:limit]]
        return pts

    px_A = _px_in(A_true)
    px_B = _px_in(B_true, limit=15)
    assert len(px_A) >= 60 and len(px_B) == 15

    # Give both sheets a small common shift error (30 ft) via `affine_by`
    A_init = A_true.copy()
    B_init = B_true.copy()
    A_init[2, :] += np.array([30.0, -20.0])
    B_init[2, :] += np.array([30.0, -20.0])
    dummy_sim = Similarity(2.0, 0.0, np.zeros(2))

    fit = cw.fit_coupled(
        sheets=["A", "B"],
        edges=[("A", "B")],
        px_by={"A": px_A, "B": px_B},
        sim_by={"A": dummy_sim, "B": dummy_sim},
        shapes={"A": shape, "B": shape},
        city_xy=city,
        affine_by={"A": A_init, "B": B_init},
    )
    assert "B" not in fit.stats["unstretched"]
    # Shared border y_A = 999 vs y_B = 0 must stay continuous (< 15 ft) and B's far bottom edge stays accurate
    seam_a = fit.warps["A"].to_world(np.c_[np.linspace(100, 900, 9), np.full(9, 999.0)])
    seam_b = fit.warps["B"].to_world(np.c_[np.linspace(100, 900, 9), np.zeros(9)])
    assert float(np.median(np.hypot(*(seam_a - seam_b).T))) < 15.0
    probe_b = np.array([[500.0, 100.0], [500.0, 500.0], [500.0, 900.0]])
    err_b = np.hypot(*(fit.warps["B"].to_world(probe_b) - (probe_b @ B_true[:2, :] + B_true[2, :])).T)
    assert float(np.median(err_b)) < 25.0
