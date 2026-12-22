"""Tests for `sfzmaps.zonereader.prints` (PrintNet + CodeVerifyNet) and `codenet.infer` Bayesian OOV + dedup."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sfzmaps.zonereader import grid, paths, prints
from sfzmaps.zonereader.codenet import detect, infer, model


def test_under_maps_world_points_to_lots_and_streets():
    lot = np.full((10, 10), -1, dtype=np.int32)
    lot[2:5, 3:6] = 42
    grown = np.full((10, 10), 42, dtype=np.int32)
    mapped = np.zeros((10, 10), dtype=bool)
    mapped[1:8, 1:8] = True

    pts = np.vstack([
        grid.to_map(np.array([[4.5, 3.5]])),   # inside lot 42
        grid.to_map(np.array([[2.5, 2.5]])),   # in street, grown -> 42
        grid.to_map(np.array([[0.5, 0.5]])),   # unmapped
        grid.to_map(np.array([[50.5, 50.5]])), # out of bounds
    ])
    on, lab, street = prints.under(pts, lot, grown, mapped)
    assert on.tolist() == [True, True, False, False]
    assert lab.tolist() == [42, 42, -1, -1]
    assert street.tolist() == [False, True, False, False]


def test_build_prints_writes_parquet_and_summary_from_printnet(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "SERIES", "2000-digital-zoning")
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    monkeypatch.setattr(paths, "PRINTS_DIR", tmp_path / "2000-digital-zoning" / "prints")
    monkeypatch.setattr(paths, "sheet_names", lambda s=None: ["p01"])

    fake = pd.DataFrame([{
        "sheet": "p01", "page_x": 100.0, "page_y": 200.0,
        "x": 6005000.0, "y": 2110000.0,
        "det_score": 0.72, "verify_score": 0.91,
        "lab_lot": 7, "street": False,
    }, {
        "sheet": "p01", "page_x": 140.0, "page_y": 260.0,
        "x": 6005200.0, "y": 2110200.0,
        "det_score": 0.65, "verify_score": 0.84,
        "lab_lot": 8, "street": True,
    }])
    monkeypatch.setattr(detect, "detect_series", lambda s, model_dir=None, device=None: fake)

    summary = prints.build_prints()
    assert summary["prints"] == 2
    assert summary["in_street"] == 1
    assert summary["sheets"] == 1
    assert summary["by_sheet"] == {"p01": 2}

    loaded = prints.load_prints()
    assert list(loaded.columns) == prints.COLUMNS
    assert len(loaded) == 2
    assert loaded["lab_lot"].tolist() == [7, 8]
    assert loaded["street"].tolist() == [False, True]
    assert json.loads((paths.PRINTS_DIR / "summary.json").read_text())["prints"] == 2


def test_build_prints_rejects_pattern_series(monkeypatch):
    monkeypatch.setattr(paths, "SERIES", "1921")
    with pytest.raises(ValueError, match="pattern-infer"):
        prints.build_prints()


def test_deduplicate_scores_suppresses_same_code_and_low_conf_tail():
    bx, by = grid.QUARTER_SPLIT[0] + 1000.0, grid.QUARTER_SPLIT[1] + 1000.0
    xy = np.array([
        [bx, by],               # strong 400-S
        [bx + 95.0, by],        # duplicate 400-S within 130 ft (same quarter) -> suppress
        [bx + 60.0, by + 10.0], # weak tail hit (prob 0.20) within 75 ft -> suppress
        [bx + 95.0, by],        # strong DIFFERENT code (50-X, prob 0.70) at 95 ft -> keep!
        [bx + 300.0, by],       # distant 400-S -> keep!
        [bx + 50.0, by],        # same-code print WITH active leader arrow -> keep!
    ])
    top_code = np.array(["400-S", "400-S", "26-X", "50-X", "400-S", "400-S"])
    top_prob = np.array([0.90, 0.60, 0.20, 0.70, 0.85, 0.55], dtype=np.float32)
    p_not = np.array([0.02, 0.05, 0.15, 0.03, 0.02, 0.04], dtype=np.float32)
    p_ldr = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.90], dtype=np.float32)

    out = infer.deduplicate_scores(xy, top_code, top_prob, p_not, p_leader=p_ldr)
    assert out[0] < 0.35
    assert out[1] == 1.0
    assert out[2] == 1.0
    assert out[3] < 0.35
    assert out[4] < 0.35
    assert out[5] < 0.35


def test_deduplicate_scores_respects_quarter_boundary():
    sx, sy = grid.QUARTER_SPLIT
    xy = np.array([[sx - 20.0, sy + 100.0], [sx + 20.0, sy + 100.0]])  # 40 ft apart across NW/NE split
    out = infer.deduplicate_scores(
        xy, np.array(["RH-1", "RH-1"]), np.array([0.9, 0.6], dtype=np.float32), np.array([0.02, 0.05], dtype=np.float32)
    )
    assert (out < 0.35).all()


def test_warp_sheet_3ft_preserves_exact_alignment_and_sanitizes_nans():
    # Linear identity transform: world (x, y) -> pixel ((x - minx) / 3, (maxy - y) / 3)
    minx, maxy = 6000000.0, 2110000.0
    W, H = 96, 80
    ink = np.zeros((H, W), dtype=np.uint8)
    # Place crisp dots near left edge (col=4), interior (col=47), and right edge (col=91)
    for r, c in ((5, 4), (40, 47), (74, 91)):
        ink[r, c] = 255

    class _LinearTr:
        def to_pixel(self, pts):
            out = np.column_stack([
                (pts[:, 0] - minx) / detect.DETECT_FT_PER_PX - 0.5,
                (maxy - pts[:, 1]) / detect.DETECT_FT_PER_PX - 0.5,
            ])
            # Inject NaN in top-right corner node (must sanitize to 0 ink, not wrap/crash)
            out[(pts[:, 0] > minx + 80 * detect.DETECT_FT_PER_PX) & (pts[:, 1] > maxy - 16 * detect.DETECT_FT_PER_PX)] = np.nan
            return out

    warped = detect._warp_sheet_3ft(_LinearTr(), ink, minx, maxy, W, H, step_c=16)
    assert warped.shape == (H, W)
    # Zero shift even near left/right sheet edges (catches cv2.resize linspace clamping bug!)
    for r, c in ((5, 4), (40, 47), (74, 91)):
        assert warped[r, c] >= 250, f"shifted dot at {(r, c)}: got {warped[r, c]}"
    # NaN region cleanly zeroed
    assert warped[0:8, 82:96].max() == 0


def test_extract_peaks_and_predict_heatmap_small_and_blank_tiles():
    import torch

    hm = np.zeros((64, 64), dtype=np.float32)
    hm[20:25, 30:35] = 0.80
    hm[22, 32] = 0.90
    pks = detect.extract_peaks(hm, threshold=0.50, min_dist_px=10)
    assert len(pks) == 1
    assert abs(pks[0][0] - 32.0) < 0.6 and abs(pks[0][1] - 22.0) < 0.6

    net = detect.PrintNet(width=8).eval()
    blank = np.zeros((64, 64), dtype=np.uint8)
    out_blank = detect.predict_heatmap(net, blank, torch.device("cpu"), tile=128, overlap=16)
    assert out_blank.shape == (64, 64) and out_blank.max() == 0.0


def test_score_top_k_codes_bayesian_oov_rejects_non_vocab_text():
    # Construct a crisp synthetic CTC log-prob sequence spelling "RH-1" (not in height vocab!)
    T, V = 20, model.VOCAB_SIZE
    lp = np.full((T, V), -12.0, dtype=np.float32)
    toks = model.encode_text("RH-1")
    for i in range(T):
        lp[i, model.BLANK_IDX] = -0.01
    for j, tok in enumerate(toks):
        t = 2 + j * 3
        lp[t, :] = -12.0
        lp[t, tok] = -0.01
    # Normalize log-softmax per timestep
    lp = lp - np.log(np.exp(lp).sum(axis=1, keepdims=True))

    h_vocab = infer.era_code_vocabulary("2000-digital-height")
    h_toks = [model.encode_text(c) for c in h_vocab]
    _, _, p_in_h = infer._score_top_k_codes(lp, "2000-digital-height", h_vocab, h_toks)
    assert p_in_h < 0.05

    z_vocab = infer.era_code_vocabulary("2000-digital-zoning")
    z_toks = [model.encode_text(c) for c in z_vocab]
    cs, ps, p_in_z = infer._score_top_k_codes(lp, "2000-digital-zoning", z_vocab, z_toks)
    assert cs[0] == "RH-1"
    assert p_in_z > 0.90 and ps[0] > 0.80
