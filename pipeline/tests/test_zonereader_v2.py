"""Concise breakage-detecting unit tests for zonereader v2 modules (`codenet`, `pattern`, `temporal`, `reviews`)."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
from PIL import Image
import shapely
import torch

from sfzmaps.zonereader import grid, paths, reviews, temporal
from sfzmaps.zonereader.codenet.model import (
    ATTN_BOS,
    ATTN_EOS,
    ATTN_VOCAB_SIZE,
    decode_tokens,
    encode_text,
)
from sfzmaps.zonereader.pattern import infer as pinfer, train as ptrain
from sfzmaps.zonereader.pattern.model import CLASSES, N_CLASSES


def test_codenet_seq2seq_encode_decode():
    code = "RH-1(D)"
    toks = encode_text(code)
    assert len(toks) == len(code) and all(1 <= t < ATTN_BOS < ATTN_EOS < ATTN_VOCAB_SIZE for t in toks)
    assert decode_tokens([ATTN_BOS, *toks, ATTN_EOS, 1, 2]) == code
    assert decode_tokens([ATTN_BOS, ATTN_EOS]) == ""


def test_zonespotter_roi_rotate_differentiable_preserves_shape_and_backprops():
    from sfzmaps.zonereader.codenet import spotter

    feat = torch.randn(2, 32, 48, 48, requires_grad=True)
    x_pair = torch.rand(2, 2, 96, 96)
    cx = torch.tensor([48.0, 40.0], requires_grad=True)
    cy = torch.tensor([48.0, 52.0], requires_grad=True)
    w_ft = torch.tensor([180.0, 240.0], requires_grad=True)
    h_ft = torch.tensor([70.0, 80.0], requires_grad=True)
    ang = torch.tensor([0.2, -0.5], requires_grad=True)
    rx, ru = spotter.roi_rotate_differentiable(feat, x_pair, torch.tensor([0, 1]), cx, cy, w_ft, h_ft, ang)
    assert rx.shape == (2, 3, spotter.ROI_H, spotter.ROI_W)
    assert ru.shape == (2, 32, spotter.ROI_H // 2, spotter.ROI_W // 2)
    (rx.pow(2).mean() + ru.pow(2).mean()).backward()
    for t in (feat, cx, cy, w_ft, h_ft, ang):
        assert t.grad is not None and torch.isfinite(t.grad).all() and float(t.grad.abs().sum()) > 0.0


def test_pattern_supervision_weights_supervise_same_zone_streets_and_ignore_cross_zone_seams():
    h, w = 80, 80
    lbl = np.full((h, w), 1, dtype=np.uint8)  # 2R everywhere
    st = np.zeros((h, w), dtype=np.float32)
    ed = np.zeros((h, w), dtype=np.float32)
    st[35:45, :] = 0.85  # horizontal street through uniform 2R
    w_same = ptrain._supervision_weights(lbl, st, ed)
    assert float(w_same[40, 40]) == 0.5  # same-zone street supervised at 0.5
    assert float(w_same[10, 10]) == 1.0  # block interior supervised at 1.0

    # Cross-zone street (2R north, C south): street band is ignored (weight 0)
    lbl[40:, :] = 2
    w_cross = ptrain._supervision_weights(lbl, st, ed)
    assert float(w_cross[40, 40]) == 0.0
    assert float(w_cross[10, 10]) == 1.0 and float(w_cross[70, 10]) == 1.0


def test_pattern_fold_train_mask_keeps_rare_class_tile_if_sole_provider():
    def _tile(q: int, cls: int, n_pts: int) -> ptrain._LabeledTile:
        pts = [(np.empty(0, np.int32), np.empty(0, np.int32)) for _ in range(N_CLASSES)]
        pts[cls] = (np.zeros(n_pts, np.int32), np.zeros(n_pts, np.int32))
        return ptrain._LabeledTile("t", "1921", "s", q, 0, 0, 16, 0, np.zeros((16, 16), np.uint8), pts)

    # Two SE tiles with class 5 (U), none in other quarters: holding out SE keeps first in train, holds out last!
    tiles = [_tile(0, 0, 100), _tile(1, 1, 100), _tile(3, 5, 80), _tile(3, 5, 80)]
    mask_se = ptrain._fold_train_mask(tiles, held_q=3)
    assert mask_se.tolist() == [True, True, True, False]
    mask_nw = ptrain._fold_train_mask(tiles, held_q=0)
    assert mask_nw.tolist() == [False, True, True, True]


def test_split_multi_zone_parcels_splits_large_multi_zone_lot_and_keeps_small_lots(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    pdir = paths.zonereader_dir("1929") / "pattern"
    pdir.mkdir(parents=True)
    # 40 x 40 grid at 8 ft/px (320 x 320 ft): west half C (2), east half 2R (1), high confidence
    cg = np.full((40, 40), 1, dtype=np.uint8)
    cg[:, :16] = 2
    cf = np.full((40, 40), 230, dtype=np.uint8)
    Image.fromarray(cg, mode="L").save(pdir / "class_grid.png")
    Image.fromarray(cf, mode="L").save(pdir / "conf_grid.png")

    px = grid.FT_PER_PX * 2.0  # 8 ft
    # Large 240 x 200 ft parcel (48,000 sq ft) spanning x in [32..272] ft -> ~40% C + ~60% 2R
    big = shapely.box(grid.X0 + 4 * px, grid.Y1 - 29 * px, grid.X0 + 34 * px, grid.Y1 - 4 * px)
    # Small 40 x 80 ft parcel (3,200 sq ft) -> should NOT be split
    small = shapely.box(grid.X0 + 14 * px, grid.Y1 - 14 * px, grid.X0 + 19 * px, grid.Y1 - 4 * px)
    gdf = gpd.GeoDataFrame({"blklot": ["3643001", "3643002"]}, geometry=[big, small], crs="EPSG:2227")

    out = pinfer.split_multi_zone_parcels(gdf, np.array(["2R", "2R"]), "1929")
    big_rows = out[out["blklot"] == "3643001"]
    assert set(big_rows["code"].tolist()) == {"C", "2R"}
    assert abs(float(big_rows.geometry.area.sum()) - float(big.area)) < 1.0
    # Assert exact split x-boundary at column 16 (catches any 0.5-px = 4 ft fillPoly alignment drift!)
    c_piece = big_rows[big_rows["code"] == "C"].geometry.iloc[0]
    r2_piece = big_rows[big_rows["code"] == "2R"].geometry.iloc[0]
    expected_split_x = grid.X0 + 16 * px
    assert abs(c_piece.bounds[2] - expected_split_x) < 0.01
    assert abs(r2_piece.bounds[0] - expected_split_x) < 0.01
    assert c_piece.geom_type in ("Polygon", "MultiPolygon") and r2_piece.geom_type in ("Polygon", "MultiPolygon")
    small_rows = out[out["blklot"] == "3643002"]
    assert len(small_rows) == 1 and small_rows.iloc[0]["code"] == "2R"


def test_temporal_blending_never_overrides_confident_predictions_and_helps_uncertain_ones():
    # Confident wall (+6.0) stays strongly positive even if neighbour disagrees (-6.0)
    lo = np.array([6.0, 0.2, -5.0, 0.1])
    nbr = np.array([-6.0, 5.0, 5.0, np.nan])
    blended = temporal.blend_walls(lo, [nbr])
    assert np.all(np.isfinite(blended))
    assert blended[0] > 5.0 and blended[2] < -4.0
    # Uncertain pair (0.2) gets pulled noticeably toward confident neighbour (+5.0)
    assert blended[1] > lo[1] + 0.5
    # Non-finite neighbour leaves target untouched (never poisons with NaN!)
    assert blended[3] == lo[3]

    # Pattern posteriors: sharp [0.98, 0.02, ...] barely moves; flat [0.45, 0.45, ...] shifts toward sharp neighbour
    cur = np.full((2, N_CLASSES), 0.01)
    cur[0] = [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
    cur[1] = [0.46, 0.46, 0.02, 0.02, 0.02, 0.02]
    nb = np.full((2, N_CLASSES), 0.01)
    nb[0] = [0.01, 0.95, 0.01, 0.01, 0.01, 0.01]
    nb[1] = [0.01, 0.95, 0.01, 0.01, 0.01, 0.01]
    pb = temporal.blend_pattern_posteriors(cur, [nb])
    assert int(pb[0].argmax()) == 0 and pb[0, 0] > 0.90
    assert int(pb[1].argmax()) == 1 and pb[1, 1] > pb[1, 0]


def test_review_constraints_lock_block_and_blklot_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "REVIEWS_DIR", tmp_path)
    (tmp_path / "1929.csv").write_text(
        "kind,target,code,note\n"
        "block,3643,C,commercial strip\n"
        "blklot,3643002,2R,interior lot\n"
    )
    cons = reviews.load_reviews("1929")
    assert len(cons) == 2
    U = np.zeros((3, len(CLASSES)), dtype=np.float64)
    blklots = np.array(["3643001", "3643002", "9999001"])
    U2, names, constrained = reviews.apply_review_constraints(U, list(CLASSES), blklots, cons)
    assert int(constrained.sum()) == 2
    assert names[int(U2[0].argmin())] == "C"
    assert names[int(U2[1].argmin())] == "2R"
    assert np.allclose(U2[2], 0.0)


def test_sheet_grid_coords_is_node_aligned_without_edge_drift():
    from sfzmaps.transform import GCP, SheetTransform
    from sfzmaps.zonereader.pattern import data as pdata

    # Linear 1:1 mapping from canonical sheet pixels (2.5 ft/px) into EPSG:2227
    tr = SheetTransform(
        [GCP(x, y, grid.X0 + 4.0 * x, grid.Y1 - 4.0 * y, "manual") for x, y in ((0, 0), (100, 0), (0, 100), (100, 100))],
        1.0,
    )
    ci, ri = pdata.sheet_grid_coords(tr, nh=64, nw=64, scale=1.0, stride=2)
    # Exact node-aligned grid indices: pixel (2*k, 2*j) maps to col=2*k, row=2*j even on the very last edge!
    assert ci[0, 0] == 0 and ri[0, 0] == 0
    assert ci[0, -1] == 62 and ri[-1, 0] == 62


def test_cli_boundary_command_calls_build_boundary_models(monkeypatch):
    from typer.testing import CliRunner
    from sfzmaps import cli
    from sfzmaps.zonereader.boundary import train as btrain

    called = []
    monkeypatch.setattr(btrain, "build_boundary_models", lambda device=None, steps=1250: called.append((device, steps)) or {"ok": True})
    res = CliRunner().invoke(cli.app, ["zonereader", "boundary", "--device", "cpu", "--steps", "5"])
    assert res.exit_code == 0, res.output
    assert called == [("cpu", 5)]


def test_assemble_regions_handles_empty_readings_cleanly():
    from sfzmaps.zonereader import assemble, labels

    e_i = np.empty(0, dtype=np.int64)
    rd = labels.Readings(e_i, e_i, np.empty(0), e_i, np.empty(0, dtype=bool), [])
    pred, post, reg, names = assemble.assemble_quarter_regions(5, np.array([0]), np.array([1]), np.array([-1.0]), rd)
    assert names == [assemble.UNKNOWN_CODE]
    assert np.all(pred == 0) and np.all(post == 0.0) and len(reg) == 5


def test_joint_boundary_sampling_balances_zoning_and_height():
    from sfzmaps.zonereader.boundary.train import sheet_sampling_probs

    series = [paths.SERIES_2000, paths.SERIES_2000, paths.SERIES_2000_HEIGHT]
    probs = sheet_sampling_probs(series, [100, 300, 100])
    assert abs(float(probs.sum()) - 1.0) < 1e-9
    assert abs(float(probs[:2].sum()) - 0.65) < 1e-9
    assert abs(float(probs[2]) - 0.35) < 1e-9
    assert abs(float(probs[1] / probs[0]) - 3.0) < 1e-9

    # Single-series fallback preserves raw cut-count weights
    p_single = sheet_sampling_probs([paths.SERIES_2000, paths.SERIES_2000], [100, 300])
    assert np.allclose(p_single, [0.25, 0.75])


def test_walls_default_weights_prefers_height_weights_when_present(tmp_path, monkeypatch):
    from sfzmaps.zonereader import walls

    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    z_w = tmp_path / paths.SERIES_2000 / "walls" / "weights.npz"
    h_w = tmp_path / paths.SERIES_2000_HEIGHT / "walls" / "weights.npz"
    z_w.parent.mkdir(parents=True)
    z_w.write_bytes(b"z")
    # Before 2000-digital-height weights exist, height transfer falls back to 2000-digital-zoning
    assert walls.default_weights_file("1996-2000-height") == z_w
    assert walls.default_weights_file("1996-2000-zoning") == z_w
    # Once 2000-digital-height weights exist, height transfer prefers them while zoning stays on zoning
    h_w.parent.mkdir(parents=True)
    h_w.write_bytes(b"h")
    assert walls.default_weights_file("1996-2000-height") == h_w
    assert walls.default_weights_file("1996-2000-zoning") == z_w


def test_zonespotter_synth_scene_includes_april2000_height_codes():
    from sfzmaps.zonereader.codenet import spotter

    gen = spotter._SynthSceneGen()
    for code in ("28-X", "65-J", "50-N", "80-130-F", "40-X/85-B", "110-MB", "350-S", "200-400-S"):
        assert code in gen.codes, code
    tile = gen.sample_tile(np.random.default_rng(7))
    assert tile["x"].shape == (3, spotter.PATCH_PX, spotter.PATCH_PX)
    assert len(tile["pos_boxes"]) >= 1


def test_keep_print_mask_uses_exact_bayes_boundary():
    import pandas as pd
    from sfzmaps.zonereader import labels

    df = pd.DataFrame({"det_score": [0.90, 0.90, 0.50, 0.80]})
    sc = {
        "p_not": np.array([0.05, 0.55, 0.25, 0.10], dtype=np.float32),
        "top_prob": np.array([0.85, 0.40, 0.65, 0.80], dtype=np.float32),
        "top_code": np.array(["P", "P", "RH-1", ""]),
    }
    mask = labels.keep_print_mask(df, sc, "2000-digital-zoning")
    assert mask.tolist() == [True, False, True, False]



