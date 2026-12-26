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
    from sfzmaps.zonereader.codenet import spotter_model

    feat = torch.randn(2, 32, 48, 48, requires_grad=True)
    x_pair = torch.rand(2, spotter_model.SPOTTER_IN_CH, 96, 96)
    cx = torch.tensor([48.0, 40.0], requires_grad=True)
    cy = torch.tensor([48.0, 52.0], requires_grad=True)
    w_ft = torch.tensor([180.0, 240.0], requires_grad=True)
    h_ft = torch.tensor([70.0, 80.0], requires_grad=True)
    ang = torch.tensor([0.2, -0.5], requires_grad=True)
    rx, ru = spotter_model.roi_rotate_differentiable(feat, x_pair, torch.tensor([0, 1]), cx, cy, w_ft, h_ft, ang)
    assert rx.shape == (2, spotter_model.ROI_IN_CH, spotter_model.ROI_H, spotter_model.ROI_W)
    assert ru.shape == (2, 32, spotter_model.ROI_H // 2, spotter_model.ROI_W // 2)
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


def test_wallmapnet_residual_zbd_and_length_invariant_crossing_logits():
    from sfzmaps.zonereader.boundary import model as bmodel

    net = bmodel.WallMapNet(in_channels=4, width=8).eval()
    x = torch.zeros(1, 4, 64, 64)
    x[:, 1, :, 32:35] = 0.95  # vertical 3-px InkNet zbd wall at x=32..34
    with torch.no_grad():
        logits = net(x)
    assert logits.shape == (1, 1, 64, 64)
    # At init (head=0, zbd_scale=0.5), WallMapNet preserves InkNet zbd high on wall and negative off wall
    assert float(logits[0, 0, 20, 33]) > 1.0 and float(logits[0, 0, 20, 10]) < -1.0

    # Length invariance: a 10-px crossing and a 50-px crossing over identical background get identical logits
    b_idx = torch.tensor([0, 0], dtype=torch.long)
    ys = torch.full((2, 50), 20, dtype=torch.long)
    xs = torch.zeros((2, 50), dtype=torch.long)
    xs[0, :10] = torch.arange(5, 15)
    xs[1, :50] = torch.arange(5, 55)
    valid = torch.zeros((2, 50), dtype=torch.bool)
    valid[0, :10] = True
    valid[1, :20] = True  # all background x=5..24
    # Both off-wall crossings (len 10 vs len 20) have identical logit (zero street-length penalty!)
    c_off = bmodel.crossing_logits(logits, b_idx, ys, xs, valid)
    assert abs(float(c_off[0] - c_off[1])) < 1e-4

    # Crossing the 3-px wall at x=32..34 yields strongly positive logit
    valid[1, :50] = True
    c_wall = bmodel.crossing_logits(logits, b_idx, ys, xs, valid)
    assert float(c_wall[1]) > 1.0 and float(c_wall[0]) < -1.0


def test_walls_default_weights_uses_2000_zoning(tmp_path, monkeypatch):
    from sfzmaps.zonereader import lots as lots_mod, walls

    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    z_w = tmp_path / paths.SERIES_2000 / "walls" / "weights.npz"
    assert walls.default_weights_file("1996-2000-height") == z_w
    assert walls.default_weights_file("1996-2000-zoning") == z_w

    # Zero-crossing wide-gap pairs must get neutral crossing logits (0.0), never -6.9 open-interior!
    lot_r = np.full((16, 16), -1, dtype=np.int32)
    lot_r[2:6, 2:6] = 0
    lot_r[10:14, 10:14] = 1
    grown = np.where(np.arange(16)[:, None] < 8, 0, 1).astype(np.int32)
    wg = np.zeros((16, 16), dtype=np.float32)
    wg[7:9, :] = 1.0  # clear wall between lot 0 and lot 1
    c_one = {
        "w0": np.array([[grid.X0 + 8.0, grid.Y1 - 8.0]]),
        "w1": np.array([[grid.X0 + 12.0, grid.Y1 - 8.0]]),
        "pair": np.array([1], dtype=np.int32),
    }
    lots2 = lots_mod.Lots(
        lot=lot_r, grown=grown,
        a=np.array([0, 0], dtype=np.int64), b=np.array([1, 1], dtype=np.int64),
        touching=np.array([0, 0], dtype=np.int64), street=np.array([16, 16], dtype=np.int64),
        scored=np.array([True, True]), known=np.array([True, True]),
        quarter=np.array([0, 0], dtype=np.int8), codes=np.array(["P", "RH-1"]),
    )
    X = walls.score_pairs_from_wall_grid(wg, np.ones((16, 16), dtype=bool), c_one, lots2)
    half = X.shape[1] // 2
    assert X[0, half + 1] == 0.0
    assert abs(float(X[0, half + 2])) < 1e-5 and abs(float(X[0, half + 3])) < 1e-5 and abs(float(X[0, half + 4])) < 1e-5
    assert X[0, half + 7] == 1.0

    # 1-px spacing: `top3` distinguishes a 1-px noise spike from a 3-px wall on short crossings,
    # AND a wide (>300 ft) crossing still detects a thin 1-px wall without stepping over it!
    wg2 = np.zeros((16, 120), dtype=np.float32)
    wg2[4, 4] = 0.95             # 1-px spike on short touching crossing (cols 2..6 = 16 ft)
    wg2[10, 2:5] = 0.95          # 3-px thick wall on short touching crossing (cols 1..6)
    wg2[14, 60] = 0.95           # 1-px wall right in the middle of a 400-ft wide crossing (cols 5..105)
    lot2 = np.full((16, 120), -1, dtype=np.int32)
    lot2[0:16, 0:2] = 0
    lot2[0:16, 118:120] = 1
    c_test = {
        "w0": np.array([
            [grid.X0 + 2 * 4.0, grid.Y1 - 4 * 4.0],
            [grid.X0 + 1 * 4.0, grid.Y1 - 10 * 4.0],
            [grid.X0 + 5 * 4.0, grid.Y1 - 14 * 4.0],
        ]),
        "w1": np.array([
            [grid.X0 + 6 * 4.0, grid.Y1 - 4 * 4.0],
            [grid.X0 + 6 * 4.0, grid.Y1 - 10 * 4.0],
            [grid.X0 + 105 * 4.0, grid.Y1 - 14 * 4.0],
        ]),
        "pair": np.array([0, 1, 2], dtype=np.int32),
    }
    lots3 = lots_mod.Lots(
        lot=lot2, grown=np.zeros((16, 120), dtype=np.int32),
        a=np.array([0, 0, 0], dtype=np.int64), b=np.array([1, 1, 1], dtype=np.int64),
        touching=np.array([1, 1, 0], dtype=np.int64), street=np.array([0, 0, 100], dtype=np.int64),
        scored=np.array([True, True]), known=np.array([True, True]),
        quarter=np.array([0, 0], dtype=np.int8), codes=np.array(["P", "RH-1"]),
    )
    X3 = walls.score_pairs_from_wall_grid(wg2, np.ones((16, 120), dtype=bool), c_test, lots3)
    h3 = X3.shape[1] // 2
    # Pair 0 (1-px spike): logit(p_max) >> logit(p_top3); Pair 1 (3-px wall): logit(p_max) == logit(p_top3)
    assert X3[0, 2] > 2.5 and X3[0, 4] < 0.0
    assert X3[1, 2] > 2.5 and abs(float(X3[1, 2] - X3[1, 4])) < 1e-4
    # Pair 2 (400-ft wide crossing over 1-px wall): hits the 1-px wall cleanly (`logit(p_max) > 2.5`)!
    assert X3[2, h3 + 2] > 2.5

    # Perpendicular street-crossing positives: extracted when BOTH sides continue across a street (A=C, B=D, A!=B),
    # and NOT extracted when the wall turns 90 deg down the street (C == D)!
    from sfzmaps.zonereader.boundary import cuts as bcuts, train as btrain

    def _grid4(codes4):
        lr = np.full((16, 16), -1, dtype=np.int32)
        lr[0:6, 0:8] = 0; lr[0:6, 8:16] = 1     # north block: lots 0 (W), 1 (E)
        lr[10:16, 0:8] = 2; lr[10:16, 8:16] = 3  # south block: lots 2 (W), 3 (E), 4-px street at rows 6..9
        gr = np.where(np.arange(16)[:, None] < 8, np.where(np.arange(16)[None, :] < 8, 0, 1),
                      np.where(np.arange(16)[None, :] < 8, 2, 3)).astype(np.int32)
        pairs = lots_mod.neighbour_pairs(lr, gr)
        return lots_mod.Lots(
            lot=lr, grown=gr, a=pairs[:, 0], b=pairs[:, 1], touching=pairs[:, 2], street=pairs[:, 3],
            scored=np.ones(4, bool), known=np.ones(4, bool), quarter=np.zeros(4, np.int8), codes=np.array(codes4),
        )

    c_thru = bcuts.extract_pair_crossings(_grid4(["RH-1", "NC-1", "RH-1", "NC-1"]), known_only=True, include_perp_street_pos=True)
    c_turn = bcuts.extract_pair_crossings(_grid4(["RH-1", "NC-1", "RH-1", "RH-1"]), known_only=True, include_perp_street_pos=True)
    # Through-street split produces in-street positive crossings (rows 6..9); 90-deg turn does not!
    mid_r_thru = grid.to_grid(0.5 * (c_thru["w0"] + c_thru["w1"]))[:, 1]
    assert np.any((mid_r_thru >= 6.0) & (mid_r_thru <= 10.0) & c_thru["says"])
    # On 90-deg turn, pair (0,1) only has touching crossings (row < 6), never street-extension crossings
    m01_turn = (c_turn["pair"] == 0)
    assert np.all(grid.to_grid(0.5 * (c_turn["w0"][m01_turn] + c_turn["w1"][m01_turn]))[:, 1] < 6.5)

    # Corner-lot rejection: Lot 1 (NC-1) has same_across across East St (Lot 4=NC-1), while Lot 0 (RH-1) has
    # same_across across South St (Lot 2=RH-1), and Lot 3 across South St is RH-1 (so the border turns 90 deg east
    # down South St — pair (0,1) MUST NOT emit in-street positive crossings in South St!)
    lr6 = np.full((16, 24), -1, dtype=np.int32)
    lr6[0:6, 0:6] = 0; lr6[0:6, 6:12] = 1; lr6[0:6, 16:24] = 4
    lr6[10:16, 0:6] = 2; lr6[10:16, 6:12] = 3; lr6[10:16, 16:24] = 5
    gr6 = np.empty_like(lr6)
    for r in range(16):
        for c in range(24):
            gr6[r, c] = (0 if c < 6 else (1 if c < 14 else 4)) if r < 8 else (2 if c < 6 else (3 if c < 14 else 5))
    p6 = lots_mod.neighbour_pairs(lr6, gr6)
    lots6 = lots_mod.Lots(
        lot=lr6, grown=gr6, a=p6[:, 0], b=p6[:, 1], touching=p6[:, 2], street=p6[:, 3],
        scored=np.ones(6, bool), known=np.ones(6, bool), quarter=np.zeros(6, np.int8),
        codes=np.array(["RH-1", "NC-1", "RH-1", "RH-1", "NC-1", "RH-1"]),
    )
    c_corner = bcuts.extract_pair_crossings(lots6, known_only=True, include_perp_street_pos=True)
    p01_id = int(np.flatnonzero((lots6.a == 0) & (lots6.b == 1))[0])
    m01_c = c_corner["pair"] == p01_id
    assert np.all(grid.to_grid(0.5 * (c_corner["w0"][m01_c] + c_corner["w1"][m01_c]))[:, 1] < 6.5)

    # Double-frontage through-lot: pair (0,1) genuinely crosses North St (rows 6..9) but turns 90 deg on South St
    # (rows 16..19): only North St gets in-street positives, never South St!
    lr_df = np.full((26, 16), -1, dtype=np.int32)
    lr_df[0:6, 0:8] = 2; lr_df[0:6, 8:16] = 3     # north block (RH-1, NC-1)
    lr_df[10:16, 0:8] = 0; lr_df[10:16, 8:16] = 1  # middle through-block (RH-1, NC-1)
    lr_df[20:26, 0:8] = 4; lr_df[20:26, 8:16] = 5  # south block (RH-1, RH-1 -> 90 deg turn!)
    gr_df = np.empty_like(lr_df)
    for r in range(26):
        row_pair = (2, 3) if r < 8 else ((0, 1) if r < 18 else (4, 5))
        gr_df[r, :8] = row_pair[0]; gr_df[r, 8:] = row_pair[1]
    p_df = lots_mod.neighbour_pairs(lr_df, gr_df)
    lots_df = lots_mod.Lots(
        lot=lr_df, grown=gr_df, a=p_df[:, 0], b=p_df[:, 1], touching=p_df[:, 2], street=p_df[:, 3],
        scored=np.ones(6, bool), known=np.ones(6, bool), quarter=np.zeros(6, np.int8),
        codes=np.array(["RH-1", "NC-1", "RH-1", "NC-1", "RH-1", "RH-1"]),
    )
    c_df = bcuts.extract_pair_crossings(lots_df, known_only=True, include_perp_street_pos=True)
    p01_df = int(np.flatnonzero((lots_df.a == 0) & (lots_df.b == 1))[0])
    m01_df = c_df["pair"] == p01_df
    mid_r_df = grid.to_grid(0.5 * (c_df["w0"][m01_df] + c_df["w1"][m01_df]))[:, 1]
    assert np.any((mid_r_df >= 6.0) & (mid_r_df <= 10.0))   # North St crossing kept
    assert not np.any(mid_r_df >= 16.5)                     # South St 90-deg turn rejected

    # Synthetic text occlusion stamps x_raw & x_txt directly on wall overlaps while preserving x_zbd on overlaps
    # (and works even when system fonts are absent on Linux CI via Pillow default fallback!)
    from sfzmaps.zonereader.codenet import inknet as inknet_mod
    img4 = np.zeros((4, 128, 128), dtype=np.float32)
    img4[1, 60:68, :] = 1.0
    btrain._stamp_text_occlusions(img4, np.array([[64.0, 56.0]], np.float32), np.array([[64.0, 72.0]], np.float32),
                                  np.array([True]), np.random.default_rng(7))
    ov_wall = (img4[3, 60:68, :] > 0.5)
    assert ov_wall.any() and float(img4[1, 60:68, :][ov_wall].max()) > 0.25

    # Local zbd -> blk channel-swap moves wall mass from ch1 into ch2 while keeping ch0 (raw) unchanged
    img_sw = np.zeros((4, 128, 128), dtype=np.float32)
    img_sw[0, 60:68, :] = 1.0
    img_sw[1, 60:68, :] = 1.0
    btrain._swap_zbd_to_blk_gaps(img_sw, np.array([[64.0, 56.0]], np.float32), np.array([[64.0, 72.0]], np.float32),
                                 np.array([True]), np.random.default_rng(5))
    assert float(img_sw[1, 60:68, 56:72].min()) < 0.35 and float(img_sw[2, 60:68, 56:72].max()) > 0.5
    assert np.allclose(img_sw[0, 60:68, :], 1.0)

    # InkNet v4 synthetic tiles work at DEFAULT_TILE_SIZE=320 with fallback font, zero ±45 deg corner clipping,
    # explicit text×zoning_border collisions, and arrows
    t_rng = np.random.default_rng(11)
    overlap_px = 0
    arr_px = 0
    for _ in range(4):
        _, yt = inknet_mod.make_synth_tile(t_rng, size=inknet_mod.DEFAULT_TILE_SIZE, fonts=[inknet_mod._DEFAULT_FONT_TAG])
        assert yt.shape == (inknet_mod.INKNET_CHANNELS, inknet_mod.DEFAULT_TILE_SIZE, inknet_mod.DEFAULT_TILE_SIZE)
        all_t = np.maximum(yt[0], yt[1])
        overlap_px += int(((all_t > 0.5) & (yt[2] > 0.5)).sum())
        arr_px += int(((yt[4] > 0.5) | (yt[5] > 0.5)).sum())
    assert overlap_px > 50 and arr_px > 20

    # Synthetic ArrowNet v5 leader painter stamps raw ONLY (zero-cheat invariant: arr9[1:7] InkNet channels untouched!)
    from sfzmaps.zonereader.codenet import arrow as cmodel
    arr9 = np.zeros((cmodel.ARROW_IN_CH, cmodel.ARROW_RAW_SIZE, cmodel.ARROW_RAW_SIZE), dtype=np.uint8)
    tx, ty, sx, sy, mask_u8 = cmodel._paint_synth_arrow_3ft(arr9, np.random.default_rng(19), distractor=False)
    assert 35.0 <= float(np.hypot(tx, ty)) <= 345.0 and mask_u8.shape == (cmodel.ARROW_RAW_SIZE, cmodel.ARROW_RAW_SIZE)
    assert sx == 0.0 and sy == 0.0  # own-arrow source supervision points cleanly to own box center (0, 0)
    half3 = (cmodel.ARROW_RAW_SIZE - 1) * 0.5
    tc = int(round(half3 + tx / cmodel.ARROW_FT_PER_PX))
    tr = int(round(half3 - ty / cmodel.ARROW_FT_PER_PX))
    assert int(arr9[0, max(0, tr - 2) : tr + 3, max(0, tc - 2) : tc + 3].max()) > 140
    assert int(arr9[1:7].max()) == 0  # never cheats by painting InkNet channels 1..6!
    # Wall-crossing branch: place a zbd wall at +126 ft East & verify tip lands across it without touching zbd
    arr_w = np.zeros((cmodel.ARROW_IN_CH, cmodel.ARROW_RAW_SIZE, cmodel.ARROW_RAW_SIZE), dtype=np.uint8)
    c_mid = cmodel.ARROW_RAW_SIZE // 2
    arr_w[3, c_mid - 50 : c_mid + 50, c_mid + 40 : c_mid + 46] = 255
    zbd_before = arr_w[3].copy()
    crossed = False
    for s_seed in range(10):
        arr_t = arr_w.copy()
        tx_w, ty_w, _, _, _ = cmodel._paint_synth_arrow_3ft(arr_t, np.random.default_rng(100 + s_seed), distractor=False)
        assert np.array_equal(arr_t[3], zbd_before)
        if tx_w > 135.0:
            crossed = True
    assert crossed
    # Distractor mode anchors at neighbor code (>=100 ft) and leaves InkNet channels 1..6 untouched!
    arr_d = np.zeros((cmodel.ARROW_IN_CH, cmodel.ARROW_RAW_SIZE, cmodel.ARROW_RAW_SIZE), dtype=np.uint8)
    arr_d[1, c_mid - 70 : c_mid - 62, c_mid + 60 : c_mid + 68] = 255  # off-center code_txt anchor at (+192, +198) ft
    ch1_before = arr_d[1].copy()
    _, _, ox_d, oy_d, _ = cmodel._paint_synth_arrow_3ft(arr_d, np.random.default_rng(23), distractor=True)
    assert int(arr_d[0].max()) > 140 and np.array_equal(arr_d[1], ch1_before) and float(np.hypot(ox_d, oy_d)) >= 100.0


def test_arrownet_v5_geometry_pertip_voronoi_dedupe_and_guards(tmp_path, monkeypatch):
    """Breakage-detecting tests for ArrowNet v5 single-warp alignment (`align_corners=False`), Euclidean Voronoi
    peak NMS, `source_off` gradient isolation, 4-way TTA equivariance across all K tips, one-owner-per-tip
    dedupe (`0.0` loser), continuous-ink live InkNet training, and checkpoint guards."""
    import math
    import pytest
    import torch
    from sfzmaps.transform import GCP, SheetTransform
    from sfzmaps.zonereader import paths
    from sfzmaps.zonereader.codenet import arrow as cmodel, inknet as inknet_mod, spotter

    # 1. `extract_arrow_crop_7ch` exact `align_corners=False` pixel centers (<= 0.75 ft error)
    tr_id = SheetTransform(
        [
            GCP(0.0, 0.0, 0.0, 1500.0, "manual"),
            GCP(500.0, 0.0, 1500.0, 1500.0, "manual"),
            GCP(0.0, 500.0, 0.0, 0.0, "manual"),
            GCP(500.0, 500.0, 1500.0, 0.0, "manual"),
        ],
        1.0,
    )
    sh_ink = np.zeros((500, 500), dtype=np.uint8)
    sh_l6 = np.zeros((500, 500, 6), dtype=np.uint8)
    yy_s, xx_s = np.meshgrid(np.arange(500, dtype=np.float32), np.arange(500, dtype=np.float32), indexing="ij")
    px_t, py_t = tr_id.to_pixel(np.array([[890.0, 665.0]]))[0]
    g_imp = np.exp(-((xx_s - px_t) ** 2 + (yy_s - py_t) ** 2) / (2.0 * 2.5 ** 2)) * 255.0
    sh_ink[:] = np.clip(np.round(g_imp), 0, 255).astype(np.uint8)
    sh_l6[..., 4] = sh_ink
    c7 = cmodel.extract_arrow_crop_7ch(sh_ink, sh_l6, tr_id, 750.0, 750.0, out_size=cmodel.ARROW_RAW_SIZE)
    assert c7.shape == (cmodel.ARROW_IN_CH, cmodel.ARROW_RAW_SIZE, cmodel.ARROW_RAW_SIZE)
    d_mid = (cmodel.ARROW_RAW_SIZE - 1) * 0.5
    rr_d, cc_d = np.meshgrid(np.arange(cmodel.ARROW_RAW_SIZE, dtype=np.float32), np.arange(cmodel.ARROW_RAW_SIZE, dtype=np.float32), indexing="ij")
    for ch_chk in (0, 5):
        w_c = c7[ch_chk].astype(np.float64)
        gx = ((cc_d * w_c).sum() / w_c.sum() - d_mid) * cmodel.ARROW_FT_PER_PX
        gy = (d_mid - (rr_d * w_c).sum() / w_c.sum()) * cmodel.ARROW_FT_PER_PX
        assert abs(gx - 140.0) <= 0.75 and abs(gy - (-85.0)) <= 0.75, f"ch={ch_chk}: ({gx:.2f},{gy:.2f})"

    # 2. `warp_arrow_batch` exact world-coordinate transform for BOTH 1D `(B,)` and 2D `(B, K)` points
    dx_t, dy_t = 140.0, -85.0
    dx_s, dy_s = -60.0, 95.0
    raw = torch.zeros((2, 2, cmodel.ARROW_RAW_SIZE, cmodel.ARROW_RAW_SIZE))
    cx0 = d_mid + dx_t / cmodel.ARROW_FT_PER_PX
    cy0 = d_mid - dy_t / cmodel.ARROW_FT_PER_PX
    sx_b = d_mid + dx_s / cmodel.ARROW_FT_PER_PX
    sy_b = d_mid - dy_s / cmodel.ARROW_FT_PER_PX
    blob = torch.exp(-((torch.from_numpy(cc_d) - cx0) ** 2 + (torch.from_numpy(rr_d) - cy0) ** 2) / (2.0 * 2.5 ** 2))
    blob2 = torch.exp(-((torch.from_numpy(cc_d) - sx_b) ** 2 + (torch.from_numpy(rr_d) - sy_b) ** 2) / (2.0 * 2.5 ** 2))
    raw[:, 0] = blob
    raw[:, 1] = blob2
    ang = torch.tensor([0.65, -1.92], dtype=torch.float32)
    scl = torch.tensor([1.12, 0.88], dtype=torch.float32)
    jx = torch.tensor([12.0, -15.0], dtype=torch.float32)
    jy = torch.tensor([-9.0, 14.0], dtype=torch.float32)
    flp = torch.tensor([False, True])
    _, uv1 = cmodel.warp_arrow_batch(raw[:, :1], ang, scl, jx, jy, torch.tensor([dx_t, dx_t]), torch.tensor([dy_t, dy_t]), flip_x=flp)
    warped, uv2 = cmodel.warp_arrow_batch(
        raw, ang, scl, jx, jy,
        torch.tensor([[dx_t, dx_s], [dx_t, dx_s]]),
        torch.tensor([[dy_t, dy_s], [dy_t, dy_s]]),
        flip_x=flp,
    )
    assert uv1.shape == (2, 2) and uv2.shape == (2, 2, 2) and torch.allclose(uv1, uv2[:, 0], atol=1e-5)
    o_mid = (cmodel.ARROW_IN_SIZE - 1) * 0.5
    rr_o, cc_o = torch.meshgrid(torch.arange(cmodel.ARROW_IN_SIZE, dtype=torch.float32), torch.arange(cmodel.ARROW_IN_SIZE, dtype=torch.float32), indexing="ij")
    for b in range(2):
        for k_pt in range(2):
            w = warped[b, k_pt]
            ws = w.sum()
            ux = ((cc_o * w).sum() / ws - o_mid) / (cmodel.ARROW_IN_SIZE * 0.5)
            vy = (o_mid - (rr_o * w).sum() / ws) / (cmodel.ARROW_IN_SIZE * 0.5)
            assert abs(float(ux - uv2[b, k_pt, 0])) < 0.015 and abs(float(vy - uv2[b, k_pt, 1])) < 0.015

    # 3. Euclidean Voronoi `decode_multi_tip_uvs`: separates close peaks (`4` cells = `48 ft`) with ZERO mutual pull,
    #    handles 2x2 flat plateaus and near-ties, and respects differentiable `temp`!
    hm2 = torch.full((1, cmodel.ARROW_HM_SIZE, cmodel.ARROW_HM_SIZE), -4.0)
    hm2[0, 14:16, 18:20] = 3.0            # 2x2 flat plateau at NW peak
    hm2[0, 46, 50] = 2.2                  # SE secondary peak
    uvs2, pkz2 = cmodel.decode_multi_tip_uvs(hm2, max_tips=3)
    assert uvs2.shape == (1, 3, 2) and float(pkz2[0, 0]) > 2.9 and float(pkz2[0, 1]) > 2.1 and float(pkz2[0, 2]) < -3.0
    assert float(uvs2[0, 0, 0]) < -0.3 and float(uvs2[0, 0, 1]) > 0.3
    assert float(uvs2[0, 1, 0]) > 0.4 and float(uvs2[0, 1, 1]) < -0.3
    # Two adjacent peaks 4 cells apart (row 30, cols 28 & 32): Voronoi ownership prevents cross-peak pull!
    hm_adj = torch.full((1, cmodel.ARROW_HM_SIZE, cmodel.ARROW_HM_SIZE), -5.0)
    hm_adj[0, 30, 28] = 3.0
    hm_adj[0, 30, 32] = 2.9
    uvs_adj, pkz_adj = cmodel.decode_multi_tip_uvs(hm_adj, max_tips=2)
    u_exp0 = -1.0 + (2 * 28 + 1) / cmodel.ARROW_HM_SIZE
    u_exp1 = -1.0 + (2 * 32 + 1) / cmodel.ARROW_HM_SIZE
    assert abs(float(uvs_adj[0, 0, 0]) - u_exp0) < 0.01 and abs(float(uvs_adj[0, 1, 0]) - u_exp1) < 0.01
    # Near-tie (5e-7) adjacent cells collapse cleanly into 1 peak
    hm_nt = torch.full((1, cmodel.ARROW_HM_SIZE, cmodel.ARROW_HM_SIZE), -4.0)
    hm_nt[0, 20, 20] = 3.0
    hm_nt[0, 20, 21] = 3.0 - 5e-7
    uvs_nt, pkz_nt = cmodel.decode_multi_tip_uvs(hm_nt, max_tips=2)
    assert float(pkz_nt[0, 0]) > 2.9 and float(pkz_nt[0, 1]) < -3.0
    assert float(torch.hypot(uvs_nt[0, 0, 0] - uvs_nt[0, 1, 0], uvs_nt[0, 0, 1] - uvs_nt[0, 1, 1])) * cmodel.ARROW_HALF_FT >= 45.0

    # Smooth single Gaussian bump (`sigma=22 ft` = 1.83 cells, peak +4.0): 3x3 local-max filter MUST reject the
    # entire monotonically-decreasing skirt (no fake secondary peaks 24-48 ft away)!
    rr_h, cc_h = torch.meshgrid(torch.arange(cmodel.ARROW_HM_SIZE, dtype=torch.float32), torch.arange(cmodel.ARROW_HM_SIZE, dtype=torch.float32), indexing="ij")
    hm_g = -4.0 + 8.0 * torch.exp(-((rr_h - 24.0) ** 2 + (cc_h - 36.0) ** 2) / (2.0 * (22.0 / 12.0) ** 2))
    uvs_g, pkz_g = cmodel.decode_multi_tip_uvs(hm_g.unsqueeze(0), max_tips=3)
    assert float(pkz_g[0, 0]) > 3.9 and float(pkz_g[0, 1]) < -3.5

    # 3b. `ArrowNet.score_candidate_tips` strictly isolates `source_off`, `own_tip`, `any_tip` from verifier BCE gradients!
    an_iso = cmodel.ArrowNet(in_ch=cmodel.ARROW_IN_CH, width=8)
    x_iso = torch.zeros((2, cmodel.ARROW_IN_CH, cmodel.ARROW_IN_SIZE, cmodel.ARROW_IN_SIZE))
    with pytest.raises(ValueError, match="expected"):
        an_iso.forward_dense(x_iso[:, :5])
    h_iso, b_iso, own_iso, any_iso, soff_iso = an_iso.forward_dense(x_iso)
    h_iso.retain_grad(); b_iso.retain_grad(); own_iso.retain_grad(); any_iso.retain_grad(); soff_iso.retain_grad()
    ct_i = torch.nn.functional.avg_pool2d(x_iso[:, 1:2], cmodel.ARROW_HM_STRIDE)
    v_log, _ = an_iso.score_candidate_tips(h_iso, b_iso, own_iso, any_iso, soff_iso, ct_i, torch.zeros((2, 3, 2)))
    v_log.sum().backward()
    assert h_iso.grad is not None and float(h_iso.grad.abs().sum()) > 0.0
    assert b_iso.grad is not None and float(b_iso.grad.abs().sum()) > 0.0
    assert own_iso.grad is None and any_iso.grad is None and soff_iso.grad is None

    # 4. `_infer_arrow_tta4` exact 4-way rotation equivariance for BOTH tips AND traced sources across all K tips!
    src_x_t, src_y_t = -90.0, 130.0
    sx0 = d_mid + src_x_t / cmodel.ARROW_FT_PER_PX
    sy0 = d_mid - src_y_t / cmodel.ARROW_FT_PER_PX
    src_blob = torch.exp(-((torch.from_numpy(cc_d) - sx0) ** 2 + (torch.from_numpy(rr_d) - sy0) ** 2) / (2.0 * 2.5 ** 2))

    class _IdealV5Net(torch.nn.Module):
        def peak_temp(self):
            return torch.tensor(1.5)

        def forward_dense(self, x):
            hm_tip = torch.nn.functional.avg_pool2d(x[:, 0:1], cmodel.ARROW_HM_STRIDE).squeeze(1) * 16.0 - 8.0
            hm_src = torch.nn.functional.avg_pool2d(x[:, 1:2], cmodel.ARROW_HM_STRIDE).squeeze(1) * 16.0 - 8.0
            s_uv, _ = cmodel.decode_multi_tip_uvs(hm_src, max_tips=1)
            hl = torch.linspace(-1.0 + 1.0 / cmodel.ARROW_HM_SIZE, 1.0 - 1.0 / cmodel.ARROW_HM_SIZE, cmodel.ARROW_HM_SIZE)
            h_v, h_u = torch.meshgrid(-hl, hl, indexing="ij")
            du = s_uv[:, 0, 0].view(-1, 1, 1) - h_u.unsqueeze(0)
            dv = s_uv[:, 0, 1].view(-1, 1, 1) - h_v.unsqueeze(0)
            h = torch.zeros((x.shape[0], 4, cmodel.ARROW_HM_SIZE, cmodel.ARROW_HM_SIZE))
            b = torch.zeros((x.shape[0], 4, 16, 16))
            return h, b, hm_tip, hm_tip, torch.stack([du, dv], dim=1)

        def score_candidate_tips(self, h, b, own_tip, any_tip, soff, ct_hm, tip_uvs):
            own_z = cmodel._sample_uv_2d(own_tip.unsqueeze(1), tip_uvs).squeeze(-1)
            off_k = cmodel._sample_uv_2d(soff, tip_uvs)
            return own_z, tip_uvs + off_k

    crops_u8 = np.zeros((1, cmodel.ARROW_IN_CH, cmodel.ARROW_RAW_SIZE, cmodel.ARROW_RAW_SIZE), dtype=np.uint8)
    crops_u8[0, 0] = np.clip(np.round(blob.numpy() * 255.0), 0, 255).astype(np.uint8)
    crops_u8[0, 1] = np.clip(np.round(src_blob.numpy() * 255.0), 0, 255).astype(np.uint8)
    z_tta, tips_tta, src_tta = cmodel._infer_arrow_tta4(_IdealV5Net(), crops_u8, torch.device("cpu"))
    assert z_tta.shape == (1, cmodel.ARROW_MAX_TIPS) and tips_tta.shape == (1, cmodel.ARROW_MAX_TIPS, 2) and src_tta.shape == (1, cmodel.ARROW_MAX_TIPS, 2)
    assert abs(float(tips_tta[0, 0, 0]) - dx_t) < 4.5 and abs(float(tips_tta[0, 0, 1]) - dy_t) < 4.5
    assert abs(float(src_tta[0, 0, 0]) - src_x_t) < 4.5 and abs(float(src_tta[0, 0, 1]) - src_y_t) < 4.5

    # 5. Sheet-level `_dedupe_shared_arrow_tips`: suppresses weaker duplicate cleanly to `0.0`,
    #    preserves distinct arrows on adjacent 25-ft SF parcels, ignores NaN aft, and never lets keep=False suppress a winner!
    wx_d = np.array([1000.0, 1100.0, 1500.0, 1000.0, 1000.0])
    wy_d = np.array([2000.0, 1850.0, 2000.0, 2000.0, 2000.0])
    p_d = np.array([0.92, 0.78, 0.81, 0.99, 0.85], dtype=np.float32)
    aft_d = np.array([
        [100.0, -50.0],   # #0 kept winner at tip (1100, 1950)
        [2.0, 98.0],      # #1 duplicate claiming same dot (1102, 1948) -> d=2.8 ft <= 22 ft -> suppressed to 0.0
        [-375.0, -50.0],  # #2 adjacent 25-ft lot at (1125, 1950) -> 25.0 ft away -> preserved!
        [100.0, -50.0],   # #3 higher score 0.99 at same tip BUT keep=False -> MUST NOT suppress #0!
        [np.nan, 0.0],    # #4 non-finite aft -> safely ignored
    ], dtype=np.float32)
    keep_d = np.array([True, True, True, False, True])
    p_clean = cmodel._dedupe_shared_arrow_tips(wx_d, wy_d, p_d, aft_d, keep=keep_d)
    assert p_clean[0] > 0.90 and p_clean[1] == 0.0 and p_clean[2] > 0.80 and p_clean[4] > 0.80

    # 5c. `_promote_active_arrow_tips`: promotes surviving active tips (>=0.50) after dedupe while preserving
    #     slot-0 order on sub-threshold negatives (zero max-of-K inflation on negatives!).
    p_pr = np.array([[0.0, 0.72, 0.88], [0.12, 0.39, 0.05]], dtype=np.float32)
    ft_pr = np.array([
        [[10.0, 0.0], [20.0, 0.0], [30.0, 0.0]],
        [[40.0, 0.0], [50.0, 0.0], [60.0, 0.0]],
    ], dtype=np.float32)
    p_pr_out, ft_pr_out = cmodel._promote_active_arrow_tips(p_pr, ft_pr, 0.50)
    assert np.allclose(p_pr_out[0], [0.88, 0.72, 0.0]) and np.allclose(ft_pr_out[0, 0], [30.0, 0.0])
    assert np.allclose(p_pr_out[1], [0.12, 0.39, 0.05]) and np.allclose(ft_pr_out[1, 0], [40.0, 0.0])

    # 5b. Multi-tip `_dedupe_shared_arrow_tips` (2D `(N, K)`) suppresses only the colliding slot cleanly to `0.0`
    p_m = np.array([[0.92, 0.80, 0.01], [0.75, 0.88, 0.02]], dtype=np.float32)
    aft_m = np.array([
        [[100.0, 0.0], [-100.0, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [0.0, 120.0], [0.0, 0.0]],
    ], dtype=np.float32)
    p_m_clean = cmodel._dedupe_shared_arrow_tips(
        np.array([1000.0, 1100.0]), np.array([2000.0, 2000.0]), p_m, aft_m,
    )
    assert p_m_clean[0, 0] > 0.90 and p_m_clean[0, 1] > 0.75
    assert p_m_clean[1, 0] == 0.0 and p_m_clean[1, 1] > 0.85
    p_1 = cmodel._dedupe_shared_arrow_tips(
        np.array([1000.0]), np.array([2000.0]),
        np.array([[0.90, 0.82, 0.75]], dtype=np.float32),
        np.array([[[100.0, 0.0], [105.0, 0.0], [-100.0, 0.0]]], dtype=np.float32),
    )
    assert p_1[0, 0] > 0.85 and p_1[0, 1] == 0.0 and p_1[0, 2] > 0.70

    # 5c. Synthetic dual-arrow painter touches ONLY `crop[0]` (zero-cheat invariant: InkNet channels 1..6 untouched)
    c_dual = np.zeros((cmodel.ARROW_IN_CH, cmodel.ARROW_RAW_SIZE, cmodel.ARROW_RAW_SIZE), dtype=np.uint8)
    tx1, ty1, tx2, ty2, m_u8 = cmodel._paint_synth_dual_arrow_3ft(c_dual, np.random.default_rng(19))
    assert c_dual[0].max() > 0 and c_dual[1:7].max() == 0 and m_u8.max() > 0
    assert float(np.hypot(tx1 - tx2, ty1 - ty2)) >= 35.0

    # 6. `centernet_focal_loss` handles N_pos=0 and N_pos=1 cleanly with finite non-zero gradients
    tl_neg = torch.full((2, 8, 8), -18.0, requires_grad=True)
    assert torch.isfinite(cmodel.centernet_focal_loss(tl_neg, torch.zeros_like(tl_neg), torch.zeros_like(tl_neg)))
    tl_pos = torch.full((1, 8, 8), -20.0, requires_grad=True)
    gt1, pk1 = torch.zeros_like(tl_pos), torch.zeros_like(tl_pos)
    gt1[0, 3, 4] = 1.0
    pk1[0, 3, 4] = 1.0
    loss1 = cmodel.centernet_focal_loss(tl_pos, gt1, pk1)
    loss1.backward()
    assert torch.isfinite(loss1) and float(tl_pos.grad[0, 3, 4]) < -0.5

    # 7. `_train_one_arrow_fold` runs 2 CPU steps cleanly on 7-ch input with continuous live InkNet v5, updates
    #    ALL 4 dense head channels + `tip_verifier`, verifies `ARROW_RAW_SIZE` zero corner clipping at worst-case REAL_HN,
    #    and refuses missing `ink_net` or wrong channel count!
    raw_half_ft = cmodel.ARROW_RAW_SIZE * 0.5 * cmodel.ARROW_FT_PER_PX
    assert 205.0 + math.sqrt(2.0) * cmodel.ARROW_HALF_FT / 0.92 < raw_half_ft
    an = cmodel.ArrowNet(in_ch=cmodel.ARROW_IN_CH, width=8)
    ink_m = inknet_mod.InkNet(width=8).eval()
    w_before = an.tip_verifier[-1].weight.detach().clone()
    h_before = an.head.weight.detach().clone()
    n_s = 6
    c7_tr = np.zeros((n_s, cmodel.ARROW_IN_CH, cmodel.ARROW_RAW_SIZE, cmodel.ARROW_RAW_SIZE), dtype=np.uint8)
    hl = np.array([0, 0, 0, 0, 1, 1], dtype=np.int64)
    hv = np.array([False, False, False, False, True, True], dtype=bool)
    ih = np.array([False, True, False, True, False, False], dtype=bool)
    idig = np.array([True, False, True, False, True, False], dtype=bool)
    dx_a = np.array([0, 0, 0, 0, 120.0, -95.0], dtype=np.float32)
    dy_a = np.array([0, 0, 0, 0, -60.0, 110.0], dtype=np.float32)
    with pytest.raises(ValueError, match="ink_net"):
        cmodel._train_one_arrow_fold(
            an, c7_tr, hl, hv, ih, dx_a, dy_a, np.ones(n_s, dtype=bool),
            dev=torch.device("cpu"), steps=1, rng=np.random.default_rng(31), ink_net=None,
        )
    with pytest.raises(ValueError, match="ARROW_IN_CH"):
        cmodel._train_one_arrow_fold(
            an, c7_tr[:, :5], hl, hv, ih, dx_a, dy_a, np.ones(n_s, dtype=bool),
            dev=torch.device("cpu"), steps=1, rng=np.random.default_rng(31), ink_net=ink_m,
        )
    cmodel._train_one_arrow_fold(
        an, c7_tr, hl, hv, ih, dx_a, dy_a, np.ones(n_s, dtype=bool),
        dev=torch.device("cpu"), steps=2, rng=np.random.default_rng(31), ink_net=ink_m,
        is_digital_2000=idig,
    )
    assert not torch.equal(w_before, an.tip_verifier[-1].weight)
    for ch_h in range(4):
        assert not torch.equal(h_before[ch_h], an.head.weight[ch_h]), f"dense head ch {ch_h} received zero gradient"
    # Verify `log_peak_temp` receives finite non-zero gradient through `decode_multi_tip_uvs` when refining an off-center peak
    an.zero_grad(set_to_none=True)
    hm_t = torch.full((1, cmodel.ARROW_HM_SIZE, cmodel.ARROW_HM_SIZE), -4.0)
    hm_t[0, 20, 20] = 3.0
    hm_t[0, 20, 21] = 2.0
    dec_t, _ = cmodel.decode_multi_tip_uvs(hm_t, max_tips=1, temp=an.peak_temp())
    ((dec_t[0, 0, 0] - (-0.30)) ** 2).backward()
    assert an.log_peak_temp.grad is not None and torch.isfinite(an.log_peak_temp.grad) and abs(float(an.log_peak_temp.grad)) > 1e-6

    # 7b. `load_or_predict_ink_layers_6ch` round-trips 6-ch PNG cache & ignores stale v3 `_layers.png`-only cache
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    ink_model_dir = tmp_path / "ink_model_v4"
    ink_model_dir.mkdir()
    torch.save({"version": inknet_mod.INKNET_VERSION, "width": 8, "out_ch": inknet_mod.INKNET_CHANNELS, "state_dict": ink_m.state_dict()}, ink_model_dir / "inknet.pt")
    tag_v4 = inknet_mod._inknet_cache_tag(ink_model_dir)
    stale_dir = tmp_path / "_inknet_cache" / tag_v4 / "test-ser"
    stale_dir.mkdir(parents=True)
    # Plant a stale v3-style single `_layers.png` (without `_layers2.png`) and verify it is regenerated cleanly!
    import cv2
    cv2.imwrite(str(stale_dir / "sh01_layers.png"), np.full((32, 32, 3), 255, dtype=np.uint8))
    blank_sh = np.zeros((32, 32), dtype=np.uint8)
    blank_sh[10:14, 6:26] = 255
    l6_a = inknet_mod.load_or_predict_ink_layers_6ch(
        "test-ser", "sh01", blank_sh, ft_per_px=3.0, model_dir=ink_model_dir, device="cpu",
    )
    assert l6_a.shape == (32, 32, 6) and l6_a.dtype == np.uint8
    assert (stale_dir / "sh01_layers.png").is_file() and (stale_dir / "sh01_layers2.png").is_file()
    l6_b = inknet_mod.load_or_predict_ink_layers_6ch(
        "test-ser", "sh01", blank_sh, ft_per_px=3.0, model_dir=ink_model_dir, device="cpu",
    )
    assert np.array_equal(l6_a, l6_b)

    # 8. Checkpoint guards reject stale `arch`, stale `arrow_arch`, and stale `InkNet` version with actionable ValueErrors
    sp = spotter.ZoneSpotter(width=8)
    for f in paths.OCR_FOLDS:
        torch.save({
            "arch": "zonespotter_v2_3ch_aspp",
            "roi_h": spotter.ROI_H,
            "width": 8,
            "vocab_size": ATTN_VOCAB_SIZE,
            "spotter_state": sp.state_dict(),
            "arrow_state": {},
        }, tmp_path / f"codenet_{f}.pt")
    with pytest.raises(ValueError, match="arch="):
        spotter.load_spotter_models(model_dir=tmp_path, device=torch.device("cpu"))
    for f in paths.OCR_FOLDS:
        torch.save({
            "arch": spotter.SPOTTER_ARCH,
            "roi_h": spotter.ROI_H,
            "width": 8,
            "vocab_size": ATTN_VOCAB_SIZE,
            "spotter_state": sp.state_dict(),
            "arrow_state": {},
        }, tmp_path / f"codenet_{f}.pt")
    with pytest.raises(ValueError, match="arrow_arch"):
        spotter.load_spotter_models(model_dir=tmp_path, device=torch.device("cpu"))
    ink_dir = tmp_path / "ink_old"
    ink_dir.mkdir()
    torch.save({"version": 3, "width": 20, "state_dict": {}}, ink_dir / "inknet.pt")
    with pytest.raises(ValueError, match="INKNET_VERSION"):
        inknet_mod.load_inknet(model_dir=ink_dir, device=torch.device("cpu"))


def test_zonespotter_synth_scene_includes_april2000_height_codes():
    from sfzmaps.zonereader.codenet import spotter_model, synth

    gen = synth._SynthSceneGen()
    for code in ("28-X", "65-J", "50-N", "80-130-F", "40-X/85-B", "110-MB", "350-S", "200-400-S"):
        assert code in gen.codes, code
    tile = gen.sample_tile(np.random.default_rng(7))
    assert tile["x"].shape == (spotter_model.SPOTTER_IN_CH, spotter_model.PATCH_PX, spotter_model.PATCH_PX)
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


def test_arrow_benchmark_metrics_and_zero_leakage(tmp_path, monkeypatch):
    import csv
    from pathlib import Path
    import pandas as pd
    from sfzmaps.zonereader import grid, labels, paths
    from sfzmaps.zonereader.codenet import arrow_benchmark, data as data_mod

    # 1. `_lookup_parcel_codes` handles exact parcel, Euclidean near-border fallback (<=16 ft), far street, OOB & NaN
    lot_r = np.full((20, 20), -1, dtype=np.int32)
    lot_r[8:12, 8:12] = 0
    grown_r = np.zeros((20, 20), dtype=np.int32)
    tbl = np.array(["RH-2"], dtype=object)
    # (10.5, 10.5) inside parcel, (13.5, 10.5) 2 px outside -> near, (18.5, 18.5) far street, (-5, 10) OOB, NaN
    pts_w = grid.to_map(np.array([[10.5, 10.5], [13.5, 10.5], [18.5, 18.5], [-5.0, 10.5]]))
    wx_t = np.append(pts_w[:, 0], np.nan)
    wy_t = np.append(pts_w[:, 1], np.nan)
    exact, near, li = arrow_benchmark._lookup_parcel_codes(wx_t, wy_t, lot_r, grown_r, tbl, near_px=4)
    assert exact.tolist() == ["RH-2", "", "", "", ""]
    assert near.tolist() == ["RH-2", "RH-2", "", "", ""]
    assert li.tolist() == [0, -1, -1, -1, -1]

    # 2. `benchmark_human_arrows` filters by `keep_print_mask`, separates `overall_codes_only` vs `not_a_code`, & strips CSV whitespace
    ser = "2000-digital-zoning"
    monkeypatch.setattr(paths, "ZONEREADER_DIR", tmp_path)
    pdir = tmp_path / ser / "prints"
    ldir = tmp_path / ser / "codenet"
    pdir.mkdir(parents=True)
    ldir.mkdir(parents=True)
    pd.DataFrame({
        "sheet": ["sh1", "sh1", "sh1", "sh1", "sh1"],
        "x": [1000.0, 1005.0, 2000.0, 3000.0, 4000.0],
        "y": [1000.0, 1000.0, 2000.0, 3000.0, 4000.0],
    }).to_parquet(pdir / "prints.parquet", index=False)
    # Row 1 at (1005, 1000) is a rejected print (p_not=0.95, p_leader=0.0) that MUST NOT shadow kept row 0!
    np.savez(
        ldir / "scores.npz",
        p_not=np.array([0.05, 0.95, 0.05, 0.05, 0.05], dtype=np.float32),
        top_code=np.array(["RM-1", "RM-1", "P", "RH-2", "NC-1"]),
        p_leader=np.array([0.90, 0.00, 0.80, 0.10, 0.20], dtype=np.float32),
        arrow_ft=np.array([[100.0, 0.0], [0.0, 0.0], [50.0, 50.0], [0.0, 0.0], [90.0, 10.0]], dtype=np.float32),
    )
    monkeypatch.setattr(labels, "assemble_source", lambda s: type("S", (), {"prints_file": pdir / "prints.parquet", "labels_dir": ldir})())
    bcsv = tmp_path / "arrow_benchmark.csv"
    with bcsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "series", "sheet", "wx", "wy", "code", "stratum", "status", "dx_ft", "dy_ft"])
        w.writeheader()
        w.writerow({"id": "a1", "series": ser, "sheet": "sh1", "wx": 1004.0, "wy": 1000.0, "code": "RM-1", "stratum": "exhaustive_sheet", "status": " leader ", "dx_ft": " 110.0 ", "dy_ft": "0.0"})  # TP (err 10ft)
        w.writerow({"id": "a2", "series": ser, "sheet": "sh1", "wx": 2000.0, "wy": 2000.0, "code": "P", "stratum": "flagged_audit", "status": "not_a_code", "dx_ft": "", "dy_ft": ""})               # FP (non-code)
        w.writerow({"id": "a3", "series": ser, "sheet": "sh1", "wx": 3000.0, "wy": 3000.0, "code": "RH-2", "stratum": "exhaustive_sheet", "status": "none", "dx_ft": "", "dy_ft": ""})         # TN
        w.writerow({"id": "a4", "series": ser, "sheet": "sh1", "wx": 4000.0, "wy": 4000.0, "code": "NC-1", "stratum": "missed_outside", "status": "leader", "dx_ft": 90.0, "dy_ft": 10.0})     # FN
    rep = arrow_benchmark.benchmark_human_arrows(csv_path=bcsv)
    assert rep["n_labeled"] == 4 and rep["n_matched"] == 4 and rep["n_not_a_code"] == 1
    assert rep["overall"]["tp"] == 1 and rep["overall"]["fp"] == 1 and rep["overall"]["fn"] == 1
    assert rep["overall_codes_only"]["tp"] == 1 and rep["overall_codes_only"]["fp"] == 0 and rep["overall_codes_only"]["fn"] == 1
    assert rep["overall"]["tip_p50_tp_ft"] == 10.0 and rep["overall"]["tip_within_50ft_tp"] == 1.0
    assert set(rep["by_stratum"].keys()) == {"exhaustive_sheet", "flagged_audit", "missed_outside"}
    assert len(rep["worst_fps"]) == 1 and rep["worst_fps"][0]["id"] == "a2" and rep["worst_fps"][0]["status"] == "not_a_code"
    assert len(rep["worst_fns"]) == 1 and rep["worst_fns"][0]["id"] == "a4"

    # 3. Multi-arrow `labels.arrow_options` emits ALL distinct active target lots + `(own, 1 - max_p, True)`
    #    even when slot 0 was suppressed below threshold while slot 1 survives!
    grown_m = np.full((30, 30), 10, dtype=np.int32)
    grown_m[5:12, 18:25] = 21
    grown_m[18:25, 5:12] = 22
    monkeypatch.setattr(labels.lots_mod, "load_lots", lambda s=None: type("L", (), {"grown": grown_m})())
    p_ctr = grid.to_map(np.array([[15.0, 15.0]]))[0]
    p_t1 = grid.to_map(np.array([[21.0, 8.0]]))[0] - p_ctr
    p_t2 = grid.to_map(np.array([[8.0, 21.0]]))[0] - p_ctr
    pdir2 = tmp_path / "ser_multi" / "prints"
    ldir2 = tmp_path / "ser_multi" / "codenet"
    pdir2.mkdir(parents=True)
    ldir2.mkdir(parents=True)
    pd.DataFrame({
        "sheet": ["sh1", "sh1"],
        "x": [float(p_ctr[0]), float(p_ctr[0])],
        "y": [float(p_ctr[1]), float(p_ctr[1])],
        "lab_lot": [10, 10],
    }).to_parquet(pdir2 / "prints.parquet", index=False)
    np.savez(
        ldir2 / "scores.npz",
        p_not=np.array([0.05, 0.05], dtype=np.float32),
        top_code=np.array(["RH-3", "RM-2"]),
        p_leader=np.array([0.90, 0.05], dtype=np.float32),
        arrow_ft=np.array([[p_t1[0], p_t1[1]], [p_t1[0], p_t1[1]]], dtype=np.float32),
        arrow_tips_ft=np.array([
            [[p_t1[0], p_t1[1]], [p_t2[0], p_t2[1]], [0.0, 0.0]],
            [[p_t1[0], p_t1[1]], [p_t2[0], p_t2[1]], [0.0, 0.0]],
        ], dtype=np.float32),
        arrow_tips_p=np.array([[0.90, 0.78, 0.02], [0.05, 0.84, 0.01]], dtype=np.float32),
    )
    src2 = type("S", (), {"prints_file": pdir2 / "prints.parquet", "labels_dir": ldir2})()
    opts_m = labels.arrow_options("NE", source=src2, series=ser)
    assert set(opts_m.keys()) == {0, 1}
    assert sorted((tl, round(pl, 2), is_own) for tl, pl, is_own in opts_m[0]) == [(10, 0.10, True), (21, 0.90, False), (22, 0.78, False)]
    assert sorted((tl, round(pl, 2), is_own) for tl, pl, is_own in opts_m[1]) == [(10, 0.16, True), (22, 0.84, False)]

    # 4. Multi-arrow `extra_tips` one-to-one recall, secondary FP tracking, non-finite guard, and single-tip error purity
    bcsv2 = tmp_path / "arrow_bench_multi.csv"
    with bcsv2.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "series", "sheet", "wx", "wy", "code", "stratum", "status", "dx_ft", "dy_ft", "extra_tips"])
        w.writeheader()
        w.writerow({
            "id": "m1", "series": ser, "sheet": "sh1",
            "wx": float(p_ctr[0]), "wy": float(p_ctr[1]), "code": "RH-3",
            "stratum": "flagged_audit", "status": "leader",
            "dx_ft": round(float(p_t1[0]), 1), "dy_ft": round(float(p_t1[1]), 1),
            "extra_tips": f"{float(p_t2[0]):.1f},{float(p_t2[1]):.1f};nan,inf",
        })
    monkeypatch.setattr(labels, "assemble_source", lambda s: src2)
    rep_m = arrow_benchmark.benchmark_human_arrows(csv_path=bcsv2)
    assert rep_m["multi_arrow"] == {
        "items": 1, "gt_tips": 2, "matched_tips_50ft": 2, "tip_recall": 1.0,
        "extra_tip_preds": 1, "extra_tip_fps": 0,
    }
    # Many-to-one trap: 1 predicted tip at midpoint of two GT tips 70 ft apart MUST match only 1 of 2!
    pdir3 = tmp_path / "ser_m2o" / "prints"
    ldir3 = tmp_path / "ser_m2o" / "codenet"
    pdir3.mkdir(parents=True)
    ldir3.mkdir(parents=True)
    pd.DataFrame({"sheet": ["sh1", "sh1"], "x": [1000.0, 2000.0], "y": [1000.0, 2000.0]}).to_parquet(pdir3 / "prints.parquet", index=False)
    np.savez(
        ldir3 / "scores.npz",
        p_not=np.array([0.05, 0.05], dtype=np.float32),
        top_code=np.array(["RH-3", "RM-2"]),
        p_leader=np.array([0.90, 0.90], dtype=np.float32),
        arrow_ft=np.array([[0.0, 0.0], [200.0, 0.0]], dtype=np.float32),
        arrow_tips_ft=np.array([[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], [[200.0, 0.0], [0.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
        arrow_tips_p=np.array([[0.90, 0.01, 0.01], [0.90, 0.65, 0.01]], dtype=np.float32),
    )
    src3 = type("S", (), {"prints_file": pdir3 / "prints.parquet", "labels_dir": ldir3})()
    bcsv3 = tmp_path / "arrow_bench_m2o.csv"
    with bcsv3.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "series", "sheet", "wx", "wy", "code", "stratum", "status", "dx_ft", "dy_ft", "extra_tips"])
        w.writeheader()
        w.writerow({"id": "g1", "series": ser, "sheet": "sh1", "wx": 1000.0, "wy": 1000.0, "code": "RH-3", "stratum": "all", "status": "leader", "dx_ft": -35.0, "dy_ft": 0.0, "extra_tips": "35.0,0.0"})
        w.writerow({"id": "g2", "series": ser, "sheet": "sh1", "wx": 2000.0, "wy": 2000.0, "code": "RM-2", "stratum": "all", "status": "leader", "dx_ft": 0.0, "dy_ft": 0.0, "extra_tips": ""})
    monkeypatch.setattr(labels, "assemble_source", lambda s: src3)
    rep_m2o = arrow_benchmark.benchmark_human_arrows(csv_path=bcsv3)
    assert rep_m2o["multi_arrow"] == {
        "items": 1, "gt_tips": 2, "matched_tips_50ft": 1, "tip_recall": 0.5,
        "extra_tip_preds": 1, "extra_tip_fps": 1,
    }
    # Single-tip item g2 has primary err 200 ft (NOT masked by secondary FP tip at 0,0!)
    assert rep_m2o["overall"]["tip_p50_tp_ft"] == 117.5  # median of [35.0, 200.0]

    # 4b. `assemble_quarter_regions` caps multi-arrow vote mass <= 1.0 even across a 3-way merge with `own` (`0.10`)!
    from sfzmaps.zonereader import assemble as asm_mod
    rd_m = labels.Readings(
        lot=np.array([0, 1, 2], dtype=np.int64),
        code=np.array([0, 1, 1], dtype=np.int64),       # print 0 = RH-3 (dual arrow -> lots 1 & 2); prints 1,2 = RM-2
        trust=np.array([0.95, 0.50, 0.50], dtype=np.float64),
        label=np.array([0, 1, 2], dtype=np.int64),
        far=np.array([False, False, False], dtype=bool),
        names=["RH-3", "RM-2"],
    )
    # All open edges (-5.0) so {0, 1, 2} merge: uncapped (0.90 + 0.85 + 0.10) * 0.95 = 1.76 (or 1.10 * 0.95 = 1.045)
    # would beat 2 * 0.50 = 1.00; capped to <= 1.0 * 0.95 = 0.95 < 1.00, RM-2 cleanly wins!
    opts_cap = {0: [(1, 0.90, False), (2, 0.85, False), (0, 0.10, True)]}
    pred_c, _, _, names_c = asm_mod.assemble_quarter_regions(
        3,
        np.array([0, 1], dtype=np.int32),
        np.array([1, 2], dtype=np.int32),
        np.array([-5.0, -5.0], dtype=np.float32),
        rd_m,
        options=opts_cap,
        log=lambda *a, **k: None,
    )
    assert names_c[int(pred_c[1])] == "RM-2" and names_c[int(pred_c[2])] == "RM-2"
    # Verify `_collect_lot_votes`: street-split preserves full `v` in `peak_by_lot`, whereas a `0.50` arrow tip gets `0.50 * v`!
    rd_st_v = labels.Readings(
        lot=np.array([0, 1], dtype=np.int64), code=np.array([0, 0], dtype=np.int64),
        trust=np.array([0.90, 0.90]), label=np.array([0, 0], dtype=np.int64),
        far=np.array([False, True]), names=["RH-1"],
    )
    _, pk_st = asm_mod._collect_lot_votes(2, rd_st_v)
    assert abs(float(pk_st[0][0]) - 0.90) < 1e-6 and abs(float(pk_st[1][0]) - 0.90) < 1e-6
    rd_ar_v = labels.Readings(
        lot=np.array([0], dtype=np.int64), code=np.array([0], dtype=np.int64),
        trust=np.array([0.90]), label=np.array([0], dtype=np.int64),
        far=np.array([False]), names=["RH-1"],
    )
    _, pk_ar = asm_mod._collect_lot_votes(2, rd_ar_v, options={0: [(1, 0.50, False), (0, 0.50, True)]})
    assert abs(float(pk_ar[1][0]) - 0.45) < 1e-6

    # 4c. `labels.readings` suppresses opposite-side street copy when ANY tip in `arrow_tips_p` is >= 0.50 (even if p_leader < 0.50)!
    pdir_st = tmp_path / "ser_st" / "prints"
    ldir_st = tmp_path / "ser_st" / "codenet"
    pdir_st.mkdir(parents=True)
    ldir_st.mkdir(parents=True)
    pd.DataFrame({
        "sheet": ["sh1"], "x": [1000.0], "y": [1000.0], "lab_lot": [0], "opp_lot": [1],
        "street": [True], "dist_ft": [10.0],
    }).to_parquet(pdir_st / "prints.parquet", index=False)
    np.savez(
        ldir_st / "scores.npz",
        p_not=np.array([0.05], dtype=np.float32),
        top_code=np.array(["RH-2"]),
        top_prob=np.array([0.95], dtype=np.float32),
        p_leader=np.array([0.20], dtype=np.float32),
        arrow_ft=np.array([[0.0, 0.0]], dtype=np.float32),
        arrow_tips_ft=np.array([[[0.0, 0.0], [100.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
        arrow_tips_p=np.array([[0.20, 0.82, 0.01]], dtype=np.float32),
    )
    src_st = type("S", (), {"prints_file": pdir_st / "prints.parquet", "labels_dir": ldir_st})()
    monkeypatch.setattr(labels, "_opposite_street_lots", lambda df_, lots_: np.array([1], dtype=np.int64))
    rd_sup = labels.readings("NW", source=src_st, series=ser)
    assert len(rd_sup.lot) == 1 and int(rd_sup.lot[0]) == 0
    # Control: when all tips < 0.50, opposite-side street copy IS emitted (lot 0 + far lot 1)!
    np.savez(
        ldir_st / "scores.npz",
        p_not=np.array([0.05], dtype=np.float32),
        top_code=np.array(["RH-2"]),
        top_prob=np.array([0.95], dtype=np.float32),
        p_leader=np.array([0.20], dtype=np.float32),
        arrow_ft=np.array([[0.0, 0.0]], dtype=np.float32),
        arrow_tips_ft=np.array([[[0.0, 0.0], [100.0, 0.0], [0.0, 0.0]]], dtype=np.float32),
        arrow_tips_p=np.array([[0.20, 0.10, 0.01]], dtype=np.float32),
    )
    rd_unsup = labels.readings("NW", source=src_st, series=ser)
    assert sorted(rd_unsup.lot.tolist()) == [0, 1]

    # 4d. Symmetric `extra_tip_fps` (`[WRONG, HIT]` == `[HIT, WRONG]` == 1) + multi-tip `parcel_hit` when slot 0 is NaN!
    pdir4 = tmp_path / "ser_sym" / "prints"
    ldir4 = tmp_path / "ser_sym" / "codenet"
    lotdir4 = tmp_path / "ser_sym" / "lots"
    pdir4.mkdir(parents=True); ldir4.mkdir(parents=True); lotdir4.mkdir(parents=True)
    g_xy0, g_xy1, g_xy2 = grid.to_map(np.array([[10.5, 10.5], [20.5, 10.5], [10.5, 20.5]]))
    grown4 = np.full((32, 32), -1, dtype=np.int32)
    grown4[10, 10] = 0; grown4[10, 20] = 1; grown4[20, 10] = 2
    np.savez(lotdir4 / "lots.npz", grown=grown4)
    dx1, dy1 = float(g_xy1[0] - g_xy0[0]), float(g_xy1[1] - g_xy0[1])
    dx2, dy2 = float(g_xy2[0] - g_xy0[0]), float(g_xy2[1] - g_xy0[1])
    pd.DataFrame({"sheet": ["sh1", "sh2", "sh3"], "x": [float(g_xy0[0])] * 3, "y": [float(g_xy0[1])] * 3}).to_parquet(pdir4 / "prints.parquet", index=False)
    np.savez(
        ldir4 / "scores.npz",
        p_not=np.array([0.05, 0.05, 0.05], dtype=np.float32),
        top_code=np.array(["RH-3", "RH-2", "RH-1"]),
        p_leader=np.array([0.92, 0.85, 0.10], dtype=np.float32),
        arrow_ft=np.array([[300.0, 300.0], [np.nan, np.nan], [0.0, 0.0]], dtype=np.float32),
        arrow_tips_ft=np.array([
            [[300.0, 300.0], [dx1, dy1], [0.0, 0.0]],     # slot0=WRONG (0.92), slot1=HIT (0.80) -> symmetric extra_tip_fps = 1!
            [[np.nan, np.nan], [dx2, dy2], [0.0, 0.0]],   # slot0=NaN, slot1=HIT -> parcel_hit must still check slot1!
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],         # TN negative
        ], dtype=np.float32),
        arrow_tips_p=np.array([[0.92, 0.80, 0.01], [0.85, 0.80, 0.01], [0.10, 0.01, 0.01]], dtype=np.float32),
    )
    src4 = type("S", (), {"prints_file": pdir4 / "prints.parquet", "labels_dir": ldir4})()
    bcsv4 = tmp_path / "arrow_bench_sym.csv"
    with bcsv4.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "series", "sheet", "wx", "wy", "code", "stratum", "status", "dx_ft", "dy_ft", "extra_tips"])
        w.writeheader()
        w.writerow({"id": "s1", "series": ser, "sheet": "sh1", "wx": float(g_xy0[0]), "wy": float(g_xy0[1]), "code": "RH-3", "stratum": "exhaustive_sheet", "status": "leader", "dx_ft": dx1, "dy_ft": dy1, "extra_tips": f"{dx2:.2f},{dy2:.2f}"})
        w.writerow({"id": "s2", "series": ser, "sheet": "sh2", "wx": float(g_xy0[0]), "wy": float(g_xy0[1]), "code": "RH-2", "stratum": "exhaustive_sheet", "status": "leader", "dx_ft": dx1, "dy_ft": dy1, "extra_tips": f"{dx2:.2f},{dy2:.2f}"})
        w.writerow({"id": "s3", "series": ser, "sheet": "sh3", "wx": float(g_xy0[0]), "wy": float(g_xy0[1]), "code": "RH-1", "stratum": "exhaustive_sheet", "status": "none", "dx_ft": "", "dy_ft": "", "extra_tips": ""})
    monkeypatch.setattr(labels, "assemble_source", lambda s: src4)
    monkeypatch.setattr(paths, "zonereader_dir", lambda s: tmp_path / "ser_sym")
    rep4 = arrow_benchmark.benchmark_human_arrows(csv_path=bcsv4)
    assert rep4["multi_arrow"]["extra_tip_fps"] == 1
    assert rep4["overall"]["tip_parcel_hit_all_pos"] == 1.0
    assert rep4["by_stratum"]["exhaustive_sheet"]["prev_weighted_precision_at_0.50"] == 1.0
    assert rep4["by_stratum"]["exhaustive_sheet"]["prev_weighted_f1_at_0.50"] == 1.0

    # 5. Zero-leakage invariant: `codenet/data.py` MUST NOT read `arrow_benchmark.csv` into training!
    assert "arrow_benchmark.csv" not in Path(data_mod.__file__).read_text()




