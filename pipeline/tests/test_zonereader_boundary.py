"""Breakage-detecting tests for `WallMapNet`, `boundary/cuts`, `walls`, and `InkNet`."""
from __future__ import annotations

import cv2
import numpy as np
import torch

from sfzmaps.zonereader import grid, lots as lots_mod, paths, runs, walls
from sfzmaps.zonereader.boundary import cuts as bcuts, model as bmodel, train as btrain
from sfzmaps.zonereader.codenet import inknet


def test_wallmapnet_residual_zbd_and_length_invariant_crossing_logits():
    net = bmodel.WallMapNet(in_channels=4, width=8).eval()
    x = torch.zeros(1, 4, 64, 64)
    x[:, 1, :, 32:35] = 0.95  # vertical 3-px InkNet zbd wall at x=32..34
    with torch.no_grad():
        logits = net(x)
    assert logits.shape == (1, 1, 64, 64)
    # At init (head=0, zbd_scale=0.5), WallMapNet preserves InkNet zbd high on wall and negative off wall
    assert float(logits[0, 0, 20, 33]) > 1.0 and float(logits[0, 0, 20, 10]) < -1.0

    # Length invariance: 10-px and 20-px background crossings produce identical logits
    b_idx = torch.tensor([0, 0], dtype=torch.long)
    ys = torch.full((2, 50), 20, dtype=torch.long)
    xs = torch.zeros((2, 50), dtype=torch.long)
    xs[0, :10] = torch.arange(5, 15)
    xs[1, :50] = torch.arange(5, 55)
    valid = torch.zeros((2, 50), dtype=torch.bool)
    valid[0, :10] = True
    valid[1, :20] = True
    c_off = bmodel.crossing_logits(logits, b_idx, ys, xs, valid)
    assert abs(float(c_off[0] - c_off[1])) < 1e-4

    # Crossing the 3-px wall at x=32..34 yields a strongly positive logit
    valid[1, :50] = True
    c_wall = bmodel.crossing_logits(logits, b_idx, ys, xs, valid)
    assert float(c_wall[1]) > 1.0 and float(c_wall[0]) < -1.0


def test_walls_score_pairs_zero_crossings_neutral_and_1px_spike_vs_wall():
    # Zero-crossing wide-gap pair gets neutral crossing logits (0.0), never open-interior (-6.9)
    lot_r = np.full((16, 16), -1, dtype=np.int32)
    lot_r[2:6, 2:6] = 0
    lot_r[10:14, 10:14] = 1
    grown = np.where(np.arange(16)[:, None] < 8, 0, 1).astype(np.int32)
    wg = np.zeros((16, 16), dtype=np.float32)
    wg[7:9, :] = 1.0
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

    # 1-px spacing: top3 distinguishes a 1-px spike from a 3-px wall, and 400-ft crossings still hit a 1-px wall
    wg2 = np.zeros((16, 120), dtype=np.float32)
    wg2[4, 4] = 0.95        # 1-px spike on short touching crossing (cols 2..6)
    wg2[10, 2:5] = 0.95     # 3-px wall on short touching crossing (cols 1..6)
    wg2[14, 60] = 0.95      # 1-px wall in middle of 400-ft wide crossing (cols 5..105)
    lot2 = np.full((16, 120), -1, dtype=np.int32)
    lot2[:, 0:2] = 0
    lot2[:, 118:120] = 1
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
    assert X3[0, 2] > 2.5 and X3[0, 4] < 0.0
    assert X3[1, 2] > 2.5 and abs(float(X3[1, 2] - X3[1, 4])) < 1e-4
    assert X3[2, h3 + 2] > 2.5


def test_walls_build_marks_unmapped_pairs_nan_and_excludes_from_calibration(tmp_path, monkeypatch):
    """Pairs touching unmapped parcels (missing sheet) must be written as `NaN` in `walls_<q>.npz`
    and excluded from `fit_quarter` training/held-out counts so missing sheets never distort calibration."""
    # 4 lots across 4 rows of a 32x16 grid: lots 0, 1, 2 mapped (east wall between 1 and 2); lot 3 unmapped
    lr = np.full((32, 16), -1, dtype=np.int32)
    lr[0:8, :] = 0
    lr[8:16, :] = 1
    lr[16:24, :] = 2
    lr[24:32, :] = 3
    pairs = lots_mod.neighbour_pairs(lr, lr)
    # Write real lots.npz on disk (no `load_lots` mock!) for both 2000 and 1996 transfer series
    for ser_i in (paths.SERIES_2000, "1996-2000-zoning"):
        ldir = tmp_path / ser_i / "lots"
        ldir.mkdir(parents=True)
        np.savez(
            ldir / "lots.npz",
            lot=lr, grown=lr, pairs=pairs,
            scored=np.array([True, True, True, False]),
            known=np.array([True, True, True, True]),
            quarter=np.array([0, 0, 1, 1], dtype=np.int8),
            table=np.array(["RH-1", "RH-1", "NC-1", "RH-1"]),
        )
    wg = np.zeros((32, 16), dtype=np.float32)
    wg[15:17, :] = 0.95  # wall between lot 1 (RH-1) and lot 2 (NC-1)
    mapped = np.zeros((32, 16), dtype=bool)
    mapped[:24, :] = True  # lot 3 (rows 24..31) is unmapped!

    def _deterministic_wall_grid(series, q_name, model_dir, shape, *, device=None, maps_dir=None):
        assert shape == (32, 16) and q_name in paths.QUARTERS
        return wg, mapped

    monkeypatch.setattr(paths, "SERIES", paths.SERIES_2000)
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    monkeypatch.setattr(paths, "LOTS_DIR", tmp_path / paths.SERIES_2000 / "lots")
    monkeypatch.setattr(runs, "WALLS_DIR", tmp_path / paths.SERIES_2000 / "walls")
    monkeypatch.setattr(walls, "infer_wall_grid", _deterministic_wall_grid)

    ev = walls.build_walls(device="cpu")
    p_unmapped = int(np.flatnonzero((pairs[:, 0] == 2) & (pairs[:, 1] == 3))[0])
    p_open = int(np.flatnonzero((pairs[:, 0] == 0) & (pairs[:, 1] == 1))[0])
    p_wall = int(np.flatnonzero((pairs[:, 0] == 1) & (pairs[:, 1] == 2))[0])

    # Every quarter must write NaN on unmapped pair (2, 3) and finite odds on mapped pairs
    for q in paths.QUARTERS:
        lo = np.load(runs.WALLS_DIR / f"walls_{q}.npz")["lo_ab"]
        assert np.isnan(lo[p_unmapped])
        assert np.isfinite(lo[p_open]) and np.isfinite(lo[p_wall])
    # Quarter `ne` (q=1) has pair (2, 3) inside q=1, but since lot 3 is unmapped it must have 0 held-out pairs
    assert ev["quarters"]["ne"]["held_out_pairs"] == 0
    # Quarter `sw` (q=2) trains on mapped pairs (0,1) & (1,2) only (excludes unmapped (2,3)) -> 2 training pairs
    assert ev["quarters"]["sw"]["training_pairs"] == 2
    assert (runs.WALLS_DIR / "weights.npz").is_file()
    assert walls.default_weights_file("1996-2000-height") == runs.WALLS_DIR / "weights.npz"
    assert walls.default_weights_file("1996-2000-zoning") == runs.WALLS_DIR / "weights.npz"

    # Transfer mode (non-2000 series): applies 2000 weights, preserves NaN on unmapped pairs, rejects wrong feature count
    monkeypatch.setattr(paths, "SERIES", "1996-2000-zoning")
    monkeypatch.setattr(paths, "LOTS_DIR", tmp_path / "1996-2000-zoning" / "lots")
    w_dir_96 = tmp_path / "1996-2000-zoning" / "walls"
    monkeypatch.setattr(runs, "WALLS_DIR", w_dir_96)
    ev_96 = walls.build_walls(device="cpu")
    assert ev_96["series"] == "1996-2000-zoning" and not (w_dir_96 / "weights.npz").exists()
    lo_96 = np.load(w_dir_96 / "walls_nw.npz")["lo_ab"]
    assert np.isnan(lo_96[p_unmapped]) and np.isfinite(lo_96[p_open]) and np.isfinite(lo_96[p_wall])
    bad_w = tmp_path / "bad_weights.npz"
    np.savez(bad_w, weights=np.zeros((4, 3), dtype=np.float64))
    import pytest
    with pytest.raises(ValueError, match="weights shape mismatch"):
        walls.build_walls(device="cpu", weights_file=bad_w)


def test_infer_wall_grid_runs_real_wallmapnet_and_projects_to_city_grid(tmp_path, monkeypatch):
    """End-to-end `walls.infer_wall_grid` with ZERO function mocks: runs real `WallMapNet`, real `InkNet`,
    real scan/frame/transform loading, and projects sheet probabilities onto the 4 ft/px city grid."""
    import json
    from sfzmaps import config
    from sfzmaps.frame import data as frame_data
    from sfzmaps.transform import GCP, SheetTransform
    from sfzmaps.zonereader import grid

    ser, sh = "2000-digital-zoning", "s01"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(frame_data, "WORK", tmp_path / "work")
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "data" / "zonereader")
    ink_mdir = tmp_path / "models_ink"
    b_mdir = tmp_path / "models_boundary"
    ink_mdir.mkdir(); b_mdir.mkdir()
    monkeypatch.setattr(paths, "INKNET_MODEL_DIR", ink_mdir)

    # Real InkNet + WallMapNet checkpoints on disk
    inet = inknet.InkNet(width=4).eval()
    torch.save({
        "state_dict": inet.state_dict(), "width": 4, "out_ch": inknet.INKNET_CHANNELS,
        "version": inknet.INKNET_VERSION, "ft_per_px": inknet.INKNET_FT_PER_PX,
    }, ink_mdir / "inknet.pt")
    inknet._MODEL_CACHE.clear()
    wnet = bmodel.WallMapNet(in_channels=4, width=8).eval()
    torch.save({"arch": "wallmapnet_v2_4ch_gn", "in_channels": 4, "width": 8, "state_dict": wnet.state_dict()}, b_mdir / "boundary_nw.pt")

    # Real 64x64 sheet covering the west half of a 32x32 city grid (east half must stay unmapped!)
    wx0, wy1 = grid.X0 + 8.0, grid.Y1 - 8.0
    tr = SheetTransform(
        [GCP(0.0, 0.0, wx0, wy1, "manual"), GCP(64.0, 0.0, wx0 + 56.0, wy1, "manual"),
         GCP(0.0, 64.0, wx0, wy1 - 112.0, "manual"), GCP(64.0, 64.0, wx0 + 56.0, wy1 - 112.0, "manual")],
        1.0,
    )
    (tmp_path / "data" / "warp" / ser / sh).mkdir(parents=True)
    (tmp_path / "data" / "warp" / ser / sh / "transform.json").write_text(json.dumps(tr.to_json()))
    (tmp_path / "work" / ser / sh).mkdir(parents=True)
    pg = np.full((64, 64), 255, dtype=np.uint8)
    pg[28:36, :] = 0
    cv2.imwrite(str(tmp_path / "work" / ser / sh / "page.png"), pg)
    (tmp_path / "data" / "frame" / ser / sh).mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "data" / "frame" / ser / sh / "outside.png"), np.zeros((64, 64), dtype=np.uint8))

    maps_dir = tmp_path / "maps_cache"
    wg, mapped = walls.infer_wall_grid(ser, "nw", b_mdir, (32, 32), device="cpu", maps_dir=maps_dir)
    assert wg.shape == (32, 32) and mapped.shape == (32, 32)
    assert mapped[:, 3:14].any() and not mapped[:, 20:].any()
    assert float(wg[mapped].min()) >= 0.0 and float(wg[mapped].max()) <= 1.0
    assert float(wg[~mapped].max()) == 0.0
    assert (maps_dir / "nw" / f"{sh}.png").is_file()
    inknet._MODEL_CACHE.clear()


def test_extract_pair_crossings_perp_street_and_corner_and_through_lot_rejection():
    def _grid4(codes4):
        lr = np.full((16, 16), -1, dtype=np.int32)
        lr[0:6, 0:8] = 0; lr[0:6, 8:16] = 1
        lr[10:16, 0:8] = 2; lr[10:16, 8:16] = 3
        gr = np.where(np.arange(16)[:, None] < 8, np.where(np.arange(16)[None, :] < 8, 0, 1),
                      np.where(np.arange(16)[None, :] < 8, 2, 3)).astype(np.int32)
        pairs = lots_mod.neighbour_pairs(lr, gr)
        return lots_mod.Lots(
            lot=lr, grown=gr, a=pairs[:, 0], b=pairs[:, 1], touching=pairs[:, 2], street=pairs[:, 3],
            scored=np.ones(4, bool), known=np.ones(4, bool), quarter=np.zeros(4, np.int8), codes=np.array(codes4),
        )

    lots_thru = _grid4(["RH-1", "NC-1", "RH-1", "NC-1"])
    lots_turn = _grid4(["RH-1", "NC-1", "RH-1", "RH-1"])
    c_thru = bcuts.extract_pair_crossings(lots_thru, known_only=True, include_perp_street_pos=True)
    c_turn = bcuts.extract_pair_crossings(lots_turn, known_only=True, include_perp_street_pos=True)
    mid_r_thru = grid.to_grid(0.5 * (c_thru["w0"] + c_thru["w1"]))[:, 1]
    assert np.any((mid_r_thru >= 6.0) & (mid_r_thru <= 10.0) & c_thru["says"])
    p01_turn = int(np.flatnonzero((lots_turn.a == 0) & (lots_turn.b == 1))[0])
    m01_turn = c_turn["pair"] == p01_turn
    assert m01_turn.any() and np.all(grid.to_grid(0.5 * (c_turn["w0"][m01_turn] + c_turn["w1"][m01_turn]))[:, 1] < 6.5)

    # Corner-lot rejection: border turns 90 deg down South St -> no in-street positive crossings in South St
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
    assert m01_c.any() and np.all(grid.to_grid(0.5 * (c_corner["w0"][m01_c] + c_corner["w1"][m01_c]))[:, 1] < 6.5)

    # Double-frontage through-lot: crosses North St (rows 6..9), turns 90 deg on South St (rows 16..19)
    lr_df = np.full((26, 16), -1, dtype=np.int32)
    lr_df[0:6, 0:8] = 2; lr_df[0:6, 8:16] = 3
    lr_df[10:16, 0:8] = 0; lr_df[10:16, 8:16] = 1
    lr_df[20:26, 0:8] = 4; lr_df[20:26, 8:16] = 5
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
    assert m01_df.any()
    mid_r_df = grid.to_grid(0.5 * (c_df["w0"][m01_df] + c_df["w1"][m01_df]))[:, 1]
    assert np.any((mid_r_df >= 6.0) & (mid_r_df <= 10.0) & c_df["says"][m01_df])
    assert not np.any(mid_r_df >= 16.5)


def test_boundary_train_augmentations_occlusion_and_zbd_to_blk_swap():
    img4 = np.zeros((4, 128, 128), dtype=np.float32)
    img4[1, 60:68, :] = 1.0
    btrain._stamp_text_occlusions(
        img4, np.array([[64.0, 56.0]], np.float32), np.array([[64.0, 72.0]], np.float32),
        np.array([True]), np.random.default_rng(7),
    )
    ov_wall = img4[3, 60:68, :] > 0.5
    assert ov_wall.any() and float(img4[1, 60:68, :][ov_wall].max()) > 0.25
    assert float(img4[0, 60:68, :][ov_wall].max()) > 0.5  # raw channel stamped alongside txt channel

    img_sw = np.zeros((4, 128, 128), dtype=np.float32)
    img_sw[0, 60:68, :] = 1.0
    img_sw[1, 60:68, :] = 1.0
    btrain._swap_zbd_to_blk_gaps(
        img_sw, np.array([[64.0, 56.0]], np.float32), np.array([[64.0, 72.0]], np.float32),
        np.array([True]), np.random.default_rng(5),
    )
    assert float(img_sw[1, 60:68, 56:72].min()) < 0.35 and float(img_sw[2, 60:68, 56:72].max()) > 0.5
    assert np.allclose(img_sw[0, 60:68, :], 1.0)


def test_inknet_prediction_tiling_cache_roundtrip_and_synth_tiles(tmp_path, monkeypatch):
    net = inknet.InkNet(width=8).eval()
    ink = np.zeros((200, 200), dtype=np.uint8)
    ink[40:160, 100:104] = 255
    ink[90:115, 80:120] = 255

    # Non-ink pixels are strictly zeroed across both 3-ch and 6-ch tiled predictions
    txt, zbd, blk = inknet.predict_ink_layers(net, ink, ft_per_px=3.0, device=torch.device("cpu"), tile=128, overlap=32)
    for arr in (txt, zbd, blk):
        assert arr.shape == ink.shape and arr.dtype == np.uint8
        assert arr[ink <= inknet.INKNET_PAPER_CUTOFF].max() == 0
    l6 = inknet.predict_ink_layers_6ch(net, ink, ft_per_px=3.0, device=torch.device("cpu"), tile=128, overlap=32)
    assert l6.shape == (200, 200, inknet.INKNET_CHANNELS) and l6[ink <= inknet.INKNET_PAPER_CUTOFF].max() == 0

    # Blank sheet returns exact zeros across scaling
    z1, z2, z3 = inknet.predict_ink_layers(net, np.zeros((64, 64), dtype=np.uint8), ft_per_px=1.5, device=torch.device("cpu"))
    assert z1.max() == 0 and z2.max() == 0 and z3.max() == 0

    # Synthetic tiles stay masked to ink pixels and exercise text×border collisions + arrows even with fallback font
    t_rng = np.random.default_rng(11)
    overlap_px = arr_px = 0
    for _ in range(4):
        raw, yt = inknet.make_synth_tile(t_rng, size=inknet.DEFAULT_TILE_SIZE, fonts=[inknet._DEFAULT_FONT_TAG])
        assert raw.shape == (1, inknet.DEFAULT_TILE_SIZE, inknet.DEFAULT_TILE_SIZE)
        assert yt.shape == (inknet.INKNET_CHANNELS, inknet.DEFAULT_TILE_SIZE, inknet.DEFAULT_TILE_SIZE)
        assert ((yt > 0.5) & (raw <= inknet.INKNET_PAPER_CUTOFF / 255.0)).sum() == 0
        overlap_px += int(((np.maximum(yt[0], yt[1]) > 0.5) & (yt[2] > 0.5)).sum())
        arr_px += int(((yt[4] > 0.5) | (yt[5] > 0.5)).sum())
    assert overlap_px > 50 and arr_px > 20

    # 6-ch PNG cache round-trip + stale single-file cache regeneration
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    mdir = tmp_path / "ink_model"
    mdir.mkdir()
    torch.save(
        {"version": inknet.INKNET_VERSION, "width": 8, "out_ch": inknet.INKNET_CHANNELS, "state_dict": net.state_dict()},
        mdir / "inknet.pt",
    )
    tag = inknet._inknet_cache_tag(mdir)
    cdir = tmp_path / "_inknet_cache" / tag / "test-ser"
    cdir.mkdir(parents=True)
    cv2.imwrite(str(cdir / "sh01_layers.png"), np.full((32, 32, 3), 255, dtype=np.uint8))  # stale half-cache
    sh_ink = np.zeros((32, 32), dtype=np.uint8)
    sh_ink[10:14, 6:26] = 255
    l6_a = inknet.load_or_predict_ink_layers_6ch("test-ser", "sh01", sh_ink, ft_per_px=3.0, model_dir=mdir, device="cpu")
    assert (cdir / "sh01_layers.png").is_file() and (cdir / "sh01_layers2.png").is_file()
    assert l6_a[sh_ink <= inknet.INKNET_PAPER_CUTOFF].max() == 0  # regenerated cleanly, not stale all-255 cache
    l6_b = inknet.load_or_predict_ink_layers_6ch("test-ser", "sh01", sh_ink, ft_per_px=3.0, model_dir=mdir, device="cpu")
    assert np.array_equal(l6_a, l6_b)
