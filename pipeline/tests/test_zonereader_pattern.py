"""Breakage-detecting tests for `PatternNet` (1921–1948), multi-zone splitting, temporal blending, and reviews."""
from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
from PIL import Image
import shapely
import torch

from sfzmaps.transform import GCP, SheetTransform
from sfzmaps.zonereader import grid, paths, reviews, temporal
from sfzmaps.zonereader.pattern import data as pdata, infer as pinfer, split as psplit, train as ptrain
from sfzmaps.zonereader.pattern.model import CLASSES, N_CLASSES


def test_pattern_supervision_weights_same_zone_streets_and_cross_zone_seams():
    h, w = 80, 80
    lbl = np.full((h, w), 1, dtype=np.uint8)  # 2R everywhere
    st = np.zeros((h, w), dtype=np.float32)
    ed = np.zeros((h, w), dtype=np.float32)
    st[35:45, :] = 0.85
    w_same = ptrain._supervision_weights(lbl, st, ed)
    assert float(w_same[40, 40]) == 0.5  # same-zone street supervised at 0.5
    assert float(w_same[10, 10]) == 1.0

    # Cross-zone street (2R north, C south): street band ignored (weight 0)
    lbl[40:, :] = 2
    w_cross = ptrain._supervision_weights(lbl, st, ed)
    assert float(w_cross[40, 40]) == 0.0
    assert float(w_cross[10, 10]) == 1.0 and float(w_cross[70, 10]) == 1.0


def test_pattern_fold_train_mask_keeps_rare_class_sole_provider():
    def _tile(q: int, cls: int, n_pts: int) -> ptrain._LabeledTile:
        pts = [(np.empty(0, np.int32), np.empty(0, np.int32)) for _ in range(N_CLASSES)]
        pts[cls] = (np.zeros(n_pts, np.int32), np.zeros(n_pts, np.int32))
        return ptrain._LabeledTile("t", "1921", "s", q, 0, 0, 16, 0, np.zeros((16, 16), np.uint8), pts)

    # Two SE tiles with class 5 (U), none elsewhere: holding out SE keeps first in train, holds out last
    tiles = [_tile(0, 0, 100), _tile(1, 1, 100), _tile(3, 5, 80), _tile(3, 5, 80)]
    assert ptrain._fold_train_mask(tiles, held_q=3).tolist() == [True, True, True, False]
    assert ptrain._fold_train_mask(tiles, held_q=0).tolist() == [False, True, True, True]


def test_train_pattern_runs_end_to_end_cpu_and_records_strict_holdout(tmp_path, monkeypatch):
    """End-to-end 1-step CPU training test of `train_pattern`: verifies dataset loading, quarter holdout
    bookkeeping (`strict_holdout` / `borrowed_tiles`), checkpoint persistence, and `training.json`."""
    adir = tmp_path / "pattern_areas"
    adir.mkdir()
    sz = 64
    tiles_meta = []
    idx_lines = ["id,status"]
    for qi in range(4):
        tid = f"t_q{qi}"
        ox = (qi % 2) * sz
        oy = (qi // 2) * sz
        # Two classes per tile so all quarters share classes (strict holdout for every fold)
        mask = np.zeros((sz, sz), dtype=np.uint8)
        mask[:, sz // 2 :] = 1
        Image.fromarray(mask, mode="L").save(adir / f"{tid}.png")
        tiles_meta.append({"id": tid, "series": "1921", "sheet": "s01", "quarter": qi, "x0": ox, "y0": oy, "size_px": sz})
        idx_lines.append(f"{tid},ok")
    (adir / "tiles.json").write_text(json.dumps(tiles_meta))
    (adir / "index.csv").write_text("\n".join(idx_lines) + "\n")

    yy, xx = np.mgrid[0:256, 0:256]
    fake_sheet = {
        "lum": ((xx + yy) % 256).astype(np.uint8),
        "street": np.zeros((256, 256), dtype=np.uint8),
        "edge": np.zeros((256, 256), dtype=np.uint8),
    }
    monkeypatch.setattr(pdata, "normalize_sheet_channels", lambda era, sh: fake_sheet)

    out_dir = tmp_path / "pattern_model"
    summary = ptrain.train_pattern(
        out_dir=out_dir, areas_dir=adir, device="cpu", steps=1, batch_size=2, width=8, seed=7,
    )
    assert summary["total_tiles"] == 4
    for q in paths.QUARTERS:
        assert (out_dir / f"pattern_{q}.pt").is_file()
        assert summary["quarters"][q]["strict_holdout"] is True
        assert summary["quarters"][q]["borrowed_tiles"] == []
        assert summary["quarters"][q]["train_tiles"] == 3
        assert summary["quarters"][q]["val_tiles"] == 1
        assert summary["quarters"][q]["val_px"] > 0 and summary["quarters"][q]["final_loss"] > 0.0
        ck = torch.load(out_dir / f"pattern_{q}.pt", map_location="cpu", weights_only=False)
        assert ck["quarter"] == q and ck["width"] == 8 and tuple(ck["classes"]) == CLASSES
    assert (out_dir / "training.json").is_file()


def test_solve_boundary_aware_mrf_smooths_uniform_interior_and_preserves_sharp_wall():
    """Contrast-sensitive Potts MRF must smooth an uncertain interior noise speck surrounded by uniform `2R`
    while keeping a sharp high-contrast commercial strip (`C`) intact across a touching border."""
    # Chain of 5 touching lots: lots 0, 1, 2 = 2R (lot 1 slightly noisy 0.45/0.55 toward C); lots 3, 4 = sharp C
    prob = np.full((5, N_CLASSES), 0.01, dtype=np.float64)
    prob[0] = [0.01, 0.94, 0.02, 0.01, 0.01, 0.01]  # strong 2R
    prob[1] = [0.01, 0.46, 0.50, 0.01, 0.01, 0.01]  # slight noise favoring C, low JS to 2R neighbors
    prob[2] = [0.01, 0.94, 0.02, 0.01, 0.01, 0.01]  # strong 2R
    prob[3] = [0.01, 0.01, 0.95, 0.01, 0.01, 0.01]  # sharp C strip
    prob[4] = [0.01, 0.01, 0.95, 0.01, 0.01, 0.01]  # sharp C strip
    mass = np.full(5, 1.0, dtype=np.float64)
    touch_a = np.array([0, 1, 2, 3], dtype=np.int32)
    touch_b = np.array([1, 2, 3, 4], dtype=np.int32)
    touch_px = np.array([25, 25, 25, 25], dtype=np.int32)

    pred = pinfer.solve_boundary_aware_mrf(prob, mass, touch_a, touch_b, touch_px)
    assert pred.tolist() == [1, 1, 1, 2, 2]


def test_solve_pattern_series_applies_out_of_classes_review_with_posterior_one(tmp_path, monkeypatch):
    """End-to-end `solve_pattern_series` test verifying review overrides introducing codes outside `CLASSES`
    (e.g. `P`) get exact posterior `1.0` instead of indexing out-of-bounds or aliasing onto class `U`."""
    from sfzmaps.zonereader import lots as lots_mod

    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zr")
    monkeypatch.setattr(paths, "REVIEWS_DIR", tmp_path / "reviews")
    (tmp_path / "reviews").mkdir()
    (tmp_path / "reviews" / "1929.csv").write_text("kind,target,code,note\nblklot,0001002,P,park override\n")

    sdir = paths.zonereader_dir("1929")
    (sdir / "pattern").mkdir(parents=True)
    (sdir / "lots").mkdir(parents=True)
    prob = np.array([[0.90, 0.02, 0.02, 0.02, 0.02, 0.02], [0.02, 0.90, 0.02, 0.02, 0.02, 0.02]], dtype=np.float32)
    np.savez_compressed(sdir / "pattern" / "posteriors.npz", prob=prob, mass=np.array([1.0, 1.0], np.float32), classes=np.array(CLASSES))

    lot_r = np.zeros((8, 16), dtype=np.int32)
    lot_r[:, 8:] = 1
    tbl = gpd.GeoDataFrame(
        {"blklot": ["0001001", "0001002"]},
        geometry=[shapely.box(grid.X0, grid.Y1 - 32, grid.X0 + 32, grid.Y1), shapely.box(grid.X0 + 32, grid.Y1 - 32, grid.X0 + 64, grid.Y1)],
        crs="EPSG:2227",
    )
    tbl.to_parquet(sdir / "lots" / "table.parquet")
    np.savez(
        sdir / "lots" / "lots.npz",
        lot=lot_r, grown=lot_r, pairs=lots_mod.neighbour_pairs(lot_r, lot_r),
        scored=np.array([True, True]), known=np.array([True, True]),
        quarter=np.array([0, 0], dtype=np.int8), table=np.array(["", ""]),
    )

    rep = pinfer.solve_pattern_series("1929")
    assert rep["reviews_applied"] == 1 and rep["class_counts"] == {"1R": 1, "P": 1}
    fin = np.load(sdir / "assemble" / "runs" / "final.npz", allow_pickle=False)
    codes_out = fin["names"][fin["pred"]].tolist()
    assert codes_out == ["1R", "P"]
    assert abs(float(fin["posterior"][0]) - 0.90) < 1e-4 and float(fin["posterior"][1]) == 1.0


def test_split_multi_zone_parcels_splits_large_lot_at_exact_boundary_and_keeps_small(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    pdir = paths.zonereader_dir("1929") / "pattern"
    pdir.mkdir(parents=True)
    cg = np.full((40, 40), 1, dtype=np.uint8)
    cg[:, :16] = 2  # west half C (2), east half 2R (1)
    cf = np.full((40, 40), 230, dtype=np.uint8)
    Image.fromarray(cg, mode="L").save(pdir / "class_grid.png")
    Image.fromarray(cf, mode="L").save(pdir / "conf_grid.png")

    px = grid.FT_PER_PX * 2.0  # 8 ft
    big = shapely.box(grid.X0 + 4 * px, grid.Y1 - 29 * px, grid.X0 + 34 * px, grid.Y1 - 4 * px)
    small = shapely.box(grid.X0 + 14 * px, grid.Y1 - 14 * px, grid.X0 + 19 * px, grid.Y1 - 4 * px)
    gdf = gpd.GeoDataFrame({"blklot": ["3643001", "3643002"]}, geometry=[big, small], crs="EPSG:2227")

    out = psplit.split_multi_zone_parcels(gdf, np.array(["2R", "2R"]), "1929")
    big_rows = out[out["blklot"] == "3643001"]
    assert set(big_rows["code"].tolist()) == {"C", "2R"}
    assert abs(float(big_rows.geometry.area.sum()) - float(big.area)) < 1.0
    c_piece = big_rows[big_rows["code"] == "C"].geometry.iloc[0]
    r2_piece = big_rows[big_rows["code"] == "2R"].geometry.iloc[0]
    expected_split_x = grid.X0 + 16 * px
    assert abs(c_piece.bounds[2] - expected_split_x) < 0.01
    assert abs(r2_piece.bounds[0] - expected_split_x) < 0.01
    small_rows = out[out["blklot"] == "3643002"]
    assert len(small_rows) == 1 and small_rows.iloc[0]["code"] == "2R"


def test_sheet_grid_coords_node_aligned_without_edge_drift():
    tr = SheetTransform(
        [GCP(x, y, grid.X0 + 4.0 * x, grid.Y1 - 4.0 * y, "manual") for x, y in ((0, 0), (100, 0), (0, 100), (100, 100))],
        1.0,
    )
    ci, ri = pdata.sheet_grid_coords(tr, nh=64, nw=64, scale=1.0, stride=2)
    assert ci[0, 0] == 0 and ri[0, 0] == 0
    assert ci[0, -1] == 62 and ri[-1, 0] == 62


def test_temporal_blending_walls_and_pattern_posteriors():
    lo = np.array([6.0, 0.2, -5.0, 0.1])
    nbr = np.array([-6.0, 5.0, 5.0, np.nan])
    blended = temporal.blend_walls(lo, [nbr])
    assert np.all(np.isfinite(blended))
    assert blended[0] > 5.0 and blended[2] < -4.0
    assert blended[1] > lo[1] + 0.5
    assert blended[3] == lo[3]

    cur = np.full((3, N_CLASSES), 0.01)
    cur[0] = [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
    cur[1] = [0.46, 0.46, 0.02, 0.02, 0.02, 0.02]
    cur[2] = [0.45, 0.45, 0.025, 0.025, 0.025, 0.025]
    nb = np.full((3, N_CLASSES), 0.01)
    nb[0] = [0.01, 0.95, 0.01, 0.01, 0.01, 0.01]
    nb[1] = [0.01, 0.95, 0.01, 0.01, 0.01, 0.01]
    nb[2] = [np.nan, 0.95, 0.01, 0.01, 0.01, 0.01]  # NaN neighbour row must be safely ignored
    pb = temporal.blend_pattern_posteriors(cur, [nb])
    assert np.all(np.isfinite(pb))
    np.testing.assert_allclose(pb.sum(axis=1), 1.0, atol=1e-6)
    assert int(pb[0].argmax()) == 0 and pb[0, 0] > 0.90
    assert int(pb[1].argmax()) == 1 and pb[1, 1] > pb[1, 0]
    np.testing.assert_allclose(pb[2], cur[2] / cur[2].sum(), atol=1e-6)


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
