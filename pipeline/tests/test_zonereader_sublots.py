"""Breakage-detecting unit tests for wall-split sub-parcels (`sublots.py`, `wallgrid.py`),
heterogeneous-graph temporal wall mapping (`temporal.map_neighbour_walls`), and sub-parcel assembly."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon, box

from sfzmaps.zonereader import assemble, grid, labels, lots as lots_mod, paths, sublots, temporal, wallgrid


def _px_box(c0: int, r0: int, c1: int, r1: int) -> Polygon:
    """World polygon in EPSG:2227 matching exact grid pixel cells `[c0, c1) x [r0, r1)`."""
    return box(
        grid.X0 + c0 * grid.FT_PER_PX,
        grid.Y1 - r1 * grid.FT_PER_PX,
        grid.X0 + c1 * grid.FT_PER_PX,
        grid.Y1 - r0 * grid.FT_PER_PX,
    )


def _make_base_lots(geoms: list[Polygon], blklots: list[str], shape: tuple[int, int]):
    gdf = gpd.GeoDataFrame(
        {"blklot": blklots, "zoning": [""] * len(geoms)},
        geometry=geoms,
        crs="EPSG:2227",
    )
    lot, grown = lots_mod.lot_rasters(gdf, shape=shape)
    pairs = lots_mod.neighbour_pairs(lot, grown)
    n = len(geoms)
    base = lots_mod.Lots(
        lot=lot, grown=grown,
        a=pairs[:, 0], b=pairs[:, 1], touching=pairs[:, 2], street=pairs[:, 3],
        scored=np.ones(n, dtype=bool), known=np.ones(n, dtype=bool),
        quarter=np.zeros(n, dtype=np.int8), codes=np.array([""] * n),
    )
    return base, gdf


def test_build_sublots_splits_parcel_on_interior_wall_ridge_and_bridges_1px_gap():
    """A 100x200 ft consolidated lot bisected by a vertical WallMapNet ridge (even with a 1-px gap)
    must split cleanly into 2 non-overlapping polygons conserving >= 99% area and exact outer bounds."""
    # Single large lot spanning cols [4, 54) (200 ft) x rows [4, 29) (100 ft) = 20,000 sq ft
    shape = (36, 60)
    parent_poly = _px_box(4, 4, 54, 29)
    base, gdf = _make_base_lots([parent_poly], ["353540572"], shape)

    wg = np.zeros(shape, dtype=np.float32)
    # 3-px wide vertical wall ridge centered on col 29 with peak at col 29 and a 1-px gap at row 16
    wg[4:29, 28] = 0.65
    wg[4:29, 29] = 0.95
    wg[4:29, 30] = 0.65
    wg[16, 28:31] = 0.10  # 1-px text-over-wall gap bridged by close_radius_px=1

    mapped = np.ones(shape, dtype=bool)
    sub, sub_gdf, summary, weights = sublots.build_sublots(base, gdf, wg, mapped)

    assert weights is None
    assert summary["split_parents"] == 1
    assert sub.n == 2 and sub_gdf is not None and len(sub_gdf) == 2
    assert sub.parent.tolist() == [0, 0]
    assert sub.sub_index.tolist() == [0, 1]
    assert sub_gdf.geometry.area.sum() == pytest.approx(parent_poly.area, rel=1e-3)
    # Both halves must meet across a touching interior pair with valid stepped representative pixels
    assert len(sub.a) == 1 and sub.a[0] == 0 and sub.b[0] == 1 and sub.touching[0] > 10
    r1, c1, r2, c2 = sub.edge_px[0]
    assert sub.grown[r1, c1] == 0 and sub.grown[r2, c2] == 1
    # Cut must lie right along the ridge crest (~col 29 -> X0 + 29*4)
    xs = sorted(g.bounds[2] for g in sub_gdf.geometry)
    assert abs(xs[0] - (grid.X0 + 29.5 * grid.FT_PER_PX)) <= 2 * grid.FT_PER_PX


def test_perimeter_wall_bleed_on_l_shaped_parcel_does_not_create_false_sliver():
    """Wall probability bleeding 1-2 px inside a parcel's outer perimeter must NEVER pinch off slivers."""
    shape = (40, 40)
    # L-shaped parcel with a 24 ft (6 px) wide arm
    l_poly = Polygon([
        (grid.X0 + 4 * 4, grid.Y1 - 4 * 4),
        (grid.X0 + 30 * 4, grid.Y1 - 4 * 4),
        (grid.X0 + 30 * 4, grid.Y1 - 10 * 4),
        (grid.X0 + 12 * 4, grid.Y1 - 10 * 4),
        (grid.X0 + 12 * 4, grid.Y1 - 30 * 4),
        (grid.X0 + 4 * 4, grid.Y1 - 30 * 4),
    ])
    base, gdf = _make_base_lots([l_poly], ["1234001"], shape)

    # Strong outer perimeter wall bleeding 1 px inside the north & east borders, zero interior wall
    wg = np.zeros(shape, dtype=np.float32)
    wg[3:6, 3:32] = 0.90
    wg[3:12, 29:32] = 0.90
    mapped = np.ones(shape, dtype=bool)
    sub, _, summary, _ = sublots.build_sublots(base, gdf, wg, mapped)
    assert summary["split_parents"] == 0 and sub.n == 1


def test_learned_split_calibrator_rejects_warp_offset_skin_and_keeps_deep_splits():
    """4-fold quarter-held-out `SplitCalibrator` learns from continuous physical features to reject
    thin warp-offset perimeter skins while keeping genuine interior & deep corner splits (zero magic cutoffs)."""
    # Build a 4-quarter synthetic dataset: in each quarter (0..3), 2 true split parcels (deep bisections)
    # and 2 single-zone parcels with thin 12-ft warp-offset perimeter skins along a long edge (16 total -> 12 train/fold).
    shape = (120, 290)
    geoms: list[Polygon] = []
    blklots: list[str] = []
    zonings: list[str] = []
    quarters: list[int] = []
    wg = np.zeros(shape, dtype=np.float32)

    # 2x8 layout: each parcel is 50x30 px (200x120 ft); pair (col_b // 2) assigns quarter 0..3 with 2 pos + 2 neg per quarter
    idx = 0
    for row_b in range(2):
        for col_b in range(8):
            r0 = 4 + row_b * 56
            c0 = 4 + col_b * 35
            r1, c1 = r0 + 50, c0 + 30
            geoms.append(_px_box(c0, r0, c1, r1))
            blklots.append(f"4991{idx:03d}")
            quarters.append(col_b // 2)
            is_true_split = (col_b % 2 == 0)
            if is_true_split:
                zonings.append("M-2/P")
                # Deep interior bisection right through the middle of the parcel
                wg[r0:r1, c0 + 14:c0 + 17] = 0.95
            else:
                zonings.append("RH-1")
                # Thin 3-px (12-ft) warp-offset skin along the entire 200-ft west edge (low thickness/length)
                wg[r0:r1, c0 + 3:c0 + 6] = 0.90
            idx += 1

    gdf = gpd.GeoDataFrame(
        {"blklot": blklots, "zoning": zonings},
        geometry=geoms,
        crs="EPSG:2227",
    )
    lot, grown = lots_mod.lot_rasters(gdf, shape=shape)
    pairs = lots_mod.neighbour_pairs(lot, grown)
    n = len(geoms)
    base = lots_mod.Lots(
        lot=lot, grown=grown,
        a=pairs[:, 0], b=pairs[:, 1], touching=pairs[:, 2], street=pairs[:, 3],
        scored=np.ones(n, dtype=bool), known=np.ones(n, dtype=bool),
        quarter=np.array(quarters, dtype=np.int8), codes=np.array(zonings),
    )
    mapped = np.ones(shape, dtype=bool)

    sub, sub_gdf, summary, fitted = sublots.build_sublots(base, gdf, wg, mapped, fit_calibrator=True)
    assert fitted is not None and fitted.shape == (4, sublots.N_SPLIT_FEATURES)
    assert "calibrator" in summary
    # Strictly out-of-fold: every true deep split must split, every thin warp-offset skin must stay unsplit
    assert summary["split_parents"] == 8
    assert sub.n == n + 8 and sub_gdf is not None
    split_parents = set(sub.parent[sub.sub_index > 0].tolist())
    assert split_parents == {i for i in range(n) if (i % 8) % 2 == 0}

    # Transfer those learned weights to a brand-new parcel with no ground-truth labels
    sub_xfer, _, sm_xfer, w_xfer = sublots.build_sublots(base, gdf, wg, mapped, split_weights=fitted)
    assert w_xfer is None
    assert sm_xfer["split_parents"] == 8 and sub_xfer.n == n + 8


def test_wallgrid_roundtrip_and_strict_oof_quarter_composition(tmp_path):
    """`write_wallgrid` / `load_wallgrid` preserve quantized grids and `compose_oof_wall_grid` selects
    strictly each parcel's held-out quarter grid (zero cross-quarter leakage)."""
    shape = (12, 12)
    vals = {"nw": 0.2, "ne": 0.4, "sw": 0.6, "se": 0.8}
    grids = {q: np.full(shape, v, dtype=np.float32) for q, v in vals.items()}
    mapped = np.zeros(shape, dtype=bool)
    mapped[1:11, 1:11] = True
    wallgrid.write_wallgrid(tmp_path, grids, mapped, {"series": "test"})
    assert wallgrid.has_wallgrid(wallgrid_dir=tmp_path)
    loaded, mp = wallgrid.load_wallgrid(wallgrid_dir=tmp_path)
    assert np.array_equal(mp, mapped)
    for q, v in vals.items():
        assert np.allclose(loaded[q], v, atol=1.0 / 255.0)

    lot_r = np.full(shape, -1, dtype=np.int32)
    lot_r[2:5, 2:5] = 0
    lot_r[6:9, 6:9] = 1
    lot_q = np.array([1, 3], dtype=np.int8)  # lot 0 in ne (0.4), lot 1 in se (0.8)
    oof = wallgrid.compose_oof_wall_grid(loaded, lot_r, lot_q)
    assert float(oof[3, 3]) == pytest.approx(0.4, abs=1.0 / 255.0)
    assert float(oof[7, 7]) == pytest.approx(0.8, abs=1.0 / 255.0)


def test_temporal_map_neighbour_walls_handles_unsplit_and_persistent_split_edges():
    """`temporal.map_neighbour_walls` maps unsplit edges by parent pair, persistent interior cuts by
    stepped border pixels, and leaves era-specific splits NaN."""
    shape = (36, 80)
    # 3 base lots side by side: lot 0 (cols 2..20), lot 1 (cols 20..60, split in self & nbr1, unsplit in nbr2), lot 2 (cols 60..78)
    geoms = [_px_box(2, 4, 20, 28), _px_box(20, 4, 60, 28), _px_box(60, 4, 78, 28)]
    base, gdf = _make_base_lots(geoms, ["1000001", "1000002", "1000003"], shape)
    mapped = np.ones(shape, dtype=bool)

    wg_self = np.zeros(shape, dtype=np.float32)
    wg_self[4:28, 39:42] = 0.95  # interior split of lot 1 at col 40
    sub_self, _, _, _ = sublots.build_sublots(base, gdf, wg_self, mapped)
    assert sub_self.n == 4

    wg_nbr1 = np.zeros(shape, dtype=np.float32)
    wg_nbr1[4:28, 40:43] = 0.95  # same interior split shifted by 1 px (4 ft)!
    sub_nbr1, _, _, _ = sublots.build_sublots(base, gdf, wg_nbr1, mapped)
    assert sub_nbr1.n == 4

    # Assign distinct wall odds on nbr1: +5.5 on the interior split edge, -4.0 on all exterior edges
    lo_nbr1 = np.where(sub_nbr1.parent[sub_nbr1.a] == sub_nbr1.parent[sub_nbr1.b], 5.5, -4.0)
    mapped_1 = temporal.map_neighbour_walls(sub_self, sub_nbr1, lo_nbr1)
    is_int = sub_self.parent[sub_self.a] == sub_self.parent[sub_self.b]
    assert is_int.sum() == 1
    assert mapped_1[is_int][0] == pytest.approx(5.5)
    assert np.allclose(mapped_1[~is_int], -4.0)

    # Against an unsplit neighbour (nbr2), the interior split edge must map to NaN (not falsely damped!)
    sub_nbr2 = sublots.identity_sublots(base)
    lo_nbr2 = np.full(len(sub_nbr2.a), -3.5)
    mapped_2 = temporal.map_neighbour_walls(sub_self, sub_nbr2, lo_nbr2)
    assert np.isnan(mapped_2[is_int][0])
    assert np.allclose(mapped_2[~is_int], -3.5)


def test_subparcel_readings_and_bhc_solve_split_lot_without_wormhole(tmp_path):
    """A consolidated parcel straddling a solid wall with C-2 on the West half and R-4 on the East half
    must re-project both prints onto their respective sub-parcels and solve both halves cleanly."""
    shape = (36, 80)
    geoms = [_px_box(2, 4, 20, 28), _px_box(20, 4, 60, 28), _px_box(60, 4, 78, 28)]
    base, gdf = _make_base_lots(geoms, ["3535001", "353540572", "3535002"], shape)
    wg = np.zeros(shape, dtype=np.float32)
    wg[4:28, 39:42] = 0.95
    sub, sub_gdf, _, _ = sublots.build_sublots(base, gdf, wg, np.ones(shape, dtype=bool))
    assert sub.n == 4 and sub_gdf is not None

    # Write prints.parquet with prints at West (col 28) and East (col 50) inside base lot 1 (both have base lab_lot=1!)
    p_dir = tmp_path / "prints"
    c_dir = tmp_path / "codenet"
    p_dir.mkdir(); c_dir.mkdir()
    wx_w, wy_w = grid.to_map([28.5, 16.5])
    wx_e, wy_e = grid.to_map([50.5, 16.5])
    pd.DataFrame({
        "sheet": ["s1", "s1"], "page_x": [0.0, 0.0], "page_y": [0.0, 0.0],
        "x": [wx_w, wx_e], "y": [wy_w, wy_e], "det_score": [0.95, 0.95],
        "box_w_ft": [40.0, 40.0], "box_h_ft": [20.0, 20.0], "box_angle_deg": [0.0, 0.0], "box_orient_conf": [1.0, 1.0],
        "lab_lot": [1, 1], "street": [False, False],
    }).to_parquet(p_dir / "prints.parquet")
    np.savez(
        c_dir / "scores.npz",
        p_not=np.array([0.02, 0.02]),
        top_code=np.array(["C-2", "R-4"]),
        top_prob=np.array([0.96, 0.96]),
        p_leader=np.array([0.0, 0.0]),
        arrow_ft=np.zeros((2, 2)),
    )

    rd = labels.readings("nw", source=labels.Source(p_dir / "prints.parquet", c_dir), series="1960", lots_=sub)
    # The two prints must land on DISTINCT sub-parcels (both with parent == 1)
    assert len(set(rd.lot.tolist())) == 2
    assert set(sub.parent[rd.lot].tolist()) == {1}

    # Strong wall (+5.0) on interior cut, open (-5.0) to adjacent West/East lots
    odds = np.where(sub.parent[sub.a] == sub.parent[sub.b], 5.0, -5.0)
    pred, _, _, names = assemble.assemble_quarter_regions(sub.n, sub.a, sub.b, odds, rd, log=lambda *_: None)
    solved_c = np.asarray(names)[pred]
    # Base lot 0 + West half of lot 1 -> C-2; East half of lot 1 + base lot 2 -> R-4
    w_sid = int(sub.lot[16, 28])
    e_sid = int(sub.lot[16, 50])
    assert solved_c[w_sid] == "C-2" and solved_c[e_sid] == "R-4"
    assert solved_c[int(sub.lot[16, 10])] == "C-2"
    assert solved_c[int(sub.lot[16, 68])] == "R-4"

    # Weak spurious interior split (-3.0) with agreeing labels merges cleanly back into one single code
    odds_weak = np.full(len(sub.a), -3.0)
    rd_same = labels.Readings(
        lot=np.array([w_sid, e_sid], dtype=np.int64),
        code=np.array([0, 0], dtype=np.int64),
        trust=np.array([0.90, 0.90]),
        label=np.array([0, 1], dtype=np.int64),
        far=np.array([False, False]),
        names=["R-4"],
    )
    pred_m, _, reg_m, names_m = assemble.assemble_quarter_regions(sub.n, sub.a, sub.b, odds_weak, rd_same, log=lambda *_: None)
    assert np.all(np.asarray(names_m)[pred_m] == "R-4")
    assert reg_m[w_sid] == reg_m[e_sid]


def test_representative_edge_pixels_bounded_by_step_px_and_street_copy_never_crosses_split():
    """`representative_edge_pixels` must step by at most `step_px` (never cumulatively `step_px*(step_px+1)/2`),
    and `_opposite_street_lots` must never copy a street-printed label across an interior split wall onto a sibling."""
    shape = (40, 80)
    # Street-fronting parcel split into West & East halves at col 40, plus an across-street parcel at rows 28..38
    split_parent = _px_box(20, 4, 60, 20)
    across_street = _px_box(20, 28, 60, 38)
    base, gdf = _make_base_lots([split_parent, across_street], ["1000001", "1001001"], shape)
    wg = np.zeros(shape, dtype=np.float32)
    wg[4:20, 39:42] = 0.95
    sub, _, _, _ = sublots.build_sublots(base, gdf, wg, np.ones(shape, dtype=bool))
    assert sub.n == 3

    # Check representative_edge_pixels step distance <= EDGE_STEP_PX (exact distance between side a & b <= 1 + 2*step_px)
    int_m = sub.parent[sub.a] == sub.parent[sub.b]
    assert int_m.sum() == 1
    r1, c1, r2, c2 = sub.edge_px[int_m][0]
    assert abs(int(c1) - int(c2)) <= 1 + 2 * sublots.EDGE_STEP_PX
    assert abs(int(r1) - int(r2)) <= 1 + 2 * sublots.EDGE_STEP_PX

    # Street-printed label at row 21, col 38 (just south of West half near the split line at col 40,
    # only 2 px from East sibling vs 7 px from across-street lot): must land on across-street lot, NOT East sibling!
    wx, wy = grid.to_map([38.5, 21.5])
    own_w = int(sub.grown[21, 38])
    across_id = int(sub.lot[32, 38])
    df_st = pd.DataFrame({"x": [wx], "y": [wy], "lab_lot": [0], "street": [True]})
    opp = labels._opposite_street_lots(df_st, sub, own_lots=np.array([own_w], dtype=np.int64))
    assert int(opp[0]) == across_id and int(sub.parent[opp[0]]) != int(sub.parent[own_w])


def test_three_way_split_merges_zero_visibility_occluded_piece():
    """If a 3-piece split has 1 piece completely occluded in `base_lots.lot` under a smaller overlapping lot,
    `build_sublots` must merge that occluded piece into its adjacent visible sibling so no zero-pixel orphan exists."""
    shape = (40, 80)
    # Large lot spanning cols [4, 74) x rows [4, 34), with a smaller overlapping lot covering cols [54, 74)
    big = _px_box(4, 4, 74, 34)
    small_overlay = _px_box(54, 4, 74, 34)
    base, gdf = _make_base_lots([big, small_overlay], ["2000001", "2000002"], shape)
    wg = np.zeros(shape, dtype=np.float32)
    wg[4:34, 28:31] = 0.95  # visible interior cut inside big
    wg[4:34, 53:56] = 0.95  # second cut separating the occluded eastern strip under small_overlay
    sub, sub_gdf, sm, _ = sublots.build_sublots(base, gdf, wg, np.ones(shape, dtype=bool))
    assert sm["split_parents"] == 1
    assert sub_gdf is not None
    # Every emitted sub-lot MUST own > 0 raster pixels in sub.lot (zero orphan UNKNOWN nodes!)
    px_counts = np.bincount(sub.lot[sub.lot >= 0], minlength=sub.n)
    assert np.all(px_counts > 0)


def test_read_page_multi_and_cached_enclosure_match_single_pass_bit_for_bit():
    """Batched multi-checkpoint `read_page_multi` and streamed `_enclosure_cols_multi` must match single-pass
    `read_page` and uncached `score_pairs_from_wall_grid` bit-for-bit across native and resampled scales."""
    import torch
    from sfzmaps.zonereader import walls as walls_mod
    from sfzmaps.zonereader.boundary import model as model_mod

    rng = np.random.default_rng(7)
    ink = rng.integers(0, 256, size=(48, 64), dtype=np.uint8)
    layers = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    keep = np.ones((48, 64), dtype=bool)
    keep[:4, :] = False

    torch.manual_seed(1)
    n1 = model_mod.WallMapNet(width=8)
    torch.manual_seed(2)
    n2 = model_mod.WallMapNet(width=8)
    assert model_mod.read_page_multi([], ink, layers, keep, 3.0, "cpu", tile=32) == []
    for fpp in (2.0, 3.0, 4.5):
        single = [model_mod.read_page(n, ink, layers, keep, fpp, "cpu", tile=32) for n in (n1, n2)]
        multi = model_mod.read_page_multi([n1, n2], ink, layers, keep, fpp, "cpu", tile=32)
        assert len(multi) == 2
        assert np.array_equal(multi[0], single[0])
        assert np.array_equal(multi[1], single[1])

    # Streamed enclosure columns match uncached score_pairs_from_wall_grid bit-for-bit
    shape = (32, 32)
    base, _ = _make_base_lots([_px_box(2, 2, 16, 30), _px_box(16, 2, 30, 30)], ["1000001", "1000002"], shape)
    wg = np.zeros(shape, dtype=np.float32)
    wg[:, 15:17] = 0.9
    mapped = np.ones(shape, dtype=bool)
    crossings = walls_mod._extract_readout_crossings(base)
    X_uncached = walls_mod.score_pairs_from_wall_grid(wg, mapped, crossings, base)
    enc_b, enc_b2 = walls_mod._enclosure_cols_multi(wg, mapped, [base, base])
    X_cached = walls_mod.score_pairs_from_wall_grid(wg, mapped, crossings, base, enclosure_cols=enc_b)
    assert np.array_equal(X_cached, X_uncached)
    assert all(np.array_equal(a, b) for a, b in zip(enc_b, enc_b2))


def test_infer_wall_grids_all_matches_infer_wall_grid_and_preserves_primary_errors(tmp_path, monkeypatch):
    """Multi-sheet `infer_wall_grids_all` matches 4x `infer_wall_grid` exactly, honors `maps_dir` caching,
    handles empty sheets, and never lets a background projection error mask a foreground exception."""
    from sfzmaps.zonereader import page as zr_page

    shape = (16, 16)
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    for q in paths.QUARTERS:
        (model_dir / f"boundary_{q}.pt").write_bytes(b"stub")

    # Two distinct sheets with identity pixel<->grid mapping
    class _IdentityTr:
        def to_world(self, px):
            return grid.to_map(np.asarray(px, float))
        def to_pixel(self, w):
            return grid.to_grid(np.asarray(w, float))

    sheets_list = ["s1", "s2"]
    monkeypatch.setattr(paths, "sheet_names", lambda s: list(sheets_list))
    monkeypatch.setattr(wallgrid.model_mod, "load_checkpoint", lambda p, device=None: p.stem)
    monkeypatch.setattr(wallgrid.inknet_mod, "sheet_ft_per_px", lambda tr, sh: 3.0)

    def _fake_load_ink(series, sh, device=None):
        ink = np.full((16, 16), 200 if sh == "s1" else 100, dtype=np.uint8)
        layers = np.zeros((16, 16, 3), dtype=np.uint8)
        keep = np.zeros((16, 16), dtype=bool)
        keep[:, :10] = (sh == "s1")
        keep[:, 6:] |= (sh == "s2")
        return ink, layers, keep, _IdentityTr()

    val_by_q = {"boundary_nw": 0.2, "boundary_ne": 0.4, "boundary_sw": 0.6, "boundary_se": 0.8}
    calls = {"multi": 0, "single": 0}
    def _fake_read_multi(nets, ink, layers, keep, fpp, dev):
        calls["multi"] += 1
        base = 0.05 if ink[0, 0] == 200 else 0.15
        return [np.where(keep, val_by_q[n] + base, 0.0).astype(np.float32) for n in nets]
    def _fake_read_single(net, ink, layers, keep, fpp, dev):
        calls["single"] += 1
        base = 0.05 if ink[0, 0] == 200 else 0.15
        return np.where(keep, val_by_q[net] + base, 0.0).astype(np.float32)

    monkeypatch.setattr(wallgrid.inknet_mod, "load_ink_stripped_and_transform", _fake_load_ink)
    monkeypatch.setattr(wallgrid.model_mod, "read_page_multi", _fake_read_multi)
    monkeypatch.setattr(wallgrid.model_mod, "read_page", _fake_read_single)
    monkeypatch.setattr(wallgrid.pages, "load_scan", lambda sid: np.full((16, 16), 200, dtype=np.uint8))
    monkeypatch.setattr(wallgrid.cuts_mod, "local_ink_density", lambda lum, keep: np.where(keep, 0.5, 0.0).astype(np.float32))

    # 1. Exact equivalence vs 4x infer_wall_grid + maps_dir cache hit on rerun
    cache_dir = tmp_path / "cache"
    grids_all, mapped_all = wallgrid.infer_wall_grids_all("1960", model_dir, shape, device="cpu", maps_dir=cache_dir)
    assert calls["multi"] == 2
    for q in paths.QUARTERS:
        g_one, m_one = wallgrid.infer_wall_grid("1960", q, model_dir, shape, device="cpu")
        assert np.array_equal(mapped_all, m_one)
        assert np.allclose(grids_all[q], g_one, atol=1e-6)

    # Full cache hit skips read_page_multi completely
    grids_cached, _ = wallgrid.infer_wall_grids_all("1960", model_dir, shape, device="cpu", maps_dir=cache_dir)
    assert calls["multi"] == 2
    for q in paths.QUARTERS:
        assert np.allclose(grids_cached[q], grids_all[q], atol=1.0 / 255.0)

    # 2. Empty sheets returns zeros cleanly without error
    sheets_list.clear()
    g_empty, m_empty = wallgrid.infer_wall_grids_all("1960", model_dir, shape, device="cpu")
    assert not m_empty.any() and all(float(g_empty[q].max()) == 0.0 for q in paths.QUARTERS)

    # 3. Foreground error is NOT masked by a concurrent background projection error
    sheets_list[:] = ["s1", "s2"]
    def _boom_proj(*a, **k):
        raise ValueError("secondary projection error")
    def _boom_load(series, sh, device=None):
        if sh == "s2":
            raise RuntimeError("primary foreground error")
        return _fake_load_ink(series, sh, device=device)
    monkeypatch.setattr(wallgrid, "_project_sheet_into_grids", _boom_proj)
    monkeypatch.setattr(wallgrid.inknet_mod, "load_ink_stripped_and_transform", _boom_load)
    with pytest.raises(RuntimeError, match="primary foreground error"):
        wallgrid.infer_wall_grids_all("1960", model_dir, shape, device="cpu")


def test_sheet_px_prefers_grid_to_pixel_when_available():
    """`page.sheet_px` dispatches to `transform.grid_to_pixel(centres, crop.shape)` when defined and falls back
    to `to_pixel` otherwise."""
    from sfzmaps.zonereader import page as zr_page

    crop = np.ones((16, 16), dtype=bool)
    called = {"grid": 0, "exact": 0}

    class _FastTr:
        def grid_to_pixel(self, w, page_shape):
            called["grid"] += 1
            assert page_shape == crop.shape
            return grid.to_grid(np.asarray(w, float))
        def to_pixel(self, w):
            called["exact"] += 1
            return grid.to_grid(np.asarray(w, float))

    out_fast = list(zr_page.sheet_px(_FastTr(), crop, (16, 16), (0, 16, 0, 16)))
    assert called["grid"] == 1 and called["exact"] == 0 and len(out_fast) == 1

    class _LegacyTr:
        def to_pixel(self, w):
            called["exact"] += 1
            return grid.to_grid(np.asarray(w, float))

    out_leg = list(zr_page.sheet_px(_LegacyTr(), crop, (16, 16), (0, 16, 0, 16)))
    assert called["exact"] == 1
    assert np.array_equal(out_fast[0][2], out_leg[0][2])


def test_threaded_build_walls_preserves_distinct_per_quarter_alignment(tmp_path, monkeypatch):
    """4-thread `walls.build_walls` and `sublots.build_sublots(..., enc_grids=...)` must keep all 4 quarters'
    distinct wall grids, weights, and odds strictly aligned in `paths.QUARTERS` order."""
    from sfzmaps.zonereader import runs, walls as walls_mod

    shape = (24, 24)
    base, gdf = _make_base_lots(
        [_px_box(2, 2, 12, 12), _px_box(12, 2, 22, 12), _px_box(2, 12, 12, 22), _px_box(12, 12, 22, 22)],
        ["1000001", "1000002", "1000003", "1000004"],
        shape,
    )
    base.quarter[:] = np.array([0, 1, 2, 3], dtype=np.int8)
    base.codes[:] = np.array(["RH-1", "NC-1", "RH-1", "NC-1"])
    gdf["zoning"] = base.codes.tolist()

    ldir = tmp_path / paths.SERIES_2000 / "lots"
    ldir.mkdir(parents=True)
    np.savez(
        ldir / "lots.npz",
        lot=base.lot, grown=base.grown,
        pairs=np.c_[base.a, base.b, base.touching, base.street],
        scored=base.scored, known=base.known, quarter=base.quarter, table=base.codes,
    )
    gdf.to_parquet(ldir / "table.parquet")

    # 4 distinct quarter wall grids (nw/se have strong wall at col 12; ne/sw have weak wall at col 12)
    mapped = np.ones(shape, dtype=bool)
    q_strength = {"nw": 0.95, "ne": 0.15, "sw": 0.20, "se": 0.90}
    wg_dir = tmp_path / paths.SERIES_2000 / "wallgrid"
    grids_q = {}
    for q, val in q_strength.items():
        wg = np.zeros(shape, dtype=np.float32)
        wg[:, 11:13] = val
        grids_q[q] = wg
    wallgrid.write_wallgrid(wg_dir, grids_q, mapped, {"series": paths.SERIES_2000})

    monkeypatch.setattr(paths, "SERIES", paths.SERIES_2000)
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    monkeypatch.setattr(paths, "LOTS_DIR", ldir)
    monkeypatch.setattr(runs, "WALLS_DIR", tmp_path / paths.SERIES_2000 / "walls")

    ev = walls_mod.build_walls(device="cpu")
    assert list(ev["quarters"].keys()) == list(paths.QUARTERS)
    w_arr = np.load(runs.WALLS_DIR / "weights.npz")["weights"]
    assert w_arr.shape == (4, 2 * (7 + len(walls_mod.ENCLOSURE_SPECS)))
    # Distinct quarter grids must produce distinct quarter odds (not scrambled/duplicated)
    lo_nw = np.load(runs.WALLS_DIR / "walls_nw.npz")["lo_ab"]
    lo_ne = np.load(runs.WALLS_DIR / "walls_ne.npz")["lo_ab"]
    assert not np.allclose(lo_nw, lo_ne)
