"""Unit tests for the native-resolution `BoundaryNet` wall reader, features, calibrator, and transfer."""
from __future__ import annotations

import json

import numpy as np
import pytest
import shapely
import torch

from sfzmaps.zonereader import lots, paths, runs, transfer, walls
from sfzmaps.zonereader.boundary import cuts, features, model, train


def _two_by_two_lots() -> lots.Lots:
    """4 lots in a 2x2 grid separated by a vertical street gap in the middle and touching vertically."""
    from scipy import ndimage

    lot = np.full((60, 80), -1, dtype=np.int32)
    lot[5:28, 5:35] = 0    # top-left (nw)
    lot[28:55, 5:35] = 1   # bottom-left (sw), touching lot 0
    lot[5:28, 45:75] = 2   # top-right (ne), across street from lot 0
    lot[28:55, 45:75] = 3  # bottom-right (se), touching lot 2, across street from lot 1
    idx = ndimage.distance_transform_edt(lot < 0, return_distances=False, return_indices=True)
    grown = lot[idx[0], idx[1]]
    p = lots.neighbour_pairs(lot, grown)
    codes = np.array(["RH-1", "C-2", "RH-1", "C-2"], dtype=object)
    known = np.array([True, True, True, True])
    scored = np.array([True, True, True, True])
    quarter = np.array([0, 2, 1, 3], dtype=np.int8)
    return lots.Lots(lot=lot, grown=grown, a=p[:, 0], b=p[:, 1], touching=p[:, 2], street=p[:, 3],
                     scored=scored, known=known, quarter=quarter, codes=codes)


# --- BoundaryNet model, loss, and tiled inference --------------------------------------------------------------

def test_padded_cut_log_chance_matches_exact_formula_and_keeps_finite_gradients():
    logits = torch.tensor(
        [[[[-2.0, 0.5, 1.5, -20.0],
           [0.0, -1.0, 2.0, -20.0]]]],
        dtype=torch.float32, requires_grad=True,
    )
    b_idx = torch.tensor([0, 0, 0], dtype=torch.long)
    ys = torch.tensor([[0, 0, 0, 0], [1, 1, 1, 0], [0, 0, 0, 0]], dtype=torch.long)
    xs = torch.tensor([[0, 1, 2, 0], [0, 1, 2, 0], [3, 3, 0, 0]], dtype=torch.long)
    valid = torch.tensor([[True, True, True, False],
                          [True, True, True, False],
                          [True, True, False, False]])
    prior = torch.tensor([[0.2, 0.9, 0.5, 0.0],
                          [1.0, 1.0, 1.0, 0.0],
                          [0.8, 0.8, 0.0, 0.0]], dtype=torch.float32)
    says = torch.tensor([True, False, True])

    got = model.padded_cut_log_chance(logits, b_idx, ys, xs, valid, prior, says)

    p = torch.sigmoid(logits.detach().double())[0, 0]
    expected = torch.tensor([
        torch.log(1.0 - (1.0 - 0.2 * p[0, 0]) * (1.0 - 0.9 * p[0, 1]) * (1.0 - 0.5 * p[0, 2])),
        torch.log((1.0 - p[1, 0]) * (1.0 - p[1, 1]) * (1.0 - p[1, 2])),
        torch.log(1.0 - (1.0 - 0.8 * p[0, 3]) ** 2),
    ], dtype=torch.float32)
    assert torch.allclose(got.detach(), expected, atol=1e-4)

    loss = -got.sum()
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 0, 3].abs().item() > 0.0  # extreme -20 logit still receives gradient


def test_boundary_net_checkpoint_roundtrip_and_read_page_tiling_and_padding(tmp_path):
    torch.manual_seed(0)
    net = model.BoundaryNet(in_channels=3, width=8)
    ckpt = tmp_path / "boundary_nw.pt"
    model.save_checkpoint(ckpt, net, quarter="nw", step=10, metrics={"val_nll": 0.2})
    loaded = model.load_checkpoint(ckpt, device="cpu")

    # Larger than tile + CONTEXT (128) and non-multiple of 16 to exercise multi-tile x0/y0 slicing AND non-zero pad_h/pad_w
    rng = np.random.default_rng(1)
    h, w = 210, 230
    lum = rng.random((h, w), dtype=np.float32)
    street = rng.random((h, w), dtype=np.float32)
    edge = rng.random((h, w), dtype=np.float32)
    keep = np.zeros((h, w), dtype=bool)
    keep[10:200, 12:218] = True

    prob_whole = model.read_page(loaded, lum, street, edge, keep, device="cpu", tile=256)
    prob_tiled = model.read_page(loaded, lum, street, edge, keep, device="cpu", tile=64)
    assert prob_whole.shape == (h, w) and prob_whole.dtype == np.float32
    assert np.all(prob_whole[~keep] == 0.0)
    assert float(prob_whole[keep].min()) > 0.0 and float(prob_whole[keep].max()) < 1.0
    assert np.max(np.abs(prob_whole - prob_tiled)) < 0.05


# --- D4 symmetries and cut geometry ----------------------------------------------------------------------------

@pytest.mark.parametrize("k", [0, 1, 2, 3])
@pytest.mark.parametrize("flip_x", [False, True])
def test_apply_d4_keeps_points_aligned_with_pixels(k, flip_x):
    sz = 32
    img = np.zeros((3, sz, sz), dtype=np.float32)
    pts = np.array([[5.0, 9.0], [21.0, 14.0]], dtype=np.float32)
    img[0, 9, 5] = 1.0
    img[1, 14, 21] = 1.0
    out_img, out_p0, out_p1 = train.apply_d4(img, pts[:1], pts[1:], k=k, flip_x=flip_x, sz=sz)
    x0, y0 = int(round(out_p0[0, 0])), int(round(out_p0[0, 1]))
    x1, y1 = int(round(out_p1[0, 0])), int(round(out_p1[0, 1]))
    assert out_img[0, y0, x0] == 1.0
    assert out_img[1, y1, x1] == 1.0
    assert out_img[0].sum() == 1.0 and out_img[1].sum() == 1.0


def test_hats_partition_of_unity_and_clamping():
    kn = np.array([0.0, 10.0, 20.0])
    h = cuts.hats(np.array([-5.0, 0.0, 2.5, 10.0, 15.0, 99.0]), kn)
    assert h.shape == (6, 3)
    assert np.allclose(h.sum(axis=1), 1.0)
    assert np.allclose(h[0], [1.0, 0.0, 0.0])
    assert np.allclose(h[2], [0.75, 0.25, 0.0])
    assert np.allclose(h[5], [0.0, 0.0, 1.0])


def test_city_limit_and_local_ink_density():
    mapped = np.zeros((20, 20), dtype=bool)
    mapped[4:16, 4:16] = True
    limit = cuts.city_limit(mapped)
    assert not limit[10, 10]
    assert limit[4, 10] and limit[15, 10] and limit[10, 4] and limit[10, 15]

    lum = np.ones((100, 100), dtype=np.float32)
    lum[20:40, 20:40] = 0.0  # dark printed patch
    keep = np.ones((100, 100), dtype=bool)
    keep[:, 80:] = False
    dens = cuts.local_ink_density(lum, keep)
    assert dens[30, 30] > 0.05
    assert dens[85, 85] == 0.0
    assert dens[90, 10] == 0.0  # blank white margin outside box radius


def test_extract_world_cuts_includes_touching_and_street_pairs_and_filters_tjunctions():
    L = _two_by_two_lots()
    wc = cuts.extract_world_cuts(L)
    assert len(wc["says"]) > 0
    # Touching positive pairs (0-1 and 2-3 differ in code) and street negative pairs (0-2 and 1-3 share code)
    assert wc["says"].any()
    assert (~wc["says"]).any()
    assert wc["is_street"].any() and (~wc["is_street"]).any()
    assert np.all(wc["core_frac"] >= 0.0) and np.all(wc["core_frac"] <= 1.0)
    assert np.all(wc["core_frac"][wc["is_street"]] > 0.0)
    assert np.all(wc["core_frac"][~wc["is_street"]] == 0.0)
    assert np.all(wc["sigma_frac"] > 0.0)


# --- Enclosure & distance features on CNN probability grid -----------------------------------------------------

def test_grid_enclosure_and_dist_features_separate_walled_and_open_pairs():
    L = _two_by_two_lots()
    border = cuts.Border(L)
    mapped = np.ones(L.lot.shape, dtype=bool)

    # Draw a horizontal high-probability wall along row 28 separating top lots (0, 2) from bottom lots (1, 3),
    # leaving the vertical street corridor between left (0, 1) and right (2, 3) open.
    prob = np.zeros(L.lot.shape, dtype=np.float32)
    prob[27:29, :] = 0.9

    F = features.grid_enclosure_and_dist_features(L, border, prob, mapped)
    n_enc = len(features.ENCLOSURE_LEVELS) * len(features.ENCLOSURE_CLOSE_PX)
    assert F.shape == (4, n_enc + len(features.DIST_LEVELS) * len(cuts.DISTANCE_KNOTS) + 3)

    # Pairs (0, 1) and (2, 3) cross the wall -> enclosed = 1; pairs (0, 2) and (1, 3) are open -> enclosed = 0
    pair_idx = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(L.a, L.b))}
    for pair in ((0, 1), (2, 3)):
        i = pair_idx[pair]
        assert np.all(F[i, :n_enc] == 1.0)
        assert F[i, -3] > 0.4
    for pair in ((0, 2), (1, 3)):
        i = pair_idx[pair]
        assert np.all(F[i, :n_enc] == 0.0)
        assert F[i, -3] < 0.05


def test_grid_enclosure_handles_zero_wall_grid():
    L = _two_by_two_lots()
    border = cuts.Border(L)
    mapped = np.ones(L.lot.shape, dtype=bool)
    F = features.grid_enclosure_and_dist_features(L, border, np.zeros(L.lot.shape, dtype=np.float32), mapped)
    assert np.isfinite(F).all()
    assert float(F.max()) == 0.0


# --- Calibrator, context, and transfer -------------------------------------------------------------------------

def test_context_and_design_encode_orientation_and_street_width():
    L = _two_by_two_lots()
    # Rectangular parcels oriented horizontally (width 100, height 30)
    geoms = np.array([
        shapely.box(0, 0, 100, 30),
        shapely.box(0, 30, 100, 60),     # back-to-back with 0 (delta along short axis -> kind ~ 0)
        shapely.box(160, 0, 260, 30),    # 60 ft across street from 0
        shapely.box(160, 30, 260, 60),
    ], dtype=object)
    ctx = walls.context(geoms, L)
    assert ctx.shape == (4, len(walls.KIND_KNOTS) + len(walls.STREET_WIDTH_KNOTS))
    # Touching pairs have street-width block zeroed; street pairs have kind block zeroed
    touching = L.touching > 0
    assert np.all(ctx[touching, len(walls.KIND_KNOTS):] == 0.0)
    assert np.all(ctx[~touching, :len(walls.KIND_KNOTS)] == 0.0)
    assert np.allclose(ctx[~touching, len(walls.KIND_KNOTS):].sum(axis=1), 1.0)

    F = np.ones((4, 3), dtype=np.float32)
    X = walls.design(F, L, np.log(np.full(4, 3000.0)), ctx)
    expected_cols = (
        3 * 2
        + len(walls.AREA_DIFFERENCE_KNOTS) * 2
        + len(walls.SMALLER_AREA_KNOTS)
        + ctx.shape[1]
    )
    assert X.shape == (4, expected_cols) and np.isfinite(X).all()


def test_fit_quarter_and_write_walls_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    n = 200
    x = rng.normal(size=(n, 2))
    y = (x[:, 0] - 0.5 * x[:, 1] > 0).astype(float)
    X = np.column_stack([np.ones(n), x])
    mask = np.ones(n, dtype=bool)
    w = walls.fit_quarter(X, y, mask, ridge=1.0)
    assert w[1] > 1.0 and w[2] < -0.5
    assert walls.log_loss(X @ w, y) < 0.35

    odds = {q: (X @ w).astype(np.float32) for q in paths.QUARTERS}
    W = np.stack([w] * 4, axis=0)
    walls.write_walls(tmp_path, odds, {"pairs": n}, weights=W)
    assert (tmp_path / "weights.npz").is_file()
    assert np.allclose(np.load(tmp_path / "weights.npz")["weights"], W)
    assert json.loads((tmp_path / "evaluation.json").read_text())["pairs"] == n


def test_transfer_build_walls_applies_each_quarter_fold_and_refuses_missing_weights(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "SERIES", "1996-2000-zoning")
    monkeypatch.setattr(paths, "TRANSFER_DIR", tmp_path / "models-2000")
    monkeypatch.setattr(paths, "BOUNDARY_MODEL_DIR", tmp_path / "boundary")
    monkeypatch.setattr(runs, "WALLS_DIR", tmp_path / "out_walls")

    # Missing walls.npz -> clear FileNotFoundError before loading lots
    with pytest.raises(FileNotFoundError, match="walls.npz"):
        transfer.build_walls(device="cpu")

    paths.TRANSFER_DIR.mkdir(parents=True)
    L = _two_by_two_lots()
    fake_cnn = np.ones((len(L.a), 2), dtype=np.float32)
    fake_log_area = np.zeros(L.n)
    fake_ctx = np.zeros((len(L.a), 1), dtype=np.float32)
    n_cols = walls.design(fake_cnn, L, fake_log_area, fake_ctx).shape[1]

    # Put distinct weights per quarter so we verify each quarter uses its own fold weights
    W = np.zeros((4, n_cols), dtype=np.float64)
    for qi in range(4):
        W[qi, 0] = float(qi + 1)
    np.savez_compressed(paths.TRANSFER_DIR / "walls.npz", weights=W)

    monkeypatch.setattr(lots, "load_lots", lambda: L)
    monkeypatch.setattr(walls, "parcel_geometry_features", lambda _l: (fake_log_area, fake_ctx))
    monkeypatch.setattr(features, "extract_pair_crossings", lambda _l: {})
    monkeypatch.setattr(features, "infer_series_maps", lambda *a, **k: tmp_path)
    monkeypatch.setattr(features, "extract_all_cnn_features", lambda *a, **k: fake_cnn)

    res = transfer.build_walls(device="cpu")
    assert res["pairs"] == len(L.a) and res["model"] == "BoundaryNet"
    for qi, q in enumerate(paths.QUARTERS):
        lo = np.load(runs.WALLS_DIR / f"walls_{q}.npz")["lo_ab"]
        assert np.allclose(lo, float(qi + 1))


# --- sample_crop zoom/quarter isolation, rasterize_cuts_batch, and dens^4 overlap weighting --------------------

def _make_fake_sheet(h: int = 800, w: int = 800, n_cuts: int = 400):
    """Build an in-memory SheetData without touching disk."""
    rng = np.random.default_rng(3)
    sh = train.SheetData.__new__(train.SheetData)
    sh.series, sh.sheet, sh.h, sh.w = "test", "s1", h, w
    sh.lum = np.full((h, w), 240, dtype=np.uint8)
    sh.street = np.zeros((h, w), dtype=np.uint8)
    sh.edge = np.zeros((h, w), dtype=np.uint8)
    # Place cuts densely in a 200x200 box near the centre with exact length 20 px
    x0 = rng.uniform(300.0, 480.0, size=n_cuts).astype(np.float32)
    y0 = rng.uniform(300.0, 480.0, size=n_cuts).astype(np.float32)
    sh.p0 = np.stack([x0, y0], axis=-1)
    sh.p1 = np.stack([x0 + 20.0, y0], axis=-1)
    sh.core_frac = np.full(n_cuts, 0.2, dtype=np.float32)
    sh.sigma_frac = np.full(n_cuts, 0.15, dtype=np.float32)
    sh.says = (np.arange(n_cuts) % 3 == 0)
    # Half in quarter 0 (held out), half in quarter 1 (train)
    q = np.where(np.arange(n_cuts) % 2 == 0, 0, 1).astype(np.int8)
    sh.qa, sh.qb = q, q

    mid = 0.5 * (sh.p0 + sh.p1)
    sh.nx = (w + train.GRID_CELL - 1) // train.GRID_CELL
    sh.ny = (h + train.GRID_CELL - 1) // train.GRID_CELL
    gx = np.clip((mid[:, 0] // train.GRID_CELL).astype(np.int32), 0, sh.nx - 1)
    gy = np.clip((mid[:, 1] // train.GRID_CELL).astype(np.int32), 0, sh.ny - 1)
    cell = gy * sh.nx + gx
    sh.cell_order = np.argsort(cell, kind="stable").astype(np.int32)
    counts = np.bincount(cell, minlength=sh.nx * sh.ny)
    sh.cell_starts = np.zeros(sh.nx * sh.ny + 1, dtype=np.int32)
    np.cumsum(counts, out=sh.cell_starts[1:])
    return sh


def test_sample_crop_exercises_both_zoom_in_and_zoom_out_and_rasterize_batch():
    sh = _make_fake_sheet()
    tr_all = np.flatnonzero((sh.qa != 0) & (sh.qb != 0))
    tr_pos = np.flatnonzero((sh.qa != 0) & (sh.qb != 0) & sh.says)
    rng = np.random.default_rng(11)

    cut_lens = []
    batch_cuts = []
    for _ in range(40):
        res = train.sample_crop(sh, held_q=0, mode="pos", rng=rng, pos_indices=tr_pos, all_indices=tr_all, augment=True)
        assert res is not None
        img, p0, p1, core, sig, says, w = res
        assert img.shape == (3, train.CROP_SIZE, train.CROP_SIZE)
        # Original cut length is 20 px; scaled lengths strictly span both <20 (zoom-out) and >20 (zoom-in)
        cut_lens.append(float(np.hypot(p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]).mean()))
        if len(batch_cuts) < 2:
            batch_cuts.append((p0, p1, core, sig, says, w))

    assert min(cut_lens) < 17.5 and max(cut_lens) > 23.0, f"expected both zoom-out and zoom-in, got [{min(cut_lens):.1f}, {max(cut_lens):.1f}]"

    b_idx, ys, xs, valid, prior, says, weight = train.rasterize_cuts_batch(batch_cuts, train.CROP_SIZE)
    assert len(b_idx) == len(says) == len(weight)
    assert valid.shape[1] <= train.MAX_CUT_STEPS
    assert np.all(ys[valid] >= 0) and np.all(ys[valid] < train.CROP_SIZE)
    assert np.all(xs[valid] >= 0) and np.all(xs[valid] < train.CROP_SIZE)
    assert np.all((prior >= 0.0) & (prior <= 1.0))


def test_train_quarter_fails_fast_on_empty_split(tmp_path):
    sh = _make_fake_sheet(n_cuts=50)  # <= 200 cuts -> no eligible train/val sheets
    with pytest.raises(ValueError, match="no sheets"):
        train.train_quarter([sh], "nw", tmp_path / "m.pt", device="cpu", steps=1)


def test_score_crossings_on_maps_weights_printed_sheet_over_blank_margin_and_handles_nan(tmp_path, monkeypatch):
    import warnings
    from PIL import Image
    from sfzmaps import config
    from sfzmaps.find import pages as find_pages

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    series = "test-series"
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()

    # Two overlapping sheets: s_blank has white paper (low ink density) and prob=0.0;
    # s_printed has dark ink (high ink density) and prob=1.0.  dens^4 weighting must pick s_printed.
    class _IdentityTr:
        def to_world(self, pts):
            return np.asarray(pts, dtype=np.float64)

        def grid_to_pixel(self, pts, shape):
            out = np.asarray(pts, dtype=np.float64).copy()
            # Emit NaN for crossing 1 to verify NaN-safe filtering without RuntimeWarning
            if len(out) > 1:
                out[1] = np.nan
            return out

    for name, prob_val in (("s_blank", 0), ("s_printed", 255)):
        d = tmp_path / "data" / "warp" / series / name
        d.mkdir(parents=True)
        (d / "transform.json").write_text("{}")
        Image.fromarray(np.full((100, 100), prob_val, dtype=np.uint8)).save(maps_dir / f"{name}.png")

    monkeypatch.setattr(features.SheetTransform, "from_json", classmethod(lambda cls, data, folder=None: _IdentityTr()))
    monkeypatch.setattr(find_pages, "load_scan", lambda key: (
        np.ones((100, 100), dtype=np.float32) if key[1] == "s_blank"
        else np.zeros((100, 100), dtype=np.float32)
    ))
    monkeypatch.setattr(find_pages, "load_keep", lambda key, shape: np.ones(shape, dtype=bool))

    crossings = {
        "w0": np.array([[40.0, 50.0], [40.0, 60.0]], dtype=np.float64),
        "w1": np.array([[60.0, 50.0], [60.0, 60.0]], dtype=np.float64),
        "half_len_ft": np.array([10.0, 10.0], dtype=np.float64),
        "core_half_ft": np.array([0.0, 0.0], dtype=np.float64),
        "is_street": np.array([False, False], dtype=bool),
        "pair": np.array([0, 1], dtype=np.int32),
    }

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        F = features.score_crossings_on_maps(series, maps_dir, crossings, n_pairs=2)

    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    # Pair 0 has coverage (col 1 == 1) and printed sheet's prob=1.0 dominates blank sheet's prob=0.0 (col 2 > 0.99)
    assert F[0, 1] == 1.0 and F[0, 2] > 0.99
    # Pair 1 had NaN transform -> safely skipped (col 1 == 0)
    assert F[1, 1] == 0.0 and np.isfinite(F).all()
