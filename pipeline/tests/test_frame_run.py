"""The frame stage (`frame.run`): one small page end to end with a hand-made model."""
import json
import numpy as np
from PIL import Image

from sfzmaps.frame import blocks, data, learned, run
from sfzmaps.frame.geometry import Canvas

H, W, ROWS, COLS = 300, 240, 30, 24          # a small page on a coarse network grid (10 px patches)
BETA = {"top": -120.0, "bottom": -125.0, "left": -95.0, "right": -100.0}


def test_the_stage_writes_the_cut_placement_reads(tmp_path):
    # a frame turned 0.5 degrees, map inside, the network sure of it: outside.png deletes outside the frame,
    # and outline.json records the fitted frame shape (no legacy erased.png or outside_prob.npz written)
    cv = Canvas.page(0.5, H, W)
    y, x = np.mgrid[0:H, 0:W]
    u, v = cv.uv(x, y)
    inside = (v >= BETA["top"]) & (-v >= BETA["bottom"]) & (u >= BETA["left"]) & (-u >= BETA["right"])
    lum = np.where(inside, 0.9, 0.3).astype(np.float32)
    page = tmp_path / "work" / "s" / "p" / "page.png"
    page.parent.mkdir(parents=True)
    Image.fromarray(np.round(lum * 255).astype(np.uint8)).save(page)
    py, px = np.mgrid[0:ROWS, 0:COLS]
    pu, pv = cv.uv((px + 0.5) * W / COLS - 0.5, (py + 0.5) * H / ROWS - 0.5)
    d = np.minimum.reduce([pv - BETA["top"], -pv - BETA["bottom"], pu - BETA["left"], -pu - BETA["right"]])
    t = np.clip(d / (W / COLS), -1, 1)
    z = np.stack([6 * t, -6 * t, np.full(t.shape, -6.0)]).astype(np.float32)
    job = run.PageJob(sid=("s", "p"), page=page, zs=(z,), temperature=1.0, maps=1,
                      bounds=blocks.BlockBounds((0.0, 0.0), (0.0, 0.0)), chances=learned.Chances(ink=(0.0, 1.0)))
    run._decide(job, run.PARAMS, tmp_path / "out")
    d = run.sheet_dir(tmp_path / "out", ("s", "p"))
    with Image.open(d / run.OUTSIDE_PNG) as im:
        deleted = np.asarray(im.convert("L")) != 0
    assert (deleted != ~inside).mean() < 2 * (H + W) * (W / COLS) / (H * W)   # wrong only along the edge, a patch
    ol = json.loads((d / run.OUTLINE_FILE).read_text())
    assert ol["maps"] == 1 and ol["shape"] is not None
    assert not (d / "erased.png").exists() and not (d / "outside_prob.npz").exists()
    assert (tmp_path / "out" / "look" / "s" / "p.png").exists()


def test_learned_frame_curve_and_calibration_staleness(tmp_path, monkeypatch):
    # At the border (p1 = 0.4), ink is frame (cls 1) while paper is map (cls 0); far inside (p1 = 0.05) both are map,
    # far outside (p1 = 0.95) both are outside. The fitted frame_ink curve must call ink at p1=0.4 outside.
    from sfzmaps.frame import layout, train

    p1 = np.array([[0.05, 0.05, 0.40, 0.40, 0.95, 0.95]] * 20, np.float32)
    lum = np.array([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]] * 20, np.float32)
    cls = np.array([[0, 0, 1, 0, 1, 1]] * 20, np.uint8)
    p = np.stack([1.0 - p1, p1, np.zeros_like(p1)])
    f_ink = learned.frame_ink_rows(p1, lum, cls)
    ch = learned.fit(learned.ink_rows(p, lum, cls), f_ink)
    assert learned.outside_chance(0.40, ch.frame_ink) > 0.6
    assert learned.Chances.from_json(ch.to_json()) == ch

    # Calibration staleness detects missing file, legacy chances (missing frame_ink), or changed sheet list
    labels, test_labels = tmp_path / "labels", tmp_path / "test_labels"
    (labels / "s").mkdir(parents=True)
    test_labels.mkdir(parents=True)
    (labels / "s" / "p0.json").write_text(json.dumps({"polygons": [[[0, 0], [10, 0], [10, 10], [0, 10]]]}))
    monkeypatch.setattr(data, "LABELS", labels)
    monkeypatch.setattr(data, "TEST_LABELS", test_labels)
    cal = tmp_path / "frame-calibration.json"
    assert train.calibration_stale(cal) is not None
    base = {
        "architecture": "FrameNet",
        "input_size": [layout.IN_H, layout.IN_W],
        "oof_seed": layout.OOF_SEED,
        "temperature": 0.7,
        "temperature_interval": [0.5, 0.9],
        "reliability": [],
        "chances": {"ink": [0.0, 1.0], "fitted_on": {}},
        "folds": [[["s", "p0"]]],
        "sheets": [["s", "p0"]],
    }
    cal.write_text(json.dumps(base))
    assert train.calibration_stale(cal) is not None  # missing frame_ink
    base["chances"] = {**ch.to_json(), "fitted_on": {}}
    cal.write_text(json.dumps(base))
    assert train.calibration_stale(cal) is None


def test_fit_chances_and_model_staleness_on_non_square_pages(tmp_path, monkeypatch):
    # Exercises train.chance_rows (including cv2.resize on a non-square H != W scan), train.fit_chances,
    # corners.corner_bounds, and calibration -> model staleness propagation.
    from sfzmaps.frame import corners, layout, train

    work, labels, test_labels, out = tmp_path / "work", tmp_path / "labels", tmp_path / "test_labels", tmp_path / "out"
    test_labels.mkdir(parents=True)
    sids = [("s", f"p{i}") for i in range(4)]
    h, w, rows, cols = 120, 200, 12, 20  # non-square so a transposed cv2.resize fails loudly
    dev = {}
    for idx, sid in enumerate(sids):
        p_img = work / sid[0] / sid[1] / "page.png"
        p_img.parent.mkdir(parents=True)
        lum = np.full((h, w), 255, np.uint8)
        lum[20:100, 30:170] = 200  # map paper/light ink inside
        lum[16:20, 26:174] = 0     # dark frame bar on outside edge
        Image.fromarray(lum).save(p_img)
        lab = labels / sid[0] / f"{sid[1]}.json"
        lab.parent.mkdir(parents=True, exist_ok=True)
        # Include a 30x36 corner box on sheet 0 so corner_bounds extracts non-trivial bounds
        poly = ([[30, 20], [170, 20], [170, 70], [134, 70], [134, 100], [30, 100]]
                if idx == 0 else [[30, 20], [170, 20], [170, 100], [30, 100]])
        lab.write_text(json.dumps({"polygons": [poly]}))
        py, px = np.mgrid[0:rows, 0:cols]
        inside = (py >= 2) & (py < 10) & (px >= 3) & (px < 17)
        z = np.stack([np.where(inside, 4.0, -4.0), np.where(inside, -4.0, 4.0), np.full((rows, cols), -8.0)])
        dev[sid] = z[None].astype(np.float32)
    kinds = tmp_path / "page_kinds.csv"
    kinds.write_text("series,sheet,kind,maps\n" + "\n".join(f"{s},{h_},map,1" for s, h_ in sids) + "\n")

    monkeypatch.setattr(data, "WORK", work)
    monkeypatch.setattr(data, "LABELS", labels)
    monkeypatch.setattr(data, "TEST_LABELS", test_labels)
    monkeypatch.setattr(data, "PAGE_KINDS", kinds)
    monkeypatch.setattr(train, "PROCESSES", 1)

    fitted = train.fit_chances(sids, dev, 1.0)
    ch = learned.Chances.from_json(fitted)
    assert len(ch.frame_ink) == 2
    assert learned.outside_chance(0.9, ch.frame_ink) > learned.outside_chance(0.1, ch.frame_ink)
    cb = corners.corner_bounds(sids, root=labels, page_kinds=kinds)
    assert cb.min_short_frac > 0.2 and cb.max_aspect is not None and cb.max_aspect < 2.0

    cal_path = tmp_path / "frame-calibration.json"
    cal = {
        "architecture": "FrameNet",
        "input_size": [layout.IN_H, layout.IN_W],
        "oof_seed": layout.OOF_SEED,
        "temperature": 0.7,
        "temperature_interval": [0.5, 0.9],
        "reliability": [],
        "chances": fitted,
        "folds": [[list(s)] for s in sids],
        "sheets": [list(s) for s in sids],
    }
    cal_path.write_text(json.dumps(cal))
    monkeypatch.setattr(data, "CALIBRATION", cal_path)

    model_dir = out / run.MODEL_DIR
    model_dir.mkdir(parents=True)
    for seed in layout.MODEL_SEEDS:
        (model_dir / f"model-{seed}.pt").write_bytes(b"stub-model")
    meta = {
        "architecture": "FrameNet",
        "input_size": [layout.IN_H, layout.IN_W],
        "model_seeds": list(layout.MODEL_SEEDS),
        "temperature": cal["temperature"],
        "temperature_interval": cal["temperature_interval"],
        "reliability": [],
        "chances": fitted,
        "folds": cal["folds"],
        "sheets": cal["sheets"],
    }
    (model_dir / "model.json").write_text(json.dumps(meta))
    assert run.model_stale(out) is None
    # dev_logits_stale validates calibration digest + sheet keys, and rejects missing/mismatched archives
    assert train.dev_logits_stale(out, cal_path) is not None
    np.savez(
        out / train.DEV_LOGITS,
        _calibration_sha256=np.array(train.calibration_digest(cal)),
        **{f"{s}/{h_}": z for (s, h_), z in dev.items()},
    )
    assert train.dev_logits_stale(out, cal_path) is None
    assert set(train.load_dev_logits(out)) == set(sids)
    # Updating calibration temperature invalidates both the model and dev_logits.npz automatically
    cal["temperature"] = 0.85
    cal_path.write_text(json.dumps(cal))
    assert run.model_stale(out) is not None
    assert train.dev_logits_stale(out, cal_path) is not None
    # fit() refuses with StaleFeatures when calibration is stale (missing reliability key)
    del cal["reliability"]
    cal_path.write_text(json.dumps(cal))
    assert train.calibration_stale(cal_path) is not None
    try:
        train.fit("cpu", out=out, cal_path=cal_path)
        assert False, "expected StaleFeatures when calibration is stale"
    except train.StaleFeatures:
        pass

    # Verify fitted frame_ink and corner_bounds flow end-to-end through PageJob -> _decide -> outline.json
    job = run.PageJob(sid=sids[0], page=work / sids[0][0] / sids[0][1] / "page.png", zs=tuple(dev[sids[0]]),
                      temperature=0.7, maps=1,
                      bounds=blocks.BlockBounds((0.0, 0.0), (0.0, 0.0)), chances=ch, corner_bounds=cb)
    run._decide(job, run.PARAMS, out)
    ol = json.loads((run.sheet_dir(out, sids[0]) / run.OUTLINE_FILE).read_text())
    assert ol["shape"] is not None and all(v != "page edge" for v in ol["shape"]["frame"]["sides"].values())


def test_framenet_train_predict_and_orientation_roundtrip():
    from sfzmaps.frame import layout

    rng = np.random.default_rng(7)
    # Portrait page (H > W) and landscape page (W > H)
    lum_p = rng.uniform(0.2, 1.0, (180, 120)).astype(np.float32)
    lum_l = rng.uniform(0.2, 1.0, (120, 180)).astype(np.float32)
    cls_p = rng.integers(0, 3, lum_p.shape, dtype=np.uint8)
    cls_l = rng.integers(0, 3, lum_l.shape, dtype=np.uint8)

    xp, trp = layout.make_input(lum_p, "cpu")
    xl, trl = layout.make_input(lum_l, "cpu")
    assert trp is True and trl is False
    assert xp.shape == (layout.IN_CHANNELS, layout.IN_H, layout.IN_W)
    assert xl.shape == (layout.IN_CHANNELS, layout.IN_H, layout.IN_W)

    tp = layout.make_targets(cls_p, lum_p, trp)
    tl = layout.make_targets(cls_l, lum_l, trl)
    assert tp[0].shape == (layout.CLASSES, layout.OUT_H, layout.OUT_W)
    assert np.allclose(tp[0].sum(axis=0), 1.0, atol=1e-5)

    m = layout.train_model([xp, xl], [tp, tl], seed=0, device="cpu", epochs=1)
    zp = layout.predict_logits([m], xp, trp, "cpu")
    zl = layout.predict_logits([m], xl, trl, "cpu")
    # Portrait logits are transposed back to (OUT_W, OUT_H); landscape stay (OUT_H, OUT_W)
    assert zp.shape == (1, layout.CLASSES, layout.OUT_W, layout.OUT_H)
    assert zl.shape == (1, layout.CLASSES, layout.OUT_H, layout.OUT_W)
    assert np.isfinite(zp).all() and np.isfinite(zl).all()


def test_sample_page_logits_and_on_page_matches_shapely():
    import shapely
    from sfzmaps.frame import layout, sumrect

    rng = np.random.default_rng(11)
    zs = [rng.standard_normal((3, 12, 10)).astype(np.float32) for _ in range(3)]
    shape_ = (120, 100)
    idx = rng.integers(0, shape_[0] * shape_[1], size=500)
    ref = np.stack([layout.page_logits(a, shape_).reshape(3, -1)[:, idx] for a in zs]).astype(np.float32)
    got = layout.sample_page_logits(zs, shape_, idx)
    assert np.allclose(ref, got, atol=1e-5)

    lat = sumrect.Lattice.of(17.5, 4.3, 3.1, (40, 35))
    t = np.radians(lat.phi)
    c, s = np.cos(t), np.sin(t)
    u = lat.u_edge(np.arange(lat.ni) + 0.5)
    v = lat.v_edge(np.arange(lat.nj) + 0.5)
    U, V = np.meshgrid(u, v)
    x = 35 / 2 + c * U - s * V
    y = 40 / 2 + s * U + c * V
    got_area = sumrect.on_page(lat, x, y)
    corners = []
    for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        a, b = du * lat.su / 2, dv * lat.sv / 2
        corners.append(np.stack([x.ravel() + c * a - s * b, y.ravel() + s * a + c * b], -1))
    cells = shapely.polygons(np.stack(corners, 1))
    ref_area = (shapely.area(shapely.intersection(cells, shapely.box(0, 0, 35, 40))) / (lat.su * lat.sv)).reshape(x.shape)
    assert np.allclose(got_area, ref_area, atol=1e-12)


def test_review_edge_cases_sumrect_calibrate_strips_and_legacy(tmp_path):
    from sfzmaps.frame import calibrate, decide, shape, sumrect

    # 1. sumrect.max_sum_rect on zero-padded all-negative array returns 0.0 (not negative), and handles tall R > C
    neg_pad = np.pad(np.full((3, 4), -2.0, dtype=np.float32), 2)
    val, r0, r1, c0, c1 = sumrect.max_sum_rect(neg_pad)
    assert val == 0.0 and neg_pad[r0:r1 + 1, c0:c1 + 1].sum() == 0.0
    tall = np.full((9, 4), -1.0, dtype=np.float32)
    tall[3:7, 1:3] = 2.5
    assert sumrect.max_sum_rect(tall) == (20.0, 3, 6, 1, 2)

    # 2. sumrect.on_page handles cells wider than the page (w < 2 * hx) via exact Shapely fallback
    narrow_lat = sumrect.Lattice.of(0.0, 20.0, 2.0, (100, 10))
    assert np.isclose(sumrect.on_page(narrow_lat, np.array([[5.0]]), np.array([[50.0]]))[0, 0], 0.5, atol=1e-12)

    # 3. calibrate.draw chunked path (> 2^18 px), CPU device honoring, and fit_temperature / interval / reliability
    rng = np.random.default_rng(5)
    lum_big = np.full((600, 500), 1.0, dtype=np.float32)
    lum_big[100:200, 100:200] = 0.0
    idx = calibrate.draw(lum_big, rng, 1000)
    assert idx.size == 1000 and np.all(lum_big.ravel()[idx] == 0.0)
    z_cal = np.array([[[2.0, -2.0, -2.0], [-2.0, 2.0, -2.0], [-2.0, -2.0, 2.0]]], dtype=np.float32)
    z_cal = np.repeat(z_cal, 200, axis=2)
    y_cal = np.repeat(np.array([0, 1, 2], dtype=np.uint8), 200)
    samples = [(z_cal, y_cal), (z_cal, y_cal)]
    assert calibrate._cal_device(samples, device="cpu") == "cpu"
    t = calibrate.fit_temperature(samples, device="cpu")
    lo, hi = calibrate.temperature_interval(samples, n=10, centre=t, device="cpu")
    rel = calibrate.reliability(samples, t, bins=5)
    assert 0.0 < lo <= t <= hi and sum(r["n"] for r in rel) == 1200

    # 4. Strip-boundary crossing (H > 512): _chances_learned_compact matches full learned.apply + cost_field
    h, w = 600, 64
    zs = [rng.standard_normal((3, 16, 12)).astype(np.float32) for _ in range(2)]
    # Force strong class-2 signal across all rows so compact path evaluates the full height
    for z in zs:
        z[2, :, :] += 3.0
    lum_s = rng.uniform(0.0, 1.0, (h, w)).astype(np.float32)
    ch = learned.Chances(ink=(0.3, 1.2), frame_ink=(0.5, 1.1))
    p_full = learned.apply(run.chances(zs, (h, w), 0.8), ch)
    D_ref = shape.cost_field(p_full, lum_s)
    p2_ref = p_full[2] > decide.cut_level()
    D_got, p2_got = run._chances_learned_compact(zs, lum_s, 0.8, ch)
    assert D_got is not None and np.allclose(D_got, D_ref, atol=1e-5)
    assert np.array_equal(p2_got, p2_ref)
    # And when class-2 is absent everywhere, coarse gate skips allocation completely
    zs_no2 = [np.stack([np.full((16, 12), 4.0), np.full((16, 12), -4.0), np.full((16, 12), -8.0)]).astype(np.float32)]
    D_skip, p2_skip = run._chances_learned_compact(zs_no2, lum_s, 0.8, ch)
    assert D_skip is None and not p2_skip.any()
    # Provable 2x2 upper bound catches bilinear logit-interpolation p2 spikes even when coarse cell centres are <= 0.05
    z_spike = np.zeros((3, 4, 4), dtype=np.float32)
    z_spike[0, :, :2] = 0.0
    z_spike[0, :, 2:] = 7.5
    z_spike[1, :, :2] = 7.5
    z_spike[1, :, 2:] = 0.0
    z_spike[2, :, :] = 3.9
    D_sp, p2_sp = run._chances_learned_compact([z_spike], np.zeros((64, 64), np.float32), 0.7,
                                               learned.Chances(ink=(1.35, 0.9)))
    assert D_sp is not None and p2_sp.any()
    # Partial row band initializes uncomputed map rows to positive COST_MAP * (1 - lum), preventing block expansion
    z_bot = np.stack([np.full((20, 12), 6.0), np.full((20, 12), -6.0), np.full((20, 12), -8.0)]).astype(np.float32)
    z_bot[0, -1, :] = -6.0
    z_bot[2, -1, :] = 6.0
    lum_part = np.full((1200, 64), 0.2, dtype=np.float32)
    D_part, p2_part = run._chances_learned_compact([z_bot], lum_part, 0.8, ch)
    assert D_part is not None and p2_part[-10:].any()
    assert np.allclose(D_part[:100], decide.COST_MAP * (1.0 - lum_part[:100]), atol=1e-5)

    # 5. model_stale and load_model reject legacy head_seeds model.json
    mdir = tmp_path / run.MODEL_DIR
    mdir.mkdir(parents=True)
    (mdir / "model.json").write_text(json.dumps({"head_seeds": [0], "folds": [], "sheets": []}))
    assert run.model_stale(tmp_path) is not None
    try:
        run.load_model(tmp_path)
        assert False, "expected FileNotFoundError for legacy model.json"
    except FileNotFoundError:
        pass


def test_frame_lo_vals_bit_exact_and_mosaic_reuses_saved_look_png(tmp_path, monkeypatch):
    import math
    from sfzmaps.frame import look, sumrect

    # 1. _frame_lo_vals matches full formula bit-for-bit across all 4 (lo_const, hi_const) saturation regimes
    rng = np.random.default_rng(0)
    p1 = np.concatenate([np.zeros(100), np.full(100, 1.0), rng.uniform(0, 1, 200)]).astype(np.float32).reshape(20, 20)
    lum = rng.uniform(0, 1, (20, 20)).astype(np.float32)
    one, eps, ome = np.float32(1.0), np.float32(learned.EPS), np.float32(1.0 - learned.EPS)
    for c0, c1 in [(1.575, 1.594), (0.0, 1.0), (5.0, 0.2), (-5.0, 0.2)]:
        c0f, c1f = np.float32(c0), np.float32(c1)
        p1_b = np.clip(p1, eps, ome)
        ink_b = np.clip(one - lum, np.float32(0.0), one)
        z_b = np.clip(c0f + c1f * np.log(p1_b / (one - p1_b)), np.float32(-30.0), np.float32(30.0))
        c_mix = np.clip(ink_b * (one / (one + np.exp(-z_b))) + (one - ink_b) * p1_b, eps, ome)
        ref = np.log((one - c_mix) / c_mix)
        z_lo = np.float32(np.clip(c0 + c1 * math.log(float(eps) / float(ome)), -30.0, 30.0))
        z_hi = np.float32(np.clip(c0 + c1 * math.log(float(ome) / float(eps)), -30.0, 30.0))
        got = sumrect._frame_lo_vals(
            p1, lum, c0f, c1f, eps, ome,
            bool(1.0 / (1.0 + math.exp(-float(z_lo))) <= float(eps)),
            bool(1.0 / (1.0 + math.exp(-float(z_hi))) >= float(ome)),
            np.float32(np.log((one - eps) / eps)),
            np.float32(np.log((one - ome) / ome)),
        )
        assert np.array_equal(got, ref), (c0, c1)

    # 2. look._render_mosaic_page reuses fresh out/look/<series>/<sheet>.png without decoding page.png,
    #    and falls back cleanly to page.png when corrupt or older than outside.png
    out = tmp_path / "out"
    sid = ("s", "p")
    d = run.sheet_dir(out, sid)
    d.mkdir(parents=True)
    page_png = tmp_path / "page.png"
    Image.fromarray(np.full((64, 48), 128, dtype=np.uint8)).save(page_png)
    Image.fromarray(np.zeros((64, 48), dtype=bool)).save(d / run.OUTSIDE_PNG)
    full = look.save_sheet_picture(out, sid, np.full((64, 48), 0.5, dtype=np.float32), np.zeros((64, 48), dtype=bool))
    real_load = data.load_luminance
    monkeypatch.setattr(data, "load_luminance", lambda _p: (_ for _ in ()).throw(AssertionError("should not decode page.png")))
    res = look._render_mosaic_page(sid, page_png, out, None)
    assert res is not None and res[0] == sid and max(res[1].size) <= look.MOSAIC_SIDE
    # Corrupt look PNG falls back cleanly to re-rendering from page.png
    full.write_bytes(b"corrupt")
    monkeypatch.setattr(data, "load_luminance", real_load)
    res2 = look._render_mosaic_page(sid, page_png, out, None)
    assert res2 is not None and res2[0] == sid and max(res2[1].size) <= look.MOSAIC_SIDE

