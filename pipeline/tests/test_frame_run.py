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
    # erased.png keeps the page inside it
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
    with Image.open(d / run.ERASED_PNG) as im:
        erased = np.asarray(im)
    assert (erased[~deleted] == np.round(lum * 255).astype(np.uint8)[~deleted]).all()


def test_learned_frame_curve_and_corner_bounds_trigger_staleness(tmp_path):
    # At the border (p1 = 0.4), ink is frame (cls 1) while paper is map (cls 0); far inside (p1 = 0.05) both are map,
    # far outside (p1 = 0.95) both are outside. The fitted frame_ink curve must call ink at p1=0.4 outside.
    p1 = np.array([[0.05, 0.05, 0.40, 0.40, 0.95, 0.95]] * 20, np.float32)
    lum = np.array([[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]] * 20, np.float32)
    cls = np.array([[0, 0, 1, 0, 1, 1]] * 20, np.uint8)
    p = np.stack([1.0 - p1, p1, np.zeros_like(p1)])
    f_ink = learned.frame_ink_rows(p1, lum, cls)
    ch = learned.fit(learned.ink_rows(p, lum, cls), f_ink)
    assert learned.outside_chance(0.40, ch.frame_ink) > 0.6
    assert learned.Chances.from_json(ch.to_json()) == ch
    cb = {"min_short_frac": 0.17, "max_aspect": 1.85}
    # Older model.json missing frame_ink or corner_bounds is flagged as stale by _chances_stale
    assert run._chances_stale(tmp_path, {"chances": {"ink": [0.0, 1.0], "fitted_on": {}}, "corner_bounds": cb}) is not None
    assert run._chances_stale(tmp_path, {"chances": {**ch.to_json(), "fitted_on": {}}}) is not None
    assert run._chances_stale(tmp_path, {"chances": {**ch.to_json(), "fitted_on": {}}, "corner_bounds": cb}) is None


def test_fit_chances_and_partial_refit_on_non_square_pages(tmp_path, monkeypatch):
    # Exercises run.chance_rows (including cv2.resize on a non-square H != W scan), run.fit_chances, corner_bounds,
    # and the chances-only fast path of run.fit when heads/reducer are already current.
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

    model_dir = out / run.MODEL_DIR
    model_dir.mkdir(parents=True)
    reducer = out / run.REDUCER_FILE
    reducer.write_bytes(b"stub-reducer")
    (model_dir / "head-0.pt").write_bytes(b"stub-head")
    np.savez(model_dir / run.DEV_LOGITS, **{f"{s}/{h_}": z for (s, h_), z in dev.items()})
    (model_dir / "model.json").write_text(json.dumps({
        "head_seeds": [0], "folds": [[list(s)] for s in sids], "sheets": [list(s) for s in sids],
        "temperature": 1.0,
        "reducer": {"file": run.REDUCER_FILE, "sha256": run._sha256(reducer), "pages": [f"{s}/{h_}" for s, h_ in sids]},
        "chances": {"ink": [0.0, 1.0], "fitted_on": {"sheets": 4, "ink": 1.0}},
    }))

    monkeypatch.setattr(data, "WORK", work)
    monkeypatch.setattr(data, "LABELS", labels)
    monkeypatch.setattr(data, "TEST_LABELS", test_labels)
    monkeypatch.setattr(data, "PAGE_KINDS", kinds)
    monkeypatch.setattr(run, "PROCESSES", 1)

    assert run._heads_stale(out) is None
    assert run.model_stale(out) is not None
    meta = run.fit("cpu", out=out)
    assert run.model_stale(out) is None
    ch = learned.Chances.from_json(meta["chances"])
    assert len(ch.frame_ink) == 2
    assert learned.outside_chance(0.9, ch.frame_ink) > learned.outside_chance(0.1, ch.frame_ink)
    cb = run._corner_bounds(meta["corner_bounds"])
    assert cb.min_short_frac > 0.2 and cb.max_aspect is not None and cb.max_aspect < 2.0
    # Verify fitted frame_ink and corner_bounds flow end-to-end through PageJob -> _decide -> outline.json
    job = run.PageJob(sid=sids[0], page=work / sids[0][0] / sids[0][1] / "page.png", zs=tuple(dev[sids[0]]),
                      temperature=float(meta["temperature"]), maps=1,
                      bounds=blocks.BlockBounds((0.0, 0.0), (0.0, 0.0)), chances=ch, corner_bounds=cb)
    run._decide(job, run.PARAMS, out)
    ol = json.loads((run.sheet_dir(out, sids[0]) / run.OUTLINE_FILE).read_text())
    assert ol["shape"] is not None and all(v != "page edge" for v in ol["shape"]["frame"]["sides"].values())

