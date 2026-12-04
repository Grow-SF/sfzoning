import contextlib
import csv
import dataclasses
import json
import math
import types

import numpy as np
import pytest
from PIL import Image

from sfzmaps.frame import (
    calibrate,
    corners,
    data,
    decide,
    layout,
    learned,
    measure,
    rules,
    run,
    scores,
    shape,
    spreads,
    year,
)
from synthetic_frame import measured_model

H, W = 40, 48
REAL_RUN = rules.RUN
RULE = 4            # the toy frame rule's distance in from the page edge
B = RULE + 2        # the label's edge: map is [B, W - B] x [B, H - B], outlines included


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """Few resamples and head steps, two head seeds, no process pool: the real counts are for real pages."""
    monkeypatch.setattr(calibrate, "N_CAL", 2_000)
    monkeypatch.setattr(calibrate, "CAL_BOOT", 5)
    monkeypatch.setattr(layout, "COMPONENTS", 5)
    monkeypatch.setattr(layout, "HEAD_MAX_STEPS", 5)
    monkeypatch.setattr(layout, "HEAD_SEEDS", (0, 1))
    monkeypatch.setattr(run, "PROCESSES", 1)
    monkeypatch.setattr(rules, "RUN", 15)          # the toy pages' rules are 32-40 px long


def _labelled_lum(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lum = np.ones((H, W), np.float32)
    lum[RULE:H - RULE, RULE:W - RULE] = 0.1                   # the rule: 2 px wide, outside the label
    lum[B:H - B, B:W - B] = 1.0
    for _ in range(3):
        r = int(rng.integers(RULE + 4, H - RULE - 6))
        lum[r:r + 2, RULE + 4:W - RULE - 4] = 0.3
    lum[30:34, 30:36] = 0.2                                  # a printed block
    return lum


def _unlabelled_lum(i: int) -> np.ndarray:
    lum = np.ones((H, W), np.float32)
    lum[:, 10 + 3 * i] = 0.1
    lum[5:9, 3:3 + i + 1] = 0.6
    return lum


def _save(lum: np.ndarray, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(lum * 255).astype(np.uint8)).save(path)


UNLABELLED = [("a", "u0"), ("b", "u0"), ("b", "u1")]
TEST = [("a", "u0"), ("b", "u1")]          # unlabelled for training; labelled in the test folder
TEST_BOX = [[2, 4], [11, 4], [11, 10], [2, 10]]   # over a/u0's printed block


@pytest.fixture
def fake_world(tmp_path, monkeypatch, tiny_backbone):
    """Two series, each with three labelled map pages (s0..s2; each s1 has a removed block), unlabelled map pages
    (a/u0, b/u0, b/u1; a/u0 and b/u1 are the test sheets, labelled in their own folder, a/u0 with a box) and a cover
    (c0), under tmp_path; the stand-in backbone; plenty of free disk.  The data paths point there.  Returns (training
    sheets, out dir)."""
    work, labels, kinds = tmp_path / "work", tmp_path / "labels", tmp_path / "page_kinds.csv"
    monkeypatch.setattr(data, "WORK", work)
    monkeypatch.setattr(data, "LABELS", labels)
    monkeypatch.setattr(data, "TEST_LABELS", tmp_path / "labels-test")
    monkeypatch.setattr(data, "PAGE_KINDS", kinds)
    monkeypatch.setattr(data, "OUT", tmp_path / "out")
    monkeypatch.setattr(layout, "load_backbone", lambda device: tiny_backbone)
    monkeypatch.setattr(run.shutil, "disk_usage", lambda p: types.SimpleNamespace(total=1e12, used=0, free=1e12))
    rows, labelled = [], []
    pages = ([(s, f"s{j}", "map") for s in "ab" for j in range(3)] + [(s, h, "map") for s, h in UNLABELLED]
             + [("a", "c0", "cover")])
    for i, (s, sheet, kind) in enumerate(pages):
        if sheet.startswith("s"):
            _save(_labelled_lum(i), data.page_path(s, sheet, work))
            label = {"polygons": [[[B, B], [W - B, B], [W - B, H - B], [B, H - B]]]}
            if sheet == "s1":
                label["remove"] = [[[29, 29], [37, 29], [37, 35], [29, 35]]]
            (labels / s).mkdir(parents=True, exist_ok=True)
            (labels / s / f"{sheet}.json").write_text(json.dumps(label))
            labelled.append((s, sheet))
        elif kind == "map":
            _save(_unlabelled_lum(i), data.page_path(s, sheet, work))
        else:
            _save(np.ones((H, W), np.float32), data.page_path(s, sheet, work))
        rows.append({"series": s, "sheet": sheet, "kind": kind, "checked": "test", "maps": ""})
    for s, sheet in TEST:
        label = {"polygons": [[[B, B], [W - B, B], [W - B, H - B], [B, H - B]]]}
        if s == "a":
            label["remove"] = [TEST_BOX]
        (tmp_path / "labels-test" / s).mkdir(parents=True, exist_ok=True)
        (tmp_path / "labels-test" / s / f"{sheet}.json").write_text(json.dumps(label))
    with open(kinds, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["series", "sheet", "kind", "checked", "maps"])
        wr.writeheader()
        wr.writerows(rows)
    return sorted(labelled), tmp_path / "out"


def _pixel_shape(p_net, p_learned, lum, model, params, bounds, maps=1, labels=None, timing=None, **year_):
    """A fast stand-in for the shape decision (for the tests of the run's orchestration): the per-pixel cut (the
    year's arguments, `year_`, ignored)."""
    return decide.decide(p_net, lum, maps), None


@pytest.fixture
def pixel_shape(monkeypatch):
    monkeypatch.setattr(shape, "decide", _pixel_shape)


def _feat(out, sid):
    return np.load(layout.features_dir(out) / sid[0] / f"{sid[1]}.npy")


def _files(root):
    return {p.relative_to(root) for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def spy_train_head(monkeypatch):
    """Every head trained (the real training): the features of the pages it trained on, its seed and the head."""
    calls, real = [], layout.train_head

    def spy(feats, targets, seed, device="cpu"):
        head = real(feats, targets, seed, device)
        calls.append({"feats": [np.asarray(f) for f in feats], "seed": seed, "head": head})
        return head
    monkeypatch.setattr(layout, "train_head", spy)
    return calls


def _trained_on(call, feats):
    return {sid for sid, f in feats.items() if any(np.array_equal(f, g) for g in call["feats"])}


def _q(path):
    with np.load(path) as z:
        return z["q"]


def _written(p):
    return np.round(np.clip(p[1] + p[2], 0.0, 1.0) * 255.0).astype(np.uint8)


def test_fit_refuses_a_test_sheet_that_is_also_trained_on(fake_world):
    labelled, out = fake_world
    (data.TEST_LABELS / "a" / "s0.json").write_text((data.LABELS / "a" / "s0.json").read_text())
    with pytest.raises(ValueError, match="a/s0"):
        run.fit("cpu", out)
    assert not out.exists()                                     # before any features or heads


def test_no_test_sheet_reaches_training(fake_world, spy_train_head, monkeypatch):
    labelled, out = fake_world
    sampled, real_fit = [], calibrate.fit_temperature

    def spy_fit(samples):
        sampled.append(len(samples))
        return real_fit(samples)
    monkeypatch.setattr(calibrate, "fit_temperature", spy_fit)
    run.fit("cpu", out)
    feats = {sid: _feat(out, sid) for sid in labelled + TEST}
    assert len(spy_train_head) == (run.TEMPERATURE_FOLDS + 1) * len(layout.HEAD_SEEDS)
    for call in spy_train_head:
        seen = _trained_on(call, feats)
        assert not seen & set(TEST) and len(seen) == len(call["feats"])
    assert sampled and all(n == len(labelled) for n in sampled)      # the temperature: the training sheets only
    meta = json.loads((out / run.MODEL_DIR / "model.json").read_text())
    assert meta["sheets"] == [list(s) for s in labelled]


def test_dev_sheets_are_cut_by_heads_that_did_not_train_on_them(fake_world, spy_train_head, pixel_shape):
    """Orchestration test (the shape decision is stubbed with the per-pixel cut)."""
    labelled, out = fake_world
    marks = []

    @contextlib.contextmanager
    def turn():
        marks.append(len(spy_train_head))
        yield
        marks.append(len(spy_train_head))
    fitted = run.fit("cpu", out, turn=turn)
    total = (run.TEMPERATURE_FOLDS + 1) * len(layout.HEAD_SEEDS)
    assert marks == [0, total]                                   # every head inside the one GPU turn

    feats = {sid: _feat(out, sid) for sid in labelled}
    folds = [labelled[k::run.TEMPERATURE_FOLDS] for k in range(run.TEMPERATURE_FOLDS)]
    heads, final = {}, []
    for c in spy_train_head:
        left_out = set(labelled) - _trained_on(c, feats)
        if not left_out:
            final.append(c["seed"])
            continue
        k = next(k for k, f in enumerate(folds) if set(f) == left_out)    # a fold, held out whole
        heads.setdefault(k, {})[c["seed"]] = c["head"]
    assert sorted(heads) == list(range(run.TEMPERATURE_FOLDS))
    assert all(sorted(h) == list(layout.HEAD_SEEDS) for h in heads.values())
    assert sorted(final) == list(layout.HEAD_SEEDS)

    with np.load(out / run.MODEL_DIR / run.DEV_LOGITS) as z:
        assert sorted(z.files) == sorted(f"{s}/{h}" for s, h in labelled)
        for k, fold in enumerate(folds):
            for sid in fold:
                want = np.stack([layout.head_logits(heads[k][s], feats[sid]) for s in layout.HEAD_SEEDS])
                np.testing.assert_array_equal(z[f"{sid[0]}/{sid[1]}"], want)   # exact: the follow-up fits on them

    result = run.score_dev(out)
    written = json.loads((out / run.DEV_DIR / run.SCORES_FILE).read_text())
    assert [(r["series"], r["sheet"]) for r in written["sheets"]] == labelled
    assert written["temperature"] == fitted["temperature"] and written["sheets"] == result["sheets"]
    assert written["pooled"] == pytest.approx(scores.pooled_split([r["split"] for r in written["sheets"]]),
                                              nan_ok=True)
    boxes = {(r["series"], r["sheet"]): len(r["split"]["boxes"]) for r in written["sheets"]}
    assert boxes == {sid: int(sid[1] == "s1") for sid in labelled}       # scored against each label's removes


def test_test_sheets_are_cut_by_the_final_heads(fake_world):
    """The real shape decision on the toy pages."""
    labelled, out = fake_world
    run.fit("cpu", out)
    result = run.score_test(out)
    assert [(r["series"], r["sheet"]) for r in result["sheets"]] == TEST
    for sid in TEST:
        d = run.sheet_dir(out / run.TEST_DIR, sid)
        assert json.loads((d / run.OUTLINE_FILE).read_text())["shape"] is not None
    row = result["sheets"][0]
    assert len(row["split"]["boxes"]) == 1 and row["split"]["box_ink"] > 0     # scored on the test folder's label
    assert json.loads((out / run.TEST_DIR / run.SCORES_FILE).read_text())["sheets"] == result["sheets"]


def test_the_model_is_stale_until_fitted_and_when_its_inputs_change(fake_world):
    labelled, out = fake_world
    run.extract_features(labelled + TEST, "cpu", out)
    assert "missing" in run.model_stale(out)
    run.fit("cpu", out)
    assert run.model_stale(out) is None
    new = data.LABELS / "b" / "u0.json"                                      # a training label added
    new.write_text((data.LABELS / "b" / "s0.json").read_text())
    assert "training sheets" in run.model_stale(out)
    new.unlink()
    assert run.model_stale(out) is None
    meta_path = out / run.MODEL_DIR / "model.json"
    meta = json.loads(meta_path.read_text())
    meta["reducer"]["sha256"] = "0" * 64
    meta_path.write_text(json.dumps(meta))
    assert "reducer" in run.model_stale(out)


def test_sample_draws_the_same_px_as_calibrate():
    rng = np.random.default_rng(1)
    zs = [rng.normal(size=(3, 5, 6)).astype(np.float32) for _ in range(2)]
    lum = rng.random((40, 48)).astype(np.float32)
    cls = rng.integers(0, 3, (40, 48)).astype(np.uint8)
    got = run.sample_patch_logits(zs, cls, lum, np.random.default_rng(7), 500)
    want = calibrate.sample([layout.page_logits(z, lum.shape) for z in zs], cls, lum, np.random.default_rng(7), 500)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])


def test_a_fit_that_stops_part_way_leaves_no_model(fake_world, monkeypatch):
    labelled, out = fake_world
    run.fit("cpu", out)

    def boom(*args, **kwargs):
        raise RuntimeError("crash mid-run")
    monkeypatch.setattr(layout, "train_head", boom)
    with pytest.raises(RuntimeError):
        run.fit("cpu", out)
    assert not (out / run.MODEL_DIR / "model.json").exists() and run.model_stale(out)


def test_score_pool_matches_one_process(fake_world, tmp_path, monkeypatch):
    """The process pool (spawned workers, the real shape decision) gives what one process gives."""
    labelled, out = fake_world
    monkeypatch.setattr(rules, "RUN", REAL_RUN)                  # what the spawned workers import
    rng = np.random.default_rng(0)
    jobs = [run.PageJob(sid=sid, page=data.page_path(*sid, work=data.WORK), labels=data.LABELS,
                        zs=tuple(rng.normal(size=(3, 6, 7)).astype(np.float32) for _ in range(2)),
                        temperature=1.0, maps=1, bounds=run.blk.BlockBounds((20.0, 10.0), (10.0, 8.0)),
                        chances=learned.Chances(rule=(-6.0, 2.0, 1.5), ink=(0.2, 1.0)), border=measured_model())
            for sid in labelled[:3]]
    one = run.pool_map(run.score_page, jobs, run.PARAMS, tmp_path / "one")
    monkeypatch.setattr(run, "PROCESSES", 2)
    assert run.pool_map(run.score_page, jobs, run.PARAMS, tmp_path / "two") == one
    assert [(r["series"], r["sheet"]) for r in one] == labelled[:3]


@pytest.mark.parametrize("mode", ["RGB", "1"])
def test_write_outputs_keeps_colour(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(data, "WORK", tmp_path / "work")
    sid = ("s", "p")
    rng = np.random.default_rng(0)
    paper, frame, ink = (250, 240, 220), (120, 20, 20), (30, 30, 30)
    rgb = np.empty((H, W, 3), np.uint8)
    rgb[...] = frame
    rgb[5:H - 5, 5:W - 5] = paper
    rgb[12:14, 8:40] = ink
    path = data.page_path(*sid, work=data.WORK)
    path.parent.mkdir(parents=True)
    if mode == "RGB":
        Image.fromarray(rgb).save(path)
    else:
        Image.fromarray(rgb.mean(axis=2) > 128).save(path)       # 1-bit: paper True (white), the rest black
    with Image.open(path) as im:
        assert im.mode == mode
        page = np.array(im.convert("L") if mode == "1" else im)

    outside = np.ones((H, W), bool)
    outside[5:H - 5, 5:W - 5] = False
    removed = np.zeros((H, W), bool)
    removed[25:30, 20:28] = True
    decision = decide.Decision(outside, removed, 0.0, 0.0, 0.0)
    p = rng.dirichlet((1.0, 1.0, 1.0), (H, W)).transpose(2, 0, 1).astype(np.float32)
    run.write_outputs(tmp_path / "out", sid, p, decision, 2)

    d = run.sheet_dir(tmp_path / "out", sid)
    with Image.open(d / run.ERASED_PNG) as im:
        assert im.mode == ("RGB" if mode == "RGB" else "L")
        erased = np.asarray(im)
    deleted = decision.deleted
    fill = np.round(np.median(page[~deleted], axis=0)).astype(np.uint8)
    np.testing.assert_array_equal(fill, paper if mode == "RGB" else 255)
    np.testing.assert_array_equal(erased[deleted], np.broadcast_to(fill, erased[deleted].shape))
    np.testing.assert_array_equal(erased[~deleted], page[~deleted])
    with Image.open(d / run.OUTSIDE_PNG) as im:
        assert im.mode == "1"
        np.testing.assert_array_equal(np.asarray(im), deleted)
    with np.load(d / run.PROB_FILE) as z:
        np.testing.assert_array_equal(z["q"], np.round(255 * (p[1] + p[2])).astype(np.uint8))
    outline = json.loads((d / run.OUTLINE_FILE).read_text())
    assert outline["polygons"] == json.loads(json.dumps(decide.outline(deleted))) and outline["maps"] == 2
    assert len(outline["polygons"]) == 1 and len(outline["polygons"][0]["holes"]) == 1
    assert outline["shape"] is None


def test_predict_cuts_every_page_with_the_fitted_model(fake_world):
    """Every map page, the training sheets too, is decided by the final heads; nothing is taken from a dev run."""
    labelled, out = fake_world
    run.fit("cpu", out)

    for sid in labelled:                                        # the outputs a dev run left: never used
        d = run.sheet_dir(out / run.DEV_DIR, sid)
        d.mkdir(parents=True)
        for name in run.PAGE_FILES:
            (d / name).write_bytes(b"dev")
    run.predict_all("cpu", out)

    every = set(UNLABELLED) | set(labelled)
    for sid in every:
        d = run.sheet_dir(out, sid)
        assert {f.name for f in d.iterdir()} == set(run.PAGE_FILES)
        with Image.open(d / run.OUTSIDE_PNG) as im:
            assert im.mode == "1"
        assert "shape" in json.loads((d / run.OUTLINE_FILE).read_text())
    assert not run.sheet_dir(out, ("a", "c0")).exists()
    pages = json.loads((out / run.PAGES_FILE).read_text())
    assert {(p["series"], p["sheet"]) for p in pages} == every
    assert not any("held_out" in p for p in pages)
    assert [p["rank"] for p in pages] == list(range(1, len(pages) + 1)) and pages == run.rank_pages(pages)
    # the toy labels have no page-edge side: the page edge stays possible (the share's Jeffreys predictive, 0.5 of 24
    # sides + 1), so a side whose only candidate is the page edge still has a posterior
    border = json.loads((out / run.MODEL_DIR / "model.json").read_text())["border"]
    assert border["fitted_on"]["page_edge_sides"] == 0 and border["edge_share"] == 0.5 / 25
    for p in pages:                                             # each side and corner's choice, and the least of them
        outline = json.loads((run.sheet_dir(out, (p["series"], p["sheet"])) / run.OUTLINE_FILE).read_text())
        assert p["sides"] == outline["shape"]["sides"] and p["corners"] == outline["shape"]["corners"]
        choices = [*p["sides"].values(), *p["corners"].values()]
        assert not any(math.isnan(c["certainty"]) for c in choices)
        assert min(shape._odds(c["log_odds"], c["certainty"]) for c in choices) == \
            shape._odds(p["least"]["log_odds"], p["least"]["certainty"])


def test_predict_refuses_a_full_disk(monkeypatch, fake_world):
    labelled, out = fake_world
    monkeypatch.setattr(run.shutil, "disk_usage", lambda p: types.SimpleNamespace(total=1e12, used=0, free=19e9))
    with pytest.raises(run.DiskFull, match="20 GB"):
        run.predict_all("cpu", out)
    assert not out.exists() or not _files(out)


def test_a_new_page_after_the_fit_is_refused_not_refitted(fake_world):
    labelled, out = fake_world
    run.fit("cpu", out)
    stamp = (out / "reducer.npz").stat().st_mtime_ns
    _save(_unlabelled_lum(9), data.page_path("b", "u9", data.WORK))       # a page added since
    with open(data.PAGE_KINDS, "a", newline="") as f:
        f.write("b,u9,map,test,\n")
    assert "reducer" in run.model_stale(out) or "pages" in run.model_stale(out)
    with pytest.raises(run.StaleFeatures, match="refit"):
        run.predict_all("cpu", out)
    with pytest.raises(run.StaleFeatures, match="refit"):
        run.score_test(out)
    assert (out / "reducer.npz").stat().st_mtime_ns == stamp                 # never refitted
    assert not (layout.features_dir(out) / "b" / "u9.npy").exists()


def test_predict_series_reads_only_the_named_series_and_refuses_a_stale_model(fake_world):
    labelled, out = fake_world
    run.fit("cpu", out)
    fdir = layout.features_dir(out)
    reducer = (out / run.REDUCER_FILE).read_bytes()
    b_feats = {f.name: f.read_bytes() for f in (fdir / "b").iterdir()}
    for sid in (("a", "u0"), ("b", "u0")):                    # features missing on one page of each series
        (fdir / sid[0] / f"{sid[1]}.npy").unlink()
    turns = []

    @contextlib.contextmanager
    def turn():
        turns.append("in")
        yield
    run.predict_series("cpu", ["b"], out, turn=turn)
    b_pages = {sid for sid in set(UNLABELLED) | set(labelled) if sid[0] == "b"}
    assert {(d.parent.name, d.name) for d in out.glob("b/*") if d.is_dir()} == b_pages
    assert not (out / "a").exists() and not (out / run.PAGES_FILE).exists()
    # every page of b extracted again: each file as the reducer's own extraction made it (today's output unchanged)
    assert {f.name: f.read_bytes() for f in (fdir / "b").iterdir()} == b_feats
    assert not (fdir / "a" / "u0.npy").exists()                            # another series' features: not touched
    assert (out / run.REDUCER_FILE).read_bytes() == reducer and turns == ["in"]
    got = {p: p.read_bytes() for sid in b_pages for p in run.sheet_dir(out, sid).iterdir()}
    run.predict_all("cpu", out)                                            # the same cut as every page's prediction
    assert {p: p.read_bytes() for p in got} == got
    with pytest.raises(run.NoMapPage, match="zz"):
        run.predict_series("cpu", ["b", "zz"], out)
    (fdir / "b" / "u0.npy").unlink()
    new = data.LABELS / "b" / "u0.json"                                    # a training label added: the model is stale
    new.write_text((data.LABELS / "b" / "s0.json").read_text())
    with pytest.raises(run.StaleFeatures, match="training sheets.*sfzmaps pull.*sfzmaps build --force frame-model"):
        run.predict_series("cpu", ["b"], out)
    assert not (fdir / "b" / "u0.npy").exists() and (out / run.REDUCER_FILE).read_bytes() == reducer


def test_predict_series_cuts_a_changed_page_from_its_new_content(fake_world):
    """The stage reads the pages' content (data/work): a page changed under the same name is extracted again and cut
    from what it shows now, not from the features of what it showed before."""
    labelled, out = fake_world
    run.fit("cpu", out)
    run.predict_series("cpu", ["b"], out)
    f = layout.features_dir(out) / "b" / "u0.npy"
    before = f.read_bytes()
    lum = _unlabelled_lum(9)                    # new content, the same size (b/u0 was drawn as _unlabelled_lum(7))
    _save(lum, data.page_path("b", "u0", data.WORK))
    assert run.model_stale(out) is None                                    # the same page list: the model is current
    run.predict_series("cpu", ["b"], out)
    want = layout.Reducer.load(out / run.REDUCER_FILE).transform(
        layout.raw_features(layout.load_backbone("cpu"), run._lum(("b", "u0")), "cpu"))
    assert f.read_bytes() != before and np.array_equal(np.load(f), want)


def test_predict_series_removes_what_a_page_that_left_the_series_left_behind(fake_world):
    labelled, out = fake_world
    run.fit("cpu", out)
    run.predict_series("cpu", ["a", "b"], out)
    fdir = layout.features_dir(out)
    assert (out / "b" / "u0").is_dir() and (fdir / "b" / "u0.npy").exists()
    rows = data.PAGE_KINDS.read_text().replace("b,u0,map,", "b,u0,cover,")  # b/u0 is no longer a map page
    data.PAGE_KINDS.write_text(rows)
    run.fit("cpu", out)                                                    # the deliberate refit the change needs
    run.predict_series("cpu", ["b"], out)
    assert not (out / "b" / "u0").exists() and not (fdir / "b" / "u0.npy").exists()
    assert (out / "b" / "u1").is_dir() and (fdir / "b" / "u1.npy").exists()      # (a test sheet: still featured)
    assert (out / "a" / "u0").is_dir()                                     # another series: never touched


def test_model_files_are_every_file_the_model_is_loaded_and_checked_from(fake_world, tmp_path):
    """The recorded model (stage frame-model) is these files: alone they make a current, loadable model, and without
    any one of them it is not."""
    import shutil
    labelled, out = fake_world
    run.fit("cpu", out)
    d = out / run.MODEL_DIR
    files = run.model_files(out)
    assert files == [d / "model.json", d / run.DEV_LOGITS, d / "head-0.pt", d / "head-1.pt", d / run.BORDER_ROWS,
                     out / run.REDUCER_FILE]
    only = tmp_path / "only"
    for f in files:
        (only / f.relative_to(out)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, only / f.relative_to(out))
    assert run.model_stale(only) is None and len(run.load_model(only)[0]) == 2
    for f in files:
        gone = only / f.relative_to(out)
        kept = gone.read_bytes()
        gone.unlink()
        if gone.name == "model.json":
            assert run.model_files(only) == [only / run.MODEL_DIR / "model.json", only / run.MODEL_DIR / run.DEV_LOGITS,
                                             only / run.REDUCER_FILE]
        assert run.model_stale(only) is not None, f.name
        gone.write_bytes(kept)


def _row(sheet, log_odds, certainty, dropped):
    """A pages.json row whose least certain side or corner has `log_odds` (None: a sole candidate's) and `certainty`."""
    return {"series": "s", "sheet": sheet, "least": {"what": "top", "log_odds": log_odds, "certainty": certainty},
            "dropped_ink": dropped}


def test_pages_rank_by_their_least_certain_side_or_corner():
    rows = [_row("0", -1.0, 0.9, 5.0), _row("1", 4.0, 0.99, 0.0), _row("2", -1.0, 0.9, 9.0), _row("3", None, 0.15, 7.0)]
    got = run.rank_pages(rows)
    assert [r["sheet"] for r in got] == ["3", "2", "0", "1"]
    assert [r["rank"] for r in got] == [1, 2, 3, 4]


def test_a_sole_candidate_ranks_by_its_certainty_and_an_unjudged_page_first():
    # ruling A: without log odds a side or corner ranks by logit(certainty), +inf for a sole candidate (certainty 1);
    # a page of several maps (no cut) and one with no posterior (NaN) say nothing of how sure they are: first
    rows = [_row("sure", None, 1.0, 0.0), _row("odds", 3.0, 0.95, 0.0), _row("nan", None, math.nan, 1.0),
            {"series": "s", "sheet": "maps", "least": None, "dropped_ink": 0.0}, _row("nan odds", math.nan, 0.9, 0.5)]
    assert [r["sheet"] for r in run.rank_pages(rows)] == ["nan", "nan odds", "maps", "odds", "sure"]


def test_fit_adds_the_chances_to_a_current_model_without_retraining(fake_world, spy_train_head):
    labelled, out = fake_world
    run.fit("cpu", out)
    d = out / run.MODEL_DIR
    first = json.loads((d / "model.json").read_text())
    kept = {f: (d / f).read_bytes() for f in [run.DEV_LOGITS, *(f"head-{s}.pt" for s in layout.HEAD_SEEDS)]}
    del first["chances"]
    (d / "model.json").write_text(json.dumps(first))
    assert "chances" in run.model_stale(out)                     # a model without chances is stale
    spy_train_head.clear()
    again = run.fit("cpu", out)
    assert spy_train_head == []                                  # no head trained
    assert {f: (d / f).read_bytes() for f in kept} == kept      # heads and dev logits as they were
    assert again["temperature"] == first["temperature"] and run.model_stale(out) is None
    assert again["level"] == decide.cut_level() == 0.5


def test_fit_adds_the_border_to_a_current_model_without_retraining(fake_world, spy_train_head):
    labelled, out = fake_world
    run.fit("cpu", out)
    d = out / run.MODEL_DIR
    first = json.loads((d / "model.json").read_text())
    kept = {f: (d / f).read_bytes() for f in [run.DEV_LOGITS, *(f"head-{s}.pt" for s in layout.HEAD_SEEDS)]}
    border = first.pop("border")
    (d / "model.json").write_text(json.dumps(first))
    assert "border" in run.model_stale(out)                      # a model without the border model is stale
    spy_train_head.clear()
    again = run.fit("cpu", out)
    assert spy_train_head == []                                  # no head trained
    assert {f: (d / f).read_bytes() for f in kept} == kept      # heads and dev logits as they were
    assert again["border"] == border and again["chances"] == first["chances"]
    assert again["temperature"] == first["temperature"] and run.model_stale(out) is None
    (d / run.BORDER_ROWS).unlink()                               # its measures gone: stale, and fitted again alone
    assert run.BORDER_ROWS in run.model_stale(out)
    assert run.fit("cpu", out)["border"] == border and spy_train_head == []
    assert (d / run.BORDER_ROWS).is_file()


def test_the_border_is_measured_on_every_training_sheet_held_out(fake_world, monkeypatch):
    """The border model is fitted on each training sheet's dev chances (the heads of the fold that did not see it),
    its label and its fold, and the stored measures are those."""
    labelled, out = fake_world
    seen, real = [], measure.page_measure

    def spy(sid, fold, p_net, polygon, lum):
        seen.append((tuple(sid), fold, np.array(p_net)))
        return real(sid, fold, p_net, polygon, lum)
    monkeypatch.setattr(measure, "page_measure", spy)
    fitted = run.fit("cpu", out)
    logits = run.load_dev_logits(out)
    folds = {tuple(s): k for k, f in enumerate(fitted["folds"]) for s in f}
    assert [s for s, _, _ in seen] == labelled
    for sid, fold, p in seen:
        assert fold == folds[sid]
        np.testing.assert_array_equal(p, run.chances(list(logits[sid]), (H, W), fitted["temperature"]))
    stored = measure.load_measures(out / run.MODEL_DIR / run.BORDER_ROWS)
    assert [(m.sid, m.fold) for m in stored] == [(s, f) for s, f, _ in seen]
    assert fitted["border"] == json.loads(json.dumps(measure.fit_border_model(stored).to_json()))


def test_the_measure_script_measures_and_fits_as_the_run_does(fake_world):
    """`scripts/frame_border_measure.py` measures the pages with the run's functions and fits with the run's fit: on
    the same model it gives the stored measures and the stored border model."""
    import importlib.util
    from pathlib import Path

    labelled, out = fake_world
    fitted = run.fit("cpu", out)
    path = Path(__file__).resolve().parents[1] / "scripts" / "frame_border_measure.py"
    spec = importlib.util.spec_from_file_location("frame_border_measure", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    got = script.measured(out, data.WORK, data.LABELS)
    stored = measure.load_measures(out / run.MODEL_DIR / run.BORDER_ROWS)
    assert [(m.sid, m.fold) for m in got] == [(m.sid, m.fold) for m in stored]
    for a, b in zip(got, stored):
        np.testing.assert_array_equal(a.points, b.points)
        np.testing.assert_array_equal(a.resid, b.resid)
    assert json.loads(json.dumps(measure.fit_border_model(got).to_json())) == fitted["border"]


def test_dev_scores_use_a_border_model_without_the_scored_fold(fake_world, pixel_shape, monkeypatch):
    """Orchestration test (the shape decision is stubbed, and records the border model each page is decided with)."""
    labelled, out = fake_world
    fitted = run.fit("cpu", out)
    fits, real = [], measure.fit_border_model

    def spy(measures, side_fit=None):
        m = real(measures, side_fit)
        fits.append(({mm.fold for mm in measures}, {mm.sid for mm in measures}, m))
        return m
    monkeypatch.setattr(measure, "fit_border_model", spy)
    used = {}

    def stub(p_net, p_learned, lum, model, params, bounds, maps=1, labels=None, timing=None, **year_):
        used[len(used)] = model
        return _pixel_shape(p_net, p_learned, lum, model, params, bounds, maps)
    monkeypatch.setattr(shape, "decide", stub)
    run.score_dev(out)
    folds = [[tuple(s) for s in f] for f in fitted["folds"]]
    assert len(fits) == len(folds)
    for k, (fold_ids, sids, _) in enumerate(fits):
        assert fold_ids == set(range(len(folds))) - {k}
        assert sids == set(labelled) - set(folds[k])
    # each page decided with its own fold's model (pages in sorted order, `score_dev`)
    model_of = {sid: fits[k][2] for k, f in enumerate(folds) for sid in f}
    assert len(used) == len(labelled)
    assert all(used[i] is model_of[sid] for i, sid in enumerate(labelled))


@pytest.fixture
def spy_apply(monkeypatch):
    """Every `learned.apply` call: the chances it was given, the fit, and what it returned."""
    calls, real = [], learned.apply

    def spy(p, lum, chances, labels=None):
        q = real(p, lum, chances, labels)
        calls.append({"p": np.array(p), "chances": chances, "q": q})
        return q
    monkeypatch.setattr(learned, "apply", spy)
    return calls


def test_dev_and_test_pages_use_the_learned_chances(fake_world, spy_apply, monkeypatch):
    """Orchestration test (the shape decision is stubbed with the per-pixel cut, and records its chances): the frame
    is decided on the network's chances, the blocks on the learned ones, and the learned ones are written. The year's
    sides and corners passes read their rule lines and arc strokes on the learned chances too (`run._load`), with the
    same fit."""
    labelled, out = fake_world
    decided = []

    def stub(p_net, p_learned, lum, model, params, bounds, maps=1, labels=None, timing=None, **year_):
        decided.append((np.array(p_net), p_learned, model))         # the learned chances themselves: `check` finds
        # the `learned.apply` call that made them
        return _pixel_shape(p_net, p_learned, lum, model, params, bounds, maps)
    monkeypatch.setattr(shape, "decide", stub)
    run.fit("cpu", out)
    meta = json.loads((out / run.MODEL_DIR / "model.json").read_text())
    want = learned.Chances.from_json(meta["chances"])
    border = spreads.BorderModel.from_json(meta["border"])
    logits = run.load_dev_logits(out)
    heads, _ = run.load_model(out)

    def check(where, pages, model_p, the_border=True):
        assert all(call["chances"] == want for call in spy_apply)       # the passes' calls as well as the decision's
        ours = [call for call in spy_apply if any(call["q"] is q for _, q, _ in decided)]
        assert len(ours) == len(decided) == len(pages)
        for call, (p_net, p_learned, model), sid in zip(ours, decided, pages):
            assert call["chances"] == want
            np.testing.assert_array_equal(call["p"], model_p(sid))           # the model's chances, corrected
            np.testing.assert_array_equal(p_net, model_p(sid))               # the frame: the network's chances
            np.testing.assert_array_equal(p_learned, call["q"])              # the blocks: the corrected ones
            np.testing.assert_array_equal(_q(run.sheet_dir(where, sid) / run.PROB_FILE), _written(call["q"]))
            assert (model == border) if the_border else isinstance(model, spreads.BorderModel)
        spy_apply.clear()
        decided.clear()

    def final(sid):
        return run.chances([layout.head_logits(h, _feat(out, sid)) for h in heads], (H, W), meta["temperature"])

    run.score_dev(out)
    check(out / run.DEV_DIR, labelled, lambda sid: run.chances(list(logits[sid]), (H, W), meta["temperature"]),
          the_border=False)                         # each fold's own border model (test_dev_scores_use_a_border...)
    run.score_test(out)
    check(out / run.TEST_DIR, TEST, final)
    run.predict_all("cpu", out)
    check(out, sorted(set(UNLABELLED) | set(labelled)), final)          # every map page, the training sheets too


# ---------------------------------------------------------------------------------------------------------------
# The year (design spec 2026-12-03-frame-year-level, section 5)
# ---------------------------------------------------------------------------------------------------------------

D = [("d", f"p{j}") for j in range(4)]       # `stub_pages`' series


@pytest.fixture
def stub_pages(fake_world):
    """`fake_world` and a series "d" of four unlabelled map pages (`D`), each with the toy frame rule
    (`_labelled_lum`).  Returns (training sheets, out dir)."""
    labelled, out = fake_world
    with open(data.PAGE_KINDS, "a", newline="") as f:
        for j, sid in enumerate(D):
            _save(_labelled_lum(20 + j), data.page_path(*sid, data.WORK))
            f.write(f"{sid[0]},{sid[1]},map,test,\n")
    return labelled, out


@pytest.fixture
def spy_infer_year(monkeypatch):
    """Every `year.infer_year` call (the real inference): its sheets' ids, in the order given, the year and the
    border model it was inferred with."""
    calls, real = [], year.infer_year

    def spy(sheets, model, *args, **kwargs):
        got = real(sheets, model, *args, **kwargs)
        calls.append(([sh.sid for sh in sheets], got, model))
        return got
    monkeypatch.setattr(year, "infer_year", spy)
    return calls


def _outline(out, sid) -> dict:
    return json.loads((run.sheet_dir(out, sid) / run.OUTLINE_FILE).read_text())


@pytest.fixture
def sharing(monkeypatch):
    """A plumbing stand-in for a year the toy pages share (the toy labels measure no spread, so on its own every toy
    sheet is an exception): `sharing(sids)` makes `year.infer_year` (as it is then, spies included) return P(shares)
    1 for those sheets, their sides unchanged (their own choice)."""
    def set_sharing(sids):
        real = year.infer_year

        def wrapped(sheets, model, *args, **kwargs):
            got = real(sheets, model, *args, **kwargs)
            for sid in set(sids) & set(got.sheets):
                got.sheets[sid] = year.SheetYear(1.0, got.sheets[sid].sides)
            return got
        monkeypatch.setattr(year, "infer_year", wrapped)
    return set_sharing


@pytest.fixture
def spy_corners(monkeypatch):
    """The corner passes, the real ones: `pages` each `shape.corners_pass` result's sheet by its id(), `years` each
    `corners.year_corners` call's sheets (in the order given, by `pages`) and result, `decided` each
    `corners.decide_corners` call's year (None: the page decided its corners alone)."""
    got = {"pages": {}, "years": [], "decided": []}
    real_pass, real_year, real_decide = shape.corners_pass, corners.year_corners, corners.decide_corners

    def corners_pass(record, *args, **kwargs):
        pc = real_pass(record, *args, **kwargs)
        got["pages"][id(pc)] = record.sheet.sid
        return pc

    def year_corners(pages, model):
        yc = real_year(pages, model)
        got["years"].append(([got["pages"][id(pc)] for pc in pages], yc))
        return yc

    def decide_corners(*args, year=None, **kwargs):
        got["decided"].append(year)
        return real_decide(*args, year=year, **kwargs)
    monkeypatch.setattr(shape, "corners_pass", corners_pass)
    monkeypatch.setattr(corners, "year_corners", year_corners)
    monkeypatch.setattr(corners, "decide_corners", decide_corners)
    return got


def test_series_pages_share_the_year(stub_pages, spy_infer_year):
    """The stage infers one year over the series' pages, sorted by sheet, and every page's outline records it."""
    labelled, out = stub_pages
    run.fit("cpu", out)
    run.predict_series("cpu", ["d"], out)
    assert [sids for sids, *_ in spy_infer_year] == [D]
    got = spy_infer_year[0][1]
    shapes = [_outline(out, sid)["shape"] for sid in D]
    assert shapes[0]["year"] is not None and len({json.dumps(s["year"]) for s in shapes}) == 1   # one year on each
    assert shapes[0]["year"]["w"] == pytest.approx(got.w, nan_ok=True)
    assert shapes[0]["year"]["h"] == pytest.approx(got.h, nan_ok=True)
    assert [s["shares"] for s in shapes] == [got.sheets[sid].shares for sid in D]


def test_sharing_pages_take_the_years_corners(stub_pages, spy_infer_year, sharing, spy_corners):
    """The year's corner style is weighed over the sheets that share (P(shares) > 1/2) in sheet order, and those
    sheets decide their corners with it; an exception decides its own."""
    labelled, out = stub_pages
    sharing([("d", "p0"), ("d", "p2"), ("d", "p3")])
    run.fit("cpu", out)
    run.predict_series("cpu", ["d"], out)
    assert [sids for sids, _ in spy_corners["years"]] == [[("d", "p0"), ("d", "p2"), ("d", "p3")]]
    yc = spy_corners["years"][0][1]
    shapes = {sid: _outline(out, sid)["shape"] for sid in D}
    assert {sid: s["shares"] for sid, s in shapes.items()} == {sid: float(sid != ("d", "p1")) for sid in D}
    assert all(s["year"]["p_round"] == yc.p_round for s in shapes.values())
    assert sorted(y is yc for y in spy_corners["decided"]) == [False, True, True, True]   # d/p1 alone
    assert [y for y in spy_corners["decided"] if y is not yc] == [None]


def test_several_map_pages_stay_out_of_the_year(stub_pages, spy_infer_year):
    """Review Focus 4: a page of several maps is decided alone (the per-pixel cut) and never enters its series' year;
    a series whose every page is left out has no year at all."""
    labelled, out = stub_pages
    a_pages = [("a", h) for h in ("s0", "s1", "s2", "u0")]
    rows = data.PAGE_KINDS.read_text().replace("d,p1,map,test,", "d,p1,map,test,2")
    for s, h in a_pages:
        rows = rows.replace(f"{s},{h},map,test,", f"{s},{h},map,test,3")
    data.PAGE_KINDS.write_text(rows)
    run.fit("cpu", out)
    run.predict_series("cpu", ["a", "d"], out)
    assert [sids for sids, *_ in spy_infer_year] == [[("d", "p0"), ("d", "p2"), ("d", "p3")]]    # no year for a
    for sid in [("d", "p1"), *a_pages]:
        outline = _outline(out, sid)
        assert outline["maps"] > 1 and outline["shape"] is None
    for sid in [("d", "p0"), ("d", "p2"), ("d", "p3")]:
        assert _outline(out, sid)["shape"]["shares"] is not None


def test_pool_order_does_not_change_the_result(stub_pages, spy_infer_year, sharing, spy_corners, monkeypatch):
    """Review Focus 5: the pages given in another order and the pool's items run in another order give the same
    years, the same corner years over the same sheets in sheet order, and the same bytes (sheets sharing their
    year)."""
    labelled, out = stub_pages
    sharing([("b", "s0"), ("b", "s2"), ("d", "p0"), ("d", "p2"), ("d", "p3")])
    run.fit("cpu", out)
    run.predict_series("cpu", ["b", "d"], out)
    first = {p: p.read_bytes() for s in "bd" for p in sorted((out / s).rglob("*")) if p.is_file()}
    years = [(sids, repr(y)) for sids, y, _ in spy_infer_year]
    corner_years = [(sids, repr(y)) for sids, y in spy_corners["years"]]
    assert sorted(sids for sids, _ in corner_years) == [[("b", "s0"), ("b", "s2")],
                                                        [("d", "p0"), ("d", "p2"), ("d", "p3")]]
    spy_infer_year.clear()
    spy_corners["years"].clear()
    real_pages, real_pool = data.map_pages, run.pool_map
    monkeypatch.setattr(data, "map_pages", lambda *a, **k: real_pages(*a, **k)[::-1])

    def backwards(fn, items, *args, **kwargs):            # the items run last to first; the results back in order
        return real_pool(fn, list(items)[::-1], *args, **kwargs)[::-1]
    monkeypatch.setattr(run, "pool_map", backwards)
    run.predict_series("cpu", ["b", "d"], out)
    assert len(years) == 2 and sorted((sids, repr(y)) for sids, y, _ in spy_infer_year) == sorted(years)
    assert all(sids == sorted(sids) for sids, *_ in spy_infer_year)
    assert sorted((sids, repr(y)) for sids, y in spy_corners["years"]) == sorted(corner_years)
    assert {p: p.read_bytes() for p in first} == first


def test_dev_scoring_leaves_the_fold_out_of_the_year(fake_world, spy_infer_year, monkeypatch):
    """Each held-out sheet's year is inferred from its series' pages with every other sheet of its fold left out and
    the held-out sheet itself in; fits.json records each sheet's P(shares) and year."""
    labelled, out = fake_world
    monkeypatch.setattr(run, "TEMPERATURE_FOLDS", 2)              # folds holding two sheets of one series
    fitted = run.fit("cpu", out)
    folds = [[tuple(s) for s in f] for f in fitted["folds"]]
    assert {("a", "s0"), ("a", "s2")} <= set(folds[0])
    # three toy sheets measure no spread: each fold's border model is a copy of the final one here, told apart by
    # identity (the folds' own fits are `test_dev_scores_use_a_border_model_without_the_scored_fold`'s)
    border, fold_models = spreads.BorderModel.from_json(fitted["border"]), []

    def fold_fit(measures, side_fit=None):
        fold_models.append(dataclasses.replace(border))
        return fold_models[-1]
    monkeypatch.setattr(measure, "fit_border_model", fold_fit)
    sides_jobs, real_sides = [], run.sides_page

    def spy_sides(job):
        sides_jobs.append(job)
        return real_sides(job)
    monkeypatch.setattr(run, "sides_page", spy_sides)
    no_region, real = set(), shape.sides_pass

    def spy(p_net, p_read, lum, model, labels=None, sid=(), timing=None):
        got = real(p_net, p_read, lum, model, labels, sid, timing)
        if got is None:
            no_region.add(sid)
        return got
    monkeypatch.setattr(shape, "sides_pass", spy)
    run.score_dev(out)
    assert not no_region & set(labelled)                         # (the toy's blank pages have no map region)
    pages = [p for p in data.map_pages(data.PAGE_KINDS, data.WORK) if p not in no_region]
    want = sorted(sorted({p for p in pages if p[0] == s[0] and p not in fold} | {s}) for fold in folds for s in fold)
    assert sorted(sids for sids, *_ in spy_infer_year) == want
    assert all(sids == sorted(sids) for sids, *_ in spy_infer_year)
    calls = [sids for sids, *_ in spy_infer_year]
    a = [p for p in pages if p[0] == "a"]
    assert [p for p in a if p != ("a", "s2")] in calls and [p for p in a if p != ("a", "s0")] in calls   # fold 0's
    fits = json.loads((out / run.DEV_DIR / run.FITS_FILE).read_text())
    assert all(fits[f"{s}/{h}"]["shares"] is not None and fits[f"{s}/{h}"]["year"] is not None for s, h in labelled)
    # the held-out sheet's sides on its dev chances and its fold's border model, every other page's (each once) on
    # the final heads and the model's; each year inferred with the held-out sheet's fold model
    fold_of = {s: k for k, f in enumerate(folds) for s in f}
    logits = run.load_dev_logits(out)
    dev = [j for j in sides_jobs if j.sid in fold_of and np.array_equal(j.zs[0], logits[j.sid][0])]
    rest = [j for j in sides_jobs if j not in dev]
    assert sorted(j.sid for j in dev) == labelled and all(j.border is fold_models[fold_of[j.sid]] for j in dev)
    assert sorted(j.sid for j in rest) == sorted(set(data.map_pages(data.PAGE_KINDS, data.WORK)))
    assert all(j.border == border and not any(j.border is m for m in fold_models) for j in rest)
    for k, fold in enumerate(folds):
        for s in fold:
            want_s = sorted({p for p in pages if p[0] == s[0] and p not in fold} | {s})
            assert [m for sids, _, m in spy_infer_year if sids == want_s] == [fold_models[k]]
