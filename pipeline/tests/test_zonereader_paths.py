import pytest

from sfzmaps import config
from sfzmaps.zonereader import paths, runs


def test_zonereader_folders_are_uniform_per_series_with_shared_models_under_root():
    assert paths.ZONEREADER_ROOT == config.DATA_DIR / "zonereader"
    assert paths.zonereader_dir("2000-digital-zoning") == paths.ZONEREADER_ROOT / "2000-digital-zoning"
    assert paths.zonereader_dir("1960") == paths.ZONEREADER_ROOT / "1960"
    assert paths.ZONEREADER_DIR == paths.ZONEREADER_ROOT / paths.SERIES
    assert paths.PAGE_DIR == paths.ZONEREADER_DIR / "page"
    assert paths.TEXT_DIR == paths.ZONEREADER_DIR / "text"
    assert paths.TEXT_CHANCE_DIR == paths.TEXT_DIR / "chance"
    assert paths.TEXT_MODEL_DIR == paths.ZONEREADER_ROOT / "text"
    assert paths.TEXT_MODEL == paths.TEXT_MODEL_DIR / "model.pt"
    assert paths.TEXT_SCORES_DIR == paths.ZONEREADER_ROOT / "text-scores"
    assert runs.WALLS_DIR == paths.ZONEREADER_DIR / "walls" and runs.SOLVE_DIR == paths.ZONEREADER_DIR / "solve"


def test_sheet_names_are_the_warped_sheets_with_a_transform(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    root = tmp_path / "warp" / paths.SERIES
    (root / "p10").mkdir(parents=True)
    (root / "p10" / "transform.json").write_text("{}")
    (root / "p02").mkdir()
    (root / "p02" / "transform.json").write_text("{}")
    (root / "p05").mkdir()
    (root / "stray.txt").write_text("x")
    assert paths.sheet_names() == ["p02", "p10"]


def test_no_sheets_when_the_series_was_not_warped(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    assert paths.sheet_names() == []


def _warp(root, names) -> None:
    for name in names:
        (root / "warp" / paths.SERIES / name).mkdir(parents=True, exist_ok=True)
        (root / "warp" / paths.SERIES / name / "transform.json").write_text("{}")


def test_check_sheets_reads_placed_sheets_and_honors_optional_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    # nothing warped at all
    with pytest.raises(ValueError, match=f"run the warp-{paths.SERIES} stage"):
        paths.check_sheets()
    want = [f"{paths.SERIES}-p{i:02d}" for i in range(1, 14)]
    _warp(tmp_path, reversed(want))
    assert paths.sheet_names() == want
    assert paths.check_sheets() == want
    # pinned SHEETS checks exact match
    monkeypatch.setattr(paths, "SHEETS", tuple(want))
    assert paths.check_sheets() == want
    _warp(tmp_path, [f"{paths.SERIES}-p14"])
    with pytest.raises(ValueError, match="p14"):
        paths.check_sheets()
    (tmp_path / "warp" / paths.SERIES / f"{paths.SERIES}-p14" / "transform.json").unlink()
    (tmp_path / "warp" / paths.SERIES / f"{paths.SERIES}-p07" / "transform.json").unlink()
    with pytest.raises(ValueError, match="p07"):
        paths.check_sheets()


def test_the_stage_run_is_the_solve_folder_and_every_other_run_an_experiment():
    assert runs.solve_dir(runs.FINAL_RUN) == runs.SOLVE_DIR == paths.ZONEREADER_DIR / "solve"
    assert runs.solve_dir("j7-walls") == paths.ZONEREADER_DIR / "experiments" / "j7-walls"
    for name in ("", "a/b", ".solve.part", "../solve"):
        with pytest.raises(ValueError):
            runs.solve_dir(name)


def test_a_solve_never_takes_the_folder_of_walls_fitted_as_an_experiment():
    walls = runs.walls_experiment_dir(["street_crossing", "context"])
    assert walls == runs.EXPERIMENTS_DIR / "walls-context+street_crossing"
    assert runs.walls_experiment_dir(["context", "street_crossing"]) == walls
    assert runs.walls_experiment_dir([]) == runs.EXPERIMENTS_DIR / "walls-none"
    held_out = runs.walls_experiment_dir(["street_crossing", "context"], "held-out")
    assert held_out == runs.EXPERIMENTS_DIR / "walls-context+street_crossing-held-out"
    for folder in (walls, held_out):
        with pytest.raises(ValueError, match="walls"):
            runs.solve_dir(folder.name)


def test_a_folder_built_afresh_replaces_the_old_one_whole(tmp_path):
    folder = tmp_path / "walls"
    folder.mkdir()
    (folder / "text_chance.png").write_text("from an earlier fit")
    (tmp_path / ".walls.part").mkdir()
    (tmp_path / ".walls.part" / "half.npz").write_text("from a fit that died")
    part = runs.fresh_folder(folder)
    assert part == tmp_path / ".walls.part" and not any(part.iterdir())
    (part / "walls_nw.npz").write_text("new")
    runs.replace_folder(part, folder)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["walls"]
    assert sorted(p.name for p in folder.iterdir()) == ["walls_nw.npz"]
    part = runs.fresh_folder(tmp_path / "solve")
    runs.replace_folder(part, tmp_path / "solve")
    assert (tmp_path / "solve").is_dir()


def test_a_default_wall_fit_leaves_no_text_chance_of_an_earlier_candidates_fit(tmp_path, monkeypatch):
    import numpy as np

    from sfzmaps.zonereader import walls
    monkeypatch.setattr(runs, "WALLS_DIR", tmp_path / "walls")
    runs.WALLS_DIR.mkdir()
    (runs.WALLS_DIR / "text_chance.png").write_bytes(b"chance read by text_weighted")
    inputs = walls.Inputs(lots=None, mapped=None, strokes={}, log_area=None, geometries=None, letter=None, text=None,
                          ink=None)
    monkeypatch.setattr(walls, "load_inputs", lambda configs, chance=None: inputs)
    monkeypatch.setattr(walls, "candidate_design", lambda inputs, candidates, workers: np.zeros((1, 1)))
    monkeypatch.setattr(walls, "fit_walls", lambda X, lots_: ({q: np.zeros(1) for q in paths.QUARTERS},
                                                             {"pairs": 1, "features": 1, "quarters": {}}))
    walls.build_walls(workers=1)
    assert sorted(p.name for p in runs.WALLS_DIR.iterdir()) == [
        "evaluation.json", "walls_ne.npz", "walls_nw.npz", "walls_se.npz", "walls_sw.npz"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["walls"]


def test_canon_for_series_normalises_across_all_zoning_eras_while_preserving_named_ncds():
    from sfzmaps.zonereader import codes

    assert codes.canon_for_series("1 R", "1921") == "1R"
    assert codes.canon_for_series("C 1", "1960") == "C-1"
    assert codes.canon_for_series("R1", "1960") == "R-1"
    assert codes.canon_for_series("RH-1D", "1980") == "RH-1(D)"
    assert codes.canon_for_series("R-1(D)", "1980") == "R-1-D"
    assert codes.canon_for_series("C 1", "1980-1990-zoning") == "C-1"
    assert codes.canon_for_series("C3O(SD)", "2000-digital-zoning") == "C-3-O(SD)"
    assert codes.canon_for_series("M-2 (MB)", "2000-digital-zoning") == "M-2 (MB)"
    assert codes.canon_for_series("RM-1(S)", "1990-1996-zoning") == "RM-1(S)"
    assert codes.canon_for_series("HAIGHT ST NCD & ALCOHOL RES.", "2000-digital-zoning") == "HAIGHT"
    assert codes.canon_for_series("UPR MARKET", "1996-2000-zoning") == "UPPER MARKET"
    assert codes.canon_for_series("40-X", "2000-digital-height") == "40-X"


def test_width_scale_applies_deadband_for_same_pen_scans_and_scales_different_pens(tmp_path, monkeypatch):
    import numpy as np

    from sfzmaps.zonereader import transfer

    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    monkeypatch.delenv(transfer.WIDTH_SCALE_ENV, raising=False)
    ref_dir = paths.zonereader_dir(paths.SERIES_2000) / "labels"
    ref_dir.mkdir(parents=True)
    np.savez_compressed(ref_dir / "strokes.npz", wmed=np.array([16.0, 16.0]), length=np.array([10.0, 10.0]))

    # Within deadband (1.05x, like 1996-2000-zoning) snaps to 1.0
    assert transfer.width_scale({"wmed": np.array([15.25]), "length": np.array([10.0])}) == 1.0
    # Outside deadband (1.3333x, like 1960) scales by ratio
    assert transfer.width_scale({"wmed": np.array([12.0]), "length": np.array([10.0])}) == 1.3333
    # Explicit env override wins even inside deadband
    monkeypatch.setenv(transfer.WIDTH_SCALE_ENV, "1.05")
    assert transfer.width_scale({"wmed": np.array([15.25]), "length": np.array([10.0])}) == 1.05


def test_build_text_chance_writes_atomically_and_stage_deps_stay_narrow(tmp_path, monkeypatch):
    import cv2
    import numpy as np

    from sfzmaps import build, fresh
    from sfzmaps.zonereader.textnet import chance_stage, data, predict

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(paths, "TEXT_DIR", tmp_path / "out" / "text")
    monkeypatch.setattr(paths, "TEXT_CHANCE_DIR", tmp_path / "out" / "text" / "chance")
    monkeypatch.setattr(paths, "TEXT_MODEL", tmp_path / "model.pt")
    monkeypatch.setattr(paths, "SHEETS", None)
    _warp(tmp_path / "data", ["s1", "s2"])
    # Stale output in TEXT_DIR should be replaced atomically
    (paths.TEXT_CHANCE_DIR).mkdir(parents=True)
    (paths.TEXT_CHANCE_DIR / "stale.png").write_bytes(b"old")

    monkeypatch.setattr(predict, "load_model", lambda p, d: object())
    monkeypatch.setattr(data, "load_page", lambda name: np.full((8, 8), 255, np.uint8))
    monkeypatch.setattr(predict, "chance", lambda net, ink, device: np.full(ink.shape, 42, np.uint8))

    res = chance_stage.build_text_chance(device="cpu")
    assert res["sheets"] == 2 and res["device"] == "cpu"
    assert sorted(p.name for p in paths.TEXT_CHANCE_DIR.iterdir()) == ["s1.png", "s2.png"]
    assert cv2.imread(str(paths.TEXT_CHANCE_DIR / "s1.png"), cv2.IMREAD_GRAYSCALE).mean() == 42

    # Stage code deps must NOT pull walls/lots/placement/rules
    st = build.stages()[f"zonereader-text-chance-{paths.SERIES_2000}"]
    deps = {p.name for p in fresh.code_files(st.code, cut=st.cut)}
    assert "chance_stage.py" in deps
    assert not (deps & {"walls.py", "lots.py", "placement.py", "transfer.py", "rules.py"})
