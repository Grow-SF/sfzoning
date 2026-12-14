import pytest

from sfzmaps import config
from sfzmaps.zonereader import paths, runs


def test_zonereader_folders_are_uniform_per_series_with_shared_models_under_root():
    assert paths.ZONEREADER_ROOT == config.DATA_DIR / "zonereader"
    assert paths.zonereader_dir("2000-digital-zoning") == paths.ZONEREADER_ROOT / "2000-digital-zoning"
    assert paths.zonereader_dir("1960") == paths.ZONEREADER_ROOT / "1960"
    assert paths.ZONEREADER_DIR == paths.ZONEREADER_ROOT / paths.SERIES
    assert paths.PAGE_DIR == paths.ZONEREADER_DIR / "page"
    assert paths.BOUNDARY_MODEL_DIR == paths.ZONEREADER_ROOT / "boundary"
    assert paths.BOUNDARY_MAPS_DIR == paths.ZONEREADER_DIR / "boundary"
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


def test_a_solve_refuses_reserved_walls_prefix():
    with pytest.raises(ValueError, match="walls"):
        runs.solve_dir(f"{runs.WALLS_PREFIX}custom")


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


def test_build_walls_replaces_stale_files_atomically(tmp_path, monkeypatch):
    import types

    import numpy as np

    from sfzmaps.zonereader import walls
    from sfzmaps.zonereader.boundary import features as bfeat

    monkeypatch.setattr(runs, "WALLS_DIR", tmp_path / "walls")
    runs.WALLS_DIR.mkdir()
    (runs.WALLS_DIR / "stale.png").write_bytes(b"stale")
    fake_lots = types.SimpleNamespace(
        a=np.array([0, 1]), b=np.array([1, 2]),
        touching=np.array([1, 0], dtype=np.uint8),
        known=np.array([True, True, True]),
        quarter=np.array([0, 0, 1], dtype=np.int8),
        codes=np.array([0, 1, 1]),
    )
    monkeypatch.setattr(walls.lots_mod, "load_lots", lambda: fake_lots)
    monkeypatch.setattr(walls, "parcel_geometry_features",
                        lambda _l: (np.zeros(3), np.zeros((2, 1), dtype=np.float32)))
    monkeypatch.setattr(bfeat, "extract_pair_crossings", lambda _l: {})
    monkeypatch.setattr(bfeat, "infer_series_maps", lambda *a, **k: tmp_path)
    monkeypatch.setattr(bfeat, "extract_all_cnn_features", lambda *a, **k: np.ones((2, 2), dtype=np.float32))
    walls.build_walls(device="cpu")
    assert sorted(p.name for p in runs.WALLS_DIR.iterdir()) == [
        "evaluation.json", "walls_ne.npz", "walls_nw.npz", "walls_se.npz", "walls_sw.npz", "weights.npz"]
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


def test_boundary_stage_deps_stay_narrow():
    from sfzmaps import build, fresh

    st = build.stages()["zonereader-boundary"]
    deps = {p.name for p in fresh.code_files(st.code, cut=st.cut)}
    assert {"train.py", "model.py", "cuts.py"} <= deps
    assert not (deps & {"walls.py", "placement.py", "transfer.py", "solve.py", "prints.py"})
