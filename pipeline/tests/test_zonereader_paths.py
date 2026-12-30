import pytest

from sfzmaps import config
from sfzmaps.zonereader import paths, runs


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


def test_sheet_names_filters_by_map_type_and_duplicate_scans(tmp_path, monkeypatch):
    """Zoning series must exclude height/su/ssd sheets and duplicate scans; height series must keep only height."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
    (tmp_path / "inputs").mkdir(parents=True)
    (tmp_path / "inputs" / "page_kinds.csv").write_text(
        "series,sheet,kind,map_type\n"
        "1972,p01,map,zoning\n"
        "1972,p02,map,zoning\n"
        "1972,p15,map,su\n"
        "1972,p16,map,ssd\n"
        "1972,p17,map,height\n"
        "1980-1990-height,h01,map,height\n"
        "1980-1990-height,h02,map,zoning\n"
        "1980-1990-height,h03,map,su\n"
    )
    (tmp_path / "inputs" / "1972").mkdir()
    (tmp_path / "inputs" / "1972" / "duplicate_scans.csv").write_text("sheet,kept,reason\np02,p01,dup\n")

    for ser, sheets in [("1972", ["p01", "p02", "p15", "p16", "p17", "p99"]),
                        ("1980-1990-height", ["h01", "h02", "h03"])]:
        for sh in sheets:
            d = tmp_path / "data" / "warp" / ser / sh
            d.mkdir(parents=True)
            (d / "transform.json").write_text("{}")

    # `p02` dropped as duplicate, `p15/p16/p17` dropped as su/ssd/height; `p99` (unlisted) defaults to primary
    assert paths.sheet_names("1972") == ["p01", "p99"]
    assert paths.sheet_names("1980-1990-height") == ["h01"]


def _warp(root, names) -> None:
    for name in names:
        (root / "warp" / paths.SERIES / name).mkdir(parents=True, exist_ok=True)
        (root / "warp" / paths.SERIES / name / "transform.json").write_text("{}")


def test_check_sheets_reads_placed_sheets_and_honors_optional_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    with pytest.raises(ValueError, match=f"run the warp-{paths.SERIES} stage"):
        paths.check_sheets()
    want = [f"{paths.SERIES}-p{i:02d}" for i in range(1, 14)]
    _warp(tmp_path, reversed(want))
    assert paths.sheet_names() == want
    assert paths.check_sheets() == want
    monkeypatch.setattr(paths, "SHEETS", tuple(want))
    assert paths.check_sheets() == want
    _warp(tmp_path, [f"{paths.SERIES}-p14"])
    with pytest.raises(ValueError, match="p14"):
        paths.check_sheets()
    (tmp_path / "warp" / paths.SERIES / f"{paths.SERIES}-p14" / "transform.json").unlink()
    (tmp_path / "warp" / paths.SERIES / f"{paths.SERIES}-p07" / "transform.json").unlink()
    with pytest.raises(ValueError, match="p07"):
        paths.check_sheets()


def test_the_stage_run_is_the_assemble_folder_and_every_other_run_an_experiment():
    assert runs.assemble_dir(runs.FINAL_RUN) == runs.ASSEMBLE_DIR == paths.ZONEREADER_DIR / "assemble"
    assert runs.assemble_dir("j7-walls") == paths.ZONEREADER_DIR / "experiments" / "j7-walls"
    for name in ("", "a/b", ".assemble.part", "../assemble", "walls-exp"):
        with pytest.raises(ValueError):
            runs.assemble_dir(name)


def test_a_folder_built_afresh_replaces_the_old_one_whole(tmp_path):
    folder = tmp_path / "walls"
    folder.mkdir()
    (folder / "stale.png").write_text("from an earlier fit")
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


def test_canon_for_series_normalises_across_all_zoning_eras_while_preserving_named_ncds():
    from sfzmaps.zonereader import codes

    assert codes.canon_for_series("1 R", "1921") == "1R"
    assert codes.canon_for_series("C 1", "1960") == "C-1"
    assert codes.canon_for_series("R1", "1960") == "R-1"
    assert codes.canon_for_series("RH-1D", "1980") == "RH-1(D)"
    assert codes.canon_for_series("R-1(D)", "1980") == "R-1-D"
    assert codes.canon_for_series("80D", "1975") == "80-D"
    assert codes.canon_for_series("40X", "1980") == "40-X"
    assert codes.canon_for_series("C 1", "1980-1990-zoning") == "C-1"
    assert codes.canon_for_series("C3O(SD)", "2000-digital-zoning") == "C-3-O(SD)"
    assert codes.canon_for_series("M-2 (MB)", "2000-digital-zoning") == "M-2 (MB)"
    assert codes.canon_for_series("RM-1(S)", "1990-1996-zoning") == "RM-1(S)"
    assert codes.canon_for_series("HAIGHT ST NCD & ALCOHOL RES.", "2000-digital-zoning") == "HAIGHT"
    assert codes.canon_for_series("UPR MARKET", "1996-2000-zoning") == "UPPER MARKET"
    assert codes.canon_for_series("40-X", "2000-digital-height") == "40-X"


def test_temporal_neighbours_never_cross_map_families():
    assert paths.temporal_neighbours("1921") == ("1929",)
    assert paths.temporal_neighbours("1929") == ("1921", "1935")
    assert paths.temporal_neighbours("1948") == ("1935",)
    assert paths.temporal_neighbours("1960") == ("1964",)
    assert paths.temporal_neighbours("2000-digital-zoning") == ("1996-2000-zoning",)
    assert paths.temporal_neighbours("1980-1990-height") == ("1990-1996-height",)
    assert paths.temporal_neighbours("2000-digital-height") == ("1996-2000-height",)
