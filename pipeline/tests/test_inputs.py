import json

from sfzmaps import config, inputs, reading


def test_paths_live_under_the_series_folder():
    i = config.INPUTS_DIR
    assert inputs.review_path("1948", "6a") == i / "1948" / "reviews" / "6a.json"
    assert inputs.seed_path("1921", "s8") == i / "1921" / "seeds" / "s8.json"
    assert inputs.page_patch_path("1990-1996-zoning", "p05") == i / "1990-1996-zoning" / "pages" / "p05.json"
    assert inputs.overrides_path("1975") == i / "1975" / "overrides.csv"
    assert inputs.label_scale_path() == i / "label_scale.json" == config._scale_file()


def _page(tmp_path, series="1990-1996-zoning", sheet="p05"):
    pj = tmp_path / "work" / series / sheet / "page.json"
    pj.parent.mkdir(parents=True)
    pj.write_text(json.dumps({"kind": "map", "sheet_number": "5", "neighbor_refs": []}))
    return pj


def test_page_patch_replaces_top_level_fields(tmp_path):
    pj = _page(tmp_path)
    p = inputs.page_patch_path("1990-1996-zoning", "p05")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"kind": "text", "sheet_number": None}))
    info = reading.load_page(pj)
    assert info.kind == "text" and info.sheet_number is None and info.neighbor_refs == []
    assert inputs.page_dict(pj)["kind"] == "text"
    assert json.loads(pj.read_text())["kind"] == "map"     # the machine file is never rewritten


def test_page_without_patch_is_the_machine_page(tmp_path):
    pj = _page(tmp_path)
    assert reading.load_page(pj).kind == "map" and inputs.page_dict(pj)["sheet_number"] == "5"


def test_zoning_layer_reads_the_patched_sheet_number(tmp_path, monkeypatch):
    from sfzmaps import stitch
    from sfzmaps.districts.series import SERIES
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    pj = _page(tmp_path, "1980-1990-zoning", "a")
    _page(tmp_path, "1980-1990-zoning", "b")
    p = inputs.page_patch_path("1980-1990-zoning", "a")
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"sheet_number": "13SH"}))       # a height sheet, by its patch
    assert SERIES["1980-1990-zoning"].role == "use" and pj.exists()
    assert stitch.layer_sheets("1980-1990-zoning", ["a", "b"]) == ["b"]


def test_page_kinds_map_type_and_layer_selection(monkeypatch):
    import csv
    from pathlib import Path
    import pytest
    from sfzmaps import stitch
    from sfzmaps.place import streets as place_streets

    monkeypatch.setattr(config, "INPUTS_DIR", Path(__file__).resolve().parents[1] / "inputs")
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["kind"] == "map":
            assert r["map_type"] in inputs.MAP_TYPES, f"{r['series']}/{r['sheet']} bad map_type={r['map_type']!r}"
        else:
            assert r["map_type"] == "", f"non-map {r['series']}/{r['sheet']} has map_type={r['map_type']!r}"

    for s, want_h in (("1964", 2), ("1968", 5), ("1972", 13), ("1975", 13), ("1980", 13)):
        z = place_streets.series_sheets(s, map_type="zoning")
        h = place_streets.series_sheets(s, map_type="height")
        assert len(z) == 13 and len(h) == want_h

    # 1964 Sheet 14 (Garment Shops) is Special Use even though its printed sheet number is "14"
    assert inputs.map_types("1964")["20180102105639444-p15"] == "su"
    kept_1964 = stitch.layer_sheets("1964", place_streets.series_sheets("1964"))
    assert "20180102105639444-p15" not in kept_1964 and len(kept_1964) == 13

    with pytest.raises(ValueError, match="unknown map_type"):
        place_streets.series_sheets("1980", map_type="bogus")


def test_map_types_fallback_and_height_role_filtering(tmp_path, monkeypatch):
    from sfzmaps import stitch

    # Missing page_kinds.csv -> empty dict
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path)
    assert inputs.map_types("1980-1990-height") == {}

    # Legacy page_kinds.csv without map_type column -> empty dict
    (tmp_path / "page_kinds.csv").write_text("series,sheet,kind\n1980-1990-height,p01,map\n")
    assert inputs.map_types("1980-1990-height") == {}

    # Height edition filters out non-height map_type rows while keeping height and unlisted sheets
    (tmp_path / "page_kinds.csv").write_text(
        "series,sheet,kind,map_type\n"
        "1980-1990-height,p01,map,height\n"
        "1980-1990-height,p02,map,su\n"
    )
    assert stitch.layer_sheets("1980-1990-height", ["p01", "p02", "p03"]) == ["p01", "p03"]
