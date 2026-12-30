from sfzmaps import config, inputs


def test_paths_live_under_the_series_folder():
    i = config.INPUTS_DIR
    assert inputs.review_path("1948", "6a") == i / "1948" / "reviews" / "6a.json"
    assert inputs.seed_path("1921", "s8") == i / "1921" / "seeds" / "s8.json"
    assert inputs.page_patch_path("1990-1996-zoning", "p05") == i / "1990-1996-zoning" / "pages" / "p05.json"
    assert inputs.overrides_path("1975") == i / "1975" / "overrides.csv"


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
