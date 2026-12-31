"""District publishing (`sfzmaps.districts.assemble`): overrides, parks, unzoned blocks,
height joins, stats, today's DataSF zoning, freshness, and review vector tiles."""
import json
import shutil
import subprocess

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box as _box

from sfzmaps import config, inputs
from sfzmaps.districts import assemble
from sfzmaps.zonereader import paths as zr_paths

X0, Y0 = 6006000, 2110000  # San Francisco, EPSG:2227


def box(a, b, c, d):
    return _box(a + X0, b + Y0, c + X0, d + Y0)


@pytest.fixture
def data(tmp_path, monkeypatch):
    for name in ("DATA_DIR", "OUT_DIR", "WORK_DIR", "REF_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(zr_paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    config.DATA_DIR.mkdir()
    parcels = gpd.GeoDataFrame(
        {"blklot": ["1000001", "1000002", "1001001", "1001002", "1002001"],
         "block_num": ["1000", "1000", "1001", "1001", "1002"],
         "active": True},
        geometry=[box(0, 0, 100, 100), box(100, 0, 200, 100), box(0, 200, 50, 300),
                  box(50, 200, 100, 300), box(300, 0, 400, 50)], crs="EPSG:2227")
    monkeypatch.setattr(assemble, "load_parcels", lambda *a, **k: parcels.copy())
    return tmp_path


def _raw(codes, height=None, conf=0.9, sheet="zonereader"):
    n = len(codes)
    return pd.DataFrame({"blklot": ["1000001", "1000002", "1001001", "1001002", "1002001"][:n],
                         "code": pd.Series(codes, dtype=object),
                         "height_code": pd.Series(height or [None] * n, dtype=object),
                         "confidence": [conf] * n, "source_sheet": [sheet] * n})


def _overrides(text, series="1960"):
    p = inputs.overrides_path(series)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def _stub_publish(monkeypatch, codes, *, series_map=None):
    """Route `published_read` to `_raw(codes)` without requiring real solver outputs on disk."""
    from sfzmaps.districts import solved

    monkeypatch.setattr(solved, "SOLVED", frozenset())
    if series_map is not None:
        monkeypatch.setattr(assemble, "published_read", lambda s: series_map[s].copy())
    else:
        monkeypatch.setattr(assemble, "published_read", lambda s: _raw(codes))


def test_override_applied_before_join(data, monkeypatch):
    _overrides("blklot,block,code\n1000001,,C-2\n,1001,R-1\n")
    _stub_publish(monkeypatch, ["R-2", "R-2", "R-4", "R-4", "M-1"])
    out = assemble.run_series("1960")
    g = gpd.read_file(out / "parcels.fgb").set_index("blklot")
    assert g.loc["1000001", "code"] == "C-2" and g.loc["1000001", "category"] == "commercial_light"
    assert g.loc["1000001", "confidence"] == 1.0
    assert (g.loc[["1001001", "1001002"], "category"] == "single_family").all()
    assert g.loc["1000002", "category"] == "two_unit"


def test_listed_park_lots_are_public_and_keep_their_code(data, monkeypatch):
    # 1000001 is read as housing, 1002001 isn't on the map at all; 1000002 isn't a listed park
    inputs.parks_path().parent.mkdir(parents=True, exist_ok=True)
    inputs.parks_path().write_text("name,blklot,since,source\nA park,1000001,1900,\nA park,1002001,1900,\n")
    _stub_publish(monkeypatch, ["R-1", "R-1", "R-4", "R-4"])
    g = gpd.read_file(assemble.run_series("1960") / "parcels.fgb").set_index("blklot")
    assert g.loc["1000001", ["code", "category"]].tolist() == ["R-1", "public"]
    assert g.loc["1000001", "note"] == "Park since 1900; this map zones it R-1"
    assert g.loc["1002001", "category"] == "public"
    assert g.loc["1000002", "category"] == "single_family" and pd.isna(g.loc["1000002", "note"])


def test_a_park_is_public_from_its_year_on(data, monkeypatch):
    # since=1950: the 1948 map keeps its zoning, the 1960 map shows the park
    inputs.parks_path().parent.mkdir(parents=True, exist_ok=True)
    inputs.parks_path().write_text("name,blklot,since,source\nNew park,1000001,1950,\nOld park,1000002,1900,\n")
    _stub_publish(monkeypatch, ["R-1", "R-1"])
    for series, category, count in (("1948", "single_family", 1), ("1960", "public", 2)):
        d = assemble.run_series(series)
        assert gpd.read_file(d / "parcels.fgb").set_index("blklot").loc["1000001", "category"] == category
        # 100x100 ft lots: 10,000 sq ft each
        assert json.loads((d / "stats.json").read_text())["parks"] == {
            "count": count, "acres": round(count * 1e4 / 43560, 1)}


def test_public_land_is_public_before_it_is_counted_as_a_park(data, monkeypatch):
    # Presidio-like: public land from 1776, a park from 1994
    inputs.parks_path().parent.mkdir(parents=True, exist_ok=True)
    inputs.parks_path().write_text("name,blklot,since,source,public_since\nPresidio,1000001,1994,,1776\n")
    _stub_publish(monkeypatch, ["R-1", "R-1"])
    for series, count, note in (("1960", 0, "Public land; this map zones it R-1"),
                                ("1996-2000-zoning", 1, "Park since 1994; this map zones it R-1")):
        d = assemble.run_series(series)
        g = gpd.read_file(d / "parcels.fgb").set_index("blklot")
        assert g.loc["1000001", "category"] == "public" and g.loc["1000001", "note"] == note
        assert g.loc["1000002", "category"] == "single_family"
        assert json.loads((d / "stats.json").read_text())["parks"]["count"] == count


def _first_maps_from(monkeypatch, *reads):
    """Publish each (series, codes) read in turn, then write inputs/park_maps.csv from them for
    the park lots 1000001 and 1000002 (no dates in parks.csv)."""
    from sfzmaps import parks

    for series, codes in reads:
        _stub_publish(monkeypatch, codes)
        assemble.run_series(series)
    parks.write_first_maps(pd.DataFrame({"name": ["A park", "B park"], "blklot": ["1000001", "1000002"]}))


def test_a_park_a_map_shows_is_public_on_every_later_map(data, monkeypatch):
    # P is a public code from 1960 on (the research table has no public code before it)
    _first_maps_from(monkeypatch, ("1960", ["P", "R-1"]), ("1964", ["R-1", "R-1"]))
    g = gpd.read_file(assemble.run_series("1964") / "parcels.fgb").set_index("blklot")
    assert g.loc["1000001", ["code", "category"]].tolist() == ["R-1", "public"]
    assert g.loc["1000001", "note"] == "Park since the 1960 map; this map zones it R-1"
    assert json.loads((assemble.out_dir("1964") / "stats.json").read_text())["parks"]["count"] == 1


def test_a_park_no_map_shows_keeps_its_maps_zoning(data, monkeypatch):
    _first_maps_from(monkeypatch, ("1960", ["P", "R-1"]), ("1964", ["R-1", "R-1"]))
    g = gpd.read_file(assemble.run_series("1964") / "parcels.fgb").set_index("blklot")
    assert g.loc["1000002", "category"] == "single_family" and pd.isna(g.loc["1000002", "note"])
    assert inputs.park_maps_path().read_text().splitlines()[1:] == ["A park,1000001,1960"]


def test_override_missing_blklot_warns(data):
    _overrides("blklot,code\n9999999,C-2\n1000002,R-1\n")
    with pytest.warns(UserWarning, match="9999999"):
        df = assemble.apply_overrides(_raw(["R-2", "R-2"]), "1960")
    assert list(df["code"]) == ["R-2", "R-1"]


def test_no_overrides_is_identity(data):
    df = _raw(["R-2"])
    assert assemble.apply_overrides(df, "1960").equals(df)


def test_height_join_and_overrides(data, monkeypatch):
    _overrides("blklot,block,height_code\n1000001,,105-E\n,1001,OS\n", "1996-2000-height")
    _stub_publish(monkeypatch, ["RH-1", "RH-2", "RM-1", "NC-1", "M-1"])
    hp = assemble.out_dir("1996-2000-zoning") / "height.parquet"
    hp.parent.mkdir(parents=True, exist_ok=True)
    _raw([None, None, None], height=["40-X", "40-X", "65-A"]).to_parquet(hp)
    out = assemble.run_series("1996-2000-zoning")
    g = gpd.read_file(out / "parcels.fgb").set_index("blklot")
    assert g.loc["1000001", "height_code"] == "105-E" and g.loc["1000002", "height_code"] == "40-X"
    assert (g.loc[["1001001", "1001002"], "height_code"] == "OS").all()
    assert pd.isna(g.loc["1002001", "height_code"])
    assert g.loc["1000001", "code"] == "RH-1" and g.loc["1000001", "confidence"] == 0.9


def test_stats_sum(data, monkeypatch):
    _stub_publish(monkeypatch, ["R-1", "R-1", "R-4", None, "ZZ-9"])
    out = assemble.run_series("1960")
    s = json.loads((out / "stats.json").read_text())
    cats = {k: v for k, v in s.items() if isinstance(v, dict) and "parcels" in v}
    assert set(cats) == set(assemble.CATEGORIES)
    assert sum(v["parcels"] for v in cats.values()) == 5
    assert sum(v["area_sqft"] for v in cats.values()) == pytest.approx(s["mapped_area_sqft"])
    assert s["mapped_area_sqft"] == pytest.approx(10000 * 2 + 5000 * 2 + 5000)
    assert cats["single_family"] == {"parcels": 2, "area_sqft": pytest.approx(20000)}
    assert s["unknown_share"] == pytest.approx(0.4)
    d = gpd.read_file(out / "districts.fgb")
    assert sorted(d["code"]) == ["R-1", "R-4", "ZZ-9"]
    assert set(d.columns) >= {"code", "category"}
    assert json.loads((out / "unknown_codes.json").read_text()) == {"ZZ-9": 1}


def test_today_published_same_way(data):
    zoning = gpd.GeoDataFrame({"zoning": ["RH-1", "RM-2"], "zoning_sim": ["RH-1", "RM-2"]},
                              geometry=[box(-10, -10, 150, 310), box(150, -10, 500, 310)],
                              crs="EPSG:2227")
    config.REF_DIR.mkdir()
    zoning.to_parquet(config.REF_DIR / "zoning_current.parquet")
    out = assemble.run_series("today")
    assert out == config.OUT_DIR / "today" / "districts"
    g = gpd.read_file(out / "parcels.fgb").set_index("blklot")
    assert g.loc["1000001", "category"] == "single_family"
    assert g.loc["1002001", "category"] == "homes_low"
    st = json.loads((out / "stats.json").read_text())
    assert "RH-1" in st["notes"] and "fourplex" in st["notes"] and "by-right" in st["notes"]
    assert st["provenance"]["use"]["reader"] == "datasf"


def _has_pmtiles_driver() -> bool:
    if not shutil.which("ogr2ogr"):
        return False
    r = subprocess.run(["ogr2ogr", "--formats"], capture_output=True, text=True)
    return "PMTiles" in r.stdout


@pytest.mark.skipif(not _has_pmtiles_driver(), reason="ogr2ogr lacks the PMTiles driver")
def test_review_tiles_on_demand_only(data, monkeypatch):
    _stub_publish(monkeypatch, ["R-1", "R-2", "R-4", "C-2", "M-1"])
    out = assemble.run_series("1960")
    p = out / "1960-districts.pmtiles"
    assert not p.exists()                     # publishing doesn't make them
    assert assemble.review_tiles("1960") == p
    assert p.exists() and p.stat().st_size > 0
    assert p.read_bytes()[:7] == b"PMTiles"
    if shutil.which("pmtiles"):
        meta = json.loads(subprocess.run(["pmtiles", "show", "--metadata", str(p)],
                                         capture_output=True, text=True).stdout)
        layers = {l["id"]: l for l in meta["vector_layers"]}
        assert set(layers) == {"parcels", "districts"}
        assert set(layers["parcels"]["fields"]) == {"blklot", "code", "height_code", "category", "confidence"}
        assert set(layers["districts"]["fields"]) == {"code", "category"}


def test_parcel_without_geometry_dropped(data, monkeypatch):
    parcels = assemble.load_parcels()
    parcels.loc[4, "geometry"] = None
    monkeypatch.setattr(assemble, "load_parcels", lambda *a, **k: parcels.copy())
    _stub_publish(monkeypatch, ["R-1", "R-1", "R-4", "R-4", "M-1"])
    out = assemble.run_series("1960")
    assert len(gpd.read_file(out / "parcels.fgb")) == 4
    assert sorted(gpd.read_file(out / "districts.fgb")["code"]) == ["R-1", "R-4"]


def test_unzoned_harbor_blocks_by_era(monkeypatch):
    monkeypatch.setattr(assemble, "UNZONED_UNTIL", {"1002": 1969})
    raw = _raw(["R-1", "R-1", "R-4", "R-4", "2R"])
    early = assemble.mask_unzoned(raw, 1948).set_index("blklot")
    assert early.loc["1002001", "code"] is None and early.loc["1002001", "confidence"] == 0.0
    assert early.loc["1000001", "code"] == "R-1"
    late = assemble.mask_unzoned(raw, 1972).set_index("blklot")
    assert late.loc["1002001", "code"] == "2R"


def test_default_unzoned_blocks_are_the_port_piers():
    assert assemble.UNZONED_UNTIL == {"9900": 1969}


def test_unmapped_parcels_counted(data, monkeypatch):
    _stub_publish(monkeypatch, ["R-1", "R-1", "R-4"])
    out = assemble.run_series("1960")
    assert json.loads((out / "stats.json").read_text())["unmapped_parcels"] == 2


def test_freshness_skips_unchanged_and_republishes_on_override_change(data, monkeypatch):
    _stub_publish(monkeypatch, ["R-1", "R-1", "R-4", "R-4", "M-1"])
    out = assemble.run_series("1960")
    files = [out / n for n in assemble.PUBLISHED]
    before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in files]
    assert assemble.run_series("1960") == out
    assert assemble.republish("1960") == out
    assert [(p.read_bytes(), p.stat().st_mtime_ns) for p in files] == before
    # An override invalidates the publish fingerprint and republishes
    _overrides("blklot,code\n1000001,C-2\n")
    g = gpd.read_file(assemble.republish("1960") / "parcels.fgb").set_index("blklot")
    assert g.loc["1000001", "code"] == "C-2"


def test_status_rows_and_format(data, monkeypatch):
    _stub_publish(monkeypatch, ["R-1", "R-1", "R-4", "R-4", "M-1"])
    assemble.run_series("1960")
    rows = {r["series"]: r for r in assemble.status_rows()}
    assert rows["1960"]["published"] is True and rows["1960"]["current"] is True
    assert rows["1972"]["published"] is False and rows["1972"]["current"] is False
    txt = assemble.format_status(list(rows.values()))
    assert "1960" in txt and "not published" in txt


# --- overrides by block_num ---------------------------------------------------------------

@pytest.fixture
def suffixed(data, monkeypatch):
    parcels = gpd.GeoDataFrame(
        {"blklot": ["2330006A", "2330007", "0792T021S", "0792T022", "0792001"],
         "block_num": ["2330", "2330", "0792T", "0792T", "0792"], "active": True},
        geometry=[box(0, 0, 100, 100), box(100, 0, 200, 100), box(0, 200, 50, 300),
                  box(50, 200, 100, 300), box(300, 0, 400, 50)], crs="EPSG:2227")
    monkeypatch.setattr(assemble, "load_parcels", lambda *a, **k: parcels.copy())
    return pd.DataFrame({"blklot": list(parcels["blklot"]), "code": ["R-2"] * 5,
                         "height_code": pd.Series([None] * 5, dtype=object), "confidence": 0.9,
                         "source_sheet": "zonereader"})


def test_block_overrides_use_block_num(suffixed):
    _overrides("blklot,block,code\n,2330,C-2\n,0792T,M-1\n0792T021S,,R-1\n")
    out = assemble.apply_overrides(suffixed, "1960").set_index("blklot")["code"]
    assert out["2330006A"] == "C-2" and out["2330007"] == "C-2"
    assert out["0792T022"] == "M-1" and out["0792T021S"] == "R-1"   # blklot row wins
    assert out["0792001"] == "R-2"                                 # block 0792 is not 0792T


def test_blocks_of_and_unzoned_by_block_num(suffixed, monkeypatch):
    b = assemble.blocks_of(suffixed["blklot"])
    assert list(b) == ["2330", "2330", "0792T", "0792T", "0792"]
    monkeypatch.setattr(assemble, "UNZONED_UNTIL", {"0792T": 1969})
    out = assemble.mask_unzoned(suffixed, 1948).set_index("blklot")["code"]
    assert out["0792T021S"] is None and out["0792001"] == "R-2"
    # without a parcel table the fallback still reads the lettered block
    monkeypatch.setattr(assemble, "load_parcels", lambda *a, **k: 1 / 0)
    assert list(assemble.blocks_of(pd.Series(["0792T021S", "2330006A"]))) == ["0792T", "2330"]
