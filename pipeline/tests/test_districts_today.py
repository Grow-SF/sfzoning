import geopandas as gpd
from shapely.geometry import box

from sfzmaps.districts import today


def _z(rows):
    return gpd.GeoDataFrame(
        {"zoning": [r[0] for r in rows], "zoning_sim": [r[1] for r in rows]},
        geometry=[r[2] for r in rows], crs="EPSG:2227")


def test_majority_overlap():
    parcels = gpd.GeoDataFrame({"blklot": ["a"]}, geometry=[box(0, 0, 100, 100)], crs="EPSG:2227")
    zoning = _z([("RH-1", "RH-1", box(-10, -10, 70, 110)), ("NCT-3", "NCT-3", box(70, -10, 200, 110))])
    out = today.assign_today(parcels, zoning)
    assert out.loc[0, "code"] == "RH-1" and out.loc[0, "confidence"] == 1.0


def test_fallback_to_zoning_sim():
    parcels = gpd.GeoDataFrame({"blklot": ["a"]}, geometry=[box(0, 0, 10, 10)], crs="EPSG:2227")
    out = today.assign_today(parcels, _z([(None, "RM-2", box(-5, -5, 50, 50))]))
    assert out.loc[0, "code"] == "RM-2"


def test_today_categories():
    parcels = gpd.GeoDataFrame({"blklot": ["a", "b", "c"]},
                               geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10)],
                               crs="EPSG:2227")
    zoning = _z([("RH-1", "RH-1", box(0, 0, 15, 10)), ("RM-2", "RM-2", box(15, 0, 35, 10)),
                 ("C-3-O", "C-3-O", box(35, 0, 60, 10))])
    out = today.assign_today(parcels, zoning).set_index("blklot")
    assert out.loc["a", "category"] == "single_family"
    assert out.loc["b", "category"] == "homes_low"
    assert out.loc["c", "category"] == "commercial_dense"


def test_today_publish_splits_districts_and_pipe_joins_lot_codes(tmp_path, monkeypatch):
    """`today` follows DataSF's exact two-layer convention: `districts.fgb` / `historic_parcels.fgb` carry exact
    split zoning polygons while `parcels.fgb` keeps 1 unique row per `blklot` with `|`-joined codes largest share first."""
    from sfzmaps import config
    from sfzmaps.districts import assemble

    for name in ("DATA_DIR", "OUT_DIR", "WORK_DIR", "REF_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    config.REF_DIR.mkdir(parents=True)
    # 200x100 parcel split 70% RH-1 (x=0..140) and 30% NCT-3 (x=140..200), plus 1-ft sliver of M-1 at x=199..200 (discarded)
    parcels = gpd.GeoDataFrame(
        {"blklot": ["0055016"], "block_num": ["0055"], "active": [True]},
        geometry=[box(0, 0, 200, 100)], crs="EPSG:2227",
    )
    zoning = _z([
        ("RH-1", "RH-1", box(-10, -10, 140, 110)),
        ("NCT-3", "NCT-3", box(140, -10, 199, 110)),
        ("M-1", "M-1", box(199, -10, 300, 110)),  # 1-ft GIS edge sliver -> hydraulic width < 4 ft -> rejected
    ])
    zoning.to_parquet(config.REF_DIR / "zoning_current.parquet")
    monkeypatch.setattr(assemble, "load_parcels", lambda *a, **k: parcels.copy())

    df = today.assign_today(parcels, zoning, year=2026)
    df["height_code"] = None
    df["source_sheet"] = "datasf"
    d = assemble.publish("today", df, 2026)
    p_gdf = gpd.read_file(d / "parcels.fgb").set_index("blklot")
    h_gdf = gpd.read_file(d / "historic_parcels.fgb")
    dist_gdf = gpd.read_file(d / "districts.fgb").set_index("code")

    assert len(p_gdf) == 1
    assert p_gdf.loc["0055016", "code"] == "RH-1|NCT-3"
    assert p_gdf.loc["0055016", "category"] == "single_family"
    assert len(h_gdf) == 2 and set(h_gdf["code"]) == {"RH-1", "NCT-3"}
    assert dist_gdf.loc["RH-1"].geometry.area == 14_000.0
    assert dist_gdf.loc["NCT-3"].geometry.area == 6_000.0
