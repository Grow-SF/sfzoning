"""Maps published from their series' solve (districts/solved.py, the zonereader-publish-* stages),
height solve joins, and the page of differences against a prior published map (zonereader/differences.py)."""
import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box as _box

from sfzmaps import config, inputs
from sfzmaps.districts import assemble, solved
from sfzmaps.districts.categories import category_for
from sfzmaps.zonereader import paths, runs

X0, Y0 = 6006000, 2110000  # San Francisco, EPSG:2227
S = "2000-digital-zoning"
H = "2000-digital-height"


def box(a, b, c, d):
    return _box(a + X0, b + Y0, c + X0, d + Y0)


def codes_of(lots, table, codes):
    return solved.majority_codes([box(*b) if b else None for b in lots], [box(*b) for b in table], codes)


# --- the lots -------------------------------------------------------------------------------

def test_a_lot_takes_the_code_covering_most_of_its_area():
    code, how = codes_of([(0, 0, 100, 100)], [(0, 0, 60, 100), (60, 0, 100, 100)], ["RH-2", "RH-1"])
    assert code.tolist() == ["RH-2"] and how.tolist() == ["area"]


def test_the_overlaps_of_one_code_add_up():
    # B is the largest single table lot (40%), but A's two lots cover 60%
    code, _ = codes_of([(0, 0, 100, 100)], [(0, 0, 30, 100), (30, 0, 60, 100), (60, 0, 100, 100)],
                       ["RM-1", "RM-1", "NC-2"])
    assert code.tolist() == ["RM-1"]


def test_a_lot_no_table_lot_overlaps_takes_the_nearest_ones_code():
    code, how = codes_of([(0, 0, 10, 10)], [(30, 0, 40, 10), (12, 0, 20, 10)], ["M-1", "P"])
    assert code.tolist() == ["P"] and how.tolist() == ["nearest"]


def test_table_lots_the_solve_left_blank_take_no_part():
    code, how = codes_of([(0, 0, 100, 100), (300, 0, 310, 10)], [(0, 0, 90, 100), (90, 0, 100, 100), (250, 0, 305, 10)],
                         ["", "RH-3", ""])
    assert code.tolist() == ["RH-3", "RH-3"] and how.tolist() == ["area", "nearest"]


def test_a_lot_with_no_shape_gets_no_code():
    code, how = codes_of([None, (0, 0, 10, 10)], [(0, 0, 10, 10)], ["RH-1"])
    assert code.tolist() == ["", "RH-1"] and how.tolist() == ["", "area"]


# --- the spellings --------------------------------------------------------------------------

@pytest.mark.parametrize("name, published", [
    ("RH-1(D)", "RH-1(D)"), ("rh1", "RH-1"), ("NC2", "NC-2"), ("C-3-O(SD)", "C-3-O(SD)"),
    ("UPR MARKET", "UPPER MARKET NCD"), ("NO BEACH NCD", "NORTH BEACH NCD"), ("HAIGHT ST", "HAIGHT NCD"),
    ("24TH-NOE", "24TH-NOE VALLEY NCD"), ("WEST PORTAL", "WEST PORTAL AVENUE NCD"), ("", None)])
def test_a_solved_code_is_published_in_the_one_spelling_with_ncd_on_a_named_district(name, published):
    assert solved.published_code(name, 2000) == published


def test_every_named_district_has_a_category_and_a_code_without_one_stops_the_publish():
    assert all(category_for(solved.published_code(n, 2000), 2000) != "unknown" for n in solved.NAMED_NCDS)
    assert category_for(solved.published_code("BROADWAY", 2000), 2000) == "homes_mid"
    with pytest.raises(ValueError, match="M-2 \\(MB\\)"):
        solved.published_code("M-2 (MB)", 2000)


# --- the published map ----------------------------------------------------------------------

PARCELS = {"1000001": (0, 0, 100, 100), "1000002": (100, 0, 200, 100), "1001001": (0, 200, 50, 300),
           "1001002": (50, 200, 100, 300), "1002001": (300, 0, 400, 50)}


def _solve_at(root, names, pred, table, posterior=None, scored=None, wrong=None):
    """A series' solver files under `root`: unscored unless `scored` and `wrong` are given."""
    (root / "lots").mkdir(parents=True, exist_ok=True)
    (root / "assemble" / "runs").mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame({"blklot": [b for b, _ in table], "zoning": [""] * len(table)},
                     geometry=[box(*g) for _, g in table], crs="EPSG:2227").to_parquet(root / "lots" / "table.parquet")
    run = {"names": np.array(names), "pred": np.array(pred)}
    if posterior is not None:
        run["posterior"] = np.array(posterior, float)
    np.savez_compressed(root / "assemble" / "runs" / "final.npz", **run)
    np.savez_compressed(root / "lots" / "lots.npz", scored=np.array(scored or [False] * len(table)),
                        pairs=np.array([[0, 1, 1, 0], [2, 3, 1, 0], [3, 4, 1, 0]]))
    report = {"measures": {"every_lot": {"wrong_lots": wrong}}} if wrong is not None else {"measures": {}}
    (root / "assemble" / "report.json").write_text(json.dumps(report))


def _solve(names, pred, table, scored=None, wrong=1):
    _solve_at(solved.default_root(S), names, pred, table,
              scored=scored or [True] * len(table), wrong=wrong)


@pytest.fixture
def city(tmp_path, monkeypatch):
    for name in ("DATA_DIR", "OUT_DIR", "WORK_DIR", "REF_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    monkeypatch.setattr(paths, "ZONEREADER_DIR", tmp_path / "zonereader" / S)
    monkeypatch.setattr(runs, "ASSEMBLE_DIR", tmp_path / "zonereader" / S / "assemble")
    monkeypatch.setattr(paths, "LOTS_DIR", tmp_path / "zonereader" / S / "lots")
    config.DATA_DIR.mkdir()
    parcels = gpd.GeoDataFrame({"blklot": list(PARCELS), "block_num": [b[:4] for b in PARCELS], "active": True},
                               geometry=[box(*g) for g in PARCELS.values()], crs="EPSG:2227")
    monkeypatch.setattr(assemble, "load_parcels", lambda *a, **k: parcels.copy())
    # the table: 1000001 under RH-1 and 40% of 1000002; the rest of 1000002 under UPPER MARKET; block 1001 under
    # NC-2 (two rows sharing one blklot, like the table's 45); 1002001 under no table lot, nearest UPPER MARKET
    _solve(["RH-1", "UPPER MARKET", "NC-2", "P"], [0, 1, 2, 2, 3],
           [("1000001", (0, 0, 140, 100)), ("1000002", (140, 0, 200, 100)), ("1001001", (0, 200, 50, 300)),
            ("1001001", (50, 200, 100, 300)), ("9999001", (1000, 1000, 1100, 1100))], wrong=1)
    return parcels


def _published():
    return gpd.read_file(assemble.out_dir(S) / "parcels.fgb").set_index("blklot")


def test_the_2000_map_is_published_from_the_solve_and_height_solve_without_legacy_raw(city):
    # No districts_raw.parquet exists at all (fresh clone!)
    assert not assemble._raw_path(S).exists()
    inputs.overrides_path(S).parent.mkdir(parents=True, exist_ok=True)
    inputs.overrides_path(S).write_text("blklot,block,code\n1001002,,P\n")
    # Write a 2000-digital-height solve covering parcel 1000001 with 40-X and 1000002 with 65-A
    _solve_at(solved.default_root(H), ["40-X", "65-A"], [0, 1],
              [("1000001", (0, 0, 100, 100)), ("1000002", (100, 0, 200, 100))],
              posterior=[0.95, 0.90])
    d = solved.publish()
    g = _published()
    assert g["code"].to_dict() == {"1000001": "RH-1", "1000002": "UPPER MARKET NCD|RH-1", "1001001": "NC-2",
                                   "1001002": "P", "1002001": "UPPER MARKET NCD"}
    assert g.loc["1000002", "category"] == "homes_low" and g.loc["1001002", "confidence"] == 1.0
    assert g.loc["1000001", "confidence"] == 0.8                  # 1 wrong of 5 scored
    assert g.loc["1000001", "height_code"] == "40-X" and g.loc["1000002", "height_code"] == "65-A"
    assert g.loc["1002001", "source_sheet"] == "zonereader"
    assert json.loads((d / "unknown_codes.json").read_text()) == {}
    st = json.loads((d / "stats.json").read_text())
    assert st["provenance"]["codes"]["confidence"] == 0.8


def test_a_new_solve_publishes_again_and_an_unchanged_one_does_not(city):
    solved.publish()
    before = (assemble.out_dir(S) / "parcels.fgb").stat().st_mtime_ns
    assert assemble.publish_current(S)
    solved.publish()
    assert (assemble.out_dir(S) / "parcels.fgb").stat().st_mtime_ns == before
    _solve(["RH-1", "RH-3"], [0, 1, 1, 1, 1], [("1000001", (0, 0, 140, 100)), ("1000002", (140, 0, 400, 100)),
                                              ("1001001", (0, 200, 50, 300)), ("1001001", (50, 200, 100, 300)),
                                              ("9999001", (1000, 1000, 1100, 1100))])
    assert not assemble.publish_current(S)
    solved.publish()
    assert _published().loc["1001001", "code"] == "RH-3"


def test_a_solve_of_other_lots_than_the_tables_stops_the_publish(city):
    np.savez_compressed(solved.run_file(), names=np.array(["RH-1"]), pred=np.array([0, 0]))
    with pytest.raises(ValueError, match="sfzmaps zonereader lots"):
        solved.publish(force=True)


def test_the_stage_command_publishes_and_fails_on_a_code_with_no_category(city):
    from typer.testing import CliRunner

    from sfzmaps import cli

    res = CliRunner().invoke(cli.app, ["zonereader", "publish"])
    assert res.exit_code == 0, res.output
    assert "5 of 5 lots coded; codes with no category 0" in res.output
    _solve(["RH-1", "M-2 (MB)"], [0, 1, 1, 1, 1], [("1000001", (0, 0, 140, 100)), ("1000002", (140, 0, 400, 100)),
                                                 ("1001001", (0, 200, 50, 300)), ("1001001", (50, 200, 100, 300)),
                                                 ("9999001", (1000, 1000, 1100, 1100))])
    res = CliRunner().invoke(cli.app, ["zonereader", "publish"])
    assert res.exit_code == 1 and "M-2 (MB)" in res.output


# --- any series: its solve under its root ---------------------------------------------------

@pytest.mark.parametrize("name, year, published", [
    ("1R", 1921, "1R"), ("C2", 1964, "C-2"), ("R-1-D", 1960, "R-1-D"), ("NOE VALLEY NCD", 1990, "NOE VALLEY NCD"),
    ("HAYES NCD", 1990, "HAYES-GOUGH NCD"), ("UPR MARKET", 1996, "UPPER MARKET NCD")])
def test_a_solved_code_is_spelled_and_categorised_in_its_series_era(name, year, published):
    assert solved.published_code(name, year) == published
    assert category_for(published, year) != "unknown"


@pytest.mark.parametrize("name, year", [("R-C-1", 1960), ("VALENCIA NCT", 1990), ("RM", 1980)])
def test_a_code_the_era_has_no_category_for_stops_the_2000_publish(name, year):
    with pytest.raises(ValueError, match="no category"):
        solved.published_code(name, year)


@pytest.mark.parametrize("name, year, published", [("RM-1-S", 1990, "RM-1-S"), ("MB-CF", 1996, "MB-CF")])
def test_another_series_publishes_a_code_its_era_has_no_category_for_as_unknown(name, year, published):
    assert solved.published_code(name, year, strict=False) == published
    assert category_for(published, year) == "unknown"
    with pytest.raises(ValueError, match="no category"):
        solved.published_code(name, year)


E = "1960"
# 1960's lots: the city fixture's, and a Port lot (block 9900, unzoned until 1969)
ERA_PARCELS = {**PARCELS, "9900001": (600, 0, 700, 100)}

# 1000001 under R-1 (0.9); 1000002 40% R-1, 60% C2 (0.6); 1001001 20% M-1 at 0.8 and 80% M-1 at 0.4; 1001002 under
# R-1-D (0.7); 1002001 under none, nearest C2; the Port lot under none, nearest the blank solve lot, which takes no part
ERA_TABLE = [("a", (0, 0, 140, 100)), ("b", (140, 0, 200, 100)), ("c", (0, 200, 10, 300)), ("d", (10, 200, 50, 300)),
             ("e", (50, 200, 100, 300)), ("f", (650, 0, 700, 50))]
ERA_SOLVE = (["R-1", "C2", "M-1", "R-1-D", ""], [0, 1, 2, 2, 3, 4], [0.9, 0.6, 0.8, 0.4, 0.7, np.nan])


@pytest.fixture
def era(city, tmp_path, monkeypatch):
    """1960 with its solve at the default root and zero legacy raw parquet."""
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    monkeypatch.setattr(paths, "ZONEREADER_DIR", tmp_path / "zonereader" / paths.SERIES)
    parcels = gpd.GeoDataFrame({"blklot": list(ERA_PARCELS), "block_num": [b[:4] for b in ERA_PARCELS],
                                "active": True}, geometry=[box(*g) for g in ERA_PARCELS.values()], crs="EPSG:2227")
    monkeypatch.setattr(assemble, "load_parcels", lambda *a, **k: parcels.copy())
    _solve_at(solved.default_root(E), *ERA_SOLVE[:2], ERA_TABLE, posterior=ERA_SOLVE[2])
    return solved.default_root(E)


def test_another_series_is_published_from_its_solve_with_its_posterior(era):
    assert era == paths.zonereader_dir(E)
    d = solved.publish(E)
    g = gpd.read_file(d / "parcels.fgb").set_index("blklot")
    assert g["code"].fillna("").to_dict() == {"1000001": "R-1", "1000002": "C-2|R-1", "1001001": "M-1",
                                              "1001002": "R-1-D", "1002001": "C-2", "9900001": ""}   # the Port: unzoned
    conf = g["confidence"].to_dict()
    assert conf["1000001"] == 0.9 and conf["1000002"] == 0.6 and conf["1001002"] == 0.7
    assert conf["1001001"] == pytest.approx(0.2 * 0.8 + 0.8 * 0.4)    # weighted by each solve lot's overlap
    assert conf["1002001"] == 0.6                                      # the nearest solve lot's
    assert g.loc["1000002", "category"] == "commercial_light" and g.loc["1000001", "source_sheet"] == "zonereader"
    assert json.loads((d / "unknown_codes.json").read_text()) == {}
    codes = json.loads((d / "stats.json").read_text())["provenance"]["codes"]
    assert codes["source"] == "the 1960 zone reader's run final" and codes["confidence_from"] == "posterior"
    assert "confidence" not in codes


def test_a_scored_solve_gives_its_share_right_even_with_a_posterior(era):
    _solve_at(era, *ERA_SOLVE[:2], ERA_TABLE, posterior=ERA_SOLVE[2], scored=[True] * 4 + [False] * 2, wrong=1)
    d = solved.publish(E)
    g = gpd.read_file(d / "parcels.fgb").set_index("blklot")
    assert g.loc["1001001", "confidence"] == 0.75 and g.loc["1000002", "confidence"] == 0.75     # 1 wrong of 4
    assert json.loads((d / "stats.json").read_text())["provenance"]["codes"]["confidence"] == 0.75


def test_a_solve_with_no_score_and_no_posterior_stops_the_publish(era):
    _solve_at(era, *ERA_SOLVE[:2], ERA_TABLE)
    with pytest.raises(ValueError, match="no score .* and no posterior"):
        solved.publish(E, force=True)


def test_a_solve_under_another_root_is_published_from_there(era, tmp_path):
    other = tmp_path / "elsewhere"
    _solve_at(other, ["R-3"], [0] * 6, ERA_TABLE, posterior=[0.5] * 6)
    d = solved.publish(E, root=other)
    assert set(gpd.read_file(d / "parcels.fgb")["code"].dropna()) == {"R-3"}


def test_every_use_series_is_in_solved():
    from sfzmaps.districts.series import SERIES as SERIES_INFO
    expected = {s for s, info in SERIES_INFO.items() if info.role == "use"}
    assert solved.SOLVED == expected and len(solved.SOLVED) == 14


def test_the_publish_command_takes_any_zoning_series(era):
    from typer.testing import CliRunner

    from sfzmaps import cli

    res = CliRunner().invoke(cli.app, ["zonereader", "publish", "--series", E])
    assert res.exit_code == 0, res.output
    # the Port lot has no code in 1960 and doesn't count against it
    assert "5 of 6 lots coded; codes with no category 0; confidence from the solve's posterior" in res.output
    assert CliRunner().invoke(cli.app, ["zonereader", "publish", "--series", "1960-height"]).exit_code == 2


# --- the page of differences against a prior published map ----------------------------------

def _page_data(index):
    html = index.read_text()

    def grab(name):
        return json.loads(html.split(f"const {name} = ", 1)[1].split(";\n", 1)[0])

    return html, grab("SUMMARY"), grab("ROWS")


def test_the_site_map_is_read_from_its_archive_and_a_stacked_lot_takes_its_footprints_code(tmp_path, monkeypatch):
    import gzip

    from sfzmaps.zonereader import differences

    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    (config.OUT_DIR / "shared").mkdir(parents=True)
    (config.OUT_DIR / "shared" / "districts.json").write_text(json.dumps(
        {"archive": "shared/districts-x.pmtiles", "cards": "shared/districts-x.cards.json.gz"}))
    # the archive keeps one of two condo lots on one footprint (1000003 is left out), and 1960 doesn't zone 1000002
    cards = {"blklot": ["1000001", "1000002", "1000004"], "strings": ["R-2", "C-2"],
             "eras": {E: {"code": [0, None, 1]}, "1948": {"code": [1, 1, 1]}}}
    (config.OUT_DIR / "shared" / "districts-x.cards.json.gz").write_bytes(gzip.compress(json.dumps(cards).encode()))
    geoms = [box(0, 0, 10, 10), box(20, 0, 30, 10), box(40, 0, 50, 10), box(40, 0, 50, 10), box(60, 0, 70, 10)]
    code, where = differences.site_codes(E, ["1000001", "1000002", "1000003", "1000004", "1000005"], geoms)
    assert code.tolist() == ["R-2", "", "C-2", "C-2", ""] and "districts-x" in where
    with pytest.raises(ValueError, match="has no 1990-1996-zoning"):
        differences.site_codes("1990-1996-zoning", ["1000001"], geoms[:1])


@pytest.fixture
def page(era, tmp_path, monkeypatch):
    """A baseline published site map for 1960 (R-1 on 1000001, R-2 elsewhere) saved aside, and
    an override + label fix."""
    from sfzmaps.zonereader import differences

    monkeypatch.setattr(runs, "EXPERIMENTS_DIR", tmp_path / "zonereader" / "experiments")
    inputs.overrides_path(E).parent.mkdir(parents=True, exist_ok=True)
    inputs.overrides_path(E).write_text("blklot,block,code\n1000001,,R-1\n")
    inputs.label_fixes_path(E).write_text("sheet,x,y,code,fix_code,fix_x,fix_y,note\n9,10,10,R-2,R-1,,,a sheet with "
                                          "no warp\n9,10,10,R-2,-,,,not a label\n")
    site = tmp_path / "site-1960.fgb"
    site_gdf = gpd.GeoDataFrame(
        {"blklot": list(ERA_PARCELS),
         "code": ["R-1", "R-2", "R-2", "R-2", "R-2", None]},
        geometry=[box(*g) for g in ERA_PARCELS.values()], crs="EPSG:2227")
    site_gdf.to_file(site, driver="FlatGeobuf")
    # Also seed an already-published out_dir so tests can assert differences.make doesn't touch it
    solved.publish(E)
    return differences, site


def test_the_page_lists_the_areas_where_the_new_map_differs_largest_first(page, tmp_path):
    differences, site = page
    before = (assemble.out_dir(E) / "parcels.fgb").read_bytes()
    index = differences.make(E, published=site, page_dir=tmp_path / "page", log=lambda *a: None)
    assert (assemble.out_dir(E) / "parcels.fgb").read_bytes() == before        # data/out is never written
    html, S_sum, rows = _page_data(index)
    assert "<title>1960 Map Differences</title>" in html and S_sum["label"] == "1960" and not S_sum["table"]
    # the site: R-1 on 1000001, R-2 elsewhere; the new map: R-1, C-2|R-1 (split 60/40), M-1, R-1-D, C-2, the Port unzoned.
    assert sorted((r["p"], r["w"], r["n"]) for r in rows) == [
        ("R-2", "C-2", 1), ("R-2", "C-2|R-1", 1), ("R-2", "M-1", 1), ("R-2", "R-1-D", 1),
    ]
    assert [r["r"] for r in rows] == [1, 2, 3, 4] and {r["v"] for r in rows} == {"none"}    # no correction on them
    assert S_sum["areas"] == 4 and S_sum["lots"] == 4 and S_sum["confidence"] == {"from": "posterior", "value": 0.68}
    F = S_sum["fixes"]
    assert (F["override_lots"], F["override_solve_right"]) == (1, 1)
    assert (F["label_fixes"], F["label_fixes_placed"]) == (1, 0)
    assert not S_sum["scan"] and not (tmp_path / "page" / "crops").exists()     # no merged page beside this solve
    saved = json.loads((differences.ship_dir(E) / "compare.json").read_text())
    assert saved["differing_lots"] == 4 and saved["areas"] == 4


def test_a_corrected_lot_on_a_differing_area_backs_one_map(page, tmp_path):
    differences, site = page
    inputs.overrides_path(E).write_text("blklot,block,code\n1000001,,R-1\n,1001,M-1\n")   # since the site's map
    index = differences.make(E, published=site, page_dir=tmp_path / "page", log=lambda *a: None)
    rows = _page_data(index)[2]
    r = next(r for r in rows if r["w"] == "M-1")
    # block 1001 is M-1 on the new map (corrected after the site's map was made): the corrections back it
    assert (r["p"], r["n"], r["v"], r["k"], r["bn"]) == ("R-2", 2, "new", 2, 2) and r["fx"] == [["override M-1", 2]]


def test_publish_with_a_page_writes_the_map_and_its_page_in_one_command(page, tmp_path):
    from typer.testing import CliRunner

    from sfzmaps import cli

    _, site = page
    res = CliRunner().invoke(cli.app, ["zonereader", "publish", "--series", E, "--page", str(tmp_path / "p"),
                                       "--published", str(site)])
    assert res.exit_code == 0, res.output
    assert gpd.read_file(assemble.out_dir(E) / "parcels.fgb").set_index("blklot").loc["1001001", "code"] == "M-1"
    _, S_sum, rows = _page_data(tmp_path / "p" / "index.html")
    assert S_sum["areas"] == len(rows) == 4


def test_a_crop_shows_the_scan_with_the_areas_lots_tinted_and_a_scale_bar_below():
    import io

    from PIL import Image

    from sfzmaps.zonereader import differences, grid

    ink = np.zeros((400, 400), bool)
    ink[100, :] = True                                     # a printed line across the page, grid row 100
    lot = _box(grid.X0 + 200 * 4, grid.Y1 - 120 * 4, grid.X0 + 240 * 4, grid.Y1 - 80 * 4)   # cols 200-240, rows 80-120
    png, bar_ft, (w, h) = differences.crop(ink, [lot])
    im = np.asarray(Image.open(io.BytesIO(png)))
    assert (w, h) == im.shape[::-1] == (40 + 2 * differences.MARGIN, 40 + 2 * differences.MARGIN + differences.STRIP)
    m = differences.MARGIN
    # the line (crop row m + 20) is tinted ink inside the lot and plain ink outside it; the lot's paper is tinted
    assert (im[m + 20, m + 20], im[m + 20, 5], im[m + 10, m + 20], im[5, 5]) == (3, 1, 2, 0)
    assert (im[:-differences.STRIP] != 6).all() and (im[-differences.STRIP:] == 5).any() and bar_ft == 100


def test_solve_of_and_ship_dir_ignore_active_series_env(tmp_path, monkeypatch):
    from sfzmaps.zonereader import differences

    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    monkeypatch.setattr(paths, "SERIES", "1996-2000-zoning")
    monkeypatch.setattr(paths, "LOTS_DIR", tmp_path / "zonereader" / "1996-2000-zoning" / "lots")
    monkeypatch.setattr(runs, "ASSEMBLE_DIR", tmp_path / "zonereader" / "1996-2000-zoning" / "assemble")
    s2000 = solved.solve_of(S)
    assert s2000.solve_dir == tmp_path / "zonereader" / S / "assemble"
    assert s2000.lots_dir == tmp_path / "zonereader" / S / "lots"
    assert differences.ship_dir(S) == tmp_path / "zonereader" / S / "experiments" / "ship"
    assert differences.ship_dir("1996-2000-zoning") == tmp_path / "zonereader" / "1996-2000-zoning" / "experiments" / "ship"
    with differences._as_2000_table():
        assert paths.SERIES == S
        assert paths.PAGE_DIR == tmp_path / "zonereader" / S / "page"
        assert paths.LOTS_DIR == tmp_path / "zonereader" / S / "lots"
    assert paths.SERIES == "1996-2000-zoning"
    assert paths.LOTS_DIR == tmp_path / "zonereader" / "1996-2000-zoning" / "lots"


def test_line_solve_wall_split_subparcels_preserve_historic_borders_and_exact_area(tmp_path, monkeypatch):
    """A line-map solve with wall-split `walls/subtable.parquet` writes:
      - 1-row-per-blklot majority `parcels.fgb`,
      - exact split `historic_parcels.fgb` & `districts.fgb` (except on explicitly overridden parcels), and
      - exact split land `area_sqft` in `stats.json`."""
    ser = "1960"
    for name in ("DATA_DIR", "OUT_DIR", "WORK_DIR", "REF_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    config.DATA_DIR.mkdir()
    # Two modern consolidated parcels: 3535001 (200x100 = 20,000 sqft) split 60% R-4 / 40% C-2,
    # and 3535002 (200x100) also split in subtable, but explicitly overridden to M-1 in overrides.csv!
    parcels = gpd.GeoDataFrame(
        {"blklot": ["3535001", "3535002"], "block_num": ["3535", "3535"], "active": [True, True]},
        geometry=[box(0, 0, 200, 100), box(0, 200, 200, 300)],
        crs="EPSG:2227",
    )
    monkeypatch.setattr(assemble, "load_parcels", lambda *a, **k: parcels.copy())
    root = solved.default_root(ser)
    (root / "lots").mkdir(parents=True)
    (root / "walls").mkdir(parents=True)
    (root / "assemble" / "runs").mkdir(parents=True)
    parcels[["blklot", "geometry"]].to_parquet(root / "lots" / "table.parquet")
    np.savez_compressed(root / "lots" / "lots.npz", scored=np.array([False, False]), pairs=np.zeros((0, 4), int))
    # Subtable splits BOTH parcels at x=80 (40% = 8,000 sqft) and x=80..200 (60% = 12,000 sqft)
    sub_gdf = gpd.GeoDataFrame(
        {"blklot": ["3535001", "3535001", "3535002", "3535002"], "parent_lot": [0, 0, 1, 1], "sub_index": [0, 1, 0, 1]},
        geometry=[box(0, 0, 80, 100), box(80, 0, 200, 100), box(0, 200, 80, 300), box(80, 200, 200, 300)],
        crs="EPSG:2227",
    )
    sub_gdf.to_parquet(root / "walls" / "subtable.parquet")
    np.savez_compressed(
        root / "assemble" / "runs" / "final.npz",
        names=np.array(["C-2", "R-4"]),
        pred=np.array([0, 1, 0, 1], dtype=np.int32),
        posterior=np.array([0.92, 0.94, 0.90, 0.91], dtype=np.float32),
    )
    (root / "assemble" / "report.json").write_text(json.dumps({"series": ser}))
    # Override 3535002 to M-1 -> must NOT be split!
    ov_p = inputs.overrides_path(ser)
    ov_p.parent.mkdir(parents=True, exist_ok=True)
    ov_p.write_text("blklot,block,code\n3535002,,M-1\n")

    d = solved.publish(ser)
    p_gdf = gpd.read_file(d / "parcels.fgb").set_index("blklot")
    h_gdf = gpd.read_file(d / "historic_parcels.fgb")
    dist_gdf = gpd.read_file(d / "districts.fgb").set_index("code")
    st = json.loads((d / "stats.json").read_text())

    # parcels.fgb stays 1 unique row per blklot, pipe-joining split codes largest-share-first (DataSF convention)
    assert len(p_gdf) == 2
    assert p_gdf.loc["3535001", "code"] == "R-4|C-2" and p_gdf.loc["3535002", "code"] == "M-1"
    assert p_gdf.loc["3535001", "category"] == "homes_high"
    # historic_parcels.fgb splits 3535001 into C-2 (8,000 sqft) & R-4 (12,000 sqft), keeps overridden 3535002 whole
    assert len(h_gdf) == 3
    assert set(h_gdf[h_gdf["blklot"] == "3535001"]["code"]) == {"C-2", "R-4"}
    assert h_gdf[h_gdf["blklot"] == "3535002"]["code"].tolist() == ["M-1"]
    # districts.fgb carries exact historic polygon areas
    assert dist_gdf.loc["C-2"].geometry.area == pytest.approx(8_000.0, rel=1e-4)
    assert dist_gdf.loc["R-4"].geometry.area == pytest.approx(12_000.0, rel=1e-4)
    assert dist_gdf.loc["M-1"].geometry.area == pytest.approx(20_000.0, rel=1e-4)
    # stats.json counts 1 parcel in homes_high + 1 in industrial, while attributing exact 8,000 sqft to commercial_light!
    assert st["homes_high"]["parcels"] == 1 and st["homes_high"]["area_sqft"] == pytest.approx(12_000.0)
    assert st["commercial_light"]["parcels"] == 0 and st["commercial_light"]["area_sqft"] == pytest.approx(8_000.0)
    assert st["industrial"]["parcels"] == 1 and st["industrial"]["area_sqft"] == pytest.approx(20_000.0)


def test_split_line_parcels_preserves_height_overrides_and_unknown_subpieces(tmp_path, monkeypatch):
    """Human height overrides must not be wiped on wall-split parcels, and genuine `UNKNOWN` sub-pieces
    must stay uncoded (`None`) rather than being silently painted over by a coded neighbor."""
    ser = "1980-1990-zoning"
    hser = "1980-1990-height"
    for name in ("DATA_DIR", "OUT_DIR", "WORK_DIR", "REF_DIR"):
        monkeypatch.setattr(config, name, tmp_path / name.lower())
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "zonereader")
    config.DATA_DIR.mkdir()
    parcels = gpd.GeoDataFrame(
        {"blklot": ["3535001"], "block_num": ["3535"], "active": [True]},
        geometry=[box(0, 0, 300, 100)],
        crs="EPSG:2227",
    )
    monkeypatch.setattr(assemble, "load_parcels", lambda *a, **k: parcels.copy())
    # Zoning solve: 3 sub-parcels -> C-2, RH-2, and UNKNOWN
    root = solved.default_root(ser)
    (root / "lots").mkdir(parents=True)
    (root / "walls").mkdir(parents=True)
    (root / "assemble" / "runs").mkdir(parents=True)
    parcels[["blklot", "geometry"]].to_parquet(root / "lots" / "table.parquet")
    np.savez_compressed(root / "lots" / "lots.npz", scored=np.array([False]), pairs=np.zeros((0, 4), int))
    gpd.GeoDataFrame(
        {"blklot": ["3535001"] * 3, "parent_lot": [0, 0, 0], "sub_index": [0, 1, 2]},
        geometry=[box(0, 0, 100, 100), box(100, 0, 200, 100), box(200, 0, 300, 100)],
        crs="EPSG:2227",
    ).to_parquet(root / "walls" / "subtable.parquet")
    np.savez_compressed(
        root / "assemble" / "runs" / "final.npz",
        names=np.array(["C-2", "RH-2", "UNKNOWN"]),
        pred=np.array([0, 1, 2], dtype=np.int32),
        posterior=np.array([0.92, 0.94, 0.0], dtype=np.float32),
    )
    (root / "assemble" / "report.json").write_text(json.dumps({"series": ser}))
    # Height solve says 40-X, but committed human height override sets 65-A on 3535001!
    hroot = solved.default_root(hser)
    (hroot / "lots").mkdir(parents=True)
    (hroot / "assemble" / "runs").mkdir(parents=True)
    parcels[["blklot", "geometry"]].to_parquet(hroot / "lots" / "table.parquet")
    np.savez_compressed(
        hroot / "assemble" / "runs" / "final.npz",
        names=np.array(["40-X"]),
        pred=np.array([0], dtype=np.int32),
        posterior=np.array([0.95], dtype=np.float32),
    )
    hov_p = inputs.overrides_path(hser)
    hov_p.parent.mkdir(parents=True, exist_ok=True)
    hov_p.write_text("blklot,block,code\n3535001,,65-A\n")

    d = solved.publish(ser)
    h_gdf = gpd.read_file(d / "historic_parcels.fgb")
    assert len(h_gdf) == 3
    # Human height override 65-A preserved on ALL split pieces (not overwritten with 40-X)
    assert set(h_gdf["height_code"].tolist()) == {"65-A"}
    # Genuine UNKNOWN third remains uncoded (None), not painted over by RH-2
    assert h_gdf["code"].isna().sum() == 1
    assert set(h_gdf["code"].dropna().tolist()) == {"C-2", "RH-2"}
