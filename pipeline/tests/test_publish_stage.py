"""`sfzmaps tiles --year S --with-paper` (stage `publish-<S>`): reads placed rasters from `data/warp`,
keeps `data/work` untouched, leaves out duplicate scans that have no `data/warp` folder, and writes every
declared output."""
import hashlib
import json
from pathlib import Path

import pytest
from shapely.geometry import Point, box, mapping

from sfzmaps import build, config, manifest, tiles
from test_stitch import _score, _tif

X0, Y0 = 6_000_000, 2_100_000
NEW_RGB, NEW_RES = [245, 240, 229], 4.641600499864395
OLD_RGB, OLD_RES = [200, 200, 200], 2.0


def _footprint(path: Path, x0: float, rgb=None, res=None) -> None:
    props = {} if rgb is None else {"paper_rgb": rgb, "res_ft": res}
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": props, "geometry": mapping(box(x0 + 4, Y0 - 36, x0 + 36, Y0 - 4))}]}))


def _sheet(d: Path, x0: float, value: int, rgb, res) -> None:
    _tif(d / "warped.tif", x0, value)
    _footprint(d / "warped.footprint.geojson", x0)
    _tif(d / "warped_paper.tif", x0, value)
    _footprint(d / "warped_paper.footprint.geojson", x0, rgb, res)


@pytest.fixture
def tmp_tree(tmp_path, monkeypatch):
    data = tmp_path / "data"
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "WORK_DIR", data / "work")
    monkeypatch.setattr(config, "OUT_DIR", data / "out")
    work, warp = data / "work", data / "warp"
    # data/work: old placement; dup has the best score, so it would be on top were it drawn
    for sid, x0, p50 in (("a", X0, 4.0), ("b", X0 + 20, 3.0), ("dup", X0 + 10, 2.0)):
        _sheet(work / "1921" / sid, x0, 10, OLD_RGB, OLD_RES)
        _score(work / "1921" / sid, True, p50)
    # data/warp: coupled placement, 1000 ft east; a and b overlap by 20 ft; dup absent
    _sheet(warp / "1921" / "a", X0 + 1000, 200, NEW_RGB, NEW_RES)
    _sheet(warp / "1921" / "b", X0 + 1020, 220, NEW_RGB, NEW_RES)
    return data


def _listed(vrt: Path) -> list[str]:
    """VRT sources as `build_vrt` listed them (bottom first), relative to `DATA_DIR`."""
    return [Path(p).relative_to(config.DATA_DIR).as_posix() for p in vrt.with_suffix(".txt").read_text().split()]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_publish_reads_data_warp_and_writes_declared_outputs(tmp_tree, monkeypatch):
    from typer.testing import CliRunner

    from sfzmaps import cli
    from sfzmaps.districts import assemble, read

    monkeypatch.setattr(config, "REF_DIR", tmp_tree / "ref")          # no parcels: the review page draws no blocks
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_tree / "inputs")    # no reviews: every sheet's status its score's
    listed = {}

    def make_pmtiles(vrt, out, **k):
        listed[out.name] = _listed(vrt)
        out.write_bytes(b"tiles")
        return tiles.TileReport(5, {11: 5})

    monkeypatch.setattr(tiles, "make_pmtiles", make_pmtiles)
    for module, name in ((assemble, "run_series"), (read, "read_raw"), (read, "readings")):  # no district read
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail("read the districts"))
    work = tmp_tree / "work" / "1921"
    (work / "a" / "changes.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"kind": "moved", "dist_ft": 12.34},
         "geometry": mapping(Point(X0 + 10, Y0 - 10))}]}))
    old_paper = {s: _sha(work / s / "warped_paper.tif") for s in ("a", "b", "dup")}

    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1921", "--with-paper"])
    assert res.exit_code == 0, res.output
    assert listed == {"1921.pmtiles": ["out/1921/cut/a.tif", "warp/1921/b/warped.tif"],
                      "1921-paper.pmtiles": ["out/1921/cut-paper/_backing.tif", "warp/1921/a/warped_paper.tif",
                                             "warp/1921/b/warped_paper.tif", "out/1921/cut-paper/a.tif",
                                             "out/1921/cut-paper/b.tif"]}
    for f in build.stage_outs(build.publish_tiles_stage("1921", {"1921": "edition-1921"})):
        assert (tmp_tree / f.removeprefix("data/")).is_file(), f
    assert {s: _sha(work / s / "warped_paper.tif") for s in ("a", "b", "dup")} == old_paper
    changes = json.loads((tmp_tree / "out" / "1921" / "changes.wgs84.geojson").read_text())["features"]
    assert [f["properties"] for f in changes] == [{"kind": "moved", "sheet_id": "a", "dist_ft": 12.3}]
    lon, lat = changes[0]["geometry"]["coordinates"]
    assert -123 < lon < -122 and 37 < lat < 38
    sheets = {s["sheet_id"]: s for s in json.loads((tmp_tree / "out" / "1921" / "manifest.json").read_text())["sheets"]}
    assert sheets["a"]["bounds_wgs84"] == manifest.bounds_wgs84(tmp_tree / "warp" / "1921" / "a" / "warped.tif")
    assert sheets["a"]["bounds_wgs84"] != manifest.bounds_wgs84(work / "a" / "warped.tif")
    assert sheets["dup"]["bounds_wgs84"] is None


def test_publish_writes_extra_stitched_layers_without_mixing_sheets(tmp_path, monkeypatch):
    """A book with multiple map_types (e.g. 1972 zoning + height + su) publishes separate ink/paper
    PMTiles for each layer and never mixes sheets across layers."""
    from typer.testing import CliRunner

    from sfzmaps import cli, stitch

    data, inp = tmp_path / "data", tmp_path / "inputs"
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(config, "WORK_DIR", data / "work")
    monkeypatch.setattr(config, "OUT_DIR", data / "out")
    monkeypatch.setattr(config, "REF_DIR", data / "ref")
    monkeypatch.setattr(config, "INPUTS_DIR", inp)
    inp.mkdir(parents=True)
    (inp / "page_kinds.csv").write_text(
        "series,sheet,kind,checked,maps,district,district_checked,way_up,way_up_checked,map_type\n"
        "1972,z1,map,,,,,,90,zoning\n"
        "1972,h1,map,,,,,,90,height\n"
        "1972,su1,map,,,,,,90,su\n"
        "1972,su_two,map,,2,,,,90,su\n"
        "1972,ssd1,map,,,,,,90,ssd\n"
        "1996-2000-su,s1,map,,,,,,0,su\n"
        "1996-2000-su,pd1,map,,,,,,0,pd\n"
        "1996-2000-su,cz1,map,,,,,,0,cz\n"
        "1996-2000-su,ssd2,map,,,,,,0,ssd\n"
    )
    for ser, sids in (("1972", ("z1", "h1", "su1", "ssd1")),
                      ("1996-2000-su", ("s1", "pd1", "cz1", "ssd2"))):
        for i, sid in enumerate(sids):
            _score(data / "work" / ser / sid, True, 3.0)
            _sheet(data / "warp" / ser / sid, X0 + 50 * i, 180, NEW_RGB, NEW_RES)

    assert stitch.extra_layers("1972") == ["height", "su"]
    assert stitch.extra_layers("1996-2000-su") == ["pd", "cz"]
    listed = {}

    def make_pmtiles(vrt, out, **k):
        listed[out.name] = _listed(vrt)
        out.write_bytes(b"tiles")
        return tiles.TileReport(5, {11: 5})

    monkeypatch.setattr(tiles, "make_pmtiles", make_pmtiles)
    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1972", "--with-paper"])
    assert res.exit_code == 0, res.output
    assert set(listed) == {
        "1972.pmtiles", "1972-paper.pmtiles",
        "1972-height.pmtiles", "1972-height-paper.pmtiles",
        "1972-su.pmtiles", "1972-su-paper.pmtiles",
    }
    assert listed["1972.pmtiles"] == ["warp/1972/z1/warped.tif"]
    assert listed["1972-height.pmtiles"] == ["warp/1972/h1/warped.tif"]
    assert listed["1972-su.pmtiles"] == ["warp/1972/su1/warped.tif"]
    for f in build.stage_outs(build.publish_tiles_stage("1972", {"1972": "edition-1972"})):
        assert (data / f.removeprefix("data/")).is_file(), f

    listed.clear()
    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1996-2000-su", "--with-paper"])
    assert res.exit_code == 0, res.output
    assert set(listed) == {
        "1996-2000-su.pmtiles", "1996-2000-su-paper.pmtiles",
        "1996-2000-pd.pmtiles", "1996-2000-pd-paper.pmtiles",
        "1996-2000-cz.pmtiles", "1996-2000-cz-paper.pmtiles",
    }
    assert listed["1996-2000-su.pmtiles"] == ["warp/1996-2000-su/s1/warped.tif"]
    assert listed["1996-2000-pd.pmtiles"] == ["warp/1996-2000-su/pd1/warped.tif"]
    assert listed["1996-2000-cz.pmtiles"] == ["warp/1996-2000-su/cz1/warped.tif"]
