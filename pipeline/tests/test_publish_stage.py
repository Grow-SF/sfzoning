"""`sfzmaps tiles --year S --with-paper`, the command of a switched series' `publish-<S>` stage (design §5, §20 test
10), on the synthetic tree (`test_place_switch.tmp_tree`): 1921's old placement in data/work, the stitch's in
data/warp, a duplicate scan with a data/work folder only."""
import hashlib
import json

import pytest
from shapely.geometry import Point, mapping

from sfzmaps import build, config, manifest, runner, tiles
from test_place_switch import X0, Y0, _listed, tmp_tree  # noqa: F401  (tmp_tree: the fixture)


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_publish_reads_the_switched_root_and_writes_the_changes_file(tmp_tree, monkeypatch):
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
    monkeypatch.setattr(runner, "_warp_checked", lambda *a, **k: pytest.fail("re-warped a sheet"))
    for module, name in ((assemble, "run_series"), (read, "read_raw"), (read, "readings")):  # no district read
        monkeypatch.setattr(module, name, lambda *a, **k: pytest.fail("read the districts"))
    work = tmp_tree / "work" / "1921"
    (work / "a" / "changes.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"kind": "moved", "dist_ft": 12.34},
         "geometry": mapping(Point(X0 + 10, Y0 - 10))}]}))
    old_paper = {s: _sha(work / s / "warped_paper.tif") for s in ("a", "b", "dup")}

    res = CliRunner().invoke(cli.app, ["tiles", "--year", "1921", "--with-paper"])
    assert res.exit_code == 0, res.output
    # both layers from data/warp (the duplicate scan left out), tiled once each
    assert listed == {"1921.pmtiles": ["out/1921/cut/a.tif", "warp/1921/b/warped.tif"],
                      "1921-paper.pmtiles": ["out/1921/cut-paper/_backing.tif", "warp/1921/a/warped_paper.tif",
                                             "warp/1921/b/warped_paper.tif", "out/1921/cut-paper/a.tif",
                                             "out/1921/cut-paper/b.tif"]}
    # every file the stage declares is written, and the old placement's paper is untouched
    for f in build.stage_outs(build.publish_tiles_stage("1921", {"1921": "edition-1921"})):
        assert (tmp_tree / f.removeprefix("data/")).is_file(), f
    assert {s: _sha(work / s / "warped_paper.tif") for s in ("a", "b", "dup")} == old_paper
    # the review page's overlay: data/work's changes, in WGS84
    changes = json.loads((tmp_tree / "out" / "1921" / "changes.wgs84.geojson").read_text())["features"]
    assert [f["properties"] for f in changes] == [{"kind": "moved", "sheet_id": "a", "dist_ft": 12.3}]
    lon, lat = changes[0]["geometry"]["coordinates"]
    assert -123 < lon < -122 and 37 < lat < 38
    # the manifest: data/warp's bounds, null for the duplicate scan
    sheets = {s["sheet_id"]: s for s in json.loads((tmp_tree / "out" / "1921" / "manifest.json").read_text())["sheets"]}
    assert sheets["a"]["bounds_wgs84"] == manifest.bounds_wgs84(tmp_tree / "warp" / "1921" / "a" / "warped.tif")
    assert sheets["a"]["bounds_wgs84"] != manifest.bounds_wgs84(work / "a" / "warped.tif")
    assert sheets["dup"]["bounds_wgs84"] is None
