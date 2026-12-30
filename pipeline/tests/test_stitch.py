import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from sfzmaps import config, stitch


def _tif(path, x0, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.zeros((4, 20, 20), np.uint8)
    data[:3] = value
    data[3] = 255
    with rasterio.open(path, "w", driver="GTiff", width=20, height=20, count=4, dtype="uint8",
                       crs="EPSG:2227", transform=from_origin(x0, 2_100_000, 2, 2)) as ds:
        ds.write(data)
        ds.colorinterp = [rasterio.enums.ColorInterp.red, rasterio.enums.ColorInterp.green,
                          rasterio.enums.ColorInterp.blue, rasterio.enums.ColorInterp.alpha]


def _score(sheet_dir, passed, p50, reason=None):
    sheet_dir.mkdir(parents=True, exist_ok=True)
    (sheet_dir / "score.json").write_text(json.dumps({
        "n_scored": 50, "insample_frac_within": 0.5, "insample_p50_ft": p50, "insample_p95_ft": 9.0,
        "insample_max_ft": 12.0, "n_real_change": 0, "n_no_equivalent": 0, "passed": passed,
        "reason": reason, "holdout_p50_ft": p50, "holdout_p95_ft": 9.0, "n_holdout": 50,
        "score_version": config.SCORE_VERSION}))


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    return tmp_path


def _sid(path):
    parts = path.split("/")
    return parts[-1][:-4] if parts[-2] == "cut" else parts[-2]


def _sources(vrt):
    import xml.etree.ElementTree as ET
    out = []
    for e in ET.parse(vrt).iter("SourceFilename"):  # one per band: keep first occurrence
        if e.text not in out:
            out.append(e.text)
    return out


def test_load_score_handles_legacy_stale_and_null_fields():
    import math
    from sfzmaps.score import load_score

    # Legacy pre-holdout score.json -> stale_score, passed=False, NaN for None/missing
    old = load_score({"n_scored": 20, "frac_within": 0.8, "p50_ft": 3.0, "p95_ft": 8.0, "max_ft": 10.0,
                      "n_real_change": 1, "n_no_equivalent": 0, "passed": True, "reason": None})
    assert old.passed is False and old.reason == "stale_score"
    assert old.insample_p50_ft == 3.0 and math.isnan(old.holdout_p50_ft)
    # Older score_version -> stale_score even when holdout_p50_ft is present
    v0 = load_score({"n_scored": 20, "insample_frac_within": 0.8, "insample_p50_ft": 3.0, "insample_p95_ft": 8.0,
                     "insample_max_ft": 10.0, "n_real_change": 0, "n_no_equivalent": 0, "passed": True,
                     "reason": None, "holdout_p50_ft": None, "score_version": config.SCORE_VERSION - 1})
    assert v0.passed is False and v0.reason == "stale_score" and math.isnan(v0.holdout_p50_ft)
    # Current version passes cleanly
    cur = load_score({"n_scored": 20, "insample_frac_within": 0.8, "insample_p50_ft": 3.0, "insample_p95_ft": 8.0,
                      "insample_max_ft": 10.0, "n_real_change": 0, "n_no_equivalent": 0, "passed": True,
                      "reason": None, "holdout_p50_ft": 4.2, "score_version": config.SCORE_VERSION})
    assert cur.passed is True and cur.reason is None and cur.holdout_p50_ft == 4.2


def test_vrt_order_passed_on_top(work):
    w, p = config.WORK_DIR / "1960", config.DATA_DIR / "warp" / "1960"
    for i, (sid, ok, p50, reason) in enumerate([("a", False, 6.0, "holdout_median"), ("b", True, 4.9, None),
                                                ("c", True, 3.0, None), ("d", False, 5.5, "holdout_median")]):
        _tif(p / sid / "warped.tif", 6_000_000 + 45 * i, 100)   # disjoint: no cutting
        _score(w / sid, ok, p50, reason)
    vrt = stitch.build_vrt("1960")
    assert vrt == config.OUT_DIR / "1960" / "1960.vrt"
    names = [_sid(s) for s in _sources(vrt)]
    # last listed wins: needs_review at the bottom (worse first), then passing (worse first)
    assert names == ["a", "d", "b", "c"]


def test_vrt_skips_sheets_without_warp(work):
    w, p = config.WORK_DIR / "1960", config.DATA_DIR / "warp" / "1960"
    _tif(p / "a" / "warped.tif", 6_000_000, 100)
    _score(w / "a", True, 3.0)
    _score(w / "b", False, 9.0, "x")
    names = [_sid(s) for s in _sources(stitch.build_vrt("1960"))]
    assert names == ["a"]


def test_load_scores_uses_coupled_warp_scores_when_work_score_json_absent(work):
    """On a fresh clone, render-<S> writes no legacy work/<S>/<sh>/score.json; load_scores
    must read data/warp/<S>/<sh>/scores.json so draw ordering stays registration-quality based."""
    p = config.DATA_DIR / "warp" / "1960"
    for i, (sid, med) in enumerate([("a", 6.5), ("b", 2.1), ("c", 4.0)]):
        _tif(p / sid / "warped.tif", 6_000_000 + 45 * i, 100)
        (p / sid / "scores.json").write_text(json.dumps({
            "sheet": {"n_world_ties": 20, "world_med_ft": med, "world_p90_ft": med * 1.8},
        }))
    scores = stitch.load_scores("1960")
    assert all(scores[s].passed and scores[s].reason is None for s in ("a", "b", "c"))
    assert scores["b"].holdout_p50_ft == 2.1
    # Worst first (bottom), best last (top)
    names = [_sid(s) for s in _sources(stitch.build_vrt("1960"))]
    assert names == ["a", "c", "b"]


def test_vrt_no_sheets_raises(work):
    with pytest.raises(RuntimeError, match="no warped sheets for series 1921; run `sfzmaps build warp-1921`"):
        stitch.build_vrt("1921")
    with pytest.raises(RuntimeError, match="no warped sheets for series demo; run `sfzmaps run --year demo`"):
        stitch.build_vrt("demo")


def test_demo_series_stitches_from_work_dir(work):
    w = config.WORK_DIR / "demo"
    _tif(w / "1" / "warped.tif", 6_000_000, 100)
    _score(w / "1", True, 3.0)
    vrt = stitch.build_vrt("demo")
    assert [_sid(s) for s in _sources(vrt)] == ["1"]


def _px(vrt, x, y=2_100_000 - 10):
    with rasterio.open(vrt) as ds:
        r, c = ds.index(x, y)
        return ds.read(window=((r, r + 1), (c, c + 1)))[:, 0, 0]


@pytest.mark.parametrize("top", ["a", "b"])
def test_overlap_shows_only_top_sheet(work, top):
    """a spans x 6000000-6000040 (value 50), b 6000020-6000060 (value 200). Only the
    higher-priority sheet has pixels in the overlap 6000020-6000040; the other keeps the rest."""
    w, p = config.WORK_DIR / "1960", config.DATA_DIR / "warp" / "1960"
    _tif(p / "a" / "warped.tif", 6_000_000, 50)
    _tif(p / "b" / "warped.tif", 6_000_020, 200)
    bad = "b" if top == "a" else "a"
    _score(w / top, True, 3.0)
    _score(w / bad, False, 9.0, "holdout_median")
    vrt = stitch.build_vrt("1960")
    val = {"a": 50, "b": 200}
    for x in (6_000_024, 6_000_036):                      # overlap: top sheet only
        assert list(_px(vrt, x)) == [val[top]] * 3 + [255]
    # the lower sheet's cut raster is transparent in the overlap and untouched elsewhere
    with rasterio.open(config.OUT_DIR / "1960" / "cut" / f"{bad}.tif") as ds:
        a = ds.read(4)
        for x, want in ((6_000_030, 0), (6_000_010 if bad == "a" else 6_000_050, 255)):
            r, c = ds.index(x, 2_100_000 - 10)
            assert a[r, c] == want


def test_fully_covered_sheet_dropped(work):
    """Sanity: a fully covered lower sheet is dropped from the VRT."""
    w, p = config.WORK_DIR / "1960", config.DATA_DIR / "warp" / "1960"
    _tif(p / "a" / "warped.tif", 6_000_000, 50)
    _tif(p / "b" / "warped.tif", 6_000_000, 200)
    _score(w / "a", False, 9.0, "holdout_median")
    _score(w / "b", True, 3.0)
    assert [_sid(s) for s in _sources(stitch.build_vrt("1960"))] == ["b"]


def test_polygonal_drops_lines_from_collections():
    from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, box

    from sfzmaps.stitch import polygonal
    gc = GeometryCollection([box(0, 0, 1, 1), LineString([(2, 2), (3, 3)]), Point(5, 5),
                             MultiPolygon([box(10, 10, 11, 11)])])
    g = polygonal(gc)
    assert g.geom_type == "MultiPolygon" and len(g.geoms) == 2 and g.area == 2.0
    assert polygonal(GeometryCollection([LineString([(0, 0), (1, 1)])])).is_empty
    assert polygonal(box(0, 0, 1, 1)).geom_type == "Polygon"


def test_black_ink_is_not_nodata(work):
    """A source carrying nodata=0 must not make pure-black ink transparent in the stitch."""
    w, p = config.WORK_DIR / "1929", config.DATA_DIR / "warp" / "1929"
    _tif(p / "a" / "warped.tif", 6_000_000, 0)          # solid black, opaque
    with rasterio.open(p / "a" / "warped.tif", "r+") as ds:
        ds.nodata = 0
    _score(w / "a", True, 3.0)
    vrt = stitch.build_vrt("1929")
    text = vrt.read_text()
    assert "NoDataValue" not in text and "<NODATA>" not in text
    with rasterio.open(vrt) as ds:
        assert ds.read(4).min() == 255 and ds.read(1).max() == 0


def _write_page_kinds(inputs_dir, rows):
    inputs_dir.mkdir(parents=True, exist_ok=True)
    lines = ["series,sheet,kind,checked,maps,district,district_checked,way_up,way_up_checked,map_type"]
    lines.extend(f"{series},{sid},map,,,,,,0,{mt}" for series, sid, mt in rows)
    (inputs_dir / "page_kinds.csv").write_text("\n".join(lines) + "\n")


def test_zoning_layer_leaves_out_height_su_and_sign_sheets(work, monkeypatch):
    # mixed books (1964-1980) bind zoning with height, su and ssd sheets; only zoning
    # sheets belong in a zoning edition's main map layer
    monkeypatch.setattr(config, "INPUTS_DIR", work / "inputs")
    w, p = config.WORK_DIR / "1972", config.DATA_DIR / "warp" / "1972"
    kinds = {"z1": "zoning", "z5a": "zoning", "unread": "", "h": "height", "sh": "height",
             "su": "su", "su2": "su", "ssd": "ssd"}
    _write_page_kinds(work / "inputs", [("1972", sid, mt) for sid, mt in kinds.items()])
    for i, sid in enumerate(kinds):
        _tif(p / sid / "warped.tif", 6_000_000 + 45 * i, 100)
        _score(w / sid, True, 3.0 + i)
    names = sorted(_sid(s) for s in _sources(stitch.build_vrt("1972")))
    assert names == ["unread", "z1", "z5a"]


def test_height_series_keeps_its_height_sheets(work, monkeypatch):
    monkeypatch.setattr(config, "INPUTS_DIR", work / "inputs")
    w, p = config.WORK_DIR / "1980-1990-height", config.DATA_DIR / "warp" / "1980-1990-height"
    _write_page_kinds(work / "inputs", [("1980-1990-height", "a", "height"), ("1980-1990-height", "b", "height")])
    for i, sid in enumerate(("a", "b")):
        _tif(p / sid / "warped.tif", 6_000_000 + 45 * i, 100)
        _score(w / sid, True, 3.0)
    assert sorted(_sid(s) for s in _sources(stitch.build_vrt("1980-1990-height"))) == ["a", "b"]


# --- publish_layer: skip unchanged layers -----------------------------------------------------

@pytest.fixture
def layer(tmp_path, monkeypatch):
    from sfzmaps import stitch, tiles
    from sfzmaps.score import SheetScore
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    for sid in ("a", "b"):
        d = tmp_path / "warp" / "1948" / sid
        d.mkdir(parents=True)
        (d / "warped.tif").write_bytes(sid.encode())
    built = []

    def make(vrt, out, **k):
        built.append(k)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"TILES")
        return tiles.TileReport(5, {11: 5})

    monkeypatch.setattr(stitch, "build_vrt", lambda *a, **k: tmp_path / "x.vrt")
    monkeypatch.setattr(tiles, "make_pmtiles", make)
    scores = {s: SheetScore.empty("no_score") for s in ("a", "b")}
    return stitch, scores, built, tmp_path / "warp" / "1948"


def test_an_unchanged_layer_is_not_re_tiled(layer):
    stitch, scores, built, _ = layer
    out, rep, rebuilt = stitch.publish_layer("1948", scores)
    assert rebuilt and len(built) == 1 and stitch.stamp_path(out).name == "1948.inputs.json"
    out2, rep2, rebuilt2 = stitch.publish_layer("1948", scores)
    assert not rebuilt2 and len(built) == 1 and out2 == out and rep2 == rep


def test_a_changed_sheet_re_tiles_but_a_touched_one_does_not(layer):
    import os
    stitch, scores, built, w = layer
    stamp = stitch.stamp_path(stitch.publish_layer("1948", scores)[0])
    first = stamp.read_bytes()
    os.utime(w / "a" / "warped.tif", ns=(1, 1))                # same bytes, new mtime
    assert stitch.publish_layer("1948", scores)[2] is False
    assert stitch.publish_layer("1948", scores, force=True)[2] and stamp.read_bytes() == first     # no file times
    (w / "a" / "warped.tif").write_bytes(b"a, re-warped")
    assert stitch.publish_layer("1948", scores)[2] is True and len(built) == 3


def test_order_params_force_and_paper_each_rebuild(layer):
    from sfzmaps.score import SheetScore
    stitch, scores, built, w = layer
    stitch.publish_layer("1948", scores)
    assert stitch.publish_layer("1948", scores, max_zoom=17)[2] is True       # parameters
    assert stitch.publish_layer("1948", scores, max_zoom=17, force=True)[2] is True
    (w / "c").mkdir()
    (w / "c" / "warped.tif").write_bytes(b"c")
    more = {**scores, "c": SheetScore.empty("no_score")}
    assert stitch.publish_layer("1948", more, max_zoom=17)[2] is True         # a new sheet
    fp = stitch.layer_inputs("1948", more, False, {})
    assert set(fp["code"]) == {"stitch.py", "tiles.py"}


def test_a_failed_tiling_leaves_no_stamp_to_vouch_for_it(layer, monkeypatch):
    from sfzmaps import tiles
    stitch, scores, built, w = layer
    out, _, _ = stitch.publish_layer("1948", scores)
    (w / "a" / "warped.tif").write_bytes(b"changed")
    monkeypatch.setattr(tiles, "make_pmtiles", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        stitch.publish_layer("1948", scores)
    assert not stitch.stamp_path(out).exists()
