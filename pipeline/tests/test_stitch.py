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
    assert set(fp["code"]) == {"stitch.py", "seam.py", "tiles.py"}


def test_a_failed_tiling_leaves_no_stamp_to_vouch_for_it(layer, monkeypatch):
    from sfzmaps import tiles
    stitch, scores, built, w = layer
    out, _, _ = stitch.publish_layer("1948", scores)
    (w / "a" / "warped.tif").write_bytes(b"changed")
    monkeypatch.setattr(tiles, "make_pmtiles", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        stitch.publish_layer("1948", scores)
    assert not stitch.stamp_path(out).exists()


# --- learned content-aware seam cutting (`sfzmaps.seam`) --------------------------------------


def _write_rgba_tif(path, x0, rgba, res_ft=2.0):
    """Write a synthetic RGBA GeoTIFF at `res_ft` ft/px with top-left `(x0, 2_100_000)`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = rgba.shape[:2]
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=4, dtype="uint8",
                       crs="EPSG:2227", transform=from_origin(x0, 2_100_000, res_ft, res_ft)) as ds:
        ds.write(np.moveaxis(rgba, 2, 0))
        ds.colorinterp = [rasterio.enums.ColorInterp.red, rasterio.enums.ColorInterp.green,
                          rasterio.enums.ColorInterp.blue, rasterio.enums.ColorInterp.alpha]


def test_seam_model_roundtrip_and_version_check(tmp_path):
    from sfzmaps import seam

    n_ch = 2 + len(seam.HW_BASIS_FT)
    m = seam.SeamModel(
        version=seam.SEAM_MODEL_VERSION,
        grid_ft=16.0,
        hw_basis_ft=seam.HW_BASIS_FT,
        w_unary=tuple([0.5] * n_ch),
        w_shared=tuple([1.0] * n_ch),
        lam_base=8.0,
        lam_min_ratio=0.02,
        metrics={"oof_mrf_acc": 0.98},
    )
    p = seam.save_model(m, tmp_path / "seam_model.json")
    assert seam.load_model(p) == m
    bad = m.to_json()
    bad["version"] = 999
    with pytest.raises(ValueError, match="seam model version"):
        seam.SeamModel.from_json(bad)


@pytest.mark.parametrize("paper", [False, True])
def test_unzoned_context_never_overwrites_zoning_borders(work, paper):
    """Two overlapping sheets meet at x=6000800 (shared thick section boundary):
      - West sheet (`west`, LOWER priority p50=6.0) has thick zoning borders west of x=6000800
        and thin unzoned street lines east of x=6000800.
      - East sheet (`east`, HIGHER priority p50=2.0) has thin unzoned street lines west of
        x=6000800 and thick zoning borders east of x=6000800.
    Even though `east` ranks higher in `draw_order`, the learned seam model must snap the seam
    to x=6000800 so neither sheet's unzoned context overwrites the other's zoning borders."""
    from sfzmaps import seam

    w, p = config.WORK_DIR / "1960", config.DATA_DIR / "warp" / "1960"
    res = 4.0
    h, width = 200, 300   # 800 ft tall x 1200 ft wide per sheet
    # West sheet spans x=6000000..6001200 (section boundary at local col 200 -> x=6000800)
    # East sheet spans x=6000400..6001600 (section boundary at local col 100 -> x=6000800)
    # Overlap is x=6000400..6001200 (800 ft wide: 400 ft zoned west, 400 ft zoned east)

    def _make_sheet(zoned_left: bool, border_col: int, ink_rgb: tuple[int, int, int]):
        if paper:
            rgba = np.zeros((h, width, 4), np.uint8)
            rgba[..., :3] = (245, 240, 229)
            rgba[..., 3] = 255
        else:
            rgba = np.zeros((h, width, 4), np.uint8)

        def draw_ink(ys, xs):
            rgba[ys, xs, :3] = ink_rgb
            rgba[ys, xs, 3] = 255

        # Thin street grid everywhere (2 px = 8 ft wide, half-width 4 ft)
        for r in range(20, h - 10, 40):
            draw_ink(slice(r, r + 2), slice(10, width - 10))
        for c in range(20, width - 10, 40):
            draw_ink(slice(10, h - 10), slice(c, c + 2))
        # Shared thick section boundary at border_col (8 px = 32 ft wide, half-width 16 ft)
        draw_ink(slice(10, h - 10), slice(border_col - 4, border_col + 4))
        # Thick internal zoning borders ONLY on the sheet's zoned side (6 px = 24 ft wide)
        c0, c1 = (16, border_col - 10) if zoned_left else (border_col + 10, width - 16)
        for r in (45, 105, 155):
            draw_ink(slice(r, r + 6), slice(c0, c1))
        for c in range(c0 + 30, c1 - 10, 60):
            draw_ink(slice(25, h - 25), slice(c, c + 6))
        return rgba

    # Give west and east distinct dark ink colors (both clearly ink) so we can verify exact ownership
    west_rgb = (10, 20, 30)
    east_rgb = (30, 10, 20)
    rname = stitch.raster_name(paper)
    _write_rgba_tif(p / "west" / rname, 6_000_000, _make_sheet(True, 200, west_rgb), res_ft=res)
    _write_rgba_tif(p / "east" / rname, 6_000_400, _make_sheet(False, 100, east_rgb), res_ft=res)
    _score(w / "west", True, 6.0)
    _score(w / "east", True, 2.0)   # higher registration priority!

    # Install a fitted-shape SeamModel where thick strokes (>7 ft) are rewarded and shared thick strokes lower seam cost
    n_ch = 2 + len(seam.HW_BASIS_FT)
    w_u = [0.0] * n_ch
    for idx in (3, 4, 5, 6):
        w_u[idx] = 4.0
    w_s = [0.0, 0.0, 0.0, 0.0, 0.5, 2.5, 1.5]
    seam.save_model(seam.SeamModel(
        version=seam.SEAM_MODEL_VERSION, grid_ft=16.0,
        hw_basis_ft=seam.HW_BASIS_FT,
        w_unary=tuple(w_u), w_shared=tuple(w_s), lam_base=8.0, lam_min_ratio=0.02, metrics={},
    ))

    vrt = stitch.build_vrt("1960", paper=paper)
    # Check thick horizontal zoning border at r=48 (y = 2_100_000 - 48*4 = 2_099_808)
    # West side of overlap (x = 6_000_600): MUST come from `west` (lower priority, zoned here!)
    # East side of overlap (x = 6_001_000): MUST come from `east` (zoned here!)
    px_west = list(_px(vrt, 6_000_600, 2_100_000 - 48 * 4))
    px_east = list(_px(vrt, 6_001_000, 2_100_000 - 48 * 4))
    assert px_west[:3] == list(west_rgb) and px_west[3] == 255
    assert px_east[:3] == list(east_rgb) and px_east[3] == 255


def test_seam_model_change_invalidates_layer_inputs(layer):
    from sfzmaps import seam

    stitch_mod, scores, built, _ = layer
    out, _, rebuilt = stitch_mod.publish_layer("1948", scores)
    assert rebuilt
    assert stitch_mod.publish_layer("1948", scores)[2] is False
    # Writing/updating seam_model.json must trigger a rebuild
    n_ch = 2 + len(seam.HW_BASIS_FT)
    m = seam.SeamModel(
        version=seam.SEAM_MODEL_VERSION, grid_ft=16.0,
        hw_basis_ft=seam.HW_BASIS_FT,
        w_unary=tuple([0.0] * n_ch),
        w_shared=tuple([1.0] * n_ch),
        lam_base=8.0, lam_min_ratio=0.02, metrics={},
    )
    seam.save_model(m)
    assert stitch_mod.publish_layer("1948", scores)[2] is True
    assert stitch_mod.publish_layer("1948", scores)[2] is False


def test_seam_model_validation_rejects_bad_weights_and_bounds():
    from sfzmaps import seam

    n_ch = 2 + len(seam.HW_BASIS_FT)
    good = dict(
        version=seam.SEAM_MODEL_VERSION, grid_ft=16.0,
        hw_basis_ft=seam.HW_BASIS_FT,
        w_unary=tuple([0.0] * n_ch), w_shared=tuple([1.0] * n_ch),
        lam_base=8.0, lam_min_ratio=0.05, metrics={},
    )
    seam.SeamModel(**good)  # valid baseline
    for patch in (
        {"w_unary": (0.0,)},
        {"w_shared": (1.0,)},
        {"w_unary": tuple([float("nan")] + [0.0] * (n_ch - 1))},
        {"w_shared": tuple([float("inf")] + [0.0] * (n_ch - 1))},
        {"grid_ft": 0.0},
        {"lam_base": -1.0},
        {"lam_min_ratio": 1.5},
        {"lam_min_ratio": -0.1},
    ):
        with pytest.raises(ValueError):
            seam.SeamModel(**{**good, **patch})


def _mrf_energy(data, labels, w_u, w_s, lam_base, lam_min_ratio):
    """Exact Potts MRF energy matching `seam.run_mrf` for brute-force optimality verification."""
    oy, ox = data["oy"], data["ox"]
    scores_ov = np.tensordot(data["feats"], w_u, axes=([2], [0]))
    e = float(-scores_ov[labels[oy, ox], np.arange(len(oy))].sum())
    sb = np.maximum(np.tensordot(w_s, data["shared"], axes=([0], [0])), 0.0)
    lam_min = lam_base * lam_min_ratio
    w_h = lam_min + (lam_base - lam_min) * np.exp(-np.maximum(sb[:, :-1], sb[:, 1:]))
    w_v = lam_min + (lam_base - lam_min) * np.exp(-np.maximum(sb[:-1, :], sb[1:, :]))
    valid_h = (labels[:, :-1] >= 0) & (labels[:, 1:] >= 0) & (labels[:, :-1] != labels[:, 1:])
    valid_v = (labels[:-1, :] >= 0) & (labels[1:, :] >= 0) & (labels[:-1, :] != labels[1:, :])
    e += float(w_h[valid_h].sum() + w_v[valid_v].sum())
    return e


def test_run_mrf_all_keep_tied_and_exact_optimality():
    """Regression test for OR-Tools empty-sink-arcs bug (P0) and exact 2/3-label optimality."""
    from itertools import product

    from sfzmaps import seam

    h, w = 2, 3
    oy, ox = np.nonzero(np.ones((h, w), dtype=bool))
    n_ov = h * w

    def _make_data(k, feats, shared):
        cover = np.ones((k, h, w), dtype=bool)
        return {
            "series": "syn", "order": [f"s{i}" for i in range(k)],
            "H": h, "W": w, "cover": cover, "overlap": np.ones((h, w), dtype=bool),
            "oy": oy, "ox": ox, "cov_ov": np.ones((k, n_ov), dtype=bool),
            "feats": feats.astype(np.float32), "shared": shared.astype(np.float32),
        }

    # 1. All-keep case: sheet 0 beats sheet 1 by +5.0 everywhere (zero arcs into sink for alpha=1)
    feats = np.zeros((2, n_ov, 1), dtype=np.float32)
    feats[0, :, 0] = 5.0
    lbl = seam.run_mrf(_make_data(2, feats, np.zeros((1, h, w))), [1.0], [1.0], 2.0, 0.1)
    assert np.all(lbl == 0)

    # 2. All-tied case: zero unary difference must not flip initial labels gratuitously
    lbl_tie = seam.run_mrf(_make_data(2, np.zeros((2, n_ov, 1)), np.zeros((1, h, w))), [1.0], [1.0], 2.0, 0.1)
    assert np.all(lbl_tie == 1)  # initialized to highest draw_order (1) and stays 1

    # 3. Brute-force exact global optimum on 10 random 2-sheet problems
    rng = np.random.default_rng(42)
    for _ in range(10):
        f2 = rng.normal(0.0, 2.0, size=(2, n_ov, 2)).astype(np.float32)
        sh = rng.uniform(0.0, 2.0, size=(1, h, w)).astype(np.float32)
        w_u, w_s = np.array([1.0, -0.5], dtype=np.float32), np.array([1.2], dtype=np.float32)
        d2 = _make_data(2, f2, sh)
        got = seam.run_mrf(d2, w_u, w_s, 3.0, 0.05)
        e_got = _mrf_energy(d2, got, w_u, w_s, 3.0, 0.05)
        best_e = min(
            _mrf_energy(d2, np.array(comb, dtype=np.int32).reshape(h, w), w_u, w_s, 3.0, 0.05)
            for comb in product((0, 1), repeat=n_ov)
        )
        assert e_got <= best_e + 1e-2

    # 4. Zero strictly improving alpha-expansion moves on 8 random 3-sheet problems
    for _ in range(8):
        f3 = rng.normal(0.0, 2.0, size=(3, n_ov, 2)).astype(np.float32)
        sh = rng.uniform(0.0, 2.0, size=(1, h, w)).astype(np.float32)
        w_u, w_s = np.array([1.0, 0.7], dtype=np.float32), np.array([1.0], dtype=np.float32)
        d3 = _make_data(3, f3, sh)
        got = seam.run_mrf(d3, w_u, w_s, 2.5, 0.1)
        e_got = _mrf_energy(d3, got, w_u, w_s, 2.5, 0.1)
        for alpha in range(3):
            for mask in product((False, True), repeat=n_ov):
                cand = got.copy()
                cand.reshape(-1)[list(mask)] = alpha
                assert _mrf_energy(d3, cand, w_u, w_s, 2.5, 0.1) >= e_got - 1e-2


def test_fit_unary_regularization_and_fit_shared_boundary():
    """Verify `_fit_unary` applies L2 properly (not divided by sample count) and `_fit_shared_boundary`
    assigns non-negative weight to the true seam-edge channel."""
    from sfzmaps import seam

    rng = np.random.default_rng(7)
    n_ov = 400
    f = rng.normal(0.0, 1.0, size=(2, n_ov, 3)).astype(np.float32)
    gt = (f[1, :, 0] > f[0, :, 0]).astype(np.int32)
    data_b = {
        "feats": f,
        "cov_ov": np.ones((2, n_ov), dtype=bool),
        "order": ["a", "b"],
        "oy": np.arange(n_ov),
        "ox": np.zeros(n_ov, dtype=np.int64),
    }
    w_weak, _ = seam._fit_unary(data_b, gt, np.ones(n_ov, dtype=bool), l2=1e-3)
    w_strong, _ = seam._fit_unary(data_b, gt, np.ones(n_ov, dtype=bool), l2=1.0)
    assert w_weak[0] > 1.0 and abs(w_weak[1]) < 0.5
    # With proper L2 scaling, l2=1.0 must shrink ||w|| by >3x relative to l2=1e-3
    assert np.linalg.norm(w_strong) < np.linalg.norm(w_weak) / 3.0

    # Shared boundary: channel 1 is high on seam edges, channel 0 is noise
    h, w = 20, 20
    gt_grid = np.zeros((h, w), dtype=np.int32)
    gt_grid[:, 10:] = 1
    shared = np.zeros((2, h, w), dtype=np.float32)
    shared[0] = rng.uniform(0.0, 0.2, size=(h, w))
    shared[1, :, 9:11] = 1.0
    w_s = seam._fit_shared_boundary({"shared": shared}, gt_grid, np.ones((h, w), dtype=bool))
    assert np.all(w_s >= 0.0) and w_s[1] > w_s[0] + 0.5


def test_paper_uses_sibling_ink_for_identical_seams(work):
    """When both `warped.tif` and `warped_paper.tif` exist, ink and paper layers solve on the
    exact same ink signal (disjoint, identical polygons) and `layer_inputs` hashes sibling `warped.tif`."""
    from sfzmaps import seam
    from sfzmaps.score import SheetScore

    p = config.DATA_DIR / "warp" / "1960"
    res = 4.0
    h, width = 120, 200
    for sid, x0, zoned_left in (("west", 6_000_000, True), ("east", 6_000_250, False)):
        ink = np.zeros((h, width, 4), np.uint8)
        c0, c1 = (10, 90) if zoned_left else (110, 190)
        ink[20:100, c0:c1, :3] = 20
        ink[20:100, c0:c1, 3] = 255
        _write_rgba_tif(p / sid / "warped.tif", x0, ink, res_ft=res)
        # Paper raster with cream tint + slightly anti-aliased gray (would diverge under color Otsu)
        pap = np.zeros((h, width, 4), np.uint8)
        pap[..., :3] = (245, 240, 229)
        pap[..., 3] = 255
        pap[20:100, c0:c1, :3] = 175
        _write_rgba_tif(p / sid / "warped_paper.tif", x0, pap, res_ft=res)

    n_ch = 2 + len(seam.HW_BASIS_FT)
    w_u = [0.0] * n_ch
    for idx in (3, 4, 5, 6):
        w_u[idx] = 4.0
    model = seam.SeamModel(
        version=seam.SEAM_MODEL_VERSION, grid_ft=16.0,
        hw_basis_ft=seam.HW_BASIS_FT,
        w_unary=tuple(w_u), w_shared=tuple([1.0] * n_ch),
        lam_base=4.0, lam_min_ratio=0.05, metrics={},
    )
    scores = {
        "west": SheetScore(10, 1.0, 6.0, 8.0, 9.0, 0, 0, True, None, 6.0, 8.0, 10),
        "east": SheetScore(10, 1.0, 2.0, 4.0, 5.0, 0, 0, True, None, 2.0, 4.0, 10),
    }
    fps_ink = {s: stitch.footprint("1960", s, False, root=p.parent) for s in ("west", "east")}
    fps_pap = {s: stitch.footprint("1960", s, True, root=p.parent) for s in ("west", "east")}
    own_ink = seam.solve_owned_regions("1960", ["west", "east"], fps_ink, False, model=model)
    own_pap = seam.solve_owned_regions("1960", ["west", "east"], fps_pap, True, model=model)
    assert own_ink["west"].intersection(own_ink["east"]).area < 1e-3
    assert own_ink["west"].symmetric_difference(own_pap["west"]).area < 1e-3
    assert own_ink["east"].symmetric_difference(own_pap["east"]).area < 1e-3

    fp = stitch.layer_inputs("1960", scores, True, {})
    assert "warp/1960/west/warped.tif" in fp["files"]


def test_spawn_run_tool_dispatches_to_real_posix_spawn(tmp_path, monkeypatch):
    """`spawn.run_tool`, `tiles._run`, and `reviewpage.ensure_blocks` must actually dispatch through
    Python's `os.posix_spawn` (never `_fork_exec`), raise `FileNotFoundError` on missing binaries
    without forking, honour `env['PATH']`, and reject fork-forcing kwargs."""
    import os
    import shutil
    import subprocess

    from sfzmaps import reviewpage, spawn, tiles

    if not getattr(subprocess, "_USE_POSIX_SPAWN", False):
        pytest.skip("platform does not use os.posix_spawn")

    real_spawn = os.posix_spawn
    spawn_calls: list[tuple[str, list[str]]] = []

    def spy_spawn(path, argv, *args, **kwargs):
        spawn_calls.append((path, list(argv)))
        return real_spawn(path, argv, *args, **kwargs)

    monkeypatch.setattr(os, "posix_spawn", spy_spawn)

    # 1. Direct spawn.run_tool call
    res = spawn.run_tool(["sh", "-c", "printf ok"], check=True, capture_output=True, text=True)
    assert res.stdout == "ok"
    assert len(spawn_calls) == 1 and os.path.dirname(spawn_calls[0][0])

    # 2. tiles._run uses os.posix_spawn
    tiles._run(["sh", "-c", "true"])
    assert len(spawn_calls) == 2

    # 3. Missing tool raises FileNotFoundError before touching subprocess / fork_exec
    with pytest.raises(FileNotFoundError):
        spawn.run_tool(["sfzmaps-nonexistent-binary-xyz"])
    assert len(spawn_calls) == 2

    # 4. env['PATH'] is searched when resolving bare tool names
    custom_bin = tmp_path / "bin"
    custom_bin.mkdir()
    fake_tool = custom_bin / "sfz-custom-tool"
    fake_tool.write_text("#!/bin/sh\necho custom-ok\n")
    fake_tool.chmod(0o755)
    r_env = spawn.run_tool(["sfz-custom-tool"], env={"PATH": str(custom_bin)}, capture_output=True, text=True, check=True)
    assert r_env.stdout.strip() == "custom-ok"
    assert spawn_calls[-1][0] == str(fake_tool)

    # 5. Fork-forcing kwargs are rejected
    for bad in ({"close_fds": True}, {"cwd": str(tmp_path)}, {"shell": True}, {"start_new_session": True}):
        with pytest.raises(ValueError):
            spawn.run_tool(["sh", "-c", "true"], **bad)

    # 6. reviewpage.ensure_blocks dispatches ogr2ogr through os.posix_spawn
    import geopandas as gpd
    from shapely.geometry import box

    monkeypatch.setattr(config, "REF_DIR", tmp_path / "ref")
    monkeypatch.setattr(config, "OUT_DIR", tmp_path / "out")
    config.REF_DIR.mkdir()
    gpd.GeoDataFrame(
        {"blklot": ["1000001"], "block_num": ["1000"], "active": [True]},
        geometry=[box(6_000_000, 2_100_000, 6_000_100, 2_100_100)],
        crs="EPSG:2227",
    ).to_parquet(config.REF_DIR / "parcels.parquet")
    fake_ogr = custom_bin / "ogr2ogr"
    fake_ogr.write_text("#!/bin/sh\n# argv: -f PMTiles <out> ...\ntouch \"$3\"\n")
    fake_ogr.chmod(0o755)
    monkeypatch.setattr(shutil, "which", lambda name, path=None: str(fake_ogr) if name == "ogr2ogr" else None)
    before = len(spawn_calls)
    out = reviewpage.ensure_blocks()
    assert out is not None and out.exists()
    assert len(spawn_calls) == before + 1 and spawn_calls[-1][0] == str(fake_ogr)


def test_write_cutline_geojson_parses_in_gdal_for_polygon_with_hole_and_multipolygon(tmp_path):
    """`_write_cutline` must emit valid EPSG:2227 GeoJSON accepted by GDAL for polygons with holes
    and multipolygons, without importing/invoking geopandas."""
    import shutil

    from shapely.geometry import MultiPolygon, Polygon, box

    from sfzmaps import spawn

    poly_with_hole = Polygon(
        [(6_000_000, 2_100_000), (6_000_200, 2_100_000), (6_000_200, 2_100_200), (6_000_000, 2_100_200)],
        holes=[[(6_000_050, 2_100_050), (6_000_150, 2_100_050), (6_000_150, 2_100_150), (6_000_050, 2_100_150)]],
    )
    multi = MultiPolygon([poly_with_hole, box(6_000_300, 2_100_000, 6_000_400, 2_100_100)])

    for name, geom, expected_type in (
        ("hole.geojson", poly_with_hole, "Polygon"),
        ("multi.geojson", multi, "MultiPolygon"),
    ):
        cl = tmp_path / name
        stitch._write_cutline(cl, geom)
        doc = json.loads(cl.read_text())
        assert doc["crs"]["properties"]["name"] == "urn:ogc:def:crs:EPSG::2227"
        assert len(doc["features"]) == 1 and doc["features"][0]["geometry"]["type"] == expected_type
        if shutil.which("ogrinfo"):
            info = spawn.run_tool(["ogrinfo", "-so", "-al", str(cl)], check=True, capture_output=True, text=True).stdout
            assert "2227" in info
            assert "Feature Count: 1" in info
