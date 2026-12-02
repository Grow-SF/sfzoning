import json
import math
import shutil
import subprocess
from pathlib import Path

import pytest
import rasterio
from shapely.geometry import box, mapping

from sfzmaps import config, manifest, stitch
from sfzmaps.place import switch
from test_stitch import _score, _tif


def test_the_placed_series_are_the_switched_ones_and_the_training_series(monkeypatch):
    from sfzmaps.place import reference
    assert switch.TRAINING_SERIES == reference.TRAINING_SERIES
    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921"}))
    assert switch.placed_series() == ("1921", "2000-digital-zoning")
    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1948", "1921"}))
    assert switch.placed_series() == ("1921", "1948", "2000-digital-zoning")


def test_the_series_that_sets_the_wholes_resolution_is_switched():
    assert switch.WHOLE_FT_SERIES in switch.SWITCHED


def test_a_switched_series_sheets_are_in_data_warp_and_the_others_in_data_work(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "data" / "work")
    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921"}))
    assert switch.sheet_folder("1921", "a") == tmp_path / "data" / "warp" / "1921" / "a"
    assert switch.sheet_folder("1948", "c") == tmp_path / "data" / "work" / "1948" / "c"
    monkeypatch.setattr(switch, "SWITCHED", frozenset())
    assert switch.placement_root("1921") == tmp_path / "data" / "work"


# --- the tile layer and the manifest of a switched series (design §8, §20 test 10) -------------------------------
# A synthetic tree: 1921 (switched) has its old placement in data/work/1921/{a,b,dup} and the stitch's in
# data/warp/1921/{a,b}; its duplicate scan `dup` has a data/work folder only.  1948 (unswitched) has data/work/1948/c,
# and a decoy data/warp/1948/c (where the per-sheet warp writes its own files) that its tile layer must never read.
# Positions and ink values only tell the two placements apart: each copy of a sheet lies elsewhere and is inked
# differently, so a pixel or a bound says which file was read.  The paper colour and resolution are those recorded by
# the first pipeline-made 1921 placement's paper footprint (data/place/stitch-pipeline/first/warp/1921/
# 20180102094142210/warped_paper.footprint.geojson: paper_rgb [245, 240, 229], res_ft 4.6416); the old placement's
# copies carry another colour, so the paper backing says whose footprints it read.

X0, Y0 = 6_000_000, 2_100_000      # test_stitch._tif's rasters: 20 x 20 px of 2 ft from (x0, Y0) down
NEW_RGB, NEW_RES = [245, 240, 229], 4.641600499864395
OLD_RGB, OLD_RES = [200, 200, 200], 2.0


def _footprint(path: Path, x0: float, rgb=None, res=None) -> None:
    """A footprint 4 ft inside the raster (so a read footprint is told from the raster's bounds), as warp.warp_sheet
    writes it: one feature, with the paper colour and resolution on a paper footprint."""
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
    monkeypatch.setattr(switch, "SWITCHED", frozenset({"1921"}))
    work, warp = data / "work", data / "warp"
    config.INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.INPUTS_DIR / "page_kinds.csv").write_text(
        "series,sheet,kind,map_type\n" + "".join(f"{s},{p},map,zoning\n" for s, p in (
            ("1921", "a"), ("1921", "b"), ("1921", "dup"), ("1948", "c"))))
    # data/work: the old placement; dup has the best score, so it would be on top were it drawn
    for sid, x0, p50 in (("a", X0, 4.0), ("b", X0 + 20, 3.0), ("dup", X0 + 10, 2.0)):
        _sheet(work / "1921" / sid, x0, 10, OLD_RGB, OLD_RES)
        _score(work / "1921" / sid, True, p50)
    # data/warp: the stitch's placement, 1000 ft east; a and b overlap by 20 ft
    _sheet(warp / "1921" / "a", X0 + 1000, 200, NEW_RGB, NEW_RES)
    _sheet(warp / "1921" / "b", X0 + 1020, 220, NEW_RGB, NEW_RES)
    _sheet(work / "1948" / "c", X0 + 3000, 50, OLD_RGB, OLD_RES)
    _score(work / "1948" / "c", True, 3.0)
    _sheet(warp / "1948" / "c", X0 + 5000, 99, NEW_RGB, NEW_RES)     # the decoy
    return data


def scores_of(series):
    return stitch.load_scores(series)


def _listed(vrt: Path) -> list[str]:
    """The VRT's sources as build_vrt listed them (bottom first), relative to the data folder."""
    return [Path(p).relative_to(config.DATA_DIR).as_posix() for p in vrt.with_suffix(".txt").read_text().split()]


def _px(vrt: Path, x: float) -> list[int]:
    with rasterio.open(vrt) as ds:
        r, c = ds.index(x, Y0 - 20)
        return list(ds.read(window=((r, r + 1), (c, c + 1)))[:, 0, 0])


def test_a_switched_series_is_placed_from_data_warp_and_the_others_from_data_work(tmp_tree):      # §20 test 10
    root = switch.placement_root("1921")
    assert root == tmp_tree / "warp"
    assert stitch.draw_order("1921", scores_of("1921"), root=root) == ["a", "b"]
    assert stitch.footprint("1921", "a", root=root).bounds == (X0 + 1004, Y0 - 36, X0 + 1036, Y0 - 4)
    # the ink layer: b (the better score) on top, a cut where b covers it, both from data/warp
    vrt = stitch.build_vrt("1921")
    assert _listed(vrt) == ["out/1921/cut/a.tif", "warp/1921/b/warped.tif"]
    assert _px(vrt, X0 + 1010) == [200, 200, 200, 255] and _px(vrt, X0 + 1030) == [220, 220, 220, 255]
    # the paper layer: the backing from data/warp's paper footprints (their colour), each sheet's whole paper, then
    # its content cut
    vrt = stitch.build_vrt("1921", paper=True)
    assert _listed(vrt) == ["out/1921/cut-paper/_backing.tif", "warp/1921/a/warped_paper.tif",
                            "warp/1921/b/warped_paper.tif", "out/1921/cut-paper/a.tif", "out/1921/cut-paper/b.tif"]
    with rasterio.open(tmp_tree / "out" / "1921" / "cut-paper" / "_backing.tif") as ds:
        assert list(ds.read()[:, ds.height // 2, ds.width // 2]) == [*NEW_RGB, 255]
    # an unswitched series reads data/work only, never the per-sheet warp's data/warp/1948
    assert _listed(stitch.build_vrt("1948")) == ["work/1948/c/warped.tif"]
    assert _listed(stitch.build_vrt("1948", paper=True)) == [
        "out/1948/cut-paper/_backing.tif", "work/1948/c/warped_paper.tif", "out/1948/cut-paper/c.tif"]
    # the district readers keep the old placement (design §8, Question 1 (a)): their draw order and footprints are
    # data/work's, the duplicate included
    from sfzmaps.districts import sampling
    assert sampling.sheet_order("1921") == ["dup", "b", "a"]
    parcel = box(X0 + 5, Y0 - 30, X0 + 15, Y0 - 20)      # inside a's old footprint, nowhere near its new one
    import geopandas as gpd
    parcels = gpd.GeoDataFrame({"blklot": ["p"]}, geometry=[parcel], crs=config.WORK_CRS)
    assert list(sampling.assign_sheets(parcels, "1921")) == ["a"]


def test_layer_inputs_key_a_switched_series_without_raising_and_leave_the_others_unchanged(tmp_tree):
    for paper, name, fp_name in ((False, "warped.tif", "warped.footprint.geojson"),
                                 (True, "warped_paper.tif", "warped_paper.footprint.geojson")):
        fp = stitch.layer_inputs("1921", scores_of("1921"), paper, {})
        want = {f"warp/1921/{s}/{f}" for s in ("a", "b") for f in (name, fp_name)}
        assert fp["order"] == ["a", "b"] and set(fp["files"]) == want
        # keyed under data/, so none can take the hash of the old placement's file of the same sheet
        assert not set(fp["files"]) & {f"1921/{s}/{f}" for s in ("a", "b") for f in (name, fp_name)}
        fp = stitch.layer_inputs("1948", scores_of("1948"), paper, {})
        assert set(fp["files"]) == {f"1948/c/{name}", f"1948/c/{fp_name}"}


def test_a_switched_series_duplicate_is_left_out_of_the_layers_and_the_manifest(tmp_tree):
    root = switch.placement_root("1921")
    assert "dup" not in stitch.draw_order("1921", scores_of("1921"), root=root)
    assert "dup" not in stitch.draw_order("1921", scores_of("1921"), paper=True, root=root)
    assert "dup" not in stitch.layer_inputs("1921", scores_of("1921"), False, {})["order"]
    stitch.build_vrt("1921")
    stitch.build_vrt("1921", paper=True)
    sheets = json.loads(manifest.write("1921", scores_of("1921")).read_text())["sheets"]
    by = {s["sheet_id"]: s for s in sheets}
    assert set(by) == {"a", "b"}          # dup was never placed: not listed
    # a placed sheet's bounds are its data/warp raster's, not the old placement's
    assert by["a"]["bounds_wgs84"] == manifest.bounds_wgs84(tmp_tree / "warp" / "1921" / "a" / "warped.tif")
    assert by["a"]["bounds_wgs84"] != manifest.bounds_wgs84(tmp_tree / "work" / "1921" / "a" / "warped.tif")
    # an unswitched series' bounds stay data/work's
    c = json.loads(manifest.write("1948", scores_of("1948")).read_text())["sheets"][0]
    assert c["bounds_wgs84"] == manifest.bounds_wgs84(tmp_tree / "work" / "1948" / "c" / "warped.tif")


# --- an unswitched series reads what it read before (the tile layer's code as it was before the switch) ----------
# Frozen copies of stitch.py's tile-layer functions as committed before the switch (1f27533, unchanged up to 089ff13),
# with only `stitch.` added to the module names they use.  For an unswitched series, today's functions must list the
# same rasters in the same order, cut them the same, and give the same layer fingerprint, keys, values and order, as
# these (the old hash cache of file times is gone from the stamp; the fingerprint is unchanged).

def _old_draw_order(series, scores, paper=False):
    def key(sid):
        sc = scores[sid]
        top = manifest.status_of(series, sid, sc) != "needs_review"
        p50 = sc.holdout_p50_ft
        return (top, -(p50 if math.isfinite(p50) else math.inf), sid)

    have = [s for s in scores if (config.WORK_DIR / series / s / stitch.raster_name(paper)).exists()]
    return sorted(have, key=key)


def _old_footprint(series, sheet_id, paper=False):
    from shapely.geometry import shape

    d = config.WORK_DIR / series / sheet_id
    fp = d / stitch.raster_name(paper).replace(".tif", ".footprint.geojson")
    try:
        feats = json.loads(fp.read_text())["features"]
        from shapely.ops import unary_union
        g = unary_union([shape(f["geometry"]) for f in feats])
        if not g.is_empty:
            return g
    except (OSError, ValueError, KeyError):
        pass
    with rasterio.open(d / stitch.raster_name(paper)) as ds:
        return box(*ds.bounds)


def _old_cut(series, sheet_id, geom, out, paper=False):
    import geopandas as gpd

    src = config.WORK_DIR / series / sheet_id / stitch.raster_name(paper)
    cl = out.with_suffix(".cutline.geojson")
    gpd.GeoDataFrame(geometry=[geom], crs=config.WORK_CRS).to_file(cl, driver="GeoJSON")
    with rasterio.open(src) as ds:
        b, res = ds.bounds, ds.res
    subprocess.run(["gdalwarp", "-overwrite", "-q", "-r", "near", "-te", str(b.left), str(b.bottom), str(b.right), str(b.top),
                    "-tr", repr(res[0]), repr(res[1]), "-cutline", str(cl), "-multi", "-wo", "NUM_THREADS=ALL_CPUS",
                    "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", "-co", "BIGTIFF=IF_SAFER",
                    str(src), str(out)], check=True, capture_output=True)
    cl.unlink(missing_ok=True)


def _old_cut_sources(series, order, paper=False):
    from shapely.ops import unary_union

    cutdir = config.OUT_DIR / series / ("cut-paper" if paper else "cut")
    shutil.rmtree(cutdir, ignore_errors=True)
    fps = {s: _old_footprint(series, s, paper) for s in order}
    out = []
    for i, sid in enumerate(order):
        above = unary_union([fps[o] for o in order[i + 1:]]) if i + 1 < len(order) else None
        src = config.WORK_DIR / series / sid / stitch.raster_name(paper)
        if not paper and (above is None or not fps[sid].intersects(above)):
            out.append(src)
            continue
        if paper:
            geom = stitch.polygonal(fps[sid] if above is None else
                                    fps[sid].difference(above.buffer(-stitch.PAPER_OVERLAP_FT)))
        else:
            geom = stitch.polygonal(fps[sid].difference(above))
        if geom.is_empty or geom.area < 1.0:
            continue
        cutdir.mkdir(parents=True, exist_ok=True)
        _old_cut(series, sid, geom, cutdir / f"{sid}.tif", paper)
        out.append(cutdir / f"{sid}.tif")
    return out


def _old_paper_backing(series, order):
    import statistics

    import geopandas as gpd
    from rasterio.enums import ColorInterp
    from shapely.ops import unary_union

    fps, colours, res = [], [], []
    for sid in order:
        fps.append(_old_footprint(series, sid, True))
        try:
            props = json.loads((config.WORK_DIR / series / sid / "warped_paper.footprint.geojson").read_text())["features"][0]["properties"]
            colours.append(props["paper_rgb"])
            res.append(float(props["res_ft"]))
        except (OSError, ValueError, KeyError, IndexError):
            pass
    if not fps or not res:
        return None
    r = statistics.median(res)
    gap = stitch.PAPER_BACKING_GAP_PX * r
    geom = stitch.polygonal(unary_union(fps).buffer(gap, join_style="mitre").buffer(-gap, join_style="mitre"))
    if geom.is_empty:
        return None
    rgb = [int(statistics.median(c[i] for c in colours)) for i in range(3)] if colours else [255, 255, 255]
    out = config.OUT_DIR / series / "cut-paper" / "_backing.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    cl = out.with_suffix(".geojson")
    gpd.GeoDataFrame(geometry=[geom], crs=config.WORK_CRS).to_file(cl, driver="GeoJSON")
    b = geom.bounds
    subprocess.run(["gdal_rasterize", "-q", *sum((["-burn", str(v)] for v in [*rgb, 255]), []), "-ot", "Byte",
                    "-init", "0", "-a_srs", config.WORK_CRS, "-tr", repr(r), repr(r), "-te", *map(str, b),
                    "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES", "-co", "BIGTIFF=IF_SAFER", str(cl), str(out)],
                   check=True, capture_output=True)
    cl.unlink(missing_ok=True)
    with rasterio.open(out, "r+") as ds:
        ds.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
        ds.nodata = None
    return out


def _old_build_vrt_list(series, scores, paper=False):
    """The old build_vrt up to its source list (the rest, gdalbuildvrt over the list, is unchanged)."""
    order = stitch.layer_sheets(series, _old_draw_order(series, scores, paper))
    srcs = _old_cut_sources(series, order, paper)
    if paper:
        backing = _old_paper_backing(series, order)
        whole = [config.WORK_DIR / series / s / stitch.raster_name(True) for s in order]
        srcs = ([backing] if backing else []) + whole + srcs
    return "\n".join(str(p) for p in srcs) + "\n"


def _old_layer_inputs(series, scores, paper, params, known=None):
    from sfzmaps import tiles

    known = known or {}
    cache = {}

    def sha(p):
        st = p.stat()
        rel = p.relative_to(config.WORK_DIR).as_posix()
        k = known.get(rel)
        h = k[2] if k and k[0] == st.st_size and k[1] == st.st_mtime_ns else stitch._sha256(p)
        cache[rel] = [st.st_size, st.st_mtime_ns, h]
        return h

    order = stitch.layer_sheets(series, _old_draw_order(series, scores, paper))
    files = {}
    for sid in order:
        d = config.WORK_DIR / series / sid
        raster = d / stitch.raster_name(paper)
        for p in (raster, raster.with_name(raster.name.replace(".tif", ".footprint.geojson"))):
            if p.exists():
                files[p.relative_to(config.WORK_DIR).as_posix()] = sha(p)
    code = {Path(f).name: stitch._sha256(Path(f)) for f in (stitch.__file__, tiles.__file__)}
    return {"order": order, "files": files, "code": code, "params": params}, cache


def _cut_bytes(series, paper):
    d = config.OUT_DIR / series / ("cut-paper" if paper else "cut")
    return {p.name: p.read_bytes() for p in sorted(d.glob("*.tif"))}


def test_an_unswitched_series_reads_the_files_it_read_before_in_the_same_order(tmp_tree):
    # three overlapping 1948 sheets (so the ink layer cuts), one without a footprint (the raster's bounds) and one
    # without a paper footprint (no colour), beside the decoy data/warp/1948 the per-sheet warp writes
    w = tmp_tree / "work" / "1948"
    for sid, x0, p50 in (("d", X0 + 3010, 5.0), ("e", X0 + 3030, 2.5)):
        _sheet(w / sid, x0, 60, OLD_RGB, OLD_RES)
        _score(w / sid, True, p50)
    (w / "d" / "warped.footprint.geojson").unlink()
    (w / "e" / "warped_paper.footprint.geojson").unlink()
    scores = scores_of("1948")
    for paper in (False, True):
        params = {"paper": paper}
        old_fp, _ = _old_layer_inputs("1948", scores, paper, params)
        fp = stitch.layer_inputs("1948", scores, paper, params)
        assert list(fp["files"].items()) == list(old_fp["files"].items())          # the same files, keys, order
        assert fp == old_fp
        old_list = _old_build_vrt_list("1948", scores, paper)
        old_cuts = _cut_bytes("1948", paper)
        vrt = stitch.build_vrt("1948", scores, paper=paper)
        assert vrt.with_suffix(".txt").read_text() == old_list
        assert _cut_bytes("1948", paper) == old_cuts and old_cuts
        assert not any("/warp/" in line for line in old_list.split())
