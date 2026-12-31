"""Stitch a series' warped sheets into one VRT (learned content-aware seam cutting).

Paper is transparent, so overlapping sheets would show both sheets' ink.  Many historic map books
(1960–1975 zoning and 1972–2000 height maps) also draw 2–10 blocks of unzoned surrounding street
context outside each sheet's thick section boundary; resolving overlaps by registration score alone
lets a higher-ranked sheet's unzoned context overwrite a neighbour's zoning borders and codes.

When sheets overlap, `sfzmaps.seam.solve_owned_regions` resolves ownership using the learned
pairwise conditional-logit + Potts MRF model (`data/stitch/seam_model.json`, trained by stage
`seam-model` with zero hand labels and zero magic weights), falling back to `draw_order` priority
when no fitted model exists.  Each sheet is then clipped with `gdalwarp -cutline` (nearest
neighbour, no resampling) into OUT_DIR/<series>/cut[-paper]/<sheet>.tif, preserving exact vector
footprints outside overlaps and tucking lower-drawn sheets `PAPER_OVERLAP_FT` under higher-drawn
opaque paper in paper mode so no hairline seam cracks appear.

Placed sheets live under `data/warp/<series>/<sheet>/` (written by `sfzmaps place series`, stage
`warp-<series>`).  The layer (`build_vrt`, `cut_sources`, `paper_backing`, `layer_inputs`, and so
`publish_layer`) reads their rasters and footprints there.  The sheets' scores and page records
stay data/work's (`load_scores`, `layer_sheets`).  `draw_order` and `footprint` take the placement
as a required `root`: the layer passes `data/warp`, and the district readers (`districts.sampling`,
`districts.check`) pass `data/work`, the placement their readings were made through.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import math
import os
import re
import shutil
import subprocess

from pathlib import Path

from sfzmaps import config, inputs, manifest
from sfzmaps.score import SheetScore, load_score

STAGE_THREADS_ENV = "SFZMAPS_STAGE_THREADS"
_SEAM_CACHE: contextvars.ContextVar[dict | None] = contextvars.ContextVar("sfzmaps_seam_cache", default=None)


def stage_threads(default_cap: int = 8) -> int:
    """CPU thread budget for this publish/stitch stage.

    Honors `SFZMAPS_STAGE_THREADS` (set by `sfzmaps build` when running stages concurrently so
    multiple `publish-*` workers don't oversubscribe cores or spike RSS); standalone invocations
    default to `min(default_cap, os.cpu_count())`."""
    raw = os.environ.get(STAGE_THREADS_ENV)
    if raw:
        try:
            n = int(raw)
            if n >= 1:
                return n
        except ValueError:
            pass
    return max(1, min(default_cap, os.cpu_count() or 4))


@contextlib.contextmanager
def seam_cache():
    """Share `seam.solve_owned_regions` results across ink and paper layers of the same publish call."""
    token = _SEAM_CACHE.set({})
    try:
        yield
    finally:
        _SEAM_CACHE.reset(token)


def _warp_root(series: str) -> Path:
    from sfzmaps.districts.series import SERIES

    return config.DATA_DIR / "warp" if series in SERIES else config.WORK_DIR


def _sheet_folder(series: str, sheet_id: str) -> Path:
    return _warp_root(series) / series / sheet_id


def _score_from_coupled(path: Path) -> SheetScore | None:
    """Build a `SheetScore` from coupled-warp `data/warp/<S>/<sh>/scores.json`."""
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    sh = d.get("sheet") if isinstance(d, dict) else None
    if not isinstance(sh, dict):
        return None
    med = sh.get("world_med_ft")
    if med is None:
        return None
    med_f = float(med)
    p90 = sh.get("world_p90_ft")
    p90_f = float(p90) if p90 is not None else med_f
    n_ties = int(sh.get("n_world_ties") or 0)
    return SheetScore(
        n_scored=n_ties, insample_frac_within=1.0, insample_p50_ft=med_f,
        insample_p95_ft=p90_f, insample_max_ft=p90_f, n_real_change=0,
        n_no_equivalent=0, passed=True, reason=None,
        holdout_p50_ft=med_f, holdout_p95_ft=p90_f, n_holdout=n_ties,
    )


def load_scores(series: str) -> dict[str, SheetScore]:
    """Per-sheet registration scores: prefer `data/work/<S>/<sh>/score.json` when present,
    otherwise read coupled-warp metrics from `data/warp/<S>/<sh>/scores.json`."""
    scores: dict[str, SheetScore] = {}
    work_base = config.WORK_DIR / series
    warp_base = _warp_root(series) / series
    sheet_ids: set[str] = set()
    for base in (work_base, warp_base):
        if base.exists():
            sheet_ids.update(p.name for p in base.iterdir() if p.is_dir())
    for sid in sorted(sheet_ids):
        sj = work_base / sid / "score.json"
        if sj.is_file():
            try:
                scores[sid] = load_score(json.loads(sj.read_text()))
                continue
            except (OSError, ValueError, KeyError):
                pass
        coupled = _score_from_coupled(warp_base / sid / "scores.json")
        scores[sid] = coupled if coupled is not None else SheetScore.empty("no_score")
    return scores


# Paper mode: a lower sheet runs this far under the sheet above it, so footprint tracing
# error (traced at most FOOTPRINT_MAX_PX wide, ~25 ft per step) never opens a gap between them.
PAPER_OVERLAP_FT = 25.0
# Paper mode: plain paper drawn under every sheet, filling narrow gaps between abutting sheets
# where the frame cut trims each side of a shared border.  It is underneath, so it never covers
# a sheet's ink.
PAPER_BACKING_GAP_PX = 70
# The zoom levels a published layer is tiled at (display: which zoom levels the site is served; they set the tiles'
# bytes, never a sheet's placement).  The defaults of `publish_layer`, `reviewpage.publish_series` and the CLI's
# `tiles`, `paper` and `run` (their values as they were typed there before they were named here).
MIN_ZOOM = 11
MAX_ZOOM = 18


def raster_name(paper: bool) -> str:
    """Per-sheet warp to stitch: the transparent-paper warp, or the paper one (warp.make_rgba)."""
    return "warped_paper.tif" if paper else "warped.tif"


def draw_order(series: str, scores: dict[str, SheetScore], paper: bool = False, *, root: Path) -> list[str]:
    """Sheet ids with a warped.tif, bottom first: needs_review under passing/reviewed sheets,
    and within a class the larger holdout_p50_ft first (so the best ends up on top).  root: the
    folder holding <series>/<sheet>/ whose rasters are looked for (the placement read: data/warp
    for the map layers, or data/work for the district readers)."""
    def key(sid: str):
        sc = scores[sid]
        top = manifest.status_of(series, sid, sc) != "needs_review"
        p50 = sc.holdout_p50_ft
        return (top, -(p50 if math.isfinite(p50) else math.inf), sid)

    have = [s for s in scores if (root / series / s / raster_name(paper)).exists()]
    return sorted(have, key=key)


def footprint(series: str, sheet_id: str, paper: bool = False, *, root: Path):
    """Shapely footprint (EPSG:2227) of a sheet's warped.tif (or warped_paper.tif) in
    root/<series>/<sheet> (the placement read, as for `draw_order`)."""
    from shapely.geometry import box, shape

    d = root / series / sheet_id
    fp = d / raster_name(paper).replace(".tif", ".footprint.geojson")
    try:
        feats = json.loads(fp.read_text())["features"]
        from shapely.ops import unary_union
        return unary_union([shape(f["geometry"]) for f in feats])
    except (OSError, ValueError, KeyError):
        pass
    import rasterio
    with rasterio.open(d / raster_name(paper)) as ds:
        return box(*ds.bounds)


def polygonal(geom):
    """Only the polygon parts of geom (a difference can return a GeometryCollection with
    slivers as lines/points, which gdalwarp rejects as a cutline); empty if none."""
    from shapely.geometry import MultiPolygon, Polygon

    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    polys = []
    for g in getattr(geom, "geoms", []):
        g = polygonal(g)
        if not g.is_empty:
            polys.extend(g.geoms if isinstance(g, MultiPolygon) else [g])
    return MultiPolygon(polys) if polys else Polygon()


def _run_tool(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    """Run an external CLI tool via `posix_spawn` (resolved executable + `close_fds=False`).

    Avoids `fork()` after multi-threaded `rasterio`/`libproj` use, which otherwise triggers a
    non-async-signal-safe `pthread_atfork` handler in `libproj` (`sqlite3_log` -> `_os_log`) and
    crashes with SIGSEGV on macOS under Python 3.12."""
    exe = shutil.which(cmd[0]) or cmd[0]
    return subprocess.run([exe, *cmd[1:]], close_fds=False, **kwargs)


def _write_cutline(path: Path, geom) -> None:
    """Write a single-feature GeoJSON cutline in `config.WORK_CRS` without invoking `geopandas`/`libproj`."""
    from shapely.geometry import mapping

    auth, _, code = config.WORK_CRS.partition(":")
    crs_name = f"urn:ogc:def:crs:{auth}::{code}" if code else config.WORK_CRS
    doc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": crs_name}},
        "features": [{"type": "Feature", "properties": {}, "geometry": mapping(geom)}],
    }
    path.write_text(json.dumps(doc))


def _cut(series: str, sheet_id: str, geom, out: Path, paper: bool = False,
         threads: str | int | None = None) -> None:
    import rasterio

    t = stage_threads() if threads is None else threads
    src = _sheet_folder(series, sheet_id) / raster_name(paper)
    cl = out.with_suffix(".cutline.geojson")
    _write_cutline(cl, geom)
    with rasterio.open(src) as ds:
        b, res = ds.bounds, ds.res
    # Ephemeral scratch raster fed to gdalbuildvrt -> tiles; ZSTD level 1 is fast to both write and decode
    cmd = ["gdalwarp", "-overwrite", "-q", "-r", "near", "-te", str(b.left), str(b.bottom), str(b.right), str(b.top),
           "-tr", repr(res[0]), repr(res[1]), "-cutline", str(cl), "-wo", f"NUM_THREADS={t}",
           "-co", "COMPRESS=ZSTD", "-co", "ZSTD_LEVEL=1", "-co", f"NUM_THREADS={t}",
           "-co", "TILED=YES", "-co", "BIGTIFF=IF_SAFER"]
    if t != 1 and t != "1":
        cmd.append("-multi")
    cmd += [str(src), str(out)]
    try:
        _run_tool(cmd, check=True, capture_output=True)
    finally:
        cl.unlink(missing_ok=True)


def _cut_dir(series: str, paper: bool, map_type: str | None = None) -> Path:
    suffix = f"-{map_type}" if map_type else ""
    return config.OUT_DIR / series / (f"cut{suffix}-paper" if paper else f"cut{suffix}")


def cut_sources(series: str, order: list[str], paper: bool = False, map_type: str | None = None) -> list[Path]:
    """Raster per sheet of `order` (bottom first) after learned seam cutlines; sheets whose owned
    region is empty are dropped.  With opaque paper, lower-drawn sheets tuck `PAPER_OVERLAP_FT`
    under higher-drawn neighbours' owned regions so seam rasterization never opens a hairline gap,
    while higher-drawn sheets are cut cleanly at lower-drawn neighbours' owned boundaries so
    unzoned context never overwrites zoning borders."""
    from concurrent.futures import ThreadPoolExecutor

    from shapely.ops import unary_union

    from sfzmaps import seam

    cutdir = _cut_dir(series, paper, map_type)
    shutil.rmtree(cutdir, ignore_errors=True)
    fps = {s: footprint(series, s, paper, root=_warp_root(series)) for s in order}
    cache = _SEAM_CACHE.get()
    if cache is not None:
        all_have_ink = all((_sheet_folder(series, s) / raster_name(False)).is_file() for s in order)
        sm = seam.model_path()
        try:
            st = sm.stat()
            model_sig: tuple[str, int, int] | None = (str(sm), st.st_mtime_ns, st.st_size)
        except OSError:
            model_sig = None
        # When every sheet has a sibling `warped.tif`, `seam.solve_owned_regions` reads the identical
        # ink rasters for both `paper=False` and `paper=True`; reuse the solved polygons when footprints match.
        cache_key = (
            str(_warp_root(series)),
            series,
            model_sig,
            tuple(order),
            tuple(fps[s].wkb for s in order),
            False if all_have_ink else paper,
        )
        cached = cache.get(cache_key)
        if cached is None:
            cached = seam.solve_owned_regions(series, order, fps, paper)
            cache[cache_key] = dict(cached)
        owned = dict(cached)
    else:
        owned = seam.solve_owned_regions(series, order, fps, paper)
    out: list[Path] = []
    cut_jobs: list[tuple[str, object, Path]] = []
    for i, sid in enumerate(order):
        own = owned[sid]
        if own.is_empty or own.area < 1.0:
            continue
        src = _sheet_folder(series, sid) / raster_name(paper)
        if not paper:
            if fps[sid].area - own.area < 1.0:
                out.append(src)
                continue
            geom = own
        else:
            above_list = [owned[o] for o in order[i + 1:] if not owned[o].is_empty and owned[o].area >= 1.0]
            below_list = [owned[o] for o in order[:i] if not owned[o].is_empty and owned[o].area >= 1.0]
            cut_parts = []
            if below_list:
                cut_parts.append(unary_union(below_list))
            if above_list:
                shrunk = unary_union(above_list).buffer(-PAPER_OVERLAP_FT)
                if not shrunk.is_empty:
                    cut_parts.append(shrunk)
            geom = polygonal(fps[sid].difference(unary_union(cut_parts))) if cut_parts else fps[sid]
            if geom.is_empty or geom.area < 1.0:
                continue
        dst = cutdir / f"{sid}.tif"
        cut_jobs.append((sid, geom, dst))
        out.append(dst)
    if cut_jobs:
        cutdir.mkdir(parents=True, exist_ok=True)
        budget = stage_threads()
        if len(cut_jobs) == 1 or budget <= 1:
            for sid, geom, dst in cut_jobs:
                _cut(series, sid, geom, dst, paper, threads=budget)
        else:
            workers = min(len(cut_jobs), budget)
            per_job = max(1, budget // workers)
            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(lambda j: _cut(series, j[0], j[1], j[2], paper, threads=per_job), cut_jobs))
    return out


def paper_backing(series: str, order: list[str], map_type: str | None = None) -> Path | None:
    """RGBA GeoTIFF of plain paper (the sheets' median paper colour) over the union of the
    sheets' paper footprints closed by PAPER_BACKING_GAP_PX: the narrow gaps between abutting
    sheets, and nothing beyond the sheets' outline.  None if there is nothing to fill."""
    import statistics

    import rasterio
    from rasterio.enums import ColorInterp
    from shapely.ops import unary_union

    fps, colours, res = [], [], []
    for sid in order:
        fps.append(footprint(series, sid, True, root=_warp_root(series)))
        try:
            props = json.loads((_sheet_folder(series, sid) / "warped_paper.footprint.geojson").read_text())["features"][0]["properties"]
            colours.append(props["paper_rgb"])
            res.append(float(props["res_ft"]))
        except (OSError, ValueError, KeyError, IndexError):
            pass
    if not fps or not res:
        return None
    r = statistics.median(res)
    gap = PAPER_BACKING_GAP_PX * r
    geom = polygonal(unary_union(fps).buffer(gap, join_style="mitre").buffer(-gap, join_style="mitre"))
    if geom.is_empty:
        return None
    rgb = [int(statistics.median(c[i] for c in colours)) for i in range(3)] if colours else [255, 255, 255]
    out = _cut_dir(series, True, map_type) / "_backing.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    cl = out.with_suffix(".geojson")
    _write_cutline(cl, geom)
    b = geom.bounds
    _run_tool(["gdal_rasterize", "-q", *sum((["-burn", str(v)] for v in [*rgb, 255]), []), "-ot", "Byte",
               "-init", "0", "-a_srs", config.WORK_CRS, "-tr", repr(r), repr(r), "-te", *map(str, b),
               "-co", "COMPRESS=ZSTD", "-co", "ZSTD_LEVEL=1", "-co", f"NUM_THREADS={stage_threads()}",
               "-co", "TILED=YES", "-co", "BIGTIFF=IF_SAFER", str(cl), str(out)],
              check=True, capture_output=True)
    cl.unlink(missing_ok=True)
    with rasterio.open(out, "r+") as ds:
        ds.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
        ds.nodata = None   # the alpha band is the mask; a nodata of 0 would also blank black ink
    return out


# Sheets bound alongside a series' primary layer (e.g. 1964-1980 height & SU sheets, or
# 1996-2000/2000-digital preservation & coastal-zone sheets) are placed into data/warp/<series>/
# and stitched into their own layers without overlapping the primary edition.
_NON_ZONING_SHEET = re.compile(r"\d*(H|SH|SU[a-z]?|SSD)")
EXTRA_LAYER_TYPES = ("height", "su", "pd", "cz")


def _primary_map_type(series: str) -> str | None:
    from sfzmaps.districts.series import SERIES

    info = SERIES.get(series)
    if info is None:
        return None
    if info.role == "use":
        return "zoning"
    if info.role == "height":
        return "height"
    if series.endswith("-su"):
        return "su"
    return None


def layer_series_name(series: str, map_type: str | None = None) -> str:
    """Layer identifier for `(series, map_type)`: `series` for the primary layer, else `<base>-<map_type>`
    (e.g. `1972` + `height` -> `1972-height`, `1996-2000-su` + `pd` -> `1996-2000-pd`)."""
    if not map_type:
        return series
    base = re.sub(r"-(zoning|height|su)$", "", series)
    return f"{base}-{map_type}"


def extra_layers(series: str, inputs_dir: Path | None = None) -> list[str]:
    """Additional stitchable `map_type` layers present in `inputs/page_kinds.csv` for `series`
    (single-map, non-duplicate sheets whose `map_type` is in `EXTRA_LAYER_TYPES` and differs from
    the series' primary map type), in canonical `EXTRA_LAYER_TYPES` order."""
    import csv

    inp = config.INPUTS_DIR if inputs_dir is None else Path(inputs_dir)
    pk = inp / "page_kinds.csv"
    if not pk.is_file():
        return []
    primary = _primary_map_type(series)
    if primary is None:
        return []
    dups: set[str] = set()
    dp = inp / series / "duplicate_scans.csv"
    if dp.is_file():
        with open(dp, newline="") as f:
            dups = {r["sheet"].strip() for r in csv.DictReader(f)}
    found: set[str] = set()
    with open(pk, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("series") != series or r.get("kind") != "map" or r.get("sheet") in dups:
                continue
            raw_m = (r.get("maps") or "").strip()
            if raw_m and int(raw_m) > 1:
                continue
            mt = (r.get("map_type") or "").strip()
            if mt and mt != primary and mt in EXTRA_LAYER_TYPES:
                found.add(mt)
    return [t for t in EXTRA_LAYER_TYPES if t in found]


def layer_sheets(series: str, order: list[str], map_type: str | None = None) -> list[str]:
    """`order` filtered to `map_type` (or the series' primary edition role when `map_type` is None)
    using `inputs/page_kinds.csv`'s `map_type` column."""
    mt = inputs.map_types(series)
    if map_type is not None:
        return [s for s in order if mt.get(s) == map_type]

    primary = _primary_map_type(series)
    if primary is None:
        return order

    if primary in ("height", "su"):
        return [s for s in order if mt.get(s, primary) == primary]
    return [s for s in order if mt.get(s, "zoning") == "zoning"]


def build_vrt(series: str, scores: dict[str, SheetScore] | None = None, paper: bool = False,
              map_type: str | None = None) -> Path:
    from sfzmaps.districts.series import SERIES

    scores = load_scores(series) if scores is None else scores
    order = layer_sheets(series, draw_order(series, scores, paper, root=_warp_root(series)), map_type=map_type)
    if not order:
        run = f"sfzmaps build warp-{series}" if series in SERIES else f"sfzmaps run --year {series}"
        what = f"{series} ({map_type})" if map_type else series
        raise RuntimeError(f"no warped sheets for series {what}; run `{run}`")
    stem = layer_series_name(series, map_type)
    out = config.OUT_DIR / series / (f"{stem}-paper.vrt" if paper else f"{stem}.vrt")
    out.parent.mkdir(parents=True, exist_ok=True)
    lst = out.with_suffix(".txt")
    srcs = cut_sources(series, order, paper, map_type=map_type)
    if paper:
        # bottom to top: plain-paper backing (gaps between abutting sheets), every sheet's
        # whole paper (blank map is real map), then every sheet's inked content in priority
        # order, so blank paper never hides a neighbour's ink
        backing = paper_backing(series, order, map_type=map_type)
        whole = [_sheet_folder(series, s) / raster_name(True) for s in order]
        srcs = ([backing] if backing else []) + whole + srcs
    lst.write_text("\n".join(str(p) for p in srcs) + "\n")
    # The RGBA alpha band is honored as the mask; the last listed source wins in overlaps.
    # -srcnodata/-vrtnodata None: the alpha bands are the masks.  Without them a source with a
    # nodata value makes every (0, 0, 0) pixel, i.e. pure black ink, transparent.
    _run_tool(["gdalbuildvrt", "-overwrite", "-resolution", "highest", "-srcnodata", "None", "-vrtnodata", "None",
               "-input_file_list", str(lst), str(out)], check=True, capture_output=True)
    return out


# --- skipping unchanged layers ----------------------------------------------------------------
# Stitching and tiling a series takes minutes and was redone on every run, so any code change
# meant about an hour of re-tiling identical layers. A layer is rebuilt only when what it is
# made of changed: the sheets in draw order, each sheet's warped raster and footprint (by
# content), the stitch and tiling code, and the tiling parameters. The fingerprint of the last
# build is kept beside the layer (<name>.inputs.json); a missing or different one rebuilds.

def _sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stamp_path(out: Path) -> Path:
    return out.with_name(out.name.removesuffix(".pmtiles") + ".inputs.json")


def layer_inputs(series: str, scores: dict[str, SheetScore], paper: bool, params: dict,
                 map_type: str | None = None) -> dict:
    """The fingerprint of a layer's inputs, every file hashed by its content (no file times: the stamp is a declared
    output of the publish stage, so it holds what its inputs are, never when they were written). File paths are
    relative to `data/` (`warp/<series>/<sheet>/...`) for known series, and `data/work/` for demo/custom series."""
    from sfzmaps import seam, tiles
    from sfzmaps.districts.series import SERIES

    root = _warp_root(series)
    keyed_to = config.DATA_DIR if series in SERIES else config.WORK_DIR
    order = layer_sheets(series, draw_order(series, scores, paper, root=root), map_type=map_type)
    files = {}
    for sid in order:
        d = _sheet_folder(series, sid)
        raster = d / raster_name(paper)
        extras = [d / raster_name(False)] if paper else []
        for p in (raster, raster.with_name(raster.name.replace(".tif", ".footprint.geojson")), *extras):
            if p.exists():
                files[p.relative_to(keyed_to).as_posix()] = _sha256(p)
    sm = seam.model_path()
    if sm.is_file():
        sm_key = sm.relative_to(keyed_to).as_posix() if sm.is_relative_to(keyed_to) else f"stitch/{sm.name}"
        files[sm_key] = _sha256(sm)
    code = {Path(f).name: _sha256(Path(f)) for f in (__file__, seam.__file__, tiles.__file__)}
    return {"order": order, "files": files, "code": code, "params": params}


def publish_layer(series: str, scores: dict[str, SheetScore] | None = None, *, paper: bool = False,
                  map_type: str | None = None, min_zoom: int = MIN_ZOOM, max_zoom: int = MAX_ZOOM,
                  force: bool = False):
    """Stitch and tile one layer (`out/<series>/<stem>[-paper].pmtiles`) unless its inputs are
    unchanged since the last build. Returns `(pmtiles path, TileReport, rebuilt)`."""
    from sfzmaps import tiles

    scores = load_scores(series) if scores is None else scores
    stem = layer_series_name(series, map_type)
    out = config.OUT_DIR / series / (f"{stem}-paper.pmtiles" if paper else f"{stem}.pmtiles")
    params = {"paper": paper, "min_zoom": min_zoom, "max_zoom": max_zoom,
              "quality": 90 if paper else 85,
              "name": f"SF zoning {stem}" + (" (paper)" if paper else ""),
              "attribution": config.RUMSEY_CREDIT if series == "1948" else None}
    stamp = stamp_path(out)
    try:
        prev = json.loads(stamp.read_text())       # an older stamp's `hash_cache` (file times) is not read
    except (OSError, ValueError):
        prev = {}
    fp = layer_inputs(series, scores, paper, params, map_type=map_type)
    if not fp["order"]:
        from sfzmaps.districts.series import SERIES
        run = f"sfzmaps build warp-{series}" if series in SERIES else f"sfzmaps run --year {series}"
        what = f"{series} ({map_type})" if map_type else series
        raise RuntimeError(f"no warped sheets for series {what}; run `{run}`")
    if not force and out.exists() and prev.get("inputs") == fp and "report" in prev:
        r = prev["report"]
        return out, tiles.TileReport(r["bytes_total"], {int(z): b for z, b in r["bytes_by_zoom"].items()}), False
    stamp.unlink(missing_ok=True)   # the layer is about to change: no stamp may vouch for it
    vrt = build_vrt(series, scores, paper=paper, map_type=map_type)
    report = tiles.make_pmtiles(vrt, out, min_zoom=min_zoom, max_zoom=max_zoom, quality=params["quality"],
                                name=params["name"], attribution=params["attribution"])
    tmp = stamp.with_name(stamp.name + ".tmp")
    tmp.write_text(json.dumps({"inputs": fp,
                               "report": {"bytes_total": report.bytes_total,
                                          "bytes_by_zoom": {str(z): b for z, b in report.bytes_by_zoom.items()}}},
                              indent=1, sort_keys=True))
    tmp.replace(stamp)
    return out, report, True
