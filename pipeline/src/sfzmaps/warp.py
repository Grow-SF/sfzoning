"""Warp a scanned sheet into a transparent-paper RGBA GeoTIFF in EPSG:2227.

Pipeline: PNG -> RGBA (alpha 0 for paper and the frame finder's outside mask) -> intermediate
GeoTIFF carrying a dense GCP grid sampled from our SheetTransform -> gdalwarp -tps.  Because the
GCPs are a dense sampling (every 150 px) of the *smooth* transform, GDAL's thin-plate spline
only interpolates our field; it never re-fits raw, noisy matches.

Pixel convention: SheetTransform pixels are pixel-centre indices (cv2 style, (0, 0) is the
centre of the top-left pixel); GDAL GCPs are measured from the top-left corner of the raster,
so every GCP pixel coordinate is shifted by +0.5.

Output resolution: the median local scale of the transform in ft/px, taken from the world
distance between adjacent dense-grid points divided by their pixel distance.  It is passed to
gdalwarp with -tr (otherwise GDAL picks its own, usually coarser, size) so source detail is
preserved, no more, no less.

Output format: tiled, DEFLATE-compressed 8-bit RGBA (grayscale scans replicate gray into
R, G, B; RGBA is the simplest form every downstream tiler accepts).

Paper transparency (alpha):
  * gray / 1-bit pages: alpha ramps with darkness: 0 for gray >= PAPER_GRAY (200), 255 for
    gray <= PAPER_GRAY - RAMP_GRAY (150).  1-bit pages are just 0/255; anti-aliased scans get
    soft edges.
  * colour pages (1948 photos of a bound atlas): paper = luminance above the Otsu threshold
    (computed inside the kept map region, so blue cloth and gutter do not skew it) AND HSV
    saturation < 0.15.  alpha = max(darkness ramp below Otsu over RAMP_COLOR levels, colour
    ramp from saturation 0.15 to 0.25) so coloured ink stays opaque.
  * Frame cut (`outside`, from `data/frame/<series>/<sheet>/outside.png > 0`):
    - ink layer (`paper=False`): every `outside` pixel is alpha 0 (erases margins, printed
      frame bars, binding shadows, legends, title strips and floating compass roses).
    - paper layer (`paper=True`): 4-connected components of `outside` touching the page edge
      (`border`) are alpha 0; floating interior components (`interior`, e.g. compass roses or
      title boxes over water) are filled with plain paper (`alpha = 255`) and excluded from
      the inked content footprint so they never punch holes through water or parks.
  * Footprint: warp_sheet also writes `<out stem>.footprint.geojson`, the sheet's content
    (ink closed and hole-filled, inside `~outside`) as EPSG:2227 polygons.  stitch uses it
    for per-sheet cutlines.
  * Halo: in ink mode, RGB of partially transparent pixels is pre-multiplied towards black
    (rgb * alpha / 255) so white paper never bleeds into inked lines.  In paper mode, `outside`
    pixels carry `paper_rgb` so cubic resampling across the cut edge never rings black frame
    ink into the cream paper.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.control import GroundControlPoint
from rasterio.enums import ColorInterp
from scipy.ndimage import map_coordinates

from sfzmaps import config, spawn
from sfzmaps.transform import Correction, SheetTransform

log = logging.getLogger(__name__)

PAPER_GRAY = 200
RAMP_GRAY = 50
RAMP_COLOR = 40
SAT_PAPER = 0.15
SAT_RAMP = 0.10
GRID_STEP = 150
# Paper mode: the 1-bit scans' white is shown as this cream, the 1948 atlas photos' own paper
# (median of the light pixels of 1948/1, /4, /10), so every era sits on the same paper.
# Ink stays black: each pixel is gray/255 x PAPER_TINT, a multiply, nothing else changes.
PAPER_TINT = (245, 240, 229)

FOOTPRINT_CLOSE_PX = 41   # closing kernel for the content footprint (about 0.7 in on a 6000 px scan)
FOOTPRINT_MAX_PX = 1000   # footprint contours are traced on a copy at most this many px wide


def _lum(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def paper_alpha(img: np.ndarray, region: np.ndarray | None = None) -> np.ndarray:
    """uint8 alpha (0 = paper, 255 = ink/colour) from a BGR or gray uint8 page.

    `region` (bool, True = inside the map) restricts the colour Otsu statistics.
    """
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    lum = _lum(img).astype(np.float32)
    if img.ndim == 2:
        a = np.clip((PAPER_GRAY - lum) / RAMP_GRAY, 0, 1)
        return np.round(a * 255).astype(np.uint8)
    sample = _lum(img)
    if region is not None and region.any():
        sample = sample[region]
    otsu, _ = cv2.threshold(sample.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if otsu <= float(sample.min()) and sample.max() > sample.min():
        # OpenCV Otsu returns 0.0 on bimodal {0, 255} BGR scans; fall back to PAPER_GRAY
        otsu = float(PAPER_GRAY)
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32) / 255.0
    dark = np.clip((otsu - lum) / RAMP_COLOR, 0, 1)
    colour = np.clip((sat - SAT_PAPER) / SAT_RAMP, 0, 1)
    return np.round(np.maximum(dark, colour) * 255).astype(np.uint8)


def split_frame_outside(outside: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split the frame finder's outside mask into (border, interior) bool masks.

    4-connected components touching the page edge are margins, printed frame bars, binding
    shadows and edge-attached title strips (`border`, transparent on both ink and paper layers).
    Components strictly inside the page are floating legends, seals and compass roses
    (`interior`, transparent on the ink layer and painted with plain paper on the paper layer
    so they never punch holes through water or parks).
    """
    out = np.asarray(outside, dtype=bool)
    if not out.any():
        return np.zeros_like(out), np.zeros_like(out)
    n, labels = cv2.connectedComponents(np.ascontiguousarray(out, dtype=np.uint8), connectivity=4)
    is_edge = np.zeros(n, bool)
    is_edge[labels[0, :]] = True
    is_edge[labels[-1, :]] = True
    is_edge[labels[:, 0]] = True
    is_edge[labels[:, -1]] = True
    is_edge[0] = False
    border = is_edge[labels]
    return border, out & ~border


def peel_border_slivers(img: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """Expand the page-edge `border` part of `outside` to include long, thin slivers of printed
    frame bars that `outside.png` split mid-stroke along its cut boundary.

    Only considers 8-connected dark ink components inside `keep = ~outside` that:
      * touch the outer `border` cut (`min_d <= 2 px`, never floating interior cutouts),
      * stay entirely within a thin ribbon along that cut (`max_d <= band_px`), and
      * span at least `4 * band_px` along the page (~60-75 px on full scans), so printed letters
        and short clipped hatch dashes near the cut are never touched.
    """
    out = np.asarray(outside, dtype=bool)
    if not out.any() or out.all():
        return out
    border, _ = split_frame_outside(out)
    if not border.any():
        return out
    h, w = out.shape
    keep = ~out
    # Distance from outer `border` into the page; pad with 1 so physical page edges are not cuts.
    inside_border = np.ascontiguousarray(~border, dtype=np.uint8)
    dist = cv2.distanceTransform(np.pad(inside_border, 1, constant_values=1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    band_px = float(max(12, round(max(h, w) / 350)))
    min_span = int(round(4 * band_px))
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    lum = _lum(img)
    if img.ndim == 2:
        thr = PAPER_GRAY - RAMP_GRAY // 2
    else:
        sample = lum[keep] if keep.any() else lum
        thr, _ = cv2.threshold(sample.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        if thr <= float(sample.min()) and sample.max() > sample.min():
            thr = float(PAPER_GRAY)
    dark = (lum < thr) & keep
    if not dark.any():
        return out
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(dark, dtype=np.uint8), connectivity=8)
    d_dark, l_dark = dist[dark], labels[dark]
    max_d = np.zeros(n, np.float32)
    min_d = np.full(n, np.inf, np.float32)
    np.maximum.at(max_d, l_dark, d_dark)
    np.minimum.at(min_d, l_dark, d_dark)
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    is_sliver = (min_d <= 2.0) & (max_d <= band_px) & (span >= min_span)
    is_sliver[0] = False
    if not is_sliver.any():
        return out
    sliver = is_sliver[labels]
    sliver = (cv2.dilate(sliver.view(np.uint8), np.ones((5, 5), np.uint8)) > 0) & keep & (dist <= band_px)
    return out | sliver


def content_mask(excl: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, float]:
    """The sheet's content at working scale: ink (alpha > 0) closed with a FOOTPRINT_CLOSE_PX
    kernel, enclosed holes filled, inside the non-excluded area.  Returns (uint8 0/1 mask at
    most FOOTPRINT_MAX_PX wide, scale factor f from full resolution)."""
    h, w = excl.shape
    f = min(1.0, FOOTPRINT_MAX_PX / max(h, w))
    ink = (alpha > 0).astype(np.uint8)
    ok0 = (~excl).astype(np.uint8)
    if f < 1:
        size = (max(1, round(w * f)), max(1, round(h * f)))
        ink = cv2.resize(ink, size, interpolation=cv2.INTER_AREA)
        ink = (ink > 0).astype(np.uint8)
        ok0 = cv2.resize(ok0, size, interpolation=cv2.INTER_NEAREST)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (FOOTPRINT_CLOSE_PX, FOOTPRINT_CLOSE_PX))
    closed = cv2.morphologyEx(np.pad(ink, FOOTPRINT_CLOSE_PX), cv2.MORPH_CLOSE, k)
    closed = closed[FOOTPRINT_CLOSE_PX:-FOOTPRINT_CLOSE_PX, FOOTPRINT_CLOSE_PX:-FOOTPRINT_CLOSE_PX]
    ff = np.pad(closed, 1).copy()
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 2)
    filled = (ff[1:-1, 1:-1] != 2).astype(np.uint8)   # content plus enclosed holes
    return filled & ok0, f


def footprint_polygons(excl: np.ndarray, alpha: np.ndarray, t: SheetTransform):
    """Shapely geometry (EPSG:2227) of the sheet's content: the ink (alpha > 0), closed with a
    FOOTPRINT_CLOSE_PX kernel (at FOOTPRINT_MAX_PX width) and with enclosed holes filled, inside
    the non-excluded area.  Not simply the full kept frame: a framed page often has blank
    corners beyond the drawn map, and a cutline there would hide a neighbour's real content."""
    from shapely.geometry import Polygon

    ok, f = content_mask(excl, alpha)
    ok = np.pad(ok, 1)
    cs, hier = cv2.findContours(ok, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rings = []
    for c in cs:
        c = cv2.approxPolyDP(c, 1.0, True)[:, 0, :].astype(float)
        if len(c) < 3:
            continue
        px = (c - 1) / f   # undo padding and scaling: full-resolution pixel indices
        rings.append(Polygon(t.to_world(px)))
    if not rings:
        return Polygon()
    # RETR_CCOMP alternates outer/hole rings; nesting is resolved by even-odd symmetric difference.
    # Rings from approxPolyDP can self-intersect (bow-ties), so repair each one first.
    try:
        return _combine_rings(rings)
    except Exception as e:  # GEOSException etc: never fail the sheet over its cutline
        log.warning("footprint union failed (%s); falling back to bbox footprint", e)
        return _bbox_footprint(excl, t)


def _valid_poly(g):
    import shapely

    g = shapely.make_valid(g)
    if not g.is_valid:
        g = g.buffer(0)
    return g


def _combine_rings(rings):
    from shapely.ops import unary_union

    rings = [_valid_poly(r) for r in rings]
    geom = rings[0]
    for r in rings[1:]:
        try:
            geom = geom.symmetric_difference(r)
        except Exception:
            geom = geom.buffer(0).symmetric_difference(r.buffer(0))
    return unary_union([_valid_poly(geom)])


def _bbox_footprint(excl: np.ndarray, t: SheetTransform):
    """Plain footprint: bounding box of the non-excluded (kept) pixels."""
    from shapely.geometry import Polygon

    ys, xs = np.nonzero(~excl)
    if len(xs) == 0:
        return Polygon()
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    px = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    return _valid_poly(Polygon(t.to_world(px)))


def make_rgba(img: np.ndarray, outside: np.ndarray, paper: bool = False) -> np.ndarray:
    """(h, w, 4) uint8 RGBA built from the scan `img` and the frame finder's `outside` mask
    (bool, True = cut out).

    Ink mode (`paper=False`): alpha 0 for paper and every `outside` pixel; RGB pre-multiplied
    towards black as alpha falls so white paper never halos inked lines.
    Paper mode (`paper=True`): opaque over the kept map and floating interior cutouts (filled
    with plain paper), transparent on page-edge `outside` components; gray pages multiplied
    onto PAPER_TINT (white -> cream, black stays black).
    """
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    outside = np.asarray(outside, dtype=bool)
    if outside.shape != img.shape[:2]:
        raise ValueError(f"outside mask shape {outside.shape} != image shape {img.shape[:2]}")
    if paper:
        return _paper_rgba(img, outside)
    rgb = img[..., ::-1] if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    keep = ~outside
    alpha = paper_alpha(img, keep if keep.any() else None)
    alpha[outside] = 0
    rgb = np.ascontiguousarray(rgb).astype(np.float32)
    rgb *= (alpha.astype(np.float32) / 255.0)[..., None]  # towards black as alpha falls
    return np.dstack([np.round(rgb).astype(np.uint8), alpha])


def _paper_rgba(img: np.ndarray, outside: np.ndarray,
                paper_rgb: tuple[int, int, int] | None = None) -> np.ndarray:
    """Paper mode: opaque over the kept map and floating interior cutouts (filled with plain
    paper so legends/compass roses never punch holes through water or parks), transparent
    outside the page-edge frame cut.  Setting `rgb[outside] = paper_rgb` also prevents cubic
    resampling from ringing erased black frame bars into the cream paper edge.  Where blank
    paper would cover a neighbour's ink, stitch draws every sheet's inked content
    (paper_content) again on top."""
    border, _ = split_frame_outside(outside)
    keep = ~outside
    if paper_rgb is None:
        paper_rgb = paper_colour(img, keep if keep.any() else None)
    paper_arr = np.asarray(paper_rgb, np.uint8)
    if img.ndim == 2:
        tint = np.asarray(PAPER_TINT, np.float32) / 255.0
        rgb = np.round(img[..., None].astype(np.float32) * tint).astype(np.uint8)
    else:
        rgb = np.ascontiguousarray(img[..., ::-1]).copy()
    rgb[outside] = paper_arr
    return np.dstack([rgb, np.where(~border, 255, 0).astype(np.uint8)])


def paper_content(img: np.ndarray, outside: np.ndarray) -> np.ndarray:
    """uint8 0/255 full-resolution mask of the sheet's inked content (content_mask of the ink
    inside `~outside`): the part of a paper warp that stitch draws over every other sheet's
    blank paper."""
    excl = np.asarray(outside, dtype=bool)
    if excl.shape != img.shape[:2]:
        raise ValueError(f"outside mask shape {excl.shape} != image shape {img.shape[:2]}")
    keep = ~excl
    ink = paper_alpha(img, keep if keep.any() else None)
    ink[excl] = 0
    small, _ = content_mask(excl, ink)
    h, w = excl.shape
    full = cv2.resize(small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    return np.where(full & keep, 255, 0).astype(np.uint8)


def paper_colour(img: np.ndarray, region: np.ndarray | None = None) -> tuple[int, int, int]:
    """RGB of the page's paper as paper mode shows it: PAPER_TINT for gray pages; for colour
    pages, the median of the lightest 30% of pixels inside `region`."""
    if img.ndim == 2:
        return PAPER_TINT
    rgb = img[..., ::-1]
    if region is None or not region.any():
        region = np.ones(img.shape[:2], bool)
    lum = _lum(img)[region]
    light = rgb[region][lum >= np.percentile(lum, 70)]
    return tuple(int(v) for v in np.median(light, axis=0))


def median_scale_ft_per_px(t: SheetTransform, shape: tuple[int, int], step: int = GRID_STEP) -> float:
    """Median world distance (ft) per pixel between adjacent dense-grid GCPs."""
    return t.median_scale_ft_per_px(shape, step)


def _write_footprint(path: Path, geom, properties: dict | None = None) -> None:
    import json
    from shapely.geometry import mapping

    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::2227"}},
        "features": [{"type": "Feature", "properties": properties or {}, "geometry": mapping(geom)}]}))
    tmp.replace(path)


def warp_sheet(png: Path, t: SheetTransform, outside: np.ndarray, out: Path,
               paper: bool = False, resample: Callable[[np.ndarray], np.ndarray] | None = None,
               pad: int = 0, correction: Correction | None = None) -> Path:
    """Write the RGBA GeoTIFF for `png` to `out` (atomically), masked by the frame finder's
    `outside` bool mask (True = cut out).  With `paper`, the scan as it looks on paper instead
    (`make_rgba`), resampled cubic so 1-bit linework is smoothed rather than stair-stepped;
    floating interior cutouts are filled with paper rather than cut out, and the footprint
    (`<out stem>.footprint.geojson`) is the inked content (`paper_content`), which stitch draws
    on top of every sheet's blank paper.  `correction` or `resample`, when given, resamples the
    RGBA before warping; the footprint is still traced on the page as it is, which is the frame
    the placement's to_world expects.

    `pad`: the warped canvas is the page grown by `pad` px on every side, padded transparent
    (with `paper_rgb` in paper mode so cubic resampling never rings black into a bleed edge)
    before resampling, and the control points laid over the canvas (`t.dense_grid` with the pad:
    page px from -pad, at canvas px page px + pad).  The resolution and the footprint are the
    page's, as with no pad; 0 is the page alone."""
    png, out = Path(png), Path(out)
    if shutil.which("gdalwarp") is None:
        raise RuntimeError("gdalwarp not found on PATH; run inside `pixi shell` (pixi.toml pins GDAL)")
    img = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"cannot read {png}")
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    if img.dtype != np.uint8:  # e.g. 16-bit PNG
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    h, w = img.shape[:2]
    excl = np.asarray(outside, dtype=bool)
    if excl.shape != (h, w):
        raise ValueError(f"outside mask shape {excl.shape} != page shape {(h, w)}")
    excl = peel_border_slivers(img, excl)
    res = median_scale_ft_per_px(t, (h, w))
    keep = ~excl
    paper_rgb = paper_colour(img, keep if keep.any() else None) if paper else None
    rgba = _paper_rgba(img, excl, paper_rgb) if paper else make_rgba(img, excl, paper=False)
    content_alpha = rgba[..., 3]       # the footprint is traced on the page's own frame, whatever is warped
    if pad:
        canvas = np.zeros((h + 2 * pad, w + 2 * pad, 4), np.uint8)
        if paper:
            canvas[..., :3] = np.asarray(paper_rgb, np.uint8)
        canvas[pad:pad + h, pad:pad + w] = rgba
        rgba = canvas
    if correction is not None:
        border_val: int | tuple[int, int, int, int] = (*map(int, paper_rgb), 0) if paper else 0
        rgba = _resampled_by(correction, cv2.INTER_CUBIC if paper else cv2.INTER_LINEAR, pad, border_val)(rgba)
    if resample is not None:
        rgba = resample(rgba)
    gcps = [GroundControlPoint(row=g.py + pad + 0.5, col=g.px + pad + 0.5, x=g.wx, y=g.wy)
            for g in t.dense_grid((h, w), GRID_STEP, pad)]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sfzwarp_") as td:
        src = Path(td) / "gcp.tif"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            ds = rasterio.open(
                src, "w", driver="GTiff", width=w + 2 * pad, height=h + 2 * pad, count=4, dtype="uint8",
                tiled=True, blockxsize=256, blockysize=256, compress="deflate",
                BIGTIFF="IF_SAFER")
        with ds:
            ds.write(np.moveaxis(rgba, 2, 0))
            ds.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
            ds.gcps = (gcps, rasterio.crs.CRS.from_string(config.WORK_CRS))
        fd, tmp_name = tempfile.mkstemp(suffix=".tif", prefix=out.stem + ".", dir=out.parent)
        os.close(fd)
        try:
            spawn.run_tool(
                ["gdalwarp", "-overwrite", "-tps", "-r", "cubic" if paper else "bilinear", "-t_srs", config.WORK_CRS,
                 "-tr", repr(res), repr(res), "-srcalpha", "-dstalpha", "-multi",
                 "-wo", "NUM_THREADS=ALL_CPUS", "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES",
                 "-co", "BIGTIFF=IF_SAFER", "-q", str(src), tmp_name],
                check=True, capture_output=True, text=True)
            content = paper_content(img, excl) if paper else content_alpha
            _write_footprint(out.with_name(out.stem + ".footprint.geojson"), footprint_polygons(excl, content, t),
                             {"paper_rgb": list(paper_rgb), "res_ft": res} if paper else None)
            os.replace(tmp_name, out)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"gdalwarp failed: {e.stderr}") from e
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
    return out


# ---------------------------------------------------------------- corrected-sheet warp


@dataclass
class Sheet:
    """Lightweight handle to a sheet's `data/work/<series>/<sheet>/` files."""
    series: str
    name: str

    @property
    def folder(self) -> Path:
        return config.WORK_DIR / self.series / self.name

    @cached_property
    def transform(self) -> SheetTransform:
        return SheetTransform.from_json(json.loads((self.folder / "transform.json").read_text()))

    @cached_property
    def page(self) -> np.ndarray:
        return cv2.imread(str(self.folder / "page.png"), cv2.IMREAD_GRAYSCALE)


class _PlacementForTheWarp:
    """The base placement (today's, unless another is given) for the control-point grid and the output resolution
    (so the warp is exactly the base's), and the corrected placement for the footprint."""

    def __init__(self, today: SheetTransform, corrected: SheetTransform):
        self.today, self.corrected = today, corrected

    def dense_grid(self, shape, step=150, pad=0):
        return self.today.dense_grid(shape, step, pad)

    def median_scale_ft_per_px(self, shape, step=150):
        return self.today.median_scale_ft_per_px(shape, step)

    def to_world(self, px):
        return self.corrected.to_world(px)


def _resampled_by(correction: Correction, interpolation: int, pad: int = 0,
                  border_value: int | tuple[int, int, int, int] = 0):
    """The corrected placement sends map point w to page pixel p0 + u(p0), p0 = the base's to_pixel(w).  So pixel p
    takes the scan at p + u(p): the scan resampled by the correction alone, then warped as the base.  Where u is 0
    this is an exact copy.  On a canvas grown by `pad` px on every side (`warp_sheet`'s), canvas px c is page px
    c - pad and takes the canvas at c + u(c - pad)."""
    G, sp, o = correction.grid, float(correction.spacing), np.asarray(correction.origin, float)

    def resample(rgba: np.ndarray) -> np.ndarray:
        h, w = rgba.shape[:2]
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        coords = [(ys - pad - o[1]) / sp, (xs - pad - o[0]) / sp]
        ux, uy = (map_coordinates(G[k], coords, order=1, mode="constant", cval=0.0).astype(np.float32) for k in (0, 1))
        return cv2.remap(rgba, xs + ux, ys + uy, interpolation,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)
    return resample


def _require_covers(correction: Correction, shape: tuple[int, int], pad: int) -> None:
    """ValueError unless the correction's nodes reach over the page of `shape` (h, w) grown by `pad` px on every side:
    outside its grid a correction reads as 0, so paper it moves past the page edge would be lost after all."""
    h, w = shape
    o, sp = np.asarray(correction.origin, float), float(correction.spacing)
    rows, cols = correction.grid.shape[1:]
    lo, hi = o, o + sp * np.array([cols - 1, rows - 1])
    need_hi = np.array([w - 1 + pad, h - 1 + pad], float)
    if (lo > -pad).any() or (hi < need_hi).any():
        raise ValueError(f"the correction's nodes cover page px x {lo[0]:g}..{hi[0]:g}, y {lo[1]:g}..{hi[1]:g}; a pad of "
                         f"{pad} px needs x {-pad}..{need_hi[0]:g}, y {-pad}..{need_hi[1]:g} (outside its grid the "
                         f"correction is 0, so the pad would keep nothing)")


def warp_with_correction(sheet: Sheet, correction: Correction, out_dir: Path, outside: np.ndarray,
                         base: SheetTransform | None = None, pad: int = 0) -> None:
    """Write warped.tif and warped_paper.tif, with their footprints, into `out_dir`: the scan
    masked by `outside` (`outside.png > 0`), resampled by `correction` (linear for ink, cubic
    for paper) and warped as `base` (or `sheet.transform`), with the footprint taken to the map
    by the corrected placement.  `pad` grows the canvas on every side so paper moved past the
    page edge is kept; a correction whose nodes don't reach over the padded canvas, a negative
    pad, or a base carrying its own correction is refused."""
    if pad < 0:
        raise ValueError(f"a negative pad ({pad} px): the canvas can only grow past the page")
    if base is not None and base.correction is not None:
        raise ValueError("the base placement carries a correction of its own: the warp lays `correction` over the "
                         "base's control points alone, so the base's own correction would be dropped")
    shape = sheet.page.shape[:2]
    outside = np.asarray(outside, dtype=bool)
    if outside.shape != shape:
        raise ValueError(f"outside mask shape {outside.shape} != page shape {shape}")
    if pad:
        _require_covers(correction, shape, pad)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    today = sheet.transform if base is None else base
    corrected = SheetTransform(today.gcps, today.smoothing, correction)
    placement = _PlacementForTheWarp(today, corrected)
    for paper in (False, True):
        warp_sheet(sheet.folder / "page.png", placement, outside,
                   out_dir / ("warped_paper.tif" if paper else "warped.tif"), paper=paper,
                   correction=correction, pad=pad)
