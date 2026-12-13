"""Warp a scanned sheet into a transparent-paper RGBA GeoTIFF in EPSG:2227.

Pipeline: PNG -> RGBA (alpha 0 for paper, margins and mask boxes) -> intermediate GeoTIFF
carrying a dense GCP grid sampled from our SheetTransform -> gdalwarp -tps.  Because the
GCPs are a dense sampling (every 150 px) of the *smooth* transform, GDAL's thin-plate
spline only interpolates our field; it never re-fits raw, noisy matches.

Pixel convention: SheetTransform pixels are pixel-centre indices (cv2 style, (0, 0) is the
centre of the top-left pixel); GDAL GCPs are measured from the top-left corner of the
raster, so every GCP pixel coordinate is shifted by +0.5.

Output resolution: the median local scale of the transform in ft/px, taken from the
world distance between adjacent dense-grid points divided by their pixel distance.  It is
passed to gdalwarp with -tr (otherwise GDAL picks its own, usually coarser, size) so
source detail is preserved, no more, no less.  (1948 pages: about 1.9-2.45 ft/px, measured from
score.json ft_per_px.)

Output format: tiled, DEFLATE-compressed 8-bit RGBA (grayscale scans replicate gray into
R, G, B; RGBA is the simplest form every downstream tiler accepts).

Paper transparency (alpha):
  * gray / 1-bit pages: alpha ramps with darkness: 0 for gray >= PAPER_GRAY (200), 255 for
    gray <= PAPER_GRAY - RAMP_GRAY (150).  1-bit pages are just 0/255; anti-aliased scans get
    soft edges.
  * colour pages (1948 photos of a bound atlas): paper = luminance above the Otsu threshold
    (computed inside the neatline, so blue cloth and gutter do not skew it) AND HSV
    saturation < 0.15.  alpha = max(darkness ramp below Otsu over RAMP_COLOR levels, colour
    ramp from saturation 0.15 to 0.25) so coloured ink stays opaque.
  * Margins outside the neatline and reading.PageInfo mask boxes are alpha 0 (shared with
    reading.exclusion_mask).
  * Neatline stroke: the detected neatline mask (pages.neatline_mask) includes the border
    stroke itself, which would show as a black frame in the stitched layer.  The interior is
    therefore eroded by NEATLINE_INSET_PX (Euclidean distance from the mask edge) before the
    alpha is built.  Measured on 1948/1 and 1960/3, /11 (300 dpi, 5-6k px wide): the stroke
    band lies 5-45 px inside the mask edge (double rules and the downscaled-contour jitter
    included), so 60 px (about 0.5 in, about 25-40 ft on the ground) clears it.  A page with no
    single neatline falls back to pages.neatline_frames_mask (union of several framed maps,
    e.g. the 1948 "2-and-3" two-page photo); one with no frame at all (1948/7) is not eroded.
  * Footprint: warp_sheet also writes `<out stem>.footprint.geojson`, the sheet's content
    (ink closed and hole-filled, inside the neatline interior and outside mask boxes) as
    EPSG:2227 polygons.  stitch uses it for per-sheet cutlines.
  * Halo: GDAL's bilinear resampling weights samples by the source alpha, and in addition
    RGB of every partially transparent pixel is pre-multiplied towards black
    (rgb * alpha / 255), and fully transparent pixels are black.  So white paper can
    never bleed into the edge of an inked line; edges darken instead of whitening.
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
from scipy.ndimage import distance_transform_edt, map_coordinates

from sfzmaps import config, reading
from sfzmaps.pages import neatline_frames_mask, neatline_mask
from sfzmaps.reading import Box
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
# Paper mode keeps the map up to the neatline (only this many px are trimmed, against edge
# jitter) and instead erases the printed border rule inside the NEATLINE_INSET_PX band: long
# straight ink segments near the page axes (erase_border_rules), i.e. the rule, never the
# streets that cross it, so abutting sheets meet without a blank strip.
PAPER_EDGE_INSET_PX = 4
PAPER_RULE_LEN_PX = 401
PAPER_RULE_MAX_TILT_DEG = 10
PAPER_RULE_DEEP_BAND_PX = 130       # a double frame's inner line, up to this far in
PAPER_RULE_DEEP_MIN_FRAC = 0.4      # ... only taken when it spans this share of the page side
PAPER_EDGE_BAND_PX = 150         # heavy edge lines (rules, binding shadows) lie within this of the page edge
PAPER_EDGE_RULE_MIN_WIDTH_PX = 10   # heavier than any street line

NEATLINE_INSET_PX = 60
FOOTPRINT_CLOSE_PX = 41   # closing kernel for the content footprint (about 0.7 in on a 6000 px scan)
FOOTPRINT_MAX_PX = 1000   # footprint contours are traced on a copy at most this many px wide


def _lum(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def paper_alpha(img: np.ndarray, region: np.ndarray | None = None) -> np.ndarray:
    """uint8 alpha (0 = paper, 255 = ink/colour) from a BGR or gray uint8 page.

    `region` (bool, True = inside the map) restricts the colour Otsu statistics.
    """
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
    sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32) / 255.0
    dark = np.clip((otsu - lum) / RAMP_COLOR, 0, 1)
    colour = np.clip((sat - SAT_PAPER) / SAT_RAMP, 0, 1)
    return np.round(np.maximum(dark, colour) * 255).astype(np.uint8)


def inset_exclusion(img: np.ndarray, mask_boxes: list[Box], inset: int | None = None) -> np.ndarray:
    """True where the sheet must be transparent: outside the neatline interior (the border
    stroke is inside the detected mask, so the interior is eroded by `inset` px), or in a
    mask box."""
    inset = NEATLINE_INSET_PX if inset is None else inset
    nl = neatline_mask(img)
    if nl.all():   # no single frame: maybe a spread with several framed maps
        nl = neatline_frames_mask(img)
    excl = ~nl
    for b in mask_boxes:
        excl[max(0, b.y0):min(excl.shape[0], b.y1), max(0, b.x0):min(excl.shape[1], b.x1)] = True
    if inset > 0 and not nl.all():
        padded = np.pad(nl, 1, constant_values=True)   # the page edge is not a border
        interior = distance_transform_edt(padded)[1:-1, 1:-1] > inset
        excl = excl | ~interior
    return excl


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
    the non-excluded area.  Not simply the neatline interior: a framed page often has blank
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
        log.warning("footprint union failed (%s); falling back to neatline footprint", e)
        return _neatline_footprint(excl, t)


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


def _neatline_footprint(excl: np.ndarray, t: SheetTransform):
    """Plain footprint: bounding box of the non-excluded (inside-neatline) pixels."""
    from shapely.geometry import Polygon

    ys, xs = np.nonzero(~excl)
    if len(xs) == 0:
        return Polygon()
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    px = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    return _valid_poly(Polygon(t.to_world(px)))


def make_rgba(img: np.ndarray, mask_boxes: list[Box], excl: np.ndarray | None = None,
              paper: bool = False) -> np.ndarray:
    """(h, w, 4) uint8 RGBA, alpha 0 for paper, outside the neatline (stroke included) and
    in mask boxes.  With `paper`, the page is kept as scanned: opaque everywhere inside the
    neatline interior (outside mask boxes); colour pages untouched, gray pages multiplied
    onto PAPER_TINT (white -> cream, black stays black)."""
    if excl is None:
        excl = inset_exclusion(img, [] if paper else mask_boxes)
    rgb = img[..., ::-1] if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
    if paper:
        return _paper_rgba(img, rgb, mask_boxes, excl)
    alpha = paper_alpha(img, ~excl if (~excl).any() else None)
    alpha[excl] = 0
    rgb = np.ascontiguousarray(rgb).astype(np.float32)
    rgb *= (alpha.astype(np.float32) / 255.0)[..., None]  # towards black as alpha falls
    return np.dstack([np.round(rgb).astype(np.uint8), alpha])


def _paper_rgba(img: np.ndarray, rgb: np.ndarray, mask_boxes: list[Box], excl: np.ndarray) -> np.ndarray:
    """Paper mode: opaque over the whole neatline interior (blank map is real map: parks,
    water), mask boxes (legends, titles) filled with plain paper, gray pages multiplied onto
    PAPER_TINT.  Where this blank paper would cover a neighbour's ink, stitch draws every
    sheet's inked content (paper_content) again on top."""
    region = ~excl
    paper_rgb = np.asarray(paper_colour(img, region), np.uint8)
    if img.ndim == 2:
        tint = np.asarray(PAPER_TINT, np.float32) / 255.0
        rgb = np.round(img[..., None].astype(np.float32) * tint).astype(np.uint8)
    rgb = np.ascontiguousarray(rgb).copy()
    rgb[_box_mask(excl.shape, mask_boxes) & region] = paper_rgb
    return np.dstack([rgb, np.where(region, 255, 0).astype(np.uint8)])


def _box_mask(shape: tuple[int, int], mask_boxes: list[Box]) -> np.ndarray:
    boxes = np.zeros(shape, bool)
    for b in mask_boxes:
        boxes[max(0, b.y0):b.y1, max(0, b.x0):b.x1] = True
    return boxes


def paper_content(img: np.ndarray, mask_boxes: list[Box], excl: np.ndarray) -> np.ndarray:
    """uint8 0/255 full-resolution mask of the sheet's inked content (content_mask of the ink
    inside `excl`, mask boxes' own ink ignored): the part of a paper warp that stitch draws
    over every other sheet's blank paper."""
    region = ~excl
    ink = paper_alpha(img, region if region.any() else None)
    ink[_box_mask(excl.shape, mask_boxes)] = 0
    small, _ = content_mask(excl, ink)
    h, w = excl.shape
    full = cv2.resize(small.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) > 0.5
    return np.where(full & region, 255, 0).astype(np.uint8)


def erase_border_rules(img: np.ndarray) -> np.ndarray:
    """Copy of `img` with printed border rules and photographed page-edge shadows painted as
    paper.  Two passes, each erasing dark pixels within 15 px of a straight segment at least
    PAPER_RULE_LEN_PX long and within PAPER_RULE_MAX_TILT_DEG of the page axes (plus a 3 px
    halo):
      * the band NEATLINE_INSET_PX in from the detected neatline (the printed rule), any width,
        and up to PAPER_RULE_DEEP_BAND_PX in for a line spanning PAPER_RULE_DEEP_MIN_FRAC of
        the page side (a double frame's inner line);
      * the band PAPER_EDGE_BAND_PX in from the page edge, only segments at least
        PAPER_EDGE_RULE_MIN_WIDTH_PX thick (an edge rule on a page with no detected neatline,
        or the binding shadow on the 1948 atlas photos), so a thin street line there survives."""
    nl = neatline_mask(img)
    if nl.all():
        nl = neatline_frames_mask(img)
    dark = (_lum(img) < 128).astype(np.uint8)
    h, w = dark.shape
    rule = np.zeros((h, w), bool)
    if not nl.all():
        dist = distance_transform_edt(np.pad(nl, 1, constant_values=True))[1:-1, 1:-1]  # page edge is not a border
        rule |= _rule_pixels(dark, nl & (dist <= NEATLINE_INSET_PX), None)
        # the inner line of a double frame sits deeper (1935: 65-110 px in); only a line
        # spanning a large share of the page side is taken there, never a street
        deep = nl & (dist > NEATLINE_INSET_PX) & (dist <= PAPER_RULE_DEEP_BAND_PX)
        rule |= _rule_pixels(dark, deep, None, round(PAPER_RULE_DEEP_MIN_FRAC * min(h, w)))
    edge = np.ones((h, w), bool)
    e = PAPER_EDGE_BAND_PX
    edge[e:h - e, e:w - e] = False
    rule |= _rule_pixels(dark, edge, PAPER_EDGE_RULE_MIN_WIDTH_PX)
    if not rule.any():
        return img
    out = img.copy()
    if img.ndim == 2:
        out[rule] = 255
    else:
        out[rule] = paper_colour(img, None if nl.all() else nl)[::-1]   # BGR
    return out


def _rule_pixels(dark: np.ndarray, band: np.ndarray, min_width: float | None,
                 min_len: int = PAPER_RULE_LEN_PX) -> np.ndarray:
    """Dark pixels of `band` near long straight near-axis segments (see erase_border_rules);
    with `min_width`, only segments whose ink is at least that thick (median along it)."""
    segs = cv2.HoughLinesP((dark & band).astype(np.uint8) * 255, 1, np.pi / 720, 200,
                           minLineLength=min_len, maxLineGap=15)
    thick = cv2.distanceTransform(dark, cv2.DIST_L2, 3) if min_width is not None else None
    near = np.zeros(dark.shape, np.uint8)
    for x1, y1, x2, y2 in (segs.reshape(-1, 4) if segs is not None else []):
        ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 90
        if min(ang, 90 - ang) > PAPER_RULE_MAX_TILT_DEG:
            continue
        reach = 31   # px across the segment: a rule's own width (and double rules)
        if thick is not None:
            n = max(2, int(np.hypot(x2 - x1, y2 - y1) // 4))
            xs = np.linspace(x1, x2, n).round().astype(int)
            ys = np.linspace(y1, y2, n).round().astype(int)
            win = [thick[max(0, y - 40):y + 41, max(0, x - 40):x + 41].max() for x, y in zip(xs, ys)]
            width = 2 * float(np.median(win))
            if width < min_width:
                continue
            reach = int(width) + 12   # a binding shadow can be far wider than a printed rule
        cv2.line(near, (int(x1), int(y1)), (int(x2), int(y2)), 1, reach)
    if not near.any():
        return np.zeros(dark.shape, bool)
    return cv2.dilate(near & dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(bool) & band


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


def warp_sheet(png: Path, t: SheetTransform, mask_boxes: list[Box], out: Path,
               paper: bool = False, resample: Callable[[np.ndarray], np.ndarray] | None = None,
               pad: int = 0) -> Path:
    """Write the transparent-paper RGBA GeoTIFF for `png` to `out` (atomically).  With
    `paper`, the scan as it looks on paper instead (make_rgba), resampled cubic so 1-bit
    linework is smoothed rather than stair-stepped; mask boxes are filled with paper rather
    than cut out, and the footprint (`<out stem>.footprint.geojson`) is the inked content
    (paper_content), which stitch draws on top of every sheet's blank paper.  `resample`, when given, takes
    the RGBA from make_rgba and returns the RGBA to warp (the sheet warp resamples the scan by its correction); the
    footprint is still traced on the page as it is, which is the frame the placement's to_world expects.

    `pad`: the warped canvas is the page grown by `pad` px on every side, the RGBA padded transparent before
    `resample` (so a resampling that moves paper past the page edge keeps it) and the control points laid over the
    canvas (`t.dense_grid` with the pad: page px from -pad, at canvas px page px + pad).  The resolution and the
    footprint are the page's, as with no pad; 0 is the page alone."""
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
    res = median_scale_ft_per_px(t, (h, w))
    if paper:   # the neatline is found on the page as printed, before its rule is erased
        excl = inset_exclusion(img, [], inset=PAPER_EDGE_INSET_PX)
        img = erase_border_rules(img)
    else:
        excl = inset_exclusion(img, mask_boxes)
    rgba = make_rgba(img, mask_boxes, excl, paper=paper)
    content_alpha = rgba[..., 3]       # the footprint is traced on the page's own frame, whatever is warped
    if pad:
        rgba = np.pad(rgba, ((pad, pad), (pad, pad), (0, 0)))     # transparent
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
            subprocess.run(
                ["gdalwarp", "-overwrite", "-tps", "-r", "cubic" if paper else "bilinear", "-t_srs", config.WORK_CRS,
                 "-tr", repr(res), repr(res), "-srcalpha", "-dstalpha", "-multi",
                 "-wo", "NUM_THREADS=ALL_CPUS", "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES",
                 "-co", "BIGTIFF=IF_SAFER", "-q", str(src), tmp_name],
                check=True, capture_output=True, text=True)
            content = paper_content(img, mask_boxes, excl) if paper else content_alpha
            _write_footprint(out.with_name(out.stem + ".footprint.geojson"), footprint_polygons(excl, content, t),
                             {"paper_rgb": list(paper_colour(img, ~excl)), "res_ft": res} if paper else None)
            os.replace(tmp_name, out)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"gdalwarp failed: {e.stderr}") from e
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
    return out


# ---------------------------------------------------------------- corrected-sheet warp

WARP_FILES = ("warped.tif", "warped.footprint.geojson", "warped_paper.tif", "warped_paper.footprint.geojson")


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


def _resampled_by(correction: Correction, interpolation: int, pad: int = 0):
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
        return cv2.remap(rgba, xs + ux, ys + uy, interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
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


def warp_with_correction(sheet: Sheet, correction: Correction | None, out_dir: Path,
                         base: SheetTransform | None = None, pad: int = 0) -> None:
    """Write warped.tif and warped_paper.tif, with their footprints, into `out_dir`: the scan resampled by the
    correction (linear for the plain warp, cubic for paper) and warped as the base placement, the footprint taken to
    the map with the base corrected.  The base is `base` where given, else the sheet's placement in data/work
    (today's).  `pad`: the warped canvas is the page grown by that many px on every side (`warp_sheet`), so paper
    the correction moves past the page edge is kept; a correction whose nodes don't reach over the canvas is refused.
    A base that carries a correction of its own is refused (only its control points would be used).  Without a
    correction, the sheet's four warp files are copied as they are (today's placement, already warped), so a base or
    a pad is refused there.  A negative pad is refused."""
    if pad < 0:
        raise ValueError(f"a negative pad ({pad} px): the canvas can only grow past the page")
    out_dir = Path(out_dir)
    if correction is None:
        if base is not None or pad:
            raise ValueError("a base placement or a pad needs a correction: without one the sheet's own warp files "
                             "(today's placement) are copied")
        out_dir.mkdir(parents=True, exist_ok=True)
        for f in WARP_FILES:
            shutil.copyfile(sheet.folder / f, out_dir / f)
        return
    if base is not None and base.correction is not None:
        raise ValueError("the base placement carries a correction of its own: the warp lays `correction` over the "
                         "base's control points alone, so the base's own correction would be dropped")
    if pad:
        _require_covers(correction, sheet.page.shape[:2], pad)
    out_dir.mkdir(parents=True, exist_ok=True)
    today = sheet.transform if base is None else base
    corrected = SheetTransform(today.gcps, today.smoothing, correction)
    placement = _PlacementForTheWarp(today, corrected)
    boxes = reading.load_page(sheet.folder / "page.json").mask_boxes
    for paper in (False, True):
        warp_sheet(sheet.folder / "page.png", placement, boxes,
                   out_dir / ("warped_paper.tif" if paper else "warped.tif"), paper=paper,
                   resample=_resampled_by(correction, cv2.INTER_CUBIC if paper else cv2.INTER_LINEAR, pad),
                   pad=pad)
