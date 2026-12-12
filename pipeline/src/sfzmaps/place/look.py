"""Pictures of a placed series and of a published tile layer, for the eye (`sfzmaps place look`).

Pictures of a placed series (`sfzmaps place look`, below the line "a placed series on today's map"): the scan warped
onto today's map, north up, in a `Window` of world ft (EPSG:2227), with today's official block outlines drawn bright,
thick and on their own pixels on top (`draw_lines`: a picture px (c, r) spans world x0 + [c, c + 1) ft across, so a
world point lands at px (x - x0) / ft - 0.5, the px centres at +0.5), a title band whose first line says RESULT, and
two panels side by side for comparing placements.  `series_pictures` draws a series from its `warp/<S>/<sheet>/`
files (the warped paper the tiles are built from).  Every number in
this part is display only: it decides nothing about a placement.

Pictures of a published tile layer (`sfzmaps place look --before/--after`, below the line "a published tile layer on
today's map"): a `.pmtiles` archive's raster tiles as the site serves them, on their own web-mercator pixel grid
(`TileWindow`), with the same outlines projected onto it, the layer published today beside the one built from the new
placement, and a ring where the two differ visibly."""
import csv
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import shapely

from sfzmaps import config


# --------------------------------------------------------------------------- a placed series on today's map

LIMIT_PX = 7600                  # engineering: display only, a picture's longer side at most (the owner's 8,000 px
                                 # less the title band)
TITLE_PX = 8000 - LIMIT_PX - 1   # engineering: display only, the title band's height at most on a LIMIT_PX-tall
                                 # picture (a shorter picture's band may be taller, the whole still under 8,000 px)
OF_STREET = 0.25                 # engineering: display only, today's outlines a quarter of a street wide ...
OUTLINE_MIN_PX, OUTLINE_MAX_PX = 2, 5   # engineering: display only, ... held to 2-5 px (bold, narrower than a street)
CAP_OF_SIDE = 1 / 150            # engineering: display only, text capitals this share of the picture's width ...
MIN_CAP_PX = 16                  # engineering: display only, ... and never smaller than this
TITLE_CAPS = 1.3                 # engineering: display only, the title's capitals against the other lines'
LINE_GAP_CAPS = 0.7              # engineering: display only, space between text lines, in capital heights
HERSHEY_CAP = 22.0               # engineering: display only, a capital's height in px at cv2's simplex font, scale 1
PANEL_GAP_PX = 40                # engineering: display only, white between two panels
PIECE_PX = 16.0                  # engineering: display only, outlines are drawn in pieces at most this long (each
                                 # piece's pixels are found in one square around it)
PIECES_AT_ONCE = 20_000          # engineering: memory only, pieces drawn at a time (the result is the same)
MARK_RADIUS_PX = 60              # engineering: display only, the ring marking a place to look at
COLOURS = {                      # engineering: display only, every colour the pictures use (BGR)
    "today": (0, 0, 235),        # today's block outlines: bright red
    "uncovered": (205, 205, 205),  # ground no sheet covers: light grey
    "mark": (0, 140, 255),       # a ring marking where to look: orange
    "text": (0, 0, 0),
    "band": (255, 255, 255),
    "ink": (0, 0, 0),            # a sheet's printing, when sheets are not told apart: black
    "unprinted": (255, 255, 255),  # the published ink layer's paper with nothing printed: white
}
JPEG_QUALITY = 88                # engineering: display only
INKED_DARKNESS = 0.5             # engineering: display only, a px counts as printed ink for a legend when darker than
                                 # mid-grey (it decides nothing but which sheets a legend lists)
FONT = cv2.FONT_HERSHEY_SIMPLEX    # engineering: display only, the text face


@dataclass(frozen=True)
class Window:
    """A north-up picture of the world: px (c, r) spans world x in x0 + ft_per_px * [c, c + 1) and y in
    y1 - ft_per_px * [r, r + 1) (EPSG:2227 ft)."""
    x0: float
    y1: float
    ft_per_px: float
    W: int
    H: int

    @property
    def box(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) world ft"""
        return (self.x0, self.y1 - self.H * self.ft_per_px, self.x0 + self.W * self.ft_per_px, self.y1)

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        """world ft (n, 2) -> picture px (n, 2) whose whole numbers are px centres (cv2's)"""
        xy = np.atleast_2d(np.asarray(xy, float))
        return np.c_[(xy[:, 0] - self.x0) / self.ft_per_px - 0.5, (self.y1 - xy[:, 1]) / self.ft_per_px - 0.5]


def window_for(box_ft: tuple[float, float, float, float], ft_per_px: float, limit: int = LIMIT_PX) -> Window:
    """The window over `box_ft` (x0, y0, x1, y1) at `ft_per_px` (the finest sheet's own scale there: never finer),
    coarsened only as far as keeping both sides at most `limit` px needs."""
    x0, y0, x1, y1 = (float(v) for v in box_ft)
    ft = max(float(ft_per_px), max(x1 - x0, y1 - y0) / limit)
    return Window(x0, y1, ft, min(limit, max(1, math.ceil((x1 - x0) / ft))),
                  min(limit, max(1, math.ceil((y1 - y0) / ft))))


def outline_px(street_ft: float, ft_per_px: float) -> int:
    """today's outlines' width: OF_STREET of a street (`street_ft`, the stage's measured street width) at the
    picture's scale, held to OUTLINE_MIN_PX..OUTLINE_MAX_PX"""
    return int(round(min(OUTLINE_MAX_PX, max(OUTLINE_MIN_PX, OF_STREET * street_ft / ft_per_px))))


@lru_cache(maxsize=2)
def _lots(series: str | None):
    from sfzmaps.districts import read
    return read.load_parcels(year=read.series_year(series) if series else None)


def block_outlines(box_ft: tuple[float, float, float, float], series: str | None = None) -> list[np.ndarray]:
    """Today's official block outlines touching `box_ft` (x0, y0, x1, y1): the lots (`districts.read.load_parcels`;
    with `series`, the lots of the series' year, the ones the warp fits against) touching the box, dissolved by
    `block_num`, each outline (n, 2) in world ft (EPSG:2227)."""
    lots = _lots(series)
    near = lots.iloc[lots.sindex.query(shapely.box(*box_ft), predicate="intersects")]
    out = []
    for g in near.dissolve(by="block_num").geometry:
        for ring in shapely.get_parts(shapely.boundary(g)):
            out.append(shapely.get_coordinates(ring))
    return out


def block_lines(win: Window, series: str | None = None) -> list[np.ndarray]:
    """Today's official block outlines in the window (`block_outlines`), each in picture px (`Window.to_px`)."""
    return [win.to_px(q) for q in block_outlines(win.box, series)]


def _pieces(lines: list[np.ndarray]) -> np.ndarray:
    """(n, 4) the lines' segments (ax, ay, bx, by), each cut into pieces at most PIECE_PX long"""
    segs = [np.c_[q[:-1], q[1:]] for q in (np.asarray(q, float).reshape(-1, 2) for q in lines) if len(q) >= 2]
    if not segs:
        return np.zeros((0, 4))
    s = np.concatenate(segs)
    s = s[np.isfinite(s).all(1)]
    n = np.maximum(1, np.ceil(np.hypot(s[:, 2] - s[:, 0], s[:, 3] - s[:, 1]) / PIECE_PX)).astype(int)
    k = np.repeat(np.arange(len(s)), n)
    j = np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n)
    t0, t1 = (j / n[k])[:, None], ((j + 1) / n[k])[:, None]
    a, d = s[k, :2], s[k, 2:] - s[k, :2]
    return np.c_[a + t0 * d, a + t1 * d]


def line_cover(shape: tuple[int, int], lines: list[np.ndarray], width_px: float) -> np.ndarray:
    """(H, W) float32 in 0..1: how much of each px a line `width_px` wide along `lines` (picture px, whole numbers at
    px centres) covers, by the distance d of the px centre from the line: 1 - clip(d - (width_px / 2 - 0.5), 0, 1)
    (a px wholly inside is 1, one the edge halves is 1/2)."""
    H, W = shape
    cover = np.zeros(H * W, np.float32)
    r = width_px / 2 + 0.5
    p = _pieces(lines)
    lo = np.minimum(p[:, :2], p[:, 2:]) - r
    hi = np.maximum(p[:, :2], p[:, 2:]) + r
    p = p[(hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] <= W - 1) & (lo[:, 1] <= H - 1)]
    side = int(math.ceil(PIECE_PX + 2 * r)) + 2
    step = np.arange(side, dtype=float)
    for i in range(0, len(p), PIECES_AT_ONCE):
        q = p[i:i + PIECES_AT_ONCE]
        a, b = q[:, None, None, :2], q[:, None, None, 2:]
        ox = np.floor(np.minimum(q[:, 0], q[:, 2]) - r)
        oy = np.floor(np.minimum(q[:, 1], q[:, 3]) - r)
        gx = (ox[:, None, None] + step[None, None, :]) + 0 * step[None, :, None]
        gy = (oy[:, None, None] + step[None, :, None]) + 0 * step[None, None, :]
        d = b - a
        dd = np.maximum((d ** 2).sum(-1), 1e-12)
        t = np.clip(((gx - a[..., 0]) * d[..., 0] + (gy - a[..., 1]) * d[..., 1]) / dd, 0.0, 1.0)
        dist = np.hypot(gx - (a[..., 0] + t * d[..., 0]), gy - (a[..., 1] + t * d[..., 1]))
        c = np.clip(r - dist, 0.0, 1.0).astype(np.float32)
        ok = (c > 0) & (gx >= 0) & (gx <= W - 1) & (gy >= 0) & (gy <= H - 1)
        np.maximum.at(cover, (gy[ok] * W + gx[ok]).astype(np.int64), c[ok])
    return cover.reshape(H, W)


def draw_lines(rgb: np.ndarray, lines: list[np.ndarray], width_px: float, colour, where: np.ndarray | None = None
               ) -> np.ndarray:
    """`rgb` with `lines` (picture px) drawn `width_px` wide in `colour` (in rgb's own channel order), blended by
    `line_cover`; with `where`, only on those px.  Returns a new array."""
    a = line_cover(rgb.shape[:2], lines, width_px)
    if where is not None:
        a = a * where
    a = a[..., None]
    return np.round(rgb * (1.0 - a) + np.asarray(colour, np.float32) * a).astype(np.uint8)


def ring(rgb: np.ndarray, centre_px, width_px: int, radius_px: int = MARK_RADIUS_PX, colour=None) -> np.ndarray:
    """a ring round `centre_px` (picture px) marking where to look (orange), drawn in place"""
    c = tuple(int(round(v)) for v in np.asarray(centre_px, float).ravel()[:2])
    cv2.circle(rgb, c, int(radius_px), COLOURS["mark"] if colour is None else colour, int(width_px), cv2.LINE_AA)
    return rgb


def render_rasters(paths: list[Path], win: Window) -> tuple[np.ndarray, np.ndarray]:
    """The georeferenced RGBA rasters (each a `warped_paper.tif` or `warped.tif`) stacked as the paper tile layer
    stacks them (`stitch.build_vrt`), the later ones on top: first every raster whole (its own alpha, blank map inside
    the printed frame included), then over them every raster again cut to its footprint (`<name>.footprint.geojson`
    beside it, when there is one: the outline of its inked content), so that one sheet's blank paper never hides a
    neighbour's ink.  Each is resampled into the window (area average where the window is coarser than the raster,
    bilinear otherwise; colour carried with its alpha).  Grey where no raster's paper reaches; unlike the tile layer,
    no plain-paper backing is drawn, so a real gap between two sheets shows grey.
    -> (BGR uint8 (H, W, 3), covered bool (H, W): some raster's paper there, alpha over one half)."""
    import rasterio
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    ft = win.ft_per_px
    # colour premultiplied by alpha, then alpha: every raster whole, and every raster cut to its footprint; each the
    # later ones over the earlier, so the cut stack over the whole stack is the tile layer's order ("over" associates)
    whole = np.zeros((4, win.H, win.W), np.float32)
    inked = np.zeros((4, win.H, win.W), np.float32)
    dst_t = from_origin(win.x0, win.y1, ft, ft)
    x0, y0, x1, y1 = win.box
    for path in paths:
        with rasterio.open(path) as src:
            b = src.bounds
            if b.right <= x0 or b.left >= x1 or b.top <= y0 or b.bottom >= y1:
                continue
            arr = src.read().astype(np.float32)
            a = arr[3] / 255.0
            src_t, crs = src.transform, src.crs
            how = Resampling.average if ft > min(src.res) else Resampling.bilinear
        pm = np.concatenate([arr[:3] * a, a[None]])
        out = np.zeros((4, win.H, win.W), np.float32)
        reproject(pm, out, src_transform=src_t, src_crs=crs, dst_transform=dst_t, dst_crs=crs, resampling=how,
                  src_nodata=None, dst_nodata=None)
        out[3] = np.clip(out[3], 0.0, 1.0)
        whole *= 1.0 - out[3]
        whole += out
        cut = Path(path).with_suffix(".footprint.geojson")
        if cut.is_file():
            doc = json.loads(cut.read_text())
            inside = rasterize([(f["geometry"], 1) for f in doc["features"]], out_shape=(win.H, win.W),
                               transform=dst_t, fill=0, dtype="uint8") > 0
            out *= inside
        inked *= 1.0 - out[3]
        inked += out
    inked += whole * (1.0 - inked[3])
    grey = np.asarray(COLOURS["uncovered"][::-1], np.float32)[:, None, None]
    rgb = np.clip(np.round(inked[:3] + grey * (1.0 - inked[3])), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(rgb[::-1].transpose(1, 2, 0)), inked[3] > 0.5


def _cap_scale(cap_px: float) -> tuple[float, int]:
    """cv2 scale and stroke for capitals `cap_px` tall (bold)"""
    return cap_px / HERSHEY_CAP, max(2, int(round(cap_px / 9)))


def _wrap(text: str, scale: float, thick: int, width: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split(" "):
        trial = word if not cur else f"{cur} {word}"
        if cv2.getTextSize(trial, FONT, scale, thick)[0][0] <= width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur]


def _band(width: int, title: str, lines: list[str], cap: float) -> np.ndarray:
    ts, tt = _cap_scale(TITLE_CAPS * cap)
    ls, lt = _cap_scale(cap)
    rows = [(s, ts, tt) for s in _wrap(title, ts, tt, width - 40)]
    for text in lines:
        rows += [(s, ls, lt) for s in _wrap(text, ls, lt, width - 40)]
    caps = [cv2.getTextSize("H", FONT, sc, th)[0][1] for _, sc, th in rows]
    gap = int(math.ceil(LINE_GAP_CAPS * cap))
    band = np.full((sum(caps) + gap * (len(rows) + 1), width, 3), COLOURS["band"], np.uint8)
    y = gap
    for (s, sc, th), c in zip(rows, caps, strict=True):
        y += c
        cv2.putText(band, s, (20, y), FONT, sc, COLOURS["text"], th, cv2.LINE_AA)
        y += gap
    return band


def titled(rgb: np.ndarray, title: str, lines: list[str]) -> np.ndarray:
    """`rgb` under a white band: the title (it must start "RESULT:") then each of `lines`, wrapped to the width, the
    capitals CAP_OF_SIDE of the width (at least MIN_CAP_PX), made smaller only as far as keeping the whole under
    8,000 px needs."""
    if not title.startswith("RESULT:"):
        raise ValueError(f"a picture's title starts with \"RESULT:\", not {title[:20]!r}")
    room = max(TITLE_PX, 7999 - rgb.shape[0])
    cap = max(MIN_CAP_PX, CAP_OF_SIDE * rgb.shape[1])
    band = _band(rgb.shape[1], title, lines, cap)
    while band.shape[0] > room and cap > 4:
        cap *= 0.9
        band = _band(rgb.shape[1], title, lines, cap)
    return np.vstack([band, rgb])


def _label_cap(width: int) -> float:
    """the panel labels' capital height on a pair `width` px wide in all"""
    return max(MIN_CAP_PX, 1.5 * CAP_OF_SIDE * width)


def label_px(width: int) -> int:
    """the height of the labels `side_by_side` puts over a pair `width` px wide in all"""
    return int(2.2 * _label_cap(width))


def side_by_side(left: np.ndarray, right: np.ndarray, labels: tuple[str, str]) -> np.ndarray:
    """two panels of the same height side by side, PANEL_GAP_PX of white between, each under its label in large
    capitals"""
    width = left.shape[1] + right.shape[1] + PANEL_GAP_PX
    cap = _label_cap(width)
    sc, th = _cap_scale(cap)
    out = []
    for img, text in zip((left, right), labels, strict=True):
        lab = np.full((label_px(width), img.shape[1], 3), COLOURS["band"], np.uint8)
        cv2.putText(lab, text, (10, int(1.6 * cap)), FONT, sc, COLOURS["text"], th, cv2.LINE_AA)
        out.append(np.vstack([lab, img]))
    gap = np.full((out[0].shape[0], PANEL_GAP_PX, 3), COLOURS["band"], np.uint8)
    return np.hstack([out[0], gap, out[1]])


def save(img: np.ndarray, path: Path) -> Path:
    """write a picture, JPEG (JPEG_QUALITY) or PNG by the path's suffix, refusing one 8,000 px or more on a side"""
    if max(img.shape[:2]) >= 8000:
        raise ValueError(f"{path}: {img.shape[1]} x {img.shape[0]} px, over the owner's 8,000 px")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    jpeg = path.suffix.lower() in (".jpg", ".jpeg")
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY] if jpeg else [])
    return path


def district_box_ft(name: str) -> tuple[float, float, float, float]:
    """an inputs/districts.csv box in EPSG:2227 ft (x0, y0, x1, y1)"""
    from pyproj import Transformer

    from sfzmaps.place import inputs as place_inputs
    w, s, e, n = place_inputs.names()[name]
    xs, ys = Transformer.from_crs("EPSG:4326", "EPSG:2227", always_xy=True).transform([w, w, e, e], [s, n, s, n])
    return min(xs), min(ys), max(xs), max(ys)


def sheet_name(series: str, sheet: str, seen: shapely.Geometry | None = None) -> str:
    """a sheet by its area, as the owner knows it: two neighbourhoods its inputs/page_kinds.csv row names
    (inputs/districts.csv's `covers`, up to the first comma), the last six figures of its id in brackets.  With `seen`
    (the part of the sheet a picture shows, world ft), the two whose district boxes cover most of it; else, or when
    none falls in it, the row's first two."""
    from sfzmaps.place import inputs as place_inputs
    ann = place_inputs.annotations().get(f"{series}/{sheet}", [])
    with open(config.INPUTS_DIR / "districts.csv", newline="") as f:
        covers = {r["district"]: r["covers"].split(",")[0].strip() for r in csv.DictReader(f)}
    names = [n for n in ann if n in covers]
    if seen is not None and not seen.is_empty:
        share = {n: shapely.box(*district_box_ft(n)).intersection(seen).area for n in names}
        inside = sorted((n for n in names if share[n] > 0), key=lambda n: -share[n])
        names = inside or names
    areas = [covers[n].removeprefix("The ") for n in names[:2]]
    return f"the {' and '.join(areas)} sheet ({sheet[-6:]})" if areas else f"sheet {sheet}"


def red_legend(series: str | None) -> str:
    """what the red lines are, as `block_lines` loads them: today's lots, or with a series, today's lots with those
    retired since the series' year put back (and their successors taken out) where the lot records show it; lots with
    no recorded history stay as they are today, so streets laid out after that year can appear"""
    from sfzmaps.districts import read
    year = read.series_year(series) if series else None
    if year is None:
        return "Red: today's block outlines, from the city's lot records."
    y = int(year)
    return (f"Red: block outlines from today's city lot records, with lots retired since {y} put back where the "
            f"records show it (so some streets laid out after {y} are drawn too).")


def _paper(root: Path, series: str) -> dict[str, Path]:
    folder = Path(root) / "warp" / series
    return {d.name: d / "warped_paper.tif" for d in sorted(folder.iterdir()) if (d / "warped_paper.tif").is_file()}


def measured_street_ft(root: Path, series: str) -> float:
    """Measured street width (ft) from `stitch/<series>/warp.json` (falling back to legacy `whole/fit.json`)."""
    root = Path(root)
    candidates = (root / "stitch" / series / "warp.json", root / "stitch" / series / "whole" / "fit.json")
    for p in candidates:
        if p.is_file():
            doc = json.loads(p.read_text())
            if doc.get("street_ft") is not None:
                return float(doc["street_ft"])
    raise ValueError(f"{candidates[0]}: no measured street for the outlines' width (run warp-{series}, or give "
                     "--root a placement folder)")


def series_pictures(series: str, root: Path, out: Path, label: str | None = None, ext: str = "jpg") -> list[Path]:
    """`out/overview.<ext>`, the whole series, and `out/<sheet>.<ext>`, each sheet alone over its own ground: each
    sheet's `root/warp/<S>/<sheet>/warped_paper.tif` (the scan's paper as the tiles are built from it) at the finest
    sheet's own scale there (coarsened only to stay under LIMIT_PX), today's block outlines on top where a sheet
    covers the ground, bright red and `outline_px` of the stage's measured street (`stitch/<S>/warp.json`)."""
    import rasterio

    root, out = Path(root), Path(out)
    label = label or root.name
    paper = _paper(root, series)
    if not paper:
        raise ValueError(f"{root / 'warp' / series}: no placed sheet (no warped_paper.tif)")
    street_ft = measured_street_ft(root, series)
    bounds, res = {}, {}
    for sheet, p in paper.items():
        with rasterio.open(p) as src:
            bounds[sheet], res[sheet] = tuple(src.bounds), float(min(src.res))
    b = np.array([(x0, y0, x1, y1) for x0, y0, x1, y1 in bounds.values()])
    look_at = ("Look at: do the scan's printed block lines sit on the red lines? Where two sheets meet, does a street "
               "printed on both line up?")
    legend = red_legend(series) + " Grey ground: no sheet there."
    written = []
    win = window_for((b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()), min(res.values()))
    img, cov = render_rasters(list(paper.values()), win)
    img = draw_lines(img, block_lines(win, series), outline_px(street_ft, win.ft_per_px), COLOURS["today"], cov)
    written.append(save(titled(img, f"RESULT: {series} map placed on today's blocks by the pipeline's {label} run: "
                                    "every sheet",
                               [legend, look_at]), out / f"overview.{ext}"))
    for sheet, p in paper.items():
        win = window_for(bounds[sheet], res[sheet])
        img, cov = render_rasters([p], win)
        img = draw_lines(img, block_lines(win, series), outline_px(street_ft, win.ft_per_px), COLOURS["today"], cov)
        written.append(save(titled(img, f"RESULT: {series} map, {sheet_name(series, sheet)}, placed on today's "
                                        f"blocks by the pipeline's {label} run",
                                   [legend, "Look at: do the scan's printed block lines sit on the red lines "
                                            "all over the sheet, out to its edges?"]), out / f"{sheet}.{ext}"))
    return written


# --------------------------------------------------------------------------- a published tile layer on today's map

RASTER_TILES = ("PNG", "JPEG", "WEBP")   # the tile types cv2 decodes (the pipeline publishes WEBP)


@dataclass(frozen=True)
class TileWindow:
    """A north-up picture on a tile archive's own pixel grid at `zoom` (web mercator, EPSG:3857): px (c, r) spans
    x in x0 + m_per_px * [c, c + 1) and y in y1 - m_per_px * [r, r + 1) (metres), as `Window` does in ft."""
    x0: float
    y1: float
    m_per_px: float
    W: int
    H: int
    zoom: int

    @property
    def box(self) -> tuple[float, float, float, float]:
        """(x0, y0, x1, y1) web-mercator metres"""
        return (self.x0, self.y1 - self.H * self.m_per_px, self.x0 + self.W * self.m_per_px, self.y1)

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        """web-mercator metres (n, 2) -> picture px (n, 2) whose whole numbers are px centres (cv2's)"""
        xy = np.atleast_2d(np.asarray(xy, float))
        return np.c_[(xy[:, 0] - self.x0) / self.m_per_px - 0.5, (self.y1 - xy[:, 1]) / self.m_per_px - 0.5]


def _half_world_m() -> float:
    """half the web-mercator world's width (m): pi times EPSG:3857's sphere radius"""
    from pyproj import CRS
    return math.pi * CRS("EPSG:3857").ellipsoid.semi_major_metre


def _tiles(archive: Path):
    """(open file, header, metadata, tile side px, get(z, x, y) -> bytes | None) of a raster `.pmtiles` archive,
    read locally; refuses vector or compressed tiles.  The caller closes the file when done reading."""
    from pmtiles.reader import MmapSource, Reader, all_tiles
    from pmtiles.tile import Compression

    f = open(archive, "rb")
    try:
        src = MmapSource(f)
        reader = Reader(src)
        h = reader.header()
        if h["tile_type"].name not in RASTER_TILES or h["tile_compression"] != Compression.NONE:
            raise ValueError(f"{archive}: {h['tile_type'].name} tiles, {h['tile_compression'].name} compression; a "
                             f"picture reads uncompressed {', '.join(RASTER_TILES)} tiles")
        first = next(iter(all_tiles(src)), None)
        if first is None:
            raise ValueError(f"{archive}: no tile")
        side = cv2.imdecode(np.frombuffer(first[1], np.uint8), cv2.IMREAD_UNCHANGED).shape[1]
        return f, h, reader.metadata(), side, reader.get
    except Exception:
        f.close()
        raise


def _layer_of(archive: Path, meta: dict, series: str | None = None) -> str:
    """"paper" or "ink" from the name `stitch.publish_layer` stores in an archive ("SF zoning <S>" for the ink,
    "SF zoning <S> (paper)" for the paper); refuses any other name, or another series' archive when `series` is given"""
    name = str(meta.get("name", ""))
    for layer, end in (("paper", " (paper)"), ("ink", "")):
        s = name.removeprefix("SF zoning ").removesuffix(end) if name.startswith("SF zoning ") else ""
        if s and " " not in s and name == f"SF zoning {s}{end}":
            if series is not None and s != series:
                raise ValueError(f"{archive}: named {name!r}, an archive of series {s}, not {series}")
            return layer
    raise ValueError(f"{archive}: named {name!r}, not a published layer (\"SF zoning <series>\" or \"SF zoning "
                     "<series> (paper)\")")


def tile_layer(archive: Path, series: str | None = None) -> str:
    """"paper" or "ink": which published layer an archive is (`_layer_of`), refused unless the archive is named as
    `stitch.publish_layer` names one (of `series`, when given)"""
    f, _, meta, _, _ = _tiles(archive)
    f.close()
    return _layer_of(archive, meta, series)


def _merc_box(box_ft: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    from pyproj import Transformer
    return Transformer.from_crs("EPSG:2227", "EPSG:3857", always_xy=True).transform_bounds(*box_ft)


def _grid(box_m, zoom: int, side: int) -> tuple[int, int, int, int, float]:
    """(c0, c1, r0, r1, m_per_px): the zoom's whole-world px columns c0..c1-1 and rows r0..r1-1 covering box_m"""
    half = _half_world_m()
    m = 2 * half / (side * 2 ** zoom)
    x0, y0, x1, y1 = box_m
    return (math.floor((x0 + half) / m), math.ceil((x1 + half) / m), math.floor((half - y1) / m),
            math.ceil((half - y0) / m), m)


def tile_zoom(archive: Path, box_ft: tuple[float, float, float, float], limit: int = LIMIT_PX,
              limit_h: int | None = None) -> int:
    """the archive's largest zoom whose picture of `box_ft` is at most `limit` px wide and `limit_h` (default
    `limit`) px tall"""
    limit_h = limit if limit_h is None else limit_h
    f, h, _, side, _ = _tiles(archive)
    f.close()
    box_m = _merc_box(box_ft)
    for z in range(h["max_zoom"], h["min_zoom"] - 1, -1):
        c0, c1, r0, r1, _ = _grid(box_m, z, side)
        if c1 - c0 <= limit and r1 - r0 <= limit_h:
            return z
    raise ValueError(f"{archive}: the box {box_ft} is over {limit} px wide or {limit_h} px tall even at the archive's "
                     f"smallest zoom ({h['min_zoom']})")


def render_tiles(archive: Path, box_ft: tuple[float, float, float, float], limit: int = LIMIT_PX,
                 zoom: int | None = None, limit_h: int | None = None) -> tuple[np.ndarray, np.ndarray, TileWindow]:
    """The archive's raster tiles over `box_ft` (EPSG:2227 ft, carried to web mercator) at `zoom` (default
    `tile_zoom`: its largest whose picture is at most `limit` px wide and `limit_h` tall), decoded, on the tiles' own
    px (no resampling), cropped to the box.  Ground with no tile is grey; so is the paper layer's transparent paper
    (nothing published there: covered where its alpha is over one half); the ink layer's transparency (paper with
    nothing printed) is white.
    -> (BGR uint8 (H, W, 3), covered bool (H, W), TileWindow)."""
    zoom = tile_zoom(archive, box_ft, limit, limit_h) if zoom is None else zoom
    f, _, meta, side, get = _tiles(archive)
    try:
        paper = _layer_of(archive, meta) == "paper"
        under = np.asarray(COLOURS["uncovered"] if paper else COLOURS["unprinted"], np.float32)
        c0, c1, r0, r1, m = _grid(_merc_box(box_ft), zoom, side)
        half = _half_world_m()
        win = TileWindow(-half + c0 * m, half - r0 * m, m, c1 - c0, r1 - r0, zoom)
        img = np.empty((win.H, win.W, 3), np.uint8)
        img[:] = COLOURS["uncovered"]
        covered = np.zeros((win.H, win.W), bool)
        for ty in range(r0 // side, (r1 - 1) // side + 1):
            for tx in range(c0 // side, (c1 - 1) // side + 1):
                data = get(zoom, tx, ty)
                if data is None:
                    continue
                t = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
                if t.ndim == 2:
                    t = cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)
                kept = np.ones((side, side), bool)
                if t.shape[2] == 4:
                    a = t[..., 3:].astype(np.float32) / 255.0
                    t = np.round(t[..., :3] * a + under * (1.0 - a)).astype(np.uint8)
                    if paper:
                        kept = a[..., 0] > 0.5
                pc, pr = tx * side - c0, ty * side - r0          # the tile's first column and row in the picture
                a0, a1 = max(pc, 0), min(pc + side, win.W)
                b0, b1 = max(pr, 0), min(pr + side, win.H)
                img[b0:b1, a0:a1] = t[b0 - pr:b1 - pr, a0 - pc:a1 - pc]
                covered[b0:b1, a0:a1] = kept[b0 - pr:b1 - pr, a0 - pc:a1 - pc]
    finally:
        f.close()
    return img, covered, win


def tile_block_lines(win: TileWindow, series: str | None = None) -> list[np.ndarray]:
    """today's official block outlines (`block_outlines`) in a TileWindow, carried EPSG:2227 -> 3857 point by point,
    each in picture px"""
    from pyproj import Transformer
    box_ft = Transformer.from_crs("EPSG:3857", "EPSG:2227", always_xy=True).transform_bounds(*win.box)
    to_m = Transformer.from_crs("EPSG:2227", "EPSG:3857", always_xy=True)
    return [win.to_px(np.c_[to_m.transform(q[:, 0], q[:, 1])]) for q in block_outlines(box_ft, series)]


def ground_ft_per_px(win: TileWindow) -> float:
    """the ground one picture px spans across at the window's centre, in ft (EPSG:2227)"""
    from pyproj import Transformer
    x0, y0, x1, y1 = win.box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    xs, ys = Transformer.from_crs("EPSG:3857", "EPSG:2227", always_xy=True).transform(
        [cx, cx + win.m_per_px], [cy, cy])
    return float(math.hypot(xs[1] - xs[0], ys[1] - ys[0]))


def ring_px(outline: int) -> int:
    """the marking ring's stroke: twice today's outlines and 2 px more, as the approved-placement pictures draw it;
    display only"""
    return 2 * outline + 2


def difference_spot(left: np.ndarray, right: np.ndarray, left_covered: np.ndarray, right_covered: np.ndarray,
                    width_px: float, margin_px: int) -> tuple[tuple[int, int] | None, bool]:
    """Where two panels of the same window differ most visibly.  A px differs visibly where both panels cover the
    ground (where only one does, the other's grey already shows it), one prints there (darker than INKED_DARKNESS)
    and the other prints nothing within `width_px` of it (today's outlines' width: a shift narrower than the red line
    beside it does not show).  -> ((c, r), True): the px at least
    `margin_px` inside every edge whose disc of MARK_RADIUS_PX (the ring) holds the most such px; (None, True) when
    such px exist but no ring wholly inside the picture reaches them; (None, False) when none exist."""
    inked = [((255.0 - img.astype(np.float32).mean(axis=2)) / 255.0 > INKED_DARKNESS) & cov
             for img, cov in ((left, left_covered), (right, right_covered))]
    far = [cv2.distanceTransform((~k).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) > width_px
           for k in inked]
    differ = ((inked[0] & far[1]) | (inked[1] & far[0])) & left_covered & right_covered
    if not differ.any():
        return None, False
    H, W = differ.shape
    if 2 * margin_px >= min(H, W):
        return None, True
    d = 2 * MARK_RADIUS_PX + 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d)).astype(np.float32)
    count = cv2.filter2D(differ.astype(np.float32), -1, disc, borderType=cv2.BORDER_CONSTANT)
    inside = count[margin_px:H - margin_px, margin_px:W - margin_px]
    r, c = np.unravel_index(int(np.argmax(inside)), inside.shape)
    if inside[r, c] < 0.5:                      # counts are whole numbers: no allowed ring reaches a differing px
        return None, True
    return (int(c) + margin_px, int(r) + margin_px), True


def ground_box(where: str) -> tuple[float, float, float, float]:
    """a place's ground: four numbers "x0,y0,x1,y1" (EPSG:2227 ft), or inputs/districts.csv district names joined by
    "+" (the box round their boxes)"""
    parts = where.split(",")
    if len(parts) == 4:
        try:
            return tuple(float(v) for v in parts)
        except ValueError:
            pass
    from sfzmaps.place import inputs as place_inputs
    known = place_inputs.names()
    names = [n.strip() for n in where.split("+")]
    missing = [n for n in names if n not in known]
    if missing:
        raise ValueError(f"{where!r}: not four numbers x0,y0,x1,y1 (EPSG:2227 ft), and {', '.join(missing)} not in "
                         "inputs/districts.csv")
    boxes = np.array([district_box_ft(n) for n in names])
    return tuple(float(v) for v in (*boxes[:, :2].min(0), *boxes[:, 2:].max(0)))


def slug(name: str) -> str:
    """a place's name as a file name: lower case, words joined by hyphens"""
    return "-".join("".join(ch if ch.isalnum() else " " for ch in name.lower()).split())


def red_legend_short(series: str | None) -> str:
    """`red_legend` in one clause, for a pair's caption"""
    from sfzmaps.districts import read
    year = read.series_year(series) if series else None
    if year is None:
        return "Red: today's blocks, from the city's lot records."
    y = int(year)
    return f"Red: today's blocks, with lots retired since {y} put back (so some later streets show)."


def pair_limits() -> tuple[int, int]:
    """(width, height) px at most of each panel of a pair: half the picture's width less the gap between, and its
    full height less the panels' labels"""
    return (LIMIT_PX - PANEL_GAP_PX) // 2, LIMIT_PX - label_px(LIMIT_PX)


def published_pictures(series: str, before: Path, after: Path | None, places: list[tuple[str, tuple]],
                       street_ft: float, out: Path, ext: str = "jpg") -> list[Path]:
    """At each place (name, box_ft), the published layer `before` (today's site) with today's block outlines bright
    red and `outline_px` of `street_ft` (the stage's measured street) wide on top where a tile covers; with `after`,
    the same layer built from the new placement beside it, on the same window and zoom (each panel within
    `pair_limits`), an orange ring where the two differ most visibly (`difference_spot`), else words saying they do
    not; a title and at most two lines under it.  Writes `out/<place slug>.<ext>` (with `after`) or
    `out/<place slug>-today.<ext>` (`before` alone)."""
    layer = tile_layer(before, series)
    if after is not None and tile_layer(after, series) != layer:
        raise ValueError(f"{before} is the {layer} layer, {after} the {tile_layer(after, series)} layer: compare one "
                         "layer")
    archives = [before] if after is None else [before, after]
    limit, limit_h = (LIMIT_PX, LIMIT_PX) if after is None else pair_limits()
    ground = ("Grey: nothing published there." if layer == "paper" else
              "Grey: nothing published there; white: nothing printed.")
    written = []
    for name, box in places:
        zoom = min(tile_zoom(a, box, limit, limit_h) for a in archives)
        drawn = [render_tiles(a, box, limit, zoom, limit_h) for a in archives]
        win = drawn[0][2]
        if any(d[2] != win for d in drawn):
            raise ValueError(f"{name}: {before} and {after} tile the ground on different px grids (their tile sizes "
                             "differ); a picture compares them on one")
        lw = outline_px(street_ft, ground_ft_per_px(win))
        lines = tile_block_lines(win, series)
        panels = [draw_lines(img, lines, lw, COLOURS["today"], cov) for img, cov, _ in drawn]
        if after is None:
            pic = titled(panels[0], f"RESULT: {series} map's published {layer} layer at {name} as the site shows it "
                                    "today, on today's blocks",
                         [f"Look at: do the scan's printed block lines sit on the bold red lines? {red_legend(series)} "
                          f"{ground}"])
            written.append(save(pic, out / f"{slug(name)}-today.{ext}"))
            continue
        stroke = ring_px(lw)
        spot, differs = difference_spot(drawn[0][0], drawn[1][0], drawn[0][1], drawn[1][1], lw,
                                         MARK_RADIUS_PX + stroke)
        if spot is not None:
            for img in panels:
                ring(img, spot, stroke)
            third = ("Orange ring: where left and right differ most (printing on one side, none within a red line's "
                     "width on the other).")
        elif differs:
            third = "Left and right differ only at the picture's edges, where no ring fits."
        else:
            third = "No visible difference: no printing on one side lies more than a red line's width from the other's."
        pic = titled(side_by_side(panels[0], panels[1], ("LEFT: published today", "RIGHT: the new placement")),
                     f"RESULT: {series} published {layer} layer at {name}. Left: published today; right: the new "
                     "placement",
                     [f"Look at: do the printed block lines sit on the red lines, and where do the sides differ? "
                      f"{red_legend_short(series)} {ground}", third])
        written.append(save(pic, out / f"{slug(name)}.{ext}"))
    return written
