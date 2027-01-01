"""Pictures of the frame finder's outputs, for the owner's eye.

A sheet picture is the scan with its paper white and its ink in two plain colours: ink the cut keeps in `KEPT_RGB`,
ink it deletes in `DELETED_RGB`, each shaded by the ink's darkness only, nothing in between (a shrunk px takes the
colour of most of its ink).  The outline of the kept region (the fitted frame, its corner boxes and the removed
blocks' holes) is drawn on top in magenta, as straight lines: the polygons of `outline.json` simplified within
`OUTLINE_TOLERANCE` px (a px staircase along a straight fitted line becomes that line).  Where a label is given, its
frame and boxes are drawn in green, wider, beneath the outline.  Pages are shrunk (area box filter) and never enlarged.

Under `out/look/`: one picture per map page at `LONG_SIDE` (`<series>/<sheet>.png`), one mosaic per series
(`<series>.png`; a scored sheet's caption shows its shares of frame ink and label-box ink left in and of map ink
cut, from the `scores.json` of the folder drawn) and `closeups.png`, crops of `CLOSEUPS` at full scan resolution
(never shrunk).  `set_mosaic` draws every sheet of the dev or test set with its label, under `out/<set>/look/`.
"""
from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from shapely.geometry import LineString

from sfzmaps.frame import data, run, scores
from sfzmaps.frame.data import OUT, SheetId

log = logging.getLogger(__name__)

LONG_SIDE = 1400          # px, a sheet picture's longest side
MOSAIC_SIDE = 320         # px, a series mosaic tile's longest side
MOSAIC_COLUMNS = 8
CAPTION_PX = 40           # px under each tile for its two caption lines
GAP_PX = 6
FONT_PX = 14
SET_SIDE = 480            # px, a set mosaic tile's longest side
KEPT_RGB = (30, 60, 220)
DELETED_RGB = (225, 30, 30)
CONTOUR_RGB = (255, 0, 255)
LABEL_RGB = (0, 170, 0)
LABEL_WIDTH = 3           # px: the label's lines, under the 1-px outline so both show where they meet
PAPER_RGB = (255, 255, 255)
BACKGROUND_RGB = (200, 200, 200)   # around the tiles, so a page's white paper shows where it ends
OUTLINE_TOLERANCE = 1.0   # px: a straight line's px staircase lies within this of it (for drawing only)

# (series, sheet, (x0, y0, x1, y1) in page px, caption): places that have gone wrong before.
CLOSEUPS: list[tuple[str, str, tuple[int, int, int, int], str]] = [
    ("1921", "20180102094204401", (54, 82, 354, 382), "1921 thin rule and arc, top-left"),
    ("1921", "20180102094204401", (54, 1506, 354, 1806), "1921 thin rule, mid-left"),
    ("1929", "20180102100804566-p09", (1562, 740, 2179, 840), "1929 p09 Ocean Beach bar"),
    ("1948", "3", (563, 5702, 1263, 6402), "1948/3 commercial bands"),
    ("1948", "4", (680, 5000, 1160, 5800), "1948/4 Great Highway"),
    ("1948", "4", (4334, 5905, 4834, 6305), "1948/4 blocks 1724-1726 and frame bar"),
    ("1948", "8", (0, 1500, 600, 4500), "1948/8 left edge"),
    ("1948", "2", (4300, 5300, 5050, 6450), "1948/2 blank strip between the map and the right frame"),
    ("1948", "9", (3900, 3300, 4653, 4300), "1948/9 blank strip at the right edge"),
]


def _shrink(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """`a` resized (area box filter) to `size` = (width, height), float32."""
    a = np.ascontiguousarray(a, np.float32)
    if (a.shape[1], a.shape[0]) == size:
        return a
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA)


def rings(polygons: list[dict], tolerance: float = OUTLINE_TOLERANCE) -> list[list[tuple[float, float]]]:
    """Every ring (exteriors and holes) of `outline.json`'s polygons, simplified within `tolerance` px for drawing."""
    out = []
    for poly in polygons:
        for ring in [poly["exterior"], *poly["holes"]]:
            if len(ring) < 2:
                continue
            out.append([(float(x), float(y)) for x, y in LineString(ring).simplify(tolerance).coords])
    return out


def sheet_picture(lum: np.ndarray, deleted: np.ndarray, side: int = LONG_SIDE, polygons: list[dict] | None = None,
                  label: list | None = None) -> Image.Image:
    """The page in two colours (see the module), its longest side `side` px (a smaller page keeps its own size: scans
    are never enlarged); `deleted` is the cut's mask.  With `polygons` (`outline.json`'s), their simplified rings are
    drawn; without, the boundary of the shrunk mask's complement.  With `label` (polygons, each a list of (x, y) page
    px: the label's frame and boxes), it is drawn in green."""
    if deleted.shape != lum.shape:
        raise ValueError(f"deleted {deleted.shape} is not the page's shape {lum.shape}")
    h, w = lum.shape
    s = min(1.0, side / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    ink_full = np.clip(data.ink_weight(np.asarray(lum, np.float32)), 0.0, 1.0)
    ink = _shrink(ink_full, size)
    gone = _shrink(ink_full * deleted, size) > 0.5 * ink          # most of the px's ink is deleted
    colour = np.where(gone[..., None], np.array(DELETED_RGB, np.float32), np.array(KEPT_RGB, np.float32))
    ink = np.clip(ink, 0.0, 1.0)[..., None]
    rgb = (1.0 - ink) * np.array(PAPER_RGB, np.float32) + ink * colour
    if polygons is None:
        kept = _shrink(deleted.astype(np.float32), size) < 0.5
        edge = ndimage.binary_dilation(kept & ~ndimage.binary_erosion(kept, border_value=1))
        rgb[edge] = CONTOUR_RGB
    img = Image.fromarray(np.round(rgb).astype(np.uint8), "RGB")
    sx, sy = size[0] / w, size[1] / h
    draw = ImageDraw.Draw(img)
    for poly in label or []:
        pts = [(float(x) * sx, float(y) * sy) for x, y in poly]
        if len(pts) >= 2:
            draw.line(pts + pts[:1], fill=LABEL_RGB, width=LABEL_WIDTH, joint="curve")
    if polygons is not None:
        for ring in rings(polygons):
            draw.line([(x * sx, y * sy) for x, y in ring], fill=CONTOUR_RGB, width=1)
    return img


def _font() -> ImageFont.ImageFont:
    return ImageFont.load_default(size=FONT_PX)


def _load_outputs(out: Path, sid: SheetId) -> tuple[np.ndarray, list[dict] | None] | None:
    """(deleted, the outline's polygons or None) of a page, or None (logged) when it has no outputs."""
    d = run.sheet_dir(out, sid)
    if not (d / run.OUTSIDE_PNG).exists():
        log.info("no outputs for %s/%s; left out of the pictures", *sid)
        return None
    with Image.open(d / run.OUTSIDE_PNG) as im:
        deleted = np.asarray(im.convert("L")) > 0
    f = d / run.OUTLINE_FILE
    polygons = json.loads(f.read_text())["polygons"] if f.exists() else None
    return deleted, polygons


def _scored(out: Path) -> dict[SheetId, dict]:
    """Each scored sheet's shares (`scores.pooled_split` of its split scores) from `out/scores.json`, if any."""
    path = out / run.SCORES_FILE
    if not path.exists():
        return {}
    return {(r["series"], r["sheet"]): scores.pooled_split([r["split"]]) for r in json.loads(path.read_text())["sheets"]}


def _lines_px(n: int) -> int:
    """The height of `n` caption lines (two: `CAPTION_PX`)."""
    return n * (FONT_PX + 4) + 4


def _mosaic(tiles: list[tuple[Image.Image, Sequence[str]]], side: int, columns: int, path: Path,
            title: Sequence[str] = ()) -> Path:
    """The tiles on a grid of `columns`, each cell side x side plus its caption lines (at least two lines' room),
    under the `title` lines."""
    font = _font()
    cols = max(1, min(columns, len(tiles)))
    rows = max(1, math.ceil(len(tiles) / cols))
    caption = _lines_px(max([2, *(len(c) for _, c in tiles)]))
    top = _lines_px(len(title)) if title else 0
    cell_w, cell_h = side + GAP_PX, side + caption + GAP_PX
    canvas = Image.new("RGB", (cols * cell_w + GAP_PX, top + rows * cell_h + GAP_PX), BACKGROUND_RGB)
    draw = ImageDraw.Draw(canvas)
    for k, line in enumerate(title):
        draw.text((GAP_PX, 2 + k * (FONT_PX + 4)), line, fill=(0, 0, 0), font=font)
    for i, (img, lines) in enumerate(tiles):
        x, y = GAP_PX + (i % cols) * cell_w, top + GAP_PX + (i // cols) * cell_h
        canvas.paste(img, (x, y))
        for k, line in enumerate(lines):
            draw.text((x, y + side + 2 + k * (FONT_PX + 4)), line, fill=(0, 0, 0), font=font)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    canvas.save(tmp, compress_level=1)
    tmp.replace(path)
    return path


def _resize_tile(im: Image.Image) -> Image.Image:
    w, h = im.size
    s = min(1.0, MOSAIC_SIDE / max(h, w))
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return im.copy() if (w, h) == size else im.resize(size, Image.BOX)


def _write_sheet_picture(out: Path, sid: SheetId, lum: np.ndarray, deleted: np.ndarray,
                         polygons: list[dict] | None = None) -> tuple[Path, Image.Image]:
    full = out / "look" / sid[0] / f"{sid[1]}.png"
    full.parent.mkdir(parents=True, exist_ok=True)
    tmp = full.with_name(full.stem + ".tmp.png")
    img = sheet_picture(lum, deleted, LONG_SIDE, polygons)
    img.save(tmp, compress_level=1)
    tmp.replace(full)
    return full, img


def save_sheet_picture(out: Path, sid: SheetId, lum: np.ndarray, deleted: np.ndarray,
                       polygons: list[dict] | None = None) -> Path:
    """Save `out/look/<series>/<sheet>.png` at `LONG_SIDE` atomically while `lum` and `deleted` are already in RAM."""
    full, _ = _write_sheet_picture(out, sid, lum, deleted, polygons)
    return full


def _mosaic_tile_from_full(full: Path) -> Image.Image:
    with Image.open(full) as im:
        im.load()
        return _resize_tile(im)


def _render_mosaic_page(sid: SheetId, page: Path, out: Path, sc: dict | None) -> tuple[SheetId, Image.Image, str] | None:
    """Worker for `series_mosaics`: reuse fresh `out/look/<series>/<sheet>.png` written during `_decide` (avoiding a
    redundant 44 MP PNG decode), or render from `page.png` + `outside.png` when missing, stale, or unreadable."""
    d = run.sheet_dir(out, sid)
    outside = d / run.OUTSIDE_PNG
    if not outside.exists():
        log.info("no outputs for %s/%s; left out of the pictures", *sid)
        return None
    line2 = ("" if sc is None else f"frame {scores.percent(sc['frame_left_share'])} boxes "
             f"{scores.percent(sc['box_left_share'])} cut "
             f"{scores.percent(sc['map_cut_frame_share'] + sc['map_cut_boxes_share'])}")
    full = out / "look" / sid[0] / f"{sid[1]}.png"
    outline = d / run.OUTLINE_FILE
    newest_out = max(outside.stat().st_mtime_ns, outline.stat().st_mtime_ns if outline.exists() else 0)
    if full.exists() and full.stat().st_mtime_ns >= newest_out:
        try:
            return sid, _mosaic_tile_from_full(full), line2
        except (OSError, ValueError):
            log.warning("unreadable %s; re-rendering from page scan", full)
    loaded = _load_outputs(out, sid)
    if loaded is None:
        return None
    lum = data.load_luminance(page)
    deleted, polygons = loaded
    _, img = _write_sheet_picture(out, sid, lum, deleted, polygons)
    return sid, _resize_tile(img), line2


def _render_mosaic_item(item: tuple[SheetId, Path, dict | None], out: Path) -> tuple[SheetId, Image.Image, str] | None:
    return _render_mosaic_page(item[0], item[1], out, item[2])


def series_mosaics(out: Path = OUT, only: set[str] | None = None) -> list[Path]:
    """One mosaic per series under `out/look/` of every map page that has outputs (see the module); each page's own
    picture is saved beside it.  `only`: these series alone (the others' pictures are left as they are)."""
    scored = _scored(out)
    by_series: dict[str, list[SheetId]] = {}
    for sid in data.map_pages(data.PAGE_KINDS, data.WORK):
        if only is None or sid[0] in only:
            by_series.setdefault(sid[0], []).append(sid)
    items = [(sid, data.page_path(*sid, work=data.WORK), scored.get(sid))
             for series in sorted(by_series) for sid in by_series[series]]
    rendered = run.pool_map(_render_mosaic_item, items, out)
    tiles_by_series: dict[str, list[tuple[Image.Image, Sequence[str]]]] = {s: [] for s in by_series}
    for res in rendered:
        if res is not None:
            sid, tile, line2 = res
            tiles_by_series[sid[0]].append((tile, (sid[1], line2)))
    paths = []
    for series in sorted(by_series):
        tiles = tiles_by_series[series]
        if not tiles:
            log.info("series %s has no outputs; no mosaic", series)
            continue
        paths.append(_mosaic(tiles, MOSAIC_SIDE, MOSAIC_COLUMNS, out / "look" / f"{series}.png"))
        log.info("mosaic %s: %d pages", paths[-1], len(tiles))
    return paths


def _caption(line: str) -> list[str]:
    """A `run.sheet_line` broken at its separators: the sheet, then each of its shares."""
    name, rest = line.split(": ", 1)
    return [name, *rest.split(" | ")]


def set_mosaic(out: Path, name: str) -> Path:
    """`out/<name>/look/<name>-set.png`: every sheet of the dev or test set (`name` is `run.DEV_DIR` or
    `run.TEST_DIR`, the sheets of its `scores.json`, the cuts of its outputs) at `SET_SIDE`, each with its training
    or test label in green and captioned with its `run.format_split` line; the set's header and pooled lines on top.
    A sheet with no outputs is skipped (logged)."""
    where = out / name
    result = json.loads((where / run.SCORES_FILE).read_text())
    root = data.LABELS if name == run.DEV_DIR else data.TEST_LABELS
    tiles = []
    for row in result["sheets"]:
        sid = (row["series"], row["sheet"])
        loaded = _load_outputs(where, sid)
        if loaded is None:
            continue
        deleted, polygons = loaded
        lum = data.load_luminance(data.page_path(*sid, work=data.WORK))
        label = data.load_label(*sid, root=root) + data.load_remove(*sid, root=root)
        tiles.append((sheet_picture(lum, deleted, SET_SIDE, polygons, label), _caption(run.sheet_line(row))))
    lines = run.format_split(result).splitlines()
    path = _mosaic(tiles, SET_SIDE, MOSAIC_COLUMNS, where / "look" / f"{name}-set.png",
                   title=(lines[0], lines[-1]))
    log.info("set mosaic %s: %d sheets", path, len(tiles))
    return path


def _shifted(polygons: list[dict], dx: float, dy: float) -> list[dict]:
    return [{"exterior": [(x - dx, y - dy) for x, y in p["exterior"]],
             "holes": [[(x - dx, y - dy) for x, y in r] for r in p["holes"]]} for p in polygons]


def closeups(out: Path = OUT, items=CLOSEUPS) -> Path:
    """`out/look/closeups.png`: each crop of `items` at the scan's own resolution (`sheet_picture`: kept and deleted
    ink in their two colours, the kept region's outline drawn), captioned, stacked.  A page with no outputs is
    skipped (logged)."""
    font = _font()
    panels = []
    for series, sheet, (x0, y0, x1, y1), caption in items:
        sid = (series, sheet)
        loaded = _load_outputs(out, sid)
        if loaded is None:
            continue
        deleted, polygons = loaded
        lum = data.load_luminance(data.page_path(*sid, work=data.WORK))
        h, w = lum.shape
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            log.info("%s lies outside %s/%s; skipped", caption, *sid)
            continue
        img = sheet_picture(lum[y0:y1, x0:x1], deleted[y0:y1, x0:x1], max(x1 - x0, y1 - y0),
                            _shifted(polygons or [], x0, y0))
        panels.append((img, f"{caption} ({series}/{sheet} x {x0}-{x1}, y {y0}-{y1})"))
    width = max([img.width for img, _ in panels], default=GAP_PX + 200)
    height = sum(img.height + CAPTION_PX + GAP_PX for img, _ in panels) + GAP_PX
    canvas = Image.new("RGB", (width + 2 * GAP_PX, max(height, CAPTION_PX)), BACKGROUND_RGB)
    draw = ImageDraw.Draw(canvas)
    if not panels:
        draw.text((GAP_PX, GAP_PX), "no close-up page has outputs", fill=(0, 0, 0), font=font)
    y = GAP_PX
    for img, caption in panels:
        draw.text((GAP_PX, y + 2), caption, fill=(0, 0, 0), font=font)
        y += CAPTION_PX
        canvas.paste(img, (GAP_PX, y))
        y += img.height + GAP_PX
    path = out / "look" / "closeups.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    canvas.save(tmp)
    tmp.replace(path)
    return path
