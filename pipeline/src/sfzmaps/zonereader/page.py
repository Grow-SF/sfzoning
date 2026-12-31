"""The merged page: every warped sheet of a series laid onto the zone reader's grid as one picture of printed ink.

Every series — 2000 included, with no fallback to legacy neatlines or per-series cut overrides — crops each sheet
using the learned frame finder's mask (`data/frame/<series>/<sheet>/outside.png`), then samples through its coupled
warp (`to_pixel` at every STEP-th grid px, bilinear between, nearest page px).  A grid px is ink where any sheet
shows ink there.

Writes atomically into `paths.PAGE_DIR`:
  ink.png       uint8, 0 = ink, 255 = paper, HEIGHT x WIDTH of the grid
  sheets.png    uint8, the number of sheets whose crop covers each grid px (0 = no sheet: not mapped)
  frames.json   each sheet's crop bounding quad, page px (x, y): top-left, top-right, bottom-right, bottom-left
"""
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from sfzmaps import config
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import grid, paths, runs

log = logging.getLogger(__name__)

STEP = 8                    # grid px between the points where the placement itself is evaluated
BAND_ROWS = 512             # grid rows laid at once (memory only: the result doesn't depend on it)
INK_BELOW = grid.INK_BELOW  # a page px darker than this (128) is ink
OUTLINE_POINTS = 80         # points along each side of the crop quad when finding where on the grid it lands


def load_page(sheet: str, series: str | None = None) -> np.ndarray:
    """A sheet's page (`data/work/<series>/<sheet>/page.png`), grayscale uint8."""
    f = config.WORK_DIR / (series or paths.SERIES) / sheet / "page.png"
    gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"can't read {f}")
    return gray


def page_shape(sheet: str, series: str | None = None) -> tuple[int, int]:
    """(height, width) of `data/work/<series>/<sheet>/page.png` read from its header without decoding pixels."""
    from PIL import Image
    f = config.WORK_DIR / (series or paths.SERIES) / sheet / "page.png"
    if not f.is_file():
        raise FileNotFoundError(f"can't read {f}")
    with Image.open(f) as im:
        w, h = im.size
    return h, w


def frame_cut_path(sheet: str, series: str | None = None) -> Path:
    """Path to the learned frame finder's cut mask (`data/frame/<series>/<sheet>/outside.png`)."""
    return config.DATA_DIR / "frame" / (series or paths.SERIES) / sheet / "outside.png"


def load_crop(sheet: str, shape: tuple[int, int] | None = None, series: str | None = None) -> np.ndarray:
    """Boolean (h, w) kept-map mask for `sheet` from the learned frame finder's `outside.png` (True = inside frame).

    Refuses missing, unreadable, wrong-shape, or empty cuts — never falls back to neatlines or legacy `page.json`."""
    f = frame_cut_path(sheet, series)
    outside = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    if outside is None:
        raise FileNotFoundError(f"missing frame cut {f}: run the `frame` stage first")
    if shape is not None and outside.shape != tuple(shape):
        raise ValueError(f"{f} is {outside.shape}, its page {tuple(shape)}")
    crop = outside == 0
    if not crop.any():
        raise ValueError(f"{f} keeps zero pixels (empty frame cut)")
    return crop


def crop_quad(crop: np.ndarray) -> np.ndarray:
    """(4, 2) float bounding quad [TL, TR, BR, BL] in page px (x, y) around the True pixels of `crop`."""
    ys, xs = np.nonzero(crop)
    if not len(xs):
        raise ValueError("crop mask is empty")
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def grid_box(transform, quad: np.ndarray, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """The grid rows and columns (r0, r1, c0, c1, ends exclusive) a sheet's crop can reach: its outline mapped to the
    grid by `transform.to_world`, STEP px wider each way, inside a grid of `shape`."""
    q = np.asarray(quad, float)
    t = np.linspace(0, 1, OUTLINE_POINTS)[:, None]
    outline = np.concatenate([q[e] + t * (q[(e + 1) % 4] - q[e]) for e in range(4)])
    cr = grid.to_grid(transform.to_world(outline))
    rows, cols = shape
    r0 = max(0, int(np.floor(cr[:, 1].min())) - STEP)
    r1 = min(rows, int(np.ceil(cr[:, 1].max())) + STEP)
    c0 = max(0, int(np.floor(cr[:, 0].min())) - STEP)
    c1 = min(cols, int(np.ceil(cr[:, 0].max())) + STEP)
    return r0, r1, c0, c1


def sheet_px(transform, crop: np.ndarray, shape: tuple[int, int], box: tuple[int, int, int, int] | None = None):
    """The page px each grid px of a sheet reads, band of grid rows by band: yields (rows, cols, on, yi, xi), where
    `rows` and `cols` are the band's slices of the grid, `on` (bool) marks the grid px whose page px is in the crop
    and `yi`, `xi` (int64) are that page px (meaningful where `on`)."""
    rows, cols = shape
    r0, r1, c0, c1 = box if box is not None else (0, rows, 0, cols)
    if r1 <= r0 or c1 <= c0:
        return
    h, w = crop.shape
    nr0, nc0 = r0 // STEP * STEP, c0 // STEP * STEP
    node_rows = np.arange(nr0, r1 - 1 + STEP, STEP)
    node_cols = np.arange(nc0, c1 - 1 + STEP, STEP)
    nc, nr = np.meshgrid(node_cols, node_rows)
    centres = grid.to_map(np.c_[nc.ravel() + 0.5, nr.ravel() + 0.5])
    grid_fn = getattr(transform, "grid_to_pixel", None)
    raw_nodes = grid_fn(centres, crop.shape) if grid_fn is not None else transform.to_pixel(centres)
    at_nodes = np.asarray(raw_nodes, float).reshape(nr.shape + (2,))
    for a0 in range(r0, r1, BAND_ROWS):
        a1 = min(r1, a0 + BAND_ROWS)
        rr, cc = np.mgrid[a0:a1, c0:c1]
        between = [(rr - nr0) / STEP, (cc - nc0) / STEP]
        x, y = (map_coordinates(at_nodes[..., k], between, order=1, mode="nearest") for k in (0, 1))
        on = np.isfinite(x) & np.isfinite(y)
        xi = np.round(np.where(on, x, -1)).astype(np.int64)
        yi = np.round(np.where(on, y, -1)).astype(np.int64)
        on &= (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        on[on] = crop[yi[on], xi[on]]
        yield slice(a0, a1), slice(c0, c1), on, yi, xi


def lay_sheet(transform, page: np.ndarray, crop: np.ndarray, ink: np.ndarray, sheets: np.ndarray,
              box: tuple[int, int, int, int] | None = None) -> None:
    """Lay one sheet onto the grid: set `ink` where the sheet shows ink inside its crop and add 1 to `sheets` where
    its crop covers."""
    dark = page < INK_BELOW
    for rows, cols, on, yi, xi in sheet_px(transform, crop, ink.shape, box):
        seen = np.zeros(on.shape, bool)
        seen[on] = dark[yi[on], xi[on]]
        ink[rows, cols] |= seen
        sheets[rows, cols] += on.astype(np.uint8)


def build_page() -> dict:
    """Lay every warped sheet of the series onto the grid using its learned frame cut (`outside.png`) and write
    ink.png, sheets.png, and frames.json atomically into `paths.PAGE_DIR`."""
    t0 = time.perf_counter()
    names = paths.sheet_names()
    if not names:
        raise FileNotFoundError(f"no warped sheets under {config.DATA_DIR / 'warp' / paths.SERIES}: "
                                f"run the warp-{paths.SERIES} stage first")
    ink = np.zeros((grid.HEIGHT, grid.WIDTH), bool)
    sheets = np.zeros((grid.HEIGHT, grid.WIDTH), np.uint8)
    frames = {}
    for name in names:
        folder = config.DATA_DIR / "warp" / paths.SERIES / name
        tr = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
        pg = load_page(name)
        crop = load_crop(name, pg.shape)
        quad = crop_quad(crop)
        lay_sheet(tr, pg, crop, ink, sheets, grid_box(tr, quad, ink.shape))
        frames[name] = quad.tolist()
        log.info("%s laid (%.0f s)", name, time.perf_counter() - t0)
    part = runs.fresh_folder(paths.PAGE_DIR)
    cv2.imwrite(str(part / "ink.png"), np.where(ink, 0, 255).astype(np.uint8))
    cv2.imwrite(str(part / "sheets.png"), sheets)
    (part / "frames.json").write_text(json.dumps(frames, indent=1) + "\n")
    runs.replace_folder(part, paths.PAGE_DIR)
    return {"sheets": len(names), "ink_px": int(ink.sum()), "covered_px": int((sheets > 0).sum()),
            "seconds": round(time.perf_counter() - t0, 1)}


def load_ink() -> np.ndarray:
    """The merged page's ink (bool, True = ink), HEIGHT x WIDTH of the grid."""
    return _read(paths.PAGE_DIR / "ink.png") < INK_BELOW


def load_sheets() -> np.ndarray:
    """How many sheets' crops cover each grid px (uint8); 0 is outside every sheet."""
    return _read(paths.PAGE_DIR / "sheets.png")


def _read(path) -> np.ndarray:
    a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if a is None:
        raise FileNotFoundError(f"can't read {path}: run `sfzmaps zonereader page`")
    return a
