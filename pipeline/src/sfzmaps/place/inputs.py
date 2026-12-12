"""The placement's inputs read from the scan's frame cut and hand-made CSVs (`page_kinds.csv`,
`districts.csv`, `duplicate_scans.csv`); nothing from an earlier placement."""
from __future__ import annotations

import csv
import math

import cv2
import numpy as np
import rasterio.features
import shapely
import shapely.geometry
from PIL import Image

from sfzmaps import config

SIMPLIFY_PX = 2.0  # outline wiggle below this is dropped (area changes < 0.1%)
# Values of inputs/page_kinds.csv's `way_up` (quarter turns, degrees CCW from scan to north-up) -> radians
WAY_UP = {"0": 0.0, "90": math.pi / 2, "-90": -math.pi / 2}


class MissingWayUp(ValueError):
    """A sheet's way up cannot be read from inputs/page_kinds.csv (the message names the file and column)."""


class MissingDistrict(ValueError):
    """A sheet's district cannot be read from the hand-made inputs (the message names the file to fix)."""


def frame_cut(series: str, sheet: str) -> np.ndarray:
    """(h, w) bool, the page's shape: True where the page is kept (`outside.png` is zero there), False where the frame
    cut deleted it. Refused when missing or mismatched against `page.png`."""
    path = config.DATA_DIR / "frame" / series / sheet / "outside.png"
    if not path.exists():
        raise FileNotFoundError(f"{series}/{sheet}: no outside.png at {path}: run `sfzmaps frame` to make the frame cut")
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"{series}/{sheet}: {path} is not a readable image")
    with Image.open(config.WORK_DIR / series / sheet / "page.png") as im:
        page_shape = (im.size[1], im.size[0])
    if img.shape != page_shape:
        raise ValueError(f"{series}/{sheet}: outside.png has shape {img.shape}, the page's shape is {page_shape}: "
                         "run `sfzmaps frame` again")
    return img == 0


def on_map(keep: np.ndarray, px: np.ndarray) -> np.ndarray:
    """(n,) bool: which page px (n, 2) (x, row) fall on kept paper (`keep`), each rounded to the nearest px."""
    h, w = keep.shape
    ok = np.isfinite(px).all(1)
    q = np.zeros((len(px), 2), int)
    q[ok] = np.round(px[ok]).astype(int)
    ok &= (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    ok[ok] = keep[q[ok, 1], q[ok, 0]]
    return ok


def kept_outline(mask: np.ndarray) -> shapely.Geometry:
    """The kept area (`mask` True) as a simplified polygon in page pixels (x, row)."""
    if not mask.any():
        raise ValueError("kept_outline: the frame cut keeps nothing of this page")
    m = mask.astype(np.uint8)
    polys = [shapely.geometry.shape(g) for g, v in rasterio.features.shapes(m, mask=mask) if v == 1]
    return shapely.union_all(polys).simplify(SIMPLIFY_PX)


def duplicate_scans(series: str) -> dict[str, str]:
    """dropped sheet -> the kept sheet, from `inputs/<series>/duplicate_scans.csv`; {} when absent."""
    path = config.INPUTS_DIR / series / "duplicate_scans.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row["sheet"].strip(): row["kept"].strip() for row in csv.DictReader(f)}


def way_up(sid: str) -> float:
    """Quarter turn (radians CCW from scan to north-up) from `inputs/page_kinds.csv`'s `way_up` column."""
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        rows = {f"{r['series']}/{r['sheet']}": (r.get("way_up") or "").strip() for r in csv.DictReader(f)}
    value = rows.get(sid, "")
    if not value:
        raise MissingWayUp(f"{sid}: no way up in inputs/page_kinds.csv (its `way_up` column: 0 when the scan's top is "
                           "north, 90 when north is at its right edge, -90 when at its left edge)")
    if value not in WAY_UP:
        raise MissingWayUp(f"{sid}: inputs/page_kinds.csv's `way_up` is {value!r}, not 0, 90 or -90 (quarter turns "
                           "only; no sheet is scanned upside down)")
    return WAY_UP[value]


def names() -> dict[str, tuple[float, float, float, float]]:
    """Each district name's box (west, south, east, north) in degrees from `inputs/districts.csv`."""
    out = {}
    with open(config.INPUTS_DIR / "districts.csv", newline="") as f:
        for r in csv.DictReader(f):
            box = []
            for k in ("west", "south", "east", "north"):
                try:
                    box.append(float(r[k]))
                except (KeyError, TypeError, ValueError):
                    raise MissingDistrict(f"inputs/districts.csv: district {r.get('district')!r}'s `{k}` is "
                                          f"{r.get(k)!r}, not a number of degrees") from None
            out[r["district"]] = tuple(box)
    return out


def annotations() -> dict[str, list[str]]:
    """sid -> the district names of every scan whose `inputs/page_kinds.csv` row names a district."""
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        return {f"{r['series']}/{r['sheet']}": [n.strip() for n in r["district"].split(";")]
                for r in csv.DictReader(f) if r.get("district")}
