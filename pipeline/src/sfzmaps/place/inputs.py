"""The placement's inputs read from the scan's frame cut, today's street centre lines and the map year's lots; nothing
from an earlier placement.

* `frame_cut`, `erased_page`: the frame cut's kept paper and the page after the cut (`data/frame/<series>/<sheet>/`),
  the one page and map area every step reads; `duplicate_scans`: the series' duplicate scans, left out;
* `segments`: the street segments (one per `streets.parquet` row, inactive ones too unless they repeat an active
  one), with the block-side points of the map's year on both faces, each assigned to its nearest segment."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import shapely
from PIL import Image

from sfzmaps import config
from sfzmaps.districts import read


# ------------------------------------------------------------------------- the frame cut, the erased page, the sheets

def _frame_dir(series: str, sheet: str) -> Path:
    return config.DATA_DIR / "frame" / series / sheet


def _frame_image(series: str, sheet: str, name: str) -> np.ndarray:
    """a frame-cut image of the sheet (`data/frame/<series>/<sheet>/<name>`) as grey, checked against the page's
    shape: refused when it is missing (never a fall back to the whole page) or of another size"""
    path = _frame_dir(series, sheet) / name
    if not path.exists():
        raise FileNotFoundError(f"{series}/{sheet}: no {name} at {path}: run `sfzmaps frame` to make the frame cut")
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"{series}/{sheet}: {path} is not a readable image")
    with Image.open(config.WORK_DIR / series / sheet / "page.png") as im:
        page_shape = (im.size[1], im.size[0])
    if img.shape != page_shape:
        raise ValueError(f"{series}/{sheet}: {name} has shape {img.shape}, the page's shape is {page_shape}: "
                         "run `sfzmaps frame` again")
    return img


def frame_cut(series: str, sheet: str) -> np.ndarray:
    """(h, w) bool, the page's shape: True where the page is kept (`outside.png` is zero there), False where the frame
    cut deleted it. A deleted area is not observed: nothing printed or unprinted there."""
    return _frame_image(series, sheet, "outside.png") == 0


def on_map(keep: np.ndarray, px: np.ndarray) -> np.ndarray:
    """(n,) bool: which page px (n, 2) (x, row) fall on kept paper (`keep`, the (h, w) bool of `frame_cut`), each
    rounded to the nearest px; a point off the page or not finite is not on it."""
    h, w = keep.shape
    ok = np.isfinite(px).all(1)
    q = np.zeros((len(px), 2), int)
    q[ok] = np.round(px[ok]).astype(int)
    ok &= (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    ok[ok] = keep[q[ok, 1], q[ok, 0]]
    return ok


def erased_page(series: str, sheet: str) -> np.ndarray:
    """(h, w) uint8 grey: the page after the frame cut (`erased.png`), the one page every step reads"""
    return _frame_image(series, sheet, "erased.png")


def duplicate_scans(series: str) -> dict[str, str]:
    """dropped sheet -> the kept sheet, from `inputs/<series>/duplicate_scans.csv` (columns sheet, kept, reason);
    {} when the series has no such file"""
    path = config.INPUTS_DIR / series / "duplicate_scans.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {row["sheet"].strip(): row["kept"].strip() for row in csv.DictReader(f)}


# ------------------------------------------------------------------------------------------------- today's street grid

@lru_cache(maxsize=2)
def _year_lots(series: str) -> gpd.GeoDataFrame:
    """the lots of the series' year"""
    return read.load_parcels(year=read.series_year(series))


def _node_pair(f, t) -> frozenset | None:
    """a row's two nodes, unordered; None when either is missing"""
    ends = [str(v).strip() for v in (f, t) if v is not None and not (isinstance(v, float) and np.isnan(v))]
    ends = [e for e in ends if e and e.lower() != "nan"]
    return frozenset(ends) if len(ends) == 2 else None


def _distinct_rows(s: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Every row of streets.parquet, active or not (older maps print streets gone today), less the inactive rows
    that are an active row again: the same `cnn`, or the same unordered node pair (`f_node_cnn`, `t_node_cnn`). A
    structural test, no distance."""
    active = s["active"].astype(str).str.lower() == "true"
    cnn = s["cnn"].astype(str)
    pairs = [_node_pair(f, t) for f, t in zip(s["f_node_cnn"], s["t_node_cnn"])]
    live_cnn = set(cnn[active])
    live_pairs = {p for p, a in zip(pairs, active) if a and p is not None}
    dup = np.array([not a and (c in live_cnn or (p is not None and p in live_pairs))
                    for a, c, p in zip(active, cnn, pairs)], bool)
    return s[~dup].reset_index(drop=True)


@lru_cache(maxsize=1)
def _streets() -> gpd.GeoDataFrame:
    """the street centre lines (EPSG:2227 ft): every streets.parquet row but an inactive copy of an active one"""
    return _distinct_rows(gpd.read_parquet(config.REF_DIR / "streets.parquet"))


@dataclass
class Segments:
    """The street segments, one per `streets.parquet` row kept by `_distinct_rows` (between its two nodes):
    `seg_id` (the row's cnn), `street_class` (its `st_type`, "" when blank) and `centre` (its centre line, ft), each
    (m,). The block-side
    points of the map's year, `step_ft` apart along each side: `face_pts` (n, 2) ft, `face_tan` (n, 2) the side's
    unit direction there, `face_seg` (n,) the index (into the m segments) of the nearest centre line, and `order`
    (n,) the point's position along that centre line (ft from its start)."""
    seg_id: np.ndarray
    street_class: np.ndarray
    centre: np.ndarray
    face_pts: np.ndarray
    face_tan: np.ndarray
    face_seg: np.ndarray
    order: np.ndarray


def _along(line, step_ft: float) -> tuple[np.ndarray, np.ndarray]:
    """points step_ft apart along a line from its start, and the unit direction of the edge each lies on"""
    xy = np.asarray(line.coords, np.float64)[:, :2]
    d = np.diff(xy, axis=0)
    seg_len = np.hypot(d[:, 0], d[:, 1])
    cum = np.r_[0.0, np.cumsum(seg_len)]
    at = np.arange(0.0, cum[-1], step_ft)
    i = np.clip(np.searchsorted(cum, at, side="right") - 1, 0, len(d) - 1)
    pts = xy[i] + ((at - cum[i]) / seg_len[i])[:, None] * d[i]
    return pts, d[i] / seg_len[i][:, None]


def _face_points(lots: gpd.GeoDataFrame, area_world, step_ft: float) -> tuple[np.ndarray, np.ndarray]:
    near = lots[lots.intersects(area_world)]
    if not len(near):
        return np.zeros((0, 2)), np.zeros((0, 2))
    blocks = near.dissolve(by="block_num").geometry
    pts, tan = [np.zeros((0, 2))], [np.zeros((0, 2))]
    for edge in blocks.boundary.intersection(area_world):
        for part in shapely.get_parts(edge):
            if part.geom_type == "LineString" and part.length > 0:
                p, t = _along(part, step_ft)
                pts.append(p)
                tan.append(t)
    return np.concatenate(pts), np.concatenate(tan)


def segments(series: str, area_world, step_ft: float) -> Segments:
    """The street segments (`_streets`) over `area_world` (a shapely geometry, EPSG:2227 ft), with the map year's
    block sides on both faces: every point of a block side, `step_ft` apart, goes to the segment whose centre line
    is nearest, so a street between two blocks carries the points of both. The segments are those crossing the
    area plus any a point there is nearest to."""
    streets = _streets()
    lines = np.asarray(streets.geometry.values, dtype=object)
    if not len(lines):
        raise ValueError("no street centre lines to place against")
    pts, tan = _face_points(_year_lots(series), area_world, step_ft)
    nearest = np.zeros(len(pts), np.int64)
    if len(pts):
        hit = shapely.STRtree(lines).query_nearest(shapely.points(pts), all_matches=False)
        nearest[hit[0]] = hit[1]
    rows = np.union1d(np.nonzero(shapely.intersects(lines, area_world))[0], nearest)
    face_seg = np.searchsorted(rows, nearest)
    centre = np.asarray(lines[rows], dtype=object)
    order = shapely.line_locate_point(centre[face_seg], shapely.points(pts)) if len(pts) else np.zeros(0)
    st = streets["st_type"].iloc[rows]
    return Segments(seg_id=streets["cnn"].iloc[rows].astype(str).to_numpy(dtype=object),
                    street_class=st.where(st.notna(), "").astype(str).to_numpy(dtype=object),
                    centre=centre, face_pts=pts, face_tan=tan, face_seg=face_seg, order=np.asarray(order, float))
