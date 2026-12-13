"""Shared lightweight data types, `.npz` I/O, and hand-made input loaders for `sfzmaps.place`.

Contains only data formats and CSV/mask readers (no torch or geopandas), so the
`streets-<S>`, `place-reference`, and `warp-<S>` stages can share it without tangling their
DVC code dependencies.
"""
from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import rasterio.features
import shapely
import shapely.geometry
from PIL import Image
from scipy.spatial import cKDTree

from sfzmaps import config

NPZ_DATE = (1980, 1, 1, 0, 0, 0)     # fixed zip timestamp so identical arrays produce identical bytes
NPZ_LEVEL = 6                        # fixed deflate level for compressed .npz outputs
PLACEREF_ROOT = config.DATA_DIR / "placeref"
TODAY = "today.npz"
SIMPLIFY_PX = 2.0                    # outline wiggle below this is dropped (area changes < 0.1%)
# Values of inputs/page_kinds.csv's `way_up` (quarter turns, degrees CCW from scan to north-up) -> radians
WAY_UP = {"0": 0.0, "90": math.pi / 2, "-90": -math.pi / 2}


class MissingWayUp(ValueError):
    """A sheet's way up cannot be read from inputs/page_kinds.csv (the message names the file and column)."""


class MissingDistrict(ValueError):
    """A sheet's district cannot be read from the hand-made inputs (the message names the file to fix)."""


# ---------------------------------------------------------------- deterministic .npz writer

def save_npz(f: Path, *, compressed: bool = False, **arrays) -> None:
    """Write an `.npz` with fixed member timestamps (`NPZ_DATE`) so identical arrays give identical bytes."""
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED) as z:
        for name, a in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", NPZ_DATE)
            if compressed:
                buf = io.BytesIO()
                np.lib.format.write_array(buf, np.asanyarray(a), allow_pickle=False)
                z.writestr(info, buf.getvalue(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=NPZ_LEVEL)
                continue
            with z.open(info, "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asanyarray(a), allow_pickle=False)


# ---------------------------------------------------------------- sheet crossings (`data/streets/<S>/<sheet>.npz`)

@dataclass
class Crossings:
    """A sheet's street crossings: `xy` (n, 2) page px (x, row); `arms[i]` arm directions (radians, y up);
    `width_px` street width and `reach_px` arm-read distance (n,); `skeleton` (h, w) bool centre lines."""
    xy: np.ndarray
    arms: list[np.ndarray]
    width_px: np.ndarray
    reach_px: np.ndarray
    skeleton: np.ndarray

    @property
    def scan_xy(self) -> np.ndarray:
        """`xy` in scan coordinates with y up: `(x, -row)`."""
        return self.xy * [1, -1]


def crossings_path(root: Path, series: str, sheet: str) -> Path:
    """The sheet's crossings file under `root` (`data/streets`); its sidecar is the same path with `.json`."""
    return Path(root) / series / f"{sheet}.npz"


def save_crossings(path: Path, c: Crossings, meta: dict) -> None:
    """Write `c` to `path` and `meta` to its `.json` sidecar."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = np.array([len(a) for a in c.arms], np.int64)
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    flat = np.concatenate([np.asarray(a, np.float64) for a in c.arms]) if c.arms else np.zeros(0, np.float64)
    sk = np.asarray(c.skeleton, bool)
    save_npz(path, xy=np.asarray(c.xy, np.float64).reshape(-1, 2), arms_flat=flat, arms_offsets=offsets,
             width_px=np.asarray(c.width_px, np.float64), reach_px=np.asarray(c.reach_px, np.float64),
             skeleton_bits=np.packbits(sk), h=np.int64(sk.shape[0]), w=np.int64(sk.shape[1]))
    path.with_suffix(".json").write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n")


def load_crossings(path: Path) -> Crossings:
    """Load the `Crossings` written by `save_crossings`."""
    with np.load(path, allow_pickle=False) as z:
        h, w = int(z["h"]), int(z["w"])
        flat, offsets = z["arms_flat"], z["arms_offsets"]
        skeleton = np.unpackbits(z["skeleton_bits"], count=h * w).reshape(h, w).astype(bool)
        return Crossings(xy=z["xy"], arms=[flat[a:b] for a, b in zip(offsets[:-1], offsets[1:])],
                         width_px=z["width_px"], reach_px=z["reach_px"], skeleton=skeleton)


def crossings_meta(path: Path) -> dict:
    """Load the `.json` sidecar written beside a crossings `.npz`."""
    return json.loads(Path(path).with_suffix(".json").read_text())


# ---------------------------------------------------------------- today's reference (`data/placeref/today.npz`)

@dataclass
class City:
    """Today's map: `xy` (n, 2) ft, today's and retired crossings; `status` (n,) str, `"today"` or `"retired"`;
    `lines` the active street centre lines, each `(m, 2)` ft."""
    xy: np.ndarray
    status: np.ndarray
    lines: list[np.ndarray]

    @cached_property
    def tree(self) -> cKDTree:
        """`xy`'s k-d tree, built once."""
        return cKDTree(self.xy)


def save_city(root: Path, city: City, join_ft: float, split_ft: float) -> None:
    """Write `root/today.npz`."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lines = [np.asarray(ln, np.float64).reshape(-1, 2) for ln in city.lines]
    offsets = np.concatenate([[0], np.cumsum([len(ln) for ln in lines])]).astype(np.int64)
    flat = np.concatenate(lines) if lines else np.zeros((0, 2), np.float64)
    save_npz(root / TODAY, xy=np.asarray(city.xy, np.float64).reshape(-1, 2),
             status=np.asarray(city.status).astype(str),
             lines_flat=flat, lines_offsets=offsets, join_ft=np.float64(join_ft), split_ft=np.float64(split_ft))


def load_city(root: Path = PLACEREF_ROOT) -> City:
    """Load the `City` written by `save_city` under `root`."""
    with np.load(Path(root) / TODAY, allow_pickle=False) as z:
        flat, offsets = z["lines_flat"], z["lines_offsets"]
        return City(xy=z["xy"], status=z["status"], lines=[flat[a:b] for a, b in zip(offsets[:-1], offsets[1:])])


# ---------------------------------------------------------------- 2-D page -> world similarity

@dataclass
class Similarity:
    """page px -> world ft: `world = shift_ft + scale_ft_per_px * R(rotation_rad) @ (x, -y)`.
    `shift_ft` is the world position of page pixel `(0, 0)`."""
    scale_ft_per_px: float
    rotation_rad: float
    shift_ft: np.ndarray

    def __post_init__(self):
        self.scale_ft_per_px = float(self.scale_ft_per_px)
        self.rotation_rad = float(self.rotation_rad)
        self.shift_ft = np.asarray(self.shift_ft, float).reshape(2)

    def matrix(self) -> np.ndarray:
        """Linear part of page px -> world ft: `scale * R(rotation) @ diag(1, -1)`."""
        c, s = np.cos(self.rotation_rad), np.sin(self.rotation_rad)
        return self.scale_ft_per_px * np.array([[c, s], [s, -c]])

    def to_world(self, px: np.ndarray) -> np.ndarray:
        return np.asarray(px, float).reshape(-1, 2) @ self.matrix().T + self.shift_ft

    def to_page(self, w: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.rotation_rad), np.sin(self.rotation_rad)
        inv = np.array([[c, s], [s, -c]]) / self.scale_ft_per_px          # the reflection is its own inverse
        return (np.asarray(w, float).reshape(-1, 2) - self.shift_ft) @ inv.T

    def as_dict(self) -> dict:
        return {"ft_per_px": self.scale_ft_per_px, "rotation_deg": float(np.degrees(self.rotation_rad)),
                "shift_ft": [float(v) for v in self.shift_ft]}


# ---------------------------------------------------------------- frame cuts & hand-made CSV inputs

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
