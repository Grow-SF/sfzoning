"""A sheet's street crossings and their file, `data/streets/<series>/<sheet>.npz` with `<sheet>.json` beside it.

The .npz holds `xy` (n, 2) page px (x, row); each crossing's arms (radians, y up) stored flat, crossing i's arms
`arms_flat[arms_offsets[i]:arms_offsets[i + 1]]`; `width_px` and `reach_px` (n,); the street centre lines as packed
bits (`skeleton_bits`, `np.packbits` of the (h, w) bool skeleton, row-major) with `h` and `w`. Its members are dated
NPZ_DATE, so the same crossings give the same bytes. The .json is the caller's `meta` (what the crossings were made
from, and their counts), keys sorted, nothing time-dependent.

The format only: nothing here reads a finder read or a page (see `place.streets`).
"""
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NPZ_DATE = (1980, 1, 1, 0, 0, 0)     # engineering: every member of the .npz is dated this (the earliest zip allows), as
                                     # numpy would date them now: the same arrays give the same bytes
NPZ_LEVEL = 6                        # engineering: a compressed member's deflate level, fixed so the bytes are (zlib's
                                     # own default; it decides only the file's size and the time to write it)


@dataclass
class Crossings:
    """A sheet's crossings: `xy` (n, 2) page px (x, row); `arms[i]` crossing i's arm directions (radians, y up, as
    the spike's scan coordinates); `width_px` the street's width there and `reach_px` the distance from the crossing
    at which its arms are read (n,); `skeleton` (h, w) bool, the street centre lines they were read off."""
    xy: np.ndarray
    arms: list[np.ndarray]
    width_px: np.ndarray
    reach_px: np.ndarray
    skeleton: np.ndarray

    @property
    def scan_xy(self) -> np.ndarray:
        """`xy` in the spike's scan coordinates: page px with y up, (x, -row)."""
        return self.xy * [1, -1]


def path(root: Path, series: str, sheet: str) -> Path:
    """The sheet's crossings file under `root` (`data/streets`); its sidecar is the same path with `.json`."""
    return Path(root) / series / f"{sheet}.npz"


def save_npz(f: Path, *, compressed: bool = False, **arrays) -> None:
    """an .npz whose members are dated NPZ_DATE: the same arrays give the same bytes (also the stitch's files,
    `place.stitched.save`, and a composite sheet's correction, `place.compose`).  Uncompressed by default; with
    `compressed`, each member deflated at NPZ_LEVEL (np.load reads either alike)."""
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


def save(path: Path, c: Crossings, meta: dict) -> None:
    """Write `c` to `path` and `meta` to its .json sidecar (see the module)."""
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


def load(path: Path) -> Crossings:
    """The crossings `save` wrote to `path`."""
    with np.load(path, allow_pickle=False) as z:
        h, w = int(z["h"]), int(z["w"])
        flat, offsets = z["arms_flat"], z["arms_offsets"]
        skeleton = np.unpackbits(z["skeleton_bits"], count=h * w).reshape(h, w).astype(bool)
        return Crossings(xy=z["xy"], arms=[flat[a:b] for a, b in zip(offsets[:-1], offsets[1:])],
                         width_px=z["width_px"], reach_px=z["reach_px"], skeleton=skeleton)


def meta(path: Path) -> dict:
    """The sidecar `save` wrote beside `path`."""
    return json.loads(Path(path).with_suffix(".json").read_text())
