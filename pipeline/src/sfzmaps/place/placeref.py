"""Today's street crossings (`City`) and the `data/placeref/today.npz` file that holds them.

Format only: what builds `today.npz` is `place.reference` (stage `place-reference`), so stages that read
`today.npz` do not import geopandas/shapely/skimage.

  today.npz  `xy` (n, 2) ft, today's and retired crossings; `status` (n,) fixed-width unicode,
             "today" or "retired"; active street centre lines stored flat, line k at
             `lines_flat[lines_offsets[k]:lines_offsets[k + 1]]` ((m, 2) ft); `join_ft` and
             `split_ft`, the two Otsu thresholds the crossings were built with.
"""
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from sfzmaps import config
from sfzmaps.place.crossings import save_npz

ROOT = config.DATA_DIR / "placeref"
TODAY = "today.npz"


@dataclass
class City:
    """Today's map: `xy` (n, 2) ft, today's and retired crossings; `status` (n,) str, "today" or "retired";
    `lines` the active street centre lines, each (m, 2) ft."""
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


def load_city(root: Path = ROOT) -> City:
    """Load the `City` written by `save_city` under `root`."""
    with np.load(Path(root) / TODAY, allow_pickle=False) as z:
        flat, offsets = z["lines_flat"], z["lines_offsets"]
        return City(xy=z["xy"], status=z["status"], lines=[flat[a:b] for a, b in zip(offsets[:-1], offsets[1:])])
