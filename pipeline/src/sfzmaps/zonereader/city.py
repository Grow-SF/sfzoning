"""The city the solver reads: the lots, their neighbours and the table's codes (the `zonereader-lots` stage's lots.npz
and table.parquet), the page's ink on the same grid, the wall odds (the `zonereader-walls` stage's walls_{q}.npz), and
the runs the solver writes (each run's folder, `runs.assemble_dir`)."""
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from sfzmaps.zonereader import grid, lots, page, paths, runs, table
from sfzmaps.zonereader.codes import canon_for_series

UNREAD_ODDS = 10.0          # the wall odds of a pair the wall reader gave none: a line


def wall_odds(q: str, walls_dir: Path | None = None) -> np.ndarray:
    """Per pair of neighbouring (sub-)lots: the log odds that a printed district line runs between them,
    fitted without quarter q, from `walls_dir/walls_{q}.npz` (default WALLS_DIR).  A pair with no odds
    (NaN) gets UNREAD_ODDS."""
    f = Path(walls_dir or runs.WALLS_DIR) / f"walls_{q}.npz"
    if not f.is_file():
        raise FileNotFoundError(f"can't read {f}: run `sfzmaps zonereader walls`")
    return np.nan_to_num(np.load(f)["lo_ab"].astype(float), nan=UNREAD_ODDS)


def base_wall_odds(q: str, walls_dir: Path | None = None) -> np.ndarray:
    """Per pair of base April 2000 lots (`lo_base` when wall-split sublots are present, else `lo_ab`)."""
    f = Path(walls_dir or runs.WALLS_DIR) / f"walls_{q}.npz"
    if not f.is_file():
        raise FileNotFoundError(f"can't read {f}: run `sfzmaps zonereader walls`")
    with np.load(f) as z:
        arr = z["lo_base"] if "lo_base" in z.files else z["lo_ab"]
        return np.nan_to_num(arr.astype(float), nan=UNREAD_ODDS)


class City:
    """The lots, in the order of the lot index, with:
      n, a, b, border_ft   the number of lots; each neighbour pair's lots and shared border (ft)
      known                the table gives the lot one district
      table                the table's code per lot with the by-eye corrections (`table.corrected_codes`): what
                           the scores count against ("" where not known)
      table_raw            the table's code as downloaded (lots.npz `table`): what every fit learns from
      scored, quarter      the lots the scores count, and each lot's quarter (nw 0, ne 1, sw 2, se 3)
      centroid             each lot's centroid, map ft, one row per lot (`lots.lot_centroids`: NaN for a lot with
                           no area)
      lots                 the table itself (table.parquet: blklot, zoning, geometry)
    The rasters (`lot_raster`, `grown_raster`) and the page's ink (`scan()`) load on use; all three share the grid."""

    def __init__(self):
        import geopandas as gpd
        f = paths.LOTS_DIR / "lots.npz"
        if not f.is_file():
            raise FileNotFoundError(f"can't read {f}: run `sfzmaps zonereader lots`")
        z = np.load(f)
        self.lots = gpd.read_parquet(paths.LOTS_DIR / "table.parquet")
        self.n = len(self.lots)
        pairs = z["pairs"]
        self.a, self.b = pairs[:, 0].astype(int), pairs[:, 1].astype(int)
        self.border_ft = (pairs[:, 2] + pairs[:, 3]) * grid.FT_PER_PX
        self.known = z["known"]
        self.table_raw = z["table"].astype(str)
        if not np.array_equal(table.known_and_codes(self.lots)[1], self.table_raw):
            raise ValueError(f"{f} and table.parquet give the lots different codes: run `sfzmaps zonereader lots`")
        self.table = table.corrected_codes(self.lots)
        self.scored = z["scored"]
        self.quarter = z["quarter"].astype(int)
        self.centroid = lots.lot_centroids(self.lots.geometry.values)

    @cached_property
    def lot_raster(self) -> np.ndarray:
        """The lot index at each grid px (int32, -1 outside every lot)."""
        return np.load(paths.LOTS_DIR / "lots.npz")["lot"]

    @cached_property
    def grown_raster(self) -> np.ndarray:
        """Each grid px's nearest lot (int32)."""
        return np.load(paths.LOTS_DIR / "lots.npz")["grown"]

    @staticmethod
    def px(xy) -> np.ndarray:
        """Map points (..., 2) -> the grid px (col, row) holding them (int64): floor of `grid.to_grid`."""
        return np.floor(grid.to_grid(xy)).astype(np.int64)

    @staticmethod
    def scan() -> np.ndarray:
        """The merged page's ink (bool, True = ink) on the grid."""
        return page.load_ink()

    def lot_ink(self) -> np.ndarray:
        """The share of each lot's own px that are inked on the page."""
        lot = self.lot_raster
        inside = lot >= 0
        ids = lot[inside]
        inked = np.bincount(ids, self.scan()[inside], minlength=self.n)
        return inked / np.maximum(np.bincount(ids, minlength=self.n), 1)


@lru_cache(maxsize=1)
def city() -> City:
    """The city, read once per process."""
    return City()


def run_file(run: str, part: str = "", folder: Path | None = None) -> Path:
    """Where a file of the run `run` is kept: <folder>/runs/{run}{part}.npz, in the run's own folder
    (`runs.assemble_dir`) unless `folder` is given.  `part`: "" for the join, "-{q}" for the assembly that held out
    quarter q, "-{q}-costs" for its costs."""
    return Path(folder or runs.assemble_dir(run)) / "runs" / f"{run}{part}.npz"


def load_run(run: str, folder: Path | None = None) -> np.ndarray:
    """A run's code per base April 2000 lot (its join), in the one spelling (`base_pred` when solved on
    wall-split sub-parcels, else `pred`)."""
    R = np.load(run_file(run, folder=folder), allow_pickle=True)
    names = np.array([canon_for_series(x, paths.SERIES) for x in np.asarray(R["names"]).astype(str)])
    pred = R["base_pred"] if "base_pred" in R.files else R["pred"]
    return names[pred]


def load_sub_run(run: str, folder: Path | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """A run's solved `(codes, posterior)` at sub-parcel granularity (`pred` in `subtable.parquet` row order)."""
    R = np.load(run_file(run, folder=folder), allow_pickle=True)
    names = np.array([canon_for_series(x, paths.SERIES) for x in np.asarray(R["names"]).astype(str)])
    post = R["posterior"].astype(np.float32) if "posterior" in R.files else None
    return names[R["pred"]], post


def save_run(path: Path, codes) -> None:
    """Write a code per lot as a run: `names` (the codes used) and `pred` (each lot's index into them)."""
    names, pred = np.unique(np.asarray(codes).astype(str), return_inverse=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pred=pred, names=names)
