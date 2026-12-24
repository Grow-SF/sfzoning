"""Printed zoning & height code detections (`prints.parquet`) produced jointly by unified `ZoneSpotter` over `InkNet`.

Writes atomically into `paths.PRINTS_DIR` (`data/zonereader/<series>/prints/`) alongside `codenet/scores.npz`:
  prints.parquet  columns: `sheet, page_x, page_y, x, y, det_score, box_w_ft, box_h_ft, box_angle_deg, box_orient_conf, lab_lot, street`
  summary.json    total detections, per-sheet counts, street count, elapsed seconds
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sfzmaps.zonereader import grid, paths

COLUMNS = [
    "sheet", "page_x", "page_y", "x", "y",
    "det_score",
    "box_w_ft", "box_h_ft", "box_angle_deg", "box_orient_conf",
    "lab_lot", "street",
]


def under(xy: np.ndarray, lot: np.ndarray, grown: np.ndarray, mapped: np.ndarray):
    """For map points (n, 2): on the mapped area (bool), the lot under each (`grown`, int32; -1 where not on it) and
    in a street (`lot` < 0).  A point is read at the grid px holding it, floor(to_grid)."""
    cr = np.floor(grid.to_grid(np.asarray(xy, float).reshape(-1, 2))).astype(np.int64)
    c, r = cr[:, 0], cr[:, 1]
    h, w = mapped.shape
    on = (r >= 0) & (r < h) & (c >= 0) & (c < w)
    on[on] = mapped[r[on], c[on]]
    lab = np.full(len(cr), -1, np.int32)
    street = np.zeros(len(cr), bool)
    lab[on] = grown[r[on], c[on]]
    street[on] = lot[r[on], c[on]] < 0
    return on, lab, street


def _frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize `prints.parquet` column order and dtypes."""
    out = df.reindex(columns=COLUMNS).copy()
    for c in ("page_x", "page_y", "x", "y", "det_score", "box_w_ft", "box_h_ft", "box_angle_deg", "box_orient_conf"):
        out[c] = out[c].astype("float64")
    out["street"] = out["street"].astype(bool)
    out["lab_lot"] = out["lab_lot"].astype("int32")
    out["sheet"] = out["sheet"].astype(str)
    return out


def build_prints(
    series: str | None = None,
    model_dir: Path | None = None,
    device: str | None = None,
) -> dict:
    """Detect and read all printed zoning/height codes for `series` (default `paths.SERIES`) in ONE unified
    `ZoneSpotter` (+ `ArrowNet`) pass, writing both `prints/prints.parquet` and `codenet/scores.npz` atomically."""
    from sfzmaps.zonereader.codenet import spotter

    s = series or paths.SERIES
    if paths.is_pattern(s):
        raise ValueError(f"{s} is a fill-pattern series: use `sfzmaps zonereader --series {s} pattern-infer`")
    if not paths.sheet_names(s):
        raise FileNotFoundError(f"no warped sheets for {s}: run the warp-{s} stage first")
    return spotter.spot_series(s, model_dir=model_dir, device=device)


def load_prints(series: str | None = None) -> pd.DataFrame:
    """Read `prints.parquet` for `series` (default `paths.SERIES`)."""
    s = series or paths.SERIES
    f = (paths.zonereader_dir(series) / "prints" / "prints.parquet") if series else (paths.PRINTS_DIR / "prints.parquet")
    if not f.is_file():
        raise FileNotFoundError(f"can't read {f}: run `sfzmaps zonereader --series {s} prints`")
    return pd.read_parquet(f)
