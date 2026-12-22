"""Printed zoning & height code detections (`prints.parquet`) directly from `PrintNet` + `CodeVerifyNet`.

Replaces legacy saved LLM reads (`Terra` boxes, `Sol` label points, turned pass, third read, and re-check) with
a 100% local, zero-LLM two-stage detector trained strictly on human labels, basemap hard negatives, and 2000
zoning boundaries:
  - Stage 1 (`PrintNet`): 4-level 2D U-Net predicting a `3.0 ft/px` printed-code center heatmap across every warped
    sheet, filtered to mapped land within `MAX_PARCEL_DIST_FT` (120 ft) of a real parcel.
  - Stage 2 (`CodeVerifyNet`): 4-way rotation-averaged centered 2D ResNet rejecting thick boundary corners,
    off-center bleeds, block numbers, and street names before `CodeNet` OCR runs.

Writes atomically into `paths.PRINTS_DIR` (`data/zonereader/<series>/prints/`):
  prints.parquet  columns: `sheet, page_x, page_y, x, y, det_score, verify_score, lab_lot, street`
  summary.json    total detections, per-sheet counts, street count, elapsed seconds
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sfzmaps.zonereader import grid, paths, runs

COLUMNS = ["sheet", "page_x", "page_y", "x", "y", "det_score", "verify_score", "lab_lot", "street"]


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
    for c in ("page_x", "page_y", "x", "y", "det_score", "verify_score"):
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
    """Detect all printed zoning/height codes for `series` (default `paths.SERIES`) using strictly held-out
    quarter `PrintNet` + `CodeVerifyNet` and write `prints.parquet` + `summary.json` atomically."""
    from sfzmaps.zonereader.codenet import detect

    s = series or paths.SERIES
    if paths.is_pattern(s):
        raise ValueError(f"{s} is a fill-pattern series: use `sfzmaps zonereader --series {s} pattern-infer`")
    t0 = time.perf_counter()
    names = paths.sheet_names(s)
    if not names:
        raise FileNotFoundError(f"no warped sheets for {s}: run the warp-{s} stage first")

    df = _frame(detect.detect_series(s, model_dir=model_dir, device=device))
    target = paths.zonereader_dir(s) / "prints"
    part = runs.fresh_folder(target)
    df.to_parquet(part / "prints.parquet", index=False)
    by_sheet = {str(k): int(v) for k, v in df["sheet"].value_counts().sort_index().items()}
    summary = {
        "series": s,
        "prints": int(len(df)),
        "in_street": int(df["street"].sum()),
        "sheets": len(names),
        "by_sheet": by_sheet,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (part / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    runs.replace_folder(part, target)
    return summary


def load_prints(series: str | None = None) -> pd.DataFrame:
    """Read `prints.parquet` for `series` (default `paths.SERIES`)."""
    s = series or paths.SERIES
    f = (paths.zonereader_dir(series) / "prints" / "prints.parquet") if series else (paths.PRINTS_DIR / "prints.parquet")
    if not f.is_file():
        raise FileNotFoundError(f"can't read {f}: run `sfzmaps zonereader --series {s} prints`")
    return pd.read_parquet(f)
