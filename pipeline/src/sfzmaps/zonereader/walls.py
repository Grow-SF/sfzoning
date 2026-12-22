"""Parcel-pair wall log-odds (`sfzmaps zonereader walls`) from `BoundaryNet` native-resolution probability maps.

For each held-out quarter q in (nw, ne, sw, se):
  1. Infer native-resolution boundary probability maps on every sheet using the quarter-held-out `BoundaryNet`
     fold (`boundary_{q}.pt`) into a temporary working directory (or caller-supplied `maps_dir`).
  2. Extract era-invariant CNN features per neighbor pair (`boundary.features.extract_all_cnn_features`):
     multi-radius border crossings (including full curb-to-curb street corridors) + connected-component
     enclosure and distance-to-wall hats directly on the CNN probability grid.
  3. Calibrate to log-odds `lo_ab` via ridge logistic regression (`design`: CNN features, CNN features x
     across-street, parcel area/orientation/street-width context), fitted strictly on pairs outside quarter q.

Writes atomically into `runs.WALLS_DIR` (`data/zonereader/<series>/walls/`):
  walls_{q}.npz    lo_ab: float32 per pair row (log-odds from fold q)
  weights.npz      weights: float64 (4, F) calibration weights (for 2000; reused directly by transfer series)
  evaluation.json  deterministic held-out and training log-loss per quarter (no wall-clock times)
"""
from __future__ import annotations

import json
import logging
import tempfile
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
from scipy.special import expit

from sfzmaps import threads
from sfzmaps.zonereader import lots as lots_mod, paths, runs
from sfzmaps.zonereader.boundary import cuts as cuts_mod, features as bfeat

log = logging.getLogger(__name__)

AREA_DIFFERENCE_KNOTS = np.array([0.0, 0.3, 0.7, 1.2, 2.0, 3.0, 5.0])   # |log area a - log area b|
SMALLER_AREA_KNOTS = np.array([5.0, 7.0, 7.8, 8.5, 9.5, 11.0, 13.0])     # smaller lot's log area (sq ft)
KIND_KNOTS = np.array([0.0, 0.5, 1.0])                                    # touching lots: side-by-side .. back-to-back
STREET_WIDTH_KNOTS = np.array([0.0, 25.0, 40.0, 50.0, 60.0, 68.75, 82.5, 100.0, 125.0, 200.0, 500.0])

RIDGE = 1.0
MAX_STEPS = 60
TOLERANCE = 1e-7
PROBABILITY_FLOOR = 1e-6


def long_axes(geometries) -> np.ndarray:
    """Each lot's long axis (n, 2), unit vector along the longer side of its minimum rotated rectangle."""
    import shapely
    with np.errstate(divide="ignore", invalid="ignore"):
        rect = shapely.minimum_rotated_rectangle(np.asarray(geometries, dtype=object))
    out = np.zeros((len(rect), 2))
    for i, r in enumerate(rect):
        xy = shapely.get_coordinates(r)
        if len(xy) < 2:
            continue
        e1 = xy[1] - xy[0]
        e2 = xy[2] - xy[1] if len(xy) > 3 else e1
        e = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        n = np.linalg.norm(e)
        if n > 0:
            out[i] = e / n
    return out


def context(geometries, lots_: lots_mod.Lots) -> np.ndarray:
    """Parcel-pair geometry context: touching orientation hats + across-street width hats."""
    import shapely
    geometries = np.asarray(geometries, dtype=object)
    a, b = lots_.a, lots_.b
    centre = lots_mod.lot_centroids(geometries)
    if not np.isfinite(centre[np.r_[a, b]]).all():
        raise ValueError("a lot of a neighbouring pair has no centroid")
    axis = long_axes(geometries)
    v = centre[b] - centre[a]
    v /= np.maximum(np.linalg.norm(v, axis=1), 1e-9)[:, None]
    kind = 0.5 * (np.abs((v * axis[a]).sum(1)) + np.abs((v * axis[b]).sum(1)))
    touching = lots_.touching > 0
    width = np.zeros(len(a))
    width[~touching] = shapely.distance(geometries[a[~touching]], geometries[b[~touching]])
    return np.concatenate([
        cuts_mod.hats(kind, KIND_KNOTS) * touching[:, None],
        cuts_mod.hats(width, STREET_WIDTH_KNOTS) * ~touching[:, None],
    ], 1).astype(np.float32)


def design(F: np.ndarray, lots_: lots_mod.Lots, log_area: np.ndarray, context_: np.ndarray | None = None) -> np.ndarray:
    """Calibrator design matrix: CNN features F, F x across-street, parcel area hats, and optional `context_`."""
    street = (lots_.touching == 0).astype(np.float32)[:, None]
    la, lb = log_area[lots_.a], log_area[lots_.b]
    difference = cuts_mod.hats(np.abs(la - lb), AREA_DIFFERENCE_KNOTS)
    parts = [F, F * street, difference, difference * street, cuts_mod.hats(np.minimum(la, lb), SMALLER_AREA_KNOTS)]
    if context_ is not None:
        parts.append(context_)
    return np.concatenate(parts, 1).astype(np.float32)


def table_lines(lots_: lots_mod.Lots) -> np.ndarray:
    """1.0 where the two lots' codes in the table as downloaded differ, else 0.0."""
    return (lots_.codes[lots_.a] != lots_.codes[lots_.b]).astype(float)


def training_pairs(lots_: lots_mod.Lots, q: int) -> np.ndarray:
    """Pairs quarter q's fit learns from: both lots known and both outside q."""
    return (lots_.known[lots_.a] & lots_.known[lots_.b]
            & (lots_.quarter[lots_.a] != q) & (lots_.quarter[lots_.b] != q))


def held_out_pairs(lots_: lots_mod.Lots, q: int) -> np.ndarray:
    """Pairs quarter q's fit is scored on: both lots known and both in q."""
    return (lots_.known[lots_.a] & lots_.known[lots_.b]
            & (lots_.quarter[lots_.a] == q) & (lots_.quarter[lots_.b] == q))


def fit_quarter(F: np.ndarray, y: np.ndarray, train_mask: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """Ridge logistic regression of `y` on `F[train_mask]` via Newton's method from zero."""
    X = np.asarray(F[train_mask], float)
    t = np.asarray(y, float)[train_mask]
    w = np.zeros(X.shape[1])
    eye = ridge * np.eye(X.shape[1])
    for _ in range(MAX_STEPS):
        p = expit(X @ w)
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + eye, X.T @ (t - p) - ridge * w)
        w += step
        if np.abs(step).max() < TOLERANCE:
            break
    return w


def log_loss(lo: np.ndarray, y: np.ndarray) -> float:
    """Mean binary log-loss of log-odds `lo` against 0/1 `y`."""
    p = expit(np.asarray(lo, float))
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(np.clip(p, PROBABILITY_FLOOR, 1))
                          + (1 - y) * np.log(np.clip(1 - p, PROBABILITY_FLOOR, 1))))


def write_walls(folder: Path, odds: dict[str, np.ndarray], evaluation: dict, weights: np.ndarray | None = None) -> None:
    """Write `walls_{q}.npz`, optional `weights.npz`, and `evaluation.json` into `folder`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for q in paths.QUARTERS:
        np.savez_compressed(folder / f"walls_{q}.npz", lo_ab=odds[q].astype(np.float32))
    if weights is not None:
        np.savez_compressed(folder / "weights.npz", weights=np.asarray(weights, dtype=np.float64))
    (folder / "evaluation.json").write_text(json.dumps(evaluation, indent=1) + "\n")


def parcel_geometry_features(lots_: lots_mod.Lots) -> tuple[np.ndarray, np.ndarray]:
    """Load `table.parquet` and return `(log_area, context_matrix)` for `lots_`."""
    tbl = gpd.read_parquet(paths.LOTS_DIR / "table.parquet")
    geoms = tbl.geometry.values
    log_area = np.log(np.maximum(tbl.geometry.area.values.astype(float), 1.0))
    return log_area, context(geoms, lots_)


def default_weights_file(series: str | None = None) -> Path:
    """Default ridge-logistic wall calibration weights for a transfer series (`height` prefers 2000-digital-height)."""
    h_wf = paths.zonereader_dir(paths.SERIES_2000_HEIGHT) / "walls" / "weights.npz"
    if paths.is_height(series) and h_wf.is_file():
        return h_wf
    return paths.zonereader_dir(paths.SERIES_2000) / "walls" / "weights.npz"


def build_walls(device: str | None = None, maps_dir: Path | None = None, weights_file: Path | None = None) -> dict:
    """Build held-out CNN wall log-odds for `paths.SERIES` and write atomically to `runs.WALLS_DIR`.

    On `2000-digital-zoning` and `2000-digital-height` (`paths.has_table()`), fits ridge-logistic calibration weights per
    held-out quarter and saves `weights.npz`.  On every other line map (`1960`..`1996-2000`, `*-height`), applies the
    saved 2000 calibration weights (`weights_file`, defaulting via `default_weights_file`) directly to that series' own
    `BoundaryNet` features."""
    threads.limit_pools()
    t0 = time.perf_counter()
    lots_ = lots_mod.load_lots()
    log_area, ctx = parcel_geometry_features(lots_)
    crossings = bfeat.extract_pair_crossings(lots_)
    fit_mode = paths.has_table()
    y = table_lines(lots_) if fit_mode else None

    saved_w = None
    if not fit_mode:
        wf = Path(weights_file) if weights_file is not None else default_weights_file()
        if not wf.is_file():
            raise FileNotFoundError(f"missing 2000 wall calibration weights {wf}: run `zonereader-walls-{paths.SERIES_2000}` first")
        saved_w = np.load(wf)["weights"].astype(np.float64)

    odds: dict[str, np.ndarray] = {}
    weights: list[np.ndarray] = []
    quarters: dict[str, dict] = {}
    n_features = 0

    with tempfile.TemporaryDirectory(prefix="boundary_maps_") as tmp:
        root_maps = Path(maps_dir) if maps_dir is not None else Path(tmp)
        for qi, q in enumerate(paths.QUARTERS):
            q_maps = bfeat.infer_series_maps(
                paths.SERIES, q, paths.BOUNDARY_MODEL_DIR, root_maps,
                device=device,
            )
            cnn_f = bfeat.extract_all_cnn_features(paths.SERIES, q_maps, lots_, crossings)
            X = design(cnn_f, lots_, log_area, ctx)
            n_features = int(X.shape[1])
            if fit_mode:
                assert y is not None
                train, held = training_pairs(lots_, qi), held_out_pairs(lots_, qi)
                w = fit_quarter(X, y, train)
                lo = X @ w
                weights.append(w)
                quarters[q] = {
                    "held_out_log_loss": round(log_loss(lo[held], y[held]), 6) if held.any() else None,
                    "held_out_pairs": int(held.sum()),
                    "training_log_loss": round(log_loss(lo[train], y[train]), 6) if train.any() else None,
                    "training_pairs": int(train.sum()),
                }
                ll = quarters[q]["held_out_log_loss"]
                log.info("%s: held-out log loss %s on %d pairs", q, f"{ll:.4f}" if ll is not None else "n/a", held.sum())
            else:
                assert saved_w is not None
                lo = X @ saved_w[qi]
                quarters[q] = {"positive_pairs": int((lo > 0).sum())}
            odds[q] = lo.astype(np.float32)

    evaluation = {
        "series": paths.SERIES,
        "pairs": len(lots_.a),
        "features": n_features,
        "model": "BoundaryNet",
        "quarters": quarters,
    }
    part = runs.fresh_folder(runs.WALLS_DIR)
    write_walls(part, odds, evaluation, weights=np.asarray(weights, dtype=np.float64) if fit_mode else None)
    runs.replace_folder(part, runs.WALLS_DIR)
    return {**evaluation, "folder": str(runs.WALLS_DIR), "seconds": round(time.perf_counter() - t0, 1)}
