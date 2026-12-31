"""Parcel-pair and wall-split sub-parcel wall log-odds (`sfzmaps zonereader walls`) from `WallMapNet` 2D wall maps.

Clean 3-step readout directly from `WallMapNet`'s 2D wall probability grids (`wallgrid.py`):
  1. Load held-out 4-quarter `WallMapNet` 2D grids from `wallgrid/` (falling back to `infer_wall_grid` if absent).
  2. On `2000-digital-zoning`, calibrate the 26-feature Ridge logistic model (`weights.npz`) strictly on unsplit
     April-2000 single-zone parcel pairs (`known == True`, zero leakage).
  3. Build the series' wall-split sub-parcels (`sublots.py`) from the strictly out-of-fold composite wall grid,
     extract tight straight crossings on the sub-parcel graph, and score every quarter's sub-parcel borders
     (`walls_{q}.npz`, `sublots.npz`, `subtable.parquet`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import tempfile
import time
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
from scipy.special import expit, logit

from sfzmaps import threads
from sfzmaps.zonereader import grid, lots as lots_mod, paths, runs, sublots as sublots_mod, wallgrid as wallgrid_mod
from sfzmaps.zonereader.boundary import cuts as cuts_mod
from sfzmaps.zonereader.wallgrid import infer_wall_grid  # re-exported for callers & tests

log = logging.getLogger(__name__)

RIDGE = 1.0
MAX_STEPS = 60
TOLERANCE = 1e-7
PROBABILITY_FLOOR = 1e-6
MAX_CROSSING_SAMPLES = 320
TOUCH_EXT_FT = 6.0
STREET_EXT_FT = 12.0
INFER_MAX_STREET_FT = 1200.0
ENCLOSURE_SPECS = ((0.12, 0), (0.25, 0), (0.45, 0), (0.12, 2), (0.25, 2), (0.45, 2))


def table_lines(lots_: lots_mod.Lots) -> np.ndarray:
    return (lots_.codes[lots_.a] != lots_.codes[lots_.b]).astype(float)


def training_pairs(lots_: lots_mod.Lots, q: int) -> np.ndarray:
    return (
        lots_.known[lots_.a] & lots_.known[lots_.b]
        & (lots_.quarter[lots_.a] != q) & (lots_.quarter[lots_.b] != q)
    )


def held_out_pairs(lots_: lots_mod.Lots, q: int) -> np.ndarray:
    return (
        lots_.known[lots_.a] & lots_.known[lots_.b]
        & (lots_.quarter[lots_.a] == q) & (lots_.quarter[lots_.b] == q)
    )


def fit_quarter(X: np.ndarray, y: np.ndarray, train_mask: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    """Ridge logistic calibration of `y` on `X[train_mask]` via Newton's method."""
    Xt = np.asarray(X[train_mask], float)
    t = np.asarray(y, float)[train_mask]
    w = np.zeros(Xt.shape[1])
    eye = ridge * np.eye(Xt.shape[1])
    for _ in range(MAX_STEPS):
        p = expit(Xt @ w)
        step = np.linalg.solve(Xt.T @ (Xt * (p * (1.0 - p))[:, None]) + eye, Xt.T @ (t - p) - ridge * w)
        w += step
        if np.abs(step).max() < TOLERANCE:
            break
    return w


def log_loss(lo: np.ndarray, y: np.ndarray) -> float:
    p = expit(np.asarray(lo, float))
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(np.clip(p, PROBABILITY_FLOOR, 1.0))
                          + (1.0 - y) * np.log(np.clip(1.0 - p, PROBABILITY_FLOOR, 1.0))))


def _city_limit(mapped: np.ndarray) -> np.ndarray:
    m = np.pad(np.asarray(mapped, bool), 1)
    inner = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    return m[1:-1, 1:-1] & ~inner


def _extract_readout_crossings(lots_: lots_mod.Lots) -> dict[str, np.ndarray]:
    """Tight straight crossings: `TOUCH_EXT_FT=6 ft` on touching fences, `STREET_EXT_FT=12 ft` across streets."""
    c = cuts_mod.extract_pair_crossings(
        lots_, max_per_pair=8, ext_ft=TOUCH_EXT_FT, max_street_ft=INFER_MAX_STREET_FT,
    )
    st_m = c["is_street"]
    if st_m.any() and STREET_EXT_FT != TOUCH_EXT_FT:
        delta = c["w1"][st_m] - c["w0"][st_m]
        u = delta / np.maximum(np.hypot(delta[:, 0], delta[:, 1]), 1e-6)[:, None]
        extra = STREET_EXT_FT - TOUCH_EXT_FT
        c["w0"][st_m] -= extra * u
        c["w1"][st_m] += extra * u
    return c


def _pool_enclosure_col(reg: np.ndarray, n_reg: int, lots_: lots_mod.Lots) -> np.ndarray:
    """Pool one citywide connected-component map `reg` onto `lots_` pairs (`float32` indicator)."""
    inside = lots_.lot >= 0
    lot_at = lots_.lot[inside]
    ra = reg[inside]
    ok = ra > 0
    lot_reg = np.zeros(lots_.n, dtype=np.int32)
    if ok.any():
        keys = lot_at[ok].astype(np.int64) * n_reg + ra[ok].astype(np.int64)
        u_k, c_k = np.unique(keys, return_counts=True)
        lu = u_k // n_reg
        ru = (u_k % n_reg).astype(np.int32)
        o_k = np.lexsort((-c_k, lu))
        ls, rs = lu[o_k], ru[o_k]
        first = np.empty(len(ls), dtype=bool)
        first[0] = True
        first[1:] = ls[1:] != ls[:-1]
        lot_reg[ls[first]] = rs[first]
    return ((lot_reg[lots_.a] > 0) & (lot_reg[lots_.b] > 0) & (lot_reg[lots_.a] != lot_reg[lots_.b])).astype(np.float32)


def _enclosure_cols_multi(
    wall_grid: np.ndarray,
    mapped: np.ndarray,
    lot_targets: list[lots_mod.Lots],
) -> list[list[np.ndarray]]:
    """Stream the 6 multiscale 2D connected-component enclosure specs one `int32` raster at a time,
    pooling each immediately onto every `Lots` in `lot_targets` so peak memory stays 1 raster per thread
    while computing `cv2.connectedComponents` once per quarter even when scoring both base and sub-lots."""
    limit = _city_limit(mapped)
    out: list[list[np.ndarray]] = [[] for _ in lot_targets]
    for thr, close_r in ENCLOSURE_SPECS:
        w0 = (limit | (wall_grid >= thr)).astype(np.uint8)
        if close_r > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
            w_m = cv2.morphologyEx(w0, cv2.MORPH_CLOSE, k)
        else:
            w_m = w0
        n_reg, reg = cv2.connectedComponents(((w_m == 0) & mapped).astype(np.uint8), connectivity=4)
        for idx, lt in enumerate(lot_targets):
            out[idx].append(_pool_enclosure_col(reg, n_reg, lt))
        del reg, w_m, w0
    return out


def score_pairs_from_wall_grid(
    wall_grid: np.ndarray,
    mapped: np.ndarray,
    crossings: dict[str, np.ndarray],
    lots_: lots_mod.Lots,
    *,
    enclosure_cols: list[np.ndarray] | None = None,
) -> np.ndarray:
    """Read tight crossing stats (mean/median max, top3, frac>0.5) + 2D enclosure directly from `wall_grid`."""
    H, W = wall_grid.shape
    n_pairs = len(lots_.a)
    n_base = 7 + len(ENCLOSURE_SPECS)
    pid = crossings["pair"]
    if len(pid) == 0:
        return np.zeros((n_pairs, 2 * n_base), dtype=np.float32)

    g0 = grid.to_grid(crossings["w0"]).astype(np.float32)
    g1 = grid.to_grid(crossings["w1"]).astype(np.float32)
    dc = g1[:, 0] - g0[:, 0]
    dr = g1[:, 1] - g0[:, 1]
    # Sample every crossing at exact ~1-px (`4 ft`) spacing so `top3` measures true 3-px wall thickness on short
    # touching fences AND wide park/boulevard crossings (up to `1200 ft`) never step over a thin wall!
    steps = np.clip(np.ceil(np.maximum(np.abs(dc), np.abs(dr))).astype(np.int32) + 1, 2, MAX_CROSSING_SAMPLES)
    n_c = len(pid)
    seg_max = np.empty(n_c, dtype=np.float32)
    top3 = np.empty(n_c, dtype=np.float32)
    len_ord = np.argsort(steps, kind="stable")
    chunk = 65_536
    for s0 in range(0, n_c, chunk):
        idx_c = len_ord[s0 : s0 + chunk]
        st_c = steps[idx_c]
        max_l = int(st_c[-1])
        j = np.arange(max_l, dtype=np.float32)[None, :]
        valid = j < st_c[:, None]
        u = np.clip(j / np.maximum(st_c - 1, 1).astype(np.float32)[:, None], 0.0, 1.0)
        cc = np.clip(np.rint(g0[idx_c, 0:1] + u * dc[idx_c, None]).astype(np.int32), 0, W - 1)
        rr = np.clip(np.rint(g0[idx_c, 1:2] + u * dr[idx_c, None]).astype(np.int32), 0, H - 1)
        vals = np.where(valid, wall_grid[rr, cc], -1.0)
        seg_max[idx_c] = vals.max(axis=1)
        k_eff = np.minimum(st_c, 3)
        if max_l >= 3:
            t3 = np.partition(vals, -3, axis=1)[:, -3:]
            t3_sum = np.where(t3 >= 0.0, t3, 0.0).sum(axis=1)
            top3[idx_c] = t3_sum / k_eff.astype(np.float32)
        else:
            top3[idx_c] = np.where(valid, vals, 0.0).sum(axis=1) / k_eff.astype(np.float32)

    raw_cnt = np.bincount(pid, minlength=n_pairs)
    has_cross = raw_cnt > 0
    cnt = np.maximum(raw_cnt.astype(np.float64), 1.0)
    p_max = np.where(has_cross, np.bincount(pid, weights=seg_max, minlength=n_pairs) / cnt, 0.5)
    p_top3 = np.where(has_cross, np.bincount(pid, weights=top3, minlength=n_pairs) / cnt, 0.5)
    frac50 = np.where(has_cross, np.bincount(pid, weights=(seg_max > 0.5), minlength=n_pairs) / cnt, 0.5).astype(np.float32)

    # Exact median (`q50`) of `seg_max` across crossings — kills T-junction corner clips cleanly!
    ord_p = np.lexsort((seg_max, pid))
    p_s, v_s = pid[ord_p], seg_max[ord_p]
    u_p, st, c_u = np.unique(p_s, return_index=True, return_counts=True)
    q50 = np.full(n_pairs, 0.5, dtype=np.float32)
    q50[u_p] = v_s[st + (c_u - 1) // 2]

    # 2D connected-component enclosure directly on `wall_grid` (closed cleanly at `city_limit`)
    enc_cols = enclosure_cols if enclosure_cols is not None else _enclosure_cols_multi(wall_grid, mapped, [lots_])[0]

    base = np.stack([
        np.ones(n_pairs, dtype=np.float32),
        has_cross.astype(np.float32),
        logit(np.clip(p_max, 1e-3, 1.0 - 1e-3)).astype(np.float32),
        logit(np.clip(q50, 1e-3, 1.0 - 1e-3)).astype(np.float32),
        logit(np.clip(p_top3, 1e-3, 1.0 - 1e-3)).astype(np.float32),
        frac50,
        (lots_.street > 0).astype(np.float32),
        *enc_cols,
    ], axis=1)
    is_st = (lots_.touching == 0).astype(np.float32)[:, None]
    return np.concatenate([base * (1.0 - is_st), base * is_st], axis=1)


def default_weights_file(series: str | None = None) -> Path:
    """Default 26-scalar calibration weights (`2000-digital-zoning`, clean April-2000 GIS alignment)."""
    del series
    return paths.zonereader_dir(paths.SERIES_2000) / "walls" / "weights.npz"


def write_walls(
    folder: Path,
    odds: dict[str, np.ndarray],
    evaluation: dict,
    weights: np.ndarray | None = None,
    *,
    base_odds: dict[str, np.ndarray] | None = None,
    sub: sublots_mod.SubLots | None = None,
    sub_gdf: gpd.GeoDataFrame | None = None,
    split_weights: np.ndarray | None = None,
) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for q in paths.QUARTERS:
        arrays: dict[str, np.ndarray] = {"lo_ab": odds[q].astype(np.float32)}
        if base_odds is not None and q in base_odds:
            arrays["lo_base"] = base_odds[q].astype(np.float32)
        np.savez_compressed(folder / f"walls_{q}.npz", **arrays)
    if weights is not None:
        np.savez_compressed(folder / "weights.npz", weights=np.asarray(weights, dtype=np.float64))
    if sub is not None:
        sublots_mod.write_sublots(folder, sub, sub_gdf, split_weights=split_weights)
    (folder / "evaluation.json").write_text(json.dumps(evaluation, indent=1) + "\n")


def _both_mapped_mask(lots_: lots_mod.Lots, mapped: np.ndarray) -> np.ndarray:
    lot_mapped = np.zeros(lots_.n, dtype=bool)
    cov_lots = lots_.lot[(lots_.lot >= 0) & mapped]
    if len(cov_lots):
        lot_mapped[cov_lots] = True
    return lot_mapped[lots_.a] & lot_mapped[lots_.b]


def build_walls(
    device: str | None = None,
    maps_dir: Path | None = None,
    weights_file: Path | None = None,
    wallgrid_dir: Path | None = None,
) -> dict:
    """Build wall-split sub-parcels and held-out `WallMapNet` wall log-odds for `paths.SERIES` and write
    atomically to `runs.WALLS_DIR`."""
    threads.limit_pools()
    t0 = time.perf_counter()
    lots_ = lots_mod.load_lots()
    table_path = paths.LOTS_DIR / "table.parquet"
    base_table = gpd.read_parquet(table_path) if table_path.is_file() else None
    fit_mode = paths.SERIES == paths.SERIES_2000 and lots_.known.any()

    saved_w = None
    saved_sw = None
    if not fit_mode:
        wf = Path(weights_file) if weights_file is not None else default_weights_file(paths.SERIES)
        if not wf.is_file():
            raise FileNotFoundError(
                f"missing 2000 wall calibration weights {wf}: run `zonereader-walls-{paths.SERIES_2000}` first"
            )
        saved_w = np.load(wf)["weights"].astype(np.float64)
        swf = wf.parent / "split_weights.npz"
        if swf.is_file():
            saved_sw = np.load(swf)["weights"].astype(np.float64)
            expected_sw = (len(paths.QUARTERS), sublots_mod.N_SPLIT_FEATURES)
            if saved_sw.shape != expected_sw:
                raise ValueError(
                    f"split weights shape mismatch: {saved_sw.shape} vs {expected_sw}; "
                    f"rerun `sfzmaps zonereader --series {paths.SERIES_2000} walls`"
                )
        elif base_table is not None:
            raise FileNotFoundError(
                f"missing 2000 split calibration weights {swf}: run `zonereader-walls-{paths.SERIES_2000}` first"
            )

    # 1. Load persisted 2D wall grids from `wallgrid/` (fast CPU path), or infer on the fly when absent
    if wallgrid_mod.has_wallgrid(wallgrid_dir=wallgrid_dir):
        grids, mapped = wallgrid_mod.load_wallgrid(wallgrid_dir=wallgrid_dir)
    else:
        grids = {}
        mapped = np.zeros(lots_.lot.shape, dtype=bool)
        with tempfile.TemporaryDirectory(prefix="wallmap_maps_") as tmp:
            root_maps = Path(maps_dir) if maps_dir is not None else Path(tmp)
            for q in paths.QUARTERS:
                wg, mp = infer_wall_grid(
                    paths.SERIES, q, paths.BOUNDARY_MODEL_DIR, lots_.lot.shape,
                    device=device, maps_dir=root_maps,
                )
                grids[q] = wg
                mapped |= mp

    # 2. Build strictly out-of-fold wall-split sub-parcels using the 4-fold learned split calibrator
    wall_grid_oof = wallgrid_mod.compose_oof_wall_grid(grids, lots_.lot, lots_.quarter)
    sub, sub_gdf, sub_summary, fitted_sw = sublots_mod.build_sublots(
        lots_, base_table, wall_grid_oof, mapped,
        fit_calibrator=fit_mode,
        split_weights=saved_sw,
        enc_grids=grids,
    )
    was_split = sub.n != lots_.n or len(sub.a) != len(lots_.a)

    # 3. Calibrate weights on unsplit base April 2000 pairs (fit_mode) and score sub-parcel pairs
    base_crossings = _extract_readout_crossings(lots_) if (fit_mode or not was_split) else None
    sub_crossings = _extract_readout_crossings(sub) if was_split else base_crossings
    assert sub_crossings is not None

    y_base = table_lines(lots_) if fit_mode else None
    base_both_mapped = _both_mapped_mask(lots_, mapped) if fit_mode else None
    sub_both_mapped = _both_mapped_mask(sub, mapped)

    odds: dict[str, np.ndarray] = {}
    base_odds: dict[str, np.ndarray] | None = {} if fit_mode else None
    weights: list[np.ndarray] = []
    quarters: dict[str, dict] = {}
    n_features = 0

    expected_feat = 2 * (7 + len(ENCLOSURE_SPECS))
    if not fit_mode:
        assert saved_w is not None
        if saved_w.shape[1] != expected_feat:
            raise ValueError(
                f"walls weights shape mismatch: {saved_w.shape[1]} vs {expected_feat} features; "
                f"rerun `sfzmaps zonereader --series {paths.SERIES_2000} walls`"
            )

    def _score_one_quarter(qi_q: tuple[int, str]):
        qi, q = qi_q
        wg = grids[q]
        if fit_mode:
            assert base_crossings is not None and y_base is not None and base_both_mapped is not None
            if was_split and len(base_crossings["pair"]) and len(sub_crossings["pair"]):
                enc_base, enc_sub = _enclosure_cols_multi(wg, mapped, [lots_, sub])
            else:
                enc_base = enc_sub = None
            X_base = score_pairs_from_wall_grid(wg, mapped, base_crossings, lots_, enclosure_cols=enc_base)
            n_feat = int(X_base.shape[1])
            train = training_pairs(lots_, qi) & base_both_mapped
            held = held_out_pairs(lots_, qi) & base_both_mapped
            w = fit_quarter(X_base, y_base, train)
            lo_b = X_base @ w
            if not base_both_mapped.all():
                lo_b = np.where(base_both_mapped, lo_b, np.nan)
            q_info = {
                "held_out_log_loss": round(log_loss(lo_b[held], y_base[held]), 6) if held.any() else None,
                "held_out_pairs": int(held.sum()),
                "training_log_loss": round(log_loss(lo_b[train], y_base[train]), 6) if train.any() else None,
                "training_pairs": int(train.sum()),
            }
            ll = q_info["held_out_log_loss"]
            log.info("%s: held-out log loss %s on %d pairs", q, f"{ll:.4f}" if ll is not None else "n/a", held.sum())
            X_sub = (
                score_pairs_from_wall_grid(wg, mapped, sub_crossings, sub, enclosure_cols=enc_sub)
                if was_split else X_base
            )
            lo_s = X_sub @ w
        else:
            assert saved_w is not None
            X_sub = score_pairs_from_wall_grid(wg, mapped, sub_crossings, sub)
            n_feat = int(X_sub.shape[1])
            lo_s = X_sub @ saved_w[qi]
            w = None
            lo_b = None
            q_info = None

        # Mark pairs touching unmapped/missing sheet gaps as `NaN` (unread) so `temporal.blend_walls`
        # ignores them in neighboring eras and `city.wall_odds` treats them as hard `UNREAD_ODDS` walls.
        if not sub_both_mapped.all():
            lo_s = np.where(sub_both_mapped, lo_s, np.nan)
        if not fit_mode:
            q_info = {"positive_pairs": int(np.sum(np.isfinite(lo_s) & (lo_s > 0)))}
        return q, n_feat, w, (None if lo_b is None else lo_b.astype(np.float32)), lo_s.astype(np.float32), q_info

    with ThreadPoolExecutor(max_workers=len(paths.QUARTERS)) as pool:
        results = list(pool.map(_score_one_quarter, list(enumerate(paths.QUARTERS))))

    for q, n_feat, w, lo_b, lo_s, q_info in results:
        n_features = n_feat
        if fit_mode:
            assert base_odds is not None and w is not None and lo_b is not None
            base_odds[q] = lo_b
            weights.append(w)
        assert q_info is not None
        quarters[q] = q_info
        odds[q] = lo_s

    evaluation = {
        "series": paths.SERIES,
        "pairs": len(sub.a),
        "base_pairs": len(lots_.a),
        "sublots": {k: v for k, v in sub_summary.items() if k != "seconds"},
        "features": n_features,
        "model": "WallMapNet",
        "quarters": quarters,
    }
    part = runs.fresh_folder(runs.WALLS_DIR)
    write_walls(
        part, odds, evaluation,
        weights=np.asarray(weights, dtype=np.float64) if fit_mode else None,
        base_odds=base_odds,
        sub=sub,
        sub_gdf=sub_gdf,
        split_weights=fitted_sw if fit_mode else None,
    )
    runs.replace_folder(part, runs.WALLS_DIR)
    return {**evaluation, "folder": str(runs.WALLS_DIR), "seconds": round(time.perf_counter() - t0, 1)}
