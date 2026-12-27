"""Parcel-pair wall log-odds (`sfzmaps zonereader walls`) from `WallMapNet` 2D wall maps.

Clean 3-step readout directly from `WallMapNet`'s single 2D wall probability grid:
  1. Run held-out `WallMapNet` (`boundary_{q}.pt`) over every sheet and project onto the `4 ft/px` city grid
     (weighted across overlapping sheets by `local_ink_density^4`, no dilation bloat).
  2. Read each neighbor pair's wall signal directly from the 2D wall grid:
       - Tight straight crossings (`touch_ext=6 ft`, `street_ext=12 ft`): mean & median (`q50`) of `max` and
         `top3_mean` across up to 8 crossings (median kills T-junction corner clips!) plus `frac > 0.5`.
       - 2D connected-component enclosure (`city_limit | (wall >= thr)` at `thr=(0.12, 0.25, 0.45)` x `close=(0, 2)`).
  3. Calibrate those 13 signals x `{touching, across-street}` (26 scalars total) strictly on the other 3 quarters
     on `2000-digital-zoning`, and apply directly on every transfer series (`height`, `1960`..`1996`).
"""
from __future__ import annotations

import json
import logging
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.special import expit, logit

from sfzmaps import gpu, threads
from sfzmaps.find import device as find_device, pages
from sfzmaps.zonereader import grid, lots as lots_mod, page as zr_page, paths, runs
from sfzmaps.zonereader.boundary import cuts as cuts_mod, model as model_mod
from sfzmaps.zonereader.codenet import inknet as inknet_mod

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


def infer_wall_grid(
    series: str,
    q_name: str,
    model_dir: Path,
    shape: tuple[int, int],
    *,
    device: str | None = None,
    maps_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer `WallMapNet` on every sheet of `series` and project cleanly onto the `4 ft/px` city grid."""
    dev = device or find_device.default_device()
    ckpt = Path(model_dir) / f"boundary_{q_name}.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"missing boundary model {ckpt}: run `sfzmaps zonereader boundary`")

    out_dir = (Path(maps_dir) / q_name) if maps_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    H, W = shape
    num = np.zeros((H, W), dtype=np.float32)
    den = np.zeros((H, W), dtype=np.float32)
    mapped = np.zeros((H, W), dtype=bool)
    t0 = time.perf_counter()

    with gpu.gpu_turn(exclusive=True, device=dev):
        net = model_mod.load_checkpoint(ckpt, device=dev)
        for sh in paths.sheet_names(series):
            cached = (out_dir / f"{sh}.png") if out_dir is not None else None
            ink_u8, layers_u8, keep, tr = inknet_mod.load_ink_stripped_and_transform(series, sh, device=dev)
            ph, pw = ink_u8.shape
            if cached is not None and cached.is_file():
                prob = np.asarray(Image.open(cached)).astype(np.float32) / 255.0
                if prob.shape != (ph, pw):
                    fpp = inknet_mod.sheet_ft_per_px(tr, (ph, pw))
                    prob = model_mod.read_page(net, ink_u8, layers_u8, keep, fpp, dev)
                    Image.fromarray(np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)).save(cached)
            else:
                fpp = inknet_mod.sheet_ft_per_px(tr, (ph, pw))
                prob = model_mod.read_page(net, ink_u8, layers_u8, keep, fpp, dev)
                if cached is not None:
                    Image.fromarray(np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)).save(cached)

            lum = pages.load_scan((series, sh))
            dens = cuts_mod.local_ink_density(lum, keep)
            quad = zr_page.crop_quad(keep)
            box = zr_page.grid_box(tr, quad, shape)
            for rows, cols, on, yi, xi in zr_page.sheet_px(tr, keep, shape, box):
                if not on.any():
                    continue
                y_on, x_on = yi[on], xi[on]
                w = (dens[y_on, x_on] ** 4) + 1e-10
                sub_n = num[rows, cols]
                sub_d = den[rows, cols]
                sub_m = mapped[rows, cols]
                sub_n[on] += prob[y_on, x_on] * w
                sub_d[on] += w
                sub_m[on] = True

    wall_grid = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)
    log.info("inferred + projected WallMapNet grid for %s (%s) in %.1fs", series, q_name, time.perf_counter() - t0)
    return wall_grid, mapped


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


def score_pairs_from_wall_grid(
    wall_grid: np.ndarray,
    mapped: np.ndarray,
    crossings: dict[str, np.ndarray],
    lots_: lots_mod.Lots,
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
    # Process in length-sorted chunks so padded width matches each chunk's true crossing length (fast & low RAM)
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
            # Replace any `-1.0` padding (only when `st_c == 2`) cleanly with `0.0` before dividing by `k_eff`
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
    limit = _city_limit(mapped)
    inside = lots_.lot >= 0
    lot_at = lots_.lot[inside]
    enc_cols: list[np.ndarray] = []
    for thr, close_r in ENCLOSURE_SPECS:
        w0 = (limit | (wall_grid >= thr)).astype(np.uint8)
        if close_r > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
            w_m = cv2.morphologyEx(w0, cv2.MORPH_CLOSE, k)
        else:
            w_m = w0
        n_reg, reg = cv2.connectedComponents(((w_m == 0) & mapped).astype(np.uint8), connectivity=4)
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
        enc_cols.append(((lot_reg[lots_.a] > 0) & (lot_reg[lots_.b] > 0) & (lot_reg[lots_.a] != lot_reg[lots_.b])).astype(np.float32))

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


def write_walls(folder: Path, odds: dict[str, np.ndarray], evaluation: dict, weights: np.ndarray | None = None) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for q in paths.QUARTERS:
        np.savez_compressed(folder / f"walls_{q}.npz", lo_ab=odds[q].astype(np.float32))
    if weights is not None:
        np.savez_compressed(folder / "weights.npz", weights=np.asarray(weights, dtype=np.float64))
    (folder / "evaluation.json").write_text(json.dumps(evaluation, indent=1) + "\n")


def build_walls(device: str | None = None, maps_dir: Path | None = None, weights_file: Path | None = None) -> dict:
    """Build held-out `WallMapNet` wall log-odds for `paths.SERIES` and write atomically to `runs.WALLS_DIR`."""
    threads.limit_pools()
    t0 = time.perf_counter()
    lots_ = lots_mod.load_lots()
    crossings = _extract_readout_crossings(lots_)
    fit_mode = paths.SERIES == paths.SERIES_2000 and lots_.known.any()
    y = table_lines(lots_) if fit_mode else None

    saved_w = None
    if not fit_mode:
        wf = Path(weights_file) if weights_file is not None else default_weights_file(paths.SERIES)
        if not wf.is_file():
            raise FileNotFoundError(f"missing 2000 wall calibration weights {wf}: run `zonereader-walls-{paths.SERIES_2000}` first")
        saved_w = np.load(wf)["weights"].astype(np.float64)

    odds: dict[str, np.ndarray] = {}
    weights: list[np.ndarray] = []
    quarters: dict[str, dict] = {}
    n_features = 0

    with tempfile.TemporaryDirectory(prefix="wallmap_maps_") as tmp:
        root_maps = Path(maps_dir) if maps_dir is not None else Path(tmp)
        for qi, q in enumerate(paths.QUARTERS):
            wall_grid, mapped = infer_wall_grid(
                paths.SERIES, q, paths.BOUNDARY_MODEL_DIR, lots_.lot.shape,
                device=device, maps_dir=root_maps,
            )
            X = score_pairs_from_wall_grid(wall_grid, mapped, crossings, lots_)
            n_features = int(X.shape[1])
            lot_mapped = np.zeros(lots_.n, dtype=bool)
            cov_lots = lots_.lot[(lots_.lot >= 0) & mapped]
            if len(cov_lots):
                lot_mapped[cov_lots] = True
            both_mapped = lot_mapped[lots_.a] & lot_mapped[lots_.b]
            if fit_mode:
                assert y is not None
                train = training_pairs(lots_, qi) & both_mapped
                held = held_out_pairs(lots_, qi) & both_mapped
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
                if saved_w.shape[1] != X.shape[1]:
                    raise ValueError(
                        f"walls weights shape mismatch: {saved_w.shape[1]} vs {X.shape[1]} features; "
                        f"rerun `sfzmaps zonereader --series {paths.SERIES_2000} walls`"
                    )
                lo = X @ saved_w[qi]
            # Mark pairs touching unmapped/missing sheet gaps as `NaN` (unread) so `temporal.blend_walls`
            # ignores them in neighboring eras and `city.wall_odds` treats them as hard `UNREAD_ODDS` walls!
            if not both_mapped.all():
                lo = np.where(both_mapped, lo, np.nan)
            if not fit_mode:
                quarters[q] = {"positive_pairs": int(np.sum(np.isfinite(lo) & (lo > 0)))}
            odds[q] = lo.astype(np.float32)

    evaluation = {
        "series": paths.SERIES,
        "pairs": len(lots_.a),
        "features": n_features,
        "model": "WallMapNet",
        "quarters": quarters,
    }
    part = runs.fresh_folder(runs.WALLS_DIR)
    write_walls(part, odds, evaluation, weights=np.asarray(weights, dtype=np.float64) if fit_mode else None)
    runs.replace_folder(part, runs.WALLS_DIR)
    return {**evaluation, "folder": str(runs.WALLS_DIR), "seconds": round(time.perf_counter() - t0, 1)}
