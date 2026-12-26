"""Infer held-out `PatternNet` posteriors for one pattern series (`1921`, `1929`, `1935`, or `1948`), apply
stacked-condo footprint inheritance, tightly gated temporal consistency, contrast-sensitive touching-parcel Potts MRF,
and human review overrides, writing standard `runs/final.npz`, `report.json`, and `review_queue.{json,html}`."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
from PIL import Image
import torch

from sfzmaps import config, gpu
from sfzmaps.find import device as find_device, pages
from sfzmaps.zonereader import grid, lots as lots_mod, paths, reviews, runs, search, temporal
from sfzmaps.zonereader.pattern import data as pdata
from sfzmaps.zonereader.pattern.model import CLASSES, N_CLASSES, PatternNet, read_pattern_page
from sfzmaps.zonereader.pattern.split import split_multi_zone_parcels  # noqa: F401


def _lots_series(series: str) -> str:
    """Return `series` if its `lots/` directory exists, else `paths.DEFAULT_SERIES` (identical DataSF parcel grid)."""
    if (paths.zonereader_dir(series) / "lots" / "lots.npz").is_file():
        return series
    return paths.SERIES_2000


def infer_series_posteriors(
    series: str | None = None,
    model_dir: Path | None = None,
    out_dir: Path | None = None,
    device: str | None = None,
) -> dict:
    """Infer strictly held-out quarter `PatternNet` probabilities on every sheet of `series` and pool onto parcels.
    Writes `posteriors.npz` atomically into `data/zonereader/<series>/pattern/`."""
    s = series or paths.SERIES
    mdir = Path(model_dir or paths.PATTERN_MODEL_DIR)
    target = Path(out_dir or (paths.zonereader_dir(s) / "pattern"))
    ls = _lots_series(s)
    lots_dir = paths.zonereader_dir(ls) / "lots"
    lots_ = lots_mod.load_lots(ls)
    tbl = gpd.read_parquet(lots_dir / "table.parquet")
    blklots = tbl["blklot"].astype(str).values
    centroids = lots_mod.lot_centroids(tbl.geometry.values)
    stack_group = pdata.stack_groups_from_centroids(centroids)
    q_lot = lots_.quarter.astype(np.int8)
    lot_grid = lots_.lot
    gh, gw = lot_grid.shape
    n_lots = lots_.n

    dev = torch.device(device or find_device.default_device())
    sum_p = np.zeros((n_lots, N_CLASSES), dtype=np.float64)
    sum_w = np.zeros(n_lots, dtype=np.float64)
    # Compact 8 ft/px city grid accumulator (used by Option B to split multi-zone large parcels like Horace Mann)
    cg_h, cg_w = (gh + 1) // 2, (gw + 1) // 2
    grid_p = np.zeros((N_CLASSES, cg_h, cg_w), dtype=np.float32)
    grid_w = np.zeros((cg_h, cg_w), dtype=np.float32)

    # Pre-normalize sheets once
    sheet_items = []
    for _, sh in pages.sheets(s):
        if not (config.DATA_DIR / "warp" / s / sh / "transform.json").is_file():
            continue
        d = pdata.normalize_sheet_channels(s, sh)
        ci, ri = pdata.sheet_grid_coords(d["transform"], d["lum"].shape[0], d["lum"].shape[1], float(d["scale"]), stride=2)
        in_g = (ci >= 0) & (ci < gw) & (ri >= 0) & (ri < gh)
        lid_sub = np.where(in_g, lot_grid[np.clip(ri, 0, gh - 1), np.clip(ci, 0, gw - 1)], -1)
        quarters_present = set(int(q_lot[l]) for l in np.unique(lid_sub[lid_sub >= 0]))
        sheet_items.append((sh, d, ci, ri, lid_sub, quarters_present))

    with gpu.gpu_turn(exclusive=True, device=dev):
        for qi, qname in enumerate(paths.QUARTERS):
            ck = torch.load(mdir / f"pattern_{qname}.pt", map_location="cpu", weights_only=False)
            net = PatternNet(in_channels=3, n_classes=N_CLASSES, width=int(ck["width"]))
            net.load_state_dict(ck["state_dict"])
            net.to(dev).eval()

            sp_q = np.zeros((n_lots, N_CLASSES), dtype=np.float64)
            sw_q = np.zeros(n_lots, dtype=np.float64)
            for sh, d, ci, ri, lid_sub, q_set in sheet_items:
                if qi not in q_set:
                    continue
                lum = d["lum"].astype(np.float32) / 255.0
                st = d["street"].astype(np.float32) / 255.0
                ed = d["edge"].astype(np.float32) / 255.0
                kp = d["keep"].astype(bool)
                kp_p = d["keep_printed"].astype(bool)
                # Build quarter-active mask at full resolution so `read_pattern_page` skips tiles outside quarter `qi`
                q_sub = (lid_sub >= 0) & (q_lot[np.maximum(lid_sub, 0)] == qi)
                active_q = np.zeros(lum.shape, dtype=bool)
                active_q[::2, ::2] = q_sub
                active_q &= kp_p
                if not active_q.any():
                    continue
                probs = read_pattern_page(net, lum, st, ed, kp, dev, tta=True, active=active_q)

                # Downweight streets only (never `edge`, which runs right through narrow 100-ft `C` strips)
                w_int = np.clip(1.0 - 1.0 * st, 0.10, 1.0)
                ink = ((d["lum"] < 185) & kp_p).astype(np.float32)
                dens = cv2.boxFilter(ink, -1, (115, 115), normalize=True)
                w_px = w_int * np.clip(dens / 0.04, 0.15, 1.0) * kp_p.astype(np.float32)
                w_sub = w_px[::2, ::2]
                ok = (w_sub > 1e-6) & (lid_sub >= 0)
                if not ok.any():
                    continue
                lid = lid_sub[ok]
                ww = w_sub[ok].astype(np.float64)
                sw_q += np.bincount(lid, weights=ww, minlength=n_lots)
                p_sub = probs[:, ::2, ::2]
                for c in range(N_CLASSES):
                    sp_q[:, c] += np.bincount(lid, weights=ww * p_sub[c][ok], minlength=n_lots)

                # Accumulate strictly held-out quarter `qi` pixels onto the 8 ft/px citywide grid
                ok_q = ok & (q_lot[np.maximum(lid_sub, 0)] == qi)
                if ok_q.any():
                    gr = ri[ok_q] >> 1
                    gc = ci[ok_q] >> 1
                    wq = w_sub[ok_q].astype(np.float32)
                    np.add.at(grid_w, (gr, gc), wq)
                    for c in range(N_CLASSES):
                        np.add.at(grid_p[c], (gr, gc), wq * p_sub[c][ok_q])
            mq = q_lot == qi
            sum_p[mq] = sp_q[mq]
            sum_w[mq] = sw_q[mq]

    # Stacked-condo footprint inheritance
    n_grp = int(stack_group.max()) + 1
    grp_w = np.bincount(stack_group, weights=sum_w, minlength=n_grp)
    grp_p = np.column_stack([np.bincount(stack_group, weights=sum_p[:, c], minlength=n_grp) for c in range(N_CLASSES)])
    no_mass = (sum_w <= 1e-6) & (grp_w[stack_group] > 1e-6)
    sum_w[no_mass] = grp_w[stack_group[no_mass]]
    sum_p[no_mass] = grp_p[stack_group[no_mass]]

    prob = np.full((n_lots, N_CLASSES), 1.0 / N_CLASSES, dtype=np.float64)
    has = sum_w > 1e-6
    prob[has] = sum_p[has] / sum_w[has, None]
    prob = np.clip(prob, 1e-5, 1.0)
    prob /= prob.sum(axis=1, keepdims=True)

    part = runs.fresh_folder(target)
    np.savez_compressed(part / "posteriors.npz", prob=prob.astype(np.float32), mass=sum_w.astype(np.float32),
                        classes=np.array(CLASSES))
    # Save compact 8 ft/px citywide class + confidence PNGs for multi-zone large-parcel splitting (Option B)
    g_has = grid_w > 1e-6
    class_grid = np.full((cg_h, cg_w), 255, dtype=np.uint8)
    conf_grid = np.zeros((cg_h, cg_w), dtype=np.uint8)
    if g_has.any():
        gp_norm = np.zeros_like(grid_p)
        gp_norm[:, g_has] = grid_p[:, g_has] / grid_w[g_has]
        class_grid[g_has] = gp_norm[:, g_has].argmax(axis=0).astype(np.uint8)
        conf_grid[g_has] = np.rint(np.clip(gp_norm[:, g_has].max(axis=0), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(class_grid, mode="L").save(part / "class_grid.png")
    Image.fromarray(conf_grid, mode="L").save(part / "conf_grid.png")
    summary = {"series": s, "lots": int(n_lots), "covered_lots": int(has.sum()), "classes": list(CLASSES)}
    (part / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    runs.replace_folder(part, target)
    return summary


def solve_boundary_aware_mrf(
    prob: np.ndarray,
    mass: np.ndarray,
    touch_a: np.ndarray,
    touch_b: np.ndarray,
    touch_px: np.ndarray,
    U_override: np.ndarray | None = None,
    beta: float = 0.85,
    js_tau: float = 0.22,
) -> np.ndarray:
    """Contrast-sensitive Potts MRF on touching parcels: strong smoothing inside uniform zones,
    weak smoothing across sharp visual pattern transitions (such as 100-ft commercial strips)."""
    prob_safe = np.clip(np.asarray(prob, dtype=np.float64), 1e-6, 1.0)
    prob_safe = prob_safe / prob_safe.sum(axis=1, keepdims=True)
    rel = np.clip(np.log1p(mass * 20.0) / 3.0, 0.25, 1.5)
    U = -np.log(prob_safe) * rel[:, None]
    if U_override is not None:
        U = U_override
    else:
        U -= U.min(axis=1, keepdims=True)

    pa, pb = prob_safe[touch_a], prob_safe[touch_b]
    pm = 0.5 * (pa + pb)
    js = 0.5 * (np.sum(pa * np.log(pa / pm), axis=1) + np.sum(pb * np.log(pb / pm), axis=1))
    len_scale = np.clip(np.sqrt(touch_px / 15.0), 0.5, 2.0)
    odds = -(beta * len_scale * np.exp(-js / js_tau))

    p = U.argmin(axis=1)
    p = search.expansion_moves(U, touch_a, touch_b, odds, 0.0, p)
    p = search.expansion_moves(U, touch_a, touch_b, odds, 0.0, p)
    return p


def solve_pattern_series(series: str | None = None, out_dir: Path | None = None) -> dict:
    """Solve one pattern map (`1921`..`1948`) using its cached posteriors, tightly gated adjacent-era posteriors,
    boundary-aware MRF, and any committed review overrides.  Writes `runs/final.npz`, `report.json`, and
    `review_queue.{json,html}` atomically into `data/zonereader/<series>/solve/`."""
    s = series or paths.SERIES
    root = paths.zonereader_dir(s)
    pz = np.load(root / "pattern" / "posteriors.npz")
    prob = pz["prob"].astype(np.float64)
    mass = pz["mass"].astype(np.float64)

    # Load chronologically adjacent pattern era posteriors if present (for tightly gated blending)
    nbr_probs = []
    for nb in paths.temporal_neighbours(s):
        nf = paths.zonereader_dir(nb) / "pattern" / "posteriors.npz"
        if nf.is_file():
            np_arr = np.load(nf)["prob"].astype(np.float64)
            if np_arr.shape == prob.shape:
                nbr_probs.append(np_arr)
    prob_blended = temporal.blend_pattern_posteriors(prob, nbr_probs)

    ls = _lots_series(s)
    lots_ = lots_mod.load_lots(ls)
    tbl = gpd.read_parquet(paths.zonereader_dir(ls) / "lots" / "table.parquet")
    blklots = tbl["blklot"].astype(str).values
    centroids = lots_mod.lot_centroids(tbl.geometry.values)
    touch_a, touch_b, touch_px = pdata.touching_pairs_from_raster(lots_.lot, lots_.n)

    rel = np.clip(np.log1p(mass * 20.0) / 3.0, 0.25, 1.5)
    U = -np.log(np.clip(prob_blended, 1e-5, 1.0)) * rel[:, None]
    U -= U.min(axis=1, keepdims=True)
    constraints = reviews.load_reviews(s)
    names = list(CLASSES)
    U, names, _ = reviews.apply_review_constraints(U, names, blklots, constraints)
    pred = solve_boundary_aware_mrf(prob_blended, mass, touch_a, touch_b, touch_px, U_override=U)
    # Reviewed lots assigned an out-of-CLASSES code carry hard override confidence 1.0 (never aliased to class `U`)
    in_base = pred < N_CLASSES
    posterior = np.ones(lots_.n, dtype=np.float32)
    if in_base.any():
        posterior[in_base] = prob_blended[np.flatnonzero(in_base), pred[in_base]].astype(np.float32)

    target = Path(out_dir or (root / "assemble"))
    part = runs.fresh_folder(target)
    run_path = part / "runs" / f"{runs.FINAL_RUN}.npz"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run_path, pred=pred.astype(np.int32), names=np.array(names), posterior=posterior)

    # Pad prob_blended if review constraints introduced extra codes so review queue uses exact `names`
    if len(names) > N_CLASSES:
        prob_q = np.zeros((lots_.n, len(names)), dtype=np.float64)
        prob_q[:, :N_CLASSES] = prob_blended
        prob_q[~in_base, :] = 0.0
        prob_q[~in_base, pred[~in_base]] = 1.0
    else:
        prob_q = prob_blended
    q_items = reviews.rank_pattern_review_queue(
        prob_q, pred, names, blklots, centroids,
        nbr_prob=nbr_probs[0] if nbr_probs else None,
    )
    reviews.write_review_queue(part, s, q_items, ink_path=root / "page" / "ink.png")

    counts = {names[int(c)]: int(n_c) for c, n_c in zip(*np.unique(pred, return_counts=True))}
    rep = {
        "series": s,
        "reader": "PatternNet",
        "lots": int(lots_.n),
        "reviews_applied": len(constraints),
        "flagged_blocks": len(q_items),
        "temporal_neighbours": [nb for nb in paths.temporal_neighbours(s) if (paths.zonereader_dir(nb) / "pattern" / "posteriors.npz").is_file()],
        "class_counts": counts,
    }
    (part / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    runs.replace_folder(part, target)
    return rep
