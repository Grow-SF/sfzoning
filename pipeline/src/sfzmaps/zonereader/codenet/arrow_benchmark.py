"""Pure, decoupled real-map benchmarks for `ArrowNet` (strictly eval-only — zero training leakage):

1. `benchmark_2000_citywide`: Cross-checks ALL kept prints on `2000-digital-zoning` against the ground-truth
   2000 parcel zoning table (`lots/lots.npz`), measuring citywide tip-in-matching-parcel accuracy, likely FPs
   (`here == code` & `tip != code`), and likely missed arrows (`here != code` & `p_leader < 0.50`).
2. `benchmark_human_arrows`: Evaluates held-out `ArrowNet` predictions against the frozen human-audited
   real-map benchmark (`pipeline/inputs/hand-labels-training/arrow_benchmark.csv`, never trained on by
   `codenet/data.py`), reporting overall, valid-codes-only, and per-stratum Precision, Recall, F1, AUROC,
   and tip error (`p50` / `<= 50 ft`) across `exhaustive_sheet`, `flagged_audit`, `missed_outside`, and `cross_era`.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from sfzmaps import config
from sfzmaps.zonereader import grid, labels, paths

DEFAULT_BENCHMARK_CSV = config.INPUTS_DIR / "hand-labels-training" / "arrow_benchmark.csv"


def _lookup_parcel_codes(
    wx: np.ndarray,
    wy: np.ndarray,
    lot_r: np.ndarray,
    grown_r: np.ndarray,
    tbl: np.ndarray,
    near_px: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(exact_code, near_code, exact_lot_idx)` at world coordinates `(wx, wy)`.
    Out-of-bounds or non-finite coordinates return `("", "", -1)`.
    `near_code` falls back to `grown_r` only when `(wx, wy)` sits on a street/lot border within Euclidean
    radius `<= near_px` grid cells (`near_px * grid.FT_PER_PX = 16 ft`) of a real parcel."""
    n = len(wx)
    if n == 0 or len(tbl) == 0:
        empty_s = np.full(n, "", dtype=object)
        return empty_s, empty_s.copy(), np.full(n, -1, dtype=np.int32)
    h, w = lot_r.shape
    fin = np.isfinite(wx) & np.isfinite(wy)
    exact = np.full(n, "", dtype=object)
    near = np.full(n, "", dtype=object)
    li = np.full(n, -1, dtype=np.int32)
    if not fin.any():
        return exact, near, li

    f_idx = np.flatnonzero(fin)
    gxy = np.floor(grid.to_grid(np.column_stack([wx[f_idx], wy[f_idx]]))).astype(np.int64)
    col = gxy[:, 0]
    row = gxy[:, 1]
    in_b = (col >= 0) & (col < w) & (row >= 0) & (row < h)
    if not in_b.any():
        return exact, near, li

    v_idx = f_idx[in_b]
    v_col = col[in_b]
    v_row = row[in_b]
    v_li = lot_r[v_row, v_col]
    li[v_idx] = v_li
    has_l = v_li >= 0
    if has_l.any():
        hi = v_idx[has_l]
        exact[hi] = tbl[v_li[has_l]]
        near[hi] = exact[hi]

    # Euclidean disk check (`dr^2 + dc^2 <= near_px^2`) for near-border street points
    r2_max = near_px * near_px
    miss_loc = np.flatnonzero(~has_l)
    for k in miss_loc:
        ri, ci = int(v_row[k]), int(v_col[k])
        r0, r1 = max(0, ri - near_px), min(h, ri + near_px + 1)
        c0, c1 = max(0, ci - near_px), min(w, ci + near_px + 1)
        sub_l = lot_r[r0:r1, c0:c1] >= 0
        if not sub_l.any():
            continue
        ys, xs = np.nonzero(sub_l)
        if int(((ys + r0 - ri) ** 2 + (xs + c0 - ci) ** 2).min()) <= r2_max:
            gi = int(grown_r[ri, ci])
            if 0 <= gi < len(tbl):
                near[v_idx[k]] = tbl[gi]
    return exact, near, li


def _zone_label(code_str: str, lot_idx: int, valid_xy: bool = True) -> str:
    if not valid_xy:
        return "INVALID"
    if code_str:
        return code_str
    return "STREET" if lot_idx < 0 else "BLANK_LOT"


def benchmark_2000_citywide(series: str = paths.SERIES_2000) -> dict:
    """Automated citywide real-map arrow benchmark against the 2000 parcel ground-truth table (eval-only)."""
    src = labels.assemble_source(series)
    df, sc = labels._load_prints_and_scores(src)
    keep = labels.keep_print_mask(df, sc, series)
    lz = np.load(paths.zonereader_dir(series) / "lots" / "lots.npz", allow_pickle=False)
    tbl = lz["table"].astype(str)
    lot_r = lz["lot"]
    grown_r = lz["grown"]

    wx = df["x"].to_numpy(dtype=np.float64)
    wy = df["y"].to_numpy(dtype=np.float64)
    aft = sc["arrow_ft"].astype(np.float64)
    p_ldr = sc["p_leader"].astype(np.float64)
    sh_arr = df["sheet"].astype(str).to_numpy()
    codes = np.array([labels.canon_for_series(str(c), series) or "" for c in sc["top_code"]], dtype=object)

    fin_tip = np.all(np.isfinite(aft), axis=1)
    tip_wx = np.where(fin_tip, wx + aft[:, 0], np.nan)
    tip_wy = np.where(fin_tip, wy + aft[:, 1], np.nan)

    gt_here, _, li_here = _lookup_parcel_codes(wx, wy, lot_r, grown_r, tbl)
    gt_tip, gt_tip_near, li_tip = _lookup_parcel_codes(tip_wx, tip_wy, lot_r, grown_r, tbl)

    def _bucket(mask: np.ndarray) -> dict:
        n = int(mask.sum())
        here_match = int((mask & (gt_here == codes) & (gt_here != "")).sum())
        here_diff = int((mask & (gt_here != codes) & (gt_here != "")).sum())
        here_street = int((mask & (li_here < 0)).sum())
        here_blank = int((mask & (li_here >= 0) & (gt_here == "")).sum())
        tip_match_exact = int((mask & fin_tip & (gt_tip == codes) & (gt_tip != "")).sum())
        tip_match_near = int((mask & fin_tip & (gt_tip_near == codes) & (gt_tip_near != "")).sum())
        tip_diff = int((mask & fin_tip & (gt_tip_near != codes) & (gt_tip_near != "")).sum())
        tip_street = int((mask & fin_tip & (li_tip < 0) & (gt_tip_near == "")).sum())
        tip_blank = int((mask & fin_tip & (li_tip >= 0) & (gt_tip_near == "")).sum())
        likely_tp = int((mask & fin_tip & (gt_here != codes) & (gt_tip_near == codes) & (gt_tip_near != "")).sum())
        likely_fp = int((mask & fin_tip & (gt_here == codes) & (gt_tip_near != codes) & (gt_tip_near != "")).sum())
        return {
            "n": n,
            "here_match": here_match,
            "here_diff": here_diff,
            "here_street": here_street,
            "here_blank": here_blank,
            "tip_match_exact": tip_match_exact,
            "tip_match_near": tip_match_near,
            "tip_match_rate": round(tip_match_near / max(n, 1), 4),
            "tip_diff": tip_diff,
            "tip_street": tip_street,
            "tip_blank": tip_blank,
            "likely_tp": likely_tp,
            "likely_fp": likely_fp,
        }

    flagged_m = keep & (p_ldr >= labels.LEADER_PROB_MIN)
    border_m = keep & (p_ldr >= 0.30) & (p_ldr < labels.LEADER_PROB_MIN)
    low_m = keep & (p_ldr >= 0.15) & (p_ldr < 0.30)
    unflagged_m = keep & (p_ldr < 0.15)

    # Suspect FPs: flagged (`p >= 0.50`) whose tip lands in a known DIFFERENT zone (or non-finite tip)
    fp_idx = np.flatnonzero(flagged_m & ((~fin_tip) | ((gt_tip_near != codes) & (gt_tip_near != ""))))
    fp_idx = fp_idx[np.argsort(-p_ldr[fp_idx])]
    suspect_fps = [
        {
            "print_idx": int(i),
            "sheet": str(sh_arr[i]),
            "code": str(codes[i]),
            "p_leader": round(float(p_ldr[i]), 3),
            "gt_here": _zone_label(str(gt_here[i]), int(li_here[i])),
            "gt_tip": _zone_label(str(gt_tip_near[i]), int(li_tip[i]), valid_xy=bool(fin_tip[i])),
            "wx": round(float(wx[i]), 1),
            "wy": round(float(wy[i]), 1),
        }
        for i in fp_idx[:20]
    ]

    # Suspect FNs: unflagged (`p < 0.50`) sitting inside a DIFFERENT parcel zone (`gt_here != code`)
    fn_idx = np.flatnonzero(keep & (p_ldr < labels.LEADER_PROB_MIN) & (gt_here != codes) & (gt_here != ""))
    fn_idx = fn_idx[np.argsort(-p_ldr[fn_idx])]
    suspect_fns = [
        {
            "print_idx": int(i),
            "sheet": str(sh_arr[i]),
            "code": str(codes[i]),
            "p_leader": round(float(p_ldr[i]), 3),
            "gt_here": _zone_label(str(gt_here[i]), int(li_here[i])),
            "gt_tip": _zone_label(str(gt_tip_near[i]), int(li_tip[i]), valid_xy=bool(fin_tip[i])),
            "wx": round(float(wx[i]), 1),
            "wy": round(float(wy[i]), 1),
        }
        for i in fn_idx[:20]
    ]

    return {
        "series": series,
        "kept_prints": int(keep.sum()),
        "buckets": {
            "flagged_ge_0.50": _bucket(flagged_m),
            "borderline_0.30_0.50": _bucket(border_m),
            "low_0.15_0.30": _bucket(low_m),
            "unflagged_lt_0.15": _bucket(unflagged_m),
        },
        "suspect_fps_diff_zone_count": int(len(fp_idx)),
        "suspect_fps_top": suspect_fps,
        "suspect_fns_outside_count": int(len(fn_idx)),
        "suspect_fns_top": suspect_fns,
    }


def _binary_metrics(
    p: np.ndarray,
    y: np.ndarray,
    tip_err: np.ndarray,
    thr: float = labels.LEADER_PROB_MIN,
) -> dict:
    n = int(len(y))
    pos = y == 1
    neg = y == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    tp = int(((p >= thr) & pos).sum())
    fp = int(((p >= thr) & neg).sum())
    fn = int(((p < thr) & pos).sum())
    auroc = (
        float((p[pos][:, None] > p[neg][None, :]).mean() + 0.5 * (p[pos][:, None] == p[neg][None, :]).mean())
        if (n_pos > 0 and n_neg > 0)
        else None
    )
    best_f1 = (
        max(
            2.0 * int(((p >= t) & pos).sum())
            / max(2 * int(((p >= t) & pos).sum()) + int(((p >= t) & neg).sum()) + int(((p < t) & pos).sum()), 1)
            for t in np.linspace(0.05, 0.95, 91)
        )
        if (n_pos > 0 and n_neg > 0)
        else None
    )
    fin_te = tip_err[pos & np.isfinite(tip_err)]
    tp_te = tip_err[(p >= thr) & pos & np.isfinite(tip_err)]
    return {
        "n": n,
        "pos": n_pos,
        "neg": n_neg,
        "auroc": round(auroc, 4) if auroc is not None else None,
        "best_f1": round(best_f1, 4) if best_f1 is not None else None,
        "f1_at_0.50": round(2.0 * tp / max(2 * tp + fp + fn, 1), 4) if n_pos > 0 else None,
        "precision": round(tp / max(tp + fp, 1), 4) if (tp + fp) > 0 else None,
        "recall": round(tp / max(tp + fn, 1), 4) if n_pos > 0 else None,
        "fp_rate": round(fp / max(n_neg, 1), 4) if n_neg > 0 else None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tip_p50_all_pos_ft": round(float(np.median(fin_te)), 1) if len(fin_te) else None,
        "tip_within_50ft_all_pos": round(float((fin_te <= 50.0).mean()), 4) if len(fin_te) else None,
        "tip_p50_tp_ft": round(float(np.median(tp_te)), 1) if len(tp_te) else None,
        "tip_within_50ft_tp": round(float((tp_te <= 50.0).mean()), 4) if len(tp_te) else None,
    }


def benchmark_human_arrows(
    csv_path: Path | None = None,
    device: str | None = None,
    rescore: bool = False,
) -> dict:
    """Evaluate `ArrowNet` against the frozen human-audited real-map benchmark (`arrow_benchmark.csv`).

    - `rescore=False` (default): matches each labeled row to its nearest kept print (`<= 30 ft` on same sheet)
      in the series' saved `codenet/scores.npz` (reflects full production scoring including sheet-level tip dedupe).
    - `rescore=True`: runs raw per-crop held-out 4-way TTA `ArrowNet` directly at each benchmark coordinate
      (pre-dedupe, using `grid.ocr_fold_of((wx, wy))` and `find_device.default_device()`).
    """
    path = Path(csv_path or DEFAULT_BENCHMARK_CSV)
    if not path.is_file():
        return {"csv": str(path), "status": "not_labeled_yet", "n_labeled": 0}

    rows: list[dict] = []
    statuses: list[str] = []
    with path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            st = str(r.get("status", "")).strip()
            if st not in ("leader", "none", "not_a_code"):
                continue
            rows.append(r)
            statuses.append(st)
    if not rows:
        return {"csv": str(path), "status": "no_answered_rows", "n_labeled": 0}

    n = len(rows)
    st_arr = np.array(statuses, dtype=object)
    y = (st_arr == "leader").astype(np.int64)
    is_not_a_code = st_arr == "not_a_code"
    strata = np.array([str(r.get("stratum", "") or "all").strip() or "all" for r in rows], dtype=object)
    series_arr = np.array([str(r["series"]).strip() for r in rows], dtype=object)
    sheet_arr = np.array([str(r["sheet"]).strip() for r in rows], dtype=object)
    wx_arr = np.array([float(str(r["wx"]).strip()) for r in rows], dtype=np.float64)
    wy_arr = np.array([float(str(r["wy"]).strip()) for r in rows], dtype=np.float64)
    gt_dx = np.array(
        [float(str(r.get("dx_ft", "")).strip()) if st == "leader" and str(r.get("dx_ft", "")).strip() else np.nan
         for r, st in zip(rows, statuses)],
        dtype=np.float64,
    )
    gt_dy = np.array(
        [float(str(r.get("dy_ft", "")).strip()) if st == "leader" and str(r.get("dy_ft", "")).strip() else np.nan
         for r, st in zip(rows, statuses)],
        dtype=np.float64,
    )

    pred_p = np.full(n, np.nan, dtype=np.float64)
    pred_dx = np.full(n, np.nan, dtype=np.float64)
    pred_dy = np.full(n, np.nan, dtype=np.float64)
    matched = np.zeros(n, dtype=bool)

    if rescore:
        import torch
        from sfzmaps import gpu
        from sfzmaps.find import device as find_device
        from sfzmaps.zonereader.codenet import data as data_mod, inknet as inknet_mod, model as cmodel, spotter

        dev = torch.device(device or find_device.default_device())
        with gpu.gpu_turn(exclusive=True, device=dev), torch.no_grad():
            models = spotter.load_spotter_models(device=dev)
            ink_net = inknet_mod.load_inknet(device=dev)
            folds = grid.ocr_fold_of(np.column_stack([wx_arr, wy_arr])).astype(np.int64)
            for ser in sorted(set(series_arr.tolist())):
                ser_i = np.flatnonzero(series_arr == ser)
                for sh in sorted(set(sheet_arr[ser_i].tolist())):
                    sub_i = ser_i[sheet_arr[ser_i] == sh]
                    ink_u8, _, tr = inknet_mod.load_ink_and_transform(ser, sh)
                    crops2 = np.stack([
                        data_mod.extract_dual_crop(ink_u8, tr, float(wx_arr[i]), float(wy_arr[i]), size=cmodel.RAW_SIZE)
                        for i in sub_i
                    ], axis=0)
                    raw3 = cmodel.build_aligned_3ft_crops(crops2)
                    crops7 = inknet_mod.predict_inknet_crops_6ch(ink_net, raw3, dev)
                    f_loc = folds[sub_i]
                    for fi in range(len(paths.OCR_FOLDS)):
                        fk = np.flatnonzero(f_loc == fi)
                        if not len(fk):
                            continue
                        _, arrow_net, cal = models[fi]
                        tau_ldr = max(float(cal.get("tau_ldr", 1.0)), 1e-3)
                        b_ldr = float(cal.get("b_ldr", 0.0))
                        z_b, xy_b, _ = spotter._infer_arrow_tta4(arrow_net, crops7[fk], dev)
                        p_b = spotter._sigmoid(z_b / tau_ldr + b_ldr)
                        for bi, loc_k in enumerate(fk):
                            gi = int(sub_i[int(loc_k)])
                            pred_p[gi] = float(p_b[bi])
                            pred_dx[gi] = float(xy_b[bi, 0])
                            pred_dy[gi] = float(xy_b[bi, 1])
                            matched[gi] = True
    else:
        for ser in sorted(set(series_arr.tolist())):
            src = labels.assemble_source(ser)
            if not (src.prints_file.is_file() and (src.labels_dir / "scores.npz").is_file()):
                continue
            df_s, sc_s = labels._load_prints_and_scores(src)
            s_sh = df_s["sheet"].astype(str).to_numpy()
            s_x = df_s["x"].to_numpy(dtype=np.float64)
            s_y = df_s["y"].to_numpy(dtype=np.float64)
            s_p = sc_s["p_leader"].astype(np.float64)
            s_aft = sc_s["arrow_ft"].astype(np.float64)
            if "p_not" in sc_s and "top_code" in sc_s:
                s_keep = labels.keep_print_mask(df_s, sc_s, ser)
            else:
                s_keep = np.ones(len(df_s), dtype=bool)
            ser_i = np.flatnonzero(series_arr == ser)
            for i in ser_i:
                cands = np.flatnonzero(s_keep & (s_sh == sheet_arr[i]))
                if not len(cands):
                    continue
                dists = np.hypot(s_x[cands] - wx_arr[i], s_y[cands] - wy_arr[i])
                best_k = int(np.argmin(dists))
                if float(dists[best_k]) <= 30.0:
                    pi = int(cands[best_k])
                    pred_p[i] = float(s_p[pi])
                    pred_dx[i] = float(s_aft[pi, 0])
                    pred_dy[i] = float(s_aft[pi, 1])
                    matched[i] = True

    tip_err = np.hypot(pred_dx - gt_dx, pred_dy - gt_dy)
    ok = matched & np.isfinite(pred_p)
    ok_codes = ok & (~is_not_a_code)
    unmatched_ids = [str(rows[i]["id"]) for i in np.flatnonzero(~ok)]

    by_stratum = {
        str(st): _binary_metrics(pred_p[ok & (strata == st)], y[ok & (strata == st)], tip_err[ok & (strata == st)])
        for st in sorted(set(strata[ok].tolist()))
    }
    by_series = {
        str(se): _binary_metrics(pred_p[ok & (series_arr == se)], y[ok & (series_arr == se)], tip_err[ok & (series_arr == se)])
        for se in sorted(set(series_arr[ok].tolist()))
    }

    fp_i = np.flatnonzero(ok & (y == 0) & (pred_p >= labels.LEADER_PROB_MIN))
    fp_i = fp_i[np.argsort(-pred_p[fp_i])]
    fn_i = np.flatnonzero(ok & (y == 1) & (pred_p < labels.LEADER_PROB_MIN))
    fn_i = fn_i[np.argsort(pred_p[fn_i])]

    return {
        "csv": str(path),
        "mode": "live_rescore_pre_dedupe" if rescore else "saved_scores",
        "n_labeled": n,
        "n_matched": int(ok.sum()),
        "n_not_a_code": int(is_not_a_code[ok].sum()),
        "unmatched_ids": unmatched_ids[:20],
        "overall": _binary_metrics(pred_p[ok], y[ok], tip_err[ok]) if ok.any() else {},
        "overall_codes_only": _binary_metrics(pred_p[ok_codes], y[ok_codes], tip_err[ok_codes]) if ok_codes.any() else {},
        "by_stratum": by_stratum,
        "by_series": by_series,
        "worst_fps": [
            {"id": rows[i]["id"], "series": str(series_arr[i]), "sheet": str(sheet_arr[i]),
             "stratum": str(strata[i]), "status": str(st_arr[i]),
             "code": str(rows[i].get("code", "")), "p_leader": round(float(pred_p[i]), 3)}
            for i in fp_i[:15]
        ],
        "worst_fns": [
            {"id": rows[i]["id"], "series": str(series_arr[i]), "sheet": str(sheet_arr[i]),
             "stratum": str(strata[i]), "code": str(rows[i].get("code", "")), "p_leader": round(float(pred_p[i]), 3)}
            for i in fn_i[:15]
        ],
    }


def run_arrow_benchmark(
    series: str = paths.SERIES_2000,
    csv_path: Path | None = None,
    device: str | None = None,
    rescore: bool = False,
) -> dict:
    """Run both the automated 2000 citywide parcel cross-check AND the human-audited real-map benchmark."""
    return {
        "citywide_2000": benchmark_2000_citywide(series=series),
        "human_benchmark": benchmark_human_arrows(csv_path=csv_path, device=device, rescore=rescore),
    }
