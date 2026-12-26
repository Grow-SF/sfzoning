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
import math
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

    # Audit secondary tips (`>= 2` active tips on a print, counting all tips beyond the strongest one) citywide
    sec_summary = {"n_multi_prints": 0, "secondary_tips_total": 0, "secondary_tip_match_near": 0, "secondary_tip_match_rate": None}
    if "arrow_tips_ft" in sc and "arrow_tips_p" in sc:
        t_ft = sc["arrow_tips_ft"].astype(np.float64)
        t_p = sc["arrow_tips_p"].astype(np.float64)
        act_m = keep[:, None] & (t_p >= labels.LEADER_PROB_MIN) & np.all(np.isfinite(t_ft), axis=2)
        multi_i = np.flatnonzero(act_m.sum(axis=1) >= 2)
        if len(multi_i):
            si_list, sk_list = [], []
            for i_m in multi_i:
                ks = sorted(np.flatnonzero(act_m[i_m]).tolist(), key=lambda kk: -float(t_p[i_m, kk]))
                for kk in ks[1:]:
                    si_list.append(int(i_m))
                    sk_list.append(int(kk))
            si = np.asarray(si_list, dtype=np.int64)
            sk_abs = np.asarray(sk_list, dtype=np.int64)
            s_wx = wx[si] + t_ft[si, sk_abs, 0]
            s_wy = wy[si] + t_ft[si, sk_abs, 1]
            _, s_near, _ = _lookup_parcel_codes(s_wx, s_wy, lot_r, grown_r, tbl)
            s_hit = int(((s_near == codes[si]) & (s_near != "")).sum())
            sec_summary = {
                "n_multi_prints": int(len(multi_i)),
                "secondary_tips_total": int(len(si)),
                "secondary_tip_match_near": s_hit,
                "secondary_tip_match_rate": round(s_hit / max(len(si), 1), 4),
            }

    return {
        "series": series,
        "kept_prints": int(keep.sum()),
        "buckets": {
            "flagged_ge_0.50": _bucket(flagged_m),
            "borderline_0.30_0.50": _bucket(border_m),
            "low_0.15_0.30": _bucket(low_m),
            "unflagged_lt_0.15": _bucket(unflagged_m),
        },
        "secondary_tips_ge_0.50": sec_summary,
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
    parcel_hit: np.ndarray | None = None,
    pi_map: float | None = None,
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
    if n_pos > 0 and n_neg > 0:
        uniq_p = np.unique(p)
        best_f1 = max(
            2.0 * int(((p >= t) & pos).sum())
            / max(2 * int(((p >= t) & pos).sum()) + int(((p >= t) & neg).sum()) + int(((p < t) & pos).sum()), 1)
            for t in uniq_p
        )
    else:
        best_f1 = None
    fin_te = tip_err[pos & np.isfinite(tip_err)]
    tp_te = tip_err[(p >= thr) & pos & np.isfinite(tip_err)]
    out = {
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
    if parcel_hit is not None:
        ph_pos = parcel_hit[pos & (parcel_hit >= 0)]
        ph_tp = parcel_hit[(p >= thr) & pos & (parcel_hit >= 0)]
        if len(ph_pos):
            out["tip_parcel_hit_all_pos"] = round(float((ph_pos == 1).mean()), 4)
        if len(ph_tp):
            out["tip_parcel_hit_tp"] = round(float((ph_tp == 1).mean()), 4)
    if pi_map is not None and n_pos > 0 and n_neg > 0:
        tpr = tp / n_pos
        fpr = fp / n_neg
        pw_prec = (pi_map * tpr) / max(pi_map * tpr + (1.0 - pi_map) * fpr, 1e-12)
        pw_f1 = 2.0 * pw_prec * tpr / max(pw_prec + tpr, 1e-12)
        out["prev_weighted_precision_at_0.50"] = round(float(pw_prec), 4)
        out["prev_weighted_f1_at_0.50"] = round(float(pw_f1), 4)
    return out


def benchmark_human_arrows(
    csv_path: Path | None = None,
    device: str | None = None,
    rescore: bool = False,
) -> dict:
    """Evaluate `ArrowNet` against the frozen human-audited real-map benchmark (`arrow_benchmark.csv`).

    - `rescore=False` (default): matches each labeled row to its nearest kept print (`<= 30 ft` on same sheet)
      in the series' saved `codenet/scores.npz`.
    - `rescore=True`: runs live held-out sheet-wide 4-way TTA `ArrowNet v6` + strict OBB tail assignment on each
      benchmark sheet against its kept `ZoneSpotter` prints.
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
    gt_tips_list: list[list[tuple[float, float]]] = []
    for i, (r, st) in enumerate(zip(rows, statuses)):
        pts: list[tuple[float, float]] = []
        if st == "leader" and np.isfinite(gt_dx[i]) and np.isfinite(gt_dy[i]):
            pts.append((float(gt_dx[i]), float(gt_dy[i])))
            ex_s = str(r.get("extra_tips", "")).strip()
            if ex_s:
                for tok in ex_s.split(";"):
                    parts = tok.strip().split(",")
                    if len(parts) == 2:
                        try:
                            ex_x, ex_y = float(parts[0].strip()), float(parts[1].strip())
                            if math.isfinite(ex_x) and math.isfinite(ex_y):
                                pts.append((ex_x, ex_y))
                        except ValueError:
                            pass
        gt_tips_list.append(pts)

    from sfzmaps.zonereader.codenet.arrow import ARROW_MAX_TIPS

    pred_p = np.full(n, np.nan, dtype=np.float64)
    pred_dx = np.full(n, np.nan, dtype=np.float64)
    pred_dy = np.full(n, np.nan, dtype=np.float64)
    pred_tips_ft = np.full((n, ARROW_MAX_TIPS, 2), np.nan, dtype=np.float64)
    pred_tips_p = np.zeros((n, ARROW_MAX_TIPS), dtype=np.float64)
    matched = np.zeros(n, dtype=bool)

    if rescore:
        import torch
        from sfzmaps import gpu
        from sfzmaps.find import device as find_device
        from sfzmaps.zonereader.codenet import arrow as arrow_mod, inknet as inknet_mod, spotter

        dev = torch.device(device or find_device.default_device())
        with gpu.gpu_turn(exclusive=True, device=dev), torch.no_grad():
            models = spotter.load_spotter_models(device=dev)
            arrow_models = [m[1] for m in models]
            cals = [m[2] for m in models]
            for ser in sorted(set(series_arr.tolist())):
                src = labels.assemble_source(ser)
                if not (src.prints_file.is_file() and (src.labels_dir / "scores.npz").is_file()):
                    continue
                df_s, sc_s = labels._load_prints_and_scores(src)
                s_sh = df_s["sheet"].astype(str).to_numpy()
                s_x = df_s["x"].to_numpy(dtype=np.float64)
                s_y = df_s["y"].to_numpy(dtype=np.float64)
                s_bw = df_s["box_w_ft"].to_numpy(dtype=np.float64) if "box_w_ft" in df_s.columns else np.full(len(df_s), 80.0, dtype=np.float64)
                s_bh = df_s["box_h_ft"].to_numpy(dtype=np.float64) if "box_h_ft" in df_s.columns else np.full(len(df_s), 45.0, dtype=np.float64)
                s_ba = df_s["box_angle_deg"].to_numpy(dtype=np.float64) if "box_angle_deg" in df_s.columns else np.zeros(len(df_s), dtype=np.float64)
                s_keep = labels.keep_print_mask(df_s, sc_s, ser) if ("p_not" in sc_s and "top_code" in sc_s) else np.ones(len(df_s), dtype=bool)
                ser_i = np.flatnonzero(series_arr == ser)
                for sh in sorted(set(sheet_arr[ser_i].tolist())):
                    sub_i = ser_i[sheet_arr[ser_i] == sh]
                    cands = np.flatnonzero(s_keep & (s_sh == sh))
                    if not len(cands):
                        continue
                    ink_u8, crop_mask, tr = inknet_mod.load_ink_and_transform(ser, sh)
                    fpp = inknet_mod.sheet_ft_per_px(tr, ink_u8.shape)
                    layers6 = inknet_mod.load_or_predict_ink_layers_6ch(ser, sh, ink_u8, fpp, device=str(dev))
                    ys_c, xs_c = np.nonzero(crop_mask)
                    if not len(xs_c):
                        continue
                    bx0, bx1, by0, by1 = float(xs_c.min()), float(xs_c.max()), float(ys_c.min()), float(ys_c.max())
                    wc = np.asarray(tr.to_world(np.array([
                        [bx0, by0], [bx1, by0], [bx0, by1], [bx1, by1],
                        [0.5 * (bx0 + bx1), by0], [0.5 * (bx0 + bx1), by1],
                        [bx0, 0.5 * (by0 + by1)], [bx1, 0.5 * (by0 + by1)],
                    ], dtype=np.float64)), dtype=np.float64)
                    wc = wc[np.all(np.isfinite(wc), axis=1)]
                    if not len(wc):
                        continue
                    minx, maxx = float(wc[:, 0].min()) - 60.0, float(wc[:, 0].max()) + 60.0
                    miny, maxy = float(wc[:, 1].min()) - 60.0, float(wc[:, 1].max()) + 60.0
                    W_3 = int(math.ceil((maxx - minx) / arrow_mod.ARROW_FT_PER_PX))
                    H_3 = int(math.ceil((maxy - miny) / arrow_mod.ARROW_FT_PER_PX))
                    if W_3 < 32 or H_3 < 32:
                        continue
                    w7 = spotter._warp_sheet_3ft(tr, np.concatenate([ink_u8[..., None], layers6], axis=-1), minx, maxy, W_3, H_3)
                    arrs = arrow_mod.predict_sheet_arrows(arrow_models, w7, minx, maxy, dev)
                    p_s, a_s, tf_s, tp_s = arrow_mod.assign_arrows_to_codes(
                        arrs, s_x[cands], s_y[cands], s_bw[cands], s_bh[cands], s_ba[cands], cals,
                    )
                    for gi in sub_i:
                        dists = np.hypot(s_x[cands] - wx_arr[gi], s_y[cands] - wy_arr[gi])
                        best_k = int(np.argmin(dists))
                        if float(dists[best_k]) <= 30.0:
                            pred_p[gi] = float(p_s[best_k])
                            pred_dx[gi] = float(a_s[best_k, 0])
                            pred_dy[gi] = float(a_s[best_k, 1])
                            pred_tips_ft[gi] = tf_s[best_k]
                            pred_tips_p[gi] = tp_s[best_k]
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
            s_t_ft = sc_s["arrow_tips_ft"].astype(np.float64) if "arrow_tips_ft" in sc_s else None
            s_t_p = sc_s["arrow_tips_p"].astype(np.float64) if "arrow_tips_p" in sc_s else None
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
                    if s_t_ft is not None and s_t_p is not None:
                        k_c = min(ARROW_MAX_TIPS, s_t_ft.shape[1])
                        pred_tips_ft[i, :k_c] = s_t_ft[pi, :k_c]
                        pred_tips_p[i, :k_c] = s_t_p[pi, :k_c]
                    else:
                        pred_tips_ft[i, 0] = s_aft[pi]
                        pred_tips_p[i, 0] = float(s_p[pi])
                    matched[i] = True

    tip_err = np.hypot(pred_dx - gt_dx, pred_dy - gt_dy)
    # One-to-one multi-arrow tip matching + secondary-tip false-positive accounting
    multi_gt_total, multi_gt_hit, multi_items = 0, 0, 0
    extra_tip_preds, extra_tip_fps = 0, 0
    for i in range(n):
        if not matched[i]:
            continue
        act = sorted(
            (k for k in range(ARROW_MAX_TIPS) if pred_tips_p[i, k] >= labels.LEADER_PROB_MIN and np.all(np.isfinite(pred_tips_ft[i, k]))),
            key=lambda k: -float(pred_tips_p[i, k]),
        )
        n_sec = max(0, len(act) - 1)
        extra_tip_preds += n_sec
        if len(gt_tips_list[i]) >= 2:
            multi_items += 1
            multi_gt_total += len(gt_tips_list[i])
            if act:
                tip_err[i] = min(float(np.hypot(pred_tips_ft[i, k, 0] - gt_tips_list[i][0][0], pred_tips_ft[i, k, 1] - gt_tips_list[i][0][1])) for k in act)
            pairs = sorted(
                (float(np.hypot(pred_tips_ft[i, pk, 0] - gx_i, pred_tips_ft[i, pk, 1] - gy_i)), gi_t, pk)
                for gi_t, (gx_i, gy_i) in enumerate(gt_tips_list[i])
                for pk in act
            )
            used_gt: set[int] = set()
            used_pk: set[int] = set()
            for dist_p, gi_t, pk in pairs:
                if dist_p > 50.0:
                    break
                if gi_t in used_gt or pk in used_pk:
                    continue
                used_gt.add(gi_t)
                used_pk.add(pk)
            multi_gt_hit += len(used_gt)
            # Symmetric extra-tip FP count (order-independent across act): every unmatched active tip when >=1 matched,
            # or len(act)-1 when 0 matched (1 is the primary miss/FP, remaining are extra tip FPs).
            extra_tip_fps += (len(act) - len(used_pk)) if used_pk else max(0, len(act) - 1)
        else:
            extra_tip_fps += n_sec
    ok = matched & np.isfinite(pred_p)
    ok_codes = ok & (~is_not_a_code)
    unmatched_ids = [str(rows[i]["id"]) for i in np.flatnonzero(~ok)]

    # Exact parcel hit check (grown lot match against human-clicked GT tip) wherever `lots/lots.npz` is available
    parcel_hit = np.full(n, -1, dtype=np.int8)
    for ser in sorted(set(series_arr[ok].tolist())):
        lp_f = paths.zonereader_dir(ser) / "lots" / "lots.npz"
        if not lp_f.is_file():
            continue
        lz_s = np.load(lp_f, allow_pickle=False)
        grown_s = lz_s["grown"]
        gh_s, gw_s = grown_s.shape
        ser_pos = np.flatnonzero(ok & (series_arr == ser) & (y == 1))
        for i in ser_pos:
            if not gt_tips_list[i]:
                continue
            cand_pts = [
                (float(pred_tips_ft[i, k, 0]), float(pred_tips_ft[i, k, 1]))
                for k in range(ARROW_MAX_TIPS)
                if pred_tips_p[i, k] >= labels.LEADER_PROB_MIN and np.all(np.isfinite(pred_tips_ft[i, k]))
            ] if len(gt_tips_list[i]) >= 2 else (
                [(float(pred_dx[i]), float(pred_dy[i]))]
                if (np.isfinite(pred_dx[i]) and np.isfinite(pred_dy[i]))
                else []
            )
            if not cand_pts:
                continue
            gt_lots: set[int] = set()
            for gx_i, gy_i in gt_tips_list[i]:
                cg = grid.to_grid(np.array([[wx_arr[i] + gx_i, wy_arr[i] + gy_i]]))[0]
                cc, rr = int(math.floor(float(cg[0]))), int(math.floor(float(cg[1])))
                if 0 <= rr < gh_s and 0 <= cc < gw_s and int(grown_s[rr, cc]) >= 0:
                    gt_lots.add(int(grown_s[rr, cc]))
            if not gt_lots:
                continue
            hit = False
            for pdx_c, pdy_c in cand_pts:
                cp = grid.to_grid(np.array([[wx_arr[i] + pdx_c, wy_arr[i] + pdy_c]]))[0]
                pc, pr = int(math.floor(float(cp[0]))), int(math.floor(float(cp[1])))
                if 0 <= pr < gh_s and 0 <= pc < gw_s and int(grown_s[pr, pc]) in gt_lots:
                    hit = True
                    break
            parcel_hit[i] = 1 if hit else 0

    # Empirical unbiased map prevalence strictly from `exhaustive_sheet` codes (never pooled with enriched strata!)
    ex_m = ok_codes & (strata == "exhaustive_sheet")
    pi_est = float(y[ex_m].mean()) if int(ex_m.sum()) >= 50 and (y[ex_m] == 1).any() else 0.058

    by_stratum = {
        str(st): _binary_metrics(
            pred_p[ok & (strata == st)], y[ok & (strata == st)], tip_err[ok & (strata == st)],
            parcel_hit=parcel_hit[ok & (strata == st)],
            pi_map=pi_est if st == "exhaustive_sheet" else None,
        )
        for st in sorted(set(strata[ok].tolist()))
    }
    by_series = {
        str(se): _binary_metrics(
            pred_p[ok & (series_arr == se)], y[ok & (series_arr == se)], tip_err[ok & (series_arr == se)],
            parcel_hit=parcel_hit[ok & (series_arr == se)],
        )
        for se in sorted(set(series_arr[ok].tolist()))
    }

    fp_i = np.flatnonzero(ok & (y == 0) & (pred_p >= labels.LEADER_PROB_MIN))
    fp_i = fp_i[np.argsort(-pred_p[fp_i])]
    fn_i = np.flatnonzero(ok & (y == 1) & (pred_p < labels.LEADER_PROB_MIN))
    fn_i = fn_i[np.argsort(pred_p[fn_i])]

    return {
        "csv": str(path),
        "mode": "live_rescore" if rescore else "saved_scores",
        "n_labeled": n,
        "n_matched": int(ok.sum()),
        "n_not_a_code": int(is_not_a_code[ok].sum()),
        "unmatched_ids": unmatched_ids[:20],
        "overall": _binary_metrics(pred_p[ok], y[ok], tip_err[ok], parcel_hit=parcel_hit[ok]) if ok.any() else {},
        "overall_codes_only": _binary_metrics(pred_p[ok_codes], y[ok_codes], tip_err[ok_codes], parcel_hit=parcel_hit[ok_codes]) if ok_codes.any() else {},
        "multi_arrow": {
            "items": multi_items,
            "gt_tips": multi_gt_total,
            "matched_tips_50ft": multi_gt_hit,
            "tip_recall": round(multi_gt_hit / max(multi_gt_total, 1), 4) if multi_gt_total else None,
            "extra_tip_preds": extra_tip_preds,
            "extra_tip_fps": extra_tip_fps,
        },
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
