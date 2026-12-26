"""Nested out-of-fold calibration for `ZoneSpotter` (sequence temperature, upright temperature,
6-parameter code rejector, proposal threshold) and `ArrowNet` (Bayes prior-weighted Platt scaling)."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize, minimize_scalar

DEFAULT_CALIBRATION: dict[str, float] = {
    "prob_thr": 0.30,
    "tau_seq": 1.0,
    "w_box": 0.6,
    "w_core": 0.6,
    "w_llr": 0.3,
    "w_lltok": 0.0,
    "w_pseq": 0.0,
    "b_det": 0.0,
    "tau_up": 1.0,
    "tau_ldr": 1.0,
    "b_ldr": 0.0,
}


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    out = 1.0 / (1.0 + np.exp(-xc))
    return float(out) if np.isscalar(x) else out


def _binary_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10, sample_w: np.ndarray | None = None) -> float | None:
    p, y = np.asarray(probs, dtype=np.float64), np.asarray(y_true, dtype=np.float64)
    if len(p) == 0:
        return None
    w = np.ones_like(p) if sample_w is None else np.asarray(sample_w, dtype=np.float64)
    w_tot = float(w.sum())
    if w_tot <= 0.0:
        return None
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if m.any():
            wm = w[m]
            ws = float(wm.sum())
            if ws > 0.0:
                ece += (ws / w_tot) * abs(float((wm * y[m]).sum() / ws) - float((wm * p[m]).sum() / ws))
    return float(ece)


def _log_pseq_from_canon_lls(canon_lls: list[tuple[float, ...]], tau_seq: float) -> np.ndarray:
    """Compute exact calibrated `log(p_top1(tau_seq))` (`in [-10.0, 0.0]`) from immutable sorted canonical
    log-likelihood tuples, returning `log(1e-4)` when empty (matching `recognize_proposals_on_features`)."""
    tau = max(float(tau_seq), 1e-3)
    out = np.empty(len(canon_lls), dtype=np.float64)
    empty_v = math.log(1e-4)
    for i, vals in enumerate(canon_lls):
        if not vals:
            out[i] = empty_v
            continue
        if len(vals) == 1:
            out[i] = 0.0
            continue
        m = float(vals[0])
        denom = sum(math.exp(max(-60.0, (float(v) - m) / tau)) for v in vals)
        p1 = 1.0 / max(denom, 1.0)
        out[i] = float(np.clip(math.log(max(p1, 1e-4)), -10.0, 0.0))
    return out


def _fit_seq_temperature_sparse(ll_dicts: list[dict[int, float]], true_idx: list[int]) -> float:
    """Fit exact sequence temperature `tau_seq` over sparse `{canon_idx: log_prob}` dicts (which ALWAYS include
    the teacher-forced `ll(gt)` even when `gt` missed the top-12 beam, so misses are never dropped!)."""
    if len(ll_dicts) < 10:
        return 1.0
    arrs = []
    tpos = []
    for d, ti in zip(ll_dicts, true_idx):
        if ti not in d or len(d) < 2:
            continue
        keys = list(d.keys())
        arrs.append(np.array([d[k] for k in keys], dtype=np.float64))
        tpos.append(keys.index(ti))
    if len(arrs) < 10:
        return 1.0

    def nll(tau: float) -> float:
        tot = 0.0
        for ll, pos in zip(arrs, tpos):
            s = ll / tau
            m = float(np.max(s))
            tot += float(m + math.log(max(float(np.exp(np.clip(s - m, -60.0, 0.0)).sum()), 1e-12)) - s[pos])
        return tot / len(arrs)

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def _fit_binary_temperature(logits: np.ndarray, y_true: np.ndarray, target_prior: float = 0.5) -> float:
    z, y = np.asarray(logits, dtype=np.float64), np.asarray(y_true, dtype=np.float64)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos < 5 or n_neg < 5:
        return 1.0
    pi = float(np.clip(target_prior, 1e-4, 1.0 - 1e-4))
    w = np.where(y == 1, pi / n_pos, (1.0 - pi) / n_neg)

    def nll(tau: float) -> float:
        s = np.clip(z / tau, -40.0, 40.0)
        return float(np.sum(w * (np.logaddexp(0.0, s) - y * s)))

    res = minimize_scalar(nll, bounds=(0.25, 6.0), method="bounded")
    return float(res.x) if res.success and np.isfinite(res.x) else 1.0


def _fit_spotter_code_logistic6(
    box_z: np.ndarray,
    core_z: np.ndarray,
    seq_llr: np.ndarray,
    ll_tok: np.ndarray,
    log_pseq: np.ndarray,
    y_true: np.ndarray,
    sample_w: np.ndarray | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Fit exact convex 6-parameter logistic combiner `(w_box, w_core, w_llr, w_lltok, w_pseq, b_det)` minimizing
    class-balanced NLL of `sigmoid(w_box*box_z + w_core*core_z + w_llr*seq_llr + w_lltok*ll_tok + w_pseq*log_pseq + b_det)`.
    All five weights are non-negative (`log_pseq <= 0`, `ll_tok <= 0`, `seq_llr <= 0`), preserving exact `pc_ub` pruning!"""
    zb = np.asarray(box_z, dtype=np.float64)
    zc = np.asarray(core_z, dtype=np.float64)
    zl = np.asarray(seq_llr, dtype=np.float64)
    zt = np.asarray(ll_tok, dtype=np.float64)
    zp = np.asarray(log_pseq, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    sw = np.ones_like(y) if sample_w is None else np.asarray(sample_w, dtype=np.float64)
    pos_m, neg_m = y == 1, y == 0
    if int(pos_m.sum()) < 5 or int(neg_m.sum()) < 5:
        return 0.6, 0.6, 0.3, 0.5, 0.5, 0.0
    w_pos = float(sw[pos_m].sum())
    w_neg = float(sw[neg_m].sum())
    w_s = np.where(pos_m, 0.5 * sw / max(w_pos, 1e-6), 0.5 * sw / max(w_neg, 1e-6))

    def obj(p: np.ndarray) -> float:
        wb, wc, wl, wt, wp, bd = p
        s = np.clip(wb * zb + wc * zc + wl * zl + wt * zt + wp * zp + bd, -40.0, 40.0)
        return float(np.sum(w_s * (np.logaddexp(0.0, s) - y * s))) + 1e-2 * float(wb * wb + wc * wc + wl * wl + wt * wt + wp * wp + 0.1 * bd * bd)

    res = minimize(
        obj,
        x0=np.array([0.6, 0.6, 0.3, 0.5, 0.5, 0.0]),
        method="L-BFGS-B",
        bounds=[(0.0, 4.0), (0.0, 4.0), (0.0, 4.0), (0.0, 6.0), (0.0, 6.0), (-8.0, 8.0)],
    )
    if res.success and np.all(np.isfinite(res.x)):
        return float(res.x[0]), float(res.x[1]), float(res.x[2]), float(res.x[3]), float(res.x[4]), float(res.x[5])
    return 0.6, 0.6, 0.3, 0.5, 0.5, 0.0


def _fit_logistic_on_oof_folds(
    folds_list: list[dict],
    thr: float | None,
    tau_seq: float = 1.0,
) -> tuple[float, float, float, float, float, float]:
    def _get(o: dict, k: str, default_zero: bool = False) -> np.ndarray:
        src = o["thr_data"][thr] if (thr is not None and "thr_data" in o and thr in o["thr_data"]) else o
        if k in src:
            return np.asarray(src[k])
        if default_zero:
            return np.zeros(len(src["det_y"]), dtype=np.float64)
        return np.empty(0)

    def _get_log_pseq(o: dict) -> np.ndarray:
        src = o["thr_data"][thr] if (thr is not None and "thr_data" in o and thr in o["thr_data"]) else o
        if "det_canon_ll" in src:
            return _log_pseq_from_canon_lls(src["det_canon_ll"], tau_seq)
        return np.zeros(len(src["det_y"]), dtype=np.float64)

    box_z = np.concatenate([_get(o, "box_z") for o in folds_list]) if folds_list else np.empty(0)
    core_z = np.concatenate([_get(o, "core_z") for o in folds_list]) if folds_list else np.empty(0)
    det_llr = np.concatenate([_get(o, "det_llr") for o in folds_list]) if folds_list else np.empty(0)
    det_lltok = np.concatenate([_get(o, "det_lltok", default_zero=True) for o in folds_list]) if folds_list else np.empty(0)
    det_lpseq = np.concatenate([_get_log_pseq(o) for o in folds_list]) if folds_list else np.empty(0)
    det_y = np.concatenate([_get(o, "det_y") for o in folds_list]) if folds_list else np.empty(0)
    det_is_prop = np.concatenate([_get(o, "det_is_prop").astype(bool) for o in folds_list]) if folds_list else np.empty(0, dtype=bool)
    n_neg_prop = int(((det_y == 0) & det_is_prop).sum())
    if n_neg_prop >= 25:
        sel = det_is_prop
        sw = np.ones(int(sel.sum()), dtype=np.float64)
    else:
        sel = np.ones(len(det_y), dtype=bool)
        sw = np.where((det_y == 0) & (~det_is_prop), 0.25, 1.0)
    return _fit_spotter_code_logistic6(box_z[sel], core_z[sel], det_llr[sel], det_lltok[sel], det_lpseq[sel], det_y[sel], sw)


def _fit_binary_platt(z: np.ndarray, y: np.ndarray, pi_map: float) -> tuple[float, float]:
    """Fit exact 2-parameter `(tau_ldr, b_ldr)` Platt scaling on held-out OOF logits weighted to map prior `pi_map`
    so `_sigmoid(z / tau_ldr + b_ldr)` is calibrated even when training minibatches include hard negatives."""
    from scipy import optimize

    pi_c = float(np.clip(pi_map, 1e-4, 1.0 - 1e-4))
    if len(z) < 6 or not ((y == 1).any() and (y == 0).any()):
        return 1.0, float(math.log(pi_c / (1.0 - pi_c)))
    pos = y == 1
    neg = y == 0
    w = np.where(pos, pi_c / max(int(pos.sum()), 1), (1.0 - pi_c) / max(int(neg.sum()), 1))

    def _nll(params: np.ndarray) -> float:
        a, b = float(params[0]), float(params[1])
        zz = a * z + b
        return float((w * (np.logaddexp(0.0, zz) - y * zz)).sum()) + 1e-4 * (b * b + (a - 1.0) ** 2)

    r = optimize.minimize(_nll, x0=np.array([1.0, -1.5]), bounds=[(0.15, 5.0), (-8.0, 4.0)], method="L-BFGS-B")
    a_fit, b_fit = float(r.x[0]), float(r.x[1])
    return 1.0 / max(a_fit, 1e-3), b_fit


def fit_nested_spotter_calibration(oof_by_fold: list[dict], pi_map_leader: float) -> tuple[list[dict[str, float]], dict]:
    """Leave-one-fold-out nested OOF calibration for `prob_thr` (inner LOO class-balanced end-to-end Brier
    score AFTER the 6-param logistic rejector!), `(w_box, w_core, w_llr, w_lltok, w_pseq, b_det)`, `tau_seq`, `tau_up`, & `ArrowNet`."""
    n_folds = len(oof_by_fold)
    pi_map = float(np.clip(pi_map_leader, 1e-4, 1.0 - 1e-4))

    cals: list[dict[str, float]] = []
    for fi in range(n_folds):
        others = [oof_by_fold[fj] for fj in range(n_folds) if fj != fi]

        # 1. Select `prob_thr` strictly via INNER LOO minimizing class-balanced end-to-end Brier score!
        best_thr = 0.30
        thr_data_keys = sorted({k for o in others for k in o.get("thr_data", {}).keys()})
        if thr_data_keys and len(others) >= 2:
            best_brier = float("inf")
            for tk in thr_data_keys:
                pos_sq: list[np.ndarray] = []
                neg_sq: list[np.ndarray] = []
                for inner_i, val_o in enumerate(others):
                    if tk not in val_o.get("thr_data", {}):
                        continue
                    tr_o = [o for idx_o, o in enumerate(others) if idx_o != inner_i and tk in o.get("thr_data", {})]
                    if not tr_o:
                        continue
                    tau_seq_i = _fit_seq_temperature_sparse(
                        [d for o in tr_o for d in o["seq_ll"]],
                        [ti for o in tr_o for ti in o["seq_ti"]],
                    )
                    wb_i, wc_i, wl_i, wt_i, wp_i, bd_i = _fit_logistic_on_oof_folds(tr_o, tk, tau_seq=tau_seq_i)
                    td = val_o["thr_data"][tk]
                    bz = np.asarray(td["box_z"], dtype=np.float64)
                    cz = np.asarray(td["core_z"], dtype=np.float64)
                    dl = np.asarray(td["det_llr"], dtype=np.float64)
                    dt = np.asarray(td.get("det_lltok", np.zeros_like(dl)), dtype=np.float64)
                    dp = _log_pseq_from_canon_lls(td["det_canon_ll"], tau_seq_i) if "det_canon_ll" in td else np.zeros_like(dl)
                    dy = np.asarray(td["det_y"], dtype=np.float64)
                    ip = np.asarray(td["det_is_prop"], dtype=bool)
                    p_raw = _sigmoid(wb_i * bz + wc_i * cz + wl_i * dl + wt_i * dt + wp_i * dp + bd_i)
                    p_e2e = np.where(ip, p_raw, 0.0)
                    if (dy == 1).any():
                        pos_sq.append((p_e2e[dy == 1] - 1.0) ** 2)
                    if (dy == 0).any():
                        neg_sq.append(p_e2e[dy == 0] ** 2)
                if pos_sq and neg_sq:
                    brier_bal = 0.5 * float(np.concatenate(pos_sq).mean()) + 0.5 * float(np.concatenate(neg_sq).mean())
                    # Prefer higher `tk` on near-ties (`<= 1e-5`) to keep proposal count lean
                    if brier_bal < best_brier - 1e-5 or (abs(brier_bal - best_brier) <= 1e-5 and float(tk) > best_thr):
                        best_brier = brier_bal
                        best_thr = float(tk)
        else:
            thr_keys = sorted({k for o in others for k in o.get("thr_f1", {}).keys()})
            if thr_keys:
                best_f1 = -1.0
                for tk in thr_keys:
                    tp = sum(o["thr_f1"][tk][0] for o in others if tk in o.get("thr_f1", {}))
                    fp = sum(o["thr_f1"][tk][1] for o in others if tk in o.get("thr_f1", {}))
                    fn = sum(o["thr_f1"][tk][2] for o in others if tk in o.get("thr_f1", {}))
                    f1 = 2.0 * tp / max(2 * tp + fp + fn, 1)
                    if f1 > best_f1:
                        best_f1 = f1; best_thr = float(tk)

        seq_ll = [d for o in others for d in o["seq_ll"]]
        seq_ti = [ti for o in others for ti in o["seq_ti"]]
        up_z = np.concatenate([o["up_z"] for o in others]) if others else np.empty(0)
        up_y = np.concatenate([o["up_y"] for o in others]) if others else np.empty(0)
        ldr_z = np.concatenate([o["ldr_z"] for o in others]) if others else np.empty(0)
        ldr_y = np.concatenate([o["ldr_y"] for o in others]) if others else np.empty(0)

        # Fit `tau_seq` strictly on `others` BEFORE fitting the 6-param logistic rejector (zero leakage!)
        tau_seq = _fit_seq_temperature_sparse(seq_ll, seq_ti)
        use_tk = best_thr if (thr_data_keys and best_thr in thr_data_keys) else None
        w_box, w_core, w_llr, w_lltok, w_pseq, b_det = _fit_logistic_on_oof_folds(others, use_tk, tau_seq=tau_seq)
        tau_up = _fit_binary_temperature(up_z, up_y, target_prior=0.5)
        tau_ldr, b_ldr = _fit_binary_platt(ldr_z, ldr_y, pi_map=pi_map)
        cal_f: dict[str, float] = {
            "prob_thr": round(best_thr, 3),
            "tau_seq": round(tau_seq, 4),
            "w_box": round(w_box, 4),
            "w_core": round(w_core, 4),
            "w_llr": round(w_llr, 4),
            "w_lltok": round(w_lltok, 4),
            "w_pseq": round(w_pseq, 4),
            "b_det": round(b_det, 4),
            "tau_up": round(tau_up, 4),
            "tau_ldr": round(tau_ldr, 4),
            "b_ldr": round(b_ldr, 4),
        }
        cals.append(cal_f)

    # Strictly held-out calibrated OOF diagnostics
    seq_nll_raw, seq_nll_cal, seq_top_p, seq_hit = [], [], [], []
    code_p, code_y, code_e2e_pred = [], [], []
    up_p, up_y = [], []
    ldr_p, ldr_y = [], []
    for fi, o in enumerate(oof_by_fold):
        c = cals[fi]
        for d, ti in zip(o["seq_ll"], o["seq_ti"]):
            if ti not in d or len(d) < 2:
                continue
            keys = list(d.keys())
            ll = np.array([d[k] for k in keys], dtype=np.float64)
            pos = keys.index(ti)
            for tv, acc in ((1.0, seq_nll_raw), (c["tau_seq"], seq_nll_cal)):
                s = ll / tv
                m = float(np.max(s))
                acc.append(float(m + math.log(max(float(np.exp(np.clip(s - m, -60.0, 0.0)).sum()), 1e-12)) - s[pos]))
            sc = ll / c["tau_seq"]
            sc -= sc.max()
            pr = np.exp(np.clip(sc, -60.0, 0.0))
            pr /= max(float(pr.sum()), 1e-12)
            pred_pos = int(np.argmax(pr))
            seq_top_p.append(float(pr[pred_pos]))
            seq_hit.append(1.0 if pred_pos == pos else 0.0)
        td = o["thr_data"][c["prob_thr"]] if ("thr_data" in o and c["prob_thr"] in o["thr_data"]) else o
        if len(td["box_z"]):
            bz = np.asarray(td["box_z"], dtype=np.float64)
            cz = np.asarray(td["core_z"], dtype=np.float64)
            dl = np.asarray(td["det_llr"], dtype=np.float64)
            dt = np.asarray(td.get("det_lltok", np.zeros_like(dl)), dtype=np.float64)
            dp = _log_pseq_from_canon_lls(td["det_canon_ll"], c["tau_seq"]) if "det_canon_ll" in td else np.zeros_like(dl)
            ip = np.asarray(td.get("det_is_prop", np.ones_like(dl, dtype=bool)), dtype=bool)
            p_raw = _sigmoid(c["w_box"] * bz + c["w_core"] * cz + c["w_llr"] * dl + c["w_lltok"] * dt + c["w_pseq"] * dp + c["b_det"])
            code_p.append(np.where(ip, p_raw, 0.0))
            code_y.append(np.asarray(td["det_y"], dtype=np.float64))
            code_e2e_pred.append(ip & (p_raw >= 0.5))
        if len(o["up_z"]):
            up_p.append(_sigmoid(o["up_z"] / c["tau_up"]))
            up_y.append(o["up_y"])
        if len(o["ldr_z"]):
            ldr_p.append(_sigmoid(o["ldr_z"] / c["tau_ldr"] + c["b_ldr"]))
            ldr_y.append(o["ldr_y"])

    diag: dict = {"pi_map_leader": round(pi_map, 4)}
    if seq_nll_cal:
        sp, sh = np.asarray(seq_top_p), np.asarray(seq_hit)
        diag.update({
            "seq_nll_raw": round(float(np.mean(seq_nll_raw)), 4),
            "seq_nll_cal": round(float(np.mean(seq_nll_cal)), 4),
            "seq_top1_acc": round(float(sh.mean()), 4),
            "seq_ece": round(float(_binary_ece(sp, sh) or 0.0), 4),
        })
    if code_p:
        cp, cy, cpred = np.concatenate(code_p), np.concatenate(code_y), np.concatenate(code_e2e_pred)
        n_pos_c = int((cy == 1).sum())
        n_neg_c = int((cy == 0).sum())
        w_bal = np.where(cy == 1, 0.5 / max(n_pos_c, 1), 0.5 / max(n_neg_c, 1)) if (n_pos_c and n_neg_c) else None
        diag.update({
            "code_ece_bal": round(float(_binary_ece(cp, cy, sample_w=w_bal) or 0.0), 4),
            "code_ece": round(float(_binary_ece(cp, cy) or 0.0), 4),
            "code_pos_keep_cal": round(float(cpred[cy == 1].mean()), 4) if n_pos_c else None,
            "code_neg_rej_cal": round(float((~cpred[cy == 0]).mean()), 4) if n_neg_c else None,
        })
    if up_p:
        up, uy = np.concatenate(up_p), np.concatenate(up_y)
        diag["upright_acc"] = round(float(((up >= 0.5) == (uy == 1)).mean()), 4)
    if ldr_p:
        lp, ly = np.concatenate(ldr_p), np.concatenate(ldr_y)
        tp = int(((lp >= 0.5) & (ly == 1)).sum())
        fp = int(((lp >= 0.5) & (ly == 0)).sum())
        fn = int(((lp < 0.5) & (ly == 1)).sum())
        diag["leader_cal_f1_at_0.5"] = round(2.0 * tp / max(2 * tp + fp + fn, 1), 4)
        diag["leader_cal_precision"] = round(tp / max(tp + fp, 1), 4)
        diag["leader_cal_recall"] = round(tp / max(tp + fn, 1), 4)
    return cals, diag
