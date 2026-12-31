"""Assembling the city across all 18 historic maps (`sfzmaps zonereader assemble`):
  - Pattern maps (`1921`, `1929`, `1935`, `1948`): delegates to `pattern.infer.solve_pattern_series`
    (held-out `PatternNet` posteriors + tightly gated temporal consistency + boundary-aware MRF + reviews).
  - Line zoning & height maps (`1960`..`2000-digital-zoning`, `1980-1990-height`..`2000-digital-height`):
    **cliff-free Bayesian hierarchical wall-bounded region assembly** (`assemble_quarter_regions`):
      1. Aggregate calibrated `ZoneSpotter` + `ArrowNet` label votes and per-lot negative log-likelihoods
         (`energy.label_costs`) onto parcels.
      2. Pure average-linkage priority-queue merging directly from single parcels (no single-linkage pre-merge,
         which would let one split-parcel wormhole collapse adjacent districts before average-linkage sees the
         walls around it). Each candidate merge `(u, v)` is scored continuously by combining the mean shared-border
         `WallMapNet` log-odds with the Heller–Ghahramani Bayesian Hierarchical Clustering log Bayes factor
         against merging conflicting label evidence:
           `score(u, v) = (sum_lo / cnt) + bf_weight * max(0, BF_diff_same(u, v)) / sqrt(cnt)`
         merging while `score(u, v) < DEFAULT_MERGE_CUTOFF`.
      3. Assign each bounded district strictly from its own internal + leader-pointed label votes.  Bounded
         districts with no supporting prints are marked `UNKNOWN` (and ranked at the top of `review_queue.{json,html}`)
         rather than silently flooded by a neighbor.
"""
from __future__ import annotations

import heapq
import json
import logging
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit, logit, logsumexp

from sfzmaps import threads
from sfzmaps.zonereader import energy as E, lots as lots_mod, paths, reviews, runs, sublots as sublots_mod, temporal
from sfzmaps.zonereader.city import UNREAD_ODDS, base_wall_odds, city, load_run, run_file, wall_odds
from sfzmaps.zonereader.codes import table_vocabulary
from sfzmaps.zonereader.labels import arrow_options, readings

_LOG = logging.getLogger(__name__)
_UNSET = object()

UNKNOWN_CODE = "UNKNOWN"
TRUE_BORDER_ODDS = 6.0
DEFAULT_MERGE_CUTOFF = -1.0          # stop merging when effective wall+label log-odds >= -1.0 (p >= 0.27)
DEFAULT_BF_WEIGHT = 1.0              # weight on the BHC log Bayes factor against merging conflicting labels
DEFAULT_MIN_POSTERIOR = 0.20         # minimum P(labeled with top code) to assign instead of UNKNOWN
BHC_MAX_TRUST = 0.95                 # irreducible ~5% spatial/callout error floor so 1-letter "P" (p_seq≈1) never outweighs multi-char codes 2x in BHC
PLACEMENT_WEIGHTS_NAME = "placement_weights.npz"


def check_run(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
) -> None:
    runs.check_final(run, walls_dir, true_borders)


def _load_raw_wall_odds(q: str, walls_dir: Path | None = None) -> np.ndarray:
    """Load raw `lo_ab` float64 preserving `NaN` for unread/unmapped pairs so `temporal.blend_walls` ignores them."""
    f = Path(walls_dir or runs.WALLS_DIR) / f"walls_{q}.npz"
    if not f.is_file():
        raise FileNotFoundError(f"can't read {f}: run `sfzmaps zonereader walls`")
    return np.load(f)["lo_ab"].astype(np.float64)


def _load_sublots_and_table(walls_dir: Path | None = None):
    """Load wall-split `(SubLots, subtable)` from `walls_dir` (falling back to identity unsplit `lots`)."""
    if sublots_mod.has_sublots(walls_dir=walls_dir):
        return sublots_mod.load_sublots(walls_dir=walls_dir), sublots_mod.load_subtable(walls_dir=walls_dir)
    sub = sublots_mod.identity_sublots(lots_mod.load_lots())
    sub_table = sublots_mod.load_subtable(walls_dir=walls_dir)
    return sub, sub_table


def _blended_wall_odds(
    q: str,
    walls_dir: Path | None = None,
    sub: sublots_mod.SubLots | None = None,
    nbr_sublots: dict[str, sublots_mod.SubLots] | None = None,
) -> np.ndarray:
    """Load quarter `q` wall log-odds for `paths.SERIES`, applying uncertainty-gated temporal blending
    with chronologically adjacent series' wall files if present (aligning heterogeneous sub-parcel graphs)."""
    if walls_dir is not None:
        return wall_odds(q, walls_dir)
    lo_raw = _load_raw_wall_odds(q, None)
    nbrs = []
    for nb in paths.temporal_neighbours(paths.SERIES):
        nf = paths.zonereader_dir(nb) / "walls" / f"walls_{q}.npz"
        if not nf.is_file():
            continue
        arr = _load_raw_wall_odds(q, nf.parent)
        nb_sub = nbr_sublots.get(nb) if nbr_sublots is not None else (
            sublots_mod.load_sublots(nb) if sublots_mod.has_sublots(nb) else None
        )
        if sub is not None and nb_sub is not None:
            nbrs.append(temporal.map_neighbour_walls(sub, nb_sub, arr))
        elif len(arr) == len(lo_raw):
            nbrs.append(arr)
    blended = temporal.blend_walls(lo_raw, nbrs)
    return np.nan_to_num(blended, nan=UNREAD_ODDS)


def _print_nll(pi: float, prob: np.ndarray, k: int) -> np.ndarray:
    """Jeffrey / variational expected negative log-likelihood `pi * (-log(P))` for one physical print
    with effective existence×placement probability `pi = pi_place * p_code` and conditional distribution `P`."""
    del k
    return float(pi) * (-np.log(np.clip(prob, 1e-12, 1.0)))


def _iter_physical_prints(rd) -> list[tuple[int, int, int | None, np.ndarray, np.ndarray, float, float]]:
    """Collapse `Readings` rows into per-physical-print evidence:
    `(label_id, own_lot, opp_lot_or_None, vote_vec, prob_dist, p_code, box_h_ft)`."""
    K = len(rd.names)
    if K == 0 or len(rd.lot) == 0:
        return []
    p_code_arr = getattr(rd, "p_code", None)
    box_h_arr = getattr(rd, "box_h_ft", None)
    by_label: dict[int, tuple[list[int], list[int]]] = {}
    for r in range(len(rd.lot)):
        own_rows, far_rows = by_label.setdefault(int(rd.label[r]), ([], []))
        if bool(rd.far[r]):
            far_rows.append(r)
        else:
            own_rows.append(r)

    out: list[tuple[int, int, int | None, np.ndarray, np.ndarray, float, float]] = []
    for label, (own_rows, far_rows) in by_label.items():
        src_rows = own_rows if own_rows else far_rows
        T = np.zeros(K, dtype=np.float64)
        for r in src_rows:
            T[rd.code[r]] = max(T[rd.code[r]], float(rd.trust[r]))
        if p_code_arr is not None:
            raw_pc = float(p_code_arr[src_rows[0]])
            p_code = float(np.clip(raw_pc, 0.0, 1.0)) if math.isfinite(raw_pc) else 0.0
        else:
            p_code = 1.0

        # Preserve calibrated per-code probabilities directly (capped so sum(v) <= 1.0, never inflating a small
        # runner-up to `1 - q_cal` or erasing low `trust` when there are no secondary candidates).
        v = T.copy()
        t_sum = float(v.sum())
        if t_sum > 1.0:
            v /= t_sum

        # `ZoneSpotter` stores joint `top3_prob = p_code * p_seq` in `scores.npz`; recover the conditional
        # code distribution `P(code | is_code = 1)` so `p_code` is never double-counted in BHC likelihoods.
        v_cond = np.clip(v / p_code, 0.0, 1.0) if p_code > 1e-6 else v.copy()
        c_sum = float(v_cond.sum())
        if c_sum > 1.0:
            v_cond /= c_sum
        top = int(np.argmax(v_cond))
        q_cal = float(np.clip(v_cond[top], 1e-3, BHC_MAX_TRUST))

        rest_p = v_cond.copy()
        rest_p[top] = 0.0
        rest_p = (rest_p + 1.0 / K) / (float(rest_p.sum()) + 1.0)
        P = (1.0 - q_cal) * rest_p
        P[top] += q_cal

        own = int(rd.lot[src_rows[0]])
        opp = int(rd.lot[far_rows[0]]) if (own_rows and far_rows and int(rd.lot[far_rows[0]]) != own) else None
        box_h = float(box_h_arr[src_rows[0]]) if box_h_arr is not None else float("nan")
        out.append((int(label), own, opp, v, P, p_code, box_h))
    return out


def _collect_lot_evidence(
    n_lots: int,
    rd,
    options: dict | None = None,
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, list[tuple[int, float, np.ndarray]]],
    dict[int, np.ndarray],
    dict[int, dict[int, tuple[float, float, np.ndarray]]],
]:
    """Aggregate calibrated `ZoneSpotter` + `ArrowNet` label votes and negative log-likelihoods onto
    parcels continuously (weighting every print by `p_code = 1 - p_not` and continuous `arrow_options`,
    with zero 0.50 cliffs and no double-counting inside any single merged district)."""
    K = len(rd.names)
    votes_by_lot: dict[int, np.ndarray] = {}
    peak_by_lot: dict[int, np.ndarray] = {}
    multi_by_lot: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    nll_by_lot: dict[int, np.ndarray] = {}
    multi_nll_by_lot: dict[int, dict[int, tuple[float, float, np.ndarray]]] = {}
    if K == 0 or len(rd.lot) == 0:
        return votes_by_lot, peak_by_lot, multi_by_lot, nll_by_lot, multi_nll_by_lot

    for label, own, opp, v, P, p_code, _ in _iter_physical_prints(rd):
        if not (p_code > 1e-4):
            continue
        where: list[tuple[int, float]] = [(own, 1.0)]
        is_street_split = False
        if options is not None and label in options:
            stay = [o for o in options[label] if o[2]]
            tips = [(int(o[0]), float(o[1])) for o in options[label] if not o[2]]
            if stay and stay[0][0] == own:
                stay_p = float(stay[0][1])
                if opp is not None:
                    where = tips + [(own, 0.5 * stay_p), (opp, 0.5 * stay_p)]
                    is_street_split = True
                else:
                    where = tips + [(own, stay_p)]
        elif opp is not None:
            where = [(own, 0.5), (opp, 0.5)]
            is_street_split = True

        # Deduplicate placements onto the same lot (capped at `p_code`, never exceeding physical print mass).
        pi_per_lot: dict[int, float] = {}
        for lot_i, pi in where:
            pi_eff = pi * p_code
            if pi_eff > 1e-4 and 0 <= lot_i < n_lots:
                pi_per_lot[lot_i] = min(p_code, pi_per_lot.get(lot_i, 0.0) + pi_eff)
        valid_where = list(pi_per_lot.items())
        if not valid_where:
            continue

        track_multi_vote = len(valid_where) >= 2 and sum(pi for _, pi in valid_where) > p_code + 1e-6
        track_multi_nll = len(valid_where) >= 2
        for lot_i, pi in valid_where:
            cur = votes_by_lot.get(lot_i)
            if cur is None:
                votes_by_lot[lot_i] = pi * v
            else:
                cur += pi * v
            if track_multi_vote:
                multi_by_lot.setdefault(lot_i, []).append((int(label), float(pi), v))

            nll = _print_nll(pi, P, K)
            cur_l = nll_by_lot.get(lot_i)
            if cur_l is None:
                nll_by_lot[lot_i] = nll
            else:
                cur_l += nll
            if track_multi_nll:
                multi_nll_by_lot.setdefault(lot_i, {})[int(label)] = (float(pi), float(p_code), P)

            pk_val = (p_code * v) if is_street_split else (pi * v)
            pk = peak_by_lot.get(lot_i)
            if pk is None:
                peak_by_lot[lot_i] = pk_val.copy()
            else:
                np.maximum(pk, pk_val, out=pk)
    return votes_by_lot, peak_by_lot, multi_by_lot, nll_by_lot, multi_nll_by_lot


def placement_weights_path(folder: Path | None = None) -> Path:
    """Path to the held-out cross-wall Bayesian placement weights (`placement_weights.npz`)."""
    base = Path(folder) if folder is not None else (paths.zonereader_dir(paths.SERIES_2000) / "assemble")
    return base / PLACEMENT_WEIGHTS_NAME


def load_placement_weights(q: str | None = None, path: Path | None = None) -> tuple[np.ndarray, float] | None:
    """Load `(w, med_h)` for cross-wall leader probability calibration (`w_{q}` / `med_h_{q}` when `q` is given for
    held-out 2000 evaluation, else `w_pool` / `med_h`), or `None` if no valid weights file exists."""
    p = path if path is not None else placement_weights_path()
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as z:
        key = f"w_{q}" if (q is not None and f"w_{q}" in z.files) else "w_pool"
        h_key = f"med_h_{q}" if (q is not None and f"med_h_{q}" in z.files) else "med_h"
        if key not in z.files or h_key not in z.files:
            return None
        w = z[key].astype(np.float64)
        mh = float(z[h_key])
        if w.shape != (3,) or not np.all(np.isfinite(w)) or not (math.isfinite(mh) and mh > 0.0):
            return None
        return w, mh


def fit_placement_weights(
    reg_by_q: dict[str, np.ndarray],
    sub: sublots_mod.SubLots,
    rd,
    options: dict | None,
    gt_base: np.ndarray,
    *,
    mapped_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Fit held-out 4-quarter L2-regularized logistic calibration for cross-wall arrow placement:
      P(points_out | logit(p_out_raw), log(box_h / med_h))
    strictly on prints that have at least one cross-wall arrow tip (`out_reg_p` non-empty, matching `_decode_regions`),
    using the raw downloaded April-2000 table (`C.table_raw`, never `C.table`) and excluding any row whose own lot OR
    cross-wall tip lands in the held-out quarter `q` (zero cross-quarter leakage)."""
    prints = _iter_physical_prints(rd)
    names = rd.names
    raw_rows: list[tuple[int, float, float, float, float]] = []  # (q_mask, p_out_raw, box_h, y_out, p_code)
    h_by_q: dict[int, list[float]] = {qi: [] for qi in range(len(paths.QUARTERS))}

    for label, own, opp, v, _, p_code, box_h in prints:
        if own < 0 or own >= sub.n or not (p_code > 0.05):
            continue
        if mapped_mask is not None and not mapped_mask[own]:
            continue
        qi = int(sub.quarter[own])
        if p_code > 0.5 and math.isfinite(box_h) and box_h > 0.0:
            h_by_q[qi].append(box_h)
        q = paths.QUARTERS[qi]
        reg_q = reg_by_q.get(q)
        if reg_q is None:
            continue
        r_own = int(reg_q[own])
        tc = names[int(np.argmax(v))]
        gt_own = str(gt_base[int(sub.parent[own])])
        if not gt_own:
            continue
        own_ok = gt_own == tc
        # A street-printed label whose facing lot `opp` in an adjacent region already matches `tc` speaks for
        # `opp` via the 50/50 street prior — treat it as matching its own street placement (not an arrow callout).
        if (
            not own_ok
            and opp is not None
            and 0 <= opp < sub.n
            and (mapped_mask is None or mapped_mask[opp])
            and int(reg_q[opp]) != r_own
            and str(gt_base[int(sub.parent[opp])]) == tc
        ):
            own_ok = True
        if options is None or label not in options:
            continue
        stay = [o for o in options[label] if o[2]]
        if not (stay and stay[0][0] == own):
            continue
        out_reg_p: dict[int, float] = {}
        tip_gts: list[str] = []
        q_mask = 1 << qi
        for tl, pl, is_own in options[label]:
            if is_own or tl < 0 or tl >= sub.n:
                continue
            if mapped_mask is not None and not mapped_mask[tl]:
                continue
            rt = int(reg_q[tl])
            if rt == r_own:
                continue
            if float(pl) > out_reg_p.get(rt, 0.0):
                out_reg_p[rt] = float(pl)
            q_mask |= 1 << int(sub.quarter[tl])
            t_gt = str(gt_base[int(sub.parent[tl])])
            if t_gt:
                tip_gts.append(t_gt)
        if not out_reg_p or not tip_gts:
            continue
        tip_ok = any(g == tc for g in tip_gts)
        if own_ok == tip_ok:
            continue
        p_out_raw = 1.0 - math.prod(1.0 - p for p in out_reg_p.values())
        raw_rows.append((q_mask, p_out_raw, box_h, 1.0 if (tip_ok and not own_ok) else 0.0, p_code))

    all_h = [h for hs in h_by_q.values() for h in hs]
    med_h_pool = float(np.median(all_h)) if all_h else 100.0
    out: dict[str, np.ndarray] = {"med_h": np.asarray(med_h_pool, dtype=np.float64)}
    default_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    def _fit_subset(exclude_qi: int | None) -> tuple[np.ndarray, float]:
        hs = [h for k, v_h in h_by_q.items() if k != exclude_qi for h in v_h]
        mh = float(np.median(hs)) if hs else med_h_pool
        bit = (1 << exclude_qi) if exclude_qi is not None else 0
        xs, ys, ws = [], [], []
        for qm, por, bh, yv, pc in raw_rows:
            if bit and (qm & bit):
                continue
            lh = math.log(max(bh, 20.0) / mh) if (math.isfinite(bh) and bh > 0.0) else 0.0
            xs.append([1.0, float(logit(np.clip(por, 1e-3, 1.0 - 1e-3))), lh])
            ys.append(yv)
            ws.append(pc)
        if len(xs) < 8 or len(set(ys)) < 2:
            return default_w.copy(), mh
        X = np.asarray(xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        wt = np.asarray(ws, dtype=np.float64)
        w_sum = float(wt.sum())
        reg = np.array([0.0, 0.01, 0.01], dtype=np.float64)

        def obj_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            z = X @ w
            loss = float(((np.logaddexp(0.0, z) - y * z) * wt).sum() / w_sum + float(np.sum(reg * w * w)))
            grad = (X.T @ ((expit(z) - y) * wt)) / w_sum + 2.0 * reg * w
            return loss, grad

        res = minimize(obj_and_grad, default_w, jac=True, method="BFGS")
        w_fit = res.x.astype(np.float64) if res.success and np.all(np.isfinite(res.x)) else default_w.copy()
        return w_fit, mh

    for qi, q in enumerate(paths.QUARTERS):
        wq, mhq = _fit_subset(qi)
        out[f"w_{q}"] = wq
        out[f"med_h_{q}"] = np.asarray(mhq, dtype=np.float64)
    w_pool, mh_pool = _fit_subset(None)
    out["w_pool"] = w_pool
    out["med_h"] = np.asarray(mh_pool, dtype=np.float64)
    return out


def _decode_regions(
    n_lots: int,
    reg_id: np.ndarray,
    rd,
    options: dict | None,
    *,
    mapped_mask: np.ndarray | None = None,
    placement_w: np.ndarray | None = None,
    med_h: float | None = None,
    min_posterior: float = DEFAULT_MIN_POSTERIOR,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Decode bounded regions `reg_id` continuously using calibrated cross-wall arrow probabilities
    and continuous `p_code = 1 - p_not` (zero 0.50 cliffs).

    For each physical print sitting in region `r_own`, only arrow tips landing in a DIFFERENT region
    (`rt != r_own`) shift probability mass out of `r_own`; when `placement_w` is provided, the raw
    cross-wall union probability `p_out_raw` and relative box height `log(box_h / med_h)` are mapped
    through the held-out logistic Bayes update `P(points_out | p_out_raw, box_h)`."""
    K = len(rd.names)
    names = list(rd.names) + [UNKNOWN_CODE]
    unk_idx = K
    if K == 0 or n_lots == 0:
        return np.full(n_lots, unk_idx, dtype=np.int32), np.zeros(n_lots, dtype=np.float32), names

    n_final = int(reg_id.max()) + 1 if len(reg_id) else 0
    reg_votes: dict[int, np.ndarray] = {}
    reg_none: dict[int, float] = {}
    eff_med_h = float(med_h) if (med_h is not None and math.isfinite(med_h) and med_h > 0.0) else 100.0
    use_w = placement_w is not None and len(placement_w) == 3 and bool(np.all(np.isfinite(placement_w)))

    for label, own, opp, v, _, p_code, box_h in _iter_physical_prints(rd):
        if own < 0 or own >= n_lots or not (p_code > 1e-4):
            continue
        if mapped_mask is not None and not mapped_mask[own]:
            continue
        r_own = int(reg_id[own])
        out_reg_p: dict[int, float] = {}
        own_hit_p = 0.0
        if options is not None and label in options:
            stay = [o for o in options[label] if o[2]]
            if stay and stay[0][0] == own:
                for tl, pl, is_own in options[label]:
                    if tl < 0 or tl >= n_lots:
                        continue
                    if mapped_mask is not None and not mapped_mask[tl]:
                        continue
                    rt = int(reg_id[tl])
                    if is_own or rt == r_own:
                        if not is_own:
                            own_hit_p = max(own_hit_p, float(pl))
                        continue
                    if float(pl) > out_reg_p.get(rt, 0.0):
                        out_reg_p[rt] = float(pl)

        if out_reg_p:
            p_out_raw = 1.0 - math.prod(1.0 - p for p in out_reg_p.values())
            if use_w:
                log_h = math.log(max(box_h, 20.0) / eff_med_h) if (math.isfinite(box_h) and box_h > 0.0) else 0.0
                z = float(placement_w[0] + placement_w[1] * logit(np.clip(p_out_raw, 1e-3, 1.0 - 1e-3)) + placement_w[2] * log_h)
                p_out_cal = float(expit(z))
            else:
                p_out_cal = p_out_raw
            stay_pl = max(1.0 - p_out_cal, own_hit_p)
            max_pt = max(out_reg_p.values())
            placements: list[tuple[int, float]] = [
                (rt, min(1.0, p_out_cal * (pt / max_pt))) for rt, pt in out_reg_p.items()
            ]
        else:
            stay_pl = 1.0
            placements = []

        if opp is not None and 0 <= opp < n_lots and (mapped_mask is None or mapped_mask[opp]) and int(reg_id[opp]) != r_own:
            placements.append((r_own, 0.5 * stay_pl))
            placements.append((int(reg_id[opp]), 0.5 * stay_pl))
        else:
            placements.append((r_own, stay_pl))

        # Deduplicate per target region (capping one physical print's placement probability per region at 1.0)
        pi_pl_by_reg: dict[int, float] = {}
        for rt, pi_pl in placements:
            if pi_pl * p_code > 1e-4:
                pi_pl_by_reg[rt] = min(1.0, pi_pl_by_reg.get(rt, 0.0) + pi_pl)
        # Precision-weight expected votes by `p_code * v` (= `p_code^2 * p_seq` on `scores.npz`) so correlated
        # low-`p_code` clutter (e.g. stray single-letter "P"s) cannot outvote a real primary print, while
        # `reg_none` uses exact un-squared `p_joint = min(p_code, sum(v))` for the calibrated district posterior.
        p_joint = min(p_code, float(v.sum()))
        for rt, pi_pl in pi_pl_by_reg.items():
            pi_c = pi_pl * p_code
            cur = reg_votes.get(rt)
            if cur is None:
                reg_votes[rt] = pi_c * v
            else:
                cur += pi_c * v
            reg_none[rt] = reg_none.get(rt, 1.0) * (1.0 - min(1.0, pi_pl * p_joint))

    reg_pred = np.full(n_final, unk_idx, dtype=np.int32)
    reg_post = np.zeros(n_final, dtype=np.float32)
    for r_id, vv in reg_votes.items():
        v_sum = float(vv.sum())
        if v_sum <= 1e-9:
            continue
        p_has = 1.0 - reg_none.get(r_id, 1.0)
        bi = int(np.argmax(vv))
        post_val = float(p_has * (vv[bi] / v_sum))
        if post_val < min_posterior:
            continue
        reg_pred[r_id] = bi
        reg_post[r_id] = post_val

    pred = reg_pred[reg_id]
    post = reg_post[reg_id]
    if mapped_mask is not None:
        pred = np.where(mapped_mask, pred, unk_idx)
        post = np.where(mapped_mask, post, 0.0)
    return pred, post, names


def _collect_lot_votes(
    n_lots: int,
    rd,
    options: dict | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Aggregate per-lot label votes and peak single-print confidence (see `_collect_lot_evidence`)."""
    v_by, pk_by, _, _, _ = _collect_lot_evidence(n_lots, rd, options)
    return v_by, pk_by


def assemble_quarter_regions(
    n_lots: int,
    a: np.ndarray,
    b: np.ndarray,
    odds: np.ndarray,
    rd,
    options: dict | None = None,
    *,
    merge_cutoff: float = DEFAULT_MERGE_CUTOFF,
    bf_weight: float = DEFAULT_BF_WEIGHT,
    min_posterior: float = DEFAULT_MIN_POSTERIOR,
    placement_w: np.ndarray | None = None,
    med_h: float | None = None,
    lot_mapped: np.ndarray | None = None,
    log=print,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Cliff-free Bayesian hierarchical wall-bounded region assembly.

    Merges adjacent parcel regions in priority order by combining mean shared-border `WallMapNet` log-odds with
    the Heller–Ghahramani log Bayes factor against merging conflicting label log-likelihoods (`sqrt(cnt)` reflects
    sublinear effective degrees of freedom along spatially correlated parcel borders):

        score(u, v) = (sum_lo / cnt) + bf_weight * max(0, BF_diff_same(u, v)) / sqrt(cnt)

    Returns `(pred_idx, posterior, region_id, names)` where `names[-1] == UNKNOWN_CODE` marks bounded districts
    that have no supporting printed label (never flooded from outside their walls) as well as any unmapped
    parcels (`lot_mapped[i] == False`, e.g. from a missing sheet — never allowed to conduct floods)."""
    if bf_weight < 0.0:
        raise ValueError(f"bf_weight must be >= 0, got {bf_weight}")

    K = len(rd.names)
    names = list(rd.names) + [UNKNOWN_CODE]
    unk_idx = K
    if K == 0 or n_lots == 0:
        return (
            np.full(n_lots, unk_idx, dtype=np.int32),
            np.zeros(n_lots, dtype=np.float32),
            np.arange(n_lots, dtype=np.int32),
            names,
        )

    mapped_mask = np.asarray(lot_mapped, dtype=bool) if lot_mapped is not None else None
    if mapped_mask is not None and len(mapped_mask) != n_lots:
        raise ValueError(f"lot_mapped length {len(mapped_mask)} != n_lots {n_lots}")

    _, _, _, nll_by_lot, multi_nll_by_lot = _collect_lot_evidence(n_lots, rd, options)
    if mapped_mask is not None:
        for d in (nll_by_lot, multi_nll_by_lot):
            for li in [k for k in d if not mapped_mask[k]]:
                del d[li]

    # Sparse per-region NLL vectors + multi-lot print deduplication for the continuous BHC conflict Bayes factor.
    reg_L: dict[int, np.ndarray] = {}
    reg_lse: dict[int, float] = {}
    reg_multi_L: dict[int, dict[int, tuple[float, float, np.ndarray]]] = {}
    log_k = math.log(K)
    if bf_weight > 0.0:
        for li, vec in nll_by_lot.items():
            v_min = float(vec.min())
            if float(vec.max()) - v_min > 1e-9:
                shifted = vec - v_min
                reg_L[li] = shifted
                reg_lse[li] = float(logsumexp(-shifted))
                if li in multi_nll_by_lot:
                    reg_multi_L[li] = dict(multi_nll_by_lot[li])

    def merge_score(u: int, v: int, s_lo: float, c: int) -> float:
        m_lo = s_lo / c
        # Fast path: since the conflict Bayes factor penalty is >= 0, a border already >= merge_cutoff can never pass.
        if bf_weight <= 0.0 or m_lo >= merge_cutoff:
            return m_lo
        lu = reg_L.get(u)
        if lu is None:
            return m_lo
        lv = reg_L.get(v)
        if lv is None:
            return m_lo
        bf = reg_lse[u] + reg_lse[v] - float(logsumexp(-(lu + lv))) - log_k
        return m_lo + (bf_weight * bf / math.sqrt(c)) if bf > 0.0 else m_lo

    # Build parcel adjacency graph: per pair (u, v), track [sum_odds, edge_count]
    R = n_lots
    adj: list[dict[int, list]] = [{} for _ in range(R)]
    lbl_ver = [0] * R
    heap: list[tuple[float, int, int, int, int, int]] = []
    if len(a):
        pair_ok = (mapped_mask[a] & mapped_mask[b]) if mapped_mask is not None else np.ones(len(a), dtype=bool)
        diff = (a != b) & pair_ok
        if diff.any():
            a_d, b_d, lo_d = a[diff], b[diff], odds[diff].astype(np.float64)
            lo_r = np.minimum(a_d, b_d)
            hi_r = np.maximum(a_d, b_d)
            keys = lo_r.astype(np.int64) * R + hi_r.astype(np.int64)
            uk, inv = np.unique(keys, return_inverse=True)
            sum_lo = np.bincount(inv, weights=lo_d)
            cnt_e = np.bincount(inv)
            u_r = (uk // R).astype(np.int32)
            v_r = (uk % R).astype(np.int32)
            for u, v, s_lo, c in zip(u_r.tolist(), v_r.tolist(), sum_lo.tolist(), cnt_e.tolist()):
                entry = [s_lo, c]
                adj[u][v] = entry
                adj[v][u] = entry
                sc_val = merge_score(u, v, s_lo, c)
                if sc_val < merge_cutoff:
                    heapq.heappush(heap, (sc_val, u, v, c, 0, 0))

    parent = list(range(R))
    alive = [True] * R

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def push_edge(x: int, y: int, entry: list) -> None:
        if x > y:
            x, y = y, x
        sc_val = merge_score(x, y, entry[0], entry[1])
        if sc_val < merge_cutoff:
            heapq.heappush(heap, (sc_val, x, y, entry[1], lbl_ver[x], lbl_ver[y]))

    # Priority-queue Bayesian average-linkage merging from single parcels
    n_merges = 0
    while heap:
        sc_push, u, v, c_push, vu_push, vv_push = heapq.heappop(heap)
        if sc_push >= merge_cutoff:
            break
        if not alive[u] or not alive[v]:
            continue
        cur = adj[u].get(v)
        if cur is None or cur[1] != c_push:
            continue
        if lbl_ver[u] != vu_push or lbl_ver[v] != vv_push:
            push_edge(u, v, cur)
            continue

        ru, rv = u, v
        if len(adj[ru]) < len(adj[rv]):
            ru, rv = rv, ru
        parent[rv] = ru
        alive[rv] = False
        n_merges += 1

        lv = reg_L.pop(rv, None)
        reg_lse.pop(rv, None)
        mlv = reg_multi_L.pop(rv, None)
        lbl_changed = lv is not None
        if lv is not None:
            lu = reg_L.get(ru)
            if lu is None:
                reg_L[ru] = lv
                if mlv is not None:
                    reg_multi_L[ru] = mlv
            else:
                lu += lv
                if mlv is not None:
                    mlu = reg_multi_L.get(ru)
                    if mlu is None:
                        reg_multi_L[ru] = mlv
                    else:
                        # Replace duplicate physical-print NLL terms (merged street splits or multi-arrow tips)
                        # with a single capped term at `min(p_code, old_pi + pi_v)`.
                        for lbl_i, (pi_v, pc_v, p_vec) in mlv.items():
                            prev = mlu.get(lbl_i)
                            if prev is None:
                                mlu[lbl_i] = (pi_v, pc_v, p_vec)
                            else:
                                old_pi = prev[0]
                                cap_pi = min(prev[1], pc_v)
                                new_pi = min(cap_pi, old_pi + pi_v)
                                lu -= _print_nll(old_pi, p_vec, K) + _print_nll(pi_v, p_vec, K)
                                lu += _print_nll(new_pi, p_vec, K)
                                mlu[lbl_i] = (new_pi, cap_pi, p_vec)
                lu -= float(lu.min())
            reg_lse[ru] = float(logsumexp(-reg_L[ru]))
            lbl_ver[ru] += 1

        adj[ru].pop(rv, None)
        nbrs_v = adj[rv]
        adj[rv] = {}
        updated_nbrs: set[int] = set()
        for nb, sc in nbrs_v.items():
            if nb == ru or not alive[nb]:
                continue
            adj[nb].pop(rv, None)
            ex = adj[ru].get(nb)
            if ex is None:
                new_sc = [sc[0], sc[1]]
                adj[ru][nb] = new_sc
                adj[nb][ru] = new_sc
            else:
                ex[0] += sc[0]
                ex[1] += sc[1]
                new_sc = ex
                adj[nb][ru] = new_sc
            push_edge(ru, nb, new_sc)
            updated_nbrs.add(nb)

        # If `ru`'s label likelihood changed, refresh existing labeled neighbors whose border is below cutoff.
        if lbl_changed:
            for nb, sc in adj[ru].items():
                if nb not in updated_nbrs and nb in reg_L and alive[nb] and (sc[0] / sc[1]) < merge_cutoff:
                    push_edge(ru, nb, sc)

    roots = np.array([find(r) for r in range(R)], dtype=np.int32)
    uniq_roots, reg_id = np.unique(roots, return_inverse=True)
    n_final = len(uniq_roots)
    reg_id = reg_id.astype(np.int32)

    pred, post, names = _decode_regions(
        n_lots, reg_id, rd, options,
        mapped_mask=mapped_mask, placement_w=placement_w, med_h=med_h, min_posterior=min_posterior,
    )
    n_unk = int((pred == unk_idx).sum())
    # Deterministic log line (no wall-clock time so `runs/{run}-{q}.log` is byte-identical across runs)
    log(
        f"bounded districts: {R:,} -> {n_final:,} ({n_merges:,} merges); "
        f"assigned {n_lots - n_unk:,} ({100.0 * (n_lots - n_unk) / n_lots:.1f}%), UNKNOWN {n_unk:,}"
    )
    return pred, post, reg_id, names


def _apply_review_overrides(
    pred: np.ndarray,
    post: np.ndarray,
    names: list[str],
    blklots: np.ndarray,
    constraints: list[reviews.ReviewConstraint],
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Apply committed human review overrides (`block`, `blklot`, `district`) directly to assembled codes."""
    if not constraints:
        return pred, post, names, 0
    out_p = pred.copy()
    out_po = post.copy()
    out_names = list(names)
    c2i = {c: i for i, c in enumerate(out_names)}
    blklots_arr = np.asarray(blklots, dtype=str)
    touched = np.zeros(len(pred), dtype=bool)
    for rc in constraints:
        code = rc.code.strip()
        if not code:
            continue
        if code not in c2i:
            c2i[code] = len(out_names)
            out_names.append(code)
        ci = c2i[code]
        hits = reviews.resolve_constraint_lots(rc, blklots_arr)
        if len(hits):
            out_p[hits] = ci
            out_po[hits] = 1.0
            touched[hits] = True
    return out_p, out_po, out_names, int(touched.sum())


def _load_lot_mapped(n_lots: int, lot_raster: np.ndarray | None = None) -> np.ndarray | None:
    """Return bool mask `(n_lots,)` of (sub-)lots touched by at least one mapped sheet pixel in `page/sheets.png`."""
    sheets_png = paths.PAGE_DIR / "sheets.png"
    if not sheets_png.is_file():
        _LOG.warning("missing %s; skipping missing-sheet unmapped lot isolation", sheets_png)
        return None
    import cv2
    sh_im = cv2.imread(str(sheets_png), cv2.IMREAD_GRAYSCALE)
    if sh_im is None:
        _LOG.warning("unreadable %s; skipping missing-sheet unmapped lot isolation", sheets_png)
        return None
    lr = lot_raster if lot_raster is not None else lots_mod.load_lots().lot
    if sh_im.shape != lr.shape:
        _LOG.warning("shape mismatch between %s %s and lots raster %s; skipping unmapped lot isolation", sheets_png, sh_im.shape, lr.shape)
        return None
    lot_mapped = np.zeros(n_lots, dtype=bool)
    cov = lr[(lr >= 0) & (lr < n_lots) & (sh_im > 0)]
    if len(cov):
        lot_mapped[cov] = True
    return lot_mapped


def _write_quarter_costs(
    run: str,
    q: str,
    folder: Path,
    C,
    sub: sublots_mod.SubLots,
    sub_table,
    pred: np.ndarray,
    post: np.ndarray,
    names: list[str],
    vocab,
    walls_dir: Path | None,
) -> None:
    """Write `runs/{run}-{q}-costs.npz` on April 2000 for `holes.py` border diagnostics."""
    sub_areas = sub_table.geometry.area.to_numpy(dtype=np.float64)
    base_codes_q, _ = sublots_mod.project_sublots_to_base_lots(
        np.asarray(names)[pred], post, sub.parent, sub_areas, C.n, unknown_code=UNKNOWN_CODE,
    )
    ix = {c: i for i, c in enumerate(names)}
    base_pred_q = np.array([ix[c] for c in base_codes_q], dtype=np.int32)
    base_rd = readings(q, vocab)
    base_opts = arrow_options(q)
    K = len(names)
    U = np.zeros((C.n, K), dtype=np.float64)
    if len(base_rd.names):
        U_rd, _, _ = E.label_costs(C.n, len(base_rd.names), base_rd, base_opts, 1.0)
        for bi, cname in enumerate(base_rd.names):
            if cname in ix:
                U[:, ix[cname]] = U_rd[:, bi]
    t_codes = np.array([ix.get(c, -1) for c in C.table], dtype=np.int64)
    base_odds_q = base_wall_odds(q, walls_dir)
    rd_codes_mapped = np.array([ix.get(base_rd.names[c], -1) for c in base_rd.code], dtype=np.int64)
    base_pc = getattr(base_rd, "p_code", None)
    rd_keep = (rd_codes_mapped >= 0) & ((base_pc > 0.5) if base_pc is not None else True)
    np.savez_compressed(
        run_file(run, f"-{q}-costs", folder),
        U=U.astype(np.float32),
        odds=base_odds_q.astype(np.float32),
        codes=base_pred_q,
        names=np.asarray(names),
        table_codes=t_codes,
        lot=base_rd.lot[rd_keep],
        code=rd_codes_mapped[rd_keep],
        trust=base_rd.trust[rd_keep],
    )


def assemble_quarter(
    run: str,
    q: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
    keep_costs: bool = False,
    folder: Path | None = None,
    lot_mapped: np.ndarray | None | object = _UNSET,
    sub: sublots_mod.SubLots | None = None,
    sub_table=None,
    nbr_sublots: dict[str, sublots_mod.SubLots] | None = None,
    placement_w: np.ndarray | None = None,
    med_h: float | None = None,
    load_saved_weights: bool = True,
) -> np.ndarray:
    """Assemble the city on wall-split sub-parcels with holdout `q`'s inputs and write `runs/{run}-{q}.npz`.
    Returns `reg_id` `(sub.n,)` so `assemble_all` can fit held-out cross-wall placement weights on 2000."""
    check_run(run, walls_dir, true_borders)
    folder = Path(folder or runs.assemble_dir(run))
    lines: list[str] = []

    def log(s: str) -> None:
        line = f"{q}: {s}"
        lines.append(line)
        print(line, flush=True)

    C = city()
    if sub is None or sub_table is None:
        sub, sub_table = _load_sublots_and_table(walls_dir)
    odds = _blended_wall_odds(q, walls_dir, sub=sub, nbr_sublots=nbr_sublots)
    if len(odds) != len(sub.a):
        raise ValueError(
            f"walls_{q}.npz has {len(odds):,} odds for {len(sub.a):,} neighbour pairs: rerun "
            "`sfzmaps zonereader walls` after `sfzmaps zonereader lots`"
        )
    if true_borders:
        both = sub.known[sub.a] & sub.known[sub.b]
        tab_sub = C.table[sub.parent]
        odds = np.where(both, np.where(tab_sub[sub.a] != tab_sub[sub.b], TRUE_BORDER_ODDS, -TRUE_BORDER_ODDS), odds)

    vocab = table_vocabulary(C.lots, paths.SERIES) if paths.is_2000() else None
    rd = readings(q, vocab, lots_=sub)
    options = arrow_options(q, lots_=sub)
    constraints = reviews.load_reviews(paths.SERIES)
    log(
        f"readings {len(rd.lot):,} on {len(np.unique(rd.lot)):,} sub-lots "
        f"(total {sub.n:,}, arrow options {len(options):,}, reviews {len(constraints):,})"
    )

    if lot_mapped is _UNSET:
        lot_mapped = _load_lot_mapped(sub.n, sub.lot)
    lm_arr = lot_mapped if isinstance(lot_mapped, np.ndarray) else None
    if lm_arr is not None:
        n_uncov = int((~lm_arr).sum())
        if n_uncov:
            log(f"unmapped lots (missing sheet coverage): {n_uncov:,} isolated as {UNKNOWN_CODE}")

    if placement_w is None and walls_dir is None and load_saved_weights:
        pw = load_placement_weights(q if paths.is_2000() else None)
        if pw is not None:
            placement_w, med_h = pw
        elif not paths.is_2000():
            _LOG.warning("missing %s; decoding %s with uncalibrated cross-wall arrow probabilities",
                         placement_weights_path(), paths.SERIES)

    pred, post, reg_id, names = assemble_quarter_regions(
        sub.n, sub.a, sub.b, odds, rd, options,
        placement_w=placement_w, med_h=med_h, lot_mapped=lm_arr, log=log,
    )
    pred, post, names, n_rev = _apply_review_overrides(
        pred, post, names, sub_table["blklot"].astype(str).values, constraints
    )
    if n_rev:
        log(f"applied {n_rev:,} human review parcel overrides")

    # Save per-quarter assembled run (`names`, `pred`, `posterior`, `region_id`)
    f_out = run_file(run, f"-{q}", folder)
    f_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f_out, pred=pred, names=np.asarray(names), posterior=post, region_id=reg_id)

    if keep_costs and paths.is_2000():
        _write_quarter_costs(run, q, folder, C, sub, sub_table, pred, post, names, vocab, walls_dir)
    log("done")
    run_file(run, f"-{q}", folder).with_suffix(".log").write_text("\n".join(lines) + "\n")
    return reg_id


def join(
    run: str,
    folder: Path | None = None,
    *,
    sub: sublots_mod.SubLots | None = None,
    sub_table=None,
    walls_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble the whole city by taking every sub-lot's code & posterior from the quarter that held it out,
    plus area-weighted majority `base_pred` / `base_posterior` on base April 2000 lots when sub-parcels exist."""
    part_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    for q in paths.QUARTERS:
        with np.load(run_file(run, f"-{q}", folder), allow_pickle=True) as P:
            part_data[q] = (
                P["names"].astype(str),
                P["pred"].copy(),
                P["posterior"].astype(np.float32) if "posterior" in P.files else None,
            )
    n_part = len(part_data[paths.QUARTERS[0]][1])
    if sub is None and sublots_mod.has_sublots(walls_dir=walls_dir):
        sub_cand, sub_table_cand = _load_sublots_and_table(walls_dir)
        if sub_cand.n == n_part:
            sub, sub_table = sub_cand, sub_table_cand
    if sub is not None:
        n_nodes, quarter = sub.n, sub.quarter
    else:
        C = city()
        n_nodes, quarter = C.n, C.quarter
    names = sorted({str(c) for q_names, _, _ in part_data.values() for c in q_names})
    ix = {c: i for i, c in enumerate(names)}
    pred = np.full(n_nodes, -1, dtype=np.int32)
    post = np.zeros(n_nodes, dtype=np.float32)
    for qi, q in enumerate(paths.QUARTERS):
        q_names, q_pred, q_post = part_data[q]
        m = quarter == qi
        pred[m] = np.array([ix[c] for c in q_names[q_pred[m]]], dtype=np.int32)
        if q_post is not None:
            post[m] = q_post[m]
    sub_codes = np.asarray(names)[pred]

    save_kwargs: dict[str, np.ndarray] = {"pred": pred, "names": np.asarray(names), "posterior": post}
    if sub is not None and sub_table is not None:
        sub_areas = sub_table.geometry.area.to_numpy(dtype=np.float64)
        base_codes, base_post = sublots_mod.project_sublots_to_base_lots(
            sub_codes, post, sub.parent, sub_areas, sub.n_base, unknown_code=UNKNOWN_CODE,
        )
        if UNKNOWN_CODE not in ix and np.any(base_codes == UNKNOWN_CODE):
            names = sorted(set(names) | {UNKNOWN_CODE})
            ix = {c: i for i, c in enumerate(names)}
            pred = np.array([ix[c] for c in sub_codes], dtype=np.int32)
            save_kwargs["pred"] = pred
            save_kwargs["names"] = np.asarray(names)
        base_pred = np.array([ix[c] for c in base_codes], dtype=np.int32)
        save_kwargs["parent_lot"] = sub.parent
        save_kwargs["base_pred"] = base_pred
        save_kwargs["base_posterior"] = base_post if base_post is not None else np.zeros(sub.n_base, dtype=np.float32)

    f_out = run_file(run, folder=folder)
    f_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f_out, **save_kwargs)
    print(f"joined: {f_out}", flush=True)
    return sub_codes, post


def assemble_all(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
    keep_costs: bool = False,
    folder: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run all 4 held-out quarters on wall-split sub-parcels and join into `runs/{run}.npz`."""
    check_run(run, walls_dir, true_borders)
    folder = Path(folder or runs.assemble_dir(run))
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    sub, sub_table = _load_sublots_and_table(walls_dir)
    nbr_sublots: dict[str, sublots_mod.SubLots] = {}
    if walls_dir is None:
        for nb in paths.temporal_neighbours(paths.SERIES):
            if sublots_mod.has_sublots(nb):
                nbr_sublots[nb] = sublots_mod.load_sublots(nb)
    lot_mapped = _load_lot_mapped(sub.n, sub.lot)
    t0 = time.perf_counter()
    refit_2k = paths.is_2000() and walls_dir is None and not true_borders
    reg_by_q: dict[str, np.ndarray] = {}
    for q in paths.QUARTERS:
        reg_by_q[q] = assemble_quarter(
            run, q, walls_dir=walls_dir, true_borders=true_borders,
            keep_costs=(keep_costs and not refit_2k),
            folder=folder, lot_mapped=lot_mapped, sub=sub, sub_table=sub_table, nbr_sublots=nbr_sublots,
            load_saved_weights=not refit_2k,
        )
    # On April 2000, fit strictly held-out per-quarter cross-wall placement weights from the merged regions
    # against `C.table_raw` (never the corrected scoring table `C.table`), save `placement_weights.npz` for
    # all other eras, and re-decode each quarter with its held-out `(w_q, med_h_q)`.
    if refit_2k:
        C = city()
        vocab = table_vocabulary(C.lots, paths.SERIES)
        rd_2k = readings(paths.QUARTERS[0], vocab, lots_=sub)
        opts_2k = arrow_options(paths.QUARTERS[0], lots_=sub)
        lm_arr = lot_mapped if isinstance(lot_mapped, np.ndarray) else None
        pw = fit_placement_weights(reg_by_q, sub, rd_2k, opts_2k, C.table_raw, mapped_mask=lm_arr)
        pw_path = placement_weights_path(folder)
        pw_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(pw_path, **pw)
        constraints = reviews.load_reviews(paths.SERIES)
        for q in paths.QUARTERS:
            med_h_q = float(pw[f"med_h_{q}"])
            pred_q, post_q, names_q = _decode_regions(
                sub.n, reg_by_q[q], rd_2k, opts_2k,
                mapped_mask=lm_arr, placement_w=pw[f"w_{q}"], med_h=med_h_q,
            )
            pred_q, post_q, names_q, n_rev = _apply_review_overrides(
                pred_q, post_q, names_q, sub_table["blklot"].astype(str).values, constraints,
            )
            f_out = run_file(run, f"-{q}", folder)
            np.savez_compressed(f_out, pred=pred_q, names=np.asarray(names_q), posterior=post_q, region_id=reg_by_q[q])
            unk_idx_q = names_q.index(UNKNOWN_CODE)
            n_unk_q = int((pred_q == unk_idx_q).sum())
            n_fin_q = int(reg_by_q[q].max()) + 1 if len(reg_by_q[q]) else 0
            log_path = f_out.with_suffix(".log")
            prev_lines = [ln for ln in log_path.read_text().splitlines() if ln != f"{q}: done"] if log_path.is_file() else []
            log_lines = prev_lines + [
                f"{q}: calibrated decode: {n_fin_q:,} districts; assigned {sub.n - n_unk_q:,} "
                f"({100.0 * (sub.n - n_unk_q) / sub.n:.1f}%), UNKNOWN {n_unk_q:,}",
            ]
            if n_rev:
                log_lines.append(f"{q}: applied {n_rev:,} human review parcel overrides")
            log_lines.append(f"{q}: done")
            log_path.write_text("\n".join(log_lines) + "\n")
            if keep_costs:
                _write_quarter_costs(run, q, folder, C, sub, sub_table, pred_q, post_q, names_q, vocab, walls_dir)
        print(f"calibrated cross-wall placement weights: w_pool={np.round(pw['w_pool'], 3)}, med_h={float(pw['med_h']):.1f} ft", flush=True)
    print(f"assembled 4 quarters in {time.perf_counter() - t0:.2f}s", flush=True)
    return join(run, folder, sub=sub, sub_table=sub_table, walls_dir=walls_dir)


def _write_line_review_queue(
    folder: Path,
    pred_codes: np.ndarray,
    *,
    sub: sublots_mod.SubLots | None = None,
    sub_table=None,
    walls_dir: Path | None = None,
) -> int:
    """Rank assembled bounded districts for human review (UNKNOWN districts first, then conflicts/weak support)."""
    if sub is None or sub_table is None:
        sub, sub_table = _load_sublots_and_table(walls_dir)
    if sub.n == 0:
        reviews.write_review_queue(folder, paths.SERIES, [], ink_path=paths.PAGE_DIR / "ink.png")
        return 0
    same = pred_codes[sub.a] == pred_codes[sub.b]
    _, pdist = connected_components(
        coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (sub.a[same], sub.b[same])), shape=(sub.n, sub.n)),
        directed=False,
    )
    n_pd = int(pdist.max()) + 1
    sup_cnt = np.zeros(n_pd, dtype=np.float64)
    con_cnt = np.zeros(n_pd, dtype=np.float64)
    conflict_codes: dict[int, list[str]] = {}

    vocab = table_vocabulary(city().lots, paths.SERIES) if paths.is_2000() else None
    rd = readings("nw", vocab, lots_=sub)
    for _, lot_i, _, v, _, p_code, _ in _iter_physical_prints(rd):
        if lot_i < 0 or lot_i >= sub.n or not (p_code > 1e-4):
            continue
        d_id = int(pdist[lot_i])
        top_i = int(np.argmax(v))
        cname = rd.names[top_i]
        wt = float(p_code * v[top_i]) * 10.0
        if cname == pred_codes[lot_i]:
            sup_cnt[d_id] += wt
        else:
            con_cnt[d_id] += wt
            if p_code >= 0.25:
                conflict_codes.setdefault(d_id, []).append(cname)

    blklots = sub_table["blklot"].astype(str).values
    centroids = lots_mod.lot_centroids(sub_table.geometry.values)
    items = reviews.rank_line_review_queue(
        pdist, pred_codes, blklots, centroids, sup_cnt, con_cnt, conflict_codes,
        scored_mask=sub.scored if paths.is_2000() else None,
    )
    reviews.write_review_queue(folder, paths.SERIES, items, ink_path=paths.PAGE_DIR / "ink.png")
    return len(items)


def assemble_and_report(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
) -> dict:
    """Assemble `paths.SERIES` cleanly and write `runs/{run}.npz`, `report.json`, and `review_queue.{json,html}`."""
    if paths.SERIES in paths.PATTERN_SERIES:
        from sfzmaps.zonereader.pattern import infer as pinfer
        return pinfer.solve_pattern_series(paths.SERIES, out_dir=runs.assemble_dir(run))

    from sfzmaps.zonereader import holes, report

    check_run(run, walls_dir, true_borders)
    target = runs.assemble_dir(run)
    threads.warn_unless_pinned(logging.getLogger(__name__), "the assemble and report")
    folder = runs.fresh_folder(target)

    sub, sub_table = _load_sublots_and_table(walls_dir)
    assembled_codes, chance = assemble_all(
        run, walls_dir=walls_dir, true_borders=true_borders, keep_costs=paths.is_2000(), folder=folder
    )
    flagged = _write_line_review_queue(folder, assembled_codes, sub=sub, sub_table=sub_table, walls_dir=walls_dir)
    n_unknown = int((assembled_codes == UNKNOWN_CODE).sum())
    n_split_parents = int((np.bincount(sub.parent, minlength=sub.n_base) > 1).sum())

    if not paths.is_2000():
        found = {
            "run": run,
            "series": paths.SERIES,
            "reader": "WallMapNet+ZoneSpotter+Assemble",
            "sub_lots": int(sub.n),
            "split_parents": n_split_parents,
            "flagged_districts": flagged,
            "unknown_lots": n_unknown,
            "posterior_mean": round(float(chance[assembled_codes != UNKNOWN_CODE].mean()), 4)
            if (assembled_codes != UNKNOWN_CODE).any() else 0.0,
            "codes": dict(Counter(assembled_codes.tolist()).most_common()),
        }
        (folder / "report.json").write_text(json.dumps(found, indent=1) + "\n")
        runs.replace_folder(folder, target)
        return found

    base_codes = load_run(run, folder)
    rows = holes.causes(run, folder)
    holes.write_data_errors(holes.data_errors(rows), base_codes, folder)
    found = report.build_report(
        run,
        {
            "reader": "ArrowNet+Assemble",
            "sub_lots": int(sub.n),
            "split_parents": n_split_parents,
            "flagged_districts": flagged,
            "unknown_lots": n_unknown,
        },
        dict(Counter(r["cause"] for r in rows)),
        walls_dir,
        folder,
    )
    report.write_report(found, folder)
    runs.replace_folder(folder, target)
    return found
