"""Printed zoning/height label readings and leader-arrow placements from `ZoneSpotter` and `ArrowNet`.

  - Code identity and non-code rejection come from `codenet/scores.npz` (`top_code`, `top_prob`, `p_not`).
  - Leader-arrow target placement (`options`) comes from `ArrowNet` (`p_leader`, `arrow_ft`, `arrow_tips_ft`,
    `arrow_tips_p`) mapped onto the parcel raster (`lots_.grown`).
  - Street-printed non-leader labels speak for both the nearest lot (`lab_lot`) and the opposite lot across the
    street (within `FAR_SIDE_MAX_FT = 75 ft`), split 50/50 in `assemble.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import pandas as pd

from sfzmaps.zonereader import grid, lots as lots_mod, paths, runs
from sfzmaps.zonereader.codes import canon_for_series, is_overlay, is_valid_code

# Reporting / benchmark display boundaries (assembly uses continuous probabilities; note `spotter.py` still
# gates ArrowNet execution at `NON_CODE_CUTOFF` during `codenet-score-*`).
NON_CODE_CUTOFF = 0.50
LEADER_PROB_MIN = 0.50
# Pure numerical pruning floors (no semantic cliff; negligible-mass tails contribute ~0 to continuous posteriors).
MIN_ARROW_PROB = 0.01
MAX_P_NOT = 0.98
FAR_SIDE_MAX_FT = 75.0
TRUST_MIN = 1e-3
TRUST_MAX = 0.995


class Source(NamedTuple):
    """Where one set of labels is read from: `prints.parquet` and `codenet/` (`scores.npz`)."""
    prints_file: Path
    labels_dir: Path


def assemble_source(series: str | None = None) -> Source:
    """The labels `assemble` reads (`prints/prints.parquet` + `codenet/scores.npz`)."""
    if series is None:
        return Source(runs.ASSEMBLE_PRINTS_FILE, paths.CODENET_DIR)
    root = paths.zonereader_dir(series)
    return Source(root / "prints" / "prints.parquet", root / "codenet")


def scoring_source(series: str | None = None) -> Source:
    """The labels the score counts (`prints/prints.parquet` + `codenet/scores.npz`)."""
    if series is None:
        return Source(runs.SCORING_PRINTS_FILE, paths.CODENET_DIR)
    return assemble_source(series)


def keep_print_mask(df: pd.DataFrame, sc: dict[str, np.ndarray], series: str | None = None) -> np.ndarray:
    """Boolean mask of prints passing the exact calibrated Bayes decision boundary `P_cal(code | x) > 0.5`."""
    s = series or paths.SERIES
    p_not = sc["p_not"].astype(np.float64)
    top_c = sc["top_code"].astype(str)
    keep = p_not < NON_CODE_CUTOFF
    for i in np.flatnonzero(keep):
        if not canon_for_series(top_c[i], s):
            keep[i] = False
    return keep


@dataclass
class Readings:
    lot: np.ndarray        # lot index a reading speaks for
    code: np.ndarray       # index into names
    trust: np.ndarray      # ZoneSpotter joint P(code, is_code) = p_code * p_seq in (0, 1)
    label: np.ndarray      # prints.parquet row index
    far: np.ndarray        # True for a street label's opposite-side copy
    names: list[str]       # canonical code names
    p_code: np.ndarray | None = None    # continuous P(is_code) = 1 - p_not per row
    box_h_ft: np.ndarray | None = None  # print box height in feet per row (NaN if absent)


def _dedup_p_not(df: pd.DataFrame, sc: dict[str, np.ndarray], cutoff: float = MAX_P_NOT) -> np.ndarray:
    """Suppress overlapping duplicate detections with `p_not < cutoff` (matching `codenet.infer.deduplicate_scores`
    so newly admitted `p_not in [0.50, MAX_P_NOT)` boxes never duplicate kept or overlapping detections)."""
    raw = sc["p_not"].astype(np.float64)
    out = raw.copy()
    n = len(out)
    if n <= 1 or "x" not in df.columns or "y" not in df.columns:
        return out
    xy = df[["x", "y"]].to_numpy(dtype=np.float64)
    top_code = sc["top_code"].astype(str) if "top_code" in sc else np.full(n, "", dtype=str)
    top_prob = sc["top_prob"].astype(np.float64) if "top_prob" in sc else np.zeros(n, dtype=np.float64)
    has_b = all(col in df.columns for col in ("box_w_ft", "box_h_ft", "box_angle_deg"))
    bw = df["box_w_ft"].to_numpy(dtype=np.float64) if has_b else None
    bh = df["box_h_ft"].to_numpy(dtype=np.float64) if has_b else None
    ba = df["box_angle_deg"].to_numpy(dtype=np.float64) if has_b else None
    sh = df["sheet"].to_numpy(dtype=str) if "sheet" in df.columns else None

    safe_pn = np.where(np.isfinite(out), out, 1.0)
    safe_tp = np.where(np.isfinite(top_prob), top_prob, 0.0)
    order = np.lexsort((-safe_tp, -(1.0 - safe_pn)))
    kept: list[int] = []
    for idx in order:
        ii = int(idx)
        if not (math.isfinite(out[ii]) and out[ii] < cutoff):
            continue
        xi, yi = float(xy[ii, 0]), float(xy[ii, 1])
        if not (math.isfinite(xi) and math.isfinite(yi)):
            continue
        ci = str(top_code[ii])
        shi = str(sh[ii]) if sh is not None else ""
        bwi = float(bw[ii]) if bw is not None else float("nan")
        bhi = float(bh[ii]) if bh is not None else float("nan")
        bai = float(ba[ii]) if ba is not None else float("nan")
        i_has_b = has_b and math.isfinite(bwi) and math.isfinite(bhi) and math.isfinite(bai) and bwi > 0.0 and bhi > 0.0
        dup = False
        for j in kept:
            xj, yj = float(xy[j, 0]), float(xy[j, 1])
            cross_sheet = (sh is not None) and (shi != str(sh[j]))
            if has_b:
                bwj, bhj, baj = float(bw[j]), float(bh[j]), float(ba[j])
                j_has_b = math.isfinite(bwj) and math.isfinite(bhj) and math.isfinite(baj) and bwj > 0.0 and bhj > 0.0
                if i_has_b and j_has_b:
                    if math.hypot(xi - xj, yi - yj) > 0.55 * (math.hypot(bwi, bhi) + math.hypot(bwj, bhj)):
                        continue
                    rw1, rh1 = max(1.0, bwj), max(1.0, bhj)
                    rw2, rh2 = max(1.0, bwi), max(1.0, bhi)
                    ret, pts = cv2.rotatedRectangleIntersection(
                        ((0.0, 0.0), (rw1, rh1), float(-baj)),
                        ((float(xi - xj), float(yi - yj)), (rw2, rh2), float(-bai)),
                    )
                    inter = float(cv2.contourArea(cv2.convexHull(pts.astype(np.float32)))) if (ret != cv2.INTERSECT_NONE and pts is not None and len(pts) >= 3) else 0.0
                    a1, a2 = rw1 * rh1, rw2 * rh2
                    iou = inter / max(a1 + a2 - inter, 1e-6) if inter > 0.0 else 0.0
                    iomin = inter / max(min(a1, a2), 1e-6) if inter > 0.0 else 0.0
                    rj = math.radians(baj)
                    uj = (xi - xj) * math.cos(rj) - (yi - yj) * math.sin(rj)
                    vj = (xi - xj) * math.sin(rj) + (yi - yj) * math.cos(rj)
                    ri = math.radians(bai)
                    ui = (xj - xi) * math.cos(ri) - (yj - yi) * math.sin(ri)
                    vi = (xj - xi) * math.sin(ri) + (yj - yi) * math.cos(ri)
                    ctr_in = (abs(uj) <= 0.5 * bwj and abs(vj) <= 0.5 * bhj) or (abs(ui) <= 0.5 * bwi and abs(vi) <= 0.5 * bhi)
                    if cross_sheet and (iou >= 0.10 or ctr_in):
                        dup = True
                        break
                    if ci == str(top_code[j]):
                        if iomin >= 0.35 or (ctr_in and iomin >= 0.20):
                            dup = True
                            break
                    elif iomin >= 0.55 or iou >= 0.35 or (ctr_in and iomin >= 0.40):
                        dup = True
                        break
                    continue
            if ci == str(top_code[j]) and math.hypot(xi - xj, yi - yj) <= 40.0:
                dup = True
                break
        if dup:
            out[ii] = 1.0
        else:
            kept.append(ii)
    return out


def _load_prints_and_scores(source: Source) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    if not source.prints_file.is_file():
        raise FileNotFoundError(f"missing {source.prints_file}: run `sfzmaps zonereader prints`")
    sf = source.labels_dir / "scores.npz"
    if not sf.is_file():
        raise FileNotFoundError(f"missing {sf}: run `sfzmaps zonereader codenet-score`")
    df = pd.read_parquet(source.prints_file)
    z = np.load(sf, allow_pickle=True)
    scores = {k: z[k] for k in z.files}
    return df, scores


def _print_lots_on_raster(df: pd.DataFrame, lots_: lots_mod.Lots | None) -> np.ndarray:
    """Resolve each print's own (sub-)lot index: when `lots_` is supplied and `df` has `(x, y)`, re-project
    world coordinates onto `lots_.grown` (preserving `-1` for unmapped prints); otherwise use `df['lab_lot']`."""
    base_under = df["lab_lot"].to_numpy(dtype=np.int64)
    if lots_ is None or "x" not in df.columns or "y" not in df.columns or len(df) == 0:
        return base_under
    xy = df[["x", "y"]].to_numpy(dtype=np.float64)
    fin = np.isfinite(xy).all(axis=1) & (base_under >= 0)
    out = np.full(len(df), -1, dtype=np.int64)
    if not fin.any():
        return out
    cr = np.floor(grid.to_grid(xy[fin])).astype(np.int64)
    c, r = cr[:, 0], cr[:, 1]
    gh, gw = lots_.grown.shape
    in_b = (r >= 0) & (r < gh) & (c >= 0) & (c < gw)
    fin_idx = np.flatnonzero(fin)
    out[fin_idx[in_b]] = lots_.grown[r[in_b], c[in_b]]
    return out


def _opposite_street_lots(
    df: pd.DataFrame,
    lots_: lots_mod.Lots,
    max_ft: float = FAR_SIDE_MAX_FT,
    own_lots: np.ndarray | None = None,
) -> np.ndarray:
    """For each print sitting in a street (`street == True`), find the nearest lot distinct from `own_lots`
    within `max_ft` feet on the parcel raster (`lots_.lot`); `-1` if none."""
    n = len(df)
    out = np.full(n, -1, dtype=np.int64)
    if n == 0 or "street" not in df.columns:
        return out
    on_st = np.flatnonzero(df["street"].to_numpy(dtype=bool))
    if not len(on_st):
        return out
    lot_r = lots_.lot
    gh, gw = lot_r.shape
    rad_px = int(np.ceil(max_ft / grid.FT_PER_PX))
    xy = df.iloc[on_st][["x", "y"]].to_numpy(dtype=np.float64)
    cr = grid.to_grid(xy)
    own_all = own_lots if own_lots is not None else df["lab_lot"].to_numpy(dtype=np.int64)
    own = own_all[on_st]

    parent = getattr(lots_, "parent", None)
    for k, idx in enumerate(on_st):
        if not (math.isfinite(float(cr[k, 0])) and math.isfinite(float(cr[k, 1]))):
            continue
        cx, cy = int(math.floor(float(cr[k, 0]))), int(math.floor(float(cr[k, 1])))
        r0, r1 = max(0, cy - rad_px), min(gh, cy + rad_px + 1)
        c0, c1 = max(0, cx - rad_px), min(gw, cx + rad_px + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        sub = lot_r[r0:r1, c0:c1]
        if parent is not None and own[k] >= 0 and own[k] < len(parent):
            # Exclude sibling sub-lots sharing the same parent parcel so street copies never jump an interior split wall
            own_p = int(parent[own[k]])
            cand = (sub >= 0) & (parent[np.maximum(sub, 0)] != own_p)
        else:
            cand = (sub >= 0) & (sub != own[k])
        if not cand.any():
            continue
        ys, xs = np.nonzero(cand)
        d2 = (ys + r0 - cy) ** 2 + (xs + c0 - cx) ** 2
        j = int(np.argmin(d2))
        if d2[j] <= rad_px * rad_px:
            out[idx] = int(sub[ys[j], xs[j]])
    return out


def readings(
    q: str,
    vocabulary=None,
    source: Source | None = None,
    series: str | None = None,
    *,
    lots_: lots_mod.Lots | None = None,
) -> Readings:
    """Build all CodeNet label readings (plus far-side street copies) for `series` (default `paths.SERIES`)."""
    del q  # CodeNet scores.npz is already strictly held-out per quarter!
    s = series or paths.SERIES
    src = source or assemble_source(series)
    df, sc = _load_prints_and_scores(src)
    n = len(df)
    if n == 0:
        e_i = np.empty(0, dtype=np.int64)
        e_f = np.empty(0, dtype=np.float64)
        return Readings(e_i, e_i, e_f, e_i, np.empty(0, dtype=bool), [], p_code=e_f, box_h_ft=e_f)

    under = _print_lots_on_raster(df, lots_)
    p_not = _dedup_p_not(df, sc, cutoff=MAX_P_NOT)
    p_not_ok = np.isfinite(p_not) & (p_not < MAX_P_NOT)
    p_code_all = np.where(p_not_ok, np.clip(1.0 - np.where(p_not_ok, p_not, 1.0), 0.0, 1.0), 0.0)
    box_h_all = df["box_h_ft"].to_numpy(dtype=np.float64) if "box_h_ft" in df.columns else np.full(n, np.nan, dtype=np.float64)
    if "top3_code" in sc and "top3_prob" in sc:
        cand_codes = sc["top3_code"].astype(str)
        cand_probs = sc["top3_prob"].astype(np.float64)
    else:
        cand_codes = sc["top_code"].astype(str)[:, None]
        cand_probs = sc["top_prob"].astype(np.float64)[:, None]

    vocab_set = set(vocabulary) if vocabulary is not None else None
    rows_lot: list[int] = []
    rows_code: list[str] = []
    rows_trust: list[float] = []
    rows_label: list[int] = []
    rows_pcode: list[float] = []
    rows_boxh: list[float] = []

    for i in range(n):
        if under[i] < 0 or not p_not_ok[i]:
            continue
        seen_c: set[str] = set()
        for r_k in range(cand_codes.shape[1]):
            pr = float(cand_probs[i, r_k])
            if not math.isfinite(pr):
                continue
            if r_k > 0 and pr < 0.03:
                continue
            c = canon_for_series(cand_codes[i, r_k], s)
            if not c or c in seen_c or is_overlay(c):
                continue
            if vocab_set is not None:
                if c not in vocab_set:
                    continue
            elif not is_valid_code(c, s):
                continue
            seen_c.add(c)
            rows_lot.append(int(under[i]))
            rows_code.append(c)
            rows_trust.append(float(np.clip(pr, TRUST_MIN, TRUST_MAX)))
            rows_label.append(i)
            rows_pcode.append(float(p_code_all[i]))
            rows_boxh.append(float(box_h_all[i]))

    if not rows_lot:
        e_i = np.empty(0, dtype=np.int64)
        e_f = np.empty(0, dtype=np.float64)
        return Readings(e_i, e_i, e_f, e_i, np.empty(0, dtype=bool), [], p_code=e_f, box_h_ft=e_f)

    names = sorted(set(rows_code))
    c2i = {c: idx for idx, c in enumerate(names)}
    code_idx = np.array([c2i[c] for c in rows_code], dtype=np.int64)
    trust = np.array(rows_trust, dtype=np.float64)
    lot = np.array(rows_lot, dtype=np.int64)
    label = np.array(rows_label, dtype=np.int64)
    p_code = np.array(rows_pcode, dtype=np.float64)
    box_h = np.array(rows_boxh, dtype=np.float64)
    far = np.zeros(len(rows_lot), dtype=bool)

    # Opposite-side copy for every street-printed label (no binary leader cliff: assemble.py continuously
    # splits only the print's remaining non-leader `stay_p` 50/50 across both facing lots).
    lots_ref = lots_ if lots_ is not None else lots_mod.load_lots(series)
    opp = _opposite_street_lots(df, lots_ref, own_lots=under)
    add_far = np.flatnonzero(opp[label] >= 0)
    if len(add_far):
        lot = np.r_[lot, opp[label[add_far]]]
        code_idx = np.r_[code_idx, code_idx[add_far]]
        trust = np.r_[trust, trust[add_far]]
        label = np.r_[label, label[add_far]]
        p_code = np.r_[p_code, p_code[add_far]]
        box_h = np.r_[box_h, box_h[add_far]]
        far = np.r_[far, np.ones(len(add_far), dtype=bool)]

    return Readings(lot=lot, code=code_idx, trust=trust, label=label, far=far, names=names, p_code=p_code, box_h_ft=box_h)


def arrow_options(
    q: str,
    source: Source | None = None,
    series: str | None = None,
    *,
    lots_: lots_mod.Lots | None = None,
) -> dict[int, list[tuple[int, float, bool]]]:
    """Leader-arrow placement options `{print_idx: [(target_lot_1, p_1, False), ..., (own_lot, stay_p, True)]}`
    directly from `ArrowNet` (`codenet/scores.npz`) mapped onto `lots_.grown`.
    Supports multi-arrow labels (emitting each distinct active target lot with its marginal probability);
    `assemble.py` caps each physical print's combined vote mass per region to `<= 1.0`."""
    del q
    s = series or paths.SERIES
    src = source or assemble_source(series)
    df, sc = _load_prints_and_scores(src)
    if len(df) == 0:
        return {}

    p_ldr = sc["p_leader"].astype(np.float64)
    aft = sc["arrow_ft"].astype(np.float64)
    if "arrow_tips_ft" in sc and "arrow_tips_p" in sc:
        tips_ft = sc["arrow_tips_ft"].astype(np.float64)
        tips_p = sc["arrow_tips_p"].astype(np.float64)
    else:
        tips_ft = aft[:, None, :]
        tips_p = p_ldr[:, None]
    lots_ref = lots_ if lots_ is not None else lots_mod.load_lots(series)
    under = _print_lots_on_raster(df, lots_)
    xy = df[["x", "y"]].to_numpy(dtype=np.float64)
    p_not = _dedup_p_not(df, sc, cutoff=MAX_P_NOT)
    tips_clean = np.where(np.isfinite(tips_p), tips_p, -1.0)
    cand = np.flatnonzero((tips_clean.max(axis=1) >= MIN_ARROW_PROB) & np.isfinite(p_not) & (p_not < MAX_P_NOT) & (under >= 0))
    if not len(cand):
        return {}

    grown = lots_ref.grown
    gh, gw = grown.shape

    opts: dict[int, list[tuple[int, float, bool]]] = {}
    for idx in cand:
        own = int(under[idx])
        by_lot: dict[int, float] = {}
        own_hit_p = 0.0
        primary_k = int(np.argmax(tips_clean[idx]))
        for k in range(tips_p.shape[1]):
            pk = float(tips_clean[idx, k])
            if pk < MIN_ARROW_PROB:
                continue
            dx, dy = float(tips_ft[idx, k, 0]), float(tips_ft[idx, k, 1])
            if not (np.isfinite(dx) and np.isfinite(dy)):
                continue
            cr = grid.to_grid(np.array([[xy[idx, 0] + dx, xy[idx, 1] + dy]]))[0]
            c, r = int(math.floor(float(cr[0]))), int(math.floor(float(cr[1])))
            if not (0 <= r < gh and 0 <= c < gw):
                continue
            t_lot = int(grown[r, c])
            if t_lot < 0:
                continue
            p_cl = float(np.clip(pk, MIN_ARROW_PROB, TRUST_MAX))
            if t_lot == own:
                if k == primary_k:
                    own_hit_p = max(own_hit_p, p_cl)
                continue
            if p_cl > by_lot.get(t_lot, 0.0):
                by_lot[t_lot] = p_cl
        if not by_lot:
            continue
        p_any_out = 1.0 - math.prod(1.0 - p for p in by_lot.values())
        stay_p = max(1.0 - p_any_out, own_hit_p)
        opts[int(idx)] = [(tl, pl, False) for tl, pl in by_lot.items()] + [(own, stay_p, True)]
    return opts


def top_readings(q: str, source: Source, series: str | None = None) -> list[tuple[int, int, str]]:
    """`(print_idx, lab_lot, canonical_code)` for every print in `source` passing CodeNet's non-code filter."""
    del q
    s = series or paths.SERIES
    df, sc = _load_prints_and_scores(source)
    if len(df) == 0:
        return []
    under = df["lab_lot"].to_numpy(dtype=np.int64)
    raw_codes = sc["top_code"].astype(str)
    keep_p = keep_print_mask(df, sc, s)
    out: list[tuple[int, int, str]] = []
    for i in range(len(df)):
        if under[i] < 0 or not keep_p[i]:
            continue
        c = canon_for_series(raw_codes[i], s)
        if c and not is_overlay(c):
            out.append((i, int(under[i]), c))
    return out
