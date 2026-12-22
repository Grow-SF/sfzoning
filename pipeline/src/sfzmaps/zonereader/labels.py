"""Printed zoning/height label readings and leader-arrow placements directly from `CodeNet` (`CodeReader` + `ArrowNet`).

Replaces the legacy `trust`, `streetside`, `lotsize`, `strokes`, `placement`, `transfer`, and `labels_stage` modules:
  - Code identity and non-code rejection come from `codenet/scores.npz` (`top_code`, `top_prob`, `p_not`).
  - Leader-arrow target placement (`options`) comes directly from `ArrowNet` (`p_leader`, `arrow_ft`) mapped onto
    the parcel raster (`lots_.grown`).
  - Street-printed non-leader labels speak for both the nearest lot (`lab_lot`) and the opposite lot across the
    street (within `FAR_SIDE_MAX_FT = 75 ft`) at `trust * FAR_SIDE_WEIGHT`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from sfzmaps.zonereader import codes, grid, lots as lots_mod, paths, runs
from sfzmaps.zonereader.codes import canon_for_series, is_overlay, is_valid_code

NON_CODE_CUTOFF = 0.35
MIN_TOP_PROB = 0.52             # calibrated for CTC_SOFTMAX_TEMP=1.6 (drops low-conf noise while keeping real codes)
MIN_SINGLE_CHAR_PROB = 0.78     # stricter floor for 1-char codes (`P`, `S`, `C`) so corners/initials never hallucinate `P`
MIN_SINGLE_CHAR_VERIFY = 0.65   # stricter CodeVerifyNet floor for 1-char codes when `verify_score` is present
LEADER_PROB_MIN = 0.75
FAR_SIDE_MAX_FT = 75.0
FAR_SIDE_WEIGHT = 0.75
TRUST_MIN = 0.03
TRUST_MAX = 0.96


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
    """Boolean mask of prints passing non-code rejection, confidence floor, and 1-char hallucination guard."""
    s = series or paths.SERIES
    p_not = sc["p_not"].astype(np.float64)
    top_p = sc["top_prob"].astype(np.float64)
    top_c = sc["top_code"].astype(str)
    vs = df["verify_score"].to_numpy(dtype=np.float64) if "verify_score" in df.columns else np.ones(len(df), dtype=np.float64)
    keep = (p_not < NON_CODE_CUTOFF) & (top_p >= MIN_TOP_PROB)
    for i in np.flatnonzero(keep):
        c = canon_for_series(top_c[i], s)
        if len(c) == 1 and (not (top_p[i] >= MIN_SINGLE_CHAR_PROB) or not (vs[i] >= MIN_SINGLE_CHAR_VERIFY)):
            keep[i] = False
    return keep


@dataclass
class Readings:
    lot: np.ndarray        # lot index a reading speaks for
    code: np.ndarray       # index into names
    trust: np.ndarray      # CodeReader probability in (0, 1)
    label: np.ndarray      # prints.parquet row index
    far: np.ndarray        # True for a street label's opposite-side copy
    names: list[str]       # canonical code names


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


def _opposite_street_lots(df: pd.DataFrame, lots_: lots_mod.Lots, max_ft: float = FAR_SIDE_MAX_FT) -> np.ndarray:
    """For each print sitting in a street (`street == True`), find the nearest lot distinct from `lab_lot`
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
    own = df.iloc[on_st]["lab_lot"].to_numpy(dtype=np.int64)

    for k, idx in enumerate(on_st):
        cx, cy = int(round(cr[k, 0])), int(round(cr[k, 1]))
        r0, r1 = max(0, cy - rad_px), min(gh, cy + rad_px + 1)
        c0, c1 = max(0, cx - rad_px), min(gw, cx + rad_px + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        sub = lot_r[r0:r1, c0:c1]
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
) -> Readings:
    """Build all CodeNet label readings (plus far-side street copies) for `series` (default `paths.SERIES`)."""
    del q  # CodeNet scores.npz is already strictly held-out per quarter!
    s = series or paths.SERIES
    src = source or assemble_source(series)
    df, sc = _load_prints_and_scores(src)
    n = len(df)
    if n == 0:
        e_i = np.empty(0, dtype=np.int64)
        return Readings(e_i, e_i, np.empty(0, dtype=np.float64), e_i, np.empty(0, dtype=bool), [])

    under = df["lab_lot"].to_numpy(dtype=np.int64)
    p_ldr = sc["p_leader"].astype(np.float64)
    keep_p = keep_print_mask(df, sc, s)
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

    for i in range(n):
        if under[i] < 0 or not keep_p[i]:
            continue
        seen_c: set[str] = set()
        for r_k in range(cand_codes.shape[1]):
            pr = float(cand_probs[i, r_k])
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

    if not rows_lot:
        e_i = np.empty(0, dtype=np.int64)
        return Readings(e_i, e_i, np.empty(0, dtype=np.float64), e_i, np.empty(0, dtype=bool), [])

    names = sorted(set(rows_code))
    c2i = {c: idx for idx, c in enumerate(names)}
    code_idx = np.array([c2i[c] for c in rows_code], dtype=np.int64)
    trust = np.array(rows_trust, dtype=np.float64)
    lot = np.array(rows_lot, dtype=np.int64)
    label = np.array(rows_label, dtype=np.int64)
    far = np.zeros(len(rows_lot), dtype=bool)

    # Opposite-side copy for street-printed labels without a leader arrow
    lots_ = lots_mod.load_lots(series)
    opp = _opposite_street_lots(df, lots_)
    add_far = np.flatnonzero((opp[label] >= 0) & (p_ldr[label] < LEADER_PROB_MIN))
    if len(add_far):
        lot = np.r_[lot, opp[label[add_far]]]
        code_idx = np.r_[code_idx, code_idx[add_far]]
        trust = np.r_[trust, np.clip(trust[add_far] * FAR_SIDE_WEIGHT, 0.03, 0.995)]
        label = np.r_[label, label[add_far]]
        far = np.r_[far, np.ones(len(add_far), dtype=bool)]

    return Readings(lot=lot, code=code_idx, trust=trust, label=label, far=far, names=names)


def arrow_options(
    q: str,
    source: Source | None = None,
    series: str | None = None,
) -> dict[int, list[tuple[int, float, bool]]]:
    """Leader-arrow placement options `{print_idx: [(target_lot, p_leader, False), (own_lot, 1-p_leader, True)]}`
    directly from `ArrowNet` (`codenet/scores.npz`) mapped onto `lots_.grown`."""
    del q
    s = series or paths.SERIES
    src = source or assemble_source(series)
    df, sc = _load_prints_and_scores(src)
    if len(df) == 0:
        return {}

    p_ldr = sc["p_leader"].astype(np.float64)
    aft = sc["arrow_ft"].astype(np.float64)
    under = df["lab_lot"].to_numpy(dtype=np.int64)
    xy = df[["x", "y"]].to_numpy(dtype=np.float64)
    keep_p = keep_print_mask(df, sc, s)

    cand = np.flatnonzero(
        (p_ldr >= LEADER_PROB_MIN) & keep_p
        & (under >= 0) & np.all(np.isfinite(aft), axis=1)
    )
    if not len(cand):
        return {}

    lots_ = lots_mod.load_lots(series)
    grown = lots_.grown
    gh, gw = grown.shape
    tgt_xy = xy[cand] + aft[cand]
    cr = grid.to_grid(tgt_xy)
    ci = np.rint(cr[:, 0]).astype(np.int64)
    ri = np.rint(cr[:, 1]).astype(np.int64)

    opts: dict[int, list[tuple[int, float, bool]]] = {}
    for k, idx in enumerate(cand):
        r, c = int(ri[k]), int(ci[k])
        if not (0 <= r < gh and 0 <= c < gw):
            continue
        t_lot = int(grown[r, c])
        own = int(under[idx])
        if t_lot < 0 or t_lot == own:
            continue
        p = float(np.clip(p_ldr[idx], LEADER_PROB_MIN, 0.99))
        opts[int(idx)] = [(t_lot, p, False), (own, 1.0 - p, True)]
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
