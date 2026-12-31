"""Benchmark the zone reader against owner-verified ground truth (1921, 1960) and the April 2000 zoning table.

Ground-truth answer sets in git (`pipeline/inputs/`):
  - `code-check-1921` (400 cases: 240 stratified random + 160 disagreements),
    `code-check-1921-likely` (203 cases), `code-check-1921-lowconf` (68 cases)
  - `code-check-1960-lots` (299 cases: 75 random + 225 disagreements with inclusion probabilities `pi`)
  - `zoning-2000/april2000.geojson.gz` + `table-corrections.csv` (for 2000-digital-zoning and 1996-2000-zoning)

Block bootstrap intervals resample whole city blocks (2,000 resamples, fixed seed 0) so lots sharing a block share
their sampling variance.  $0, deterministic, no API calls.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from sfzmaps import config
from sfzmaps.zonereader import codes, paths, runs, table

CHECKS_PREFIX = "code-check-"
PAGES_1921 = ("1921", "1921-likely", "1921-lowconf")
PAGE_1960 = "1960-lots"
DROPPED_ANSWERS = frozenset({"canttell", "unsure"})
UNZONED_1921 = "2R"
N_BOOT = 2000
SEED = 0


def _load_cases(page_dir: Path) -> dict[str, dict]:
    cases: dict[str, dict] = {}
    for name in ("cases.json", "cases-retired.json"):
        f = page_dir / name
        if f.is_file():
            for c in json.loads(f.read_text())["cases"]:
                cases.setdefault(c["id"], c)
    return cases


def load_1921_answers(inputs_dir: Path | None = None) -> pd.DataFrame:
    """Owner answers across the three 1921 check pages.

    Columns: `page`, `case`, `stratum`, `blklot`, `blklots`, `block`, `truth` (canonicalized via `codes.canon`).
    `attrs["dropped"]` counts skipped `canttell` / `unsure` answers.
    """
    root = Path(inputs_dir) if inputs_dir is not None else config.INPUTS_DIR
    rows: list[dict] = []
    dropped = 0
    for page in PAGES_1921:
        d = root / f"{CHECKS_PREFIX}{page}"
        ad = d / "answers"
        if not ad.is_dir():
            continue
        cases = _load_cases(d)
        for f in sorted(ad.glob("*.json")):
            a = json.loads(f.read_text())
            a = a.get("data", a)
            ans = a["answer"]
            if ans in DROPPED_ANSWERS:
                dropped += 1
                continue
            case = cases[a["case"]]
            if ans == "ok":
                truth = case["code"]
            elif ans == "fix":
                truth = a["code"]
            elif ans == "unzoned":
                truth = UNZONED_1921
            else:
                raise ValueError(f"{f}: unknown answer {ans!r}")
            blklots = tuple(str(b) for b in (case.get("blklots") or [case["blklot"]]))
            rows.append({
                "page": page,
                "case": a["case"],
                "stratum": str(case.get("stratum", "all")),
                "blklot": str(case["blklot"]),
                "blklots": blklots,
                "block": str(case["block"]),
                "truth": codes.canon_for_series(truth, "1921"),
            })
    out = pd.DataFrame(rows, columns=["page", "case", "stratum", "blklot", "blklots", "block", "truth"])
    out.attrs["dropped"] = dropped
    return out


def load_1960_answers(inputs_dir: Path | None = None) -> pd.DataFrame:
    """Owner answers from `code-check-1960-lots`.

    Columns: `case`, `stratum`, `blklot`, `blklots`, `block`, `pi`, `truth` (canonicalized for 1960).
    """
    root = Path(inputs_dir) if inputs_dir is not None else config.INPUTS_DIR
    d = root / f"{CHECKS_PREFIX}{PAGE_1960}"
    ad = d / "answers"
    rows: list[dict] = []
    dropped = 0
    if ad.is_dir():
        cases = _load_cases(d)
        for f in sorted(ad.glob("*.json")):
            a = json.loads(f.read_text())
            a = a.get("data", a)
            if a["answer"] in DROPPED_ANSWERS or not a.get("code"):
                dropped += 1
                continue
            case = cases[a["case"]]
            b = str(case["blklot"])
            rows.append({
                "case": a["case"],
                "stratum": str(case.get("stratum", "all")),
                "blklot": b,
                "blklots": (b,),
                "block": str(case["block"]),
                "pi": float(case.get("pi", 1.0)),
                "truth": codes.canon_for_series(a["code"], "1960"),
            })
    out = pd.DataFrame(rows, columns=["case", "stratum", "blklot", "blklots", "block", "pi", "truth"])
    out.attrs["dropped"] = dropped
    return out


def block_bootstrap_ci(
    hits: np.ndarray,
    blocks: np.ndarray,
    weights: np.ndarray | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float]:
    """95% percentile CI by resampling whole city blocks with replacement."""
    n = len(hits)
    if n == 0:
        return (0.0, 0.0)
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    hits_f = np.asarray(hits, dtype=float)
    uniq, inv = np.unique(blocks, return_inverse=True)
    n_blocks = len(uniq)
    block_w = np.bincount(inv, weights=w, minlength=n_blocks)
    block_hw = np.bincount(inv, weights=hits_f * w, minlength=n_blocks)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    num = block_hw[draw].sum(axis=1)
    den = block_w[draw].sum(axis=1)
    est = np.where(den > 0, num / den, 0.0)
    lo, hi = np.quantile(est, [0.025, 0.975])
    return (round(float(lo), 4), round(float(hi), 4))


def score_answers(
    answers: pd.DataFrame,
    predictions: dict[str, str],
    *,
    weighted: bool = False,
    series: str | None = None,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Score a `blklot -> code` mapping against an answers DataFrame with block-bootstrap 95% CI."""
    canon_fn = (lambda c: codes.canon_for_series(c, series)) if series else codes.canon
    hits_list: list[bool] = []
    blocks_list: list[str] = []
    weights_list: list[float] = []
    unmatched = 0
    for _, row in answers.iterrows():
        vals = [canon_fn(predictions[b]) for b in row["blklots"] if b in predictions and predictions[b]]
        if not vals:
            unmatched += 1
            continue
        pred = Counter(vals).most_common(1)[0][0]
        hits_list.append(pred == row["truth"])
        blocks_list.append(str(row["block"]))
        weights_list.append(1.0 / float(row["pi"]) if weighted and "pi" in row else 1.0)
    n = len(hits_list)
    hits_arr = np.asarray(hits_list, dtype=bool)
    blocks_arr = np.asarray(blocks_list, dtype=object)
    w_arr = np.asarray(weights_list, dtype=float)
    acc = float(hits_arr.mean()) if n else 0.0
    w_acc = float((hits_arr * w_arr).sum() / w_arr.sum()) if n and w_arr.sum() > 0 else 0.0
    ci = block_bootstrap_ci(hits_arr, blocks_arr, w_arr if weighted else None, n_boot=n_boot, seed=seed)
    out = {
        "right": int(hits_arr.sum()),
        "n": n,
        "unmatched": unmatched,
        "accuracy": round(acc, 4),
        "block_boot95": list(ci),
    }
    if weighted:
        out["weighted_accuracy"] = round(w_acc, 4)
    return out


def _table_path(series: str, base: Path) -> Path:
    p = base / "lots" / "table.parquet"
    if p.is_file() or not paths.is_pattern(series):
        return p
    return paths.zonereader_dir(paths.SERIES_2000) / "lots" / "table.parquet"


def load_run_predictions(series: str, run: str = runs.FINAL_RUN, root: Path | None = None) -> dict[str, str]:
    """Load `blklot -> code` from a zone-reader run (`<root>/lots/table.parquet` + `<root>/assemble/runs/<run>.npz`)."""
    base = Path(root) if root is not None else paths.zonereader_dir(series)
    table_df = pd.read_parquet(_table_path(series, base), columns=["blklot"])
    r = np.load(base / "assemble" / "runs" / f"{run}.npz", allow_pickle=True)
    names = [str(x) for x in r["names"]]
    pred = r["base_pred"] if "base_pred" in r.files else r["pred"]
    return {
        str(b): ("UNKNOWN" if names[int(i)] == "UNKNOWN" else codes.canon_for_series(names[int(i)], series))
        for b, i in zip(table_df["blklot"].astype(str), pred)
        if int(i) >= 0 and names[int(i)]
    }


def score_split_parcels(series: str, run: str = runs.FINAL_RUN, root: Path | None = None) -> dict | None:
    """Evaluate wall-split sub-parcel recovery on the 354 split-zoned April 2000 parcels (`'/'` in `zoning`)."""
    if paths.is_height(series) or paths.is_pattern(series):
        return None
    base = Path(root) if root is not None else paths.zonereader_dir(series)
    run_p = base / "assemble" / "runs" / f"{run}.npz"
    if not run_p.is_file():
        return None
    r = np.load(run_p, allow_pickle=True)
    if "parent_lot" not in r.files:
        return None
    names = [str(x) for x in r["names"]]
    pred = r["pred"]
    parent = r["parent_lot"].astype(np.int32)

    lots_dir = paths.zonereader_dir(paths.SERIES_2000) / "lots"
    if not (lots_dir / "table.parquet").is_file():
        return None
    t2000 = pd.read_parquet(lots_dir / "table.parquet", columns=["blklot", "zoning"])
    tidied = t2000["zoning"].fillna("").astype(str).map(codes.tidy)
    split_mask = tidied.str.contains("/", regex=False).to_numpy()
    split_parents_gt = set(np.flatnonzero(split_mask).tolist())
    if not split_parents_gt:
        return None

    # Group predicted sub-parcel codes per parent lot
    by_parent: dict[int, set[str]] = {}
    cnt_by_parent = np.bincount(parent, minlength=len(t2000))
    for p_id, idx in zip(parent.tolist(), pred.tolist()):
        c = names[int(idx)]
        if c and c != "UNKNOWN":
            by_parent.setdefault(p_id, set()).add(codes.canon_for_series(c, series))

    total_gt = 0
    geo_split_gt = 0
    multi_code_gt = 0
    exact_set_match = 0
    any_part_hit = 0
    for p_id in split_parents_gt:
        parts = {codes.canon_for_series(p.strip(), series) for p in str(tidied.iloc[p_id]).split("/") if p.strip()}
        parts.discard("")
        if not parts:
            continue
        total_gt += 1
        got = by_parent.get(p_id, set())
        if cnt_by_parent[p_id] >= 2:
            geo_split_gt += 1
        if len(got) >= 2:
            multi_code_gt += 1
        if got == parts:
            exact_set_match += 1
        if got & parts:
            any_part_hit += 1

    return {
        "april2000_split_lots": total_gt,
        "total_geo_split_parents": int((cnt_by_parent >= 2).sum()),
        "gt_geo_split": geo_split_gt,
        "gt_geo_split_recall": round(geo_split_gt / total_gt, 4),
        "gt_multi_code": multi_code_gt,
        "gt_exact_set_match": exact_set_match,
        "gt_exact_set_accuracy": round(exact_set_match / total_gt, 4),
        "gt_any_part_hit": any_part_hit,
    }


def load_published_predictions(series: str) -> dict[str, str]:
    """Load `blklot -> primary code` from `data/out/<series>/districts/parcels.fgb` (split lots store
    pipe-joined codes largest-share-first, e.g. `C-2|R-4`, matching DataSF)."""
    f = config.OUT_DIR / series / "districts" / "parcels.fgb"
    gdf = gpd.read_file(f, ignore_geometry=True)
    return {
        str(b): codes.canon_for_series(str(c).split("|", 1)[0], series)
        for b, c in zip(gdf["blklot"].astype(str), gdf["code"])
        if pd.notna(c) and str(c)
    }


def _score_direct_prints(series: str, truth: dict[str, str]) -> dict | None:
    """Directly score on-parcel (non-street) `prints.parquet` + `codenet/scores.npz` against `truth`
    (`blklot -> canonical code`) with ZERO MRF / solver involvement."""
    from sfzmaps.zonereader import labels

    base = paths.zonereader_dir(series)
    pf = base / "prints" / "prints.parquet"
    sf = base / "codenet" / "scores.npz"
    tf = base / "lots" / "table.parquet"
    if not (pf.is_file() and sf.is_file() and tf.is_file()):
        return None
    df = pd.read_parquet(pf)
    z = np.load(sf, allow_pickle=True)
    sc = {k: z[k] for k in z.files}
    blklots = pd.read_parquet(tf, columns=["blklot"])["blklot"].astype(str).to_numpy()
    top_c = sc["top_code"].astype(str)
    under = df["lab_lot"].to_numpy(dtype=np.int64)
    street = df["street"].to_numpy(dtype=bool) if "street" in df.columns else np.zeros(len(df), dtype=bool)
    keep = labels.keep_print_mask(df, sc, series) & (~street) & (under >= 0) & (under < len(blklots))
    exact = part_ok = total = 0
    for i in np.flatnonzero(keep):
        gt = truth.get(str(blklots[int(under[i])]))
        if not gt:
            continue
        pr = codes.canon_for_series(top_c[i], series)
        total += 1
        if pr == gt:
            exact += 1
            part_ok += 1
        elif "/" in gt and pr in gt.split("/"):
            part_ok += 1
    out = {"exact": exact, "n": total, "accuracy": round(exact / total, 4) if total else 0.0}
    if paths.is_height(series):
        out["slash_part_ok"] = round(part_ok / total, 4) if total else 0.0
    return out


def _score_table_truth(truth: dict[str, str], preds: dict[str, str], *, majority_code: str | None = None) -> dict:
    """Score `preds` (`blklot -> canonical code` or `'UNKNOWN'`) against April 2000 table `truth`."""
    total = sum(1 for b in truth if b in preds)
    unmatched = len(truth) - total
    unknown = sum(1 for b in truth if b in preds and preds[b] == "UNKNOWN")
    assigned = total - unknown
    assigned_wrong = sum(1 for b, tr in truth.items() if b in preds and preds[b] != "UNKNOWN" and preds[b] != tr)
    wrong = assigned_wrong + unknown
    out = {
        "wrong": wrong,
        "unknown": unknown,
        "n": total,
        "unmatched": unmatched,
        "accuracy": round(1.0 - wrong / total, 4) if total else 0.0,
        "assigned_precision": round(1.0 - assigned_wrong / assigned, 4) if assigned else 0.0,
    }
    if majority_code is not None:
        nm_total = sum(1 for b, tr in truth.items() if b in preds and tr != majority_code)
        nm_unk = sum(1 for b, tr in truth.items() if b in preds and tr != majority_code and preds[b] == "UNKNOWN")
        nm_asgn = nm_total - nm_unk
        nm_asgn_wrong = sum(
            1 for b, tr in truth.items()
            if b in preds and tr != majority_code and preds[b] != "UNKNOWN" and preds[b] != tr
        )
        nm_flood = sum(1 for b, tr in truth.items() if b in preds and tr != majority_code and preds[b] == majority_code)
        nm_wrong = nm_asgn_wrong + nm_unk
        out[f"non_{majority_code}_n"] = nm_total
        out[f"non_{majority_code}_wrong"] = nm_wrong
        out[f"non_{majority_code}_unknown"] = nm_unk
        out[f"non_{majority_code}_flooded_{majority_code}"] = nm_flood
        out[f"non_{majority_code}_accuracy"] = round(1.0 - nm_wrong / nm_total, 4) if nm_total else 0.0
        out[f"non_{majority_code}_assigned_precision"] = round(1.0 - nm_asgn_wrong / nm_asgn, 4) if nm_asgn else 0.0
    return out


def benchmark_series(series: str, run: str = runs.FINAL_RUN, *, include_published: bool = True) -> dict:
    """Run the standard ground-truth benchmark for `series` (`1921`, `1960`, `1996-2000-zoning`, `2000-digital-zoning`).

    If the series' zone-reader run has not been built yet, `result["zonereader"]` is `None` while `published` (if
    present) is still scored."""
    base = paths.zonereader_dir(series)
    has_run = _table_path(series, base).is_file() and (base / "assemble" / "runs" / f"{run}.npz").is_file()
    preds = load_run_predictions(series, run) if has_run else None
    result: dict = {"series": series, "run": run, "zonereader": {} if preds is not None else None}
    pub = load_published_predictions(series) if include_published and (config.OUT_DIR / series / "districts" / "parcels.fgb").is_file() else None

    if series == "1921":
        ans = load_1921_answers()
        subsets = [
            ("random", ans[(ans["page"] == "1921") & (ans["stratum"] == "random")]),
            ("disagree", ans[(ans["page"] == "1921") & (ans["stratum"] == "disagree")]),
            ("likely", ans[ans["page"] == "1921-likely"]),
            ("lowconf", ans[ans["page"] == "1921-lowconf"]),
        ]
        for label, df in subsets:
            if preds is not None:
                result["zonereader"][label] = score_answers(df, preds, series="1921")
            if pub is not None:
                result.setdefault("published", {})[label] = score_answers(df, pub, series="1921")
        return result

    if series == "1960":
        ans = load_1960_answers()
        for label, weighted in (("random", False), ("disagree", True)):
            df = ans[ans["stratum"] == label]
            if preds is not None:
                result["zonereader"][label] = score_answers(df, preds, weighted=weighted, series="1960")
            if pub is not None:
                result.setdefault("published", {})[label] = score_answers(df, pub, weighted=weighted, series="1960")
        return result

    if series in paths.TABLE_SCORED_SERIES:
        is_h = paths.is_height(series)
        ref_series = paths.SERIES_2000_HEIGHT if is_h else paths.SERIES_2000
        lots_dir = paths.zonereader_dir(ref_series) / "lots"
        if not (lots_dir / "table.parquet").is_file():
            lots_dir = paths.zonereader_dir(paths.SERIES_2000) / "lots"
        t2000 = pd.read_parquet(lots_dir / "table.parquet")
        if is_h and "height_lim" not in t2000.columns:
            raw_t = table.load_table()[["blklot", "height_lim"]]
            t2000 = t2000.merge(raw_t, on="blklot", how="left")
        corrected = table.corrected_codes(t2000, force_table=True, series=series)
        scored = np.asarray(np.load(lots_dir / "lots.npz")["scored"], dtype=bool)
        # For height series falling back to 2000 zoning lots.npz, score every mapped lot with a known height_lim
        if is_h and not scored.any():
            scored = np.ones(len(t2000), dtype=bool)
        truth = {
            str(b): codes.canon_for_series(str(c), series)
            for b, c, ok in zip(t2000["blklot"].astype(str), corrected, scored)
            if ok and str(c)
        }
        maj = "40-X" if is_h else None
        if preds is not None:
            result["zonereader"]["april2000_table"] = _score_table_truth(truth, preds, majority_code=maj)
            sp = score_split_parcels(series, run)
            if sp is not None:
                result["zonereader"]["april2000_split_parcels"] = sp
            dp = _score_direct_prints(series, truth)
            if dp is not None:
                result["zonereader"]["direct_prints"] = dp
        if pub is not None:
            result.setdefault("published", {})["april2000_table"] = _score_table_truth(truth, pub, majority_code=maj)
        return result

    raise ValueError(f"no ground-truth benchmark defined for series {series!r}")
