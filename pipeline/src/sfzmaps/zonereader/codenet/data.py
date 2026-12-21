"""Canonical north-up two-scale crop extraction (`close=2.5 ft/px`, `wide=5.0 ft/px`) and 100% human-verified
ground-truth dataset loader for `CodeReader` (CTC) and `ArrowNet`.

ZERO LLM reads (`Terra`/`Sol`/`third`) are ever used for training labels!  All supervision comes strictly from
committed human answers under `pipeline/inputs/`:
  1. `inputs/hand-labels-training/code_crops.csv`     (multi-era early zoning + height codes + not_a_code)
  2. `inputs/hand-labels-training/leader_arrows.csv`  (multi-era leader arrows + none + not_a_code)
  3. `inputs/code-check-2000/codecheck_answers.json`  (2000 verified zoning codes + nolabel)
  4. `inputs/code-check-2000/labeler_answers.json`    (2000 verified leader arrows + none + nolabel)
  5. `inputs/hand-labels-2000/label_fixes.csv`        (2000 verified arrow vectors + code fixes + not_a_code)
"""
from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sfzmaps import config
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import codes, grid, page as page_mod, paths, runs
from sfzmaps.zonereader.codenet.model import CLOSE_FT_PER_PX, RAW_SIZE, WIDE_FT_PER_PX, encode_text

log = logging.getLogger(__name__)

TRAIN_LABELS_DIR = config.INPUTS_DIR / "hand-labels-training"
CODECHECK_2000_DIR = config.INPUTS_DIR / "code-check-2000"


def load_ink_and_transform(series: str, sheet: str) -> tuple[np.ndarray, np.ndarray, SheetTransform]:
    """Return `(ink_u8 [0=paper, 255=ink], keep_mask, SheetTransform)` normalized per sheet so 1-bit and 8-bit scans
    share identical dynamic range."""
    img = page_mod.load_page(sheet, series=series)
    crop = page_mod.load_crop(sheet, shape=img.shape, series=series)
    vals = img[crop]
    p01, p90 = np.percentile(vals, [1, 90])
    denom = max(float(p90 - p01), 40.0)
    ink = np.clip((float(p90) - img.astype(np.float32)) / denom, 0.0, 1.0)
    ink[~crop] = 0.0
    ink_u8 = np.rint(ink * 255.0).astype(np.uint8)
    folder = config.DATA_DIR / "warp" / series / sheet
    tr = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
    return ink_u8, crop, tr


def extract_dual_crop(
    ink_u8: np.ndarray,
    tr: SheetTransform,
    wx: float,
    wy: float,
    size: int = RAW_SIZE,
) -> np.ndarray:
    """Extract north-up `(2, size, size)` uint8 crop `[close(2.5 ft/px), wide(5.0 ft/px)]` centered at `(wx, wy)`."""
    h, w = ink_u8.shape
    out = np.zeros((2, size, size), dtype=np.uint8)
    dst_pts = np.array([[0.0, 0.0], [size - 1.0, 0.0], [0.0, size - 1.0]], dtype=np.float32)

    for ch, scale_ft in enumerate((CLOSE_FT_PER_PX, WIDE_FT_PER_PX)):
        half = (size - 1) * 0.5 * scale_ft
        world_pts = np.array([
            [wx - half, wy + half],
            [wx + half, wy + half],
            [wx - half, wy - half],
            [wx + half, wy - half],
        ], dtype=np.float64)
        px_pts = np.asarray(tr.to_pixel(world_pts), dtype=np.float64)
        if not np.all(np.isfinite(px_pts)):
            continue
        x0 = max(0, int(np.floor(px_pts[:, 0].min())) - 4)
        y0 = max(0, int(np.floor(px_pts[:, 1].min())) - 4)
        x1 = min(w, int(np.ceil(px_pts[:, 0].max())) + 5)
        y1 = min(h, int(np.ceil(px_pts[:, 1].max())) + 5)
        if x1 <= x0 or y1 <= y0:
            continue
        sub = ink_u8[y0:y1, x0:x1]
        src_pts = (px_pts[:3] - np.array([x0, y0], dtype=np.float64)).astype(np.float32)
        M = cv2.getAffineTransform(src_pts, dst_pts)
        out[ch] = cv2.warpAffine(sub, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out


def _sheet_name_2000(sid: str) -> str:
    s = str(sid).strip()
    return s if s.startswith(paths.SERIES_2000) else f"{paths.SERIES_2000}-{s}"


def build_human_dataset(inputs_dir: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Collect 100% human-labeled crops across all line zoning & height maps for CTC `CodeReader` and `ArrowNet`.

    Returns `(meta, crops)` where `crops` is `(N, 2, RAW_SIZE, RAW_SIZE)` uint8 and `meta` has columns:
      `series, sheet, wx, wy, quarter, is_height, is_code (-1/0/1), code, rot_deg, has_leader (-1/0/1), dx_ft, dy_ft, source`.
    Deduplicates overlapping `(series, sheet, ~20 ft)` annotations across sources while merging code + arrow labels.
    """
    t0 = time.perf_counter()
    in_root = Path(inputs_dir or config.INPUTS_DIR)
    train_dir = in_root / "hand-labels-training"
    cc_dir = in_root / "code-check-2000"
    lf_path = in_root / "hand-labels-2000" / "label_fixes.csv"

    sheet_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, SheetTransform]] = {}

    def get_sheet(series: str, sheet: str):
        key = (series, sheet)
        if key not in sheet_cache:
            sheet_cache[key] = load_ink_and_transform(series, sheet)
        return sheet_cache[key]

    # Collect raw human annotations grouped by `(series, sheet)` so we can deduplicate nearby points cleanly.
    raw_items: list[dict] = []

    # 1. `inputs/hand-labels-training/code_crops.csv` (multi-era early zoning + height)
    cc_csv = train_dir / "code_crops.csv"
    if cc_csv.is_file():
        for r in csv.DictReader(cc_csv.open(newline="")):
            st = str(r.get("status", "")).strip()
            if st not in ("ok", "not_a_code"):
                continue
            series, sheet = str(r["series"]), str(r["sheet"])
            wx, wy = float(r["wx"]), float(r["wy"])
            is_h = str(r.get("is_height", "0")) == "1" or series in paths.HEIGHT_SERIES
            if st == "not_a_code":
                raw_items.append({
                    "series": series, "sheet": sheet, "wx": wx, "wy": wy, "is_height": is_h,
                    "is_code": 0, "code": "", "rot_deg": int(float(r.get("rot_deg") or 0)),
                    "has_leader": 0, "dx_ft": np.nan, "dy_ft": np.nan, "source": "human_codes_neg", "prio": 3,
                })
            else:
                code = codes.canon_for_series(str(r.get("code", "")), series)
                # Drop index-sheet tags (`5H`, `7H`) and non-code overlays (`S.U.D.`) from CodeReader positives.
                if code and not codes.is_overlay(code) and code not in ("5H", "7H", "40'") and encode_text(code):
                    is_h_item = is_h or bool(codes._HEIGHT_CODE.fullmatch(code))
                    raw_items.append({
                        "series": series, "sheet": sheet, "wx": wx, "wy": wy, "is_height": is_h_item,
                        "is_code": 1, "code": code, "rot_deg": int(float(r.get("rot_deg") or 0)),
                        "has_leader": -1, "dx_ft": np.nan, "dy_ft": np.nan, "source": "human_codes", "prio": 3,
                    })

    # 2. `inputs/hand-labels-training/leader_arrows.csv` (multi-era leader arrows + none + not_a_code)
    la_csv = train_dir / "leader_arrows.csv"
    if la_csv.is_file():
        for r in csv.DictReader(la_csv.open(newline="")):
            st = str(r.get("status", "")).strip()
            if st not in ("leader", "none", "not_a_code"):
                continue
            series, sheet = str(r["series"]), str(r["sheet"])
            wx, wy = float(r["wx"]), float(r["wy"])
            is_h = series in paths.HEIGHT_SERIES
            if st == "leader":
                dx, dy = float(r["dx_ft"]), float(r["dy_ft"])
                raw_items.append({
                    "series": series, "sheet": sheet, "wx": wx, "wy": wy, "is_height": is_h,
                    "is_code": -1, "code": "", "rot_deg": 0,
                    "has_leader": 1, "dx_ft": dx, "dy_ft": dy, "source": "human_leaders", "prio": 3,
                })
            elif st == "none":
                raw_items.append({
                    "series": series, "sheet": sheet, "wx": wx, "wy": wy, "is_height": is_h,
                    "is_code": -1, "code": "", "rot_deg": 0,
                    "has_leader": 0, "dx_ft": np.nan, "dy_ft": np.nan, "source": "human_leaders_none", "prio": 3,
                })
            else:
                raw_items.append({
                    "series": series, "sheet": sheet, "wx": wx, "wy": wy, "is_height": is_h,
                    "is_code": 0, "code": "", "rot_deg": 0,
                    "has_leader": 0, "dx_ft": np.nan, "dy_ft": np.nan, "source": "human_leaders_neg", "prio": 3,
                })

    # 3. `inputs/code-check-2000/codecheck_answers.json` (737 human-verified 2000 codes + nolabel)
    cc_ans_f = cc_dir / "codecheck_answers.json"
    cc_cas_f = cc_dir / "codecheck_cases_published.json"
    if cc_ans_f.is_file() and cc_cas_f.is_file():
        cases = {c["id"]: c for c in json.loads(cc_cas_f.read_text())}
        answers = json.loads(cc_ans_f.read_text())
        for cid, a in answers.items():
            c = cases.get(cid)
            if c is None:
                continue
            ans = str(a.get("answer", ""))
            if ans not in ("ok", "fix", "nolabel"):
                continue
            sheet = _sheet_name_2000(c["sid"])
            if not (config.DATA_DIR / "warp" / paths.SERIES_2000 / sheet / "transform.json").is_file():
                continue
            _, _, tr = get_sheet(paths.SERIES_2000, sheet)
            wxy = tr.to_world(np.array([[float(c["x"]), float(c["y"])]]))[0]
            if not np.all(np.isfinite(wxy)):
                continue
            wx, wy = float(wxy[0]), float(wxy[1])
            if ans == "nolabel":
                raw_items.append({
                    "series": paths.SERIES_2000, "sheet": sheet, "wx": wx, "wy": wy, "is_height": False,
                    "is_code": 0, "code": "", "rot_deg": 0,
                    "has_leader": 0, "dx_ft": np.nan, "dy_ft": np.nan, "source": "codecheck_2000_neg", "prio": 1,
                })
            else:
                raw_c = str(c["code"] if ans == "ok" else a.get("code", ""))
                code = codes.canon_for_series(raw_c, paths.SERIES_2000)
                if code and encode_text(code):
                    raw_items.append({
                        "series": paths.SERIES_2000, "sheet": sheet, "wx": wx, "wy": wy, "is_height": False,
                        "is_code": 1, "code": code, "rot_deg": 0,
                        "has_leader": -1, "dx_ft": np.nan, "dy_ft": np.nan, "source": "codecheck_2000", "prio": 1,
                    })

    # 4. `inputs/code-check-2000/labeler_answers.json` (38 human-verified 2000 leader arrows + none + nolabel)
    la_ans_f = cc_dir / "labeler_answers.json"
    la_cas_f = cc_dir / "labeler_cases_published.json"
    if la_ans_f.is_file() and la_cas_f.is_file():
        cases = {c["id"]: c for c in json.loads(la_cas_f.read_text())}
        answers = json.loads(la_ans_f.read_text())
        for cid, a in answers.items():
            c = cases.get(cid)
            if c is None:
                continue
            ans = str(a.get("answer", ""))
            if ans not in ("point", "none", "nolabel"):
                continue
            sheet = _sheet_name_2000(c["sheet"])
            if not (config.DATA_DIR / "warp" / paths.SERIES_2000 / sheet / "transform.json").is_file():
                continue
            _, _, tr = get_sheet(paths.SERIES_2000, sheet)
            wxy = tr.to_world(np.array([[float(c["x"]), float(c["y"])]]))[0]
            if not np.all(np.isfinite(wxy)):
                continue
            wx, wy = float(wxy[0]), float(wxy[1])
            if ans == "point" and a.get("px") is not None and a.get("py") is not None:
                txy = tr.to_world(np.array([[float(a["px"]), float(a["py"])]]))[0]
                if not np.all(np.isfinite(txy)):
                    continue
                raw_items.append({
                    "series": paths.SERIES_2000, "sheet": sheet, "wx": wx, "wy": wy, "is_height": False,
                    "is_code": -1, "code": "", "rot_deg": 0,
                    "has_leader": 1, "dx_ft": float(txy[0] - wx), "dy_ft": float(txy[1] - wy),
                    "source": "labeler_2000_arrow", "prio": 2,
                })
            elif ans == "none":
                raw_items.append({
                    "series": paths.SERIES_2000, "sheet": sheet, "wx": wx, "wy": wy, "is_height": False,
                    "is_code": -1, "code": "", "rot_deg": 0,
                    "has_leader": 0, "dx_ft": np.nan, "dy_ft": np.nan, "source": "labeler_2000_none", "prio": 2,
                })
            elif ans == "nolabel":
                raw_items.append({
                    "series": paths.SERIES_2000, "sheet": sheet, "wx": wx, "wy": wy, "is_height": False,
                    "is_code": 0, "code": "", "rot_deg": 0,
                    "has_leader": 0, "dx_ft": np.nan, "dy_ft": np.nan, "source": "labeler_2000_neg", "prio": 2,
                })

    # 5. `inputs/hand-labels-2000/label_fixes.csv` (101 arrow vectors + 218 code fixes + 31 negatives)
    if lf_path.is_file():
        for _, r in pd.read_csv(lf_path).iterrows():
            sheet = _sheet_name_2000(str(r["sheet"]))
            if not (config.DATA_DIR / "warp" / paths.SERIES_2000 / sheet / "transform.json").is_file():
                continue
            _, _, tr = get_sheet(paths.SERIES_2000, sheet)
            wxy = tr.to_world(np.array([[float(r["x"]), float(r["y"])]]))[0]
            if not np.all(np.isfinite(wxy)):
                continue
            wx, wy = float(wxy[0]), float(wxy[1])
            fc = str(r["fix_code"]).strip() if pd.notna(r["fix_code"]) else ""
            has_vec = pd.notna(r["fix_x"]) and pd.notna(r["fix_y"])
            dx = dy = np.nan
            hl = -1
            if has_vec:
                txy = tr.to_world(np.array([[float(r["fix_x"]), float(r["fix_y"])]]))[0]
                if np.all(np.isfinite(txy)):
                    dx, dy, hl = float(txy[0] - wx), float(txy[1] - wy), 1
            if fc == "-":
                raw_items.append({
                    "series": paths.SERIES_2000, "sheet": sheet, "wx": wx, "wy": wy, "is_height": False,
                    "is_code": 0, "code": "", "rot_deg": 0,
                    "has_leader": 0, "dx_ft": np.nan, "dy_ft": np.nan, "source": "label_fixes_neg", "prio": 2,
                })
            else:
                raw_c = fc if fc else (str(r["code"]).strip() if pd.notna(r["code"]) else "")
                code = codes.canon_for_series(raw_c, paths.SERIES_2000) if raw_c else ""
                ic = 1 if (code and encode_text(code)) else -1
                if ic == 1 or hl == 1:
                    raw_items.append({
                        "series": paths.SERIES_2000, "sheet": sheet, "wx": wx, "wy": wy, "is_height": False,
                        "is_code": ic, "code": code if ic == 1 else "", "rot_deg": 0,
                        "has_leader": hl, "dx_ft": dx, "dy_ft": dy, "source": "label_fixes_2000", "prio": 2,
                    })

    # Deduplicate overlapping points on the same `(series, sheet)` within 25 ft, merging code + leader info
    raw_items.sort(key=lambda d: -d["prio"])
    merged: list[dict] = []
    by_ss: dict[tuple[str, str], list[int]] = {}
    for it in raw_items:
        key = (it["series"], it["sheet"])
        hit = None
        for mi in by_ss.get(key, []):
            m = merged[mi]
            if (m["wx"] - it["wx"]) ** 2 + (m["wy"] - it["wy"]) ** 2 <= 25.0 ** 2:
                hit = m
                break
        if hit is None:
            idx = len(merged)
            merged.append(dict(it))
            by_ss.setdefault(key, []).append(idx)
        else:
            if hit["is_code"] == -1 and it["is_code"] != -1:
                hit["is_code"] = it["is_code"]
                hit["code"] = it["code"]
                hit["rot_deg"] = it["rot_deg"]
            if hit["has_leader"] == -1 and it["has_leader"] != -1:
                hit["has_leader"] = it["has_leader"]
                hit["dx_ft"] = it["dx_ft"]
                hit["dy_ft"] = it["dy_ft"]
            elif hit["has_leader"] == 1 and not np.isfinite(hit["dx_ft"]) and np.isfinite(it["dx_ft"]):
                hit["dx_ft"] = it["dx_ft"]
                hit["dy_ft"] = it["dy_ft"]

    # Extract dual-scale crops for every deduplicated human-labeled point
    records: list[dict] = []
    crops_list: list[np.ndarray] = []
    for it in merged:
        ink_u8, _, tr = get_sheet(it["series"], it["sheet"])
        crop = extract_dual_crop(ink_u8, tr, it["wx"], it["wy"], size=RAW_SIZE)
        if crop[0].max() < 15 and it["is_code"] != 0:
            continue
        q = int(grid.quarter_of(np.array([[it["wx"], it["wy"]]]))[0])
        records.append({
            "series": it["series"],
            "sheet": it["sheet"],
            "wx": float(it["wx"]),
            "wy": float(it["wy"]),
            "quarter": q,
            "is_height": bool(it["is_height"]),
            "is_code": int(it["is_code"]),
            "code": str(it["code"]),
            "rot_deg": int(it["rot_deg"]),
            "has_leader": int(it["has_leader"]),
            "dx_ft": float(it["dx_ft"]),
            "dy_ft": float(it["dy_ft"]),
            "source": str(it["source"]),
        })
        crops_list.append(crop)

    meta = pd.DataFrame(records)
    crops = np.stack(crops_list, axis=0) if crops_list else np.empty((0, 2, RAW_SIZE, RAW_SIZE), dtype=np.uint8)
    log.info("Built 100%% human CodeNet dataset: %d crops in %.1fs", len(meta), time.perf_counter() - t0)
    return meta, crops


def load_or_build_human_dataset(inputs_dir: Path | None = None, cache_dir: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Cache extracted human crops under `data/zonereader/_codenet_human_cache/` keyed by SHA256 content hashes
    of all watched human input files and written atomically."""
    import hashlib
    import os

    in_root = Path(inputs_dir or config.INPUTS_DIR)
    cdir = Path(cache_dir or (paths.ZONEREADER_DIR / "_codenet_human_cache"))
    watch = [
        in_root / "hand-labels-training" / "code_crops.csv",
        in_root / "hand-labels-training" / "leader_arrows.csv",
        in_root / "code-check-2000" / "codecheck_answers.json",
        in_root / "code-check-2000" / "codecheck_cases_published.json",
        in_root / "code-check-2000" / "labeler_answers.json",
        in_root / "code-check-2000" / "labeler_cases_published.json",
        in_root / "hand-labels-2000" / "label_fixes.csv",
    ]
    sig = {
        str(p.relative_to(in_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in watch
        if p.is_file()
    }
    sig_f = cdir / "_human_cache.sig.json"
    meta_f = cdir / "_human_cache.parquet"
    crops_f = cdir / "_human_cache.npy"
    if sig_f.is_file() and meta_f.is_file() and crops_f.is_file():
        try:
            if json.loads(sig_f.read_text()) == sig:
                return pd.read_parquet(meta_f), np.load(crops_f)
        except Exception:
            pass
    meta, crops = build_human_dataset(inputs_dir=in_root)
    cdir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()
    meta_tmp = cdir / f"._human_cache.{pid}.parquet.tmp"
    crops_tmp = cdir / f"._human_cache.{pid}.npy.tmp"
    sig_tmp = cdir / f"._human_cache.{pid}.sig.json.tmp"
    meta.to_parquet(meta_tmp, index=False)
    with crops_tmp.open("wb") as fh:
        np.save(fh, crops)
    sig_tmp.write_text(json.dumps(sig, indent=1) + "\n")
    os.replace(meta_tmp, meta_f)
    os.replace(crops_tmp, crops_f)
    os.replace(sig_tmp, sig_f)
    return meta, crops
