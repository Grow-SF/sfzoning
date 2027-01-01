"""Canonical north-up single-scale `3.0 ft/px` 3-ch crop extraction (`[raw, text_all, zbd]`)
and human-verified ground-truth dataset loader for `ZoneSpotter` and `ArrowNet`.

All training supervision comes strictly from committed human answers under `pipeline/inputs/`:
  1. `inputs/hand-labels-training/code_crops.csv`         (multi-era early zoning + height codes + not_a_code)
  2. `inputs/hand-labels-training/leader_arrows.csv`      (multi-era leader arrows + none + not_a_code)
  3. `inputs/code-check-2000/codecheck_answers.json`      (2000 verified zoning codes + nolabel)
  4. `inputs/code-check-2000/labeler_answers.json`        (2000 verified leader arrows + none + nolabel)
  5. `inputs/hand-labels-2000/label_fixes.csv`            (2000 verified arrow vectors + code fixes + not_a_code)
  6. `inputs/hand-labels-training/ocr_training_boxes.csv` (highest-priority audited exact centers, oriented boxes,
                                                           corrected codes, verified negatives, and drops)
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import logging
import math
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from sfzmaps import config
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import codes, grid, paths
from sfzmaps.zonereader.codenet import inknet as inknet_mod
from sfzmaps.zonereader.codenet.model import (
    SPOTTER_FT_PER_PX,
    SPOTTER_RAW_SIZE,
    encode_text,
)

log = logging.getLogger(__name__)

TRAIN_LABELS_DIR = config.INPUTS_DIR / "hand-labels-training"
CODECHECK_2000_DIR = config.INPUTS_DIR / "code-check-2000"


sheet_ft_per_px = inknet_mod.sheet_ft_per_px
load_ink_and_transform = inknet_mod.load_ink_and_transform


def extract_spotter_crop_3ch(
    ink_u8: np.ndarray,
    layers6_u8: np.ndarray,
    tr: SheetTransform,
    wx: float,
    wy: float,
    size: int = SPOTTER_RAW_SIZE,
    ft_per_px: float = SPOTTER_FT_PER_PX,
) -> np.ndarray:
    """Single-warp north-up `3.0 ft/px` extraction of `(3, size, size)` uint8 `[raw, text_all, zbd]`
    directly from sheet `ink_u8` and cached `InkNet` `layers6_u8` (`text_all = max(code_text, other_text)`,
    `zbd = zoning_border`) with exact `align_corners=False` pixel centers."""
    S = int(size)
    out = np.zeros((3, S, S), dtype=np.uint8)
    h, w = ink_u8.shape
    half_c = (S * 0.5 - 0.5) * ft_per_px
    wpts = np.array([
        [wx - half_c, wy + half_c],
        [wx + half_c, wy + half_c],
        [wx - half_c, wy - half_c],
        [wx + half_c, wy - half_c],
    ], dtype=np.float64)
    ppts = np.asarray(tr.to_pixel(wpts), dtype=np.float64)
    if np.all(np.isfinite(ppts)):
        x0 = max(0, int(math.floor(float(ppts[:, 0].min()))) - 4)
        y0 = max(0, int(math.floor(float(ppts[:, 1].min()))) - 4)
        x1 = min(w, int(math.ceil(float(ppts[:, 0].max()))) + 5)
        y1 = min(h, int(math.ceil(float(ppts[:, 1].max()))) + 5)
        if x1 > x0 and y1 > y0:
            src3 = (ppts[:3] - np.array([x0, y0], dtype=np.float64)).astype(np.float32)
            dst3 = np.array([[0.0, 0.0], [S - 1.0, 0.0], [0.0, S - 1.0]], dtype=np.float32)
            M = cv2.getAffineTransform(src3, dst3)
            out[0] = cv2.warpAffine(ink_u8[y0:y1, x0:x1], M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            l_sub = layers6_u8[y0:y1, x0:x1]
            txt_sub = np.maximum(l_sub[..., 0], l_sub[..., 1])
            zbd_sub = l_sub[..., 2]
            out[1] = cv2.warpAffine(txt_sub, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            out[2] = cv2.warpAffine(zbd_sub, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out


def _sheet_name_2000(sid: str) -> str:
    s = str(sid).strip()
    return s if s.startswith(paths.SERIES_2000) else f"{paths.SERIES_2000}-{s}"


def build_human_dataset(inputs_dir: Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Collect human-labeled crops across all line zoning & height maps for `ZoneSpotter` and `ArrowNet`.

    Returns `(meta, crops)` where `crops` is `(N, 3, SPOTTER_RAW_SIZE, SPOTTER_RAW_SIZE)` uint8 `[raw, text_all, zbd]` and `meta` has columns:
      `series, sheet, wx, wy, quarter, is_height, is_code (-1/0/1), code, rot_deg, has_leader (-1/0/1), dx_ft, dy_ft, source`.
    Deduplicates overlapping `(series, sheet, ~20 ft)` annotations across sources while merging code + arrow labels.
    """
    t0 = time.perf_counter()
    in_root = Path(inputs_dir or config.INPUTS_DIR)
    train_dir = in_root / "hand-labels-training"
    cc_dir = in_root / "code-check-2000"
    lf_path = in_root / "hand-labels-2000" / "label_fixes.csv"

    tr_cache: dict[tuple[str, str], SheetTransform] = {}

    def get_transform(series: str, sheet: str) -> SheetTransform:
        key = (series, sheet)
        tr = tr_cache.get(key)
        if tr is None:
            folder = config.DATA_DIR / "warp" / series / sheet
            try:
                tr = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
            except Exception:
                _, _, tr = load_ink_and_transform(series, sheet)
            tr_cache[key] = tr
        return tr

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
                # Drop index-sheet tags (`5H`, `7H`) and non-code overlays (`S.U.D.`) from ZoneSpotter positives.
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
            tr = get_transform(paths.SERIES_2000, sheet)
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
            tr = get_transform(paths.SERIES_2000, sheet)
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
            tr = get_transform(paths.SERIES_2000, sheet)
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

    # 6. Apply audited overrides from `inputs/hand-labels-training/ocr_training_boxes.csv` (highest priority!):
    #    - `drop`: remove corrupt/clipped/ambiguous examples completely
    #    - `not_a_code`: flip to verified negative (`is_code=0, has_leader=0`)
    #    - `ok`: override exact center `(cx_ft, cy_ft)` (shifting any leader vector to keep its world tip fixed),
    #            override code, attach exact oriented bounding box `(box_w_ft, box_h_ft, box_angle_deg, stacked)`,
    #            and append brand-new manually reframed items (`manual_reframe`).
    for it in merged:
        it["audited"] = False
        it["audit_id"] = ""
        it["orig_wx"] = float(it["wx"])
        it["orig_wy"] = float(it["wy"])
        it["has_box"] = False
        it["box_w_ft"] = np.nan
        it["box_h_ft"] = np.nan
        it["box_angle_deg"] = np.nan
        it["stacked"] = False
        it["ctc_text"] = it["code"]

    audit_csv = train_dir / "ocr_training_boxes.csv"
    if audit_csv.is_file():
        drop_indices: set[int] = set()
        n_ok = n_neg = n_drop = n_added = 0
        for r in csv.DictReader(audit_csv.open(newline="")):
            st = str(r.get("status", "")).strip()
            if st not in ("ok", "not_a_code", "drop"):
                continue
            aid = str(r.get("id", "")).strip()
            ser = str(r["series"]).strip()
            sh = str(r["sheet"]).strip()
            src = str(r.get("source", "")).strip()
            owx, owy = float(r["orig_wx"]), float(r["orig_wy"])

            # Find exact matching item in `merged` (first by `(series, sheet, source)` within 2 ft, then within 5 ft)
            cands = by_ss.get((ser, sh), [])
            match_idx = None
            best_d2 = 4.0  # 2.0 ft^2
            for mi in cands:
                if mi in drop_indices:
                    continue
                m = merged[mi]
                if m["source"] == src and m["is_code"] >= 0:
                    d2 = (m["wx"] - owx) ** 2 + (m["wy"] - owy) ** 2
                    if d2 <= best_d2:
                        best_d2 = d2
                        match_idx = mi
            if match_idx is None:
                best_d2 = 25.0  # 5.0 ft^2 fallback
                for mi in cands:
                    if mi in drop_indices:
                        continue
                    m = merged[mi]
                    if m["is_code"] >= 0:
                        d2 = (m["wx"] - owx) ** 2 + (m["wy"] - owy) ** 2
                        if d2 <= best_d2:
                            best_d2 = d2
                            match_idx = mi

            if st == "drop":
                if match_idx is not None:
                    drop_indices.add(match_idx)
                    n_drop += 1
                continue

            if st == "not_a_code":
                if match_idx is not None:
                    m = merged[match_idx]
                    m["audited"] = True
                    m["audit_id"] = aid
                    m["orig_wx"] = owx
                    m["orig_wy"] = owy
                    m["is_code"] = 0
                    m["code"] = ""
                    m["ctc_text"] = ""
                    m["has_leader"] = 0
                    m["dx_ft"] = np.nan
                    m["dy_ft"] = np.nan
                    m["has_box"] = False
                    m["box_w_ft"] = np.nan
                    m["box_h_ft"] = np.nan
                    m["box_angle_deg"] = np.nan
                    m["stacked"] = False
                    n_neg += 1
                elif (config.DATA_DIR / "warp" / ser / sh / "transform.json").is_file():
                    cx_ft = float(r["cx_ft"]) if r.get("cx_ft") else owx
                    cy_ft = float(r["cy_ft"]) if r.get("cy_ft") else owy
                    is_h_item = (str(r.get("is_height", "0")) == "1") or (ser in paths.HEIGHT_SERIES)
                    idx = len(merged)
                    merged.append({
                        "series": ser, "sheet": sh, "wx": cx_ft, "wy": cy_ft, "is_height": is_h_item,
                        "is_code": 0, "code": "", "ctc_text": "", "rot_deg": 0,
                        "has_leader": 0, "dx_ft": np.nan, "dy_ft": np.nan,
                        "source": src or "ocr_audit", "prio": 4,
                        "audited": True, "audit_id": aid, "orig_wx": owx, "orig_wy": owy,
                        "has_box": False, "box_w_ft": np.nan, "box_h_ft": np.nan, "box_angle_deg": np.nan,
                        "stacked": False,
                    })
                    by_ss.setdefault((ser, sh), []).append(idx)
                    n_neg += 1
                continue

            # st == "ok"
            raw_txt = codes.tidy(str(r.get("code", "")))
            can = codes.canon_for_series(raw_txt, ser)
            if can == "NOE VALLEY" and ser == paths.SERIES_2000:
                can = "24TH-NOE VALLEY"
            is_h_item = (str(r.get("is_height", "0")) == "1") or (ser in paths.HEIGHT_SERIES) or bool(codes._HEIGHT_CODE.fullmatch(can))
            valid_ok = bool(can and not codes.is_overlay(can) and encode_text(can) and (codes.is_valid_code(can, ser) or codes._HEIGHT_CODE.fullmatch(can)))
            if not valid_ok:
                # Non-district overlays (e.g. `3RD` from `3RD & A.F. SUD`) are omitted from zoning/height code positives
                if match_idx is not None:
                    drop_indices.add(match_idx)
                    n_drop += 1
                continue

            cx_ft = float(r["cx_ft"]) if r.get("cx_ft") else owx
            cy_ft = float(r["cy_ft"]) if r.get("cy_ft") else owy
            w_ft = float(r["w_ft"]) if r.get("w_ft") else np.nan
            h_ft = float(r["h_ft"]) if r.get("h_ft") else np.nan
            ang_deg = float(r["angle_deg"]) if r.get("angle_deg") else np.nan
            has_b = bool(np.isfinite(w_ft) and np.isfinite(h_ft) and w_ft > 0.0 and h_ft > 0.0 and np.isfinite(ang_deg))
            stacked_b = str(r.get("stacked", "0")).strip() == "1"
            # Preserve printed `... NCD` text for CTC when the box explicitly includes `NCD`
            ctc_txt = raw_txt if (raw_txt.endswith(" NCD") and can in codes.NAMED_NCDS and encode_text(raw_txt)) else can

            if match_idx is not None:
                m = merged[match_idx]
                shift_x = cx_ft - m["wx"]
                shift_y = cy_ft - m["wy"]
                m["wx"] = cx_ft
                m["wy"] = cy_ft
                m["audited"] = True
                m["audit_id"] = aid
                m["orig_wx"] = owx
                m["orig_wy"] = owy
                # Keep leader arrow world tip invariant when recentering the code box!
                if m["has_leader"] == 1 and np.isfinite(m["dx_ft"]) and np.isfinite(m["dy_ft"]):
                    m["dx_ft"] = float(m["dx_ft"] - shift_x)
                    m["dy_ft"] = float(m["dy_ft"] - shift_y)
                m["is_height"] = is_h_item
                m["is_code"] = 1
                m["code"] = can
                m["ctc_text"] = ctc_txt
                if has_b:
                    m["rot_deg"] = int(round(ang_deg))
                    m["has_box"] = True
                    m["box_w_ft"] = w_ft
                    m["box_h_ft"] = h_ft
                    m["box_angle_deg"] = ang_deg
                m["stacked"] = stacked_b
                m["at"] = str(r.get("at", ""))
                n_ok += 1
            else:
                if not (config.DATA_DIR / "warp" / ser / sh / "transform.json").is_file():
                    continue
                idx = len(merged)
                merged.append({
                    "series": ser, "sheet": sh, "wx": cx_ft, "wy": cy_ft, "is_height": is_h_item,
                    "is_code": 1, "code": can, "ctc_text": ctc_txt,
                    "rot_deg": int(round(ang_deg)) if has_b else 0,
                    "has_leader": -1, "dx_ft": np.nan, "dy_ft": np.nan,
                    "source": src or "ocr_audit", "prio": 4,
                    "audited": True, "audit_id": aid, "orig_wx": owx, "orig_wy": owy,
                    "has_box": has_b, "box_w_ft": w_ft if has_b else np.nan,
                    "box_h_ft": h_ft if has_b else np.nan,
                    "box_angle_deg": ang_deg if has_b else np.nan,
                    "stacked": stacked_b,
                    "at": str(r.get("at", "")),
                })
                by_ss.setdefault((ser, sh), []).append(idx)
                n_added += 1

        if drop_indices:
            merged = [it for i, it in enumerate(merged) if i not in drop_indices]
        # Deduplicate overlapping same-sheet, same-canonical-code audited boxes (e.g. legacy codecheck + label_fixes
        # entries pointing to the same physical label, keeping the most recently audited box!)
        from sfzmaps.zonereader.codenet.model import obb_overlap

        dedup_drop: set[int] = set()
        boxed_by_ss: dict[tuple[str, str], list[int]] = {}
        for i, it in enumerate(merged):
            if it["is_code"] == 1 and it.get("has_box"):
                boxed_by_ss.setdefault((it["series"], it["sheet"]), []).append(i)
        for idxs in boxed_by_ss.values():
            for a_k in range(len(idxs)):
                i = idxs[a_k]
                if i in dedup_drop:
                    continue
                mi = merged[i]
                for b_k in range(a_k + 1, len(idxs)):
                    j = idxs[b_k]
                    if j in dedup_drop:
                        continue
                    mj = merged[j]
                    if mi["code"] != mj["code"]:
                        continue
                    iou, _ = obb_overlap(
                        mi["wx"], mi["wy"], mi["box_w_ft"], mi["box_h_ft"], mi["box_angle_deg"],
                        mj["wx"], mj["wy"], mj["box_w_ft"], mj["box_h_ft"], mj["box_angle_deg"],
                    )
                    if iou >= 0.30:
                        # Prefer the newer audit timestamp (or higher priority)
                        if str(mj.get("at", "")) > str(mi.get("at", "")):
                            dedup_drop.add(i)
                            break
                        dedup_drop.add(j)
        if dedup_drop:
            merged = [it for i, it in enumerate(merged) if i not in dedup_drop]
            log.info("Deduplicated %d overlapping duplicate boxes on same (series, sheet, code)", len(dedup_drop))
        log.info("Applied ocr_training_boxes.csv: %d ok, %d added, %d not_a_code, %d dropped", n_ok, n_added, n_neg, n_drop)

    # Extract 3-channel single-scale `3.0 ft/px` crops `[raw, text_all, zbd]` grouped by `(series, sheet)`
    # with bounded 4-thread CPU parallelism (cache-hit sheets run pure CPU/OpenCV; cache misses fall back
    # to the main thread for MPS InkNet) so at most 4 sheets live in RAM at once (avoids 26+ GB peak RSS).
    by_ss_extract: dict[tuple[str, str], list[int]] = {}
    for idx_m, it in enumerate(merged):
        by_ss_extract.setdefault((it["series"], it["sheet"]), []).append(idx_m)

    def _extract_for_sheet(
        ink_u8: np.ndarray,
        layers6_u8: np.ndarray,
        tr: SheetTransform,
        idxs_m: list[int],
    ) -> list[tuple[int, dict, np.ndarray]]:
        out_sh: list[tuple[int, dict, np.ndarray]] = []
        for idx_m in idxs_m:
            it = merged[idx_m]
            crop = extract_spotter_crop_3ch(ink_u8, layers6_u8, tr, it["wx"], it["wy"], size=SPOTTER_RAW_SIZE)
            if crop[0].max() < 15 and it["is_code"] != 0:
                continue
            q = int(grid.quarter_of(np.array([[it["wx"], it["wy"]]]))[0])
            ofold = int(grid.ocr_fold_of(np.array([[it["wx"], it["wy"]]]))[0])
            rec = {
                "series": it["series"],
                "sheet": it["sheet"],
                "wx": float(it["wx"]),
                "wy": float(it["wy"]),
                "quarter": q,
                "ocr_fold": ofold,
                "is_height": bool(it["is_height"]),
                "is_code": int(it["is_code"]),
                "code": str(it["code"]),
                "ctc_text": str(it.get("ctc_text") or it["code"]),
                "rot_deg": int(it["rot_deg"]),
                "has_box": bool(it.get("has_box", False)),
                "box_w_ft": float(it.get("box_w_ft", np.nan)),
                "box_h_ft": float(it.get("box_h_ft", np.nan)),
                "box_angle_deg": float(it.get("box_angle_deg", np.nan)),
                "stacked": bool(it.get("stacked", False)),
                "has_leader": int(it["has_leader"]),
                "dx_ft": float(it["dx_ft"]),
                "dy_ft": float(it["dy_ft"]),
                "source": str(it["source"]),
                "audited": bool(it.get("audited", False)),
                "audit_id": str(it.get("audit_id", "")),
                "orig_wx": float(it.get("orig_wx", it["wx"])),
                "orig_wy": float(it.get("orig_wy", it["wy"])),
            }
            out_sh.append((idx_m, rec, crop))
        return out_sh

    def _extract_sheet_cached(
        item: tuple[tuple[str, str], list[int]],
    ) -> tuple[tuple[str, str], list[int], list[tuple[int, dict, np.ndarray]] | None]:
        (ser, sh), idxs_m = item
        ink_u8, _, tr = load_ink_and_transform(ser, sh)
        layers6_u8 = inknet_mod.try_load_cached_ink_layers_6ch(ser, sh, ink_u8.shape)
        if layers6_u8 is None:
            del ink_u8, tr
            return (ser, sh), idxs_m, None
        out_sh = _extract_for_sheet(ink_u8, layers6_u8, tr, idxs_m)
        del ink_u8, layers6_u8, tr
        return (ser, sh), idxs_m, out_sh

    extracted: list[tuple[dict, np.ndarray] | None] = [None] * len(merged)
    sheet_items = list(by_ss_extract.items())
    cache_misses: list[tuple[tuple[str, str], list[int]]] = []
    n_workers = min(4, max(1, len(sheet_items)))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for ss_key, idxs_m, out_sh in pool.map(_extract_sheet_cached, sheet_items):
            if out_sh is None:
                cache_misses.append((ss_key, idxs_m))
            else:
                for idx_m, rec, crop in out_sh:
                    extracted[idx_m] = (rec, crop)

    for (ser, sh), idxs_m in cache_misses:
        ink_u8, _, tr = load_ink_and_transform(ser, sh)
        fpp = sheet_ft_per_px(tr, ink_u8.shape)
        layers6_u8 = inknet_mod.load_or_predict_ink_layers_6ch(ser, sh, ink_u8, fpp)
        for idx_m, rec, crop in _extract_for_sheet(ink_u8, layers6_u8, tr, idxs_m):
            extracted[idx_m] = (rec, crop)
        del ink_u8, layers6_u8, tr

    n_kept = sum(1 for item in extracted if item is not None)
    records: list[dict] = []
    crops = np.empty((n_kept, 3, SPOTTER_RAW_SIZE, SPOTTER_RAW_SIZE), dtype=np.uint8)
    dst_i = 0
    for idx_e in range(len(extracted)):
        item = extracted[idx_e]
        if item is None:
            continue
        records.append(item[0])
        crops[dst_i] = item[1]
        extracted[idx_e] = None
        dst_i += 1
    meta = pd.DataFrame(records)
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
        in_root / "hand-labels-training" / "ocr_training_boxes.csv",
        in_root / "code-check-2000" / "codecheck_answers.json",
        in_root / "code-check-2000" / "codecheck_cases_published.json",
        in_root / "code-check-2000" / "labeler_answers.json",
        in_root / "code-check-2000" / "labeler_cases_published.json",
        in_root / "hand-labels-2000" / "label_fixes.csv",
    ]
    sig: dict[str, str | int | float] = {
        "schema_version": 13,
        "raw_size": SPOTTER_RAW_SIZE,
        "ft_per_px": SPOTTER_FT_PER_PX,
        "ocr_kdtree_version": grid.OCR_KDTREE_VERSION,
        "inknet_version": inknet_mod.INKNET_VERSION,
    }
    ink_ckpt = paths.INKNET_MODEL_DIR / "inknet.pt"
    if ink_ckpt.is_file():
        sig["inknet_sha256"] = hashlib.sha256(ink_ckpt.read_bytes()).hexdigest()
    for p in watch:
        if p.is_file():
            sig[str(p.relative_to(in_root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    sig_f = cdir / "_human_cache.sig.json"
    meta_f = cdir / "_human_cache.parquet"
    crops_f = cdir / "_human_cache.npy"
    if sig_f.is_file() and meta_f.is_file() and crops_f.is_file():
        try:
            if json.loads(sig_f.read_text()) == sig:
                return pd.read_parquet(meta_f), np.load(crops_f, mmap_mode="r")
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
    return meta, np.load(crops_f, mmap_mode="r")
