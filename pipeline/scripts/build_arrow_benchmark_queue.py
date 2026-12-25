"""Build the blind, zero-leakage Real-Map Arrow Benchmark labeling queue for Tab 5 (`Arrow Benchmark`)
of `scripts/label_server.py`.

Writes crisp 512x512 north-up crops (768x768 ft, ±384 ft = exact ArrowNet v4 FOV) to
`pipeline/data/hand-label-queues/arrow_bench/` and manifest `cases_arrow_bench.json` (git-ignored).
Human answers save atomically to `pipeline/inputs/hand-labels-training/arrow_benchmark.csv` (git-tracked),
which `codenet/data.py` NEVER trains on so it stays a 100% untouched real-map benchmark.

Four strata (shuffled blindly during labeling):
  1. `exhaustive_sheet`: EVERY kept print on `2000-digital-zoning-p06` not already in training -> unbiased P/R/F1.
  2. `flagged_audit`:    ALL remaining `2000-digital-zoning` prints with `p_leader >= 0.25` -> real-map FP audit.
  3. `missed_outside`:   Up to 50 remaining `2000-digital-zoning` prints sitting in a different 2000 parcel zone
                         (`gt_here != code`, `p_leader < 0.25`) -> real-map FN / missed-arrow audit.
  4. `cross_era`:        40 `1996-2000-zoning` scanned-paper prints (20 `p >= 0.25`, 20 `< 0.25`) -> scan generalization.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from sfzmaps import config
from sfzmaps.zonereader import grid, labels, paths
from sfzmaps.zonereader.codenet import arrow_benchmark, data as data_mod
from sfzmaps.zonereader.codenet.inknet import load_ink_and_transform

OUT_DIR = config.DATA_DIR / "hand-label-queues"
IMG_DIR = OUT_DIR / "arrow_bench"
MANIFEST = OUT_DIR / "cases_arrow_bench.json"

EXHAUSTIVE_SHEET = "2000-digital-zoning-p06"
FOV_FT = 768.0
IMG_PX = 512
EXCLUDE_RADIUS_FT = 45.0


def _stable_id(series: str, sheet: str, wx: float, wy: float) -> str:
    h = hashlib.sha1(f"{series}|{sheet}|{round(wx)}|{round(wy)}".encode("utf-8")).hexdigest()[:10]
    return f"ab_{h}"


def _render_crop(ink_u8: np.ndarray, tr, wx: float, wy: float, out_path: Path) -> bool:
    h, w = ink_u8.shape
    scale_ft = FOV_FT / IMG_PX  # 1.5 ft/px
    half = (IMG_PX - 1) * 0.5 * scale_ft
    wpts = np.array([
        [wx - half, wy + half],
        [wx + half, wy + half],
        [wx - half, wy - half],
        [wx + half, wy - half],
    ], dtype=np.float64)
    ppts = np.asarray(tr.to_pixel(wpts), dtype=np.float64)
    if not np.all(np.isfinite(ppts)):
        return False
    x0 = max(0, int(np.floor(ppts[:, 0].min())) - 6)
    y0 = max(0, int(np.floor(ppts[:, 1].min())) - 6)
    x1 = min(w, int(np.ceil(ppts[:, 0].max())) + 7)
    y1 = min(h, int(np.ceil(ppts[:, 1].max())) + 7)
    if x1 <= x0 or y1 <= y0:
        return False
    sub = 255 - ink_u8[y0:y1, x0:x1]
    M = cv2.getAffineTransform(
        (ppts[:3] - np.array([x0, y0], dtype=np.float64)).astype(np.float32),
        np.array([[0.0, 0.0], [IMG_PX - 1.0, 0.0], [0.0, IMG_PX - 1.0]], dtype=np.float32),
    )
    warped = cv2.warpAffine(sub, M, (IMG_PX, IMG_PX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return bool(cv2.imwrite(str(out_path), warped))


def build_queue(seed: int = 20261225) -> list[dict]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    # Exclude any print within 45 ft of ANY existing human leader label across ALL series
    # (prevents same-location cross-era overlap with near-identical 2000 cartography!).
    meta, _ = data_mod.load_or_build_human_dataset()
    exist = meta[meta["has_leader"] >= 0]
    exist_wx = exist["wx"].to_numpy(dtype=np.float64)
    exist_wy = exist["wy"].to_numpy(dtype=np.float64)

    def _is_in_training(wx: float, wy: float) -> bool:
        if not len(exist_wx):
            return False
        return bool(np.min(np.hypot(exist_wx - wx, exist_wy - wy)) <= EXCLUDE_RADIUS_FT)

    selected: list[dict] = []
    seen_ids: set[str] = set()

    def _add(ser: str, sh: str, wx: float, wy: float, page_x: float, page_y: float, print_idx: int, code: str, stratum: str) -> bool:
        if _is_in_training(wx, wy):
            return False
        cid = _stable_id(ser, sh, wx, wy)
        if cid in seen_ids:
            return False
        seen_ids.add(cid)
        selected.append({
            "id": cid,
            "series": ser,
            "sheet": sh,
            "wx": round(wx, 1),
            "wy": round(wy, 1),
            "page_x": round(page_x, 1),
            "page_y": round(page_y, 1),
            "quarter": int(grid.quarter_of(np.array([[wx, wy]]))[0]),
            "print_idx": int(print_idx),
            "code": str(code),
            "stratum": stratum,
            "fov_ft": FOV_FT,
            "img": f"arrow_bench/{cid}.png",
        })
        return True

    # --- 2000-digital-zoning strata (1: exhaustive_sheet, 2: flagged_audit, 3: missed_outside) ---
    ser2k = paths.SERIES_2000
    src2k = labels.assemble_source(ser2k)
    df2k, sc2k = labels._load_prints_and_scores(src2k)
    keep2k = labels.keep_print_mask(df2k, sc2k, ser2k)
    wx2k = df2k["x"].to_numpy(dtype=np.float64)
    wy2k = df2k["y"].to_numpy(dtype=np.float64)
    px2k = df2k["page_x"].to_numpy(dtype=np.float64)
    py2k = df2k["page_y"].to_numpy(dtype=np.float64)
    sh2k = df2k["sheet"].astype(str).to_numpy()
    p2k = sc2k["p_leader"].astype(np.float64)
    aft2k = sc2k["arrow_ft"].astype(np.float64)
    c2k = np.array([labels.canon_for_series(str(c), ser2k) or str(c) for c in sc2k["top_code"]], dtype=object)

    lz = np.load(paths.zonereader_dir(ser2k) / "lots" / "lots.npz", allow_pickle=False)
    gt_here, _, _ = arrow_benchmark._lookup_parcel_codes(wx2k, wy2k, lz["lot"], lz["grown"], lz["table"].astype(str))
    fin_tip = np.all(np.isfinite(aft2k), axis=1)
    _, gt_tip_near, _ = arrow_benchmark._lookup_parcel_codes(
        np.where(fin_tip, wx2k + aft2k[:, 0], wx2k),
        np.where(fin_tip, wy2k + aft2k[:, 1], wy2k),
        lz["lot"], lz["grown"], lz["table"].astype(str),
    )

    # Stratum 1: Exhaustive single sheet (every kept print on 2000-digital-zoning-p06 not in training)
    n_s1 = 0
    for i in np.flatnonzero(keep2k & (sh2k == EXHAUSTIVE_SHEET)):
        if _add(ser2k, sh2k[i], wx2k[i], wy2k[i], px2k[i], py2k[i], int(i), str(c2k[i]), "exhaustive_sheet"):
            n_s1 += 1

    # Stratum 2: All remaining 2000 prints with p_leader >= 0.25 (FP + borderline precision audit)
    n_s2 = 0
    cand_s2 = np.flatnonzero(keep2k & (sh2k != EXHAUSTIVE_SHEET) & (p2k >= 0.25))
    cand_s2 = cand_s2[np.argsort(-p2k[cand_s2])]
    for i in cand_s2:
        if _add(ser2k, sh2k[i], wx2k[i], wy2k[i], px2k[i], py2k[i], int(i), str(c2k[i]), "flagged_audit"):
            n_s2 += 1

    # Stratum 3: Up to 50 remaining 2000 prints sitting in a DIFFERENT parcel zone (`gt_here != code`, `p < 0.25`)
    n_s3 = 0
    cand_s3 = np.flatnonzero(keep2k & (sh2k != EXHAUSTIVE_SHEET) & (p2k < 0.25) & (gt_here != c2k) & (gt_here != ""))
    # Prioritize prints whose predicted tip matches code or higher p_leader (most likely missed arrows), plus random mix
    tip_m = (gt_tip_near[cand_s3] == c2k[cand_s3]).astype(np.float64)
    score_s3 = tip_m * 0.5 + p2k[cand_s3]
    top_s3 = cand_s3[np.argsort(-score_s3)][:30]
    rest_s3 = np.setdiff1d(cand_s3, top_s3)
    rng.shuffle(rest_s3)
    for i in np.concatenate([top_s3, rest_s3]):
        if n_s3 >= 50:
            break
        if _add(ser2k, sh2k[i], wx2k[i], wy2k[i], px2k[i], py2k[i], int(i), str(c2k[i]), "missed_outside"):
            n_s3 += 1

    # --- Stratum 4: Cross-era scanned paper (`1996-2000-zoning`: 20 p>=0.25 + 20 random kept p<0.25) ---
    n_s4 = 0
    ser96 = "1996-2000-zoning"
    src96 = labels.assemble_source(ser96)
    if src96.prints_file.is_file() and (src96.labels_dir / "scores.npz").is_file():
        df96, sc96 = labels._load_prints_and_scores(src96)
        keep96 = labels.keep_print_mask(df96, sc96, ser96)
        wx96 = df96["x"].to_numpy(dtype=np.float64)
        wy96 = df96["y"].to_numpy(dtype=np.float64)
        px96 = df96["page_x"].to_numpy(dtype=np.float64)
        py96 = df96["page_y"].to_numpy(dtype=np.float64)
        sh96 = df96["sheet"].astype(str).to_numpy()
        p96 = sc96["p_leader"].astype(np.float64)
        c96 = np.array([labels.canon_for_series(str(c), ser96) or str(c) for c in sc96["top_code"]], dtype=object)

        hi96 = np.flatnonzero(keep96 & (p96 >= 0.25))
        lo96 = np.flatnonzero(keep96 & (p96 < 0.25))
        rng.shuffle(hi96)
        rng.shuffle(lo96)
        added_hi = 0
        for i in hi96:
            if added_hi >= 20:
                break
            if _add(ser96, sh96[i], wx96[i], wy96[i], px96[i], py96[i], int(i), str(c96[i]), "cross_era"):
                added_hi += 1
                n_s4 += 1
        added_lo = 0
        for i in lo96:
            if added_lo >= 20:
                break
            if _add(ser96, sh96[i], wx96[i], wy96[i], px96[i], py96[i], int(i), str(c96[i]), "cross_era"):
                added_lo += 1
                n_s4 += 1

    # Render crops grouped by (series, sheet) for fast single-pass sheet loading
    by_ss: dict[tuple[str, str], list[dict]] = {}
    for c in selected:
        by_ss.setdefault((c["series"], c["sheet"]), []).append(c)

    rendered: list[dict] = []
    for (ser, sh), items in sorted(by_ss.items()):
        ink_u8, _, tr = load_ink_and_transform(ser, sh)
        for c in items:
            out_p = OUT_DIR / c["img"]
            if _render_crop(ink_u8, tr, c["wx"], c["wy"], out_p):
                rendered.append(c)

    # Shuffle blindly across all 4 strata so the labeler has ZERO expectation bias!
    perm = rng.permutation(len(rendered))
    rendered = [rendered[int(i)] for i in perm]

    MANIFEST.write_text(json.dumps(rendered, indent=1) + "\n")
    counts = {st: sum(1 for c in rendered if c["stratum"] == st) for st in ("exhaustive_sheet", "flagged_audit", "missed_outside", "cross_era")}
    print(f"Built Arrow Benchmark queue: {len(rendered)} cases {counts} in {time.perf_counter()-t0:.1f}s -> {MANIFEST}", flush=True)
    return rendered


if __name__ == "__main__":
    build_queue()
