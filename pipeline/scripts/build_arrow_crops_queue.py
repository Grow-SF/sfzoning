"""Build the zero-leakage multi-era Exhaustive Arrow Crops labeling queue for Tab 6 (`Exhaustive Arrows`)
of `scripts/label_server.py`.

Each crop defines a `768 x 768 ft` (`256 x 256 px` at `3.0 ft/px`) labeled tile, displayed inside a
`960 x 960 ft` (`640 x 640 px`, `1.5 ft/px`) north-up view (`96 ft` context margin on all sides) with a
dashed green frame showing the exact `768 x 768 ft` boundary. The human labels EVERY leader arrow whose TIP
lies inside the green box by clicking `(tip -> owning code source)`, yielding 100% PU-noise-free supervision
for an unconditioned sheet-wide arrow detector!

Strict zero-leakage guarantees:
  - NEVER picks any crop from `2000-digital-zoning-p06` (the frozen exhaustive benchmark sheet).
  - Enforces `>= 750 ft` center-to-point exclusion from EVERY item in
    `pipeline/inputs/hand-labels-training/arrow_benchmark.csv` across ALL series.
  - Balanced across all 4 spatial K-D tree folds (`f0..f3`, 24 crops/fold = 96 crops total) and across
    both digital & scanned zoning + height eras.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from sfzmaps import config
from sfzmaps.zonereader import grid, paths
from sfzmaps.zonereader.codenet import data as data_mod
from sfzmaps.zonereader.codenet.inknet import load_ink_and_transform

OUT_DIR = config.DATA_DIR / "hand-label-queues"
IMG_DIR = OUT_DIR / "arrow_crops"
MANIFEST = OUT_DIR / "cases_arrow_crops.json"
BENCHMARK_CSV = config.INPUTS_DIR / "hand-labels-training" / "arrow_benchmark.csv"

EXHAUSTIVE_BENCH_SHEET = "2000-digital-zoning-p06"
LABEL_BOX_FT = 768.0
VIEW_FOV_FT = 960.0   # 768 ft green box + 96 ft margin on every side
IMG_PX = 640          # 960 / 640 = 1.5 ft/px crisp rendering
BENCH_EXCLUDE_FT = 750.0
SAME_SERIES_MIN_SEP_FT = 520.0

# Target 96 crops (24 per spatial fold f0..f3) across digital + scanned zoning + height maps
SERIES_QUOTAS: list[tuple[str, int]] = [
    ("2000-digital-zoning", 28),
    ("1996-2000-zoning", 24),
    ("1990-1996-zoning", 12),
    ("1980-1990-zoning", 8),
    ("1980", 4),
    ("2000-digital-height", 12),
    ("1996-2000-height", 8),
]


def _stable_id(series: str, sheet: str, wx: float, wy: float) -> str:
    h = hashlib.sha1(f"ac|{series}|{sheet}|{round(wx)}|{round(wy)}".encode("utf-8")).hexdigest()[:10]
    return f"ac_{h}"


def _load_benchmark_xy() -> np.ndarray:
    pts: list[tuple[float, float]] = []
    if BENCHMARK_CSV.is_file():
        with BENCHMARK_CSV.open(newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    pts.append((float(r["wx"]), float(r["wy"])))
                except (KeyError, ValueError):
                    pass
    return np.asarray(pts, dtype=np.float64) if pts else np.empty((0, 2), dtype=np.float64)


def _render_crop(ink_u8: np.ndarray, tr, wx: float, wy: float, out_path: Path) -> tuple[bool, float]:
    """Render `VIEW_FOV_FT` north-up white-paper PNG and return `(ok, ink_frac)` inside the `LABEL_BOX_FT` core."""
    h, w = ink_u8.shape
    fpp = VIEW_FOV_FT / IMG_PX
    half = (IMG_PX - 1) * 0.5 * fpp
    wpts = np.array([
        [wx - half, wy + half],
        [wx + half, wy + half],
        [wx - half, wy - half],
        [wx + half, wy - half],
    ], dtype=np.float64)
    ppts = np.asarray(tr.to_pixel(wpts), dtype=np.float64)
    if not np.all(np.isfinite(ppts)):
        return False, 0.0
    # Ensure the entire `LABEL_BOX_FT` stays cleanly inside the scanned sheet
    margin_px = 12
    if ppts[:, 0].min() < -margin_px or ppts[:, 0].max() > w + margin_px or ppts[:, 1].min() < -margin_px or ppts[:, 1].max() > h + margin_px:
        return False, 0.0
    x0 = max(0, int(math.floor(float(ppts[:, 0].min()))) - 6)
    y0 = max(0, int(math.floor(float(ppts[:, 1].min()))) - 6)
    x1 = min(w, int(math.ceil(float(ppts[:, 0].max()))) + 7)
    y1 = min(h, int(math.ceil(float(ppts[:, 1].max()))) + 7)
    if x1 <= x0 or y1 <= y0:
        return False, 0.0
    sub = 255 - ink_u8[y0:y1, x0:x1]
    M = cv2.getAffineTransform(
        (ppts[:3] - np.array([x0, y0], dtype=np.float64)).astype(np.float32),
        np.array([[0.0, 0.0], [IMG_PX - 1.0, 0.0], [0.0, IMG_PX - 1.0]], dtype=np.float32),
    )
    warped = cv2.warpAffine(sub, M, (IMG_PX, IMG_PX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    pad = int(round((VIEW_FOV_FT - LABEL_BOX_FT) * 0.5 / fpp))
    inner = warped[pad : IMG_PX - pad, pad : IMG_PX - pad]
    ink_frac = float((inner < 180).mean())
    if ink_frac < 0.035 or ink_frac > 0.55:
        return False, ink_frac
    ok = bool(cv2.imwrite(str(out_path), warped))
    return ok, ink_frac


def build_queue(seed: int = 20261226) -> list[dict]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    IMG_DIR.mkdir(parents=True, exist_ok=True)

    bench_xy = _load_benchmark_xy()
    meta, _ = data_mod.load_or_build_human_dataset()
    pos_ldr = meta[meta["has_leader"] == 1][["wx", "wy"]].to_numpy(dtype=np.float64)
    all_pts = meta[["wx", "wy"]].to_numpy(dtype=np.float64)

    def _clear_of_bench(wx: float, wy: float) -> bool:
        if len(bench_xy) == 0:
            return True
        return bool(np.min(np.hypot(bench_xy[:, 0] - wx, bench_xy[:, 1] - wy)) >= BENCH_EXCLUDE_FT)

    selected: list[dict] = []
    for ser, quota in SERIES_QUOTAS:
        per_fold_target = quota // 4
        fold_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        ser_xy: list[tuple[float, float]] = []

        # Load sheets for this series (skipping the frozen exhaustive benchmark sheet)
        sheets_info = []
        for sh in paths.sheet_names(ser):
            if sh == EXHAUSTIVE_BENCH_SHEET:
                continue
            try:
                ink_u8, keep_mask, tr = load_ink_and_transform(ser, sh)
            except Exception:
                continue
            ys_k, xs_k = np.nonzero(keep_mask)
            if len(xs_k) < 1000:
                continue
            sheets_info.append((sh, ink_u8, keep_mask, tr))
        if not sheets_info:
            print(f"WARNING: no sheets loaded for {ser}", flush=True)
            continue

        def _best_sheet(wx: float, wy: float):
            best = None
            best_m = -1.0
            for sh, ink_u8, keep_mask, tr in sheets_info:
                h, w = keep_mask.shape
                px = np.asarray(tr.to_pixel(np.array([[wx, wy]])), dtype=np.float64)[0]
                if not np.all(np.isfinite(px)):
                    continue
                xi, yi = int(round(px[0])), int(round(px[1]))
                if not (220 <= xi < w - 220 and 220 <= yi < h - 220):
                    continue
                if not keep_mask[yi, xi]:
                    continue
                m = float(min(xi, w - 1 - xi, yi, h - 1 - yi))
                if m > best_m:
                    best_m = m
                    best = (sh, ink_u8, tr)
            return best

        def _far_from_selected(wx: float, wy: float) -> bool:
            return all(math.hypot(wx - ox, wy - oy) >= SAME_SERIES_MIN_SEP_FT for ox, oy in ser_xy)

        def _try_add(wx: float, wy: float, pool_tag: str, need_fold: int | None = None) -> bool:
            ofold = int(grid.ocr_fold_of(np.array([[wx, wy]]))[0])
            if need_fold is not None and ofold != need_fold:
                return False
            if fold_counts[ofold] >= per_fold_target:
                return False
            if not _clear_of_bench(wx, wy) or not _far_from_selected(wx, wy):
                return False
            bs = _best_sheet(wx, wy)
            if bs is None:
                return False
            sh, ink_u8, tr = bs
            cid = _stable_id(ser, sh, wx, wy)
            out_p = IMG_DIR / f"{cid}.png"
            ok, ink_frac = _render_crop(ink_u8, tr, wx, wy, out_p)
            if not ok:
                return False
            fold_counts[ofold] += 1
            ser_xy.append((wx, wy))
            selected.append({
                "id": cid,
                "series": ser,
                "sheet": sh,
                "wx": round(float(wx), 1),
                "wy": round(float(wy), 1),
                "ocr_fold": ofold,
                "quarter": int(grid.quarter_of(np.array([[wx, wy]]))[0]),
                "label_box_ft": LABEL_BOX_FT,
                "fov_ft": VIEW_FOV_FT,
                "pool": pool_tag,
                "ink_frac": round(ink_frac, 3),
                "img": f"arrow_crops/{cid}.png",
            })
            return True

        # ~60% arrow-rich seeds (existing leader world coords + random ±250 ft offset so arrows land anywhere in box)
        n_rich_per_fold = max(1, int(round(per_fold_target * 0.60)))
        for fi in range(4):
            rich_added = 0
            order_pos = rng.permutation(len(pos_ldr))
            for idx_p in order_pos:
                if rich_added >= n_rich_per_fold:
                    break
                wx = float(pos_ldr[idx_p, 0] + rng.uniform(-250.0, 250.0))
                wy = float(pos_ldr[idx_p, 1] + rng.uniform(-250.0, 250.0))
                if _try_add(wx, wy, "arrow_rich", need_fold=fi):
                    rich_added += 1

        # Remaining ~40% from diverse mapped dense urban blocks (real 0-arrow / hard-negative coverage!)
        order_all = rng.permutation(len(all_pts))
        for idx_a in order_all:
            if sum(fold_counts.values()) >= quota:
                break
            wx = float(all_pts[idx_a, 0] + rng.uniform(-350.0, 350.0))
            wy = float(all_pts[idx_a, 1] + rng.uniform(-350.0, 350.0))
            _try_add(wx, wy, "dense_bg")

        # Fallback: sample random mapped pixels directly on sheets if any fold still short
        for _attempt in range(800):
            if sum(fold_counts.values()) >= quota:
                break
            sh, ink_u8, keep_mask, tr = sheets_info[int(rng.integers(len(sheets_info)))]
            h, w = keep_mask.shape
            px = float(rng.uniform(240, w - 240))
            py = float(rng.uniform(240, h - 240))
            if not keep_mask[int(py), int(px)]:
                continue
            wxy = np.asarray(tr.to_world(np.array([[px, py]])), dtype=np.float64)[0]
            if np.all(np.isfinite(wxy)):
                _try_add(float(wxy[0]), float(wxy[1]), "dense_bg")

        print(f"  {ser:22s}: {sum(fold_counts.values()):2d}/{quota} crops (folds={fold_counts})", flush=True)

    # Shuffle blindly so arrow-rich and arrow-free crops are interleaved randomly!
    perm = rng.permutation(len(selected))
    shuffled = [selected[int(i)] for i in perm]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(shuffled, indent=1) + "\n")
    print(f"Built Exhaustive Arrow Crops queue: {len(shuffled)} crops in {time.perf_counter()-t0:.1f}s -> {MANIFEST}", flush=True)
    return shuffled


if __name__ == "__main__":
    build_queue()
