"""Generate the three high-leverage hand-labeling queues (zero LLM labels used as ground truth):
  1. Pattern Blocks (~300 parcels across 1921, 1929, 1935, 1948)
  2. Leader Arrows  (~250 prints across 1960, 1975, 1980, 1990-1996, 2000, 2000-digital-height)
  3. Printed Codes  (~400 crops across 1960..1996 zoning and 1980..2000 height)

Writes crops + case manifests to `pipeline/data/hand-label-queues/` (git-ignored).
The labeling server (`pipeline/scripts/label_server.py`) saves human answers directly into
`pipeline/inputs/hand-labels-training/{pattern_blocks,leader_arrows,code_crops}.csv` (git-tracked).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from sfzmaps import config
from sfzmaps.find import pages
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import benchmark, grid, lots as lots_mod, page as page_mod, paths
from sfzmaps.zonereader.codenet.data import load_ink_and_transform


def _extract_close_wide_crops(
    ink_u8: np.ndarray,
    tr: SheetTransform,
    wx: float,
    wy: float,
    size: int = 184,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract north-up close (`2.5 ft/px`) and wide (`5.0 ft/px`) grayscale crops for human labeling."""
    h, w = ink_u8.shape
    dst3 = np.array([[0.0, 0.0], [size - 1.0, 0.0], [0.0, size - 1.0]], dtype=np.float32)
    crops = []
    for scale_ft in (2.5, 5.0):
        half = (size * 0.5 - 0.5) * scale_ft
        wpts = np.array([[wx - half, wy + half], [wx + half, wy + half], [wx - half, wy - half], [wx + half, wy - half]], dtype=np.float64)
        ppts = np.asarray(tr.to_pixel(wpts), dtype=np.float64)
        out = np.zeros((size, size), dtype=np.uint8)
        if np.all(np.isfinite(ppts)):
            x0, y0 = max(0, int(math.floor(float(ppts[:, 0].min()))) - 4), max(0, int(math.floor(float(ppts[:, 1].min()))) - 4)
            x1, y1 = min(w, int(math.ceil(float(ppts[:, 0].max()))) + 5), min(h, int(math.ceil(float(ppts[:, 1].max()))) + 5)
            if x1 > x0 and y1 > y0:
                M = cv2.getAffineTransform((ppts[:3] - np.array([x0, y0], dtype=np.float64)).astype(np.float32), dst3)
                out = cv2.warpAffine(ink_u8[y0:y1, x0:x1], M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        crops.append(out)
    return crops[0], crops[1]

OUT_DIR = config.DATA_DIR / "hand-label-queues"
RNG = np.random.default_rng(20261218)


def _best_sheet_for_point(series: str, wx: float, wy: float, sheet_meta: list[tuple[str, SheetTransform, np.ndarray]]) -> tuple[str, SheetTransform, np.ndarray, float, float] | None:
    best = None
    best_margin = -1.0
    for sh, tr, keep in sheet_meta:
        h, w = keep.shape
        px = np.asarray(tr.to_pixel(np.array([[wx, wy]])), dtype=np.float64)[0]
        if not np.all(np.isfinite(px)):
            continue
        xi, yi = int(round(px[0])), int(round(px[1]))
        if not (40 <= xi < w - 40 and 40 <= yi < h - 40):
            continue
        if not keep[yi, xi]:
            continue
        margin = float(min(xi, w - 1 - xi, yi, h - 1 - yi))
        if margin > best_margin:
            best_margin = margin
            best = (sh, tr, keep, float(px[0]), float(px[1]))
    return best


def _render_pattern_crop(
    img_gray: np.ndarray,
    tr: SheetTransform,
    geom,
    wx: float,
    wy: float,
    out_clean: Path,
    out_marked: Path,
    size: int = 448,
    ft_per_px: float = 2.0,
) -> bool:
    """Render crisp north-up scan crop (896x896 ft at 2.0 ft/px) with & without red parcel outline."""
    h, w = img_gray.shape[:2]
    half = (size - 1) * 0.5 * ft_per_px
    world_pts = np.array([
        [wx - half, wy + half],
        [wx + half, wy + half],
        [wx - half, wy - half],
        [wx + half, wy - half],
    ], dtype=np.float64)
    px_pts = np.asarray(tr.to_pixel(world_pts), dtype=np.float64)
    if not np.all(np.isfinite(px_pts)):
        return False
    x0 = max(0, int(np.floor(px_pts[:, 0].min())) - 6)
    y0 = max(0, int(np.floor(px_pts[:, 1].min())) - 6)
    x1 = min(w, int(np.ceil(px_pts[:, 0].max())) + 7)
    y1 = min(h, int(np.ceil(px_pts[:, 1].max())) + 7)
    if x1 <= x0 or y1 <= y0:
        return False
    sub = img_gray[y0:y1, x0:x1]
    src_pts = (px_pts[:3] - np.array([x0, y0], dtype=np.float64)).astype(np.float32)
    dst_pts = np.array([[0.0, 0.0], [size - 1.0, 0.0], [0.0, size - 1.0]], dtype=np.float32)
    M = cv2.getAffineTransform(src_pts, dst_pts)
    warped = cv2.warpAffine(sub, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    rgb = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(str(out_clean), rgb)

    marked = rgb.copy()
    for poly in [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and not g.is_empty]:
        coords = shapely.get_coordinates(poly.exterior)
        u = (coords[:, 0] - (wx - half)) / ft_per_px
        v = ((wy + half) - coords[:, 1]) / ft_per_px
        pts = np.rint(np.column_stack([u, v])).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(marked, [pts], isClosed=True, color=(0, 0, 235), thickness=2, lineType=cv2.LINE_AA)
    cv2.imwrite(str(out_marked), marked)
    return True


def build_pattern_queue() -> list[dict]:
    """Queue 1: 300 high-leverage parcels across 1921 (U/HI/LI/C gaps), 1929, 1935, and 1948."""
    t0 = time.perf_counter()
    img_dir = OUT_DIR / "pattern"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Exclude blocks already hand-labeled in code-check-1921*
    existing_1921_blocks = set(benchmark.load_1921_answers()["block"].astype(str).tolist())

    # Load canonical parcel geometries once
    gdf0 = gpd.read_file(config.OUT_DIR / "1921" / "districts" / "parcels.fgb").to_crs(2227)
    gdf0["block"] = gdf0["blklot"].astype(str).str[:4]
    centroids = lots_mod.lot_centroids(gdf0.geometry.values)
    gdf0["wx"] = centroids[:, 0]
    gdf0["wy"] = centroids[:, 1]
    gdf0["quarter"] = grid.quarter_of(centroids)
    gdf0["area"] = gdf0.geometry.area.values
    # Prefer readable normal-sized parcels (not tiny 200 sqft slivers)
    geom_ok = np.isfinite(gdf0["wx"]) & (gdf0["area"] >= 1500.0) & (gdf0["area"] <= 200000.0)
    b2row = {str(b): i for i, b in enumerate(gdf0["blklot"].astype(str).values)}

    quotas = {
        "1921": {"U": 20, "HI": 18, "LI": 12, "C": 10},
        "1929": {"1R": 12, "2R": 12, "C": 14, "LI": 14, "HI": 16, "U": 12},
        "1935": {"1R": 12, "2R": 12, "C": 14, "LI": 14, "HI": 16, "U": 12},
        "1948": {"1R": 12, "2R": 12, "C": 14, "LI": 14, "HI": 16, "U": 12},
    }

    cases: list[dict] = []
    cid = 0
    for era, cls_quota in quotas.items():
        # Load coarse stratification classes from old parcels.fgb ONLY to balance sampling across classes
        g_era = gdf0 if era == "1921" else gpd.read_file(config.OUT_DIR / era / "districts" / "parcels.fgb", ignore_geometry=True)
        cls_by_row = np.full(len(gdf0), "", dtype=object)
        for b, c in zip(g_era["blklot"].astype(str).values, g_era["code"].astype(str).values):
            ri = b2row.get(b)
            if ri is not None:
                cls_by_row[ri] = c

        # Load sheet transforms and keep masks once per era
        sheet_meta = []
        sheet_imgs: dict[str, np.ndarray] = {}
        for _, sh in pages.sheets(era):
            folder = config.DATA_DIR / "warp" / era / sh
            if not (folder / "transform.json").is_file():
                continue
            tr = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
            img = page_mod.load_page(sh, series=era)
            keep = page_mod.load_crop(sh, shape=img.shape, series=era)
            sheet_meta.append((sh, tr, keep))
            sheet_imgs[sh] = img

        used_blocks = set(existing_1921_blocks) if era == "1921" else set()
        for stratum_cls, n_want in cls_quota.items():
            cand = np.flatnonzero(geom_ok & (cls_by_row == stratum_cls))
            if not len(cand):
                continue
            # Shuffle candidates so we sample across distinct blocks and quarters
            order = RNG.permutation(cand)
            picked = 0
            for ri in order:
                if picked >= n_want:
                    break
                blk = str(gdf0["block"].iat[ri])
                if blk in used_blocks:
                    continue
                wx, wy = float(gdf0["wx"].iat[ri]), float(gdf0["wy"].iat[ri])
                hit = _best_sheet_for_point(era, wx, wy, sheet_meta)
                if hit is None:
                    continue
                sh, tr, _, _, _ = hit
                case_id = f"pat_{cid:04d}"
                clean_p = img_dir / f"{case_id}_clean.png"
                marked_p = img_dir / f"{case_id}_marked.png"
                if not _render_pattern_crop(sheet_imgs[sh], tr, gdf0.geometry.iat[ri], wx, wy, clean_p, marked_p):
                    continue
                used_blocks.add(blk)
                picked += 1
                cid += 1
                cases.append({
                    "id": case_id,
                    "series": era,
                    "sheet": sh,
                    "blklot": str(gdf0["blklot"].iat[ri]),
                    "block": blk,
                    "wx": round(wx, 1),
                    "wy": round(wy, 1),
                    "quarter": int(gdf0["quarter"].iat[ri]),
                    "img_marked": f"pattern/{case_id}_marked.png",
                    "img_clean": f"pattern/{case_id}_clean.png",
                })
        print(f"  Pattern queue [{era}]: {sum(c['series']==era for c in cases)} cases", flush=True)

    # Interleave eras in clean deterministic shuffle so user sees variety (grouped by era? Actually grouping by era
    # makes reading each era's exact hatch style much faster and less error-prone! Keep grouped by era!)
    (OUT_DIR / "cases_pattern.json").write_text(json.dumps(cases, indent=1) + "\n")
    print(f"Built Pattern Queue: {len(cases)} cases in {time.perf_counter()-t0:.1f}s", flush=True)
    return cases


def build_leader_queue() -> list[dict]:
    """Queue 2: 250 stratified leader-arrow crops across 1960, 1975, 1980, 1990-1996, 2000, and 2000-digital-height."""
    t0 = time.perf_counter()
    img_dir = OUT_DIR / "leaders"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Exclude 2000 prints already hand-checked in label_fixes.csv or labeler_answers.json
    existing_2000_px: list[tuple[str, float, float]] = []
    lf = pd.read_csv(config.INPUTS_DIR / "hand-labels-2000" / "label_fixes.csv")
    for _, r in lf.iterrows():
        existing_2000_px.append((str(r["sheet"]), float(r["x"]), float(r["y"])))
    lb_cases = json.loads((config.INPUTS_DIR / "code-check-2000" / "labeler_cases_published.json").read_text())
    lb_ans = json.loads((config.INPUTS_DIR / "code-check-2000" / "labeler_answers.json").read_text())
    lb_list = lb_cases.values() if isinstance(lb_cases, dict) else lb_cases
    for c in lb_list:
        if c["id"] in lb_ans:
            sh = f"2000-digital-zoning-{c['sheet']}" if not str(c["sheet"]).startswith("2000") else str(c["sheet"])
            existing_2000_px.append((sh, float(c["x"]), float(c["y"])))

    quotas = [
        ("1960", 45),
        ("1975", 40),
        ("1980", 40),
        ("1990-1996-zoning", 40),
        ("2000-digital-zoning", 45),
        ("2000-digital-height", 40),
    ]

    cases: list[dict] = []
    cid = 0
    for series, n_want in quotas:
        # Gather candidate print points (x, y in world ft, sheet, street flag)
        rows = []
        pf = paths.zonereader_dir(series) / "prints" / "prints.parquet"
        if pf.is_file():
            df = pd.read_parquet(pf)
            for idx, r in df.iterrows():
                sh = str(r["sheet"])
                px, py = float(r["page_x"]), float(r["page_y"])
                if series == "2000-digital-zoning":
                    if any(esh == sh and np.hypot(ex - px, ey - py) <= 30.0 for esh, ex, ey in existing_2000_px):
                        continue
                # Prioritize street prints and near-border prints (~55% of sample) + regular prints (~45%)
                prio = bool(r["street"]) or (int(r["kind"]) in (1, 2))
                rows.append({"sheet": sh, "wx": float(r["x"]), "wy": float(r["y"]), "page_x": px, "page_y": py,
                             "prio": prio, "print_idx": int(idx)})
        else:
            # Height series: pull candidate label locations from district_labels.json
            for p in sorted((config.WORK_DIR / series).glob("*/district_labels.json")):
                sh = p.parent.name
                wf = config.DATA_DIR / "warp" / series / sh / "transform.json"
                if not wf.is_file():
                    continue
                tr = SheetTransform.from_json(json.loads(wf.read_text()), folder=wf.parent)
                labs = [l for l in json.loads(p.read_text()).get("labels", []) if l.get("kind") == "height"]
                if not labs:
                    continue
                pts = np.array([[float(l["x"]), float(l["y"])] for l in labs], dtype=np.float64)
                wpts = tr.to_world(pts)
                for k, (l, wxy) in enumerate(zip(labs, wpts)):
                    if np.all(np.isfinite(wxy)):
                        rows.append({"sheet": sh, "wx": float(wxy[0]), "wy": float(wxy[1]),
                                     "page_x": float(l["x"]), "page_y": float(l["y"]), "prio": (k % 2 == 0), "print_idx": -1})

        if not rows:
            continue
        prio_rows = [r for r in rows if r["prio"]]
        norm_rows = [r for r in rows if not r["prio"]]
        RNG.shuffle(prio_rows)
        RNG.shuffle(norm_rows)
        n_p = min(len(prio_rows), n_want // 2 + 5)
        n_n = min(len(norm_rows), n_want - n_p)
        selected = prio_rows[:n_p] + norm_rows[:n_n]
        if len(selected) < n_want:
            rest = prio_rows[n_p:] + norm_rows[n_n:]
            selected += rest[: n_want - len(selected)]

        by_sheet: dict[str, list[dict]] = {}
        for r in selected:
            by_sheet.setdefault(r["sheet"], []).append(r)

        for sh, srows in sorted(by_sheet.items()):
            ink_u8, _, tr = load_ink_and_transform(series, sh)
            for r in srows:
                # Extract 512x512 wide crop at 1.25 ft/px -> 640x640 ft (exact ArrowNet ±320 ft FOV at 4x crisp display!)
                h, w = ink_u8.shape
                sz = 512
                scale_ft = 640.0 / sz   # 1.25 ft/px
                half = (sz - 1) * 0.5 * scale_ft
                wx, wy = r["wx"], r["wy"]
                wpts = np.array([[wx - half, wy + half], [wx + half, wy + half], [wx - half, wy - half], [wx + half, wy - half]], float)
                ppts = np.asarray(tr.to_pixel(wpts), float)
                if not np.all(np.isfinite(ppts)):
                    continue
                x0 = max(0, int(np.floor(ppts[:, 0].min())) - 6)
                y0 = max(0, int(np.floor(ppts[:, 1].min())) - 6)
                x1 = min(w, int(np.ceil(ppts[:, 0].max())) + 7)
                y1 = min(h, int(np.ceil(ppts[:, 1].max())) + 7)
                if x1 <= x0 or y1 <= y0:
                    continue
                sub = 255 - ink_u8[y0:y1, x0:x1]  # white paper, black ink
                M = cv2.getAffineTransform((ppts[:3] - np.array([x0, y0])).astype(np.float32),
                                           np.array([[0, 0], [sz - 1, 0], [0, sz - 1]], np.float32))
                warped = cv2.warpAffine(sub, M, (sz, sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
                case_id = f"ldr_{cid:04d}"
                cv2.imwrite(str(img_dir / f"{case_id}.png"), warped)
                q = int(grid.quarter_of(np.array([[wx, wy]]))[0])
                cases.append({
                    "id": case_id,
                    "series": series,
                    "sheet": sh,
                    "wx": round(wx, 1),
                    "wy": round(wy, 1),
                    "page_x": round(r["page_x"], 1),
                    "page_y": round(r["page_y"], 1),
                    "quarter": q,
                    "print_idx": r["print_idx"],
                    "fov_ft": 640.0,
                    "img": f"leaders/{case_id}.png",
                })
                cid += 1
        print(f"  Leader queue [{series:20s}]: {sum(c['series']==series for c in cases)} cases", flush=True)

    (OUT_DIR / "cases_leaders.json").write_text(json.dumps(cases, indent=1) + "\n")
    print(f"Built Leader Queue: {len(cases)} cases in {time.perf_counter()-t0:.1f}s", flush=True)
    return cases


def build_codes_queue() -> list[dict]:
    """Queue 3: 400 stratified printed-code crops across 1960..1996 zoning and 1980..2000 height (plus ~12% non-code
    negatives from terra_boxes so NOT_A_CODE is also hand-verified)."""
    t0 = time.perf_counter()
    img_dir = OUT_DIR / "codes"
    img_dir.mkdir(parents=True, exist_ok=True)

    quotas = [
        ("1960", 55, 8),
        ("1964", 30, 4),
        ("1968", 35, 5),
        ("1972", 35, 5),
        ("1975", 35, 5),
        ("1980", 45, 7),
        ("1980-1990-zoning", 30, 5),
        ("1990-1996-zoning", 35, 5),
        ("1996-2000-zoning", 35, 0),
        ("1980-1990-height", 15, 0),
        ("1990-1996-height", 15, 0),
        ("1996-2000-height", 15, 0),
        ("2000-digital-height", 20, 0),
    ]

    cases: list[dict] = []
    cid = 0
    for series, n_pos, n_neg in quotas:
        candidates = []
        pf = paths.zonereader_dir(series) / "prints" / "prints.parquet"
        if pf.is_file():
            df = pd.read_parquet(pf)
            # Balance across coarse candidate strings from CodeNet scores (purely for diversity; NEVER shown to user!)
            df = df.copy()
            sf = paths.zonereader_dir(series) / "codenet" / "scores.npz"
            if sf.is_file():
                sc = np.load(sf, allow_pickle=True)
                df["_bucket"] = sc["top_code"].astype(str) if len(sc["top_code"]) == len(df) else "all"
            else:
                df["_bucket"] = df["sheet"].astype(str)
            # Sample round-robin across buckets so rare codes (R-1-D, R-3.5, C-3-O, NC-3, SLR, RED, etc.) are well represented!
            groups = {b: RNG.permutation(g.index.values).tolist() for b, g in df.groupby("_bucket") if str(b)}
            bkeys = sorted(groups.keys())
            RNG.shuffle(bkeys)
            picked_idx = []
            while len(picked_idx) < n_pos and groups:
                for bk in list(bkeys):
                    if bk not in groups:
                        continue
                    picked_idx.append(groups[bk].pop())
                    if not groups[bk]:
                        del groups[bk]
                    if len(picked_idx) >= n_pos:
                        break
            for idx in picked_idx:
                r = df.loc[idx]
                candidates.append({"sheet": str(r["sheet"]), "wx": float(r["x"]), "wy": float(r["y"]),
                                   "page_x": float(r["page_x"]), "page_y": float(r["page_y"]), "print_idx": int(idx)})

            # Add low-confidence / rejected detections as hard non-code candidates when n_neg > 0
            if n_neg > 0 and sf.is_file():
                sc = np.load(sf, allow_pickle=True)
                neg_idx = np.flatnonzero(sc["p_not"] >= 0.35) if len(sc["p_not"]) == len(df) else np.empty(0, dtype=np.int64)
                if len(neg_idx):
                    RNG.shuffle(neg_idx)
                    for idx in neg_idx[:n_neg]:
                        r = df.iloc[int(idx)]
                        candidates.append({"sheet": str(r["sheet"]), "wx": float(r["x"]), "wy": float(r["y"]),
                                           "page_x": float(r["page_x"]), "page_y": float(r["page_y"]), "print_idx": -1})
        else:
            # Height series from district_labels.json
            all_h = []
            for p in sorted((config.WORK_DIR / series).glob("*/district_labels.json")):
                sh = p.parent.name
                wf = config.DATA_DIR / "warp" / series / sh / "transform.json"
                if not wf.is_file():
                    continue
                tr = SheetTransform.from_json(json.loads(wf.read_text()), folder=wf.parent)
                labs = [l for l in json.loads(p.read_text()).get("labels", []) if l.get("kind") == "height"]
                if not labs:
                    continue
                wpts = tr.to_world(np.array([[float(l["x"]), float(l["y"])] for l in labs], float))
                for l, wxy in zip(labs, wpts):
                    if np.all(np.isfinite(wxy)):
                        all_h.append({"sheet": sh, "wx": float(wxy[0]), "wy": float(wxy[1]),
                                      "page_x": float(l["x"]), "page_y": float(l["y"]), "bucket": str(l.get("code", ""))})
            groups = {}
            for item in all_h:
                groups.setdefault(item["bucket"], []).append(item)
            for v in groups.values():
                RNG.shuffle(v)
            bkeys = list(groups.keys())
            RNG.shuffle(bkeys)
            while len(candidates) < n_pos and groups:
                for bk in list(bkeys):
                    if bk not in groups:
                        continue
                    it = groups[bk].pop()
                    candidates.append({**it, "print_idx": -1})
                    if not groups[bk]:
                        del groups[bk]
                    if len(candidates) >= n_pos:
                        break

        by_sheet: dict[str, list[dict]] = {}
        for c in candidates:
            by_sheet.setdefault(c["sheet"], []).append(c)

        for sh, srows in sorted(by_sheet.items()):
            ink_u8, _, tr = load_ink_and_transform(series, sh)
            for r in srows:
                raw_close, raw_wide = _extract_close_wide_crops(ink_u8, tr, r["wx"], r["wy"], size=184)
                # Render crisp upscaled white-paper close (280x280) and wide (280x280) crops
                c_close = cv2.resize(255 - raw_close, (280, 280), interpolation=cv2.INTER_CUBIC)
                c_wide = cv2.resize(255 - raw_wide, (280, 280), interpolation=cv2.INTER_CUBIC)
                case_id = f"cod_{cid:04d}"
                cv2.imwrite(str(img_dir / f"{case_id}_close.png"), c_close)
                cv2.imwrite(str(img_dir / f"{case_id}_wide.png"), c_wide)
                q = int(grid.quarter_of(np.array([[r["wx"], r["wy"]]]))[0])
                cases.append({
                    "id": case_id,
                    "series": series,
                    "sheet": sh,
                    "wx": round(r["wx"], 1),
                    "wy": round(r["wy"], 1),
                    "page_x": round(r["page_x"], 1),
                    "page_y": round(r["page_y"], 1),
                    "quarter": q,
                    "print_idx": r["print_idx"],
                    "is_height": series.endswith("-height"),
                    "img_close": f"codes/{case_id}_close.png",
                    "img_wide": f"codes/{case_id}_wide.png",
                })
                cid += 1
        print(f"  Codes queue  [{series:20s}]: {sum(c['series']==series for c in cases)} cases", flush=True)

    (OUT_DIR / "cases_codes.json").write_text(json.dumps(cases, indent=1) + "\n")
    print(f"Built Codes Queue: {len(cases)} cases in {time.perf_counter()-t0:.1f}s", flush=True)
    return cases


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Copy the 4-era pattern legend reference strip if present in scratch (or render fresh)
    leg_src = Path("/Users/sbuss/.gemini/antigravity/brain/e001ea1a-3f3e-41db-be69-bd3ed7785c4b/scratch/poc_pattern_cnn/legend_6classes_4eras.png")
    if leg_src.is_file():
        import shutil
        shutil.copy2(leg_src, OUT_DIR / "legend_6classes_4eras.png")
    p_cases = build_pattern_queue()
    l_cases = build_leader_queue()
    c_cases = build_codes_queue()
    print(f"\nALL THREE QUEUES READY: pattern={len(p_cases)}, leaders={len(l_cases)}, codes={len(c_cases)} (total={len(p_cases)+len(l_cases)+len(c_cases)})")


if __name__ == "__main__":
    main()
