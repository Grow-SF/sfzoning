"""Build 48 multi-block neighborhood tiles (`1000 x 1000 ft` at canonical `2.5 ft/px`, `400 x 400 px`) across
`1921`, `1929`, `1935`, and `1948` for dense area-level hand labeling of `PatternNet`.

Every tile starts 100% blank (no pre-filled labels). Existing rough geometry/texture stats are used ONLY to ensure
the 48 tiles span all four geographic quarters (`NW`, `NE`, `SW`, `SE`) and all six zoning fill patterns
(`1R`, `2R`, `C`, `LI`, `HI`, `U`) plus multi-district boundaries.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
from PIL import Image

from sfzmaps import config
from sfzmaps.find import pages
from sfzmaps.zonereader import grid, lots as lots_mod, paths
from sfzmaps.zonereader.pattern import data as pdata
from sfzmaps.zonereader.pattern.model import CLASSES, TARGET_FT_PER_PX

TILE_PX = 400  # 400 px * 2.5 ft/px = 1000 ft x 1000 ft
HALF = TILE_PX // 2
OUT_IMG_DIR = config.DATA_DIR / "hand-label-queues" / "pattern_areas"
OUT_JSON = config.DATA_DIR / "hand-label-queues" / "cases_pattern_areas.json"
META_DIR = config.INPUTS_DIR / "hand-labels-training" / "pattern_areas"


def _candidate_windows_for_era(era: str, lots_, blklots: np.ndarray) -> list[dict]:
    """Scan all sheets of `era` on a 300-px grid and score windows for ink clarity, quarter purity, and diversity."""
    pub = pdata.load_published_era_classes(era, blklots)  # used ONLY for sampling diversity, NEVER as labels!
    q_lot = lots_.quarter.astype(np.int8)
    lot_grid = lots_.lot
    gh, gw = lot_grid.shape

    cands: list[dict] = []
    for _, sh in pages.sheets(era):
        if not (config.DATA_DIR / "warp" / era / sh / "transform.json").is_file():
            continue
        d = pdata.normalize_sheet_channels(era, sh)
        lum = d["lum"]
        kp = d["keep"]
        kpp = d["keep_printed"]
        nh, nw = lum.shape
        scale = float(d["scale"])
        tr = d["transform"]
        ci, ri = pdata.sheet_grid_coords(tr, nh, nw, scale, stride=2)
        in_g = (ci >= 0) & (ci < gw) & (ri >= 0) & (ri < gh)
        lid_sub = np.where(in_g, lot_grid[np.clip(ri, 0, gh - 1), np.clip(ci, 0, gw - 1)], -1)

        step = 260
        for y0 in range(40, nh - TILE_PX - 40, step):
            for x0 in range(40, nw - TILE_PX - 40, step):
                kp_win = kp[y0 : y0 + TILE_PX, x0 : x0 + TILE_PX]
                kpp_win = kpp[y0 : y0 + TILE_PX, x0 : x0 + TILE_PX]
                if float(kp_win.mean()) < 0.96 or float(kpp_win.mean()) < 0.72:
                    continue
                ls = lid_sub[y0 // 2 : (y0 + TILE_PX) // 2, x0 // 2 : (x0 + TILE_PX) // 2]
                valid = ls[ls >= 0]
                if len(valid) < 8000:
                    continue
                qs = q_lot[valid]
                q_counts = np.bincount(qs, minlength=4)
                dom_q = int(q_counts.argmax())
                if q_counts[dom_q] / max(len(valid), 1) < 0.92:
                    continue  # avoid straddling quarter fold boundary!

                # Rough class-mix counts strictly for choosing diverse neighborhoods (never shown or stored as labels)
                cls = pub[valid]
                cls_ok = cls[cls < len(CLASSES)]
                cc = np.bincount(cls_ok, minlength=len(CLASSES)) if len(cls_ok) else np.zeros(len(CLASSES), int)
                fracs = cc / max(len(cls_ok), 1)
                n_present = int((fracs >= 0.08).sum())

                # Center in world coords
                cx_orig = (x0 + HALF) / scale
                cy_orig = (y0 + HALF) / scale
                w_ctr = tr.to_world(np.array([[cx_orig, cy_orig]], float))[0]

                cands.append({
                    "era": era,
                    "sheet": sh,
                    "x0": int(x0),
                    "y0": int(y0),
                    "quarter": dom_q,
                    "wx": float(w_ctr[0]),
                    "wy": float(w_ctr[1]),
                    "fracs": fracs,
                    "n_present": n_present,
                    "ink_frac": float((lum[y0 : y0 + TILE_PX, x0 : x0 + TILE_PX] < 170).mean()),
                })
    return cands


def _select_era_tiles(era: str, cands: list[dict], per_quarter: int = 3) -> list[dict]:
    """Pick `4 * per_quarter = 12` spatially separated tiles covering all 4 quarters and all 6 patterns."""
    chosen: list[dict] = []
    min_dist_ft = 1800.0

    def far_enough(c: dict) -> bool:
        for ch in chosen:
            if np.hypot(c["wx"] - ch["wx"], c["wy"] - ch["wy"]) < min_dist_ft:
                return False
        return True

    # Pass 1: Guarantee rare classes (U=5, HI=4, LI=3, C=2, 2R=1, 1R=0) with multi-class boundaries
    # Track quarter quotas
    q_need = {0: per_quarter, 1: per_quarter, 2: per_quarter, 3: per_quarter}
    # Priority order: rare classes first so U, HI, LI get strong coverage in every era!
    for target_cls in [5, 4, 3, 5, 4, 3, 2, 1, 0, 2, 1, 0]:
        best = None
        best_score = -1.0
        for c in cands:
            if q_need[c["quarter"]] <= 0:
                continue
            if not far_enough(c):
                continue
            f = float(c["fracs"][target_cls])
            if f < 0.05:
                continue
            # Prefer tiles with a healthy share of target_cls AND a real district boundary (n_present >= 2)
            score = min(f, 0.55) * 2.0 + 0.35 * min(c["n_present"], 3)
            if score > best_score:
                best_score = score
                best = c
        if best is not None:
            chosen.append(best)
            q_need[best["quarter"]] -= 1

    # Pass 2: Fill any remaining quarter slots with highest multi-class boundary variety
    for q in range(4):
        while q_need[q] > 0:
            pool = [c for c in cands if c["quarter"] == q and far_enough(c)]
            if not pool:
                break
            pool.sort(key=lambda c: (c["n_present"], c["ink_frac"]), reverse=True)
            chosen.append(pool[0])
            q_need[q] -= 1

    return chosen


def main() -> None:
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    META_DIR.mkdir(parents=True, exist_ok=True)

    lots_ = lots_mod.load_lots("2000-digital-zoning")
    tbl = gpd.read_parquet(paths.zonereader_dir("2000-digital-zoning") / "lots" / "table.parquet")
    blklots = tbl["blklot"].astype(str).values

    all_tiles: list[dict] = []
    sheet_cache: dict[tuple[str, str], dict] = {}
    idx = 0

    for era in paths.PATTERN_SERIES:
        cands = _candidate_windows_for_era(era, lots_, blklots)
        selected = _select_era_tiles(era, cands, per_quarter=3)
        print(f"{era}: {len(cands)} candidates -> selected {len(selected)} tiles "
              f"(quarters {[sum(1 for t in selected if t['quarter'] == q) for q in range(4)]})")

        # Sort selected nicely by quarter then sheet
        selected.sort(key=lambda t: (t["quarter"], t["sheet"], t["y0"], t["x0"]))
        for t in selected:
            key = (era, t["sheet"])
            if key not in sheet_cache:
                sheet_cache[key] = pdata.normalize_sheet_channels(era, t["sheet"])
            d = sheet_cache[key]
            x0, y0 = t["x0"], t["y0"]
            lum_crop = d["lum"][y0 : y0 + TILE_PX, x0 : x0 + TILE_PX]
            tid = f"area_{era}_{idx:03d}"
            idx += 1

            # Save crisp RGB PNG (zero heuristic pre-polygons — trained PatternNet proposes areas in round 2)
            img_rel = f"pattern_areas/{tid}.png"
            Image.fromarray(lum_crop, mode="L").convert("RGB").save(config.DATA_DIR / "hand-label-queues" / img_rel)

            # Store world corners too for full reproducibility
            sc = float(d["scale"])
            tr = d["transform"]
            w_corners = tr.to_world(np.array([
                [x0 / sc, y0 / sc],
                [(x0 + TILE_PX) / sc, (y0 + TILE_PX) / sc],
            ], float))

            all_tiles.append({
                "id": tid,
                "series": era,
                "sheet": t["sheet"],
                "quarter": int(t["quarter"]),
                "x0": int(x0),
                "y0": int(y0),
                "size_px": TILE_PX,
                "ft_per_px": TARGET_FT_PER_PX,
                "wx": round(t["wx"], 1),
                "wy": round(t["wy"], 1),
                "wx0": round(float(w_corners[0, 0]), 1),
                "wy0": round(float(w_corners[0, 1]), 1),
                "wx1": round(float(w_corners[1, 0]), 1),
                "wy1": round(float(w_corners[1, 1]), 1),
                "img": img_rel,
            })

    # Interleave eras so user sees 1921, 1929, 1935, 1948 evenly right from the start!
    by_era = {e: [t for t in all_tiles if t["series"] == e] for e in paths.PATTERN_SERIES}
    ordered: list[dict] = []
    max_len = max(len(v) for v in by_era.values())
    for k in range(max_len):
        for e in paths.PATTERN_SERIES:
            if k < len(by_era[e]):
                ordered.append(by_era[e][k])

    OUT_JSON.write_text(json.dumps(ordered, indent=1) + "\n")
    # Also commit the tile coordinate metadata next to the masks in inputs/hand-labels-training/pattern_areas/
    (META_DIR / "tiles.json").write_text(json.dumps(ordered, indent=1) + "\n")
    print(f"Wrote {len(ordered)} dense area tiles -> {OUT_JSON} and {META_DIR / 'tiles.json'}")


if __name__ == "__main__":
    main()
