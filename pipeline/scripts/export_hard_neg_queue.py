"""Mine high-value citywide false-positive suspects (`OS`, `P`, etc. with no matching April-2000
district within 120 ft and not already audited) and prepend them as `source="hard_neg_batch3"`
into `pipeline/data/hand-label-queues/cases_ocr_audit.json` for fast review in `label_server.py`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import Point

from sfzmaps import config
from sfzmaps.zonereader import codes, grid, paths, prints as pr_mod
from sfzmaps.zonereader.codenet import data as data_mod

QUEUE_DIR = config.DATA_DIR / "hand-label-queues"
IMG_DIR = QUEUE_DIR / "ocr_audit"
OUT_JSON = QUEUE_DIR / "cases_ocr_audit.json"

CROP_PX = 512
FT_PER_PX = 1.25
SOURCE_TAG = "hard_neg_batch3"


def _item_id(series: str, sheet: str, wx: float, wy: float, source: str) -> str:
    key = f"{series}|{sheet}|{wx:.1f}|{wy:.1f}|{source}"
    return f"{series}_{hashlib.sha1(key.encode()).hexdigest()[:10]}"


def _extract_paper_crop(ink_u8: np.ndarray, tr, wx: float, wy: float) -> np.ndarray:
    h, w = ink_u8.shape
    half = (CROP_PX - 1) * 0.5 * FT_PER_PX
    wpts = np.array([[wx - half, wy + half], [wx + half, wy + half], [wx - half, wy - half], [wx + half, wy - half]], dtype=np.float64)
    ppts = np.asarray(tr.to_pixel(wpts), dtype=np.float64)
    if not np.all(np.isfinite(ppts)):
        return np.full((CROP_PX, CROP_PX), 255, dtype=np.uint8)
    x0 = max(0, int(np.floor(ppts[:, 0].min())) - 4)
    y0 = max(0, int(np.floor(ppts[:, 1].min())) - 4)
    x1 = min(w, int(np.ceil(ppts[:, 0].max())) + 5)
    y1 = min(h, int(np.ceil(ppts[:, 1].max())) + 5)
    if x1 <= x0 or y1 <= y0:
        return np.full((CROP_PX, CROP_PX), 255, dtype=np.uint8)
    M = cv2.getAffineTransform((ppts[:3] - np.array([x0, y0])).astype(np.float32), np.array([[0.0, 0.0], [CROP_PX - 1.0, 0.0], [0.0, CROP_PX - 1.0]], dtype=np.float32))
    warped = cv2.warpAffine(ink_u8[y0:y1, x0:x1], M, (CROP_PX, CROP_PX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (255 - warped).astype(np.uint8)


def main(max_height: int = 45, max_zoning: int = 35) -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(config.INPUTS_DIR / "zoning-2000" / "april2000.geojson.gz", "rt") as f:
        gt = gpd.GeoDataFrame.from_features(json.load(f)["features"], crs="EPSG:4326").to_crs("EPSG:2227")

    aud_csv = config.INPUTS_DIR / "hand-labels-training" / "ocr_training_boxes.csv"
    aud_pts: dict[tuple[str, str], list[tuple[float, float]]] = {}
    aud_ids: set[str] = set()
    if aud_csv.is_file():
        adf = pd.read_csv(aud_csv)
        aud_ids = {str(x) for x in adf["id"].dropna().tolist()}
        for _, r in adf.iterrows():
            wx_a = float(r["cx_ft"]) if pd.notna(r.get("cx_ft")) else float(r["orig_wx"])
            wy_a = float(r["cy_ft"]) if pd.notna(r.get("cy_ft")) else float(r["orig_wy"])
            aud_pts.setdefault((str(r["series"]), str(r["sheet"])), []).append((wx_a, wy_a))

    existing: list[dict] = json.loads(OUT_JSON.read_text()) if OUT_JSON.is_file() else []
    # Preserve any already-audited `hard_neg_batch3` entries; strip only unreviewed ones before rebuilding
    existing = [c for c in existing if c.get("source") != SOURCE_TAG or str(c.get("id")) in aud_ids]
    existing_ids = {str(c["id"]) for c in existing}
    # Also exclude points already present anywhere in the existing audit queue so we never duplicate unreviewed items
    for c in existing:
        if c.get("orig_wx") is not None and c.get("orig_wy") is not None:
            aud_pts.setdefault((str(c["series"]), str(c["sheet"])), []).append(
                (float(c["orig_wx"]), float(c["orig_wy"]))
            )

    picked: list[dict] = []
    for ser, col, cap in (
        ("2000-digital-height", "height_lim", max_height),
        ("2000-digital-zoning", "zoning", max_zoning),
    ):
        pr = pr_mod.load_prints(ser)
        sc = np.load(paths.zonereader_dir(ser) / "codenet" / "scores.npz", allow_pickle=False)
        p_not = sc["p_not"].astype(np.float32)
        tc = sc["top_code"].astype(str)
        tp = sc["top_prob"].astype(np.float32)
        pl = sc["p_leader"].astype(np.float32)
        keep_idx = np.flatnonzero((p_not < 0.50) & (pl < 0.50) & (tc != ""))

        # 250 ft GT match radius catches street-centerline and park-edge codes without flagging real labels
        geoms = [Point(float(pr["x"].iloc[i]), float(pr["y"].iloc[i])).buffer(250.0) for i in keep_idx]
        pts_buf = gpd.GeoDataFrame({"idx": keep_idx}, geometry=geoms, crs="EPSG:2227")
        joined = gpd.sjoin(pts_buf, gt[[col, "geometry"]], how="left", predicate="intersects")
        gt_by_idx: dict[int, set[str]] = {}
        for idx_v, raw_v in zip(joined["idx"].to_numpy(), joined[col].fillna("").astype(str).to_numpy()):
            s = raw_v.strip().upper()
            if not s or s in ("NAN", "NONE"):
                continue
            gt_set = gt_by_idx.setdefault(int(idx_v), set())
            full_c = codes.canon_for_series(s, ser)
            if full_c:
                gt_set.add(full_c)
            for p in s.split("/"):
                pc = codes.canon_for_series(p, ser)
                if pc:
                    gt_set.add(pc)

        cands: list[dict] = []
        for i in keep_idx:
            i_int = int(i)
            pred = codes.canon_for_series(str(tc[i_int]), ser)
            if pred in gt_by_idx.get(i_int, set()):
                continue
            prob_v = float(tp[i_int])
            pnot_v = float(p_not[i_int])
            # Parks/plazas/waterfront lack parcel polygons in `april2000.geojson.gz`, so high-confidence
            # `OS` / `P` prints there look "unmatched" even though they are genuine printed codes.
            if pred in ("OS", "P") and prob_v >= 0.88 and pnot_v < 0.08:
                continue
            wx = float(pr["x"].iloc[i_int])
            wy = float(pr["y"].iloc[i_int])
            sh = str(pr["sheet"].iloc[i_int])
            if any((wx - ax) ** 2 + (wy - ay) ** 2 <= 120.0 ** 2 for ax, ay in aud_pts.get((ser, sh), ())):
                continue
            ofold = int(grid.ocr_fold_of(np.array([[wx, wy]]))[0])
            # Rank by highest uncertainty (`p_not + (1 - prob)`), plus boost for multi-word title-block
            # hallucinations (e.g. `WEST PORTAL AVENUE` / `NORTH BEACH` with no GT within 250 ft).
            multi_boost = 0.55 if (" " in pred or "-" in pred and len(pred) >= 8) else 0.0
            score = pnot_v + (1.0 - prob_v) + multi_boost
            cands.append({
                "series": ser, "sheet": sh, "wx": wx, "wy": wy, "fold": ofold,
                "pred": pred, "prob": prob_v, "p_not": pnot_v,
                "score": score, "is_height": "height" in ser,
            })

        # Stratify evenly across all 4 spatial folds while enforcing 120 ft separation inside the batch!
        cands.sort(key=lambda d: -d["score"])
        by_f: dict[int, list[dict]] = {0: [], 1: [], 2: [], 3: []}
        for d in cands:
            by_f[d["fold"]].append(d)
        sel_ser: list[dict] = []

        def _too_close(cand: dict) -> bool:
            sh_c, wx_c, wy_c = cand["sheet"], cand["wx"], cand["wy"]
            return any(
                s["sheet"] == sh_c and (wx_c - s["wx"]) ** 2 + (wy_c - s["wy"]) ** 2 <= 120.0 ** 2
                for s in sel_ser
            )

        per_f = max(1, cap // 4)
        for fi in range(4):
            got_f = 0
            for d in by_f[fi]:
                if got_f >= per_f:
                    break
                if _too_close(d):
                    continue
                sel_ser.append(d)
                got_f += 1
        # Top up remainder by score
        for d in cands:
            if len(sel_ser) >= cap:
                break
            if not _too_close(d):
                sel_ser.append(d)
        print(f"{ser}: {len(cands)} unmatched kept candidates -> selected {len(sel_ser)} (by fold: {[sum(d['fold']==f for d in sel_ser) for f in range(4)]})")
        picked.extend(sel_ser)

    # Render crisp 512x512 crops grouped by (series, sheet)
    new_cases: list[dict] = []
    by_ss: dict[tuple[str, str], list[dict]] = {}
    for d in picked:
        by_ss.setdefault((d["series"], d["sheet"]), []).append(d)
    for (ser, sh), items in by_ss.items():
        ink_u8, _, tr = data_mod.load_ink_and_transform(ser, sh)
        for d in items:
            cid = _item_id(ser, sh, d["wx"], d["wy"], SOURCE_TAG)
            while cid in existing_ids:
                cid += "x"
            existing_ids.add(cid)
            img_path = IMG_DIR / f"{cid}.png"
            if not img_path.is_file():
                paper = _extract_paper_crop(ink_u8, tr, d["wx"], d["wy"])
                tmp = img_path.with_name(f".{img_path.stem}.{os.getpid()}.tmp.png")
                Image.fromarray(paper, mode="L").save(tmp, format="PNG", optimize=True)
                os.replace(tmp, img_path)
            q = int(grid.quarter_of(np.array([[d["wx"], d["wy"]]]))[0])
            new_cases.append({
                "id": cid,
                "series": ser,
                "sheet": sh,
                "quarter": paths.QUARTERS[q],
                "source": SOURCE_TAG,
                "audited": False,
                "is_height": bool(d["is_height"]),
                "orig_is_code": 1,
                "orig_code": d["pred"],
                "orig_wx": round(d["wx"], 2),
                "orig_wy": round(d["wy"], 2),
                "orig_rot_deg": 0,
                "crop_px": CROP_PX,
                "ft_per_px": FT_PER_PX,
                "img": f"ocr_audit/{cid}.png",
                "model_code": d["pred"],
                "model_prob": round(d["prob"], 3),
                "model_p_not": round(d["p_not"], 3),
                "suspect": True,
                "suspect_score": round(8.0 + d["score"], 3),
            })

    new_cases.sort(key=lambda d: (-d["suspect_score"], d["id"]))
    merged = new_cases + existing
    tmp_j = OUT_JSON.with_name(f".{OUT_JSON.name}.{os.getpid()}.tmp")
    tmp_j.write_text(json.dumps(merged, indent=1) + "\n")
    os.replace(tmp_j, OUT_JSON)
    print(f"Prepended {len(new_cases)} '{SOURCE_TAG}' items -> {OUT_JSON} (total {len(merged)})")


if __name__ == "__main__":
    main()
