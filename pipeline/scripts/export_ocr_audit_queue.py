"""Export all 1,329 OCR training samples (`is_code in (0, 1)`) into crisp 512x512 north-up crops
(`640 x 640 ft` at `1.25 ft/px`) plus held-out `CodeNet` disagreement flags so the user can inspect,
correct text, draw oriented bounding boxes + exact center points, or drop bad training items in
`label_server.py` (Tab 4: OCR Audit & Boxes).

Outputs:
  pipeline/data/hand-label-queues/ocr_audit/<id>.png
  pipeline/data/hand-label-queues/cases_ocr_audit.json
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from sfzmaps import config
from sfzmaps.find import device as find_device
from sfzmaps.zonereader import grid, paths
from sfzmaps.zonereader.codenet import data as data_mod, spotter as spotter_mod

QUEUE_DIR = config.DATA_DIR / "hand-label-queues"
IMG_DIR = QUEUE_DIR / "ocr_audit"
OUT_JSON = QUEUE_DIR / "cases_ocr_audit.json"

CROP_PX = 512
FT_PER_PX = 1.25   # 512 * 1.25 = 640 ft square window (fits wide rotated codes like 40-X/85-B & NORTH BEACH NCD)


def _item_id(series: str, sheet: str, wx: float, wy: float, source: str) -> str:
    key = f"{series}|{sheet}|{wx:.1f}|{wy:.1f}|{source}"
    h = hashlib.sha1(key.encode()).hexdigest()[:10]
    return f"{series}_{h}"


def _extract_paper_crop(ink_u8: np.ndarray, tr, wx: float, wy: float) -> np.ndarray:
    """Return `(CROP_PX, CROP_PX)` uint8 scan crop (255=white paper, 0=black ink), north-up at `FT_PER_PX`."""
    h, w = ink_u8.shape
    half = (CROP_PX - 1) * 0.5 * FT_PER_PX
    world_pts = np.array([
        [wx - half, wy + half],
        [wx + half, wy + half],
        [wx - half, wy - half],
        [wx + half, wy - half],
    ], dtype=np.float64)
    px_pts = np.asarray(tr.to_pixel(world_pts), dtype=np.float64)
    if not np.all(np.isfinite(px_pts)):
        return np.full((CROP_PX, CROP_PX), 255, dtype=np.uint8)
    x0 = max(0, int(np.floor(px_pts[:, 0].min())) - 4)
    y0 = max(0, int(np.floor(px_pts[:, 1].min())) - 4)
    x1 = min(w, int(np.ceil(px_pts[:, 0].max())) + 5)
    y1 = min(h, int(np.ceil(px_pts[:, 1].max())) + 5)
    if x1 <= x0 or y1 <= y0:
        return np.full((CROP_PX, CROP_PX), 255, dtype=np.uint8)
    sub = ink_u8[y0:y1, x0:x1]
    src_pts = (px_pts[:3] - np.array([x0, y0], dtype=np.float64)).astype(np.float32)
    dst_pts = np.array([[0.0, 0.0], [CROP_PX - 1.0, 0.0], [0.0, CROP_PX - 1.0]], dtype=np.float32)
    M = cv2.getAffineTransform(src_pts, dst_pts)
    warped_ink = cv2.warpAffine(sub, M, (CROP_PX, CROP_PX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return (255 - warped_ink).astype(np.uint8)


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    meta, crops = data_mod.load_or_build_human_dataset()
    keep_idx = np.flatnonzero(meta["is_code"].to_numpy(dtype=np.int64) >= 0)
    sub_meta = meta.iloc[keep_idx].reset_index(drop=True)
    sub_crops = crops[keep_idx]
    N = len(sub_meta)
    print(f"Exporting {N} OCR training samples ({(sub_meta['is_code']==1).sum()} pos, {(sub_meta['is_code']==0).sum()} neg)...", flush=True)

    # 1. Run held-out ZoneSpotter predictions on all N samples so we can surface suspects/disagreements first!
    model_code = np.full(N, "", dtype=object)
    model_prob = np.zeros(N, dtype=np.float32)
    model_pnot = np.ones(N, dtype=np.float32)
    if all((paths.CODENET_MODEL_DIR / f"codenet_{f}.pt").is_file() for f in paths.OCR_FOLDS):
        import torch.nn.functional as F
        dev = torch.device(find_device.default_device())
        models = spotter_mod.load_spotter_models(paths.CODENET_MODEL_DIR, dev)
        f_arr = sub_meta["ocr_fold"].to_numpy(dtype=np.int64)
        half_ft = (spotter_mod.PATCH_PX - 1) * 0.5 * spotter_mod.DETECT_FT_PER_PX
        xs_e = torch.linspace(-half_ft, half_ft, spotter_mod.PATCH_PX, device=dev)
        ys_e = torch.linspace(half_ft, -half_ft, spotter_mod.PATCH_PX, device=dev)
        gy_e, gx_e = torch.meshgrid(ys_e, xs_e, indexing="ij")
        rh = (spotter_mod.RAW_SIZE - 1) * 0.5
        cc_g, cr_g = (gx_e / spotter_mod.CLOSE_FT_PER_PX) / rh, -(gy_e / spotter_mod.CLOSE_FT_PER_PX) / rh
        in_c_e = (cc_g.abs() <= 0.98) & (cr_g.abs() <= 0.98)
        wc_g, wr_g = (gx_e / spotter_mod.WIDE_FT_PER_PX) / rh, -(gy_e / spotter_mod.WIDE_FT_PER_PX) / rh
        ctr = (spotter_mod.PATCH_PX - 1) * 0.5
        with torch.no_grad():
            for ser, sdf in sub_meta.groupby("series"):
                s_idx = sdf.index.to_numpy(dtype=np.int64)
                for fi in range(len(paths.OCR_FOLDS)):
                    m_idx = s_idx[f_arr[s_idx] == fi]
                    if not len(m_idx):
                        continue
                    sp_net, _, cal = models[fi]
                    for s_i in range(0, len(m_idx), 16):
                        sl = m_idx[s_i : s_i + 16]
                        mm = len(sl)
                        raw = torch.from_numpy(sub_crops[sl].astype(np.float32) * (1.0 / 255.0)).to(dev)
                        gc = torch.stack([cc_g, cr_g], -1).unsqueeze(0).expand(mm, -1, -1, -1)
                        gw = torch.stack([wc_g, wr_g], -1).unsqueeze(0).expand(mm, -1, -1, -1)
                        sc = F.grid_sample(raw[:, 2:3] if raw.shape[1] >= 4 else raw[:, 0:1], gc, mode="bilinear", padding_mode="zeros", align_corners=True)
                        sw = F.grid_sample(raw[:, 3:4] if raw.shape[1] >= 4 else raw[:, 1:2], gw, mode="bilinear", padding_mode="zeros", align_corners=True)
                        xp = torch.where(in_c_e.view(1, 1, spotter_mod.PATCH_PX, spotter_mod.PATCH_PX), sc, sw)
                        rc = F.grid_sample(raw[:, 0:1], gc, mode="bilinear", padding_mode="zeros", align_corners=True)
                        rw = F.grid_sample(raw[:, 1:2], gw, mode="bilinear", padding_mode="zeros", align_corners=True)
                        xr = torch.where(in_c_e.view(1, 1, spotter_mod.PATCH_PX, spotter_mod.PATCH_PX), rc, rw)
                        if raw.shape[1] >= 6:
                            zc = F.grid_sample(raw[:, 4:5], gc, mode="bilinear", padding_mode="zeros", align_corners=True)
                            zw = F.grid_sample(raw[:, 5:6], gw, mode="bilinear", padding_mode="zeros", align_corners=True)
                            xz = torch.where(in_c_e.view(1, 1, spotter_mod.PATCH_PX, spotter_mod.PATCH_PX), zc, zw)
                        else:
                            xz = torch.zeros_like(xp)
                        dense_e, u1_e = sp_net.forward_dense_tta4(torch.cat([xp, xr, xz], dim=1))
                        dense_np, u1_np = dense_e.cpu().numpy(), u1_e.cpu().numpy()
                        txt_np = (xp[:, 0].cpu().numpy() * 255.0).astype(np.uint8)
                        raw_np = (xr[:, 0].cpu().numpy() * 255.0).astype(np.uint8)
                        p_thr = float(cal.get("prob_thr", 0.35))
                        trie_cache: dict[tuple[str, bool], object] = {}
                        for bi, row_i in enumerate(sl):
                            props = [
                                p for p in spotter_mod.extract_proposals(dense_np[bi], prob_thr=p_thr)
                                if np.hypot(p["cx_px"] - ctr, p["cy_px"] - ctr) * spotter_mod.DETECT_FT_PER_PX <= 75.0
                            ]
                            if not props:
                                continue
                            bp = max(props, key=lambda d: d["det_logit"])
                            tk = (str(ser), bool(sub_meta["is_height"].iloc[row_i]))
                            if tk not in trie_cache:
                                trie_cache[tk] = spotter_mod.build_era_trie(tk[0], is_height=tk[1])
                            res = spotter_mod.recognize_proposals_on_features(
                                sp_net, cal, u1_np[bi], txt_np[bi], [bp], str(ser), dev, raw_3ft=raw_np[bi],
                                trie=trie_cache[tk],
                            )[0]
                            model_code[row_i] = res["top_code"]
                            model_prob[row_i] = res["top_prob"]
                            model_pnot[row_i] = res["p_not"]
        print("Computed held-out ZoneSpotter disagreement flags.", flush=True)

    # 2. Render crisp 512x512 north-up crops grouped by (series, sheet)
    cases: list[dict] = []
    seen_ids: set[str] = set()
    for (ser, sh), gdf in sub_meta.groupby(["series", "sheet"], sort=False):
        ink_u8, _, tr = data_mod.load_ink_and_transform(str(ser), str(sh))
        for row_i, r in gdf.iterrows():
            wx, wy = float(r["wx"]), float(r["wy"])
            owx = float(r["orig_wx"]) if "orig_wx" in r and np.isfinite(r["orig_wx"]) else wx
            owy = float(r["orig_wy"]) if "orig_wy" in r and np.isfinite(r["orig_wy"]) else wy
            src = str(r["source"])
            aid = str(r.get("audit_id", "") or "").strip()
            cid = aid if aid else _item_id(str(ser), str(sh), owx, owy, src)
            while cid in seen_ids:
                cid += "x"
            seen_ids.add(cid)

            img_path = IMG_DIR / f"{cid}.png"
            if not img_path.is_file():
                paper = _extract_paper_crop(ink_u8, tr, owx, owy)
                tmp_png = img_path.with_name(f".{img_path.stem}.{os.getpid()}.tmp.png")
                Image.fromarray(paper, mode="L").save(tmp_png, format="PNG", optimize=True)
                os.replace(tmp_png, img_path)

            is_code = int(r["is_code"])
            orig_code = str(r["code"]) if is_code == 1 else ""
            mc = str(model_code[row_i])
            mp = float(model_prob[row_i])
            mpn = float(model_pnot[row_i])
            # Flag as suspect if held-out CodeNet disagrees with stored training label or rejects a positive
            if is_code == 1:
                disagree = (mc != orig_code) or (mpn >= 0.5) or (mp < 0.55)
                suspect_score = (2.0 if mc != orig_code else 0.0) + (1.5 if mpn >= 0.5 else 0.0) + (1.0 - mp)
            else:
                disagree = (mpn < 0.5) and (mp >= 0.50)
                suspect_score = (2.0 + mp) if disagree else 0.0

            cases.append({
                "id": cid,
                "series": str(ser),
                "sheet": str(sh),
                "quarter": paths.QUARTERS[int(r["quarter"])],
                "source": src,
                "audited": bool(r.get("audited", False)),
                "is_height": bool(r["is_height"]),
                "orig_is_code": is_code,
                "orig_code": orig_code,
                "orig_wx": round(owx, 2),
                "orig_wy": round(owy, 2),
                "orig_rot_deg": int(r["rot_deg"]),
                "crop_px": CROP_PX,
                "ft_per_px": FT_PER_PX,
                "img": f"ocr_audit/{cid}.png",
                "model_code": mc,
                "model_prob": round(mp, 3),
                "model_p_not": round(mpn, 3),
                "suspect": bool(disagree),
                "suspect_score": round(float(suspect_score), 3),
            })

    # Sort: height & suspect disagreements first, then remaining items by series
    cases.sort(key=lambda d: (0 if d["suspect"] else 1, 0 if d["is_height"] else 1, -d["suspect_score"], d["series"], d["id"]))
    tmp_json = OUT_JSON.with_name(f".{OUT_JSON.name}.{os.getpid()}.tmp")
    tmp_json.write_text(json.dumps(cases, indent=1) + "\n")
    os.replace(tmp_json, OUT_JSON)
    n_sus = sum(1 for c in cases if c["suspect"])
    print(f"Wrote {len(cases)} audit cases ({n_sus} flagged suspects) -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
