"""SPIKE debugging (2026-11-26): the found crossings the allowance fit calls "no match on today's map".  For each
training sheet: the distances of unmatched ones to the nearest map crossing (bands), and a picture of the whole scan
(reduced under 8,000 px): matched crossings green, unmatched red, today's crossings cyan X (placed by #76 trial's
placement, only to compare).

  uv run --with skan==0.12.2 python scripts/spikes/corner-placement-2026-11-25/look_extra.py
"""
import json
import math
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import allowances  # noqa: E402
import streetgraph  # noqa: E402

PIPE = Path(__file__).resolve().parents[3]
OUT = PIPE / "data" / "place" / "corner-spike"
CROPS = {   # page px (x0, y0, x1, y1): the clusters seen on the whole-sheet picture
    "2000-digital-zoning/2000-digital-zoning-p08": [(1350, 1800, 2050, 3200), (250, 1150, 1150, 1850),
                                                     (250, 3150, 1150, 3950)],
}


def main():
    from sfzmaps.transform import SheetTransform
    with open(OUT / "reference.pkl", "rb") as f:
        ref = pickle.load(f)
    tree = cKDTree(ref["xy"])
    today = ref["xy"][ref["status"] == "today"]
    for sid in allowances.TRAINING:
        series, sheet = sid.split("/")
        T = SheetTransform.from_json(json.loads((allowances.TRIAL / sid / "transform.json").read_text()))
        sc = streetgraph.street_crossings(series, sheet)
        page = sc["xy"] * [1, -1]
        W = T.to_world(page)
        hull = ConvexHull(W)
        inside = np.array([np.all(hull.equations[:, :2] @ p + hull.equations[:, 2] <= 0) for p in today])
        rho = inside.sum() / hull.volume
        d, _ = tree.query(W)
        sig, extra, resp = allowances.fit_distances(d, np.full(len(d), rho))
        un = resp <= 0.5
        bands = [0, 15, 25, 40, 60, 100, 200, 1e9]
        h = np.histogram(d[un], bands)[0]
        print(f"{sid}: found {len(d)}, unmatched {un.sum()} ({un.mean():.0%}); EM sigma {sig:.1f} ft; "
              f"unmatched by distance to nearest map crossing (ft): "
              + ", ".join(f"{a:g}-{b:g}: {n}" for a, b, n in zip(bands[:-1], bands[1:], h)))
        page_img = cv2.imread(str(PIPE / "data" / "work" / series / sheet / "page.png"), cv2.IMREAD_GRAYSCALE)
        tp = T.to_pixel(today)
        _, jn = cKDTree(today).query(W)
        near_px = T.to_pixel(today[jn])
        crops = CROPS.get(sid, []) + [(0, 0, page_img.shape[1], page_img.shape[0])]
        for x0, y0, x1, y1 in crops:
            k = min(3.0, 7000 / max(x1 - x0, y1 - y0))
            img = cv2.cvtColor(page_img[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST)
            img = (img * 0.6 + 100).astype(np.uint8)
            P = lambda p: (int((p[0] - x0) * k), int((p[1] - y0) * k))
            inside = lambda p: x0 <= p[0] < x1 and y0 <= p[1] < y1
            r = max(6, int(0.45 * float(np.median(sc["width_px"])) * k))
            for p in tp:
                if inside(p):
                    cv2.drawMarker(img, P(p), (200, 120, 0), cv2.MARKER_TILTED_CROSS, 2 * r, max(2, r // 3))
            for p, q, u, dd in zip(page, near_px, un, d):
                if not inside(p):
                    continue
                if u and dd < 200:
                    cv2.line(img, P(p), P(q), (0, 140, 255), max(2, r // 3), cv2.LINE_AA)
                c = (0, 0, 230) if u else (0, 160, 0)
                cv2.circle(img, P(p), r, c, -1, cv2.LINE_AA)
                if u and k >= 1:
                    cv2.putText(img, f"{dd:.0f}", (P(p)[0] + r, P(p)[1] - r), cv2.FONT_HERSHEY_SIMPLEX,
                                0.9, (0, 0, 180), 2, cv2.LINE_AA)
            tag = "whole" if (x0, y0) == (0, 0) and x1 == page_img.shape[1] else f"{x0}_{y0}"
            out = OUT / "look" / f"extra__{series}__{sheet}__{tag}.png"
            cv2.imwrite(str(out), img)
            print("  picture", out)


if __name__ == "__main__":
    main()
