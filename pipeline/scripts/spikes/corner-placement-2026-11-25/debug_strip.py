"""SPIKE debugging (2026-11-25): why crossings along black commercial strips are missed.  Draws one crop with
every layer: #76's street chance (blue tint), #76's block outlines (yellow), each outline corner (green = saw
across both streets, orange = one, red = neither), the crossings found (big magenta dots), today's crossings
(cyan X, placed by today's placement).

  uv run python scripts/spikes/corner-placement-2026-11-25/debug_strip.py 1921/20180102100525362 X0 Y0 X1 Y1
"""
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import shape

sys.path.insert(0, str(Path(__file__).parent))
import crossings  # noqa: E402

PIPE = Path(__file__).resolve().parents[3]
ROOT = PIPE / "data" / "find" / "trial" / "corner-spike" / "finder"
OUT = PIPE / "data" / "place" / "corner-spike" / "look"


def main(sid, x0, y0, x1, y1):
    from sfzmaps.find import read, wholesheet
    from sfzmaps.transform import SheetTransform
    series, sheet = sid.split("/")
    folder = ROOT / "work" / series / sheet
    bf = json.loads((folder / "blocks_px.geojson").read_text())
    dbg = []
    c = crossings.scan_crossings(bf, debug=dbg)
    page = cv2.imread(str(folder / "page.png"), cv2.IMREAD_GRAYSCALE)[y0:y1, x0:x1]
    img = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR).astype(np.float32)
    chances = read.load(wholesheet.paths(PIPE / "data" / "find" / "runs" / "all-pieces", (series, sheet))[0])
    street = chances[0][y0:y1, x0:x1]
    img = img * (1 - 0.5 * street[..., None]) + np.array([255, 120, 0], np.float32) * 0.5 * street[..., None]
    k = 3                                                     # enlarge so lines and dots can be seen
    img = cv2.resize(img.clip(0, 255).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    P = lambda p: (int((p[0] - x0) * k), int((p[1] - y0) * k))
    for f in bf["features"]:
        g = shape(f["geometry"])
        for ring in [g.exterior] if g.geom_type == "Polygon" else [p.exterior for p in g.geoms]:
            pts = np.array([P(p) for p in ring.coords], np.int32)
            cv2.polylines(img, [pts], True, (0, 230, 255), 3, cv2.LINE_AA)
    n = {"both": 0, "one": 0, "neither": 0}
    for d in dbg:
        p = d["corner"] * [1, -1]
        if not (x0 <= p[0] < x1 and y0 <= p[1] < y1):
            continue
        seen = (d["w1"] is not None) + (d["w2"] is not None)
        key = {2: "both", 1: "one", 0: "neither"}[seen]
        n[key] += 1
        cv2.circle(img, P(p), 9, {2: (0, 200, 0), 1: (0, 140, 255), 0: (0, 0, 255)}[seen], -1, cv2.LINE_AA)
    for p in c["xy"] * [1, -1]:
        if x0 <= p[0] < x1 and y0 <= p[1] < y1:
            cv2.circle(img, P(p), 18, (255, 0, 255), 5, cv2.LINE_AA)
    with open(PIPE / "data" / "place" / "corner-spike" / "reference.pkl", "rb") as fh:
        ref = pickle.load(fh)
    wdir = PIPE / "data" / "warp" / series / sheet
    t = SheetTransform.from_json(json.loads((wdir / "transform.json").read_text()), wdir)
    tp = t.to_pixel(ref["xy"][ref["status"] == "today"])
    n_today = 0
    for p in tp:
        if x0 <= p[0] < x1 and y0 <= p[1] < y1:
            n_today += 1
            cv2.drawMarker(img, P(p), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 30, 5)
    out = OUT / f"debug__{series}__{sheet}__{x0}_{y0}.png"
    cv2.imwrite(str(out), img)
    blocks_in = sum(1 for f in bf["features"] if shape(f["geometry"]).intersects(
        shape({"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]})))
    print(f"crop {x0},{y0}-{x1},{y1}: outlines touching {blocks_in}; corners: {n}; crossings found "
          f"{sum(1 for p in c['xy'] * [1, -1] if x0 <= p[0] < x1 and y0 <= p[1] < y1)}; today's crossings {n_today}; "
          f"street_px {c['street_px']:.1f}; picture {out}")


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:6]))
