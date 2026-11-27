"""SPIKE: the control points of a fingerprint placement, drawn on its warped-scan picture.

usage: show_points.py SERIES SHEET     (needs run_series.py's transform.json and warped.png for the sheet)

On the scan warped onto today's map (today's block lines thin in red, as before):
  blue dots    the control points: crossings found on the scan that were matched to a crossing of today's map
               (drawn where the placement puts them; a blue line runs to the map crossing when the two are apart)
  orange rings crossings found on the scan that were matched to nothing
Writes points.jpg beside the sheet's result (reduced to at most 3,000 px a side).
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
from sfzmaps.place import measures  # noqa: E402
from sfzmaps.transform import SheetTransform  # noqa: E402

OUT_PX = 3000              # engineering: the picture's longer side


def main(series: str, sheet: str):
    sid = f"{series}/{sheet}"
    folder = sheetdata.OUT / "placed" / sid
    T = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()))
    sc = sheetdata.scan(sid)
    shape = (sc["h"], sc["w"])
    p = measures.Today(T, shape)
    img = cv2.imread(str(folder / "warped.png"))
    ft = float(p.ft_per_px(shape))
    c = np.asarray(p.to_world(np.array([[0, 0], [shape[1], 0], [shape[1], shape[0]], [0, shape[0]]], float)))
    x0, y1 = float(c[:, 0].min()), float(c[:, 1].max())
    k = min(1.0, OUT_PX / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    to_px = lambda w: np.c_[(w[:, 0] - x0) / ft, (y1 - w[:, 1]) / ft] * k
    page = sc["xy"] * [1, -1]
    g = np.array([[q.px, q.py, q.wx, q.wy] for q in T.gcps])
    matched = {(round(a, 3), round(b, 3)) for a, b in g[:, :2]}
    free = np.array([q for q in page if (round(q[0], 3), round(q[1], 3)) not in matched]).reshape(-1, 2)
    r = max(5, int(round(img.shape[1] / 260)))
    for x, y in to_px(T.to_world(free)) if len(free) else []:
        cv2.circle(img, (int(x), int(y)), r, (0, 140, 255), max(2, r // 3), cv2.LINE_AA)
    at, want = to_px(T.to_world(g[:, :2])), to_px(g[:, 2:])
    for (x, y), (u, v) in zip(at, want):
        cv2.line(img, (int(x), int(y)), (int(u), int(v)), (255, 60, 0), max(2, r // 3), cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (int(x), int(y)), r - 2, (255, 60, 0), -1, cv2.LINE_AA)
    cv2.imwrite(str(folder / "points.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    # where the control points are, as shares of the picture's height and width (0 = top / left)
    fy, fx = at[:, 1] / img.shape[0], at[:, 0] / img.shape[1]
    off = np.hypot(*(T.to_world(g[:, :2]) - g[:, 2:]).T)
    print(f"{sid}: {len(g)} control points, {len(free)} crossings matched to nothing; control points span "
          f"{100 * fy.min():.0f}-{100 * fy.max():.0f}% of the picture's height (0 = top) and "
          f"{100 * fx.min():.0f}-{100 * fx.max():.0f}% of its width; distance left at the control points after "
          f"the bend: median {np.median(off):.1f} ft, worst {off.max():.1f} ft\n{folder / 'points.jpg'}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
