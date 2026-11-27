"""SPIKE: the control points of a fingerprint placement, drawn on its warped-scan picture.

usage: show_points.py SERIES SHEET [--streets]   (needs run_series.py's transform.json and warped.png)
  --streets: also the ground the finder calls street, tinted green, and the centre lines read from it, dark green
             (writes points_streets.jpg)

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
STREET = (90, 220, 90)     # engineering: the tint of the ground the finder calls street (green, BGR)
CENTRE = (0, 110, 0)       # engineering: the centre lines read from it (dark green)


def main(series: str, sheet: str, streets: bool = False):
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
    if streets:
        # the ground the finder calls street (as the crossings were read from it), warped by the same placement
        import streetgraph
        from sfzmaps.place import look
        mask, _ = streetgraph.street_mask(series, sheet)
        wm, _, _ = look.warp_onto_map(np.where(mask, 0, 255).astype(np.uint8), p, ft)
        hh, ww = min(wm.shape[0], img.shape[0]), min(wm.shape[1], img.shape[1])
        on = wm[:hh, :ww] < 128
        part = img[:hh, :ww]
        part[on] = (0.5 * part[on] + 0.5 * np.array(STREET, float)).astype(np.uint8)
    k = min(1.0, OUT_PX / max(img.shape[:2]))
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    to_px = lambda w: np.c_[(w[:, 0] - x0) / ft, (y1 - w[:, 1]) / ft] * k
    page = sc["xy"] * [1, -1]
    if streets:
        for path in sc["paths"]:                                      # the centre lines between crossings
            q = to_px(T.to_world(np.asarray(path, float) * [1, -1]))
            cv2.polylines(img, [np.round(q).astype(np.int32)], False, CENTRE, 2, cv2.LINE_AA)
    if streets:
        # today's block lines again, on top of the green and thicker (owner 2026-11-27: "print the red lines on top
        # so I can see them")
        from sfzmaps.place import look
        for ring in look._faces_world(series, shape, {"p": p}):
            cv2.polylines(img, [np.round(to_px(ring) * 16).astype(np.int32)], False, (0, 0, 255), 2, cv2.LINE_AA, 4)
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
    out = folder / ("points_streets.jpg" if streets else "points.jpg")
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    # where the control points are, as shares of the picture's height and width (0 = top / left)
    fy, fx = at[:, 1] / img.shape[0], at[:, 0] / img.shape[1]
    off = np.hypot(*(T.to_world(g[:, :2]) - g[:, 2:]).T)
    print(f"{sid}: {len(g)} control points, {len(free)} crossings matched to nothing; control points span "
          f"{100 * fy.min():.0f}-{100 * fy.max():.0f}% of the picture's height (0 = top) and "
          f"{100 * fx.min():.0f}-{100 * fx.max():.0f}% of its width; distance left at the control points after "
          f"the bend: median {np.median(off):.1f} ft, worst {off.max():.1f} ft\n{out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--streets" in sys.argv)
