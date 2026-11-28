"""SPIKE (2026-11-27): a picture of one pair of sheets' shared crossings, before and after the tie points.

Part 2 (seams.py, run by agree_series.py) takes the crossings two overlapping sheets both drew as tie points.  This
shows, for one pair of sheets, where each sheet puts each shared crossing: on the stitched picture of Part 1's
placements (before) and of the refit placements (after).  Orange is sheet A's crossing, blue sheet B's, a magenta line
joins the two copies of one printed crossing; a yellow ring marks the ones that are not on today's map.  The eye can
then see whether the two sheets' copies of a crossing came together.  Reads agree/<series>_agree.json and two stitched
pictures, by default stitch.py ... --kinds placed_tiled,placed_lines,placed --tag tiled (before) and stitch.py's
default (after).  Each picture's sidecar gives its own frame and the result folder each sheet was drawn from, and each
sheet's crossings are placed by that same folder's transform, so the marks always sit on the picture they are drawn on.
A series whose placements are cut short mid-write is refused (series_set.whole_set).

usage: seam_look.py SERIES SHEET_A SHEET_B [--before-tag NAME] [--after-tag NAME]
       (sheet names without the series; tags as given to stitch.py --tag, defaults tiled and none)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
from series_set import whole_set  # noqa: E402
from sfzmaps.transform import SheetTransform  # noqa: E402

MARGIN_FT = 500.0          # display only: ground shown around the crossings
SHOW_SIDE = 3900           # display only: longer side of each crop, so the picture stays under 8,000 px
ORANGE, BLUE, MAGENTA, YELLOW = (0, 140, 255), (255, 80, 0), (255, 0, 255), (0, 230, 255)
KEY = "orange = sheet A's crossing, blue = sheet B's, magenta joins the same printed crossing, yellow ring = not on " \
      "today's map; marks 7 px"


def _world(sid: str, kind: str, idx: list) -> np.ndarray:
    """The world positions of the sheet's crossings idx under the placement in the result folder kind."""
    f = sheetdata.OUT / kind / sid / "transform.json"
    T = SheetTransform.from_json(json.loads(f.read_text()))
    return T.to_world((sheetdata.scan(sid)["xy"] * [1, -1])[idx])


def _panel(img: np.ndarray, side: dict, box: tuple, wa: np.ndarray, wb: np.ndarray, neither: np.ndarray,
           title: str) -> np.ndarray:
    """The picture cropped to the world box, scaled, with the marks and the key lines on top."""
    (xa, ya, xb, yb) = box
    px = lambda w: np.c_[(w[:, 0] - side["x0"]) / side["ft"], (side["y1"] - w[:, 1]) / side["ft"]]
    c0, c1 = sorted((int((xa - side["x0"]) / side["ft"]), int((xb - side["x0"]) / side["ft"])))
    r0, r1 = sorted((int((side["y1"] - ya) / side["ft"]), int((side["y1"] - yb) / side["ft"])))
    if c1 == c0 or r1 == r0:
        raise ValueError(f"{title}: the box {box} (ft) has no area at {side['ft']} ft per px")
    c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, img.shape[1]), min(r1, img.shape[0])
    if c1 <= c0 or r1 <= r0:
        raise ValueError(f"{title}: the box {box} (ft) lies outside the picture ({img.shape[1]} x {img.shape[0]} px "
                         f"from x0 {side['x0']:.0f}, y1 {side['y1']:.0f} at {side['ft']} ft per px)")
    crop = img[r0:r1, c0:c1]
    k = min(1.0, SHOW_SIDE / max(crop.shape[:2]))
    crop = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else crop.copy()
    off = np.array([c0, r0])
    pa, pb = (px(wa) - off) * k, (px(wb) - off) * k
    for p, q, n in zip(pa, pb, neither):
        cv2.line(crop, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), MAGENTA, 3, cv2.LINE_AA)
        if n:
            for z in (p, q):
                cv2.circle(crop, tuple(np.round(z).astype(int)), 12, YELLOW, 3, cv2.LINE_AA)
    for p, q in zip(pa, pb):
        cv2.circle(crop, tuple(np.round(p).astype(int)), 7, ORANGE, -1, cv2.LINE_AA)
        cv2.circle(crop, tuple(np.round(q).astype(int)), 7, BLUE, -1, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    wide = max(crop.shape[1], cv2.getTextSize(KEY, font, 0.6, 1)[0][0] + 20)
    band = np.full((60, wide, 3), 255, np.uint8)
    cv2.putText(band, title, (10, 24), font, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(band, KEY, (10, 50), font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    body = np.full((crop.shape[0], wide, 3), 255, np.uint8)
    body[:, :crop.shape[1]] = crop
    return np.vstack([band, body])


def main(series: str, a: str, b: str, before_tag: str = "_tiled", after_tag: str = "") -> Path:
    whole_set(series, sheetdata.OUT)
    rec = json.loads((sheetdata.OUT / "agree" / f"{series}_agree.json").read_text())
    sa, sb = f"{series}/{a}", f"{series}/{b}"
    ties = [t for t in rec["ties"] if {t["a"], t["b"]} == {sa, sb}]
    if not ties:
        raise SystemExit(f"no ties between {sa} and {sb}")
    out_dir = sheetdata.OUT / "stitched"
    tags = (before_tag, after_tag)
    default = tags == ("_tiled", "")
    titles = (("BEFORE (Part 1 only)", "AFTER (with tie points)") if default else
              (f"BEFORE ({series}_stitched{before_tag})", f"AFTER ({series}_stitched{after_tag})"))
    sides = []
    for tag in tags:
        side = json.loads((out_dir / f"{series}_stitched{tag}.json").read_text())
        missing = [sid for sid in (sa, sb) if sid not in side["kinds"]]
        if missing:
            raise SystemExit(f"{series}_stitched{tag}.jpg was drawn without {', '.join(missing)}")
        sides.append(side)
    # each tie's crossing on sheet a and on sheet b, under the placement each picture drew that sheet from
    cols = []
    for side, title in zip(sides, titles):
        pa, pb = np.zeros((len(ties), 2)), np.zeros((len(ties), 2))
        for sid, out in ((sa, pa), (sb, pb)):
            for first in (True, False):
                ix = [n for n, t in enumerate(ties) if (t["a"] == sid) == first and sid in (t["a"], t["b"])]
                if ix:
                    out[ix] = _world(sid, side["kinds"][sid], [ties[n]["i" if first else "j"] for n in ix])
        cols.append((pa, pb))
        print(f"{title}: {sa} from {side['kinds'][sa]}, {sb} from {side['kinds'][sb]}")
    allw = np.vstack([w for pa, pb in cols for w in (pa, pb)])
    box = (allw[:, 0].min() - MARGIN_FT, allw[:, 1].max() + MARGIN_FT,
           allw[:, 0].max() + MARGIN_FT, allw[:, 1].min() - MARGIN_FT)
    neither = np.array([t["kind"] == "neither" for t in ties])
    panels = []
    for side, tag, title, col in zip(sides, tags, titles, cols):
        img = cv2.imread(str(out_dir / f"{series}_stitched_lines{tag}.jpg"))
        panels.append(_panel(img, side, box, *col, neither, title))
    h = max(p.shape[0] for p in panels)
    panels = [np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)]) for p in panels]
    name = f"{series}_seam_{a}_{b}"
    if not default:
        name += f"__{before_tag.lstrip('_') or 'default'}_vs_{after_tag.lstrip('_') or 'default'}"
    path = sheetdata.OUT / "agree" / f"{name}.jpg"
    cv2.imwrite(str(path), np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{len(ties)} shared crossings ({int(neither.sum())} neither)\n{path}")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="one pair of sheets' shared crossings, before and after the tie points")
    ap.add_argument("series")
    ap.add_argument("sheet_a")
    ap.add_argument("sheet_b")
    ap.add_argument("--before-tag", default="tiled", help="stitch.py --tag of the before picture (default tiled)")
    ap.add_argument("--after-tag", default="", help="stitch.py --tag of the after picture (default: none)")
    args = ap.parse_args()
    main(args.series, args.sheet_a, args.sheet_b, "_" + args.before_tag if args.before_tag else "",
         "_" + args.after_tag if args.after_tag else "")
