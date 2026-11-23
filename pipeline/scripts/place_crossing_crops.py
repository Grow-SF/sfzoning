"""Crops of street crossings for the eye check of the score (issue #69 Task 9, spec "The score").

    uv run python scripts/place_crossing_crops.py SERIES SHEET N

Picks N crossings of two named streets spread over the sheet, each with the blocks at its four corners on kept paper
(the frame cut) and printed, and writes for each a 200 px crop of the erased page at 4x zoom with a faint 10 px grid and px
labels, into data/place/marks/<series>/<sheet>/, with index.csv.

Today's placement is used only to choose which crossings are on the sheet and where to cut each crop; the crop's
middle is shifted off the crossing by a seeded random amount, so the middle is not the answer.  The shift is uniform
in each axis up to min(half a block, MAX_SHIFT_PX = 60 px): half a block is half the median short side of the four
corner blocks' minimum rotated rectangles, and the 60 px cap keeps the crossing at least 40 px inside the 200 px crop.
A marker reads the printed crossing's centre in crop px (the grid labels); its page px is the crop's origin plus that:
    page_x = origin_x + crop_x,  page_y = origin_y + crop_y
(the crop image itself is `zoom` times larger and has a `pad` px margin for the labels: image px = pad + zoom * crop
px).  Those page px go into inputs/<series>/crossing_marks.csv for `sfzmaps place marks-check`.
"""
import csv
import sys
import zlib

import cv2
import numpy as np
import shapely

from sfzmaps import config
from sfzmaps.place import inputs, measures

CROP_PX = 200          # the crop's side on the page (px)
ZOOM = 4               # the crop's zoom
GRID_PX = 10           # the faint grid's spacing (page px)
LABEL_EVERY_PX = 50    # grid labels every 50 px
PAD = 44               # the margin for the labels (image px)
MAX_SHIFT_PX = 60      # the crossing stays at least 40 px inside the crop
SEED = 69              # issue #69
NEAR_INK_PX = 3        # a corner counts as printed when half its block outline has ink within 3 px (blank kept paper,
PRINTED_SHARE = 0.5    # e.g. beyond the map's printed edge, gives nothing to mark)


def _node(v) -> str:
    return measures._node(v)


def crossings(series: str, sheet: str):
    """today's crossings of exactly two named streets (four active rows meeting at a node, two of each name), on the
    sheet's kept paper under today's placement, with the four corners' blocks on kept paper; each as (node, street_a,
    street_b, world xy, page xy, half a block in px).  Each corner's block must also be printed there (ink near its
    outline), or the crop has nothing to mark."""
    p = measures.today(series, sheet)
    keep = inputs.frame_cut(series, sheet)
    ink = (inputs.erased_page(series, sheet) < 128).astype(np.uint8)
    near_ink = cv2.dilate(ink, np.ones((2 * NEAR_INK_PX + 1,) * 2, np.uint8)) > 0
    h, w = keep.shape
    streets = inputs._streets()
    streets = streets[streets["active"].astype(str).str.lower() == "true"]
    ends: dict[str, list] = {}
    for f, t, name, g in zip(streets["f_node_cnn"], streets["t_node_cnn"], streets["streetname"], streets.geometry):
        if g is None or g.is_empty or not isinstance(name, str) or not name.strip():
            continue
        xy = np.asarray(g.coords)[:, :2]
        for node, at, toward in ((_node(f), xy[0], xy[min(1, len(xy) - 1)]), (_node(t), xy[-1], xy[max(-2, -len(xy))])):
            if node:
                ends.setdefault(node, []).append((name.strip(), at, toward))
    area = measures._page_area(p, keep.shape)
    lots = inputs._year_lots(series)
    blocks = np.asarray(lots[lots.intersects(area)].dissolve(by="block_num").geometry.values, dtype=object)
    tree = shapely.STRtree(blocks)
    out = []
    for node, arms in ends.items():
        names = sorted({a[0] for a in arms})
        if len(arms) != 4 or len(names) != 2 or sorted(a[0] for a in arms) != [names[0]] * 2 + [names[1]] * 2:
            continue
        xy = np.mean([a[1] for a in arms], axis=0)
        if not area.contains(shapely.Point(xy)):
            continue
        pg = p.to_page(xy[None])[0]
        if not (np.isfinite(pg).all() and 0 <= pg[0] < w and 0 <= pg[1] < h and keep[int(pg[1]), int(pg[0])]):
            continue
        ang = np.sort([np.arctan2(*(a[2] - a[1])[::-1]) for a in arms])
        mids = (ang + np.diff(np.r_[ang, ang[0] + 2 * np.pi]) / 2)          # the four corners' bisectors
        ok, sizes = True, []
        for a in mids:
            d = np.array([np.cos(a), np.sin(a)])
            ray = shapely.LineString([xy, xy + 400.0 * d])
            hit = [b for b in tree.query(ray, predicate="intersects")]
            if not hit:
                ok = False
                break
            dist = [shapely.distance(shapely.Point(xy), blocks[b]) for b in hit]
            b = blocks[hit[int(np.argmin(dist))]]
            near = shapely.intersection(b.boundary, shapely.Point(xy).buffer(3 * min(dist) + 40.0))
            q = shapely.get_coordinates(shapely.segmentize(near, 4.0)) if not near.is_empty else np.zeros((0, 2))
            qp = p.to_page(q) if len(q) else np.zeros((0, 2))
            if not len(qp) or not measures._on_map(keep, qp).all():
                ok = False
                break
            qi = np.round(qp).astype(int)
            if near_ink[qi[:, 1], qi[:, 0]].mean() < PRINTED_SHARE:
                ok = False
                break
            rect = shapely.minimum_rotated_rectangle(b)
            r = np.asarray(rect.exterior.coords)
            sizes.append(min(np.hypot(*(r[1] - r[0])), np.hypot(*(r[2] - r[1]))))
        if ok:
            half_px = 0.5 * float(np.median(sizes)) / p.ft_per_px(keep.shape)
            out.append((node, names[0], names[1], xy, pg, half_px))
    return out


def spread(cands, n: int, shape) -> list:
    """n crossings spread over the sheet: farthest-point picks in page px from the one nearest the page's middle"""
    if not cands:
        return []
    pts = np.array([c[4] for c in cands])
    first = int(np.argmin(np.hypot(*(pts - np.array([shape[1] / 2, shape[0] / 2])).T)))
    picked = [first]
    d = np.hypot(*(pts - pts[first]).T)
    while len(picked) < min(n, len(cands)):
        k = int(np.argmax(d))
        picked.append(k)
        d = np.minimum(d, np.hypot(*(pts - pts[k]).T))
    return [cands[k] for k in picked]


def crop_image(page: np.ndarray, x0: int, y0: int) -> np.ndarray:
    c = page[y0:y0 + CROP_PX, x0:x0 + CROP_PX]
    big = cv2.resize(c, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    img = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
    grid = img.copy()
    for k in range(0, CROP_PX + 1, GRID_PX):
        v = k * ZOOM
        cv2.line(grid, (v, 0), (v, CROP_PX * ZOOM), (255, 160, 90), 1)
        cv2.line(grid, (0, v), (CROP_PX * ZOOM, v), (255, 160, 90), 1)
    img = cv2.addWeighted(grid, 0.35, img, 0.65, 0)
    size = CROP_PX * ZOOM
    out = np.full((size + 2 * PAD, size + 2 * PAD, 3), 255, np.uint8)
    out[PAD:PAD + size, PAD:PAD + size] = img
    for k in range(0, CROP_PX + 1, LABEL_EVERY_PX):
        v = PAD + k * ZOOM
        cv2.putText(out, str(k), (v - 10, PAD - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(out, str(k), (4, v + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.line(out, (v, PAD - 6), (v, PAD), (0, 0, 0), 1)
        cv2.line(out, (PAD - 6, v), (PAD, v), (0, 0, 0), 1)
    return out


def main(series: str, sheet: str, n: int) -> None:
    inputs.require_sheet(series, sheet)
    page = inputs.erased_page(series, sheet)
    h, w = page.shape
    picks = spread(crossings(series, sheet), n, page.shape)
    rng = np.random.default_rng([SEED, zlib.crc32(sheet.encode())])
    folder = config.DATA_DIR / "place" / "marks" / series / sheet
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for node, a, b, _, pg, half_px in picks:
        shift = rng.uniform(-1, 1, 2) * min(half_px, MAX_SHIFT_PX)
        x0 = int(np.clip(round(pg[0] + shift[0] - CROP_PX / 2), 0, w - CROP_PX))
        y0 = int(np.clip(round(pg[1] + shift[1] - CROP_PX / 2), 0, h - CROP_PX))
        name = f"crossing_{node}.png"
        cv2.imwrite(str(folder / name), crop_image(page, x0, y0))
        rows.append({"crossing": node, "street_a": a, "street_b": b, "file": name, "origin_x": x0, "origin_y": y0,
                     "zoom": ZOOM, "pad": PAD, "crop_px": CROP_PX})
    with (folder / "index.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["crossing", "street_a", "street_b", "file", "origin_x", "origin_y", "zoom",
                                           "pad", "crop_px"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} crossings of {sheet} -> {folder} (page px = origin + crop px; image px = pad + zoom * crop px)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
