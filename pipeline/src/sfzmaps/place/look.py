"""Pictures of the placement measures (issue #69), report-only.

* `street_offsets`: the erased page with every measured side of today's street segments drawn along today's face in
  a colour scale of its block-boundary offset (ft), the "not printed" sides in grey, and arrows at the five worst;
* `overlay`: today's block faces through each of several placements, in fixed colours, over the erased page: the
  whole page small with the crops marked, and the crops at full resolution;
* `warped_scan`: the scan WARPED onto today's map (north up) by a placement, with today's block lines drawn thin and
  untouched on top.  This is the picture the owner checks a placement by (2026-11-23: "You should be warping the
  scan not drawing the map onto the scan")."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import shapely

from sfzmaps.place import inputs
from sfzmaps.place.inputs import erased_page, frame_cut

# display choices only (report-only pictures; each named in the picture's caption)
OFFSET_TOP_FT = 20.0             # engineering: the colour scale's top, 5 px at the 2000 map's 4 ft/px; above it, red
LINE_PX = 3                      # engineering: the drawn sides' width, visible at full size
PAGE_FADE = 0.75                 # engineering: the page faded toward white so the colours stand out
GAP_PX = 10.0                    # engineering: a side's line breaks where its stations are farther apart (gaps)
ARROW_PX = 90                    # engineering: the arrows' length
WORST = 5                        # measure-definition: issue #69 Task 9 (arrows at the five worst)
CAPTION_PX = 96                  # engineering: the caption bar's height
GREY = (110, 110, 110)           # engineering: "not printed"
ARROW = (255, 0, 255)            # engineering: the arrows (magenta, BGR)
# overlay: one colour per placement (BGR): today green, the start blue, later ones orange then magenta
FIXED_COLOURS = {"today": (0, 160, 0), "start": (255, 60, 0)}      # engineering: display colours
LATER_COLOURS = ((0, 140, 255), (255, 0, 255))                     # engineering: display colours (orange, magenta)
CROP_PX = 700                    # engineering: a full-resolution crop's side, a few blocks of the 2000 map
MAP_LINE = (0, 0, 230)           # engineering: today's block lines on the warped scan (red, BGR), 1 px
WARP_ROWS = 256                  # engineering: output rows mapped at a time (memory only; the result is the same)
WHOLE_PX = 1700                  # engineering: the reduced whole-sheet picture's longer side


def _colour(offset_ft: float) -> tuple[int, int, int]:
    """BGR on cv2's turbo scale: 0 ft blue to OFFSET_TOP_FT and above red"""
    v = int(round(255 * min(abs(offset_ft), OFFSET_TOP_FT) / OFFSET_TOP_FT))
    c = cv2.applyColorMap(np.array([[v]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


def _polylines(face_px: np.ndarray) -> list[np.ndarray]:
    """a side's face points split where they are missing or farther apart than GAP_PX"""
    q = np.asarray(face_px, float).reshape(-1, 2)
    ok = np.isfinite(q).all(1)
    out, run = [], []
    for i in range(len(q)):
        if not ok[i] or (run and np.hypot(*(q[i] - run[-1])) > GAP_PX):
            if len(run) >= 2:
                out.append(np.round(np.array(run)).astype(np.int32))
            run = []
        if ok[i]:
            run.append(q[i])
    if len(run) >= 2:
        out.append(np.round(np.array(run)).astype(np.int32))
    return out


def street_offsets(series: str, sheet: str, df: pd.DataFrame, out: Path, label: str = "") -> Path:
    """The erased page (faded) with every measured unit of `df` (`measures.street_cuts`) drawn along today's face in
    a colour scale of its absolute offset (cv2 turbo: 0 ft blue, OFFSET_TOP_FT and over red), "not printed" units
    in grey, "not observed" ones not drawn, and magenta arrows at the WORST measured units, numbered; a caption bar
    on top says what is drawn.  Written to `out` (PNG, the page's size plus the caption)."""
    page = erased_page(series, sheet)
    img = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR).astype(np.float32)
    img = (img * (1 - PAGE_FADE) + 255 * PAGE_FADE).astype(np.uint8)
    for _, u in df.iterrows():
        if u["state"] == "measured":
            colour = _colour(u["offset_ft"])
        elif u["state"] == "not printed":
            colour = GREY
        else:
            continue
        cv2.polylines(img, _polylines(u["face_px"]), False, colour, LINE_PX, cv2.LINE_AA)
    measured = df[(df["state"] == "measured") & np.isfinite(df["x_px"].astype(float))]
    worst = measured.assign(a=measured["offset_ft"].abs()).sort_values("a", ascending=False).head(WORST)
    h, w = page.shape
    for k, (_, u) in enumerate(worst.iterrows(), 1):
        tip = np.array([u["x_px"], u["y_px"]], float)
        toward = np.array([w / 2, h / 2]) - tip                    # the arrow comes from the page's middle side
        toward = toward / (np.hypot(*toward) or 1.0)
        tail = tip + ARROW_PX * toward
        cv2.arrowedLine(img, tuple(np.round(tail).astype(int).tolist()), tuple(np.round(tip).astype(int).tolist()),
                        ARROW, 4, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(img, f"{k}: {u['street']} {u['side']} {u['offset_ft']:+.1f} ft",
                    tuple(np.round(tail + [6, -6]).astype(int).tolist()), cv2.FONT_HERSHEY_SIMPLEX, 0.8, ARROW, 2,
                    cv2.LINE_AA)
    bar = np.full((CAPTION_PX, w, 3), 255, np.uint8)
    counts = {s: int((df["state"] == s).sum())
              for s in ("measured", "not printed", "not observed", "not observed (no width)")}
    lines = [f"{sheet} {label}: block-boundary offset |printed - today| per side of today's street segments, drawn "
             f"along today's face; colour 0 ft (blue) to {OFFSET_TOP_FT:.0f}+ ft (red), cv2 turbo scale",
             f"grey: not printed ({counts['not printed']}); not drawn: not observed ({counts['not observed']}) and "
             f"not observed, no width ({counts['not observed (no width)']}); "
             f"measured: {counts['measured']}; magenta arrows: the {WORST} worst measured sides (street, side, "
             f"signed offset, + toward the centre line's left)"]
    for i, text in enumerate(lines):
        cv2.putText(bar, text, (10, 30 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
    scale_w = min(400, w // 4)
    ramp = cv2.applyColorMap(np.linspace(0, 255, scale_w).astype(np.uint8)[None, :], cv2.COLORMAP_TURBO)
    bar[CAPTION_PX - 22:CAPTION_PX - 6, w - scale_w - 10:w - 10] = np.repeat(ramp, 16, 0)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([bar, img]))
    return out


def _colours(names) -> dict:
    later = iter(LATER_COLOURS)
    return {n: FIXED_COLOURS.get(n) or next(later, (0, 0, 0)) for n in names}


def _faces_world(series: str, shape: tuple[int, int], placements: dict) -> list[np.ndarray]:
    """today's block sides (the year's lots dissolved by block) near the page under any placement, each a world
    polyline densified to a few ft"""
    h, w = shape
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    pages = [shapely.Polygon(p.to_world(corners)) for p in placements.values()]
    pages = [g for g in pages if g.is_valid and g.area > 0]
    if not pages:
        return []
    area = shapely.union_all(pages)
    lots = inputs._year_lots(series)
    near = lots[lots.intersects(area)]
    if not len(near):
        return []
    step = min(p.ft_per_px(shape) for p in placements.values())
    out = []
    for g in near.dissolve(by="block_num").geometry:
        for ring in shapely.get_parts(shapely.boundary(g)):
            out.append(shapely.get_coordinates(shapely.segmentize(ring, step)))
    return out


def _crop_centres(page: np.ndarray, keep: np.ndarray, faces: np.ndarray, n: int) -> list[tuple[int, int]]:
    """n crop centres spread over the map: farthest-point picks (the first nearest the kept paper's middle) among
    the px whose CROP_PX square lies on kept paper and holds at least the kept paper's mean share of ink and of the
    drawn faces (`faces`, the page's shape: so a crop shows print and blocks); with none such, among all kept px"""
    step = 8
    k = keep[::step, ::step]
    half = CROP_PX // (2 * step)
    inside = cv2.distanceTransform(np.pad(k, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] >= half
    ok = inside.copy()
    for layer in ((page < 128) & keep, faces & keep):
        a = layer[::step, ::step].astype(np.float32)
        share = cv2.blur(a, (2 * half + 1, 2 * half + 1))
        if k.any():
            ok &= share >= a[k].mean()
    if not ok.any():
        ok = k if k.any() else np.ones_like(k)
    rows, cols = np.nonzero(ok)
    pts = np.c_[cols, rows].astype(float) * step
    first = int(np.argmin(((pts - pts.mean(0)) ** 2).sum(1)))
    picked = [first]
    d = ((pts - pts[first]) ** 2).sum(1)
    while len(picked) < n:
        i = int(np.argmax(d))
        picked.append(i)
        d = np.minimum(d, ((pts - pts[i]) ** 2).sum(1))
    return [(int(pts[i, 0]), int(pts[i, 1])) for i in picked]


def overlay(series: str, sheet: str, placements: dict, out: Path, crops: int = 3) -> Path:
    """Today's block faces through each placement (name -> `measures.Placed`), 1 px wide in fixed colours (today
    green, start blue, later ones orange and magenta, drawn in the dict's order), over the erased page: on top the
    whole page reduced to the crops' row width with the crops boxed and numbered; below, `crops` crops CROP_PX
    square at full resolution, spread over the printed blocks (`_crop_centres`).  A caption bar names the colours.  Written
    to `out` (PNG)."""
    page = erased_page(series, sheet)
    keep = frame_cut(series, sheet)
    h, w = page.shape
    colours = _colours(placements)
    lines = _faces_world(series, page.shape, placements)
    full = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    paths = {}
    for name, p in placements.items():
        paths[name] = [p.to_page(ln) for ln in lines]
        for q in paths[name]:
            ok = np.isfinite(q).all(1)
            if ok.sum() >= 2:
                cv2.polylines(full, [np.round(q[ok] * 16).astype(np.int32)], False, colours[name], 1, cv2.LINE_AA,
                              shift=4)
    row_w = crops * CROP_PX
    k = row_w / w
    small = cv2.resize(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR), (row_w, int(round(h * k))), interpolation=cv2.INTER_AREA)
    for name in placements:
        for q in paths[name]:
            ok = np.isfinite(q).all(1)
            if ok.sum() >= 2:
                cv2.polylines(small, [np.round(q[ok] * k * 16).astype(np.int32)], False, colours[name], 1,
                              cv2.LINE_AA, shift=4)
    drawn = np.zeros((h, w), np.uint8)
    for q in (q for qs in paths.values() for q in qs):
        ok = np.isfinite(q).all(1)
        if ok.sum() >= 2:
            cv2.polylines(drawn, [np.round(q[ok]).astype(np.int32)], False, 1, 1)
    tiles = []
    for i, (cx, cy) in enumerate(_crop_centres(page, keep, drawn > 0, crops), 1):
        x0 = int(np.clip(cx - CROP_PX // 2, 0, max(w - CROP_PX, 0)))
        y0 = int(np.clip(cy - CROP_PX // 2, 0, max(h - CROP_PX, 0)))
        tile = np.full((CROP_PX, CROP_PX, 3), 255, np.uint8)
        part = full[y0:y0 + CROP_PX, x0:x0 + CROP_PX]
        tile[:part.shape[0], :part.shape[1]] = part
        cv2.rectangle(tile, (0, 0), (CROP_PX - 1, CROP_PX - 1), (0, 0, 0), 2)
        cv2.putText(tile, f"{i}: x {x0}-{x0 + CROP_PX}, y {y0}-{y0 + CROP_PX}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
        p0 = (int(x0 * k), int(y0 * k))
        p1 = (int((x0 + CROP_PX) * k), int((y0 + CROP_PX) * k))
        cv2.rectangle(small, p0, p1, (0, 0, 255), 2)
        cv2.putText(small, str(i), (p0[0] + 4, p0[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    bar = np.full((CAPTION_PX, row_w, 3), 255, np.uint8)
    cv2.putText(bar, f"{sheet}: today's block faces (the {series} year's lots) through each placement, 1 px, over the "
                     "erased page; top: whole page reduced; below: crops at full resolution", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    x = 10
    for name, c in colours.items():
        cv2.line(bar, (x, 66), (x + 40, 66), c, 4)
        cv2.putText(bar, name, (x + 48, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        x += 60 + 16 * len(name)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([bar, small, np.hstack(tiles)]))
    return out


def warp_onto_map(page: np.ndarray, p, ft_per_px: float) -> tuple[np.ndarray, float, float]:
    """`page` (gray) resampled onto today's map by placement `p`: a north-up picture at `ft_per_px`, covering the
    page's four corners carried to the world, blank paper (255) outside the page.  Every output pixel is mapped
    through `p.to_page` itself (no coarse grid).  Returns the picture and the world x of its left edge and y of its
    top edge (ft), so world (x, y) is at pixel ((x - x0) / ft_per_px, (y1 - y) / ft_per_px)."""
    h, w = page.shape[:2]
    c = np.asarray(p.to_world(np.array([[0, 0], [w, 0], [w, h], [0, h]], float)))
    x0, y1 = float(c[:, 0].min()), float(c[:, 1].max())
    out_w = max(1, int((c[:, 0].max() - x0) / ft_per_px))
    out_h = max(1, int((y1 - c[:, 1].min()) / ft_per_px))
    mx = np.empty((out_h, out_w), np.float32)
    my = np.empty((out_h, out_w), np.float32)
    xs = x0 + np.arange(out_w) * ft_per_px
    for r0 in range(0, out_h, WARP_ROWS):
        r1 = min(out_h, r0 + WARP_ROWS)
        gx, gy = np.meshgrid(xs, y1 - np.arange(r0, r1) * ft_per_px)
        q = np.asarray(p.to_page(np.c_[gx.ravel(), gy.ravel()]), np.float32).reshape(r1 - r0, out_w, 2)
        mx[r0:r1], my[r0:r1] = q[..., 0], q[..., 1]
    warped = cv2.remap(page, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return warped, x0, y1


def warped_scan(series: str, sheet: str, p, out: Path) -> tuple[Path, Path]:
    """The sheet's erased page warped onto today's map by placement `p` (`warp_onto_map`, at the placement's own
    scale), with today's block lines (the year's lots dissolved by block) drawn 1 px in red on top, untouched.
    Writes `out` (PNG, full resolution) and `<out stem>_whole.jpg` (the same, reduced to WHOLE_PX); returns both."""
    page = erased_page(series, sheet)
    ft = float(p.ft_per_px(page.shape))
    warped, x0, y1 = warp_onto_map(page, p, ft)
    img = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    for ring in _faces_world(series, page.shape, {"p": p}):
        px = np.c_[(ring[:, 0] - x0) / ft, (y1 - ring[:, 1]) / ft]
        cv2.polylines(img, [np.round(px * 16).astype(np.int32)], False, MAP_LINE, 1, cv2.LINE_AA, 4)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)
    whole = out.with_name(out.stem + "_whole.jpg")
    k = WHOLE_PX / max(img.shape[:2])
    cv2.imwrite(str(whole), cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 88])
    return out, whole
