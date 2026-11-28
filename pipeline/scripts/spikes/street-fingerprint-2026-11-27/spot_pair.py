"""SPIKE (2026-11-27): one simple picture of two overlapping sheets at one spot, before and after they agreed.

The owner could not read spot_look.py's pictures of Glen Park (four sheets, dashed edges, dots, bars, a table) and
asked for one picture instead: the same box of today's map (EPSG:2227 ft) twice, BEFORE (placed_tiled) on the left and
AFTER (placed_agree) on the right, showing only the two named sheets, each warped onto today's map and drawn in its
colour by the scan's darkness (spot_look.ink_layer: no threshold, dark where their ink coincides), with one arrow per
panel at one printed north-south line both sheets draw, one number beside it, and one magnifier at the arrow.

The number is how far apart the two sheets draw that line at the arrow: spot_look.line_offsets over the line window
(the column with the most ink summed down a band, no threshold), in the band of spot_look.BAND_FT centred on the
arrow.  The magnifier shows exactly that band's ground (BAND_FT square, centred on the window's middle and the
arrow), enlarged by the smallest whole number that draws the smaller of the two gaps (BEFORE, AFTER) at least
GAP_VIEW_PX apart when the whole picture is shrunk to spot_look.VIEW_PX on its longer side (inset_zoom), and sits
beside its spot clear of the line window and of any --keep-clear box (inset_place).  The magnifier warps its ground
again at that many px per map px, each px taking its scan px as scanned (nearest), so the scan's own px show as
blocks where they lie instead of the map's resampled px.  The map itself is drawn at the
largest whole nearest-neighbour enlargement that keeps the picture under diff_today.MAX_SIDE a side.  The second
title line gives the median distance, before and after, between the crossings both sheets drew in the box (the seam
record's ties of this pair with their target in the box, every kind).

Every band of the line window is printed (and written to the json) so the band at the arrow can be read against the
rest; the box where both sheets' map areas overlap (under both placements) is printed, to trim the box to.  Bad
arguments are refused before anything is warped, and a series whose placements are cut short mid-write is refused
(series_set.whole_set).  Writes agree/<series>_pair_<name>.jpg and agree/<series>_pair_<name>.json.

usage: spot_pair.py SERIES X0 Y0 X1 Y1 --name NAME --sheets A,B --line-window XA XB --arrow-y Y
       [--keep-clear X0 Y0 X1 Y1]... [--place TEXT] [--sheet-names TEXT_A TEXT_B]
       (A and B are sheet names without the series, A drawn blue and B green; --keep-clear: ground the magnifier
       must not cover, such as a printed section number; --place, --sheet-names: words for the title)
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import run_series  # noqa: E402
import spot_look  # noqa: E402
import warpbox  # noqa: E402
from diff_today import BLACK, FONT, MAX_SIDE, WHITE  # noqa: E402
from series_set import whole_set  # noqa: E402
from spot_look import BAND_FT, KINDS, VIEW_PX, darkness, line_offsets  # noqa: E402

COLOURS = (((255, 90, 0), "blue"), ((0, 160, 0), "green"))   # BGR: spot_look's blue and green, sheet A then B
GAP_VIEW_PX = 16   # display: in a whole view (VIEW_PX on the longer side) the magnifier draws the two copies' centres
                   # at least this far apart, so two lines a few px thick show with white between them
# display: mark sizes in px of a whole view (VIEW_PX on the longer side), scaled up to the picture's own size
SHAFT_VIEW, CASING_VIEW, ARROW_VIEW, TIP_VIEW = 8, 2, 90, 4   # arrow shaft, white casing each side, arrow length,
                                                              # clearance between the tip and the nearer copy
OUTLINE_VIEW = 4                                 # the magnifier's black outline
CAP_TITLE, CAP_NOTE, CAP_PANEL, CAP_NUMBER = 14, 12, 24, 20   # text cap heights
MIN_SHAFT = 12     # display: the owner's floor on the arrow's shaft (px of the picture)
MARGIN_VIEW = 12   # display: white margin round the picture and between the panels


def _num(v: float) -> str:
    return f"{v:.0f}" if float(v).is_integer() else f"{v}"


def argument_problems(box: tuple, sheets: str, line_window: tuple, arrow_y: float, keep_clear: list) -> list[str]:
    """What is wrong with the arguments, each saying what was given and what is needed; [] when nothing is.  The
    magnifier shows the BAND_FT of ground the gap is read over, centred on the window's middle and the arrow, so both
    must lie at least BAND_FT / 2 inside the box."""
    x0, y0, x1, y1 = box
    half = BAND_FT / 2
    out = []
    if x1 <= x0:
        out.append(f"the box: X1 must be east of X0 (given X0 {_num(x0)}, X1 {_num(x1)})")
    if y1 <= y0:
        out.append(f"the box: Y1 must be north of Y0 (given Y0 {_num(y0)}, Y1 {_num(y1)})")
    names = sheets.split(",")
    if len(names) != 2 or names[0] == names[1] or not all(names):
        out.append(f"--sheets: needs two different sheet names, comma separated (given {sheets!r})")
    xa, xb = line_window
    if xb <= xa:
        out.append(f"--line-window: XB must be east of XA (given XA {_num(xa)}, XB {_num(xb)})")
    if xa < x0 or xb > x1:
        out.append(f"--line-window: must lie inside the box's x {_num(x0)}-{_num(x1)} (given {_num(xa)}-{_num(xb)})")
    elif not x0 + half <= (xa + xb) / 2 <= x1 - half:
        out.append(f"--line-window: its middle x {_num((xa + xb) / 2)} must be at least {_num(half)} ft inside the "
                   f"box's x {_num(x0)}-{_num(x1)}, for the magnified ground")
    if not y0 + half <= arrow_y <= y1 - half:
        out.append(f"--arrow-y: must be at least {_num(half)} ft inside the box's y {_num(y0)}-{_num(y1)}, for the "
                   f"magnified ground (given {_num(arrow_y)})")
    for cx0, cy0, cx1, cy1 in keep_clear:
        if cx1 <= cx0:
            out.append(f"--keep-clear: X1 must be east of X0 (given X0 {_num(cx0)}, X1 {_num(cx1)})")
        if cy1 <= cy0:
            out.append(f"--keep-clear: Y1 must be north of Y0 (given Y0 {_num(cy0)}, Y1 {_num(cy1)})")
    return out


def gap_text(o: tuple, ft: float) -> str:
    """The number beside the arrow, from one band of line_offsets (o): how far apart the two copies of the line are,
    in whole ft; the copies coincide when the offset reads 0 (x is read to 1 px of ft, half a px on a tie)."""
    d = o[6]
    if d is None:
        raise ValueError(f"no gap to show: a sheet has no ink in the band at y {o[0]:.0f}")
    if d == 0:
        return f"one line here: the two copies coincide (read to {ft:.1f} ft)"
    return f"two copies of this line, {abs(d):.0f} ft apart"


def inset_zoom(gap_ft: float, ft: float, long_px: int) -> int:
    """The magnifier's enlargement (px of the picture per px of the warp): the smallest whole number that draws two
    lines gap_ft apart at least GAP_VIEW_PX apart when the picture, long_px on its longer side, is shrunk to
    VIEW_PX."""
    if gap_ft <= 0:
        raise ValueError("the copies coincide: no gap to magnify")
    return math.ceil(GAP_VIEW_PX * long_px / VIEW_PX * ft / gap_ft - 1e-9)


def inset_place(panel_w: int, panel_h: int, side: int, west_tip: tuple, east_tip: tuple, arrow_len: int,
                keep_out: list) -> tuple:
    """Where the magnifier (side x side px) sits in a panel panel_w x panel_h px: arrow_len px west of west_tip (the
    arrow's tip when it comes from the west, just west of the line), else arrow_len px east of east_tip (its tip from
    the east), vertically centred on the tip (both tips lie on one row) and moved inside the panel, and overlapping no
    keep_out box ((x0, y0, x1, y1) px; touching is not overlapping).  Returns (x, y) of its top-left corner and
    "west" or "east"; ValueError when neither fits."""
    sx, sy = west_tip
    y = int(min(max(sy - side // 2, 0), panel_h - side))
    for x, where in ((sx - arrow_len - side, "west"), (east_tip[0] + arrow_len, "east")):
        if x < 0 or x + side > panel_w or y < 0:
            continue
        if any(x < kx1 and kx0 < x + side and y < ky1 and ky0 < y + side for kx0, ky0, kx1, ky1 in keep_out):
            continue
        return int(x), y, where
    raise ValueError(f"no room for the magnifier beside the spot at ({sx}, {sy}): {side} px square, {arrow_len} px "
                     f"from it, in a panel {panel_w} x {panel_h} px clear of {keep_out}")


def band_rows(arrow_row: int, band_px: int) -> tuple[int, int]:
    """Bands of band_px rows laid so that one is centred on arrow_row: (the first band's first row, the arrow's band's
    index); rows above the first band (fewer than band_px) are not read."""
    start = arrow_row - band_px // 2
    return start % band_px, start // band_px


def pair_ties(ties: list, a: str, b: str, box: tuple) -> dict:
    """The seam record's ties between sheets a and b (either way round, every kind) whose target lies in the box:
    their count and median distance apart before and after (ft); None without ties."""
    x0, y0, x1, y1 = box
    got = [t for t in ties if {t["a"], t["b"]} == {a, b} and x0 <= t["target"][0] <= x1 and y0 <= t["target"][1] <= y1]
    if not got:
        return {"n": 0, "before": None, "after": None}
    return {"n": len(got), "before": float(np.median([t["before_ft"] for t in got])),
            "after": float(np.median([t["after_ft"] for t in got]))}


def _scale(cap: float) -> tuple[float, int]:
    """Font scale and stroke for a cap height of cap px (bold: a stroke of about a sixth of the cap)."""
    return cap / cv2.getTextSize("H", FONT, 1.0, 1)[0][1], max(2, round(cap / 6))


def _text(img: np.ndarray, text: str, x: int, base: int, cap: float) -> None:
    s, th = _scale(cap)
    cv2.putText(img, text, (int(x), int(base)), FONT, s, BLACK, th, cv2.LINE_AA)


def _text_w(text: str, cap: float) -> int:
    s, th = _scale(cap)
    return cv2.getTextSize(text, FONT, s, th)[0][0]


def _arrow(img: np.ndarray, tail: tuple, tip: tuple, shaft: int, casing: int) -> None:
    """A horizontal black arrow from tail to tip, shaft px thick, its head 4 shafts long and 3.4 shafts wide (display),
    on a white casing casing px wide all round."""
    (xt, y), (xh, _) = tail, tip
    d = 1 if xh > xt else -1
    hl, hw, sw = 4 * shaft, 1.7 * shaft, shaft / 2
    xb = xh - d * hl
    poly = np.round([(xt, y - sw), (xb, y - sw), (xb, y - hw), (xh, y), (xb, y + hw), (xb, y + sw),
                     (xt, y + sw)]).astype(np.int32)
    cv2.polylines(img, [poly], True, WHITE, 2 * casing, cv2.LINE_AA)
    cv2.fillPoly(img, [poly], WHITE, cv2.LINE_AA)
    cv2.fillPoly(img, [poly], BLACK, cv2.LINE_AA)


def _plate(img: np.ndarray, lines: list, x: int, y: int, cap: float, pad: int, border: int) -> tuple[int, int]:
    """Lines of text on a white plate with a black border, its top-left corner at (x, y) moved inside img; returns
    the plate's size."""
    lh = int(cap * 1.6)
    w = max(_text_w(t, cap) for t in lines) + 2 * pad
    h = lh * len(lines) + 2 * pad - int(cap * 0.6) + border
    x = int(min(max(x, 0), img.shape[1] - w))
    y = int(min(max(y, 0), img.shape[0] - h))
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), WHITE, -1)
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), BLACK, border)
    for k, t in enumerate(lines):
        _text(img, t, x + pad, y + pad + int(cap) + k * lh, cap)
    return w, h


def _panel(ink: np.ndarray, kp: int, big: np.ndarray, at: tuple, tail: tuple, tip: tuple, number: list,
           sz: dict) -> np.ndarray:
    """One panel: the ink picture enlarged kp times, the magnifier (big, drawn at its own size) at at = (x, y, where)
    with its outline, the arrow from the magnifier's edge to the tip, and the number on a plate above the magnifier
    (below it when there is no room above)."""
    img = cv2.resize(ink, None, fx=kp, fy=kp, interpolation=cv2.INTER_NEAREST)
    x, y, _ = at
    side, o = big.shape[0], sz["outline"]
    cv2.rectangle(img, (x - o - sz["casing"], y - o - sz["casing"]),
                  (x + side + o + sz["casing"] - 1, y + side + o + sz["casing"] - 1), WHITE, -1)
    cv2.rectangle(img, (x - o, y - o), (x + side + o - 1, y + side + o - 1), BLACK, -1)
    img[y:y + side, x:x + side] = big
    _arrow(img, tail, tip, sz["shaft"], sz["casing"])
    lh = int(sz["number"] * 1.6)
    plate_h = lh * len(number) + 2 * sz["pad"]
    plate_w = max(_text_w(t, sz["number"]) for t in number) + 2 * sz["pad"]
    py = y - o - sz["casing"] - plate_h - sz["pad"]
    if py < 0:
        py = y + side + o + sz["casing"] + sz["pad"]
    # the plate's edge nearest the arrow lined up with the magnifier's, so the number sits by the arrow
    px = x + side + o - plate_w if at[2] == "west" else x - o
    _plate(img, number, px, py, sz["number"], sz["pad"], sz["border"])
    return img


def _sizes(long_px: int) -> dict:
    """Display: the marks' sizes in px of a picture long_px on its longer side, from their sizes in a whole view."""
    k = long_px / VIEW_PX
    return {"shaft": max(MIN_SHAFT, math.ceil(SHAFT_VIEW * k)), "casing": math.ceil(CASING_VIEW * k),
            "arrow": math.ceil(ARROW_VIEW * k), "tip": math.ceil(TIP_VIEW * k), "outline": math.ceil(OUTLINE_VIEW * k),
            "title": CAP_TITLE * k, "note": CAP_NOTE * k, "panel": CAP_PANEL * k, "number": CAP_NUMBER * k,
            "pad": math.ceil(6 * k), "border": math.ceil(2 * k), "margin": math.ceil(MARGIN_VIEW * k)}


def _refuse(message: str):
    raise SystemExit(message)


def main(series: str, box: tuple, name: str, sheets: tuple, line_window: tuple, arrow_y: float,
         keep_clear: list, place: str | None = None, sheet_names: tuple | None = None, refuse=_refuse) -> Path:
    """Prints and writes the numbers and the picture; returns the picture's path.  A sheet that is not placed in both
    of agree_series.py's result folders is refused through refuse(message) before anything is warped."""
    x0, y0, x1, y1 = box
    whole_set(series, sheetdata.OUT)
    sids = [f"{series}/{s}" for s in sheets]
    todo, _ = run_series.sheets_of(series)
    placed, _ = spot_look.placed_only(todo, sheetdata.OUT)
    for s in sids:
        if s not in placed:
            refuse(f"--sheets: {s} is not a sheet of {series} placed in both placed_tiled and placed_agree")
    got, ft, warps = spot_look.covering(list(sids), box)
    if len(got) < 2:
        raise SystemExit(f"both sheets must reach the box; only {', '.join(got)} does")
    H, W = warps[(sids[0], "placed_agree")][0].shape
    place = place or name.replace("_", " ")
    sheet_names = sheet_names or tuple(sids)
    out = {"box": list(box), "ft": ft, "W": W, "H": H, "sheets": {}, "line_window": list(line_window),
           "arrow_y": arrow_y, "band_ft": BAND_FT}

    # where both sheets' map areas overlap, under both placements: what the box is trimmed to
    both = np.logical_and.reduce([warps[(s, k)][1] for s in sids for k, _ in KINDS])
    rows, cols = np.flatnonzero(both.any(1)), np.flatnonzero(both.any(0))
    if len(rows):
        ov = [x0 + cols[0] * ft, y1 - (rows[-1] + 1) * ft, x0 + (cols[-1] + 1) * ft, y1 - rows[0] * ft]
        out["both_map_areas"] = [round(v) for v in ov]
        print(f"both sheets' map areas overlap (under both placements) within x {ov[0]:.0f}-{ov[2]:.0f}, "
              f"y {ov[1]:.0f}-{ov[3]:.0f} ft of this box")
    print(f"{series} at {name}: box x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f} ft, {ft:.3f} ft per px ({W} x {H} px)")

    # the line, band by band, bands centred on the arrow's
    xa, xb = line_window
    c0, c1 = int((xa - x0) / ft), int((xb - x0) / ft)
    band_px = int(round(BAND_FT / ft))
    first, k_arrow = band_rows(int((y1 - arrow_y) / ft), band_px)
    fields = ("y", "band_rows", "x_a", "ink_share_a", "x_b", "ink_share_b", "b_minus_a")
    offs, reading = {}, {}
    na, nb = (s.split("/")[1] for s in sids)
    print(f"line window x {xa:.0f}-{xb:.0f}, bands of {BAND_FT:.0f} ft centred on the arrow's (y {arrow_y:.0f}); "
          f"each sheet's line = the column with the most ink summed down the band (no threshold); b - a = {nb} "
          f"minus {na}, ft, read to 1 px = {ft:.2f} ft")
    for kind, _ in KINDS:
        dark =[darkness(warps[(s, kind)][0][first:, c0:c1], warps[(s, kind)][1][first:, c0:c1]) for s in sids]
        offs[kind] = line_offsets(dark[0], dark[1], x0 + c0 * ft, y1 - first * ft, ft, band_px)
        reading[kind] = offs[kind][k_arrow]
    print(f"  {'y':>9s}  {'BEFORE: a x':>11s} {'ink':>5s} {'b x':>9s} {'ink':>5s} {'b - a':>6s}   "
          f"{'AFTER: a x':>10s} {'ink':>5s} {'b x':>9s} {'ink':>5s} {'b - a':>6s}")
    fx = lambda v: "-" if v is None else f"{v:.0f}"
    fd = lambda v: "-" if v is None else f"{v:+.1f}"
    for i, (ob, oa) in enumerate(zip(*(offs[k] for k, _ in KINDS))):
        print(f"  {ob[0]:9.0f}  {fx(ob[2]):>11s} {ob[3]:5.2f} {fx(ob[4]):>9s} {ob[5]:5.2f} {fd(ob[6]):>6s}   "
              f"{fx(oa[2]):>10s} {oa[3]:5.2f} {fx(oa[4]):>9s} {oa[5]:5.2f} {fd(oa[6]):>6s}"
              f"{'   <- the arrow' if i == k_arrow else ''}")
    out["bands"] = {kind: [dict(zip(fields, o)) for o in offs[kind]] for kind, _ in KINDS}
    out["arrow_band"] = {kind: dict(zip(fields, reading[kind])) for kind, _ in KINDS}
    numbers = {kind: gap_text(reading[kind], ft) for kind, _ in KINDS}
    gaps = [abs(reading[kind][6]) for kind, _ in KINDS if reading[kind][6]]
    if len(gaps) < 2:
        raise SystemExit(f"at the arrow the copies coincide or a sheet has no ink: {numbers}; no gap to magnify")

    # the crossings both sheets drew in this box
    rec = json.loads((sheetdata.OUT / "agree" / f"{series}_agree.json").read_text())
    ties = pair_ties(rec["ties"], *sids, box)
    out["ties"] = ties
    if not ties["n"]:
        raise SystemExit(f"the seam record has no tie of {sids[0]} and {sids[1]} in the box: no summary to give")
    print(f"ties of {sids[0]} and {sids[1]} in the box: n {ties['n']}, median {ties['before']:.1f} -> "
          f"{ties['after']:.1f} ft")

    # the picture: the largest whole enlargement of the map that keeps it under MAX_SIDE a side
    inks = {kind: spot_look.ink_layer([warps[(s, kind)][0] for s in sids], [warps[(s, kind)][1] for s in sids],
                                      [c for c, _ in COLOURS])[0] for kind, _ in KINDS}
    r_band = first + k_arrow * band_px                       # the arrow's band: its first row in the warp
    cx = (c0 + c1) // 2 - band_px // 2                       # the magnified ground's first column
    fine = {}

    def magnified(zoom: int) -> dict:
        """The arrow's band's ground (band_px warp px square, from row r_band and column cx) warped again at ft / zoom
        per px, each px taking its scan px as scanned (nearest): each sheet's ink layer, by kind."""
        if zoom not in fine:
            n = band_px * zoom
            world = warpbox.world_grid(x0 + cx * ft, y1 - r_band * ft, ft / zoom, n, n)
            w = {(s, k): warpbox.warp_box(s, k, world, n, n, nearest=True) for s in sids for k, _ in KINDS}
            fine[zoom] = {k: spot_look.ink_layer([w[(s, k)][0] for s in sids], [w[(s, k)][1] for s in sids],
                                                 [c for c, _ in COLOURS])[0] for k, _ in KINDS}
        return fine[zoom]
    west_x = min(min(reading[k][2], reading[k][4]) for k, _ in KINDS)
    east_x = max(max(reading[k][2], reading[k][4]) for k, _ in KINDS)
    title = (f"RESULT: {place}, {series}: the two sheets that overlap here, {sheet_names[0]} in blue, "
             f"{sheet_names[1]} in green, before and after they were made to agree")
    labels = {"placed_tiled": "BEFORE the sheets were made to agree", "placed_agree": "AFTER"}
    pic = sheetdata.OUT / "agree" / f"{series}_pair_{name}.jpg"
    for kp in range(int(MAX_SIDE // (2 * W)), 0, -1):
        long_px = 2 * W * kp
        for _ in range(8):                                  # engineering: sizes settle in two or three rounds
            sz = _sizes(long_px)
            zoom = inset_zoom(min(gaps), ft, long_px)
            side = band_px * zoom
            spot_y = int((r_band + band_px / 2) * kp)
            keep = [(c0 * kp, 0, c1 * kp, H * kp)] + [
                (int((a - x0) / ft * kp), int((y1 - d) / ft * kp), int((c - x0) / ft * kp), int((y1 - b) / ft * kp))
                for a, b, c, d in keep_clear]
            tip_w = (int((west_x - x0) / ft * kp) - sz["tip"], spot_y)
            tip_e = (int((east_x - x0) / ft * kp) + sz["tip"], spot_y)
            at = inset_place(W * kp, H * kp, side, tip_w, tip_e, sz["arrow"], keep)
            tip = tip_w if at[2] == "west" else tip_e
            tail_x = at[0] + side + sz["outline"] if at[2] == "west" else at[0] - sz["outline"]
            tail = (tail_x, int(min(max(spot_y, at[1] + 2 * sz["shaft"]), at[1] + side - 2 * sz["shaft"])))
            panels = []
            for kind, _ in KINDS:
                body = _panel(inks[kind], kp, magnified(zoom)[kind], at, tail, tip, numbers[kind].split(", "), sz)
                head = np.full((int(sz["panel"] * 2.0), body.shape[1], 3), 255, np.uint8)
                _text(head, labels[kind], 0, int(sz["panel"] * 1.5), sz["panel"])
                panels.append(np.vstack([head, body]))
            m = sz["margin"]
            row = np.hstack([panels[0], np.full((panels[0].shape[0], 3 * m, 3), 255, np.uint8), panels[1]])
            note = (f"Where the sheets agree the ink is dark. Blue and green side by side = they disagree. "
                    f"Crossings both drew: {ties['before']:.0f} ft apart before, {ties['after']:.0f} ft after "
                    f"(median of {ties['n']}). Map {kp}x, magnifiers {zoom}x.")
            caps = {}
            for key, text in (("title", title), ("note", note)):  # one line each: smaller type if it would not fit
                caps[key] = min(sz[key], sz[key] * row.shape[1] / _text_w(text, sz[key]))
            th = int(caps["title"] * 1.8 + caps["note"] * 1.8 + m)
            top = np.full((th, row.shape[1], 3), 255, np.uint8)
            _text(top, title, 0, int(caps["title"] * 1.4), caps["title"])
            _text(top, note, 0, int(caps["title"] * 1.8 + caps["note"] * 1.4), caps["note"])
            img = np.pad(np.vstack([top, row]), ((m, m), (m, m), (0, 0)), constant_values=255)
            if max(img.shape[:2]) <= long_px:
                break
            long_px = max(img.shape[:2])
        if max(img.shape[:2]) < MAX_SIDE:
            break
    else:
        raise SystemExit(f"the picture does not fit under {MAX_SIDE} px a side")
    cv2.imwrite(str(pic), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out.update({"picture": pic.name, "size_px": [img.shape[1], img.shape[0]], "map_enlargement": kp,
                "magnifier_enlargement": zoom, "magnifier_ground_ft": band_px * ft, "magnifier_side_px": side,
                "magnifier_at": at, "arrow_tip_px": tip, "arrow_tail_px": tail, "numbers": numbers, "title": title,
                "note": note, "drawn_px": {k: v for k, v in sz.items()}, "title_caps_px": caps})
    print(f"arrow band y {reading['placed_agree'][0]:.0f}: BEFORE '{numbers['placed_tiled']}', AFTER "
          f"'{numbers['placed_agree']}'; map {kp}x, magnifier {zoom}x ({band_px * ft:.0f} ft square, {side} px), "
          f"{at[2]} of the line")
    print(f"{pic} ({img.shape[1]} x {img.shape[0]} px)")
    (pic.with_suffix(".json")).write_text(json.dumps(out, indent=1))
    print(pic.with_suffix(".json"))
    return pic


def cli(argv: list | None = None) -> Path:
    """The command line (argv, or sys.argv's): every bad argument is refused (argparse's usage error, exit 2) before
    anything is warped; then main."""
    ap = argparse.ArgumentParser(description="two overlapping sheets at one spot, before and after, one arrow")
    ap.add_argument("series")
    ap.add_argument("box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"), help="today's map, EPSG:2227 ft")
    ap.add_argument("--name", required=True, help="the spot's name, in the output file names")
    ap.add_argument("--sheets", required=True, help="the two sheets (names without the series), comma separated")
    ap.add_argument("--line-window", nargs=2, type=float, required=True, metavar=("XA", "XB"),
                    help="the x range (ft) holding one north-south printed line of each sheet")
    ap.add_argument("--arrow-y", type=float, required=True, help="the y (ft) the arrow points at on that line")
    ap.add_argument("--keep-clear", nargs=4, type=float, action="append", default=[],
                    metavar=("X0", "Y0", "X1", "Y1"), help="ground (ft) the magnifier must not cover")
    ap.add_argument("--place", help="display only: the place's name in the title")
    ap.add_argument("--sheet-names", nargs=2, metavar=("TEXT_A", "TEXT_B"),
                    help="display only: the two sheets in words, for the title")
    a = ap.parse_args(argv)
    for problem in argument_problems(tuple(a.box), a.sheets, tuple(a.line_window), a.arrow_y,
                                     [tuple(c) for c in a.keep_clear]):
        ap.error(problem)
    return main(a.series, tuple(a.box), a.name, tuple(a.sheets.split(",")), tuple(a.line_window), a.arrow_y,
                [tuple(c) for c in a.keep_clear], a.place, None if a.sheet_names is None else tuple(a.sheet_names),
                ap.error)


if __name__ == "__main__":
    cli()
