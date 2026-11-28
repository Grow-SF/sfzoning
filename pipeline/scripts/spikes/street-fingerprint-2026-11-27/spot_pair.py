"""SPIKE (2026-11-27): one simple picture of two overlapping sheets at one spot, before and after they agreed.

The owner could not read spot_look.py's pictures of Glen Park (four sheets, dashed edges, dots, bars, a table) and
asked for one picture instead: the same box of today's map (EPSG:2227 ft) twice, BEFORE (placed_tiled) on the left and
AFTER (placed_agree) on the right, showing only the two named sheets, each warped onto today's map and drawn in its
colour by the scan's darkness (spot_look.ink_layer: no threshold, dark where their ink coincides), with one arrow per
panel at one printed north-south line both sheets draw, one magnifier at the arrow and one number beside it.  The map
is drawn at the largest whole nearest-neighbour enlargement that keeps the picture under diff_today.MAX_SIDE a side.

What depends on what.  The map's scale is the finer of the two sheets' own ft per scan px under placed_agree
(warpbox.own_ft_per_px, as spot_look.covering sets it); the box's px size follows, and from it the map's enlargement,
the picture's size and every mark's size (plan_picture, _sizes: display constants only).  The magnifier is
INSET_VIEW px square in a whole view (VIEW_PX on the longer side), centred on the line window's middle and the arrow.
Its enlargement (inset_zoom) is the smallest whole number that draws one scan px of the coarser sheet (the larger
own_ft_per_px of the two sheets under both placements) at least SCAN_PX_VIEW px wide in a whole view, and the ground
it shows is the inset's px size over that enlargement.  None of this reads the scans, so before anything is warped
the run refuses a magnified ground that does not lie wholly inside the box (ground_problem) and a magnifier with no
room in the panel for a copy anywhere in the line window (magnifier_room).  The
magnifier's ground is then warped at ft / enlargement per px, each px taking its scan px as scanned (nearest), so the
scan's own px show as blocks where they lie.

The number on each plate is read from that magnifier's own warp, the ground drawn beside it: spot_look.line_offsets
over the line window's columns and all the magnifier's rows as one band (magnifier_reading: the column with the most
ink summed down the band, no threshold), so the number describes what is shown.  A copy's position is known no
better than its sheet's own scan px, so one rule (line_change) reads both readings against one scan px of the
coarser sheet: a gap within it, as stated (stated_bound: rounded up to a tenth of a foot), is one line ("agree to
within N ft"), a two-copy gap always prints above that bound (gap_ft_text), and AFTER is unchanged when the signed
offsets agree within one scan px, or the copies are now on the other side.  A missing reading says whether the sheet
has no ink at the arrow or the arrow is outside its map area (reading_problem).  The plates (plate_lines), the second
title line (note_text) and the verdict printed and recorded all come from that rule (wording).  The second title
line also says where the change is: the median distance, before and after, between the crossings both sheets drew
in the box (the seam record's ties of this pair with their target in the box, every kind).

For the record, the line window is also read band by band down the whole box at the magnifier's scale and grid (a
strip of the window's columns, bands as tall as the magnifier, one of them the magnifier's own ground), printed and
written to the json, so the arrowed spot can be read against the rest; the box where both sheets' map areas overlap
(under both placements) is printed, to trim the box to.  Bad arguments are refused before anything is warped, and a
series whose placements are cut short mid-write is refused (series_set.whole_set).  Writes
agree/<series>_pair_<name>.jpg and agree/<series>_pair_<name>.json.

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
from spot_look import KINDS, VIEW_PX, darkness, line_offsets  # noqa: E402

COLOURS = (((255, 90, 0), "blue"), ((0, 160, 0), "green"))   # BGR: spot_look's blue and green, sheet A then B
SCAN_PX_VIEW = 6   # display: the magnifier draws one scan px of the coarser sheet at least this many px wide in a
                   # whole view (VIEW_PX on the longer side), so the scan's own px show as blocks and two copies a few
                   # scan px apart show as two lines side by side

# display: the picture's layout.  Mark sizes are px of a whole view (VIEW_PX on the longer side), scaled up to the
# picture's own size by _sizes; the text spacings are in cap heights of the text they space.
SHAFT_VIEW, CASING_VIEW, ARROW_VIEW, TIP_VIEW = 8, 2, 90, 4   # arrow shaft, white casing each side, arrow length,
                                                              # clearance between the tip and the nearer copy
OUTLINE_VIEW = 4          # the magnifier's black outline
INSET_VIEW = 280          # the magnifier's side
CAP_TITLE, CAP_NOTE, CAP_PANEL, CAP_NUMBER = 14, 12, 24, 20   # text cap heights
PAD_VIEW, BORDER_VIEW = 6, 2                                   # a plate's padding and border
MARGIN_VIEW = 12          # white margin round the picture
PANEL_GAP = 3             # white between the panels, in margins
MIN_SHAFT = 12            # the owner's floor on the arrow's shaft (px of the picture)
LINE_STEP = 1.6           # baseline to baseline of a plate's lines
DESCENT = 0.6             # the part of a line step below the last baseline that a plate leaves out
LABEL_BAND, LABEL_BASE = 2.0, 1.5    # the panel label's band height and its baseline from the band's top
TITLE_STEP, TITLE_BASE = 1.8, 1.4    # the title lines' band heights and their baselines from each band's top
TAIL_IN = 2               # the arrow's tail stays this many shafts inside the magnifier's side
JPEG_QUALITY = 92


def _num(v: float) -> str:
    return f"{v:.0f}" if float(v).is_integer() else f"{v}"


def argument_problems(box: tuple, sheets: str, line_window: tuple, keep_clear: list) -> list[str]:
    """What is wrong with the arguments, each saying what was given and what is needed; [] when nothing is.  Where
    --arrow-y may lie is decided with the magnified ground's size (ground_problem), before any warping."""
    x0, y0, x1, y1 = box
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
    for cx0, cy0, cx1, cy1 in keep_clear:
        if cx1 <= cx0:
            out.append(f"--keep-clear: X1 must be east of X0 (given X0 {_num(cx0)}, X1 {_num(cx1)})")
        if cy1 <= cy0:
            out.append(f"--keep-clear: Y1 must be north of Y0 (given Y0 {_num(cy0)}, Y1 {_num(cy1)})")
    return out


def same_within_scan_px(d_before: float, d_after: float, scan_px_ft: float) -> bool:
    """Whether two offsets (b minus a, ft, signed: copies that swap sides have moved by the sum of their gaps) are the
    same to the precision a copy's position has: within one scan px (ft) of the coarser of the two sheets."""
    return abs(d_after - d_before) <= scan_px_ft


def _tenths_up(ft: float) -> int:
    """A length (ft, either sign) in tenths of a foot, rounded up (display: the plates' precision)."""
    # engineering: rounding to 9 places first keeps float noise (5.3 * 10 = 52.999..., or 53.00000000000001) from
    # moving a length that is a whole number of tenths into the next tenth
    return math.ceil(round(abs(ft) * 10, 9))


def stated_bound(scan_px_ft: float) -> float:
    """The one-line bound as the plates state it: one scan px of the coarser sheet rounded up to a tenth of a foot,
    so it is never under a gap it covers."""
    return _tenths_up(scan_px_ft) / 10


def within_bound(gap: float, scan_px_ft: float) -> bool:
    """Whether a gap (ft, either sign) is one line: within the stated bound, both judged in the same rounded-up tenths
    the plates print, so the verdict (line_change) and the printed gap (gap_ft_text) can never disagree."""
    return _tenths_up(gap) <= _tenths_up(scan_px_ft)


def gap_ft_text(gap: float, scan_px_ft: float) -> str:
    """A two-copy gap (ft, either sign) as printed: to the foot when that is above the stated one-line bound
    (stated_bound), else to a tenth rounded up, which is then above it too (within_bound is false); so a printed gap
    never contradicts the other plate's "agree to within N ft".  ValueError for a gap within the bound: that is one
    line, not a gap."""
    bound, g = stated_bound(scan_px_ft), abs(gap)
    if within_bound(g, scan_px_ft):
        raise ValueError(f"{g} ft is within the stated one-line bound of {bound} ft")
    foot = f"{g:.0f}"
    return foot if float(foot) > bound else f"{_tenths_up(g) / 10:.1f}"


def line_change(d_before: float | None, d_after: float | None, scan_px_ft: float) -> str:
    """What the arrowed line did, from the magnifiers' offsets (b minus a, ft): a gap within one scan px of the
    coarser sheet cannot be told from none, so the copies are one line there, up to the bound as the plates state it
    (stated_bound: that px rounded up to a tenth of a foot), so what is said and what is decided cannot differ.  "one
    line" (before and after), "closed" (apart, then one line), "opened" (one line, then apart), "unchanged" (apart, the
    same within a scan px: same_within_scan_px), "swapped" (apart on the other side) or "changed" (apart on the same
    side, by more than a scan px).  ValueError when a reading is missing (reading_problem says which sheet and why)."""
    if d_before is None or d_after is None:
        raise ValueError("no gap to show: no reading of a sheet in the magnified ground")
    one_b, one_a = within_bound(d_before, scan_px_ft), within_bound(d_after, scan_px_ft)
    if one_b or one_a:
        return {(True, True): "one line", (False, True): "closed", (True, False): "opened"}[(one_b, one_a)]
    if same_within_scan_px(d_before, d_after, scan_px_ft):
        return "unchanged"
    return "swapped" if (d_before > 0) != (d_after > 0) else "changed"


def plate_lines(d_before: float | None, d_after: float | None, scan_px_ft: float) -> dict:
    """The two plates' lines, by kind, from the magnifiers' offsets (b minus a, ft), as line_change decides: "about N
    ft apart" (gap_ft_text) for two copies, "the two copies agree to within N ft" (stated_bound) for one line; AFTER
    says "unchanged" or "now on the other side" where the line is."""
    change = line_change(d_before, d_after, scan_px_ft)
    one = ["one line:", f"the two copies agree to within {stated_bound(scan_px_ft)} ft"]
    two = lambda d: ["two copies of this line,", f"about {gap_ft_text(d, scan_px_ft)} ft apart"]
    before = one if change in ("one line", "opened") else two(d_before)
    if change in ("one line", "closed"):
        after = one
    elif change in ("opened", "changed"):
        after = two(d_after)
    else:
        a = gap_ft_text(d_after, scan_px_ft)
        after = ["still two copies,", f"about {a} ft apart: unchanged" if change == "unchanged"
                 else f"about {a} ft apart, now on the other side"]
    return {"placed_tiled": before, "placed_agree": after}


def note_text(ties: dict, d_before: float, d_after: float, scan_px_ft: float) -> str:
    """The second title line: how to read the colours, where the change is (the crossings both sheets drew, median
    before and after) and what the arrowed line did (line_change)."""
    change = line_change(d_before, d_after, scan_px_ft)
    px = stated_bound(scan_px_ft)                                         # as on the plates
    gap = lambda d: None if within_bound(d, scan_px_ft) else gap_ft_text(d, scan_px_ft)
    b, a = gap(d_before), gap(d_after)
    line = {"one line": f"the arrowed line was one line before and after (to within {px} ft)",
            "closed": f"the arrowed line closed (to within {px} ft)",
            "opened": f"the arrowed line came apart, now about {a} ft",
            "unchanged": "the arrowed line did not close",
            "swapped": f"the arrowed line's copies swapped sides, now about {a} ft apart",
            "changed": f"the arrowed line went from about {b} to {a} ft apart"}[change]
    return (f"Where the sheets agree the ink is dark. Blue and green side by side = they disagree. Across the grid, "
            f"crossings both sheets drew went from {ties['before']:.0f} to {ties['after']:.0f} ft apart (median of "
            f"{ties['n']}); {line}.")


def wording(ties: dict, d_before: float | None, d_after: float | None, scan_px_ft: float) -> dict:
    """Everything said about the arrowed line, from one verdict: line_change's word, the plates and the note line, so
    nothing printed or recorded can disagree with the picture."""
    return {"line_change": line_change(d_before, d_after, scan_px_ft),
            "plates": plate_lines(d_before, d_after, scan_px_ft),
            "note": note_text(ties, d_before, d_after, scan_px_ft)}


def inset_zoom(scan_px_ft: float, ft: float, long_px: int) -> int:
    """The magnifier's enlargement (px of the picture per px of the map's warp, ft per px): the smallest whole number
    that draws one scan px of scan_px_ft at least SCAN_PX_VIEW px wide when the picture, long_px on its longer side,
    is shrunk to VIEW_PX."""
    if scan_px_ft <= 0:
        raise ValueError(f"no scan px to draw: {scan_px_ft} ft")
    # engineering: 1e-9 keeps a ratio that is a whole number up to float error from being rounded up past it
    return math.ceil(SCAN_PX_VIEW * long_px / VIEW_PX * ft / scan_px_ft - 1e-9)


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


def ground_problem(box: tuple, centre: tuple, ground_ft: float) -> str | None:
    """What is wrong with the magnified ground, ground_ft square centred on centre (the line window's middle x, the
    arrow's y), when it does not lie wholly inside the box (touching its edge is inside); None when it does."""
    x0, y0, x1, y1 = box
    cx, cy, half = centre[0], centre[1], ground_ft / 2
    if x0 <= cx - half and cx + half <= x1 and y0 <= cy - half and cy + half <= y1:
        return None
    return (f"the magnified ground, {ground_ft:.0f} ft square centred on x {cx:.0f}, y {cy:.0f}, does not lie inside "
            f"the box x {_num(x0)}-{_num(x1)}, y {_num(y0)}-{_num(y1)}: --arrow-y and the line window's middle must "
            f"be at least {math.ceil(half)} ft inside it")


def window_columns(x0: float, f: float, width: int, line_window: tuple) -> tuple[int, int]:
    """The columns [c0, c1) of a grid width px wide from x0 at f ft per px that the line window covers (as spot_look
    takes them), clipped to the grid."""
    xa, xb = line_window
    return max(0, int((xa - x0) / f)), min(width, int((xb - x0) / f))


def magnifier_reading(dark_a: np.ndarray, dark_b: np.ndarray, x0: float, y1: float, f: float,
                      line_window: tuple) -> dict:
    """The gap the magnifier shows: line_offsets over the line window's columns of the magnifier's own darkness
    (dark_a, dark_b: (n, n), its grid from top-left (x0, y1) at f ft per px) and all its rows as one band.  Returns
    the reading's fields, the px size read at, and the x and y ranges read (ft)."""
    c0, c1 = window_columns(x0, f, dark_a.shape[1], line_window)
    n = dark_a.shape[0]
    y, rows, xa, sa, xb, sb, d = line_offsets(dark_a[:, c0:c1], dark_b[:, c0:c1], x0 + c0 * f, y1, f, n)[0]
    return {"y": y, "band_rows": rows, "x_a": xa, "ink_share_a": sa, "x_b": xb, "ink_share_b": sb, "b_minus_a": d,
            "px_ft": f, "x_range": [x0 + c0 * f, x0 + c1 * f], "y_range": [y1 - n * f, y1]}


def reading_problem(reading: dict, kept: tuple, names: tuple) -> str | None:
    """Why a magnifier reading (magnifier_reading) lacks a sheet's line, per sheet: kept (bool a, bool b) says whether
    any of the line window's px in the magnifier lie inside that sheet's map area (its frame cut's kept area).  None
    when both sheets were read."""
    out = []
    for x, k, name in ((reading["x_a"], kept[0], names[0]), (reading["x_b"], kept[1], names[1])):
        if x is None:
            out.append(f"sheet {name} has no ink at the arrow" if k
                       else f"the arrow is outside sheet {name}'s map area")
    return "; ".join(out) or None


def magnifier_room(panel_w: int, panel_h: int, side: int, window_px: tuple, spot_y: int, tip: int, arrow_len: int,
                   keep_out: list) -> str | None:
    """Whether the magnifier can sit beside the arrow before the copies are read: the copies lie somewhere in the line
    window's columns window_px (c0, c1, panel px), the arrow's tip tip px beside the nearer one, so there is room when
    inset_place fits for a copy at some column of the window; None then, else what does not fit."""
    c0, c1 = window_px
    for c in range(c0, c1 + 1):
        try:
            inset_place(panel_w, panel_h, side, (c - tip, spot_y), (c + tip, spot_y), arrow_len, keep_out)
            return None
        except ValueError:
            continue
    return (f"no room for the magnifier ({side} px square, {arrow_len} px from the arrow's tip) beside columns "
            f"{c0}-{c1} at row {spot_y}, in a panel {panel_w} x {panel_h} px clear of {keep_out}")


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
    """Font scale and stroke for a cap height of cap px (display: bold, a stroke of about a sixth of the cap)."""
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


def _plate_size(lines: list, sz: dict) -> tuple[int, int]:
    cap, pad = sz["number"], sz["pad"]
    return (max(_text_w(t, cap) for t in lines) + 2 * pad,
            int(cap * LINE_STEP) * len(lines) + 2 * pad - int(cap * DESCENT) + sz["border"])


def _plate(img: np.ndarray, lines: list, x: int, y: int, sz: dict) -> None:
    """Lines of text on a white plate with a black border, its top-left corner at (x, y) moved inside img."""
    cap, pad = sz["number"], sz["pad"]
    w, h = _plate_size(lines, sz)
    x = int(min(max(x, 0), img.shape[1] - w))
    y = int(min(max(y, 0), img.shape[0] - h))
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), WHITE, -1)
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), BLACK, sz["border"])
    for k, t in enumerate(lines):
        _text(img, t, x + pad, y + pad + int(cap) + k * int(cap * LINE_STEP), cap)


def _panel(ink: np.ndarray, kp: int, big: np.ndarray, at: tuple, tail: tuple, tip: tuple, number: list,
           sz: dict) -> np.ndarray:
    """One panel: the ink picture enlarged kp times, the magnifier (big, drawn at its own size) at at = (x, y, where)
    with its outline, the arrow from the magnifier's edge to the tip, and the number on a plate above the magnifier
    (below it when there is no room above), its edge nearest the arrow lined up with the magnifier's."""
    img = cv2.resize(ink, None, fx=kp, fy=kp, interpolation=cv2.INTER_NEAREST)
    x, y, _ = at
    side, o, c = big.shape[0], sz["outline"], sz["casing"]
    cv2.rectangle(img, (x - o - c, y - o - c), (x + side + o + c - 1, y + side + o + c - 1), WHITE, -1)
    cv2.rectangle(img, (x - o, y - o), (x + side + o - 1, y + side + o - 1), BLACK, -1)
    img[y:y + side, x:x + side] = big
    _arrow(img, tail, tip, sz["shaft"], c)
    plate_w, plate_h = _plate_size(number, sz)
    py = y - o - c - plate_h - sz["pad"]
    if py < 0:
        py = y + side + o + c + sz["pad"]
    px = x + side + o - plate_w if at[2] == "west" else x - o
    _plate(img, number, px, py, sz)
    return img


def _sizes(long_px: int) -> dict:
    """Display: the marks' sizes in px of a picture long_px on its longer side, from their sizes in a whole view."""
    k = long_px / VIEW_PX
    return {"shaft": max(MIN_SHAFT, math.ceil(SHAFT_VIEW * k)), "casing": math.ceil(CASING_VIEW * k),
            "arrow": math.ceil(ARROW_VIEW * k), "tip": math.ceil(TIP_VIEW * k), "outline": math.ceil(OUTLINE_VIEW * k),
            "inset": math.ceil(INSET_VIEW * k), "title": CAP_TITLE * k, "note": CAP_NOTE * k, "panel": CAP_PANEL * k,
            "number": CAP_NUMBER * k, "pad": math.ceil(PAD_VIEW * k), "border": math.ceil(BORDER_VIEW * k),
            "margin": math.ceil(MARGIN_VIEW * k)}


def _picture_size(W: int, H: int, kp: int, sz: dict) -> tuple[int, int]:
    """The picture's width and height (px) for a map of W x H px enlarged kp times and the mark sizes sz: two panels
    with their label bands, the gap between them, the two title lines' band (its height set by the full cap heights,
    whatever the text's own size) and the margin round it all."""
    m = sz["margin"]
    top = int(sz["title"] * TITLE_STEP + sz["note"] * TITLE_STEP + m)
    return 2 * W * kp + PANEL_GAP * m + 2 * m, top + int(sz["panel"] * LABEL_BAND) + H * kp + 2 * m


def plan_picture(W: int, H: int) -> tuple[int, int, dict]:
    """The map's enlargement (the largest whole one that keeps the picture under MAX_SIDE a side), the picture's
    longer side and the mark sizes for it (_sizes), from the map's px size alone: decided before anything is warped."""
    for kp in range(int(MAX_SIDE // (2 * W)), 0, -1):
        long_px = 2 * W * kp
        for _ in range(8):                                  # engineering: sizes settle in two or three rounds
            sz = _sizes(long_px)
            size = max(_picture_size(W, H, kp, sz))
            if size <= long_px:
                break
            long_px = size
        if size < MAX_SIDE:
            return kp, long_px, sz
    raise SystemExit(f"the picture does not fit under {MAX_SIDE} px a side")


def _refuse(message: str):
    raise SystemExit(message)


def _table(offs: dict, mark: int | None) -> None:
    """Prints the band readings of both kinds side by side, the band mark flagged."""
    fx = lambda v: "-" if v is None else f"{v:.1f}"
    fd = lambda v: "-" if v is None else f"{v:+.1f}"
    print(f"  {'y':>9s}  {'BEFORE: a x':>11s} {'ink':>5s} {'b x':>9s} {'ink':>5s} {'b - a':>6s}   "
          f"{'AFTER: a x':>10s} {'ink':>5s} {'b x':>9s} {'ink':>5s} {'b - a':>6s}")
    for i, (ob, oa) in enumerate(zip(*(offs[k] for k, _ in KINDS))):
        print(f"  {ob[0]:9.0f}  {fx(ob[2]):>11s} {ob[3]:5.2f} {fx(ob[4]):>9s} {ob[5]:5.2f} {fd(ob[6]):>6s}   "
              f"{fx(oa[2]):>10s} {oa[3]:5.2f} {fx(oa[4]):>9s} {oa[5]:5.2f} {fd(oa[6]):>6s}"
              f"{'   <- the magnifier' if i == mark else ''}")


def main(series: str, box: tuple, name: str, sheets: tuple, line_window: tuple, arrow_y: float,
         keep_clear: list, place: str | None = None, sheet_names: tuple | None = None, refuse=_refuse) -> Path:
    """Prints and writes the numbers and the picture; returns the picture's path.  A sheet that is not placed in both
    of agree_series.py's result folders, and a magnified ground that would not lie wholly inside the box, are refused
    through refuse(message) before anything is warped."""
    x0, y0, x1, y1 = box
    whole_set(series, sheetdata.OUT)
    sids = [f"{series}/{s}" for s in sheets]
    todo, _ = run_series.sheets_of(series)
    placed, _ = spot_look.placed_only(todo, sheetdata.OUT)
    for s in sids:
        if s not in placed:
            refuse(f"--sheets: {s} is not a sheet of {series} placed in both placed_tiled and placed_agree")

    # everything the picture's layout and the magnified ground depend on, from the placements alone (no warping)
    own = {s: {k: warpbox.own_ft_per_px(s, k) for k, _ in KINDS} for s in sids}
    scan_px_ft = max(v for s in sids for v in own[s].values())      # the coarser sheet's own scan px
    ft = min(own[s]["placed_agree"] for s in sids)                  # the map's scale, as spot_look.covering sets it
    W, H = int(round((x1 - x0) / ft)), int(round((y1 - y0) / ft))
    kp, long_px, sz = plan_picture(W, H)
    zoom = inset_zoom(scan_px_ft, ft, long_px)
    side = sz["inset"]
    xm = sum(line_window) / 2
    problem = ground_problem(box, (xm, arrow_y), side * ft / zoom)
    if problem:
        refuse(problem)
    c0, c1 = window_columns(x0, ft, W, line_window)
    spot_y = int((y1 - arrow_y) / ft * kp)
    keep = [(c0 * kp, 0, c1 * kp, H * kp)] + [
        (int((a - x0) / ft * kp), int((y1 - t) / ft * kp), int((c - x0) / ft * kp), int((y1 - b) / ft * kp))
        for a, b, c, t in keep_clear]
    xa, xb = line_window
    window_px = (int((xa - x0) / ft * kp), int((xb - x0) / ft * kp))
    no_room = (f"no room for the magnifier ({side} px square, {sz['arrow']} px from the arrow's tip) beside the line "
               f"window x {_num(xa)}-{_num(xb)} at y {_num(arrow_y)}, in a panel {W * kp} x {H * kp} px clear of the "
               f"line window and the --keep-clear ground")
    if magnifier_room(W * kp, H * kp, side, window_px, spot_y, sz["tip"], sz["arrow"], keep):
        refuse(no_room)

    got, ft_box, warps = spot_look.covering(list(sids), box)
    if len(got) < 2:
        raise SystemExit(f"both sheets must reach the box; only {', '.join(got)} does")
    if ft_box != ft or warps[(sids[0], "placed_agree")][0].shape != (H, W):
        raise SystemExit(f"the box was warped at {ft_box} ft per px, not the {ft} planned")
    place = place or name.replace("_", " ")
    sheet_names = sheet_names or tuple(sids)
    out = {"box": list(box), "ft": ft, "W": W, "H": H, "line_window": list(line_window), "arrow_y": arrow_y,
           "sheets": {s: {"colour": COLOURS[i][1], "words": sheet_names[i], "own_ft_per_px": own[s]}
                      for i, s in enumerate(sids)},
           "coarser_scan_px_ft": scan_px_ft}

    # where both sheets' map areas overlap, under both placements: what the box is trimmed to
    both = np.logical_and.reduce([warps[(s, k)][1] for s in sids for k, _ in KINDS])
    rows, cols = np.flatnonzero(both.any(1)), np.flatnonzero(both.any(0))
    if len(rows):
        ov = [x0 + cols[0] * ft, y1 - (rows[-1] + 1) * ft, x0 + (cols[-1] + 1) * ft, y1 - rows[0] * ft]
        out["both_map_areas"] = [round(v) for v in ov]
        print(f"both sheets' map areas overlap (under both placements) within x {ov[0]:.0f}-{ov[2]:.0f}, "
              f"y {ov[1]:.0f}-{ov[3]:.0f} ft of this box")
    print(f"{series} at {name}: box x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f} ft, {ft:.3f} ft per px ({W} x {H} px); "
          f"own scan px: " + ", ".join(f"{s} {own[s]['placed_tiled']:.3f} / {own[s]['placed_agree']:.3f} ft"
                                       for s in sids))

    # the crossings both sheets drew in this box
    rec = json.loads((sheetdata.OUT / "agree" / f"{series}_agree.json").read_text())
    ties = pair_ties(rec["ties"], *sids, box)
    out["ties"] = ties
    if not ties["n"]:
        raise SystemExit(f"the seam record has no tie of {sids[0]} and {sids[1]} in the box: no summary to give")
    print(f"ties of {sids[0]} and {sids[1]} in the box: n {ties['n']}, median {ties['before']:.1f} -> "
          f"{ties['after']:.1f} ft")

    inks = {kind: spot_look.ink_layer([warps[(s, kind)][0] for s in sids], [warps[(s, kind)][1] for s in sids],
                                      [c for c, _ in COLOURS])[0] for kind, _ in KINDS}

    # the magnifier: its ground, side px square at ft / zoom per px centred on (xm, arrow_y), warped nearest, and the
    # gap read over exactly that ground
    f = ft / zoom
    gx0, gy1 = xm - side * f / 2, arrow_y + side * f / 2
    world = warpbox.world_grid(gx0, gy1, f, side, side)
    mw = {(s, k): warpbox.warp_box(s, k, world, side, side, nearest=True) for s in sids for k, _ in KINDS}
    mag = {k: spot_look.ink_layer([mw[(s, k)][0] for s in sids], [mw[(s, k)][1] for s in sids],
                                  [c for c, _ in COLOURS])[0] for k, _ in KINDS}
    reads = {}
    for kind, label in KINDS:
        dark = [darkness(*mw[(s, kind)]) for s in sids]
        r = reads[kind] = magnifier_reading(dark[0], dark[1], gx0, gy1, f, line_window)
        r["own_ft_per_px"] = {s: own[s][kind] for s in sids}
        if r["b_minus_a"] is not None:
            print(f"magnifier {label}: x {r['x_range'][0]:.1f}-{r['x_range'][1]:.1f}, y {r['y_range'][0]:.1f}-"
                  f"{r['y_range'][1]:.1f} ft at {f:.4f} ft per px: a x {r['x_a']:.1f} (ink {r['ink_share_a']:.2f}), "
                  f"b x {r['x_b']:.1f} (ink {r['ink_share_b']:.2f}), b - a {r['b_minus_a']:+.1f} ft; own scan px "
                  + ", ".join(f"{s} {own[s][kind]:.3f} ft" for s in sids))
    for kind, label in KINDS:
        m0, m1 = window_columns(gx0, f, side, line_window)
        kept = tuple(bool(mw[(s, kind)][1][:, m0:m1].any()) for s in sids)
        problem = reading_problem(reads[kind], kept, sids)
        if problem:
            raise SystemExit(f"{label}: {problem}: no gap to show")
    d = {k: reads[k]["b_minus_a"] for k, _ in KINDS}
    said = wording(ties, d["placed_tiled"], d["placed_agree"], scan_px_ft)
    numbers, note = said["plates"], said["note"]
    print(f"coarser sheet's scan px {scan_px_ft:.3f} ft: the arrowed line {said['line_change']}; plates: {numbers}")

    # the picture, at the sizes planned before warping
    title = (f"RESULT: {place}, {series}: the two sheets that overlap here, {sheet_names[0]} in blue, "
             f"{sheet_names[1]} in green, before and after they were made to agree")
    labels = {"placed_tiled": "BEFORE the sheets were made to agree", "placed_agree": "AFTER"}
    pic = sheetdata.OUT / "agree" / f"{series}_pair_{name}.jpg"
    xs = [x for k, _ in KINDS for x in (reads[k]["x_a"], reads[k]["x_b"])]
    tip_w = (int((min(xs) - x0) / ft * kp) - sz["tip"], spot_y)
    tip_e = (int((max(xs) - x0) / ft * kp) + sz["tip"], spot_y)
    try:
        at = inset_place(W * kp, H * kp, side, tip_w, tip_e, sz["arrow"], keep)
    except ValueError:                  # room was found for a copy somewhere in the window, not where the copies are
        raise SystemExit(no_room + f", with the copies read at x {min(xs):.0f}-{max(xs):.0f}")
    tip = tip_w if at[2] == "west" else tip_e
    tail_x = at[0] + side + sz["outline"] if at[2] == "west" else at[0] - sz["outline"]
    inside = TAIL_IN * sz["shaft"]
    tail = (tail_x, int(min(max(spot_y, at[1] + inside), at[1] + side - inside)))
    panels = []
    for kind, _ in KINDS:
        body = _panel(inks[kind], kp, mag[kind], at, tail, tip, numbers[kind], sz)
        head = np.full((int(sz["panel"] * LABEL_BAND), body.shape[1], 3), 255, np.uint8)
        _text(head, labels[kind], 0, int(sz["panel"] * LABEL_BASE), sz["panel"])
        panels.append(np.vstack([head, body]))
    m = sz["margin"]
    row = np.hstack([panels[0], np.full((panels[0].shape[0], PANEL_GAP * m, 3), 255, np.uint8), panels[1]])
    caps = {}
    for key, text in (("title", title), ("note", note)):  # one line each: smaller type if it would not fit
        caps[key] = min(sz[key], sz[key] * row.shape[1] / _text_w(text, sz[key]))
    top = np.full((int(sz["title"] * TITLE_STEP + sz["note"] * TITLE_STEP + m), row.shape[1], 3), 255, np.uint8)
    _text(top, title, 0, int(caps["title"] * TITLE_BASE), caps["title"])
    _text(top, note, 0, int(sz["title"] * TITLE_STEP + caps["note"] * TITLE_BASE), caps["note"])
    img = np.pad(np.vstack([top, row]), ((m, m), (m, m), (0, 0)), constant_values=255)
    assert (img.shape[1], img.shape[0]) == _picture_size(W, H, kp, sz), "the picture is not the size planned"
    cv2.imwrite(str(pic), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

    # for the record: the line window down the whole box, at the magnifier's scale and grid, bands as tall as it
    s0, s1 = window_columns(gx0, f, side, line_window)
    k_top = math.floor((y1 - gy1) / (side * f))             # whole magnifier heights from its top up to the box's
    ty1 = gy1 + k_top * side * f
    n_rows = int((ty1 - y0) / f)
    world = warpbox.world_grid(gx0 + s0 * f, ty1, f, s1 - s0, n_rows)
    strip = {}
    for kind, _ in KINDS:
        dark = [darkness(*warpbox.warp_box(s, kind, world, n_rows, s1 - s0, nearest=True)) for s in sids]
        strip[kind] = line_offsets(dark[0], dark[1], gx0 + s0 * f, ty1, f, side)
    print(f"line window at {f:.4f} ft per px, bands of {side} rows ({side * f:.1f} ft) on the magnifier's grid; "
          f"b - a = {sids[1]} minus {sids[0]}, ft")
    mark = k_top if k_top >= 0 and (k_top + 1) * side <= n_rows else None   # the magnifier lies inside the box
    _table(strip, mark)
    same = mark is not None and all(
        strip[k][mark][2:] == tuple(reads[k][x] for x in ("x_a", "ink_share_a", "x_b", "ink_share_b", "b_minus_a"))
        for k, _ in KINDS)
    print("the magnifier's band of this table " + ("is outside the box" if mark is None else
                                                   "matches its own reading" if same else "DIFFERS FROM its reading"))
    fields = ("y", "band_rows", "x_a", "ink_share_a", "x_b", "ink_share_b", "b_minus_a")
    out.update({"magnifier": {"enlargement": zoom, "side_px": side, "px_ft": f, "ground_ft": side * f,
                              "ground": [gx0, gy1 - side * f, gx0 + side * f, gy1], "at": at,
                              "draws_scan_px_view": SCAN_PX_VIEW},
                "readings": reads, "line_change": said["line_change"], "plates": numbers, "title": title,
                "note": note,
                "bands_at_magnifier_scale": {"px_ft": f, "band_rows": side, "band_ft": side * f,
                                             "magnifier_band": mark, "matches_magnifier": same,
                                             **{k: [dict(zip(fields, o)) for o in strip[k]] for k, _ in KINDS}},
                "picture": pic.name, "size_px": [img.shape[1], img.shape[0]], "map_enlargement": kp,
                "arrow_tip_px": tip, "arrow_tail_px": tail, "drawn_px": sz, "title_caps_px": caps})
    print(f"map {kp}x, magnifier {zoom}x ({side * f:.0f} ft square, {side} px), {at[2]} of the line")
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
    for problem in argument_problems(tuple(a.box), a.sheets, tuple(a.line_window), [tuple(c) for c in a.keep_clear]):
        ap.error(problem)
    return main(a.series, tuple(a.box), a.name, tuple(a.sheets.split(",")), tuple(a.line_window), a.arrow_y,
                [tuple(c) for c in a.keep_clear], a.place, None if a.sheet_names is None else tuple(a.sheet_names),
                ap.error)


if __name__ == "__main__":
    cli()
