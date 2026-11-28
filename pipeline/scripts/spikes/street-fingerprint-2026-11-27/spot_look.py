"""SPIKE (2026-11-27): one spot of a series' stitched picture before and after the seam step, sheet by sheet.

The stitched picture lets the darker px win where sheets overlap, so a line printed twice (two sheets placed a little
apart) shows as two lines with no word on which sheet drew which.  This draws one box of today's map (EPSG:2227 ft)
from every sheet whose kept area reaches it, at the finest of those sheets' own ft per px, under placed_tiled (Part 1,
before) and placed_agree (with tie points, after): left the darker-wins composite with today's block lines, right
each sheet's ink in its own colour, its kept-area edge dashed, and every shared crossing of the record in the box as
the two sheets place it.  It also measures, with --line-window, how far apart two sheets draw one north-south printed
line, and then draws a second picture, the line picture: that window alone, enlarged, the two sheets' ink only,
BEFORE beside AFTER, each band's numbers beside it and, in a white strip beside each, a bar at the column each band's
measurement picked; the enlargement, the piece layout and the mark sizes are chosen so the bars and numbers stay
bold when the line picture is viewed whole (mark_sizes, piece_grid).  BEFORE's caption says it is the same as step 3
only when every covering sheet's placed/ and placed_tiled/ transforms are the same bytes; otherwise it names the
sheets that differ.

Numbers printed and written to agree/<series>_spot_<name>.json (with both pictures' names), pictures
agree/<series>_spot_<name>.jpg and, with --line-window, agree/<series>_spot_<name>_line.jpg:
  the box and ft; each sheet's share of the box under placed_agree; the record's ties whose target lies in the box,
  by sheet pair and kind (n, before / after median and max, ft); with --line-window XA XB: line_offsets of the two
  --line-sheets over that window and all rows of the box, before and after (per band each sheet's line, how many of
  the band's rows it inks, and the offset), and each sheet's count of scan crossings that its placed_agree placement
  puts inside the window.  The window must hold exactly one north-south printed line of each of the two sheets
  (check it by eye on the colour panels, where the window is bracketed above the map): each band's line is the
  window's column with the most inked rows, whatever that is, and a band where it inks few of the rows holds
  hatching or lettering there, not a line.

usage: spot_look.py SERIES X0 Y0 X1 Y1 --name NAME [--line-window XA XB --line-sheets A,B [--line-name TEXT]]
       (A and B are sheet names without the series, e.g. 20180102094219795; TEXT names the printed line the
       window holds, for the line picture's title and result line); main returns both pictures' paths
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import run_series  # noqa: E402
import warpbox  # noqa: E402
from diff_today import BLACK, DARK, FONT, MAX_SIDE, OUTSIDE, WHITE, _band, _dot, _pt  # noqa: E402
from sfzmaps.place import inputs  # noqa: E402

BAND_FT = 250.0   # display only: rows of the line report, about one block of the old Glen Park grid (~290 ft)
INK = 128         # the 1921 scans are black and white: ink is darker than mid-grey
BORDER_STEP_PX = 64   # engineering: the page border is sampled this often to find the sheets that may reach the box
                      # (a superset; every candidate's kept area is then tested px by px)
COLOURS = [((255, 90, 0), "blue"), ((0, 140, 255), "orange"), ((0, 160, 0), "green"), ((200, 0, 200), "magenta"),
           ((160, 160, 0), "teal"), ((30, 80, 140), "brown")]   # BGR, given to the sheets in name order
RED = (0, 0, 230)
KINDS = (("placed_tiled", "BEFORE"), ("placed_agree", "AFTER (with tie points)"))   # BEFORE's label: before_label
LINE_ZOOMS = (2, 3, 4, 5, 6)   # display only: the enlargements tried for the line picture; the one drawing the
                               # window largest in a whole view wins
BANDS_PER_PIECE = (2, 3, 4, 5, 6, 7, 10)   # display only: the piece lengths (bands) tried for the line picture
VIEW_PX = 1800    # display only: the line picture's marks are sized for a whole view shrunk to this longer side
DOT_R = 10        # display only: a tie's dot radius (px), inside a 2 px black edge and a 3 px white halo (as the
                  # different-today pictures draw their marks)
DASH_ON, DASH_OFF = 14, 10   # display only: a kept-area edge's dashes and gaps (px along the edge)
GAP = 40          # display only: white px between panels
TITLE = "RESULT: {name} ({series}), before and after the sheets were made to agree; sheets shown: {sheets}"
KEY = ("Top two rows, the whole box: left as the stitched picture draws it, darker ink wins, today's block lines red "
       "3 px; right each sheet's ink in its colour (dark where two sheets' ink coincides), kept-area edge 3 px, dots = "
       "one shared crossing as each sheet places it, joined in black.  Printed ink is solid and drawn over the dashes "
       "and their casings; dashed = the edge of that sheet's map area, not printed.  Drawn widths: block lines red "
       "3 px; kept-area edge dashed 3 px (14 px on, 10 px off) in the sheet's colour on a 1 px white casing each "
       "side; dots radius 10 px in the sheet's colour with a 2 px black edge and a "
       "3 px white halo, joined by a black 3 px line on a white 7 px casing; light grey = outside every sheet's map "
       "area (off its page or cut away with its frame), on both sides; the black bracket (3 px) above each map marks "
       "the line window, drawn enlarged in the line picture.  Box x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f} ft "
       "(EPSG:2227), north up, {ft:.2f} ft per px (the finest covering sheet's own scale).")
WINDOW_RESULT = ("RESULT, measured: the line measured is {line}, printed by both sheets: {ca} = {a}, {cb} = {b}.  "
                 "Scan crossings inside the line window (x {xa:.0f}-{xb:.0f} ft, all rows of the box) under "
                 "placed_agree: {ca} {na}, {cb} {nb}.  Each band's numbers are printed beside it.")
WINDOW_KEY = ("The line window only, enlarged {k}x nearest-neighbour (each px of {ft:.2f} ft drawn as {k} x {k} "
              "px), north at the top of each piece, the pieces in reading order (left to right, then down).  In each "
              "piece, "
              "left to right: BEFORE print, BEFORE lines, AFTER lines, AFTER print.  'print' = only the two sheets' "
              "printed ink, {ca} and {cb}, dark where they coincide; no map-area edges and no other sheet; light grey "
              "= outside both sheets' map areas.  'lines' = a white strip of the same width and scale beside it: a "
              "bar marks the column the measurement picked in that band; the count beside it says how many of the "
              "band's rows are inked there.  Bars: {ca} {wa} px wide, {cb} {wb} px wide on top of it (so both show "
              "where they coincide), each in a {e} px black edge; no bar where a sheet has no ink in the band.  "
              "Black {t} px ticks mark the {band:.0f} ft bands of the line report; beside each band: the y of its "
              "middle, {cb} minus {ca} in ft (each line's x read to 1 px = {ft:.2f} ft), and each sheet's line: in "
              "how many of the band's rows it is inked.")


def before_label(out: Path, sheets: list) -> str:
    """BEFORE's label: "for these sheets the same as step 3" only when every sheet's placed/ and placed_tiled/
    transform.json under out are the same bytes; otherwise it names the sheets where they differ (or one is missing)."""
    differ = []
    for sid in sheets:
        p, t = (out / kind / sid / "transform.json" for kind in ("placed", "placed_tiled"))
        if not (p.exists() and t.exists() and p.read_bytes() == t.read_bytes()):
            differ.append(sid)
    if not differ:
        return "BEFORE (Part 1; for these sheets the same as step 3)"
    return f"BEFORE (Part 1; differs from step 3: {', '.join(differ)})"


def band_text(o: tuple, name_a: str, name_b: str) -> list[str]:
    """The lines printed beside a band of the line report o (as line_offsets gives it): the y of its middle, b minus a
    in ft, and each sheet's inked rows of the band's rows, as measured."""
    y, n, _, ra, _, rb, d = o
    return [f"y {y:.0f}", "no offset" if d is None else f"{d:+.1f} ft", f"{name_a} {ra}/{n}", f"{name_b} {rb}/{n}"]


def line_offsets(ink_a: np.ndarray, ink_b: np.ndarray, x0: float, y1: float, ft: float, band_px: int) -> list:
    """Per band of band_px rows of the two sheets' ink (H, W) bool, north first (a shorter last band covers the rows
    left): (y of the band's middle, the band's rows, x of a's line, rows a's line inks, x of b's line, rows b's line
    inks, b minus a), each line the column with the largest number of inked rows in the band.  The counts are
    reported as they are, with no judgement: a column inked in few of the band's rows is hatching or lettering, not a
    line, and the reader tells them apart.  A sheet with no ink in the band has x None and 0 rows, and the offset is
    then None.  x0, y1: the world ft of the window's top-left corner; ft: ft per px."""
    out = []
    for r0 in range(0, ink_a.shape[0], band_px):
        sa, sb = ink_a[r0:r0 + band_px], ink_b[r0:r0 + band_px]
        y = float(y1 - (r0 + sa.shape[0] / 2) * ft)
        reads = []
        for s in (sa, sb):
            counts = s.sum(0)
            c = int(np.argmax(counts))
            reads += [float(x0 + (c + 0.5) * ft), int(counts[c])] if counts[c] else [None, 0]
        xa, na, xb, nb = reads
        out.append((y, int(sa.shape[0]), xa, na, xb, nb, None if xa is None or xb is None else xb - xa))
    return out


def _border_world(sid: str, kind: str) -> shapely.Polygon:
    """The sheet's page border on the map under that placement (ft)."""
    sc = sheetdata.scan(sid)
    h, w = sc["h"], sc["w"]
    ring = shapely.segmentize(shapely.box(0, 0, w, h).exterior, BORDER_STEP_PX)
    return shapely.Polygon(warpbox.placement(sid, kind).to_world(shapely.get_coordinates(ring))).buffer(0)


def _covering(todo: list, box: tuple) -> tuple[list, float, dict]:
    """The sheets whose kept area, under placed_tiled or placed_agree, covers any px of the box at the picture's
    scale (the finest of those sheets' own ft per px under placed_agree), that scale, and every such sheet's warp
    {(sid, kind): (grey, kept)} at it."""
    x0, y0, x1, y1 = box
    area = shapely.box(*box)
    cand = [s for s in todo if any(_border_world(s, k).intersects(area) for k, _ in KINDS)]
    own = {s: warpbox.own_ft_per_px(s, "placed_agree") for s in cand}
    done = {}                                           # (sid, kind, ft): warp, so a scale is never warped twice
    while cand:
        ft = min(own[s] for s in cand)
        W, H = int(round((x1 - x0) / ft)), int(round((y1 - y0) / ft))
        world = warpbox.world_grid(x0, y1, ft, W, H)
        for s in cand:
            for k, _ in KINDS:
                if (s, k, ft) not in done:
                    done[(s, k, ft)] = warpbox.warp_box(s, k, world, H, W)
        warps = {(s, k): done[(s, k, ft)] for s in cand for k, _ in KINDS}
        keep = [s for s in cand if any(warps[(s, k)][1].any() for k, _ in KINDS)]
        if keep == cand:
            return cand, ft, warps
        # a sheet dropped can change the scale, so the rest are warped again at the new one
        print(f"{', '.join(s for s in cand if s not in keep)}: no kept px in the box at {ft:.3f} ft per px; dropped")
        cand = keep
    raise SystemExit(f"no sheet's kept area reaches the box {box}")


def _edge_dashes(kept: np.ndarray) -> list[np.ndarray]:
    """The kept area's edge as dashes DASH_ON px long, DASH_OFF px apart (measured along the edge): a list of (n, 2)
    px polylines.  The panel's own border is not an edge of the sheet's map area, so no dash lies on it."""
    H, W = kept.shape
    contours, _ = cv2.findContours(kept.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    dashes = []
    for c in contours:
        c = c[:, 0, :]
        border = (c[:, 0] == 0) | (c[:, 0] == W - 1) | (c[:, 1] == 0) | (c[:, 1] == H - 1)
        if border.all():
            continue
        if border.any():                          # start at a border point, so no run wraps round the contour's end
            c, border = np.roll(c, -int(np.argmax(border)), 0), np.roll(border, -int(np.argmax(border)))
        runs = np.split(np.arange(len(c)), np.flatnonzero(np.diff(border.astype(int))) + 1)
        for run in (r for r in runs if not border[r[0]] and len(r) > 1):
            p = c[run].astype(float)
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
            on = (s % (DASH_ON + DASH_OFF)) < DASH_ON
            for seg in np.split(np.arange(len(p)), np.flatnonzero(np.diff(on.astype(int))) + 1):
                if on[seg[0]] and len(seg) > 1:
                    dashes.append(p[seg])
    return dashes


def _grey_panel(greys: list, kepts: list, lines: list) -> np.ndarray:
    grey = np.minimum.reduce(greys)
    grey[~np.logical_or.reduce(kepts)] = np.minimum(grey[~np.logical_or.reduce(kepts)], OUTSIDE)
    img = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    for px in lines:
        cv2.polylines(img, [np.round(px * 16).astype(np.int32)], False, RED, 3, cv2.LINE_AA, 4)
    return img


def _ink_layer(greys: list, kepts: list, colours: list) -> tuple[np.ndarray, np.ndarray]:
    """White multiplied, sheet by sheet, by its colour where grey < INK and kept; light grey outside every kept area.
    Returns the picture (uint8) and where any sheet's ink is."""
    H, W = greys[0].shape
    canvas = np.full((H, W, 3), 255.0)
    canvas[~np.logical_or.reduce(kepts)] = OUTSIDE
    inked = np.zeros((H, W), bool)
    for grey, kept, col in zip(greys, kepts, colours):
        ink = (grey < INK) & kept
        canvas[ink] *= np.array(col) / 255.0
        inked |= ink
    return np.round(canvas).astype(np.uint8), inked


def bar_px(x: float | None, x0: float, ft: float, zoom: int) -> int | None:
    """The px column, in the window enlarged zoom times, of the centre of the column whose world x (its px centre, as
    line_offsets gives it) is x; x0: the window's left edge (ft), ft: ft per px.  None when x is None (no ink)."""
    return None if x is None else int(round((x - x0) / ft * zoom))


def mark_sizes(long_px: int) -> dict:
    """Display only: the line picture's mark sizes (px) for a picture whose longer side is long_px, so that shrunk to
    VIEW_PX on that side the narrower bar is still 4 px wide, the wider bar shows 2 px of rim either side of it
    (outside its black edge), ticks stay 3 px and text keeps a cap height of about 12 px."""
    k = long_px / VIEW_PX
    edge = math.ceil(k)
    narrow = math.ceil(4 * k)
    return {"bar_narrow": narrow, "bar_wide": narrow + 2 * (edge + math.ceil(2 * k)), "edge": edge,
            "tick": math.ceil(3 * k), "border": math.ceil(2 * k), "font": 12 * k / 22, "thick": math.ceil(1.5 * k)}


def piece_grid(n: int, pw: int, ph: int, gap: int) -> int:
    """How many columns to lay n pieces of pw x ph px in, gap px apart, so the grid's longer side is the smallest
    (fewer columns on a tie)."""
    def longer(c):
        r = -(-n // c)
        return max(c * pw + (c - 1) * gap, r * ph + (r - 1) * gap)
    return min(range(1, n + 1), key=lambda c: (longer(c), c))


def _bars(offs: list, r0: int, r1: int, band_px: int, x0: float, ft: float, z: int, cols: tuple, sz: dict,
          h: int, w: int) -> np.ndarray:
    """A white strip w x h px (the enlarged window's width and its rows r0..r1): for each band of the line report one
    bar per sheet, running the band's height at the column the measurement picked (bar_px); a's bar sz["bar_wide"]
    px wide, b's sz["bar_narrow"] px on top of it, so both show where they coincide; each in a sz["edge"] px black
    edge; no bar where a sheet has no ink in the band."""
    img = np.full((h, w, 3), 255, np.uint8)
    e = sz["edge"]
    for b in range(r0 // band_px, -(-r1 // band_px)):
        ya = (b * band_px - r0) * z
        yb = (min((b + 1) * band_px, r1) - r0) * z - 1
        _, _, xa, _, xb, _, _ = offs[b]
        for x, col, bw in ((xa, cols[0], sz["bar_wide"]), (xb, cols[1], sz["bar_narrow"])):
            c = bar_px(x, x0, ft, z)
            if c is None:
                continue
            left, right = c - bw // 2, c + bw - bw // 2 - 1
            cv2.rectangle(img, (left - e, ya), (right + e, yb), BLACK, -1)
            cv2.rectangle(img, (left, ya + e), (right, yb - e), col, -1)
    return img


def _piece(big: dict, offs: dict, r0: int, r1: int, band_px: int, x0: float, ft: float, z: int, names: tuple,
           cols: tuple, sz: dict) -> np.ndarray | None:
    """One piece of the line picture, rows r0..r1 of the window: BEFORE print | BEFORE lines | AFTER lines | AFTER
    print, each band ticked in the margins, band_text beside it (BEFORE's left, AFTER's right).  None when a band's
    numbers do not fit its height at this enlargement."""
    kb, ka = (k for k, _ in KINDS)
    f, th, t = sz["font"], sz["thick"], sz["tick"]
    bands = range(r0 // band_px, -(-r1 // band_px))
    top = f"top: y {offs[kb][r0 // band_px][0] + band_px * ft / 2:.0f} ft"
    texts = [ln for k in (kb, ka) for b in bands for ln in band_text(offs[k][b], *names)] + [top]
    tw = max(cv2.getTextSize(x, FONT, f, th)[0][0] for x in texts)
    lh = int(cv2.getTextSize("Xy", FONT, f, th)[0][1] * 1.7)
    shortest = min(min((b + 1) * band_px, r1) - max(b * band_px, r0) for b in bands) * z
    if 4 * lh + t + lh // 2 > shortest:
        return None
    pad = lh // 2
    lw, sw = tw + 2 * pad, big[kb].shape[1]
    x = [int(v) for v in np.cumsum([0, lw, pad, sw, pad, sw, 2 * pad, sw, pad, sw, pad, lw])]
    head = 3 * lh + pad
    h = (r1 - r0) * z + head
    img = np.full((h, x[-1], 3), 255, np.uint8)
    cv2.putText(img, top, (x[0] + 4, lh), FONT, f, BLACK, th, cv2.LINE_AA)
    cells = ((x[2], "BEFORE", "print", big[kb][r0 * z:r1 * z]),
             (x[4], "BEFORE", "lines", _bars(offs[kb], r0, r1, band_px, x0, ft, z, cols, sz, h - head, sw)),
             (x[6], "AFTER", "lines", _bars(offs[ka], r0, r1, band_px, x0, ft, z, cols, sz, h - head, sw)),
             (x[8], "AFTER", "print", big[ka][r0 * z:r1 * z]))
    bd = sz["border"]
    for xs, w1, w2, body in cells:
        cv2.putText(img, w1, (xs + 4, 2 * lh), FONT, f, BLACK, th, cv2.LINE_AA)
        cv2.putText(img, w2, (xs + 4, 3 * lh), FONT, f, BLACK, th, cv2.LINE_AA)
        img[head:, xs:xs + sw] = body
        cv2.rectangle(img, (xs - bd, head - bd), (xs + sw + bd - 1, h - 1), DARK, bd)
    margins = ((x[0], x[2] - bd - 1), (x[9] + bd + 1, x[11]))   # ticks in the margins, never across the print
    for b in bands:
        yb = head + (b * band_px - r0) * z
        for xl, xr in margins:
            cv2.line(img, (xl, yb + t // 2), (xr, yb + t // 2), BLACK, t)
        for kind, xt in ((kb, x[0] + 4), (ka, x[10] + 4)):
            for m, (ln, c) in enumerate(zip(band_text(offs[kind][b], *names), [BLACK, BLACK, *cols])):
                cv2.putText(img, ln, (xt, yb + t + lh * (m + 1)), FONT, f, c, th, cv2.LINE_AA)
    for xl, xr in margins:
        cv2.line(img, (xl, h - 1 - t // 2), (xr, h - 1 - t // 2), BLACK, t)
    return img


def _grid(pieces: list, gap: int) -> np.ndarray:
    """The pieces in piece_grid's columns, in reading order, gap px apart on white."""
    pw, ph = max(pc.shape[1] for pc in pieces), max(pc.shape[0] for pc in pieces)
    c = piece_grid(len(pieces), pw, ph, gap)
    white = lambda h, w: np.full((h, w, 3), 255, np.uint8)
    rows = []
    for r in range(0, len(pieces), c):
        row = [np.pad(pc, ((0, ph - pc.shape[0]), (0, pw - pc.shape[1]), (0, 0)), constant_values=255)
               for pc in pieces[r:r + c]]
        row += [white(ph, pw)] * (c - len(row))
        rows.append(np.hstack([v for pc in row for v in (pc, white(ph, gap))][:-1]))
    return np.vstack([v for r in rows for v in (r, white(gap, r.shape[1]))][:-1])


def _line_picture(strips: dict, offs: dict, names: tuple, cols: tuple, x0: float, ft: float, band_px: int,
                  head) -> tuple[np.ndarray, int, int, dict]:
    """The line picture: head(z, sz) -> [(text, font scale)] over the pieces, gridded by piece_grid.  Every
    enlargement of LINE_ZOOMS and piece length of BANDS_PER_PIECE is drawn with marks sized by mark_sizes for its own
    longer side (redrawn until the sizes hold); of those under MAX_SIDE a side, the one that draws the window largest
    when the picture is viewed whole (shrunk to VIEW_PX on its longer side) wins.  Returns the picture, its
    enlargement, its bands per piece and its mark sizes."""
    kb = KINDS[0][0]
    H = strips[kb].shape[0]
    best, tried = None, []
    for z in LINE_ZOOMS:
        big = {k: cv2.resize(v, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST) for k, v in strips.items()}
        for n in BANDS_PER_PIECE:
            step = n * band_px
            long_px, img, sz = VIEW_PX, None, None
            for _ in range(8):                          # engineering: settles in two or three rounds
                # marks sized for a longer side at least the picture's own, so they hold when it is shrunk
                sz = mark_sizes(long_px)
                pieces = [_piece(big, offs, r0, min(H, r0 + step), band_px, x0, ft, z, names, cols, sz)
                          for r0 in range(0, H, step)]
                if any(pc is None for pc in pieces):
                    img = None
                    break
                body = _grid(pieces, GAP)
                img = np.vstack([_band(head(z, sz), body.shape[1]),
                                 np.full((GAP, body.shape[1], 3), 255, np.uint8), body])
                img = np.pad(img, ((GAP, GAP), (GAP, GAP), (0, 0)), constant_values=255)
                if max(img.shape[:2]) <= long_px:
                    break
                long_px = max(img.shape[:2])
            else:
                img = None
            if img is None or max(img.shape[:2]) >= MAX_SIDE:
                tried.append(f"{z}x, {n} bands a piece: " + ("a band's numbers do not fit its height" if not pieces
                             or any(pc is None for pc in pieces) else f"no size under {MAX_SIDE} px a side"))
                continue
            drawn = z * VIEW_PX / max(img.shape[:2])
            tried.append(f"{z}x, {n} bands a piece: {img.shape[1]} x {img.shape[0]} px, {drawn:.2f}")
            if best is None or drawn > best[0]:
                best = (drawn, img, z, n, sz)
    if best is None:
        raise ValueError("no enlargement of the line window fits the line picture's limits")
    print("line picture layouts (px drawn per scan px when viewed whole at "
          f"{VIEW_PX} px):\n  " + "\n  ".join(tried))
    return best[1:]


def _colour_panel(greys: list, kepts: list, colours: list, ties: list) -> np.ndarray:
    """ties: [(px a, px b, colour a, colour b)]."""
    img, inked = _ink_layer(greys, kepts, colours)
    dashes = [_edge_dashes(k) for k in kepts]
    paper = img.copy()
    for w, cols in ((5, [WHITE] * len(colours)), (3, colours)):   # every dash on a 1 px white casing each side
        for ds, col in zip(dashes, cols):
            cv2.polylines(paper, [np.round(d).astype(np.int32) for d in ds], False, col, w, cv2.LINE_AA)
    img = np.where(inked[..., None], img, paper)        # printed ink over the dashes and their casings
    for w, c in ((7, WHITE), (3, BLACK)):
        for pa, pb, _, _ in ties:
            cv2.line(img, _pt(pa), _pt(pb), c, w, cv2.LINE_AA)
    for pa, pb, ca, cb in ties:
        _dot(img, pa, DOT_R, ca, halo=True)
        _dot(img, pb, DOT_R, cb, halo=True)
    return img


def _cell(panel: np.ndarray, caption: str, bracket: tuple | None) -> np.ndarray:
    """The panel under its caption band and a strip holding the line window's bracket (px columns), in a dark 3 px
    border."""
    W = panel.shape[1]
    strip = np.full((44, W, 3), 255, np.uint8)          # display only: the bracket's strip
    if bracket is not None:
        a, b = bracket
        cv2.line(strip, (a, 14), (b, 14), BLACK, 3)
        cv2.line(strip, (a, 14), (a, 43), BLACK, 3)
        cv2.line(strip, (b, 14), (b, 43), BLACK, 3)
        cv2.putText(strip, "line window", (b + 10, 26), FONT, 0.7, BLACK, 2, cv2.LINE_AA)
    body = np.vstack([_band([(caption, 0.9)], W), strip, panel])
    body = np.pad(body, ((3, 3), (3, 3), (0, 0)))
    body[:3], body[-3:], body[:, :3], body[:, -3:] = DARK, DARK, DARK, DARK
    return body


def _key_band(title: str, key: str, sheets: list, colours: dict, cname: dict, width: int,
              note: str = "") -> np.ndarray:
    """The title, the key (and a note line under it, if any) and a swatch with its sheet's name per sheet."""
    head = _band([(title, 1.0), (key, 0.8)] + ([(note, 0.9)] if note else []), width)
    sw = np.full((60, width, 3), 255, np.uint8)
    x = 10
    for s in sheets:
        cv2.rectangle(sw, (x, 12), (x + 36, 48), colours[s], -1)
        cv2.rectangle(sw, (x, 12), (x + 36, 48), BLACK, 2)
        text = f"{s} ({cname[s]})"
        cv2.putText(sw, text, (x + 46, 40), FONT, 0.8, BLACK, 2, cv2.LINE_AA)
        x += 46 + cv2.getTextSize(text, FONT, 0.8, 2)[0][0] + 40
    return np.vstack([head, sw])


def _stats(x) -> dict:
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "max": float(x.max())}


def main(series: str, box: tuple, name: str, line_window: tuple | None, line_sheets: tuple | None,
         line_name: str = "one north-south printed line") -> tuple[Path, Path | None]:
    """Prints and writes the numbers and the pictures; returns the spot picture's path and the line picture's (None
    without --line-window)."""
    x0, y0, x1, y1 = box
    todo, _ = run_series.sheets_of(series)
    sheets, ft, warps = _covering(todo, box)
    sheets = sorted(sheets)
    if len(sheets) > len(COLOURS):
        raise ValueError(f"{len(sheets)} sheets reach the box; only {len(COLOURS)} colours")
    colours = {s: COLOURS[k][0] for k, s in enumerate(sheets)}
    cname = {s: COLOURS[k][1] for k, s in enumerate(sheets)}
    H, W = warps[(sheets[0], "placed_agree")][0].shape
    to_px = lambda xy: np.c_[(np.asarray(xy)[:, 0] - x0) / ft, (y1 - np.asarray(xy)[:, 1]) / ft]

    # today's block lines in the box
    lots = inputs._year_lots(series)
    near = lots[lots.intersects(shapely.box(*box))]
    lines = [to_px(shapely.get_coordinates(ring)) for g in near.dissolve(by="block_num").geometry
             for ring in shapely.get_parts(shapely.boundary(g))]

    rec = json.loads((sheetdata.OUT / "agree" / f"{series}_agree.json").read_text())
    ties = [t for t in rec["ties"] if x0 <= t["target"][0] <= x1 and y0 <= t["target"][1] <= y1]
    marks = {}

    def mark(sid, kind, n):
        if (sid, kind) not in marks:
            marks[(sid, kind)] = warpbox.placement(sid, kind).to_world(sheetdata.scan(sid)["xy"] * [1, -1])
        return marks[(sid, kind)][n]

    labels = dict(KINDS)
    labels["placed_tiled"] = before_label(sheetdata.OUT, sheets)

    # the numbers
    out = {"box": list(box), "ft": ft, "W": W, "H": H, "before_label": labels["placed_tiled"],
           "sheets": {s: {"colour": cname[s], "share_agree": float(warps[(s, "placed_agree")][1].mean())}
                      for s in sheets},
           "ties": {}}
    print(f"{series} at {name}: box x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f} ft, {ft:.3f} ft per px ({W} x {H} px)")
    for s in sheets:
        print(f"  {s} ({cname[s]}): {100 * out['sheets'][s]['share_agree']:.1f}% of the box under placed_agree")
    groups = {}
    for t in ties:
        groups.setdefault(f"{t['a']}|{t['b']}", {}).setdefault(t["kind"], []).append(t)
    print(f"{len(ties)} ties of the record have their target in the box (ft apart, before -> after):")
    for pair in sorted(groups):
        out["ties"][pair] = {}
        for kind in sorted(groups[pair]):
            g = groups[pair][kind]
            b, a = _stats([t["before_ft"] for t in g]), _stats([t["after_ft"] for t in g])
            out["ties"][pair][kind] = {"n": len(g), "before": b, "after": a}
            print(f"  {pair} {kind}: n {len(g)}, median {b['median']:.1f} -> {a['median']:.1f}, "
                  f"max {b['max']:.1f} -> {a['max']:.1f}")
    if line_window is not None:
        xa, xb = line_window
        c0, c1 = int((xa - x0) / ft), int((xb - x0) / ft)
        la, lb = (f"{series}/{s}" for s in line_sheets)
        if la not in sheets or lb not in sheets:
            raise SystemExit(f"--line-sheets {la}, {lb}: both must reach the box (those that do: {', '.join(sheets)})")
        band_px = int(round(BAND_FT / ft))
        out["line_window"] = {"x": [xa, xb], "sheets": [la, lb], "x_read_to_ft": ft, "offsets": {},
                              "crossings_in_window": {}}
        na, nb = la.split("/")[1], lb.split("/")[1]
        print(f"line window x {xa:.0f}-{xb:.0f}, by band of {BAND_FT:.0f} ft: each sheet's line = the window's column "
              f"inked in the most rows of the band (x ft, and in how many of the band's rows), and {nb} minus {na}; "
              f"x read to 1 px = {ft:.2f} ft")
        fields = ("y", "band_rows", "x_a", "rows_a", "x_b", "rows_b", "b_minus_a")
        offsets = {}
        for kind, _ in KINDS:
            label = labels[kind]
            ink = [(warps[(s, kind)][0][:, c0:c1] < INK) & warps[(s, kind)][1][:, c0:c1] for s in (la, lb)]
            offs = offsets[kind] = line_offsets(ink[0], ink[1], x0 + c0 * ft, y1, ft, band_px)
            out["line_window"]["offsets"][kind] = [dict(zip(fields, o)) for o in offs]
            print(f"  {label}\n  {'y':>9s} {na + ' x':>22s} {'rows':>7s} {nb + ' x':>22s} {'rows':>7s} {'b - a':>7s}")
            for y, n, xa_, ra, xb_, rb, d in offs:
                fx = lambda v: "-" if v is None else f"{v:.0f}"
                print(f"  {y:9.0f} {fx(xa_):>22s} {f'{ra}/{n}':>7s} {fx(xb_):>22s} {f'{rb}/{n}':>7s} "
                      f"{'-' if d is None else f'{d:+.1f}':>7s}")
        for s in sheets:
            w = warpbox.placement(s, "placed_agree").to_world(sheetdata.scan(s)["xy"] * [1, -1])
            n = int(((w[:, 0] >= xa) & (w[:, 0] <= xb) & (w[:, 1] >= y0) & (w[:, 1] <= y1)).sum())
            out["line_window"]["crossings_in_window"][s] = n
            print(f"  {s}: {n} scan crossings inside the window under placed_agree")

    # the pictures
    d = sheetdata.OUT / "agree"
    pic = d / f"{series}_spot_{name}.jpg"
    line_pic = d / f"{series}_spot_{name}_line.jpg" if line_window is not None else None
    out["pictures"] = {"spot": pic.name, "line": None if line_pic is None else line_pic.name}
    bracket = None
    if line_window is not None:
        bracket = tuple(int(round((v - x0) / ft)) for v in line_window)
    rows = []
    for kind, _ in KINDS:
        label = labels[kind]
        greys = [warps[(s, kind)][0] for s in sheets]
        kepts = [warps[(s, kind)][1] for s in sheets]
        tp = [(to_px([mark(t["a"], kind, t["i"])])[0], to_px([mark(t["b"], kind, t["j"])])[0], colours[t["a"]],
               colours[t["b"]]) for t in ties]
        left = _cell(_grey_panel(greys, kepts, lines), f"{label}: all {len(sheets)} sheets, darker ink wins", bracket)
        right = _cell(_colour_panel(greys, kepts, [colours[s] for s in sheets], tp),
                      f"{label}: each sheet's ink in its own colour", bracket)
        rows.append(np.hstack([left, np.full((left.shape[0], GAP, 3), 255, np.uint8), right]))
    width = rows[0].shape[1]
    body = np.vstack([rows[0], np.full((GAP, width, 3), 255, np.uint8), rows[1]])
    key = KEY.format(x0=x0, x1=x1, y0=y0, y1=y1, ft=ft)
    title = TITLE.format(name=name.replace("_", " "), series=series,
                         sheets=", ".join(f"{s} ({cname[s]})" for s in sheets))
    note = "" if line_pic is None else (f"The line window, bracketed above each map, is drawn enlarged with its "
                                        f"measurements in its own picture: {line_pic.name}")
    img = np.vstack([_key_band(title, key, sheets, colours, cname, width, note),
                     np.full((GAP, width, 3), 255, np.uint8), body])
    img = np.pad(img, ((0, GAP), (GAP, GAP), (0, 0)), constant_values=255)
    assert max(img.shape[:2]) < MAX_SIDE, f"picture {img.shape[1]} x {img.shape[0]} px is over {MAX_SIDE} px a side"
    cv2.imwrite(str(pic), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{pic} ({img.shape[1]} x {img.shape[0]} px)")

    if line_window is not None:
        strips = {kind: _ink_layer([warps[(s, kind)][0][:, c0:c1] for s in (la, lb)],
                                   [warps[(s, kind)][1][:, c0:c1] for s in (la, lb)],
                                   [colours[la], colours[lb]])[0] for kind, _ in KINDS}
        names = (cname[la], cname[lb])
        crossings = out["line_window"]["crossings_in_window"]
        line_title = (f"RESULT: {name.replace('_', ' ')} ({series}), {line_name}, before and after the sheets were "
                      f"made to agree: where each sheet prints it, band by band")

        def head(z, sz):
            f = sz["font"]                              # display only: the band numbers' size, a little larger above
            return [(line_title, 1.4 * f),
                    (WINDOW_RESULT.format(line=line_name, ca=names[0], a=la, cb=names[1], b=lb, xa=xa, xb=xb,
                                          na=crossings[la], nb=crossings[lb]), 1.2 * f),
                    (WINDOW_KEY.format(k=z, ft=ft, ca=names[0], cb=names[1], band=BAND_FT, wa=sz["bar_wide"],
                                       wb=sz["bar_narrow"], e=sz["edge"], t=sz["tick"]), 1.1 * f)]

        limg, z, n_piece, sz = _line_picture(strips, offsets, names, (colours[la], colours[lb]), x0 + c0 * ft, ft,
                                             band_px, head)
        assert max(limg.shape[:2]) < MAX_SIDE
        cv2.imwrite(str(line_pic), limg, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{line_pic} ({limg.shape[1]} x {limg.shape[0]} px, enlarged {z}x, {n_piece} bands a piece; bars "
              f"{sz['bar_wide']} and {sz['bar_narrow']} px, the narrower "
              f"{sz['bar_narrow'] * VIEW_PX / max(limg.shape[:2]):.1f} px when viewed whole at {VIEW_PX} px)")
    (d / f"{series}_spot_{name}.json").write_text(json.dumps(out, indent=1))
    print(d / f"{series}_spot_{name}.json")
    return pic, line_pic


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="one spot of a series before and after, each sheet in its own colour")
    ap.add_argument("series")
    ap.add_argument("box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--line-window", nargs=2, type=float, metavar=("XA", "XB"))
    ap.add_argument("--line-sheets", help="the two sheets (names without the series), comma separated")
    ap.add_argument("--line-name", default="one north-south printed line",
                    help="display only: which printed line the window holds, in words, for the picture's result line")
    a = ap.parse_args()
    if (a.line_window is None) != (a.line_sheets is None):
        ap.error("--line-window and --line-sheets go together")
    main(a.series, tuple(a.box), a.name, None if a.line_window is None else tuple(a.line_window),
         None if a.line_sheets is None else tuple(a.line_sheets.split(",")), a.line_name)
