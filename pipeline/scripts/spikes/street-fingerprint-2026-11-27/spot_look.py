"""SPIKE (2026-11-27): one spot of a series' stitched picture before and after the seam step, sheet by sheet.

The stitched picture lets the darker px win where sheets overlap, so a line printed twice (two sheets placed a little
apart) shows as two lines with no word on which sheet drew which.  This draws one box of today's map (EPSG:2227 ft)
from every sheet whose kept area reaches it, at the finest of those sheets' own ft per px, under placed_tiled (Part 1,
before) and placed_agree (with tie points, after): left the darker-wins composite with today's block lines, right
each sheet's ink in its own colour, its kept-area edge dashed, and every shared crossing of the record in the box as
the two sheets place it.  It also measures, with --line-window, how far apart two sheets draw one north-south printed line.

Numbers printed and written to agree/<series>_spot_<name>.json, picture agree/<series>_spot_<name>.jpg:
  the box and ft; each sheet's share of the box under placed_agree; the record's ties whose target lies in the box,
  by sheet pair and kind (n, before / after median and max, ft); with --line-window XA XB: line_offsets of the two
  --line-sheets over that window and all rows of the box, before and after (per band each sheet's line, how many of
  the band's rows it inks, and the offset), and each sheet's count of scan crossings that its placed_agree placement
  puts inside the window.  The window must hold exactly one north-south printed line of each of the two sheets
  (check it by eye on the colour panels, where the window is bracketed above the map): each band's line is the
  window's column with the most inked rows, whatever that is, and a band where it inks few of the rows holds
  hatching or lettering there, not a line.

usage: spot_look.py SERIES X0 Y0 X1 Y1 --name NAME [--line-window XA XB --line-sheets A,B]
       (A and B are sheet names without the series, e.g. 20180102094219795)
"""
import argparse
import json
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
KINDS = (("placed_tiled", "BEFORE (Part 1; for these sheets the same as step 3)"),
         ("placed_agree", "AFTER (with tie points)"))
DOT_R = 10        # display only: a tie's dot radius (px), inside a 2 px black edge and a 3 px white halo (as the
                  # different-today pictures draw their marks)
DASH_ON, DASH_OFF = 14, 10   # display only: a kept-area edge's dashes and gaps (px along the edge)
GAP = 40          # display only: white px between panels
TITLE = "RESULT: {series} sheets at {name}, each warped onto today's map"
KEY = ("left: as the stitched picture draws it, darker ink wins, today's block lines red 3 px; right: each sheet's "
       "ink in its colour (dark where two sheets' ink coincides), kept-area edge 3 px, dots = one shared crossing as "
       "each sheet places it, joined in black.  Printed ink is solid; dashed = the edge of that sheet's map area, not "
       "printed.  Drawn widths: block lines red 3 px; kept-area edge dashed 3 px (14 px on, 10 px off) in the sheet's "
       "colour on a 1 px white casing each side; dots radius 10 px in the sheet's colour with a 2 px black edge and a "
       "3 px white halo, joined by a black 3 px line on a white 7 px casing; light grey = outside every sheet's map "
       "area (off its page or cut away with its frame), on both sides; the black bracket (3 px) above each map marks "
       "the line window measured in the json.  Box x {x0:.0f}-{x1:.0f}, y {y0:.0f}-{y1:.0f} ft (EPSG:2227), north "
       "up, {ft:.2f} ft per px (the finest covering sheet's own scale).")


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


def _colour_panel(greys: list, kepts: list, colours: list, ties: list) -> np.ndarray:
    """ties: [(px a, px b, colour a, colour b)]."""
    H, W = greys[0].shape
    canvas = np.full((H, W, 3), 255.0)
    canvas[~np.logical_or.reduce(kepts)] = OUTSIDE
    for grey, kept, col in zip(greys, kepts, colours):
        canvas[(grey < INK) & kept] *= np.array(col) / 255.0
    img = np.round(canvas).astype(np.uint8)
    dashes = [_edge_dashes(k) for k in kepts]
    for w, cols in ((5, [WHITE] * len(colours)), (3, colours)):   # every dash on a 1 px white casing each side
        for ds, col in zip(dashes, cols):
            cv2.polylines(img, [np.round(d).astype(np.int32) for d in ds], False, col, w, cv2.LINE_AA)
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


def _key_band(title: str, key: str, sheets: list, colours: dict, cname: dict, width: int) -> np.ndarray:
    """The title, the key and a swatch with its sheet's name per sheet."""
    head = _band([(title, 1.0), (key, 0.8)], width)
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


def main(series: str, box: tuple, name: str, line_window: tuple | None, line_sheets: tuple | None) -> Path:
    """Prints and writes the numbers and the picture; returns the picture's path."""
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

    bracket = None
    if line_window is not None:
        bracket = tuple(int(round((v - x0) / ft)) for v in line_window)
    rows = []
    for kind, label in KINDS:
        greys = [warps[(s, kind)][0] for s in sheets]
        kepts = [warps[(s, kind)][1] for s in sheets]
        tp = [(to_px([mark(t["a"], kind, t["i"])])[0], to_px([mark(t["b"], kind, t["j"])])[0], colours[t["a"]],
               colours[t["b"]]) for t in ties]
        left = _cell(_grey_panel(greys, kepts, lines), f"{label}: all {len(sheets)} sheets, darker ink wins", bracket)
        right = _cell(_colour_panel(greys, kepts, [colours[s] for s in sheets], tp),
                      f"{label}: each sheet's ink in its own colour", bracket)
        rows.append(np.hstack([left, np.full((left.shape[0], GAP, 3), 255, np.uint8), right]))
    body = np.vstack([rows[0], np.full((GAP, rows[0].shape[1], 3), 255, np.uint8), rows[1]])
    key = KEY.format(x0=x0, x1=x1, y0=y0, y1=y1, ft=ft)
    img = np.vstack([_key_band(TITLE.format(series=series, name=name), key, sheets, colours, cname, body.shape[1]),
                     np.full((GAP, body.shape[1], 3), 255, np.uint8), body])
    img = np.pad(img, ((0, GAP), (GAP, GAP), (0, 0)), constant_values=255)
    assert max(img.shape[:2]) < MAX_SIDE, f"picture {img.shape[1]} x {img.shape[0]} px is over {MAX_SIDE} px a side"

    # the numbers
    out = {"box": list(box), "ft": ft, "W": W, "H": H,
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
        out["line_window"] = {"x": [xa, xb], "sheets": [la, lb], "offsets": {}, "crossings_in_window": {}}
        na, nb = la.split("/")[1], lb.split("/")[1]
        print(f"line window x {xa:.0f}-{xb:.0f}, by band of {BAND_FT:.0f} ft: each sheet's line = the window's column "
              f"inked in the most rows of the band (x ft, and in how many of the band's rows), and {nb} minus {na}")
        fields = ("y", "band_rows", "x_a", "rows_a", "x_b", "rows_b", "b_minus_a")
        for kind, label in KINDS:
            ink = [(warps[(s, kind)][0][:, c0:c1] < INK) & warps[(s, kind)][1][:, c0:c1] for s in (la, lb)]
            offs = line_offsets(ink[0], ink[1], x0 + c0 * ft, y1, ft, int(round(BAND_FT / ft)))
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
    d = sheetdata.OUT / "agree"
    pic = d / f"{series}_spot_{name}.jpg"
    cv2.imwrite(str(pic), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (d / f"{series}_spot_{name}.json").write_text(json.dumps(out, indent=1))
    print(f"{d / f'{series}_spot_{name}.json'}\n{pic} ({img.shape[1]} x {img.shape[0]} px)")
    return pic


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="one spot of a series before and after, each sheet in its own colour")
    ap.add_argument("series")
    ap.add_argument("box", nargs=4, type=float, metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--line-window", nargs=2, type=float, metavar=("XA", "XB"))
    ap.add_argument("--line-sheets", help="the two sheets (names without the series), comma separated")
    a = ap.parse_args()
    if (a.line_window is None) != (a.line_sheets is None):
        ap.error("--line-window and --line-sheets go together")
    main(a.series, tuple(a.box), a.name, None if a.line_window is None else tuple(a.line_window),
         None if a.line_sheets is None else tuple(a.line_sheets.split(",")))
