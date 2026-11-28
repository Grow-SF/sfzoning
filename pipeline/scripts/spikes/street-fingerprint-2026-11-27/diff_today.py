"""SPIKE (2026-11-27): what the "different today" shared crossings are: numbers and pictures, no rule.

A "different today" tie (agree/<series>_agree.json, kind "different today") is a printed crossing that two
neighbouring sheets both drew, and that each sheet's step 3 matched to a DIFFERENT crossing of today's map (the
record's today_a / today_b).  Whether these need a rule is the owner's question; this shows what they are.  Each tie
is told apart by the street names at today's two crossings (data/ref/streets.parquet, the rows whose line passes
through the crossing): the same streets (one pair of streets meets twice), a street shared (two neighbouring
crossings along one street), or no street shared (two different places).

Per tie it measures how far apart today's two crossings are, whether the second is the first one's nearest crossing
of today's map, where each sheet puts its own printed crossing under its placed_agree placement (its "mark"), and how
far each mark is from its own and from the other sheet's match.  Printed (one line per tie, then a summary) and
written to agree/<series>_different_today.json, with pictures in agree/:
  <series>_different_today_overview.jpg          every tie as a numbered dot on the small stitched picture; ties on
                                                 the same printed crossing share a dot and a label ("11 / 16")
  <series>_different_today_<relation>.jpg        per relation, each tie as two panels (sheet A, sheet B), each the
                                                 sheet alone warped onto a 600 ft square of today's map, at most
                                                 PER_PAGE ties a page; a relation with more ties than that gets
  <series>_different_today_<relation>_<n>.jpg    pages 1, 2, ... instead
(<relation> with "_" for spaces).  Pictures of an earlier run under these names that this run does not write are
removed, so the folder holds one run's pages.  A series whose placements are cut short mid-write is refused
(series_set.whole_set).

usage: diff_today.py SERIES
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import shapely
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import warpbox  # noqa: E402
from series_set import whole_set  # noqa: E402

ON_LINE_FT = 1e-6          # engineering: the 72 crossings measured lie on their lines to within 9.2e-10 ft
BOX_FT = 600.0             # display only: the side of each panel's square of today's map
PANEL_PX = 600             # display only: every panel is drawn this many px a side (1 ft per px)
MAX_SIDE = 8000            # display only: the owner's limit on a picture's side
RELATIONS = ("same streets", "shares a street", "no street shared")
COLOUR = {"same streets": (0, 170, 0), "shares a street": (200, 0, 200), "no street shared": (0, 0, 255)}  # BGR
ORANGE, BLUE, CYAN, BLACK, WHITE = (0, 140, 255), (255, 80, 0), (255, 255, 0), (0, 0, 0), (255, 255, 255)
PALE = (205, 200, 150)     # display only: pale grey-cyan (BGR) for today's other street centre lines
DARK = (40, 40, 40)        # display only: panel borders
PER_ROW = 3                # display only: ties per row of a relation's page
PER_PAGE = 9               # display only: ties per page (3 x 3), so a page viewed whole stays readable
GAP = 40                   # display only: white px between ties
PANEL_GAP = 24             # display only: white px between a tie's two panels
DOT_R = 9                  # display only: overview dot radius (px); with its 2 px edge it reaches DOT_R + 2
MARK_R = 10                # display only: a panel's own-crossing dot radius (px), inside a 2 px black edge and a
                           # 3 px white halo
OUTSIDE = 205              # display only: grey that paper outside the sheet's map area is tinted to (ink stays)
FONT = cv2.FONT_HERSHEY_SIMPLEX
TITLE = "RESULT: shared crossings that two sheets matched to different crossings of today's map ({})"
KEY = ("orange = sheet A (left panel, labelled A), blue = sheet B (right panel, labelled B); ring radius 16 px, 4 px "
       "wide = the crossing of today's map that sheet matched; filled dot radius 10 px in the sheet's colour, with a "
       "2 px black edge and a 3 px white halo = the sheet's own printed crossing; bright cyan 3 px = centre lines of "
       "the streets that meet at either matched crossing; pale grey-cyan 2 px = today's other street centre lines; "
       "grey = outside this sheet's map area (off its page, or cut away with its frame); each panel (dark 3 px "
       "border) is a 600 ft square of today's map, north up, the sheet sampled at the finer of the two sheets' own ft "
       "per px and enlarged without smoothing to 600 x 600 px (1 ft per px)")
OVERVIEW_KEY = ("dot radius 9 px with a 2 px black edge, coloured by the street names at today's two crossings: "
                "green = same streets, magenta = shares a street, red = no street shared; each number (white box) is "
                "the tie's row in {series}_different_today.json, joined to its dot by a black 3 px leader on a white "
                "7 px casing where it had to move off the dot; ties on the same printed crossing share one dot and "
                "one label (\"11 / 16\"), split into their colours when those differ; a dot pushed aside so that no "
                "dot hides another is joined to its true place by the same cased line; thin red lines = today's "
                "block lines (the stitched picture)")


def _rows_at(streets, tree, xy, retired: bool) -> np.ndarray:
    """Positions of the streets.parquet rows whose line passes through the crossing xy (ft): active rows only for a
    crossing of today's map, every row for a retired one."""
    hit = np.sort(tree.query(shapely.Point(float(xy[0]), float(xy[1])), predicate="dwithin", distance=ON_LINE_FT))
    if not retired:
        hit = hit[(streets["active"].astype(str).str.lower() == "true").to_numpy()[hit]]
    return hit


def street_names(streets, tree, xy, retired: bool) -> frozenset[str]:
    """The names of the streets.parquet rows whose line passes through the crossing xy (ft): active rows only for a
    crossing of today's map, every row for a retired one."""
    return frozenset(str(n) for n in streets["streetname"].to_numpy()[_rows_at(streets, tree, xy, retired)])


def street_relation(a: frozenset, b: frozenset) -> str:
    """How two crossings' street names relate: "same streets", "shares a street" or "no street shared"."""
    if not a or not b:
        raise ValueError(f"no street name at a crossing: {sorted(a)} / {sorted(b)}")
    if a == b:
        return "same streets"
    return "shares a street" if a & b else "no street shared"


def tie_relation(t: dict, a: frozenset, b: frozenset) -> str:
    """street_relation for the tie t (a record tie: sheets a, b, their crossings i, j, today_a, today_b); a refusal
    names the tie."""
    try:
        return street_relation(a, b)
    except ValueError as e:
        raise ValueError(f"tie {t['a']} crossing {t['i']} / {t['b']} crossing {t['j']} (today's crossings "
                         f"{t['today_a']} / {t['today_b']}): {e}") from None


def same_crossing_groups(rows: list) -> list[list]:
    """The rows grouped by printed crossing: two ties sharing either sheet's crossing (sheet, index) are one group,
    and so on through any chain of them.  Groups in order of their first row, rows in their own order."""
    parent = {}

    def root(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for row in rows:
        ka, kb = (row["a"], row["i"]), (row["b"], row["j"])
        for q in (ka, kb):
            parent.setdefault(q, q)
        parent[root(kb)] = root(ka)
    groups = {}
    for row in rows:
        groups.setdefault(root((row["a"], row["i"])), []).append(row)
    return list(groups.values())


def spread_dots(p: np.ndarray, need: float) -> np.ndarray:
    """Display only: the dots p (n, 2) px moved apart as little as pairwise pushes allow, until no two centres are
    closer than need px, so no dot hides another.  Coincident dots part along a fixed direction per pair."""
    q = np.array(p, float).reshape(-1, 2).copy()
    for _ in range(1000):
        moved = False
        for i in range(len(q)):
            for j in range(i + 1, len(q)):
                d = q[j] - q[i]
                dist = float(np.hypot(*d))
                if dist < need - 1e-6:
                    u = d / dist if dist > 1e-9 else np.array([math.cos(i + 2.0 * j), math.sin(i + 2.0 * j)])
                    q[i] -= u * (need - dist) / 2 + u * 1e-3
                    q[j] += u * (need - dist) / 2 + u * 1e-3
                    moved = True
        if not moved:
            return q
    raise ValueError(f"{len(q)} dots could not be spread {need} px apart")


def _overlap(r, s, margin: float = 2.0) -> bool:
    return not (r[2] + margin <= s[0] or s[2] + margin <= r[0] or r[3] + margin <= s[1] or s[3] + margin <= r[1])


def place_labels(dots: np.ndarray, sizes: list, r: float, width: int, height: int) -> list:
    """Display only: a box (x0, y0, x1, y1) px for each dot's label of sizes[k] = (w, h), beside its dot and as close
    as it fits: tried in 16 directions at distances growing in 6 px steps, the most crowded dots first, never over
    another label, any dot (radius r) or the picture's edge, and never nearer another dot than its own (by the box's
    nearest point and by its centre), so the eye pairs each label with its dot.  Raises when a label finds no room."""
    dots = np.asarray(dots, float).reshape(-1, 2)
    obst = [(x - r, y - r, x + r, y + r) for x, y in dots]
    crowd = [int((np.hypot(*(dots - d).T) < 120).sum()) for d in dots]   # display only: neighbours within 120 px
    # display only: 16 directions, east first, then alternately either side of it
    angles = [0.0] + [s * a for a in np.arange(22.5, 180.0, 22.5) for s in (-1, 1)] + [180.0]
    dirs = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in angles]
    placed = [None] * len(dots)
    for k in sorted(range(len(dots)), key=lambda m: (-crowd[m], m)):
        (x, y), (w, h) = dots[k], sizes[k]
        for dist in range(4, 400, 6):                                     # display only: leader lengths tried
            for dx, dy in dirs:
                reach = r + dist + abs(dx) * w / 2 + abs(dy) * h / 2      # the box's near side clear of the dot
                cx, cy = x + dx * reach, y + dy * reach
                box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
                    continue
                if any(_overlap(box, o) for o in obst) or any(_overlap(box, p) for p in placed if p is not None):
                    continue
                edge = np.hypot(*(dots - np.clip(dots, box[:2], box[2:])).T)
                centre = np.hypot(*(dots - [cx, cy]).T)
                others = np.arange(len(dots)) != k
                if others.any() and (edge[others].min() <= edge[k] or centre[others].min() <= centre[k]):
                    continue
                placed[k] = box
                break
            if placed[k] is not None:
                break
        if placed[k] is None:
            raise ValueError(f"no room for label {k} at ({x:.0f}, {y:.0f})")
    return placed


def _names(s) -> str:
    return " / ".join(sorted(s))


def _text_lines(text: str, width: int, scale: float, thick: int) -> list[str]:
    """text broken at spaces into lines no wider than width px (a single word wider than that stays whole)."""
    out, cur = [], ""
    for word in text.split(" "):
        trial = f"{cur} {word}" if cur else word
        if cur and cv2.getTextSize(trial, FONT, scale, thick)[0][0] > width:
            out.append(cur)
            cur = word
        else:
            cur = trial
    return out + [cur]


def _band(texts: list[tuple[str, float]], width: int) -> np.ndarray:
    """A white band width px wide holding each (text, font scale) in bold black, wrapped to the width."""
    lines = [(ln, s) for t, s in texts for ln in _text_lines(t, width - 20, s, 2)]
    hs = [int(34 * s) + 12 for _, s in lines]      # display only: a line's height, the font's own plus spacing
    band = np.full((sum(hs) + 12, width, 3), 255, np.uint8)
    y = 6
    for (ln, s), h in zip(lines, hs):
        y += h
        cv2.putText(band, ln, (10, y - 10), FONT, s, BLACK, 2, cv2.LINE_AA)
    return band


def _framed(body: np.ndarray, title: str, key: str) -> np.ndarray:
    head = _band([(title, 1.0), (key, 0.8)], body.shape[1])
    img = np.vstack([head, body])
    assert max(img.shape[:2]) < MAX_SIDE, f"picture {img.shape[1]} x {img.shape[0]} px is over {MAX_SIDE} px a side"
    return img


def _pt(p) -> tuple:
    return tuple(int(v) for v in np.round(p))


def _dot(img, p, r: int, colours, halo: bool = False) -> None:
    """A filled dot of radius r with a 2 px black edge (and with halo, a 3 px white ring outside that); with several
    colours, split into equal sectors."""
    colours = list(colours) if isinstance(colours, list) else [colours]
    if halo:
        cv2.circle(img, _pt(p), r + 5, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, _pt(p), r + 2, BLACK, -1, cv2.LINE_AA)
    for k, c in enumerate(colours):
        a0, a1 = 360 * k / len(colours) - 90, 360 * (k + 1) / len(colours) - 90
        cv2.ellipse(img, _pt(p), (r, r), 0, a0, a1, c, -1, cv2.LINE_AA)
    cv2.circle(img, _pt(p), r + 1, BLACK, 2, cv2.LINE_AA)


def _panel(sid: str, row: dict, ft: float, streets, tree, bold: set, mark, colour, letter: str) -> np.ndarray:
    """The sheet alone, warped at ft per px onto the BOX_FT square centred between today's two crossings and drawn at
    PANEL_PX a side (its px enlarged without smoothing), with today's street centre lines (bold: the rows in `bold`),
    a ring at each of today's two crossings, the sheet's own mark as a dot in colour, its letter and a border."""
    ca, cb = np.array(row["ca"]), np.array(row["cb"])
    n = int(round(BOX_FT / ft))
    side = n * ft
    x0, y1 = (ca + cb)[0] / 2 - side / 2, (ca + cb)[1] / 2 + side / 2
    grey, kept = warpbox.warp_box(sid, "placed_agree", warpbox.world_grid(x0, y1, ft, n, n), n, n)
    grey[~kept] = np.minimum(grey[~kept], OUTSIDE)
    img = cv2.cvtColor(cv2.resize(grey, (PANEL_PX, PANEL_PX), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    px = lambda w: (np.asarray(w, float).reshape(-1, 2) - [x0, y1]) * [1, -1] / side * PANEL_PX
    active = (streets["active"].astype(str).str.lower() == "true").to_numpy()
    inside = tree.query(shapely.box(x0, y1 - side, x0 + side, y1))
    geoms = streets.geometry.values
    for rows, c, w in (([k for k in inside if active[k] and k not in bold], PALE, 2),
                       ([k for k in inside if k in bold], CYAN, 3)):
        for k in sorted(rows):
            xy = np.asarray(geoms[k].coords)[:, :2]
            cv2.polylines(img, [np.round(px(xy) * 16).astype(np.int32)], False, c, w, cv2.LINE_AA, 4)
    for w, c in ((ca, ORANGE), (cb, BLUE)):
        cv2.circle(img, _pt(px(w)[0]), 16, c, 4, cv2.LINE_AA)
    _dot(img, px(mark)[0], MARK_R, colour, halo=True)
    cv2.rectangle(img, (1, 1), (PANEL_PX - 2, PANEL_PX - 2), DARK, 3)
    (tw, th), _ = cv2.getTextSize(letter, FONT, 1.4, 4)
    cv2.rectangle(img, (3, 3), (3 + tw + 16, 3 + th + 18), WHITE, -1)
    cv2.rectangle(img, (3, 3), (3 + tw + 16, 3 + th + 18), DARK, 3)
    cv2.putText(img, letter, (11, 3 + th + 9), FONT, 1.4, colour, 4, cv2.LINE_AA)
    return img


def _tie_cell(row: dict, streets, tree, bold: set) -> tuple[np.ndarray, np.ndarray]:
    """The tie's caption band and its two panels side by side."""
    ft = min(row["ft_per_px_a"], row["ft_per_px_b"])
    pa = _panel(row["a"], row, ft, streets, tree, bold, row["mark_a"], ORANGE, "A")
    pb = _panel(row["b"], row, ft, streets, tree, bold, row["mark_b"], BLUE, "B")
    panels = np.hstack([pa, np.full((pa.shape[0], PANEL_GAP, 3), 255, np.uint8), pb])
    cap = [(f"#{row['n']}  A {row['a'].split('/')[1]} / B {row['b'].split('/')[1]}", 0.8),
           (f"today's crossings {row['gap_ft']:.1f} ft apart: {_names(row['names_a'])} | {_names(row['names_b'])}; "
            f"the sheets' marks {row['after_ft']:.1f} ft apart", 0.7)]
    return _band(cap, panels.shape[1]), panels


def _grid(ties: list) -> np.ndarray:
    """The ties' (caption band, panels) PER_ROW to a row, GAP px apart, on white; each caption band padded to the
    tallest in its row, so the panels of a row start on one line."""
    rows = [ties[k:k + PER_ROW] for k in range(0, len(ties), PER_ROW)]
    cells = []
    for r in rows:
        hb = max(b.shape[0] for b, _ in r)
        cells.append([np.vstack([b, np.full((hb - b.shape[0], b.shape[1], 3), 255, np.uint8), p]) for b, p in r])
    cw = max(c.shape[1] for row in cells for c in row)
    hs = [max(c.shape[0] for c in r) for r in cells]
    img = np.full((sum(hs) + GAP * (len(cells) + 1), min(len(ties), PER_ROW) * (cw + GAP) + GAP, 3), 255, np.uint8)
    y = GAP
    for r, h in zip(cells, hs):
        for k, c in enumerate(r):
            x = GAP + k * (cw + GAP)
            img[y:y + c.shape[0], x:x + c.shape[1]] = c
        y += h + GAP
    return img


def _overview(series: str, rows: list) -> np.ndarray:
    st = sheetdata.OUT / "stitched"
    side = json.loads((st / f"{series}_stitched.json").read_text())
    img = cv2.imread(str(st / f"{series}_stitched_lines_small.jpg"))
    if img is None:
        raise SystemExit(f"no {st / f'{series}_stitched_lines_small.jpg'}: run stitch.py {series} first")
    k = img.shape[1] / side["W"]
    groups = same_crossing_groups(rows)          # ties on one printed crossing share one dot
    true = []
    for g in groups:
        mid = np.mean([(np.array(r["ca"]) + np.array(r["cb"])) / 2 for r in g], axis=0)
        true.append([(mid[0] - side["x0"]) / side["ft"] * k, (side["y1"] - mid[1]) / side["ft"] * k])
    true = np.array(true)
    shown = spread_dots(true, 2 * (DOT_R + 2) + 2)
    labels = [" / ".join(str(r["n"]) for r in g) for g in groups]
    sizes = [tuple(np.add(cv2.getTextSize(t, FONT, 0.7, 2)[0], (10, 14))) for t in labels]
    boxes = place_labels(shown, sizes, DOT_R + 3, img.shape[1], img.shape[0])
    leaders = []
    for t, s, box in zip(true, shown, boxes):
        if np.hypot(*(s - t)) > 1:              # display: a leader from a dot pushed more than 1 px off its place
            leaders.append((t, s))
        near = np.clip(s, box[:2], box[2:])
        if np.hypot(*(near - s)) > DOT_R + 8:    # display: a leader to a label further than the dot's halo away
            leaders.append((s, near))
    for w, c in ((7, WHITE), (3, BLACK)):        # each leader black 3 px on a white 7 px casing
        for p, q in leaders:
            cv2.line(img, _pt(p), _pt(q), c, w, cv2.LINE_AA)
    for g, s in zip(groups, shown):
        cols = list(dict.fromkeys(COLOUR[r["relation"]] for r in g))
        _dot(img, s, DOT_R, cols if len(cols) > 1 else cols[0])
    for t, box in zip(labels, boxes):
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        cv2.rectangle(img, (x0, y0), (x1, y1), WHITE, -1)
        cv2.putText(img, t, (x0 + 5, y1 - 7), FONT, 0.7, BLACK, 2, cv2.LINE_AA)
    return _framed(img, TITLE.format(", ".join(RELATIONS)), OVERVIEW_KEY.format(series=series))


def _stats(x) -> str:
    x = np.asarray(x, float)
    return f"min {x.min():.1f} / median {np.median(x):.1f} / max {x.max():.1f} ft"


def main(series: str) -> list[Path]:
    """Prints and writes the numbers; returns [the json, the overview, each relation's pages in RELATIONS order]."""
    whole_set(series, sheetdata.OUT)
    agree_dir = sheetdata.OUT / "agree"
    rec = json.loads((agree_dir / f"{series}_agree.json").read_text())
    if any("today_a" not in t or "today_b" not in t for t in rec["ties"]):
        raise SystemExit(f"{series}: rerun agree_series.py: the record has no today_a / today_b")
    city = sheetdata.city()
    streets = gpd.read_parquet(sheetdata.PIPE / "data" / "ref" / "streets.parquet")
    tree = shapely.STRtree(streets.geometry.values)
    near2 = cKDTree(city["xy"])
    marks, scales = {}, {}

    def mark(sid, n):
        if sid not in marks:
            marks[sid] = warpbox.placement(sid, "placed_agree").to_world(sheetdata.scan(sid)["xy"] * [1, -1])
            scales[sid] = warpbox.own_ft_per_px(sid, "placed_agree")
        return marks[sid][n]

    rows = []
    bold = {}            # per tie: the streets rows drawn bold (those meeting at either matched crossing, by name)
    active = (streets["active"].astype(str).str.lower() == "true").to_numpy()
    names = streets["streetname"].astype(str).to_numpy()
    for t in (t for t in rec["ties"] if t["kind"] == "different today"):
        ca, cb = city["xy"][t["today_a"]], city["xy"][t["today_b"]]
        ra = city["status"][t["today_a"]] == "retired"
        rb = city["status"][t["today_b"]] == "retired"
        na = street_names(streets, tree, ca, ra)
        nb = street_names(streets, tree, cb, rb)
        ma, mb = mark(t["a"], t["i"]), mark(t["b"], t["j"])
        _, nn = near2.query(ca, k=2)
        rows.append({"n": len(rows) + 1, "a": t["a"], "i": t["i"], "b": t["b"], "j": t["j"],
                     "today_a": t["today_a"], "today_b": t["today_b"], "ca": ca.tolist(), "cb": cb.tolist(),
                     "names_a": sorted(na), "names_b": sorted(nb), "relation": tie_relation(t, na, nb),
                     "gap_ft": float(np.hypot(*(ca - cb))), "before_ft": t["before_ft"], "after_ft": t["after_ft"],
                     "mark_a": ma.tolist(), "mark_b": mb.tolist(),
                     "a_to_own_ft": float(np.hypot(*(ma - ca))), "a_to_other_ft": float(np.hypot(*(ma - cb))),
                     "b_to_own_ft": float(np.hypot(*(mb - cb))), "b_to_other_ft": float(np.hypot(*(mb - ca))),
                     "cb_nearest_to_ca": bool(int(nn[1]) == t["today_b"]),
                     "ft_per_px_a": scales[t["a"]], "ft_per_px_b": scales[t["b"]]})
        bold[len(rows)] = (set(np.flatnonzero(active & np.isin(names, sorted(na | nb))).tolist())
                           | set(_rows_at(streets, tree, ca, ra).tolist())
                           | set(_rows_at(streets, tree, cb, rb).tolist()))
    if not rows:
        raise SystemExit(f"{series}: the record has no \"different today\" tie")

    for r in rows:
        print(f"#{r['n']:2d} {r['relation']:16s} {r['a'].split('/')[1]}:{r['i']} / {r['b'].split('/')[1]}:{r['j']} | "
              f"today's {_names(r['names_a'])} | {_names(r['names_b'])}, {r['gap_ft']:.1f} ft apart"
              f"{'' if r['cb_nearest_to_ca'] else ' (not the nearest)'} | marks apart {r['before_ft']:.1f} -> "
              f"{r['after_ft']:.1f} ft | A's mark {r['a_to_own_ft']:.1f} ft from its own match, "
              f"{r['a_to_other_ft']:.1f} from B's; B's {r['b_to_own_ft']:.1f} from its own, "
              f"{r['b_to_other_ft']:.1f} from A's")
    summary = {"ties": len(rows), "by_relation": {}, "by_pair": {}}
    for rel in RELATIONS:
        g = [r["gap_ft"] for r in rows if r["relation"] == rel]
        summary["by_relation"][rel] = {"n": len(g), "gap_ft": [min(g), float(np.median(g)), max(g)] if g else None}
    for r in rows:
        key = f"{r['a']} / {r['b']}"
        summary["by_pair"][key] = summary["by_pair"].get(key, 0) + 1
    own = [r["a_to_own_ft"] < r["a_to_other_ft"] for r in rows] + [r["b_to_own_ft"] < r["b_to_other_ft"] for r in rows]
    summary.update({
        "gap_ft": [min(r["gap_ft"] for r in rows), float(np.median([r["gap_ft"] for r in rows])),
                   max(r["gap_ft"] for r in rows)],
        "cb_nearest_to_ca": sum(r["cb_nearest_to_ca"] for r in rows),
        "marks_apart_before_ft": [float(np.median([r["before_ft"] for r in rows])), max(r["before_ft"] for r in rows)],
        "marks_apart_after_ft": [float(np.median([r["after_ft"] for r in rows])), max(r["after_ft"] for r in rows)],
        "marks": len(own), "marks_nearer_own_match": int(sum(own))})
    print(f"{len(rows)} \"different today\" ties; today's two crossings {_stats([r['gap_ft'] for r in rows])} apart")
    for rel in RELATIONS:
        g = [r["gap_ft"] for r in rows if r["relation"] == rel]
        print(f"  {rel}: {len(g)}" + (f", today's two crossings {_stats(g)} apart" if g else ""))
    for key, n in sorted(summary["by_pair"].items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  {n:2d} on {key}")
    print(f"the second crossing is the first one's nearest crossing of today's map in {summary['cb_nearest_to_ca']} "
          f"of {len(rows)}")
    (bm, bx), (am, ax) = summary["marks_apart_before_ft"], summary["marks_apart_after_ft"]
    print(f"the sheets' marks apart: before median {bm:.1f} / max {bx:.1f} ft, after median {am:.1f} / max {ax:.1f} ft")
    print(f"{summary['marks_nearer_own_match']} of {summary['marks']} marks lie nearer their own match than the "
          f"other sheet's")

    out = [agree_dir / f"{series}_different_today.json"]
    out[0].write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))
    pictures = [(agree_dir / f"{series}_different_today_overview.jpg", _overview(series, rows))]
    for rel in RELATIONS:
        mine = [r for r in rows if r["relation"] == rel]
        pages = [mine[k:k + PER_PAGE] for k in range(0, len(mine), PER_PAGE)]
        for p, page in enumerate(pages, 1):
            body = _grid([_tie_cell(r, streets, tree, bold[r["n"]]) for r in page])
            name = rel.replace(" ", "_") + (f"_{p}" if len(pages) > 1 else "")
            pictures.append((agree_dir / f"{series}_different_today_{name}.jpg",
                             _framed(body, TITLE.format(f"{rel}, page {p} of {len(pages)}"), KEY)))
    for path, img in pictures:
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{path} ({img.shape[1]} x {img.shape[0]} px)")
        out.append(path)
    for old in agree_dir.glob(f"{series}_different_today_*.jpg"):
        if old not in out:
            old.unlink()
            print(f"removed {old} (an earlier run's page)")
    print(out[0])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="the \"different today\" shared crossings: numbers and pictures")
    ap.add_argument("series")
    main(ap.parse_args().series)
