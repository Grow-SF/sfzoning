"""A year's inputs, its coarse join of pairs into one frame (`Year`), and diagnostic join pictures.

Reads only: inputs/sheet_neighbours.csv, the series' map sheets (`place.streets.series_sheets`), each sheet's way up
(`rough.way_up`) and printed number (inputs/page_kinds.csv `district`), frame cut (`inputs.frame_cut`, and the cut's
angle in data/frame/<series>/<page>/outline.json), page image (data/work/<series>/<page>/page.png), and the extracted
street graph (`data/streets/<series>/<page>.npz`).  Every sheet is turned north up by its way up before anything is read.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import deque

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from sfzmaps import config
from sfzmaps.place import crossings, rough
from sfzmaps.place import inputs as place_inputs

from . import fourier as join

STREET_PX = 3          # engineering (grid resolution): a street spans this many working px; the working px is the
                       # year's median measured street width (crossings' width_px) / STREET_PX
LS_POINTS = 200        # engineering: about this many overlap points per pair in the least squares (a stride)
MAX_SIDE = 7999        # the owner's limit: pictures under 8000 px a side
LOOP_MAX = 4           # the owner's: loops reported are the cycles of three or four sheets in the neighbour table

Image.MAX_IMAGE_PIXELS = None
Image.preinit()


class Stop(SystemExit):
    """A plain stop of the run, its message naming what is missing."""


def out_dir(series):
    d = config.DATA_DIR / "place" / "join" / series
    d.mkdir(parents=True, exist_ok=True)
    return d


def nat(s):
    """Sort key: page ids in natural order (numbers by value: 1960's sheets 1, 2, ..., 13)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


# ---------------------------------------------------------------- inputs

def neighbour_edges(series, sheets):
    """The year's pairs from inputs/sheet_neighbours.csv: [(a, b, side_a, side_b)] once per unordered couple, a before
    b in `nat` order; side_a = where b lies on a's own row, side_b = where a lies on b's own row; a sheet with no row
    for the pair takes the opposite of the other's side.  Stops when the series has no row, a row names a sheet that is
    not one of `sheets`, or a sheet names one neighbour with two sides."""
    rows = {}
    with open(config.INPUTS_DIR / "sheet_neighbours.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["series"] != series:
                continue
            for x in (r["sheet"], r["neighbour"]):
                if x not in sheets:
                    raise Stop(f"{series}: inputs/sheet_neighbours.csv names sheet {x!r}, which is not one of the "
                               "series' map sheets (place.streets.series_sheets: map pages less duplicate scans)")
            key = (r["sheet"], r["neighbour"])
            if key in rows and rows[key] != r["side"]:
                raise Stop(f"{series}: inputs/sheet_neighbours.csv gives sheet {key[0]} neighbour {key[1]} on two "
                           f"sides ({rows[key]} and {r['side']})")
            rows[key] = r["side"]
    if not rows:
        raise Stop(f"{series}: no rows in inputs/sheet_neighbours.csv; the year has no neighbour table")
    couples = sorted({tuple(sorted(k, key=nat)) for k in rows}, key=lambda c: (nat(c[0]), nat(c[1])))
    edges = []
    for a, b in couples:
        sa = rows.get((a, b)) or join.OPP[rows[(b, a)]]
        sb = rows.get((b, a)) or join.OPP[rows[(a, b)]]
        edges.append((a, b, sa, sb))
    return edges


def labels(series, sheets):
    """Each sheet's printed number from inputs/page_kinds.csv's `district` (1964_zoning_sheet_4 -> 4, section_4_1935
    -> 4, section_5a_1948 -> 5a), else the page id's ending (after its last '-', or its last four characters)."""
    dist = {}
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["series"] == series:
                dist[r["sheet"]] = r.get("district") or ""
    out = {}
    for s in sheets:
        m = re.search(r"(?:_sheet_|^section_)([0-9]+[a-z]?)(?:_|$)", dist.get(s, ""))
        out[s] = m.group(1) if m else (s.rsplit("-", 1)[-1] if "-" in s else s[-4:])
    return out


def quarter(sid):
    """Quarter turns (np.rot90's, counter-clockwise) that bring the scan's north to the top: way up 90 (north at the
    scan's right edge) -> 1, -90 -> -1, 0 -> 0."""
    k = rough.way_up(sid) / (math.pi / 2)
    return int(round(k))


def north_up(arr, k):
    return np.ascontiguousarray(np.rot90(arr, k)) if k else arr


def points_north_up(xy, shape, k):
    """Points (x, row) of an (h, w) page turned as `north_up(arr, k)` turns the page's px."""
    h, w = shape
    x, y = np.asarray(xy, float).reshape(-1, 2).T
    k %= 4
    if k == 1:
        x, y = y, w - 1 - x
    elif k == 2:
        x, y = w - 1 - x, h - 1 - y
    elif k == 3:
        x, y = h - 1 - y, x
    return np.stack([x, y], 1)


def graph_of(series, s, k):
    """The sheet's extracted street graph (data/streets/<series>/<sheet>.npz) north up by k quarter turns: (streets,
    bool: every px within half the sheet's street width of a centre line (a round brush on the one-px skeleton);
    crossings' positions (n, 2) page px (x, row); the width, page px = the median of the sheet's crossings'
    width_px)."""
    c = crossings.load(config.DATA_DIR / "streets" / series / f"{s}.npz")
    width = float(np.median(c.width_px))
    dist = cv2.distanceTransform((~c.skeleton).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    wide = dist <= width / 2
    del dist
    return north_up(wide, k), points_north_up(c.xy, c.skeleton.shape, k), width


def sheet_working(args):
    series, s, d = args
    k = quarter(f"{series}/{s}")
    keep = north_up(place_inputs.frame_cut(series, s), k)
    wide, _, _ = graph_of(series, s, k)
    if wide.shape != keep.shape:
        raise ValueError(f"{series}/{s}: centre lines {wide.shape} and frame cut {keep.shape} differ in size")
    pic, m = join.block_mean(wide.astype(np.uint8) * 255, keep, d)     # each cell's share of kept px that is street
    return s, pic, m, k


def frame_angle(series, s):
    """The frame cut's angle of the kept rectangle, degrees clockwise as seen (`outline.json` `shape.frame.angle`, or
    legacy `phi`), on the north-up sheet: a quarter turn leaves a rectangle's tilt (mod 90) as it is, so wrapped to
    [-45, 45). Returns 0.0 when `shape` is absent or null."""
    shape = json.loads((config.DATA_DIR / "frame" / series / s / "outline.json").read_text()).get("shape") or {}
    frame = shape.get("frame") or {}
    phi = frame["angle"] if "angle" in frame else frame.get("phi", 0.0)
    return (phi + 45.0) % 90.0 - 45.0


def widths(series, sheets):
    return {s: crossings.load(config.DATA_DIR / "streets" / series / f"{s}.npz").width_px for s in sheets}


def load_series_data(series, sheets, ex=None):
    """Load each sheet's north-up `(keep, xy, skeleton, width_med, width_px, k)` once in parallel.
    Avoids redundant PNG/NPZ disk reads across `working_scales`, Steps 0/1b/4, and `run_pictures`."""
    def _one(s):
        k = quarter(f"{series}/{s}")
        keep = north_up(place_inputs.frame_cut(series, s), k)
        c = crossings.load(config.DATA_DIR / "streets" / series / f"{s}.npz")
        skel = north_up(c.skeleton, k)
        xy = points_north_up(c.xy, c.skeleton.shape, k)
        wpx = c.width_px
        return s, (keep, xy, skel, float(np.median(wpx)) if len(wpx) else 1.0, wpx, k)

    if ex is not None:
        return dict(ex.map(_one, sheets))
    return dict(_one(s) for s in sheets)


def working_scales(series, sheets, sheet_data=None):
    """Per-sheet working px size d_s (page px per working px): base d = round(median street width / STREET_PX) over
    sheets at the series' median north-up page height, scaled by each sheet's north-up page height ratio so a sheet
    scanned at a different DPI (e.g. 1921 sheet 12: 5400 vs 3312 px) shares the same working scale.  Returns (d_base,
    ds {sheet: d_s}, med_width_base)."""
    if sheet_data is not None:
        hs = {s: sheet_data[s][0].shape[0] for s in sheets}
        w = {s: sheet_data[s][4] for s in sheets}
    else:
        hs = {}
        for s in sheets:
            k = quarter(f"{series}/{s}")
            keep = north_up(place_inputs.frame_cut(series, s), k)
            hs[s] = keep.shape[0]
        w = widths(series, sheets)
    h_med = float(np.median(list(hs.values())))
    ws_med = {s: float(np.median(w[s])) for s in sheets if len(w[s])}
    w_med = float(np.median(list(ws_med.values()))) if ws_med else 0.0
    # Only assign a separate integer working pixel size when BOTH page height and street width diverge >20%
    # (genuine mixed-DPI scan like 1921 sheet 12), not when a sheet merely has wider photo margins (e.g. 1948).
    base_sheets = [
        s for s in sheets
        if (h_med > 0 and abs(hs[s] / h_med - 1.0) <= 0.2)
        or (s in ws_med and w_med > 0 and abs(ws_med[s] / w_med - 1.0) <= 0.2)
    ] or list(sheets)
    base_set = set(base_sheets)
    base_ws = [w[s] for s in base_sheets if len(w[s])] or [w[s] for s in sheets if len(w[s])]
    med = float(np.median(np.concatenate(base_ws)))
    d_base = max(1, int(round(med / STREET_PX)))
    ds = {s: d_base if s in base_set else max(1, int(round(d_base * hs[s] / h_med))) for s in sheets}
    return d_base, ds, med


def sheet_working_from_data(args):
    """Build `(s, pic, m, k)` from preloaded `sheet_data` without re-reading PNG/NPZ from disk."""
    s, keep, skel, width, k, d = args
    if skel.shape != keep.shape:
        raise ValueError(f"{s}: centre lines {skel.shape} and frame cut {keep.shape} differ in size")
    dist = cv2.distanceTransform((~skel).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    wide = (dist <= width / 2).astype(np.uint8) * 255
    del dist
    pic, m = join.block_mean(wide, keep, d)
    return s, pic, m, k


def _turn_job(args):
    """Step 1 for one pair: B's measured rotation th and size r on A (`join.sheet_turn`), keeping the 1-D angle
    correlation curve (`curve = C[0]`) and dropping the full 2-D surface C."""
    a, b, side_a, side_b, pa, ma, pha, pb, mb, phb = args
    th, r, info = join.sheet_turn(pa, ma, pha, pb, mb, phb, side_a, side_b)
    C = info.pop("C", None)
    if C is not None:
        info["curve"] = np.asarray(C[0], dtype=np.float32)
    return a, b, th, r, info


def _map_job(args):
    """Step 2 for one pair: its match map at the solved sheets' relative rotation th and size r (`join.pair_at`)."""
    a, b, side_a, pa, ma, pb, mb, th, r, peak_r, phi_a, ev = args
    return a, b, join.pair_at(pa, ma, pb, mb, side_a, peak_r, th, r, phi_a, ev=ev, keep_map=True)


def _adj(edges):
    adj: dict[str, set[str]] = {}
    for e in edges:
        a, b = e[0], e[1]
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def groups(sheets, edges):
    """The joined sheets split into the groups the pairs connect, each in `nat` order, groups by their first sheet."""
    adj = _adj(edges)
    seen: set[str] = set()
    comps = []
    for start in sorted(adj, key=nat):
        if start in seen:
            continue
        comp = []
        q = deque([start])
        seen.add(start)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        comps.append(sorted(comp, key=nat))
    return sorted(comps, key=lambda g: nat(g[0]))


def cycles(edges):
    """Every loop of three or four sheets (LOOP_MAX) in the pairs, each from its first sheet (`nat`) towards the
    earlier of its two loop neighbours."""
    adj = _adj(edges)
    nodes = sorted(adj, key=nat)
    rank = {n: i for i, n in enumerate(nodes)}
    found: set[tuple[str, ...]] = set()
    for start in nodes:
        r0 = rank[start]
        stack = [(start, [start])]
        while stack:
            u, path = stack.pop()
            for v in adj[u]:
                if v == start and len(path) >= 3:
                    c = path if rank[path[1]] < rank[path[-1]] else [path[0]] + path[1:][::-1]
                    found.add(tuple(c))
                elif len(path) < LOOP_MAX and rank[v] > r0 and v not in path:
                    stack.append((v, path + [v]))
    return [list(c) for c in sorted(found, key=lambda c: [nat(x) for x in c])]


# ---------------------------------------------------------------- the coarse join of one group

class Year:
    def __init__(self, P):
        self.P = P
        self.d = P["d"]
        self.pics = P["pics"]
        self.sims = {}
        self.pts = {}
        for (a, b), res in P["results"].items():
            self.set(a, b, res, 0)

    def set(self, a, b, res, k):
        sim = res["peaks"][k]["sim"]
        self.sims[(a, b)] = sim
        mb = self.pics[b][1]
        _, n = join.overlap_points(self.pics[a][1], mb, sim, 1)
        self.pts[(a, b)] = join.overlap_points(self.pics[a][1], mb, sim, max(1, n // LS_POINTS))[0]

    def edges(self):
        return [{"a": a, "b": b, "sim": self.sims[(a, b)], "pts": self.pts[(a, b)]}
                for (a, b) in self.sims]

    def T(self, a, b):
        if (a, b) in self.sims:
            return self.sims[(a, b)]
        return join.matrix_sim(np.linalg.inv(join.sim_matrix(self.sims[(b, a)])))

    def pts_in(self, n0, other):
        if (other, n0) in self.pts:          # n0 is B: points already in n0's px
            return self.pts[(other, n0)]
        return join.apply_sim(self.sims[(n0, other)], self.pts[(n0, other)])

    def closures(self, cyc):
        return [join.loop_closure(c, self.T, lambda n0, n1, nl: np.vstack([self.pts_in(n0, n1), self.pts_in(n0, nl)]))
                for c in cyc]


def page_matrix(sim, d, d_s=None):
    """3x3: north-up page px of the sheet -> north-up page px of the root, from its working-px similarity; d is the
    root's working px, d_s the sheet's (defaults to d)."""
    d_s = d if d_s is None else d_s
    W2P_r = np.array([[d, 0, (d - 1) / 2], [0, d, (d - 1) / 2], [0, 0, 1]], float)
    W2P_s = np.array([[d_s, 0, (d_s - 1) / 2], [0, d_s, (d_s - 1) / 2], [0, 0, 1]], float)
    return W2P_r @ join.sim_matrix(sim) @ np.linalg.inv(W2P_s)


# ---------------------------------------------------------------- pictures

def colours(n):
    hsv = np.zeros((1, n, 3), np.uint8)
    hsv[0, :, 0] = (np.arange(n) * 180 // n).astype(np.uint8)
    hsv[0, :, 1] = 255
    hsv[0, :, 2] = 255
    return [tuple(int(v) for v in c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0]]


def label(img, text, xy, scale, colour, thick):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    org = (int(xy[0] - tw / 2), int(xy[1] + th / 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick * 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def save_jpg(path, rgb):
    Image.fromarray(rgb).save(path, quality=88)
    print("wrote", path, f"{rgb.shape[1]} x {rgb.shape[0]} px")


def two_colours(gs, edges):
    """Two colours over the pairs' graph, each group from its first sheet; and the pairs whose sheets share one."""
    adj = _adj(edges)
    col = {}
    for g in gs:
        col[g[0]] = 0
        q = deque([g[0]])
        while q:
            n = q.popleft()
            for m in sorted(adj.get(n, ()), key=nat):
                if m not in col:
                    col[m] = 1 - col[n]
                    q.append(m)
    same = [(e[0], e[1]) for e in edges if col[e[0]] == col[e[1]]]
    return col, same


def mask_on(ma, mb, Mab, d_a, d_b=None):
    """B's kept share (working px) drawn on A's working grid, from Mab: B's page px -> A's page px (3x3 affine)."""
    d_b = d_a if d_b is None else d_b
    W2P_a = np.array([[d_a, 0, (d_a - 1) / 2], [0, d_a, (d_a - 1) / 2], [0, 0, 1]], float)
    W2P_b = np.array([[d_b, 0, (d_b - 1) / 2], [0, d_b, (d_b - 1) / 2], [0, 0, 1]], float)
    m = np.linalg.inv(W2P_a) @ Mab @ W2P_b             # B working -> A working
    inv = np.linalg.inv(m)
    Pm = np.array([[0, 1], [1, 0]])
    return ndimage.affine_transform(np.asarray(mb, np.float64), Pm @ inv[:2, :2] @ Pm,
                                    offset=Pm @ inv[:2, 2], output_shape=ma.shape, order=1, cval=0.0)


def small_to_page(shape, sz):
    """3x3: px of a page shrunk to sz (w, h) -> the page's px (pixel centres kept: p = k (s + 1/2) - 1/2)."""
    kx, ky = shape[1] / sz[0], shape[0] / sz[1]
    return np.array([[kx, 0, (kx - 1) / 2], [0, ky, (ky - 1) / 2], [0, 0, 1]])


def run_pictures(series, out, P, gs, M, lab, sheet_data=None, ex=None):
    """mosaic-<series>.jpg (the scans, blended equally where they overlap, kept-frame outlines, sheet numbers large)
    and seams-<series>.jpg (the extracted street graphs, neighbours in two colours, each seam named), north up, under
    MAX_SIDE px a side.  M: each joined sheet's north-up page px -> its group's first sheet's.  More than one group:
    the groups side by side, a gap between, each named above."""
    d = P["d"]
    sheets = [s for g in gs for s in g]
    edges = [e for e in P["edges"] if (e[0], e[1]) in P["results"] and e[0] in M and e[1] in M]
    shapes, outlines, centres = {}, {}, {}

    def _outline_one(s):
        keep = sheet_data[s][0] if sheet_data is not None else north_up(place_inputs.frame_cut(series, s), P["pics"][s][2])
        poly = rough.kept_outline(keep)
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        return s, keep.shape, np.asarray(poly.exterior.coords), np.asarray(poly.centroid.coords[0])

    mapper = ex.map if ex is not None else map
    for s, shp, outl, cen in mapper(_outline_one, sheets):
        shapes[s], outlines[s], centres[s] = shp, outl, cen
    boxes = []
    for g in gs:
        c = np.vstack([(M[s][:2, :2] @ outlines[s].T).T + M[s][:2, 2] for s in g])
        boxes.append((c.min(0), c.max(0)))
    many = len(gs) > 1
    hmax = max(hi[1] - lo[1] for lo, hi in boxes)
    gap = 0.1 * hmax if many else 0.0             # pictures only: a clear gap between groups
    band = 0.08 * hmax if many else 0.0           # pictures only: room above each group for its name
    L, x = {}, 0.0                                # L[s]: the sheet's page px -> the layout's page px
    gx = []
    for g, (lo, hi) in zip(gs, boxes):
        Tg = np.array([[1, 0, x - lo[0]], [0, 1, band - lo[1]], [0, 0, 1]], float)
        for s in g:
            L[s] = Tg @ M[s]
        gx.append((x, x + hi[0] - lo[0]))
        x += hi[0] - lo[0] + gap
    ext = np.array([x - gap, band + hmax])
    f = max(ext.max() / (MAX_SIDE - 2), 1.0)
    W, H = int(math.ceil(ext[0] / f)) + 1, int(math.ceil(ext[1] / f)) + 1
    D = np.array([[1 / f, 0, 0], [0, 1 / f, 0], [0, 0, 1]])
    cols = colours(len(sheets))
    print(f"mosaic frame {W} x {H} px, {f:.3f} page px per px")

    def group_names(img, colour):
        if not many:
            return
        for i, (g, (x0, x1)) in enumerate(zip(gs, gx)):
            label(img, f"group {i + 1}: sheets " + ", ".join(lab[s] for s in g), ((x0 + x1) / 2 / f, band / 2 / f),
                  max(W, H) / 2400, colour, max(2, int(round(max(W, H) / 1800))))

    # Per-sheet destination bounding box on the (H, W) canvas so warpAffine only touches each sheet's ROI (~10x faster)
    sheet_rois = {}
    for s in sheets:
        h_s, w_s = shapes[s]
        corners = np.array([[0, 0, 1], [w_s, 0, 1], [0, h_s, 1], [w_s, h_s, 1]], float)
        proj = (D @ L[s] @ corners.T)[:2].T
        x0 = max(0, int(math.floor(proj[:, 0].min())) - 1)
        y0 = max(0, int(math.floor(proj[:, 1].min())) - 1)
        x1 = min(W, int(math.ceil(proj[:, 0].max())) + 2)
        y1 = min(H, int(math.ceil(proj[:, 1].max())) + 2)
        sheet_rois[s] = (x0, y0, max(x1 - x0, 1), max(y1 - y0, 1))

    # the scans, blended equally where they overlap (per-sheet load + resize + ROI warp in parallel)
    def _warp_scan(s):
        k = P["pics"][s][2]
        x0, y0, rw, rh = sheet_rois[s]
        with Image.open(config.WORK_DIR / series / s / "page.png") as im:
            page = north_up(np.asarray(im.convert("L")), k)
        keep = sheet_data[s][0] if sheet_data is not None else north_up(place_inputs.frame_cut(series, s), k)
        sz = (max(1, int(round(page.shape[1] / f))), max(1, int(round(page.shape[0] / f))))
        small = cv2.resize(page, sz, interpolation=cv2.INTER_AREA)
        ksmall = cv2.resize(keep.astype(np.float32), sz, interpolation=cv2.INTER_AREA)
        del page
        T_roi = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
        A = (T_roi @ D @ L[s] @ small_to_page(shapes[s], sz))[:2]
        g = cv2.warpAffine(small, A, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0)
        kk = cv2.warpAffine(ksmall, A, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0) > 0.5
        return x0, y0, rw, rh, g, kk

    acc = np.zeros((H, W), np.uint32)
    cnt = np.zeros((H, W), np.uint8)
    for x0, y0, rw, rh, g, kk in mapper(_warp_scan, sheets):
        acc_s = acc[y0:y0 + rh, x0:x0 + rw]
        cnt_s = cnt[y0:y0 + rh, x0:x0 + rw]
        acc_s[kk] += g[kk]
        cnt_s[kk] += 1
    grey = np.where(cnt > 0, acc // np.maximum(cnt, 1), 30).astype(np.uint8)
    del acc
    rgb = np.repeat(grey[:, :, None], 3, 2)
    del grey
    thick = max(4, int(round(max(W, H) / 900)))
    for i, s in enumerate(sheets):
        q = (D @ L[s] @ np.vstack([outlines[s].T, np.ones(len(outlines[s]))]))[:2].T
        cv2.polylines(rgb, [np.round(q).astype(np.int32)], True, cols[i], thick, cv2.LINE_AA)
    for i, s in enumerate(sheets):
        c = (D @ L[s] @ np.append(centres[s], 1))[:2]
        label(rgb, lab[s], c, max(W, H) / 700, cols[i], max(3, thick))
    group_names(rgb, (255, 255, 255))
    save_jpg(out / f"mosaic-{series}.jpg", rgb)
    del rgb, cnt

    # the extracted centre lines drawn at the sheet's street width, two colours (parallel ROI warp at output scale)
    col, same = two_colours(gs, edges)

    def _warp_street(s):
        k = P["pics"][s][2]
        x0, y0, rw, rh = sheet_rois[s]
        if sheet_data is not None:
            skel, width = sheet_data[s][2], sheet_data[s][3]
            sz = (max(1, int(round(skel.shape[1] / f))), max(1, int(round(skel.shape[0] / f))))
            sk_s = cv2.resize(skel.astype(np.uint8) * 255, sz, interpolation=cv2.INTER_AREA)
            rad = max(1, int(round(width / (2.0 * f))))
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
            small = cv2.dilate((sk_s > 0).astype(np.uint8) * 255, ker)
        else:
            st, _, _ = graph_of(series, s, k)
            st = st.astype(np.uint8) * 255
            sz = (max(1, int(round(st.shape[1] / f))), max(1, int(round(st.shape[0] / f))))
            small = cv2.resize(st, sz, interpolation=cv2.INTER_AREA)
            del st
        T_roi = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
        g = cv2.warpAffine(small, (T_roi @ D @ L[s] @ small_to_page(shapes[s], sz))[:2], (rw, rh),
                           flags=cv2.INTER_LINEAR, borderValue=0)
        return s, x0, y0, rw, rh, g

    img = np.zeros((H, W, 3), np.uint8)
    for s, x0, y0, rw, rh, g in mapper(_warp_street, sheets):
        for c in ((1,) if col[s] == 0 else (0, 2)):
            sl = img[y0:y0 + rh, x0:x0 + rw, c]
            np.maximum(sl, g, out=sl)
    ds = P.get("ds") or {s: d for s in sheets}
    for a, b, _, _ in edges:
        ma = P["pics"][a][1]
        ov = (ma > 0.5) & (mask_on(ma, P["pics"][b][1], np.linalg.inv(M[a]) @ M[b], ds[a], ds[b]) > 0.5)
        if ov.any():
            c = join.centroid(ov.astype(float))
            da = ds[a]
            cp = (D @ L[a] @ np.array([da * c[0] + (da - 1) / 2, da * c[1] + (da - 1) / 2, 1]))[:2]
            label(img, f"{lab[a]}-{lab[b]}", cp, max(W, H) / 1400, (255, 255, 0), max(2, thick // 2))
    for s in sheets:
        c = (D @ L[s] @ np.append(centres[s], 1))[:2]
        label(img, lab[s], c, max(W, H) / 900, (255, 255, 255), max(3, thick))
    group_names(img, (255, 255, 255))
    save_jpg(out / f"seams-{series}.jpg", img)
    print("two colours: green", [lab[s] for s in sheets if col[s] == 0], "magenta",
          [lab[s] for s in sheets if col[s] == 1], "same-colour seams", [(lab[a], lab[b]) for a, b in same])
    del img
