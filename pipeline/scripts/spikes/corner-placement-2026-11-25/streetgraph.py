"""SPIKE (2026-11-26): street crossings read straight off #76's street marking (approach A).

  1. Street = #76's street chance over one half (its own even-odds point), inside the frame cut.
  2. Holes in the street area: small ones are lettering or specks inside a street, large ones are blocks.  The split
     is measured per sheet (Otsu on log hole area); small holes are filled.
  3. Thinned to one-pixel centre lines (skimage), turned into a network (skan).  At every centre-line pixel the
     street's half width is its distance to the street's edge (distance transform).
  4. A dead end shorter than its street's width there is a bump: removed, repeated until none is left.
  5. Meeting points joined by a piece of centre line shorter than the street's width there are one crossing.
  6. A crossing's arms are the centre lines leaving it; each arm's direction is read where it is one street width
     beyond the crossing.  3+ arms is a crossing.

Output xy in page px with y UP (as crossings.scan_crossings), arms (radians), width_px (street width there).

  uv run --with skan==0.12.2 python scripts/spikes/corner-placement-2026-11-25/streetgraph.py look \
      1921/20180102100525362 2300 1550 3200 2250
"""
import json
import math
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

PIPE = Path(__file__).resolve().parents[3]
RUN = PIPE / "data" / "find" / "runs" / "all-pieces"
OUT = PIPE / "data" / "place" / "corner-spike"
MIN_ARMS = 3


def street_mask(series: str, sheet: str) -> tuple[np.ndarray, dict]:
    from skimage.filters import threshold_otsu

    from sfzmaps.find import read, wholesheet
    p = read.load(wholesheet.paths(RUN, (series, sheet))[0])[0]
    street = p > 0.5
    # holes: connected non-street pieces not touching the page's border
    lab, n = ndimage.label(~street)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    area = ndimage.sum_labels(np.ones_like(lab, np.int32), lab, index=np.arange(1, n + 1))
    hole = np.ones(n, bool)
    hole[border[border > 0] - 1] = False
    la = np.log(area[hole])
    split = float(threshold_otsu(la)) if hole.sum() > 2 else -np.inf
    small = np.zeros(n + 1, bool)
    small[1:][hole] = la < split
    filled = street | small[lab]
    info = {"holes": int(hole.sum()), "hole_split_px": float(math.exp(split)) if np.isfinite(split) else None,
            "holes_filled": int(small.sum())}
    return filled, info


def _summary(skel):
    import skan
    df = skan.summarize(skel)
    df.columns = [c.replace("-", "_") for c in df.columns]
    return df


def street_crossings(series: str, sheet: str) -> dict:
    import skan
    from skimage.morphology import skeletonize
    t0 = time.monotonic()
    street, info = street_mask(series, sheet)
    half = cv2.distanceTransform(street.astype(np.uint8), cv2.DIST_L2, 5)
    sk = skeletonize(street)
    # 4. bumps: dead ends shorter than the street's width at their junction end
    pruned, rounds = 0, 0
    while True:
        rounds += 1
        g = skan.Skeleton(sk)
        df = _summary(g)
        cut = 0
        for i, r in df[df.branch_type == 1].iterrows():
            path = g.path_coordinates(i).astype(int)
            w = 2 * max(half[path[0][0], path[0][1]], half[path[-1][0], path[-1][1]])
            if r.branch_distance < w:
                # keep the junction end pixel
                deg_src = (df.node_id_src == r.node_id_src).sum() + (df.node_id_dst == r.node_id_src).sum()
                keep_first = deg_src > 1
                inner = path[1:] if keep_first else path[:-1]
                sk[inner[:, 0], inner[:, 1]] = False
                cut += 1
        pruned += cut
        if cut == 0 or rounds >= 20:          # engineering: a stop for a run that would not settle (logged)
            break
        sk = skeletonize(sk)
    g = skan.Skeleton(sk)
    df = _summary(g)
    coords = g.coordinates.astype(float)                    # node / pixel coordinates (row, col)
    deg = g.degrees
    # junction nodes: skan node ids with degree >= 3
    junction = {int(n) for n in np.r_[df.node_id_src, df.node_id_dst] if deg[int(n)] >= 3}
    parent = {n: n for n in junction}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    # 5. meeting points joined by a piece shorter than the street's width there are one crossing
    for i, r in df[df.branch_type == 2].iterrows():
        a, b = int(r.node_id_src), int(r.node_id_dst)
        if a in junction and b in junction:
            w = 2 * max(half[tuple(coords[a].astype(int))], half[tuple(coords[b].astype(int))])
            if r.branch_distance < w:
                parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for n in junction:
        groups.setdefault(root(n), []).append(n)
    xy, arms, widths, reaches = [], [], [], []
    crossing_of: dict[int, int] = {}
    src, dst = df.node_id_src.to_numpy().astype(int), df.node_id_dst.to_numpy().astype(int)
    for members in groups.values():
        ms = set(members)
        c = coords[members].mean(0)
        w = 2 * max(half[tuple(coords[m].astype(int))] for m in members)
        reach = max(np.hypot(*(coords[m] - c)) for m in members) + w
        dirs = []
        for i in np.flatnonzero(np.isin(src, members) | np.isin(dst, members)):
            if src[i] in ms and dst[i] in ms:
                continue                                     # inside the crossing
            path = g.path_coordinates(i)
            if src[i] not in ms:
                path = path[::-1]
            d = np.hypot(*(path - c).T)
            k = int(np.argmax(d >= reach)) if (d >= reach).any() else len(path) - 1
            v = path[k] - c
            dirs.append(math.atan2(-v[0], v[1]))             # (row, col) -> angle with y up
        if len(dirs) >= MIN_ARMS:
            for mm in members:
                crossing_of[mm] = len(xy)
            xy.append((c[1], -c[0])), arms.append(np.array(dirs)), widths.append(w), reaches.append(reach)
    # streets between two crossings: centre-line pieces whose two ends lie in different crossings (page px, x, y down)
    edges = []
    for i in range(len(df)):
        a, b = crossing_of.get(int(src[i])), crossing_of.get(int(dst[i]))
        if a is not None and b is not None and a != b:
            pc = g.path_coordinates(i)
            edges.append((a, b, np.c_[pc[:, 1], pc[:, 0]].astype(np.float32)))
    info.update(pruned=pruned, prune_rounds=rounds, junction_points=len(junction), crossings=len(xy),
                streets=len(edges), seconds=round(time.monotonic() - t0, 1))
    return {"xy": np.array(xy).reshape(-1, 2), "arms": arms, "width_px": np.array(widths),
            "reach_px": np.array(reaches), "edges": edges, "info": info,
            "skeleton": sk, "street": street}


def look(sid, x0, y0, x1, y1):
    """One crop: street area (blue tint), centre lines (orange, 2 px), crossings (magenta rings, arms as white
    ticks), today's crossings (cyan X, placed by today's placement); and whole-sheet counts against today's."""
    from sfzmaps.transform import SheetTransform
    series, sheet = sid.split("/")
    r = street_crossings(series, sheet)
    page = cv2.imread(str(PIPE / "data" / "work" / series / sheet / "page.png"), cv2.IMREAD_GRAYSCALE)
    k = 3
    crop = cv2.cvtColor(page[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR).astype(np.float32)
    st = r["street"][y0:y1, x0:x1, None].astype(np.float32)
    crop = crop * (1 - 0.45 * st) + np.array([255, 160, 60], np.float32) * 0.45 * st
    img = cv2.resize(crop.clip(0, 255).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(r["skeleton"][y0:y1, x0:x1])
    for yy, xx in zip(ys, xs):
        cv2.rectangle(img, (xx * k, yy * k), (xx * k + 2, yy * k + 2), (0, 140, 255), -1)
    P = lambda x, y: (int((x - x0) * k), int((y - y0) * k))
    for (x, yu), a, w in zip(r["xy"], r["arms"], r["width_px"]):
        y = -yu
        if x0 <= x < x1 and y0 <= y < y1:
            cv2.circle(img, P(x, y), 16, (255, 0, 255), 5, cv2.LINE_AA)
            for t in a:
                e = (x + 1.2 * w * math.cos(t), y - 1.2 * w * math.sin(t))
                cv2.line(img, P(x, y), P(*e), (255, 255, 255), 4, cv2.LINE_AA)
    with open(OUT / "reference.pkl", "rb") as fh:
        ref = pickle.load(fh)
    tm = ref["status"] == "today"
    wdir = PIPE / "data" / "warp" / series / sheet
    T = SheetTransform.from_json(json.loads((wdir / "transform.json").read_text()), wdir)
    tp = T.to_pixel(ref["xy"][tm])
    t_arms = np.array([len(a) for a, m in zip(ref["arms"], tm) if m])
    for p in tp:
        if x0 <= p[0] < x1 and y0 <= p[1] < y1:
            cv2.drawMarker(img, P(*p), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 30, 5)
    out = OUT / "look" / f"streets__{series}__{sheet}__{x0}_{y0}.png"
    cv2.imwrite(str(out), img)
    # whole sheet, printed ground only (a today crossing on street area or within one street width of it)
    inside = (tp[:, 0] >= 0) & (tp[:, 1] >= 0) & (tp[:, 0] < page.shape[1]) & (tp[:, 1] < page.shape[0])
    tp, t_arms = tp[inside], t_arms[inside]
    near_street = cv2.dilate(r["street"].astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    on = near_street[tp[:, 1].astype(int), tp[:, 0].astype(int)]
    tp, t_arms = tp[on], t_arms[on]
    from scipy.spatial import cKDTree
    pix = r["xy"] * [1, -1]
    ft_per_px = float(np.hypot(*(T.to_world(np.array([[1000.0, 1000.0], [1001.0, 1000.0]]))[1]
                                 - T.to_world(np.array([[1000.0, 1000.0]]))[0])))
    d, _ = cKDTree(pix).query(tp) if len(pix) else (np.full(len(tp), np.inf), None)
    found = d * ft_per_px <= 32.0                      # counting only (as look.py)
    by = {n: f"{int(found[t_arms == n].sum())}/{int((t_arms == n).sum())}" for n in (3, 4, 5, 6)}
    n_arms = {n: int(sum(len(a) == n for a in r["arms"])) for n in range(3, 9)}
    print(f"{sid}: {r['info']}; found crossings by arms {n_arms}; today's crossings near street area "
          f"{len(tp)}, a found crossing within 32 ft: {int(found.sum())} ({found.mean():.0%}); by today's arm count "
          f"{by}; picture {out}")


if __name__ == "__main__":
    if sys.argv[1] == "look":
        look(sys.argv[2], *map(int, sys.argv[3:7]))
