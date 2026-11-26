"""SPIKE (2026-11-25): street crossings from #76's block outlines, and today's / retired crossings from DataSF.

A scan crossing: every corner of the outlines (turn > 30 deg, both edges >= half a street width, as the tracing
step's bump rule) measures the width of each of its two streets straight across from its kerb (to the next outline,
within 3 street widths); its guess at the crossing's centre is where the two streets' centre lines meet (each kerb
moved out by half its street's width).  A corner that cannot see across both streets makes no guess.  Guesses within
a third of the narrower street's width of each other are one crossing (their mean); its arms are its corners' side
directions grouped.  Groups with 3+ arms are crossings.
"""
import math

import numpy as np
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon, shape

TURN_DEG = 30.0              # datasf.CORNER_ANGLE_DEG
REACH_STREETS = 3.0          # engineering: a street is at most 3 typical widths wide; past it there is no facing block
JOIN_FRAC = 1.0 / 3.0        # guesses of one crossing land within a few px; the next crossing is a block away
ARM_SPREAD_RAD = math.radians(2.0)   # placeholder until Task 3 measures it
ARM_GROUP_SPREADS = 3.0
MIN_ARMS = 3


def _unit(v):
    return v / np.hypot(*v)


def _ring_corners(ring: np.ndarray, min_edge: float):
    pts = ring[:-1]
    n = len(pts)
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        v1, v2 = b - a, c - b
        l1, l2 = float(np.hypot(*v1)), float(np.hypot(*v2))
        if not (l1 and l2) or min(l1, l2) < min_edge:
            continue
        turn = math.degrees(abs(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], v1 @ v2)))
        if turn > TURN_DEG:
            yield b, _unit(a - b), l1, _unit(c - b), l2


def _width_across(poly: Polygon, at: np.ndarray, d: np.ndarray, along: float, others: STRtree, geoms, own: int,
                  reach: float):
    """The street's width straight across from the kerb running from `at` along `d`, measured `along` px from the
    corner, outward from `poly`; (width, outward normal) or (None, None)."""
    p = at + d * along
    n = np.array([-d[1], d[0]])
    if poly.contains(Point(*(p + n * 0.5))):
        n = -n
    ray = LineString([tuple(p + n * 0.01), tuple(p + n * reach)])
    best = None
    # the corner's own outline counts too: #76 joins blocks where its read breaks a street, so the block across a
    # street can be the same outline (only the touch at the start is not a facing block)
    for j in others.query(ray):
        hit = ray.intersection(geoms[j].boundary)
        if hit.is_empty:
            continue
        pts = [hit] if hit.geom_type == "Point" else [g for g in getattr(hit, "geoms", []) if g.geom_type == "Point"]
        for q in pts:
            dist = math.dist((q.x, q.y), tuple(p))
            if dist <= 1.0:
                continue
            best = dist if best is None or dist < best else best
    return (best, n) if best is not None else (None, None)


def _group_arms(dirs: np.ndarray, tol: float) -> np.ndarray:
    """Circular single-link groups of directions within tol; each group's circular mean."""
    a = np.sort(np.mod(dirs, 2 * math.pi))
    gaps = np.diff(np.r_[a, a[0] + 2 * math.pi])
    if (gaps > tol).sum() == 0:
        return np.array([math.atan2(np.sin(a).mean(), np.cos(a).mean())])
    start = int(np.argmax(gaps > tol)) + 1          # a group starts after the first big gap
    a = np.roll(a, -start)
    out, cur = [], [a[0]]
    for x, prev in zip(a[1:], a[:-1]):
        if np.mod(x - prev, 2 * math.pi) > tol:
            out.append(cur)
            cur = []
        cur.append(x)
    out.append(cur)
    return np.array([math.atan2(np.sin(g).mean(), np.cos(g).mean()) for g in out])


def crossings_from_polys(polys: list[Polygon], street_px: float, arm_spread: float = ARM_SPREAD_RAD,
                         debug: list | None = None) -> dict:
    geoms = [p for p in polys if isinstance(p, Polygon) and not p.is_empty]
    tree = STRtree(geoms)
    reach = REACH_STREETS * street_px
    min_edge = 0.5 * street_px
    guesses, widths, sides = [], [], []
    for k, poly in enumerate(geoms):
        ring = np.asarray(poly.simplify(1.0).exterior.coords, float)
        for b, d1, l1, d2, l2 in _ring_corners(ring, min_edge):
            w1, n1 = _width_across(poly, b, d1, min(l1 / 2, street_px), tree, geoms, k, reach)
            w2, n2 = _width_across(poly, b, d2, min(l2 / 2, street_px), tree, geoms, k, reach)
            if debug is not None:
                debug.append({"corner": b.copy(), "w1": w1, "w2": w2, "d1": d1, "d2": d2})
            if w1 is None or w2 is None:
                continue
            A = np.array([n1, n2])
            if abs(np.linalg.det(A)) < 1e-6:
                continue
            c = np.linalg.solve(A, [n1 @ b + w1 / 2, n2 @ b + w2 / 2])
            if math.dist(c, b) > reach:
                continue
            guesses.append(c), widths.append(min(w1, w2)), sides.append((math.atan2(*d1[::-1]), math.atan2(*d2[::-1])))
    if not guesses:
        return {"xy": np.zeros((0, 2)), "arms": [], "n_corners": np.zeros(0, int), "street_px": street_px}
    g, w, s = np.array(guesses), np.array(widths), np.array(sides)
    # one crossing = guesses linked within a third of the narrower street (union-find over close pairs)
    parent = list(range(len(g)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(g).query_pairs(JOIN_FRAC * w.max()):
        if math.dist(g[i], g[j]) <= JOIN_FRAC * min(w[i], w[j]):
            parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(g)):
        groups.setdefault(root(i), []).append(i)
    xy, arms, nc = [], [], []
    for idx in groups.values():
        a = _group_arms(s[idx].ravel(), ARM_GROUP_SPREADS * arm_spread)
        if len(a) >= MIN_ARMS:
            xy.append(g[idx].mean(0)), arms.append(a), nc.append(len(idx))
    return {"xy": np.array(xy).reshape(-1, 2), "arms": arms, "n_corners": np.array(nc, int), "street_px": street_px}


def scan_crossings(blocks_file: dict, arm_spread: float = ARM_SPREAD_RAD, debug: list | None = None) -> dict:
    """The crossings of a blocks file's outlines (page px), in page px with y UP (y flipped)."""
    from shapely.affinity import scale

    from sfzmaps import linework
    polys = [shape(f["geometry"]) for f in blocks_file["features"]]
    street_px, _ = linework.estimate_street_px(polys)
    polys = [scale(p, 1, -1, origin=(0, 0)) for p in polys]
    return crossings_from_polys(polys, street_px, arm_spread, debug)


# ---------------------------------------------------------------- today's and retired crossings (DataSF streets)

ARM_LEN_FT = 50.0            # an arm's direction is taken over the segment's first 50 ft
DUP_FT = 5.0                 # an inactive segment within 5 ft of an active street ...
DUP_SHARE = 0.9              # ... along 90%+ of its length is bookkeeping, not a removed street


def _arm_dir(line: LineString, at_start: bool) -> float:
    L = line.length
    if L == 0:
        return float("nan")
    p0 = line.interpolate(0.0 if at_start else L)
    p1 = line.interpolate(min(ARM_LEN_FT, L) if at_start else max(L - ARM_LEN_FT, 0.0))
    return math.atan2(p1.y - p0.y, p1.x - p0.x)


def _nodes(lines: list[LineString], kind: np.ndarray):
    """Segment ends clustered within datasf.NODE_CLUSTER_FT: node xy, and per node its (direction, active) arms."""
    from sfzmaps.sources import datasf
    ends, arms = [], []
    for i, ln in enumerate(lines):
        c = ln.coords
        ends += [c[0][:2], c[-1][:2]]
        arms += [(_arm_dir(ln, True), kind[i]), (_arm_dir(ln, False), kind[i])]
    ends = np.asarray(ends, float)
    parent = list(range(len(ends)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(ends).query_pairs(datasf.NODE_CLUSTER_FT):
        parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(ends)):
        groups.setdefault(root(i), []).append(i)
    return [(ends[idx].mean(0), [arms[i] for i in idx]) for idx in groups.values()]


def reference_crossings(streets, arm_spread: float = ARM_SPREAD_RAD) -> dict:
    """Today's crossings (active segments, 3+ arms) and retired ones (a node with an inactive arm, all its arms,
    3+ arms, kept where its arms differ from today's crossing there).  Inactive segments lying on an active street
    are dropped first."""
    from shapely.ops import unary_union
    act = (streets["active"].astype(str).str.lower() == "true").to_numpy()
    lines = [g if g.geom_type == "LineString" else max(g.geoms, key=lambda x: x.length) for g in streets.geometry]
    active_union = unary_union([ln for ln, a in zip(lines, act) if a]).buffer(DUP_FT)
    keep = [bool(a) or (ln.difference(active_union).length / max(ln.length, 1e-9) >= 1 - DUP_SHARE)
            for ln, a in zip(lines, act)]
    dropped = int(sum(1 for a, k in zip(act, keep) if not a and not k))
    kind = np.array([bool(a) for a, k in zip(act, keep) if k])
    lines = [ln for ln, k in zip(lines, keep) if k]
    tol = ARM_GROUP_SPREADS * arm_spread
    xy, arms, status = [], [], []
    for p, a in _nodes(lines, kind):
        dirs = np.array([d for d, _ in a if np.isfinite(d)])
        live = np.array([d for d, k in a if k and np.isfinite(d)])
        t_arms = _group_arms(live, tol) if len(live) else np.zeros(0)
        if len(t_arms) >= MIN_ARMS:
            xy.append(p), arms.append(t_arms), status.append("today")
        if any(not k for _, k in a) and len(dirs):
            all_arms = _group_arms(dirs, tol)
            if len(all_arms) >= MIN_ARMS and len(all_arms) != len(t_arms):
                xy.append(p), arms.append(all_arms), status.append("retired")
    return {"xy": np.array(xy).reshape(-1, 2), "arms": arms, "status": np.array(status),
            "inactive_dropped": dropped, "inactive_kept": int((~kind).sum()),
            "retired_lines": [ln for ln, k in zip(lines, kind) if not k]}
