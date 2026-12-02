"""A sheet's street crossings, read straight off the finder's street chance (approach A of issue #69).

  1. Street = the finder's street chance over one half (its own even-odds point), inside the frame cut (the read is
     0 off it).
  2. Holes in the street area: small ones are lettering or specks inside a street, large ones are blocks. The split
     is measured per sheet (Otsu on log hole area); small holes are filled (`street_mask`).
  3. Thinned to one-px centre lines (skimage), turned into a network (`skeleton_graph`, skan 0.12.2's step rewritten
     on numpy, scipy.ndimage and skimage). At every centre-line px the street's half width is its distance to the
     street's edge (distance transform).
  4. A dead end shorter than its street's width there is a bump: removed, repeated until none is left.
  5. Meeting points joined by a piece of centre line shorter than the street's width there are one crossing.
  6. A crossing's arms are the centre lines leaving it; each arm's direction is read where it is one street width
     beyond the crossing. MIN_ARMS or more arms is a crossing (`street_crossings`).

The crossings come out in the spike's order: ties are indexed by position, and the rough start and the match break
ties by order, so `skeleton_graph` reproduces skan's node ids and branch order exactly and `street_crossings` builds
its junction set and groups in the spike's Python order.

Stage `streets-<series>` (`streets_series`, `sfzmaps place streets`): every sheet of `series_sheets` (the `map` pages of `map_type`
`zoning`) read by the
finder's recorded run (RUN) in one exclusive GPU turn, then its crossings on the CPU, written to
`data/streets/<series>/<sheet>.npz` with what they were made from (`place.crossings`). This module imports only the
crossings' file format and the finder, never the stitch or the warp.
"""
import csv
import hashlib
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

from sfzmaps import config
from sfzmaps.find import pages, read, wholesheet
from sfzmaps.frame import data as frame_data
from sfzmaps.place import crossings
from sfzmaps.place.crossings import Crossings

log = logging.getLogger(__name__)

RUN = "all-pieces"    # the finder's recorded run (data/find/runs/all-pieces/model.pt, stage find-model)
MIN_ARMS = 3          # measure-definition: (the spike's) a meeting of three or more streets is a crossing
PRUNE_ROUNDS = 20     # engineering: (the spike's stop) a bump-pruning run still cutting in this round is refused
                      # (the 15 measured sheets settle in 3-4 rounds, data/place/stitch-pipeline/checks/streets_rewrite.json)

# the 8 neighbours of a px as (row, col) steps, in raster order: since node ids are the skeleton px in raster order,
# a px's neighbours in this order are in ascending id order, the order skan's sorted graph rows list them in
_STEPS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
# the length of each step as skan measures it, sqrt(dr^2 + dc^2) (nputil._raveled_offsets_and_distances)
_STEP_LEN = np.array([math.sqrt(dr * dr + dc * dc) for dr, dc in _STEPS])
# slot k's opposite (the step back) is slot 7 - k in this order
_BACK = 7 - np.arange(8)


def read_chance(series: str, sheet: str, run_folder: Path) -> np.ndarray:
    """The finder's street chance of the sheet (float32 (h, w), 0 off the frame cut), from its stored whole-sheet read
    under `run_folder` (`find.wholesheet.paths`)."""
    return read.load(wholesheet.paths(run_folder, (series, sheet))[0])[0]


def street_mask(p_street: np.ndarray) -> tuple[np.ndarray, dict]:
    """The street area: `p_street` over one half, with its small holes (lettering, specks) filled. A hole is a
    connected non-street piece not touching the page's border; small and large (blocks) are split at the page's own
    Otsu point of log hole area. Info: `holes`, `hole_split_px` (the split, px area; None with two holes or fewer,
    when nothing is filled) and `holes_filled`."""
    street = p_street > 0.5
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


@dataclass
class Branch:
    """One piece of centre line between two nodes, as a row of skan's `summarize`: `src` and `dst` node ids, `kind`
    (0 end-end, 1 junction-end, 2 junction-junction, 3 cycle), `distance` (np.float64, skan's `branch_distance`) and
    `path` (k, 2) int (row, col), src to dst."""
    src: int
    dst: int
    kind: int
    distance: float
    path: np.ndarray


@dataclass
class SkeletonGraph:
    """skan's `Skeleton` of a one-px skeleton: `coordinates` (m, 2) float (row, col) of node i (the i-th skeleton px
    in raster order, as skan's float coordinates), `degrees` (m,) each node's degree in the pixel graph, `branches` in skan's order."""
    coordinates: np.ndarray
    degrees: np.ndarray
    branches: list[Branch]


def _kept_junction_edges(nb: np.ndarray, deg0: np.ndarray) -> np.ndarray:
    """(m, 8) bool: the pixel graph's edges `nb` less those skan's `_mst_junctions` drops. Among px of degree 3 or
    more (`deg0`), only the edges of a minimum spanning tree are kept: scipy's Kruskal over those edges in the order
    of a stable sort of the sorted CSR graph's weights, i.e. by (length, lower id, higher id), each edge kept when it
    joins two trees (which edges are kept depends only on that order, not on how the union-find is balanced)."""
    keep = nb >= 0
    junction = deg0 >= 3
    rows_k = []
    for k in range(4, 8):                                   # the forward steps: the neighbour's id is the higher
        a = np.flatnonzero(junction & (nb[:, k] >= 0))
        a = a[junction[nb[a, k]]]
        rows_k.append((a, np.full(len(a), k)))
    a = np.concatenate([r[0] for r in rows_k])
    k = np.concatenate([r[1] for r in rows_k])
    if not len(a):
        return keep
    b = nb[a, k]
    order = np.lexsort((b, a, _STEP_LEN[k]))
    parent: dict[int, int] = {}

    def root(x: int) -> int:
        while (p := parent.get(x, x)) != x:
            parent[x] = parent.get(p, p)                    # path halving
            x = parent[x]
        return x

    for e in order.tolist():
        ra, rb = root(int(a[e])), root(int(b[e]))
        if ra == rb:                                        # a cycle among junction px: not in the tree
            keep[a[e], k[e]] = False
            keep[b[e], _BACK[k[e]]] = False
        else:
            parent[ra] = rb
    return keep


def skeleton_graph(skel: np.ndarray) -> SkeletonGraph:
    """skan 0.12.2's `Skeleton(skel)` and `summarize` of it, exactly, on numpy, scipy.ndimage and skimage only.

    The skan behaviours reproduced (skan/csr.py, read 2026-11-29):
      - nodes: every nonzero px of `skel`, numbered in raster (C) order (`pixel_graph`: `np.flatnonzero(mask)`);
        `coordinates` their (row, col) (`np.unravel_index`, transposed);
      - the pixel graph: 8-connected (connectivity = ndim), an edge's length 1 straight and sqrt(2) diagonal;
      - `_mst_junctions`: among px with 3 or more neighbours, edges not in scipy's minimum spanning tree of the
        junction px are dropped (`_kept_junction_edges`); `degrees` are counted after that;
      - `_build_skeleton_path_graph`: first, for each node of degree 1 or 3+ in id order and each of its neighbours
        in ascending id order (the CSR rows are sorted), a path walked from it through degree-2 nodes to the next
        node of another degree, unless that first edge was already walked (from the path's other end); then each
        isolated cycle (degree-2 nodes only), walked from its lowest id towards that node's lower-id neighbour and
        back to it; isolated px (degree 0) give no path;
      - `summarize`: `node_id_src`/`dst` a path's first and last node, `branch_distance` the sum of its steps'
        lengths added one by one from the src end (`_path_distance`), `branch_type` 2 by default, 1 when either end
        has degree 1, 0 when both do, 3 when src is dst; `path_coordinates` the path's nodes' coordinates, src to dst.
    The paths of the first kind are found together: each step from a node to a degree-2 neighbour continues to that
    neighbour's other neighbour, so the walks are chains of steps, followed by pointer doubling.
    """
    sk = np.asarray(skel).astype(bool)
    h, w = sk.shape
    rows, cols = np.nonzero(sk)
    m = len(rows)
    coords = np.stack([rows, cols], axis=1).astype(np.int64)
    ids = np.full((h + 2, w + 2), -1, np.int64)
    ids[1:-1, 1:-1][sk] = np.arange(m)
    nb = np.stack([ids[1 + dr + rows, 1 + dc + cols] for dr, dc in _STEPS], axis=1).reshape(m, 8)
    deg0 = (nb >= 0).sum(axis=1)
    keep = _kept_junction_edges(nb, deg0)
    nb = np.where(keep, nb, -1)
    deg = keep.sum(axis=1)

    # steps (half edges) in (node, neighbour id) order, the order the walk tries them
    step_of = np.full((m, 8), -1, np.int64)
    n_steps = int(keep.sum())
    step_of[keep] = np.arange(n_steps)
    tail, slot = np.nonzero(keep)
    head = nb[tail, slot]
    # a step into a degree-2 node continues to that node's other neighbour
    two = deg == 2
    s1 = np.argmax(keep, axis=1)                                   # a node's first and last neighbour slot
    s2 = 7 - np.argmax(keep[:, ::-1], axis=1)
    nxt = np.full(n_steps, -1, np.int64)
    go = two[head]
    hv = head[go]
    other = np.where(nb[hv, s1[hv]] != tail[go], s1[hv], s2[hv])
    nxt[go] = step_of[hv, other]
    # pointer doubling: `last` the chain's final step (its head not of degree 2), `left` the steps to it
    me = np.arange(n_steps)
    last = np.where(nxt >= 0, nxt, me)
    left = (nxt >= 0).astype(np.int64)
    for _ in range(max(1, int(n_steps).bit_length() + 1)):
        left = left + left[last]
        last = last[last]
    ends = nxt[last] < 0                                           # False only on isolated cycles

    # the walks from nodes of degree 1 or 3+: a walk's first step is skipped when its reverse ends the walk from the
    # other end and that walk was tried first
    first = np.flatnonzero(~two[tail])
    back_of_last = step_of[head[last[first]], _BACK[slot[last[first]]]]
    first = first[first < back_of_last]
    n_paths = len(first)
    path_of_last = np.full(n_steps, -1, np.int64)
    path_of_last[last[first]] = np.arange(n_paths)
    n_edges = left[first] + 1                                      # steps per path
    edge_off = np.concatenate([[0], np.cumsum(n_edges)])
    on = np.flatnonzero(ends)
    on = on[path_of_last[last[on]] >= 0]
    pid = path_of_last[last[on]]
    pos = left[first[pid]] - left[on]                              # a step's place along its path, 0 first
    edge_step = np.empty(int(edge_off[-1]), np.int64)
    edge_step[edge_off[pid] + pos] = on
    # each path's length, its steps added one by one from the src end, as skan's _path_distance adds them
    lengths = _STEP_LEN[slot[edge_step]]
    dist = np.zeros(n_paths)
    by_len = np.argsort(-n_edges, kind="stable")
    sorted_len = n_edges[by_len]
    for j in range(int(sorted_len[0]) if n_paths else 0):
        live = by_len[:int(np.searchsorted(-sorted_len, -j, side="left"))]
        dist[live] += lengths[edge_off[live] + j]

    branches = []
    for i in range(n_paths):
        steps = edge_step[edge_off[i]:edge_off[i + 1]]
        nodes = np.concatenate([[tail[steps[0]]], head[steps]])
        branches.append((int(nodes[0]), int(nodes[-1]), np.float64(dist[i]), nodes))
    # isolated cycles: walked node by node (rare), from each one's lowest id
    seen = np.zeros(n_steps, bool)
    for start in np.unique(tail[~ends]).tolist():
        e = int(step_of[start, s1[start]])
        if seen[e]:
            continue
        nodes, d = [start], np.float64(0.0)
        while True:
            seen[e] = True
            seen[step_of[head[e], _BACK[slot[e]]]] = True
            d += _STEP_LEN[slot[e]]
            nodes.append(int(head[e]))
            if head[e] == start:
                break
            e = int(nxt[e])
        branches.append((start, start, d, np.array(nodes, np.int64)))

    out = []
    for src, dst, d, nodes in branches:
        kind = 2
        if deg[src] == 1 or deg[dst] == 1:
            kind = 1
        if deg[src] == 1 and deg[dst] == 1:
            kind = 0
        if src == dst:
            kind = 3
        out.append(Branch(src=src, dst=dst, kind=kind, distance=d, path=coords[nodes]))
    return SkeletonGraph(coordinates=coords.astype(float), degrees=deg, branches=out)


def street_crossings(street: np.ndarray) -> tuple[Crossings, dict]:
    """The crossings of a street area (`street_mask`'s), steps 3-6 of the module. Info: `pruned` (bumps removed),
    `prune_rounds`, `junction_points` (centre-line px where three or more pieces meet), `crossings`, `streets`
    (centre-line pieces whose two ends lie in different crossings)."""
    half = cv2.distanceTransform(street.astype(np.uint8), cv2.DIST_L2, 5)
    sk = skeletonize(street)
    # 4. bumps: dead ends shorter than the street's width at their junction end
    pruned, rounds = 0, 0
    while True:
        rounds += 1
        g = skeleton_graph(sk)
        src = np.array([b.src for b in g.branches], int)
        dst = np.array([b.dst for b in g.branches], int)
        touching = (np.bincount(src, minlength=len(g.degrees)) + np.bincount(dst, minlength=len(g.degrees))
                    if len(g.branches) else np.zeros(len(g.degrees), int))
        cut = 0
        for r in g.branches:
            if r.kind != 1:
                continue
            path = r.path
            w = 2 * max(half[path[0][0], path[0][1]], half[path[-1][0], path[-1][1]])
            if r.distance < w:
                # keep the junction end pixel
                keep_first = touching[r.src] > 1
                inner = path[1:] if keep_first else path[:-1]
                sk[inner[:, 0], inner[:, 1]] = False
                cut += 1
        pruned += cut
        if cut == 0:
            break
        if rounds >= PRUNE_ROUNDS:
            raise RuntimeError(f"street_crossings: bump pruning still cut {cut} bumps in round {rounds} "
                               f"(PRUNE_ROUNDS = {PRUNE_ROUNDS}, the engineering stop; the measured sheets settle in "
                               "3-4 rounds): the centre lines are not settled, so no crossings are read")
        sk = skeletonize(sk)
    g = skeleton_graph(sk)
    coords = g.coordinates.astype(float)                    # node / pixel coordinates (row, col)
    deg = g.degrees
    src = np.array([b.src for b in g.branches], int)
    dst = np.array([b.dst for b in g.branches], int)
    # junction nodes: node ids with degree >= 3 (a set: its order is the spike's, and the crossings' order with it)
    junction = {int(n) for n in np.r_[src, dst] if deg[int(n)] >= 3}
    parent = {n: n for n in junction}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n
    # 5. meeting points joined by a piece shorter than the street's width there are one crossing
    for r in g.branches:
        if r.kind != 2:
            continue
        a, b = r.src, r.dst
        if a in junction and b in junction:
            w = 2 * max(half[tuple(coords[a].astype(int))], half[tuple(coords[b].astype(int))])
            if r.distance < w:
                parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for n in junction:
        groups.setdefault(root(n), []).append(n)
    xy, arms, widths, reaches = [], [], [], []
    crossing_of: dict[int, int] = {}
    for members in groups.values():
        ms = set(members)
        c = coords[members].mean(0)
        w = 2 * max(half[tuple(coords[m].astype(int))] for m in members)
        reach = max(np.hypot(*(coords[m] - c)) for m in members) + w
        dirs = []
        for i in np.flatnonzero(np.isin(src, members) | np.isin(dst, members)):
            if src[i] in ms and dst[i] in ms:
                continue                                     # inside the crossing
            path = g.branches[i].path
            if src[i] not in ms:
                path = path[::-1]
            d = np.hypot(*(path - c).T)
            k = int(np.argmax(d >= reach)) if (d >= reach).any() else len(path) - 1
            v = path[k] - c
            dirs.append(math.atan2(-v[0], v[1]))             # (row, col) -> angle with y up
        if len(dirs) >= MIN_ARMS:
            for mm in members:
                crossing_of[mm] = len(xy)
            xy.append((c[1], c[0])), arms.append(np.array(dirs)), widths.append(w), reaches.append(reach)
    # streets between two crossings: centre-line pieces whose two ends lie in different crossings
    n_streets = 0
    for i in range(len(g.branches)):
        a, b = crossing_of.get(int(src[i])), crossing_of.get(int(dst[i]))
        if a is not None and b is not None and a != b:
            n_streets += 1
    info = {"pruned": pruned, "prune_rounds": rounds, "junction_points": len(junction), "crossings": len(xy),
            "streets": n_streets}
    return Crossings(xy=np.array(xy, np.float64).reshape(-1, 2), arms=arms,
                     width_px=np.array(widths, np.float64), reach_px=np.array(reaches, np.float64), skeleton=sk), info


# ---------------------------------------------------------------- the stage: streets-<series>

# definition: what a `map` page of inputs/page_kinds.csv shows (its `map_type` column, filled by hand); only `zoning`
# pages are read and placed
MAP_TYPES = ("zoning", "height", "special_use", "sign", "other")


def series_sheets(series: str) -> list[str]:
    """The series' sheets the placement works on: its `map` pages in inputs/page_kinds.csv whose `map_type` is
    `zoning`, less its duplicate scans (inputs/<series>/duplicate_scans.csv, left out: a duplicate is never read or
    placed), sorted.  Pages of another type (height, special use, sign districts, other) are not read and not placed.
    `ValueError`, naming the series and the page, when a `map` page's `map_type` is blank or not one of MAP_TYPES;
    `ValueError` when the series has no zoning page.  The same list for the streets stage and the placement
    (`place.stage`)."""
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        maps = {r["sheet"]: (r.get("map_type") or "").strip() for r in csv.DictReader(f)
                if r["series"] == series and r["kind"] == "map"}
    unknown = sorted(s for s, t in maps.items() if t not in MAP_TYPES)
    if unknown:
        raise ValueError(f"{series}: map page(s) {', '.join(unknown)} have a blank or unknown `map_type` in "
                         f"inputs/page_kinds.csv (one of {', '.join(MAP_TYPES)}); nothing read or placed")
    dup = pages.duplicate_scans(series)
    sheets = sorted(s for s, t in maps.items() if t == "zoning" and s not in dup)
    if not sheets:
        raise ValueError(f"{series}: no zoning map page (`map_type` in inputs/page_kinds.csv, less its duplicate "
                         "scans); nothing read or placed")
    return sheets


def sha256(path: Path) -> str:
    """the file's sha256 (hex)"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def frame_cut_path(series: str, sheet: str) -> Path:
    """the sheet's frame cut, `data/frame/<series>/<sheet>/outside.png` (where the finder reads it)"""
    return frame_data.OUT / series / sheet / pages.CUT


def _network(model_path: Path):
    """the finder's network with the run's kept weights (made on the CPU; `read.read_page` moves it)"""
    import torch

    from sfzmaps.find import counts
    from sfzmaps.find.device import settle_torch
    saved = torch.load(model_path, map_location="cpu")
    settle_torch()
    return counts.network(saved["state_dict"])


def streets_series(series: str, root: Path = config.DATA_DIR, device: str | None = None) -> dict[str, int]:
    """Stage `streets-<series>`: every sheet of `series_sheets` read whole by the finder's run RUN
    (`root`/find/runs/RUN/model.pt; the reads written to `root`/find/runs/RUN/sheets/<series>/, all in one exclusive
    GPU turn), then each sheet's crossings on the CPU (`street_mask`, `street_crossings`), written to
    `root`/streets/<series>/<sheet>.npz with a sidecar naming what they were made from (`run`, `model_sha256`, the
    frame cut's `frame_cut_sha256`, the read's `read_sha256`) and their counts. Files of sheets no longer listed are
    removed from `root`/streets/<series>/ and from the run's sheets/<series>/. Refused (ValueError, one line per
    sheet, before anything is read): no map sheet, a sheet `wholesheet.check` refuses (no page image, no frame cut), no model. `device`: "cpu" or "mps"
    (default: mps where there is one). Returns sheet -> its number of crossings."""
    from sfzmaps import gpu
    from sfzmaps.find.device import default_device
    sheets = series_sheets(series)
    run_folder = Path(root) / "find" / "runs" / RUN
    model_path = run_folder / "model.pt"
    refused = [why for why in (wholesheet.check((series, s)) for s in sheets) if why]
    if not model_path.is_file():
        refused.append(f"{model_path}: no model (the finder's recorded run): pull the shipped data (`sfzmaps pull`), "
                       f"or train it (`sfzmaps find train --run {RUN}`), then record it (`sfzmaps build --force "
                       "find-model`)")
    if refused:
        raise ValueError("\n".join(refused) + "\nnothing read")
    model_sha = sha256(model_path)
    net = _network(model_path)
    device = device or default_device()
    t0 = time.perf_counter()
    with gpu.gpu_turn(True, device):
        for s in sheets:
            got = wholesheet.read_sheet(net, (series, s), device, run_folder, RUN)
            log.info("%s/%s: read in %.1f s", series, s, got["seconds"])
    log.info("%s: %d sheets read in %.1f s", series, len(sheets), time.perf_counter() - t0)
    out_dir = Path(root) / "streets" / series
    found = {}
    t1 = time.perf_counter()
    for s in sheets:
        t = time.perf_counter()
        f_read = wholesheet.paths(run_folder, (series, s))[0]
        mask, mask_info = street_mask(read_chance(series, s, run_folder))
        c, info = street_crossings(mask)
        meta = {"run": RUN, "model_sha256": model_sha, "frame_cut_sha256": sha256(frame_cut_path(series, s)),
                "read_sha256": sha256(f_read), **mask_info, **info}
        crossings.save(crossings.path(out_dir.parent, series, s), c, meta)
        found[s] = len(c.xy)
        log.info("%s/%s: %d crossings in %.1f s", series, s, found[s], time.perf_counter() - t)
    log.info("%s: crossings of %d sheets in %.1f s", series, len(sheets), time.perf_counter() - t1)
    _remove_unlisted(out_dir, set(found), series)
    _remove_unlisted(run_folder / "sheets" / series, set(found), series)     # the reads' folder (`wholesheet.paths`)
    return found


def _remove_unlisted(folder: Path, sheets: set[str], series: str) -> None:
    """Remove the files in `folder` (one series' folder of the stage's outputs) of sheets no longer in `sheets`: a
    sheet that has left the series (a newly listed duplicate scan, a page no longer a map) leaves nothing behind."""
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.name.split(".", 1)[0] not in sheets:
            f.unlink()
            log.info("%s: removed %s (no longer a sheet of the series)", series, f)
