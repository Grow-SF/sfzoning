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

Stage `streets-<series>` (`streets_series`, `sfzmaps place streets`): every sheet of `series_sheets` read by the
finder's recorded run (RUN) in one exclusive GPU turn, then its crossings on the CPU, written to
`data/streets/<series>/<sheet>.npz` with what they were made from (`place.data`). This module imports only the
crossings' file format and the finder, never the stitch or the warp.
"""
import csv
import hashlib
import logging
import math
import os
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

from sfzmaps import config
from sfzmaps.find import model, pages, read, wholesheet
from sfzmaps.frame import data as frame_data
from sfzmaps.place import data as place_data
from sfzmaps.place.data import Crossings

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


def _street_mask_from_bool(street: np.ndarray) -> tuple[np.ndarray, dict]:
    # holes: 4-connected non-street pieces not touching the page's border
    n_plus_1, lab, stats, _ = cv2.connectedComponentsWithStats((~street).astype(np.uint8), connectivity=4)
    n = n_plus_1 - 1
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    area = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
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


def street_mask(p_street: np.ndarray) -> tuple[np.ndarray, dict]:
    """The street area: `p_street` over one half, with its small holes (lettering, specks) filled. A hole is a
    connected non-street piece not touching the page's border; small and large (blocks) are split at the page's own
    Otsu point of log hole area. Info: `holes`, `hole_split_px` (the split, px area; None with two holes or fewer,
    when nothing is filled) and `holes_filled`."""
    return _street_mask_from_bool(np.asarray(p_street) > 0.5)


def street_mask_from_levels(lv_street: np.ndarray) -> tuple[np.ndarray, dict]:
    """Same as `street_mask`, directly on stored uint8 levels (`lv / 255 > 0.5` <=> `lv > 127`)."""
    return _street_mask_from_bool(np.asarray(lv_street) > 127)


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
    sk = np.asarray(skel, dtype=bool)
    h, w = sk.shape
    rows, cols = np.nonzero(sk)
    m = len(rows)
    idx_dtype = np.int32 if m < (1 << 30) else np.int64
    coords = np.stack([rows, cols], axis=1).astype(np.int64)
    ids = np.full((h + 2, w + 2), -1, idx_dtype)
    ids[1:-1, 1:-1][sk] = np.arange(m, dtype=idx_dtype)
    nb = np.stack([ids[1 + dr + rows, 1 + dc + cols] for dr, dc in _STEPS], axis=1).reshape(m, 8)
    deg0 = (nb >= 0).sum(axis=1)
    keep = _kept_junction_edges(nb, deg0)
    nb = np.where(keep, nb, -1)
    deg = keep.sum(axis=1)

    # steps (half edges) in (node, neighbour id) order, the order the walk tries them
    n_steps = int(keep.sum())
    step_dtype = np.int32 if n_steps < (1 << 30) else np.int64
    step_of = np.full((m, 8), -1, step_dtype)
    step_of[keep] = np.arange(n_steps, dtype=step_dtype)
    tail, slot = np.nonzero(keep)
    head = nb[tail, slot]
    # a step into a degree-2 node continues to that node's other neighbour
    two = deg == 2
    s1 = np.argmax(keep, axis=1)                                   # a node's first and last neighbour slot
    s2 = 7 - np.argmax(keep[:, ::-1], axis=1)
    nxt = np.full(n_steps, -1, step_dtype)
    go = two[head]
    hv = head[go]
    other = np.where(nb[hv, s1[hv]] != tail[go], s1[hv], s2[hv])
    nxt[go] = step_of[hv, other]
    # pointer doubling: `last` the chain's final step (its head not of degree 2), `left` the steps to it
    me = np.arange(n_steps, dtype=step_dtype)
    last = np.where(nxt >= 0, nxt, me)
    left = (nxt >= 0).astype(step_dtype)
    for _ in range(max(1, int(n_steps).bit_length() + 1)):
        new_last = last[last]
        if np.array_equal(new_last, last):
            break
        left = left + left[last]
        last = new_last
    ends = nxt[last] < 0                                           # False only on isolated cycles

    # the walks from nodes of degree 1 or 3+: a walk's first step is skipped when its reverse ends the walk from the
    # other end and that walk was tried first
    first = np.flatnonzero(~two[tail])
    back_of_last = step_of[head[last[first]], _BACK[slot[last[first]]]]
    first = first[first < back_of_last]
    n_paths = len(first)
    path_of_last = np.full(n_steps, -1, step_dtype)
    path_of_last[last[first]] = np.arange(n_paths, dtype=step_dtype)
    n_edges = (left[first] + 1).astype(np.int64)                   # steps per path
    edge_off = np.concatenate([[0], np.cumsum(n_edges)])
    on = np.flatnonzero(ends)
    on = on[path_of_last[last[on]] >= 0]
    pid = path_of_last[last[on]]
    pos = left[first[pid]] - left[on]                              # a step's place along its path, 0 first
    edge_step = np.empty(int(edge_off[-1]), step_dtype)
    edge_step[edge_off[pid] + pos] = on
    # each path's length, its steps added left-to-right from the src end, as skan's _path_distance adds them
    lengths = _STEP_LEN[slot[edge_step]]
    dist = np.add.reduceat(lengths, edge_off[:-1]) if n_paths else np.zeros(0, np.float64)

    all_heads = head[edge_step]
    first_tails = tail[edge_step[edge_off[:-1]]] if n_paths else np.zeros(0, np.int64)
    out = []
    for i in range(n_paths):
        a, b = int(edge_off[i]), int(edge_off[i + 1])
        src_i = int(first_tails[i])
        hs = all_heads[a:b]
        dst_i = int(hs[-1])
        path = np.empty((b - a + 1, 2), np.int64)
        path[0] = coords[src_i]
        path[1:] = coords[hs]
        kind = 2
        if deg[src_i] == 1 or deg[dst_i] == 1:
            kind = 1
        if deg[src_i] == 1 and deg[dst_i] == 1:
            kind = 0
        if src_i == dst_i:
            kind = 3
        out.append(Branch(src=src_i, dst=dst_i, kind=kind, distance=np.float64(dist[i]), path=path))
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
        out.append(Branch(src=start, dst=start, kind=3, distance=d, path=coords[np.array(nodes, np.int64)]))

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
    # Reuse `g`, `src`, `dst` from the last round (cut == 0 means `sk` is unchanged).
    coords = g.coordinates.astype(float)                    # node / pixel coordinates (row, col)
    deg = g.degrees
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
    adj: dict[int, list[int]] = defaultdict(list)
    for i, (a, b) in enumerate(zip(src.tolist(), dst.tolist())):
        adj[a].append(i)
        if b != a:
            adj[b].append(i)
    xy, arms, widths, reaches = [], [], [], []
    crossing_of: dict[int, int] = {}
    for members in groups.values():
        ms = set(members)
        c = coords[members].mean(0)
        w = 2 * max(half[tuple(coords[m].astype(int))] for m in members)
        reach = max(np.hypot(*(coords[m] - c)) for m in members) + w
        dirs = []
        for i in sorted({bi for m in members for bi in adj[m]}):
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

def series_sheets(series: str, map_type: str | None = None) -> list[str]:
    """The series' sheets the placement works on: its `map` pages in inputs/page_kinds.csv less its duplicate scans
    (inputs/<series>/duplicate_scans.csv, left out: a duplicate is never read or placed), sorted. Optional `map_type`
    filters by `page_kinds.csv`'s `map_type` column (e.g. `"zoning"`, `"height"`, `"su"`)."""
    from sfzmaps import inputs as sfz_inputs

    if map_type is not None and map_type not in sfz_inputs.MAP_TYPES:
        raise ValueError(f"unknown map_type {map_type!r}; expected one of {sfz_inputs.MAP_TYPES}")
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        maps = {
            r["sheet"]
            for r in csv.DictReader(f)
            if r["series"] == series and r["kind"] == "map"
            and (map_type is None or (r.get("map_type") or "").strip() == map_type)
        }
    dup = pages.duplicate_scans(series)
    return sorted(s for s in maps if s not in dup)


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


def _default_workers(n_sheets: int) -> int:
    """Bounded CPU worker count for sheet crossings + .npz writes (respects `SFZMAPS_STAGE_THREADS` when set)."""
    env_threads = os.environ.get("SFZMAPS_STAGE_THREADS")
    if env_threads:
        try:
            limit = max(1, int(env_threads))
        except ValueError:
            limit = max(1, (os.cpu_count() or 1) - 2)
    else:
        limit = max(1, (os.cpu_count() or 1) - 2)
    return max(1, min(n_sheets, limit))


def _process_sheet_levels(
    series: str,
    sheet: str,
    lv_box: list[np.ndarray],
    *,
    run: str,
    run_folder: Path,
    out_dir: Path,
    model_sha: str,
    save_reads: bool,
) -> tuple[str, int, float]:
    """Save optional `.npz` read and compute + save crossings for one sheet from its uint8 `lv` `(2, h, w)`.
    `lv_box` is a 1-element list popped immediately so the ~88 MB buffer is freed before `street_crossings`."""
    t = time.perf_counter()
    lv = lv_box.pop()
    read_sha: str | None = None
    if save_reads:
        f_read = wholesheet.paths(run_folder, (series, sheet))[0]
        read.save_levels(f_read, lv)
        read_sha = sha256(f_read)
    mask, mask_info = street_mask_from_levels(lv[model.STREET])
    del lv
    c, info = street_crossings(mask)
    meta = {"run": run, "model_sha256": model_sha, "frame_cut_sha256": sha256(frame_cut_path(series, sheet)),
            **({"read_sha256": read_sha} if read_sha is not None else {}), **mask_info, **info}
    place_data.save_crossings(place_data.crossings_path(out_dir.parent, series, sheet), c, meta)
    return sheet, len(c.xy), time.perf_counter() - t


def stream_sheet_predictions(
    net,
    items: list[tuple[str, str]],
    device,
    inflight: threading.Semaphore,
    on_sheet: Callable[[str, str, list[np.ndarray], float], None],
    *,
    on_after: Callable[[str, str], None] | None = None,
    abort: threading.Event | None = None,
) -> float:
    """Run GPU inference across `items` (`(series, sheet)`) in one exclusive `gpu_turn`, prefetching
    `(lum, keep)` 2 sheets ahead on CPU when using the real `wholesheet.predict_sheet`.

    Acquires `inflight` before each prediction and hands `[lv]` to `on_sheet`, which takes ownership of
    releasing `inflight` (released automatically if prediction or `on_sheet` raises). `on_after`, when given,
    runs after `on_sheet` succeeds. Returns GPU-turn wall seconds.
    """
    from sfzmaps import gpu

    use_prefetch = wholesheet.predict_sheet is _ORIG_PREDICT_SHEET and len(items) > 1
    with gpu.gpu_turn(True, device):
        if isinstance(net, model.FindNet):
            net = net.to(device).eval()
        t_gpu = time.perf_counter()

        def _dispatch(s: str, sh: str, lum=None, keep=None) -> None:
            inflight.acquire()
            submitted = False
            try:
                if lum is None or keep is None:
                    lv, sec = wholesheet.predict_sheet(net, (s, sh), device)
                else:
                    lv, sec = wholesheet.predict_sheet(net, (s, sh), device, lum=lum, keep=keep)
                del lum, keep
                on_sheet(s, sh, [lv], sec)
                del lv
                submitted = True
            finally:
                if not submitted:
                    inflight.release()
            if on_after is not None:
                on_after(s, sh)

        if use_prefetch:
            with ThreadPoolExecutor(max_workers=2) as io_pool:
                prefetched: list[Future | None] = [
                    io_pool.submit(wholesheet.load_inputs, items[i]) for i in range(min(2, len(items)))
                ]
                for idx, (s, sh) in enumerate(items):
                    if abort is not None and abort.is_set():
                        break
                    if idx + 2 < len(items):
                        prefetched.append(io_pool.submit(wholesheet.load_inputs, items[idx + 2]))
                    lum, keep = prefetched[idx].result()
                    prefetched[idx] = None
                    _dispatch(s, sh, lum, keep)
                    del lum, keep
        else:
            for s, sh in items:
                if abort is not None and abort.is_set():
                    break
                _dispatch(s, sh)
        return time.perf_counter() - t_gpu


def streets_series(
    series: str,
    root: Path = config.DATA_DIR,
    device: str | None = None,
    *,
    run: str = RUN,
    model_path: Path | None = None,
    net=None,
    save_reads: bool = True,
    workers: int | None = None,
) -> dict[str, int]:
    """Stage `streets-<series>`: every sheet of `series_sheets` read whole by the finder's run `run`
    (`model_path` or `root/find/runs/<run>/model.pt`; the reads written to `root/find/runs/<run>/sheets/<series>/`
    when `save_reads=True`, all GPU inference in one exclusive GPU turn), pipelined with parallel CPU crossings
    (`street_mask_from_levels`, `street_crossings`) written to `root/streets/<series>/<sheet>.npz`."""
    from sfzmaps.find.device import default_device
    sheets = series_sheets(series)
    if not sheets:
        raise ValueError(f"{series}: no map sheet in inputs/page_kinds.csv (less its duplicate scans); nothing read")
    run_folder = Path(root) / "find" / "runs" / run
    model_path = Path(model_path) if model_path is not None else run_folder / "model.pt"
    refused = [why for why in (wholesheet.check((series, s)) for s in sheets) if why]
    if not model_path.is_file():
        refused.append(f"{model_path}: no model (the finder's trained run): run `sfzmaps build find-model` "
                       f"or `sfzmaps find train --run {run} --no-resize --no-trace`")
    if refused:
        raise ValueError("\n".join(refused) + "\nnothing read")
    model_sha = sha256(model_path)
    device = device or default_device()
    if net is None:
        net = _network(model_path)
    if isinstance(net, model.FindNet):
        net = read.fuse_net(net)

    out_dir = Path(root) / "streets" / series
    n_workers = max(1, workers) if workers is not None else _default_workers(len(sheets))
    # Cap in-flight predictions in memory to keep peak RSS low (~88 MB per uint8 prediction).
    inflight = threading.Semaphore(n_workers + 2)
    futures: dict[str, Future[tuple[str, int, float]]] = {}
    t0 = time.perf_counter()

    def _run_cpu(s: str, lv_box: list[np.ndarray]) -> tuple[str, int, float]:
        try:
            return _process_sheet_levels(
                series, s, lv_box, run=run, run_folder=run_folder, out_dir=out_dir,
                model_sha=model_sha, save_reads=save_reads,
            )
        finally:
            inflight.release()

    def _on_sheet(_series: str, s: str, lv_box: list[np.ndarray], sec: float) -> None:
        log.info("%s/%s: read in %.1f s", series, s, sec)
        futures[s] = cpu_pool.submit(_run_cpu, s, lv_box)

    with ThreadPoolExecutor(max_workers=n_workers) as cpu_pool:
        gpu_sec = stream_sheet_predictions(net, [(series, s) for s in sheets], device, inflight, _on_sheet)
        log.info("%s: %d sheets read in %.1f s", series, len(sheets), gpu_sec)

        found: dict[str, int] = {}
        for s in sheets:
            _, n_xings, sec = futures[s].result()
            found[s] = n_xings
            log.info("%s/%s: %d crossings in %.1f s", series, s, n_xings, sec)

    log.info("%s: %d sheets read+crossings in %.1f s", series, len(sheets), time.perf_counter() - t0)
    _remove_unlisted(out_dir, set(found), series)
    if save_reads:
        _remove_unlisted_reads(run_folder / "sheets" / series, set(found), series)
    return found


_ORIG_PREDICT_SHEET = wholesheet.predict_sheet


def _remove_unlisted(folder: Path, sheets: set[str], series: str) -> None:
    """Remove the files in `folder` (one series' folder of the stage's outputs) of sheets no longer in `sheets`: a
    sheet that has left the series (a newly listed duplicate scan, a page no longer a map) leaves nothing behind."""
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.name.split(".", 1)[0] not in sheets:
            f.unlink()
            log.info("%s: removed %s (no longer a sheet of the series)", series, f)


def _remove_unlisted_reads(folder: Path, sheets: set[str], series: str) -> None:
    """Keep only `<sheet>.npz` for active `sheets` in the reads folder (pruning removed sheets and stale `.png`s)."""
    keep_names = {f"{s}.npz" for s in sheets}
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.name not in keep_names:
            f.unlink()
            log.info("%s: removed %s", series, f)
