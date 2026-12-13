"""Stage `place-reference`: build today's street crossings (`data/placeref/today.npz`) from DataSF streets.

A street node (segment ends within `node_join_ft`) with three or more active ends is a `"today"` crossing;
a node with a kept inactive end is a `"retired"` crossing (inactive segments lying on an active street, closer
than `retired_split_ft`, are bookkeeping and dropped). Both thresholds are measured on today's street network
by Otsu thresholding on log distances.
"""
import logging
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu

from sfzmaps import config
from sfzmaps.place import data as place_data
from sfzmaps.place.data import City

log = logging.getLogger(__name__)

SAMPLE_FT = 10.0         # sample spacing along an inactive segment for its median distance to active streets
JOIN_LOG_PLUS_FT = 0.01  # offset before log for node-join Otsu threshold
SPLIT_LOG_PLUS_FT = 1.0  # offset before log for retired-segment Otsu threshold


def otsu_log(x: np.ndarray, plus: float) -> float:
    """Threshold splitting two groups of positive values via Otsu on log(x + plus), returned in x's units."""
    return float(math.exp(threshold_otsu(np.log(np.asarray(x, float) + plus))) - plus)


def _lines(streets: gpd.GeoDataFrame) -> list:
    """Each row's centre line (a multi-line's longest part)."""
    return [g if g.geom_type == "LineString" else max(g.geoms, key=lambda x: x.length) for g in streets.geometry]


def _active(streets: gpd.GeoDataFrame) -> np.ndarray:
    return (streets["active"].astype(str).str.lower() == "true").to_numpy()


def node_join_ft(lines) -> float:
    """Distance threshold joining coincident street-segment ends (Otsu on log nearest-end distance)."""
    ends = np.array([c for ln in lines for c in (ln.coords[0][:2], ln.coords[-1][:2])])
    d, _ = cKDTree(ends).query(ends, k=2)
    return otsu_log(d[:, 1], JOIN_LOG_PLUS_FT)


def inactive_medians(lines, active: np.ndarray) -> np.ndarray:
    """Each inactive segment's median distance to the nearest active street (ft), in row order."""
    act = [ln for ln, a in zip(lines, active) if a]
    tree = shapely.STRtree(act)
    inact = [ln for ln, a in zip(lines, active) if not a]
    n = [max(2, int(ln.length / SAMPLE_FT) + 1) for ln in inact]
    owner = np.repeat(np.arange(len(inact)), n)
    frac = np.concatenate([np.arange(k) / (k - 1) for k in n]) if inact else np.zeros(0)
    pts = shapely.line_interpolate_point(np.array(inact, dtype=object)[owner], frac, normalized=True)
    near = tree.nearest(pts)
    d = shapely.distance(tree.geometries[near], pts)
    starts = np.concatenate([[0], np.cumsum(n)])
    return np.array([float(np.median(d[a:b])) for a, b in zip(starts[:-1], starts[1:])])


def retired_split_ft(medians: np.ndarray) -> float:
    """Distance threshold separating retired streets from inactive segments lying on active streets."""
    return otsu_log(np.asarray(medians, float), SPLIT_LOG_PLUS_FT)


def build_reference(lines, active: np.ndarray, medians: np.ndarray, join_ft: float,
                    split_ft: float) -> tuple[np.ndarray, np.ndarray, dict]:
    """Crossings of street centre lines: a node (segment ends within `join_ft`) with 3+ ends.

    Active ends alone give `"today"` crossings; kept inactive segments (median distance >= `split_ft`)
    add `"retired"` crossings. Returns `(xy, status, counts)`.
    """
    keep_inactive = iter(np.asarray(medians, float) >= split_ft)
    keep = [True if a else bool(next(keep_inactive)) for a in active]
    ends, kind = [], []
    for ln, a, k in zip(lines, active, keep):
        if not k or ln.length == 0:
            continue
        for at_start in (True, False):
            ends.append(ln.coords[0][:2] if at_start else ln.coords[-1][:2])
            kind.append(bool(a))
    ends = np.array(ends)
    parent = list(range(len(ends)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(ends).query_pairs(join_ft):
        parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(ends)):
        groups.setdefault(root(i), []).append(i)
    xy, status = [], []
    for idx in groups.values():
        p = ends[idx].mean(0)
        act_idx = [i for i in idx if kind[i]]
        if len(act_idx) >= 3:
            xy.append(p)
            status.append("today")
        if len(act_idx) < len(idx) and len(idx) >= 3:
            xy.append(p)
            status.append("retired")
    counts = {"inactive_dropped": int(sum(1 for a, k in zip(active, keep) if not a and not k)),
              "inactive_kept": int(sum(1 for a, k in zip(active, keep) if not a and k))}
    return np.array(xy, np.float64).reshape(-1, 2), np.array(status), counts


def build_city(streets: gpd.GeoDataFrame) -> tuple[City, float, float]:
    """Build today's street crossings and active centre lines from `data/ref/streets.parquet`."""
    lines = _lines(streets)
    active = _active(streets)
    join_ft = node_join_ft(lines)
    medians = inactive_medians(lines, active)
    split_ft = retired_split_ft(medians)
    xy, status, _ = build_reference(lines, active, medians, join_ft, split_ft)
    centre = [np.asarray(g.coords)[:, :2] for g, a in zip(lines, active) if a]
    return City(xy=xy, status=status, lines=centre), join_ft, split_ft


def write_reference(root: Path = place_data.PLACEREF_ROOT) -> None:
    """Stage `place-reference`: build today's crossings from `data/ref/streets.parquet` and write `today.npz`."""
    city, join_ft, split_ft = build_city(gpd.read_parquet(config.REF_DIR / "streets.parquet"))
    log.info("today's crossings: %d (%d today), node join %.4f ft, retired split %.4f ft", len(city.xy),
             int((city.status == "today").sum()), join_ft, split_ft)
    place_data.save_city(root, city, join_ft, split_ft)
