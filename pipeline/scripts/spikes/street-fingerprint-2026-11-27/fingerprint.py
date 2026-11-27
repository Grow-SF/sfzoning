"""SPIKE (2026-11-27), step 2: position by a Shazam-style vote (Wang 2003), once step 1 has fixed turn and scale.

Shazam hashes pairs of nearby spectrogram peaks and lets every match vote for a time offset.  Here: every crossing
with each crossing near it gives a key, the step between the two in feet (scan side: after step 1's turn and scale).
A scan pair matches today's pairs whose step is the same within the tolerance; each match votes for a shift (today's
crossing minus the scan crossing), with weight 1 / (the number of matches of that scan pair), so a step that occurs
everywhere (a block of a regular grid) says little and an odd one says a lot.  The true shift is the spike.

Numbers: the zone (how near "near" is) is the radius inside which today's map has RING_K crossings on average
(RING_K = 7, measured for the outward matching); the key tolerance is 3 x sqrt 2 x the measured spread of a well
drawn crossing (the allowance table); the vote bin is 100 ft, the start error from which the trimmed crossing fit came
back on all 8 sheets (seeded_range.py).
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402  (puts the earlier spike's folder on the path)
import geom  # noqa: E402

RING_K = 7                 # measured earlier (direct_ring): neighbours a local fit needs
BIN_FT = 100.0             # measured (seeded_range.json): every 100 ft start came back on all 8 sheets
N_PEAKS = 8                # engineering: spikes handed on


def zone_ft(map_xy: np.ndarray) -> float:
    """The radius inside which a crossing of today's map has RING_K others on average."""
    d = cKDTree(map_xy).query(map_xy, k=RING_K + 1)[0][:, -1]
    return float(np.median(d))


def pair_steps(xy: np.ndarray, radius: float):
    """Every ordered pair of points within `radius`: (i, j, xy[j] - xy[i])."""
    p = cKDTree(xy).query_pairs(radius, output_type="ndarray")
    if not len(p):
        return np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2))
    i, j = np.r_[p[:, 0], p[:, 1]], np.r_[p[:, 1], p[:, 0]]
    return i, j, xy[j] - xy[i]


class District:
    """Today's crossings inside a box and their pair keys."""

    def __init__(self, map_xy: np.ndarray, box: np.ndarray, radius: float):
        self.idx = np.flatnonzero(((map_xy >= box[0]) & (map_xy <= box[1])).all(1))
        self.xy = map_xy[self.idx]
        self.radius = radius
        self.a, self.b, self.step = pair_steps(self.xy, radius)
        self.tree = cKDTree(self.step)
        self.points = cKDTree(self.xy)


def vote(scan_ft: np.ndarray, district: District, tol: float, n_peaks: int = N_PEAKS, budget: int = 0):
    """scan_ft: the scan's crossings after step 1's turn and scale (ft, unknown shift).  Returns the spikes, best
    first: [(votes, shift (2,))], and counts for the report.  `budget`: at most this many votes, taken from the scan
    pairs with the fewest matches first (0: all)."""
    i, j, step = pair_steps(scan_ft, district.radius)
    n_pairs = len(step)
    count = np.asarray(district.tree.query_ball_point(step, tol, return_length=True))
    order = np.argsort(count, kind="stable")                      # the oddest steps first
    order = order[count[order] > 0]
    if budget:
        order = order[np.cumsum(count[order]) <= budget]
    if not len(order):
        return [], {"scan_pairs": n_pairs, "matched_pairs": 0, "votes": 0, "map_pairs": int(len(district.step))}
    i, step = i[order], step[order]
    hits = district.tree.query_ball_point(step, tol)
    lens = np.fromiter((len(h) for h in hits), int, len(hits))
    flat = np.fromiter((x for h in hits for x in h), int, int(lens.sum()))
    w = np.repeat(1.0 / np.maximum(lens, 1), lens)
    shift = district.xy[district.a[flat]] - np.repeat(scan_ft[i], lens, axis=0)
    key = np.floor(shift / BIN_FT).astype(np.int64)
    kmin = key.min(0)
    span = key.max(0) - kmin + 3
    grid = np.zeros(span + 2)
    np.add.at(grid, (key[:, 0] - kmin[0] + 1, key[:, 1] - kmin[1] + 1), w)
    # 3 x 3 sums: a spike on a bin edge is not split
    s3 = sum(np.roll(np.roll(grid, dx, 0), dy, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    peaks = []
    order = np.argsort(-s3, axis=None)
    for f in order[:4000]:
        x, y = np.unravel_index(f, s3.shape)
        if s3[x, y] <= 0:
            break
        if any(abs(x - px) <= 2 and abs(y - py) <= 2 for px, py, _ in peaks):
            continue
        peaks.append((x, y, float(s3[x, y])))
        if len(peaks) >= n_peaks:
            break
    out = []
    kx, ky = key[:, 0] - kmin[0] + 1, key[:, 1] - kmin[1] + 1
    for x, y, v in peaks:
        m = (np.abs(kx - x) <= 1) & (np.abs(ky - y) <= 1)
        out.append((v, np.average(shift[m], axis=0, weights=w[m])))
    return out, {"scan_pairs": int(n_pairs), "matched_pairs": int(len(step)), "votes": int(lens.sum()),
                 "map_pairs": int(len(district.step))}


def turned(scan_xy: np.ndarray, s: float, th: float) -> np.ndarray:
    return geom.apply(s, th, np.zeros(2), scan_xy)
