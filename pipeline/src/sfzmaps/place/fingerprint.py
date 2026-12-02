"""The rough start's machinery: where a sheet lies on today's map, from its street crossings and centre lines alone.

Coordinates: the scan's are page px with y up, (x, -row) (`crossings.Crossings.scan_xy`); today's are EPSG:2227 ft.
A placement `pl` = (s, th, t): ft per px, turn (radians) and shift (ft), world = s R(th) scan + t.

  1. Turn and scale from the frequency picture (`turn_scale`), before the sheet's position is known.  A street grid
     is a repeating pattern: the Fourier transform of its centre lines has sharp peaks whose angle is the grid's
     direction and whose distance from the centre is 1 / the block spacing.  The size of the transform does not change
     when the picture slides.  Both pictures' transforms are resampled on (angle, log frequency) (Reddy & Chatterji
     1996); there a turn is a shift along the angle and feet per px is a shift along log frequency, found by
     correlating the two.  A power spectrum cannot tell a picture from its half turn, so this turn is known up to 180
     degrees; the rough start takes only the scale from it and the turn from what is known (`rough.start_turn`).
  2. Position by a Shazam-style vote (Wang 2003), only near the sheet's known start, once its turn and scale are
     fixed (`local_vote`).  Every crossing with each crossing near it gives a key, the step between the two in feet
     (scan side: after the turn and scale).  A scan pair matches today's pairs whose step is the same within the
     tolerance; each match votes for a shift (today's crossing minus the scan crossing), with weight 1 / (the number of
     matches of that scan pair), so a step that occurs everywhere (a block of a regular grid) says little and an odd
     one says a lot.  The votes are weighed by how likely their shift is round the start; the true shift is the
     spike.  The zone (how near "near" is) is the radius inside which today's map has RING_K crossings on average; the
     key tolerance is 3 x sqrt 2 x the measured spread of a well drawn crossing (`placeref.Allowances.tol`); the vote
     bin is BIN_FT.
  3. The trimmed crossing fit (`tricp`, Chetverikov, Stepanov & Krsek 2002) from each spike: pair every crossing with
     its nearest map crossing, keep the closest `keep_share` of them, fit scale, turn and shift to them, repeat until
     the kept pairs stop changing.
  4. Which crossing is which, by the leading eigenvector (`match`, spectral matching, Leordeanu & Hebert 2005).
     Candidates: under a placement, every (scan crossing, today's crossing) within 4 broad spreads.  Two candidates
     agree when the step between the two scan crossings, mapped by the placement's turn and scale, equals the step
     between the two map crossings within 3 x sqrt 2 x the measured core spread at that distance (the allowance table:
     the paper's bending grows with distance); their weight is exp(-e^2 / (4 core^2)).  Candidates sharing a crossing
     never agree.  The leading eigenvector of that table is large on the biggest group of candidates that agree with
     each other; candidates are accepted largest first, skipping any that shares a crossing with one already accepted
     and any that agrees with none of them.  The score is the sum of the weights among the accepted (what spectral
     matching maximises): it grows with the number of matches that agree.

Numbers marked "audit row N" are inherited from the prototype (the approved spike) as they are, to be replaced by a
measured value or justified (the design's §13, group 2); see `tests/test_place_constants.py`.
"""
import math
from collections.abc import Callable

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

# ---------------------------------------------------------------- geometry


def similarity(P: np.ndarray, W: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float, np.ndarray]:
    """Least-squares s, theta, t with W ~ s R(theta) P + t (no reflection), points weighted by w."""
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    mp, mw = (P * w[:, None]).sum(0), (W * w[:, None]).sum(0)
    p, q = P - mp, W - mw
    a = (w * (p * q).sum(1)).sum()
    b = (w * (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])).sum()
    th = math.atan2(b, a)
    s = math.hypot(a, b) / (w * (p * p).sum(1)).sum()
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return s, th, mw - s * (R @ mp)


def apply(s: float, th: float, t: np.ndarray, P: np.ndarray) -> np.ndarray:
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return s * (np.asarray(P, float) @ R.T) + t


# ---------------------------------------------------------------- step 1: the spectrum

MAX_SIDE = 2048            # inherited: same placements as 4096 on the 8 sheets (audit row 1); the pictures are
                           # shrunk to at most this many px a side before the transform
MAP_FT = 8.0               # inherited: the map picture's ft per px (a street's spacing is 60 ft or more)
                           # (audit row 11)
D_THETA = 0.5              # inherited: angle step, degrees (audit row 12)
D_RHO = 0.005              # inherited: log-frequency step (0.5%) (audit row 13)
SPACING_FT = (60.0, 1500.0)  # inherited: the block spacings compared (shortest alley block to longest block)
                             # (audit row 14)


def power(img: np.ndarray, window: bool = True):
    """The power spectrum of a picture (rows = y up), centre in the middle; and the picture's side N in px.
    `window`: fade the picture to nothing towards its edges (a Hann window) before the transform (audit row 15)."""
    h, w = img.shape
    a = img - img.mean()
    if window:
        a = a * np.hanning(h)[:, None] * np.hanning(w)[None]
    n = 1 << int(math.ceil(math.log2(max(h, w))))
    return np.abs(np.fft.fftshift(np.fft.fft2(a, s=(n, n)))) ** 2, n


def log_polar(P: np.ndarray, n: int, unit: float, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """sqrt(P) at frequencies exp(rho) (cycles per unit; one px of the picture is `unit`) and angles theta: (rho,
    theta).  Each frequency's row is divided by its median over the angles (a street's peaks stand out of it; audit
    row 16)."""
    f = np.exp(rho)[:, None] * n * unit
    rows, cols = n / 2 + f * np.sin(theta)[None], n / 2 + f * np.cos(theta)[None]
    A = np.sqrt(ndimage.map_coordinates(P, [rows, cols], order=1, mode="constant"))
    A = A / np.maximum(np.median(A, 1, keepdims=True), 1e-12) - 1.0
    return np.clip(A, 0, None)


def scan_picture(skel: np.ndarray):
    """The scan's centre lines shrunk by a whole factor d (counts per cell), rows = y up; and d."""
    h, w = skel.shape
    d = int(math.ceil(max(h, w) / MAX_SIDE))
    a = skel[:h // d * d, :w // d * d].reshape(h // d, d, w // d, d).sum((1, 3)).astype(np.float32)
    return a[::-1], d


def map_picture(lines, box: np.ndarray, ft: float = MAP_FT) -> np.ndarray:
    """Today's street centre lines inside `box` ((lo, hi), ft), drawn 1 px wide at `ft` per px, rows = y up."""
    lo, hi = box
    w, h = (np.ceil((hi - lo) / ft)).astype(int)
    img = np.zeros((h, w), np.uint8)
    pts = [np.round((ln - lo) / ft).astype(np.int32) for ln in lines
           if (ln.max(0) >= lo).all() and (ln.min(0) <= hi).all()]
    cv2.polylines(img, pts, False, 1, 1)
    return img.astype(np.float32)


def grids(d: int):
    theta = np.radians(np.arange(0, 180, D_THETA))
    rho_m = np.arange(math.log(1 / SPACING_FT[1]), math.log(1 / SPACING_FT[0]), D_RHO)
    return theta, rho_m


def surface(LPs: np.ndarray, LPm: np.ndarray, Fs2=None) -> np.ndarray:
    """The correlation of the two log-polar spectra at every (shift of LPm along LPs's log frequency, turn): the
    sum of products over the overlap, over the two parts' sizes.  One 2-D FFT.  `Fs2`: scan_fft(LPs), to reuse."""
    n_s, n_m, n_t = len(LPs), len(LPm), LPs.shape[1]
    Fs2 = scan_fft(LPs) if Fs2 is None else Fs2
    A = np.zeros((n_s, n_t // 2 + 1), complex)
    A[:n_m] = np.fft.rfft(LPm, axis=1)
    G = np.fft.ifft(np.conj(np.fft.fft(np.conj(A), axis=0)) * Fs2, axis=0)[:n_s - n_m + 1]
    C = np.fft.irfft(G, n_t, axis=1)
    e_s = np.concatenate([[0.0], np.cumsum((LPs ** 2).sum(1))])
    e_m = float((LPm ** 2).sum())
    k = np.arange(n_s - n_m + 1)
    return C / np.sqrt(np.maximum(e_m * (e_s[k + n_m] - e_s[k]), 1e-30))[:, None]


def scan_fft(LPs: np.ndarray) -> np.ndarray:
    return np.fft.fft(np.conj(np.fft.rfft(LPs, axis=1)), axis=0)


def ft_per_px(k, rho_s0: float, rho_m0: float):
    """rho_s = rho_m + log(ft per px): cycles per px = cycles per ft x ft per px."""
    return np.exp(rho_s0 + np.asarray(k) * D_RHO - rho_m0)


def turn_scale(LPs: np.ndarray, rho_s0: float, LPm: np.ndarray, rho_m0: float, n_top: int = 10, Fs2=None):
    """Candidates [(score, turn in radians mod pi, ft per px)], best first.  LPs is longer along rho than LPm; for
    each shift of LPm along LPs the two are correlated over every turn (FFT along the angle)."""
    C = surface(LPs, LPm, Fs2)
    # inherited: local maxima: the best in a neighbourhood of 3 degrees x 3% (the angle wraps) (audit row 17)
    wt, wr = int(round(3 / D_THETA)), int(round(0.03 / D_RHO))
    pad = np.concatenate([C[:, -wt:], C, C[:, :wt]], 1)
    mx = ndimage.maximum_filter(pad, size=(2 * wr + 1, 2 * wt + 1), mode="nearest")[:, wt:-wt]
    ks, ts = np.nonzero((C == mx) & (C > 0))                       # positive correlations only (audit row 18)
    order = np.argsort(-C[ks, ts])[:n_top]
    return [(float(C[k, t]), float(np.radians(t * D_THETA)), float(ft_per_px(k, rho_s0, rho_m0)))
            for k, t in zip(ks[order], ts[order])]


def scan_log_polar(skel: np.ndarray):
    """The scan's log-polar spectrum from its centre lines `skel` ((h, w) bool, image rows), and its first log
    frequency."""
    img, d = scan_picture(skel)
    P, n = power(img)
    theta, rho_m = grids(d)
    # inherited: the scan's frequencies, cycles per px: from 4 cells of the transform up to its half-sample limit
    # (audit row 19)
    rho_s = np.arange(math.log(4.0 / (n * d)), math.log(0.5 / d), D_RHO)
    return log_polar(P, n, d, rho_s, theta), float(rho_s[0])


def map_log_polar(lines, box, window: bool = True):
    """Today's log-polar spectrum of the centre lines `lines` inside `box` ((lo, hi) ft), and its first log
    frequency."""
    P, n = power(map_picture(lines, box), window)
    theta, rho_m = grids(1)
    return log_polar(P, n, MAP_FT, rho_m, theta), float(rho_m[0])


# ---------------------------------------------------------------- step 2: the vote

RING_K = 7                 # inherited: measured earlier (direct_ring): neighbours a local fit needs (audit row 20)
BIN_FT = 100.0             # inherited: measured (seeded_range.json): every 100 ft start came back on all 8 sheets
                           # (audit row 21)
N_PEAKS = 8                # inherited: spikes handed on (audit row 22)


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


def local_vote(scan_ft: np.ndarray, district: District, tol: float, t0: np.ndarray, sd: np.ndarray,
               n_peaks: int = N_PEAKS, budget: int = 0):
    """The vote of step 2 (see the module) near a known start, `scan_ft` the scan's crossings after the turn and scale
    (ft, unknown shift); `budget` at most this many votes, taken from the scan pairs with the fewest matches first (0:
    all); each 3 x 3 cell sum weighed by the Gaussian likelihood of its shift round the start's shift `t0` (ft), `sd`
    (2,) its spread east and north (ft); the `n_peaks` strongest weighed spikes, strongest first: [(votes, shift
    (2,))], votes the cell's unweighed sum.
    The weight only says where the vote looks; the spike's own votes go on."""
    i, j, step = pair_steps(scan_ft, district.radius)
    count = np.asarray(district.tree.query_ball_point(step, tol, return_length=True))
    order = np.argsort(count, kind="stable")
    order = order[count[order] > 0]
    if budget:
        order = order[np.cumsum(count[order]) <= budget]
    if not len(order):
        return []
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
    # 3 x 3 sums: a spike on a bin edge is not split (audit row 23)
    s3 = sum(np.roll(np.roll(grid, dx, 0), dy, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1))
    gx, gy = np.meshgrid(np.arange(s3.shape[0]), np.arange(s3.shape[1]), indexing="ij")
    cx = (gx + kmin[0] - 1 + 0.5) * BIN_FT - t0[0]
    cy = (gy + kmin[1] - 1 + 0.5) * BIN_FT - t0[1]
    ws3 = s3 * np.exp(-0.5 * ((cx / sd[0]) ** 2 + (cy / sd[1]) ** 2))
    peaks = []
    for f in np.argsort(-ws3, axis=None):
        x, y = np.unravel_index(f, ws3.shape)
        if ws3[x, y] <= 0:
            break
        # inherited: one spike per 2 cells (audit row 25)
        if any(abs(x - px) <= 2 and abs(y - py) <= 2 for px, py, _ in peaks):
            continue
        peaks.append((x, y, float(s3[x, y])))
        if len(peaks) >= n_peaks:
            break
    out = []
    kx, ky = key[:, 0] - kmin[0] + 1, key[:, 1] - kmin[1] + 1
    for x, y, v in peaks:
        # inherited: the votes within 1 cell (audit row 26)
        m = (np.abs(kx - x) <= 1) & (np.abs(ky - y) <= 1)
        out.append((v, np.average(shift[m], axis=0, weights=w[m])))
    return out


def turned(scan_xy: np.ndarray, s: float, th: float) -> np.ndarray:
    return apply(s, th, np.zeros(2), scan_xy)


# ---------------------------------------------------------------- step 3: the trimmed crossing fit

MAX_ITER = 200             # inherited: a stop for a loop that should end by itself (iterations used are reported;
                           # reaching it returns an unsettled fit, not a refusal) (audit row 32)


def tricp(scan, pl, map_xy, mtree, keep_share):
    """Trimmed ICP from placement `pl`: (placement, kept scan ids, their map ids, iterations)."""
    n_keep = max(2, int(round(keep_share * len(scan))))
    prev = None
    for it in range(1, MAX_ITER + 1):
        d, j = mtree.query(apply(*pl, scan))
        idx = np.sort(np.argsort(d, kind="stable")[:n_keep])
        cur = (idx.tobytes(), j[idx].tobytes())
        if cur == prev:
            break
        pl = similarity(scan[idx], map_xy[j[idx]])
        prev = cur
    return pl, idx, j[idx], it


# ---------------------------------------------------------------- step 4: the eigenvector match

MAX_ROUNDS = 200           # inherited: a stop for the power iteration (rounds used are returned; reaching it
                           # returns an unsettled vector, not a refusal) (audit row 31)


def cells_vec(table: dict) -> Callable:
    """The spreads of the allowance table's last band as a function of distance r (an array, ft): (core, broad,
    broad_share) of the cell whose r_mid is nearest each r (audit row 6)."""
    cells = [c for c in table["bands"][len(table["bands"]) - 1]["cells"] if "core" in c]
    mids = np.array([c["r_mid"] for c in cells])
    par = np.array([(c["core"], c["broad"], c["broad_share"]) for c in cells])

    def f(r):
        k = np.abs(np.atleast_1d(r)[:, None] - mids[None]).argmin(1)
        return par[k, 0], par[k, 1], par[k, 2]
    return f


def candidates(scan, pl, map_xy, map_tree, cvec):
    """(i, a) pairs: scan crossing i lands within 4 broad spreads of today's crossing a (audit row 27)."""
    X = apply(*pl, scan)
    r = np.hypot(*(X - X.mean(0)).T)
    _, broad, _ = cvec(r)
    hits = map_tree.query_ball_point(X, 4 * broad)            # inherited: 4 broad spreads (audit row 27)
    lens = np.fromiter((len(h) for h in hits), int, len(hits))
    return np.repeat(np.arange(len(scan)), lens), np.fromiter((x for h in hits for x in h), int, int(lens.sum()))


def affinity(scan, pl, map_xy, ci, ca, cvec) -> np.ndarray:
    s, th, _ = pl
    P = apply(s, th, np.zeros(2), scan[ci])
    Q = map_xy[ca]
    dP = P[:, None] - P[None]
    e = np.hypot(*np.moveaxis((Q[:, None] - Q[None]) - dP, 2, 0))
    r = np.hypot(dP[..., 0], dP[..., 1])
    core = cvec(r.ravel())[0].reshape(r.shape)
    # inherited: agreement cut 3 sqrt 2 core (audit row 28), Gaussian weight on a difference of two points (row 29)
    M = np.where(e <= 3 * math.sqrt(2) * core, np.exp(-e ** 2 / (4 * core ** 2)), 0.0)
    M[(ci[:, None] == ci[None]) | (ca[:, None] == ca[None])] = 0.0
    return M


def match(scan, pl, map_xy, map_tree, cvec) -> dict:
    """{pairs: [(i, a)], score, eigenvalue, candidates, rounds}."""
    ci, ca = candidates(scan, pl, map_xy, map_tree, cvec)
    n = len(ci)
    if n < 2:
        return {"pairs": [], "score": 0.0, "eigenvalue": 0.0, "candidates": n, "rounds": 0}
    M = affinity(scan, pl, map_xy, ci, ca, cvec)
    v = np.full(n, 1 / math.sqrt(n))
    lam = 0.0
    for rounds in range(1, MAX_ROUNDS + 1):
        w = M @ v
        new = float(np.linalg.norm(w))
        if new == 0:
            return {"pairs": [], "score": 0.0, "eigenvalue": 0.0, "candidates": n, "rounds": rounds}
        w /= new
        done = abs(new - lam) <= 1e-9 * new                       # engineering: settled (audit row 31)
        v, lam = w, new
        if done:
            break
    taken_i, taken_a, acc = set(), set(), []
    agree = np.zeros(n)
    for c in np.argsort(-v, kind="stable"):
        if v[c] <= 0:
            break
        if ci[c] in taken_i or ca[c] in taken_a:
            continue
        if acc and agree[c] <= 0:
            continue
        acc.append(int(c))
        taken_i.add(int(ci[c])), taken_a.add(int(ca[c]))
        agree += M[c]
    x = np.zeros(n)
    x[acc] = 1
    return {"pairs": [(int(ci[c]), int(ca[c])) for c in acc], "score": float(x @ M @ x) / 2, "eigenvalue": lam,
            "candidates": n, "rounds": rounds}
