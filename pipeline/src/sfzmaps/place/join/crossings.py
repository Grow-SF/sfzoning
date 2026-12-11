"""Full-detail street-crossing matching and mixture-weighted held similarity solve (`solve_held`)."""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.special import expit

from sfzmaps.place import inputs as place_inputs

from . import fourier as join
from . import sheets as run_year

CACHE_SHEETS = 2  # engineering (memory): full-resolution sheets kept per process, the pair being measured

_cache = {}


def bbox_overlap(keep_a, keep_b, Mab, pad=0):
    h, w = keep_a.shape
    s = 8          # engineering: the bounding box is found on a grid 8 px coarse
    kb = cv2.warpAffine(keep_b.astype(np.uint8), Mab[:2], (w, h), flags=cv2.INTER_NEAREST)
    ov = (kb[::s, ::s] > 0) & keep_a[::s, ::s]
    ys, xs = np.nonzero(ov)
    if not len(xs):                # the two kept frames do not overlap
        return None
    return (max(0, xs.min() * s - pad), max(0, ys.min() * s - pad), min(w, (xs.max() + 1) * s + pad),
            min(h, (ys.max() + 1) * s + pad))


def repeat_r(street_a, box):
    """Half the shortest street repeat (page px) in A's street picture over box, along x and y: the first side
    peak of the autocorrelation's profile along each axis."""
    x0, y0, x1, y1 = box
    sub = street_a[y0:y1, x0:x1]
    mean = float(sub.mean(dtype=np.float64))

    def lag_profile(arr):
        """sum over rows of each row's linear autocorrelation (= the 2-D zero-padded autocorrelation at no shift
        across), lags 0..; rows taken a block at a time so memory stays small."""
        n = arr.shape[1]
        acc = np.zeros(n + 1)
        for r0 in range(0, arr.shape[0], 256):
            blk = arr[r0:r0 + 256].astype(np.float64) - mean
            F = np.fft.rfft(blk, n=2 * n, axis=1)
            acc += (F.real ** 2 + F.imag ** 2).sum(0)
        return np.fft.irfft(acc, n=2 * n)

    out = []
    for prof in (lag_profile(sub)[:400], lag_profile(sub.T)[:400]):
        if prof[0] <= 0:
            out.append(1)
            continue
        prof = prof / prof[0]
        i = 1
        while i < len(prof) - 1 and prof[i + 1] <= prof[i]:    # down the central lobe
            i += 1
        while i < len(prof) - 1 and prof[i + 1] >= prof[i]:    # up to the first side peak
            i += 1
        out.append(i)
    return max(4, int(min(out) // 2)), out


# ---------------------------------------------------------------- the street graph's crossings (the run's step 4)

def graph_sheet(series, s, k):
    """(streets bool: centre lines at the sheet's street width, `run_year.graph_of`; keep bool; crossings (n, 2) page
    px) of one sheet, north up by k quarter turns."""
    if ("graph", series, s) not in _cache:
        while len(_cache) >= CACHE_SHEETS:
            _cache.pop(next(iter(_cache)))
        keep = run_year.north_up(place_inputs.frame_cut(series, s), k)
        line, xy, _ = run_year.graph_of(series, s, k)
        _cache[("graph", series, s)] = (line, keep, xy)
    return _cache[("graph", series, s)]


def _inside(keep, p):
    """Bool per point (x, row): it falls on a kept px of `keep`."""
    h, w = keep.shape
    q = np.round(p).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    ok[ok] = keep[q[ok, 1], q[ok, 0]]
    return ok


def match_crossings(series, a, b, ka, kb, Mab):
    """The seam's matched street crossings, B placed on A by Mab (B page px -> A page px): the crossings of A and of B
    inside both kept frames; a crossing of A and one of B are the same when each is the other's nearest and they lie
    within R page px (R = half the seam's shortest street repeat, `repeat_r` on A's widened centre-line picture over the
    overlap's bounding box).  Returns (pa (n, 2) A page px, pb (n, 2) B page px, R, repeats, crossings of A and of B in
    the overlap); R None when the two kept frames do not overlap under Mab."""
    from scipy.spatial import cKDTree
    la, keep_a, xa = graph_sheet(series, a, ka)
    _, keep_b, xb = graph_sheet(series, b, kb)
    box = bbox_overlap(keep_a, keep_b, Mab)
    empty = np.zeros((0, 2))
    if box is None:
        return empty, empty, None, None, (0, 0)
    R, reps = repeat_r(la, box)
    inv = np.linalg.inv(Mab)
    xa_in = xa[_inside(keep_a, xa) & _inside(keep_b, xa @ inv[:2, :2].T + inv[:2, 2])]
    xb_on_a = xb @ Mab[:2, :2].T + Mab[:2, 2]
    ib = _inside(keep_b, xb) & _inside(keep_a, xb_on_a)
    xb_in, xb_on_a = xb[ib], xb_on_a[ib]
    if not len(xa_in) or not len(xb_in):
        return empty, empty, R, reps, (len(xa_in), len(xb_in))
    da, ja = cKDTree(xb_on_a).query(xa_in)          # A's nearest of B
    _, jb = cKDTree(xa_in).query(xb_on_a)           # B's nearest of A
    m = (jb[ja] == np.arange(len(xa_in))) & (da <= R)
    return xa_in[m], xb_in[ja[m]], R, reps, (len(xa_in), len(xb_in))


def crossing_stats(pa, pb, R, Mab):
    """The matched crossings' count and distance apart (A page px) at the placement Mab: median and 90th pct."""
    if not len(pa):
        return dict(n=0, R=R)
    q = pb @ Mab[:2, :2].T + Mab[:2, 2]
    u = np.hypot(*(pa - q).T)
    return dict(n=len(pa), R=R, med=float(np.median(u)), p90=float(np.percentile(u, 90)))


# ---------------------------------------------------------------- the solve on matched points


def crossing_sigma2(corr, M):
    """sigma_c^2 (page px^2, per coordinate): the mean of |M_a pa - M_b pb|^2 over every matched crossing in corr, / 2."""
    d2 = []
    for (a, b), (pa, pb, _) in corr.items():
        u = (pa @ M[a][:2, :2].T + M[a][:2, 2]) - (pb @ M[b][:2, :2].T + M[b][:2, 2])
        d2.append((u * u).sum(1))
    return float(np.concatenate(d2).mean() / 2.0)


def solve_held(sheets, corr, root, M, hold, s_rot, s_size, sigma2_c, radii=None):
    """Each sheet's shift T and a small correction (dth, ds) to its rotation and log size, every sheet at once (root
    kept as M has it), by iterative mixture-weighted least squares linearised about M (3x3 similarities, page px ->
    root's page px):
    data, every matched crossing (pa on a, pb on b): L_a pa + T_a = L_b pb + T_b, L = r e^ds R(th + dth)
      ~ q + ds q + dth J q + T (q = r R(th) p, J q = (-q_y, q_x)), weight w_i / sigma2_c per coordinate, where w_i is
      the two-part Gaussian-inlier vs uniform-on-disc(pi R_e^2) mixture responsibility (zero hand-picked robust
      cutoff; falls back to uniform weights when `radii` is None);
    hold, per sheet: (th + dth - th_F) / s_rot = 0 and (log r + ds - log r_F) / s_size = 0, hold {sheet: (r_F, th_F)}
    the Step 1 solved values.  Returns {sheet: 3x3} with the exact similarity at the solved values."""
    free = [s for s in sheets if s != root]
    col = {s: 4 * i for i, s in enumerate(free)}            # dth, ds, tx, ty
    M_cur = {s: M[s].copy() for s in sheets}
    # Scale of each seam's acceptance disc in root page px^2 (R_e is in A's page px)
    disc_area = {}
    if radii:
        for e in corr:
            ra = math.hypot(M_cur[e[0]][0, 0], M_cur[e[0]][1, 0])
            disc_area[e] = max(math.pi * (radii[e] * ra) ** 2, 1.0)
    w_cr = {e: np.ones(len(v[0]), float) for e, v in corr.items()}
    sig2 = max(float(sigma2_c), 1.0)
    n_inner = 5 if radii else 1

    for it in range(n_inner):
        if radii and it > 0:
            all_d2, all_w = [], []
            edge_d2 = {}
            for e, (pa, pb, _) in corr.items():
                a, b = e
                u = (pa @ M_cur[a][:2, :2].T + M_cur[a][:2, 2]) - (pb @ M_cur[b][:2, :2].T + M_cur[b][:2, 2])
                d2 = (u * u).sum(1)
                edge_d2[e] = d2
                all_d2.append(d2)
                all_w.append(w_cr[e])
            w_cat = np.concatenate(all_w)
            d2_cat = np.concatenate(all_d2)
            if it == 1:
                # Robust Rayleigh scale from the unweighted iter-0 residuals (for 2-D Gaussian, median(d^2) = 2 ln(2) sigma^2)
                # and neutral 0.5 inlier prior so initial w=1 does not lock pi_in at 0.999
                sig2 = max(float(np.median(d2_cat)) / (2.0 * math.log(2.0)), 1.0)
                pi_in = 0.5
            else:
                sig2 = max(float((w_cat * d2_cat).sum() / max(2.0 * w_cat.sum(), 1e-12)), 1.0)
                pi_in = float(np.clip(w_cat.mean(), 1e-3, 1.0 - 1e-3))
            logit_pi = math.log(pi_in / (1.0 - pi_in))
            for e, d2 in edge_d2.items():
                log_lr = logit_pi + math.log(disc_area[e]) - d2 / (2.0 * sig2) - math.log(2.0 * math.pi * sig2)
                w_cr[e] = expit(log_lr)

        cur = {s: join.matrix_sim(M_cur[s])[:2] for s in sheets}     # (r, th)
        rows, rhs = [], []
        for e, (pa, pb, _) in corr.items():
            a, b = e
            wc = np.sqrt(np.maximum(w_cr[e], 1e-12) / sig2)
            qa = pa @ M_cur[a][:2, :2].T
            qb = pb @ M_cur[b][:2, :2].T
            for c in (0, 1):
                n = len(pa)
                A = np.zeros((n, 4 * len(free)))
                const = qa[:, c] - qb[:, c]
                for s, q, sign in ((a, qa, 1.0), (b, qb, -1.0)):
                    if s == root:
                        const = const + sign * M_cur[root][c, 2]
                        continue
                    Jq = -q[:, 1] if c == 0 else q[:, 0]
                    A[:, col[s]] += sign * Jq
                    A[:, col[s] + 1] += sign * q[:, c]
                    A[:, col[s] + 2 + c] += sign
                rows.append(A * wc[:, None])
                rhs.append(-const * wc)
        for s in free:
            rF, thF = hold[s]
            r0, th0 = cur[s]
            A = np.zeros((2, 4 * len(free)))
            A[0, col[s]] = 1.0 / s_rot
            A[1, col[s] + 1] = 1.0 / s_size
            rows.append(A)
            rhs.append(np.array([(thF - th0) / s_rot, (math.log(rF) - math.log(r0)) / s_size]))
        x = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        for s in free:
            dth, ds, tx, ty = x[col[s]:col[s] + 4]
            r0, th0 = cur[s]
            M_cur[s] = join.sim_matrix((r0 * math.exp(ds), th0 + dth, np.array([tx, ty])))
    return M_cur


def edge_sim(pa, pb, w):
    """Similarity x_a = S x_b fitted to one edge's correspondences (weighted)."""
    A, r = [], []
    sw = np.sqrt(w)
    for (xa, ya), (xb, yb), s in zip(pa, pb, sw):
        A.append(np.array([xb, -yb, 1, 0]) * s)
        r.append(xa * s)
        A.append(np.array([yb, xb, 0, 1]) * s)
        r.append(ya * s)
    a, b, tx, ty = np.linalg.lstsq(np.array(A), np.array(r), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])


def closures_from(mats, cycles, pts_of):
    out = []
    for c in cycles:
        m = np.eye(3)
        for i in range(len(c)):
            a, b = c[i], c[(i + 1) % len(c)]
            m = m @ (mats[(a, b)] if (a, b) in mats else np.linalg.inv(mats[(b, a)]))
        p = pts_of(c)
        q = p @ m[:2, :2].T + m[:2, 2]
        out.append(float(np.sqrt(np.mean(np.sum((q - p) ** 2, 1)))))
    return out


def decompose(m):
    """Affine 2x2 -> (size x, size y, shear deg, turn deg ccw on the page)."""
    A = m[:2, :2]
    sx = math.hypot(A[0, 0], A[1, 0])
    th = math.atan2(A[1, 0], A[0, 0])
    R = join.rot(th)
    U = R.T @ A                       # upper triangular: [[sx, k], [0, sy]]
    sy = U[1, 1]
    shear = math.degrees(math.atan2(U[0, 1], sy))
    return sx, sy, shear, -math.degrees(th)
