"""Full-detail street-crossing matching and mixture-weighted held similarity solve (`solve_held`)."""
from __future__ import annotations

import math
import threading

import cv2
import numpy as np
from scipy.special import expit

from sfzmaps import config
from sfzmaps.place import crossings as place_crossings
from sfzmaps.place import inputs as place_inputs

from . import fourier as join
from . import sheets as run_year

CACHE_SHEETS = 2  # engineering (memory): full-resolution sheets kept per process when called standalone

_cache = {}
_cache_lock = threading.Lock()


def bbox_overlap(keep_a, keep_b, Mab, pad=0):
    h, w = keep_a.shape
    s = 8          # engineering: overlap bbox found on an 8-px coarse grid (64x faster warp)
    ka_s = keep_a[::s, ::s]
    kb_s = keep_b[::s, ::s].astype(np.uint8)
    hs, ws = ka_s.shape
    Ms = Mab[:2].copy()
    Ms[:, 2] /= s
    kb = cv2.warpAffine(kb_s, Ms, (ws, hs), flags=cv2.INTER_NEAREST)
    ov = (kb > 0) & ka_s
    ys, xs = np.nonzero(ov)
    if not len(xs):                # the two kept frames do not overlap
        return None
    return (max(0, xs.min() * s - pad), max(0, ys.min() * s - pad), min(w, (xs.max() + 1) * s + pad),
            min(h, (ys.max() + 1) * s + pad))


def repeat_r(street_a, box, scale: int = 1):
    """Half the shortest street repeat (page px) in A's street picture over `box`, along x and y: the first side
    peak of the autocorrelation's profile along each axis.  `scale` is page px per cell of `street_a` (1 for full-res,
    `da` for working-res)."""
    x0, y0, x1, y1 = box
    sub = street_a[y0:y1, x0:x1]
    if sub.shape[0] < 3 or sub.shape[1] < 3:
        return max(4, scale), [scale, scale]
    mean = float(sub.mean(dtype=np.float64))

    def lag_profile(arr):
        n = arr.shape[1]
        acc = np.zeros(n + 1)
        for r0 in range(0, arr.shape[0], 256):
            blk = arr[r0:r0 + 256].astype(np.float64) - mean
            F = np.fft.rfft(blk, n=2 * n, axis=1)
            acc += (F.real ** 2 + F.imag ** 2).sum(0)
        return np.fft.irfft(acc, n=2 * n)

    max_lag = max(int(round(400 / scale)), 16)
    out = []
    for arr in (sub, sub.T):
        prof = lag_profile(arr)[:min(arr.shape[1], max_lag)]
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
    reps_px = [int(v * scale) for v in out]
    return max(4, int(min(reps_px) // 2)), reps_px


# ---------------------------------------------------------------- the street graph's crossings (the run's step 4)

def graph_sheet(series, s, k):
    """(streets bool, keep bool, crossings (n, 2) page px) of one sheet, north up by k quarter turns."""
    key = ("graph", series, s)
    with _cache_lock:
        val = _cache.get(key)
    if val is None:
        keep = run_year.north_up(place_inputs.frame_cut(series, s), k)
        line, xy, _ = run_year.graph_of(series, s, k)
        val = (line, keep, xy)
        with _cache_lock:
            while len(_cache) >= CACHE_SHEETS:
                _cache.pop(next(iter(_cache)))
            _cache[key] = val
    return val


def _crossings_and_keep(series, s, k):
    """(keep bool, crossings (n, 2) page px) without running a distance transform."""
    keep = run_year.north_up(place_inputs.frame_cut(series, s), k)
    c = place_crossings.load(config.DATA_DIR / "streets" / series / f"{s}.npz")
    return keep, run_year.points_north_up(c.xy, c.skeleton.shape, k)


def _inside(keep, p):
    """Bool per point (x, row): it falls on a kept px of `keep`."""
    h, w = keep.shape
    q = np.round(p).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    ok[ok] = keep[q[ok, 1], q[ok, 0]]
    return ok


def match_crossings(series, a, b, ka, kb, Mab, preloaded=None):
    """The seam's matched street crossings, B placed on A by Mab (B page px -> A page px): the crossings of A and of B
    inside both kept frames; a crossing of A and one of B are the same when each is the other's nearest and they lie
    within R page px (R = half the seam's shortest street repeat).  When `preloaded` is supplied as
    `(pic_a, da, keep_a, xa, keep_b, xb)`, uses working-resolution `pic_a` for `repeat_r` and avoids disk/DT work."""
    from scipy.spatial import cKDTree
    empty = np.zeros((0, 2))
    if preloaded is not None:
        pic_a, da, keep_a, xa, keep_b, xb = preloaded
        box = bbox_overlap(keep_a, keep_b, Mab)
        if box is None:
            return empty, empty, None, None, (0, 0)
        h_w, w_w = pic_a.shape
        wbox = (
            max(0, box[0] // da),
            max(0, box[1] // da),
            min(w_w, max(box[0] // da + 3, (box[2] + da - 1) // da)),
            min(h_w, max(box[1] // da + 3, (box[3] + da - 1) // da)),
        )
        R, reps = repeat_r(pic_a, wbox, scale=da)
    else:
        la, keep_a, xa = graph_sheet(series, a, ka)
        keep_b, xb = _crossings_and_keep(series, b, kb)
        box = bbox_overlap(keep_a, keep_b, Mab)
        if box is None:
            return empty, empty, None, None, (0, 0)
        R, reps = repeat_r(la, box, scale=1)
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
