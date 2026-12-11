"""Pairwise sheet matching: 2-D geometry, FFT rotation/translation surfaces, and crossing matching.

Coordinates are image (x, y) with y pointing down. A similarity `sim = (r, th, t)` maps
`x_a = r * R(th) @ x_b + t`, where positive `th` rotates B clockwise on screen.
"""
from __future__ import annotations

import math
import time

import cv2
import numpy as np
from scipy import fft as sfft, ndimage
from scipy.spatial import cKDTree

from sfzmaps.place import fingerprint

WORKERS = 1          # One FFT thread per pair (pairs run across a thread pool)
FADE = 0.5           # Taper rotation weights to zero halfway across each sheet
TURN_MAX_DEG = 60.0  # North-up pairs stay inside +-60 deg (keeps ~48 deg diagonals, rejects +-90 aliases)
LOW_CELLS = 4.0      # Lowest spatial frequency compared in log-polar rotation spectra
FLOOR = 1e-9         # Numerical floor for FFT round-off
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}


# ---------------------------------------------------------------- 2-D similarity & image helpers

def rot(th: float) -> np.ndarray:
    """2x2 clockwise rotation matrix in y-down image coordinates."""
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def apply_sim(sim, p):
    """Apply `sim = (r, th, t)` to points `p` of shape `(..., 2)`."""
    r, th, t = sim
    return r * (np.asarray(p, float) @ rot(th).T) + np.asarray(t, float)


def sim_matrix(sim) -> np.ndarray:
    """Convert `(r, th, t)` to a 3x3 homogeneous similarity matrix."""
    r, th, t = sim
    m = np.eye(3)
    m[:2, :2] = r * rot(th)
    m[:2, 2] = t
    return m


def matrix_sim(m: np.ndarray):
    """Extract `(r, th, t)` from a 3x3 homogeneous similarity matrix."""
    a, b = m[0, 0], m[1, 0]
    return (math.hypot(a, b), math.atan2(b, a), m[:2, 2].copy())


def relative(world: dict, a: str, b: str):
    """Relative similarity `x_a = T(x_b)` implied by two world transforms."""
    return matrix_sim(np.linalg.inv(sim_matrix(world[a])) @ sim_matrix(world[b]))


def decompose(m: np.ndarray):
    """Decompose a 3x3 affine matrix into `(scale_x, scale_y, shear_deg, turn_deg_ccw)`."""
    A = m[:2, :2]
    sx = math.hypot(A[0, 0], A[1, 0])
    th = math.atan2(A[1, 0], A[0, 0])
    U = rot(th).T @ A
    sy = U[1, 1]
    return sx, sy, math.degrees(math.atan2(U[0, 1], sy)), -math.degrees(th)


def block_mean(street_u8: np.ndarray, keep: np.ndarray, d: int):
    """Downsample `street_u8` onto a `d x d` working grid; returns `(street_prob, kept_fraction)`."""
    h, w = keep.shape
    H, W = -(-h // d), -(-w // d)
    s = np.zeros((H * d, W * d), np.uint8)
    k = np.zeros((H * d, W * d), np.uint8)
    s[:h, :w] = np.where(keep, street_u8, 0)
    k[:h, :w] = keep
    ss = s.reshape(H, d, W, d).sum((1, 3), dtype=np.uint32).astype(np.float64)
    kk = k.reshape(H, d, W, d).sum((1, 3), dtype=np.uint32).astype(np.float64)
    pic = np.where(kk > 0, ss / np.maximum(kk, 1) / 255.0, 0.0)
    return pic.astype(np.float32), (kk / (d * d)).astype(np.float32)


def centroid(m: np.ndarray) -> np.ndarray:
    """Weighted `(x, y)` centroid of a 2-D mask."""
    ys, xs = np.indices(m.shape)
    tot = m.sum()
    return np.array([(xs * m).sum() / tot, (ys * m).sum() / tot])


def warp(pic: np.ndarray, mask: np.ndarray, r: float, th: float):
    """Rotate and scale `(pic, mask)` into positive pixel coordinates; returns `(pic_w, mask_w, offset)`."""
    h, w = pic.shape
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    m = r * (corners @ rot(th).T)
    lo, hi = np.floor(m.min(0)), np.ceil(m.max(0))
    o = -lo
    shape = (int(hi[1] - lo[1] + 1), int(hi[0] - lo[0] + 1))
    inv = rot(th).T / r
    P = np.array([[0, 1], [1, 0]])
    M = P @ inv @ P
    off = -(P @ inv @ o)
    out = [ndimage.affine_transform(a.astype(np.float64), M, offset=off, output_shape=shape, order=1, cval=0.0)
           for a in (pic, mask)]
    return out[0], out[1], o


def parabola(lo: float, c: float, hi: float) -> float:
    """Sub-pixel vertex offset in `[-0.5, 0.5]` through three equally spaced samples."""
    den = lo - 2.0 * c + hi
    return float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5)) if den < 0 else 0.0


def solve_shift(sheets, edges, root: str, rs: dict) -> dict:
    """Solve sheet translations by weighted least squares with rotations and scales held fixed in `rs`."""
    free = [s for s in sheets if s != root]
    if not free or not edges:
        return {s: (rs[s][0], rs[s][1], np.zeros(2)) for s in sheets}
    col = {s: 2 * i for i, s in enumerate(free)}
    rows, rhs = [], []
    for e in edges:
        a, b = e["a"], e["b"]
        dv = rs[a][0] * (rot(rs[a][1]) @ np.asarray(e["sim"][2], float))
        wgt = math.sqrt(e.get("w", 1.0))
        for c in (0, 1):
            row = np.zeros(2 * len(free))
            if b != root:
                row[col[b] + c] += 1.0
            if a != root:
                row[col[a] + c] -= 1.0
            rows.append(row * wgt)
            rhs.append(dv[c] * wgt)
    x = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    out = {root: (rs[root][0], rs[root][1], np.zeros(2))}
    for s in free:
        out[s] = (rs[s][0], rs[s][1], np.array(x[col[s]:col[s] + 2]))
    return out


# ---------------------------------------------------------------- Step 1: pairwise rotation

def _side_normal(phi_cw: float, side: str) -> np.ndarray:
    ph = math.radians(phi_cw)
    u = np.array([math.cos(ph), math.sin(ph)])
    v = np.array([-math.sin(ph), math.cos(ph)])
    return {"N": -v, "S": v, "W": -u, "E": u}[side]


def _faded_power(pic: np.ndarray, mask: np.ndarray, phi_cw: float, side: str):
    """Fade `pic` away from its joining `side` and compute its 2-D FFT power spectrum."""
    ys, xs = np.nonzero(mask > 0.5)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    n = _side_normal(phi_cw, side)
    sk = xs * n[0] + ys * n[1]
    smax, smin = float(sk.max()), float(sk.min())
    yy, xx = np.mgrid[y0:y1, x0:x1]
    t = np.clip((smax - (xx * n[0] + yy * n[1])) / (smax - smin), 0.0, 1.0)
    w = np.where(t <= FADE, 0.5 * (1.0 + np.cos(np.pi * t / FADE)), 0.0)
    p, m = pic[y0:y1, x0:x1].astype(np.float64), mask[y0:y1, x0:x1] > 0.5
    x = np.where(m, p - p[m].mean(), 0.0) * w
    # Hann window along the joining side only (the cosine fade already tapers across it)
    h, wd = x.shape
    a = (x - x.mean()) * (np.hanning(wd)[None] if side in "NS" else np.hanning(h)[:, None])
    sz = 1 << int(math.ceil(math.log2(max(h, wd))))
    return np.abs(np.fft.fftshift(np.fft.fft2(a, s=(sz, sz)))) ** 2, sz


def sheet_turn(a, ma, pha, b, mb, phb, side_a, side_b):
    """Measure B's relative rotation on A at unit scale via log-polar FFT magnitude correlation.
    Returns `(th_rad, 1.0, {"C": surface, "height": peak_height})`."""
    Pa, na = _faded_power(a, ma, pha, side_a)
    Pb, nb = _faded_power(b, mb, phb, side_b)
    theta = fingerprint.grids(1)[0]
    rho = np.arange(math.log(LOW_CELLS / max(na, nb)), math.log(0.5), fingerprint.D_RHO)
    if len(rho) == 0:
        return 0.0, 1.0, {"C": np.zeros((1, len(theta)), dtype=np.float32), "height": 0.0}
    LA = fingerprint.log_polar(Pa, na, 1.0, rho, theta)
    LB = fingerprint.log_polar(Pb, nb, 1.0, rho, theta)
    C = fingerprint.surface(LA, LB)
    row = C[0]
    nt = len(row)
    angs = (np.arange(nt) * fingerprint.D_THETA + 90.0) % 180.0 - 90.0
    t = int(np.argmax(np.where(np.abs(angs) <= TURN_MAX_DEG, row, -np.inf)))
    ft = t + parabola(row[(t - 1) % nt], row[t], row[(t + 1) % nt])
    deg = (ft * fingerprint.D_THETA + 90.0) % 180.0 - 90.0
    return -math.radians(deg), 1.0, {"C": C, "height": float(row[t])}


# ---------------------------------------------------------------- Step 3: 2-D match surfaces (lines & frontier)

class Overlap:
    """Shift-indexed overlap count `N` (0 where empty or zero-variance, Padfield 2010)."""

    def __init__(self, a, ma, b, mb):
        ha, wa = a.shape
        hb, wb = b.shape
        self.off = np.array([wb - 1, hb - 1], float)
        s = (sfft.next_fast_len(ha + hb - 1, real=True), sfft.next_fast_len(wa + wb - 1, real=True))
        out = (ha + hb - 1, wa + wb - 1)
        F = lambda x: sfft.rfft2(np.asarray(x, np.float64), s, workers=WORKERS)  # noqa: E731
        inv = lambda X: sfft.irfft2(X, s, workers=WORKERS)[:out[0], :out[1]]    # noqa: E731
        a, ma, b, mb = (np.asarray(x, np.float64) for x in (a, ma, b, mb))
        rv = (slice(None, None, -1), slice(None, None, -1))
        A1, Aa, Aaa = F(ma), F(ma * a), F(ma * a * a)
        B1, Bb, Bbb = F(mb[rv]), F((mb * b)[rv]), F((mb * b * b)[rv])
        N = inv(A1 * B1)
        Sa, Sb = inv(Aa * B1), inv(A1 * Bb)
        Saa, Sbb = inv(Aaa * B1), inv(A1 * Bbb)
        Ns = np.maximum(N, 1e-12)
        ok = (N > FLOOR * N.max()) & ((Saa - Sa * Sa / Ns) > FLOOR * Saa.max()) & ((Sbb - Sb * Sb / Ns) > FLOOR * Sbb.max())
        self.N = np.where(ok, N, 0.0)

    def shift_of(self, ij):
        return np.array([ij[1], ij[0]], float) - self.off


def half_plane(shape, off, cb_prime, ca, side: str) -> np.ndarray:
    """Boolean mask of shifts where B's centre lands beyond A's centre on `side`."""
    H, W = shape
    ty = np.arange(H) - off[1]
    tx = np.arange(W) - off[0]
    if side == "S":
        return np.broadcast_to((cb_prime[1] + ty > ca[1])[:, None], (H, W))
    if side == "N":
        return np.broadcast_to((cb_prime[1] + ty < ca[1])[:, None], (H, W))
    if side == "E":
        return np.broadcast_to((cb_prime[0] + tx > ca[0])[None, :], (H, W))
    if side == "W":
        return np.broadcast_to((cb_prime[0] + tx < ca[0])[None, :], (H, W))
    raise ValueError(side)


def peaks(z: np.ndarray, allowed: np.ndarray, peak_r: int, k: int | None = None):
    """Top-`k` separated sub-pixel local maxima of `z > 0` inside `allowed`: `[(fi, fj, val, i, j)]`."""
    mx = ndimage.maximum_filter(z, size=2 * peak_r + 1, mode="constant", cval=-np.inf)
    ii, jj = np.nonzero((z == mx) & allowed & (z > 0))
    order = np.lexsort((jj, ii, -z[ii, jj]))
    out, taken = [], []
    for n in order:
        i, j = int(ii[n]), int(jj[n])
        if any(abs(i - a) <= peak_r and abs(j - b) <= peak_r for a, b in taken):
            continue
        taken.append((i, j))
        fi, fj = float(i), float(j)
        if 0 < i < z.shape[0] - 1 and np.isfinite(z[i - 1:i + 2, j]).all():
            fi += parabola(z[i - 1, j], z[i, j], z[i + 1, j])
        if 0 < j < z.shape[1] - 1 and np.isfinite(z[i, j - 1:j + 2]).all():
            fj += parabola(z[i, j - 1], z[i, j], z[i, j + 1])
        out.append((fi, fj, float(z[i, j]), i, j))
        if k is not None and len(out) == k:
            break
    return out


def depth_weight(shape, off, ma, mw, phi_a: float, side_a: str) -> np.ndarray:
    """Shallow-overlap preference `clip(1 - depth_share, 0, 1)` along `side_a`'s normal (no breadth penalty)."""
    n = _side_normal(phi_a, side_a)
    ya, xa = np.nonzero(ma > 0.5)
    yb, xb = np.nonzero(mw > 0.5)
    pna = xa * n[0] + ya * n[1]
    pnb = xb * n[0] + yb * n[1]
    smax_a, smin_b = float(pna.max()), float(pnb.min())
    d_min = float(min(pna.max() - pna.min(), pnb.max() - pnb.min()))
    H, W = shape
    ty = (np.arange(H) - off[1])[:, None]
    tx = (np.arange(W) - off[0])[None, :]
    t = (smax_a - (smin_b + tx * n[0] + ty * n[1])) / d_min
    return np.clip(1.0 - t, 0.0, 1.0)


def frontier_pics(pic: np.ndarray, mask: np.ndarray, margin: int, stub_len: int | None = None) -> dict:
    """Extract 2-channel `(F, T)` border features on all 4 sides for abutting sheets.
    `F` is the outer street frontier; `T` is zero-mean inward-arriving street density projected onto `F`."""
    if stub_len is None:
        stub_len = 4 * margin
    st = (pic > 0) & (mask > 0.5)
    p0 = np.where(mask > 0.5, pic, 0.0).astype(np.float32)
    out = {}
    for side in ("E", "W", "S", "N"):
        ax = 1 if side in "EW" else 0
        far = side in "ES"
        cs = np.cumsum(np.flip(st, ax) if far else st, axis=ax, dtype=np.int32)
        if far:
            cs = np.flip(cs, ax)
        n = st.shape[ax]
        k = margin + 1
        further = np.zeros_like(cs)
        if k < n:
            if ax == 1:
                if far:
                    further[:, :n - k] = cs[:, k:]
                else:
                    further[:, k:] = cs[:, :n - k]
            else:
                if far:
                    further[:n - k, :] = cs[k:, :]
                else:
                    further[k:, :] = cs[:n - k, :]
        front = st & (further == 0)
        F = np.where(front, pic, 0.0).astype(np.float32)
        if stub_len > 0 and front.any():
            cs_p = np.cumsum(p0, axis=ax, dtype=np.float64)
            pad_shape = list(p0.shape)
            pad_shape[ax] = 1
            cs_p = np.concatenate([np.zeros(pad_shape, np.float64), cs_p], axis=ax)
            idx = np.arange(n)
            if far:
                hi, lo = np.clip(idx - k + 1, 0, n), np.clip(idx - k - stub_len + 1, 0, n)
            else:
                lo, hi = np.clip(idx + k, 0, n), np.clip(idx + k + stub_len, 0, n)
            inward = ((cs_p[:, hi] - cs_p[:, lo]) if ax == 1 else (cs_p[hi, :] - cs_p[lo, :])) / stub_len
            T = np.where(front, inward - float(inward[front].mean()), 0.0).astype(np.float32)
        else:
            T = np.zeros_like(F)
        out[side] = (F, T)
    return out


def _lines_surface(a, ma, b, mb, side_a, th, r, phi_a):
    """Overlapping-streets match map: phase correlation x street-ink agreement x shallow-depth weight."""
    bw, mw, o = warp(b, mb, r, th)
    s = Overlap(a, ma, bw, mw)
    ha, wa = a.shape
    hb, wb = bw.shape
    sz = (sfft.next_fast_len(ha + hb - 1, real=True), sfft.next_fast_len(wa + wb - 1, real=True))
    rv = (slice(None, None, -1), slice(None, None, -1))
    ma64 = np.asarray(ma, np.float64)
    a64 = np.asarray(a, np.float64)
    mu_a = float((ma64 * a64).sum() / ma64.sum())
    mu_b = float((mb * b).sum() / mb.sum())
    # Whitened phase correlation
    C = sfft.rfft2(ma64 * (a64 - mu_a), sz, workers=WORKERS) * sfft.rfft2((mw * (bw - mu_b))[rv], sz, workers=WORKERS)
    mag = np.abs(C)
    ph = sfft.irfft2(np.where(mag > FLOOR * mag.max(), C / np.maximum(mag, 1e-300), 0.0), sz, workers=WORKERS)[:ha + hb - 1, :wa + wb - 1]
    # Local street-ink agreement 2 S_AB / (S_A + S_B)
    Fpa, Fma = sfft.rfft2(ma64 * a64, sz, workers=WORKERS), sfft.rfft2(ma64, sz, workers=WORKERS)
    Fpb, Fmb = sfft.rfft2((mw * bw)[rv], sz, workers=WORKERS), sfft.rfft2(mw[rv], sz, workers=WORKERS)
    S_ab, S_a, S_b = (sfft.irfft2(X, sz, workers=WORKERS)[:ha + hb - 1, :wa + wb - 1] for X in (Fpa * Fpb, Fpa * Fmb, Fma * Fpb))
    den = S_a + S_b
    ok = den > FLOOR * den.max()
    ag = np.where(ok, 2.0 * S_ab / np.where(ok, den, 1.0), 0.0)
    hp = half_plane(s.N.shape, s.off, r * (rot(th) @ centroid(mb)) + o, centroid(ma), side_a)
    f = depth_weight(s.N.shape, s.off, ma, mw, phi_a, side_a)
    s.agree = ag
    s.score = np.where(s.N > 0, ph * ag * f, -np.inf)
    return s, o, hp


def _frontier_surface(fa, ma, fb, mb, side_a, th, r):
    """Abutting-boundary match map via two-channel normalized FFT cross-correlation of `(F, T)`."""
    fa_f, fa_t = fa if isinstance(fa, tuple) else (fa, None)
    fb_f, fb_t = fb if isinstance(fb, tuple) else (fb, None)
    fb_w, mw, o = warp(fb_f, mb, r, th)
    fa64, fb64 = np.asarray(fa_f, np.float64), np.asarray(fb_w, np.float64)
    ha, wa = fa64.shape
    hb, wb = fb64.shape
    off = np.array([wb - 1, hb - 1], float)
    sz = (sfft.next_fast_len(ha + hb - 1, real=True), sfft.next_fast_len(wa + wb - 1, real=True))
    out_hw = (ha + hb - 1, wa + wb - 1)

    def _ncc(x, y):
        nm = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
        if nm <= 0.0:
            return np.zeros(out_hw, np.float64), False
        cc_xy = sfft.irfft2(
            sfft.rfft2(x, sz, workers=WORKERS) * sfft.rfft2(y[::-1, ::-1], sz, workers=WORKERS),
            sz, workers=WORKERS,
        )[:out_hw[0], :out_hw[1]] / nm
        return cc_xy, True

    cc_f, _ = _ncc(fa64, fb64)
    if fa_t is not None and fb_t is not None:
        tb_w, _, _ = warp(fb_t, mb, r, th)
        cc_t, has_t = _ncc(np.asarray(fa_t, np.float64), np.asarray(tb_w, np.float64))
        cc = 0.5 * (cc_f + cc_t) if has_t else cc_f
    else:
        cc = cc_f
    ma64, mw64 = np.asarray(ma, np.float64), np.asarray(mw, np.float64)
    ov = sfft.irfft2(sfft.rfft2(ma64, sz, workers=WORKERS) * sfft.rfft2(mw64[::-1, ::-1], sz, workers=WORKERS),
                     sz, workers=WORKERS)[:out_hw[0], :out_hw[1]]
    ov = np.where(ov > FLOOR * max(float(ov.max()), 1e-12), ov, 0.0)
    hp = half_plane(out_hw, off, r * (rot(th) @ centroid(mb)) + o, centroid(ma), side_a)
    valid = (ov > 0.0) & (cc_f > FLOOR) & (cc > FLOOR)
    surf = type("_Surf", (), {
        "score": np.where(valid, cc, -np.inf),
        "agree": np.where(valid, cc_f, 0.0),
        "N": ov,
        "off": off,
        "shift_of": staticmethod(lambda ij: np.array([ij[1], ij[0]], float) - off),
    })()
    return surf, o, hp


def pair_at(a, ma, b, mb, side: str, peak_r: int, th: float, r: float, phi_a: float,
            ev: str = "lines", keep_map: bool = False) -> dict:
    """Compute a pair's 2-D match map (`lines` or `frontier`) at fixed `(r, th)` and extract top-2 peaks."""
    t0 = time.perf_counter()
    s, o, hp = _frontier_surface(a, ma, b, mb, side, th, r) if ev == "frontier" else _lines_surface(
        a, ma, b, mb, side, th, r, phi_a,
    )
    cb = centroid(mb)
    plist = []
    for fi, fj, _, i, j in peaks(s.score, hp, peak_r, k=2):
        sim = (r, th, o + s.shift_of((fi, fj)))
        plist.append({"sim": sim, "turn": th, "ratio": r, "score": float(s.score[i, j]),
                      "agree": float(s.agree[i, j]), "N": float(s.N[i, j]),
                      "centre": apply_sim(sim, cb[None])[0]})
    dt = time.perf_counter() - t0
    out = {"sim": plist[0]["sim"] if plist else None, "peaks": plist, "turn": th, "ratio": r,
           "cb": cb, "allowed_n": int(np.count_nonzero(hp & (s.N > 0))), "seconds": dt}
    if keep_map:
        out["map"] = {
            "score": np.where(np.isfinite(s.score) & (s.score > 0), s.score, 0.0).astype(np.float32),
            "agree": np.where(np.isfinite(s.agree) & (s.agree > 0), s.agree, 0.0).astype(np.float32),
            "hp": np.array(hp, dtype=bool),
            "off": s.off.copy(),
            "o": o.copy(),
        }
    return out


# ---------------------------------------------------------------- Step 5: full-resolution crossing matching

def bbox_overlap(keep_a: np.ndarray, keep_b: np.ndarray, Mab: np.ndarray, pad: int = 0):
    """Overlap bounding box `(x0, y0, x1, y1)` in A's page px using an 8x coarse warp, or `None` if disjoint."""
    h, w = keep_a.shape
    s = 8
    ka_s = keep_a[::s, ::s]
    kb_s = keep_b[::s, ::s].astype(np.uint8)
    Ms = Mab[:2].copy()
    Ms[:, 2] /= s
    kb = cv2.warpAffine(kb_s, Ms, (ka_s.shape[1], ka_s.shape[0]), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero((kb > 0) & ka_s)
    if not len(xs):
        return None
    return (max(0, xs.min() * s - pad), max(0, ys.min() * s - pad),
            min(w, (xs.max() + 1) * s + pad), min(h, (ys.max() + 1) * s + pad))


def repeat_r(street_a: np.ndarray, box, scale: int = 1):
    """Half the shortest street repeat period (page px) in `street_a[box]` via 1-D autocorrelation."""
    x0, y0, x1, y1 = box
    sub = street_a[y0:y1, x0:x1]
    if sub.shape[0] < 3 or sub.shape[1] < 3:
        return max(4, scale), [scale, scale]
    mean = float(sub.mean(dtype=np.float64))

    def _lag(arr):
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
        prof = _lag(arr)[:min(arr.shape[1], max_lag)]
        if prof[0] <= 0:
            out.append(1)
            continue
        prof = prof / prof[0]
        i = 1
        while i < len(prof) - 1 and prof[i + 1] <= prof[i]:
            i += 1
        while i < len(prof) - 1 and prof[i + 1] >= prof[i]:
            i += 1
        out.append(i)
    reps_px = [int(v * scale) for v in out]
    return max(4, int(min(reps_px) // 2)), reps_px


def _inside(keep: np.ndarray, p: np.ndarray) -> np.ndarray:
    h, w = keep.shape
    q = np.round(p).astype(int)
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    ok[ok] = keep[q[ok, 1], q[ok, 0]]
    return ok


def match_crossings(pic_a: np.ndarray, da: int, keep_a: np.ndarray, xa: np.ndarray,
                    keep_b: np.ndarray, xb: np.ndarray, Mab: np.ndarray):
    """Find mutual-nearest street crossings within half a street repeat `R` inside both kept frames.
    Returns `(pa, pb, R, repeats_px, (n_in_a, n_in_b))`."""
    empty = np.zeros((0, 2))
    box = bbox_overlap(keep_a, keep_b, Mab)
    if box is None:
        return empty, empty, None, None, (0, 0)
    h_w, w_w = pic_a.shape
    wbox = (max(0, box[0] // da), max(0, box[1] // da),
            min(w_w, max(box[0] // da + 3, (box[2] + da - 1) // da)),
            min(h_w, max(box[1] // da + 3, (box[3] + da - 1) // da)))
    R, reps = repeat_r(pic_a, wbox, scale=da)
    inv = np.linalg.inv(Mab)
    xa_in = xa[_inside(keep_a, xa) & _inside(keep_b, xa @ inv[:2, :2].T + inv[:2, 2])]
    xb_on_a = xb @ Mab[:2, :2].T + Mab[:2, 2]
    ib = _inside(keep_b, xb) & _inside(keep_a, xb_on_a)
    xb_in, xb_on_a = xb[ib], xb_on_a[ib]
    if not len(xa_in) or not len(xb_in):
        return empty, empty, R, reps, (len(xa_in), len(xb_in))
    da_nn, ja = cKDTree(xb_on_a).query(xa_in)
    _, jb = cKDTree(xa_in).query(xb_on_a)
    m = (jb[ja] == np.arange(len(xa_in))) & (da_nn <= R)
    return xa_in[m], xb_in[ja[m]], R, reps, (len(xa_in), len(xb_in))


def crossing_sigma2(corr: dict, M: dict) -> float:
    """Mean squared per-coordinate crossing residual (page px^2) across all seams."""
    d2 = []
    for (a, b), (pa, pb, _) in corr.items():
        u = (pa @ M[a][:2, :2].T + M[a][:2, 2]) - (pb @ M[b][:2, :2].T + M[b][:2, 2])
        d2.append((u * u).sum(1))
    return float(np.concatenate(d2).mean() / 2.0)


def edge_sim(pa: np.ndarray, pb: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Fit one 3x3 similarity `x_a = S @ x_b` to a single seam's matched crossings."""
    A, r = [], []
    for (xa, ya), (xb, yb), s in zip(pa, pb, np.sqrt(w)):
        A.append(np.array([xb, -yb, 1, 0]) * s)
        r.append(xa * s)
        A.append(np.array([yb, xb, 0, 1]) * s)
        r.append(ya * s)
    a, b, tx, ty = np.linalg.lstsq(np.array(A), np.array(r), rcond=None)[0]
    return np.array([[a, -b, tx], [b, a, ty], [0, 0, 1]])
