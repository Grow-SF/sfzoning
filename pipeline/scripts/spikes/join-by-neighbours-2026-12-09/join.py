"""Join two neighbouring sheets print to print, and a year of them into one stiff frame (trial spike, 2026-12-09).

Coordinates: image (x = column, y = row, y down), working px.  A similarity `sim` = (r, th, t): x_A = r R(th) x_B + t,
R(th) = [[cos, -sin], [sin, cos]] in image coordinates (a positive th turns B clockwise as seen on the page).

Sides are each sheet's own: side_a is where B lies as A's row of the neighbour table says, side_b where A lies as B's
row says (on the early atlases a diagonal section has, e.g., 9 on 8's east side while 8 is on 9's north side).

The rotation between the two sheets and their size ratio, measured once, never searched (`sheet_turn`, the owner's
form): each WHOLE sheet's street picture, its mean inside the kept frame removed, is weighted so that it is full at its
own joining side and fades away from it: w(t) = (1 + cos(pi t / FADE)) / 2 for t <= FADE, 0 beyond, t = the distance
from the kept frame's joining side as a share of the kept frame's depth across that side (measured square to the
frame's own sides, which may sit tilted on the page by the frame cut's angle).  A Hann window along the joining side,
none across it (the weight is the fade there).  Both Fourier magnitudes on (log frequency, angle)
(`fingerprint.log_polar`, Reddy & Chatterji 1996): one 2-D correlation of the two (`fingerprint.surface`) and its
HIGHEST point give the rotation and the size together; one parabola through the three values round it on each axis.
The match map at that rotation and size, every shift at once (`surface_at`): the phase correlation of the two street
pictures (`phase_surface`) times the share of the overlap's street ink that lies on the other sheet's street ink
(`agreement`); shifts with no kept overlap (or no street variance in it, `overlap`) are unplaceable; A's side rule:
B's kept centre must lie beyond A's kept centre on side_a (`half_plane`).  The pair hands over its top and its
runner-up (the next separate local maximum, `peaks`).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

from sfzmaps.place import fingerprint

WORKERS = 1           # engineering: FFT threads per process (the year runs edges on separate processes)
FADE = 0.5            # the owner's: the weight is 0 from half the sheet's depth from the joining side on
SIZE_SPAN = 10        # engineering: A's spectrum reaches this many log-frequency steps (fingerprint.D_RHO, 0.5%) beyond
                      # B's at each end: size ratios within exp(+-0.05) are comparable
LOW_CELLS = 4.0       # engineering: the lowest frequency compared, cycles across the larger transform (as
                      # fingerprint.scan_log_polar): below it the fade's own shape, not the streets, fills the spectrum
AGREE_FLOOR = 1e-9    # numerical guard: street ink in the overlap below this share of its largest is FFT round-off
                      # (float64): no ink there, agreement 0
PHASE_FLOOR = 1e-9    # numerical guard: a frequency whose cross-power magnitude is below this share of the largest is
                      # FFT round-off (float64) and contributes nothing
OPP = {"N": "S", "S": "N", "E": "W", "W": "E"}


# ---------------------------------------------------------------- similarity helpers

def rot(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, -s], [s, c]])


def apply_sim(sim, p):
    r, th, t = sim
    return r * (np.asarray(p, float) @ rot(th).T) + np.asarray(t, float)


def sim_matrix(sim):
    r, th, t = sim
    m = np.eye(3)
    m[:2, :2] = r * rot(th)
    m[:2, 2] = t
    return m


def matrix_sim(m):
    a, b = m[0, 0], m[1, 0]
    return (math.hypot(a, b), math.atan2(b, a), m[:2, 2].copy())


# ---------------------------------------------------------------- pictures

def block_mean(street_u8: np.ndarray, keep: np.ndarray, d: int):
    """Working picture: the mean street chance over the kept px of each d x d block, and the block's kept share."""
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


def block_line(line: np.ndarray, keep: np.ndarray, d: int):
    """Working picture from the extracted street centre lines (one-px skeleton, bool): 1 where a centre line passes
    through the d x d block's kept px, else 0 (no line inside the kept frame = no street); and the block's kept
    share (as `block_mean`)."""
    h, w = keep.shape
    H, W = -(-h // d), -(-w // d)
    s = np.zeros((H * d, W * d), bool)
    k = np.zeros((H * d, W * d), np.uint8)
    s[:h, :w] = line & keep
    k[:h, :w] = keep
    on = s.reshape(H, d, W, d).any((1, 3))
    kk = k.reshape(H, d, W, d).sum((1, 3), dtype=np.uint32).astype(np.float64)
    pic = np.where((kk > 0) & on, 1.0, 0.0)
    return pic.astype(np.float32), (kk / (d * d)).astype(np.float32)


def centroid(m):
    ys, xs = np.indices(m.shape)
    tot = m.sum()
    return np.array([(xs * m).sum() / tot, (ys * m).sum() / tot])


def warp(pic, mask, r, th):
    """B turned and resized about nothing: B'(x') = B(x) with x' = r R(th) x + o; o puts B' wholly at >= 0."""
    h, w = pic.shape
    corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    m = r * (corners @ rot(th).T)
    lo, hi = np.floor(m.min(0)), np.ceil(m.max(0))
    o = -lo
    shape = (int(hi[1] - lo[1] + 1), int(hi[0] - lo[0] + 1))
    inv = rot(th).T / r                       # x = inv (x' - o), in (x, y)
    P = np.array([[0, 1], [1, 0]])            # (x, y) <-> (row, col)
    M = P @ inv @ P
    off = -(P @ inv @ o)
    out = [ndimage.affine_transform(a.astype(np.float64), M, offset=off, output_shape=shape, order=1, cval=0.0)
           for a in (pic, mask)]
    return out[0], out[1], o


# ---------------------------------------------------------------- every shift at once

class Overlap:
    """Where A and B' overlap, at every integer shift t' (B' origin at t' in A): N = the kept px shared (0 where the
    overlap is empty or either sheet's street picture has no variance in it: the masked sums of Padfield 2010,
    "Masked object registration in the Fourier domain"); arrays over t'_y = i - (hb - 1), t'_x = j - (wb - 1)."""

    def __init__(self, a, ma, b, mb):
        ha, wa = a.shape
        hb, wb = b.shape
        self.off = np.array([wb - 1, hb - 1], float)       # (x, y) index of t' = 0
        s = (sfft.next_fast_len(ha + hb - 1, real=True), sfft.next_fast_len(wa + wb - 1, real=True))
        out = (ha + hb - 1, wa + wb - 1)

        def F(x):
            return sfft.rfft2(np.asarray(x, np.float64), s, workers=WORKERS)

        def inv(X):
            return sfft.irfft2(X, s, workers=WORKERS)[:out[0], :out[1]]

        a, ma, b, mb = (np.asarray(x, np.float64) for x in (a, ma, b, mb))
        A1, Aa, Aaa = F(ma), F(ma * a), F(ma * a * a)
        rv = (slice(None, None, -1), slice(None, None, -1))
        B1, Bb, Bbb = F(mb[rv]), F((mb * b)[rv]), F((mb * b * b)[rv])
        N = inv(A1 * B1)
        Sa, Sb = inv(Aa * B1), inv(A1 * Bb)
        Saa, Sbb = inv(Aaa * B1), inv(A1 * Bbb)
        Ns = np.maximum(N, 1e-12)
        va = Saa - Sa * Sa / Ns
        vb = Sbb - Sb * Sb / Ns
        # numerical guard: below these the sums are FFT round-off (float64, relative 1e-9 of their largest value)
        ok = (N > 1e-9 * N.max()) & (va > 1e-9 * Saa.max()) & (vb > 1e-9 * Sbb.max())
        self.N = np.where(ok, N, 0.0)

    def shift_of(self, ij):
        """t' (x, y) of index (i, j) (fractional allowed)."""
        return np.array([ij[1], ij[0]], float) - self.off

    def index_of(self, t):
        return np.array([t[1], t[0]], float) + self.off[::-1]


def half_plane(surf: Overlap, cb_prime, ca, side):
    """Bool over the shifts: B's kept centre (cb_prime in B' px) lands beyond A's kept centre `ca` on `side`."""
    H, W = surf.N.shape
    ty = np.arange(H) - surf.off[1]
    tx = np.arange(W) - surf.off[0]
    if side == "S":
        return np.broadcast_to((cb_prime[1] + ty > ca[1])[:, None], (H, W))
    if side == "N":
        return np.broadcast_to((cb_prime[1] + ty < ca[1])[:, None], (H, W))
    if side == "E":
        return np.broadcast_to((cb_prime[0] + tx > ca[0])[None, :], (H, W))
    if side == "W":
        return np.broadcast_to((cb_prime[0] + tx < ca[0])[None, :], (H, W))
    raise ValueError(side)


def peaks(z, allowed, peak_r, k=None):
    """Local maxima of z (best in a (2 peak_r + 1) square) inside `allowed`, z > 0, best first: [(fi, fj, z, i, j)],
    sub-pixel (fi, fj) by a parabola through each axis' three values; at most k."""
    mx = ndimage.maximum_filter(z, size=2 * peak_r + 1, mode="constant", cval=-np.inf)
    ii, jj = np.nonzero((z == mx) & allowed & (z > 0))
    order = np.lexsort((jj, ii, -z[ii, jj]))           # by z, ties by index: deterministic
    out, taken = [], []
    for n in order:
        i, j = int(ii[n]), int(jj[n])
        if any(abs(i - a) <= peak_r and abs(j - b) <= peak_r for a, b in taken):   # one plateau, one peak
            continue
        taken.append((i, j))
        fi, fj = float(i), float(j)
        if 0 < i < z.shape[0] - 1 and np.isfinite(z[i - 1:i + 2, j]).all():     # no parabola at an overlap's end
            lo, c, hi = z[i - 1, j], z[i, j], z[i + 1, j]
            den = lo - 2 * c + hi
            fi += float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5)) if den < 0 else 0.0
        if 0 < j < z.shape[1] - 1 and np.isfinite(z[i, j - 1:j + 2]).all():
            lo, c, hi = z[i, j - 1], z[i, j], z[i, j + 1]
            den = lo - 2 * c + hi
            fj += float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5)) if den < 0 else 0.0
        out.append((fi, fj, float(z[i, j]), i, j))
        if k is not None and len(out) == k:
            break
    return out


# ---------------------------------------------------------------- the turn and size, measured once

def edge_weight(mask, phi_cw, side):
    """The owner's fade over the kept frame's bounding box (x0, y0, x1, y1): w = (1 + cos(pi t / FADE)) / 2 for
    t <= FADE, else 0; t = distance from the joining side / the kept frame's depth across it.  The frame's sides: a
    rectangle turned clockwise (as seen) by phi_cw degrees (the frame cut's angle): edge directions u = (cos, sin)
    (top, bottom), v = (-sin, cos) (left, right), image x right, y down; the side's outward normal n (N -v, S +v, W -u,
    E +u); s = n . p; the side lies at the kept px's largest s, the opposite side at their smallest.  Returns
    (w, box)."""
    ys, xs = np.nonzero(mask > 0.5)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    ph = math.radians(phi_cw)
    u = np.array([math.cos(ph), math.sin(ph)])
    v = np.array([-math.sin(ph), math.cos(ph)])
    n = {"N": -v, "S": v, "W": -u, "E": u}[side]
    sk = xs * n[0] + ys * n[1]
    smax, smin = float(sk.max()), float(sk.min())
    yy, xx = np.mgrid[y0:y1, x0:x1]
    t = np.clip((smax - (xx * n[0] + yy * n[1])) / (smax - smin), 0.0, 1.0)
    w = np.where(t <= FADE, 0.5 * (1.0 + np.cos(np.pi * t / FADE)), 0.0)
    return w, (x0, y0, x1, y1)


def weighted(pic, mask, phi_cw, side):
    """The whole sheet's street picture, its mean over the kept px removed, 0 outside the kept frame, times the fade
    from `side` (`edge_weight`), on the kept frame's bounding box; and the weight."""
    w, (x0, y0, x1, y1) = edge_weight(mask, phi_cw, side)
    p, m = pic[y0:y1, x0:x1].astype(np.float64), mask[y0:y1, x0:x1] > 0.5
    return np.where(m, p - p[m].mean(), 0.0) * w, w


def edge_power(x, side):
    """`fingerprint.power` with its Hann window along the joining side only (N/S: along x; E/W: along y); across the
    side no window: the fade is the taper there."""
    h, wd = x.shape
    a = x - x.mean()
    a = a * (np.hanning(wd)[None] if side in "NS" else np.hanning(h)[:, None])
    n = 1 << int(math.ceil(math.log2(max(h, wd))))
    return np.abs(np.fft.fftshift(np.fft.fft2(a, s=(n, n)))) ** 2, n


def _parabola(lo, c, hi):
    """The vertex offset (steps, within half a step) of the parabola through three equally spaced values."""
    den = lo - 2 * c + hi
    return float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5)) if den < 0 else 0.0


def sheet_turn(a, ma, pha, b, mb, phb, side_a, side_b):
    """B's rotation th (radians, as in `sim`) and size r on A, from ONE comparison of the two whole sheets' faded
    Fourier magnitudes (see the module): A faded from side_a, B from side_b; one 2-D correlation of the two log-polar
    magnitudes, its highest point, a parabola on each axis.  pha, phb: each frame's angle, degrees clockwise.  Returns
    (th, r, info): info holds the correlation C (size step x angle step), the peak's place and height, the angular
    profiles (each log-polar magnitude summed over frequency)."""
    xa, _ = weighted(a, ma, pha, side_a)
    xb, _ = weighted(b, mb, phb, side_b)
    Pa, na = edge_power(xa, side_a)
    Pb, nb = edge_power(xb, side_b)
    theta = fingerprint.grids(1)[0]
    # frequencies, cycles per working px: from LOW_CELLS cycles across the larger transform to the half-sample limit
    # (as fingerprint.scan_log_polar); B's stops SIZE_SPAN steps short of A's at each end
    rho = np.arange(math.log(LOW_CELLS / max(na, nb)), math.log(0.5), fingerprint.D_RHO)
    LA = fingerprint.log_polar(Pa, na, 1.0, rho, theta)
    LB = fingerprint.log_polar(Pb, nb, 1.0, rho[SIZE_SPAN:len(rho) - SIZE_SPAN], theta)
    C = fingerprint.surface(LA, LB)
    k, t = (int(v) for v in np.unravel_index(int(np.argmax(C)), C.shape))
    nt = C.shape[1]
    ft = t + _parabola(C[k, (t - 1) % nt], C[k, t], C[k, (t + 1) % nt])
    fk = k + (_parabola(C[k - 1, t], C[k, t], C[k + 1, t]) if 0 < k < C.shape[0] - 1 else 0.0)
    deg = (ft * fingerprint.D_THETA + 90.0) % 180.0 - 90.0      # a magnitude's angle is known mod a half turn
    th = -math.radians(deg)
    r = math.exp((SIZE_SPAN - fk) * fingerprint.D_RHO)     # B larger on A = B's frequencies lower on A
    return th, r, {"C": C, "k": k, "t": t, "height": float(C[k, t]), "theta_deg": np.degrees(theta),
                   "profile_a": LA.sum(0), "profile_b": LB.sum(0),
                   "border": k in (0, C.shape[0] - 1)}     # highest point on the size range's first or last row


# ---------------------------------------------------------------- one pair: one match map at the measured turn

def phase_surface(a, ma, bw, mw, mu_b):
    """Phase correlation at every shift t' (indexed as `Overlap`): the mean-removed pictures (kept share x (street
    chance - the sheet's own mean), 0 outside the kept frame), zero-padded as `Overlap` (every shift distinct);
    cross-power spectrum F(A) F(B' reversed) (= F(A) conj(F(B')) times the reversal's known phase, so the shift
    convention is `Overlap`'s), each frequency divided by its own magnitude (below PHASE_FLOOR of the largest: 0),
    inverse FFT.  No window."""
    ha, wa = a.shape
    hb, wb = bw.shape
    s = (sfft.next_fast_len(ha + hb - 1, real=True), sfft.next_fast_len(wa + wb - 1, real=True))
    ma64 = np.asarray(ma, np.float64)
    xa = ma64 * (np.asarray(a, np.float64) - float((ma64 * a).sum() / ma64.sum()))
    xb = mw * (bw - mu_b)
    C = sfft.rfft2(xa, s, workers=WORKERS) * sfft.rfft2(xb[::-1, ::-1], s, workers=WORKERS)
    mag = np.abs(C)
    C = np.where(mag > PHASE_FLOOR * mag.max(), C / np.maximum(mag, 1e-300), 0.0)
    return sfft.irfft2(C, s, workers=WORKERS)[:ha + hb - 1, :wa + wb - 1]


def agreement(a, ma, bw, mw):
    """The owner's street/blank agreement at every shift t' (indexed as `Overlap`): 2 S_AB / (S_A + S_B), S_AB = sum
    over the overlap of pA pB, S_A = sum of pA over B's kept paper, S_B = sum of pB over A's kept paper; p = kept share x
    street chance (0 outside the kept frame).  The share of the overlap's street ink that lies on the other sheet's
    street ink; 0 where the overlap holds no ink (below AGREE_FLOOR of the largest S_A + S_B)."""
    ha, wa = a.shape
    hb, wb = bw.shape
    s = (sfft.next_fast_len(ha + hb - 1, real=True), sfft.next_fast_len(wa + wb - 1, real=True))
    rv = (slice(None, None, -1), slice(None, None, -1))
    ma64 = np.asarray(ma, np.float64)
    pa = ma64 * np.asarray(a, np.float64)
    pb = mw * bw
    Fpa, Fma = (sfft.rfft2(x, s, workers=WORKERS) for x in (pa, ma64))
    Fpb, Fmb = (sfft.rfft2(x[rv], s, workers=WORKERS) for x in (pb, mw))
    S_ab, S_a, S_b = (sfft.irfft2(X, s, workers=WORKERS)[:ha + hb - 1, :wa + wb - 1]
                      for X in (Fpa * Fpb, Fpa * Fmb, Fma * Fpb))
    den = S_a + S_b
    ok = den > AGREE_FLOOR * den.max()
    return np.where(ok, 2.0 * S_ab / np.where(ok, den, 1.0), 0.0)


def side_dirs(phi_cw, side):
    """A's outward normal n of `side` and the direction e along that side, for a frame turned phi_cw degrees clockwise
    (as `edge_weight`)."""
    ph = math.radians(phi_cw)
    u = np.array([math.cos(ph), math.sin(ph)])
    v = np.array([-math.sin(ph), math.cos(ph)])
    return {"N": -v, "S": v, "W": -u, "E": u}[side], (u if side in "NS" else v)


def depth_at(par, t):
    """Depth share at shift t' (x, y): how far B reaches into A across A's joining side / the smaller depth."""
    t = np.asarray(t, float)
    return (par["smax_a"] - (par["smin_b"] + t[..., 0] * par["n"][0] + t[..., 1] * par["n"][1])) / par["Dmin"]


def breadth_depth(s, ma, mw, phi_a, side_a):
    """The breadth/depth factor over every shift (indexed as `Overlap`): b(d) = the overlap's length along A's joining
    side / the shorter of the two kept frames' extents along it; t(d) = how far B reaches into A across that side /
    the smaller of the two kept frames' depths across it (projections of the kept px, kept share over half, on A's
    frame-turned side directions); factor = clip(b (1 - t), 0, 1).  Returns (factor, par)."""
    n, e = side_dirs(phi_a, side_a)
    ya, xa = np.nonzero(ma > 0.5)
    yb, xb = np.nonzero(mw > 0.5)
    pna, pea = xa * n[0] + ya * n[1], xa * e[0] + ya * e[1]
    pnb, peb = xb * n[0] + yb * n[1], xb * e[0] + yb * e[1]
    par = {"n": n, "e": e, "smax_a": float(pna.max()), "smin_b": float(pnb.min()),
           "Dmin": float(min(pna.max() - pna.min(), pnb.max() - pnb.min())),
           "amin_e": float(pea.min()), "amax_e": float(pea.max()), "bmin_e": float(peb.min()),
           "bmax_e": float(peb.max())}
    par["Lmin"] = min(par["amax_e"] - par["amin_e"], par["bmax_e"] - par["bmin_e"])
    H, W = s.N.shape
    ty = (np.arange(H) - s.off[1])[:, None]
    tx = (np.arange(W) - s.off[0])[None, :]
    se = tx * e[0] + ty * e[1]
    b = np.clip(np.minimum(par["amax_e"], par["bmax_e"] + se) - np.maximum(par["amin_e"], par["bmin_e"] + se),
                0.0, None) / par["Lmin"]
    t = (par["smax_a"] - (par["smin_b"] + tx * n[0] + ty * n[1])) / par["Dmin"]
    return np.clip(b * (1.0 - t), 0.0, 1.0), par


def surface_at(a, ma, b, mb, side_a, th, r, phi_a):
    """The match map of A and B turned by th and sized by r, at every shift: (Overlap with .score and .depth_par, B's
    offset o in the turned picture, A's side rule's half-plane).  score = phase correlation x agreement x the
    breadth/depth factor (`breadth_depth`) where the overlap is placeable, -inf elsewhere."""
    bw, mw, o = warp(b, mb, r, th)
    s = Overlap(a, ma, bw, mw)
    hp = half_plane(s, r * (rot(th) @ centroid(mb)) + o, centroid(ma), side_a)
    score = np.where(s.N > 0, phase_surface(a, ma, bw, mw, float((mb * b).sum() / mb.sum())), -np.inf)
    f, s.depth_par = breadth_depth(s, ma, mw, phi_a, side_a)
    s.score = np.where(np.isfinite(score), score * agreement(a, ma, bw, mw) * f, score)
    return s, o, hp


def surface_for(ev, a, ma, b, mb, side_a, th, r, phi_a):
    """The pair's match map by evidence ev.  "lines": `surface_at` on the street-line pictures a, b.  "edge": a = (A's
    boundary-crossing picture for side_a, A's crossing picture), b = (B's crossing picture, B's boundary-crossing
    picture for side_b): `surface_at`(A boundary, B all) + `surface_at`(A all, B boundary), added shift for shift (one
    warp of B's mask, so the same shift coordinates); a shift unplaceable (-inf) in one map counts 0 there, in both
    -inf.  Returns (Overlap with .score, .N = the larger N of the two, .depth_par; o; half-plane)."""
    if ev == "lines":
        return surface_at(a, ma, b, mb, side_a, th, r, phi_a)
    s1, o, hp = surface_at(a[0], ma, b[0], mb, side_a, th, r, phi_a)
    s2, _, _ = surface_at(a[1], ma, b[1], mb, side_a, th, r, phi_a)
    f1, f2 = np.isfinite(s1.score), np.isfinite(s2.score)
    s1.score = np.where(f1 | f2, np.where(f1, s1.score, 0.0) + np.where(f2, s2.score, 0.0), -np.inf)
    s1.N = np.maximum(s1.N, s2.N)
    return s1, o, hp


def pair(a, ma, pha, b, mb, phb, side, peak_r, side_b=None):
    """Join B onto A (see the module); pha, phb: the frames' angles (degrees clockwise); side: where B lies on A's
    row, side_b: where A lies on B's row (None: the opposite of side).  Returns dict: sim (the top's), peaks [{sim,
    turn, ratio, score, N, centre}] (the top and the runner-up, best first; empty when the map has no positive spot
    on A's side), turn, ratio, cb, ca, the rotation measurement's info, allowed_n, seconds (turn, surface, total)."""
    side_b = OPP[side] if side_b is None else side_b
    t0 = time.perf_counter()
    th, r, info = sheet_turn(a, ma, pha, b, mb, phb, side, side_b)
    t1 = time.perf_counter()
    s, o, hp = surface_at(a, ma, b, mb, side, th, r, pha)
    cb = centroid(mb)
    plist = []
    for fi, fj, _, i, j in peaks(s.score, hp, peak_r, k=2):
        sim = (r, th, o + s.shift_of((fi, fj)))
        plist.append({"sim": sim, "turn": th, "ratio": r, "score": float(s.score[i, j]), "N": float(s.N[i, j]),
                      "centre": apply_sim(sim, cb[None])[0]})
    t2 = time.perf_counter()
    return {"sim": plist[0]["sim"] if plist else None, "peaks": plist, "turn": th, "ratio": r,
            "cb": cb, "ca": centroid(ma), "turn_info": info, "seconds_turn": t1 - t0,
            "allowed_n": int(np.count_nonzero(hp & np.isfinite(s.score))),   # shifts the side rule allows (working px^2)
            "seconds_surface": t2 - t1, "seconds": t2 - t0}


def pair_at(a, ma, b, mb, side, peak_r, th, r, phi_a, ev="lines"):
    """The match map of B on A at a GIVEN rotation th and size r (the solved sheets'; nothing measured here), its top
    and runner-up: `pair` without `sheet_turn`; ev: the evidence (`surface_for`).  Returns the same dict less the
    rotation measurement."""
    t0 = time.perf_counter()
    s, o, hp = surface_for(ev, a, ma, b, mb, side, th, r, phi_a)
    cb = centroid(mb)
    plist = []
    for fi, fj, _, i, j in peaks(s.score, hp, peak_r, k=2):
        sim = (r, th, o + s.shift_of((fi, fj)))
        plist.append({"sim": sim, "turn": th, "ratio": r, "score": float(s.score[i, j]), "N": float(s.N[i, j]),
                      "centre": apply_sim(sim, cb[None])[0]})
    t1 = time.perf_counter()
    return {"sim": plist[0]["sim"] if plist else None, "peaks": plist, "turn": th, "ratio": r, "cb": cb,
            "ca": centroid(ma), "allowed_n": int(np.count_nonzero(hp & np.isfinite(s.score))),
            "seconds_surface": t1 - t0, "seconds": t1 - t0}


# ---------------------------------------------------------------- the year: least squares and loops

def solve_shift(sheets, edges, root, rs):
    """Positions only: each sheet's rotation and size fixed (rs {sheet: (r, th)}), its shift t solved by weighted least
    squares from every edge {a, b, sim, pts, w} (x_a = sim x_b, sim's rotation and size = the sheets' relative ones):
    world_a(sim(x)) = world_b(x) for all x reduces to t_b - t_a = r_a R(th_a) t_sim, one 2-vector equation per edge,
    weight w (default 1); root's t = 0.  Returns {sheet: sim} and per edge the RMS residual (working px) at its pts."""
    free = [s for s in sheets if s != root]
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
    res = []
    for e in edges:
        d = apply_sim(out[e["a"]], apply_sim(e["sim"], e["pts"])) - apply_sim(out[e["b"]], e["pts"])
        res.append(float(np.sqrt(np.mean(np.sum(d * d, 1)))))
    return out, res



def overlap_points(ma, mb, sim, stride_px):
    """Points (B px) where B, placed on A by sim, has kept paper over A's kept paper (each block's kept share over
    half: the majority rule), every stride_px-th of them in row-major order; and their count before striding."""
    ys, xs = np.nonzero(mb > 0.5)
    p = np.stack([xs, ys], 1).astype(float)
    q = apply_sim(sim, p)
    qi = np.round(q).astype(int)
    h, w = ma.shape
    ok = (qi[:, 0] >= 0) & (qi[:, 0] < w) & (qi[:, 1] >= 0) & (qi[:, 1] < h)
    ok[ok] = ma[qi[ok, 1], qi[ok, 0]] > 0.5
    return p[ok][::stride_px], int(ok.sum())


def solve(sheets, edges, root):
    """Least-squares similarity per sheet into root's frame from every edge {a, b, sim, pts, w} (x_a = sim x_b at the
    edge's points, B px), edge weight w (default 1).  Returns {sheet: sim} and per edge the RMS residual (working px,
    root frame)."""
    free = [s for s in sheets if s != root]
    col = {s: 4 * i for i, s in enumerate(free)}
    rows, rhs = [], []

    def put(row, s, coef, sign):            # coef: (ca, cb, ctx, cty) for params (a, b, tx, ty)
        if s == root:
            return sign * (coef[0] * 1.0)   # root's a = 1, b = 0, t = 0
        for k in range(4):
            row[col[s] + k] += sign * coef[k]
        return 0.0

    for e in edges:
        p = e["pts"]
        q = apply_sim(e["sim"], p)
        wgt = math.sqrt(e.get("w", 1.0) / len(p))
        for (qx, qy), (px, py) in zip(q, p):
            for comp in (0, 1):
                row = np.zeros(4 * len(free))
                # S(x) = (a x - b y + tx, b x + a y + ty)
                ca = (qx, -qy, 1, 0) if comp == 0 else (qy, qx, 0, 1)
                cb = (px, -py, 1, 0) if comp == 0 else (py, px, 0, 1)
                c = put(row, e["a"], ca, 1.0) + put(row, e["b"], cb, -1.0)
                rows.append(row * wgt)
                rhs.append(-c * wgt)
    x = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    out = {root: (1.0, 0.0, np.zeros(2))}
    for s in free:
        a_, b_, tx, ty = x[col[s]:col[s] + 4]
        out[s] = (math.hypot(a_, b_), math.atan2(b_, a_), np.array([tx, ty]))
    res = []
    for e in edges:
        d = apply_sim(out[e["a"]], apply_sim(e["sim"], e["pts"])) - apply_sim(out[e["b"]], e["pts"])
        res.append(float(np.sqrt(np.mean(np.sum(d * d, 1)))))
    return out, res


def relative(world, a, b):
    """The similarity x_a = T x_b implied by the year's sheets' similarities into one frame."""
    return matrix_sim(np.linalg.inv(sim_matrix(world[a])) @ sim_matrix(world[b]))


def loop_closure(cycle, edge_sim, pts_of):
    """Compose the pairs round `cycle` [n0, n1, ..., n0's predecessor]: the RMS displacement (working px) of n0's
    overlap points with its two loop neighbours after going round.  edge_sim(a, b): x_a = T x_b."""
    m = np.eye(3)
    k = len(cycle)
    for i in range(k):
        m = m @ sim_matrix(edge_sim(cycle[i], cycle[(i + 1) % k]))
    p = pts_of(cycle[0], cycle[1], cycle[-1])
    q = (p @ m[:2, :2].T) + m[:2, 2]
    return float(np.sqrt(np.mean(np.sum((q - p) ** 2, 1))))
