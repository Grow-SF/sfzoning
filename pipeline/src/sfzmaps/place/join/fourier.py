"""Join two neighbouring sheets print to print, and a year of them into one stiff frame.

Coordinates: image (x = column, y = row, y down), working px.  A similarity `sim` = (r, th, t): x_A = r R(th) x_B + t,
R(th) = [[cos, -sin], [sin, cos]] in image coordinates (a positive th turns B clockwise as seen on the page).

Sides are each sheet's own: side_a is where B lies as A's row of the neighbour table says, side_b where A lies as B's
row says (on the early atlases a diagonal section has, e.g., 9 on 8's east side while 8 is on 9's north side).

The rotation between the two sheets, measured once at unit working scale, never searched (`sheet_turn`, the owner's
form): each WHOLE sheet's street picture, its mean inside the kept frame removed, is weighted so that it is full at its
own joining side and fades away from it: w(t) = (1 + cos(pi t / FADE)) / 2 for t <= FADE, 0 beyond, t = the distance
from the kept frame's joining side as a share of the kept frame's depth across that side (measured square to the
frame's own sides, which may sit tilted on the page by the frame cut's angle).  A Hann window along the joining side,
none across it (the weight is the fade there).  Both Fourier magnitudes on (log frequency, angle)
(`fingerprint.log_polar`, Reddy & Chatterji 1996): one correlation of the two at equal log frequencies (`r = 1.0`,
never fitting a free scale across disjoint neighbourhoods) gives the 1-D angle correlation curve `C[0]` and its
highest point inside `|deg| <= TURN_MAX_DEG` (parabola refined).
The match map at the solved rotation and unit working scale, every shift at once (`surface_for`):
- `lines` (`surface_at`, overlapping sheets): phase correlation (`phase_surface`) x street-ink agreement (`agreement`)
  x `depth_weight` (`clip(1 - t, 0, 1)` along the joining side's normal, no along-side breadth penalty);
- `frontier` (`frontier_surface`, abutting sheets): two-channel unit-norm FFT cross-correlation of each sheet's outer
  street frontier `F` and zero-mean inward-arriving perpendicular-street density `T` (`frontier_pics`) on its joining
  side; no phase whitening, no empty-frame denominator dilution.
Both enforce A's side rule (`half_plane`: B's kept centre must lie beyond A's kept centre on side_a).  The pair hands
over its top and runner-up peaks (`peaks`) and (with `keep_map=True`) the float32 match map for Step 3.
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
TURN_MAX_DEG = 60.0   # measure-definition: way_up resolves quarter turns (mod 90 deg), so a north-up pair's relative
                      # turn lies strictly inside a quarter turn; 60 deg excludes +-90 deg grid-symmetry aliases while
                      # keeping diagonal sections (~45-55 deg)
SCALE_MAX = 1.25      # measure-definition: max photocopy/scan zoom ratio (25%) checked in one 2-D log-polar FFT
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
    """B's rotation th (radians, as in `sim`) on A at unit working scale (r = 1.0), from ONE comparison of the two
    whole sheets' faded Fourier magnitudes (see the module): A faded from side_a, B from side_b; one 2-D correlation
    of the two log-polar magnitudes over |log r| <= log(SCALE_MAX) gives the unit-scale 1-D angle correlation curve
    `C[0]` (highest point inside |deg| <= TURN_MAX_DEG, parabola refined) plus the 1-D log-scale consensus profile
    `scale_profile` used to detect photocopy-zoomed pages.  pha, phb: each frame's angle, degrees clockwise.
    Returns (th, 1.0, info)."""
    xa, _ = weighted(a, ma, pha, side_a)
    xb, _ = weighted(b, mb, phb, side_b)
    Pa, na = edge_power(xa, side_a)
    Pb, nb = edge_power(xb, side_b)
    theta = fingerprint.grids(1)[0]
    # frequencies, cycles per working px: from LOW_CELLS cycles across the larger transform to the half-sample limit
    rho_lo = math.log(LOW_CELLS / max(na, nb))
    rho = np.arange(rho_lo, math.log(0.5), fingerprint.D_RHO)
    if len(rho) == 0:
        z = np.zeros(len(theta), dtype=np.float32)
        return 0.0, 1.0, {"C": z[None, :], "k": 0, "t": 0, "height": 0.0,
                          "theta_deg": np.degrees(theta), "profile_a": z, "profile_b": z.copy(),
                          "scale_profile": np.array([0.0], dtype=np.float32), "pad_k": 0,
                          "dlr_2d": 0.0, "h_2d": 0.0, "C2": None, "border": False}
    LA = fingerprint.log_polar(Pa, na, 1.0, rho, theta)
    LB = fingerprint.log_polar(Pb, nb, 1.0, rho, theta)
    C = fingerprint.surface(LA, LB)
    row = C[0]
    nt = len(row)
    angs = (np.arange(nt) * fingerprint.D_THETA + 90.0) % 180.0 - 90.0
    band = np.abs(angs) <= TURN_MAX_DEG
    t = int(np.argmax(np.where(band, row, -np.inf)))
    ft = t + _parabola(row[(t - 1) % nt], row[t], row[(t + 1) % nt])
    deg = (ft * fingerprint.D_THETA + 90.0) % 180.0 - 90.0      # a magnitude's angle is known mod a half turn
    th = -math.radians(deg)
    pad_k = int(round(math.log(SCALE_MAX) / fingerprint.D_RHO))
    if len(rho) <= pad_k + 4:
        pad_k = 0
        scale_profile = np.array([float(row[t])], dtype=np.float32)
        dlr_2d, h_2d, C2_out = 0.0, float(row[t]), None
    else:
        rho_sub = rho[:-pad_k]
        rho_pad = np.arange(rho_sub[0] - pad_k * fingerprint.D_RHO,
                            rho_sub[-1] + (pad_k + 0.5) * fingerprint.D_RHO, fingerprint.D_RHO)
        LA_pad = fingerprint.log_polar(Pa, na, 1.0, rho_pad, theta)
        C2 = fingerprint.surface(LA_pad, LB[:-pad_k])
        scale_profile = C2[:, band].max(axis=1).astype(np.float32)
        sub2 = np.where(band[None, :], C2, -np.inf)
        k2, t2 = np.unravel_index(int(np.argmax(sub2)), sub2.shape)
        fk = float(k2)
        if 0 < k2 < C2.shape[0] - 1:
            fk += _parabola(float(C2[k2 - 1, t2]), float(C2[k2, t2]), float(C2[k2 + 1, t2]))
        dlr_2d = -(fk - pad_k) * fingerprint.D_RHO              # log(r_b / r_a)
        h_2d = float(C2[k2, t2])
        C2_out = C2.astype(np.float32)
    return th, 1.0, {"C": C, "k": 0, "t": t, "height": float(row[t]),
                     "theta_deg": np.degrees(theta), "profile_a": LA.sum(0), "profile_b": LB.sum(0),
                     "scale_profile": scale_profile, "pad_k": pad_k,
                     "dlr_2d": dlr_2d, "h_2d": h_2d, "C2": C2_out, "border": False}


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


def depth_weight(s, ma, mw, phi_a, side_a):
    """Shallow-overlap depth preference over every shift (indexed as `Overlap`): t(d) = how far B reaches into A
    across A's joining side / the smaller of the two kept frames' depths across it; factor = clip(1 - t, 0, 1).
    Does NOT penalise narrow along-side overlap (staggered neighbours like 8-9 or diagonal sections).  Returns
    (factor, par)."""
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
    t = (par["smax_a"] - (par["smin_b"] + tx * n[0] + ty * n[1])) / par["Dmin"]
    return np.clip(1.0 - t, 0.0, 1.0), par


def frontier_pics(pic, mask, margin, stub_len=None):
    """Per side {N, S, E, W}: a 2-channel outer street-frontier feature `(F, T)` for abutting sheets:
    - `F`: the outer street frontier — every street px (`pic > 0` inside `mask > 0.5`) with no street px strictly more
      than `margin` working px further toward that side (one cumulative sum per side);
    - `T`: the zero-mean inward-arriving perpendicular-street density over `[margin + 1 .. margin + stub_len]` working
      px behind the frontier (default `stub_len = 4 * margin`, four street widths inward), projected onto the frontier
      pixels (`inward - mean(inward[front])`).  Positive at arriving perpendicular street T-junctions and double-width
      boulevards, negative across mid-block gaps; removes the flat along-seam translation plateau of straight boundary
      streets without biasing the across-seam shift."""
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
                hi = np.clip(idx - k + 1, 0, n)
                lo = np.clip(idx - k - stub_len + 1, 0, n)
            else:
                lo = np.clip(idx + k, 0, n)
                hi = np.clip(idx + k + stub_len, 0, n)
            inward = ((cs_p[:, hi] - cs_p[:, lo]) if ax == 1 else (cs_p[hi, :] - cs_p[lo, :])) / stub_len
            mu = float(inward[front].mean())
            T = np.where(front, inward - mu, 0.0).astype(np.float32)
        else:
            T = np.zeros_like(F)
        out[side] = (F, T)
    return out


def surface_at(a, ma, b, mb, side_a, th, r, phi_a):
    """The overlapping-streets match map of A and B turned by th and sized by r, at every shift: (Overlap with
    .score, .agree and .depth_par, B's offset o in the turned picture, A's side rule's half-plane).
    score = phase correlation x street-ink agreement x shallow-depth weight (`depth_weight`) where placeable,
    -inf elsewhere."""
    bw, mw, o = warp(b, mb, r, th)
    s = Overlap(a, ma, bw, mw)
    hp = half_plane(s, r * (rot(th) @ centroid(mb)) + o, centroid(ma), side_a)
    ph = phase_surface(a, ma, bw, mw, float((mb * b).sum() / mb.sum()))
    ag = agreement(a, ma, bw, mw)
    f, s.depth_par = depth_weight(s, ma, mw, phi_a, side_a)
    s.agree = ag
    s.score = np.where(s.N > 0, ph * ag * f, -np.inf)
    return s, o, hp


class _FrontierSurface:
    """Minimal shift-indexed map matching `Overlap`'s interface for `frontier_surface`."""

    def __init__(self, score, N, off, depth_par):
        self.score = score
        self.agree = score
        self.N = N
        self.off = off
        self.depth_par = depth_par

    def shift_of(self, ij):
        return np.array([ij[1], ij[0]], float) - self.off

    def index_of(self, t):
        return np.array([t[1], t[0]], float) + self.off[::-1]


def frontier_surface(fa, ma, fb, mb, side_a, th, r, phi_a):
    """The abutting-boundary match map of A's outer street frontier on side_a against B's outer street frontier on
    side_b (turned by th and sized by r), at every shift via normalised FFT cross-correlation.  Accepts either a
    2-channel `(F, T)` tuple from `frontier_pics` (outer street curve `F` + zero-mean inward-arriving perpendicular
    street density `T` projected onto `F`, combined as the unit-norm cosine similarity `0.5 * (cc_F + cc_T)`) or a
    single-channel `F` array.  `agree` stores the pure street-ink frontier overlap `cc_F` (directly comparable to
    `lines` street-ink agreement for `evidence=auto`)."""
    fa_f, fa_t = fa if isinstance(fa, tuple) else (fa, None)
    fb_f, fb_t = fb if isinstance(fb, tuple) else (fb, None)
    fb_w, mw, o = warp(fb_f, mb, r, th)
    fa64 = np.asarray(fa_f, np.float64)
    fb64 = np.asarray(fb_w, np.float64)
    ha, wa = fa64.shape
    hb, wb = fb64.shape
    off = np.array([wb - 1, hb - 1], float)
    sz = (sfft.next_fast_len(ha + hb - 1, real=True), sfft.next_fast_len(wa + wb - 1, real=True))

    def _ncc(x, y):
        nm = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
        if nm <= 0.0:
            return np.zeros((ha + hb - 1, wa + wb - 1), np.float64), False
        cc_xy = sfft.irfft2(
            sfft.rfft2(x, sz, workers=WORKERS) * sfft.rfft2(y[::-1, ::-1], sz, workers=WORKERS),
            sz, workers=WORKERS,
        )[:ha + hb - 1, :wa + wb - 1] / nm
        return cc_xy, True

    cc_f, _ = _ncc(fa64, fb64)
    if fa_t is not None and fb_t is not None:
        tb_w, _, _ = warp(fb_t, mb, r, th)
        cc_t, has_t = _ncc(np.asarray(fa_t, np.float64), np.asarray(tb_w, np.float64))
        cc = 0.5 * (cc_f + cc_t) if has_t else cc_f
    else:
        cc = cc_f
    ma64 = np.asarray(ma, np.float64)
    mw64 = np.asarray(mw, np.float64)
    ov = sfft.irfft2(sfft.rfft2(ma64, sz, workers=WORKERS) * sfft.rfft2(mw64[::-1, ::-1], sz, workers=WORKERS),
                     sz, workers=WORKERS)[:ha + hb - 1, :wa + wb - 1]
    ov = np.where(ov > AGREE_FLOOR * max(float(ov.max()), 1e-12), ov, 0.0)
    dummy = type("_S", (), {"N": ov, "off": off})()
    hp = half_plane(dummy, r * (rot(th) @ centroid(mb)) + o, centroid(ma), side_a)
    _, dpar = depth_weight(dummy, ma, mw, phi_a, side_a)
    valid = (ov > 0.0) & (cc_f > AGREE_FLOOR) & (cc > AGREE_FLOOR)
    score = np.where(valid, cc, -np.inf)
    surf = _FrontierSurface(score, ov, off, dpar)
    surf.agree = np.where(valid, cc_f, 0.0)
    return surf, o, hp


def surface_for(ev, a, ma, b, mb, side_a, th, r, phi_a):
    """The pair's match map by evidence ev: 'lines' (2-D overlapping street interiors) or 'frontier' (1-D abutting
    outer street frontiers)."""
    if ev == "frontier":
        return frontier_surface(a, ma, b, mb, side_a, th, r, phi_a)
    return surface_at(a, ma, b, mb, side_a, th, r, phi_a)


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


def pair_at(a, ma, b, mb, side, peak_r, th, r, phi_a, ev="lines", keep_map=False):
    """The match map of B on A at a GIVEN rotation th and size r (the solved sheets'; nothing measured here), its top
    and runner-up: `pair` without `sheet_turn`; ev: the evidence (`surface_for`).  When `keep_map` is True, also
    returns the float32 match surface and shift metadata so Step 3 can re-read directly without recomputing FFTs."""
    t0 = time.perf_counter()
    s, o, hp = surface_for(ev, a, ma, b, mb, side, th, r, phi_a)
    cb = centroid(mb)
    plist = []
    for fi, fj, _, i, j in peaks(s.score, hp, peak_r, k=2):
        sim = (r, th, o + s.shift_of((fi, fj)))
        plist.append({"sim": sim, "turn": th, "ratio": r, "score": float(s.score[i, j]),
                      "agree": float(s.agree[i, j]), "N": float(s.N[i, j]),
                      "centre": apply_sim(sim, cb[None])[0]})
    t1 = time.perf_counter()
    out = {"sim": plist[0]["sim"] if plist else None, "peaks": plist, "turn": th, "ratio": r, "cb": cb,
           "ca": centroid(ma), "allowed_n": int(np.count_nonzero(hp & (s.N > 0))),
           "seconds_surface": t1 - t0, "seconds": t1 - t0}
    if keep_map:
        out["map"] = {
            "score": np.where(np.isfinite(s.score) & (s.score > 0), s.score, 0.0).astype(np.float32),
            "agree": np.where(np.isfinite(s.agree) & (s.agree > 0), s.agree, 0.0).astype(np.float32),
            "hp": np.array(hp, dtype=bool),
            "off": s.off.copy(),
            "o": o.copy(),
            "depth_par": s.depth_par,
        }
    return out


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
        pts = e["pts"]
        if len(pts):
            d = apply_sim(out[e["a"]], apply_sim(e["sim"], pts)) - apply_sim(out[e["b"]], pts)
            res.append(float(np.sqrt(np.mean(np.sum(d * d, 1)))))
        else:
            res.append(float("nan"))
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
        pts = e["pts"]
        if len(pts):
            d = apply_sim(out[e["a"]], apply_sim(e["sim"], pts)) - apply_sim(out[e["b"]], pts)
            res.append(float(np.sqrt(np.mean(np.sum(d * d, 1)))))
        else:
            res.append(float("nan"))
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
