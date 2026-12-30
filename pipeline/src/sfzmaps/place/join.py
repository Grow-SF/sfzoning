"""Sheet joiner (`sfzmaps.place.join`): stitch a series' scanned sheets into one citywide frame.

Steps 1-6 (called by `sfzmaps.place.warp.place_series`, or standalone via
`uv run --project pipeline python -m sfzmaps.place.join <series>`):
1. Pairwise log-polar rotation spectra + global rotation EM (`sheet_turn`, `solve_turns`)
2. Coarse street-grid anchoring against `today.npz` (`CityIndex`, `anchor_series`)
3. Pairwise match maps — overlapping `lines` + abutting `frontier` — and evidence choice (`pair_at`, `select_anchored_evidence`)
4. Global translation mixture + 2-D consensus (`solve_mixture`)
5. Full-resolution crossing match-and-solve refinement (`match_crossings`, `solve_held`)
6. Whole-group rigid world placement (`place_group`) -> `placement-<series>.json` and optional previews.

Coordinates inside Steps 1-5 are y-down image pixels `(x, y)` where `sim = (r, th, t)` maps
`x_a = r * R(th) @ x_b + t` (positive `th` rotates B clockwise on screen). Step 6 outputs a
per-sheet `Similarity` mapping original scan pixels to EPSG:2227 feet.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import fft as sfft, ndimage
from scipy.spatial import cKDTree
from scipy.special import expit

from sfzmaps import config
from sfzmaps.place import data as place_data
from sfzmaps.place.data import Similarity
from sfzmaps.place.streets import series_sheets


# ================================================================ Pairwise matching & 2-D geometry

WORKERS = 1          # One FFT thread per pair (pairs run across a thread pool)
D_THETA = 0.5        # Angle step in log-polar rotation spectra (degrees)
D_RHO = 0.005        # Log-frequency step in log-polar spectra (~0.5%)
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


def _log_polar(P: np.ndarray, n: int, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Resample `sqrt(P)` on `(rho, theta)` and normalize each frequency ring by its angular median."""
    f = np.exp(rho)[:, None] * n
    rows, cols = n / 2 + f * np.sin(theta)[None], n / 2 + f * np.cos(theta)[None]
    A = np.sqrt(ndimage.map_coordinates(P, [rows, cols], order=1, mode="constant"))
    A = A / np.maximum(np.median(A, 1, keepdims=True), 1e-12) - 1.0
    return np.clip(A, 0.0, None)


def _log_polar_surface(LPs: np.ndarray, LPm: np.ndarray) -> np.ndarray:
    """Normalized 2-D FFT correlation between two equal-grid log-polar spectra."""
    n_s, n_m, n_t = len(LPs), len(LPm), LPs.shape[1]
    Fs2 = np.fft.fft(np.conj(np.fft.rfft(LPs, axis=1)), axis=0)
    A = np.zeros((n_s, n_t // 2 + 1), complex)
    A[:n_m] = np.fft.rfft(LPm, axis=1)
    G = np.fft.ifft(np.conj(np.fft.fft(np.conj(A), axis=0)) * Fs2, axis=0)[:n_s - n_m + 1]
    C = np.fft.irfft(G, n_t, axis=1)
    e_s = np.concatenate([[0.0], np.cumsum((LPs ** 2).sum(1))])
    e_m = float((LPm ** 2).sum())
    k = np.arange(n_s - n_m + 1)
    return C / np.sqrt(np.maximum(e_m * (e_s[k + n_m] - e_s[k]), 1e-30))[:, None]


def sheet_turn(a, ma, pha, b, mb, phb, side_a, side_b):
    """Measure B's relative rotation and working-grid scale ratio on A via 2-D log-polar FFT correlation.
    Returns `(th_rad, {"C": surface, "curve": row, "height": peak_height, "ratio": r_est, "ratio_height": r_height})`."""
    Pa, na = _faded_power(a, ma, pha, side_a)
    Pb, nb = _faded_power(b, mb, phb, side_b)
    theta = np.radians(np.arange(0, 180, D_THETA))
    rho = np.arange(math.log(LOW_CELLS / max(na, nb)), math.log(0.5), D_RHO)
    if len(rho) == 0:
        return 0.0, {"C": np.zeros((1, len(theta)), dtype=np.float32), "curve": np.zeros(len(theta), dtype=np.float32),
                     "height": 0.0, "ratio": 1.0, "ratio_height": 0.0}
    LA = _log_polar(Pa, na, rho, theta)
    LB = _log_polar(Pb, nb, rho, theta)
    # Slide LB across +-k_rho log-frequency bins (~0.80x..1.25x scale) so mixed-DPI pairs recover both turn and scale.
    # Because f_b = r * f_a => rho_a = rho_b - log(r), row k aligns rho_a = rho_b + (k - k_rho) * D_RHO => r = exp((k_rho - k) * D_RHO).
    k_rho = min(int(round(0.22 / D_RHO)), max(0, (len(rho) - 32) // 4))
    LB_m = LB[k_rho:len(rho) - k_rho] if k_rho > 0 else LB
    C = _log_polar_surface(LA, LB_m)
    nt = C.shape[1]
    angs = (np.arange(nt) * D_THETA + 90.0) % 180.0 - 90.0
    in_band = np.abs(angs) <= TURN_MAX_DEG
    # Prefer unit working scale `C[k_rho]` unless a scale-shifted row beats it decisively (>= 1.25x,
    # e.g. mixed-DPI scans whose frequency rings miss at r=1 and snap into 2-5x resonance at the true ratio).
    row0 = C[k_rho]
    t0 = int(np.argmax(np.where(in_band, row0, -np.inf)))
    h0 = float(row0[t0])

    C_band = np.where(in_band[None, :], C, -np.inf)
    k_best, t_best = np.unravel_index(int(np.argmax(C_band)), C.shape)
    k_best, t_best = int(k_best), int(t_best)
    h_best = float(C[k_best, t_best])
    fk = float(k_best)
    if 0 < k_best < C.shape[0] - 1:
        fk += parabola(float(C[k_best - 1, t_best]), float(C[k_best, t_best]), float(C[k_best + 1, t_best]))
    r_est = math.exp((k_rho - fk) * D_RHO) if k_rho > 0 else 1.0

    use_scaled = k_rho > 0 and h_best >= 1.25 * max(h0, 1e-9)
    row, t = (C[k_best], t_best) if use_scaled else (row0, t0)
    ft = t + parabola(row[(t - 1) % nt], row[t], row[(t + 1) % nt])
    deg = (ft * D_THETA + 90.0) % 180.0 - 90.0
    return -math.radians(deg), {
        "C": C, "curve": np.asarray(row, dtype=np.float32),
        "height": float(row[t]),
        "ratio": float(r_est) if use_scaled else 1.0,
        "ratio_height": h_best if use_scaled else h0,
    }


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
        self._sz, self._out = s, out
        self._A1, self._Aa, self._B1, self._Bb = A1, Aa, B1, Bb
        self._Sa, self._Sb = Sa, Sb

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
    sz, out = s._sz, s._out
    ma64 = np.asarray(ma, np.float64)
    a64 = np.asarray(a, np.float64)
    mu_a = float((ma64 * a64).sum() / ma64.sum())
    mu_b = float((mb * b).sum() / mb.sum())
    # Reuse Overlap's forward FFTs by linearity: F(ma*(a - mu_a)) = Aa - mu_a*A1
    C = (s._Aa - mu_a * s._A1) * (s._Bb - mu_b * s._B1)
    mag = np.abs(C)
    ph = sfft.irfft2(np.where(mag > FLOOR * mag.max(), C / np.maximum(mag, 1e-300), 0.0), sz, workers=WORKERS)[:out[0], :out[1]]
    # Local street-ink agreement 2 S_AB / (S_A + S_B) reusing Sa, Sb from Overlap
    S_ab = sfft.irfft2(s._Aa * s._Bb, sz, workers=WORKERS)[:out[0], :out[1]]
    den = s._Sa + s._Sb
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
    s, o, hp = _frontier_surface(a, ma, b, mb, side, th, r) if ev == "frontier" else _lines_surface(
        a, ma, b, mb, side, th, r, phi_a,
    )
    cb = centroid(mb)
    plist = []
    for fi, fj, _, i, j in peaks(s.score, hp, peak_r, k=2):
        sim = (r, th, o + s.shift_of((fi, fj)))
        plist.append({"sim": sim, "turn": th, "ratio": r, "score": float(s.score[i, j]),
                      "agree": float(s.agree[i, j]), "centre": apply_sim(sim, cb[None])[0]})
    out = {"sim": plist[0]["sim"] if plist else None, "peaks": plist, "turn": th, "ratio": r,
           "cb": cb, "allowed_n": int(np.count_nonzero(hp & (s.N > 0)))}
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
                    keep_b: np.ndarray, xb: np.ndarray, Mab: np.ndarray, min_r: float = 0.0):
    """Find mutual-nearest street crossings within half a street repeat `R` (floored by `min_r`) inside both kept frames.
    Returns `(pa, pb, R)`."""
    empty = np.zeros((0, 2))
    box = bbox_overlap(keep_a, keep_b, Mab)
    if box is None:
        return empty, empty, None
    h_w, w_w = pic_a.shape
    wbox = (max(0, box[0] // da), max(0, box[1] // da),
            min(w_w, max(box[0] // da + 3, (box[2] + da - 1) // da)),
            min(h_w, max(box[1] // da + 3, (box[3] + da - 1) // da)))
    R, _ = repeat_r(pic_a, wbox, scale=da)
    if min_r > 0.0:
        R = max(R, int(round(min_r)))
    inv = np.linalg.inv(Mab)
    xa_in = xa[_inside(keep_a, xa) & _inside(keep_b, xa @ inv[:2, :2].T + inv[:2, 2])]
    xb_on_a = xb @ Mab[:2, :2].T + Mab[:2, 2]
    ib = _inside(keep_b, xb) & _inside(keep_a, xb_on_a)
    xb_in, xb_on_a = xb[ib], xb_on_a[ib]
    if not len(xa_in) or not len(xb_in):
        return empty, empty, R
    da_nn, ja = cKDTree(xb_on_a).query(xa_in)
    _, jb = cKDTree(xa_in).query(xb_on_a)
    m = (jb[ja] == np.arange(len(xa_in))) & (da_nn <= R)
    return xa_in[m], xb_in[ja[m]], R


def crossing_sigma2(corr: dict, M: dict) -> float:
    """Mean squared per-coordinate crossing residual (page px^2) across all seams."""
    d2 = []
    for (a, b), (pa, pb) in corr.items():
        u = (pa @ M[a][:2, :2].T + M[a][:2, 2]) - (pb @ M[b][:2, :2].T + M[b][:2, 2])
        d2.append((u * u).sum(1))
    return float(np.concatenate(d2).mean() / 2.0)


# ================================================================ Coarse street-grid anchoring & world placement

SIDE_VEC = {
    "E": np.array([1.0, 0.0], dtype=np.float64),
    "W": np.array([-1.0, 0.0], dtype=np.float64),
    "S": np.array([0.0, 1.0], dtype=np.float64),
    "N": np.array([0.0, -1.0], dtype=np.float64),
}


@dataclass(frozen=True)
class SheetAnchor:
    """Coarse similarity placing a north-up sheet's page px into y-down `today.npz` feet."""
    M: np.ndarray
    scale: float          # ft / page_px
    angle_rad: float      # clockwise rotation in image coords (matches `rot`)
    centre_ft: np.ndarray
    med_ft: float         # median nearest-crossing distance to today.npz
    hit80: float          # fraction of crossings within `index.r_in`
    n_in: int             # count of crossings within `index.r_in`
    inlier_med_ft: float = 0.0
    llr: float = 0.0      # Gaussian-vs-uniform GLRT evidence (nats)
    span_ft: float = 0.0
    rms_ft: float = 0.0   # RMS crossing lever arm around crossing centroid (ft)


class CityIndex:
    """Chamfer FFT + KD-tree over `today.npz` crossings with all scales measured from the grid."""

    def __init__(self, t_xy: np.ndarray, bin_ft: float | None = None, sigma_ft: float | None = None):
        self.t_xy = np.asarray(t_xy, dtype=np.float64).reshape(-1, 2)
        if len(self.t_xy) < 10:
            raise ValueError("CityIndex requires at least 10 reference crossings")
        self.tree = cKDTree(self.t_xy)
        self.d_block = max(float(np.median(self.tree.query(self.t_xy, k=2)[0][:, 1])), 1.0)
        self.r_in = self.d_block / 3.0
        self.bin_ft = float(bin_ft) if bin_ft is not None else self.r_in
        self.sigma_ft = float(sigma_ft) if sigma_ft is not None else self.r_in
        pad_ft = 2.0 * self.d_block
        self.t_min = self.t_xy.min(axis=0) - pad_ft
        self.t_max = self.t_xy.max(axis=0) + pad_ft
        self.h_t = int(math.ceil((self.t_max[1] - self.t_min[1]) / self.bin_ft))
        self.w_t = int(math.ceil((self.t_max[0] - self.t_min[0]) / self.bin_ft))
        headroom = max(int(math.ceil(0.45 * max(self.h_t, self.w_t))), 16)
        self.ny = int(sfft.next_fast_len(self.h_t + headroom, real=True))
        self.nx = int(sfft.next_fast_len(self.w_t + headroom, real=True))
        self.wrap_y = self.ny - self.h_t
        self.wrap_x = self.nx - self.w_t

        seed = np.ones((self.h_t, self.w_t), dtype=np.uint8)
        ti = np.round((self.t_xy - self.t_min) / self.bin_ft).astype(int)
        seed[np.clip(ti[:, 1], 0, self.h_t - 1), np.clip(ti[:, 0], 0, self.w_t - 1)] = 0
        dist_ft = cv2.distanceTransform(seed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * self.bin_ft
        t_chamf = np.exp(-0.5 * (dist_ft / self.sigma_ft) ** 2).astype(np.float32)
        self.t_chamf = t_chamf
        self.ft = np.conj(sfft.rfft2(t_chamf, (self.ny, self.nx), workers=-1))

        # Measure empirical background hit rate inside the occupied street network (deterministic 2x2 sub-grid)
        oy, ox = np.nonzero(dist_ft <= self.d_block)
        if len(oy):
            offs = np.array([[-0.25, -0.25], [0.25, -0.25], [-0.25, 0.25], [0.25, 0.25]]) * self.bin_ft
            sub_xy = ((self.t_min + np.column_stack([ox, oy]) * self.bin_ft)[:, None, :] + offs[None, :, :]).reshape(-1, 2)
            p0 = float((self.tree.query(sub_xy)[0] < self.r_in).mean())
        else:
            p0 = math.pi * (self.r_in / self.d_block) ** 2
        self.p0 = float(np.clip(p0, 1e-4, 0.5))

        yy, xx = np.mgrid[0:self.ny, 0:self.nx]
        self.sx_grid = np.where(xx < self.wrap_x, xx, xx - self.nx).astype(np.float32)
        self.sy_grid = np.where(yy < self.wrap_y, yy, yy - self.ny).astype(np.float32)

    @classmethod
    def from_points(cls, xy_north_up_ft: np.ndarray, **kwargs) -> CityIndex:
        """Build from EPSG:2227 `(Easting, Northing)` coordinates (flips y to match image coordinates)."""
        pts = np.asarray(xy_north_up_ft, dtype=np.float64).reshape(-1, 2).copy()
        pts[:, 1] = -pts[:, 1]
        return cls(pts, **kwargs)


_CITY_CACHE: dict[tuple[str, int, int], CityIndex | None] = {}
_CITY_LOCK = threading.Lock()


def load_city_index(path: Path | None = None) -> CityIndex | None:
    """Load `data/placeref/today.npz` into a `CityIndex` (cached by file mtime/size), or `None` if absent/sparse."""
    p = (Path(path) if path is not None else (config.DATA_DIR / "placeref" / place_data.TODAY)).resolve()
    if not p.is_file():
        return None
    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    with _CITY_LOCK:
        if key not in _CITY_CACHE:
            with np.load(p, allow_pickle=False) as z:
                xy = np.asarray(z["xy"], dtype=np.float64).reshape(-1, 2)
            _CITY_CACHE[key] = CityIndex.from_points(xy) if len(xy) >= 10 else None
        return _CITY_CACHE[key]


def fit_similarity(src: np.ndarray, dst: np.ndarray):
    """Closed-form Procrustes 2-D similarity `dst ≈ s * (src @ R.T) + t` with `det(R) = +1`."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) == 0 or len(src) != len(dst):
        raise ValueError("fit_similarity requires non-empty equal-length point arrays")
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    cs, cd = src - ms, dst - md
    u, _, vt = np.linalg.svd(cs.T @ cd)
    R = vt.T @ u.T
    if np.linalg.det(R) < 0:
        vt[-1, :] *= -1.0
        R = vt.T @ u.T
    s = max(float(np.sum(cd * (cs @ R.T)) / max(float(np.sum(cs * cs)), 1e-12)), 1e-9)
    return s, R, md - s * (R @ ms)


def _glrt_evidence(d: np.ndarray, r_in: float, p0: float, d_block: float):
    """Gaussian-inlier vs uniform-city-null GLRT evidence (nats); returns `(llr, hit, n_in, inlier_med)`."""
    n_tot = len(d)
    in_m = d < r_in
    n_in = int(in_m.sum())
    if n_tot == 0 or n_in == 0:
        return 0.0, 0.0, 0, r_in
    hit = n_in / n_tot
    d_in = d[in_m]
    in_med = float(np.median(d_in))
    if hit <= p0:
        return 0.0, hit, n_in, in_med
    llr_bin = n_in * math.log(hit / p0) + ((n_tot - n_in) * math.log((1.0 - hit) / (1.0 - p0)) if n_in < n_tot else 0.0)
    # Adjust inlier variance for the 4 fitted similarity DOFs; compare to uniform-on-disc E[d^2] = r_in^2 / 2.
    # Keep negative spatial LLR unclipped so uniform-in-disc noise on dense grids cannot accumulate positive LLR.
    sig2 = max(float(np.sum(d_in * d_in)) / max(2 * n_in - 4, 2), (0.05 * d_block) ** 2)
    spatial = math.log((r_in * r_in) / (2.0 * sig2)) - 1.0
    return max(0.0, llr_bin + n_in * spatial), hit, n_in, in_med


def _top_peaks_sub(arr: np.ndarray, ys, xs, k: int, min_sep: int, mask_window=None):
    """Top-`k` separated 3x3 local maxima (detects maxima on unmasked `arr` first to reject cut rim shoulders)."""
    h, w = arr.shape
    if mask_window is not None or ys is not None:
        mx = ndimage.maximum_filter(arr, size=3, mode="wrap" if ys is None else "nearest")
        cond = (arr == mx) & (arr > 0.0)
        if mask_window is not None:
            cond &= mask_window
        if ys is not None and h > 2 and w > 2:
            cond[0, :] = cond[-1, :] = cond[:, 0] = cond[:, -1] = False
        work = np.where(cond, arr, 0.0)
    else:
        work = arr.copy()
    out = []
    for _ in range(k):
        idx = int(np.argmax(work))
        v = float(work.flat[idx])
        if v <= 0.0:
            break
        iy, ix = divmod(idx, w)
        out.append((v, int(ys[iy]) if ys is not None else iy, int(xs[ix]) if xs is not None else ix))
        if ys is None:
            work[np.ix_(np.arange(iy - min_sep, iy + min_sep + 1) % h,
                        np.arange(ix - min_sep, ix + min_sep + 1) % w)] = 0.0
        else:
            work[max(0, iy - min_sep):min(h, iy + min_sep + 1),
                 max(0, ix - min_sep):min(w, ix + min_sep + 1)] = 0.0
    return out


def icp_refine(index: CityIndex, cr: np.ndarray, s: float, R: np.ndarray, t: np.ndarray):
    """Coarse-to-fine similarity ICP against `index.tree`."""
    s_init = s
    d_blk = index.d_block
    for cut in (1.5 * d_blk, 0.75 * d_blk, 0.4 * d_blk, 0.25 * d_blk):
        d, idx = index.tree.query(cr @ (s * R.T) + t)
        m = d < cut
        if int(m.sum()) < 12:
            break
        s_new, R_new, t_new = fit_similarity(cr[m], index.t_xy[idx[m]])
        if abs(math.log(s_new / s)) <= 0.20 and abs(math.log(s_new / s_init)) <= 0.35:
            s, R, t = s_new, R_new, t_new
    d, _ = index.tree.query(cr @ (s * R.T) + t)
    llr, hit, n_in, in_med = _glrt_evidence(d, index.r_in, index.p0, index.d_block)
    return s, R, t, float(np.median(d)), hit, n_in, in_med, llr


def _bidir_score(index: CityIndex, cr: np.ndarray, s: float, R: np.ndarray, t: np.ndarray,
                 llr_fwd: float, hit_fwd: float,
                 keep_mask: np.ndarray | None = None, keep_bbox: tuple[float, float, float, float] | None = None) -> float:
    """Bidirectional F1-weighted GLRT ranking score: penalizes sliding sparse/coastal sheets onto denser grids."""
    if llr_fwd <= 0.0 or hit_fwd <= 0.0 or (keep_mask is None and keep_bbox is None):
        return llr_fwd
    if keep_bbox is not None:
        x0, y0, x1, y1 = keep_bbox
    else:
        h, w = keep_mask.shape
        x0, y0, x1, y1 = 0.0, 0.0, float(w - 1), float(h - 1)
    corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64)
    wc = corners @ (s * R.T) + t
    wx0, wy0 = wc.min(axis=0)
    wx1, wy1 = wc.max(axis=0)
    t_xy = index.t_xy
    in_aabb = (t_xy[:, 0] >= wx0) & (t_xy[:, 0] <= wx1) & (t_xy[:, 1] >= wy0) & (t_xy[:, 1] <= wy1)
    t_sub = t_xy[in_aabb]
    if len(t_sub) == 0:
        return llr_fwd
    # Map modern crossings back to north-up sheet page coordinates: w = p @ (s R^T) + t => p = (w - t) @ (R / s)
    p_back = (t_sub - t) @ (R / s)
    if keep_mask is not None:
        in_f = _inside(keep_mask, p_back)
    else:
        in_f = (p_back[:, 0] >= x0) & (p_back[:, 0] <= x1) & (p_back[:, 1] >= y0) & (p_back[:, 1] <= y1)
    t_in = t_sub[in_f]
    if len(t_in) == 0:
        return llr_fwd
    cr_w = cr @ (s * R.T) + t
    d_rev = cKDTree(cr_w).query(t_in)[0]
    hit_rev = float((d_rev < index.r_in).sum()) / float(len(t_in))
    return llr_fwd * (2.0 * hit_rev / max(hit_fwd + hit_rev, 1e-9))


def _local_lattice_shifts(index: CityIndex, cr: np.ndarray, s: float, R: np.ndarray, t: np.ndarray,
                          max_shift_blocks: float = 3.5, k: int = 8) -> list[np.ndarray]:
    """Return up to `k` local chamfer maxima (world ft shifts) within `+-max_shift_blocks` of `(s, R, t)`."""
    rmax = max(2, int(math.ceil(max_shift_blocks * index.d_block / index.bin_ft)))
    w = cr @ (s * R.T) + t
    bi = np.round((w - index.t_min) / index.bin_ft).astype(int)
    bx0, by0 = bi[:, 0], bi[:, 1]
    ht, wt = index.t_chamf.shape
    side = 2 * rmax + 1
    offs = np.arange(-rmax, rmax + 1, dtype=int)
    # Accumulate chamfer scores over the (2*rmax+1)^2 local shift grid
    sc_loc = np.zeros((side, side), dtype=np.float32)
    for iy, dy in enumerate(offs):
        yy = by0 + dy
        ok_y = (yy >= 0) & (yy < ht)
        if not ok_y.any():
            continue
        yy_v = yy[ok_y]
        bx_v = bx0[ok_y]
        for ix, dx in enumerate(offs):
            xx = bx_v + dx
            ok_x = (xx >= 0) & (xx < wt)
            if ok_x.any():
                sc_loc[iy, ix] = float(index.t_chamf[yy_v[ok_x], xx[ok_x]].sum())
    min_sep_loc = max(2, int(round(0.85 * index.d_block / index.bin_ft)))
    pks = _top_peaks_sub(sc_loc, offs, offs, k=k, min_sep=min_sep_loc)
    return [np.array([dx, dy], dtype=np.float64) * index.bin_ft for _, dy, dx in pks if dx != 0 or dy != 0]


def search_sheet(index: CityIndex, cr: np.ndarray, c0: np.ndarray, s_center: float, ang_center_deg: float,
                 scale_mults, ang_offsets_deg, compat_fn=None, roi_ft=None, max_icp: int = 24,
                 span_px: float = 0.0, keep_mask: np.ndarray | None = None,
                 shape: tuple[int, int] | None = None) -> list[tuple[float, SheetAnchor, float]]:
    """Batched multi-core FFT search over `(scale, angle, shift)`, refined by two-tier ICP and bidirectional scoring."""
    if len(cr) < 3 or s_center <= 0.0:
        return []
    keep_bbox = None
    if keep_mask is not None:
        ys_k, xs_k = np.nonzero(keep_mask)
        if len(xs_k):
            keep_bbox = (float(xs_k.min()), float(ys_k.min()), float(xs_k.max()), float(ys_k.max()))
    elif shape is not None:
        keep_bbox = (0.0, 0.0, float(shape[1] - 1), float(shape[0] - 1))

    queries = []
    for da in ang_offsets_deg:
        ang = math.radians(ang_center_deg + da)
        R = rot(ang)
        rot_cr = (cr - c0) @ R.T
        for sm in scale_mults:
            sc = s_center * float(sm)
            if sc <= 0.0:
                continue
            q = rot_cr * sc
            q_min = q.min(axis=0)
            qi = np.round((q - q_min) / index.bin_ft).astype(int)
            hq, wq = int(qi[:, 1].max()) + 1, int(qi[:, 0].max()) + 1
            if 3 <= hq < index.wrap_y and 3 <= wq < index.wrap_x:
                queries.append((sc, ang, R, q_min, qi))
    if not queries:
        return []

    min_sep = max(2, int(round(4.0 * index.d_block / index.bin_ft)))
    raw = []
    for c_start in range(0, len(queries), 64):
        sub_q = queries[c_start:c_start + 64]
        ch_h = int(max(q[4][:, 1].max() for q in sub_q)) + 1
        ch_w = int(max(q[4][:, 0].max() for q in sub_q)) + 1
        batch = np.zeros((len(sub_q), ch_h, ch_w), dtype=np.float32)
        valid = []
        for k_idx, (sc, ang, R, q_min, qi) in enumerate(sub_q):
            batch[k_idx, qi[:, 1], qi[:, 0]] = 1.0
            q_cnt = float(batch[k_idx].sum())
            if q_cnt >= 1.0:
                batch[k_idx] /= np.float32(q_cnt)
                valid.append((k_idx, sc, ang, R, q_min))
        if not valid:
            continue

        # When `roi_ft` constrains the search to a local patch of SF, crop `t_chamf` and run a much smaller FFT
        use_crop = False
        if roi_ft is not None:
            x_lo, y_lo, x_hi, y_hi = roi_ft
            q_mins = np.array([q_min for _, _, _, _, q_min in valid], dtype=np.float64)
            sx_lo_c = max(int(math.floor(((index.t_min[0] - float(q_mins[:, 0].max())) - x_hi) / index.bin_ft)) - 1, index.wrap_x - index.nx)
            sx_hi_c = min(int(math.ceil(((index.t_min[0] - float(q_mins[:, 0].min())) - x_lo) / index.bin_ft)) + 1, index.wrap_x - 1)
            sy_lo_c = max(int(math.floor(((index.t_min[1] - float(q_mins[:, 1].max())) - y_hi) / index.bin_ft)) - 1, index.wrap_y - index.ny)
            sy_hi_c = min(int(math.ceil(((index.t_min[1] - float(q_mins[:, 1].min())) - y_lo) / index.bin_ft)) + 1, index.wrap_y - 1)
            tx0, tx1 = max(0, -sx_hi_c), min(index.w_t - 1, (ch_w - 1) - sx_lo_c)
            ty0, ty1 = max(0, -sy_hi_c), min(index.h_t - 1, (ch_h - 1) - sy_lo_c)
            if tx1 < tx0 or ty1 < ty0:
                del batch
                continue
            hp, wp = ty1 - ty0 + 1, tx1 - tx0 + 1
            ny_loc = int(sfft.next_fast_len(hp + ch_h + 1, real=True))
            nx_loc = int(sfft.next_fast_len(wp + ch_w + 1, real=True))
            if ny_loc * nx_loc < int(0.75 * index.ny * index.nx):
                use_crop = True

        if use_crop:
            ft_loc = np.conj(sfft.rfft2(index.t_chamf[ty0:ty1 + 1, tx0:tx1 + 1], (ny_loc, nx_loc), workers=-1))
            F = sfft.rfft2(batch, s=(ny_loc, nx_loc), axes=(-2, -1), workers=-1)
            F *= ft_loc
            maps = sfft.irfft2(F, s=(ny_loc, nx_loc), axes=(-2, -1), workers=-1)
            del F, ft_loc, batch
        else:
            F = sfft.rfft2(batch, s=(index.ny, index.nx), axes=(-2, -1), workers=-1)
            F *= index.ft
            maps = sfft.irfft2(F, s=(index.ny, index.nx), axes=(-2, -1), workers=-1)
            del F, batch

        for k_idx, sc, ang, R, q_min in valid:
            sc_map = maps[k_idx]
            ys = xs = mw = None
            sub = sc_map
            if roi_ft is not None:
                x_lo, y_lo, x_hi, y_hi = roi_ft
                sx_lo = max(int(math.floor(((index.t_min[0] - q_min[0]) - x_hi) / index.bin_ft)) - 1, index.wrap_x - index.nx)
                sx_hi = min(int(math.ceil(((index.t_min[0] - q_min[0]) - x_lo) / index.bin_ft)) + 1, index.wrap_x - 1)
                sy_lo = max(int(math.floor(((index.t_min[1] - q_min[1]) - y_hi) / index.bin_ft)) - 1, index.wrap_y - index.ny)
                sy_hi = min(int(math.ceil(((index.t_min[1] - q_min[1]) - y_lo) / index.bin_ft)) + 1, index.wrap_y - 1)
                if use_crop:
                    sx_lo, sx_hi = max(sx_lo, -tx1 - 1), min(sx_hi, ch_w - tx0)
                    sy_lo, sy_hi = max(sy_lo, -ty1 - 1), min(sy_hi, ch_h - ty0)
                if sx_hi - sx_lo < 2 or sy_hi - sy_lo < 2:
                    continue
                if use_crop:
                    sxs, sys_ = np.arange(sx_lo, sx_hi + 1, dtype=np.intp), np.arange(sy_lo, sy_hi + 1, dtype=np.intp)
                    sub = sc_map[np.ix_((sys_ + ty0) % ny_loc, (sxs + tx0) % nx_loc)]
                    xs, ys = sxs % index.nx, sys_ % index.ny
                    if compat_fn is not None:
                        mw = compat_fn(
                            (index.t_min[0] - q_min[0]) - sxs[None, :].astype(np.float32) * index.bin_ft,
                            (index.t_min[1] - q_min[1]) - sys_[:, None].astype(np.float32) * index.bin_ft,
                            sc,
                        )
                        if not np.any(mw):
                            continue
                elif (sy_hi - sy_lo + 1) < index.ny or (sx_hi - sx_lo + 1) < index.nx:
                    sxs, sys_ = np.arange(sx_lo, sx_hi + 1, dtype=np.intp), np.arange(sy_lo, sy_hi + 1, dtype=np.intp)
                    xs, ys = sxs % index.nx, sys_ % index.ny
                    sub = sc_map[np.ix_(ys, xs)]
                    if compat_fn is not None:
                        mw = compat_fn(
                            (index.t_min[0] - q_min[0]) - sxs[None, :].astype(np.float32) * index.bin_ft,
                            (index.t_min[1] - q_min[1]) - sys_[:, None].astype(np.float32) * index.bin_ft,
                            sc,
                        )
                        if not np.any(mw):
                            continue
                elif compat_fn is not None:
                    mw = compat_fn(
                        (index.t_min[0] - q_min[0]) - index.sx_grid * index.bin_ft,
                        (index.t_min[1] - q_min[1]) - index.sy_grid * index.bin_ft,
                        sc,
                    )
                    if not np.any(mw):
                        continue
            elif compat_fn is not None:
                mw = compat_fn(
                    (index.t_min[0] - q_min[0]) - index.sx_grid * index.bin_ft,
                    (index.t_min[1] - q_min[1]) - index.sy_grid * index.bin_ft,
                    sc,
                )
                if not np.any(mw):
                    continue
            for v, iy, ix in _top_peaks_sub(sub, ys, xs, k=3, min_sep=min_sep, mask_window=mw):
                sy = iy if iy < index.wrap_y else iy - index.ny
                sx = ix if ix < index.wrap_x else ix - index.nx
                t_init = index.t_min - q_min - np.array([sx, sy], dtype=np.float64) * index.bin_ft - sc * (R @ c0)
                raw.append((v, sc, ang, R, t_init))
    raw.sort(key=lambda x: x[0], reverse=True)

    def _eval_cand(sc_c: float, R_c: np.ndarray, t_c: np.ndarray, v_c: float):
        s_r, R_r, t_r, med, hit, n_in, in_med, llr = icp_refine(index, cr, sc_c, R_c, t_c)
        cen_r = c0 @ (s_r * R_r.T) + t_r
        if compat_fn is not None and not bool(compat_fn(np.array([cen_r[0]]), np.array([cen_r[1]]), s_r)[0]):
            return None
        M = np.eye(3, dtype=np.float64)
        M[:2, :2], M[:2, 2] = s_r * R_r, t_r
        # Measure rotational lever arm on matched inliers only so unmatched border/paper crossings
        # cannot overstate the angular precision of a partial or coastal sheet.
        d_in_m = index.tree.query(cr @ (s_r * R_r.T) + t_r)[0] < index.r_in
        cr_in = cr[d_in_m]
        rms_px = float(np.sqrt(np.mean(np.sum((cr_in - cr_in.mean(axis=0)) ** 2, axis=1)))) if len(cr_in) > 1 else 0.0
        anc = SheetAnchor(
            M=M, scale=s_r, angle_rad=math.atan2(R_r[1, 0], R_r[0, 0]), centre_ft=cen_r,
            med_ft=med, hit80=hit, n_in=n_in, inlier_med_ft=in_med, llr=llr,
            span_ft=(span_px * s_r) if span_px > 0.0 else 0.0,
            rms_ft=rms_px * s_r,
        )
        score = _bidir_score(index, cr, s_r, R_r, t_r, llr, hit, keep_mask=keep_mask, keep_bbox=keep_bbox)
        return (score, anc, v_c)

    # Tier 1: diverse global basins separated by `pre_sep = 2 * d_block`
    pre_sep, post_sep = 2.0 * index.d_block, 4.0 * index.d_block
    tested, refined = [], []
    for v, sc, ang, R, t_init in raw:
        cen = c0 @ (sc * R.T) + t_init
        if any(
            float(np.hypot(*(cen - tc))) < pre_sep
            and abs(math.log(sc / ts)) < 0.05
            and abs(((ang - ta + math.pi) % (2.0 * math.pi)) - math.pi) < math.radians(2.0)
            for tc, ts, ta in tested
        ):
            continue
        tested.append((cen, sc, ang))
        got = _eval_cand(sc, R, t_init, v)
        if got is not None:
            refined.append(got)
        if len(refined) >= max_icp or len(tested) >= 2 * max_icp:
            break

    # Tier 2: probe +-1..2-block local lattice peaks around the top 3 distinct global basins
    refined.sort(key=lambda x: x[0], reverse=True)
    top_basins = []
    for item in refined:
        if all(float(np.hypot(*(item[1].centre_ft - u[1].centre_ft))) > post_sep for u in top_basins):
            top_basins.append(item)
            if len(top_basins) == 3:
                break
    for _, anc_b, v_b in top_basins:
        s_b = anc_b.scale
        R_b = anc_b.M[:2, :2] / max(s_b, 1e-12)
        t_b = anc_b.M[:2, 2]
        for dt in _local_lattice_shifts(index, cr, s_b, R_b, t_b):
            got = _eval_cand(s_b, R_b, t_b + dt, v_b)
            if got is not None:
                refined.append(got)

    refined.sort(key=lambda x: x[0], reverse=True)
    uniq = []
    for item in refined:
        if all(float(np.hypot(*(item[1].centre_ft - u[1].centre_ft))) > post_sep for u in uniq):
            uniq.append(item)
    return uniq


def _wrap_pi(rad: float) -> float:
    return ((rad + math.pi) % (2.0 * math.pi)) - math.pi


def _circ_median(angles: list[float]) -> float:
    if len(angles) == 1:
        return _wrap_pi(angles[0])
    a0 = min(angles, key=lambda x: sum(abs(_wrap_pi(a - x)) for a in angles))
    return _wrap_pi(a0 + float(np.median([_wrap_pi(a - a0) for a in angles])))


def _anchor_group(g, g_edges, cr_by, c0_by, span_by, d_base, ds, med_w, rs_rot, index: CityIndex,
                  keep_by: dict[str, np.ndarray] | None = None,
                  shape_by: dict[str, tuple[int, int]] | None = None) -> dict[str, SheetAnchor]:
    """Anchor one connected component: find an unambiguous seed sheet, then propagate along neighbour edges."""
    def _ok(anc: SheetAnchor, n_hyp: int) -> bool:
        # Pure Bayesian posterior threshold: GLRT log-evidence must exceed the uniform prior penalty
        # log(N_grid * N_hyp) (with >= 12 inliers so the 4-DOF similarity isn't underdetermined).
        # `_glrt_evidence` already penalizes loose residuals continuously via its Gaussian-vs-uniform term.
        return (
            anc.n_in >= 12
            and anc.llr >= math.log(max(index.ny * index.nx * max(n_hyp, 1), 2))
        )

    def _decisive(cands: list[tuple[float, SheetAnchor, float]], n_hyp: int) -> bool:
        # Branch-and-bound early stop: skip expanding to wide angles/scales only when the MAP
        # hypothesis already beats the uniform null and explains a substantial fraction of crossings.
        return bool(cands) and _ok(cands[0][1], n_hyp) and cands[0][1].hit80 >= 0.45

    def _step(span_px: float, sc_est: float) -> float:
        return float(np.clip(2.0 * index.sigma_ft / max(0.5 * span_px * sc_est, index.d_block), 0.035, 0.06))

    # Measure initial scale from block spacing (invariant to printed street line width)
    nns = [cKDTree(cr_by[sh]).query(cr_by[sh], k=2)[0][:, 1] * (d_base / ds[sh]) for sh in g if len(cr_by[sh]) >= 10]
    d_sh = float(np.median(np.concatenate(nns))) if nns else 0.0
    s_base0 = (index.d_block / d_sh) if d_sh > 0.0 else (index.d_block / max(3.0 * med_w, 1.0))

    dense = [sh for sh in sorted(g, key=lambda s: len(cr_by[s]), reverse=True) if len(cr_by[sh]) >= 15][:3]
    if not dense:
        return {}

    def _dedup_cands(cands: list[tuple[float, SheetAnchor, float]]) -> list[tuple[float, SheetAnchor, float]]:
        sep = 4.0 * index.d_block
        kept_c: list[tuple[float, SheetAnchor, float]] = []
        for c in sorted(cands, key=lambda x: x[0], reverse=True):
            if any(float(np.hypot(*(c[1].centre_ft - k[1].centre_ft))) < sep for k in kept_c):
                continue
            kept_c.append(c)
        return kept_c

    seed_pool = []
    for sh in dense:
        s0 = s_base0 * (d_base / ds[sh])
        step = _step(span_by[sh], s0)
        seed_scales = np.exp(np.linspace(-0.42, 0.42, int(math.ceil(0.84 / step)) | 1))
        ang_step = math.degrees(step)
        seed_angs = tuple(np.linspace(-12.0, 12.0, int(math.ceil(24.0 / ang_step)) | 1))
        kp_sh = keep_by.get(sh) if keep_by else None
        shp_sh = shape_by.get(sh) if shape_by else None
        cs = search_sheet(index, cr_by[sh], c0_by[sh], s0, 0.0, seed_scales, seed_angs,
                          span_px=span_by[sh], keep_mask=kp_sh, shape=shp_sh)
        n_hyp_seed = len(seed_scales) * len(seed_angs)
        if not _decisive(cs, n_hyp_seed):
            wide_angs = tuple(np.linspace(-60.0, 60.0, int(math.ceil(120.0 / ang_step)) | 1))
            cs_w = search_sheet(index, cr_by[sh], c0_by[sh], s0, 0.0, seed_scales, wide_angs,
                                span_px=span_by[sh], keep_mask=kp_sh, shape=shp_sh)
            cs = _dedup_cands(cs + cs_w)
            n_hyp_seed += len(seed_scales) * len(wide_angs)
        if cs and _ok(cs[0][1], n_hyp_seed):
            s1 = cs[0][0]
            s2 = cs[1][0] if len(cs) > 1 else 0.0
            seed_pool.append((s1 - 0.5 * s2, sh, cs[0][1]))
            if s1 >= 2.0 * max(s2, 1.0) and cs[0][1].hit80 > 0.5:
                break
    if not seed_pool:
        return {}

    seed_pool.sort(key=lambda x: x[0], reverse=True)
    chosen: dict[str, SheetAnchor] = {seed_pool[0][1]: seed_pool[0][2]}
    adj: dict[str, list[tuple[str, str]]] = {sh: [] for sh in g}
    for a, b, sa, sb in g_edges:
        adj[a].append((b, sb))
        adj[b].append((a, sa))

    def _compat_and_roi(u_id, anbs_loc, span_u_px, s_max_u):
        nb_set = {nb for nb, _ in adj[u_id]}
        x_lo, y_lo, x_hi, y_hi = -math.inf, -math.inf, math.inf, math.inf
        # Tight bounding box of the compass cone `{v: |v| <= max_d, v.sv >= 0.25*|v|}` per anchored neighbour
        cone_half = math.acos(0.25)
        for nb, side_nb in anbs_loc:
            anc_nb = chosen[nb]
            max_d = 1.85 * max(span_u_px * s_max_u, span_by[nb] * anc_nb.scale)
            sv = rot(anc_nb.angle_rad) @ SIDE_VEC[side_nb]
            a0 = math.atan2(float(sv[1]), float(sv[0]))
            pts = [anc_nb.centre_ft]
            for ang in (a0 - cone_half, a0 + cone_half):
                pts.append(anc_nb.centre_ft + max_d * np.array([math.cos(ang), math.sin(ang)]))
            for card in (0.0, math.pi / 2.0, math.pi, -math.pi / 2.0):
                if abs(_wrap_pi(card - a0)) <= cone_half:
                    pts.append(anc_nb.centre_ft + max_d * np.array([math.cos(card), math.sin(card)]))
            arr = np.asarray(pts)
            x_lo, x_hi = max(x_lo, float(arr[:, 0].min())), min(x_hi, float(arr[:, 0].max()))
            y_lo, y_hi = max(y_lo, float(arr[:, 1].min())), min(y_hi, float(arr[:, 1].max()))
        x_lo, x_hi = max(x_lo, float(index.t_min[0])), min(x_hi, float(index.t_max[0]))
        y_lo, y_hi = max(y_lo, float(index.t_min[1])), min(y_hi, float(index.t_max[1]))
        roi = (x_lo, y_lo, x_hi, y_hi) if (x_lo < x_hi and y_lo < y_hi) else None

        def _fn(cx_g, cy_g, sc_u):
            m = np.ones(np.broadcast_shapes(cx_g.shape, cy_g.shape), dtype=bool)
            sp_u = span_u_px * sc_u
            for nb, side_nb in anbs_loc:
                anc_nb = chosen[nb]
                sp_nb = span_by[nb] * anc_nb.scale
                vx, vy = cx_g - anc_nb.centre_ft[0], cy_g - anc_nb.centre_ft[1]
                dist = np.hypot(vx, vy)
                # Minimum 0.42*min(span) keeps ~17% headroom below SF's tightest real overlap (0.507)
                # while rejecting sparse coastal sheets sliding on top of their interior neighbour.
                m &= (dist >= 0.42 * min(sp_u, sp_nb)) & (dist <= 1.85 * max(sp_u, sp_nb))
                sv = rot(anc_nb.angle_rad) @ SIDE_VEC[side_nb]
                m &= (vx * sv[0] + vy * sv[1]) / np.maximum(dist, 1e-6) >= 0.25
            for other, anc_o in chosen.items():
                if other not in nb_set:
                    m &= np.hypot(cx_g - anc_o.centre_ft[0], cy_g - anc_o.centre_ft[1]) >= 0.35 * min(sp_u, span_by[other] * anc_o.scale)
            return m

        return _fn, roi

    tried_deg: dict[str, int] = {}
    tried_wide: set[str] = set()
    while True:
        frontier = [
            (len(anbs), len(cr_by[u]), u, anbs)
            for u in g if u not in chosen and len(cr_by[u]) >= 15
            for anbs in [[(nb, side_u) for nb, side_u in adj[u] if nb in chosen]]
            if len(anbs) > tried_deg.get(u, 0)
        ]
        if not frontier:
            break
        frontier.sort(reverse=True)
        _, _, u, anbs = frontier[0]
        tried_deg[u] = len(anbs)
        s_sh0 = float(np.median([chosen[nb].scale * (ds[nb] / ds[u]) for nb, _ in anbs]))
        step = _step(span_by[u], s_sh0)
        fast_scales = np.exp(np.linspace(-0.18, 0.18, int(math.ceil(0.36 / step)) | 1))
        da_f = max(math.degrees(step), 3.0)
        nb_angs = [math.degrees(chosen[nb].angle_rad) for nb, _ in anbs]
        diffs = [_wrap_pi(chosen[sh].angle_rad - rs_rot[sh][1]) for sh in chosen if rs_rot and sh in rs_rot]
        if diffs and rs_rot and u in rs_rot:
            ang_pred = math.degrees(_wrap_pi(_circ_median(diffs) + rs_rot[u][1]))
        else:
            ang_pred = float(np.median(nb_angs))
        # Also search around each anchored neighbour's own angle (handles diagonal sheets like Market St
        # and Step 1 turn-solver outliers)
        ang_offsets = [-da_f, 0.0, da_f]
        for a_nb in nb_angs:
            d_ang = math.degrees(_wrap_pi(math.radians(a_nb - ang_pred)))
            if all(abs(d_ang - o) > da_f for o in ang_offsets):
                ang_offsets.extend((d_ang - da_f, d_ang, d_ang + da_f))
        fast_angs = tuple(sorted(set(ang_offsets)))

        kp_u = keep_by.get(u) if keep_by else None
        shp_u = shape_by.get(u) if shape_by else None
        cfn, roi = _compat_and_roi(u, anbs, span_by[u], s_sh0 * float(fast_scales[-1]))
        cs = search_sheet(index, cr_by[u], c0_by[u], s_sh0, ang_pred, fast_scales, fast_angs,
                          compat_fn=cfn, roi_ft=roi, span_px=span_by[u], keep_mask=kp_u, shape=shp_u)
        all_cs = list(cs)
        n_hyp_tot = len(fast_scales) * len(fast_angs)
        if not _decisive(cs, n_hyp_tot):
            wide_scales = np.exp(np.linspace(-0.28, 0.28, int(math.ceil(0.56 / step)) | 1))
            cfn2, roi2 = _compat_and_roi(u, anbs, span_by[u], s_sh0 * float(wide_scales[-1]))
            cs2 = search_sheet(index, cr_by[u], c0_by[u], s_sh0, ang_pred, wide_scales, fast_angs,
                               compat_fn=cfn2, roi_ft=roi2, span_px=span_by[u], keep_mask=kp_u, shape=shp_u)
            all_cs.extend(cs2)
            n_hyp_tot += len(wide_scales) * len(fast_angs)
            if not _decisive(cs2, n_hyp_tot) and u not in tried_wide:
                if len(anbs) >= 2:
                    tried_wide.add(u)
                ang_nb = float(np.median([math.degrees(chosen[nb].angle_rad) for nb, _ in anbs]))
                wide_angs = tuple(np.linspace(-60.0, 60.0, int(math.ceil(120.0 / math.degrees(step))) | 1))
                for scs, c_fn, r_oi in ((fast_scales, cfn, roi), (wide_scales, cfn2, roi2)):
                    cs3 = search_sheet(index, cr_by[u], c0_by[u], s_sh0, ang_nb, scs, wide_angs,
                                       compat_fn=c_fn, roi_ft=r_oi, span_px=span_by[u], keep_mask=kp_u, shape=shp_u)
                    all_cs.extend(cs3)
                    n_hyp_tot += len(scs) * len(wide_angs)
                    if _decisive(cs3, n_hyp_tot):
                        break
        best_c = max(all_cs, key=lambda c: c[0]) if all_cs else None
        if best_c is not None and _ok(best_c[1], n_hyp_tot):
            chosen[u] = best_c[1]

    if len(chosen) >= 3:
        s_med = float(np.median([chosen[sh].scale * (ds[sh] / d_base) for sh in chosen]))
        for sh in list(chosen):
            if abs(math.log((chosen[sh].scale * (ds[sh] / d_base)) / s_med)) > 0.45:
                del chosen[sh]
    return chosen


def anchor_series(groups_list, edges, preloaded: dict, d_base: int, ds: dict, med_w: float,
                  rs_rot: dict | None = None, index: CityIndex | None = None) -> dict[str, SheetAnchor]:
    """Anchor every sheet across all connected groups using preloaded `(cr_north_up, shape[, keep])`."""
    idx = index if index is not None else load_city_index()
    if idx is None or not preloaded:
        return {}
    cr_by, c0_by, span_by, keep_by, shape_by = {}, {}, {}, {}, {}
    for sh, entry in preloaded.items():
        if len(entry) >= 3:
            cr, shape, keep = entry[0], entry[1], entry[2]
        else:
            cr, shape, keep = entry[0], entry[1], None
        cr_by[sh] = cr
        shape_by[sh] = shape
        if keep is not None:
            keep_by[sh] = keep
        c0_by[sh] = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)
        cr_span = float(np.max(np.ptp(cr, axis=0))) if len(cr) > 5 else 0.0
        span_by[sh] = max(cr_span, 0.5 * float(max(shape)))
    anchors: dict[str, SheetAnchor] = {}
    for g in groups_list:
        g_set = set(g)
        g_edges = [e for e in edges if e[0] in g_set and e[1] in g_set]
        anchors.update(_anchor_group(g, g_edges, cr_by, c0_by, span_by, d_base, ds, med_w, rs_rot, idx,
                                     keep_by=keep_by or None, shape_by=shape_by))
    return anchors


def anchor_rs(g, anchors: dict[str, SheetAnchor], rs_rot: dict, d_base: int, ds: dict,
              s_rot: float | None = None, d_block: float = 220.0,
              pair_scales: dict[tuple[str, str], tuple[float, float]] | None = None) -> dict:
    """Convert anchors into working-grid `(r, th)` relative to `g[0]` via precision-weighted Student-t fusion
    of Step-1 rotations with Cramér-Rao ICP likelihoods. Unanchored sheets inherit print-to-print log-polar
    scale ratios from `pair_scales` before falling back to `s_med_base`."""
    anch = [s for s in g if s in anchors]
    if len(anch) < 2:
        return {s: rs_rot[s] for s in g}
    s_med_base = float(np.median([anchors[s].scale * (ds[s] / d_base) for s in anch]))
    ang_off = _circ_median([_wrap_pi(anchors[s].angle_rad - rs_rot[s][1]) for s in anch])
    s_step1 = float(s_rot) if (s_rot is not None and s_rot > 0.0) else math.radians(0.5)

    # Propagate print-to-print working-grid scale ratios from anchored sheets to unanchored sheets
    unanch = [s for s in g if s not in anchors]
    unanch_scale: dict[str, float] = {}
    if unanch and pair_scales:
        g_set = set(g)
        col = {s: i for i, s in enumerate(unanch)}
        known_y = {s: math.log(anchors[s].scale * ds[s]) for s in anch}
        y_med = math.log(s_med_base * d_base)
        rows_s, rhs_s = [], []
        for (a, b), (r_ba, w_ab) in pair_scales.items():
            if a not in g_set or b not in g_set or r_ba <= 0.0 or w_ab <= 0.0:
                continue
            if a in known_y and b in known_y:
                continue
            sw = math.sqrt(max(w_ab, 1e-4))
            row = np.zeros(len(unanch), dtype=np.float64)
            val = math.log(r_ba)
            if b in col:
                row[col[b]] += 1.0
            else:
                val -= known_y[b]
            if a in col:
                row[col[a]] -= 1.0
            else:
                val += known_y[a]
            rows_s.append(row * sw)
            rhs_s.append(val * sw)
        if rows_s:
            for s in unanch:
                row = np.zeros(len(unanch), dtype=np.float64)
                row[col[s]] = 0.25
                rows_s.append(row)
                rhs_s.append(0.25 * y_med)
            y_sol = np.linalg.lstsq(np.vstack(rows_s), np.asarray(rhs_s, dtype=np.float64), rcond=None)[0]
            for s in unanch:
                y_clamped = float(np.clip(y_sol[col[s]], y_med - 0.30, y_med + 0.30))
                unanch_scale[s] = math.exp(y_clamped) / ds[s]

    def _pose(s: str):
        th_step1 = _wrap_pi(rs_rot[s][1] + ang_off)
        if s not in anchors:
            return unanch_scale.get(s, s_med_base * (d_base / ds[s])), th_step1
        anc = anchors[s]
        # Cramér-Rao rotation std from the inlier crossing lever arm (`rms_ft`), 2-D Rayleigh
        # median-to-sigma (`1 / sqrt(2 ln 2) ≈ 0.8493`), and effective independent crossing groups
        # (`n_in / 16`), with a ~0.12 deg paper-stretch floor and smooth sparse-sheet inflation.
        sig_pos = 0.8493 * max(anc.inlier_med_ft, anc.med_ft * 0.5, 0.05 * d_block)
        lever_ft = anc.rms_ft if anc.rms_ft > 0.0 else max(0.35 * anc.span_ft, 4.0 * d_block)
        n_eff = max(float(anc.n_in) / 16.0, 1.0)
        s_icp = math.hypot(sig_pos / max(lever_ft * math.sqrt(n_eff), d_block), math.radians(0.12))
        s_icp *= math.hypot(1.0, 4.0 / n_eff)
        # Exact 1-D global MAP of Student-t (nu=5) Step-1 prior + Gaussian ICP likelihood:
        #   NLL(u) = 0.5*(nu+1)*log1p(((u - delta)/s_step1)^2 / nu) + 0.5*(u / s_icp)^2
        # Majorization-minimization (IRLS) from both modes `u = 0` (ICP) and `u = delta` (Step 1)
        # is guaranteed to reach both candidate basins of this bimodal 1-D posterior.
        delta = _wrap_pi(th_step1 - anc.angle_rad)
        nu = 5.0
        v_s1 = max(s_step1 * s_step1, 1e-12)
        tau_icp = 1.0 / max(s_icp * s_icp, 1e-12)

        def _nll(u: float) -> float:
            r2 = (u - delta) ** 2 / v_s1
            return 0.5 * (nu + 1.0) * math.log1p(r2 / nu) + 0.5 * (u * u) * tau_icp

        cands_u = [0.0, delta]
        for u0 in (0.0, delta):
            u = u0
            for _ in range(15):
                tau_s1 = ((nu + 1.0) / (nu + ((u - delta) ** 2) / v_s1)) / v_s1
                u_new = (tau_s1 * delta) / (tau_s1 + tau_icp)
                if abs(u_new - u) < 1e-12:
                    u = u_new
                    break
                u = u_new
            cands_u.append(u)
        u_map = min(cands_u, key=_nll)
        th_sh = _wrap_pi(anc.angle_rad + u_map)
        return anc.scale, th_sh

    poses = {s: _pose(s) for s in g}
    s_root, th_root = poses[g[0]]
    out = {s: ((poses[s][0] / s_root) * (ds[s] / ds[g[0]]), _wrap_pi(poses[s][1] - th_root)) for s in g}
    out[g[0]] = (1.0, 0.0)
    return out


def pair_prior(anchors: dict[str, SheetAnchor], a: str, b: str, d_a: int, d_b: int,
               th_ba: float | None = None, r_ba: float | None = None,
               d_block: float = 220.0, peak_r: int = 3):
    """Predicted working-px shift `(t_prior, rad_wpx)` of B on A from two anchored sheets, or `None`."""
    if a not in anchors or b not in anchors:
        return None
    anc_a, anc_b = anchors[a], anchors[b]
    inv_a = np.linalg.inv(anc_a.M)
    W2P_a = np.array([[d_a, 0.0, (d_a - 1) / 2.0], [0.0, d_a, (d_a - 1) / 2.0], [0.0, 0.0, 1.0]])
    W2P_b = np.array([[d_b, 0.0, (d_b - 1) / 2.0], [0.0, d_b, (d_b - 1) / 2.0], [0.0, 0.0, 1.0]])
    r_w, th_w, t_wpx = matrix_sim(np.linalg.inv(W2P_a) @ (inv_a @ anc_b.M) @ W2P_b)
    if th_ba is not None or r_ba is not None:
        r_use = r_w if r_ba is None else float(r_ba)
        th_use = th_w if th_ba is None else float(th_ba)
        c_b_w = (np.linalg.inv(anc_b.M)[:2, :2] @ (anc_b.centre_ft - anc_b.M[:2, 2]) - (d_b - 1) / 2.0) / d_b
        c_a_w = (inv_a[:2, :2] @ (anc_b.centre_ft - anc_a.M[:2, 2]) - (d_a - 1) / 2.0) / d_a
        t_wpx = c_a_w - r_use * (rot(th_use) @ c_b_w)
    rad_ft = min(max(d_block, 4.0 * max(anc_a.med_ft, anc_b.med_ft)), 2.0 * d_block)
    return t_wpx, max(2.0 * float(peak_r), rad_ft / max(anc_a.scale * d_a, 1e-6))


def window_pair_res(res: dict, t_prior: np.ndarray, rad_wpx: float, peak_r: int = 3) -> dict:
    """Mask a Step-3 match map to `|t - t_prior| <= rad_wpx` while preserving full-map background stats."""
    mp = res.get("map")
    if mp is None:
        return res
    sc, hp, off, o, ag_map = mp["score"], mp["hp"], mp["off"], mp["o"], mp.get("agree")
    pos_full = hp & (sc > 0)
    bg_full, sd_full = (float(sc[pos_full].mean()), float(sc[pos_full].std())) if pos_full.any() else (0.0, 0.0)
    yy, xx = np.mgrid[0:sc.shape[0], 0:sc.shape[1]]
    win = (((xx - off[0] + o[0]) - t_prior[0]) ** 2 + ((yy - off[1] + o[1]) - t_prior[1]) ** 2) <= (rad_wpx ** 2)
    hp_w = hp & win
    sc_w = np.where(hp_w, sc, 0.0).astype(np.float32)

    # Detect local maxima on the unmasked map restricted to `hp_w` so rim-clipped shoulders cannot trigger
    sc_unmasked = np.where(hp, sc, 0.0).astype(np.float32)
    plist = []
    if hp_w.any() and float(sc_w.max()) > 0.0:
        for fi, fj, v, i, j in peaks(sc_unmasked, hp_w, peak_r, k=2):
            sim = (res["ratio"], res["turn"], o + np.array([fj, fi], dtype=np.float64) - off)
            ag_val = float(ag_map[i, j]) if ag_map is not None else float(res["peaks"][0].get("agree", 0.0) if res["peaks"] else 0.0)
            plist.append({
                "sim": sim, "turn": res["turn"], "ratio": res["ratio"], "score": float(v), "agree": ag_val,
                "centre": apply_sim(sim, res["cb"][None])[0],
            })

    out = dict(res, sim=plist[0]["sim"] if plist else None, peaks=plist,
               allowed_n=max(int(hp_w.sum()), 1), bg_full=bg_full, sd_full=sd_full, windowed=True,
               map={k: v for k, v in mp.items() if k != "agree"} | {"score": sc_w, "hp": hp_w})
    if ag_map is not None and pos_full.any():
        out["bg_agree"] = float(ag_map[pos_full].mean())
    return out


# ---------------------------------------------------------------- Step 6: whole-group world placement

def north_up_matrix(orig_shape: tuple[int, int], k: int) -> np.ndarray:
    """3x3 matrix mapping original scan `(x, y)` on an `(h, w)` page to `north_up(arr, k)` coordinates."""
    h, w = orig_shape
    k %= 4
    if k == 1:
        return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, float(w - 1)], [0.0, 0.0, 1.0]])
    if k == 2:
        return np.array([[-1.0, 0.0, float(w - 1)], [0.0, -1.0, float(h - 1)], [0.0, 0.0, 1.0]])
    if k == 3:
        return np.array([[0.0, -1.0, float(h - 1)], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return np.eye(3, dtype=np.float64)


def to_world_similarity(T_world_ydown: np.ndarray, M_s: np.ndarray, orig_shape: tuple[int, int], k: int) -> Similarity:
    """Convert `(T_world_ydown @ M_s @ U_k)` (scan px -> y-down EPSG:2227 ft) into a `Similarity` (scan px -> y-up ft)."""
    A = T_world_ydown @ M_s @ north_up_matrix(orig_shape, k)
    scale = math.hypot(float(A[0, 0]), float(A[1, 0]))
    rot_rad = -math.atan2(float(A[1, 0]), float(A[0, 0]))
    shift_ft = np.array([float(A[0, 2]), -float(A[1, 2])], dtype=np.float64)
    return Similarity(scale, rot_rad, shift_ft)


def _fit_global_affine(index: CityIndex, P_all: np.ndarray, sc: float, R: np.ndarray, t: np.ndarray,
                       llr_sim: float, med_sim: float, n_in_sim: int) -> tuple[np.ndarray, bool]:
    """Refine one global 6-DOF affine `(3, 3)` y-down matrix on `P_all` from `(sc, R, t)`.
    Accepted only if bounded in scale/shear and strictly improves whole-mosaic alignment."""
    T_sim = np.eye(3, dtype=np.float64)
    T_sim[:2, :2], T_sim[:2, 2] = sc * R, t
    if len(P_all) < 20:
        return T_sim, False
    A = np.vstack([(sc * R).T, t])  # (3, 2): [px, py, 1] @ A -> y-down ft
    d_blk = index.d_block
    for cut in (2.0 * d_blk, 1.2 * d_blk, 0.75 * d_blk, 0.50 * d_blk):
        delta = 0.25 * cut
        for _ in range(3):
            w = P_all @ A[:2, :] + A[2, :]
            d, idx = index.tree.query(w)
            m = d < cut
            if int(m.sum()) < 20:
                break
            wt = 1.0 / np.maximum(1.0, d[m] / delta)
            X = np.c_[P_all[m], np.ones(int(m.sum()), dtype=np.float64)]
            sw = np.sqrt(wt)[:, None]
            A_new = np.linalg.lstsq(X * sw, index.t_xy[idx[m]] * sw, rcond=None)[0]
            L = A_new[:2, :].T
            if float(np.linalg.det(L)) <= 0.0:
                break
            sv = np.linalg.svd(L, compute_uv=False)
            if sv[1] <= 1e-12 or (sv[0] / sv[1]) > 1.15:
                break
            if abs(math.log(math.sqrt(sv[0] * sv[1]) / sc)) > 0.12:
                break
            A = A_new
    d_fin, _ = index.tree.query(P_all @ A[:2, :] + A[2, :])
    llr_a, _, n_in_a, _ = _glrt_evidence(d_fin, index.r_in, index.p0, index.d_block)
    med_a = float(np.median(d_fin))
    if (llr_a > llr_sim and n_in_a >= int(0.95 * n_in_sim)) or (n_in_a >= n_in_sim and med_a < med_sim - 0.5):
        T_aff = np.eye(3, dtype=np.float64)
        T_aff[:2, :2], T_aff[:2, 2] = A[:2, :].T, A[2, :]
        return T_aff, True
    return T_sim, False


def _fit_anchor_global_affine(
    index: CityIndex,
    g: list[str],
    M: dict[str, np.ndarray],
    keep_by: dict[str, np.ndarray],
    anchors: dict[str, SheetAnchor],
    P_all: np.ndarray,
    T_curr: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Fit a bounded 6-DOF global affine from Step-2 sheet anchor centres via Student-t IRLS,
    polish on `P_all`, and select between `T_curr` and the anchor-seeded affine by joint
    Bayesian log-posterior (`crossing GLRT + Student-t anchor consensus + anisotropy prior`).

    Requires >= 4 anchored sheets (at least 2 excess DOFs over a 6-DOF affine) so a single
    high-leverage 1-block outlier cannot warp the linear model, while preventing periodic-grid
    aliasing when rigid-similarity stitching accumulates 1-2% global anisotropy across a city.
    """
    anch_s = [s for s in g if s in anchors and s in M and s in keep_by]
    if len(anch_s) < 4 or len(P_all) < 20:
        return T_curr, False

    Pm, Pw, w_n = [], [], []
    for s in anch_s:
        h, w = keep_by[s].shape
        c_px = np.array([w * 0.5, h * 0.5], dtype=np.float64)
        Pm.append(c_px @ M[s][:2, :2].T + M[s][:2, 2])
        Pw.append(anchors[s].centre_ft)
        # Bound per-sheet weight so one dense outlier anchor cannot outvote multiple smaller good anchors
        w_n.append(min(0.5 * max(float(anchors[s].n_in), 1.0), 150.0))
    Pm_arr = np.asarray(Pm, dtype=np.float64)
    Pw_arr = np.asarray(Pw, dtype=np.float64)
    w_arr = np.asarray(w_n, dtype=np.float64)

    nu = 3.0
    sig_a = 0.25 * index.d_block

    def _anchor_ll(A32: np.ndarray) -> float:
        res = np.hypot(*((Pm_arr @ A32[:2, :] + A32[2, :]) - Pw_arr).T)
        return float(-np.sum(w_arr * 0.5 * (nu + 1.0) * np.log1p((res / sig_a) ** 2 / nu)))

    def _aniso_log_prior(L22: np.ndarray) -> float:
        sv = np.linalg.svd(L22, compute_uv=False)
        if sv[1] <= 1e-12:
            return -math.inf
        # Gaussian prior on global X/Y aspect ratio (sigma = 2.5% typical paper stretch)
        return -75.0 * (math.log(sv[0] / sv[1]) / 0.025) ** 2

    A_curr = np.vstack([T_curr[:2, :2].T, T_curr[:2, 2]])
    sv_curr = np.linalg.svd(T_curr[:2, :2], compute_uv=False)
    if float(np.linalg.det(T_curr[:2, :2])) <= 0.0 or sv_curr[1] <= 1e-12:
        return T_curr, False
    sc_base = math.sqrt(sv_curr[0] * sv_curr[1])

    # Initialize from `T_curr` or any valid single-sheet anchor similarity by Student-t anchor consensus
    best_init = (_anchor_ll(A_curr), A_curr)
    for s in anch_s:
        T0 = anchors[s].M @ np.linalg.inv(M[s])
        L0 = T0[:2, :2]
        if float(np.linalg.det(L0)) <= 0.0:
            continue
        sv0 = np.linalg.svd(L0, compute_uv=False)
        if sv0[1] <= 1e-12:
            continue
        A0 = np.vstack([L0.T, T0[:2, 2]])
        val = _anchor_ll(A0)
        if val > best_init[0]:
            best_init = (val, A0)
    A = best_init[1].copy()

    # Regularized Student-t IRLS in centred mosaic coordinates (stable even on strip-like sheet layouts)
    c_m0 = Pm_arr.mean(axis=0)
    span_m = max(float(np.sqrt(np.mean(np.sum((Pm_arr - c_m0) ** 2, axis=1)))), 1.0)
    Pn = (Pm_arr - c_m0) / span_m
    An0 = np.vstack([A[:2, :] * span_m, c_m0 @ A[:2, :] + A[2, :]])
    An = An0.copy()
    w_norm = w_arr / max(float(w_arr.max()), 1.0)
    lam_reg = 0.15
    for _ in range(15):
        res = np.hypot(*((Pn @ An[:2, :] + An[2, :]) - Pw_arr).T)
        w_rob = w_norm * ((nu + 1.0) / (nu + (res / sig_a) ** 2))
        X = np.c_[Pn, np.ones(len(Pn), dtype=np.float64)]
        H = (X * w_rob[:, None]).T @ X + np.diag([lam_reg, lam_reg, 1e-6])
        rhs = (X * w_rob[:, None]).T @ Pw_arr + np.vstack([lam_reg * An0[:2, :], np.zeros((1, 2))])
        try:
            An_new = np.linalg.solve(H, rhs)
        except np.linalg.LinAlgError:
            break
        L_new = (An_new[:2, :] / span_m).T
        if float(np.linalg.det(L_new)) <= 0.0:
            break
        sv = np.linalg.svd(L_new, compute_uv=False)
        if sv[1] <= 1e-12 or (sv[0] / sv[1]) > 1.15 or abs(math.log(math.sqrt(sv[0] * sv[1]) / sc_base)) > 0.12:
            break
        An = An_new
    A_ref = np.vstack([An[:2, :] / span_m, An[2, :] - (c_m0 / span_m) @ An[:2, :]])

    # Polish on citywide crossings with bounded Huber-IRLS (keeps global scale/anisotropy physical)
    d_blk = index.d_block
    for cut in (1.2 * d_blk, 0.75 * d_blk, 0.50 * d_blk):
        delta = 0.25 * cut
        for _ in range(3):
            w = P_all @ A_ref[:2, :] + A_ref[2, :]
            d, idx = index.tree.query(w)
            m = d < cut
            if int(m.sum()) < 20:
                break
            wt_i = 1.0 / np.maximum(1.0, d[m] / delta)
            X = np.c_[P_all[m], np.ones(int(m.sum()), dtype=np.float64)]
            sw = np.sqrt(wt_i)[:, None]
            A_try = np.linalg.lstsq(X * sw, index.t_xy[idx[m]] * sw, rcond=None)[0]
            L = A_try[:2, :].T
            if float(np.linalg.det(L)) <= 0.0:
                break
            sv = np.linalg.svd(L, compute_uv=False)
            if sv[1] <= 1e-12 or (sv[0] / sv[1]) > 1.15 or abs(math.log(math.sqrt(sv[0] * sv[1]) / sc_base)) > 0.12:
                break
            A_ref = A_try

    d_curr, _ = index.tree.query(P_all @ A_curr[:2, :] + A_curr[2, :])
    llr_curr, *_ = _glrt_evidence(d_curr, index.r_in, index.p0, index.d_block)
    post_curr = llr_curr + _anchor_ll(A_curr) + _aniso_log_prior(A_curr[:2, :].T)

    d_ref, _ = index.tree.query(P_all @ A_ref[:2, :] + A_ref[2, :])
    llr_ref, *_ = _glrt_evidence(d_ref, index.r_in, index.p0, index.d_block)
    post_ref = llr_ref + _anchor_ll(A_ref) + _aniso_log_prior(A_ref[:2, :].T)

    if post_ref > post_curr:
        T_aff = np.eye(3, dtype=np.float64)
        T_aff[:2, :2], T_aff[:2, 2] = A_ref[:2, :].T, A_ref[2, :]
        return T_aff, True
    return T_curr, False


def to_world_affine(T_world_ydown: np.ndarray, M_s: np.ndarray, orig_shape: tuple[int, int], k: int) -> np.ndarray:
    """Convert `(T_world_ydown @ M_s @ U_k)` (scan px -> y-down ft) into a `(3, 2)` y-up affine `[px, py, 1] @ A -> (E, N)`."""
    A = T_world_ydown @ M_s @ north_up_matrix(orig_shape, k)
    A_up = A[:2, :].copy()
    A_up[1, :] *= -1.0
    return A_up.T


def place_group(g: list[str], M: dict[str, np.ndarray], cr_by: dict[str, np.ndarray],
                keep_by: dict[str, np.ndarray], k_by: dict[str, int],
                anchors: dict[str, SheetAnchor], index: CityIndex) -> dict:
    """Place one joined group `g` as a single rigid body onto `today.npz`, then refine one global 6-DOF affine.
    Returns world `Similarity` + `(3, 2)` affine per sheet (original scan px -> EPSG:2227 ft) plus residuals."""
    pts_s: dict[str, np.ndarray] = {}
    for s in g:
        xy = np.asarray(cr_by[s], dtype=np.float64).reshape(-1, 2)
        if len(xy):
            xy = xy[_inside(keep_by[s], xy)]
        if len(xy):
            pts_s[s] = xy @ M[s][:2, :2].T + M[s][:2, 2]
    if not pts_s:
        raise ValueError("place_group: no crossings in group")
    P_all = np.vstack(list(pts_s.values()))
    if len(P_all) < 3:
        raise ValueError("place_group: fewer than 3 crossings in group")

    # Propose whole-city rigid transforms from each anchored sheet (no extra FFTs needed)
    stride = max(1, len(P_all) // 2000)
    P_sub = P_all[::stride]
    scored = []
    for s in g:
        if s not in anchors:
            continue
        T_cand = anchors[s].M @ np.linalg.inv(M[s])
        sc = math.hypot(float(T_cand[0, 0]), float(T_cand[1, 0]))
        if sc <= 0.0:
            continue
        R = T_cand[:2, :2] / sc
        t = T_cand[:2, 2].copy()
        d_sub, _ = index.tree.query(P_sub @ (sc * R.T) + t)
        llr_sub, *_ = _glrt_evidence(d_sub, index.r_in, index.p0, index.d_block)
        if llr_sub > 0.0:
            scored.append((llr_sub, sc, R, t))
    scored.sort(key=lambda x: x[0], reverse=True)

    # Deduplicate initial proposals and polish the top 3 on the full citywide crossing cloud
    c_all = P_all.mean(axis=0)
    seeds = []
    for _, sc, R, t in scored:
        cen = c_all @ (sc * R.T) + t
        if any(float(np.hypot(*(cen - c_prev))) < 2.0 * index.d_block for _, _, _, c_prev in seeds):
            continue
        seeds.append((sc, R, t, cen))
        if len(seeds) == 3:
            break
    if not seeds:
        # Fallback if no individual sheet anchored: locate the densest single sheet and lift via inv(M[sh])
        sh = max(pts_s, key=lambda s: len(pts_s[s]))
        cr_sh = np.asarray(cr_by[sh], dtype=np.float64).reshape(-1, 2)
        cr_sh = cr_sh[_inside(keep_by[sh], cr_sh)]
        if len(cr_sh) < 3:
            raise ValueError("place_group: densest sheet has fewer than 3 crossings")
        d_nn = cKDTree(cr_sh).query(cr_sh, k=2)[0][:, 1]
        pos_nn = d_nn[d_nn > 0.0]
        if not len(pos_nn):
            raise ValueError("place_group: degenerate coincident crossings")
        s0 = float(np.clip(index.d_block / float(np.median(pos_nn)), 0.5, 12.0))
        h_sh, w_sh = keep_by[sh].shape
        c0_sh = np.array([w_sh / 2.0, h_sh / 2.0], dtype=np.float64)
        span_sh = max(float(np.max(np.ptp(cr_sh, axis=0))), 0.5 * float(max(h_sh, w_sh)))
        step = float(np.clip(2.0 * index.sigma_ft / max(0.5 * span_sh * s0, 1.0), 0.015, 0.08))
        scs = np.exp(np.linspace(-0.35, 0.35, int(math.ceil(0.70 / step)) | 1))
        da = max(math.degrees(step), 3.0)

        def _ok_fb(anc: SheetAnchor, n_hyp: int) -> bool:
            return (
                anc.n_in >= min(12, len(cr_sh))
                and anc.llr >= math.log(max(index.ny * index.nx * max(n_hyp, 1), 2))
            )

        cs = search_sheet(index, cr_sh, c0_sh, s0, 0.0, scs, (-da, 0.0, da), span_px=span_sh, keep_mask=keep_by[sh])
        if not (cs and _ok_fb(cs[0][1], len(scs) * 3) and cs[0][1].hit80 >= 0.45):
            angs = tuple(np.linspace(-60.0, 60.0, int(math.ceil(120.0 / math.degrees(step))) | 1))
            cs2 = search_sheet(index, cr_sh, c0_sh, s0, 0.0, scs, angs, span_px=span_sh, keep_mask=keep_by[sh])
            cs = sorted(cs + cs2, key=lambda c: c[0], reverse=True)
        if not cs or cs[0][0] <= 0.0:
            raise ValueError("place_group: failed to locate joined group on today.npz")
        T_fb = cs[0][1].M @ np.linalg.inv(M[sh])
        sc_fb = math.hypot(float(T_fb[0, 0]), float(T_fb[1, 0]))
        R_fb, t_fb = T_fb[:2, :2] / sc_fb, T_fb[:2, 2].copy()
        seeds.append((sc_fb, R_fb, t_fb, c_all @ (sc_fb * R_fb.T) + t_fb))

    best = None
    for sc0, R0, t0, _ in seeds:
        sc, R, t, med_ft, hit, n_in, in_med, llr = icp_refine(index, P_all, sc0, R0, t0)
        # Polish to sub-foot convergence at 0.25 * d_block across the full city
        cut = 0.25 * index.d_block
        for _ in range(5):
            d_cur, idx = index.tree.query(P_all @ (sc * R.T) + t)
            m = d_cur < cut
            if int(m.sum()) < 12:
                break
            sc_n, R_n, t_n = fit_similarity(P_all[m], index.t_xy[idx[m]])
            if abs(math.log(sc_n / sc)) > 0.10:
                break
            step_ft = float(np.hypot(*((c_all @ (sc_n * R_n.T) + t_n) - (c_all @ (sc * R.T) + t))))
            sc, R, t = sc_n, R_n, t_n
            if step_ft < 0.25:
                break
        d_fin, _ = index.tree.query(P_all @ (sc * R.T) + t)
        llr, hit, n_in, in_med = _glrt_evidence(d_fin, index.r_in, index.p0, index.d_block)
        cand = (llr, sc, R, t, float(np.median(d_fin)), float(np.percentile(d_fin, 90)), hit, n_in, in_med)
        if best is None or cand[0] > best[0]:
            best = cand

    llr, sc, R, t, med_ft, p90_ft, hit, n_in, in_med = best
    T_world = np.eye(3, dtype=np.float64)
    T_world[:2, :2], T_world[:2, 2] = sc * R, t
    if len(g) >= 2:
        T_aff, used_aff = _fit_global_affine(index, P_all, sc, R, t, llr, med_ft, n_in)
    else:
        T_aff, used_aff = T_world, False
    T_anc, used_anc = _fit_anchor_global_affine(index, g, M, keep_by, anchors, P_all, T_aff)
    if used_anc:
        T_aff = T_anc
        used_aff = True
        # Keep the reported global similarity aligned with the MAP anchor-consensus affine via polar decomposition
        U_p, sv_p, Vt_p = np.linalg.svd(T_aff[:2, :2])
        R_p = U_p @ Vt_p
        if float(np.linalg.det(R_p)) < 0.0:
            U_p[:, -1] *= -1.0
            R_p = U_p @ Vt_p
        sc_p = math.sqrt(max(float(sv_p[0] * sv_p[1]), 1e-12))
        t_p = (c_all @ T_aff[:2, :2].T + T_aff[:2, 2]) - c_all @ (sc_p * R_p.T)
        T_world = np.eye(3, dtype=np.float64)
        T_world[:2, :2], T_world[:2, 2] = sc_p * R_p, t_p
    if used_aff:
        d_aff, _ = index.tree.query(P_all @ T_aff[:2, :2].T + T_aff[:2, 2])
        llr, hit, n_in, in_med = _glrt_evidence(d_aff, index.r_in, index.p0, index.d_block)
        med_ft, p90_ft = float(np.median(d_aff)), float(np.percentile(d_aff, 90))

    sims: dict[str, Similarity] = {}
    affines: dict[str, np.ndarray] = {}
    per_sheet: dict[str, dict] = {}
    for s in g:
        k = int(k_by[s])
        h_nu, w_nu = keep_by[s].shape
        orig_shape = (w_nu, h_nu) if (k % 2) else (h_nu, w_nu)
        sims[s] = to_world_similarity(T_world, M[s], orig_shape, k)
        affines[s] = to_world_affine(T_aff, M[s], orig_shape, k)
        if s in pts_s:
            d_s, _ = index.tree.query(pts_s[s] @ T_aff[:2, :2].T + T_aff[:2, 2])
            per_sheet[s] = {
                "med_ft": float(np.median(d_s)),
                "p90_ft": float(np.percentile(d_s, 90)),
                "hit_in": float(np.mean(d_s < index.r_in)),
                "n": int(len(d_s)),
            }
        else:
            per_sheet[s] = {"med_ft": float("nan"), "p90_ft": float("nan"), "hit_in": 0.0, "n": 0}

    return {
        "T_world": T_world, "T_affine": T_aff, "world": sims, "affines": affines,
        "med_ft": med_ft, "p90_ft": p90_ft,
        "inlier_med_ft": in_med, "hit_in": hit, "n_in": n_in, "n_total": int(len(P_all)),
        "llr": float(llr), "per_sheet": per_sheet,
    }


# ================================================================ Global graph solvers

SIGMA2_FLOOR = 1.0  # Minimum translation variance (working px^2)
W_TOL = 1e-6        # EM weight convergence tolerance
SHIFT_TOL = 0.05    # Phase-2 shift convergence tolerance (working px)
MAX_ROUNDS = 50     # Iteration cap per solver phase
Q_EPS = 1e-12       # Clip floor for log-odds stability


# ---------------------------------------------------------------- Step 1: global sheet rotations

def solve_turns(g, meas: dict, lab: dict):
    """Solve per-sheet rotations `{sheet: (1.0, th)}` for group `g` from pairwise turns `meas`.
    Runs curvature-weighted Gaussian+uniform EM, 1-D log-lift consensus on conflicted sheets, local-peak
    re-read, and a second EM solve. Returns `(rs, s_rot_rad, pair_weights, notes)`."""
    root = g[0]
    out = {s: (1.0, 0.0) for s in g}
    free = [s for s in g if s != root]
    keys = [e for e in meas if e[0] in g and e[1] in g]
    notes = []
    if not free or not keys:
        return out, math.radians(D_THETA), {}, notes

    col = {s: i for i, s in enumerate(free)}
    A = np.zeros((len(keys), len(free)))
    bt, hv = np.zeros(len(keys)), np.zeros(len(keys))
    has_rows = all(len(meas[e]) >= 3 and meas[e][2] is not None and len(meas[e][2]) > 0 for e in keys)
    for i, (a, b) in enumerate(keys):
        if b != root:
            A[i, col[b]] = 1.0
        if a != root:
            A[i, col[a]] = -1.0
        bt[i], hv[i] = meas[(a, b)][:2]

    dth = D_THETA
    span_rad = math.radians(2.0 * TURN_MAX_DEG)
    floor2 = math.radians(dth / 2.0) ** 2
    rows = {e: np.asarray(meas[e][2], float) for e in keys} if has_rows else {}
    nt = len(rows[keys[0]]) if has_rows else 0
    curv_step = max(int(round(2.0 / dth)), 1)

    def _prec(bt_v):
        if not has_rows:
            return np.ones(len(keys), float)
        curv = np.zeros(len(keys), float)
        for i, e in enumerate(keys):
            r = rows[e]
            k = int(round((-math.degrees(float(bt_v[i]))) / dth)) % nt
            curv[i] = max((2.0 * float(r[k]) - float(r[(k - curv_step) % nt]) - float(r[(k + curv_step) % nt]))
                          / ((curv_step * dth) ** 2), 1e-6)
        med_c = float(np.median(curv))
        return curv / med_c if med_c > 0 else np.ones(len(keys), float)

    def _run_em(bt_v, w_init, prec):
        w = np.clip(w_init, 1e-3, 1.0)
        sig2 = floor2
        for it in range(MAX_ROUNDS):
            sw = np.sqrt(np.maximum(w * prec, 1e-12))
            xt = np.linalg.lstsq(A * sw[:, None], bt_v * sw, rcond=None)[0]
            res = A @ xt - bt_v
            if it == 0 and len(keys) > len(free):
                sig2 = max((1.4826 * float(np.median(np.sqrt(prec) * np.abs(res)))) ** 2, floor2)
            else:
                sig2 = max(float((w * prec * res ** 2).sum() / max(w.sum(), 1e-12)), floor2)
            var_e = np.clip(sig2 / prec, floor2, span_rad ** 2 / 12.0)
            w_new = expit(-0.5 * res ** 2 / var_e - 0.5 * np.log(2.0 * np.pi * var_e) + math.log(span_rad))
            if float(np.max(np.abs(w_new - w))) < W_TOL:
                w = w_new
                break
            w = w_new
        return xt, w, sig2

    xt, w, sig2 = _run_em(bt, hv, _prec(bt))

    if has_rows:
        angs_deg = (np.arange(nt) * dth + 90.0) % 180.0 - 90.0
        in_band = np.abs(angs_deg) <= TURN_MAX_DEG
        lift, bg_map = {}, {}
        for e, r in rows.items():
            pos = r[in_band & (r > 0)]
            bg = float(pos.mean()) if len(pos) else 1e-12
            bg_map[e] = bg
            L = np.zeros(nt, float)
            ok = in_band & (r > bg)
            L[ok] = np.log(r[ok] / bg)
            lift[e] = L

        deg = {root: 0.0, **{s: -math.degrees(float(xt[col[s]])) for s in free}}
        inc = {s: [] for s in g}
        for i, (a, b) in enumerate(keys):
            inc[a].append((b, (a, b), -1, float(w[i])))
            inc[b].append((a, (a, b), +1, float(w[i])))
        inlier_n = {s: sum(1 for _, _, _, wi in inc[s] if wi >= 0.5) for s in g}
        anc = max(g, key=lambda s: (inlier_n[s], s == root))
        conflicted = [s for s in g if s != anc and any(wi < 0.5 for _, _, _, wi in inc[s])]
        anchored = {anc} | {s for s in g if inlier_n[s] > 0 and s not in conflicted}
        anchored |= {s for s in conflicted if inlier_n[s] >= 2 and inlier_n[s] >= len(inc[s]) - inlier_n[s]}
        conflicted.sort(key=lambda s: (s in anchored, inlier_n[s]))
        grid_idx = np.arange(nt)
        if conflicted:
            for _ in range(MAX_ROUNDS):
                moved = False
                for s in conflicted:
                    tot = np.zeros(nt, float)
                    n_used = 0
                    for nb, e, sgn, _ in inc[s]:
                        if nb not in anchored:
                            continue
                        k_nb = int(round(deg[nb] / dth)) % nt
                        tot += lift[e][(grid_idx - k_nb) % nt if sgn == +1 else (k_nb - grid_idx) % nt]
                        n_used += 1
                    if n_used == 0 or float(tot.max()) <= 0.0:
                        continue
                    best_deg = float(angs_deg[int(np.argmax(tot))])
                    if abs(((best_deg - deg[s] + 90.0) % 180.0) - 90.0) > dth or s not in anchored:
                        deg[s] = best_deg
                        anchored.add(s)
                        moved = True
                if not moved:
                    break
            if root != anc:
                d0 = deg[root]
                deg = {s: ((v - d0 + 90.0) % 180.0) - 90.0 for s, v in deg.items()}

        bt2, hv2 = bt.copy(), hv.copy()
        for i, e in enumerate(keys):
            a, b = e
            r = rows[e]
            rel = ((deg[b] - deg[a] + 90.0) % 180.0) - 90.0
            if abs(rel) <= TURN_MAX_DEG + 2.0 * dth:
                k = int(round(float(np.clip(rel, -TURN_MAX_DEG, TURN_MAX_DEG)) / dth)) % nt
                for _ in range(nt):
                    best_val, best_idx = r[k], k
                    for idx in ((k - 1) % nt, (k + 1) % nt):
                        if in_band[idx] and r[idx] > best_val:
                            best_val, best_idx = r[idx], idx
                    if best_idx == k:
                        break
                    k = best_idx
                if r[k] > bg_map[e]:
                    ft = k + parabola(r[(k - 1) % nt], r[k], r[(k + 1) % nt])
                    bt2[i] = -math.radians((ft * dth + 90.0) % 180.0 - 90.0)
                    hv2[i] = float(r[k])
        bt, hv = bt2, hv2
        xt, w, sig2 = _run_em(bt, hv, _prec(bt))

    for s in free:
        out[s] = (1.0, float(xt[col[s]]))
    rot_w = dict(zip(keys, (float(v) for v in w)))
    for i, e in enumerate(keys):
        if w[i] < 0.5:
            notes.append(f"pair {lab[e[0]]}-{lab[e[1]]}: rotation outlier downweighted "
                         f"(measured {-math.degrees(bt[i]):+.2f} deg, solved {-math.degrees(float((A @ xt)[i])):+.2f} deg, w={w[i]:.3f})")
    return out, math.sqrt(sig2), rot_w, notes


# ---------------------------------------------------------------- Step 3: windowing, pruning & evidence choice

def _sbr_and_mean(res: dict):
    mp = res.get("map")
    if mp is None or not res.get("peaks"):
        return 0.0, 0.0
    sc = mp["score"]
    pos = mp["hp"] & (sc > 0)
    mu = float(sc[pos].mean()) if pos.any() else 0.0
    return (float(res["peaks"][0]["score"]) / mu if mu > 0 else 0.0), mu


def window_one(res: dict, t_prior: np.ndarray, rad_wpx: float, peak_r: int = 3) -> dict:
    """Window a pair's match map around `t_prior`, widening once to `2 * rad_wpx` if below extreme-value noise."""
    rw = window_pair_res(res, t_prior, rad_wpx, peak_r=peak_r)
    bg, sd = float(rw.get("bg_full", 0.0)), float(rw.get("sd_full", 0.0))
    z_ev = math.sqrt(2.0 * math.log(max(int(rw.get("allowed_n", 1)), 2)))
    if not rw["peaks"]:
        weak = True
    elif sd > 0.0:
        weak = (float(rw["peaks"][0]["score"]) - bg) < z_ev * sd
    else:
        weak = bg > 0.0 and float(rw["peaks"][0]["score"]) < (1.0 + z_ev) * bg
    if weak:
        rw2 = window_pair_res(res, t_prior, 2.0 * rad_wpx, peak_r=peak_r)
        if rw2["peaks"] and (not rw["peaks"] or float(rw2["peaks"][0]["score"]) > float(rw["peaks"][0]["score"])):
            return rw2
    return rw


def _scale_pair_res(res: dict, k_sc: float) -> dict:
    out = dict(res, score_scale=float(res.get("score_scale", 1.0)) * k_sc)
    out["peaks"] = [dict(p, score=float(p["score"]) * k_sc) for p in out["peaks"]]
    if "bg_full" in out:
        out["bg_full"] = float(out["bg_full"]) * k_sc
    if out.get("map") is not None:
        out["map"] = dict(out["map"], score=(out["map"]["score"] * k_sc).astype(np.float32))
    return out


def _prune_contradicted_priors_with_dropped(
    res_l: dict, priors: dict, anchors: dict, lab: dict, peak_r: int = 3,
    ds: dict[str, int] | None = None, d_block: float = 220.0,
) -> tuple[dict, set[str]]:
    """Un-window any sheet whose `today.npz` prior is contradicted by either an unmistakable single-edge
    print-to-print `lines` peak or >= 2 incident `lines` edges agreeing on a consistent shift vector.
    Returns `(kept_priors, dropped_sheets)`."""
    if not priors or not res_l:
        return dict(priors), set()
    bad_edges = set()
    # Collect per-sheet implied shift vectors (world ft) from outside-window raw `lines` peaks
    sheet_shifts: dict[str, list[tuple[tuple[str, str], np.ndarray]]] = {}
    for e, (t_prior, rad_wpx) in priors.items():
        rl = res_l.get(e)
        if not rl or not rl.get("peaks"):
            continue
        pk1 = rl["peaks"][0]
        sc1, ag1 = float(pk1["score"]), float(pk1.get("agree", 0.0))
        sc2 = float(rl["peaks"][1]["score"]) if len(rl["peaks"]) > 1 else 0.0
        dt_w = np.asarray(pk1["sim"][2], dtype=np.float64) - np.asarray(t_prior, dtype=np.float64)
        if float(np.hypot(*dt_w)) <= rad_wpx or ag1 < 0.45:
            continue
        rlw = window_one(rl, t_prior, rad_wpx, peak_r=peak_r)
        sc_win = float(rlw["peaks"][0]["score"]) if rlw.get("peaks") else 0.0
        # 1) Single-edge unmistakable override (non-periodic seams)
        if ag1 >= 0.50 and sc1 >= 1.8 * max(sc2, 1e-12) and sc1 >= 3.0 * max(sc_win, 1e-12):
            bad_edges.add(e)
        # 2) Multi-edge cycle-consistent candidate (catches 1-block periodic-grid aliases while exceeding
        #    the ~1.15-1.18x shallow-overlap gain of `depth_weight` on regular grids)
        a, b = e
        if sc1 >= 1.35 * max(sc_win, 1e-12) and a in anchors:
            da = float(ds[a]) if (ds is not None and a in ds) else 1.0
            delta_b_ft = anchors[a].M[:2, :2] @ (da * dt_w)
            sheet_shifts.setdefault(b, []).append((e, delta_b_ft))
            sheet_shifts.setdefault(a, []).append((e, -delta_b_ft))

    # Flag any sheet where >= 2 incident raw `lines` edges agree on the same shift vector within 0.35 * d_block
    tol_ft = max(0.35 * d_block, 1.0)
    confirmed_dropped: set[str] = set()
    for u, items in sheet_shifts.items():
        if len(items) < 2:
            continue
        best_cluster: list[tuple[str, str]] = []
        for _, v0 in items:
            cl = [e for e, v in items if float(np.hypot(*(v - v0))) <= tol_ft]
            if len(cl) > len(best_cluster):
                best_cluster = cl
        if len(best_cluster) >= 2:
            confirmed_dropped.add(u)

    if not bad_edges and not confirmed_dropped:
        return dict(priors), set()

    # Greedy hitting set over remaining single-edge contradictions after confirmed multi-edge drops
    rem = {e for e in bad_edges if e[0] not in confirmed_dropped and e[1] not in confirmed_dropped}
    dropped = set(confirmed_dropped)
    while rem:
        n_rem: dict[str, int] = {}
        for a, b in rem:
            n_rem[a], n_rem[b] = n_rem.get(a, 0) + 1, n_rem.get(b, 0) + 1

        def _key(u: str):
            anc = anchors.get(u)
            conf = float(anc.llr) if (anc is not None and anc.llr > 0.0) else ((anc.n_in / max(anc.med_ft, 1.0)) if anc else 0.0)
            return (n_rem[u], -conf, u)

        victim = max(n_rem, key=_key)
        dropped.add(victim)
        rem = {e for e in rem if victim not in e}
    print("  un-windowing contradicted prior on sheet(s): " + ", ".join(lab.get(u, u) for u in sorted(dropped)), flush=True)
    return {e: pr for e, pr in priors.items() if e[0] not in dropped and e[1] not in dropped}, dropped


def prune_contradicted_priors(res_l: dict, priors: dict, anchors: dict, lab: dict, peak_r: int = 3,
                              ds: dict[str, int] | None = None, d_block: float = 220.0) -> dict:
    """Un-window any sheet whose `today.npz` prior is contradicted by either an unmistakable single-edge
    print-to-print `lines` peak or >= 2 incident `lines` edges agreeing on a consistent shift vector."""
    kept, _ = _prune_contradicted_priors_with_dropped(
        res_l, priors, anchors, lab, peak_r=peak_r, ds=ds, d_block=d_block,
    )
    return kept


def select_anchored_evidence(res_l, fail_l, res_f, fail_f, priors, peak_r: int = 3):
    """Pick `lines` vs `frontier` per anchored pair inside its prior window, balancing minority maps to majority bg."""
    all_edges = list(dict.fromkeys([*res_l, *fail_l, *res_f, *fail_f]))
    picked, failed, bgs = {}, {}, {"lines": [], "frontier": []}

    for e in all_edges:
        if e not in priors:
            continue
        t_prior, rad_wpx = priors[e]
        rlw = window_one(res_l[e], t_prior, rad_wpx, peak_r=peak_r) if e in res_l else None
        # Abutting 1-D frontier strips repeat every 1 block, so halve the 2-D `lines` radius
        # (floored at `2 * peak_r`) to keep frontier windows tight against 1-block aliases.
        rad_f = max(2.0 * float(peak_r), 0.5 * float(rad_wpx))
        rfw = window_one(res_f[e], t_prior, rad_f, peak_r=peak_r) if e in res_f else None
        bg_l = float(rlw.get("bg_full", _sbr_and_mean(rlw)[1])) if rlw else 0.0
        bg_f = float(rfw.get("bg_full", _sbr_and_mean(rfw)[1])) if rfw else 0.0
        sd_l, sd_f = (float(rlw.get("sd_full", 0.0)) if rlw else 0.0), (float(rfw.get("sd_full", 0.0)) if rfw else 0.0)
        sc_l = float(rlw["peaks"][0]["score"]) if (rlw and rlw.get("peaks")) else 0.0
        sc_f = float(rfw["peaks"][0]["score"]) if (rfw and rfw.get("peaks")) else 0.0
        sl, sf = (sc_l / bg_l if bg_l > 0 else 0.0), (sc_f / bg_f if bg_f > 0 else 0.0)
        z_ev_l = math.sqrt(2.0 * math.log(max(int(rlw.get("allowed_n", 2)), 2))) if rlw else 0.0
        z_ev_f = math.sqrt(2.0 * math.log(max(int(rfw.get("allowed_n", 2)), 2))) if rfw else 0.0
        lines_sig = ((sc_l - bg_l) >= z_ev_l * sd_l) if sd_l > 0 else (sl >= 1.0 + z_ev_l)
        front_sig = ((sc_f - bg_f) >= z_ev_f * sd_f) if sd_f > 0 else (sf >= 1.0 + z_ev_f)
        al = float(rlw["peaks"][0].get("agree", 0.0)) if (rlw and rlw.get("peaks")) else 0.0
        af = float(rfw["peaks"][0].get("agree", 0.0)) if (rfw and rfw.get("peaks")) else 0.0
        bg_al = float(rlw.get("bg_agree", 0.0)) if rlw else 0.0
        ag_ok = (al >= 0.50 and al > bg_al) if (front_sig and af >= 0.50) else ((al >= 0.25 and al > bg_al) if front_sig else (al > bg_al))
        if rlw and rlw.get("peaks") and sl > sf and lines_sig and ag_ok:
            chosen = dict(rlw, ev="lines", score_scale=1.0)
        elif rfw and rfw.get("peaks"):
            chosen = dict(rfw, ev="frontier", score_scale=1.0)
        elif rlw and rlw.get("peaks"):
            chosen = dict(rlw, ev="lines", score_scale=1.0)
        else:
            failed[e] = "no positive spot inside the coarse prior window: pair not used"
            continue
        picked[e] = chosen
        if chosen.get("bg_full", 0.0) > 0:
            bgs[chosen["ev"]].append(chosen["bg_full"])

    n_l = sum(1 for r in picked.values() if r["ev"] == "lines")
    n_f = sum(1 for r in picked.values() if r["ev"] == "frontier")
    if n_l or n_f:
        maj_ev = "lines" if n_l >= n_f else "frontier"
    else:
        un_l = [_sbr_and_mean(res_l[e])[0] for e in all_edges if e not in priors and e in res_l]
        un_f = [_sbr_and_mean(res_f[e])[0] for e in all_edges if e not in priors and e in res_f]
        maj_ev = "frontier" if (un_f and (not un_l or float(np.median(un_f)) > float(np.median(un_l)))) else "lines"

    for e in all_edges:
        if e in priors:
            continue
        src, src_fail = (res_l, fail_l) if maj_ev == "lines" else (res_f, fail_f)
        alt = res_f if maj_ev == "lines" else res_l
        if e in src:
            r = dict(src[e], ev=maj_ev, score_scale=1.0)
            if r.get("map") is not None:
                r["map"] = {k: v for k, v in r["map"].items() if k != "agree"}
            _, bg = _sbr_and_mean(r)
            r["bg_full"] = bg
            picked[e] = r
            if bg > 0:
                bgs[maj_ev].append(bg)
        elif e in alt and maj_ev == "lines" and alt[e].get("peaks") and float(alt[e]["peaks"][0].get("agree", 0.0)) >= 0.50:
            r = dict(alt[e], ev="frontier", score_scale=1.0)
            if r.get("map") is not None:
                r["map"] = {k: v for k, v in r["map"].items() if k != "agree"}
            _, bg = _sbr_and_mean(r)
            r["bg_full"] = bg
            picked[e] = r
        else:
            failed[e] = src_fail.get(e, "no positive spot: pair not used")

    med_bg_maj = float(np.median(bgs[maj_ev])) if bgs[maj_ev] else 0.0
    if med_bg_maj > 0:
        for e, r in list(picked.items()):
            if r["ev"] != maj_ev and r.get("bg_full", 0.0) > 0:
                picked[e] = _scale_pair_res(r, med_bg_maj / r["bg_full"])

    n_l_tot = sum(1 for r in picked.values() if r["ev"] == "lines")
    n_f_tot = sum(1 for r in picked.values() if r["ev"] == "frontier")
    ev_label = "hybrid" if (n_l_tot > 0 and n_f_tot > 0) else maj_ev
    print(f"anchored auto evidence: {n_l_tot} lines, {n_f_tot} frontier ({len(priors)} windowed) -> {ev_label}", flush=True)
    return ev_label, picked, failed


# ---------------------------------------------------------------- Step 4: two-phase translation mixture & consensus

def _subpixel(z, i: int, j: int):
    fi, fj = float(i), float(j)
    if 0 < i < z.shape[0] - 1 and z[i - 1, j] > 0 and z[i + 1, j] > 0:
        fi += parabola(float(z[i - 1, j]), float(z[i, j]), float(z[i + 1, j]))
    if 0 < j < z.shape[1] - 1 and z[i, j - 1] > 0 and z[i, j + 1] > 0:
        fj += parabola(float(z[i, j - 1]), float(z[i, j]), float(z[i, j + 1]))
    return fi, fj


def _reread_from_map(res: dict, implied_c: np.ndarray, sigma2_w: float, cand):
    """Re-read the MAP shift from sparse candidate pixels `cand = (ii, jj, log_sc)` under `N(shift; implied, sigma2_w I)`."""
    ii, jj, log_sc = cand
    if not len(ii):
        pk0 = res["peaks"][0]
        return pk0["sim"], pk0["centre"], float(pk0["score"])
    mp = res["map"]
    r, th, cb = res["ratio"], res["turn"], res["cb"]
    t_prime = implied_c - (r * (rot(th) @ cb) + mp["o"])
    ic0, ic1 = float(t_prime[1] + mp["off"][1]), float(t_prime[0] + mp["off"][0])
    best = int(np.argmax(log_sc - ((ii - ic0) ** 2 + (jj - ic1) ** 2) / (2.0 * sigma2_w)))
    i, j = int(ii[best]), int(jj[best])
    fi, fj = _subpixel(mp["score"], i, j)
    sim = (r, th, mp["o"] + np.array([fj, fi], float) - mp["off"])
    return sim, apply_sim(sim, cb[None])[0], float(mp["score"][i, j])


def _dilated_lift(res_k: dict, mean_s_k: float, kernel, blur_sigma: float):
    mp = res_k["map"]
    sc = mp["score"]
    pos = mp["hp"] & (sc > mean_s_k)
    L = np.zeros(sc.shape, np.float32)
    L[pos] = ((sc[pos] - mean_s_k) / max(float(mean_s_k), 1e-12)).astype(np.float32)
    lift_k = (0.95 * cv2.dilate(L, kernel)
              + 0.05 * cv2.GaussianBlur(L, (0, 0), max(float(blur_sigma), 1.0), borderType=cv2.BORDER_CONSTANT)).astype(np.float32)
    strong_k = (cv2.dilate(np.where(mp["hp"], sc, 0.0).astype(np.float32), kernel) >= 0.5 * res_k["peaks"][0]["score"]).astype(np.float32)
    return lift_k, strong_k


def _accumulate_consensus(terms, box_cap: int = 16_000_000):
    if not terms:
        return None
    all_p = np.vstack([
        np.array([[0, 0], [L.shape[1] - 1, 0], [0, L.shape[0] - 1], [L.shape[1] - 1, L.shape[0] - 1]], float) @ M_lin.T + M_t
        for L, _, M_lin, M_t in terms
    ])
    x0, y0 = np.floor(all_p.min(0)).astype(int)
    x1, y1 = np.ceil(all_p.max(0)).astype(int) + 1
    W_box, H_box = int(x1 - x0), int(y1 - y0)
    if W_box <= 0 or H_box <= 0 or W_box * H_box > box_cap:
        return None
    acc, sup = np.zeros((H_box, W_box), np.float32), np.zeros((H_box, W_box), np.float32)
    orig = np.array([x0, y0], float)
    for L, S_k, M_lin, M_t in terms:
        M_box = np.hstack([M_lin, (M_t - orig)[:, None]]).astype(np.float64)
        acc += cv2.warpAffine(L, M_box, (W_box, H_box), flags=cv2.INTER_LINEAR, borderValue=0.0)
        sup += cv2.warpAffine(S_k, M_box, (W_box, H_box), flags=cv2.INTER_NEAREST, borderValue=0.0)
    return acc, sup, x0, y0


def _consensus_cuts(sheets, keys, world, w, res, mean_s, rs, blur_sigma: float):
    """Shift a rigid sub-block across any Phase-1 bridge cut if it strictly increases strong cut-edge support."""
    root = sheets[0]
    in_adj = {s: [] for s in sheets}
    in_edges = [k for k in keys if w[k] >= 0.5]
    for a, b in in_edges:
        in_adj[a].append((b, (a, b)))
        in_adj[b].append((a, (a, b)))
    if not in_edges:
        return world, [], []

    def _comp(start, skip_k):
        comp, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for nb, ek in in_adj[u]:
                if ek != skip_k and nb not in comp:
                    comp.add(nb)
                    stack.append(nb)
        return comp

    cuts, seen = [], set()
    for bk in in_edges:
        ca = _comp(bk[0], bk)
        if bk[1] in ca:
            continue
        cb = _comp(bk[1], bk)
        if len(ca) < 2 or len(cb) < 2:
            continue
        small, big = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
        sig = frozenset(small)
        if sig in seen:
            continue
        seen.add(sig)
        cut_edges = [k for k in keys if "map" in res[k] and ((k[0] in small and k[1] in big) or (k[1] in small and k[0] in big))]
        if len(cut_edges) >= 2 and any(w[k] < 0.5 for k in cut_edges):
            cuts.append((small, cut_edges))
    if not cuts:
        return world, [], []

    rad = max(int(math.ceil(blur_sigma)), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    world, best = dict(world), None
    for small, cut_edges in cuts:
        terms = []
        for k in cut_edges:
            lift_k, strong_k = _dilated_lift(res[k], mean_s[k], kernel, blur_sigma)
            mp = res[k]["map"]
            a, b = k
            A = rs[a][0] * rot(rs[a][1])
            d0 = mp["o"] - mp["off"]
            cur_diff = np.asarray(world[b][2], float) - np.asarray(world[a][2], float)
            M_lin, M_t = (A, A @ d0 - cur_diff) if b in small else (-A, cur_diff - A @ d0)
            terms.append((lift_k, strong_k, M_lin, M_t))
        got = _accumulate_consensus(terms)
        if got is None or float(got[0].max()) <= 0.0:
            continue
        acc, sup, x0, y0 = got
        H_box, W_box = acc.shape
        iy, ix = np.unravel_index(int(np.argmax(acc)), acc.shape)
        dt = np.array([x0 + ix, y0 + iy], float)
        ox, oy = int(round(-x0)), int(round(-y0))
        sup_old = int(round(float(sup[oy, ox]))) if (0 <= ox < W_box and 0 <= oy < H_box) else 0
        sup_new = int(round(float(sup[iy, ix])))
        if sup_new > max(sup_old, 1) and float(np.hypot(*dt)) > 1.0:
            rank = (sup_new - sup_old, len(small), sup_new, float(acc[iy, ix]))
            if best is None or rank > best[0]:
                best = (rank, small, dt, cut_edges, terms, sup_old)
    if best is None:
        return world, [], []
    _, small, dt, cut_edges, terms, sup_old = best
    repaired = []
    for k, (_, S_k, M_lin, M_t) in zip(cut_edges, terms):
        px, py = (int(round(v)) for v in np.linalg.solve(M_lin, dt - M_t))
        if 0 <= py < S_k.shape[0] and 0 <= px < S_k.shape[1] and S_k[py, px] > 0.5:
            repaired.append(k)
    if len(repaired) <= max(sup_old, 1):
        return world, [], []
    # Do not accept a cut shift that breaks more `today.npz`-windowed edges than it repairs
    win_old = sum(1 for k in cut_edges if w[k] >= 0.5 and res[k].get("windowed"))
    win_new = sum(1 for k in repaired if res[k].get("windowed"))
    if win_new < win_old:
        return world, [], []
    for s in small:
        world[s] = (world[s][0], world[s][1], np.asarray(world[s][2], float) + dt)
    t_root = np.asarray(world[root][2], float)
    if float(np.hypot(*t_root)) > 0.0:
        world = {s: (world[s][0], world[s][1], np.asarray(world[s][2], float) - t_root) for s in sheets}
    return world, sorted(small), repaired


def _consensus_2d(sheets, keys, world, w, res, mean_s, rs, blur_sigma: float):
    """Reposition conflicted sheets onto the joint maximum of their anchored neighbours' dilated match maps."""
    root = sheets[0]
    inc = {s: [] for s in sheets}
    for k in keys:
        if "map" in res[k]:
            inc[k[0]].append((k[1], k))
            inc[k[1]].append((k[0], k))
    inlier_n = {s: sum(1 for _, k in inc[s] if w[k] >= 0.5) for s in sheets}
    seen_c, comps = set(), []
    for s0 in sheets:
        if s0 in seen_c:
            continue
        comp, stack = set(), [s0]
        seen_c.add(s0)
        while stack:
            u = stack.pop()
            comp.add(u)
            for nb, k in inc[u]:
                if w[k] >= 0.5 and nb not in seen_c:
                    seen_c.add(nb)
                    stack.append(nb)
        comps.append(comp)
    core = max(comps, key=lambda c: (len(c), root in c))
    # Skip sheets only when *all* incident edges carry `today.npz` prior windows; a single fallback windowed edge
    # must not disable consensus on a sheet's un-windowed edges.
    conflicted = [
        s for s in sheets
        if inc[s]
        and ((s not in core) or any(w[k] < 0.5 for _, k in inc[s]))
        and not all(res[k].get("windowed") for _, k in inc[s])
    ]
    if not conflicted:
        return world, []
    anchored = {s for s in core if inlier_n[s] > 0 and s not in conflicted}
    anchored |= {s for s in core if inlier_n[s] >= 2 and inlier_n[s] >= len(inc[s]) - inlier_n[s]}
    if not anchored:
        anchored, conflicted = {root}, [s for s in conflicted if s != root]

    rad = max(int(math.ceil(blur_sigma)), 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    lift, strong = {}, {}
    for _, k in [item for s in conflicted for item in inc[s]]:
        if k not in lift:
            lift[k], strong[k] = _dilated_lift(res[k], mean_s[k], kernel, blur_sigma)

    orig_anchored, world, moved_sheets = set(anchored), dict(world), []
    for _ in range(min(max(len(conflicted) + 2, 3), MAX_ROUNDS)):
        any_moved = False
        order = sorted(conflicted, key=lambda s: (
            s in orig_anchored,
            -sum(1 for nb, _ in inc[s] if nb in anchored),
            -max((res[k]["peaks"][0]["score"] for nb, k in inc[s] if nb in anchored), default=0.0),
        ))
        for s in order:
            terms = []
            for nb, k in inc[s]:
                if nb not in anchored:
                    continue
                mp = res[k]["map"]
                a, b = k
                A = rs[a][0] * rot(rs[a][1])
                d0 = mp["o"] - mp["off"]
                t_nb = np.asarray(world[nb][2], float)
                M_lin, M_t = (A, t_nb + A @ d0) if s == b else (-A, t_nb - A @ d0)
                terms.append((lift[k], strong[k], M_lin, M_t))
            got = _accumulate_consensus(terms)
            if got is None or float(got[0].max()) <= 0.0:
                continue
            acc, sup, x0, y0 = got
            H_box, W_box = acc.shape
            iy, ix = np.unravel_index(int(np.argmax(acc)), acc.shape)
            t_new, t_old = np.array([x0 + ix, y0 + iy], float), np.asarray(world[s][2], float)
            if s in orig_anchored:
                ox, oy = int(round(t_old[0] - x0)), int(round(t_old[1] - y0))
                sup_old = int(round(float(sup[oy, ox]))) if (0 <= ox < W_box and 0 <= oy < H_box) else 0
                if int(round(float(sup[iy, ix]))) <= max(sup_old, inlier_n[s]):
                    continue
            # Never break an already-inlier windowed edge when moving a partially windowed sheet
            breaks_win = False
            for (nb, k), (_, S_k, M_lin, M_t) in zip([(nb, k) for nb, k in inc[s] if nb in anchored], terms):
                if res[k].get("windowed") and w[k] >= 0.5:
                    px, py = (int(round(v)) for v in np.linalg.solve(M_lin, t_new - M_t))
                    if not (0 <= py < S_k.shape[0] and 0 <= px < S_k.shape[1] and S_k[py, px] > 0.5):
                        breaks_win = True
                        break
            if breaks_win:
                continue
            moved_dist = float(np.hypot(*(t_new - t_old)))
            if moved_dist > 1.0 or s not in anchored:
                world[s] = (world[s][0], world[s][1], t_new)
                anchored.add(s)
                if moved_dist > 1.0 and s not in moved_sheets:
                    moved_sheets.append(s)
                any_moved = True
        if not any_moved:
            break
    t_root = np.asarray(world[root][2], float)
    if float(np.hypot(*t_root)) > 0.0:
        world = {s: (world[s][0], world[s][1], np.asarray(world[s][2], float) - t_root) for s in sheets}
    return world, moved_sheets


def solve_mixture(sheets, keys, res: dict, rs: dict, d_root: int, peak_r: int = 3):
    """Two-phase mixture translation solve: Phase-1 EM on top peaks, 2-D map consensus, Phase-2 MAP re-read.
    Returns `(world, w, sigma_page, rounds, cur_sim, log)`."""
    if not keys:
        return {s: (rs[s][0], rs[s][1], np.zeros(2)) for s in sheets}, {}, math.sqrt(SIGMA2_FLOOR) * d_root, 0, {}, []
    tops = [res[k]["peaks"][0]["score"] for k in keys if res[k]["peaks"]]
    med_t = float(np.median(tops)) if tops else 1.0
    q0 = {k: float(np.clip(res[k]["peaks"][0]["score"] / (res[k]["peaks"][0]["score"] + med_t), Q_EPS, 1.0 - Q_EPS))
          if med_t > 0 else 0.5 for k in keys}
    top_sim = {k: res[k]["peaks"][0]["sim"] for k in keys}
    top_c = {k: res[k]["peaks"][0]["centre"] for k in keys}
    log_Av = np.log([max(float(res[k]["allowed_n"]), 1.0) for k in keys])
    mean_s = {}
    for k in keys:
        if res[k].get("bg_full", 0.0) > 0.0:
            mean_s[k] = float(res[k]["bg_full"])
        elif res[k].get("map") is not None:
            pos = res[k]["map"]["hp"] & (res[k]["map"]["score"] > 0)
            mean_s[k] = float(res[k]["map"]["score"][pos].mean()) if pos.any() else 1e-12
        else:
            mean_s[k] = 1e-12

    # Phase 1: settle outlier weights on top peaks (weighted by distinctness (T - R) / T)
    q_p1 = {}
    for k in keys:
        pks = res[k]["peaks"]
        T, R = pks[0]["score"], (pks[1]["score"] if len(pks) > 1 else 0.0)
        q_p1[k] = float(np.clip(q0[k] * (min(max((T - R) / T, 1e-3), 1.0) if T > 0 else 1e-3), Q_EPS, 1.0 - Q_EPS))
    w, qv0 = dict(q_p1), np.array([q_p1[k] for k in keys])
    log, sigma2_w, world, p1_rounds = [], SIGMA2_FLOOR, None, 0
    for rnd in range(1, MAX_ROUNDS + 1):
        p1_rounds = rnd
        world = solve_shift(sheets, [{"a": k[0], "b": k[1], "sim": top_sim[k], "w": w[k]} for k in keys], sheets[0], rs)
        implied_c = {k: apply_sim(relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        r2_w = np.array([float(np.sum((top_c[k] - implied_c[k]) ** 2)) for k in keys])
        wv = np.array([w[k] for k in keys])
        if rnd == 1 and len(keys) > len(sheets) - 1:
            sigma2_w = max(float(np.median(r2_w)) / (2.0 * math.log(2.0)), SIGMA2_FLOOR)
        else:
            sigma2_w = max(float((wv * r2_w).sum() / max(2.0 * wv.sum(), 1e-12)), SIGMA2_FLOOR)
        new = expit(np.log(qv0) - r2_w / (2.0 * sigma2_w) - math.log(2.0 * math.pi * sigma2_w) - (np.log1p(-qv0) - log_Av))
        change = float(np.max(np.abs(new - wv)))
        w = dict(zip(keys, (float(x) for x in new)))
        if change < W_TOL:
            break

    # 2-D map consensus: rigid-block bridge cuts, then individual conflicted sheets
    blur_sigma = max(math.sqrt(sigma2_w), float(peak_r))
    for _ in range(len(sheets)):
        world, cut_moved, repaired = _consensus_cuts(sheets, keys, world, w, res, mean_s, rs, blur_sigma)
        if not cut_moved:
            break
        log.append(f"    bridge-cut consensus shifted: {', '.join(cut_moved)}")
        w, rep_set, blk_set = dict(w), set(repaired), set(cut_moved)
        for k in repaired:
            w[k] = 1.0
        for k in keys:
            if ((k[0] in blk_set) != (k[1] in blk_set)) and k not in rep_set:
                w[k] = 0.0
    world, moved = _consensus_2d(sheets, keys, world, w, res, mean_s, rs, blur_sigma)
    if moved:
        log.append(f"    2-D consensus repositioned: {', '.join(moved)}")

    # Phase 2: alternate sparse MAP re-reads and weighted least squares
    cur_sim, cur_c = dict(top_sim), dict(top_c)
    cur_sc = {k: float(res[k]["peaks"][0]["score"]) for k in keys}
    p2_cands = {}
    for k in keys:
        if "map" not in res[k]:
            continue
        mp = res[k]["map"]
        sc = mp["score"]
        ii, jj = np.nonzero(mp["hp"] & (sc > 0) & (sc >= max(0.5 * res[k]["peaks"][0]["score"], mean_s[k])))
        p2_cands[k] = (ii.astype(np.float64), jj.astype(np.float64), np.log(sc[ii, jj].astype(np.float64)))
    read_floor = max(float(peak_r) ** 2, SIGMA2_FLOOR)
    sig2_read, p2_rounds = max(sigma2_w, read_floor), 0
    for rnd in range(1, MAX_ROUNDS + 1):
        p2_rounds = rnd
        implied_c = {k: apply_sim(relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        max_shift = 0.0
        for k, cand in p2_cands.items():
            sim_n, c_n, sc_n = _reread_from_map(res[k], implied_c[k], sig2_read, cand)
            max_shift = max(max_shift, float(np.hypot(*(c_n - cur_c[k]))))
            cur_sim[k], cur_c[k], cur_sc[k] = sim_n, c_n, sc_n
        r2_w = np.array([float(np.sum((cur_c[k] - implied_c[k]) ** 2)) for k in keys])
        wv = np.array([w[k] for k in keys])
        qv = np.array([float(np.clip(cur_sc[k] / (cur_sc[k] + med_t) if (cur_sc[k] + med_t) > 0 else 0.5, Q_EPS, 1.0 - Q_EPS)) for k in keys])
        new = expit(np.log(qv) - r2_w / (2.0 * sigma2_w) - math.log(2.0 * math.pi * sigma2_w) - (np.log1p(-qv) - log_Av))
        change = float(np.max(np.abs(new - wv)))
        w = dict(zip(keys, (float(x) for x in new)))
        world = solve_shift(sheets, [{"a": k[0], "b": k[1], "sim": cur_sim[k], "w": w[k]} for k in keys], sheets[0], rs)
        implied_new = {k: apply_sim(relative(world, *k), res[k]["cb"][None])[0] for k in keys}
        r2_new = np.array([float(np.sum((cur_c[k] - implied_new[k]) ** 2)) for k in keys])
        sigma2_w = max(float((new * r2_new).sum() / max(2.0 * new.sum(), 1e-12)), SIGMA2_FLOOR)
        sig2_read = max(sigma2_w, read_floor)
        if change < W_TOL and max_shift < SHIFT_TOL:
            break
    return world, w, math.sqrt(sigma2_w) * d_root, p1_rounds + p2_rounds, cur_sim, log


# ---------------------------------------------------------------- Step 5: full-resolution crossing refinement

def solve_held(sheets, corr: dict, root: str, M: dict, hold: dict,
               s_rot: float, s_size: float, sigma2_c: float, radii: dict | None = None) -> dict:
    """Jointly refine every sheet's 4-DOF similarity from matched crossings with mixture outlier weighting
    (Gaussian vs uniform-on-disc(`pi R_e^2`)) and weak rotation/scale regularization toward `hold`."""
    free = [s for s in sheets if s != root]
    M_cur = {s: M[s].copy() for s in sheets}
    if not free or not any(len(v[0]) for v in corr.values()):
        return M_cur
    col = {s: 4 * i for i, s in enumerate(free)}
    disc_area = {e: max(math.pi * (radii[e] * math.hypot(M_cur[e[0]][0, 0], M_cur[e[0]][1, 0])) ** 2, 1.0)
                 for e in corr} if radii else {}
    w_cr = {e: np.ones(len(v[0]), float) for e, v in corr.items()}
    sig2 = max(float(sigma2_c), 1.0)

    for it in range(5 if radii else 1):
        if radii and it > 0:
            all_d2, all_w, edge_d2 = [], [], {}
            for e, (pa, pb) in corr.items():
                a, b = e
                u = (pa @ M_cur[a][:2, :2].T + M_cur[a][:2, 2]) - (pb @ M_cur[b][:2, :2].T + M_cur[b][:2, 2])
                d2 = (u * u).sum(1)
                edge_d2[e] = d2
                all_d2.append(d2)
                all_w.append(w_cr[e])
            w_cat, d2_cat = np.concatenate(all_w), np.concatenate(all_d2)
            if it == 1:
                sig2, pi_in = max(float(np.median(d2_cat)) / (2.0 * math.log(2.0)), 1.0), 0.5
            else:
                sig2 = max(float((w_cat * d2_cat).sum() / max(2.0 * w_cat.sum(), 1e-12)), 1.0)
                pi_in = float(np.clip(w_cat.mean(), 1e-3, 1.0 - 1e-3))
            logit_pi = math.log(pi_in / (1.0 - pi_in))
            for e, d2 in edge_d2.items():
                w_cr[e] = expit(logit_pi + math.log(disc_area[e]) - d2 / (2.0 * sig2) - math.log(2.0 * math.pi * sig2))

        cur = {s: matrix_sim(M_cur[s])[:2] for s in sheets}
        rows, rhs = [], []
        for (a, b), (pa, pb) in corr.items():
            wc = np.sqrt(np.maximum(w_cr[(a, b)], 1e-12) / sig2)
            qa, qb = pa @ M_cur[a][:2, :2].T, pb @ M_cur[b][:2, :2].T
            for c in (0, 1):
                A = np.zeros((len(pa), 4 * len(free)))
                const = qa[:, c] - qb[:, c]
                for s, q, sign in ((a, qa, 1.0), (b, qb, -1.0)):
                    if s == root:
                        const = const + sign * M_cur[root][c, 2]
                    else:
                        A[:, col[s]] += sign * (-q[:, 1] if c == 0 else q[:, 0])
                        A[:, col[s] + 1] += sign * q[:, c]
                        A[:, col[s] + 2 + c] += sign
                rows.append(A * wc[:, None])
                rhs.append(-const * wc)
        for s in free:
            rF, thF = hold[s]
            r0, th0 = cur[s]
            A = np.zeros((2, 4 * len(free)))
            A[0, col[s]], A[1, col[s] + 1] = 1.0 / s_rot, 1.0 / s_size
            rows.append(A)
            rhs.append(np.array([(thF - th0) / s_rot, (math.log(rF) - math.log(r0)) / s_size]))
        x = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        for s in free:
            dth, ds, tx, ty = x[col[s]:col[s] + 4]
            r0, th0 = cur[s]
            M_cur[s] = sim_matrix((r0 * math.exp(ds), th0 + dth, np.array([tx, ty])))
    return M_cur


# ================================================================ End-to-end orchestration, I/O & previews

STREET_PX = 3                        # Working grid resolution: ~3 working px per street width
MAX_SIDE = 7999                      # Preview image size cap (px)
POOL = min(os.cpu_count() or 4, 8)   # Worker threads (cv2/scipy/PIL release the GIL)
ROUNDS = 3                           # Crossing match-and-solve refinement rounds
MIN_MATCHES = 3                      # Minimum crossing pairs for a 2-D similarity

Image.MAX_IMAGE_PIXELS = None
Image.preinit()


class Stop(SystemExit):
    """Clean pipeline stop naming the missing input or failed precondition."""


# ---------------------------------------------------------------- inputs & geometry helpers

def nat(s: str):
    """Natural sort key (`sheet_2` before `sheet_10`)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def neighbour_edges(series: str, sheets: list[str]) -> list[tuple[str, str, str, str]]:
    """Read unordered neighbour pairs `[(a, b, side_a, side_b)]` from `inputs/sheet_neighbours.csv`."""
    rows: dict[tuple[str, str], str] = {}
    with open(config.INPUTS_DIR / "sheet_neighbours.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["series"] != series:
                continue
            for x in (r["sheet"], r["neighbour"]):
                if x not in sheets:
                    raise Stop(f"{series}: inputs/sheet_neighbours.csv names unknown sheet {x!r}")
            key = (r["sheet"], r["neighbour"])
            if key in rows and rows[key] != r["side"]:
                raise Stop(f"{series}: conflicting sides for {key}: {rows[key]} vs {r['side']}")
            rows[key] = r["side"]
    if not rows:
        raise Stop(f"{series}: no rows in inputs/sheet_neighbours.csv")
    couples = sorted({tuple(sorted(k, key=nat)) for k in rows}, key=lambda c: (nat(c[0]), nat(c[1])))
    return [(a, b, rows.get((a, b)) or OPP[rows[(b, a)]], rows.get((b, a)) or OPP[rows[(a, b)]])
            for a, b in couples]


def labels(series: str, sheets: list[str]) -> dict[str, str]:
    """Short printed sheet label (e.g. `4`, `5a`) from `inputs/page_kinds.csv`, falling back to page id suffix."""
    dist = {}
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["series"] == series:
                dist[r["sheet"]] = r.get("district") or ""
    out = {}
    for s in sheets:
        m = re.search(r"(?:_sheet_|^section_)([0-9]+[a-z]?)(?:_|$)", dist.get(s, ""))
        out[s] = m.group(1) if m else (s.rsplit("-", 1)[-1] if "-" in s else s[-4:])
    return out


def quarter(sid: str) -> int:
    """Counter-clockwise quarter turns (`np.rot90`) that orient a scan north-up."""
    return int(round(place_data.way_up(sid) / (math.pi / 2)))


def north_up(arr: np.ndarray, k: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(arr, k)) if k else arr


def points_north_up(xy: np.ndarray, shape: tuple[int, int], k: int) -> np.ndarray:
    """Rotate `(x, y)` points on an `(h, w)` page to match `north_up(arr, k)`."""
    h, w = shape
    x, y = np.asarray(xy, float).reshape(-1, 2).T
    k %= 4
    if k == 1:
        x, y = y, w - 1 - x
    elif k == 2:
        x, y = w - 1 - x, h - 1 - y
    elif k == 3:
        x, y = h - 1 - y, x
    return np.stack([x, y], 1)


def frame_angle(series: str, s: str) -> float:
    """Frame cut tilt in `[-45, 45)` degrees clockwise from `outline.json`."""
    shape = json.loads((config.DATA_DIR / "frame" / series / s / "outline.json").read_text()).get("shape") or {}
    frame = shape.get("frame") or {}
    phi = frame["angle"] if "angle" in frame else frame.get("phi", 0.0)
    return (phi + 45.0) % 90.0 - 45.0


def load_series_data(series: str, sheets: list[str], ex=None, streets_root: Path | None = None) -> dict:
    """Load north-up `(keep, xy, skeleton, width_med, width_px, k)` once per sheet."""
    sroot = Path(streets_root) if streets_root is not None else config.DATA_DIR / "streets"

    def _one(s):
        k = quarter(f"{series}/{s}")
        keep = north_up(place_data.frame_cut(series, s), k)
        c = place_data.load_crossings(sroot / series / f"{s}.npz")
        return s, (keep, points_north_up(c.xy, c.skeleton.shape, k), north_up(c.skeleton, k),
                   float(np.median(c.width_px)) if len(c.width_px) else 1.0, c.width_px, k)

    return dict(ex.map(_one, sheets) if ex is not None else (_one(s) for s in sheets))


def working_scales(sheets: list[str], sheet_data: dict):
    """Per-sheet working pixel sizes `(d_base, ds, med_width)`. Gives a mixed-DPI sheet its own `d_s`."""
    hs = {s: sheet_data[s][0].shape[0] for s in sheets}
    w = {s: sheet_data[s][4] for s in sheets}
    h_med = float(np.median(list(hs.values())))
    ws_med = {s: float(np.median(w[s])) for s in sheets if len(w[s])}
    w_med = float(np.median(list(ws_med.values()))) if ws_med else 0.0
    # Split off a sheet only when BOTH height and street width diverge >20% (genuine DPI difference, not wider margins)
    base_set = {
        s for s in sheets
        if (h_med > 0 and abs(hs[s] / h_med - 1.0) <= 0.2)
        or (s in ws_med and w_med > 0 and abs(ws_med[s] / w_med - 1.0) <= 0.2)
    } or set(sheets)
    base_ws = [w[s] for s in sheets if s in base_set and len(w[s])] or [w[s] for s in sheets if len(w[s])]
    med = float(np.median(np.concatenate(base_ws)))
    d_base = max(1, int(round(med / STREET_PX)))
    ds = {s: d_base if s in base_set else max(1, int(round(d_base * hs[s] / h_med))) for s in sheets}
    return d_base, ds, med


def groups(sheets: list[str], edges) -> list[list[str]]:
    """Connected components of sheets with >= 1 edge, each in `nat` order (largest first)."""
    adj: dict[str, set[str]] = {}
    for e in edges:
        adj.setdefault(e[0], set()).add(e[1])
        adj.setdefault(e[1], set()).add(e[0])
    seen, out = set(), []
    for s in sorted(sheets, key=nat):
        if s in seen or not adj.get(s):
            continue
        comp, q = [], deque([s])
        seen.add(s)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in sorted(adj[u], key=nat):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        out.append(sorted(comp, key=nat))
    return sorted(out, key=lambda g: (-len(g), nat(g[0])))


def page_matrix(sim, d_root: int, d_s: int | None = None) -> np.ndarray:
    """Convert a working-grid similarity into a 3x3 page-px similarity (`sheet -> root`)."""
    d_s = d_root if d_s is None else d_s
    W2P_r = np.array([[d_root, 0, (d_root - 1) / 2], [0, d_root, (d_root - 1) / 2], [0, 0, 1]], float)
    W2P_s = np.array([[d_s, 0, (d_s - 1) / 2], [0, d_s, (d_s - 1) / 2], [0, 0, 1]], float)
    return W2P_r @ sim_matrix(sim) @ np.linalg.inv(W2P_s)


# ---------------------------------------------------------------- core pipeline

def _join_group(g: list[str], P: dict, sheet_data: dict, ex, T: dict) -> dict:
    """Run Step 4 (translation mixture) and Step 5 (full-res crossing refinement) for one connected group."""
    ds, results = P["ds"], P["results"]
    d_root = ds[g[0]]
    g_set = set(g)
    ge = [e for e in P["edges"] if e[0] in g_set and e[1] in g_set and (e[0], e[1]) in results]
    eds = [(e[0], e[1]) for e in ge]
    r0, th0 = P["rs"][g[0]]
    rs_g = {s: (P["rs"][s][0] / r0, ((P["rs"][s][1] - th0 + math.pi) % (2.0 * math.pi)) - math.pi) for s in g}
    rs_g[g[0]] = (1.0, 0.0)

    # Step 4: coarse translation mixture solve
    t0 = time.perf_counter()
    world, w_mix, sigma_mix, rounds, cur_sim, clog = solve_mixture(g, eds, results, rs_g, d_root, peak_r=STREET_PX)
    T["mixture solve"] = T.get("mixture solve", 0.0) + time.perf_counter() - t0
    for line in clog:
        print(line, flush=True)

    # Step 5: ROUNDS rounds of full-res crossing matching & held similarity refinement
    t0 = time.perf_counter()
    M = {s: page_matrix(world[s], d_root, ds[s]) for s in g}
    hold_page = {s: (d_root / ds[s] * rs_g[s][0], rs_g[s][1]) for s in g}
    sig_c, stats_last, s_size_g, skipped = {}, {}, P["s_size"], None

    def _match_one(pair):
        a, b = pair
        Mab = np.linalg.inv(M[a]) @ M[b]
        min_r_a = float((P.get("min_r_px") or {}).get(a, 0.0))
        try:
            got = match_crossings(P["pics"][a][0], ds[a], sheet_data[a][0], sheet_data[a][1],
                                  sheet_data[b][0], sheet_data[b][1], Mab, min_r=min_r_a)
        except Exception as err:  # noqa: BLE001
            return pair, f"{type(err).__name__}: {err}", Mab
        return pair, got, Mab

    for rnd in range(ROUNDS + 1):
        corr, radii, stats_last = {}, {}, {}
        for e, got, Mab in ex.map(_match_one, eds):
            if isinstance(got, str) or got[2] is None:
                stats_last[e] = {"n": 0, "R": None}
                continue
            pa, pb, R = got
            if len(pa):
                d_ep = np.hypot(*(pa - (pb @ Mab[:2, :2].T + Mab[:2, 2])).T)
                stats_last[e] = {"n": len(pa), "R": R, "med": float(np.median(d_ep)), "p90": float(np.percentile(d_ep, 90))}
            else:
                stats_last[e] = {"n": 0, "R": R}
            # Only overlapping (`lines`) edges have 2-D crossing overlap; abutting `frontier` edges only touch
            # along a 1-D border where collinear crossings are ill-conditioned for 4-DOF scale/rotation.
            if (results[e].get("ev") != "frontier"
                    and not (rnd == 0 and w_mix.get(e, 1.0) < 0.5)
                    and len(pa) >= MIN_MATCHES):
                corr[e], radii[e] = (pa, pb), R
        if corr:
            sig_c[rnd] = math.sqrt(crossing_sigma2(corr, M))
            if rnd == 0:
                dls = []
                for e, (pa, pb) in corr.items():
                    r_m, r_h = fit_similarity(pb, pa)[0], hold_page[e[1]][0] / hold_page[e[0]][0]
                    if r_m > 0 and r_h > 0:
                        dls.append(abs(math.log(r_m / r_h)))
                if dls:
                    s_size_g = max(1.4826 * float(np.median(dls)), D_RHO)
        if rnd == ROUNDS:
            break
        if not corr:
            skipped = "no crossing matches"
            break
        # Partition `g` into crossing-connected components; solve each component >= 2 sheets and re-attach
        # across Step-4 bridge edges rather than aborting Step 5 for the whole group over one sparse/abutting seam.
        adj_c = {s: set() for s in g}
        for a, b in corr:
            adj_c[a].add(b)
            adj_c[b].add(a)
        seen_all, comps = set(), []
        for s0 in g:
            if s0 in seen_all:
                continue
            comp, stack = [], [s0]
            seen_all.add(s0)
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in sorted(adj_c[u], key=nat):
                    if v not in seen_all:
                        seen_all.add(v)
                        stack.append(v)
            comps.append(sorted(comp, key=nat))
        try:
            if len(comps) == 1:
                M = solve_held(g, corr, g[0], M, hold_page, P["s_rot"], s_size_g, sig_c[rnd] ** 2, radii=radii)
            else:
                M_prev = {s: M[s].copy() for s in g}
                comp_of = {s: ci for ci, comp in enumerate(comps) for s in comp}
                for comp in comps:
                    if len(comp) < 2:
                        continue
                    c_set = set(comp)
                    corr_c = {e: v for e, v in corr.items() if e[0] in c_set and e[1] in c_set}
                    rad_c = {e: radii[e] for e in corr_c}
                    sig2_c = crossing_sigma2(corr_c, M)
                    c_root = g[0] if g[0] in c_set else comp[0]
                    r_cr, th_cr = matrix_sim(M[c_root])[:2]
                    # Keep hold_page consistent with M[c_root]'s current scale/rotation
                    hold_c = {
                        s: (hold_page[s][0] * (r_cr / max(hold_page[c_root][0], 1e-12)),
                            _wrap_pi(hold_page[s][1] + (th_cr - hold_page[c_root][1])))
                        for s in comp
                    }
                    M_c = solve_held(comp, corr_c, c_root, {s: M[s] for s in comp}, hold_c,
                                     P["s_rot"], s_size_g, sig2_c, radii=rad_c)
                    M.update(M_c)
                # Re-attach components across strongest Step-4 bridge edges from the root component
                placed_ci = {comp_of[g[0]]}
                bridge_eds = sorted(eds, key=lambda e: w_mix.get(e, 0.0), reverse=True)
                while len(placed_ci) < len(comps):
                    progressed = False
                    for a, b in bridge_eds:
                        ca, cb = comp_of[a], comp_of[b]
                        if (ca in placed_ci) == (cb in placed_ci):
                            continue
                        if cb in placed_ci:
                            a, b, ca, cb = b, a, cb, ca
                        Mab_prev = np.linalg.inv(M_prev[a]) @ M_prev[b]
                        T_shift = (M[a] @ Mab_prev) @ np.linalg.inv(M[b])
                        for s in comps[cb]:
                            M[s] = T_shift @ M[s]
                        placed_ci.add(cb)
                        progressed = True
                        break
                    if not progressed:
                        break
        except Exception as err:  # noqa: BLE001
            skipped = f"{type(err).__name__}: {err}"
            break
    T["year solve"] = T.get("year solve", 0.0) + time.perf_counter() - t0
    print(f"  crossing fit sigma_c (px): " + ", ".join(f"r{k}={v:.2f}" for k, v in sig_c.items())
          + (f" (skipped: {skipped})" if skipped else ""), flush=True)
    return {"sheets": g, "edges": ge, "M": M, "sigma_c": sig_c, "s_size": s_size_g, "stats": stats_last,
            "mixture": {"w": w_mix, "sigma": sigma_mix, "rounds": rounds, "sim": cur_sim}, "skipped": skipped}


SINGLETON_TYPES = frozenset({"zoning", "height", "su", "pd", "cz"})


def singleton_sheets(series: str, sheets: list[str], in_table: set[str]) -> tuple[list[str], dict[str, str]]:
    """Classify un-edged map sheets in `series` as placeable singletons vs excluded (`not_joined`).

    A single-map sheet (`maps` blank or 1) whose `map_type` is in `SINGLETON_TYPES` (e.g. a 1-sheet SU
    layer like 1964 Sheet 14 or 1968 2SU) is placed directly against `today.npz`. Multi-map pages
    (`maps > 1`, e.g. side-by-side 1SU/1SUa) and `ssd` overview/collage sheets stay excluded.
    """
    info: dict[str, tuple[str, int]] = {}
    pk = config.INPUTS_DIR / "page_kinds.csv"
    if pk.is_file():
        with open(pk, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("series") == series:
                    mt = (r.get("map_type") or "").strip()
                    raw_m = (r.get("maps") or "").strip()
                    info[r["sheet"]] = (mt, int(raw_m) if raw_m else 1)
    singletons: list[str] = []
    reasons: dict[str, str] = {}
    for s in sorted(sheets, key=nat):
        if s in in_table:
            continue
        mt, n_maps = info.get(s, ("", 1))
        if n_maps > 1:
            reasons[s] = f"multi-map page (maps={n_maps})"
        elif mt in SINGLETON_TYPES:
            singletons.append(s)
        elif mt:
            reasons[s] = f"non-grid map type ({mt})"
        else:
            reasons[s] = "no neighbour in the table"
    return singletons, reasons


def join_series(series: str, out: Path | None = None, previews: bool = True,
                streets_root: Path | None = None) -> dict:
    """Join a series' sheets into one citywide frame, place onto `today.npz`, and write outputs to `out`."""
    dest = Path(out) if out is not None else (config.DATA_DIR / "place" / "join" / series)
    dest.mkdir(parents=True, exist_ok=True)
    T, t_all = {}, time.perf_counter()

    sheets = series_sheets(series)
    edges = neighbour_edges(series, sheets)
    lab = labels(series, sheets)
    in_table = {x for e in edges for x in e[:2]}
    singletons, not_joined = singleton_sheets(series, sheets, in_table)
    joined = sorted([s for s in sheets if s in in_table], key=nat)
    active = sorted(set(joined) | set(singletons), key=nat)

    with ThreadPoolExecutor(POOL) as ex:
        # Step 0: load sheets once and build working-resolution street pictures
        t0 = time.perf_counter()
        sheet_data = load_series_data(series, active, ex, streets_root=streets_root)
        d, ds, med = working_scales(active, sheet_data)
        phi = {s: frame_angle(series, s) for s in joined}

        def _work_pic(s):
            keep, _, skel, width, _, k = sheet_data[s]
            if skel.shape != keep.shape:
                raise ValueError(f"{series}/{s}: skeleton {skel.shape} and frame cut {keep.shape} differ")
            dist = cv2.distanceTransform((~skel).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            pic, m = block_mean((dist <= width / 2).astype(np.uint8) * 255, keep, ds[s])
            return s, (pic, m, k)

        pics = dict(ex.map(_work_pic, joined))
        T["street pictures"] = time.perf_counter() - t0
        fpics = dict(ex.map(lambda s: (s, frontier_pics(pics[s][0], pics[s][1], STREET_PX)), joined))

        # Step 1: pairwise rotation spectra + global rotation EM
        t0 = time.perf_counter()
        def _turn(e):
            a, b, sa, sb = e
            th, info = sheet_turn(pics[a][0], pics[a][1], phi[a], pics[b][0], pics[b][1], phi[b], sa, sb)
            info.pop("C", None)
            return (a, b), (th, info)

        meas = dict(ex.map(_turn, edges))
        rs, s_rots, rot_w_all = {}, [], {}
        for g in groups(joined, edges):
            got, sr_g, rw_g, notes = solve_turns(
                g, {e: (meas[e][0], meas[e][1]["height"], meas[e][1].get("curve")) for e in meas if e[0] in g}, lab,
            )
            rs.update(got)
            s_rots.append(sr_g)
            rot_w_all.update(rw_g)
            for n in notes:
                print("  " + n, flush=True)
        # Only propagate print-to-print scale ratios from rotation-inlier edges
        pair_scales = {
            e: (float(info.get("ratio", 1.0)), float(info.get("ratio_height", info.get("height", 0.0))))
            for e, (_, info) in meas.items()
            if rot_w_all.get(e, 1.0) >= 0.5
        }
        s_rot = float(np.median(s_rots)) if s_rots else math.radians(D_THETA)
        T["rotations"] = time.perf_counter() - t0

        # Step 2: coarse global prior against today.npz (multi-sheet groups + any singletons)
        t0 = time.perf_counter()
        city_idx = load_city_index()
        if city_idx is None:
            raise Stop(f"{series}: missing modern street reference (data/placeref/today.npz)")
        pre = {s: (sheet_data[s][1], sheet_data[s][0].shape, sheet_data[s][0]) for s in active}
        init_groups = groups(joined, edges)
        anchor_groups = init_groups + [[s] for s in singletons]
        anchors = anchor_series(anchor_groups, edges, pre, d, ds, med, rs_rot=rs, index=city_idx)
        T["today prior"] = time.perf_counter() - t0
        pair_priors = {}
        if anchors:
            print(f"today.npz prior: {len(anchors)}/{len(active)} sheets "
                  f"(median {float(np.median([a.med_ft for a in anchors.values()])):.1f} ft, {T['today prior']:.1f}s)", flush=True)
            rs_rot = dict(rs)
            for g in init_groups:
                rs.update(anchor_rs(g, anchors, rs_rot, d, ds, s_rot=s_rot, d_block=city_idx.d_block,
                                    pair_scales=pair_scales))
            for a, b, _, _ in edges:
                pr = pair_prior(anchors, a, b, ds[a], ds[b], th_ba=rs[b][1] - rs[a][1],
                                r_ba=rs[b][0] / rs[a][0], d_block=city_idx.d_block, peak_r=STREET_PX)
                if pr is not None:
                    pair_priors[(a, b)] = pr

        # Step 3: pairwise match maps (lines + frontier together in one thread-pool sweep) + per-group evidence choice
        t0 = time.perf_counter()
        def _one_map(job):
            ev, e = job
            a, b, sa, sb = e
            pa, pb = (fpics[a][sa], fpics[b][sb]) if ev == "frontier" else (pics[a][0], pics[b][0])
            res = pair_at(pa, pics[a][1], pb, pics[b][1], sa, STREET_PX,
                          rs[b][1] - rs[a][1], rs[b][0] / rs[a][0], phi[a], ev=ev, keep_map=True)
            res.update(ev=ev, score_scale=1.0)
            return ev, (a, b), res

        res_l, fail_l, res_f, fail_f = {}, {}, {}, {}
        for ev, k_e, res in ex.map(_one_map, [(ev, e) for ev in ("lines", "frontier") for e in edges]):
            tgt_r, tgt_f = (res_l, fail_l) if ev == "lines" else (res_f, fail_f)
            if res["peaks"]:
                tgt_r[k_e] = res
            else:
                tgt_f[k_e] = "no positive spot on match map"
        place_anchors = anchors
        if pair_priors:
            kept_priors, bad_nodes = _prune_contradicted_priors_with_dropped(
                res_l, pair_priors, anchors, lab, peak_r=STREET_PX, ds=ds, d_block=city_idx.d_block,
            )
            pair_priors = kept_priors
            if bad_nodes:
                # Drop contradicted Step-2 anchors from `anchor_rs`, refresh every edge whose relative
                # `(r_ba, th_ba)` changed (or touches a dropped node), and keep `pair_priors` in sync.
                place_anchors = {s: a for s, a in anchors.items() if s not in bad_nodes}
                rs_old = dict(rs)
                for g in init_groups:
                    if any(u in bad_nodes for u in g):
                        rs.update(anchor_rs(g, place_anchors, rs_rot, d, ds, s_rot=s_rot,
                                            d_block=city_idx.d_block, pair_scales=pair_scales))
                ref_edges = []
                for e in edges:
                    a, b = e[0], e[1]
                    r_old, th_old = rs_old[b][0] / rs_old[a][0], rs_old[b][1] - rs_old[a][1]
                    r_new, th_new = rs[b][0] / rs[a][0], rs[b][1] - rs[a][1]
                    if (
                        a in bad_nodes or b in bad_nodes
                        or abs(r_new - r_old) > 1e-4 or abs(_wrap_pi(th_new - th_old)) > 1e-4
                    ):
                        ref_edges.append(e)
                        if (a, b) in pair_priors:
                            pr_new = pair_prior(
                                place_anchors, a, b, ds[a], ds[b], th_ba=th_new, r_ba=r_new,
                                d_block=city_idx.d_block, peak_r=STREET_PX,
                            )
                            if pr_new is not None:
                                pair_priors[(a, b)] = pr_new
                for ev, k_e, res in ex.map(_one_map, [(ev, e) for ev in ("lines", "frontier") for e in ref_edges]):
                    tgt_r, tgt_f = (res_l, fail_l) if ev == "lines" else (res_f, fail_f)
                    if res["peaks"]:
                        tgt_r[k_e] = res
                        tgt_f.pop(k_e, None)
                    else:
                        tgt_r.pop(k_e, None)
                        tgt_f[k_e] = "no positive spot on match map"
        # Select evidence independently per connected group so abutting and overlapping layers never mix `maj_ev`
        results, failed, ev_labels = {}, {}, set()
        for g in init_groups:
            g_set = set(g)
            ge_keys = [(a, b) for a, b, _, _ in edges if a in g_set and b in g_set]
            ev_g, res_g, fail_g = select_anchored_evidence(
                {e: res_l[e] for e in ge_keys if e in res_l},
                {e: fail_l[e] for e in ge_keys if e in fail_l},
                {e: res_f[e] for e in ge_keys if e in res_f},
                {e: fail_f[e] for e in ge_keys if e in fail_f},
                {e: pair_priors[e] for e in ge_keys if e in pair_priors},
                peak_r=STREET_PX,
            )
            ev_labels.add(ev_g)
            results.update(res_g)
            failed.update(fail_g)
        evidence = next(iter(ev_labels)) if len(ev_labels) == 1 else ("hybrid" if ev_labels else "lines")
        for r in results.values():
            if r.get("map") is not None:
                r["map"].pop("agree", None)
        T["pairs"] = time.perf_counter() - t0

        # Steps 4 & 5: per-group global solve (plus single-sheet identity groups)
        gs = groups(joined, [e for e in edges if (e[0], e[1]) in results])
        if not gs and not singletons:
            raise Stop(f"{series}: no pair produced a match; nothing joined")
        in_group = {s for g in gs for s in g}
        for s in joined:
            if s not in in_group:
                not_joined[s] = "every pair failed"
        # Per-sheet minimum crossing-match radius (0.45 * d_block in page px) prevents alley-period collapse
        s_med_base = (float(np.median([place_anchors[s].scale * (ds[s] / d) for s in place_anchors]))
                      if place_anchors else 0.0)
        min_r_px = {}
        for s in joined:
            sc_s = place_anchors[s].scale if s in place_anchors else (s_med_base * (d / ds[s]) if s_med_base > 0.0 else 0.0)
            if sc_s > 0.0:
                min_r_px[s] = 0.45 * city_idx.d_block / sc_s
        P = {"edges": edges, "ds": ds, "pics": pics, "results": results,
             "rs": rs, "s_rot": s_rot, "s_size": D_RHO, "min_r_px": min_r_px}
        G = [_join_group(g, P, sheet_data, ex, T) for g in gs]
        for s in singletons:
            gs.append([s])
            G.append({"sheets": [s], "M": {s: np.eye(3, dtype=np.float64)}, "steps": {}, "failed_pairs": {}, "skipped": None})
        M = {s: m for r in G for s, m in r["M"].items()}

        # Step 6: place each joined group once onto today.npz (today's + retired crossings) -> EPSG:2227 ft
        t0 = time.perf_counter()
        cr_by = {s: sheet_data[s][1] for s in active}
        keep_by = {s: sheet_data[s][0] for s in active}
        k_by = {s: sheet_data[s][5] for s in active}
        W, A_world, W_groups = {}, {}, []
        for grp in G:
            wg = place_group(grp["sheets"], grp["M"], cr_by, keep_by, k_by, place_anchors, city_idx)
            grp["world"] = wg
            W.update(wg["world"])
            A_world.update(wg["affines"])
            W_groups.append(wg)
            print(f"  world placement ({len(grp['sheets'])} sheets): median {wg['med_ft']:.1f} ft, "
                  f"p90 {wg['p90_ft']:.1f} ft, inliers {wg['n_in']}/{wg['n_total']} ({wg['hit_in']:.0%})", flush=True)
        T["world placement"] = time.perf_counter() - t0
        T["total before pictures"] = time.perf_counter() - t_all

        # Outputs & preview images
        S = {
            "series": series, "M": M, "world": W, "affines": A_world, "groups": G,
            "not_joined": not_joined, "failed_pairs": failed,
            "labels": lab, "T": T, "evidence": evidence,
        }
        write_placement(dest, S)
        if previews:
            t0 = time.perf_counter()
            render_previews(series, dest, gs, M, lab, sheet_data, ex, world=W, world_groups=W_groups)
            T["pictures"] = time.perf_counter() - t0
    T["total"] = time.perf_counter() - t_all
    print(f"{series}: done in {T['total']:.1f}s (core {T['total before pictures']:.1f}s)", flush=True)
    return S


# ---------------------------------------------------------------- outputs & preview renders

def load_placement(series: str, out: Path | None = None) -> dict[str, Similarity]:
    """Load `{sheet: Similarity}` (original scan px -> EPSG:2227 ft) written by `join_series`."""
    dest = Path(out) if out is not None else (config.DATA_DIR / "place" / "join" / series)
    doc = json.loads((dest / f"placement-{series}.json").read_text())
    return {
        s: Similarity(d["ft_per_px"], math.radians(d["rotation_deg"]), np.asarray(d["shift_ft"], float))
        for s, d in doc["sheets"].items()
    }


def load_placement_affines(series: str, out: Path | None = None) -> dict[str, np.ndarray]:
    """Load `{sheet: (3, 2) affine}` written by `join_series`, or `{}` if absent."""
    dest = Path(out) if out is not None else (config.DATA_DIR / "place" / "join" / series)
    doc = json.loads((dest / f"placement-{series}.json").read_text())
    return {
        s: np.asarray(d["affine_ft"], dtype=np.float64)
        for s, d in doc["sheets"].items()
        if "affine_ft" in d
    }


def write_placement(out: Path, S: dict) -> Path:
    """Write deterministic `placement-<series>.json` (per-sheet world `Similarity` + optional global affine)."""
    series, lab = S["series"], S["labels"]
    gi = {s: i + 1 for i, g in enumerate(S["groups"]) for s in g["sheets"]}
    world = S.get("world") or {}
    affines = S.get("affines") or {}
    per_sheet_w = {s: info for g in S["groups"] for s, info in (g.get("world") or {}).get("per_sheet", {}).items()}

    def _sheet_entry(s: str) -> dict:
        entry = {
            **world[s].as_dict(),
            "label": lab.get(s, s),
            "group": gi[s],
            "med_ft": round(per_sheet_w[s]["med_ft"], 2) if s in per_sheet_w and math.isfinite(per_sheet_w[s]["med_ft"]) else None,
        }
        if s in affines:
            entry["affine_ft"] = [[round(float(v), 6) for v in row] for row in affines[s]]
        return entry

    doc = {
        "series": series,
        "evidence": S["evidence"],
        "groups": [
            {
                "group": i + 1, "sheets": g["sheets"],
                "med_ft": round(g["world"]["med_ft"], 2), "p90_ft": round(g["world"]["p90_ft"], 2),
                "hit_in": round(g["world"]["hit_in"], 4), "n_in": g["world"]["n_in"],
                "n_total": g["world"]["n_total"], "llr": round(g["world"]["llr"], 1),
            }
            for i, g in enumerate(S["groups"]) if g.get("world")
        ],
        "sheets": {s: _sheet_entry(s) for s in sorted(world, key=nat)},
        "not_joined": {s: S["not_joined"][s] for s in sorted(S.get("not_joined") or {}, key=nat)},
        "failed_pairs": {f"{a}/{b}": v for (a, b), v in sorted((S.get("failed_pairs") or {}).items())},
    }
    path = out / f"placement-{series}.json"
    path.write_text(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return path


def _label(img, text: str, xy, scale: float, colour, thick: int):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    org = (int(xy[0] - tw / 2), int(xy[1] + th / 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick * 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def render_previews(series: str, out: Path, gs, M: dict, lab: dict, sheet_data: dict, ex,
                    world: dict[str, Similarity] | None = None, world_groups: list[dict] | None = None) -> None:
    """Render `mosaic-<series>.jpg` (blended scans) and `world-<series>.jpg` (streets over modern SF)."""
    sheets = [s for g in gs for s in g]

    def _outline(s):
        keep = sheet_data[s][0]
        poly = place_data.kept_outline(keep)
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        return s, keep.shape, np.asarray(poly.exterior.coords), np.asarray(poly.centroid.coords[0])

    shapes, outlines, centres = {}, {}, {}
    for s, shp, outl, cen in ex.map(_outline, sheets):
        shapes[s], outlines[s], centres[s] = shp, outl, cen

    boxes = [(c.min(0), c.max(0)) for g in gs
             for c in [np.vstack([(M[s][:2, :2] @ outlines[s].T).T + M[s][:2, 2] for s in g])]]
    hmax = max(hi[1] - lo[1] for lo, hi in boxes)
    gap = 0.1 * hmax if len(gs) > 1 else 0.0
    L, x = {}, 0.0
    for g, (lo, hi) in zip(gs, boxes):
        Tg = np.array([[1, 0, x - lo[0]], [0, 1, -lo[1]], [0, 0, 1]], float)
        for s in g:
            L[s] = Tg @ M[s]
        x += hi[0] - lo[0] + gap
    ext = np.array([x - gap, hmax])
    f = max(ext.max() / (MAX_SIDE - 2), 1.0)
    W, H = int(math.ceil(ext[0] / f)) + 1, int(math.ceil(ext[1] / f)) + 1
    D = np.array([[1 / f, 0, 0], [0, 1 / f, 0], [0, 0, 1]])

    # Tight destination ROI per sheet on the (H, W) canvas
    rois = {}
    for s in sheets:
        hs, ws = shapes[s]
        proj = (D @ L[s] @ np.array([[0, ws, 0, ws], [0, 0, hs, hs], [1, 1, 1, 1]], float))[:2].T
        x0, y0 = max(0, int(math.floor(proj[:, 0].min())) - 1), max(0, int(math.floor(proj[:, 1].min())) - 1)
        x1, y1 = min(W, int(math.ceil(proj[:, 0].max())) + 2), min(H, int(math.ceil(proj[:, 1].max())) + 2)
        rois[s] = (x0, y0, max(x1 - x0, 1), max(y1 - y0, 1))

    def _s2p(shp, sz):
        kx, ky = shp[1] / sz[0], shp[0] / sz[1]
        return np.array([[kx, 0, (kx - 1) / 2], [0, ky, (ky - 1) / 2], [0, 0, 1]])

    # 1. Blended scan mosaic
    def _warp_scan(s):
        x0, y0, rw, rh = rois[s]
        with Image.open(config.WORK_DIR / series / s / "page.png") as im:
            page = north_up(np.asarray(im.convert("L")), sheet_data[s][5])
        sz = (max(1, int(round(page.shape[1] / f))), max(1, int(round(page.shape[0] / f))))
        small = cv2.resize(page, sz, interpolation=cv2.INTER_AREA)
        ksmall = cv2.resize(sheet_data[s][0].astype(np.float32), sz, interpolation=cv2.INTER_AREA)
        T_roi = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
        A = (T_roi @ D @ L[s] @ _s2p(shapes[s], sz))[:2]
        return (x0, y0, rw, rh,
                cv2.warpAffine(small, A, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0),
                cv2.warpAffine(ksmall, A, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0) > 0.5)

    acc, cnt = np.zeros((H, W), np.uint32), np.zeros((H, W), np.uint8)
    for x0, y0, rw, rh, g_img, kk in ex.map(_warp_scan, sheets):
        acc[y0:y0 + rh, x0:x0 + rw][kk] += g_img[kk]
        cnt[y0:y0 + rh, x0:x0 + rw][kk] += 1
    rgb = np.repeat(np.where(cnt > 0, acc // np.maximum(cnt, 1), 30).astype(np.uint8)[:, :, None], 3, 2)
    del acc, cnt
    hsv = np.zeros((1, len(sheets), 3), np.uint8)
    hsv[0, :, 0], hsv[0, :, 1], hsv[0, :, 2] = (np.arange(len(sheets)) * 180 // len(sheets)).astype(np.uint8), 255, 255
    cols = [tuple(int(v) for v in c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0]]
    thick = max(4, int(round(max(W, H) / 900)))
    for i, s in enumerate(sheets):
        q = (D @ L[s] @ np.vstack([outlines[s].T, np.ones(len(outlines[s]))]))[:2].T
        cv2.polylines(rgb, [np.round(q).astype(np.int32)], True, cols[i], thick, cv2.LINE_AA)
        _label(rgb, lab[s], (D @ L[s] @ np.append(centres[s], 1))[:2], max(W, H) / 700, cols[i], max(3, thick))
    Image.fromarray(rgb).save(out / f"mosaic-{series}.jpg", quality=88)
    del rgb

    # 2. World street overlay (today.npz streets in cyan, joined historic streets in magenta; white = aligned)
    if world and (config.DATA_DIR / "placeref" / place_data.TODAY).is_file():
        city = place_data.load_city(config.DATA_DIR / "placeref")
        per_s = {s: info for wg in (world_groups or []) for s, info in wg.get("per_sheet", {}).items()}
        bounds_pts = []
        w_outlines, w_centres = {}, {}
        for s in sheets:
            if s not in world:
                continue
            k = sheet_data[s][5]
            h_nu, w_nu = shapes[s]
            orig_shp = (w_nu, h_nu) if (k % 2) else (h_nu, w_nu)
            inv_u = np.linalg.inv(north_up_matrix(orig_shp, k))
            out_scan = (inv_u[:2, :2] @ outlines[s].T).T + inv_u[:2, 2]
            cen_scan = inv_u[:2, :2] @ centres[s] + inv_u[:2, 2]
            w_out = world[s].to_world(out_scan)
            w_outlines[s] = w_out
            w_centres[s] = world[s].to_world(cen_scan)[0]
            bounds_pts.append(w_out)
        if bounds_pts:
            all_w = np.vstack(bounds_pts)
            x0_ft, y0_ft = all_w.min(0)
            x1_ft, y1_ft = all_w.max(0)
            pad_ft = 0.02 * max(x1_ft - x0_ft, y1_ft - y0_ft, 1.0)
            x0_ft, y0_ft, x1_ft, y1_ft = x0_ft - pad_ft, y0_ft - pad_ft, x1_ft + pad_ft, y1_ft + pad_ft
            ft_px = max((x1_ft - x0_ft) / 3600.0, (y1_ft - y0_ft) / 3600.0, 1.0)
            Ww = int(math.ceil((x1_ft - x0_ft) / ft_px)) + 1
            Hw = int(math.ceil((y1_ft - y0_ft) / ft_px)) + 1
            wimg = np.zeros((Hw, Ww, 3), np.uint8)

            def _ft_to_px(xy_ft: np.ndarray) -> np.ndarray:
                return np.column_stack([(xy_ft[:, 0] - x0_ft) / ft_px, (y1_ft - xy_ft[:, 1]) / ft_px])

            # Draw today's active street lines in cyan
            for ln in city.lines:
                if len(ln) < 2:
                    continue
                if ln[:, 0].max() < x0_ft or ln[:, 0].min() > x1_ft or ln[:, 1].max() < y0_ft or ln[:, 1].min() > y1_ft:
                    continue
                pts_i = np.round(_ft_to_px(ln)).astype(np.int32)
                cv2.polylines(wimg, [pts_i], False, (0, 200, 200), 1, cv2.LINE_AA)

            # Warp each placed sheet's north-up street skeleton onto the EPSG:2227 canvas in magenta
            def _warp_world_street(s):
                skel, width, k = sheet_data[s][2], sheet_data[s][3], sheet_data[s][5]
                h_nu, w_nu = shapes[s]
                orig_shp = (w_nu, h_nu) if (k % 2) else (h_nu, w_nu)
                inv_u = np.linalg.inv(north_up_matrix(orig_shp, k))
                M_ft_up = np.eye(3, dtype=np.float64)
                M_ft_up[:2, :2], M_ft_up[:2, 2] = world[s].matrix(), world[s].shift_ft
                M_px = np.array([[1.0 / ft_px, 0.0, -x0_ft / ft_px], [0.0, -1.0 / ft_px, y1_ft / ft_px], [0.0, 0.0, 1.0]])
                M_nu_to_wpx = M_px @ M_ft_up @ inv_u
                f_s = max(ft_px / max(world[s].scale_ft_per_px, 1e-6), 1.0)
                sz = (max(1, int(round(w_nu / f_s))), max(1, int(round(h_nu / f_s))))
                sk_s = cv2.resize(skel.astype(np.uint8) * 255, sz, interpolation=cv2.INTER_AREA)
                rad = max(1, int(round(width / (2.0 * f_s))))
                small = cv2.dilate((sk_s > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
                A_full = M_nu_to_wpx @ _s2p(shapes[s], sz)
                proj = (A_full @ np.array([[0, sz[0], 0, sz[0]], [0, 0, sz[1], sz[1]], [1, 1, 1, 1]], float))[:2].T
                rx0, ry0 = max(0, int(math.floor(proj[:, 0].min())) - 1), max(0, int(math.floor(proj[:, 1].min())) - 1)
                rx1, ry1 = min(Ww, int(math.ceil(proj[:, 0].max())) + 2), min(Hw, int(math.ceil(proj[:, 1].max())) + 2)
                if rx1 <= rx0 or ry1 <= ry0:
                    return None
                rw, rh = rx1 - rx0, ry1 - ry0
                T_roi = np.array([[1.0, 0.0, -rx0], [0.0, 1.0, -ry0], [0.0, 0.0, 1.0]])
                warped = cv2.warpAffine(small, (T_roi @ A_full)[:2], (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0)
                return rx0, ry0, rw, rh, warped

            placed_sheets = [s for s in sheets if s in world]
            for item in ex.map(_warp_world_street, placed_sheets):
                if item is None:
                    continue
                rx0, ry0, rw, rh, g_img = item
                for c in (0, 2):
                    sl = wimg[ry0:ry0 + rh, rx0:rx0 + rw, c]
                    np.maximum(sl, g_img, out=sl)
            th_w = max(2, int(round(max(Ww, Hw) / 1200)))
            for s in placed_sheets:
                pts_o = np.round(_ft_to_px(w_outlines[s])).astype(np.int32)
                cv2.polylines(wimg, [pts_o], True, (255, 220, 0), th_w, cv2.LINE_AA)
                mf = per_s.get(s, {}).get("med_ft")
                txt = f"{lab[s]} ({mf:.0f}ft)" if (mf is not None and math.isfinite(mf)) else lab[s]
                _label(wimg, txt, _ft_to_px(w_centres[s][None])[0], max(Ww, Hw) / 1800, (255, 255, 255), max(2, th_w))
            Image.fromarray(wimg).save(out / f"world-{series}.jpg", quality=88)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m sfzmaps.place.join",
        description="Stitch a series' scanned zoning-map sheets into one citywide frame.",
    )
    parser.add_argument("series", help="Series identifier (e.g. 1921, 1960, 1980, 2000-digital-zoning).")
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default: data/place/join/<series>).")
    parser.add_argument("--no-previews", action="store_true", help="Skip rendering mosaic/world preview JPEGs.")
    args = parser.parse_args(argv)
    join_series(args.series, out=args.out, previews=not args.no_previews)


if __name__ == "__main__":
    main()
