"""The frame rectangle from the network's output: the rectangle holding the most evidence of "inside the frame".

Coarse-to-fine search runs on the network's log odds alone: per cell, L = log P(inside) - log P(outside), inside =
class 0 (map) + class 2 (removed block), outside = class 1, P the mean over heads of softmax(logits / T) as
`run.chances` combines them, kept in logs (`log_odds`; nothing clipped). L at a cell is L of the logits bilinearly
sampled at its centre, as `layout.page_logits` upsamples them, times the cell's share of its area on the page
(`on_page`): off the page says nothing either way, so a side past the page's edge adds nothing at any tilt and only
printed evidence turns the rectangle. It maximises the sum over its cells:

1. coarse: cells at 2x patch size on full-size grids (patch size on tiny grids) on a lattice turned phi degrees about
   the page centre (`geometry.Canvas`), every tilt k d0 in (-45, 45], d0 = atan(min cell / half the page's long side)
   (the tilt that moves a side's far end one cell); per tilt the exact maximum-sum sub-rectangle (`max_sum_rect`);
2. fine: per level the cells and the tilt step halve, the tilts best - dk, best, best + dk each start from the
   level before's rectangle and climb (`ascend`: each side's exact 1-D best, the others held, until none moves);
   stopping once the angular step drops below 0.05 deg (guaranteed last step <= 0.10 deg, 1 px on small pages);
3. page px: the sides alone on page px at the best tilt (`ascend`). When the scan's luminance `lum` and the model's
   learned `chances` are given, this step and the corners (`corners.decide`) use `frame_log_odds`: bilinearly upsampled
   patch probability p1 = P(outside) blended with its calibrated ink outside chance `chances.frame_ink` according to
   each pixel's ink share (`c = ink * c_ink(p1) + (1 - ink) * p1`, `L = log((1 - c) / c)`), so printed frame bars sit
   outside the cut while blank paper and rounded corners keep the network's own probability log odds.
At one tilt, ties go to the smaller rectangle, so a side the scan cuts off runs past the page's edge and stops at its
first cell wholly off the page (`shape.frame_of` then takes it as the page edge); across tilts a tie keeps the tilt
found first (the coarse sweep's lowest, a fine level's current). A best sum <= 0 is no rectangle: an empty one scores 0.
No scan is upside down and a quarter turn only renames the sides (`_QUARTER`), so (-45, 45] covers every
rectangle. No number here is set by hand: `CHUNK` only bounds memory.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import shapely
import torch
from torch.nn import functional as F

from sfzmaps.frame import layout, learned
from sfzmaps.frame.geometry import SIDES

CHUNK = 1 << 20  # computational (memory only): lattice cells sampled at a time, and max-sum rows' working block
# a quarter turn's side renaming: for phi +- 90 degrees, (top, bottom, left, right) take the old sides at these indices
_QUARTER = {+1: (3, 2, 0, 1), -1: (2, 3, 1, 0)}


@dataclass(frozen=True)
class Rect:
    """A rectangle on a page of `shape` (h, w), turned `phi` degrees about the page centre; side s keeps
    e_s - beta[s] >= 0 (e from `geometry.e_along` on `Canvas.page(phi, h, w)`)."""

    phi: float
    beta: dict[str, float]
    shape: tuple[int, int]


@dataclass(frozen=True)
class Lattice:
    """Cells su x sv px turned `phi` degrees about the centre of a page `shape` (h, w): column i spans u in
    [-w/2 + (i0 + i) su, ... + su), row j spans v in [-h/2 + (j0 + j) sv, ... + sv), over the turned page's extent.
    (u, v) as `geometry.Canvas.page`: u = c dx + s dy, v = -s dx + c dy about the page centre."""

    phi: float
    su: float
    sv: float
    shape: tuple[int, int]
    i0: int
    ni: int
    j0: int
    nj: int

    @classmethod
    def of(cls, phi: float, su: float, sv: float, shape: tuple[int, int]) -> Lattice:
        h, w = shape
        t = math.radians(phi)
        c, s = abs(math.cos(t)), abs(math.sin(t))
        hu, hv = c * w / 2 + s * h / 2, s * w / 2 + c * h / 2
        i0, i1 = math.floor((w / 2 - hu) / su), math.ceil((w / 2 + hu) / su)
        j0, j1 = math.floor((h / 2 - hv) / sv), math.ceil((h / 2 + hv) / sv)
        return cls(float(phi), float(su), float(sv), (int(h), int(w)), i0, i1 - i0, j0, j1 - j0)

    def u_edge(self, i):
        return -self.shape[1] / 2 + (self.i0 + np.asarray(i, np.float64)) * self.su

    def v_edge(self, j):
        return -self.shape[0] / 2 + (self.j0 + np.asarray(j, np.float64)) * self.sv

    def rect(self, r0: int, r1: int, c0: int, c1: int) -> Rect:
        """The `Rect` of rows r0..r1 and columns c0..c1 (inclusive)."""
        beta = {"top": float(self.v_edge(r0)), "bottom": float(-self.v_edge(r1 + 1)),
                "left": float(self.u_edge(c0)), "right": float(-self.u_edge(c1 + 1))}
        return Rect(self.phi, beta, self.shape)

    def cells(self, rect: Rect) -> tuple[int, int, int, int]:
        """(r0, r1, c0, c1): `rect` (at this lattice's tilt) to the nearest cell edges, inside the lattice, one cell at
        least."""
        h, w = self.shape
        b = rect.beta
        c0 = int(np.clip(round((b["left"] + w / 2) / self.su) - self.i0, 0, self.ni - 1))
        c1 = int(np.clip(round((-b["right"] + w / 2) / self.su) - self.i0 - 1, c0, self.ni - 1))
        r0 = int(np.clip(round((b["top"] + h / 2) / self.sv) - self.j0, 0, self.nj - 1))
        r1 = int(np.clip(round((-b["bottom"] + h / 2) / self.sv) - self.j0 - 1, r0, self.nj - 1))
        return r0, r1, c0, c1


def _single_edge_share(dist: np.ndarray, a: float, b: float) -> np.ndarray:
    """Exact area fraction of a rotated rectangle (half-extents `a >= b >= 0` normal to a line) on the positive side
    of the line at signed distance `dist` from its centre."""
    s = a + b
    out = np.empty_like(dist, dtype=np.float64)
    out[dist >= s] = 1.0
    out[dist <= -s] = 0.0
    mid = (dist > -s) & (dist < s)
    if not mid.any():
        return out
    t = dist[mid]
    at = np.abs(t)
    res = np.empty_like(t)
    flat = at <= (a - b)
    if flat.any():
        res[flat] = 0.5 + t[flat] / (2.0 * a)
    tip = ~flat
    if tip.any():
        u = s - at[tip]
        tri = (u * u) / (8.0 * a * b)
        res[tip] = np.where(t[tip] > 0.0, 1.0 - tri, tri)
    out[mid] = res
    return out


def on_page(lat: Lattice, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each cell's share of its area on the page, cells centred at page points (x, y): 1 or 0 for cells wholly on or
    off it, exact analytic trapezoid/triangle formula for cells crossing one page edge, and exact polygon clipping for
    the <= 4 cells crossing two edges at a page corner."""
    h, w = lat.shape
    t = math.radians(lat.phi)
    ac, as_ = abs(math.cos(t)), abs(math.sin(t))
    hx = 0.5 * (lat.su * ac + lat.sv * as_)
    hy = 0.5 * (lat.su * as_ + lat.sv * ac)
    inside = (x >= hx) & (x <= w - hx) & (y >= hy) & (y <= h - hy)
    out = inside.astype(np.float64)
    outside = (x <= -hx) | (x >= w + hx) | (y <= -hy) | (y >= h + hy)
    near = ~inside & ~outside
    if not near.any():
        return out
    xn, yn = x[near], y[near]
    nx = (xn < hx) | (xn > w - hx)
    ny = (yn < hy) | (yn > h - hy)
    narrow = (w < 2.0 * hx) | (h < 2.0 * hy)
    both = (nx & ny) | narrow
    only_x = nx & ~both
    only_y = ny & ~both
    vals = np.empty_like(xn, dtype=np.float64)
    if only_x.any():
        p, q = 0.5 * lat.su * ac, 0.5 * lat.sv * as_
        ax, bx = (p, q) if p >= q else (q, p)
        dx = np.minimum(xn[only_x], w - xn[only_x])
        vals[only_x] = _single_edge_share(dx, ax, bx)
    if only_y.any():
        p, q = 0.5 * lat.su * as_, 0.5 * lat.sv * ac
        ay, by = (p, q) if p >= q else (q, p)
        dy = np.minimum(yn[only_y], h - yn[only_y])
        vals[only_y] = _single_edge_share(dy, ay, by)
    if both.any():
        c, s = math.cos(t), math.sin(t)
        xb, yb = xn[both], yn[both]
        corners = []
        for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):  # the cell's corners, turned as `Canvas.xy`
            a_c, b_c = du * lat.su / 2, dv * lat.sv / 2
            corners.append(np.stack([xb + c * a_c - s * b_c, yb + s * a_c + c * b_c], -1))
        cells = shapely.polygons(np.stack(corners, 1))
        vals[both] = shapely.area(shapely.intersection(cells, shapely.box(0, 0, w, h))) / (lat.su * lat.sv)
    out[near] = vals
    return out


def _log_odds_from_q(q: torch.Tensor) -> torch.Tensor:
    """Log odds log(mean_s P_in / mean_s P_out) from `q` of shape `(n, 3, ...)`, float32; falls back to logsumexp only
    where exp underflows."""
    m = q.amax(dim=1, keepdim=True)
    e = torch.exp(q - m)
    s = e.sum(dim=1)
    p_in = ((e[:, 0] + e[:, 2]) / s).sum(dim=0)
    p_out = (e[:, 1] / s).sum(dim=0)
    bad = (p_in <= 1e-30) | (p_out <= 1e-30)
    if not bad.any():
        return torch.log(p_in) - torch.log(p_out)
    out = torch.log(p_in.clamp(min=1e-30)) - torch.log(p_out.clamp(min=1e-30))
    qb = q[:, :, bad]
    norm = torch.logsumexp(qb, dim=1)
    inside = torch.logsumexp(torch.logaddexp(qb[:, 0], qb[:, 2]) - norm, dim=0)
    outside = torch.logsumexp(qb[:, 1] - norm, dim=0)
    out[bad] = inside - outside
    return out


def _chunk_fully_inside(lat: Lattice, u0: float, u1: float, v0: float, v1: float,
                        c: float, s: float, hx: float, hy: float) -> bool:
    """True iff all 4 corners of the convex cell-centre box `[u0, u1] x [v0, v1]` lie strictly inside `[hx, w-hx] x [hy, h-hy]`."""
    h, w = lat.shape
    cx, cy = w * 0.5, h * 0.5
    for uu in (u0, u1):
        for vv in (v0, v1):
            xx = cx + c * uu - s * vv
            yy = cy + s * uu + c * vv
            if xx < hx or xx > w - hx or yy < hy or yy > h - hy:
                return False
    return True


def log_odds(zs: Sequence[np.ndarray], temperature: float, lat: Lattice) -> np.ndarray:
    """(nj, ni) float32 per cell: L at its centre (module docstring) times its share on the page (`on_page`), so the
    page's edge adds nothing at any tilt and off the page is 0. `zs`: each head's (3, rows, cols) patch logits."""
    h, w = lat.shape
    z = torch.from_numpy(np.concatenate([np.asarray(a, np.float32) for a in zs]))[None] / float(temperature)
    n = len(zs)
    t = math.radians(lat.phi)
    c, s = math.cos(t), math.sin(t)
    ac, as_ = abs(c), abs(s)
    hx = 0.5 * (lat.su * ac + lat.sv * as_)
    hy = 0.5 * (lat.su * as_ + lat.sv * ac)
    u = lat.u_edge(np.arange(lat.ni) + 0.5)
    out = np.zeros((lat.nj, lat.ni), dtype=np.float32)
    step = max(1, CHUNK // max(lat.ni, 1))
    cu = c * u
    su = s * u
    u0, u1 = float(u[0]), float(u[-1])
    inv_w2 = 2.0 / w
    inv_h2 = 2.0 / h
    for a in range(0, lat.nj, step):
        b = min(lat.nj, a + step)
        v = lat.v_edge(np.arange(a, b) + 0.5)
        if _chunk_fully_inside(lat, u0, u1, float(v[0]), float(v[-1]), c, s, hx, hy):
            gx = (inv_w2 * ((w * 0.5 - s * v)[:, None] + cu[None, :]) - 1.0).astype(np.float32)
            gy = (inv_h2 * ((h * 0.5 + c * v)[:, None] + su[None, :]) - 1.0).astype(np.float32)
            g = torch.from_numpy(np.stack([gx, gy], -1))[None]
            q = F.grid_sample(z, g, mode="bilinear", padding_mode="border", align_corners=False)
            out[a:b] = _log_odds_from_q(q[0].reshape(n, 3, b - a, lat.ni)).numpy()
            continue
        x = (w * 0.5 - s * v)[:, None] + cu[None, :]
        y = (h * 0.5 + c * v)[:, None] + su[None, :]
        share = on_page(lat, x, y)
        on = share > 0
        if not on.any():
            continue
        if on.all():
            gx = (inv_w2 * x - 1.0).astype(np.float32)
            gy = (inv_h2 * y - 1.0).astype(np.float32)
            g = torch.from_numpy(np.stack([gx, gy], -1))[None]
            q = F.grid_sample(z, g, mode="bilinear", padding_mode="border", align_corners=False)
            lo = _log_odds_from_q(q[0].reshape(n, 3, b - a, lat.ni)).numpy()
            if not (share == 1.0).all():
                lo *= share.astype(np.float32)
            out[a:b] = lo
        else:
            gx = (inv_w2 * x[on] - 1.0).astype(np.float32)
            gy = (inv_h2 * y[on] - 1.0).astype(np.float32)
            g = torch.from_numpy(np.stack([gx, gy], -1))
            q = F.grid_sample(z, g[None, None], mode="bilinear", padding_mode="border", align_corners=False)
            lo = _log_odds_from_q(q[0, :, 0].reshape(n, 3, -1)).numpy()
            block = np.zeros((b - a, lat.ni), dtype=np.float32)
            block[on] = lo * share[on].astype(np.float32)
            out[a:b] = block
    return out


def _frame_lo_vals(p1_c: np.ndarray, lum_c: np.ndarray, c0: np.float32, c1: np.float32,
                   eps: np.float32, one_m_eps: np.float32, lo_const: bool, hi_const: bool,
                   l_lo: np.float32, l_hi: np.float32) -> np.ndarray:
    """Exact calibrated frame log odds `log((1 - c_mix) / c_mix)`, fast-pathing saturated `p1 <= eps` / `>= 1 - eps`
    regions (~80% of every page) without running `log` or `exp` on constant cells."""
    one = np.float32(1.0)
    zero = np.float32(0.0)
    m30, p30 = np.float32(-30.0), np.float32(30.0)
    if not (lo_const or hi_const):
        p1_b = np.clip(p1_c, eps, one_m_eps)
        ink_b = np.clip(one - lum_c, zero, one)
        z_b = np.clip(c0 + c1 * np.log(p1_b / (one - p1_b)), m30, p30)
        c_ink = one / (one + np.exp(-z_b))
        c_mix = np.clip(ink_b * c_ink + (one - ink_b) * p1_b, eps, one_m_eps)
        return np.log((one - c_mix) / c_mix)
    lo = (p1_c <= eps) if lo_const else None
    hi = (p1_c >= one_m_eps) if hi_const else None
    if lo is not None and lo.all():
        return np.full(p1_c.shape, l_lo, dtype=np.float32)
    if hi is not None and hi.all():
        return np.full(p1_c.shape, l_hi, dtype=np.float32)
    out = np.empty(p1_c.shape, dtype=np.float32)
    if lo is not None and hi is not None:
        out[lo] = l_lo
        out[hi] = l_hi
        mid = ~(lo | hi)
    elif lo is not None:
        out[lo] = l_lo
        mid = ~lo
    else:
        out[hi] = l_hi
        mid = ~hi
    if mid.any():
        p1_m = np.clip(p1_c[mid], eps, one_m_eps)
        ink_m = np.clip(one - lum_c[mid], zero, one)
        z_m = np.clip(c0 + c1 * np.log(p1_m / (one - p1_m)), m30, p30)
        c_ink = one / (one + np.exp(-z_m))
        c_mix = np.clip(ink_m * c_ink + (one - ink_m) * p1_m, eps, one_m_eps)
        out[mid] = np.log((one - c_mix) / c_mix)
    return out


def frame_log_odds(zs: Sequence[np.ndarray], temperature: float, lum: np.ndarray, chances: learned.Chances,
                   lat: Lattice) -> np.ndarray:
    """(nj, ni) float32 per cell on `lat`: calibrated inside-vs-outside log odds combining bilinearly-upsampled patch
    probability p1 = P(outside) with the scan's luminance `lum` through the learned `frame_ink` curve
    (`c = ink * c_ink(p1) + (1 - ink) * p1`, `L = log((1 - c) / c)`), times each cell's share on the page
    (`on_page`)."""
    h, w = lat.shape
    p1_patch = layout.combine(zs, temperature)[1]
    rows, cols = p1_patch.shape
    t = math.radians(lat.phi)
    c, s = math.cos(t), math.sin(t)
    ac, as_ = abs(c), abs(s)
    hx = 0.5 * (lat.su * ac + lat.sv * as_)
    hy = 0.5 * (lat.su * as_ + lat.sv * ac)
    pw, ph = w / cols, h / rows
    # Affine from patch pixel centres ((pc + 0.5)*pw, (pr + 0.5)*ph) to lattice cell centres (i, j)
    ox, oy = 0.5 * pw - w / 2.0, 0.5 * ph - h / 2.0
    M_p = np.array([
        [c * pw / lat.su, s * ph / lat.su, (c * ox + s * oy + w / 2.0) / lat.su - lat.i0 - 0.5],
        [-s * pw / lat.sv, c * ph / lat.sv, (-s * ox + c * oy + h / 2.0) / lat.sv - lat.j0 - 0.5],
    ], dtype=np.float64)
    p1 = cv2.warpAffine(np.ascontiguousarray(p1_patch, np.float32), M_p, (lat.ni, lat.nj),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Affine from page pixel centres (x + 0.5, y + 0.5) to lattice cell centres (i, j)
    lx, ly = 0.5 - w / 2.0, 0.5 - h / 2.0
    M_l = np.array([
        [c / lat.su, s / lat.su, (c * lx + s * ly + w / 2.0) / lat.su - lat.i0 - 0.5],
        [-s / lat.sv, c / lat.sv, (-s * lx + c * ly + h / 2.0) / lat.sv - lat.j0 - 0.5],
    ], dtype=np.float64)
    lum_w = cv2.warpAffine(np.ascontiguousarray(lum, np.float32), M_l, (lat.ni, lat.nj),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    u = lat.u_edge(np.arange(lat.ni) + 0.5)
    cu = c * u
    su = s * u
    u0, u1 = float(u[0]), float(u[-1])
    out = np.zeros((lat.nj, lat.ni), np.float32)
    step = max(1, CHUNK // max(lat.ni, 1))
    eps = np.float32(learned.EPS)
    one_m_eps = np.float32(1.0 - learned.EPS)
    c0, c1 = np.float32(chances.frame_ink[0]), np.float32(chances.frame_ink[1])
    one = np.float32(1.0)
    z_lo = np.float32(np.clip(float(c0) + float(c1) * math.log(float(eps) / float(one_m_eps)), -30.0, 30.0))
    z_hi = np.float32(np.clip(float(c0) + float(c1) * math.log(float(one_m_eps) / float(eps)), -30.0, 30.0))
    lo_const = bool(1.0 / (1.0 + math.exp(-float(z_lo))) <= 0.5 * float(eps))
    hi_const = bool(1.0 / (1.0 + math.exp(-float(z_hi))) >= 1.0 - 0.5 * float(eps))
    l_lo = np.float32(np.log((one - eps) / eps))
    l_hi = np.float32(np.log((one - one_m_eps) / one_m_eps))
    for a in range(0, lat.nj, step):
        b = min(lat.nj, a + step)
        v = lat.v_edge(np.arange(a, b) + 0.5)
        if _chunk_fully_inside(lat, u0, u1, float(v[0]), float(v[-1]), c, s, hx, hy):
            out[a:b] = _frame_lo_vals(p1[a:b], lum_w[a:b], c0, c1, eps, one_m_eps, lo_const, hi_const, l_lo, l_hi)
            continue
        x = (w * 0.5 - s * v)[:, None] + cu[None, :]
        y = (h * 0.5 + c * v)[:, None] + su[None, :]
        share = on_page(lat, x, y)
        on = share > 0
        if not on.any():
            continue
        if on.all():
            val = _frame_lo_vals(p1[a:b], lum_w[a:b], c0, c1, eps, one_m_eps, lo_const, hi_const, l_lo, l_hi)
            if not (share == 1.0).all():
                val *= share.astype(np.float32)
            out[a:b] = val
        else:
            val = _frame_lo_vals(p1[a:b][on], lum_w[a:b][on], c0, c1, eps, one_m_eps, lo_const, hi_const, l_lo, l_hi)
            block = np.zeros((b - a, lat.ni), np.float32)
            block[on] = val * share[on].astype(np.float32)
            out[a:b] = block
    del p1, lum_w
    return out


def max_sum_rect(L: np.ndarray) -> tuple[float, int, int, int, int]:
    """(sum, r0, r1, c0, c1), inclusive, of the maximum-sum sub-rectangle of `L`, exact: every top row against every
    bottom row, the best column interval by prefix sums; then `trim` (ties to the smaller)."""
    nz_r = np.flatnonzero(np.any(L != 0, axis=1))
    nz_c = np.flatnonzero(np.any(L != 0, axis=0))
    if nz_r.size == 0 or nz_c.size == 0:
        return (float(L[0, 0]), 0, 0, 0, 0)
    ro, r_end = int(nz_r[0]), int(nz_r[-1]) + 1
    co, c_end = int(nz_c[0]), int(nz_c[-1]) + 1
    sub = L[ro:r_end, co:c_end]
    trans = sub.shape[0] > sub.shape[1]
    M = torch.from_numpy(np.ascontiguousarray(sub.T if trans else sub, dtype=np.float64))
    R2, C2 = M.shape
    S = torch.zeros((R2 + 1, C2), dtype=torch.float64)
    torch.cumsum(M, dim=0, out=S[1:])
    r0s, r1s = torch.triu_indices(R2, R2)
    n_pairs = int(r0s.numel())
    step = max(1, (CHUNK // 2) // max(C2, 1))
    best_val = -math.inf
    best_idx = (0, 0, 0, 0)
    for a in range(0, n_pairs, step):
        b = min(n_pairs, a + step)
        col = S[r1s[a:b] + 1] - S[r0s[a:b]]
        P = torch.zeros((b - a, C2 + 1), dtype=torch.float64)
        torch.cumsum(col, dim=1, out=P[:, 1:])
        m = torch.cummin(P[:, :-1], dim=1).values
        val = P[:, 1:] - m
        flat = int(torch.argmax(val).item())
        k, c1 = divmod(flat, C2)
        v = float(val[k, c1].item())
        if v > best_val:
            p = P[k, :c1 + 1].numpy()
            c0 = int(np.flatnonzero(p == p.min())[-1])
            best_val = v
            best_idx = (int(r0s[a + k].item()), int(r1s[a + k].item()), c0, int(c1))
    r0, r1, c0, c1 = best_idx
    if trans:
        r0, r1, c0, c1 = c0, c1, r0, r1
    r0, r1, c0, c1 = r0 + ro, r1 + ro, c0 + co, c1 + co
    if best_val < 0.0 and (ro > 0 or r_end < L.shape[0] or co > 0 or c_end < L.shape[1]):
        zr = 0 if ro > 0 else (r_end if r_end < L.shape[0] else 0)
        zc = 0 if co > 0 else (c_end if c_end < L.shape[1] else 0)
        return (0.0, zr, zr, zc, zc)
    return (best_val, *trim(L, r0, r1, c0, c1))


def trim(L: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> tuple[int, int, int, int]:
    """The rectangle less every edge row or column summing to exactly 0 (it adds nothing), one cell at least."""
    while True:
        if r1 > r0 and L[r0, c0:c1 + 1].sum(dtype=np.float64) == 0:
            r0 += 1
        elif r1 > r0 and L[r1, c0:c1 + 1].sum(dtype=np.float64) == 0:
            r1 -= 1
        elif c1 > c0 and L[r0:r1 + 1, c0].sum(dtype=np.float64) == 0:
            c0 += 1
        elif c1 > c0 and L[r0:r1 + 1, c1].sum(dtype=np.float64) == 0:
            c1 -= 1
        else:
            return r0, r1, c0, c1


def _best_span(x: np.ndarray, lo: int, hi: int, move_lo: bool) -> int:
    """With the other end held, the end maximising sum(x[lo..hi]): `move_lo` picks lo in [0, hi], else hi in
    [lo, len(x) - 1]; ties to the shorter span."""
    if move_lo:
        s = np.cumsum(x[hi::-1], dtype=np.float64)[::-1]  # s[k] = sum x[k..hi]
        return int(np.flatnonzero(s == s.max())[-1])
    s = np.cumsum(x[lo:], dtype=np.float64)
    return lo + int(np.flatnonzero(s == s.max())[0])


def ascend(L: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> tuple[float, int, int, int, int]:
    """(sum, r0, r1, c0, c1): from the given rectangle, each side in turn to its exact 1-D best with the others held
    (`_best_span`), until no side moves. The sum never falls, and at an equal sum the rectangle only shrinks."""
    while True:
        old = (r0, r1, c0, c1)
        rows = L[:, c0:c1 + 1].sum(axis=1, dtype=np.float64)
        r0 = _best_span(rows, r0, r1, True)
        r1 = _best_span(rows, r0, r1, False)
        cols = L[r0:r1 + 1].sum(axis=0, dtype=np.float64)
        c0 = _best_span(cols, c0, c1, True)
        c1 = _best_span(cols, c0, c1, False)
        if (r0, r1, c0, c1) == old:
            return float(L[r0:r1 + 1, c0:c1 + 1].sum(dtype=np.float64)), r0, r1, c0, c1


def _upright(phi: float, beta: dict[str, float]) -> tuple[float, dict[str, float]]:
    """The same rectangle with phi in (-45, 45], its sides renamed by quarter turns (`_QUARTER`)."""
    b = [beta[s] for s in SIDES]
    while not -45.0 < phi <= 45.0:
        turn = 1 if phi <= -45.0 else -1
        phi += 90.0 * turn
        b = [b[i] for i in _QUARTER[turn]]
    return phi, dict(zip(SIDES, b))


@dataclass(frozen=True, eq=False)
class Fit:
    """The fitted `rect`, its summed log odds `score`, and the page-px `lattice` it was found on with its cells' L
    (`log_odds`), the rectangle's `cells` (r0, r1, c0, c1) there and the network's `patch` (height, width, px), for
    the corners (`corners.decide`)."""

    rect: Rect
    score: float
    lattice: Lattice
    L: np.ndarray
    cells: tuple[int, int, int, int]
    patch: tuple[float, float]


def fit(zs: Sequence[np.ndarray], temperature: float, shape: tuple[int, int],
        lum: np.ndarray | None = None, chances: learned.Chances | None = None) -> Fit | None:
    """The page's rectangle (module docstring) from each head's patch logits `zs` at `temperature` on a page of
    `shape` (h, w); None when no rectangle has a positive sum. When both `lum` and `chances` are given, the final
    page-px lattice uses `frame_log_odds` so frame-border ink is cut while blank map paper stays kept."""
    if (lum is None) != (chances is None):
        raise ValueError("pass both lum and chances, or neither")
    h, w = int(shape[0]), int(shape[1])
    if lum is not None and np.shape(lum) != (h, w):
        raise ValueError(f"lum shape {np.shape(lum)} does not match page shape {(h, w)}")
    rows, cols = np.shape(zs[0])[1:]
    su, sv = w / cols, h / rows
    half_long = max(h, w) / 2.0

    def d(cell: float) -> float:  # degrees turning a side's far end by one cell
        return math.degrees(math.atan(cell / half_long))

    # Coarse sweep at 2x cell size on full-size networks (min(rows, cols) >= 48) -> ~16x fewer FLOPs;
    # keep patch-level coarse sweep on tiny synthetic grids.
    coarse_scale = 2.0 if min(rows, cols) >= 48 else 1.0
    c_su, c_sv = su * coarse_scale, sv * coarse_scale
    d0 = d(min(c_su, c_sv))
    best = None
    for k in range(math.floor(-45.0 / d0) + 1, math.floor(45.0 / d0) + 1):
        lat = Lattice.of(k * d0, c_su, c_sv, (h, w))
        sc, *idx = max_sum_rect(log_odds(zs, temperature, lat))
        if best is None or sc > best[0]:
            best = (sc, lat.rect(*idx))
    if best is None or not best[0] > 0:
        return None
    rect = best[1]
    # Fine smooth-logit refinement stops once angular step reaches 0.05 deg (guaranteeing last executed step <= 0.10
    # deg, worst-case tilt error <= +-0.05 deg, and 1 px on small synthetic pages), avoiding oversampling a coarse
    # 96x128 logit grid onto 20M pixels before page-px frame_log_odds runs.
    min_fine_px = max(1.0, half_long * math.tan(math.radians(0.05)))
    cu, cv = c_su / 2.0, c_sv / 2.0
    while min(cu, cv) > min_fine_px:
        step = d(min(cu, cv))
        tried = None
        for dphi in (0.0, -step, step):  # the current tilt first: it keeps ties
            phi, beta = _upright(rect.phi + dphi, rect.beta)
            lat = Lattice.of(phi, cu, cv, (h, w))
            sc, *idx = ascend(log_odds(zs, temperature, lat), *lat.cells(Rect(phi, beta, (h, w))))
            if tried is None or sc > tried[0]:
                tried = (sc, lat.rect(*idx))
        rect = tried[1]
        cu, cv = cu / 2.0, cv / 2.0
    lat = Lattice.of(rect.phi, 1.0, 1.0, (h, w))
    L = log_odds(zs, temperature, lat) if lum is None else frame_log_odds(zs, temperature, lum, chances, lat)
    sc, *idx = ascend(L, *lat.cells(rect))
    return Fit(lat.rect(*idx), sc, lat, L, tuple(idx), (sv, su)) if sc > 0 else None
