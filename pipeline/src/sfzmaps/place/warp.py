"""Stage `warp-<series>` (`sfzmaps.place.warp`): join sheets, fit coupled crossing-TPS warps, and write rasters.

1. Validate every active-`map_type` sheet's inputs (page image, frame cut, street crossings,
   `way_up`, `data/placeref/today.npz`, and `inputs/sheet_neighbours.csv`).
2. Run `sfzmaps.place.join.join_series` (previews off) for whole-group stitched placements
   (rigid + global 6-DOF mosaic affine).
3. Fit coupled per-sheet warps on street crossings (`fit_series` -> `fit_coupled`, CPU, ~1-2 s):
   - Bounded anisotropic un-stretch (`_unstretch_sheet`, disabled on sparse sheets `< 40` crossings,
     bidirectional F1 guarded) when mosaic misfit > `0.18 * d_block`.
   - Joint Huber-IRLS affine across all sheets (`_solve_coupled_affine`, match radius < `0.48 * d_block`)
     with stitched-mosaic virtual border ties on abutting/sparse seams (`< 5` crossing ties).
   - One sparse discrete thin-plate spline solve (`_solve_coupled_tps`, exact discrete bending energy
     with Tukey-weighted world ties and strongly weighted seam + virtual border ties).
4. Export each sheet's affine base + 50-px `Correction` grid (`sheet_correction`, `write_sheet`)
   and write `data/warp/<series>/<sheet>/` + `data/stitch/<series>/` atomically (`place_series`).
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import fft as sfft, sparse
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from sfzmaps import config, warp as raster_warp
from sfzmaps.place import data as place_data, join
from sfzmaps.place.data import Similarity, save_npz
from sfzmaps.place.streets import frame_cut_path, series_sheets, sha256
from sfzmaps.transform import GCP, Correction, SheetTransform
from sfzmaps.warp import Sheet

log = logging.getLogger(__name__)


# ================================================================ Coupled crossing-TPS solver & sheet writer

KIND = "coupled crossing-tps"
CHOSEN = "coupled crossing tps"
CORRECTION_SPACING_PX = 50.0


@dataclass(frozen=True)
class SheetGrid:
    """Uniform 2-D bilinear residual grid over one sheet's padded page pixel domain."""
    origin: np.ndarray     # (2,) top-left node in page px
    spacing: float         # px between nodes
    ny: int
    nx: int

    def __post_init__(self) -> None:
        if self.nx < 2 or self.ny < 2:
            raise ValueError(f"SheetGrid requires nx >= 2 and ny >= 2 (got {self.nx}x{self.ny})")
        if self.spacing <= 0.0 or not math.isfinite(self.spacing):
            raise ValueError(f"SheetGrid requires finite positive spacing (got {self.spacing})")

    @property
    def n_nodes(self) -> int:
        return self.ny * self.nx

    @classmethod
    def for_page(cls, shape: tuple[int, int], spacing: float, pad: float | None = None) -> "SheetGrid":
        h, w = shape
        p = spacing if pad is None else float(pad)
        ny = max(2, int(math.ceil((h - 1 + 2.0 * p) / spacing)) + 1)
        nx = max(2, int(math.ceil((w - 1 + 2.0 * p) / spacing)) + 1)
        return cls(origin=np.array([-p, -p], dtype=np.float64), spacing=float(spacing), ny=ny, nx=nx)

    def interp_matrix(self, px: np.ndarray, col_offset: int, total_cols: int) -> sparse.csr_matrix:
        """Sparse `(len(px), total_cols)` bilinear interpolation weights at page pixels `px`."""
        n = len(px)
        if n == 0:
            return sparse.csr_matrix((0, total_cols), dtype=np.float64)
        if not np.isfinite(px).all():
            raise ValueError("non-finite page pixel coordinates")
        fx = np.clip((px[:, 0] - self.origin[0]) / self.spacing, 0.0, self.nx - 1.0 - 1e-6)
        fy = np.clip((px[:, 1] - self.origin[1]) / self.spacing, 0.0, self.ny - 1.0 - 1e-6)
        ix, iy = np.floor(fx).astype(np.intp), np.floor(fy).astype(np.intp)
        tx, ty = fx - ix, fy - iy
        rows = np.repeat(np.arange(n, dtype=np.intp), 4)
        c00 = col_offset + iy * self.nx + ix
        cols = np.column_stack([c00, c00 + 1, c00 + self.nx, c00 + self.nx + 1]).ravel()
        vals = np.column_stack([(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty]).ravel()
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n, total_cols))

    def eval_and_grad(self, px: np.ndarray, delta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate bilinear `delta(px)` and its exact piecewise derivatives `(d_dx, d_dy)` at `px`."""
        if not np.isfinite(px).all():
            raise ValueError("non-finite page pixel coordinates")
        d_grid = delta.reshape(self.ny, self.nx, 2)
        fx_raw = (px[:, 0] - self.origin[0]) / self.spacing
        fy_raw = (px[:, 1] - self.origin[1]) / self.spacing
        in_x = (fx_raw >= 0.0) & (fx_raw <= self.nx - 1.0)
        in_y = (fy_raw >= 0.0) & (fy_raw <= self.ny - 1.0)
        fx = np.clip(fx_raw, 0.0, self.nx - 1.0 - 1e-6)
        fy = np.clip(fy_raw, 0.0, self.ny - 1.0 - 1e-6)
        ix, iy = np.floor(fx).astype(np.intp), np.floor(fy).astype(np.intp)
        tx = (fx - ix)[:, None]
        ty = (fy - iy)[:, None]
        d00 = d_grid[iy, ix]
        d10 = d_grid[iy, ix + 1]
        d01 = d_grid[iy + 1, ix]
        d11 = d_grid[iy + 1, ix + 1]
        val = (1.0 - tx) * (1.0 - ty) * d00 + tx * (1.0 - ty) * d10 + (1.0 - tx) * ty * d01 + tx * ty * d11
        d_dx = np.where(in_x[:, None], ((1.0 - ty) * (d10 - d00) + ty * (d11 - d01)) / self.spacing, 0.0)
        d_dy = np.where(in_y[:, None], ((1.0 - tx) * (d01 - d00) + tx * (d11 - d10)) / self.spacing, 0.0)
        return val, d_dx, d_dy

    def bending_matrix(self, col_offset: int, total_cols: int) -> sparse.csr_matrix:
        """Discrete thin-plate spline second-difference operator `[Dxx; Dyy; sqrt(2)*Dxy]`."""
        rows_l, cols_l, vals_l = [], [], []
        r = 0
        nx, ny = self.nx, self.ny

        if nx >= 3:
            ii, jj = np.mgrid[0:ny, 1:nx - 1]
            k = ii.size
            idx = col_offset + ii.ravel() * nx + jj.ravel()
            rows_l.append(np.repeat(np.arange(r, r + k), 3))
            cols_l.append(np.column_stack([idx - 1, idx, idx + 1]).ravel())
            vals_l.append(np.tile([1.0, -2.0, 1.0], k))
            r += k

        if ny >= 3:
            ii, jj = np.mgrid[1:ny - 1, 0:nx]
            k = ii.size
            idx = col_offset + ii.ravel() * nx + jj.ravel()
            rows_l.append(np.repeat(np.arange(r, r + k), 3))
            cols_l.append(np.column_stack([idx - nx, idx, idx + nx]).ravel())
            vals_l.append(np.tile([1.0, -2.0, 1.0], k))
            r += k

        if nx >= 2 and ny >= 2:
            ii, jj = np.mgrid[0:ny - 1, 0:nx - 1]
            k = ii.size
            idx = col_offset + ii.ravel() * nx + jj.ravel()
            s2 = math.sqrt(2.0)
            rows_l.append(np.repeat(np.arange(r, r + k), 4))
            cols_l.append(np.column_stack([idx, idx + 1, idx + nx, idx + nx + 1]).ravel())
            vals_l.append(np.tile([s2, -s2, -s2, s2], k))
            r += k

        if not rows_l:
            return sparse.csr_matrix((0, total_cols), dtype=np.float64)
        return sparse.csr_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(r, total_cols),
        )


@dataclass(frozen=True)
class SheetWarp:
    """Fitted smooth page px -> EPSG:2227 ft mapping for one sheet."""
    sheet: str
    shape: tuple[int, int]   # (h, w)
    affine: np.ndarray       # (3, 2): [px, py, 1] @ affine -> (E, N) ft
    grid: SheetGrid
    delta: np.ndarray        # (n_nodes, 2) world ft residual on `grid`

    def to_world(self, px: np.ndarray) -> np.ndarray:
        p = np.asarray(px, dtype=np.float64).reshape(-1, 2)
        if len(p) == 0:
            return np.empty((0, 2), dtype=np.float64)
        P = self.grid.interp_matrix(p, 0, self.grid.n_nodes)
        return p @ self.affine[:2, :] + self.affine[2, :] + P @ self.delta

    def to_page(self, world: np.ndarray, iters: int = 25, tol_px: float = 1e-4) -> np.ndarray:
        """Invert `to_world` via damped Newton steps seeded from the affine inverse."""
        w = np.asarray(world, dtype=np.float64).reshape(-1, 2)
        if len(w) == 0:
            return np.empty((0, 2), dtype=np.float64)
        A_lin = self.affine[:2, :]
        A_inv = np.linalg.inv(A_lin)
        p = (w - self.affine[2, :]) @ A_inv
        active = np.arange(len(w), dtype=np.intp)
        for _ in range(iters):
            if len(active) == 0:
                break
            pa, wa = p[active], w[active]
            val, d_dx, d_dy = self.grid.eval_and_grad(pa, self.delta)
            res = wa - (pa @ A_lin + self.affine[2, :] + val)
            r_norm = np.hypot(res[:, 0], res[:, 1])
            jx = A_lin[0] + d_dx
            jy = A_lin[1] + d_dy
            det = jx[:, 0] * jy[:, 1] - jx[:, 1] * jy[:, 0]
            ok = np.abs(det) > 1e-12
            dp = res @ A_inv
            if ok.any():
                dp[ok, 0] = (res[ok, 0] * jy[ok, 1] - res[ok, 1] * jy[ok, 0]) / det[ok]
                dp[ok, 1] = (-res[ok, 0] * jx[ok, 1] + res[ok, 1] * jx[ok, 0]) / det[ok]
            # Backtrack per point if a full Newton step overshoots across a grid cell boundary
            step = np.ones(len(active), dtype=np.float64)
            p_try = pa + dp
            for _ in range(4):
                w_try = p_try @ A_lin + self.affine[2, :] + self.grid.eval_and_grad(p_try, self.delta)[0]
                worse = np.hypot(*(wa - w_try).T) > r_norm + 1e-9
                if not worse.any():
                    break
                step[worse] *= 0.5
                p_try[worse] = pa[worse] + dp[worse] * step[worse, None]
            p[active] = p_try
            moved = np.hypot(*(p_try - pa).T)
            active = active[moved > tol_px]
        return p


@dataclass(frozen=True)
class CoupledFit:
    """Result of `fit_coupled`: per-sheet `SheetWarp`s plus citywide seam and world diagnostics."""
    warps: dict[str, SheetWarp]
    stats: dict[str, object]


# ---------------------------------------------------------------- matching & robust weights

def mutual_nn(
    src: np.ndarray, dst: np.ndarray, dst_tree: cKDTree, radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(i_src, j_dst, dist)` for mutual nearest neighbours within `radius`."""
    if len(src) == 0 or len(dst) == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0, dtype=np.float64)
    d_fwd, j_fwd = dst_tree.query(src, distance_upper_bound=radius)
    cand = np.nonzero(np.isfinite(d_fwd))[0]
    if len(cand) == 0:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty, np.empty(0, dtype=np.float64)
    src_tree = cKDTree(src)
    uniq_j = np.unique(j_fwd[cand])
    _, i_rev = src_tree.query(dst[uniq_j], distance_upper_bound=radius)
    back = dict(zip(uniq_j.tolist(), i_rev.tolist()))
    keep_i, keep_j, keep_d = [], [], []
    for i in cand:
        j = int(j_fwd[i])
        if back.get(j, -1) == int(i):
            keep_i.append(int(i))
            keep_j.append(j)
            keep_d.append(float(d_fwd[i]))
    return np.asarray(keep_i, np.intp), np.asarray(keep_j, np.intp), np.asarray(keep_d, np.float64)


def _huber(r: np.ndarray, delta: float) -> np.ndarray:
    return 1.0 / np.maximum(1.0, r / delta)


def _tukey(r: np.ndarray, c: float) -> np.ndarray:
    u = r / c
    w = np.zeros_like(u)
    m = u < 1.0
    w[m] = (1.0 - u[m] ** 2) ** 2
    return w


def _sim_to_affine(sim: Similarity, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]])
    return np.linalg.lstsq(np.c_[corners, np.ones(4)], sim.to_world(corners), rcond=None)[0]


# ---------------------------------------------------------------- stages 0-2: coupled pre-solve, affine, TPS

def _virtual_seam_ties(
    A_a: np.ndarray, A_b: np.ndarray, shape_a: tuple[int, int], shape_b: tuple[int, int], n_pts: int = 9,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample up to `n_pts` virtual border ties `(px_a, px_b)` where sheets A and B meet under `(A_a, A_b)`.
    Restricted to within 2% of both pages' rectangles so every tie lies strictly inside both padded TPS grids."""
    empty = np.empty((0, 2), dtype=np.float64)

    def _sample_one(A_src, A_dst, shp_src, shp_dst):
        hs, ws = shp_src
        hd, wd = shp_dst
        if abs(float(A_dst[0, 0] * A_dst[1, 1] - A_dst[0, 1] * A_dst[1, 0])) < 1e-12:
            return empty, empty
        inv_dst = np.linalg.inv(A_dst[:2, :])
        t = np.linspace(0.05, 0.95, 25)
        borders = np.vstack([
            np.c_[t * (ws - 1.0), np.zeros_like(t)],
            np.c_[t * (ws - 1.0), np.full_like(t, float(hs - 1))],
            np.c_[np.zeros_like(t), t * (hs - 1.0)],
            np.c_[np.full_like(t, float(ws - 1)), t * (hs - 1.0)],
        ])
        w_src = borders @ A_src[:2, :] + A_src[2, :]
        p_dst = (w_src - A_dst[2, :]) @ inv_dst
        dx = np.maximum(0.0, np.maximum(-p_dst[:, 0], p_dst[:, 0] - (wd - 1.0))) / max(float(wd), 1.0)
        dy = np.maximum(0.0, np.maximum(-p_dst[:, 1], p_dst[:, 1] - (hd - 1.0))) / max(float(hd), 1.0)
        near = (dx <= 0.02) & (dy <= 0.02)
        if not near.any():
            return empty, empty
        return borders[near], p_dst[near]

    pa, pb = _sample_one(A_a, A_b, shape_a, shape_b)
    if not len(pa):
        pb, pa = _sample_one(A_b, A_a, shape_b, shape_a)
    if not len(pa):
        return empty, empty
    if len(pa) > n_pts:
        idx = np.linspace(0, len(pa) - 1, n_pts).round().astype(int)
        pa, pb = pa[idx], pb[idx]
    return pa, pb


def _unstretch_sheet(
    px: np.ndarray,
    A0: np.ndarray,
    city_xy: np.ndarray,
    city_tree: cKDTree,
    d_block: float,
) -> tuple[np.ndarray, bool]:
    """Bounded anisotropic unstretch (±6% X, ±4% Y) around `A0` with bidirectional F1 guard.
    Disabled on sparse sheets (`< 40` crossings) so coastal/park sheets stay strictly locked to their
    stitched mosaic; dense sheets (`>= 80` crossings) can absorb up to `1.5 * d_block` of mosaic bow
    and 4-5% photocopy stretch only if both forward chamfer (+25%) and bidirectional F1 improve."""
    if len(px) < 40:
        return A0.copy(), False
    w0 = px @ A0[:2, :] + A0[2, :]
    d0 = city_tree.query(w0)[0]
    if float(np.median(d0)) < 0.18 * d_block:
        return A0.copy(), False

    # Scale shift budget to crossing density: dense sheets (>= 80 crossings) can absorb up to 1.5 blocks
    # of cumulative mosaic bow + 4-5% photocopy stretch (guarded by bidirectional F1 below); sparse sheets
    # (< 40) stay strictly locked to their stitched mosaic.
    max_shift = (1.5 * d_block) if len(px) >= 80 else (0.75 * d_block)
    bin_ft = d_block / 8.5
    span = w0.max(axis=0) - w0.min(axis=0)
    pad_xy = 0.06 * span + max_shift + d_block
    lo, hi = w0.min(axis=0) - pad_xy, w0.max(axis=0) + pad_xy
    in_b = ((city_xy[:, 0] >= lo[0]) & (city_xy[:, 0] <= hi[0])
            & (city_xy[:, 1] >= lo[1]) & (city_xy[:, 1] <= hi[1]))
    cl = city_xy[in_b]
    if len(cl) < 20:
        return A0.copy(), False

    nx = int(math.ceil((hi[0] - lo[0]) / bin_ft)) + 1
    ny = int(math.ceil((hi[1] - lo[1]) / bin_ft)) + 1
    rmax = max(1, int(math.ceil(max_shift / bin_ft)))
    grid = np.zeros((ny, nx), dtype=np.float32)
    grid[np.clip(((cl[:, 1] - lo[1]) / bin_ft).astype(int), 0, ny - 1),
         np.clip(((cl[:, 0] - lo[0]) / bin_ft).astype(int), 0, nx - 1)] = 1.0
    chamf = gaussian_filter(grid, sigma=1.2)
    fny, fnx = sfft.next_fast_len(ny + rmax), sfft.next_fast_len(nx + rmax)
    Fc = sfft.rfft2(chamf, (fny, fnx))

    sy, sx = np.arange(-rmax, rmax + 1), np.arange(-rmax, rmax + 1)
    yy, xx = np.meshgrid(sy, sx, indexing="ij")
    r2_ft = (xx * bin_ft) ** 2 + (yy * bin_ft) ** 2
    prior = np.where(r2_ft <= max_shift ** 2, np.exp(-0.5 * r2_ft / ((3.0 * d_block) ** 2)), 0.0)

    q0 = np.zeros((ny, nx), dtype=np.float32)
    q0[np.clip(((w0[:, 1] - lo[1]) / bin_ft).astype(int), 0, ny - 1),
       np.clip(((w0[:, 0] - lo[0]) / bin_ft).astype(int), 0, nx - 1)] = 1.0
    base_val = float((chamf * q0).sum())

    cen_px = px.mean(axis=0)
    dpx = px - cen_px
    best_val, best_w = base_val, w0
    for ax in (0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06):
        for ay in (0.96, 0.98, 1.00, 1.02, 1.04):
            p_s = cen_px + np.c_[dpx[:, 0] * ax, dpx[:, 1] * ay]
            ws = p_s @ A0[:2, :] + A0[2, :]
            q = np.zeros((ny, nx), dtype=np.float32)
            q[np.clip(((ws[:, 1] - lo[1]) / bin_ft).astype(int), 0, ny - 1),
              np.clip(((ws[:, 0] - lo[0]) / bin_ft).astype(int), 0, nx - 1)] = 1.0
            cc = sfft.irfft2(Fc * np.conj(sfft.rfft2(q, (fny, fnx))), (fny, fnx))
            sub = cc[np.ix_(sy % fny, sx % fnx)] * prior
            iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
            val = float(sub[iy, ix])
            if val > best_val:
                dt = np.array([sx[ix] * bin_ft, sy[iy] * bin_ft])
                best_val, best_w = val, ws + dt

    if best_val >= 1.25 * max(base_val, 1e-6):
        A_new = np.linalg.lstsq(np.c_[px, np.ones(len(px))], best_w, rcond=None)[0]
        if abs(float(A_new[0, 0] * A_new[1, 1] - A_new[0, 1] * A_new[1, 0])) > 1e-12:
            # Verify bidirectional improvement (reverse coverage of modern crossings inside the sheet's bbox)
            # so a sparse/coastal sheet can never improve forward chamfer by sliding onto a denser interior grid.
            r_in = d_block / 3.0

            def _bidir_f1(w_pts: np.ndarray) -> float:
                df = city_tree.query(w_pts)[0]
                hf = float((df < r_in).mean())
                lo_w, hi_w = w_pts.min(axis=0), w_pts.max(axis=0)
                in_w = ((city_xy[:, 0] >= lo_w[0]) & (city_xy[:, 0] <= hi_w[0])
                        & (city_xy[:, 1] >= lo_w[1]) & (city_xy[:, 1] <= hi_w[1]))
                cw = city_xy[in_w]
                if len(cw) == 0:
                    return hf
                hr = float((cKDTree(w_pts).query(cw)[0] < r_in).mean())
                return (2.0 * hf * hr) / max(hf + hr, 1e-9)

            if _bidir_f1(best_w) >= _bidir_f1(w0):
                return A_new, True
    return A0.copy(), False


def _solve_coupled_affine(
    sheets: list[str],
    edges: list[tuple[str, str]],
    px_by: dict[str, np.ndarray],
    A0_by: dict[str, np.ndarray],
    city_xy: np.ndarray,
    city_tree: cKDTree,
    shapes: dict[str, tuple[int, int]],
    d_block: float,
    seam_weight: float = 3.0,
    virtual_ties: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] | None = None,
    virtual_weight: float = 1.5,
) -> dict[str, np.ndarray]:
    """Joint Huber-IRLS per-sheet affine `(3, 2)` across all sheets, capped below `0.48 * d_block`."""
    idx_s = {s: i for i, s in enumerate(sheets)}
    m = len(sheets)

    norm, px_n, An = {}, {}, {}
    for s in sheets:
        h, w = shapes[s]
        c0, sc = np.array([w * 0.5, h * 0.5]), max(w, h) * 0.5
        norm[s] = (c0, sc)
        px_n[s] = (px_by[s] - c0) / sc
        An[s] = np.array([[sc, 0.0, 0.0], [0.0, sc, 0.0], [c0[0], c0[1], 1.0]]) @ A0_by[s]
    An0 = {s: An[s].copy() for s in sheets}

    vt_n: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if virtual_ties:
        for (a, b), (pa, pb) in virtual_ties.items():
            if len(pa) and a in norm and b in norm:
                ca, sa = norm[a]
                cb, sb = norm[b]
                vt_n[(a, b)] = ((pa - ca) / sa, (pb - cb) / sb)

    schedule = (
        (0.48 * d_block, 0.50 * d_block, 0.115 * d_block),
        (0.43 * d_block, 0.43 * d_block, 0.082 * d_block),
        (0.36 * d_block, 0.36 * d_block, 0.064 * d_block),
        (0.30 * d_block, 0.30 * d_block, 0.046 * d_block),
    )
    for rad_w, rad_s, delta in schedule:
        cur_w = {s: np.c_[px_n[s], np.ones(len(px_n[s]))] @ An[s] for s in sheets}
        world_m = {s: mutual_nn(cur_w[s], city_xy, city_tree, rad_w)[:2] for s in sheets}
        seam_m = {(a, b): mutual_nn(cur_w[a], cur_w[b], cKDTree(cur_w[b]), rad_s)[:2]
                  if len(cur_w[a]) and len(cur_w[b]) else (np.empty(0, np.intp), np.empty(0, np.intp))
                  for a, b in edges}

        for _ in range(3):
            cur_w = {s: np.c_[px_n[s], np.ones(len(px_n[s]))] @ An[s] for s in sheets}
            H = np.zeros((3 * m, 3 * m), dtype=np.float64)
            rhs = np.zeros((3 * m, 2), dtype=np.float64)
            for s in sheets:
                k = 3 * idx_s[s]
                H[k:k + 3, k:k + 3] += 1e-3 * np.eye(3)
                rhs[k:k + 3] += 1e-3 * An0[s]
            for s in sheets:
                i_s, j_c = world_m[s]
                if len(i_s) == 0:
                    continue
                wt = _huber(np.hypot(*(cur_w[s][i_s] - city_xy[j_c]).T), delta)
                X = np.c_[px_n[s][i_s], np.ones(len(i_s))]
                Xw = X * wt[:, None]
                k = 3 * idx_s[s]
                H[k:k + 3, k:k + 3] += Xw.T @ X
                rhs[k:k + 3] += Xw.T @ city_xy[j_c]
            for (a, b), (ia, ib) in seam_m.items():
                if len(ia) > 0:
                    wt = seam_weight * _huber(np.hypot(*(cur_w[a][ia] - cur_w[b][ib]).T), delta)
                    Xa = np.c_[px_n[a][ia], np.ones(len(ia))]
                    Xb = np.c_[px_n[b][ib], np.ones(len(ib))]
                    ka, kb = 3 * idx_s[a], 3 * idx_s[b]
                    Xaw, Xbw = Xa * wt[:, None], Xb * wt[:, None]
                    H[ka:ka + 3, ka:ka + 3] += Xaw.T @ Xa
                    H[kb:kb + 3, kb:kb + 3] += Xbw.T @ Xb
                    Sab = Xaw.T @ Xb
                    H[ka:ka + 3, kb:kb + 3] -= Sab
                    H[kb:kb + 3, ka:ka + 3] -= Sab.T
                # Taper virtual border ties linearly as real crossing ties grow from 0 to 5
                if len(ia) < 5 and (a, b) in vt_n:
                    va, vb = vt_n[(a, b)]
                    vw = virtual_weight * ((5 - len(ia)) / 5.0)
                    Xa = np.c_[va, np.ones(len(va))]
                    Xb = np.c_[vb, np.ones(len(vb))]
                    ka, kb = 3 * idx_s[a], 3 * idx_s[b]
                    Xaw, Xbw = Xa * vw, Xb * vw
                    H[ka:ka + 3, ka:ka + 3] += Xaw.T @ Xa
                    H[kb:kb + 3, kb:kb + 3] += Xbw.T @ Xb
                    Sab = Xaw.T @ Xb
                    H[ka:ka + 3, kb:kb + 3] -= Sab
                    H[kb:kb + 3, ka:ka + 3] -= Sab.T
            sol = np.linalg.solve(H, rhs)
            for s in sheets:
                An[s] = sol[3 * idx_s[s]:3 * idx_s[s] + 3]

    out = {}
    for s in sheets:
        c0, sc = norm[s]
        Tinv = np.array([[1.0 / sc, 0.0, 0.0], [0.0, 1.0 / sc, 0.0], [-c0[0] / sc, -c0[1] / sc, 1.0]])
        out[s] = Tinv @ An[s]
    return out


def _solve_coupled_tps(
    sheets: list[str],
    edges: list[tuple[str, str]],
    px_by: dict[str, np.ndarray],
    A_by: dict[str, np.ndarray],
    city_xy: np.ndarray,
    city_tree: cKDTree,
    shapes: dict[str, tuple[int, int]],
    d_block: float,
    lam_bend: float = 2.0,
    seam_weight: float = 4.0,
    virtual_ties: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[dict[str, SheetWarp], dict[str, object]]:
    """Coupled sparse discrete thin-plate spline across all sheets simultaneously."""
    cell_ft = 3.0 * d_block
    grids: dict[str, SheetGrid] = {}
    offsets: dict[str, int] = {}
    total = 0
    for s in sheets:
        A = A_by[s]
        ft_per_px = 0.5 * (math.hypot(A[0, 0], A[0, 1]) + math.hypot(A[1, 0], A[1, 1]))
        sp = max(100.0, cell_ft / max(ft_per_px, 0.1))
        g = SheetGrid.for_page(shapes[s], sp)
        grids[s], offsets[s] = g, total
        total += g.n_nodes

    B = sparse.vstack([grids[s].bending_matrix(offsets[s], total) for s in sheets], format="csr")
    BtB = (B.T @ B).tocsc()
    Phi_c = {s: grids[s].interp_matrix(px_by[s], offsets[s], total) for s in sheets}
    aff_w = {s: np.c_[px_by[s], np.ones(len(px_by[s]))] @ A_by[s] for s in sheets}

    vt_ops: dict[tuple[str, str], tuple[sparse.csr_matrix, np.ndarray]] = {}
    if virtual_ties:
        for (a, b), (pa, pb) in virtual_ties.items():
            if len(pa) and a in grids and b in grids:
                D_v = grids[a].interp_matrix(pa, offsets[a], total) - grids[b].interp_matrix(pb, offsets[b], total)
                rhs_v = (np.c_[pb, np.ones(len(pb))] @ A_by[b]) - (np.c_[pa, np.ones(len(pa))] @ A_by[a])
                vt_ops[(a, b)] = (D_v, rhs_v)

    delta_all = np.zeros((total, 2), dtype=np.float64)
    schedule = (
        (0.25 * d_block, 0.25 * d_block, 0.16 * d_block),
        (0.18 * d_block, 0.18 * d_block, 0.13 * d_block),
        (0.16 * d_block, 0.16 * d_block, 0.115 * d_block),
    )
    huber_seam = 0.036 * d_block   # ~8 ft

    for rad_w, rad_s, c_tukey in schedule:
        cur_w = {s: aff_w[s] + Phi_c[s] @ delta_all for s in sheets}
        world_m = {s: mutual_nn(cur_w[s], city_xy, city_tree, rad_w)[:2] for s in sheets}
        seam_m = {(a, b): mutual_nn(cur_w[a], cur_w[b], cKDTree(cur_w[b]), rad_s)[:2]
                  if len(cur_w[a]) and len(cur_w[b]) else (np.empty(0, np.intp), np.empty(0, np.intp))
                  for a, b in edges}

        for _ in range(2):
            cur_w = {s: aff_w[s] + Phi_c[s] @ delta_all for s in sheets}
            H = lam_bend * BtB + sparse.eye(total, format="csc") * 1e-4
            rhs = np.zeros((total, 2), dtype=np.float64)

            for s in sheets:
                i_s, j_c = world_m[s]
                if len(i_s) == 0:
                    continue
                wt = _tukey(np.hypot(*(cur_w[s][i_s] - city_xy[j_c]).T), c_tukey)
                keep = wt > 1e-6
                if not keep.any():
                    continue
                P_sub = Phi_c[s][i_s[keep]]
                H = H + (P_sub.T @ sparse.diags(wt[keep]) @ P_sub).tocsc()
                rhs += P_sub.T @ (wt[keep, None] * (city_xy[j_c[keep]] - aff_w[s][i_s[keep]]))

            for (a, b), (ia, ib) in seam_m.items():
                if len(ia) > 0:
                    wt = seam_weight * _huber(np.hypot(*(cur_w[a][ia] - cur_w[b][ib]).T), huber_seam)
                    D_ab = Phi_c[a][ia] - Phi_c[b][ib]
                    H = H + (D_ab.T @ sparse.diags(wt) @ D_ab).tocsc()
                    rhs += D_ab.T @ (wt[:, None] * (aff_w[b][ib] - aff_w[a][ia]))
                if len(ia) < 5 and (a, b) in vt_ops:
                    D_v, rhs_v = vt_ops[(a, b)]
                    vw_tps = 2.0 * ((5 - len(ia)) / 5.0)
                    H = H + (vw_tps * (D_v.T @ D_v)).tocsc()
                    rhs += vw_tps * (D_v.T @ rhs_v)

            lu = splu(H.tocsc())
            delta_all[:, 0] = lu.solve(rhs[:, 0])
            delta_all[:, 1] = lu.solve(rhs[:, 1])

    warps = {
        s: SheetWarp(s, shapes[s], A_by[s], grids[s], delta_all[offsets[s]:offsets[s] + grids[s].n_nodes].copy())
        for s in sheets
    }

    # Final diagnostics
    cur_w = {s: aff_w[s] + Phi_c[s] @ delta_all for s in sheets}
    r_eval = 0.16 * d_block
    seam_d, world_d, per_sheet = [], [], {}
    for a, b in edges:
        if len(cur_w[a]) and len(cur_w[b]):
            _, _, d = mutual_nn(cur_w[a], cur_w[b], cKDTree(cur_w[b]), r_eval)
            if len(d):
                seam_d.append(d)
    for s in sheets:
        _, _, d = mutual_nn(cur_w[s], city_xy, city_tree, r_eval)
        if len(d):
            world_d.append(d)
        per_sheet[s] = {
            "n_world_ties": int(len(d)),
            "world_med_ft": round(float(np.median(d)), 2) if len(d) else None,
            "max_delta_ft": round(float(np.hypot(*warps[s].delta.T).max()), 2) if len(warps[s].delta) else 0.0,
        }
    sr = np.concatenate(seam_d) if seam_d else np.empty(0)
    wr = np.concatenate(world_d) if world_d else np.empty(0)
    stats: dict[str, object] = {
        "n_sheets": len(sheets),
        "n_nodes": total,
        "d_block_ft": round(d_block, 2),
        "n_seam_ties": int(len(sr)),
        "seam_med_ft": round(float(np.median(sr)), 2) if len(sr) else None,
        "seam_p90_ft": round(float(np.percentile(sr, 90)), 2) if len(sr) else None,
        "n_world_ties": int(len(wr)),
        "world_med_ft": round(float(np.median(wr)), 2) if len(wr) else None,
        "world_p90_ft": round(float(np.percentile(wr, 90)), 2) if len(wr) else None,
        "sheets": per_sheet,
    }
    return warps, stats


def fit_coupled(
    sheets: list[str],
    edges: list[tuple[str, str]],
    px_by: dict[str, np.ndarray],
    sim_by: dict[str, Similarity],
    shapes: dict[str, tuple[int, int]],
    city_xy: np.ndarray,
    lam_bend: float = 2.0,
    affine_by: dict[str, np.ndarray] | None = None,
) -> CoupledFit:
    """Fit coupled crossing-TPS warps for all `sheets` starting from stitched mosaic affines or `sim_by`."""
    if not sheets:
        raise ValueError("fit_coupled requires at least one sheet")
    city_xy = np.asarray(city_xy, dtype=np.float64).reshape(-1, 2)
    if len(city_xy) < 10:
        raise ValueError("fit_coupled requires at least 10 reference crossings")
    city_tree = cKDTree(city_xy)
    d_block = max(float(np.median(city_tree.query(city_xy, k=2)[0][:, 1])), 1.0)

    A_init = {
        s: (np.asarray(affine_by[s], dtype=np.float64).copy()
            if (affine_by is not None and s in affine_by) else _sim_to_affine(sim_by[s], shapes[s]))
        for s in sheets
    }
    # Bounded anisotropic unstretch (disabled on sparse sheets < 40 crossings; bidirectional F1 guard)
    A0_by, unstretched = {}, []
    for s in sheets:
        A0_by[s], changed = _unstretch_sheet(px_by[s], A_init[s], city_xy, city_tree, d_block)
        if changed:
            unstretched.append(s)

    # Precompute virtual border ties ONLY for edges where neither sheet jumped significantly in unstretch
    # (keeps abutting/sparse stitched seams locked without dragging unstretched sheets back onto mosaic bow).
    unstretched_set = set(unstretched)
    virtual_ties: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for a, b in edges:
        if a in A0_by and b in A0_by and a not in unstretched_set and b not in unstretched_set:
            pa, pb = _virtual_seam_ties(A0_by[a], A0_by[b], shapes[a], shapes[b])
            if len(pa):
                virtual_ties[(a, b)] = (pa, pb)

    A_by = _solve_coupled_affine(
        sheets, edges, px_by, A0_by, city_xy, city_tree, shapes, d_block, virtual_ties=virtual_ties,
    )
    warps, stats = _solve_coupled_tps(
        sheets, edges, px_by, A_by, city_xy, city_tree, shapes, d_block,
        lam_bend=lam_bend, virtual_ties=virtual_ties,
    )
    stats["unstretched"] = unstretched
    return CoupledFit(warps=warps, stats=stats)


# ---------------------------------------------------------------- export to data/warp/<series>/<sheet>/

def affine_base_transform(affine: np.ndarray, shape: tuple[int, int]) -> SheetTransform:
    """Four-corner `SheetTransform` representing the exact linear/affine part `[p, 1] @ affine`."""
    h, w = shape
    P = np.array([[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]])
    W = np.c_[P, np.ones(4)] @ affine
    gcps = [GCP(float(p[0]), float(p[1]), float(q[0]), float(q[1]), "auto") for p, q in zip(P, W)]
    return SheetTransform(gcps, config.TPS_SMOOTHING)


def _kept_samples(keep: np.ndarray, step: int = 8) -> np.ndarray:
    """Sample kept pixels (strided interior + full kept boundary) for exact edge-shift measurement."""
    keep_b = np.asarray(keep, dtype=bool)
    if not keep_b.any():
        return np.empty((0, 2), dtype=np.float64)
    ys, xs = np.nonzero(keep_b[::step, ::step])
    parts = [np.c_[xs * float(step), ys * float(step)]] if len(xs) else []
    # Exact 4-neighbour boundary captures every outer corner and diagonal cut to 1-px precision
    pad_k = np.pad(keep_b, 1, constant_values=False)
    eroded = pad_k[:-2, 1:-1] & pad_k[2:, 1:-1] & pad_k[1:-1, :-2] & pad_k[1:-1, 2:]
    by, bx = np.nonzero(keep_b & ~eroded)
    if len(bx) > 200_000:
        stride = max(1, len(bx) // 200_000)
        bx, by = bx[::stride], by[::stride]
    if len(bx):
        parts.append(np.c_[bx.astype(np.float64), by.astype(np.float64)])
    return np.vstack(parts) if parts else np.empty((0, 2), dtype=np.float64)


def sheet_correction(
    warp: SheetWarp, keep: np.ndarray, spacing: float = CORRECTION_SPACING_PX,
) -> tuple[SheetTransform, Correction, int, dict[str, float]]:
    """Build `(base_transform, Correction, pad_px, edge_shift_px)` for `raster_warp.warp_with_correction`.

    `base_transform` holds the exact Stage-1 affine; `Correction` holds only the smooth TPS residual
    `u(p0) = warp.to_page(base.to_world(p0)) - p0` on a `spacing`-px grid covering `[-pad, w-1+pad]`.
    """
    h, w = warp.shape
    if tuple(np.shape(keep)) != (h, w):
        raise ValueError(f"{warp.sheet}: keep shape {np.shape(keep)} != page shape {(h, w)}")
    base = affine_base_transform(warp.affine, warp.shape)
    A_inv = np.linalg.inv(warp.affine[:2, :])

    # Measure how far kept paper lands past the page edge on the affine canvas
    q = _kept_samples(keep)
    if len(q) == 0:
        raise ValueError(f"{warp.sheet}: no kept paper to place")
    p0_kept = (warp.to_world(q) - warp.affine[2, :]) @ A_inv
    if not np.isfinite(p0_kept).all():
        raise ValueError(f"{warp.sheet}: fitted placement is not finite on kept paper")
    shifts = {
        "top": max(0.0, float(-p0_kept[:, 1].min())),
        "bottom": max(0.0, float(p0_kept[:, 1].max() - (h - 1))),
        "left": max(0.0, float(-p0_kept[:, 0].min())),
        "right": max(0.0, float(p0_kept[:, 0].max() - (w - 1))),
    }
    pad = int(math.ceil(max(shifts.values()))) + 2 if max(shifts.values()) > 0.0 else 0

    # Verify positive Jacobian orientation at all 4 corners of every forward TPS cell (bilinear det min is at a corner)
    d_grid = warp.delta.reshape(warp.grid.ny, warp.grid.nx, 2)
    sp_g = warp.grid.spacing
    A_lin = warp.affine[:2, :]
    base_det = float(A_lin[0, 0] * A_lin[1, 1] - A_lin[0, 1] * A_lin[1, 0])
    if abs(base_det) < 1e-12:
        raise ValueError(f"{warp.sheet}: degenerate affine (det {base_det:.3g})")
    dx_d = (d_grid[:, 1:, :] - d_grid[:, :-1, :]) / sp_g
    dy_d = (d_grid[1:, :, :] - d_grid[:-1, :, :]) / sp_g
    min_fwd = min(
        float((((A_lin[0, 0] + dx_r[..., 0]) * (A_lin[1, 1] + dy_c[..., 1])
                - (A_lin[0, 1] + dx_r[..., 1]) * (A_lin[1, 0] + dy_c[..., 0])) / base_det).min())
        for dx_r in (dx_d[:-1], dx_d[1:])
        for dy_c in (dy_d[:, :-1], dy_d[:, 1:])
    )
    if min_fwd <= 0.0:
        raise ValueError(f"{warp.sheet}: forward TPS grid folds over itself (min Jacobian ratio {min_fwd:.3f})")

    origin = np.array([float(-pad), float(-pad)], dtype=np.float64)
    ny = max(2, int(math.ceil((h - 1 + 2 * pad) / spacing)) + 1)
    nx = max(2, int(math.ceil((w - 1 + 2 * pad) / spacing)) + 1)
    xs = origin[0] + np.arange(nx, dtype=np.float64) * spacing
    ys = origin[1] + np.arange(ny, dtype=np.float64) * spacing
    gx, gy = np.meshgrid(xs, ys)
    p0_grid = np.c_[gx.ravel(), gy.ravel()]

    w_grid = p0_grid @ warp.affine[:2, :] + warp.affine[2, :]
    p_inv = warp.to_page(w_grid)
    u = p_inv - p0_grid
    if not np.isfinite(u).all():
        raise ValueError(f"{warp.sheet}: correction grid has non-finite values")
    ft_per_px = 0.5 * (math.hypot(A_lin[0, 0], A_lin[0, 1]) + math.hypot(A_lin[1, 0], A_lin[1, 1]))
    inv_err = float(np.hypot(*(warp.to_world(p_inv) - w_grid).T).max())
    if inv_err > max(1.0, 0.25 * ft_per_px):
        raise ValueError(f"{warp.sheet}: correction inversion did not converge (max error {inv_err:.2f} ft)")

    # Verify positive Jacobian determinant at all 4 corners of every inverse Correction cell (no scan foldover)
    grid = np.stack([u[:, 0].reshape(ny, nx), u[:, 1].reshape(ny, nx)], axis=0).astype(np.float32)
    ux_x = (grid[0, :, 1:] - grid[0, :, :-1]) / spacing
    uy_x = (grid[1, :, 1:] - grid[1, :, :-1]) / spacing
    ux_y = (grid[0, 1:, :] - grid[0, :-1, :]) / spacing
    uy_y = (grid[1, 1:, :] - grid[1, :-1, :]) / spacing
    min_jdet = min(
        float(((1.0 + ax) * (1.0 + by) - bx * ay).min())
        for ax, ay in ((ux_x[:-1], uy_x[:-1]), (ux_x[1:], uy_x[1:]))
        for bx, by in ((ux_y[:, :-1], uy_y[:, :-1]), (ux_y[:, 1:], uy_y[:, 1:]))
    )
    if min_jdet <= 0.0:
        raise ValueError(f"{warp.sheet}: correction grid folds over itself (min Jacobian det {min_jdet:.3f})")

    return base, Correction(grid=grid, spacing=float(spacing), origin=origin), pad, shifts


def _worker_init(level: int) -> None:
    """Configure stderr logging inside a spawned `write_sheet` worker process."""
    logging.basicConfig(level=level, format="%(message)s")


def write_sheet(
    out_dir: Path,
    series: str,
    sheet: str,
    warp: SheetWarp,
    keep: np.ndarray,
    series_stats: dict[str, object],
    *,
    write_rasters: bool = True,
) -> dict[str, object]:
    """Write one sheet's `data/warp/<series>/<sheet>/` folder in the standard per-sheet format."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{series}/{sheet}: {out_dir.name} is not a fresh folder")
    base, corr, pad, shifts = sheet_correction(warp, keep)
    if write_rasters:
        scan = Sheet(series, sheet)
        if tuple(scan.page.shape[:2]) != warp.shape:
            raise ValueError(f"{series}/{sheet}: page shape {scan.page.shape[:2]} != keep shape {warp.shape}")
    raster_warp._require_covers(corr, warp.shape, pad)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_npz(out_dir / "correction.npz", compressed=True, Gc=corr.grid,
             spacing=np.float64(corr.spacing), origin=np.asarray(corr.origin, float), kind=np.str_(KIND))
    sh_stats = (series_stats.get("sheets") or {}).get(sheet, {})
    scores = {
        "chosen": CHOSEN,
        "device": "cpu",
        "grid_spacing_px": float(corr.spacing),
        "pad_px": int(pad),
        "edge_shift_px": {k: round(float(v), 3) for k, v in shifts.items()},
        "sheet": sh_stats,
        "coupled_warp": {k: series_stats[k] for k in (
            "n_sheets", "n_nodes", "d_block_ft", "n_seam_ties", "seam_med_ft", "seam_p90_ft",
            "n_world_ties", "world_med_ft", "world_p90_ft", "unstretched",
        ) if k in series_stats},
    }
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=1, sort_keys=True, allow_nan=False) + "\n")
    if write_rasters:
        raster_warp.warp_with_correction(scan, corr, out_dir, ~keep, base=base, pad=pad)
    (out_dir / "transform.json").write_text(json.dumps(
        {**base.to_json(), "correction": {"file": "correction.npz"}, "placement": KIND},
        allow_nan=False,
    ))
    return {
        "pad_px": int(pad),
        "grid_spacing_px": float(corr.spacing),
        "world_med_ft": sh_stats.get("world_med_ft"),
        "n_world_ties": sh_stats.get("n_world_ties", 0),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def fit_series(series: str, placed: dict[str, Similarity] | None = None,
               streets_root: Path | None = None,
               affines: dict[str, np.ndarray] | None = None) -> tuple[CoupledFit, dict[str, np.ndarray]]:
    """Load crossings, frame cuts, neighbours, and `today.npz` for `series` and run `fit_coupled`."""
    sroot = Path(streets_root) if streets_root is not None else config.DATA_DIR / "streets"
    sim_by = placed if placed is not None else join.load_placement(series)
    if affines is None and placed is None:
        affines = join.load_placement_affines(series) or None
    sheets = sorted(sim_by, key=join.nat)
    edges_raw = join.neighbour_edges(series, sheets)
    edges = [(a, b) for a, b, _, _ in edges_raw if a in sim_by and b in sim_by]
    px_by, width_by, keeps, shapes = {}, {}, {}, {}
    for s in sheets:
        cr = place_data.load_crossings(place_data.crossings_path(sroot, series, s))
        px_by[s] = np.asarray(cr.xy, dtype=np.float64)
        width_by[s] = np.asarray(cr.width_px, dtype=np.float64)
        kp = place_data.frame_cut(series, s)
        keeps[s] = kp
        shapes[s] = (int(kp.shape[0]), int(kp.shape[1]))
    city = place_data.load_city(config.DATA_DIR / "placeref")
    fit = fit_coupled(sheets, edges, px_by, sim_by, shapes, np.asarray(city.xy, dtype=np.float64), affine_by=affines)
    widths_ft = []
    for s in sheets:
        A = fit.warps[s].affine[:2, :]
        ft_per_px = 0.5 * (math.hypot(A[0, 0], A[0, 1]) + math.hypot(A[1, 0], A[1, 1]))
        wp = width_by[s]
        pos = wp[np.isfinite(wp) & (wp > 0)]
        if len(pos):
            widths_ft.append(pos * ft_per_px)
    if widths_ft:
        fit.stats["street_ft"] = round(float(np.median(np.concatenate(widths_ft))), 2)
    return fit, keeps


# ================================================================ Stage `warp-<series>` driver

def _streets_stage(series: str) -> str:
    return f"run `sfzmaps build streets-{series}`"


def require_inputs(series: str, sheets: list[str], streets_root: Path | None = None) -> None:
    """Refuse (ValueError, one line per sheet, naming the stage to run) any missing or stale input."""
    sroot = Path(streets_root) if streets_root is not None else config.DATA_DIR / "streets"
    bad = []
    for sheet in sheets:
        sid = f"{series}/{sheet}"
        page = config.WORK_DIR / series / sheet / "page.png"
        cut = frame_cut_path(series, sheet)
        f = place_data.crossings_path(sroot, series, sheet)
        if not page.is_file():
            bad.append(f"{sid}: no page image ({page}); {_streets_stage(series)} (its upstreams make the page)")
        elif not cut.is_file():
            bad.append(f"{sid}: no frame cut ({cut}); {_streets_stage(series)} (its upstream `frame` cuts the page)")
        elif not (f.is_file() and f.with_suffix(".json").is_file()):
            bad.append(f"{sid}: no street crossings ({f}); {_streets_stage(series)}")
        elif place_data.crossings_meta(f).get("frame_cut_sha256") != sha256(cut):
            bad.append(f"{sid}: its street crossings ({f}) were made from another frame cut than today's ({cut}); "
                       f"{_streets_stage(series)}")
    if bad:
        raise ValueError("\n".join(bad) + "\nnothing placed")


def require_reference() -> Path:
    """Verify `data/placeref/today.npz` exists, refusing by name when missing."""
    root = config.DATA_DIR / "placeref"
    if not (root / place_data.TODAY).is_file():
        raise ValueError(f"{root}: no {place_data.TODAY}; run `sfzmaps build place-reference`; nothing placed")
    return root


def _checked_sheets(series: str, streets_root: Path | None = None) -> list[str]:
    """The series' active-`map_type` sheets, refused by name before anything is read or written."""
    sheets = series_sheets(series)
    if not sheets:
        raise ValueError(f"{series}: no map sheet in inputs/page_kinds.csv (less its duplicate scans); nothing placed")
    require_inputs(series, sheets, streets_root=streets_root)
    for sid in (f"{series}/{s}" for s in sheets):
        place_data.way_up(sid)                                    # MissingWayUp names page_kinds.csv `way_up`
    return sheets


def _json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n")


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _swap_in(new: Path, final: Path) -> None:
    """Atomically replace `final` with `new` via rename, restoring the old folder if the rename fails."""
    old = final.with_name(f".{final.name}.old")
    _remove(old)
    had = final.exists()
    if had:
        final.rename(old)
    try:
        new.rename(final)
    except BaseException:
        if had:
            old.rename(final)
        raise
    _remove(old)


_THREAD_ENV = ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


@contextlib.contextmanager
def _worker_pool(workers: int):
    """Spawn `workers` isolated processes for `write_sheet` (GDAL/rasterio-safe)."""
    env = {
        **{k: "1" for k in _THREAD_ENV},
        "SFZMAPS_DATA_DIR": str(config.DATA_DIR),
        "SFZMAPS_INPUTS_DIR": str(config.INPUTS_DIR),
    }
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_worker_init,
            initargs=(logging.getLogger().getEffectiveLevel(),),
        ) as pool:
            yield pool
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def write_sheets(
    series: str,
    sheets: list[str],
    fit: CoupledFit,
    keeps: dict,
    warp_dir: Path,
    workers: int,
    *,
    write_rasters: bool = True,
) -> dict[str, dict]:
    """Write every sheet's warped folder under `warp_dir`, collecting and naming every failure."""
    out, failed = {}, {}

    def _finish(sheet: str, get) -> None:
        sid = f"{series}/{sheet}"
        try:
            out[sid] = get()
            log.info("%s: pad %d px, world med %s ft (%d ties) in %.1f s",
                     sid, out[sid]["pad_px"], out[sid]["world_med_ft"], out[sid]["n_world_ties"], out[sid]["seconds"])
        except Exception as e:
            failed[sid] = str(e) if str(e).startswith(sid) else f"{sid}: {type(e).__name__}: {e}"
            log.error("%s failed", sid, exc_info=e)

    if workers <= 1 or not write_rasters:
        for s in sheets:
            _finish(s, lambda s=s: (
                write_sheet(warp_dir / s, series, s, fit.warps[s], keeps[s], fit.stats)
                if write_rasters else
                write_sheet(warp_dir / s, series, s, fit.warps[s], keeps[s], fit.stats, write_rasters=False)
            ))
    else:
        with _worker_pool(workers) as pool:
            futures = {
                pool.submit(
                    write_sheet, warp_dir / s, series, s, fit.warps[s], keeps[s], fit.stats,
                ): s
                for s in sheets
            }
            for f in as_completed(futures):
                _finish(futures[f], f.result)
    if failed:
        raise ValueError("\n".join(failed[s] for s in sorted(failed)) + "\nnothing placed")
    return {f"{series}/{s}": out[f"{series}/{s}"] for s in sheets}


def place_series(series: str, out_root: Path = config.DATA_DIR, workers: int | None = None, *,
                 streets_root: Path | None = None, write_rasters: bool = True) -> dict:
    """Stage `warp-<series>`: writes `out_root/warp/<series>/` and `out_root/stitch/<series>/`."""
    seconds: dict[str, float] = {}
    t = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal t
        seconds[name] = round(time.perf_counter() - t, 1)
        log.info("%s: %s in %.1f s", series, name, seconds[name])
        t = time.perf_counter()

    sheets = _checked_sheets(series, streets_root=streets_root)
    require_reference()
    try:
        edges = join.neighbour_edges(series, sheets)
    except join.Stop as e:
        raise ValueError(f"{e}; nothing placed") from None
    if not edges:
        raise ValueError(f"{series}: no neighbour edges in inputs/sheet_neighbours.csv; nothing placed")
    lap("inputs")

    warp_dir = Path(out_root) / "warp" / series
    rec_dir = Path(out_root) / "stitch" / series
    warp_new, rec_new = warp_dir.with_name(f".{series}.new"), rec_dir.with_name(f".{series}.new")
    try:
        _remove(warp_new)
        _remove(rec_new)
        rec_new.mkdir(parents=True)
        try:
            joined = (
                join.join_series(series, out=rec_new / "join", previews=False)
                if streets_root is None else
                join.join_series(series, out=rec_new / "join", previews=False, streets_root=streets_root)
            )
        except join.Stop as e:
            raise ValueError(f"{e}; nothing placed") from None
        in_table = {s for a, b, _, _ in edges for s in (a, b)}
        singletons, _ = join.singleton_sheets(series, sheets, in_table)
        expected = in_table | set(singletons)
        not_joined = {s: r for s, r in (joined.get("not_joined") or {}).items() if s in expected}
        if not_joined:
            lines = [f"{series}/{s}: not joined ({reason})" for s, reason in sorted(not_joined.items())]
            raise ValueError("\n".join(lines) + "\nnothing placed")
        placed = {s: joined["world"][s] for s in sorted(expected, key=join.nat) if s in joined["world"]}
        missing = [s for s in expected if s not in placed]
        if missing:
            lines = [f"{series}/{s}: not placed by join" for s in sorted(missing)]
            raise ValueError("\n".join(lines) + "\nnothing placed")
        lap("join")

        affines = {s: joined["affines"][s] for s in placed if s in (joined.get("affines") or {})} or None
        fit_kw: dict = {"placed": placed}
        if streets_root is not None:
            fit_kw["streets_root"] = streets_root
        if affines is not None:
            fit_kw["affines"] = affines
        fit, keeps = fit_series(series, **fit_kw)
        _json(rec_new / "warp.json", {"series": series, **fit.stats})
        lap("coupled warp")

        placed_sheets = sorted(fit.warps, key=join.nat)
        warp_new.mkdir(parents=True)
        n_workers = workers if workers is not None else min(len(placed_sheets), os.cpu_count() or 1)
        made = write_sheets(series, placed_sheets, fit, keeps, warp_new, n_workers, write_rasters=write_rasters)
        _swap_in(warp_new, warp_dir)
        _swap_in(rec_new, rec_dir)
    except BaseException:
        _remove(warp_new)
        _remove(rec_new)
        raise
    lap("warp rasters")

    return {
        "series": series,
        "sheets": made,
        "stats": fit.stats,
        "not_joined": joined.get("not_joined", {}),
        "warp": str(warp_dir),
        "record": str(rec_dir),
        "seconds": seconds,
    }
