"""Stage `warp-<series>` (`sfzmaps.place.warp`): join sheets, fit coupled crossing-TPS warps, and write rasters.

1. Validate every active-`map_type` sheet's inputs (page image, frame cut, street crossings,
   `way_up`, `data/placeref/today.npz`, and `inputs/sheet_neighbours.csv`).
2. Run `sfzmaps.place.join.join_series` (previews off) for citywide rigid placements.
3. Fit coupled per-sheet warps on street crossings (`fit_series` -> `fit_coupled`, CPU, ~1-3 s):
   - Global bidirectional affine + seam verification (`_verify_and_unstretch_series`) to fix
     anisotropic scan stretch and 1–3 block periodic-grid local optima before local refinement.
   - Joint Huber-IRLS affine across all sheets (`_solve_coupled_affine`, match radius < `0.48 * d_block`).
   - One sparse discrete thin-plate spline solve (`_solve_coupled_tps`, exact discrete bending energy
     with Tukey-weighted world ties and strongly weighted seam ties).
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
from scipy.ndimage import gaussian_filter, maximum_filter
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


# ---------------------------------------------------------------- stages 0-2: unstretch, affine, TPS

def _apply_affine(px: np.ndarray, A: np.ndarray) -> np.ndarray:
    return px @ A[:2, :] + A[2, :]


def _fit_affine_3x2(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=None)[0]


def _affine_valid(A: np.ndarray, A0: np.ndarray) -> bool:
    """Reject non-finite, degenerate, reflected, rotated (>25 deg), sheared, or extreme-scale affines."""
    if not (np.isfinite(A).all() and np.isfinite(A0).all()):
        return False
    L, L0 = A[:2, :], A0[:2, :]
    det, det0 = float(L[0, 0] * L[1, 1] - L[0, 1] * L[1, 0]), float(L0[0, 0] * L0[1, 1] - L0[0, 1] * L0[1, 0])
    if abs(det) < 1e-12 or abs(det0) < 1e-12 or (det * det0) < 0.0:
        return False
    u, sv, vt = np.linalg.svd(L)
    u0, sv0, vt0 = np.linalg.svd(L0)
    if sv.min() <= 0.0 or sv0.min() <= 0.0:
        return False
    if (sv.max() / sv.min()) > 1.25:
        return False
    if abs(math.log(float(sv.mean()) / float(sv0.mean()))) > 0.28:
        return False
    # Polar rotation angle relative to A0 (handles reflection-preserving sign via det > 0 product)
    R, R0 = u @ vt, u0 @ vt0
    cos_dth = 0.5 * float(np.trace(R.T @ R0))
    return cos_dth >= math.cos(math.radians(25.0))


def _affine_corner_dist(A1: np.ndarray, A2: np.ndarray, shape: tuple[int, int]) -> float:
    """Max world displacement (ft) across the 4 page corners between two affines."""
    h, w = shape
    corners = np.array([[0.0, 0.0], [w - 1.0, 0.0], [0.0, h - 1.0], [w - 1.0, h - 1.0]])
    return float(np.hypot(*(_apply_affine(corners, A1) - _apply_affine(corners, A2)).T).max())


def _points_in_keep(pts_w: np.ndarray, A: np.ndarray, shape: tuple[int, int], keep: np.ndarray | None) -> np.ndarray:
    """Boolean mask of world points `pts_w` whose inverse-affine projection lands inside the sheet frame."""
    if len(pts_w) == 0 or not np.isfinite(A).all():
        return np.zeros(len(pts_w), dtype=bool)
    L = A[:2, :]
    if abs(float(L[0, 0] * L[1, 1] - L[0, 1] * L[1, 0])) < 1e-12:
        return np.zeros(len(pts_w), dtype=bool)
    try:
        A_inv = np.linalg.inv(L)
    except np.linalg.LinAlgError:
        return np.zeros(len(pts_w), dtype=bool)
    px = (pts_w - A[2, :]) @ A_inv
    h, w = shape
    fin = np.isfinite(px).all(axis=1)
    ok = fin & (px[:, 0] >= -0.5) & (px[:, 0] < w - 0.5) & (px[:, 1] >= -0.5) & (px[:, 1] < h - 0.5)
    if keep is None:
        return ok
    m = np.zeros(len(pts_w), dtype=bool)
    if ok.any():
        ix = np.clip(np.rint(px[ok, 0]).astype(np.intp), 0, w - 1)
        iy = np.clip(np.rint(px[ok, 1]).astype(np.intp), 0, h - 1)
        m[ok] = keep[iy, ix]
    return m


def _refine_affine_icp(
    px: np.ndarray, A_init: np.ndarray, A_ref: np.ndarray,
    city_xy: np.ndarray, city_tree: cKDTree, d_block: float,
) -> np.ndarray:
    """Coarse-to-fine 6-DOF affine ICP against `city_tree`, guarded by `_affine_valid`."""
    A = A_init.copy()
    for mult in (0.90, 0.50, 0.28, 0.16):
        p = _apply_affine(px, A)
        d, idx = city_tree.query(p)
        m = d < (mult * d_block)
        if int(m.sum()) < 15:
            break
        An = _fit_affine_3x2(px[m], city_xy[idx[m]])
        if not _affine_valid(An, A_ref):
            break
        A = An
    return A


def _bidir_world_cost(
    p_w: np.ndarray, A: np.ndarray, shape: tuple[int, int], keep: np.ndarray | None,
    city_xy: np.ndarray, city_tree: cKDTree, d_block: float,
) -> tuple[float, float]:
    """Bidirectional truncated chamfer cost (ft) between sheet crossings and world crossings inside `keep`."""
    cap = 0.92 * d_block
    if len(p_w) == 0:
        return cap, 0.0
    d_fwd = city_tree.query(p_w)[0]
    fwd_cost = float(np.minimum(d_fwd, cap).mean())
    fwd_hit = float((d_fwd < 0.21 * d_block).mean())

    pad = 0.55 * d_block
    in_bb = (
        (city_xy[:, 0] >= p_w[:, 0].min() - pad) & (city_xy[:, 0] <= p_w[:, 0].max() + pad)
        & (city_xy[:, 1] >= p_w[:, 1].min() - pad) & (city_xy[:, 1] <= p_w[:, 1].max() + pad)
    )
    w_sub = city_xy[in_bb]
    if len(w_sub) < 10:
        return fwd_cost, fwd_hit
    w_in = w_sub[_points_in_keep(w_sub, A, shape, keep)]
    if len(w_in) < 10:
        return fwd_cost, fwd_hit
    d_rev = cKDTree(p_w).query(w_in)[0]
    rev_cost = float(np.minimum(d_rev, cap).mean())
    return 0.5 * (fwd_cost + rev_cost), fwd_hit


def _bidir_seam_cost(
    p_s: np.ndarray, A_s: np.ndarray, shape_s: tuple[int, int], keep_s: np.ndarray | None,
    nb_states: list[tuple[np.ndarray, np.ndarray, tuple[int, int], np.ndarray | None, cKDTree, bool]],
    cap: float,
) -> float:
    """Mean bidirectional truncated chamfer cost (ft) over neighbour sheets.

    Only edges that had overlapping crossings initially (`expect_overlap=True`) incur `cap`
    when overlap drops below 4 crossings, so cleanly abutting sheets are not pushed on top of neighbours.
    """
    if not nb_states or len(p_s) == 0:
        return 0.0
    ts = cKDTree(p_s)
    costs = []
    for p_u, A_u, shape_u, keep_u, tree_u, expect_overlap in nb_states:
        if len(p_u) == 0:
            continue
        m_s = _points_in_keep(p_s, A_u, shape_u, keep_u)
        m_u = _points_in_keep(p_u, A_s, shape_s, keep_s)
        if int(m_s.sum()) + int(m_u.sum()) < 4:
            costs.append(cap if expect_overlap else 0.0)
            continue
        parts = []
        if int(m_s.sum()) >= 2:
            parts.append(float(np.minimum(tree_u.query(p_s[m_s])[0], cap).mean()))
        if int(m_u.sum()) >= 2:
            parts.append(float(np.minimum(ts.query(p_u[m_u])[0], cap).mean()))
        costs.append(float(np.mean(parts)))
    return float(np.mean(costs)) if costs else 0.0


def _propose_dense_candidates(
    px: np.ndarray, A_sim: np.ndarray, shape: tuple[int, int],
    city_xy: np.ndarray, city_tree: cKDTree, d_block: float,
) -> list[np.ndarray]:
    """Propose distinct affine-ICP candidates around `A_sim` via multi-scale anisotropic FFT."""
    c_px = px.mean(axis=0)
    w0 = _apply_affine(px, A_sim)
    max_shift = 12.0 * d_block
    bin_ft = d_block / 5.5
    span = w0.max(axis=0) - w0.min(axis=0)
    pad_xy = 0.08 * span + max_shift + 1.5 * d_block
    lo, hi = w0.min(axis=0) - pad_xy, w0.max(axis=0) + pad_xy
    in_b = (
        (city_xy[:, 0] >= lo[0]) & (city_xy[:, 0] <= hi[0])
        & (city_xy[:, 1] >= lo[1]) & (city_xy[:, 1] <= hi[1])
    )
    cl = city_xy[in_b]

    # Always include the unrefined and affine-ICP-refined initial similarity
    cands: list[np.ndarray] = [A_sim]
    A_base_icp = _refine_affine_icp(px, A_sim, A_sim, city_xy, city_tree, d_block)
    cands.append(A_base_icp)

    if len(cl) < 20:
        return cands

    nx = int(math.ceil((hi[0] - lo[0]) / bin_ft)) + 1
    ny = int(math.ceil((hi[1] - lo[1]) / bin_ft)) + 1
    rmax = int(math.ceil(max_shift / bin_ft))
    fny, fnx = sfft.next_fast_len(ny + rmax), sfft.next_fast_len(nx + rmax)
    if fny * fnx > 16_000_000:
        return cands

    grid = np.zeros((ny, nx), dtype=np.float32)
    grid[np.clip(((cl[:, 1] - lo[1]) / bin_ft).astype(int), 0, ny - 1),
         np.clip(((cl[:, 0] - lo[0]) / bin_ft).astype(int), 0, nx - 1)] = 1.0
    chamf = gaussian_filter(grid, sigma=1.1)
    Fc = sfft.rfft2(chamf, (fny, fnx))
    sy_i, sx_i = np.arange(-rmax, rmax + 1), np.arange(-rmax, rmax + 1)

    wc0 = c_px @ A_sim[:2, :] + A_sim[2, :]
    raw: list[tuple[float, float, np.ndarray]] = []
    for ax in (0.96, 1.00, 1.04):
        for ay in (0.96, 1.00, 1.04):
            A_try = A_sim.copy()
            A_try[:2, :] = np.diag([ax, ay]) @ A_sim[:2, :]
            A_try[2, :] = wc0 - c_px @ A_try[:2, :]
            ws = _apply_affine(px, A_try)
            q = np.zeros((ny, nx), dtype=np.float32)
            q[np.clip(((ws[:, 1] - lo[1]) / bin_ft).astype(int), 0, ny - 1),
              np.clip(((ws[:, 0] - lo[0]) / bin_ft).astype(int), 0, nx - 1)] = 1.0
            cc = sfft.irfft2(Fc * np.conj(sfft.rfft2(q, (fny, fnx))), (fny, fnx))
            sub = cc[np.ix_(sy_i % fny, sx_i % fnx)]
            mx = maximum_filter(sub, size=5)
            pks = np.argwhere((sub == mx) & (sub > 0.0))
            if len(pks):
                vals = sub[pks[:, 0], pks[:, 1]]
                for ti in np.argsort(vals)[::-1][:6]:
                    iy, ix = pks[ti]
                    dx, dy = float(sx_i[ix] * bin_ft), float(sy_i[iy] * bin_ft)
                    A_sh = A_try.copy()
                    A_sh[2, :] += np.array([dx, dy])
                    raw.append((float(vals[ti]), math.hypot(dx, dy), A_sh))
                # Also retain top local peaks within 3 * d_block so far-field aliases cannot crowd out local unstretch
                near_r = 3.0 * d_block
                near_d = np.hypot(sx_i[pks[:, 1]] * bin_ft, sy_i[pks[:, 0]] * bin_ft)
                near_idx = np.flatnonzero(near_d <= near_r)
                if len(near_idx):
                    for ti in near_idx[np.argsort(vals[near_idx])[::-1][:2]]:
                        iy, ix = pks[ti]
                        dx, dy = float(sx_i[ix] * bin_ft), float(sy_i[iy] * bin_ft)
                        A_sh = A_try.copy()
                        A_sh[2, :] += np.array([dx, dy])
                        raw.append((float(vals[ti]), math.hypot(dx, dy), A_sh))

    raw.sort(key=lambda x: x[0], reverse=True)
    init_seen: list[np.ndarray] = []
    pre_sep = 0.75 * d_block
    post_sep = 0.25 * d_block
    # Deduplicate in full affine space (max 4-corner displacement) so stretched candidates at the same center survive
    near_raw = [x for x in raw if x[1] <= 3.0 * d_block]
    for pool, limit in ((near_raw, 4), (raw, 16)):
        added = 0
        for _, _, A_try in pool:
            if any(_affine_corner_dist(A_try, prev, shape) < pre_sep for prev in init_seen):
                continue
            init_seen.append(A_try)
            added += 1
            A_ref = _refine_affine_icp(px, A_try, A_sim, city_xy, city_tree, d_block)
            if all(_affine_corner_dist(A_ref, prev, shape) >= post_sep for prev in cands):
                cands.append(A_ref)
            if added >= limit:
                break
    return cands


def _propose_sparse_candidates(
    px: np.ndarray, A_sim: np.ndarray, shape: tuple[int, int],
    city_xy: np.ndarray, nb_pts: list[np.ndarray], d_block: float,
    extra: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """Propose translation-refined candidates for sparse sheets (`20 <= n < 80`) using world + neighbour crossings."""
    cands: list[np.ndarray] = [A_sim]
    ref_all = np.vstack([city_xy, *nb_pts]) if nb_pts else city_xy
    ref_tree = cKDTree(ref_all)

    def _refine_trans(A_init: np.ndarray) -> np.ndarray:
        A = A_init.copy()
        for mult in (0.90, 0.50, 0.28):
            p = _apply_affine(px, A)
            d, idx = ref_tree.query(p)
            m = d < (mult * d_block)
            if int(m.sum()) < 10:
                break
            A[2, :] += np.median(ref_all[idx[m]] - p[m], axis=0)
        return A

    # Always include the direct local translation refinement of A_sim and any carry-forward sweep-1 solution
    cands.append(_refine_trans(A_sim))
    for A_ex in (extra or ()):
        if all(_affine_corner_dist(A_ex, prev, shape) >= 0.05 * d_block for prev in cands):
            cands.append(A_ex.copy())

    step = 1.5 * d_block
    post_sep = 0.25 * d_block
    for ix in range(-4, 5):
        for iy in range(-4, 5):
            if ix == 0 and iy == 0:
                continue
            A_init = A_sim.copy()
            A_init[2, :] += np.array([ix * step, iy * step], dtype=np.float64)
            A = _refine_trans(A_init)
            if all(_affine_corner_dist(A, prev, shape) >= post_sep for prev in cands):
                cands.append(A)
    return cands


def _verify_and_unstretch_series(
    sheets: list[str],
    edges: list[tuple[str, str]],
    px_by: dict[str, np.ndarray],
    sim_by: dict[str, Similarity],
    shapes: dict[str, tuple[int, int]],
    keeps: dict[str, np.ndarray] | None,
    city_xy: np.ndarray,
    city_tree: cKDTree,
    d_block: float,
) -> tuple[dict[str, np.ndarray], list[str]]:
    """Stage 0: global bidirectional affine + neighbour-seam verification for every sheet in `sheets`."""
    cap = 0.92 * d_block
    A_sim_by = {s: _sim_to_affine(sim_by[s], shapes[s]) for s in sheets}
    A_cur = {s: A_sim_by[s].copy() for s in sheets}
    adj: dict[str, list[str]] = {s: [] for s in sheets}
    for a, b in edges:
        if a in adj and b in adj:
            adj[a].append(b)
            adj[b].append(a)

    # Pass 1: propose dense candidates and pick initial world-optimal affines so neighbours are anchored
    dense_cands: dict[str, list[np.ndarray]] = {}
    world_scores: dict[str, list[tuple[float, float]]] = {}
    for s in sheets:
        px = px_by[s]
        if len(px) < 80:
            continue
        keep_s = keeps.get(s) if keeps is not None else None
        cs = _propose_dense_candidates(px, A_sim_by[s], shapes[s], city_xy, city_tree, d_block)
        sc = [_bidir_world_cost(_apply_affine(px, A), A, shapes[s], keep_s, city_xy, city_tree, d_block) for A in cs]
        dense_cands[s] = cs
        world_scores[s] = sc
        base_wc = min(sc[0][0], sc[1][0])
        best_i = min(range(len(cs)), key=lambda i: sc[i][0])
        if sc[best_i][0] < base_wc - 0.015 * d_block and sc[best_i][1] >= 0.35:
            A_cur[s] = cs[best_i].copy()
        elif sc[1][0] < sc[0][0] - 0.01 * d_block:
            A_cur[s] = cs[1].copy()

    # Record which edges genuinely overlap (vs cleanly abutting sheets cut down a border street)
    p_init = {s: _apply_affine(px_by[s], A_cur[s]) if len(px_by[s]) else np.empty((0, 2)) for s in sheets}
    overlap_edges: set[tuple[str, str]] = set()
    for a, b in edges:
        if a not in p_init or b not in p_init:
            continue
        ka = keeps.get(a) if keeps is not None else None
        kb = keeps.get(b) if keeps is not None else None
        ma = _points_in_keep(p_init[a], A_cur[b], shapes[b], kb)
        mb = _points_in_keep(p_init[b], A_cur[a], shapes[a], ka)
        if int(ma.sum()) + int(mb.sum()) >= 4:
            overlap_edges.add((a, b))
            overlap_edges.add((b, a))

    # Pass 2: joint world + bidirectional neighbour-seam selection (2 simultaneous Jacobi sweeps for order invariance)
    for _ in range(2):
        p_cur = {s: _apply_affine(px_by[s], A_cur[s]) if len(px_by[s]) else np.empty((0, 2)) for s in sheets}
        trees = {s: cKDTree(p_cur[s]) if len(p_cur[s]) else None for s in sheets}
        A_next = {s: A_cur[s].copy() for s in sheets}
        for s in sheets:
            px = px_by[s]
            if len(px) < 20:
                continue
            keep_s = keeps.get(s) if keeps is not None else None
            nb_states = [
                (p_cur[u], A_cur[u], shapes[u], keeps.get(u) if keeps is not None else None, trees[u], (s, u) in overlap_edges)
                for u in adj[s] if trees[u] is not None
            ]
            if s in dense_cands:
                cs = dense_cands[s]
                w_sc = world_scores[s]
                w_seam = 0.5
            else:
                cs = _propose_sparse_candidates(
                    px, A_sim_by[s], shapes[s], city_xy, [nb[0] for nb in nb_states], d_block, extra=[A_cur[s]],
                )
                w_sc = [_bidir_world_cost(_apply_affine(px, A), A, shapes[s], keep_s, city_xy, city_tree, d_block) for A in cs]
                w_seam = 1.0

            totals = []
            for A, (wc, _) in zip(cs, w_sc):
                p_c = _apply_affine(px, A)
                sc_s = _bidir_seam_cost(p_c, A, shapes[s], keep_s, nb_states, cap)
                totals.append(wc + w_seam * sc_s)

            # Compare multi-block jumps against the best local unstretch within 0.95 * d_block of A_sim
            c_px = px.mean(axis=0)
            cen0 = c_px @ A_sim_by[s][:2, :] + A_sim_by[s][2, :]
            shifts = [
                math.hypot(float((c_px @ A[:2, :] + A[2, :])[0] - cen0[0]),
                           float((c_px @ A[:2, :] + A[2, :])[1] - cen0[1]))
                for A in cs
            ]
            local_idxs = [i for i, sh_ft in enumerate(shifts) if sh_ft <= 0.95 * d_block]
            local_best_i = min(local_idxs, key=lambda i: totals[i]) if local_idxs else 0
            if local_best_i != 0 and totals[local_best_i] >= totals[0] - 0.01 * d_block:
                local_best_i = 0

            # Preserve the Pass-1 world-hit floor on far jumps for dense sheets
            min_hit = min(0.35, w_sc[local_best_i][1]) if s in dense_cands else 0.0
            eligible = [
                i for i in range(len(cs))
                if (i in local_idxs) or (w_sc[i][1] >= min_hit)
            ]
            best_i = min(eligible, key=lambda i: totals[i]) if eligible else local_best_i
            if best_i in local_idxs:
                chosen_i = local_best_i
            else:
                chosen_i = best_i if (totals[best_i] < totals[local_best_i] - 0.025 * d_block) else local_best_i
            A_next[s] = cs[chosen_i].copy()
        A_cur = A_next

    unstretched = []
    for s in sheets:
        px = px_by[s]
        if len(px) == 0:
            continue
        disp = np.hypot(*(_apply_affine(px, A_cur[s]) - _apply_affine(px, A_sim_by[s])).T)
        if float(np.median(disp)) > 0.04 * d_block:
            unstretched.append(s)
    return A_cur, unstretched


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
                if len(ia) == 0:
                    continue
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
                if len(ia) == 0:
                    continue
                wt = seam_weight * _huber(np.hypot(*(cur_w[a][ia] - cur_w[b][ib]).T), huber_seam)
                D_ab = Phi_c[a][ia] - Phi_c[b][ib]
                H = H + (D_ab.T @ sparse.diags(wt) @ D_ab).tocsc()
                rhs += D_ab.T @ (wt[:, None] * (aff_w[b][ib] - aff_w[a][ia]))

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
    keeps: dict[str, np.ndarray] | None = None,
) -> CoupledFit:
    """Fit coupled crossing-TPS warps for all `sheets` starting from rigid similarities `sim_by`."""
    if not sheets:
        raise ValueError("fit_coupled requires at least one sheet")
    city_xy = np.asarray(city_xy, dtype=np.float64).reshape(-1, 2)
    if len(city_xy) < 10:
        raise ValueError("fit_coupled requires at least 10 reference crossings")
    city_tree = cKDTree(city_xy)
    d_block = max(float(np.median(city_tree.query(city_xy, k=2)[0][:, 1])), 1.0)

    A0_by, unstretched = _verify_and_unstretch_series(
        sheets, edges, px_by, sim_by, shapes, keeps, city_xy, city_tree, d_block,
    )

    A_by = _solve_coupled_affine(sheets, edges, px_by, A0_by, city_xy, city_tree, shapes, d_block)
    warps, stats = _solve_coupled_tps(
        sheets, edges, px_by, A_by, city_xy, city_tree, shapes, d_block, lam_bend=lam_bend,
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
               streets_root: Path | None = None) -> tuple[CoupledFit, dict[str, np.ndarray]]:
    """Load crossings, frame cuts, neighbours, and `today.npz` for `series` and run `fit_coupled`."""
    sroot = Path(streets_root) if streets_root is not None else config.DATA_DIR / "streets"
    sim_by = placed if placed is not None else join.load_placement(series)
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
    fit = fit_coupled(sheets, edges, px_by, sim_by, shapes, np.asarray(city.xy, dtype=np.float64), keeps=keeps)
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

        fit, keeps = (
            fit_series(series, placed=placed)
            if streets_root is None else
            fit_series(series, placed=placed, streets_root=streets_root)
        )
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
