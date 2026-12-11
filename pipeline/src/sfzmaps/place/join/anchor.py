"""Automatic coarse global anchoring of scanned sheets against `data/placeref/today.npz`.

Provides a zero-control-point coarse prior for Steps 1-2 of `sfzmaps.place.join`:
1. Measures the reference street network's median crossing spacing `d_block` and empirical null hit rate `p0`
   directly from `today.npz`, and precomputes a smooth Gaussian Chamfer field on a single 2-D FFT grid (EPSG:2227 ft,
   y flipped downward to match north-up image coordinates).  Every modern crossing has peak height 1.0 regardless of
   street density, preventing dense Downtown blobs or open-water denominator inflation from outscoring true placements.
2. Anchors one high-confidence seed sheet (initial scale measured from `d_block / median_sheet_crossing_spacing`),
   then propagates outward along `inputs/sheet_neighbours.csv` edges using batched multi-core FFTs, neighbour-frame
   compass half-planes, cropped search ROIs, and similarity ICP accepted by the 2-component Gaussian-vs-uniform
   generalized log-likelihood ratio (GLRT) against the measured city null `p0`.
3. Converts anchored pairs into working-grid translation priors `(t_prior, rad_wpx)` that window Step 2's
   print-to-print match maps to ~1-2 city blocks so periodic street-grid aliases and open-water seams cannot hijack
   the coarse join.  Steps 3-4 remain strictly print-to-print so historic street positions are preserved faithfully.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import fft as sfft, ndimage
from scipy.spatial import cKDTree

from sfzmaps import config
from sfzmaps.place import crossings, placeref

from . import fourier as join
from . import sheets as run_year

SIDE_VEC = {
    "E": np.array([1.0, 0.0], dtype=np.float64),
    "W": np.array([-1.0, 0.0], dtype=np.float64),
    "S": np.array([0.0, 1.0], dtype=np.float64),
    "N": np.array([0.0, -1.0], dtype=np.float64),
}


@dataclass(frozen=True)
class SheetAnchor:
    """Coarse global similarity placing a sheet's north-up page pixels into y-down `today.npz` feet."""
    M: np.ndarray          # 3x3 similarity (north-up page px -> y-down EPSG:2227 ft)
    scale: float           # ft / page_px
    angle_rad: float       # clockwise rotation in image coords (matches `fourier.rot`)
    centre_ft: np.ndarray  # (2,) sheet centre in y-down ft
    med_ft: float          # median nearest-crossing distance to today.npz (ft)
    hit80: float           # share of crossings within `index.r_in` of today.npz
    n_in: int              # count of crossings within `index.r_in` of today.npz
    inlier_med_ft: float = 0.0  # median distance among crossings within `index.r_in` (ft)
    llr: float = 0.0            # 2-component Gaussian-vs-uniform GLRT evidence (nats)
    span_ft: float = 0.0        # sheet crossing/frame span in feet (for ICP angular uncertainty)


class CityIndex:
    """Precomputed Chamfer FFT + KD-tree index over `today.npz` street crossings (y-down feet).

    All spatial scales (`d_block`, `r_in`, `bin_ft`, `sigma_ft`, `pad_ft`, `headroom`) and the background null hit
    probability `p0` are measured directly from `t_xy`.
    """

    def __init__(self, t_xy: np.ndarray, bin_ft: float | None = None, sigma_ft: float | None = None):
        self.t_xy = np.asarray(t_xy, dtype=np.float64).reshape(-1, 2)
        if len(self.t_xy) < 10:
            raise ValueError("CityIndex requires at least 10 reference crossings")
        self.tree = cKDTree(self.t_xy)
        nn = self.tree.query(self.t_xy, k=2)[0][:, 1]
        self.d_block = max(float(np.median(nn)), 1.0)
        self.r_in = self.d_block / 3.0
        self.bin_ft = float(bin_ft) if bin_ft is not None else self.r_in
        self.sigma_ft = float(sigma_ft) if sigma_ft is not None else self.r_in
        pad_ft = 2.0 * self.d_block
        self.t_min = self.t_xy.min(axis=0) - pad_ft
        self.t_max = self.t_xy.max(axis=0) + pad_ft
        self.h_t = int(math.ceil((self.t_max[1] - self.t_min[1]) / self.bin_ft))
        self.w_t = int(math.ceil((self.t_max[0] - self.t_min[0]) / self.bin_ft))
        headroom = max(int(math.ceil(0.75 * max(self.h_t, self.w_t))), 16)
        self.ny = int(sfft.next_fast_len(self.h_t + headroom, real=True))
        self.nx = int(sfft.next_fast_len(self.w_t + headroom, real=True))
        self.wrap_y = self.ny - self.h_t
        self.wrap_x = self.nx - self.w_t

        seed = np.ones((self.h_t, self.w_t), dtype=np.uint8)
        ti = np.round((self.t_xy - self.t_min) / self.bin_ft).astype(int)
        ti[:, 0] = np.clip(ti[:, 0], 0, self.w_t - 1)
        ti[:, 1] = np.clip(ti[:, 1], 0, self.h_t - 1)
        seed[ti[:, 1], ti[:, 0]] = 0
        dist_ft = cv2.distanceTransform(seed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * self.bin_ft
        t_chamf = np.exp(-0.5 * (dist_ft / self.sigma_ft) ** 2).astype(np.float32)
        self.ft = np.conj(sfft.rfft2(t_chamf, (self.ny, self.nx), workers=-1))

        # Measure empirical null hit rate `p0` deterministically on 2x2 sub-cell samples inside the occupied street
        # network (`dist_ft <= d_block`), used by the GLRT anchor acceptance test.
        oy, ox = np.nonzero(dist_ft <= self.d_block)
        if len(oy):
            offs = np.array([[-0.25, -0.25], [0.25, -0.25], [-0.25, 0.25], [0.25, 0.25]]) * self.bin_ft
            base_xy = self.t_min + np.column_stack([ox, oy]) * self.bin_ft
            sub_xy = (base_xy[:, None, :] + offs[None, :, :]).reshape(-1, 2)
            p0 = float((self.tree.query(sub_xy)[0] < self.r_in).mean())
        else:
            p0 = math.pi * (self.r_in / self.d_block) ** 2
        self.p0 = float(np.clip(p0, 1e-4, 0.5))

        yy, xx = np.mgrid[0:self.ny, 0:self.nx]
        self.sx_grid = np.where(xx < self.wrap_x, xx, xx - self.nx).astype(np.float32)
        self.sy_grid = np.where(yy < self.wrap_y, yy, yy - self.ny).astype(np.float32)

    @classmethod
    def from_points(cls, xy_north_up_ft: np.ndarray, **kwargs) -> CityIndex:
        """Build a `CityIndex` from EPSG:2227 `(Easting, Northing)` coordinates (y up -> flipped y down)."""
        pts = np.asarray(xy_north_up_ft, dtype=np.float64).reshape(-1, 2).copy()
        pts[:, 1] = -pts[:, 1]
        return cls(pts, **kwargs)


def load_city_index(path: Path | None = None) -> CityIndex | None:
    """Load `data/placeref/today.npz` (or `path`) into a `CityIndex`, returning `None` if absent or too sparse."""
    p = Path(path) if path is not None else (config.DATA_DIR / "placeref" / placeref.TODAY)
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as z:
        xy = np.asarray(z["xy"], dtype=np.float64).reshape(-1, 2)
    if len(xy) < 10:
        return None
    return CityIndex.from_points(xy)


def fit_similarity(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Closed-form Procrustes 2-D similarity `dst ≈ s * (src @ R.T) + t` with `det(R) = +1`."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) == 0 or len(src) != len(dst):
        raise ValueError("fit_similarity requires non-empty equal-length point arrays")
    ms = src.mean(axis=0)
    md = dst.mean(axis=0)
    cs = src - ms
    cd = dst - md
    u, _, vt = np.linalg.svd(cs.T @ cd)
    R = vt.T @ u.T
    if np.linalg.det(R) < 0:
        vt[-1, :] *= -1.0
        R = vt.T @ u.T
    denom = float(np.sum(cs * cs))
    s = float(np.sum(cd * (cs @ R.T)) / max(denom, 1e-12))
    s = max(s, 1e-9)
    return s, R, md - s * (R @ ms)


def _glrt_evidence(d: np.ndarray, r_in: float, p0: float, d_block: float) -> tuple[float, float, int, float]:
    """2-component Gaussian-inlier vs uniform-city-null generalized log-likelihood ratio (nats).

    Combines:
      1. Binomial / Sanov LLR of observing `n_in` hits within `r_in` out of `N` crossings vs empirical null `p0`.
      2. 2-D Gaussian vs uniform-on-disc(`pi * r_in^2`) spatial concentration LLR over the inliers.
    Returns `(llr, hit_rate, n_in, inlier_med_ft)`.
    """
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
    llr_bin = n_in * math.log(hit / p0)
    if n_in < n_tot:
        llr_bin += (n_tot - n_in) * math.log((1.0 - hit) / (1.0 - p0))
    # DOF-adjusted 2-D Gaussian variance on inliers (4 similarity DOFs fitted; floored at 0.05 * d_block).
    # Uniform-on-disc(r_in) has E[d^2] = r_in^2 / 2.
    dof = max(2 * n_in - 4, 2)
    sig2 = max(float(np.sum(d_in * d_in)) / dof, (0.05 * d_block) ** 2)
    spatial_per = max(0.0, math.log((r_in * r_in) / (2.0 * sig2)) - 1.0)
    return llr_bin + n_in * spatial_per, hit, n_in, in_med


def _top_peaks_sub(arr: np.ndarray, ys: np.ndarray | None, xs: np.ndarray | None,
                   ny: int, nx: int, k: int, min_sep: int, mask_window: np.ndarray | None = None):
    """Extract top-`k` separated true 3x3 local maxima on `arr`.

    When `mask_window` or a cropped ROI (`ys`/`xs`) is active, detects 3x3 local maxima on the **unmasked** `arr`
    first so cut rim shoulders cannot impersonate peaks and waste ICP slots.  On a full unmasked wrap-around FFT
    grid, iterative `argmax` + suppression is already guaranteed to pick true local maxima with zero filter cost.
    """
    h, w = arr.shape
    if mask_window is not None or ys is not None:
        mode = "wrap" if ys is None else "nearest"
        mx = ndimage.maximum_filter(arr, size=3, mode=mode)
        cond = (arr == mx) & (arr > 0.0)
        if mask_window is not None:
            cond &= mask_window
        if ys is not None and h > 2 and w > 2:
            cond[0, :] = False
            cond[-1, :] = False
            cond[:, 0] = False
            cond[:, -1] = False
        work = np.where(cond, arr, 0.0)
    else:
        work = arr.copy()
    peaks = []
    for _ in range(k):
        flat_idx = int(np.argmax(work))
        v = float(work.flat[flat_idx])
        if v <= 0.0:
            break
        iy, ix = divmod(flat_idx, w)
        gy = int(ys[iy]) if ys is not None else iy
        gx = int(xs[ix]) if xs is not None else ix
        peaks.append((v, gy, gx))
        if ys is None:
            dy = (np.arange(iy - min_sep, iy + min_sep + 1) % h)
            dx = (np.arange(ix - min_sep, ix + min_sep + 1) % w)
            work[np.ix_(dy, dx)] = 0.0
        else:
            work[max(0, iy - min_sep):min(h, iy + min_sep + 1),
                 max(0, ix - min_sep):min(w, ix + min_sep + 1)] = 0.0
    return peaks


def icp_refine(index: CityIndex, cr: np.ndarray, s: float, R: np.ndarray, t: np.ndarray):
    """Coarse-to-fine iterative similarity ICP refining `(s, R, t)` against `index.tree`."""
    s_init = s
    d_blk = index.d_block
    for cut in (1.5 * d_blk, 0.75 * d_blk, 0.4 * d_blk, 0.25 * d_blk):
        q = cr @ (s * R.T) + t
        d, idx = index.tree.query(q)
        m = d < cut
        if int(m.sum()) < 12:
            break
        s_new, R_new, t_new = fit_similarity(cr[m], index.t_xy[idx[m]])
        if abs(math.log(s_new / s)) <= 0.20 and abs(math.log(s_new / s_init)) <= 0.35:
            s, R, t = s_new, R_new, t_new
    q = cr @ (s * R.T) + t
    d, _ = index.tree.query(q)
    llr, hit, n_in, in_med = _glrt_evidence(d, index.r_in, index.p0, index.d_block)
    return s, R, t, float(np.median(d)), hit, n_in, in_med, llr


def search_sheet(
    index: CityIndex,
    cr: np.ndarray,
    c0: np.ndarray,
    s_center: float,
    ang_center_deg: float,
    scale_mults,
    ang_offsets_deg,
    compat_fn=None,
    roi_ft: tuple[float, float, float, float] | None = None,
    max_icp: int = 24,
    span_px: float = 0.0,
) -> list[tuple[float, SheetAnchor, float]]:
    """Batched multi-core FFT search of `(scale, angle, shift)` against `index`, refined by ICP.

    Returns `[(score, SheetAnchor, raw_fft_v)]` sorted best-first and spatially deduplicated AFTER ICP.
    """
    if len(cr) < 3 or s_center <= 0.0:
        return []

    # Prepare all valid rasterized query grids in one batch
    queries = []
    for da in ang_offsets_deg:
        ang = math.radians(ang_center_deg + da)
        ca, sa = math.cos(ang), math.sin(ang)
        R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
        rot_cr = (cr - c0) @ R.T
        for sm in scale_mults:
            sc = s_center * float(sm)
            if sc <= 0.0:
                continue
            q = rot_cr * sc
            q_min = q.min(axis=0)
            qi = np.round((q - q_min) / index.bin_ft).astype(int)
            hq, wq = int(qi[:, 1].max()) + 1, int(qi[:, 0].max()) + 1
            if hq >= index.wrap_y or wq >= index.wrap_x or hq < 3 or wq < 3:
                continue
            queries.append((sc, ang, R, q_min, qi))
    if not queries:
        return []

    min_sep = max(2, int(round(4.0 * index.d_block / index.bin_ft)))
    raw = []
    # Process in cache-friendly chunks of 64 hypotheses so peak memory stays small even on wide sweeps.
    chunk_sz = 64
    for c_start in range(0, len(queries), chunk_sz):
        sub_q = queries[c_start:c_start + chunk_sz]
        ch_h = max(q[4][:, 1].max() for q in sub_q) + 1
        ch_w = max(q[4][:, 0].max() for q in sub_q) + 1
        batch = np.zeros((len(sub_q), int(ch_h), int(ch_w)), dtype=np.float32)
        valid = []
        for k_idx, (sc, ang, R, q_min, qi) in enumerate(sub_q):
            batch[k_idx, qi[:, 1], qi[:, 0]] = 1.0
            q_cnt = float(batch[k_idx].sum())
            if q_cnt >= 1.0:
                batch[k_idx] /= np.float32(q_cnt)
                valid.append((k_idx, sc, ang, R, q_min))
        if not valid:
            continue
        F = sfft.rfft2(batch, s=(index.ny, index.nx), axes=(-2, -1), workers=-1)
        F *= index.ft
        maps = sfft.irfft2(F, s=(index.ny, index.nx), axes=(-2, -1), workers=-1)
        del F, batch
        for k_idx, sc, ang, R, q_min in valid:
            sc_map = maps[k_idx]
            ys = xs = None
            sub = sc_map
            mw = None
            if roi_ft is not None:
                x_lo, y_lo, x_hi, y_hi = roi_ft
                sx_lo = int(math.floor(((index.t_min[0] - q_min[0]) - x_hi) / index.bin_ft)) - 1
                sx_hi = int(math.ceil(((index.t_min[0] - q_min[0]) - x_lo) / index.bin_ft)) + 1
                sy_lo = int(math.floor(((index.t_min[1] - q_min[1]) - y_hi) / index.bin_ft)) - 1
                sy_hi = int(math.ceil(((index.t_min[1] - q_min[1]) - y_lo) / index.bin_ft)) + 1
                sx_lo = max(sx_lo, index.wrap_x - index.nx)
                sx_hi = min(sx_hi, index.wrap_x - 1)
                sy_lo = max(sy_lo, index.wrap_y - index.ny)
                sy_hi = min(sy_hi, index.wrap_y - 1)
                if sx_hi - sx_lo < 2 or sy_hi - sy_lo < 2:
                    continue
                if (sy_hi - sy_lo + 1) < index.ny or (sx_hi - sx_lo + 1) < index.nx:
                    sxs = np.arange(sx_lo, sx_hi + 1, dtype=np.intp)
                    sys_ = np.arange(sy_lo, sy_hi + 1, dtype=np.intp)
                    xs = sxs % index.nx
                    ys = sys_ % index.ny
                    sub = sc_map[np.ix_(ys, xs)]
                    if compat_fn is not None:
                        cx_g = (index.t_min[0] - q_min[0]) - sxs[None, :].astype(np.float32) * index.bin_ft
                        cy_g = (index.t_min[1] - q_min[1]) - sys_[:, None].astype(np.float32) * index.bin_ft
                        mw = compat_fn(cx_g, cy_g, sc)
                        if not np.any(mw):
                            continue
                elif compat_fn is not None:
                    cx_g = (index.t_min[0] - q_min[0]) - index.sx_grid * index.bin_ft
                    cy_g = (index.t_min[1] - q_min[1]) - index.sy_grid * index.bin_ft
                    mw = compat_fn(cx_g, cy_g, sc)
                    if not np.any(mw):
                        continue
            elif compat_fn is not None:
                cx_g = (index.t_min[0] - q_min[0]) - index.sx_grid * index.bin_ft
                cy_g = (index.t_min[1] - q_min[1]) - index.sy_grid * index.bin_ft
                mw = compat_fn(cx_g, cy_g, sc)
                if not np.any(mw):
                    continue

            for v, iy, ix in _top_peaks_sub(sub, ys, xs, index.ny, index.nx, k=3, min_sep=min_sep, mask_window=mw):
                sy = iy if iy < index.wrap_y else iy - index.ny
                sx = ix if ix < index.wrap_x else ix - index.nx
                t_init = index.t_min - q_min - np.array([sx, sy], dtype=np.float64) * index.bin_ft - sc * (R @ c0)
                raw.append((v, sc, ang, R, t_init))
    raw.sort(key=lambda x: x[0], reverse=True)

    # Deduplicate only near-identical (centre, scale, angle) before ICP so a wrong-scale FFT peak never blocks
    # the true scale at the same location.
    pre_sep = 2.0 * index.d_block
    post_sep = 4.0 * index.d_block
    tested = []
    refined = []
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
        s_r, R_r, t_r, med, hit, n_in, in_med, llr = icp_refine(index, cr, sc, R, t_init)
        cen_r = c0 @ (s_r * R_r.T) + t_r
        if compat_fn is not None:
            ok_c = compat_fn(np.array([cen_r[0]]), np.array([cen_r[1]]), s_r)
            if not bool(ok_c[0]):
                if len(tested) >= 2 * max_icp:
                    break
                continue
        M = np.eye(3, dtype=np.float64)
        M[:2, :2] = s_r * R_r
        M[:2, 2] = t_r
        anc = SheetAnchor(
            M=M,
            scale=s_r,
            angle_rad=math.atan2(R_r[1, 0], R_r[0, 0]),
            centre_ft=cen_r,
            med_ft=med,
            hit80=hit,
            n_in=n_in,
            inlier_med_ft=in_med,
            llr=llr,
            span_ft=(span_px * s_r) if span_px > 0.0 else 0.0,
        )
        refined.append((llr, anc, v))
        if len(refined) >= max_icp or len(tested) >= 2 * max_icp:
            break

    refined.sort(key=lambda x: x[0], reverse=True)
    uniq = []
    for item in refined:
        if all(float(np.hypot(*(item[1].centre_ft - u[1].centre_ft))) > post_sep for u in uniq):
            uniq.append(item)
    return uniq


def _wrap_pi(rad: float) -> float:
    return ((rad + math.pi) % (2.0 * math.pi)) - math.pi


def _circ_median(angles: list[float]) -> float:
    """Circular median of wrapped radian angles (robust to up to 49% outliers, e.g. a 45 deg Step-1 outlier)."""
    if len(angles) == 1:
        return _wrap_pi(angles[0])
    a0 = min(angles, key=lambda x: sum(abs(_wrap_pi(a - x)) for a in angles))
    return _wrap_pi(a0 + float(np.median([_wrap_pi(a - a0) for a in angles])))


def _estimate_base_scale(
    g: list[str],
    cr_by: dict[str, np.ndarray],
    d_base: int,
    ds: dict[str, int],
    med_w: float,
    index: CityIndex,
) -> float:
    """Measure initial base scale (ft / base-page-px) directly from `index.d_block / median(sheet_nn_spacing_px)`.

    Invariant to printed street line thickness; falls back to `d_block / (3 * med_w)` only if crossings are too sparse.
    """
    nns = []
    for sh in g:
        cr = cr_by[sh]
        if len(cr) >= 10:
            nns.append(cKDTree(cr).query(cr, k=2)[0][:, 1] * (d_base / ds[sh]))
    if nns:
        d_sh = float(np.median(np.concatenate(nns)))
        if d_sh > 0.0:
            return index.d_block / d_sh
    return index.d_block / max(3.0 * med_w, 1.0)


def _anchor_group(
    g: list[str],
    g_edges: list[tuple[str, str, str, str]],
    cr_by: dict[str, np.ndarray],
    c0_by: dict[str, np.ndarray],
    span_by: dict[str, float],
    d_base: int,
    ds: dict[str, int],
    med_w: float,
    rs_rot: dict[str, tuple[float, float]] | None,
    index: CityIndex,
) -> dict[str, SheetAnchor]:
    def _anchor_ok(anc: SheetAnchor, n_hyp: int) -> bool:
        # Bonferroni GLRT threshold over the search space + overall median within half a city block (0.5 * d_block)
        # + inlier concentration strictly tighter than half the inlier disc (uniform-on-disc has median ~0.707 * r_in).
        llr_min = math.log(max(index.ny * index.nx * max(n_hyp, 1), 2))
        return (
            anc.n_in >= 12
            and anc.llr >= llr_min
            and anc.med_ft <= 0.50 * index.d_block
            and anc.inlier_med_ft < 0.50 * index.r_in
        )

    def _coherent_step(span_px: float, sc_est: float) -> float:
        """Fractional scale / radian angle step so corner shift <= sigma_ft (coherent FFT peak)."""
        r_ft = max(0.5 * span_px * sc_est, index.d_block)
        return float(np.clip(2.0 * index.sigma_ft / r_ft, 0.035, 0.06))

    s_base0 = _estimate_base_scale(g, cr_by, d_base, ds, med_w, index)
    dense = [sh for sh in sorted(g, key=lambda s: len(cr_by[s]), reverse=True) if len(cr_by[sh]) >= 15][:3]
    if not dense:
        return {}

    seed_pool = []
    for sh in dense:
        s0 = s_base0 * (d_base / ds[sh])
        step = _coherent_step(span_by[sh], s0)
        n_sc = int(math.ceil(0.84 / step)) | 1
        seed_scales = np.exp(np.linspace(-0.42, 0.42, n_sc))
        ang_step = math.degrees(step)
        n_ang = int(math.ceil(24.0 / ang_step)) | 1
        seed_angs = tuple(np.linspace(-12.0, 12.0, n_ang))
        cs = search_sheet(index, cr_by[sh], c0_by[sh], s0, 0.0, seed_scales, seed_angs, span_px=span_by[sh])
        cs_ok = [c for c in cs if _anchor_ok(c[1], len(seed_scales) * len(seed_angs))]
        if not cs_ok:
            n_wide = int(math.ceil(120.0 / ang_step)) | 1
            wide_angs = tuple(np.linspace(-60.0, 60.0, n_wide))
            cs = search_sheet(index, cr_by[sh], c0_by[sh], s0, 0.0, seed_scales, wide_angs, span_px=span_by[sh])
            cs_ok = [c for c in cs if _anchor_ok(c[1], len(seed_scales) * len(wide_angs))]
        if cs_ok:
            s1 = cs_ok[0][0]
            s2 = cs[1][0] if (len(cs) > 1 and cs[0][1] is cs_ok[0][1]) else (cs[0][0] if cs[0][1] is not cs_ok[0][1] else 0.0)
            distinct = s1 - 0.5 * s2
            seed_pool.append((distinct, sh, cs_ok[0][1]))
            # Stop searching extra seed sheets once we find an unmistakable unique citywide match (LLR > 2x runner-up)
            if s1 >= 2.0 * max(s2, 1.0) and cs_ok[0][1].hit80 > 0.5:
                break
    if not seed_pool:
        return {}

    seed_pool.sort(key=lambda x: x[0], reverse=True)
    _, seed, seed_anc = seed_pool[0]

    chosen: dict[str, SheetAnchor] = {seed: seed_anc}
    # Store `(neighbour, side_of_u_on_neighbour)` so compass masks use each already-anchored neighbour's KNOWN rotation!
    adj: dict[str, list[tuple[str, str]]] = {sh: [] for sh in g}
    for a, b, sa, sb in g_edges:
        adj[a].append((b, sb))
        adj[b].append((a, sa))

    def _ang_offset_rad() -> float | None:
        if not rs_rot:
            return None
        diffs = [_wrap_pi(chosen[sh].angle_rad - rs_rot[sh][1]) for sh in chosen if sh in rs_rot]
        if not diffs:
            return None
        return _circ_median(diffs)

    def _make_compat_and_roi(u_id, anbs_loc, span_u_px, s_max_u):
        nb_set = {nb for nb, _ in adj[u_id]}
        # Intersection of neighbour distance boxes gives a tight ROI for fast cropped peak detection
        x_lo, y_lo = -math.inf, -math.inf
        x_hi, y_hi = math.inf, math.inf
        for nb, _ in anbs_loc:
            anc_nb = chosen[nb]
            max_d = 1.85 * max(span_u_px * s_max_u, span_by[nb] * anc_nb.scale)
            x_lo = max(x_lo, anc_nb.centre_ft[0] - max_d)
            x_hi = min(x_hi, anc_nb.centre_ft[0] + max_d)
            y_lo = max(y_lo, anc_nb.centre_ft[1] - max_d)
            y_hi = min(y_hi, anc_nb.centre_ft[1] + max_d)
        roi = (x_lo, y_lo, x_hi, y_hi) if (x_lo < x_hi and y_lo < y_hi) else None

        def _fn(cx_g, cy_g, sc_u):
            m = np.ones(np.broadcast_shapes(cx_g.shape, cy_g.shape), dtype=bool)
            sp_u = span_u_px * sc_u
            for nb, side_nb in anbs_loc:
                anc_nb = chosen[nb]
                sp_nb = span_by[nb] * anc_nb.scale
                vx = cx_g - anc_nb.centre_ft[0]
                vy = cy_g - anc_nb.centre_ft[1]
                dist = np.hypot(vx, vy)
                m &= (dist >= 0.25 * min(sp_u, sp_nb)) & (dist <= 1.85 * max(sp_u, sp_nb))
                sv = join.rot(anc_nb.angle_rad) @ SIDE_VEC[side_nb]
                proj = (vx * sv[0] + vy * sv[1]) / np.maximum(dist, 1e-6)
                m &= proj >= 0.25
            # Prevent a sparse sheet from hallucinating on top of an already-anchored non-neighbour sheet
            for other, anc_o in chosen.items():
                if other in nb_set:
                    continue
                sp_o = span_by[other] * anc_o.scale
                d_o = np.hypot(cx_g - anc_o.centre_ft[0], cy_g - anc_o.centre_ft[1])
                m &= d_o >= 0.35 * min(sp_u, sp_o)
            return m

        return _fn, roi

    tried_deg: dict[str, int] = {}
    while True:
        frontier = []
        for u in g:
            if u in chosen or len(cr_by[u]) < 15:
                continue
            anbs = [(nb, side_u) for nb, side_u in adj[u] if nb in chosen]
            if len(anbs) > tried_deg.get(u, 0):
                frontier.append((len(anbs), len(cr_by[u]), u, anbs))
        if not frontier:
            break
        frontier.sort(reverse=True)
        _, _, u, anbs = frontier[0]
        tried_deg[u] = len(anbs)
        s_sh0 = float(np.median([chosen[nb].scale * (ds[nb] / ds[u]) for nb, _ in anbs]))
        step = _coherent_step(span_by[u], s_sh0)
        n_fast = int(math.ceil(0.24 / step)) | 1
        fast_scales = np.exp(np.linspace(-0.12, 0.12, n_fast))
        ang_off = _ang_offset_rad()
        da_f = max(math.degrees(step), 3.0)
        fast_angs = (-da_f, 0.0, da_f)
        if ang_off is not None and rs_rot is not None and u in rs_rot:
            ang_pred = math.degrees(_wrap_pi(ang_off + rs_rot[u][1]))
        else:
            ang_pred = float(np.median([math.degrees(chosen[nb].angle_rad) for nb, _ in anbs]))

        # Stage 1 (fast path): predicted angle +- coherent step x narrow scale band (~21 batched FFTs, ~60 ms)
        cfn, roi = _make_compat_and_roi(u, anbs, span_by[u], s_sh0 * float(fast_scales[-1]))
        cs = search_sheet(
            index, cr_by[u], c0_by[u], s_sh0, ang_pred, fast_scales, fast_angs,
            compat_fn=cfn, roi_ft=roi, span_px=span_by[u],
        )
        ok_cand = next((c for c in cs if _anchor_ok(c[1], len(fast_scales) * len(fast_angs))), None)
        if ok_cand is None:
            # Stage 2a: wider photocopy zoom at predicted angle (fast ~15 FFTs)
            n_wide_sc = int(math.ceil(0.56 / step)) | 1
            wide_scales = np.exp(np.linspace(-0.28, 0.28, n_wide_sc))
            cfn2, roi2 = _make_compat_and_roi(u, anbs, span_by[u], s_sh0 * float(wide_scales[-1]))
            cs2 = search_sheet(
                index, cr_by[u], c0_by[u], s_sh0, ang_pred, wide_scales, fast_angs,
                compat_fn=cfn2, roi_ft=roi2, span_px=span_by[u],
            )
            ok_cand = next((c for c in cs2 if _anchor_ok(c[1], len(wide_scales) * len(fast_angs))), None)
        if ok_cand is None:
            # Stage 2b: uniform coherent sweep over [-60, +60] deg (matches `fourier.TURN_MAX_DEG`, handling Step-1
            # rotation outliers and diagonal grids without SF-specific angles), narrow scale first then wide if needed.
            ang_nb = float(np.median([math.degrees(chosen[nb].angle_rad) for nb, _ in anbs]))
            n_wide_a = int(math.ceil(120.0 / math.degrees(step))) | 1
            wide_angs = tuple(np.linspace(-60.0, 60.0, n_wide_a))
            cs3 = search_sheet(
                index, cr_by[u], c0_by[u], s_sh0, ang_nb, fast_scales, wide_angs,
                compat_fn=cfn, roi_ft=roi, span_px=span_by[u],
            )
            ok_cand = next((c for c in cs3 if _anchor_ok(c[1], len(fast_scales) * len(wide_angs))), None)
            if ok_cand is None:
                cs4 = search_sheet(
                    index, cr_by[u], c0_by[u], s_sh0, ang_nb, wide_scales, wide_angs,
                    compat_fn=cfn2, roi_ft=roi2, span_px=span_by[u],
                )
                ok_cand = next((c for c in cs4 if _anchor_ok(c[1], len(wide_scales) * len(wide_angs))), None)
        if ok_cand is not None:
            chosen[u] = ok_cand[1]

    # Consistency prune: drop any sheet whose base-normalized log-scale diverges > 0.45 (~1.57x) from group median.
    if len(chosen) >= 3:
        base_scales = [chosen[sh].scale * (ds[sh] / d_base) for sh in chosen]
        s_med = float(np.median(base_scales))
        for sh in list(chosen):
            sb = chosen[sh].scale * (ds[sh] / d_base)
            if abs(math.log(sb / s_med)) > 0.45:
                del chosen[sh]
    return chosen


def anchor_series(
    series: str,
    joined: list[str],
    edges: list[tuple[str, str, str, str]],
    d_base: int,
    ds: dict[str, int],
    med_w: float,
    rs_rot: dict[str, tuple[float, float]] | None = None,
    index: CityIndex | None = None,
    preloaded: dict[str, tuple[np.ndarray, tuple[int, int]]] | None = None,
) -> dict[str, SheetAnchor]:
    """Anchor every sheet of `series` against `today.npz` (returns `{sheet: SheetAnchor}`).

    `preloaded`: optional `{sheet: (cr_north_up, north_up_shape)}` to avoid re-reading `streets/*.npz` from disk.
    """
    idx = index if index is not None else load_city_index()
    if idx is None or not joined:
        return {}
    cr_by: dict[str, np.ndarray] = {}
    c0_by: dict[str, np.ndarray] = {}
    span_by: dict[str, float] = {}
    for sh in joined:
        if preloaded is not None and sh in preloaded:
            cr, shape = preloaded[sh]
        else:
            k = run_year.quarter(f"{series}/{sh}")
            c = crossings.load(config.DATA_DIR / "streets" / series / f"{sh}.npz")
            h, w = c.skeleton.shape
            shape = (w, h) if (k % 2 == 1) else (h, w)
            cr = run_year.points_north_up(c.xy, c.skeleton.shape, k)
        cr_by[sh] = cr
        c0_by[sh] = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)
        cr_span = float(np.max(np.ptp(cr, axis=0))) if len(cr) > 5 else 0.0
        span_by[sh] = max(cr_span, 0.5 * float(max(shape)))

    anchors: dict[str, SheetAnchor] = {}
    for g in run_year.groups(joined, edges):
        g_set = set(g)
        g_edges = [e for e in edges if e[0] in g_set and e[1] in g_set]
        anchors.update(_anchor_group(g, g_edges, cr_by, c0_by, span_by, d_base, ds, med_w, rs_rot, idx))
    return anchors


def anchor_rs(
    g: list[str],
    anchors: dict[str, SheetAnchor],
    rs_rot: dict[str, tuple[float, float]],
    d_base: int,
    ds: dict[str, int],
    s_rot: float | None = None,
    d_block: float = 220.0,
) -> dict[str, tuple[float, float]]:
    """Convert `anchors` for one group `g` into working-grid `(r, th)` relative to `g[0]` (with `rs[g[0]] == (1, 0)`).

    Preserves Step 1's print-to-print relative rotations (`rs_rot`) whenever they agree with `today.npz` within
    the measured 5-sigma combined uncertainty `5 * hypot(s_rot, s_icp)` (so ICP noise from historic street shifts
    never leaks into Steps 2-4), substituting the anchored angle only on actual Step-1 rotation outliers.
    """
    anch = [s for s in g if s in anchors]
    if len(anch) < 2:
        return {s: rs_rot[s] for s in g}
    s_med_base = float(np.median([anchors[s].scale * (ds[s] / d_base) for s in anch]))
    diffs = [_wrap_pi(anchors[s].angle_rad - rs_rot[s][1]) for s in anch]
    ang_off = _circ_median(diffs)
    s_step1 = float(s_rot) if (s_rot is not None and s_rot > 0.0) else math.radians(0.5)

    def _sheet_pose(s: str) -> tuple[float, float]:
        th_step1 = _wrap_pi(rs_rot[s][1] + ang_off)
        if s in anchors:
            anc = anchors[s]
            s_sh = anc.scale
            th_anc = anc.angle_rad
            # Measure ICP angular uncertainty from each sheet's own residual over its half-span
            half_span = max(0.5 * anc.span_ft, 10.0 * d_block)
            s_icp = max(anc.inlier_med_ft, anc.med_ft * 0.5, 0.05 * d_block) / half_span
            rot_tol = 5.0 * math.hypot(s_step1, s_icp)
            th_sh = th_step1 if abs(_wrap_pi(th_anc - th_step1)) <= rot_tol else th_anc
        else:
            s_sh = s_med_base * (d_base / ds[s])
            th_sh = th_step1
        return s_sh, th_sh

    g0 = g[0]
    s_root, th_root = _sheet_pose(g0)
    out = {}
    for s in g:
        s_sh, th_sh = _sheet_pose(s)
        r_w = (s_sh / s_root) * (ds[s] / ds[g0])
        dth = _wrap_pi(th_sh - th_root)
        out[s] = (r_w, dth)
    out[g0] = (1.0, 0.0)
    return out


def pair_prior(
    anchors: dict[str, SheetAnchor],
    a: str,
    b: str,
    d_a: int,
    d_b: int,
    th_ba: float | None = None,
    r_ba: float | None = None,
    d_block: float = 220.0,
    peak_r: int = 3,
) -> tuple[np.ndarray, float] | None:
    """Predicted working-px translation `t_prior` of B on A and search radius `rad_wpx` (working px) when both
    sheets are anchored; else `None`.  Search radius is measured as `clip(4 * max(med_ft), d_block, 2 * d_block)`."""
    if a not in anchors or b not in anchors:
        return None
    anc_a, anc_b = anchors[a], anchors[b]
    inv_a = np.linalg.inv(anc_a.M)
    M_ba = inv_a @ anc_b.M
    W2P_a = np.array([[d_a, 0.0, (d_a - 1) / 2.0], [0.0, d_a, (d_a - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    W2P_b = np.array([[d_b, 0.0, (d_b - 1) / 2.0], [0.0, d_b, (d_b - 1) / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    inv_W2P_a = np.linalg.inv(W2P_a)
    W_ba = inv_W2P_a @ M_ba @ W2P_b
    r_w, th_w, t_wpx = join.matrix_sim(W_ba)
    if th_ba is not None or r_ba is not None:
        r_use = r_w if r_ba is None else float(r_ba)
        th_use = th_w if th_ba is None else float(th_ba)
        c_b_px = np.linalg.inv(anc_b.M)[:2, :2] @ (anc_b.centre_ft - anc_b.M[:2, 2])
        c_b_w = (c_b_px - (d_b - 1) / 2.0) / d_b
        c_a_px = inv_a[:2, :2] @ (anc_b.centre_ft - anc_a.M[:2, 2])
        c_a_w = (c_a_px - (d_a - 1) / 2.0) / d_a
        t_wpx = c_a_w - r_use * (join.rot(th_use) @ c_b_w)
    rad_ft = min(max(d_block, 4.0 * max(anc_a.med_ft, anc_b.med_ft)), 2.0 * d_block)
    ft_per_wpx = max(anc_a.scale * d_a, 1e-6)
    rad_wpx = max(2.0 * float(peak_r), rad_ft / ft_per_wpx)
    return t_wpx, rad_wpx


def window_pair_res(res: dict, t_prior: np.ndarray, rad_wpx: float, peak_r: int = 3) -> dict:
    """Restrict a `fourier.pair_at(..., keep_map=True)` match map to `|t - t_prior| <= rad_wpx`, re-extracting
    sub-pixel top and runner-up peaks inside the window while preserving the full-map background stats (`bg_full`,
    `sd_full`)."""
    mp = res.get("map")
    if mp is None:
        return res
    sc = mp["score"]
    hp = mp["hp"]
    off = mp["off"]
    o = mp["o"]
    ag_map = mp.get("agree")
    pos_full = hp & (sc > 0)
    if pos_full.any():
        vals_full = sc[pos_full]
        bg_full = float(vals_full.mean())
        sd_full = float(vals_full.std())
    else:
        bg_full, sd_full = 0.0, 0.0

    h, w = sc.shape
    yy, xx = np.mgrid[0:h, 0:w]
    tx = (xx - off[0]) + o[0]
    ty = (yy - off[1]) + o[1]
    win = ((tx - t_prior[0]) ** 2 + (ty - t_prior[1]) ** 2) <= (rad_wpx ** 2)
    hp_w = hp & win
    sc_w = np.where(hp_w, sc, 0.0).astype(np.float32)

    # Detect local maxima on the unmasked score map restricted to `hp_w` so clipped shoulders on the rim of `win`
    # cannot impersonate peaks and block `_window_one`'s 2x widening fallback.
    sc_unmasked = np.where(hp, sc, 0.0).astype(np.float32)
    plist = []
    if hp_w.any() and float(sc_w.max()) > 0.0:
        for fi, fj, v, i, j in join.peaks(sc_unmasked, hp_w, peak_r, k=2):
            t_pk = o + np.array([fj, fi], dtype=np.float64) - off
            sim = (res["ratio"], res["turn"], t_pk)
            cen = join.apply_sim(sim, res["cb"][None])[0]
            agree_val = float(ag_map[i, j]) if ag_map is not None else float(
                res["peaks"][0].get("agree", 0.0) if res["peaks"] else 0.0
            )
            plist.append({
                "sim": sim,
                "turn": res["turn"],
                "ratio": res["ratio"],
                "score": float(v),
                "agree": agree_val,
                "N": float(res["peaks"][0].get("N", 0.0) if res["peaks"] else 0.0),
                "centre": cen,
            })

    out = dict(res)
    out["sim"] = plist[0]["sim"] if plist else None
    out["peaks"] = plist
    out["allowed_n"] = max(int(hp_w.sum()), 1)
    out["bg_full"] = bg_full
    out["sd_full"] = sd_full
    if ag_map is not None and pos_full.any():
        out["bg_agree"] = float(ag_map[pos_full].mean())
    out["map"] = dict(mp, score=sc_w, hp=hp_w)
    out["map"].pop("agree", None)
    return out
