"""Coarse global anchoring of scanned sheets against the modern street grid (`today.npz`).

Gives Step 3 photocopy scale ratios and ~1-block translation search windows so periodic street
grids and open water cannot hijack matching. Steps 4-5 stay print-to-print to preserve historic streets.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import fft as sfft, ndimage
from scipy.spatial import cKDTree

from sfzmaps import config
from sfzmaps.place import placeref
from sfzmaps.place.similarity import Similarity

from . import match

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
    angle_rad: float      # clockwise rotation in image coords (matches `match.rot`)
    centre_ft: np.ndarray
    med_ft: float         # median nearest-crossing distance to today.npz
    hit80: float          # fraction of crossings within `index.r_in`
    n_in: int             # count of crossings within `index.r_in`
    inlier_med_ft: float = 0.0
    llr: float = 0.0      # Gaussian-vs-uniform GLRT evidence (nats)
    span_ft: float = 0.0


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
    p = (Path(path) if path is not None else (config.DATA_DIR / "placeref" / placeref.TODAY)).resolve()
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
    # Adjust inlier variance for the 4 fitted similarity DOFs; compare to uniform-on-disc E[d^2] = r_in^2 / 2
    sig2 = max(float(np.sum(d_in * d_in)) / max(2 * n_in - 4, 2), (0.05 * d_block) ** 2)
    spatial = max(0.0, math.log((r_in * r_in) / (2.0 * sig2)) - 1.0)
    return llr_bin + n_in * spatial, hit, n_in, in_med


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


def search_sheet(index: CityIndex, cr: np.ndarray, c0: np.ndarray, s_center: float, ang_center_deg: float,
                 scale_mults, ang_offsets_deg, compat_fn=None, roi_ft=None, max_icp: int = 24,
                 span_px: float = 0.0) -> list[tuple[float, SheetAnchor, float]]:
    """Batched multi-core FFT search over `(scale, angle, shift)`, refined by ICP and deduplicated best-first."""
    if len(cr) < 3 or s_center <= 0.0:
        return []
    queries = []
    for da in ang_offsets_deg:
        ang = math.radians(ang_center_deg + da)
        R = match.rot(ang)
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
        s_r, R_r, t_r, med, hit, n_in, in_med, llr = icp_refine(index, cr, sc, R, t_init)
        cen_r = c0 @ (s_r * R_r.T) + t_r
        if compat_fn is not None and not bool(compat_fn(np.array([cen_r[0]]), np.array([cen_r[1]]), s_r)[0]):
            if len(tested) >= 2 * max_icp:
                break
            continue
        M = np.eye(3, dtype=np.float64)
        M[:2, :2], M[:2, 2] = s_r * R_r, t_r
        anc = SheetAnchor(
            M=M, scale=s_r, angle_rad=math.atan2(R_r[1, 0], R_r[0, 0]), centre_ft=cen_r,
            med_ft=med, hit80=hit, n_in=n_in, inlier_med_ft=in_med, llr=llr,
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
    if len(angles) == 1:
        return _wrap_pi(angles[0])
    a0 = min(angles, key=lambda x: sum(abs(_wrap_pi(a - x)) for a in angles))
    return _wrap_pi(a0 + float(np.median([_wrap_pi(a - a0) for a in angles])))


def _anchor_group(g, g_edges, cr_by, c0_by, span_by, d_base, ds, med_w, rs_rot, index: CityIndex) -> dict[str, SheetAnchor]:
    """Anchor one connected component: find an unambiguous seed sheet, then propagate along neighbour edges."""
    def _ok(anc: SheetAnchor, n_hyp: int) -> bool:
        return (
            anc.n_in >= 12
            and anc.llr >= math.log(max(index.ny * index.nx * max(n_hyp, 1), 2))
            and anc.med_ft <= 0.50 * index.d_block
            and anc.inlier_med_ft < 0.50 * index.r_in
        )

    def _step(span_px: float, sc_est: float) -> float:
        return float(np.clip(2.0 * index.sigma_ft / max(0.5 * span_px * sc_est, index.d_block), 0.035, 0.06))

    # Measure initial scale from block spacing (invariant to printed street line width)
    nns = [cKDTree(cr_by[sh]).query(cr_by[sh], k=2)[0][:, 1] * (d_base / ds[sh]) for sh in g if len(cr_by[sh]) >= 10]
    d_sh = float(np.median(np.concatenate(nns))) if nns else 0.0
    s_base0 = (index.d_block / d_sh) if d_sh > 0.0 else (index.d_block / max(3.0 * med_w, 1.0))

    dense = [sh for sh in sorted(g, key=lambda s: len(cr_by[s]), reverse=True) if len(cr_by[sh]) >= 15][:3]
    if not dense:
        return {}

    seed_pool = []
    for sh in dense:
        s0 = s_base0 * (d_base / ds[sh])
        step = _step(span_by[sh], s0)
        seed_scales = np.exp(np.linspace(-0.42, 0.42, int(math.ceil(0.84 / step)) | 1))
        ang_step = math.degrees(step)
        seed_angs = tuple(np.linspace(-12.0, 12.0, int(math.ceil(24.0 / ang_step)) | 1))
        cs = search_sheet(index, cr_by[sh], c0_by[sh], s0, 0.0, seed_scales, seed_angs, span_px=span_by[sh])
        cs_ok = [c for c in cs if _ok(c[1], len(seed_scales) * len(seed_angs))]
        if not cs_ok:
            wide_angs = tuple(np.linspace(-60.0, 60.0, int(math.ceil(120.0 / ang_step)) | 1))
            cs = search_sheet(index, cr_by[sh], c0_by[sh], s0, 0.0, seed_scales, wide_angs, span_px=span_by[sh])
            cs_ok = [c for c in cs if _ok(c[1], len(seed_scales) * len(wide_angs))]
        if cs_ok:
            s1 = cs_ok[0][0]
            s2 = cs[1][0] if (len(cs) > 1 and cs[0][1] is cs_ok[0][1]) else (cs[0][0] if cs[0][1] is not cs_ok[0][1] else 0.0)
            seed_pool.append((s1 - 0.5 * s2, sh, cs_ok[0][1]))
            if s1 >= 2.0 * max(s2, 1.0) and cs_ok[0][1].hit80 > 0.5:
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
            sv = match.rot(anc_nb.angle_rad) @ SIDE_VEC[side_nb]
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
                m &= (dist >= 0.25 * min(sp_u, sp_nb)) & (dist <= 1.85 * max(sp_u, sp_nb))
                sv = match.rot(anc_nb.angle_rad) @ SIDE_VEC[side_nb]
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
        fast_angs = (-da_f, 0.0, da_f)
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

        cfn, roi = _compat_and_roi(u, anbs, span_by[u], s_sh0 * float(fast_scales[-1]))
        cs = search_sheet(index, cr_by[u], c0_by[u], s_sh0, ang_pred, fast_scales, fast_angs,
                          compat_fn=cfn, roi_ft=roi, span_px=span_by[u])
        ok_cand = next((c for c in cs if _ok(c[1], len(fast_scales) * len(fast_angs))), None)
        if ok_cand is None:
            wide_scales = np.exp(np.linspace(-0.28, 0.28, int(math.ceil(0.56 / step)) | 1))
            cfn2, roi2 = _compat_and_roi(u, anbs, span_by[u], s_sh0 * float(wide_scales[-1]))
            cs2 = search_sheet(index, cr_by[u], c0_by[u], s_sh0, ang_pred, wide_scales, fast_angs,
                               compat_fn=cfn2, roi_ft=roi2, span_px=span_by[u])
            ok_cand = next((c for c in cs2 if _ok(c[1], len(wide_scales) * len(fast_angs))), None)
            if ok_cand is None and u not in tried_wide:
                if len(anbs) >= 2:
                    tried_wide.add(u)
                ang_nb = float(np.median([math.degrees(chosen[nb].angle_rad) for nb, _ in anbs]))
                wide_angs = tuple(np.linspace(-60.0, 60.0, int(math.ceil(120.0 / math.degrees(step))) | 1))
                for scs, c_fn, r_oi in ((fast_scales, cfn, roi), (wide_scales, cfn2, roi2)):
                    cs3 = search_sheet(index, cr_by[u], c0_by[u], s_sh0, ang_nb, scs, wide_angs,
                                       compat_fn=c_fn, roi_ft=r_oi, span_px=span_by[u])
                    ok_cand = next((c for c in cs3 if _ok(c[1], len(scs) * len(wide_angs))), None)
                    if ok_cand is not None:
                        break
        if ok_cand is not None:
            chosen[u] = ok_cand[1]

    if len(chosen) >= 3:
        s_med = float(np.median([chosen[sh].scale * (ds[sh] / d_base) for sh in chosen]))
        for sh in list(chosen):
            if abs(math.log((chosen[sh].scale * (ds[sh] / d_base)) / s_med)) > 0.45:
                del chosen[sh]
    return chosen


def anchor_series(groups_list, edges, preloaded: dict, d_base: int, ds: dict, med_w: float,
                  rs_rot: dict | None = None, index: CityIndex | None = None) -> dict[str, SheetAnchor]:
    """Anchor every sheet across all connected groups using preloaded `(cr_north_up, shape)`."""
    idx = index if index is not None else load_city_index()
    if idx is None or not preloaded:
        return {}
    cr_by, c0_by, span_by = {}, {}, {}
    for sh, (cr, shape) in preloaded.items():
        cr_by[sh] = cr
        c0_by[sh] = np.array([shape[1] / 2.0, shape[0] / 2.0], dtype=np.float64)
        cr_span = float(np.max(np.ptp(cr, axis=0))) if len(cr) > 5 else 0.0
        span_by[sh] = max(cr_span, 0.5 * float(max(shape)))
    anchors: dict[str, SheetAnchor] = {}
    for g in groups_list:
        g_set = set(g)
        g_edges = [e for e in edges if e[0] in g_set and e[1] in g_set]
        anchors.update(_anchor_group(g, g_edges, cr_by, c0_by, span_by, d_base, ds, med_w, rs_rot, idx))
    return anchors


def anchor_rs(g, anchors: dict[str, SheetAnchor], rs_rot: dict, d_base: int, ds: dict,
              s_rot: float | None = None, d_block: float = 220.0) -> dict:
    """Convert anchors into working-grid `(r, th)` relative to `g[0]`, keeping Step-1 rotations within 5-sigma."""
    anch = [s for s in g if s in anchors]
    if len(anch) < 2:
        return {s: rs_rot[s] for s in g}
    s_med_base = float(np.median([anchors[s].scale * (ds[s] / d_base) for s in anch]))
    ang_off = _circ_median([_wrap_pi(anchors[s].angle_rad - rs_rot[s][1]) for s in anch])
    s_step1 = float(s_rot) if (s_rot is not None and s_rot > 0.0) else math.radians(0.5)

    def _pose(s: str):
        th_step1 = _wrap_pi(rs_rot[s][1] + ang_off)
        if s not in anchors:
            return s_med_base * (d_base / ds[s]), th_step1
        anc = anchors[s]
        s_icp = max(anc.inlier_med_ft, anc.med_ft * 0.5, 0.05 * d_block) / max(0.5 * anc.span_ft, 10.0 * d_block)
        th_sh = th_step1 if abs(_wrap_pi(anc.angle_rad - th_step1)) <= 5.0 * math.hypot(s_step1, s_icp) else anc.angle_rad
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
    r_w, th_w, t_wpx = match.matrix_sim(np.linalg.inv(W2P_a) @ (inv_a @ anc_b.M) @ W2P_b)
    if th_ba is not None or r_ba is not None:
        r_use = r_w if r_ba is None else float(r_ba)
        th_use = th_w if th_ba is None else float(th_ba)
        c_b_w = (np.linalg.inv(anc_b.M)[:2, :2] @ (anc_b.centre_ft - anc_b.M[:2, 2]) - (d_b - 1) / 2.0) / d_b
        c_a_w = (inv_a[:2, :2] @ (anc_b.centre_ft - anc_a.M[:2, 2]) - (d_a - 1) / 2.0) / d_a
        t_wpx = c_a_w - r_use * (match.rot(th_use) @ c_b_w)
    rad_ft = min(max(0.5 * d_block, 3.0 * max(anc_a.med_ft, anc_b.med_ft)), 2.0 * d_block)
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
        for fi, fj, v, i, j in match.peaks(sc_unmasked, hp_w, peak_r, k=2):
            sim = (res["ratio"], res["turn"], o + np.array([fj, fi], dtype=np.float64) - off)
            ag_val = float(ag_map[i, j]) if ag_map is not None else float(res["peaks"][0].get("agree", 0.0) if res["peaks"] else 0.0)
            plist.append({
                "sim": sim, "turn": res["turn"], "ratio": res["ratio"], "score": float(v), "agree": ag_val,
                "centre": match.apply_sim(sim, res["cb"][None])[0],
            })

    out = dict(res, sim=plist[0]["sim"] if plist else None, peaks=plist,
               allowed_n=max(int(hp_w.sum()), 1), bg_full=bg_full, sd_full=sd_full,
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


def place_group(g: list[str], M: dict[str, np.ndarray], cr_by: dict[str, np.ndarray],
                keep_by: dict[str, np.ndarray], k_by: dict[str, int],
                anchors: dict[str, SheetAnchor], index: CityIndex) -> dict:
    """Place one joined group `g` as a single rigid body onto `today.npz` (today's + retired crossings).
    Returns world `Similarity` per sheet (original scan px -> EPSG:2227 ft) plus whole-city and per-sheet residuals."""
    pts_s: dict[str, np.ndarray] = {}
    for s in g:
        xy = np.asarray(cr_by[s], dtype=np.float64).reshape(-1, 2)
        if len(xy):
            xy = xy[match._inside(keep_by[s], xy)]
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
        cr_sh = cr_sh[match._inside(keep_by[sh], cr_sh)]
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
                and anc.med_ft <= 0.50 * index.d_block
                and anc.inlier_med_ft < 0.50 * index.r_in
            )

        cs = search_sheet(index, cr_sh, c0_sh, s0, 0.0, scs, (-da, 0.0, da), span_px=span_sh)
        cs_ok = [c for c in cs if _ok_fb(c[1], len(scs) * 3)]
        if not cs_ok:
            angs = tuple(np.linspace(-60.0, 60.0, int(math.ceil(120.0 / math.degrees(step))) | 1))
            cs2 = search_sheet(index, cr_sh, c0_sh, s0, 0.0, scs, angs, span_px=span_sh)
            cs_ok = [c for c in cs2 if _ok_fb(c[1], len(scs) * len(angs))]
            cs = cs_ok or cs2 or cs
        else:
            cs = cs_ok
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

    sims: dict[str, Similarity] = {}
    per_sheet: dict[str, dict] = {}
    for s in g:
        k = int(k_by[s])
        h_nu, w_nu = keep_by[s].shape
        orig_shape = (w_nu, h_nu) if (k % 2) else (h_nu, w_nu)
        sims[s] = to_world_similarity(T_world, M[s], orig_shape, k)
        if s in pts_s:
            d_s, _ = index.tree.query(pts_s[s] @ (sc * R.T) + t)
            per_sheet[s] = {
                "med_ft": float(np.median(d_s)),
                "p90_ft": float(np.percentile(d_s, 90)),
                "hit_in": float(np.mean(d_s < index.r_in)),
                "n": int(len(d_s)),
            }
        else:
            per_sheet[s] = {"med_ft": float("nan"), "p90_ft": float("nan"), "hit_in": 0.0, "n": 0}

    return {
        "T_world": T_world, "world": sims, "med_ft": med_ft, "p90_ft": p90_ft,
        "inlier_med_ft": in_med, "hit_in": hit, "n_in": n_in, "n_total": int(len(P_all)),
        "llr": float(llr), "per_sheet": per_sheet,
    }
