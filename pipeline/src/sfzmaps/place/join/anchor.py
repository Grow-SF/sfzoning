"""Automatic coarse global anchoring of scanned sheets against `data/placeref/today.npz`.

Provides a zero-control-point coarse prior for Steps 1-2 of `sfzmaps.place.join`:
1. Precomputes a smooth Chamfer / Gaussian distance-transform field `exp(-0.5 * (dist_ft / SIGMA_FT)^2)` on a
   single 2-D FFT grid over `today.npz` street crossings (EPSG:2227 ft, y flipped downward to match north-up image
   coordinates).  Every modern crossing has peak height 1.0 regardless of street density, preventing dense Downtown
   blobs or open-water denominator inflation from outscoring true sheet placements.
2. Anchors one high-confidence seed sheet from the densest sheets in the series, then propagates outward along
   `inputs/sheet_neighbours.csv` edges guided by Step 1's relative rotations (`rs_rot`), neighbour compass masks,
   and iterative similarity ICP against `today.npz`.
3. Converts pairs of anchored sheets into working-grid translation priors `(t_prior, rad_wpx)` that window Step 2's
   print-to-print match maps to ~1 city block so periodic street-grid aliases and open-water seams cannot hijack the
   coarse join.  Steps 3-4 remain strictly print-to-print so historic street positions are preserved faithfully.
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

BIN_FT = 80.0          # FFT grid bin size in feet (~1/3 of an SF block)
SIGMA_FT = 75.0        # Gaussian distance-field width in feet (sub-block sharp even in dense Downtown)
PAD_FT = 2400.0        # Margin around today.npz bounding box in feet
HEADROOM_BINS = 340    # Extra FFT padding (>27,000 ft) so large 1921/1929 sheets never wrap
STREET_ROW_FT = 82.0   # Median SF street right-of-way width in feet (coarse initial scale = 82 / med_w)
MIN_HIT80 = 0.40       # Minimum share of sheet crossings within 80 ft of today.npz to accept an anchor
MIN_INLIERS = 35       # Minimum matched crossings within 80 ft to accept an anchor
MAX_MED_FT = 105.0     # Maximum overall median crossing distance (ft); consistent with MIN_HIT80 = 0.40
MAX_INLIER_MED_FT = 45.0  # Maximum median distance (ft) among inliers (< 80 ft); rejects uniform false hits (~56 ft)
MIN_CROSSINGS = 35     # Minimum extracted crossings on a sheet to attempt anchoring
WINDOW_MIN_FT = 200.0  # Minimum Step 2 search window radius around t_prior (smaller than 1 SF block)
WINDOW_MAX_FT = 400.0  # Maximum default Step 2 search window radius around t_prior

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
    hit80: float           # share of crossings within 80 ft of today.npz
    n_in: int              # count of crossings within 80 ft of today.npz
    inlier_med_ft: float = 0.0  # median distance among crossings within 80 ft of today.npz (ft)


class CityIndex:
    """Precomputed Chamfer FFT + KD-tree index over `today.npz` street crossings (y-down feet)."""

    def __init__(self, t_xy: np.ndarray, bin_ft: float = BIN_FT, sigma_ft: float = SIGMA_FT):
        self.t_xy = np.asarray(t_xy, dtype=np.float64).reshape(-1, 2)
        if len(self.t_xy) < 10:
            raise ValueError("CityIndex requires at least 10 reference crossings")
        self.tree = cKDTree(self.t_xy)
        self.bin_ft = float(bin_ft)
        self.sigma_ft = float(sigma_ft)
        self.t_min = self.t_xy.min(axis=0) - PAD_FT
        self.t_max = self.t_xy.max(axis=0) + PAD_FT
        self.h_t = int(math.ceil((self.t_max[1] - self.t_min[1]) / self.bin_ft))
        self.w_t = int(math.ceil((self.t_max[0] - self.t_min[0]) / self.bin_ft))
        self.ny = int(sfft.next_fast_len(self.h_t + HEADROOM_BINS, real=True))
        self.nx = int(sfft.next_fast_len(self.w_t + HEADROOM_BINS, real=True))
        self.wrap_y = self.ny - self.h_t
        self.wrap_x = self.nx - self.w_t

        seed = np.ones((self.h_t, self.w_t), dtype=np.uint8)
        ti = np.round((self.t_xy - self.t_min) / self.bin_ft).astype(int)
        ti[:, 0] = np.clip(ti[:, 0], 0, self.w_t - 1)
        ti[:, 1] = np.clip(ti[:, 1], 0, self.h_t - 1)
        seed[ti[:, 1], ti[:, 0]] = 0
        dist_ft = cv2.distanceTransform(seed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * self.bin_ft
        t_chamf = np.exp(-0.5 * (dist_ft / self.sigma_ft) ** 2).astype(np.float32)
        self.ft = np.conj(sfft.rfft2(t_chamf, (self.ny, self.nx), workers=1))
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


def _sheet_fft_map(index: CityIndex, cr: np.ndarray, c0: np.ndarray, ang_rad: float, scale: float):
    if len(cr) < 3 or scale <= 0.0:
        return None
    ca, sa = math.cos(ang_rad), math.sin(ang_rad)
    R = np.array([[ca, -sa], [sa, ca]], dtype=np.float64)
    q = ((cr - c0) @ R.T) * scale
    q_min = q.min(axis=0)
    qi = np.round((q - q_min) / index.bin_ft).astype(int)
    hq, wq = int(qi[:, 1].max()) + 1, int(qi[:, 0].max()) + 1
    if hq >= index.wrap_y or wq >= index.wrap_x or hq < 3 or wq < 3:
        return None
    Q = np.zeros((hq, wq), dtype=np.float32)
    Q[qi[:, 1], qi[:, 0]] = 1.0
    q_cnt = float(Q.sum())
    if q_cnt < 1.0:
        return None
    cc = sfft.irfft2(sfft.rfft2(Q, (index.ny, index.nx), workers=1) * index.ft, (index.ny, index.nx), workers=1)
    return cc / np.float32(q_cnt), q_min, R


def _top_peaks_2d(arr: np.ndarray, k: int = 3, min_sep: int = 12, mask_window: np.ndarray | None = None):
    h, w = arr.shape
    # Detect local maxima on the unmasked map before applying `mask_window` so cut rim shoulders cannot waste ICP slots.
    mx = ndimage.maximum_filter(arr, size=3, mode="wrap")
    cond = (arr == mx) & (arr > 0.0)
    if mask_window is not None:
        cond &= mask_window
    ii, jj = np.nonzero(cond)
    if len(ii) == 0:
        return []
    vals = arr[ii, jj]
    order = np.argsort(vals)[::-1]
    peaks = []
    sep2 = min_sep * min_sep
    for idx in order:
        iy, ix = int(ii[idx]), int(jj[idx])
        v = float(vals[idx])
        ok = True
        for _, py, px in peaks:
            dy = min(abs(iy - py), h - abs(iy - py))
            dx = min(abs(ix - px), w - abs(ix - px))
            if dy * dy + dx * dx < sep2:
                ok = False
                break
        if ok:
            peaks.append((v, iy, ix))
            if len(peaks) >= k:
                break
    return peaks


def icp_refine(index: CityIndex, cr: np.ndarray, s: float, R: np.ndarray, t: np.ndarray):
    """Iterative similarity ICP refining `(s, R, t)` against `index.tree`."""
    s_init = s
    for cut in (300.0, 180.0, 110.0, 70.0, 50.0):
        q = cr @ (s * R.T) + t
        d, idx = index.tree.query(q)
        m = d < cut
        if int(m.sum()) < 12:
            break
        s_new, R_new, t_new = fit_similarity(cr[m], index.t_xy[idx[m]])
        if 0.85 <= s_new / s <= 1.18 and 0.75 <= s_new / s_init <= 1.35:
            s, R, t = s_new, R_new, t_new
    q = cr @ (s * R.T) + t
    d, _ = index.tree.query(q)
    in_m = d < 80.0
    n_in = int(in_m.sum())
    in_med = float(np.median(d[in_m])) if n_in > 0 else 80.0
    return s, R, t, float(np.median(d)), float(in_m.mean()), n_in, in_med


def search_sheet(
    index: CityIndex,
    cr: np.ndarray,
    c0: np.ndarray,
    s_center: float,
    ang_center_deg: float,
    scale_mults,
    ang_offsets_deg,
    compat_fn=None,
    max_icp: int = 32,
) -> list[tuple[float, SheetAnchor, float]]:
    """Search `(scale, angle, shift)` of one sheet against `index` and refine top FFT peaks by ICP.
    Returns `[(score, SheetAnchor, raw_fft_v)]` sorted best-first and spatially deduplicated AFTER ICP."""
    raw = []
    for da in ang_offsets_deg:
        ang = math.radians(ang_center_deg + da)
        for sm in scale_mults:
            sc = s_center * float(sm)
            got = _sheet_fft_map(index, cr, c0, ang, sc)
            if got is None:
                continue
            sc_map, q_min, R = got
            mw = None
            if compat_fn is not None:
                cx_g = (index.t_min[0] - q_min[0]) - index.sx_grid * index.bin_ft
                cy_g = (index.t_min[1] - q_min[1]) - index.sy_grid * index.bin_ft
                mw = compat_fn(cx_g, cy_g, sc)
                if not np.any(mw):
                    continue
            for v, iy, ix in _top_peaks_2d(sc_map, k=5, min_sep=12, mask_window=mw):
                sy = iy if iy < index.wrap_y else iy - index.ny
                sx = ix if ix < index.wrap_x else ix - index.nx
                t_init = index.t_min - q_min - np.array([sx, sy], dtype=np.float64) * index.bin_ft - sc * (R @ c0)
                raw.append((v, sc, ang, R, t_init))
    raw.sort(key=lambda x: x[0], reverse=True)

    # Deduplicate only near-identical (centre, scale, angle) before ICP so a wrong-scale FFT peak never blocks
    # the true scale at the same location.
    tested = []
    refined = []
    for v, sc, ang, R, t_init in raw:
        cen = c0 @ (sc * R.T) + t_init
        if any(
            float(np.hypot(*(cen - tc))) < 400.0
            and abs(math.log(sc / ts)) < 0.04
            and abs(((ang - ta + math.pi) % (2.0 * math.pi)) - math.pi) < math.radians(2.0)
            for tc, ts, ta in tested
        ):
            continue
        tested.append((cen, sc, ang))
        s_r, R_r, t_r, med, hit80, n_in, in_med = icp_refine(index, cr, sc, R, t_init)
        cen_r = c0 @ (s_r * R_r.T) + t_r
        if compat_fn is not None:
            ok_c = compat_fn(np.array([cen_r[0]]), np.array([cen_r[1]]), s_r)
            if not bool(ok_c[0]):
                if len(tested) >= max_icp:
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
            hit80=hit80,
            n_in=n_in,
            inlier_med_ft=in_med,
        )
        score = hit80 * math.sqrt(max(n_in, 1)) / max(med, 15.0)
        refined.append((score, anc, v))
        if len(tested) >= max_icp:
            break

    refined.sort(key=lambda x: x[0], reverse=True)
    uniq = []
    for item in refined:
        if all(float(np.hypot(*(item[1].centre_ft - u[1].centre_ft))) > 800.0 for u in uniq):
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
    def _anchor_ok(anc: SheetAnchor) -> bool:
        return (
            anc.hit80 >= MIN_HIT80
            and anc.n_in >= MIN_INLIERS
            and anc.med_ft <= MAX_MED_FT
            and anc.inlier_med_ft <= MAX_INLIER_MED_FT
        )

    s_base0 = STREET_ROW_FT / max(med_w, 1.0)
    dense = [sh for sh in sorted(g, key=lambda s: len(cr_by[s]), reverse=True) if len(cr_by[sh]) >= MIN_CROSSINGS][:3]
    if not dense:
        return {}

    seed_pool = []
    for sh in dense:
        s0 = s_base0 * (d_base / ds[sh])
        cs = search_sheet(
            index, cr_by[sh], c0_by[sh], s0, 0.0,
            np.linspace(0.65, 1.35, 12), (-9.0, -4.5, 0.0, 4.5, 9.0),
        )
        cs_ok = [c for c in cs if _anchor_ok(c[1])]
        if cs_ok:
            s1 = cs_ok[0][0]
            s2 = cs[1][0] if (len(cs) > 1 and cs[0][1] is cs_ok[0][1]) else (cs[0][0] if cs[0][1] is not cs_ok[0][1] else 0.0)
            distinct = s1 * (1.0 - 0.5 * s2 / max(s1, 1e-9))
            seed_pool.append((distinct, sh, cs_ok[0][1]))
            if cs_ok[0][1].hit80 >= 0.70 and cs_ok[0][1].med_ft <= 35.0 and s1 >= 1.5 * max(s2, 1e-9):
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

    def _make_compat(u_id, anbs_loc, span_u_px, min_proj=0.25):
        nb_set = {nb for nb, _ in adj[u_id]}

        def _fn(cx_g, cy_g, sc_u):
            m = np.ones(cx_g.shape, dtype=bool)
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
                m &= proj >= min_proj
            # Prevent a sparse sheet from hallucinating on top of an already-anchored non-neighbour sheet
            for other, anc_o in chosen.items():
                if other in nb_set:
                    continue
                sp_o = span_by[other] * anc_o.scale
                d_o = np.hypot(cx_g - anc_o.centre_ft[0], cy_g - anc_o.centre_ft[1])
                m &= d_o >= 0.35 * min(sp_u, sp_o)
            return m

        return _fn

    tried_deg: dict[str, int] = {}
    while True:
        frontier = []
        for u in g:
            if u in chosen or len(cr_by[u]) < MIN_CROSSINGS:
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
        ang_off = _ang_offset_rad()
        if ang_off is not None and rs_rot is not None and u in rs_rot:
            ang_pred = math.degrees(_wrap_pi(ang_off + rs_rot[u][1]))
            ang_offsets = (-4.0, -2.0, 0.0, 2.0, 4.0)
        else:
            ang_pred = float(np.median([math.degrees(chosen[nb].angle_rad) for nb, _ in anbs]))
            ang_offsets = (-6.0, -3.0, 0.0, 3.0, 6.0)

        cfn = _make_compat(u, anbs, span_by[u], min_proj=0.25)
        cs = search_sheet(
            index, cr_by[u], c0_by[u], s_sh0, ang_pred,
            np.linspace(0.82, 1.22, 11), ang_offsets, compat_fn=cfn,
        )
        ok_cand = next((c for c in cs if _anchor_ok(c[1])), None)
        if ok_cand is None:
            # Fallback if Step 1 had a rotation outlier on `u` or `u` is a tilted diagonal section (~+-48 deg),
            # keeping the neighbour-frame compass half-plane active so `u` cannot jump across the city.
            ang_nb = float(np.median([math.degrees(chosen[nb].angle_rad) for nb, _ in anbs]))
            cs2 = search_sheet(
                index, cr_by[u], c0_by[u], s_sh0, ang_nb,
                np.linspace(0.80, 1.25, 11),
                (-54.0, -48.0, -42.0, -12.0, -9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0, 42.0, 48.0, 54.0),
                compat_fn=cfn,
            )
            ok_cand = next((c for c in cs2 if _anchor_ok(c[1])), None)
        if ok_cand is not None:
            chosen[u] = ok_cand[1]

    # Consistency prune: drop any sheet whose base-normalized scale falls outside [0.65, 1.55] of the group median.
    if len(chosen) >= 3:
        base_scales = [chosen[sh].scale * (ds[sh] / d_base) for sh in chosen]
        s_med = float(np.median(base_scales))
        for sh in list(chosen):
            sb = chosen[sh].scale * (ds[sh] / d_base)
            if not (0.65 * s_med <= sb <= 1.55 * s_med):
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
) -> dict[str, SheetAnchor]:
    """Anchor every sheet of `series` against `today.npz` (returns `{sheet: SheetAnchor}`)."""
    idx = index if index is not None else load_city_index()
    if idx is None or not joined:
        return {}
    cr_by: dict[str, np.ndarray] = {}
    c0_by: dict[str, np.ndarray] = {}
    span_by: dict[str, float] = {}
    for sh in joined:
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


ROT_KEEP_DEG = 2.5     # Keep Step-1 print-to-print rotation whenever it agrees with `today.npz` within +-2.5 deg


def anchor_rs(
    g: list[str],
    anchors: dict[str, SheetAnchor],
    rs_rot: dict[str, tuple[float, float]],
    d_base: int,
    ds: dict[str, int],
) -> dict[str, tuple[float, float]]:
    """Convert `anchors` for one group `g` into working-grid `(r, th)` relative to `g[0]` (with `rs[g[0]] == (1, 0)`).

    Preserves Step 1's print-to-print relative rotations (`rs_rot`) whenever they agree with `today.npz` within
    `ROT_KEEP_DEG` (so ICP noise from historic street shifts never leaks into Steps 2-4), substituting the anchored
    angle only when Step 1 had an actual rotation outlier.  Unanchored sheets inherit the median base scale and
    their Step-1 rotation."""
    anch = [s for s in g if s in anchors]
    if len(anch) < 2:
        return {s: rs_rot[s] for s in g}
    s_med_base = float(np.median([anchors[s].scale * (ds[s] / d_base) for s in anch]))
    diffs = [_wrap_pi(anchors[s].angle_rad - rs_rot[s][1]) for s in anch]
    ang_off = _circ_median(diffs)
    rot_tol = math.radians(ROT_KEEP_DEG)

    def _sheet_pose(s: str) -> tuple[float, float]:
        th_step1 = _wrap_pi(rs_rot[s][1] + ang_off)
        if s in anchors:
            s_sh = anchors[s].scale
            th_anc = anchors[s].angle_rad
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
) -> tuple[np.ndarray, float] | None:
    """Predicted working-px translation `t_prior` of B on A and search radius `rad_wpx` (working px) when both
    sheets are anchored; else `None`.  When `th_ba` / `r_ba` are given (the exact Step-2 rotation and scale ratio
    from `rs`), `t_prior` is anchored at sheet B's centre so small Step-1 vs ICP rotation differences stay centred."""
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
        # Re-centre t_wpx around B's working-grid centre mapped into A's working grid
        c_b_px = np.linalg.inv(anc_b.M)[:2, :2] @ (anc_b.centre_ft - anc_b.M[:2, 2])
        c_b_w = (c_b_px - (d_b - 1) / 2.0) / d_b
        c_a_px = inv_a[:2, :2] @ (anc_b.centre_ft - anc_a.M[:2, 2])
        c_a_w = (c_a_px - (d_a - 1) / 2.0) / d_a
        t_wpx = c_a_w - r_use * (join.rot(th_use) @ c_b_w)
    rad_ft = min(max(WINDOW_MIN_FT, 4.0 * max(anc_a.med_ft, anc_b.med_ft)), WINDOW_MAX_FT)
    ft_per_wpx = max(anc_a.scale * d_a, 1e-6)
    rad_wpx = max(12.0, rad_ft / ft_per_wpx)
    return t_wpx, rad_wpx


def window_pair_res(res: dict, t_prior: np.ndarray, rad_wpx: float, peak_r: int = 3) -> dict:
    """Restrict a `fourier.pair_at(..., keep_map=True)` match map to `|t - t_prior| <= rad_wpx`, re-extracting
    sub-pixel top and runner-up peaks inside the window while preserving the full-map background mean (`bg_full`)."""
    mp = res.get("map")
    if mp is None:
        return res
    sc = mp["score"]
    hp = mp["hp"]
    off = mp["off"]
    o = mp["o"]
    ag_map = mp.get("agree")
    pos_full = hp & (sc > 0)
    bg_full = float(sc[pos_full].mean()) if pos_full.any() else 0.0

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
    out["map"] = dict(mp, score=sc_w, hp=hp_w)
    out["map"].pop("agree", None)
    return out
