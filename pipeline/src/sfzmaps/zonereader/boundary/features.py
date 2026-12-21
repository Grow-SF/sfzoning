"""Run `BoundaryNet` full-sheet inference and extract era-invariant parcel-pair wall features.

Features per neighbor pair (from native-resolution predicted `P(border)` maps):
  1. Multi-radius border crossings (`TOUCH_RADII_FT`, `STREET_RADII_FT`) sampled directly in native sheet
     coordinates, weighted across overlapping sheets by local printed-ink density^4 so blank unprinted margins
     never dilute the sheet that actually prints the area.
  2. Connected-component enclosure directly on the projected 4 ft/px CNN probability grid across
     `ENCLOSURE_LEVELS` x `ENCLOSURE_CLOSE_PX`, plus distance-to-CNN-wall hats (`DIST_LEVELS`) and border
     probability means.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.special import logit

from sfzmaps import config, gpu
from sfzmaps.find import device as find_device, pages
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import grid, lots as lots_mod, page as zr_page, paths
from sfzmaps.zonereader.boundary import cuts as cuts_mod, model as model_mod

log = logging.getLogger(__name__)

TOUCH_MAX_EXT_FT = 36.0
STREET_MAX_EXT_FT = 26.0
TOUCH_RADII_FT = (5.0, 11.0, 20.0, 36.0)
STREET_RADII_FT = (2.0, 8.0, 16.0, 26.0)
MAX_STREET_FT = 300.0
INFER_STEP_PX = 2
INFER_MAX_PER_PAIR = 48
ENCLOSURE_LEVELS = (0.08, 0.16, 0.28, 0.45)
ENCLOSURE_CLOSE_PX = (0, 2, 5)          # 0, 8 ft, 20 ft closing radius on 4 ft/px grid
DIST_LEVELS = (0.15, 0.35)


def infer_series_maps(
    series: str,
    q_name: str,
    model_dir: Path,
    maps_dir: Path,
    device: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Infer uint8 boundary probability PNGs for all sheets of `series` using fold `q_name`."""
    dev = device or find_device.default_device()
    out_dir = Path(maps_dir) / q_name
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_names = paths.sheet_names(series)
    todo = [s for s in sheet_names if overwrite or not (out_dir / f"{s}.png").is_file()]
    if not todo:
        return out_dir

    ckpt = Path(model_dir) / f"boundary_{q_name}.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"missing boundary model {ckpt}: run `sfzmaps zonereader boundary`")

    t0 = time.perf_counter()
    with gpu.gpu_turn(exclusive=True, device=dev):
        net = model_mod.load_checkpoint(ckpt, device=dev)
        for sheet in todo:
            lum = pages.load_scan((series, sheet))
            h, w = lum.shape
            keep = pages.load_keep((series, sheet), (h, w))
            f = np.load(paths.FIND_SHEETS_DIR / series / f"{sheet}.npz")
            street = f["street"].astype(np.float32) / 255.0
            edge = f["edge"].astype(np.float32) / 255.0
            prob = model_mod.read_page(net, lum, street, edge, keep, dev)
            u8 = np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)
            Image.fromarray(u8).save(out_dir / f"{sheet}.png")
    log.info("inferred %d sheets for %s (%s) in %.1fs", len(todo), series, q_name, time.perf_counter() - t0)
    return out_dir


def extract_pair_crossings(lots: lots_mod.Lots) -> dict:
    """Extract evenly-spaced world crossings for every neighbor pair in `lots`."""
    t0 = time.perf_counter()
    border = cuts_mod.Border(lots)
    first, second = border.px_pairs()
    pair_id = border.pair[first]
    r1, c1 = border.rows[first], border.cols[first]
    r2, c2 = border.rows[second], border.cols[second]

    order = np.argsort(pair_id, kind="stable")
    pid_s = pair_id[order]
    _, starts, counts = np.unique(pid_s, return_index=True, return_counts=True)
    picks = []
    for st, cnt in zip(starts, counts):
        n_pick = min(INFER_MAX_PER_PAIR, max(1, (int(cnt) + INFER_STEP_PX - 1) // INFER_STEP_PX))
        if n_pick >= cnt:
            picks.append(np.arange(st, st + cnt, dtype=np.int64))
        else:
            picks.append(st + np.linspace(0, cnt - 1, n_pick, dtype=np.int64))
    sel = order[np.concatenate(picks)] if picks else np.empty(0, np.int64)

    idx = ndimage.distance_transform_edt(lots.lot < 0, return_distances=False, return_indices=True)
    r1s, c1s, r2s, c2s = r1[sel], c1[sel], r2[sel], c2[sel]
    ar, ac = idx[0][r1s, c1s], idx[1][r1s, c1s]
    br, bc = idx[0][r2s, c2s], idx[1][r2s, c2s]
    del idx

    is_street = ~((lots.lot[r1s, c1s] >= 0) & (lots.lot[r2s, c2s] >= 0))
    pid = pair_id[sel]

    wa = grid.to_map(np.stack([ac + 0.5, ar + 0.5], axis=-1))
    wb = grid.to_map(np.stack([bc + 0.5, br + 0.5], axis=-1))
    delta = wb - wa
    d_ft = np.hypot(delta[:, 0], delta[:, 1])

    valid = (d_ft > 0.5) & ((~is_street) | (d_ft <= MAX_STREET_FT))
    wa, wb, delta, d_ft = wa[valid], wb[valid], delta[valid], d_ft[valid]
    is_street, pid = is_street[valid], pid[valid]

    u = delta / d_ft[:, None]
    mid = 0.5 * (wa + wb)
    w0 = np.empty_like(wa)
    w1 = np.empty_like(wb)
    half_len_ft = np.empty(len(wa), dtype=np.float32)
    core_half_ft = np.empty(len(wa), dtype=np.float32)

    m = ~is_street
    w0[m] = mid[m] - TOUCH_MAX_EXT_FT * u[m]
    w1[m] = mid[m] + TOUCH_MAX_EXT_FT * u[m]
    half_len_ft[m] = TOUCH_MAX_EXT_FT
    core_half_ft[m] = 0.0

    m = is_street
    w0[m] = wa[m] - STREET_MAX_EXT_FT * u[m]
    w1[m] = wb[m] + STREET_MAX_EXT_FT * u[m]
    half_len_ft[m] = 0.5 * d_ft[m] + STREET_MAX_EXT_FT
    core_half_ft[m] = 0.5 * d_ft[m]

    log.info("extracted %d crossings for %d pairs in %.1fs", len(pid), len(lots.a), time.perf_counter() - t0)
    return {
        "w0": w0,
        "w1": w1,
        "half_len_ft": half_len_ft,
        "core_half_ft": core_half_ft,
        "is_street": is_street,
        "pair": pid.astype(np.int32),
        "border": border,
    }


def score_crossings_on_maps(series: str, maps_dir: Path, crossings: dict, n_pairs: int) -> np.ndarray:
    """Sample predicted `P(border)` maps at 4 nested crossing radii directly in native sheet coordinates."""
    t0 = time.perf_counter()
    w0, w1 = crossings["w0"], crossings["w1"]
    wmid = 0.5 * (w0 + w1)
    half_len = crossings["half_len_ft"]
    core_half = crossings["core_half_ft"]
    is_street = crossings["is_street"]
    pair = crossings["pair"]
    n_c = len(pair)
    n_r = len(TOUCH_RADII_FT)

    sum_pcross = np.zeros((n_c, n_r), dtype=np.float64)
    sum_pmax = np.zeros((n_c, n_r), dtype=np.float64)
    cov_w = np.zeros(n_c, dtype=np.float64)

    r_touch = np.array(TOUCH_RADII_FT, dtype=np.float32)[None, :]
    r_street = np.array(STREET_RADII_FT, dtype=np.float32)[None, :]
    lim_ft = np.where(is_street[:, None], core_half[:, None] + r_street, r_touch)

    for sheet in paths.sheet_names(series):
        folder = config.DATA_DIR / "warp" / series / sheet
        tr = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
        prob_u8 = np.asarray(Image.open(Path(maps_dir) / f"{sheet}.png"))
        ph, pw = prob_u8.shape
        lum = pages.load_scan((series, sheet))
        keep = pages.load_keep((series, sheet), (ph, pw))
        prob = prob_u8.astype(np.float32) / 255.0
        dens_map = cuts_mod.local_ink_density(lum, keep)

        corners_px = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph],
                               [pw / 2, 0], [pw / 2, ph], [0, ph / 2], [pw, ph / 2]], float)
        corners_w = tr.to_world(corners_px)
        xmin, ymin = corners_w.min(axis=0) - 200.0
        xmax, ymax = corners_w.max(axis=0) + 200.0

        idx = np.flatnonzero((wmid[:, 0] >= xmin) & (wmid[:, 0] <= xmax) &
                             (wmid[:, 1] >= ymin) & (wmid[:, 1] <= ymax))
        if len(idx) == 0:
            continue

        p0 = tr.grid_to_pixel(w0[idx], (ph, pw))
        p1 = tr.grid_to_pixel(w1[idx], (ph, pw))
        pm = 0.5 * (p0 + p1)
        finite = np.isfinite(p0).all(axis=1) & np.isfinite(p1).all(axis=1)

        def in_keep(pts):
            pts_safe = np.where(finite[:, None], pts, 0.0)
            xi = np.rint(pts_safe[:, 0]).astype(np.int64)
            yi = np.rint(pts_safe[:, 1]).astype(np.int64)
            ok = finite & (xi >= 0) & (xi < pw) & (yi >= 0) & (yi < ph)
            return ok & keep[np.clip(yi, 0, ph - 1), np.clip(xi, 0, pw - 1)]

        ok = finite & in_keep(p0) & in_keep(p1) & in_keep(pm)
        sel = idx[ok]
        if len(sel) == 0:
            continue
        p0_s, p1_s = p0[ok], p1[ok]
        pm_s = 0.5 * (p0_s + p1_s)
        dx = p1_s[:, 0] - p0_s[:, 0]
        dy = p1_s[:, 1] - p0_s[:, 1]
        steps = np.clip(np.ceil(np.maximum(np.abs(dx), np.abs(dy))).astype(np.int32) + 1, 2, 512)

        d0 = dens_map[np.clip(np.rint(p0_s[:, 1]).astype(np.int64), 0, ph - 1),
                      np.clip(np.rint(p0_s[:, 0]).astype(np.int64), 0, pw - 1)]
        dm = dens_map[np.clip(np.rint(pm_s[:, 1]).astype(np.int64), 0, ph - 1),
                      np.clip(np.rint(pm_s[:, 0]).astype(np.int64), 0, pw - 1)]
        d1 = dens_map[np.clip(np.rint(p1_s[:, 1]).astype(np.int64), 0, ph - 1),
                      np.clip(np.rint(p1_s[:, 0]).astype(np.int64), 0, pw - 1)]
        sh_w = (np.minimum(np.minimum(d0, dm), d1).astype(np.float64) ** 4) + 1e-10

        hl_s = half_len[sel]
        lim_s = lim_ft[sel]

        chunk = 100_000
        for s0 in range(0, len(sel), chunk):
            s1 = min(s0 + chunk, len(sel))
            st = steps[s0:s1]
            max_l = int(st.max())
            j = np.arange(max_l, dtype=np.float32)[None, :]
            valid = j < st[:, None]
            u = np.clip(j / np.maximum(st - 1, 1).astype(np.float32)[:, None], 0.0, 1.0)
            xs = np.clip(np.rint(p0_s[s0:s1, 0:1] + u * dx[s0:s1, None]).astype(np.int64), 0, pw - 1)
            ys = np.clip(np.rint(p0_s[s0:s1, 1:2] + u * dy[s0:s1, None]).astype(np.int64), 0, ph - 1)
            pv = prob[ys, xs]
            dist_mid_ft = np.abs(2.0 * u - 1.0) * hl_s[s0:s1, None]

            sl = sel[s0:s1]
            ww = sh_w[s0:s1]
            for ri in range(n_r):
                in_r = valid & (dist_mid_ft <= lim_s[s0:s1, ri:ri + 1])
                wp = np.where(in_r, pv, 0.0)
                pc = -np.expm1(np.log1p(-np.clip(wp, 0.0, 1.0 - 1e-6)).sum(axis=1))
                pmx = wp.max(axis=1)
                sum_pcross[sl, ri] += pc * ww
                sum_pmax[sl, ri] += pmx * ww
            cov_w[sl] += ww

    has = cov_w > 0
    denom_c = np.maximum(cov_w, 1e-12)[:, None]
    pcross = np.where(has[:, None], sum_pcross / denom_c, 0.0)
    pmax = np.where(has[:, None], sum_pmax / denom_c, 0.0)

    cnt_pair = np.bincount(pair[has], minlength=n_pairs).astype(np.float64)
    has_pair = (cnt_pair > 0).astype(np.float32)
    denom_p = np.maximum(cnt_pair, 1.0)
    p_has = pair[has]

    def pair_q(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(p_has) == 0:
            z = np.zeros(n_pairs, dtype=np.float32)
            return z, z, z
        v_has = vals[has]
        ord_p = np.lexsort((v_has, p_has))
        p_s, v_s = p_has[ord_p], v_has[ord_p]
        u_p, st, cnt = np.unique(p_s, return_index=True, return_counts=True)
        q25 = np.zeros(n_pairs, dtype=np.float32)
        q50 = np.zeros(n_pairs, dtype=np.float32)
        q75 = np.zeros(n_pairs, dtype=np.float32)
        q25[u_p] = v_s[st + ((cnt - 1) * 1) // 4]
        q50[u_p] = v_s[st + ((cnt - 1) * 2) // 4]
        q75[u_p] = v_s[st + ((cnt - 1) * 3) // 4]
        return q25, q50, q75

    feat_cols = [np.ones(n_pairs, dtype=np.float32), has_pair]
    for ri in range(n_r):
        pc_r = pcross[:, ri]
        pm_r = pmax[:, ri]
        m_pc = np.bincount(p_has, weights=pc_r[has], minlength=n_pairs) / denom_p
        m_pm = np.bincount(p_has, weights=pm_r[has], minlength=n_pairs) / denom_p
        lo_c = logit(np.clip(pc_r[has], 1e-4, 1.0 - 1e-4))
        m_lo = np.bincount(p_has, weights=lo_c, minlength=n_pairs) / denom_p
        f50 = np.bincount(p_has, weights=(pc_r[has] > 0.5), minlength=n_pairs) / denom_p
        q25, q50, q75 = pair_q(pc_r)
        feat_cols.extend([
            m_pc.astype(np.float32),
            logit(np.clip(m_pc, 1e-4, 1.0 - 1e-4)).astype(np.float32),
            m_pm.astype(np.float32),
            m_lo.astype(np.float32),
            f50.astype(np.float32),
            q25,
            q50,
            q75,
            logit(np.clip(q50, 1e-4, 1.0 - 1e-4)).astype(np.float32),
        ])

    feats = np.stack(feat_cols, axis=1)
    log.info("scored multi-radius crossings %s for %s in %.1fs", feats.shape, series, time.perf_counter() - t0)
    return feats


def project_prob_grid(series: str, maps_dir: Path, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Project native-resolution CNN `P(border)` sheets onto the 4 ft/px grid (weighted via dens^4)."""
    t0 = time.perf_counter()
    num = np.zeros(shape, dtype=np.float32)
    den = np.zeros(shape, dtype=np.float32)
    mapped = np.zeros(shape, dtype=bool)

    for sheet in paths.sheet_names(series):
        folder = config.DATA_DIR / "warp" / series / sheet
        tr = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
        prob_u8 = np.asarray(Image.open(Path(maps_dir) / f"{sheet}.png"))
        ph, pw = prob_u8.shape
        lum = pages.load_scan((series, sheet))
        keep = pages.load_keep((series, sheet), (ph, pw))
        prob = prob_u8.astype(np.float32) / 255.0
        prob_hi = cv2.dilate(prob, np.ones((3, 3), np.uint8))
        dens_map = cuts_mod.local_ink_density(lum, keep)

        quad = zr_page.crop_quad(keep)
        box = zr_page.grid_box(tr, quad, shape)
        for rows, cols, on, yi, xi in zr_page.sheet_px(tr, keep, shape, box):
            if not on.any():
                continue
            y_on, x_on = yi[on], xi[on]
            w = (dens_map[y_on, x_on] ** 4) + 1e-10
            p = prob_hi[y_on, x_on]
            sub_n = num[rows, cols]
            sub_d = den[rows, cols]
            sub_m = mapped[rows, cols]
            sub_n[on] += p * w
            sub_d[on] += w
            sub_m[on] = True

    prob_grid = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)
    log.info("projected prob grid for %s in %.1fs", series, time.perf_counter() - t0)
    return prob_grid, mapped


def grid_enclosure_and_dist_features(
    lots: lots_mod.Lots,
    border: cuts_mod.Border,
    prob_grid: np.ndarray,
    mapped: np.ndarray,
) -> np.ndarray:
    """Connected-component enclosure and distance-to-wall hats directly on the CNN probability grid."""
    n_pairs = len(lots.a)
    cols = []

    limit = cuts_mod.city_limit(mapped)
    inside_lot = lots.lot >= 0
    lot_at = lots.lot[inside_lot]

    def place_lots(region: np.ndarray, n_reg: int) -> np.ndarray:
        reg_at = region[inside_lot]
        ok = reg_at > 0
        if not ok.any():
            return np.zeros(lots.n, dtype=np.int32)
        keys = lot_at[ok].astype(np.int64) * n_reg + reg_at[ok].astype(np.int64)
        u, cnt = np.unique(keys, return_counts=True)
        l_u = u // n_reg
        r_u = (u % n_reg).astype(np.int32)
        ord_c = np.lexsort((-cnt, l_u))
        l_s, r_s = l_u[ord_c], r_u[ord_c]
        first = np.empty(len(l_s), dtype=bool)
        first[0] = True
        first[1:] = l_s[1:] != l_s[:-1]
        out = np.zeros(lots.n, dtype=np.int32)
        out[l_s[first]] = r_s[first]
        return out

    for thr in ENCLOSURE_LEVELS:
        wall0 = (limit | (prob_grid >= thr)).astype(np.uint8)
        for close_r in ENCLOSURE_CLOSE_PX:
            if close_r > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_r + 1, 2 * close_r + 1))
                wall = cv2.morphologyEx(wall0, cv2.MORPH_CLOSE, k)
            else:
                wall = wall0
            n_reg, region = cv2.connectedComponents(((wall == 0) & mapped).view(np.uint8), connectivity=4)
            reg_lot = place_lots(region, n_reg)
            ra, rb = reg_lot[lots.a], reg_lot[lots.b]
            cols.append(((ra > 0) & (rb > 0) & (ra != rb)).astype(np.float32)[:, None])

    for thr in DIST_LEVELS:
        hit = (prob_grid >= thr) & mapped
        if hit.any():
            dist_ft = cv2.distanceTransform((~hit).view(np.uint8), cv2.DIST_L2, 5) * float(grid.FT_PER_PX)
            bd = dist_ft[border.rows, border.cols]
            H = cuts_mod.hats(bd, cuts_mod.DISTANCE_KNOTS)
            for j in range(H.shape[1]):
                cols.append(border.mean(H[:, j]).astype(np.float32)[:, None])
        else:
            cols.append(np.zeros((n_pairs, len(cuts_mod.DISTANCE_KNOTS)), dtype=np.float32))

    for ksz in (1, 3, 7):
        pg = prob_grid if ksz == 1 else cv2.dilate(prob_grid, np.ones((ksz, ksz), np.uint8))
        cols.append(border.mean(pg[border.rows, border.cols]).astype(np.float32)[:, None])

    return np.concatenate(cols, axis=1).astype(np.float32)


def extract_all_cnn_features(series: str, maps_dir: Path, lots: lots_mod.Lots, crossings: dict) -> np.ndarray:
    """All era-invariant CNN wall features (multi-radius crossings + CNN enclosure + distance hats)."""
    f_cross = score_crossings_on_maps(series, maps_dir, crossings, len(lots.a))
    prob_grid, mapped = project_prob_grid(series, maps_dir, lots.lot.shape)
    f_enc = grid_enclosure_and_dist_features(lots, crossings["border"], prob_grid, mapped)
    return np.concatenate([f_cross, f_enc], axis=1).astype(np.float32)
