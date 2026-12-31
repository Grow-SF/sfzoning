"""Content-aware learned pairwise MRF seam solver for sheet stitching (`sfzmaps.seam`).

Many historic map books (1960–1975 zoning and 1972–2000 height maps) draw 2–10 blocks of unzoned
surrounding street context outside each sheet's thick section boundary.  Resolving overlaps by
global registration score (`draw_order`) alone lets a higher-ranked sheet's unzoned context
overwrite a neighbour's zoning borders and codes.

Instead of hand-tuned thresholds or magic MRF weights, `fit_seam_model` learns every parameter
directly from existing warped sheets with zero hand labels:
  1. Native-resolution stroke half-width (`cv2.distanceTransform` in EPSG:2227 feet before any
     downsampling) projected onto a smooth log-Gaussian basis (`HW_BASIS_FT`, 7 channels total).
  2. Ground-truth overlap ownership on `2000-digital-height` projected from `2000-digital-zoning`
     (which shares the exact 13-sheet partition without unzoned context margins).
  3. Convex L-BFGS-B conditional log-likelihood fits the 7 excess-stroke unary weights `w_unary`,
     and non-negative L-BFGS-B logistic regression on the same 7 shared-stroke channels fits
     `w_shared` (which automatically identifies the thick section boundary stroke band).
  4. 4-fold held-out sheet cross-validation on `2000-digital-height` selects the Potts MRF
     smoothness scale `lam_base` and boundary-attenuation ratio `lam_min_ratio`, recording exact
     out-of-fold overlap accuracy in `data/stitch/seam_model.json`.

At stitch time (`solve_owned_regions`), exact submodular alpha-expansion (`SimpleMaxFlow`) solves
sheet ownership over multi-sheet overlap regions (initialized to `draw_order`, so symmetric
overlaps preserve registration priority) and returns strictly pairwise-disjoint vector Shapely
polygons preserving each sheet's exact footprint outside overlaps.
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from sfzmaps import config

log = logging.getLogger(__name__)

SEAM_MODEL_VERSION = 1
SEAM_GRID_FT = 16.0
HW_BASIS_FT = (3.0, 5.0, 7.0, 10.0, 15.0)
HW_LOG_SIGMA = 0.35
INK_BIN_CUTOFF = 0.35
# Linear grayscale ink ramp matching `warp.PAPER_GRAY` / `warp.RAMP_GRAY` (used only as fallback
# when a paper raster has no sibling `warped.tif`, avoiding a dependency on `sfzmaps.warp`).
_PAPER_GRAY = 200.0
_RAMP_GRAY = 50.0

# Training series (produced by upstream `warp-<S>` stages, zero hand labels)
TRAIN_BOUNDARY_SERIES = "2000-digital-height"
TRAIN_LABEL_SERIES = "2000-digital-zoning"
CV_FOLDS = 4
LAM_GRID = (2.0, 8.0, 32.0, 64.0)
MIN_RATIO_GRID = (0.01, 0.05)


def model_path() -> Path:
    """Path to the fitted seam model JSON (`data/stitch/seam_model.json`)."""
    return config.DATA_DIR / "stitch" / "seam_model.json"


@dataclass(frozen=True)
class SeamModel:
    """Serialized learned pairwise conditional-logit + Potts MRF seam model."""
    version: int
    grid_ft: float
    hw_basis_ft: tuple[float, ...]
    w_unary: tuple[float, ...]
    w_shared: tuple[float, ...]
    lam_base: float
    lam_min_ratio: float
    metrics: dict

    def __post_init__(self) -> None:
        if self.version != SEAM_MODEL_VERSION:
            raise ValueError(
                f"seam model version {self.version!r} != {SEAM_MODEL_VERSION}; retrain with `sfzmaps seam-model`"
            )
        if not (math.isfinite(self.grid_ft) and self.grid_ft > 0.0):
            raise ValueError(f"seam model grid_ft must be positive and finite, got {self.grid_ft!r}")
        if not self.hw_basis_ft or not all(math.isfinite(v) and v > 0.0 for v in self.hw_basis_ft):
            raise ValueError("seam model hw_basis_ft must be non-empty positive finite floats")
        n_ch = 2 + len(self.hw_basis_ft)
        if len(self.w_unary) != n_ch:
            raise ValueError(f"seam model w_unary length {len(self.w_unary)} != expected {n_ch}")
        if len(self.w_shared) != n_ch:
            raise ValueError(f"seam model w_shared length {len(self.w_shared)} != expected {n_ch}")
        if not all(math.isfinite(v) for v in self.w_unary):
            raise ValueError("seam model w_unary contains non-finite values")
        if not all(math.isfinite(v) for v in self.w_shared):
            raise ValueError("seam model w_shared contains non-finite values")
        if not (math.isfinite(self.lam_base) and self.lam_base >= 0.0):
            raise ValueError(f"seam model lam_base must be >= 0 and finite, got {self.lam_base!r}")
        if not (math.isfinite(self.lam_min_ratio) and 0.0 <= self.lam_min_ratio <= 1.0):
            raise ValueError(
                f"seam model lam_min_ratio must be in [0, 1], got {self.lam_min_ratio!r}"
            )

    def to_json(self) -> dict:
        d = asdict(self)
        for k in ("hw_basis_ft", "w_unary", "w_shared"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_json(cls, d: dict) -> "SeamModel":
        if int(d.get("version", 0)) != SEAM_MODEL_VERSION:
            raise ValueError(
                f"seam model version {d.get('version')!r} != {SEAM_MODEL_VERSION}; retrain with `sfzmaps seam-model`"
            )
        return cls(
            version=int(d["version"]),
            grid_ft=float(d["grid_ft"]),
            hw_basis_ft=tuple(float(v) for v in d["hw_basis_ft"]),
            w_unary=tuple(float(v) for v in d["w_unary"]),
            w_shared=tuple(float(v) for v in d["w_shared"]),
            lam_base=float(d["lam_base"]),
            lam_min_ratio=float(d["lam_min_ratio"]),
            metrics=dict(d.get("metrics") or {}),
        )


def load_model(path: Path | None = None) -> SeamModel | None:
    """Load the fitted `SeamModel` from `path` (default `model_path()`), or `None` if absent."""
    p = model_path() if path is None else Path(path)
    if not p.is_file():
        return None
    return SeamModel.from_json(json.loads(p.read_text()))


def save_model(model: SeamModel, path: Path | None = None) -> Path:
    """Write `model` atomically as JSON to `path` (default `model_path()`)."""
    p = model_path() if path is None else Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(model.to_json(), indent=2, sort_keys=True, allow_nan=False) + "\n")
    os.replace(tmp, p)
    return p


def _paper_ink_fallback(rgba) -> object:
    """Extract normalized `[0, 1]` ink darkness from an opaque (tinted or white) paper RGBA array
    without running color Otsu or importing `sfzmaps.warp`."""
    import numpy as np

    inside = rgba[3] > 128 if rgba.shape[0] >= 4 else np.ones(rgba.shape[1:], dtype=bool)
    if rgba.shape[0] >= 3:
        gray = (
            0.299 * rgba[0].astype(np.float32)
            + 0.587 * rgba[1].astype(np.float32)
            + 0.114 * rgba[2].astype(np.float32)
        )
    else:
        gray = rgba[0].astype(np.float32)
    if not inside.any():
        return np.zeros(gray.shape, dtype=np.float32)
    # Normalize paper cream tint back to white (255) so the grayscale ramp matches `warped.tif`.
    paper_lum = float(np.percentile(gray[inside], 95))
    gray_norm = np.clip(gray * (255.0 / max(paper_lum, 1.0)), 0.0, 255.0)
    ink_f = np.clip((_PAPER_GRAY - gray_norm) / _RAMP_GRAY, 0.0, 1.0)
    ink_f[~inside] = 0.0
    return ink_f.astype(np.float32)


def native_sheet_channels(
    path: Path,
    paper: bool,
    hw_basis_ft: tuple[float, ...] = HW_BASIS_FT,
    *,
    bounds: tuple[float, float, float, float] | None = None,
    pad_ft: float = 0.0,
):
    """Measure continuous stroke half-width at native raster resolution (zero downsampling before
    `distanceTransform`) and return `(channels (C, H, W) float32, transform, crs)`:
      - ch 0: ink darkness in `[0, 1]`
      - ch 1..K: `ink * exp(-0.5 * ((log(hw) - log(b)) / HW_LOG_SIGMA)^2)` for `b` in `hw_basis_ft`
      - ch K+1: `ink * 0.25 * log1p(hw)` (unbounded thick-stroke tail for solid fills)

    When `bounds` is provided (`(minx, miny, maxx, maxy)` in the raster's CRS), only the overlapping
    pixel window padded by `pad_ft` is decoded and transformed.
    """
    import cv2
    import numpy as np
    import rasterio
    from rasterio.windows import Window, from_bounds

    n_ch = 2 + len(hw_basis_ft)
    with rasterio.open(path) as ds:
        res = float(ds.res[0])
        src_crs = ds.crs
        if bounds is not None and (src_crs is None or src_crs == rasterio.crs.CRS.from_user_input(config.WORK_CRS)):
            bx0, by0, bx1, by1 = bounds
            pad = max(float(pad_ft), 24.0)
            win = from_bounds(bx0 - pad, by0 - pad, bx1 + pad, by1 + pad, transform=ds.transform)
            win = win.round_offsets().round_lengths()
            col_off = max(0, int(win.col_off))
            row_off = max(0, int(win.row_off))
            col_end = min(ds.width, int(win.col_off + win.width))
            row_end = min(ds.height, int(win.row_off + win.height))
            if col_end <= col_off or row_end <= row_off:
                return np.zeros((n_ch, 1, 1), dtype=np.float32), ds.transform, src_crs
            win = Window(col_off, row_off, col_end - col_off, row_end - row_off)
            src_tf = ds.window_transform(win)
            if not paper and ds.count >= 4:
                ink_f = ds.read(4, window=win).astype(np.float32) * (1.0 / 255.0)
            else:
                ink_f = _paper_ink_fallback(ds.read(window=win))
        else:
            src_tf = ds.transform
            if not paper and ds.count >= 4:
                ink_f = ds.read(4).astype(np.float32) * (1.0 / 255.0)
            else:
                ink_f = _paper_ink_fallback(ds.read())

    chs = np.zeros((n_ch, *ink_f.shape), dtype=np.float32)
    chs[0] = ink_f
    ink_bin = (ink_f > INK_BIN_CUTOFF).astype(np.uint8)
    if not ink_bin.any():
        return chs, src_tf, src_crs

    hw = cv2.distanceTransform(ink_bin, cv2.DIST_L2, 5) * res
    # Propagate centerline half-width across stroke body (~6 ft radius) at native resolution
    k_dil = max(3, int(round(12.0 / max(res, 0.5))) | 1)
    hw_body = cv2.dilate(hw, np.ones((k_dil, k_dil), np.uint8))

    # Evaluate log/exp basis strictly on inked pixels (~8% of sheet) for ~10x faster channel build
    nz = ink_bin > 0
    hw_nz = hw_body[nz]
    ink_nz = ink_f[nz]
    log_hw = np.log(np.maximum(hw_nz, 0.5))
    inv_2s2 = 0.5 / (HW_LOG_SIGMA * HW_LOG_SIGMA)
    for k, b in enumerate(hw_basis_ft, start=1):
        chs[k, nz] = ink_nz * np.exp(-inv_2s2 * (log_hw - math.log(b)) ** 2)
    chs[n_ch - 1, nz] = ink_nz * (np.log1p(hw_nz) * 0.25)
    return chs, src_tf, src_crs


def extract_overlap_features(
    series: str,
    order: list[str],
    fps: dict,
    paper: bool,
    *,
    grid_ft: float = SEAM_GRID_FT,
    hw_basis_ft: tuple[float, ...] = HW_BASIS_FT,
) -> dict | None:
    """Extract per-sheet excess-stroke features and shared-boundary channels on a common seam grid.

    Returns `None` when no two sheets in `order` intersect.  When `paper=True`, reads ink from the
    sibling `warped.tif` whenever present so ink and paper layers solve on the exact same signal.
    """
    import cv2
    import numpy as np
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from rasterio.warp import reproject
    from shapely.ops import unary_union

    from sfzmaps import stitch

    work_crs = CRS.from_user_input(config.WORK_CRS)

    k_sheets = len(order)
    if k_sheets <= 1:
        return None

    has_overlap = False
    for i in range(k_sheets):
        if fps[order[i]].is_empty:
            continue
        for j in range(i + 1, k_sheets):
            if not fps[order[j]].is_empty and fps[order[i]].intersects(fps[order[j]]):
                has_overlap = True
                break
        if has_overlap:
            break
    if not has_overlap:
        return None

    non_empty = [fps[s] for s in order if not fps[s].is_empty]
    minx, miny, maxx, maxy = unary_union(non_empty).bounds
    gft = min(float(grid_ft), max(1.0, min(maxx - minx, maxy - miny) / 20.0))

    minx = math.floor(minx / gft) * gft - 2 * gft
    miny = math.floor(miny / gft) * gft - 2 * gft
    maxx = math.ceil(maxx / gft) * gft + 2 * gft
    maxy = math.ceil(maxy / gft) * gft + 2 * gft
    w = max(1, int(round((maxx - minx) / gft)))
    h = max(1, int(round((maxy - miny) / gft)))
    dst_tf = from_origin(minx, maxy, gft, gft)

    cover = np.zeros((k_sheets, h, w), dtype=bool)
    for idx, sid in enumerate(order):
        if fps[sid].is_empty:
            continue
        cover[idx] = rasterize(
            [(fps[sid], 1)], out_shape=(h, w), transform=dst_tf,
            fill=0, all_touched=True, dtype=np.uint8,
        ) > 0

    overlap = cover.sum(axis=0) >= 2
    if not overlap.any():
        return None

    oy, ox = np.nonzero(overlap)
    n_ov = len(oy)
    cov_ov = cover[:, oy, ox]

    # Crop channel reprojection and streaming max1/max2 to each sheet's tight overlap sub-box
    y0, y1 = max(0, int(oy.min()) - 2), min(h, int(oy.max()) + 3)
    x0, x1 = max(0, int(ox.min()) - 2), min(w, int(ox.max()) + 3)
    h_ov, w_ov = y1 - y0, x1 - x0
    oy_sub, ox_sub = oy - y0, ox - x0

    overlapping_idx = [i for i in range(k_sheets) if cov_ov[i].any()]
    n_ch = 2 + len(hw_basis_ft)
    k3 = np.ones((3, 3), np.uint8)
    pad_ft = max(32.0, 2.0 * gft + 24.0)

    def _load(idx: int):
        sid = order[idx]
        folder = stitch._sheet_folder(series, sid)
        ink_src = folder / stitch.raster_name(False)
        if paper and ink_src.is_file():
            src, src_paper = ink_src, False
        else:
            src, src_paper = folder / stitch.raster_name(paper), paper
        m_i = cov_ov[idx]
        sy0 = max(y0, int(oy[m_i].min()) - 2)
        sy1 = min(y1, int(oy[m_i].max()) + 3)
        sx0 = max(x0, int(ox[m_i].min()) - 2)
        sx1 = min(x1, int(ox[m_i].max()) + 3)
        sub_tf = from_origin(minx + sx0 * gft, maxy - sy0 * gft, gft, gft)
        s_bounds = (minx + sx0 * gft, maxy - sy1 * gft, minx + sx1 * gft, maxy - sy0 * gft)
        chs, stf, scrs = native_sheet_channels(
            src, src_paper, hw_basis_ft=hw_basis_ft, bounds=s_bounds, pad_ft=pad_ft,
        )
        dst = np.zeros((n_ch, sy1 - sy0, sx1 - sx0), dtype=np.float32)
        dst_crs = work_crs if scrs is not None else None
        reproject(
            source=chs, destination=dst, src_transform=stf, src_crs=scrs,
            dst_transform=sub_tf, dst_crs=dst_crs, resampling=Resampling.average,
        )
        dst *= cover[idx, sy0:sy1, sx0:sx1]
        my, mx = oy[m_i] - sy0, ox[m_i] - sx0
        raw_vec = dst[:, my, mx].copy()
        # Dilate by 1 seam cell (16 ft registration tolerance) to compare sheets at matching world locations
        for c in range(n_ch):
            dst[c] = cv2.dilate(dst[c], k3)
        dil_vec = dst[:, my, mx].copy()
        return idx, m_i, sy0 - y0, sy1 - y0, sx0 - x0, sx1 - x0, raw_vec, dil_vec, dst

    raw_ov = np.zeros((k_sheets, n_ch, n_ov), dtype=np.float32)
    dil_ov = np.zeros((k_sheets, n_ch, n_ov), dtype=np.float32)
    max1 = np.zeros((n_ch, h_ov, w_ov), dtype=np.float32)
    max2 = np.zeros((n_ch, h_ov, w_ov), dtype=np.float32)

    def _accum(idx: int, m_i, dy0: int, dy1: int, dx0: int, dx1: int, raw_vec, dil_vec, dil_grid) -> None:
        raw_ov[idx, :, m_i] = raw_vec.T
        dil_ov[idx, :, m_i] = dil_vec.T
        m1_s = max1[:, dy0:dy1, dx0:dx1]
        m2_s = max2[:, dy0:dy1, dx0:dx1]
        gt1 = dil_grid > m1_s
        max2[:, dy0:dy1, dx0:dx1] = np.where(gt1, m1_s, np.maximum(m2_s, dil_grid))
        max1[:, dy0:dy1, dx0:dx1] = np.where(gt1, dil_grid, m1_s)

    workers = min(len(overlapping_idx), min(8, os.cpu_count() or 4))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for item in ex.map(_load, overlapping_idx):
                _accum(*item)
    else:
        for idx in overlapping_idx:
            _accum(*_load(idx))

    max1_ov = max1[:, oy_sub, ox_sub]
    max2_ov = max2[:, oy_sub, ox_sub]
    shared = np.zeros((n_ch, h, w), dtype=np.float32)
    shared[:, y0:y1, x0:x1] = max2

    feats = np.zeros((k_sheets, n_ov, n_ch), dtype=np.float32)
    for i in range(k_sheets):
        m_i = cov_ov[i]
        for c in range(n_ch):
            other = np.where(dil_ov[i, c] >= max1_ov[c] - 1e-6, max2_ov[c], max1_ov[c])
            feats[i, :, c] = np.maximum(0.0, raw_ov[i, c] - other) * m_i

    return {
        "series": series,
        "order": order,
        "H": h,
        "W": w,
        "tf": dst_tf,
        "grid_ft": gft,
        "cover": cover,
        "overlap": overlap,
        "oy": oy,
        "ox": ox,
        "cov_ov": cov_ov,
        "feats": feats,
        "shared": shared,
    }


def run_mrf(data: dict, w_unary, w_shared, lam_base: float, lam_min_ratio: float):
    """Solve per-cell sheet ownership on `data` via exact submodular alpha-expansion (`SimpleMaxFlow`)."""
    import numpy as np
    from ortools.graph.python import max_flow

    h, w = data["H"], data["W"]
    cover = data["cover"]
    overlap = data["overlap"]
    oy, ox = data["oy"], data["ox"]
    k_sheets = len(data["order"])

    w_u = np.asarray(w_unary, dtype=np.float32)
    w_s = np.asarray(w_shared, dtype=np.float32)
    if w_u.shape != (data["feats"].shape[2],) or not np.all(np.isfinite(w_u)):
        raise ValueError(f"invalid w_unary: expected finite shape ({data['feats'].shape[2]},), got {w_u.shape}")
    if w_s.shape != (data["shared"].shape[0],) or not np.all(np.isfinite(w_s)):
        raise ValueError(f"invalid w_shared: expected finite shape ({data['shared'].shape[0]},), got {w_s.shape}")
    if not (math.isfinite(lam_base) and lam_base >= 0.0):
        raise ValueError(f"invalid lam_base: {lam_base!r}")
    if not (math.isfinite(lam_min_ratio) and 0.0 <= lam_min_ratio <= 1.0):
        raise ValueError(f"invalid lam_min_ratio: {lam_min_ratio!r}")

    scores_ov = np.tensordot(data["feats"], w_u, axes=([2], [0]))

    unary = np.full((k_sheets, h, w), np.inf, dtype=np.float32)
    for i in range(k_sheets):
        m_i = data["cov_ov"][i]
        unary[i, oy[m_i], ox[m_i]] = -scores_ov[i, m_i]

    sb = np.maximum(np.tensordot(w_s, data["shared"], axes=([0], [0])), 0.0)
    lam_min = float(lam_base) * float(lam_min_ratio)
    sb_h = np.maximum(sb[:, :-1], sb[:, 1:])
    sb_v = np.maximum(sb[:-1, :], sb[1:, :])
    w_h = (lam_min + (lam_base - lam_min) * np.exp(-sb_h)).astype(np.float32)
    w_v = (lam_min + (lam_base - lam_min) * np.exp(-sb_v)).astype(np.float32)

    labels = np.full((h, w), -1, dtype=np.int32)
    for i in range(k_sheets):
        labels[cover[i]] = i

    # Precompute each sheet's tight overlap bbox and bbox-adjacency for exact active-sheet skipping
    ov_cov = overlap & cover
    boxes: list[tuple[int, int, int, int] | None] = []
    sheet_nbrs: list[set[int]] = [set() for _ in range(k_sheets)]
    for i in range(k_sheets):
        m_i = data["cov_ov"][i]
        if not m_i.any():
            boxes.append(None)
            continue
        yi, xi = oy[m_i], ox[m_i]
        boxes.append((int(yi.min()), int(yi.max()) + 1, int(xi.min()), int(xi.max()) + 1))
    for i in range(k_sheets):
        bi = boxes[i]
        if bi is None:
            continue
        ay0, ay1, ax0, ax1 = bi
        for j in range(i + 1, k_sheets):
            bj = boxes[j]
            if bj is None:
                continue
            by0, by1, bx0, bx1 = bj
            if ay0 - 1 < by1 and by0 - 1 < ay1 and ax0 - 1 < bx1 and bx0 - 1 < ax1:
                sheet_nbrs[i].add(j)
                sheet_nbrs[j].add(i)

    node_id = np.full((h, w), -1, dtype=np.int32)
    dirty = [boxes[i] is not None for i in range(k_sheets)]
    scale = 1000.0
    for _ in range(3):
        changed_total = 0
        for alpha in range(k_sheets):
            if not dirty[alpha]:
                continue
            dirty[alpha] = False
            by0, by1, bx0, bx1 = boxes[alpha]  # type: ignore[misc]
            cand_sub = ov_cov[alpha, by0:by1, bx0:bx1] & (labels[by0:by1, bx0:bx1] != alpha)
            if not cand_sub.any():
                continue
            ys, xs = np.nonzero(cand_sub)
            ys = ys + by0
            xs = xs + bx0
            n = len(ys)
            node_id[ys, xs] = np.arange(n, dtype=np.int32)
            src_node, sink_node = n, n + 1
            cur_l = labels[ys, xs]
            c_keep = unary[cur_l, ys, xs].astype(np.float64)
            c_alpha = unary[alpha, ys, xs].astype(np.float64)

            for dy, dx, wm in ((0, 1, w_h), (0, -1, w_h), (1, 0, w_v), (-1, 0, w_v)):
                ny, nx = ys + dy, xs + dx
                inb = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
                idx_in = np.nonzero(inb)[0]
                ny_i, nx_i = ny[idx_in], nx[idx_in]
                out_cand = (node_id[ny_i, nx_i] < 0) & (labels[ny_i, nx_i] >= 0)
                idx_o = idx_in[out_cand]
                if len(idx_o) == 0:
                    continue
                ly = labels[ys[idx_o] + dy, xs[idx_o] + dx]
                ey = np.minimum(ys[idx_o], ys[idx_o] + dy)
                ex = np.minimum(xs[idx_o], xs[idx_o] + dx)
                ew = wm[ey, ex].astype(np.float64)
                c_keep[idx_o] += ew * (cur_l[idx_o] != ly)
                c_alpha[idx_o] += ew * (alpha != ly)

            mn = np.minimum(c_keep, c_alpha)
            cap_s = np.round((c_alpha - mn) * scale).astype(np.int64)
            cap_t = np.round((c_keep - mn) * scale).astype(np.int64)
            nz_s = np.nonzero(cap_s > 0)[0]
            nz_t = np.nonzero(cap_t > 0)[0]

            extra_t = np.zeros(n, dtype=np.int64)
            u_list, v_list, c_list = [], [], []
            for dy, dx, wm in ((0, 1, w_h), (1, 0, w_v)):
                ny, nx = ys + dy, xs + dx
                inb = (ny < h) & (nx < w)
                idx_p = np.nonzero(inb)[0]
                q_id = node_id[ny[idx_p], nx[idx_p]]
                both = q_id >= 0
                p_id, q_id = idx_p[both], q_id[both]
                if len(p_id) == 0:
                    continue
                ew = np.round(wm[ys[p_id], xs[p_id]] * scale).astype(np.int64)
                same = cur_l[p_id] == cur_l[q_id]
                sp, sq, sw_ = p_id[same], q_id[same], ew[same]
                if len(sp):
                    u_list.append(sp)
                    v_list.append(sq)
                    c_list.append(sw_)
                    u_list.append(sq)
                    v_list.append(sp)
                    c_list.append(sw_)
                dp, dq, dw_ = p_id[~same], q_id[~same], ew[~same]
                if len(dp):
                    np.add.at(extra_t, dp, dw_)
                    u_list.append(dq)
                    v_list.append(dp)
                    c_list.append(dw_)

            node_id[ys, xs] = -1
            nz_et = np.nonzero(extra_t > 0)[0]
            # When zero arcs enter sink_node, keeping every current label has zero cut cost and is
            # strictly optimal (OR-Tools SimpleMaxFlow omits unreferenced sink_node otherwise).
            if len(nz_t) == 0 and len(nz_et) == 0:
                continue

            mf = max_flow.SimpleMaxFlow()
            if len(nz_s):
                mf.add_arcs_with_capacity(
                    np.full(len(nz_s), src_node, np.int32), nz_s.astype(np.int32), cap_s[nz_s],
                )
            if len(nz_t):
                mf.add_arcs_with_capacity(
                    nz_t.astype(np.int32), np.full(len(nz_t), sink_node, np.int32), cap_t[nz_t],
                )
            if len(nz_et):
                mf.add_arcs_with_capacity(
                    nz_et.astype(np.int32), np.full(len(nz_et), sink_node, np.int32), extra_t[nz_et],
                )
            if u_list:
                mf.add_arcs_with_capacity(
                    np.concatenate(u_list).astype(np.int32),
                    np.concatenate(v_list).astype(np.int32),
                    np.concatenate(c_list),
                )

            if mf.solve(src_node, sink_node) != mf.OPTIMAL:
                raise RuntimeError(f"seam min-cut failed for {data['series']}/{data['order'][alpha]}")
            # Use the sink-side cut so isolated/tied nodes keep their current label rather than
            # flipping gratuitously to higher-index alpha.
            in_t = np.zeros(n + 2, dtype=bool)
            in_t[list(mf.get_sink_side_min_cut())] = True
            switch = in_t[:n]
            if switch.any():
                sy, sx = ys[switch], xs[switch]
                labels[sy, sx] = alpha
                changed_total += int(switch.sum())
                cy0, cy1 = int(sy.min()) - 1, int(sy.max()) + 2
                cx0, cx1 = int(sx.min()) - 1, int(sx.max()) + 2
                for j in sheet_nbrs[alpha]:
                    jy0, jy1, jx0, jx1 = boxes[j]  # type: ignore[misc]
                    if cy0 < jy1 and jy0 < cy1 and cx0 < jx1 and jx0 < cx1:
                        dirty[j] = True
        if changed_total == 0:
            break

    return labels


def _fit_unary(data_b: dict, gt_ov, valid_mask, l2: float = 1e-2):
    """Exact convex L-BFGS-B conditional log-likelihood fit for excess-stroke unary weights."""
    import numpy as np
    from scipy.optimize import minimize

    rng = np.random.default_rng(0)
    idx_b = np.nonzero(valid_mask)[0]
    if len(idx_b) > 150_000:
        idx_b = rng.choice(idx_b, 150_000, replace=False)

    f_g = data_b["feats"][:, idx_b]
    cov_g = data_b["cov_ov"][:, idx_b]
    gt_g = gt_ov[idx_b]
    m_g = len(gt_g)
    idx_m = np.arange(m_g)
    f_dim = f_g.shape[2]

    def loss_and_grad(w):
        s = np.tensordot(f_g, w, axes=([2], [0]))
        s_masked = np.where(cov_g, s, -np.inf)
        s_max = s_masked.max(axis=0, keepdims=True)
        exp_s = np.where(cov_g, np.exp(s_masked - s_max), 0.0)
        sum_exp = exp_s.sum(axis=0, keepdims=True)
        log_z = s_max[0] + np.log(sum_exp[0])
        data_loss = float((log_z - s[gt_g, idx_m]).sum()) / max(m_g, 1)
        diff = exp_s / sum_exp
        diff[gt_g, idx_m] -= 1.0
        data_grad = np.einsum("km,kmf->f", diff, f_g) / max(m_g, 1)
        return data_loss + 0.5 * l2 * float(np.dot(w, w)), data_grad + l2 * w

    res = minimize(loss_and_grad, np.zeros(f_dim, dtype=np.float64), jac=True, method="L-BFGS-B")
    if not res.success:
        log.warning("seam unary L-BFGS-B did not cleanly converge: %s", res.message)
    return res.x.astype(np.float32), float(res.fun)


def _fit_shared_boundary(data_b: dict, gt_grid, gt_ok_mask):
    """Fit non-negative logistic weights over shared-stroke channels predicting GT seam edges."""
    import numpy as np
    from scipy.optimize import minimize

    n_ch = data_b["shared"].shape[0]
    pos_list, neg_list = [], []
    # Horizontal and vertical overlap edges
    for (g0, g1, ok0, ok1, s0, s1) in (
        (gt_grid[:, :-1], gt_grid[:, 1:], gt_ok_mask[:, :-1], gt_ok_mask[:, 1:],
         data_b["shared"][:, :, :-1], data_b["shared"][:, :, 1:]),
        (gt_grid[:-1, :], gt_grid[1:, :], gt_ok_mask[:-1, :], gt_ok_mask[1:, :],
         data_b["shared"][:, :-1, :], data_b["shared"][:, 1:, :]),
    ):
        both = ok0 & ok1
        se = both & (g0 != g1)
        sa = both & (g0 == g1)
        sh = np.maximum(s0, s1)
        if se.any():
            pos_list.append(sh[:, se].T)
        if sa.any():
            idx = np.argwhere(sa)
            rng = np.random.default_rng(1)
            take = min(len(idx), max(int(se.sum()) * 4, 2000))
            sel = idx[rng.choice(len(idx), take, replace=False)]
            neg_list.append(sh[:, sel[:, 0], sel[:, 1]].T)

    if not pos_list or not neg_list:
        return np.ones(n_ch, dtype=np.float32)

    x_pos = np.vstack(pos_list)
    x_neg = np.vstack(neg_list)
    x_e = np.vstack([x_pos, x_neg]).astype(np.float64)
    y_e = np.concatenate([np.ones(len(x_pos)), np.zeros(len(x_neg))])
    pos_w = float(len(x_neg)) / max(float(len(x_pos)), 1.0)
    wt = np.where(y_e > 0.5, pos_w, 1.0)

    def seam_loss(params):
        wb, b0 = params[:-1], params[-1]
        z = x_e @ wb + b0
        loss = float(np.mean(wt * (np.logaddexp(0.0, z) - y_e * z))) + 1e-2 * float(np.dot(wb, wb))
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        diff = wt * (p - y_e)
        g_w = (x_e.T @ diff) / len(y_e) + 2e-2 * wb
        g_b = float(np.mean(diff))
        return loss, np.append(g_w, g_b)

    res = minimize(
        seam_loss,
        np.zeros(n_ch + 1, dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0.0, None)] * n_ch + [(None, None)],
    )
    if not res.success:
        log.warning("seam shared-boundary L-BFGS-B did not cleanly converge: %s", res.message)
    return res.x[:-1].astype(np.float32)


def _gt_from_label_series(data_b: dict, label_series: str) -> tuple:
    """Project non-overlapping `label_series` sheet footprints onto `data_b`'s seam grid."""
    import numpy as np
    from rasterio.features import rasterize

    from sfzmaps import stitch

    root = stitch._warp_root(label_series)
    label_dir = root / label_series
    if not label_dir.is_dir():
        raise FileNotFoundError(f"missing warped label series {label_dir}: build warp-{label_series} first")
    raw_sheets = [
        d.name for d in sorted(label_dir.iterdir())
        if d.is_dir() and (d / "warped.tif").exists()
    ]
    kept = stitch.layer_sheets(label_series, raw_sheets)
    z_fps = {}
    for sname in kept:
        key = sname.split("-")[-1]
        if key in z_fps:
            raise ValueError(f"duplicate sheet key {key!r} in label series {label_series}")
        z_fps[key] = stitch.footprint(label_series, sname, paper=False, root=root)
    h, w, tf = data_b["H"], data_b["W"], data_b["tf"]
    oy, ox = data_b["oy"], data_b["ox"]
    gt_grid = np.full((h, w), -1, dtype=np.int32)
    gt_count = np.zeros((h, w), dtype=np.int32)
    for i, sid in enumerate(data_b["order"]):
        key = sid.split("-")[-1]
        if key in z_fps and not z_fps[key].is_empty:
            m = rasterize([(z_fps[key], 1)], out_shape=(h, w), transform=tf, fill=0, dtype=np.uint8) > 0
            gt_grid[m] = i
            gt_count += m.astype(np.int32)
    gt_ov = gt_grid[oy, ox]
    valid_ov = (
        (gt_count[oy, ox] == 1)
        & (gt_ov >= 0)
        & data_b["cov_ov"][np.maximum(gt_ov, 0), np.arange(len(oy))]
    )
    gt_ok_grid = (gt_count == 1) & (gt_grid >= 0) & data_b["overlap"]
    return gt_grid, gt_ok_grid, gt_ov, valid_ov


_CV_DATA: dict | None = None
_CV_GT = None


def _cv_init_worker(data: dict, gt_ov) -> None:
    """Initialize read-only fold evaluation arrays once per ProcessPoolExecutor worker."""
    global _CV_DATA, _CV_GT
    import cv2
    cv2.setNumThreads(1)
    _CV_DATA = data
    _CV_GT = gt_ov


def _cv_eval_one(task: tuple) -> tuple[int, int, int]:
    """Evaluate one `(pair_idx, va_mask, w_u, w_s, lam, ratio)` CV task in a worker process."""
    pair_idx, va_mask, w_u, w_s, lam, ratio = task
    assert _CV_DATA is not None and _CV_GT is not None
    lbl = run_mrf(_CV_DATA, w_u, w_s, lam, ratio)
    oy, ox = _CV_DATA["oy"], _CV_DATA["ox"]
    return pair_idx, int((lbl[oy[va_mask], ox[va_mask]] == _CV_GT[va_mask]).sum()), int(va_mask.sum())


def fit_seam_model(
    out: Path | None = None,
    *,
    boundary_series: str = TRAIN_BOUNDARY_SERIES,
    label_series: str = TRAIN_LABEL_SERIES,
) -> SeamModel:
    """Train and cross-validate the learned pairwise MRF seam model and write it atomically."""
    import numpy as np

    from sfzmaps import stitch

    t0 = time.perf_counter()

    root = stitch._warp_root(boundary_series)
    warp_dir = root / boundary_series
    if not warp_dir.is_dir():
        raise FileNotFoundError(f"missing warped boundary series {warp_dir}: build warp-{boundary_series} first")
    raw_sheets = [
        d.name for d in sorted(warp_dir.iterdir())
        if d.is_dir() and (d / "warped.tif").exists()
    ]
    order = stitch.layer_sheets(boundary_series, raw_sheets)
    fps = {sh: stitch.footprint(boundary_series, sh, paper=False, root=root) for sh in order}
    data_b = extract_overlap_features(boundary_series, order, fps, paper=False)
    if data_b is None:
        raise RuntimeError(f"no overlapping sheets found for training series {boundary_series}")

    gt_grid, gt_ok_grid, gt_ov, valid_ov = _gt_from_label_series(data_b, label_series)
    if not valid_ov.any():
        raise RuntimeError(f"no valid labelled overlap pixels between {boundary_series} and {label_series}")

    k_b = len(data_b["order"])
    oy, ox = data_b["oy"], data_b["ox"]
    base_pred = (k_b - 1) - np.argmax(data_b["cov_ov"][::-1], axis=0)
    baseline_acc = float((base_pred[valid_ov] == gt_ov[valid_ov]).mean())

    # 4-fold held-out sheet CV on `boundary_series`: each sheet belongs to fold `i % n_folds`.
    # Training excludes every pixel covered by any held-out sheet (zero leakage); validation scores
    # each valid pixel exactly once (in the fold holding out its ground-truth owner sheet).
    n_folds = min(CV_FOLDS, k_b)
    fold_of = np.arange(k_b, dtype=np.int32) % n_folds

    def _fit_fold(f: int):
        held_idx = [i for i in range(k_b) if fold_of[i] == f]
        held_cov_ov = data_b["cov_ov"][held_idx].any(axis=0)
        tr_mask = valid_ov & ~held_cov_ov
        va_mask = valid_ov & (fold_of[np.maximum(gt_ov, 0)] == f)
        if not tr_mask.any() or not va_mask.any():
            return None
        held_cov_grid = data_b["cover"][held_idx].any(axis=0)
        w_u_f, _ = _fit_unary(data_b, gt_ov, tr_mask)
        w_s_f = _fit_shared_boundary(data_b, gt_grid, gt_ok_grid & ~held_cov_grid)
        return va_mask, w_u_f, w_s_f

    workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=min(n_folds, workers)) as ex:
        fold_models = [fm for fm in ex.map(_fit_fold, range(n_folds)) if fm is not None]
    if not fold_models:
        raise RuntimeError(f"no valid CV folds for boundary series {boundary_series} ({k_b} sheets)")

    # Select (lam_base, lam_min_ratio) strictly by pooled 4-fold OOF overlap accuracy.
    # OR-Tools SimpleMaxFlow.solve holds Python's GIL, so ProcessPoolExecutor gives full multi-core scaling.
    grid_pairs = [(lam, ratio) for lam in LAM_GRID for ratio in MIN_RATIO_GRID]
    cv_tasks = [
        (pi, va_mask, w_u_f, w_s_f, lam, ratio)
        for pi, (lam, ratio) in enumerate(grid_pairs)
        for (va_mask, w_u_f, w_s_f) in fold_models
    ]
    n_procs = min(len(cv_tasks), os.cpu_count() or 4)
    if n_procs > 1 and len(oy) >= 10_000:
        with ProcessPoolExecutor(
            max_workers=n_procs, initializer=_cv_init_worker, initargs=(data_b, gt_ov),
        ) as ex:
            cv_results = list(ex.map(_cv_eval_one, cv_tasks))
    else:
        cv_results = []
        for pi, va_mask, w_u_f, w_s_f, lam, ratio in cv_tasks:
            lbl = run_mrf(data_b, w_u_f, w_s_f, lam, ratio)
            cv_results.append((pi, int((lbl[oy[va_mask], ox[va_mask]] == gt_ov[va_mask]).sum()), int(va_mask.sum())))

    corr = [0] * len(grid_pairs)
    tot = [0] * len(grid_pairs)
    for pi, c_i, t_i in cv_results:
        corr[pi] += c_i
        tot[pi] += t_i
    pair_results = [(grid_pairs[pi], corr[pi] / max(tot[pi], 1)) for pi in range(len(grid_pairs))]

    best_oof = -1.0
    best_pair = grid_pairs[0]
    for pair, acc in pair_results:
        if acc > best_oof:
            best_oof = acc
            best_pair = pair

    # Final weights fitted on all sheets using CV-selected (lam_base, lam_min_ratio)
    w_unary, train_nll = _fit_unary(data_b, gt_ov, valid_ov)
    w_shared = _fit_shared_boundary(data_b, gt_grid, gt_ok_grid)
    final_lbl = run_mrf(data_b, w_unary, w_shared, best_pair[0], best_pair[1])
    final_acc = float((final_lbl[oy[valid_ov], ox[valid_ov]] == gt_ov[valid_ov]).mean())

    model = SeamModel(
        version=SEAM_MODEL_VERSION,
        grid_ft=SEAM_GRID_FT,
        hw_basis_ft=HW_BASIS_FT,
        w_unary=tuple(round(float(v), 6) for v in w_unary),
        w_shared=tuple(round(float(v), 6) for v in w_shared),
        lam_base=float(best_pair[0]),
        lam_min_ratio=float(best_pair[1]),
        metrics={
            "boundary_series": boundary_series,
            "label_series": label_series,
            "baseline_draw_order_acc": round(baseline_acc, 5),
            "oof_mrf_acc": round(best_oof, 5),
            "final_mrf_acc": round(final_acc, 5),
            "train_unary_nll": round(train_nll, 5),
            "seconds": round(time.perf_counter() - t0, 1),
        },
    )
    saved = save_model(model, out)
    log.info(
        "seam model saved to %s: baseline=%.4f -> oof=%.4f (lam=%g, ratio=%g) in %.1fs",
        saved, baseline_acc, best_oof, model.lam_base, model.lam_min_ratio, model.metrics["seconds"],
    )
    return model


def _mask_to_poly(mask, transform):
    """Polygonize a 2-D boolean mask on `transform` into a valid Shapely polygon."""
    import numpy as np
    from rasterio.features import shapes
    from shapely.geometry import Polygon, shape
    from shapely.ops import unary_union

    from sfzmaps import stitch

    if not mask.any():
        return Polygon()
    geoms = [
        shape(g)
        for g, val in shapes(mask.astype(np.uint8), mask=mask, connectivity=4, transform=transform)
        if val == 1
    ]
    return stitch.polygonal(unary_union(geoms)) if geoms else Polygon()


def _priority_owned_regions(order: list[str], fps: dict) -> dict[str, object]:
    """Fallback priority-only partition (higher index in `order` wins overlaps)."""
    from shapely.ops import unary_union

    from sfzmaps import stitch

    owned = {}
    for i, sid in enumerate(order):
        higher = [fps[o] for o in order[i + 1:]]
        owned[sid] = stitch.polygonal(fps[sid].difference(unary_union(higher))) if higher else fps[sid]
    return owned


def solve_owned_regions(
    series: str,
    order: list[str],
    fps: dict,
    paper: bool,
    *,
    model: SeamModel | None = None,
) -> dict[str, object]:
    """Return exact, pairwise-disjoint owned Shapely polygon per sheet in `order`.

    Uses the learned `SeamModel` (`data/stitch/seam_model.json`) when available; falls back to
    `draw_order` priority when no fitted model exists (e.g. isolated unit tests).
    """
    from shapely.ops import unary_union

    from sfzmaps import stitch

    if len(order) <= 1:
        return dict(fps)
    m = load_model() if model is None else model
    if m is None:
        return _priority_owned_regions(order, fps)

    data = extract_overlap_features(
        series, order, fps, paper,
        grid_ft=m.grid_ft, hw_basis_ft=m.hw_basis_ft,
    )
    if data is None:
        return dict(fps)

    labels = run_mrf(data, m.w_unary, m.w_shared, m.lam_base, m.lam_min_ratio)
    k_sheets = len(order)
    dst_tf = data["tf"]

    exact_grid = []
    for k, sid in enumerate(order):
        poly = _mask_to_poly(labels == k, dst_tf)
        exact_grid.append(stitch.polygonal(poly.intersection(fps[sid])) if not poly.is_empty else poly)

    owned_list = []
    for k, sid in enumerate(order):
        others = [exact_grid[j] for j in range(k_sheets) if j != k and not exact_grid[j].is_empty]
        if others:
            owned_list.append(stitch.polygonal(fps[sid].difference(unary_union(others))))
        else:
            owned_list.append(fps[sid])

    # Resolve any sub-cell edge slivers strictly by draw_order (higher index wins)
    for k in range(k_sheets - 1, -1, -1):
        higher = [owned_list[j] for j in range(k + 1, k_sheets) if not owned_list[j].is_empty]
        if higher:
            owned_list[k] = stitch.polygonal(owned_list[k].difference(unary_union(higher)))

    return {order[k]: owned_list[k] for k in range(k_sheets)}
