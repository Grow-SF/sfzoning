"""Held-out `WallMapNet` 2D wall-probability grids (`sfzmaps zonereader wallgrid`).

Separated from `walls.py` and `sublots.py` so editing sub-parcel splitting or border calibration never
invalidates the GPU `zonereader-wallgrid-<S>` stages in `pipeline/dvc.yaml`.

Writes atomically to `data/zonereader/<series>/wallgrid/`:
  wall_{q}.png   (H, W) uint8 lossless PNG (0..255 -> [0, 1]) for each quarter q in (nw, ne, sw, se)
  mapped.png     (H, W) uint8 lossless PNG (0 / 255) marking pixels covered by at least one kept sheet
  summary.json   deterministic per-quarter wall-grid summary (no wall-clock timestamps)
"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, wait as wait_futures
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from sfzmaps import gpu, threads
from sfzmaps.find import device as find_device, pages
from sfzmaps.zonereader import grid, lots as lots_mod, page as zr_page, paths, runs
from sfzmaps.zonereader.boundary import cuts as cuts_mod, model as model_mod
from sfzmaps.zonereader.codenet import inknet as inknet_mod

log = logging.getLogger(__name__)


def _project_sheet_into_grids(
    series: str,
    sh: str,
    probs: list[np.ndarray],
    keep: np.ndarray,
    tr,
    shape: tuple[int, int],
    nums: list[np.ndarray],
    den: np.ndarray,
    mapped: np.ndarray,
) -> None:
    """Project one sheet's `(1 or 4)` wall probability maps onto the `4 ft/px` city grid in a single TPS pass."""
    lum = pages.load_scan((series, sh))
    dens = cuts_mod.local_ink_density(lum, keep)
    quad = zr_page.crop_quad(keep)
    box = zr_page.grid_box(tr, quad, shape)
    for rows, cols, on, yi, xi in zr_page.sheet_px(tr, keep, shape, box):
        if not on.any():
            continue
        y_on, x_on = yi[on], xi[on]
        w = (dens[y_on, x_on] ** 4) + 1e-10
        sub_d = den[rows, cols]
        sub_m = mapped[rows, cols]
        sub_d[on] += w
        sub_m[on] = True
        for num, prob in zip(nums, probs):
            sub_n = num[rows, cols]
            sub_n[on] += prob[y_on, x_on] * w


def infer_wall_grid(
    series: str,
    q_name: str,
    model_dir: Path,
    shape: tuple[int, int],
    *,
    device: str | None = None,
    maps_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Infer one quarter's `WallMapNet` on every sheet of `series` and project onto the `4 ft/px` city grid."""
    dev = device or find_device.default_device()
    ckpt = Path(model_dir) / f"boundary_{q_name}.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"missing boundary model {ckpt}: run `sfzmaps zonereader boundary`")

    out_dir = (Path(maps_dir) / q_name) if maps_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    H, W = shape
    num = np.zeros((H, W), dtype=np.float32)
    den = np.zeros((H, W), dtype=np.float32)
    mapped = np.zeros((H, W), dtype=bool)
    t0 = time.perf_counter()

    with gpu.gpu_turn(exclusive=True, device=dev):
        net = model_mod.load_checkpoint(ckpt, device=dev)
        for sh in paths.sheet_names(series):
            cached = (out_dir / f"{sh}.png") if out_dir is not None else None
            ink_u8, layers_u8, keep, tr = inknet_mod.load_ink_stripped_and_transform(series, sh, device=dev)
            ph, pw = ink_u8.shape
            if cached is not None and cached.is_file():
                with Image.open(cached) as im:
                    prob = np.asarray(im).astype(np.float32) / 255.0
                if prob.shape != (ph, pw):
                    fpp = inknet_mod.sheet_ft_per_px(tr, (ph, pw))
                    prob = model_mod.read_page(net, ink_u8, layers_u8, keep, fpp, dev)
                    Image.fromarray(np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)).save(cached)
            else:
                fpp = inknet_mod.sheet_ft_per_px(tr, (ph, pw))
                prob = model_mod.read_page(net, ink_u8, layers_u8, keep, fpp, dev)
                if cached is not None:
                    Image.fromarray(np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)).save(cached)
            _project_sheet_into_grids(series, sh, [prob], keep, tr, shape, [num], den, mapped)

    wall_grid = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)
    log.info("inferred + projected WallMapNet grid for %s (%s) in %.1fs", series, q_name, time.perf_counter() - t0)
    return wall_grid, mapped


def infer_wall_grids_all(
    series: str,
    model_dir: Path,
    shape: tuple[int, int],
    *,
    device: str | None = None,
    maps_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Infer all 4 held-out `WallMapNet` checkpoints in a single sheet pass: decodes each sheet & InkNet
    cache once, sweeps all 4 models over one shared `arr4` tensor on GPU, and overlaps each sheet's pure-CPU
    TPS projection (`_project_sheet_into_grids`) with the next sheet's GPU inference (bounded 1-sheet queue)."""
    dev = device or find_device.default_device()
    ckpts = [Path(model_dir) / f"boundary_{q}.pt" for q in paths.QUARTERS]
    for ckpt in ckpts:
        if not ckpt.is_file():
            raise FileNotFoundError(f"missing boundary model {ckpt}: run `sfzmaps zonereader boundary`")

    out_dirs = [(Path(maps_dir) / q) if maps_dir is not None else None for q in paths.QUARTERS]
    for od in out_dirs:
        if od is not None:
            od.mkdir(parents=True, exist_ok=True)

    H, W = shape
    nums = [np.zeros((H, W), dtype=np.float32) for _ in paths.QUARTERS]
    den = np.zeros((H, W), dtype=np.float32)
    mapped = np.zeros((H, W), dtype=bool)
    t0 = time.perf_counter()

    sheets = paths.sheet_names(series)
    if not sheets:
        return {q: np.zeros((H, W), dtype=np.float32) for q in paths.QUARTERS}, mapped

    with ThreadPoolExecutor(max_workers=1) as proj_pool:
        pending_proj: Future | None = None
        exc_in_flight = False
        probs: list[np.ndarray] | None = None
        try:
            nets: list | None = None
            for sh in sheets:
                ink_u8, layers_u8, keep, tr = inknet_mod.load_ink_stripped_and_transform(series, sh, device=dev)
                ph, pw = ink_u8.shape
                cached_paths = [(od / f"{sh}.png") if od is not None else None for od in out_dirs]
                probs = None
                if all(cp is not None and cp.is_file() for cp in cached_paths):
                    loaded = []
                    for cp in cached_paths:
                        assert cp is not None
                        with Image.open(cp) as im:
                            loaded.append(np.asarray(im).astype(np.float32) / 255.0)
                    if len(loaded) == len(paths.QUARTERS) and all(p.shape == (ph, pw) for p in loaded):
                        probs = loaded
                if probs is None:
                    fpp = inknet_mod.sheet_ft_per_px(tr, (ph, pw))
                    with gpu.gpu_turn(exclusive=True, device=dev):
                        if nets is None:
                            nets = [model_mod.load_checkpoint(ckpt, device=dev) for ckpt in ckpts]
                        probs = model_mod.read_page_multi(nets, ink_u8, layers_u8, keep, fpp, dev)
                    for cp, prob in zip(cached_paths, probs):
                        if cp is not None:
                            Image.fromarray(np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)).save(cp)
                # Wait for previous sheet's CPU projection before queuing next (bounded RAM + deterministic order)
                if pending_proj is not None:
                    pending_proj.result()
                pending_proj = proj_pool.submit(
                    _project_sheet_into_grids, series, sh, probs, keep, tr, shape, nums, den, mapped,
                )
            if pending_proj is not None:
                pending_proj.result()
        except BaseException:
            exc_in_flight = True
            raise
        finally:
            if exc_in_flight and pending_proj is not None:
                wait_futures([pending_proj])
            probs = None
            pending_proj = None

    # Normalize in place to avoid allocating a second 1.87 GB copy of all 4 city grids
    zero_den = den == 0
    np.maximum(den, 1e-12, out=den)
    grids: dict[str, np.ndarray] = {}
    for q in reversed(paths.QUARTERS):
        num = nums.pop()
        num /= den
        num[zero_den] = 0.0
        grids[q] = num
    grids = {q: grids[q] for q in paths.QUARTERS}
    log.info(
        "inferred + projected all 4 WallMapNet grids for %s (%d sheets) in %.1fs",
        series, len(sheets), time.perf_counter() - t0,
    )
    return grids, mapped


def write_wallgrid(folder: Path, grids: dict[str, np.ndarray], mapped: np.ndarray, summary: dict) -> None:
    """Write quantized `wall_{q}.png` (`0..255`), `mapped.png` (`0/255`), and deterministic `summary.json`."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for q in paths.QUARTERS:
        u8 = np.rint(np.clip(grids[q], 0.0, 1.0) * 255.0).astype(np.uint8)
        if not cv2.imwrite(str(folder / f"wall_{q}.png"), u8):
            raise OSError(f"failed writing {folder / f'wall_{q}.png'}")
    m_u8 = np.where(mapped, 255, 0).astype(np.uint8)
    if not cv2.imwrite(str(folder / "mapped.png"), m_u8):
        raise OSError(f"failed writing {folder / 'mapped.png'}")
    (folder / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


def has_wallgrid(series: str | None = None, wallgrid_dir: Path | None = None) -> bool:
    """Whether persisted `wall_{q}.png` and `mapped.png` exist for `series` (default `paths.WALLGRID_DIR`)."""
    folder = Path(wallgrid_dir) if wallgrid_dir is not None else paths.wallgrid_dir(series)
    return (folder / "mapped.png").is_file() and all((folder / f"wall_{q}.png").is_file() for q in paths.QUARTERS)


def load_wallgrid(
    series: str | None = None,
    wallgrid_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Load persisted `(grids_by_quarter, mapped)` from `data/zonereader/<series>/wallgrid/`."""
    folder = Path(wallgrid_dir) if wallgrid_dir is not None else paths.wallgrid_dir(series)
    mp = folder / "mapped.png"
    if not mp.is_file():
        raise FileNotFoundError(f"missing {mp}: run `sfzmaps zonereader wallgrid`")
    m_raw = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if m_raw is None:
        raise OSError(f"failed reading {mp}")
    mapped = m_raw >= 128
    grids: dict[str, np.ndarray] = {}
    for q in paths.QUARTERS:
        p = folder / f"wall_{q}.png"
        if not p.is_file():
            raise FileNotFoundError(f"missing {p}: run `sfzmaps zonereader wallgrid`")
        raw = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise OSError(f"failed reading {p}")
        if raw.shape != mapped.shape:
            raise ValueError(f"wallgrid shape mismatch: {p} has {raw.shape} vs mapped.png {mapped.shape}")
        grids[q] = raw.astype(np.float32) / 255.0
    return grids, mapped


def compose_oof_wall_grid(
    grids: dict[str, np.ndarray],
    lot_raster: np.ndarray | None = None,
    lot_quarter: np.ndarray | None = None,
) -> np.ndarray:
    """Compose a single strictly out-of-fold 2D wall probability grid where every pixel uses the quarter model
    (`boundary_{q}.pt`) that held out its quarter.

    Outside parcels, pixels follow `grid.QUARTER_SPLIT`; inside parcels (when `lot_raster` and `lot_quarter`
    are supplied), every pixel of parcel `i` uses `lot_quarter[i]` so even parcels straddling `QUARTER_SPLIT`
    and synthetic test grids stay strictly out-of-fold."""
    H, W = grids["nw"].shape
    oof = np.empty((H, W), dtype=np.float32)
    split_col = int(np.clip(np.ceil((grid.QUARTER_SPLIT[0] - grid.X0) / grid.FT_PER_PX - 0.5), 0, W))
    split_row = int(np.clip(np.floor((grid.Y1 - grid.QUARTER_SPLIT[1]) / grid.FT_PER_PX + 0.5), 0, H))
    oof[:split_row, :split_col] = grids["nw"][:split_row, :split_col]
    oof[:split_row, split_col:] = grids["ne"][:split_row, split_col:]
    oof[split_row:, :split_col] = grids["sw"][split_row:, :split_col]
    oof[split_row:, split_col:] = grids["se"][split_row:, split_col:]
    if lot_raster is not None and lot_quarter is not None:
        inside = lot_raster >= 0
        if inside.any():
            px_q = np.full((H, W), -1, dtype=np.int8)
            px_q[inside] = lot_quarter[lot_raster[inside]]
            for qi, q in enumerate(paths.QUARTERS):
                m = px_q == qi
                if m.any():
                    oof[m] = grids[q][m]
    return oof


def build_wallgrid(device: str | None = None, maps_dir: Path | None = None) -> dict:
    """Infer all 4 held-out `WallMapNet` 2D wall probability grids in one sheet pass and write atomically
    to `paths.wallgrid_dir()`."""
    threads.limit_pools()
    t0 = time.perf_counter()
    lots_ = lots_mod.load_lots()
    shape = lots_.lot.shape
    grids, mapped = infer_wall_grids_all(
        paths.SERIES, paths.BOUNDARY_MODEL_DIR, shape,
        device=device, maps_dir=maps_dir,
    )
    quarters: dict[str, dict] = {}
    for q in paths.QUARTERS:
        wg = grids[q]
        on = wg[mapped] if mapped.any() else np.empty(0, dtype=np.float32)
        quarters[q] = {
            "mean_prob": round(float(on.mean()), 6) if len(on) else 0.0,
            "frac_gt_50": round(float((on > 0.5).mean()), 6) if len(on) else 0.0,
        }

    summary = {
        "series": paths.SERIES,
        "shape": [int(shape[0]), int(shape[1])],
        "mapped_px": int(mapped.sum()),
        "quarters": quarters,
    }
    dst = paths.wallgrid_dir()
    part = runs.fresh_folder(dst)
    write_wallgrid(part, grids, mapped, summary)
    runs.replace_folder(part, dst)
    return {**summary, "folder": str(dst), "seconds": round(time.perf_counter() - t0, 1)}
