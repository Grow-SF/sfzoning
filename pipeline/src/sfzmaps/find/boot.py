"""Pass-1 bootstrap placements & lot labels for `find-model` (stage `find-boot-labels`).

Breaks the `find-model <-> warp` cycle without sacrificing accuracy:
  1. `find-boot-model` trains a Pass-1 street finder on the 36 hand-labelled crops (`--no-resize`).
  2. `find-boot-labels` (this module) runs Pass-1 street crossings and transforms-only coupled
     placements (no GeoTIFF warping) for the 15 hand-crop + lot-labelled series into
     `data/find/boot/`, then generates the 7 lot-labelled training sheets into `data/find/labels/`.
  3. `find-model` trains `data/find/runs/all-pieces/model.pt` with `resize=True` on both the
     36 hand crops and the 7 lot-labelled sheets, reading placements from `data/find/boot/warp/`.

Execution pipeline:
  - Loads & Conv+BN-fuses the boot model once and holds a single `gpu_turn` across all 15 series.
  - Prefetches `(lum, keep)` 2 sheets ahead across series boundaries on a 2-thread I/O pool.
  - Pipelines GPU inference directly into a bounded CPU crossings pool without persisting throwaway
    Pass-1 probability heatmaps (`data/find/boot/find/`).
  - Runs transforms-only `place_series` concurrently on CPU as each series' crossings finish, then
    immediately deletes that series' throwaway `data/find/boot/streets/<series>/` folder.
  - Deduplicates identical lot grounds (`ground_source_key`, so the three `2000-digital-*` series
    build `Ground` once) in the background while GPU inference runs, and computes `TRAIN_SHEETS`
    lot labels in parallel as soon as their boot placements finish.
"""
from __future__ import annotations

import gc
import logging
import os
import shutil
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from sfzmaps import config, gpu
from sfzmaps.find import data as find_data, lotlabels, model, read, wholesheet
from sfzmaps.find.device import default_device
from sfzmaps.place import streets, warp

log = logging.getLogger(__name__)


def _copy_grid_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(f".{lotlabels.GRID}.part")
    shutil.copy2(src, part)
    part.replace(dst)


def _series_pixels(series: str, sheet_names: list[str]) -> int:
    """Total pixel count across `sheet_names` from PNG headers (falls back to sheet count in synthetic tests)."""
    total = 0
    for sh in sheet_names:
        try:
            h, w = lotlabels.page_shape((series, sh))
            total += h * w
        except OSError:
            return len(sheet_names)
    return total


def _boot_order(series_sheets_map: dict[str, list[str]], train_series: list[str]) -> list[str]:
    """Order `BOOT_SERIES` so `TRAIN_SHEETS` series finish first (allowing `sheet_labels` to overlap with
    the remaining GPU work) and the smallest remaining book finishes last (minimizing the post-GPU tail)."""
    train_set = set(train_series)
    rest = [s for s in find_data.BOOT_SERIES if s not in train_set]
    rest.sort(key=lambda s: (-_series_pixels(s, series_sheets_map[s]), -len(series_sheets_map[s]), s))
    return [*train_series, *rest]


def _make_grounds(by_series: dict[str, list[str]]) -> dict[str, lotlabels.Ground]:
    """Build each distinct `ground_source_key` once sequentially (keeping peak RSS low while overlapping
    with GPU inference) and copy `grid.npz` atomically to sibling series."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for s in by_series:
        groups.setdefault(lotlabels.ground_source_key(s), []).append(s)

    grounds: dict[str, lotlabels.Ground] = {}
    for series_group in groups.values():
        primary = series_group[0]
        t0 = time.perf_counter()
        g = lotlabels.make_ground(primary)
        src_path = lotlabels.grid_path(primary)
        for sibling in series_group[1:]:
            _copy_grid_atomic(src_path, lotlabels.grid_path(sibling))
        log.info("boot-ground %s: built in %.1f s", ", ".join(series_group), time.perf_counter() - t0)
        for s in series_group:
            grounds[s] = g
    return grounds


def run_boot_labels(device: str | None = None, *, root: Path | None = None) -> None:
    """Run Pass-1 streets + transforms-only placement for `BOOT_SERIES`, then build `TRAIN_SHEETS` lot labels.

    `root` overrides where `find/boot` and `find/runs/boot/model.pt` live (default `config.DATA_DIR`); lot-label
    reads/writes follow `pages.OUT` and `lotlabels.PLACEMENTS["boot"]`, so isolated runs should set `SFZMAPS_DATA_DIR`
    or override those paths accordingly.
    """
    data_root = Path(root) if root is not None else config.DATA_DIR
    boot_root = data_root / "find" / "boot"
    model_path = data_root / "find" / "runs" / "boot" / "model.pt"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"{model_path}: no Pass-1 boot model; run `sfzmaps build find-boot-model` first"
        )

    # Validate every series & sheet upfront before loading the model or touching outputs.
    sheets_by_series: dict[str, list[str]] = {}
    refused: list[str] = []
    boot_set = set(find_data.BOOT_SERIES)
    for s, _ in find_data.TRAIN_SHEETS:
        if s not in boot_set:
            refused.append(f"{s}: in TRAIN_SHEETS but missing from BOOT_SERIES")
    for s in find_data.BOOT_SERIES:
        shs = streets.series_sheets(s)
        if not shs:
            refused.append(f"{s}: no map sheet in inputs/page_kinds.csv (less its duplicate scans)")
            continue
        sheets_by_series[s] = shs
        refused.extend(why for why in (wholesheet.check((s, sh)) for sh in shs) if why)
    if refused:
        raise ValueError("\n".join(refused) + "\nnothing read")

    by_series: dict[str, list[str]] = {}
    for s, sh in find_data.TRAIN_SHEETS:
        by_series.setdefault(s, []).append(sh)

    order = _boot_order(sheets_by_series, list(by_series))
    model_sha = streets.sha256(model_path)
    device = device or default_device()
    net = streets._network(model_path)
    if isinstance(net, model.FindNet):
        net = read.fuse_net(net)

    # Remove any throwaway Pass-1 heatmaps left behind by earlier builds (DVC persist: true).
    shutil.rmtree(boot_root / "find", ignore_errors=True)

    t0 = time.perf_counter()
    cpus = os.cpu_count() or 1
    cross_workers = max(1, min(4, max(1, cpus - 4)))
    inflight = threading.Semaphore(cross_workers + 1)
    run_folder = boot_root / "find" / "runs" / "boot"

    flat_items = [(s, sh) for s in order for sh in sheets_by_series[s]]
    use_prefetch = wholesheet.predict_sheet is streets._ORIG_PREDICT_SHEET and len(flat_items) > 1

    place_futs: list[Future] = []
    label_futs: list[Future] = []
    label_lock = threading.Lock()
    abort = threading.Event()
    remaining_labels = len(find_data.TRAIN_SHEETS)

    # Teardown order (reverse of context entry): place_pool -> cross_pool -> label_pool -> ground_pool.
    # This guarantees every `_place_one` finishes before `label_pool` shuts down.
    with (
        ThreadPoolExecutor(max_workers=1) as ground_pool,
        ThreadPoolExecutor(max_workers=max(1, min(2, len(find_data.TRAIN_SHEETS)))) as label_pool,
        ThreadPoolExecutor(max_workers=cross_workers) as cross_pool,
        ThreadPoolExecutor(max_workers=2) as place_pool,
    ):
        grounds_fut: Future[dict[str, lotlabels.Ground]] = ground_pool.submit(_make_grounds, by_series)

        def _cross_one(series: str, sheet: str, lv_box: list) -> tuple[str, int, float] | None:
            try:
                if abort.is_set():
                    lv_box.clear()
                    return None
                return streets._process_sheet_levels(
                    series,
                    sheet,
                    lv_box,
                    run="boot",
                    run_folder=run_folder,
                    out_dir=boot_root / "streets" / series,
                    model_sha=model_sha,
                    save_reads=False,
                )
            except BaseException:
                abort.set()
                raise
            finally:
                inflight.release()

        def _label_one(series: str, sheet: str, g: lotlabels.Ground) -> None:
            nonlocal remaining_labels
            if abort.is_set():
                return
            try:
                lab = lotlabels.sheet_labels((series, sheet), which="boot", ground_data=g)
                log.info("boot-labels %s/%s: sigma %.3f px, %d cuts", series, sheet, lab["sigma"], len(lab["cuts"].weight))
                should_gc = False
                with label_lock:
                    remaining_labels -= 1
                    if remaining_labels == 0 and grounds_fut.done():
                        grounds_fut.result().clear()
                        should_gc = True
                if should_gc:
                    gc.collect()
            except BaseException:
                abort.set()
                raise

        def _place_one(series: str, sheet_futs: list[Future], ts: float) -> None:
            try:
                n_sheets = 0
                for f in sheet_futs:
                    f.result()
                    n_sheets += 1
                if abort.is_set():
                    return
                warp.place_series(
                    series, out_root=boot_root, streets_root=boot_root / "streets", write_rasters=False,
                )
                shutil.rmtree(boot_root / "streets" / series, ignore_errors=True)
                log.info("boot-place %s: %d sheets placed in %.1f s", series, n_sheets, time.perf_counter() - ts)
                if series in by_series and not abort.is_set():
                    grounds = grounds_fut.result()
                    g = grounds[series]
                    with label_lock:
                        if not abort.is_set():
                            for sh in by_series[series]:
                                label_futs.append(label_pool.submit(_label_one, series, sh, g))
            except BaseException:
                abort.set()
                raise

        # Single continuous GPU turn across all 15 series, overlapped with prefetch + CPU crossings + placement.
        try:
            with gpu.gpu_turn(True, device):
                if isinstance(net, model.FindNet):
                    net = net.to(device).eval()
                t_gpu = time.perf_counter()
                series_futs: dict[str, list[Future]] = {}
                series_start: dict[str, float] = {}

                def _submit_sheet(s: str, sh: str, lv, sec: float) -> None:
                    if s not in series_futs:
                        series_futs[s] = []
                        series_start[s] = time.perf_counter()
                    log.info("%s/%s: read in %.1f s", s, sh, sec)
                    series_futs[s].append(cross_pool.submit(_cross_one, s, sh, [lv]))
                    if len(series_futs[s]) == len(sheets_by_series[s]):
                        place_futs.append(place_pool.submit(_place_one, s, series_futs.pop(s), series_start.pop(s)))

                if use_prefetch:
                    with ThreadPoolExecutor(max_workers=2) as io_pool:
                        prefetched: list[Future | None] = [
                            io_pool.submit(wholesheet.load_inputs, flat_items[i])
                            for i in range(min(2, len(flat_items)))
                        ]
                        for idx, (s, sh) in enumerate(flat_items):
                            if abort.is_set():
                                break
                            if idx + 2 < len(flat_items):
                                prefetched.append(io_pool.submit(wholesheet.load_inputs, flat_items[idx + 2]))
                            lum, keep = prefetched[idx].result()
                            prefetched[idx] = None
                            inflight.acquire()
                            submitted = False
                            try:
                                lv, sec = wholesheet.predict_sheet(net, (s, sh), device, lum=lum, keep=keep)
                                del lum, keep
                                _submit_sheet(s, sh, lv, sec)
                                del lv
                                submitted = True
                            finally:
                                if not submitted:
                                    inflight.release()
                else:
                    for s, sh in flat_items:
                        if abort.is_set():
                            break
                        inflight.acquire()
                        submitted = False
                        try:
                            lv, sec = wholesheet.predict_sheet(net, (s, sh), device)
                            _submit_sheet(s, sh, lv, sec)
                            del lv
                            submitted = True
                        finally:
                            if not submitted:
                                inflight.release()
                log.info("boot-gpu: %d sheets across %d series read in %.1f s",
                         len(flat_items), len(order), time.perf_counter() - t_gpu)

            # Wait for every placement, ground build, and lot-label sheet to finish (propagating any error).
            for pf in place_futs:
                pf.result()
            grounds_fut.result()
            with label_lock:
                pending_labels = list(label_futs)
            for lf in pending_labels:
                lf.result()
        except BaseException:
            abort.set()
            raise

    # Clean up the now-empty throwaway boot/streets tree (and ensure no boot/find exists).
    shutil.rmtree(boot_root / "streets", ignore_errors=True)
    shutil.rmtree(boot_root / "find", ignore_errors=True)
    log.info("find-boot-labels finished in %.1f s", time.perf_counter() - t0)
