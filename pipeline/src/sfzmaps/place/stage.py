"""Stage `warp-<series>`: join a series' sheets and warp them together with coupled crossing-TPS.

1. Validate every active-`map_type` sheet's inputs before reading or writing anything
   (page image, frame cut, street crossings matching today's frame cut, `way_up`,
   `data/placeref/today.npz`, and `inputs/sheet_neighbours.csv`).
2. Run `sfzmaps.place.join.run.join_series` (previews off) to join sheets into one citywide
   rigid world placement (`placement-<series>.json`).
3. Run `sfzmaps.place.join.warp.fit_series` to fit the coupled per-sheet affine + discrete
   thin-plate spline warp on street crossings (~1-2 s on CPU, zero GPU).
4. Write each sheet's `data/warp/<series>/<sheet>/` folder (`correction.npz`, `scores.json`,
   `warped.tif`, `warped_paper.tif` + footprints, `transform.json`) in parallel, plus a compact
   deterministic record in `data/stitch/<series>/`, then atomically swap both folders in.
"""
from __future__ import annotations

import contextlib
import json
import logging
import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from sfzmaps import config
from sfzmaps.place import crossings, inputs as place_inputs, placeref
from sfzmaps.place.join import run as join_run, warp as coupled_warp
from sfzmaps.place.streets import frame_cut_path, series_sheets, sha256

log = logging.getLogger(__name__)


def _streets_stage(series: str) -> str:
    return f"run `sfzmaps build streets-{series}`"


def require_inputs(series: str, sheets: list[str]) -> None:
    """Refuse (ValueError, one line per sheet, naming the stage to run) any missing or stale input."""
    bad = []
    for sheet in sheets:
        sid = f"{series}/{sheet}"
        page = config.WORK_DIR / series / sheet / "page.png"
        cut = frame_cut_path(series, sheet)
        f = crossings.path(config.DATA_DIR / "streets", series, sheet)
        if not page.is_file():
            bad.append(f"{sid}: no page image ({page}); {_streets_stage(series)} (its upstreams make the page)")
        elif not cut.is_file():
            bad.append(f"{sid}: no frame cut ({cut}); {_streets_stage(series)} (its upstream `frame` cuts the page)")
        elif not (f.is_file() and f.with_suffix(".json").is_file()):
            bad.append(f"{sid}: no street crossings ({f}); {_streets_stage(series)}")
        elif crossings.meta(f).get("frame_cut_sha256") != sha256(cut):
            bad.append(f"{sid}: its street crossings ({f}) were made from another frame cut than today's ({cut}); "
                       f"{_streets_stage(series)}")
    if bad:
        raise ValueError("\n".join(bad) + "\nnothing placed")


def require_reference() -> Path:
    """Verify `data/placeref/today.npz` exists, refusing by name when missing."""
    root = config.DATA_DIR / "placeref"
    if not (root / placeref.TODAY).is_file():
        raise ValueError(f"{root}: no {placeref.TODAY}; run `sfzmaps build place-reference`; nothing placed")
    return root


def _checked_sheets(series: str) -> list[str]:
    """The series' active-`map_type` sheets, refused by name before anything is read or written."""
    sheets = series_sheets(series)
    if not sheets:
        raise ValueError(f"{series}: no map sheet in inputs/page_kinds.csv (less its duplicate scans); nothing placed")
    require_inputs(series, sheets)
    for sid in (f"{series}/{s}" for s in sheets):
        place_inputs.way_up(sid)                                    # MissingWayUp names page_kinds.csv `way_up`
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
    """Spawn `workers` isolated processes for `coupled_warp.write_sheet` (GDAL/rasterio-safe, no torch)."""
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
            initializer=coupled_warp._worker_init,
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
    fit: coupled_warp.CoupledFit,
    keeps: dict,
    warp_dir: Path,
    workers: int,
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

    if workers <= 1:
        for s in sheets:
            _finish(s, lambda s=s: coupled_warp.write_sheet(
                warp_dir / s, series, s, fit.warps[s], keeps[s], fit.stats,
            ))
    else:
        with _worker_pool(workers) as pool:
            futures = {
                pool.submit(
                    coupled_warp.write_sheet, warp_dir / s, series, s, fit.warps[s], keeps[s], fit.stats,
                ): s
                for s in sheets
            }
            for f in as_completed(futures):
                _finish(futures[f], f.result)
    if failed:
        raise ValueError("\n".join(failed[s] for s in sorted(failed)) + "\nnothing placed")
    return {f"{series}/{s}": out[f"{series}/{s}"] for s in sheets}


def place_series(series: str, out_root: Path = config.DATA_DIR, workers: int | None = None) -> dict:
    """Stage `warp-<series>`: writes `out_root/warp/<series>/` and `out_root/stitch/<series>/`."""
    seconds: dict[str, float] = {}
    t = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal t
        seconds[name] = round(time.perf_counter() - t, 1)
        log.info("%s: %s in %.1f s", series, name, seconds[name])
        t = time.perf_counter()

    sheets = _checked_sheets(series)
    require_reference()
    try:
        edges = join_run.neighbour_edges(series, sheets)
    except join_run.Stop as e:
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
            joined = join_run.join_series(series, out=rec_new / "join", previews=False)
        except join_run.Stop as e:
            raise ValueError(f"{e}; nothing placed") from None
        expected = {s for a, b, _, _ in edges for s in (a, b)}
        not_joined = {s: r for s, r in (joined.get("not_joined") or {}).items() if s in expected}
        if not_joined:
            lines = [f"{series}/{s}: not joined ({reason})" for s, reason in sorted(not_joined.items())]
            raise ValueError("\n".join(lines) + "\nnothing placed")
        placed = {s: joined["world"][s] for s in sorted(expected, key=join_run.nat) if s in joined["world"]}
        missing = [s for s in expected if s not in placed]
        if missing:
            lines = [f"{series}/{s}: not placed by join" for s in sorted(missing)]
            raise ValueError("\n".join(lines) + "\nnothing placed")
        lap("join")

        fit, keeps = coupled_warp.fit_series(series, placed=placed)
        _json(rec_new / "warp.json", {"series": series, **fit.stats})
        lap("coupled warp")

        placed_sheets = sorted(fit.warps, key=join_run.nat)
        warp_new.mkdir(parents=True)
        n_workers = workers if workers is not None else min(len(placed_sheets), os.cpu_count() or 1)
        made = write_sheets(series, placed_sheets, fit, keeps, warp_new, n_workers)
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
