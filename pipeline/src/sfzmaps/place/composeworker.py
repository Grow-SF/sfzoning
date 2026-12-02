"""The worker processes that compose a stitched series' sheets side by side (`place.stage.compose_sheets`).

A spawned worker imports this module to find `compose_sheet`, and with it only what the composite needs
(`place.compose` and what it imports): never `place.stage`, whose `place.streets` reaches the finder and torch at module
level. So a worker loads neither torch nor anything of the GPU.

`pool(workers)` starts the workers as the sheet warp does (`sheetwarp.run.correct_series`: spawned, logging set up
by `_log_to_stderr`), with one BLAS thread each (as the joint fit's starts, `stitch._all_starts`) and the data and
inputs folders passed as the environment `config` reads them from, so a worker reads the tree its parent reads.
"""
import contextlib
import logging
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

from sfzmaps import config
from sfzmaps.place import compose

# engineering: one BLAS thread per worker, so the workers running side by side do not oversubscribe the CPU
THREAD_ENV = ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def compose_sheet(job: dict) -> dict:
    """One sheet's composite placement, its correction grid and its files (`compose.finals`, `sheet_correction`,
    `write_sheet`) into `job["out"]`, from what `job` holds by value (the sheet's cut-down fit, the whole's grid and
    correction, the kept paper, the stitch and whole records) and the page by its path (`compose.write_sheet` reads
    data/work); the entry of a worker process. Returns the sheet's facts (its errors as `scores.json` names them:
    `error_px` the total, `grid_error_px` and `stitch_error_px` its two terms) and seconds."""
    t0 = time.perf_counter()
    sid, keep = job["sid"], job["keep"]
    series, sheet = sid.split("/")
    comp = compose.finals(job["fit"], job["grid"], job["whole"])[sid]
    sc = compose.sheet_correction(comp, keep.shape, keep, compose.start_spacing_px(comp))
    compose.write_sheet(job["out"], series, sheet, comp, sc, job["record"], job["whole_info"])
    return {"pad_px": int(sc.pad_px), "grid_spacing_px": float(sc.spacing_px), "error_px": float(sc.error_px),
            "grid_error_px": float(sc.grid_error_px), "stitch_error_px": float(sc.stitch_error_px),
            "edge_shift_px": {k: float(v) for k, v in sc.edge_shift_px.items()},
            "seconds": round(time.perf_counter() - t0, 1)}


def _log_to_stderr(level: int) -> None:
    """a spawned worker's logging, set up as the command's (as `sheetwarp.run._log_to_stderr`)"""
    logging.basicConfig(level=level, format="%(message)s")


@contextlib.contextmanager
def pool(workers: int):
    """`workers` spawned worker processes (see the module), the environment put back as it was afterwards"""
    env = {**{k: "1" for k in THREAD_ENV}, "SFZMAPS_DATA_DIR": str(config.DATA_DIR),
           "SFZMAPS_INPUTS_DIR": str(config.INPUTS_DIR)}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_log_to_stderr,
                                 initargs=(logging.getLogger().getEffectiveLevel(),)) as executor:
            yield executor
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
