"""The frame finder's run: cut every map page and score the dev and test sheets.

Calibration (`calibrate_model`, stage `frame-calibrate`) and production model training (`fit`, stage `frame-model`) live
in `sfzmaps.frame.train` (re-exported here for callers), keeping their DVC code closure free of cutting and mosaic
modules.  Each page is decided on its own (`shape.decide`): the rectangle from the network's logits, refined on page
px with the learned frame-ink curve (`sumrect.fit`), and its corners on the same field (`corners`, boxes bounded by
the training labels), the removed blocks on the learned chances (`learned.apply`).
Page work runs on `PROCESSES` spawned workers, one maths thread each.
Outputs under `out` (default `data/frame`): `PAGE_FILES` per page in `<series>/<sheet>/` (`write_outputs`; scored sheets
under `DEV_DIR` or `TEST_DIR`, with `SCORES_FILE` and `FITS_FILE`), `PAGES_FILE`.
"""
from __future__ import annotations

import contextlib
import dataclasses
import gc
import json
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sfzmaps.frame import blocks as blk
from sfzmaps.frame import corners, data, decide, layout, learned, scores, shape, sumrect, train
from sfzmaps.frame.data import OUT, SheetId
from sfzmaps.frame.geometry import CORNERS, SIDES
from sfzmaps.frame.train import (  # noqa: F401 - re-exported for callers & tests
    DEV_LOGITS,
    MODEL_DIR,
    PROCESSES,
    TEMPERATURE_FOLDS,
    THREADS,
    RowsJob,
    StaleFeatures,
    _chances_strips,
    _cls,
    _json_default,
    _lum,
    _model_device,
    _name,
    _names,
    _sheet_lists,
    _write_json,
    calibrate_model,
    calibration_digest,
    calibration_stale,
    chance_rows,
    dev_logits_stale,
    fit,
    fit_chances,
    load_calibration,
    load_dev_logits,
    load_model,
    model_files,
    model_stale,
    pool_map,
    sample_patch_logits,
)

log = logging.getLogger(__name__)

PARAMS = shape.Params(lam_block=1e3)   # typed: the removed-block price, not yet measured
MIN_FREE_GB = 20        # computational: free disk `predict_all` needs under `out`

DEV_DIR = "dev"
TEST_DIR = "test"
SCORES_FILE = "scores.json"           # per sheet and pooled (`scores.split_scores`)
FITS_FILE = "fits.json"               # per sheet `fit_json`
OUTSIDE_PNG = "outside.png"           # 1-bit: deleted (outside the frame or a removed block)
OUTLINE_FILE = "outline.json"         # {"polygons": `decide.outline`, "maps": n, "shape": `fit_json` or null}
PAGES_FILE = "pages.json"             # every map page's corners, ink and seconds, in page order
PAGE_FILES = (OUTSIDE_PNG, OUTLINE_FILE)


class DiskFull(RuntimeError):
    """Less than `MIN_FREE_GB` free where the outputs go."""


class NoMapPage(ValueError):
    """A series named for `predict_series` has no map page."""


def sheet_dir(out: Path, sid: SheetId) -> Path:
    return out / sid[0] / sid[1]


# ---------------------------------------------------------------------------------------------------------------
# Compact chances and block-removal gating
# ---------------------------------------------------------------------------------------------------------------

def chances(zs: Sequence[np.ndarray], shape_: tuple[int, int], temperature: float) -> np.ndarray:
    """(3, h, w) chances: `layout.combine` of each seed's patch logits `zs` upsampled to `shape_` in 512-row strips."""
    h, w = int(shape_[0]), int(shape_[1])
    total = np.empty((3, h, w), dtype=np.float32)
    for y0, y1, s0, s1, s2 in _chances_strips(zs, (h, w), temperature):
        total[0, y0:y1] = s0
        total[1, y0:y1] = s1
        total[2, y0:y1] = s2
    return total


def _coarse_p2_upper_bound(zs: Sequence[np.ndarray], temperature: float) -> np.ndarray:
    """Provable per-`2x2`-cell upper bound on bilinearly interpolated `softmax(z / temperature)[2]`, averaged across
    seeds.  Because bilinear logits in a 2x2 cell satisfy `z0 >= min_2x2(z0)`, `z1 >= min_2x2(z1)`, `z2 <= max_2x2(z2)`,
    evaluating softmax at `(min z0, min z1, max z2)` upper-bounds `p2` at every interior sub-pixel."""
    inv_t = 1.0 / float(temperature)
    total = None
    for z in zs:
        z0 = np.asarray(z[0], dtype=np.float64)
        z1 = np.asarray(z[1], dtype=np.float64)
        z2 = np.asarray(z[2], dtype=np.float64)
        z0_lo = np.minimum(np.minimum(z0[:-1, :-1], z0[:-1, 1:]), np.minimum(z0[1:, :-1], z0[1:, 1:]))
        z1_lo = np.minimum(np.minimum(z1[:-1, :-1], z1[:-1, 1:]), np.minimum(z1[1:, :-1], z1[1:, 1:]))
        z2_hi = np.maximum(np.maximum(z2[:-1, :-1], z2[:-1, 1:]), np.maximum(z2[1:, :-1], z2[1:, 1:]))
        m = np.maximum(z0_lo, np.maximum(z1_lo, z2_hi))
        e0 = np.exp((z0_lo - m) * inv_t)
        e1 = np.exp((z1_lo - m) * inv_t)
        e2 = np.exp((z2_hi - m) * inv_t)
        p2_ub = e2 / (e0 + e1 + e2)
        total = p2_ub if total is None else total + p2_ub
    return total / float(len(zs))


def _chances_learned_compact(zs: Sequence[np.ndarray], lum: np.ndarray, temperature: float,
                             curve: learned.Chances) -> tuple[np.ndarray | None, np.ndarray]:
    """`(D float32 or None, p2_hi bool)` for single-map interior block removal without allocating full-page `(3, h, w)`.

    Gates on a provable 2x2-cell upper bound on `p2` (catching bilinear logit-interpolation spikes between adjacent
    coarse cells): when no cell can exceed the threshold (~80% of pages), returns `(None, empty)` in <1 ms; otherwise
    evaluates only the vertical row band covering candidate cells (padded by `max(200, 0.15 * h)`) and initializes
    rows outside that band to full map-ink keep cost `COST_MAP * (1 - lum)` so blocks cannot expand into uncomputed
    map rows."""
    h, w = lum.shape
    rows_c, cols_c = zs[0].shape[1], zs[0].shape[2]
    if rows_c >= 2 and cols_c >= 2:
        p2_ub = _coarse_p2_upper_bound(zs, temperature)
        p2_gate = np.maximum(p2_ub, learned.outside_chance(p2_ub, curve.ink))
        ys_c = np.flatnonzero(p2_gate.max(axis=1) > 0.05)
        if ys_c.size == 0:
            return None, np.zeros((0, 0), dtype=bool)
        pad_px = max(200, int(0.15 * h))
        y_start = max(0, int(math.floor(int(ys_c[0]) * h / rows_c)) - pad_px)
        y_end = min(h, int(math.ceil((int(ys_c[-1]) + 2) * h / rows_c)) + pad_px)
    else:
        y_start, y_end = 0, h
    c_map, c_frame = np.float32(decide.COST_MAP), np.float32(decide.COST_FRAME)
    D = np.empty((h, w), dtype=np.float32)
    if y_start > 0:
        D[:y_start] = c_map * (np.float32(1.0) - lum[:y_start])
    if y_end < h:
        D[y_end:] = c_map * (np.float32(1.0) - lum[y_end:])
    p2_hi = np.zeros((h, w), dtype=bool)
    level = decide.cut_level()
    for y0, y1, _, s1, s2 in _chances_strips(zs, (h, w), temperature, y_start=y_start, y_end=y_end):
        p1 = s1.astype(np.float64)
        p2 = s2.astype(np.float64)
        q = p1 + p2
        c = learned.outside_chance(q, curve.ink)
        share2 = np.where(q > 1e-6, p2 / np.maximum(q, 1e-6), 0.0)
        p0 = (1.0 - c).astype(np.float32)
        p1_l = (c * (1.0 - share2)).astype(np.float32)
        p2_l = (c * share2).astype(np.float32)
        ink = np.float32(1.0) - lum[y0:y1]
        D[y0:y1] = ink * (c_map * p0 - c_frame * (p1_l + p2_l))
        p2_hi[y0:y1] = p2_l > level
    return D, p2_hi


# ---------------------------------------------------------------------------------------------------------------
# A page's work, in a worker
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class PageJob:
    """One page's work: scan, each head's patch logits `zs`, temperature, maps, block bounds, learned chances, corner
    bounds, and `labels` (the label folder, for scoring)."""

    sid: SheetId
    page: Path
    zs: tuple
    temperature: float
    maps: int
    bounds: blk.BlockBounds
    chances: learned.Chances
    corner_bounds: corners.CornerBounds = corners.CornerBounds()
    labels: Path | None = None


def _r(x) -> float:
    return round(float(x), 3)


def _corners(cut: shape.Cut | None) -> dict | None:
    """{"top-left": {kind, radius, box (depths across its top/bottom and left/right sides) or None, cut (summed L
    removed)}, ...}; None without a `cut`."""
    if cut is None:
        return None
    return {"-".join(c): {"kind": ch.kind, "radius": _r(ch.radius),
                          "box": [_r(v) for v in ch.size] if ch.kind == "box" else None, "cut": _r(ch.cut)}
            for c, ch in cut.corners.items()}


def fit_json(cut: shape.Cut) -> dict:
    """The cut as JSON, px and degrees rounded to 3 decimals: frame (angle; per side offset or "page edge"; per
    corner arc radius), boxes, blocks and each corner (`_corners`)."""
    fr = cut.frame
    sides = {s: _r(fr.offset[s]) if fr.framed(s) else "page edge" for s in SIDES}
    return {"frame": {"angle": _r(fr.phi), "sides": sides, "arcs": {"-".join(c): _r(fr.arc[c]) for c in CORNERS}},
            "boxes": [{"corner": "-".join(b.corner), "angle": _r(b.phi),
                       "inner": {s: _r(v) for s, v in b.inner.items()}} for b in cut.boxes],
            "blocks": [{"kind": b.kind, "cx": _r(b.cx), "cy": _r(b.cy), "theta": _r(b.theta),
                        "p": [_r(v) for v in b.p]} for b in cut.blocks],
            "corners": _corners(cut)}


def _decide(job: PageJob, params: shape.Params, out: Path) -> tuple:
    """`shape.decide` of the job's page on its rectangle (`sumrect.fit`), outputs written under `out`: (lum, Decision,
    Cut or None).  For single-map pages, fits the frame and corners and frees `fit` (`fit.L` + integral image) before
    computing row-cropped `(D, p2_hi)` for interior block removal."""
    lum = data.load_luminance(job.page)
    if job.maps > 1:
        p_net = chances(job.zs, lum.shape, job.temperature)
        dec = decide.decide(p_net, lum, job.maps)
        cut = None
        del p_net
        write_outputs(out, job.sid, dec, job.maps, cut=cut, lum=lum)
    else:
        fit_res = sumrect.fit(job.zs, job.temperature, lum.shape, lum=lum, chances=job.chances)
        frame, cs = shape.fit_frame_and_corners(fit_res, job.corner_bounds)
        del fit_res
        D, p2_hi = _chances_learned_compact(job.zs, lum, job.temperature, job.chances)
        dec, cut = shape.decide_from_frame(frame, cs, None, lum, params, job.bounds, D=D, p2_hi=p2_hi)
        del D, p2_hi
        write_outputs(out, job.sid, dec, job.maps, cut=cut, lum=lum)
    return lum, dec, cut


def score_page(job: PageJob, params: shape.Params, out: Path) -> dict:
    """`_decide` a labelled page and score it against its label under `job.labels` (`scores.split_scores`): its
    scores row, with `fit_json`."""
    lum, dec, cut = _decide(job, params, out)
    split = scores.split_scores(dec.outside, dec.removed, data.load_label(*job.sid, root=job.labels),
                                data.load_remove(*job.sid, root=job.labels), lum)
    res = {"series": job.sid[0], "sheet": job.sid[1], "maps": job.maps, "split": split,
           "filled_ink": dec.filled_ink, "dropped_ink": dec.dropped_ink, "removed_ink": dec.removed_ink,
           "bounds": dataclasses.asdict(job.bounds), "fit": None if cut is None else fit_json(cut)}
    del lum, dec, cut
    gc.collect()
    return res


def predict_page(job: PageJob, params: shape.Params, out: Path) -> dict:
    """`_decide` a page: its `PAGES_FILE` row (corners, dropped and removed ink, block count or None, seconds)."""
    t0 = time.perf_counter()
    lum, dec, cut = _decide(job, params, out)
    res = {"corners": _corners(cut), "dropped_ink": dec.dropped_ink, "removed_ink": dec.removed_ink,
           "blocks": None if cut is None else len(cut.blocks), "seconds": time.perf_counter() - t0}
    del lum, dec, cut
    gc.collect()
    return res


def write_outputs(out: Path, sid: SheetId, decision: decide.Decision, maps: int,
                  cut: shape.Cut | None = None, lum: np.ndarray | None = None) -> None:
    """Write `PAGE_FILES` (`outside.png` and `outline.json`) under `out/<series>/<sheet>/`, and (when `lum` is
    provided) save `out/look/<series>/<sheet>.png` while `lum` and `deleted` are already in RAM."""
    d = sheet_dir(out, sid)
    d.mkdir(parents=True, exist_ok=True)
    deleted = decision.deleted

    def replace(name: str, write) -> None:
        tmp = d / (name + ".tmp")
        write(tmp)
        os.replace(tmp, d / name)

    replace(OUTSIDE_PNG, lambda f: Image.fromarray(deleted).save(f, format="PNG", compress_level=1))
    polygons = decide.outline(deleted)
    outline = {"polygons": polygons, "maps": maps,
               "shape": fit_json(cut) if cut is not None else None}
    replace(OUTLINE_FILE, lambda f: f.write_text(json.dumps(outline, default=_json_default)))
    for legacy in ("erased.png", "outside_prob.npz"):
        (d / legacy).unlink(missing_ok=True)
    if lum is not None:
        from sfzmaps.frame import look

        look.save_sheet_picture(out, sid, lum, deleted, polygons)


def _require_current(out: Path) -> None:
    reason = model_stale(out)
    if reason is not None:
        raise StaleFeatures(f"{reason}: refit the model first (`sfzmaps frame` fits it when it is stale)")


# ---------------------------------------------------------------------------------------------------------------
# The dev and test scores
# ---------------------------------------------------------------------------------------------------------------


def _deleted_boxes(boxes: list[dict]) -> int:
    """Count of labelled boxes with more than half their ink deleted (for the log line)."""
    return sum(1 for b in boxes if b["deleted_share"] > 0.5)


def _split_line(name: str, shares: dict, boxes: list[dict]) -> str:
    pct = scores.percent
    return (f"{name}: frame left {pct(shares['frame_left_share'])} | boxes left {pct(shares['box_left_share'])} "
            f"({_deleted_boxes(boxes)} of {len(boxes)} deleted) | map cut by frame "
            f"{pct(shares['map_cut_frame_share'])}, by boxes {pct(shares['map_cut_boxes_share'])}")


def sheet_line(row: dict) -> str:
    """One scored sheet's line of `format_split`."""
    return _split_line(f"{row['series']}/{row['sheet']}", scores.pooled_split([row["split"]]), row["split"]["boxes"])


def format_split(result: dict) -> str:
    """A `score_dev` or `score_test` result as text: one line per sheet, then the pooled line (summed ink over summed
    ink)."""
    rows = result["sheets"]
    lo, hi = result["temperature_interval"]
    lines = [f"{result['set']}: {len(rows)} sheets, temperature {result['temperature']:.3f} ({lo:.3f}-{hi:.3f})"]
    lines += [sheet_line(r) for r in rows]
    lines.append(_split_line(f"pooled ({len(rows)} sheets)", result["pooled"],
                             [b for r in rows for b in r["split"]["boxes"]]))
    return "\n".join(lines)


def _score_set(name: str, jobs: list[PageJob], where: Path, meta: dict) -> dict:
    """`score_page` on every job, then write `SCORES_FILE` and `FITS_FILE` under `where`; returns `SCORES_FILE`'s
    content."""
    for f in (SCORES_FILE, FITS_FILE):
        (where / f).unlink(missing_ok=True)
    rows = pool_map(score_page, jobs, PARAMS, where, label=f"{name} sheet", describe=sheet_line)
    fits = {f"{r['series']}/{r['sheet']}": r.pop("fit") for r in rows}
    _write_json(where / FITS_FILE, fits)
    _write_json(where / SCORES_FILE, {
        "set": name, "temperature": meta["temperature"], "temperature_interval": meta["temperature_interval"],
        "params": dataclasses.asdict(PARAMS), "sheets": rows,
        "pooled": scores.pooled_split([r["split"] for r in rows])})
    return json.loads((where / SCORES_FILE).read_text())


def _final_jobs(sids: Sequence[SheetId], logits: dict[SheetId, np.ndarray], meta: dict, counts: dict,
                labels: Path | None = None) -> dict[SheetId, PageJob]:
    """{sid: `PageJob`} on the final models' logits, calibration temperature & learned chances, and label-measured
    block and corner bounds."""
    train_sids = [tuple(s) for s in meta["sheets"]]
    bounds = blk.block_bounds(train_sids, root=data.LABELS)
    cbounds = corners.corner_bounds(train_sids, root=data.LABELS)
    fitted = learned.Chances.from_json(meta["chances"])
    return {sid: PageJob(sid=sid, page=data.page_path(*sid, work=data.WORK),
                         zs=tuple(logits[sid]),
                         temperature=float(meta["temperature"]), maps=counts[sid], bounds=bounds, chances=fitted,
                         corner_bounds=cbounds, labels=labels) for sid in sids}


def score_dev(out: Path = OUT, cal_path: Path | None = None) -> dict:
    """Cut and score each training sheet on its OOF dev logits (`out/dev_logits.npz`) and the block/corner bounds of
    the other folds' labels, written under `out/dev/`. `StaleFeatures` if calibration or dev logits are stale/missing."""
    reason = dev_logits_stale(out, cal_path)
    if reason is not None:
        raise StaleFeatures(f"{reason}: calibrate first (`sfzmaps frame --calibrate-only`)")
    cal = load_calibration(cal_path)
    torch.set_num_threads(THREADS)
    train_sids = [tuple(s) for s in cal["sheets"]]
    logits = load_dev_logits(out)
    counts = data.map_counts(data.PAGE_KINDS)
    fitted = learned.Chances.from_json(cal["chances"])
    jobs = []
    for fold in cal["folds"]:
        held = [tuple(s) for s in fold]
        rest = [s for s in train_sids if s not in set(held)]
        bounds = blk.block_bounds(rest, root=data.LABELS)
        cbounds = corners.corner_bounds(rest, root=data.LABELS)
        jobs += [PageJob(sid=sid, page=data.page_path(*sid, work=data.WORK), zs=tuple(logits[sid]),
                         temperature=float(cal["temperature"]), maps=counts[sid], bounds=bounds, chances=fitted,
                         corner_bounds=cbounds, labels=data.LABELS) for sid in held]
    return _score_set("dev", sorted(jobs, key=lambda j: j.sid), out / DEV_DIR, cal)


def score_test(out: Path = OUT, device: str = "cpu",
               turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> dict:
    """Cut each test sheet with the final model and score it against `data.TEST_LABELS`, written under `out/test/`.
    `StaleFeatures` if stale."""
    _require_current(out)
    models, meta = load_model(out)
    torch.set_num_threads(THREADS)
    _, test = _sheet_lists()
    mdev = _model_device(device)
    with turn():
        logits = layout.predict_pages(test, models, mdev)
    del models
    jobs = _final_jobs(test, logits, meta, data.map_counts(data.PAGE_KINDS), labels=data.TEST_LABELS)
    return _score_set("test", [jobs[sid] for sid in test], out / TEST_DIR, meta)


# ---------------------------------------------------------------------------------------------------------------
# Every page
# ---------------------------------------------------------------------------------------------------------------


def check_disk(out: Path) -> None:
    """`DiskFull` with less than `MIN_FREE_GB` free under `out` (or its nearest existing parent)."""
    where = out
    while not where.exists() and where != where.parent:
        where = where.parent
    free = shutil.disk_usage(where).free
    if free < MIN_FREE_GB * 1e9:
        raise DiskFull(f"only {free / 1e9:.1f} GB free under {where}; predicting every page needs {MIN_FREE_GB} GB "
                       "free (a safety margin): free some space first")


def predict_all(device: str, out: Path = OUT,
                turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> None:
    """Cut every map page with the final model (`_predict`) and write `PAGES_FILE`. Network inference runs on
    `device` inside `turn()`; page cutting runs on cpu workers after. `DiskFull`, or `StaleFeatures`."""
    check_disk(out)
    _require_current(out)
    models, meta = load_model(out)
    torch.set_num_threads(THREADS)
    pages = data.map_pages(data.PAGE_KINDS, data.WORK)
    mdev = _model_device(device)
    t0 = time.perf_counter()
    with turn():
        logits = layout.predict_pages(pages, models, mdev)
    log.info("FrameNet predicted %d pages in %.1f s on %s", len(pages), time.perf_counter() - t0, mdev)
    del models
    stats = _predict(pages, logits, meta, out)
    rows = [{"series": s, "sheet": h, **v} for (s, h), v in zip(pages, stats)]
    _write_json(out / PAGES_FILE, rows)


def _predict(pages: Sequence[SheetId], logits: dict[SheetId, np.ndarray], meta: dict, out: Path) -> list[dict]:
    """`predict_page` of `pages`, each on its own; rows in the order of `pages`."""
    jobs = _final_jobs(pages, logits, meta, data.map_counts(data.PAGE_KINDS))
    return pool_map(predict_page, [jobs[sid] for sid in pages], PARAMS, out, label="page")


def _remove_left_out(out: Path, series: Sequence[str], pages: Sequence[SheetId]) -> None:
    """For each of `series` only: delete outputs under `out/<series>/` of pages not in `pages`."""
    for s in series:
        keep = {h for t, h in pages if t == s}
        for d in sorted((out / s).iterdir()) if (out / s).is_dir() else []:
            if d.name not in keep:
                if d.is_dir():
                    shutil.rmtree(d)
                else:
                    d.unlink()
                log.info("%s: removed %s (no longer a map page of the series)", s, d)


STALE_FOR_CALIBRATION = "recalibrate first (`sfzmaps frame --calibrate-only` or `sfzmaps build --force frame-calibrate`)"
STALE_FOR_THE_STAGE = "refit the model (`sfzmaps frame --train-only` or `sfzmaps build --force frame-model`)"


def predict_series(device: str, series: Sequence[str], out: Path = OUT,
                   turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> None:
    """`predict_all` for the map pages of `series` only (stage `frame`), with no `PAGES_FILE`.

    The model is checked against the training labels first (`StaleFeatures`, with `STALE_FOR_THE_STAGE`). Then
    `_remove_left_out`, `FrameNet` inference inside `turn()`, and `_predict`. `DiskFull`; `NoMapPage` for a series
    with no map page."""
    check_disk(out)
    cal_reason = calibration_stale()
    if cal_reason is not None:
        raise StaleFeatures(f"{cal_reason}: {STALE_FOR_CALIBRATION}")
    reason = model_stale(out)
    if reason is not None:
        raise StaleFeatures(f"{reason}: {STALE_FOR_THE_STAGE}")
    every = data.map_pages(data.PAGE_KINDS, data.WORK)
    none = [s for s in series if not any(sid[0] == s for sid in every)]
    if none:
        raise NoMapPage(f"no map page of {', '.join(none)} under {data.WORK} (by {data.PAGE_KINDS}); nothing "
                         "predicted")
    pages = [sid for sid in every if sid[0] in set(series)]
    models, meta = load_model(out)
    torch.set_num_threads(THREADS)
    _remove_left_out(out, series, pages)
    mdev = _model_device(device)
    t0 = time.perf_counter()
    with turn():
        logits = layout.predict_pages(pages, models, mdev)
    log.info("FrameNet predicted %d pages in %.1f s on %s", len(pages), time.perf_counter() - t0, mdev)
    del models
    _predict(pages, logits, meta, out)


def predict_stage(series: Sequence[str], device: str | None = None, out: Path = OUT) -> None:
    """Stage `frame` (`sfzmaps frame --predict-only --series S ...`): `device` (default mps if available, else cpu),
    `data.check_split`, then `predict_series` in one GPU turn. Here so the stage's code (this import closure)
    holds it."""
    from sfzmaps import gpu

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    data.check_split(data.labelled_sheets(data.LABELS), data.test_sheets(data.TEST_LABELS))
    predict_series(device, series, out, turn=lambda: gpu.gpu_turn(True, device))
