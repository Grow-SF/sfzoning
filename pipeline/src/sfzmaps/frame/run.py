"""The frame finder's run: fit the model, score the dev and test sheets, cut every map page.

`fit`: features (`layout.extract_all`); the training sheets (`data.LABELS`) dealt into `TEMPERATURE_FOLDS` folds, per
fold `layout.HEAD_SEEDS` heads trained on the other folds give the held-out dev logits; final heads on every training
sheet; then the temperature (`calibrate`), the learned chances (`learned.fit`) and the border model
(`measure.fit_border_model`), all on the dev logits; `model/model.json` last. Test sheets (`data.TEST_LABELS`) fit
nothing (`data.check_split`).
Each page (`shape.decide`): the network's chances (`chances`) decide the frame and corners, the learned chances
(`learned.apply`) read the rules and decide the removed blocks; a series' pages share one year (`_with_years`).
Page work runs on `PROCESSES` spawned workers, one maths thread each.
Outputs under `out` (default `data/frame`): `PAGE_FILES` per page in `<series>/<sheet>/` (`write_outputs`; scored sheets
under `DEV_DIR` or `TEST_DIR`, with `SCORES_FILE` and `FITS_FILE`), the model in `MODEL_DIR`, `PAGES_FILE`.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import multiprocessing
import os
import shutil
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from sfzmaps.frame import blocks as blk
from sfzmaps.frame import (
    calibrate,
    corners,
    data,
    decide,
    layout,
    learned,
    measure,
    rules,
    scores,
    shape,
    spreads,
    year,
)
from sfzmaps.frame.data import OUT, SheetId
from sfzmaps.frame.geometry import CORNERS, SIDES
from sfzmaps.solver import threads

log = logging.getLogger(__name__)

TEMPERATURE_FOLDS = 4   # computational: folds of the training sheets for the dev logits
PARAMS = shape.Params(lam_block=1e3)   # typed: the removed-block price, not yet measured
PROCESSES = 4           # computational: worker processes for the page work
THREADS = 4             # computational: torch threads in this process
MIN_FREE_GB = 20        # computational: free disk `predict_all` needs under `out`

MODEL_DIR = "model"                   # head-<seed>.pt, DEV_LOGITS, BORDER_ROWS, model.json
DEV_LOGITS = "dev_logits.npz"         # per training sheet "series/sheet": float32 (seeds, classes, rows, cols)
BORDER_ROWS = "border_rows.npz"       # the training sheets' border measures (`measure.save_measures`)
DEV_DIR = "dev"
TEST_DIR = "test"
SCORES_FILE = "scores.json"           # per sheet and pooled (`scores.split_scores`)
FITS_FILE = "fits.json"               # per sheet `fit_json`
REDUCER_FILE = "reducer.npz"          # `layout.extract_all`'s
OUTSIDE_PNG = "outside.png"           # 1-bit: deleted (outside the frame or a removed block)
PROB_FILE = "outside_prob.npz"        # key q: learned p1 + p2 as uint8 round(255 q), for weighing ink downstream
ERASED_PNG = "erased.png"             # the scan in its mode (1-bit as 8-bit grey), deleted px the kept px's median
OUTLINE_FILE = "outline.json"         # {"polygons": `decide.outline`, "maps": n, "shape": `fit_json` or null}
PAGES_FILE = "pages.json"             # every map page's choices and ink, least certain first (`rank_pages`)
PAGE_FILES = (OUTSIDE_PNG, PROB_FILE, ERASED_PNG, OUTLINE_FILE)


class DiskFull(RuntimeError):
    """Less than `MIN_FREE_GB` free where the outputs go."""


class StaleFeatures(RuntimeError):
    """The model is stale (`model_stale`)."""


class NoMapPage(ValueError):
    """A series named for `predict_series` has no map page."""


def sheet_dir(out: Path, sid: SheetId) -> Path:
    return out / sid[0] / sid[1]


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{type(o).__name__} is not JSON serialisable")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_json_default))
    os.replace(tmp, path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _lum(sid: SheetId) -> np.ndarray:
    return data.load_luminance(data.page_path(*sid, work=data.WORK))


def _cls(sid: SheetId, shape_: tuple[int, int], root: Path | None = None) -> np.ndarray:
    root = data.LABELS if root is None else root
    return data.class_mask(data.load_label(*sid, root=root), data.load_remove(*sid, root=root), shape_)


def _name(sid: SheetId) -> str:
    return f"{sid[0]}/{sid[1]}"


def _names(pages: Sequence[SheetId]) -> list[str]:
    return [_name(s) for s in pages]


def _sheet_lists() -> tuple[list[SheetId], list[SheetId]]:
    """(training sheets, test sheets), each sorted, from the label folders as they are now."""
    return (sorted(set(data.labelled_sheets(data.LABELS))), sorted(set(data.test_sheets(data.TEST_LABELS))))


# ---------------------------------------------------------------------------------------------------------------
# The process pool
# ---------------------------------------------------------------------------------------------------------------

def _init_worker() -> None:
    """Worker setup: one OpenCV and torch thread (BLAS is pinned by `_pinned_environment`), warnings logged."""
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")


@contextlib.contextmanager
def _pinned_environment():
    """Set `threads.ONE_THREAD` and `threads.QUIET_POOLS` in the environment for the duration, so spawned workers
    start pinned; this process's already-loaded libraries are unaffected."""
    pins = {**threads.ONE_THREAD, **threads.QUIET_POOLS}
    saved = {k: os.environ.get(k) for k in pins}
    os.environ.update(pins)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def pool_map(fn: Callable, items: Sequence, *args, label: str = "",
             describe: Callable[[object], str] | None = None) -> list:
    """`[fn(item, *args) for item in items]`, in order, on up to `PROCESSES` spawned workers (in this process when
    `PROCESSES` <= 1 or one item). `fn` must be module-level. With a `label`, logs each result as it completes."""
    items = list(items)
    n = len(items)
    t0 = time.perf_counter()

    def note(i: int, r) -> None:
        if label:
            log.info("%s %d/%d (%.0f s)%s", label, i, n, time.perf_counter() - t0,
                     f": {describe(r)}" if describe is not None else "")

    if PROCESSES <= 1 or n <= 1:
        out = []
        for i, item in enumerate(items, 1):
            out.append(fn(item, *args))
            note(i, out[-1])
        return out
    with _pinned_environment(), concurrent.futures.ProcessPoolExecutor(
            min(PROCESSES, n), mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker) as ex:
        futures = {ex.submit(fn, item, *args): k for k, item in enumerate(items)}
        out = [None] * n
        for i, f in enumerate(concurrent.futures.as_completed(futures), 1):
            out[futures[f]] = f.result()
            note(i, out[futures[f]])
        return out


# ---------------------------------------------------------------------------------------------------------------
# The layout: features, heads, chances
# ---------------------------------------------------------------------------------------------------------------


def feature_pages(sheets: Sequence[SheetId]) -> list[SheetId]:
    """Every map page and `sheets` (training and test), sorted: the reducer's pages, shared by fit, scoring and
    prediction."""
    return sorted(set(data.map_pages(data.PAGE_KINDS, data.WORK)) | set(sheets))


def extract_features(sheets: Sequence[SheetId], device: str, out: Path = OUT, record: dict | None = None) -> dict:
    """`layout.extract_all` over `feature_pages(sheets)`; returns the reducer record (`file`, `sha256`, `pages`).

    With a model's `record`: `StaleFeatures` if the page list differs (before extracting) or the reducer's sha256
    does (after). Only `fit` fits a reducer."""
    pages = feature_pages(sheets)
    if record is not None and record.get("pages") != _names(pages):
        raise StaleFeatures("the pages changed since the model was fitted: refit it")
    layout.extract_all(pages, device, out)
    now = {"file": REDUCER_FILE, "sha256": _sha256(out / REDUCER_FILE), "pages": _names(pages)}
    if record is not None and now["sha256"] != record["sha256"]:
        raise StaleFeatures(f"{out / REDUCER_FILE} is not the reducer the model was fitted on: refit it")
    return now


def load_features(out: Path, sid: SheetId) -> np.ndarray:
    return np.load(layout.features_dir(out) / sid[0] / f"{sid[1]}.npy")


def _features_and_targets(labelled: Sequence[SheetId], out: Path) -> tuple[dict, dict]:
    """({sid: features}, {sid: `layout.patch_targets`}) of the labelled sheets."""
    feats, targets = {}, {}
    for sid in labelled:
        f = load_features(out, sid)
        lum = _lum(sid)
        g = layout.grid(lum.shape)
        if f.shape[1:] != g:
            raise ValueError(f"{sid[0]}/{sid[1]}: features are {f.shape[1:]}, the page's grid {g}: extract again")
        feats[sid] = f
        targets[sid] = layout.patch_targets(_cls(sid, lum.shape), lum, g)
    return feats, targets


def _train(feats: dict, targets: dict, rest: Sequence[SheetId], seed: int, device: str) -> tuple:
    t0 = time.perf_counter()
    head = layout.train_head([feats[s] for s in rest], [targets[s] for s in rest], seed, _head_device(device))
    return head, time.perf_counter() - t0


def _head_device(device: str) -> str:
    """mps if `device` is mps, else cpu."""
    return "mps" if device == "mps" else "cpu"


def chances(zs: Sequence[np.ndarray], shape_: tuple[int, int], temperature: float) -> np.ndarray:
    """(3, h, w) chances: `layout.combine` of each seed's patch logits `zs` upsampled to `shape_`, one seed in memory
    at a time (same sums, same order)."""
    total = None
    for z in zs:
        q = layout.combine([layout.page_logits(z, shape_)], temperature)
        if total is None:
            total = q
        else:
            total += q
    total /= np.float32(len(zs))
    return total


def sample_patch_logits(zs: Sequence[np.ndarray], cls: np.ndarray, lum: np.ndarray, rng,
                        n: int) -> tuple[np.ndarray, np.ndarray]:
    """`calibrate.sample` of the patch logits `zs` upsampled to the page, one seed in memory at a time (same px)."""
    idx = calibrate.draw(lum, rng, n)
    z = np.stack([layout.page_logits(a, lum.shape).reshape(a.shape[0], -1)[:, idx] for a in zs]).astype(np.float32)
    return z, np.asarray(cls).ravel()[idx].astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------
# A page's work, in a worker
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class PageJob:
    """One page's work: scan, each head's patch logits `zs`, temperature, maps, block bounds, learned chances, border
    model, and `labels` (the label folder, for scoring); `turned` the scan lies on its side (`data.turned_sheets`).
    The year fields are `shape.decide`'s, set by `_with_years` (None for a page alone); `record` carries no rule
    labels and `year_frame` no per-sheet choices."""

    sid: SheetId
    page: Path
    zs: tuple
    temperature: float
    maps: int
    bounds: blk.BlockBounds
    chances: learned.Chances
    border: spreads.BorderModel
    labels: Path | None = None
    record: shape.SidesRecord | None = None
    sheet_year: year.SheetYear | None = None
    year_frame: year.Year | None = None
    year_corners: corners.YearCorners | None = None
    page_corners: corners.PageCorners | None = None
    turned: bool = False


def _load(job: PageJob) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    """(lum, network chances, learned chances, `rules.rule_labels`) of the job's page."""
    lum = data.load_luminance(job.page)
    labels = rules.rule_labels(lum)
    p_net = chances(job.zs, lum.shape, job.temperature)
    p_learned = learned.apply(p_net, lum, job.chances, labels)
    return lum, p_net, p_learned, labels


def sides_page(job: PageJob) -> shape.SidesRecord | None:
    """`shape.sides_pass` of the job's page (a worker), or None with no map region. The record returns without its
    rule labels (a full-page image); `_load` recomputes them in later passes."""
    lum, p_net, _, labels = _load(job)
    record = shape.sides_pass(p_net, lum, job.border, labels, job.sid, job.turned)
    return None if record is None else dataclasses.replace(record, labels=None)


@dataclasses.dataclass(frozen=True, eq=False)
class CornersJob:
    """One page's corner work: its `job`, its sides `record`, and `years`, one (border model, `year.SheetYear`,
    L_max) per year it takes part in."""

    job: PageJob
    record: shape.SidesRecord
    years: tuple


def corners_page(cj: CornersJob) -> list[corners.PageCorners]:
    """`shape.corners_pass` of the page for each of `cj.years` (a worker), the page loaded once."""
    lum, p_net, p_learned, _ = _load(cj.job)
    return [shape.corners_pass(cj.record, p_net, p_learned, lum, model, sheet_year, L_max)
            for model, sheet_year, L_max in cj.years]


def _r(x) -> float:
    return round(float(x), 3)


def _choice(c) -> dict:
    """{kind, certainty, log_odds} of a `snap.EdgeChoice` or `corners.CornerChoice`; log_odds None for a sole
    candidate."""
    return {"kind": c.kind, "certainty": float(c.certainty),
            "log_odds": None if c.log_odds is None else float(c.log_odds)}


def _choices(cut: shape.Cut | None) -> dict:
    """{"sides", "corners" ("top-left", ...), "least" (`shape.Cut.least`)}; all None without a `cut`."""
    if cut is None:
        return {"sides": None, "corners": None, "least": None}
    what, lo, cert = cut.least()
    return {"sides": {s: _choice(cut.sides[s]) for s in SIDES},
            "corners": {"-".join(c): _choice(cut.corners[c]) for c in CORNERS},
            "least": {"what": what, "log_odds": None if lo is None else float(lo), "certainty": float(cert)}}


def fit_json(cut: shape.Cut) -> dict:
    """The cut as JSON, px and degrees rounded to 3 decimals: frame (angle; per side offset, tilt, bow or "page
    edge"; per corner arc radius), boxes, blocks, `_choices` (unrounded, as `rank_pages` compares them) and `year`
    (`shape.Cut`)."""
    fr = cut.frame
    sides = {s: {"offset": _r(fr.offset[s]), "tilt": _r(fr.tilt[s]), "bow": _r(fr.bow[s])} if fr.framed(s)
             else "page edge" for s in SIDES}
    ch = _choices(cut)
    return {"frame": {"angle": _r(fr.phi), "sides": sides, "arcs": {"-".join(c): _r(fr.arc[c]) for c in CORNERS}},
            "boxes": [{"corner": "-".join(b.corner), "angle": _r(b.phi),
                       "inner": {s: _r(v) for s, v in b.inner.items()}} for b in cut.boxes],
            "blocks": [{"kind": b.kind, "cx": _r(b.cx), "cy": _r(b.cy), "theta": _r(b.theta),
                        "p": [_r(v) for v in b.p]} for b in cut.blocks],
            "sides": ch["sides"], "corners": ch["corners"], "year": cut.year}


def _decide(job: PageJob, params: shape.Params, out: Path) -> tuple:
    """`shape.decide` of the job's page, outputs written under `out`: (lum, Decision, Cut or None)."""
    lum, p_net, p_learned, labels = _load(job)
    record = None if job.record is None else dataclasses.replace(job.record, labels=labels)
    dec, cut = shape.decide(p_net, p_learned, lum, job.border, params, job.bounds, job.maps, labels=labels,
                            record=record, sheet_year=job.sheet_year, year_corners=job.year_corners,
                            page_corners=job.page_corners, year_frame=job.year_frame)
    del labels, p_net, record
    write_outputs(out, job.sid, p_learned, dec, job.maps, page=job.page, cut=cut)
    return lum, dec, cut


def score_page(job: PageJob, params: shape.Params, out: Path) -> dict:
    """`_decide` a labelled page and score it against its label under `job.labels` (`scores.split_scores`): its
    scores row, with `fit_json`."""
    lum, dec, cut = _decide(job, params, out)
    split = scores.split_scores(dec.outside, dec.removed, data.load_label(*job.sid, root=job.labels),
                                data.load_remove(*job.sid, root=job.labels), lum)
    return {"series": job.sid[0], "sheet": job.sid[1], "maps": job.maps, "split": split,
            "filled_ink": dec.filled_ink, "dropped_ink": dec.dropped_ink, "removed_ink": dec.removed_ink,
            "least": _choices(cut)["least"], "bounds": dataclasses.asdict(job.bounds),
            "fit": None if cut is None else fit_json(cut)}


def predict_page(job: PageJob, params: shape.Params, out: Path) -> dict:
    """`_decide` a page: its `PAGES_FILE` row (`_choices`, dropped and removed ink, block count or None, seconds)."""
    t0 = time.perf_counter()
    _, dec, cut = _decide(job, params, out)
    return {**_choices(cut), "dropped_ink": dec.dropped_ink, "removed_ink": dec.removed_ink,
            "blocks": None if cut is None else len(cut.blocks), "seconds": time.perf_counter() - t0}


def write_outputs(out: Path, sid: SheetId, p: np.ndarray, decision: decide.Decision, maps: int,
                  page: Path | None = None, cut: shape.Cut | None = None) -> None:
    """Write `PAGE_FILES` (see the constants). `p`: (3, h, w) learned chances; `page`: the scan (default under
    `data.WORK`); `cut`: None for the per-pixel cut."""
    d = sheet_dir(out, sid)
    d.mkdir(parents=True, exist_ok=True)
    deleted = decision.deleted
    page = data.page_path(*sid, work=data.WORK) if page is None else page

    def replace(name: str, write) -> None:
        tmp = d / (name + ".tmp")
        write(tmp)
        os.replace(tmp, d / name)

    replace(OUTSIDE_PNG, lambda f: Image.fromarray(deleted).save(f, format="PNG"))
    q = np.round(np.clip(p[1] + p[2], 0.0, 1.0) * 255.0).astype(np.uint8)

    def save_q(f: Path) -> None:
        with open(f, "wb") as fh:
            np.savez_compressed(fh, q=q)
    replace(PROB_FILE, save_q)

    with Image.open(page) as im:
        # 1-bit as 8-bit grey (the median may fall between 0 and 1); palette as RGB (no median of indices)
        a = np.array(im.convert({"1": "L", "P": "RGB"}.get(im.mode, im.mode)))
    if a.shape[:2] != deleted.shape:
        raise ValueError(f"{sid}: page is {a.shape[:2]}, the decision {deleted.shape}")
    kept = a[~deleted] if not deleted.all() else a.reshape(-1, *a.shape[2:])   # nothing kept: the whole page's median
    a[deleted] = np.round(np.median(kept, axis=0)).astype(a.dtype)
    replace(ERASED_PNG, lambda f: Image.fromarray(a).save(f, format="PNG"))

    outline = {"polygons": decide.outline(deleted), "maps": maps,
               "shape": fit_json(cut) if cut is not None else None}
    replace(OUTLINE_FILE, lambda f: f.write_text(json.dumps(outline, default=_json_default)))


@dataclasses.dataclass(frozen=True, eq=False)
class RowsJob:
    """One training sheet's learned-chance rows: scan, label folder, dev logits per seed, temperature."""

    sid: SheetId
    page: Path
    zs: tuple
    temperature: float
    labels: Path


def chance_rows(job: RowsJob) -> dict:
    """`learned.rule_rows` and `learned.ink_rows` of a training sheet's dev chances and label (a worker)."""
    lum = data.load_luminance(job.page)
    p = chances(job.zs, lum.shape, job.temperature)
    cls = _cls(job.sid, lum.shape, job.labels)
    labels = rules.rule_labels(lum)
    return {"series": job.sid[0], "sheet": job.sid[1], "rules": learned.rule_rows(p, lum, cls, labels),
            "ink": learned.ink_rows(p, lum, cls, labels)}


def _rows_line(r: dict) -> str:
    return (f"{r['series']}/{r['sheet']}: {len(r['rules'])} rules (ink {r['rules'][:, 0].sum():.0f}), other ink "
            f"{r['ink'][:, 0].sum():.0f}")


def fit_chances(train: Sequence[SheetId], dev: dict, temperature: float) -> dict:
    """`learned.fit` on every training sheet's dev chances (`dev` logits at `temperature`) and label: the
    `model.json` "chances" entry, with what it was fitted on."""
    t0 = time.perf_counter()
    jobs = [RowsJob(sid=sid, page=data.page_path(*sid, work=data.WORK), zs=tuple(dev[sid]),
                    temperature=float(temperature), labels=data.LABELS) for sid in train]
    rows = pool_map(chance_rows, jobs, label="chances sheet", describe=_rows_line)
    rule = np.concatenate([r["rules"] for r in rows])
    ink = np.sum([r["ink"] for r in rows], axis=0)
    got = learned.fit(rule, ink)
    a, b, g = got.rule
    i0, i1 = got.ink
    log.info("learned chances from %d sheets (%d rules) in %.0f s: rules sigmoid(%.3f + %.3f logit(reading) + %.3f "
             "log(length px)); other ink sigmoid(%.3f + %.3f logit(reading)), even odds at a reading of %.3f",
             len(rows), len(rule), time.perf_counter() - t0, a, b, g, i0, i1, 1.0 / (1.0 + np.exp(i0 / i1)))
    return {**got.to_json(), "fitted_on": {"sheets": len(rows), "rules": int(len(rule)),
                                           "rule_ink": float(rule[:, 0].sum()), "other_ink": float(ink[:, 0].sum())}}


@dataclasses.dataclass(frozen=True, eq=False)
class BorderJob:
    """One training sheet's border measure: scan, label folder, dev logits per seed, temperature, fold, and whether
    the scan lies on its side (`data.turned_sheets`)."""

    sid: SheetId
    page: Path
    zs: tuple
    temperature: float
    fold: int
    labels: Path
    turned: bool = False


def border_jobs(sheets: Sequence[SheetId], dev: dict, temperature: float, folds: Sequence[Sequence],
                work: Path, labels: Path) -> list[BorderJob]:
    """One `BorderJob` per sheet; `fold` the index in `folds` of the fold holding it."""
    fold_of = {tuple(s): k for k, f in enumerate(folds) for s in f}
    turned = data.turned_sheets(data.PAGE_KINDS)
    return [BorderJob(sid=sid, page=data.page_path(*sid, work=work), zs=tuple(dev[sid]),
                      temperature=float(temperature), fold=fold_of[sid], labels=labels, turned=sid in turned)
            for sid in sheets]


def border_measure(job: BorderJob) -> measure.PageMeasure | None:
    """`measure.page_measure` of a training sheet's dev chances and label (a worker); None unless the label has one
    map outline."""
    polys = data.load_label(*job.sid, root=job.labels)
    if len(polys) != 1:
        log.warning("%s/%s: %d map outlines in its label, not one: its border is not measured", *job.sid, len(polys))
        return None
    lum = data.load_luminance(job.page)
    return measure.page_measure(job.sid, job.fold, chances(job.zs, lum.shape, job.temperature), polys[0], lum,
                                job.turned)


def _measure_line(m: measure.PageMeasure | None) -> str:
    if m is None:
        return "not measured (its label is not one map outline)"
    kinds = ", ".join(m.label.corners[c].kind for c in CORNERS)
    return f"{m.sid[0]}/{m.sid[1]}: {len(m.points)} border points; corners {kinds}"


def measure_borders(jobs: Sequence[BorderJob]) -> list[measure.PageMeasure]:
    """`border_measure` of every job, the unmeasured left out."""
    got = pool_map(border_measure, jobs, label="border sheet", describe=_measure_line)
    return [m for m in got if m is not None]


@dataclasses.dataclass(frozen=True, eq=False)
class SideRowsJob:
    """One training sheet's side rows: its `BorderJob`, its `measure.PageMeasure` and the fitted `point_side`."""

    job: BorderJob
    measured: measure.PageMeasure
    point_side: spreads.Family


def side_rows_page(j: SideRowsJob) -> measure.PageMeasure:
    """`measure.with_side_rows` of a training sheet on its dev chances (a worker)."""
    lum = data.load_luminance(j.job.page)
    return measure.with_side_rows(j.measured, lum, chances(j.job.zs, lum.shape, j.job.temperature), j.point_side)


def fit_border(train: Sequence[SheetId], dev: dict, temperature: float, folds: Sequence[Sequence],
               out: Path = OUT) -> dict:
    """Measure every training sheet (`measure_borders`), then its side rows about the network's rectangle under the
    fitted `point_side` (`side_rows_page`), write the measures to `BORDER_ROWS` (`score_dev` refits per fold from them;
    the rows keep the all-fold `point_side`, a second-order leak), and return `measure.fit_border_model` on all of
    them as JSON (`model.json`'s "border")."""
    t0 = time.perf_counter()
    jobs = border_jobs(train, dev, temperature, folds, data.WORK, data.LABELS)
    measures = measure_borders(jobs)
    side_fit = measure.fit_point_side(measures)
    by_sid = {tuple(j.sid): j for j in jobs}
    measures = pool_map(side_rows_page, [SideRowsJob(by_sid[tuple(m.sid)], m, side_fit.point_side) for m in measures],
                        label="side rows")
    d = out / MODEL_DIR
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (BORDER_ROWS + ".tmp")
    measure.save_measures(tmp, measures)
    os.replace(tmp, d / BORDER_ROWS)
    model = measure.fit_border_model(measures, side_fit)
    log.info("border model from %d of %d training sheets in %.0f s: corners %s, page-edge share %.3f", len(measures),
             len(train), time.perf_counter() - t0, model.corner_counts, model.edge_share)
    return model.to_json()


# ---------------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------------


def _save_head(head, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(head.state_dict(), tmp)
    os.replace(tmp, path)


def fit(device: str, out: Path = OUT,
        turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> dict:
    """Fit the model (see the module) and return `model.json` as written.

    ValueError, before any I/O, for a sheet both training and test. Features and heads run on `device` inside
    `turn()`; the rest on cpu. `model.json` is deleted first, so an interrupted fit leaves no model. A model stale only
    for its learned chances or border model (`_heads_stale` None) gets those alone, heads and temperature kept."""
    train, test = _sheet_lists()
    data.check_split(train, test)
    if len(train) < TEMPERATURE_FOLDS:
        raise ValueError(f"{len(train)} training sheet(s): {TEMPERATURE_FOLDS} folds need at least as many")
    d = out / MODEL_DIR
    torch.set_num_threads(THREADS)
    if _heads_stale(out) is None:
        meta = json.loads((d / "model.json").read_text())
        need_chances, need_border = "chances" not in meta, _border_stale(out, meta) is not None
        if need_chances or need_border:
            log.info("the heads, dev logits and temperature (%.3f) are current: fitting the %s only",
                     meta["temperature"], " and the ".join(n for n, w in (("learned chances", need_chances),
                                                                          ("border model", need_border)) if w))
            dev = load_dev_logits(out)
            if need_chances:
                meta["chances"] = fit_chances(train, dev, float(meta["temperature"]))
                meta["level"] = decide.cut_level()
            if need_border:
                meta["border"] = fit_border(train, dev, float(meta["temperature"]),
                                            [[tuple(s) for s in f] for f in meta["folds"]], out)
            meta["params"] = dataclasses.asdict(PARAMS)
            _write_json(d / "model.json", meta)
            return json.loads((d / "model.json").read_text())
    (d / "model.json").unlink(missing_ok=True)
    seeds = list(layout.HEAD_SEEDS)
    folds = [train[k::TEMPERATURE_FOLDS] for k in range(TEMPERATURE_FOLDS)]
    dev: dict[SheetId, np.ndarray] = {}
    seconds = []
    with turn():
        reducer = extract_features(train + test, device, out)
        feats, targets = _features_and_targets(train, out)
        for k, held in enumerate(folds):
            rest = [s for s in train if s not in set(held)]
            heads = []
            for seed in seeds:
                head, sec = _train(feats, targets, rest, seed, device)
                heads.append(head)
                seconds.append({"fold": k, "seed": seed, "seconds": sec})
                log.info("fold %d/%d, seed %d: head on %d sheets, %.1f s on %s", k + 1, TEMPERATURE_FOLDS, seed,
                         len(rest), sec, _head_device(device))
            for sid in held:
                dev[sid] = np.stack([layout.head_logits(h, feats[sid]) for h in heads]).astype(np.float32)
        d.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            head, sec = _train(feats, targets, train, seed, device)
            seconds.append({"fold": None, "seed": seed, "seconds": sec})
            log.info("final head, seed %d: on %d sheets, %.1f s on %s", seed, len(train), sec, _head_device(device))
            _save_head(head, d / f"head-{seed}.pt")
    tmp = d / (DEV_LOGITS + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(fh, **{_name(sid): z for sid, z in sorted(dev.items())})
    os.replace(tmp, d / DEV_LOGITS)

    t0 = time.perf_counter()
    rng = np.random.default_rng(0)            # one generator for the run, sheets in sorted order
    samples = []
    for sid in train:
        lum = _lum(sid)
        samples.append(sample_patch_logits(list(dev[sid]), _cls(sid, lum.shape), lum, rng, calibrate.N_CAL))
    temperature = calibrate.fit_temperature(samples)
    t_lo, t_hi = calibrate.temperature_interval(samples, calibrate.CAL_BOOT, centre=temperature)
    reliability = calibrate.reliability(samples, temperature)
    del samples
    log.info("temperature %.3f (%.3f-%.3f), from the dev logits of %d sheets in %.0f s", temperature, t_lo, t_hi,
             len(train), time.perf_counter() - t0)
    fitted = fit_chances(train, dev, temperature)
    border = fit_border(train, dev, temperature, folds, out)

    meta = {"head_seeds": seeds, "head_seconds": seconds, "components": layout.COMPONENTS,
            "temperature": temperature, "temperature_interval": [t_lo, t_hi], "reliability": reliability,
            "chances": fitted, "border": border, "folds": [[list(s) for s in f] for f in folds],
            "bounds": dataclasses.asdict(blk.block_bounds(train, root=data.LABELS)), "reducer": reducer,
            "sheets": [list(s) for s in train], "params": dataclasses.asdict(PARAMS), "level": decide.cut_level()}
    _write_json(d / "model.json", meta)
    return json.loads((d / "model.json").read_text())


def model_stale(out: Path = OUT) -> str | None:
    """Why the model under `out` is stale, or None: `_heads_stale`, no learned chances, or `_border_stale`."""
    reason = _heads_stale(out)
    if reason is not None:
        return reason
    meta = json.loads((out / MODEL_DIR / "model.json").read_text())
    if "chances" not in meta:
        return (f"{out / MODEL_DIR / 'model.json'} has no learned chances: they are fitted on its dev "
                "logits, its heads kept")
    return _border_stale(out, meta)


def _border_stale(out: Path, meta: dict) -> str | None:
    """Why `meta`'s border model is stale (absent, an older one without side picking's or the year's current fields,
    or `BORDER_ROWS` missing), or None."""
    if "border" not in meta:
        return (f"{out / MODEL_DIR / 'model.json'} has no border model: it is "
                "fitted on its dev logits, its heads kept")
    b = meta["border"]
    bm = spreads.BorderModel
    current = bm.PAIRS + bm.BETAS + bm.LENGTHS + bm.RATES + ("fit_edge", "edge_off", "year_sharing", "read_off",
                                                              "sheet_aspect", "year_aspect")
    missing = [f for f in current
               if f not in b or (f in bm.BETAS and b[f] is not None and "a" not in b[f])]
    if missing:
        return (f"{out / MODEL_DIR / 'model.json'}'s border model has no {', '.join(missing)} (an older one): it is "
                "measured and fitted again on its dev logits, its heads kept")
    if not (out / MODEL_DIR / BORDER_ROWS).is_file():
        return f"{out / MODEL_DIR / BORDER_ROWS} is missing: the border model is fitted again on the dev logits"
    return None


def _heads_stale(out: Path) -> str | None:
    """Why the heads are stale, or None: `model.json` missing or old, the training sheets or page list changed, the
    reducer not the recorded one, or a head or the dev logits missing."""
    d = out / MODEL_DIR
    f = d / "model.json"
    if not f.exists():
        return f"{f} is missing"
    meta = json.loads(f.read_text())
    if not {"folds", "reducer", "head_seeds"} <= set(meta):
        return f"{f} is an older model's (no folds or reducer record)"
    train, test = _sheet_lists()
    had = [tuple(s) for s in meta["sheets"]]
    if had != train:
        added, gone = _names(sorted(set(train) - set(had))), _names(sorted(set(had) - set(train)))
        return (f"the training sheets changed since the fit ({len(added)} added, e.g. {added[:3]}; {len(gone)} gone, "
                f"e.g. {gone[:3]})")
    rec = meta["reducer"]
    now = _names(feature_pages(train + test))
    if rec.get("pages") != now:
        added, gone = sorted(set(now) - set(rec.get("pages", []))), sorted(set(rec.get("pages", [])) - set(now))
        return (f"the pages changed since the fit ({len(added)} added, e.g. {added[:3]}; {len(gone)} gone, e.g. "
                f"{gone[:3]}): the reducer would be refitted")
    r = out / REDUCER_FILE
    if not r.exists() or _sha256(r) != rec.get("sha256"):
        return f"{r} is not the reducer the model was fitted on"
    for need in [d / DEV_LOGITS, *(d / f"head-{s}.pt" for s in meta["head_seeds"])]:
        if not need.exists():
            return f"{need} is missing"
    return None


def _require_current(out: Path) -> None:
    reason = model_stale(out)
    if reason is not None:
        raise StaleFeatures(f"{reason}: refit the model first (`sfzmaps frame` fits it when it is stale)")


def load_model(out: Path) -> tuple[list, dict]:
    """(final heads in eval mode on cpu, `model.json`) from `out/model/`."""
    d = out / MODEL_DIR
    if not (d / "model.json").exists():
        raise FileNotFoundError(f"{d / 'model.json'} is missing: fit the model first (`sfzmaps frame`)")
    meta = json.loads((d / "model.json").read_text())
    if "head_seeds" not in meta:
        raise FileNotFoundError(f"{d / 'model.json'} is the old full-resolution model's: fit the model first "
                                "(`sfzmaps frame`)")
    heads = []
    for s in meta["head_seeds"]:
        head = layout.new_head()
        head.load_state_dict(torch.load(d / f"head-{s}.pt", map_location="cpu", weights_only=True))
        heads.append(head.eval())
    return heads, meta


def model_files(out: Path = OUT) -> list[Path]:
    """The files of stage `frame-model`, all `load_model`, `model_stale` and `score_dev` read: model.json, DEV_LOGITS,
    each head `model.json` names, BORDER_ROWS if it has a border model, REDUCER_FILE."""
    d = out / MODEL_DIR
    meta = json.loads((d / "model.json").read_text()) if (d / "model.json").is_file() else {}
    rows = [d / BORDER_ROWS] if "border" in meta else []
    return [d / "model.json", d / DEV_LOGITS, *(d / f"head-{s}.pt" for s in meta.get("head_seeds", [])), *rows,
            out / REDUCER_FILE]


def load_dev_logits(out: Path = OUT) -> dict[SheetId, np.ndarray]:
    """{sid: dev logits} from `DEV_LOGITS`: float32 (seeds, classes, rows, cols) from the heads that held it out."""
    with np.load(out / MODEL_DIR / DEV_LOGITS) as z:
        return {tuple(k.split("/", 1)): z[k] for k in z.files}


def _bounds(meta_bounds: dict) -> blk.BlockBounds:
    return blk.BlockBounds(tuple(meta_bounds["rect_max"]), tuple(meta_bounds["ellipse_max"]))


# ---------------------------------------------------------------------------------------------------------------
# The year
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class YearGroup:
    """One year to infer: its border `model`, its `members` (keys (source, sheet id) into `_with_years`' sources, one
    per sheet id) and the pages to `decide` with it, key to `PageJob` (members, or pages decided alone)."""

    model: spreads.BorderModel
    members: list[tuple[str, SheetId]]
    decide: dict[tuple[str, SheetId], PageJob]


def _infer(item: tuple) -> year.Year:
    """`year.infer_year(*item)` (a worker)."""
    sheets, model = item
    return year.infer_year(sheets, model)


def _sid(key: tuple[str, SheetId]) -> SheetId:
    return key[1]


def _with_years(groups: Sequence[YearGroup], sources: dict, label: str) -> dict:
    """Every group's `decide` jobs by key, those in a year carrying it. `sources`: member key to the `PageJob` its
    sides and corners are computed from.

    1. `sides_page` on every one-map member (workers);
    2. per group `year.infer_year` over its members with a sides record, sorted by sheet id (workers); pages of
       several maps or no map region are decided alone, and so is every page of a group none of whose `decide` pages
       has a record; L_max the largest page side in the year;
    3. `corners_page` per page for each year it is in or decided in (workers);
    4. per group `corners.year_corners` over the pages in its year, sorted by sheet id.
    Results are keyed and sorted, so independent of page and pool order."""
    keys = sorted({k for g in groups for k in g.members if sources[k].maps == 1})
    records = dict(zip(keys, pool_map(sides_page, [sources[k] for k in keys], label=f"{label} sides")))
    in_year = []
    for g in groups:
        ks = sorted((k for k in g.members if records.get(k) is not None), key=_sid)
        if len({_sid(k) for k in ks}) != len(ks):
            raise ValueError("a year with one sheet twice: " + ", ".join(_names([_sid(k) for k in ks])))
        in_year.append(ks if any(k in g.decide for k in ks) else [])
    todo = [i for i, ks in enumerate(in_year) if ks]
    years = dict(zip(todo, pool_map(_infer, [([records[k].sheet for k in in_year[i]], groups[i].model)
                                            for i in todo], label=f"{label} year")))
    l_max = {i: float(max(max(records[k].shape) for k in in_year[i])) for i in todo}

    tasks: dict[tuple, list] = {}
    for i in todo:
        for k in in_year[i]:
            sy = years[i].sheets[_sid(k)]
            if sy.in_year or k in groups[i].decide:
                tasks.setdefault(k, []).append((i, (groups[i].model, sy, l_max[i])))
    order = sorted(tasks)
    got = pool_map(corners_page, [CornersJob(sources[k], records[k], tuple(t for _, t in tasks[k])) for k in order],
                   label=f"{label} corners")
    page_corners = {(i, k): pc for k, pcs in zip(order, got) for (i, _), pc in zip(tasks[k], pcs)}

    out = {}
    for i, g in enumerate(groups):
        out.update(g.decide)
        if i not in years:
            continue
        yr = years[i]
        yc = corners.year_corners([page_corners[(i, k)] for k in in_year[i] if yr.sheets[_sid(k)].in_year],
                                  g.model)
        frame = dataclasses.replace(yr, sheets={})
        for k in in_year[i]:
            if k in g.decide:
                out[k] = dataclasses.replace(g.decide[k], record=records[k], sheet_year=yr.sheets[_sid(k)],
                                             year_frame=frame, year_corners=yc, page_corners=page_corners[(i, k)])
    return out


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


def _fold_line(m: spreads.BorderModel) -> str:
    return f"border model on {m.fitted_on['pages']} sheets of folds {m.fitted_on['folds']}"


def _final_jobs(sids: Sequence[SheetId], heads: list, meta: dict, out: Path, counts: dict,
                labels: Path | None = None) -> dict[SheetId, PageJob]:
    """{sid: `PageJob`} on the final heads' patch logits and the model's temperature, bounds, learned chances and
    border model."""
    bounds, border = _bounds(meta["bounds"]), spreads.BorderModel.from_json(meta["border"])
    fitted = learned.Chances.from_json(meta["chances"])
    turned = data.turned_sheets(data.PAGE_KINDS)
    return {sid: PageJob(sid=sid, page=data.page_path(*sid, work=data.WORK),
                         zs=tuple(layout.head_logits(h, load_features(out, sid)) for h in heads),
                         temperature=float(meta["temperature"]), maps=counts[sid], bounds=bounds, chances=fitted,
                         border=border, labels=labels, turned=sid in turned) for sid in sids}


def _series_pages(series, extra: Sequence[SheetId] = ()) -> list[SheetId]:
    """The map pages of `series` and the sheets `extra`, sorted."""
    keep = set(series)
    return sorted({sid for sid in data.map_pages(data.PAGE_KINDS, data.WORK) if sid[0] in keep} | set(extra))


FINAL = "final"   # `_with_years` source key: the final heads and the model's border model


def score_dev(out: Path = OUT) -> dict:
    """Cut and score each training sheet held out by fold, written under `out/dev/`. `StaleFeatures` if stale.

    The sheet: its dev logits, block bounds and border model (refitted from `BORDER_ROWS`) from the other folds. Its
    year: its series' map pages less its fold's other sheets, those pages on the final heads and model's border model
    (which saw the fold, so the leak is second order); the year and corners weighed with the fold's border model."""
    _require_current(out)
    heads, meta = load_model(out)
    torch.set_num_threads(THREADS)
    train = [tuple(s) for s in meta["sheets"]]
    logits = load_dev_logits(out)
    counts = data.map_counts(data.PAGE_KINDS)
    turned = data.turned_sheets(data.PAGE_KINDS)
    measures = measure.load_measures(out / MODEL_DIR / BORDER_ROWS)
    borders = pool_map(measure.fit_border_model, [[m for m in measures if m.fold != k]
                                                  for k in range(len(meta["folds"]))],
                       label="dev border model", describe=_fold_line)
    del measures
    pages = _series_pages({s[0] for s in train}, train)
    sources = {(FINAL, sid): job for sid, job in _final_jobs(pages, heads, meta, out, counts).items()}
    groups = []
    for k, (fold, border) in enumerate(zip(meta["folds"], borders)):
        held = [tuple(s) for s in fold]
        bounds = blk.block_bounds([s for s in train if s not in set(held)], root=data.LABELS)
        for sid in held:
            key = (f"dev{k}", sid)
            sources[key] = PageJob(sid=sid, page=data.page_path(*sid, work=data.WORK), zs=tuple(logits[sid]),
                                   temperature=float(meta["temperature"]), maps=counts[sid], bounds=bounds,
                                   chances=learned.Chances.from_json(meta["chances"]), border=border,
                                   labels=data.LABELS, turned=sid in turned)
            others = [(FINAL, p) for p in pages if p[0] == sid[0] and p not in set(held)]
            groups.append(YearGroup(border, [*others, key], {key: sources[key]}))
    decided = _with_years(groups, sources, "dev")
    jobs = sorted(decided.values(), key=lambda j: j.sid)
    return _score_set("dev", jobs, out / DEV_DIR, meta)


def score_test(out: Path = OUT) -> dict:
    """Cut each test sheet with the final model and score it against `data.TEST_LABELS`, written under `out/test/`;
    its year inferred over its series' map pages with it in. `StaleFeatures` if stale."""
    _require_current(out)
    heads, meta = load_model(out)
    torch.set_num_threads(THREADS)
    _, test = _sheet_lists()
    counts = data.map_counts(data.PAGE_KINDS)
    pages = _series_pages({s[0] for s in test}, test)
    sources = {(FINAL, sid): job for sid, job in _final_jobs(pages, heads, meta, out, counts).items()}
    border = spreads.BorderModel.from_json(meta["border"])
    groups = [YearGroup(border, [(FINAL, p) for p in pages if p[0] == s],
                        {(FINAL, sid): dataclasses.replace(sources[(FINAL, sid)], labels=data.TEST_LABELS)
                         for sid in test if sid[0] == s})
              for s in sorted({sid[0] for sid in test})]
    decided = _with_years(groups, sources, "test")
    return _score_set("test", [decided[(FINAL, sid)] for sid in test], out / TEST_DIR, meta)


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


def _rank_key(row: dict) -> tuple:
    """Sort key: pages with no `least` (several maps) or a NaN in it first; then `shape._odds` of the least certain
    choice, its certainty, and dropped ink descending."""
    least = row["least"]
    odds = None if least is None else shape._odds(least["log_odds"], least["certainty"])
    if least is None or math.isnan(odds) or math.isnan(least["certainty"]):
        return (0, 0.0, 0.0, -row["dropped_ink"])
    return (1, odds, least["certainty"], -row["dropped_ink"])


def rank_pages(rows: list[dict]) -> list[dict]:
    """The rows sorted by `_rank_key` (stable), each given `rank` from 1."""
    rows = sorted(rows, key=_rank_key)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def predict_all(device: str, out: Path = OUT,
                turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> None:
    """Cut every map page with the final model (`_predict`) and write `PAGES_FILE`. Missing features are extracted on
    `device` inside `turn()`. `DiskFull`, or `StaleFeatures` before any extraction."""
    check_disk(out)
    _require_current(out)
    heads, meta = load_model(out)
    torch.set_num_threads(THREADS)
    train, test = _sheet_lists()
    with turn():
        extract_features(train + test, device, out, meta["reducer"])
    pages = data.map_pages(data.PAGE_KINDS, data.WORK)
    stats = _predict(pages, heads, meta, out)
    rows = [{"series": s, "sheet": h, **v} for (s, h), v in zip(pages, stats)]
    _write_json(out / PAGES_FILE, rank_pages(rows))


def _predict(pages: Sequence[SheetId], heads: list, meta: dict, out: Path) -> list[dict]:
    """`predict_page` of `pages`, each series one year (`_with_years`); rows in the order of `pages`."""
    counts = data.map_counts(data.PAGE_KINDS)
    jobs = {(FINAL, sid): job for sid, job in _final_jobs(pages, heads, meta, out, counts).items()}
    border = spreads.BorderModel.from_json(meta["border"])
    groups = []
    for s in sorted({sid[0] for sid in pages}):
        members = [(FINAL, sid) for sid in sorted(pages) if sid[0] == s]
        groups.append(YearGroup(border, members, {k: jobs[k] for k in members}))
    decided = _with_years(groups, jobs, "page")
    return pool_map(predict_page, [decided[(FINAL, sid)] for sid in pages], PARAMS, out, label="page")


def _extract_again(sids: Sequence[SheetId], device: str, out: Path) -> None:
    """Re-extract the features of `sids` from their pages as they are now, with the recorded reducer (never
    refitted); an unchanged page's file comes out the same."""
    fdir = layout.features_dir(out)
    reducer = layout.Reducer.load(out / REDUCER_FILE)
    backbone = layout.load_backbone(device)
    for sid in sids:
        target = fdir / sid[0] / f"{sid[1]}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, reducer.transform(layout.raw_features(backbone, _lum(sid), device)))
    log.info("features of %d page(s) extracted with the recorded reducer", len(sids))


def _remove_left_out(out: Path, series: Sequence[str], pages: Sequence[SheetId], featured: Sequence[SheetId]) -> None:
    """For each of `series` only: delete outputs under `out/<series>/` of pages not in `pages`, and feature files of
    pages not in `featured`."""
    for s in series:
        keep = {h for t, h in pages if t == s}
        for d in sorted((out / s).iterdir()) if (out / s).is_dir() else []:
            if d.name not in keep:
                if d.is_dir():
                    shutil.rmtree(d)
                else:
                    d.unlink()
                log.info("%s: removed %s (no longer a map page of the series)", s, d)
        keep = {h for t, h in featured if t == s}
        fdir = layout.features_dir(out) / s
        for f in sorted(fdir.iterdir()) if fdir.is_dir() else []:
            if f.name.removesuffix(".npy") not in keep:
                f.unlink()
                log.info("%s: removed %s (no longer a page of the model's)", s, f)


STALE_FOR_THE_STAGE = ("pull the shipped data (`sfzmaps pull`) or refit the model (`sfzmaps frame`), then record it "
                       "(`sfzmaps build --force frame-model`)")


def predict_series(device: str, series: Sequence[str], out: Path = OUT,
                   turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> None:
    """`predict_all` for the map pages of `series` only (stage `frame`), with no `PAGES_FILE`.

    The model is checked against every page and label first (`StaleFeatures`, with `STALE_FOR_THE_STAGE`). Then
    `_remove_left_out`, these pages' features re-extracted inside `turn()` (`_extract_again`), and `_predict`.
    `DiskFull`; `NoMapPage` for a series with no map page."""
    check_disk(out)
    reason = model_stale(out)
    if reason is not None:
        raise StaleFeatures(f"{reason}: {STALE_FOR_THE_STAGE}")
    every = data.map_pages(data.PAGE_KINDS, data.WORK)
    none = [s for s in series if not any(sid[0] == s for sid in every)]
    if none:
        raise NoMapPage(f"no map page of {', '.join(none)} under {data.WORK} (by {data.PAGE_KINDS}); nothing "
                         "predicted")
    pages = [sid for sid in every if sid[0] in set(series)]
    heads, meta = load_model(out)
    torch.set_num_threads(THREADS)
    train, test = _sheet_lists()
    _remove_left_out(out, series, pages, feature_pages(train + test))
    with turn():
        _extract_again(pages, device, out)
    _predict(pages, heads, meta, out)


def predict_stage(series: Sequence[str], device: str | None = None, out: Path = OUT) -> None:
    """Stage `frame` (`sfzmaps frame --predict-only --series S ...`): `device` (default mps if available, else cpu),
    `data.check_split`, then `predict_series` in one GPU turn. Here so the stage's code (this import closure)
    holds it."""
    from sfzmaps import gpu

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    data.check_split(data.labelled_sheets(data.LABELS), data.test_sheets(data.TEST_LABELS))
    predict_series(device, series, out, turn=lambda: gpu.gpu_turn(True, device))
