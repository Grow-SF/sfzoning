"""The frame finder's run (issue #71; design spec amendments 3 to 6 and "The frame from the network's border",
2026-12-03): the model fit, the dev and test scores, and every map page's outputs.  It orchestrates only: the layout
is `layout`, the decision `shape` (per-pixel: `decide`), the border model's measurements `measure`, the scores
`scores` and the temperature `calibrate`.

The training sheets are the labels under `data.LABELS`; the test sheets, under `data.TEST_LABELS`, are never trained
on and never used to fit a number (`data.check_split` refuses a sheet in both, before anything else runs).

`fit` makes the model:
1. `layout.extract_all` over every map page and the training and test sheets: the frozen backbone's reduced
   features, on the run's device.  Reused when the page list is the reducer's; only `fit` may fit a reducer;
2. the training sheets dealt round-robin, in sorted order, into `TEMPERATURE_FOLDS` folds; per fold,
   `layout.HEAD_SEEDS` heads trained on the other folds (one padded batch on the run's device, one head after
   another), and the held sheets' patch logits per seed kept: the dev logits, `model/dev_logits.npz`;
3. the final heads, one per seed, on every training sheet.  Steps 1 to 3 run inside the caller's `turn` (the CLI's GPU
   turn);
4. one temperature fitted on ink-weighted samples of the dev logits upsampled to each page (`calibrate`), with its
   sheet-bootstrap interval;
5. the learned chances (`learned`, amendment 6): each training sheet's dev chances and label give its rule and ink
   rows (on the workers), and `learned.fit` on all of them the two curves;
6. the border model (`fit_border`, spec section 6): each training sheet's dev chances (no long-line curve) and its
   label measured (`measure.page_measure`, on the workers; a label of other than one map outline is not measured),
   the measures kept in `model/border_rows.npz` (`BORDER_ROWS`), and `measure.fit_border_model` on all of them;
7. `model/model.json`, written last: the temperature, the learned chances (`"chances"`, with the rules and ink they
   were fitted on), the border model (`"border"`, with what it was fitted on), the folds, the block bounds of every
   label, the reducer record (sha256 and page list) and the training sheets.  A fit deletes it first, so one that
   stops part way leaves no model.
A model whose heads, dev logits, training sheets and reducer record are current but which lacks the learned chances or
the border model (an older model's) gets the missing ones only (steps 5 to 7): the heads, dev logits and temperature
are kept.

The model is stale (`model_stale`) when `model.json` is missing, has no learned chances or no border model (or its
`BORDER_ROWS` is missing), or its training sheets or reducer record are not the current ones.  Every number of the
frame decision is the border model's; the block step's price is the constant `PARAMS` (spec section 5, unchanged).

Every page's decision (`shape.decide`, or the per-pixel one on a page of several maps) takes the network's chances
(`chances`, no long-line curve) for the frame and the learned chances (`learned.apply`) for the rule lines' and arc
strokes' readings and the removed blocks; the learned chances are the ones written.  `score_dev` cuts each training
sheet from its dev logits, with block bounds and a border model from its fold's other sheets (as its heads; plan
decision 11, from the stored `BORDER_ROWS`);
`score_test` cuts each test sheet with the final heads and the model's border model.  Both score the cuts against the
labels apart by what is deleted (`scores.split_scores`: frame ink, label-box ink, map ink cut by the frame and by
boxes), and write under `out/dev/` or `out/test/` the sheets' outputs, `scores.json` (per sheet and pooled) and
`fits.json` (each sheet's frame, corner boxes, blocks and each side's and corner's choice, `fit_json`).
`format_split` is the table for the owner.

`predict_all` decides every map page with the final heads and the model's border model, the training sheets too.  The
dev and test outputs are for scoring only: nothing reads them to make a page's cut.

Each page is decided with its year (design spec 2026-12-03-frame-year-level, section 5; `_with_years`): the year is
the series, whose pages share one frame size and one corner style.  The sides pass of every page (`sides_page`, on the
workers), then in this process the year's frame (`year.infer_year` over the series' pages sorted by sheet id), the
corner evidence of every page in a year on the frame its year gives it (`corners_page`, on the workers), then in this
process the year's corner style (`corners.year_corners` over the pages that share it), and last each page's decision
with its year (`shape.decide`).  A page of several maps and a page with no map region stay out of the year and are
decided alone, as is every page of a series with no page in its year.  The records go to the workers as the pool's
arguments, without the rule labels (a full-page image: the last pass finds them again from the page).  `score_dev`
infers a held-out sheet's year from its series' pages with every other sheet of its fold left out, the sheet itself
in; `score_test` from its series' pages with the test sheet in, as a new page.

The page work (the border measures and the decisions) runs on `PROCESSES` spawned worker processes, each pinned to one
maths thread.  A job carries everything it needs (the page's path, its patch logits, the temperature, the border
model, the label folder), and its worker loads the page, makes the chances and lets them go when the job ends.
`PROCESSES = 1` runs everything in this process.

Outputs, all under `out` (default `data/frame`):
- `reducer.npz` and `features/<series>/<sheet>.npy`: the layout's features (`layout.extract_all`);
- `[dev/|test/]<series>/<sheet>/outside.png` (`OUTSIDE_PNG`): 1-bit, the deletion (`Decision.deleted`: outside the
  frame or a removed block);
- `.../outside_prob.npz` (`PROB_FILE`): key `q`, the learned chance of deletion p1 + p2 as uint8 levels
  round(255 q), for reading and placement to weigh ink by;
- `.../erased.png` (`ERASED_PNG`): the scan in its own mode (1-bit as 8-bit grey) with the deleted px painted plain
  paper, the per-channel median of the kept px: for looking only;
- `.../outline.json` (`OUTLINE_FILE`): {"polygons": the kept region (`decide.outline`), "maps": n, "shape": the
  frame, corner boxes, blocks, each side's and corner's choice, the sheet's P(shares) and its year's frame size and
  corner style (`fit_json`; the last two null for a page decided alone), or null where the per-pixel cut decided (a
  page of several maps)};
- `dev/` and `test/` (`DEV_DIR`, `TEST_DIR`): `scores.json` (`SCORES_FILE`) and `fits.json` (`FITS_FILE`), deleted
  when a scoring run starts;
- `model/head-<seed>.pt`, `model/dev_logits.npz` (`DEV_LOGITS`: per training sheet "series/sheet", float32
  (seeds, classes, rows, cols)), `model/border_rows.npz` (`BORDER_ROWS`: the training sheets' border measures,
  `measure.save_measures`) and `model/model.json` (`MODEL_DIR`);
- `pages.json` (`PAGES_FILE`): every map page's sides and corners (kind, certainty, log odds), its least certain one,
  its dropped and removed ink, its blocks and seconds, least certain first (`rank_pages`): the pages to look at.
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

TEMPERATURE_FOLDS = 4   # computational: folds of the training sheets for the dev logits and the temperature
# the removed-block step's price, today's (spec section 5: that step is unchanged until its own work); the frame
# decision's numbers are the border model's, measured
PARAMS = shape.Params(lam_block=1e3)
PROCESSES = 4           # computational: worker processes for the page decisions
THREADS = 4             # computational: torch threads in this process (upsampling, head logits)
MIN_FREE_GB = 20        # computational safety margin: `predict_all` refuses with less free disk under `out`

MODEL_DIR = "model"
DEV_LOGITS = "dev_logits.npz"
BORDER_ROWS = "border_rows.npz"       # the training sheets' border measures (`measure.save_measures`), under model/
DEV_DIR = "dev"
TEST_DIR = "test"
SCORES_FILE = "scores.json"
FITS_FILE = "fits.json"
REDUCER_FILE = "reducer.npz"          # `layout.extract_all`'s file
OUTSIDE_PNG = "outside.png"
PROB_FILE = "outside_prob.npz"
ERASED_PNG = "erased.png"
OUTLINE_FILE = "outline.json"
PAGES_FILE = "pages.json"
PAGE_FILES = (OUTSIDE_PNG, PROB_FILE, ERASED_PNG, OUTLINE_FILE)


class DiskFull(RuntimeError):
    """Less than `MIN_FREE_GB` free where the outputs go."""


class StaleFeatures(RuntimeError):
    """The model is stale (`model_stale`): its features, reducer or training sheets are not the current ones."""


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
    """A spawned worker: one thread for OpenCV and torch (BLAS is pinned by the environment it started with), and
    its warnings shown."""
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")


@contextlib.contextmanager
def _pinned_environment():
    """`threads.ONE_THREAD` (and its quiet pools) in this process's environment while it lasts, so the workers it
    spawns start pinned; this process's own libraries read theirs when they loaded, and keep them."""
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
    """`[fn(item, *args) for item in items]`, in order, on up to `PROCESSES` spawned workers (here when
    `PROCESSES` <= 1 or there is one item).  `fn` must be a module-level function.  With a `label`, each result is
    logged as it completes (one line, with `describe(result)` when given)."""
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
    """The pages the reducer is fitted over: every map page and `sheets` (the training and test sheets), sorted.  The
    fit, the scoring and the prediction use the same list, so the features are extracted once."""
    return sorted(set(data.map_pages(data.PAGE_KINDS, data.WORK)) | set(sheets))


def extract_features(sheets: Sequence[SheetId], device: str, out: Path = OUT, record: dict | None = None) -> dict:
    """`layout.extract_all` over `feature_pages(sheets)` on `device` (a no-op when they are all there); returns the
    reducer's record (`file`, `sha256`, `pages`).  With a `record` (a model's), it refuses (`StaleFeatures`) before
    extracting when the page list differs, and after when the reducer is not that record's: only `fit` fits a
    reducer."""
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
    """Each labelled sheet's features and patch targets (`layout.patch_targets`), in sorted order."""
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
    """Heads train on the run's device: mps where it is the device, else cpu."""
    return "mps" if device == "mps" else "cpu"


def chances(zs: Sequence[np.ndarray], shape_: tuple[int, int], temperature: float) -> np.ndarray:
    """`layout.combine` of the patch logits `zs` upsampled to the page (`layout.page_logits`), the same sums in the
    same order, but one upsampled logits array alive at a time."""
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
    """`calibrate.sample` of the patch logits `zs` upsampled to the page, the same px, but one upsampled seed alive at
    a time."""
    idx = calibrate.draw(lum, rng, n)
    z = np.stack([layout.page_logits(a, lum.shape).reshape(a.shape[0], -1)[:, idx] for a in zs]).astype(np.float32)
    return z, np.asarray(cls).ravel()[idx].astype(np.uint8)


# ---------------------------------------------------------------------------------------------------------------
# A page's work, in a worker
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class PageJob:
    """What a worker needs for one page: its id and scan, each head's patch logits, the temperature, the number of
    maps on it, the block bounds, the learned chances, the border model, and the label folder (labelled sheets: to
    score).  A page decided with its year (`_with_years`) also carries its sides pass (`record`, without its rule
    labels: the worker finds them again from the page), its `sheet_year`, the year's frame (`year_frame`, its sheets'
    choices left out: the page's own is `sheet_year`) and corner style (`year_corners`) and its corner evidence
    (`page_corners`), as `shape.decide` takes them; all None for a page decided alone."""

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


def _load(job: PageJob) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple]:
    """The page's luminance, the network's chances (`chances`, no long-line curve: they decide the frame), the learned
    chances (`learned.apply` on them: the rule lines' and arc strokes' readings and the removed blocks, and they are
    written) and its rule labels (`rules.rule_labels`), found once for both `learned.apply` and `shape`."""
    lum = data.load_luminance(job.page)
    labels = rules.rule_labels(lum)
    p_net = chances(job.zs, lum.shape, job.temperature)
    p_learned = learned.apply(p_net, lum, job.chances, labels)
    return lum, p_net, p_learned, labels


def sides_page(job: PageJob) -> shape.SidesRecord | None:
    """The year's first pass on one page (a worker): `shape.sides_pass` as sheet `job.sid` on the network's chances,
    its rule lines read on the learned chances (`_load`), with the job's border model; None for a page with no map
    region.  The record goes back without its rule labels (a full-page label image, nearly all of the record's
    bytes): the later passes find them again from the page (`corners_page`, `_decide`), as `_load` always has."""
    lum, p_net, p_learned, labels = _load(job)
    record = shape.sides_pass(p_net, p_learned, lum, job.border, labels, job.sid)
    return None if record is None else dataclasses.replace(record, labels=None)


@dataclasses.dataclass(frozen=True, eq=False)
class CornersJob:
    """What a worker needs for one page's corner evidence: the page and its chances (`job`), its sides pass (`record`)
    and, per year it takes part in, (the border model, its `year.SheetYear` there, the year's L_max) (`years`)."""

    job: PageJob
    record: shape.SidesRecord
    years: tuple


def corners_page(cj: CornersJob) -> list[corners.PageCorners]:
    """The year's second pass on one page (a worker): `shape.corners_pass` for each of its years (`cj.years`), the page,
    its chances and its learned chances (`_load`, the arc strokes' readings) loaded once."""
    lum, p_net, p_learned, _ = _load(cj.job)
    return [shape.corners_pass(cj.record, p_net, p_learned, lum, model, sheet_year, L_max)
            for model, sheet_year, L_max in cj.years]


def _r(x) -> float:
    return round(float(x), 3)


def _choice(c) -> dict:
    """A side's or corner's choice (`snap.EdgeChoice`, `corners.CornerChoice`): its kind, posterior certainty and log
    odds against the runner-up (None with a sole candidate)."""
    return {"kind": c.kind, "certainty": float(c.certainty),
            "log_odds": None if c.log_odds is None else float(c.log_odds)}


def _choices(cut: shape.Cut | None) -> dict:
    """Each side's and corner's choice (`_choice`; corners named "top-left" etc.) and the least certain of them
    (`shape.Cut.least`: what, log_odds, certainty); all None where the per-pixel cut decided (no `cut`)."""
    if cut is None:
        return {"sides": None, "corners": None, "least": None}
    what, lo, cert = cut.least()
    return {"sides": {s: _choice(cut.sides[s]) for s in SIDES},
            "corners": {"-".join(c): _choice(cut.corners[c]) for c in CORNERS},
            "least": {"what": what, "log_odds": None if lo is None else float(lo), "certainty": float(cert)}}


def fit_json(cut: shape.Cut) -> dict:
    """A sheet's cut as plain JSON numbers (px and degrees) rounded to 3 decimals: the frame's `angle`, per side its
    offset, tilt and bow, or "page edge" where the side is unframed, and per corner its fillet radius
    (`geometry.Frame`); the corner boxes (`geometry.CornerBox`: corner and inner edges), the removed blocks
    (`blocks.Block`, without their gains), each side's and corner's choice (`_choice`; its certainty and log odds
    unrounded, as `rank_pages` compares them), and the sheet's year (`shape.Cut`): `shares` its P(shares | data) and
    `year` the year's frame size and corner style, both None for a page decided alone."""
    fr = cut.frame
    sides = {s: {"offset": _r(fr.offset[s]), "tilt": _r(fr.tilt[s]), "bow": _r(fr.bow[s])} if fr.framed(s)
             else "page edge" for s in SIDES}
    ch = _choices(cut)
    return {"frame": {"angle": _r(fr.phi), "sides": sides, "arcs": {"-".join(c): _r(fr.arc[c]) for c in CORNERS}},
            "boxes": [{"corner": "-".join(b.corner), "angle": _r(b.phi),
                       "inner": {s: _r(v) for s, v in b.inner.items()}} for b in cut.boxes],
            "blocks": [{"kind": b.kind, "cx": _r(b.cx), "cy": _r(b.cy), "theta": _r(b.theta),
                        "p": [_r(v) for v in b.p]} for b in cut.blocks],
            "sides": ch["sides"], "corners": ch["corners"],
            "shares": None if cut.shares is None else float(cut.shares), "year": cut.year}


def _decide(job: PageJob, params: shape.Params, out: Path) -> tuple:
    """The page's shape decision at `params` with the job's border model and, when it has one, its year (`PageJob`),
    its outputs written under `out`: (luminance, Decision, Cut or None)."""
    lum, p_net, p_learned, labels = _load(job)
    record = None if job.record is None else dataclasses.replace(job.record, labels=labels)
    dec, cut = shape.decide(p_net, p_learned, lum, job.border, params, job.bounds, job.maps, labels=labels,
                            record=record, sheet_year=job.sheet_year, year_corners=job.year_corners,
                            page_corners=job.page_corners, year_frame=job.year_frame)
    del labels, p_net, record
    write_outputs(out, job.sid, p_learned, dec, job.maps, page=job.page, cut=cut)
    return lum, dec, cut


def score_page(job: PageJob, params: shape.Params, out: Path) -> dict:
    """A labelled page (its label under `job.labels`): the shape decision at `params`, its outputs written under
    `out`, scored against the label (`scores.split_scores`); its fit (`fit_json`), ink figures and least certain side
    or corner."""
    lum, dec, cut = _decide(job, params, out)
    split = scores.split_scores(dec.outside, dec.removed, data.load_label(*job.sid, root=job.labels),
                                data.load_remove(*job.sid, root=job.labels), lum)
    return {"series": job.sid[0], "sheet": job.sid[1], "maps": job.maps, "split": split,
            "filled_ink": dec.filled_ink, "dropped_ink": dec.dropped_ink, "removed_ink": dec.removed_ink,
            "least": _choices(cut)["least"], "bounds": dataclasses.asdict(job.bounds),
            "fit": None if cut is None else fit_json(cut)}


def predict_page(job: PageJob, params: shape.Params, out: Path) -> dict:
    """An unlabelled page: the shape decision, its outputs written; each side's and corner's choice and the least
    certain (`_choices`), its dropped and removed ink, its removed blocks (None where the per-pixel cut decided) and
    the seconds its worker took (load, decision, outputs)."""
    t0 = time.perf_counter()
    _, dec, cut = _decide(job, params, out)
    return {**_choices(cut), "dropped_ink": dec.dropped_ink, "removed_ink": dec.removed_ink,
            "blocks": None if cut is None else len(cut.blocks), "seconds": time.perf_counter() - t0}


def write_outputs(out: Path, sid: SheetId, p: np.ndarray, decision: decide.Decision, maps: int,
                  page: Path | None = None, cut: shape.Cut | None = None) -> None:
    """The page's four files (see the module): `p` its (3, h, w) learned chances, `decision` the cut made, `page` its
    scan (default: under `data.WORK`), `cut` the shape decision's (`shape.Cut`) or None (the per-pixel cut)."""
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
        # 1-bit as 8-bit grey (paper's median may not be 0 or 1); a palette has no median of its indices
        a = np.array(im.convert({"1": "L", "P": "RGB"}.get(im.mode, im.mode)))
    if a.shape[:2] != deleted.shape:
        raise ValueError(f"{sid}: page is {a.shape[:2]}, the decision {deleted.shape}")
    kept = a[~deleted] if not deleted.all() else a.reshape(-1, *a.shape[2:])   # nothing kept: the whole page's
    a[deleted] = np.round(np.median(kept, axis=0)).astype(a.dtype)
    replace(ERASED_PNG, lambda f: Image.fromarray(a).save(f, format="PNG"))

    outline = {"polygons": decide.outline(deleted), "maps": maps,
               "shape": fit_json(cut) if cut is not None else None}
    replace(OUTLINE_FILE, lambda f: f.write_text(json.dumps(outline, default=_json_default)))


@dataclasses.dataclass(frozen=True, eq=False)
class RowsJob:
    """What a worker needs for one training sheet's learned-chance rows: its id, scan and label folder, its dev
    logits (each seed's) and the temperature."""

    sid: SheetId
    page: Path
    zs: tuple
    temperature: float
    labels: Path


def chance_rows(job: RowsJob) -> dict:
    """A training sheet's `learned.rule_rows` and `learned.ink_rows` on its dev chances and its label."""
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
    """The learned chances (`learned.fit`) from every training sheet's dev chances (`dev`: its dev logits) at
    `temperature` and its label, the rows made on `PROCESSES` workers (one log line per sheet): the two curves and
    what they were fitted on, as `model.json` keeps them."""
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
    """What a worker needs for one training sheet's border measure: its id, scan and label folder, its dev logits
    (each seed's), the temperature and its fold."""

    sid: SheetId
    page: Path
    zs: tuple
    temperature: float
    fold: int
    labels: Path


def border_jobs(sheets: Sequence[SheetId], dev: dict, temperature: float, folds: Sequence[Sequence],
                work: Path, labels: Path) -> list[BorderJob]:
    """One `BorderJob` per sheet of `sheets`: its scan under `work`, its label under `labels`, its dev logits
    (`dev`), its fold the index of the one of `folds` that holds it."""
    fold_of = {tuple(s): k for k, f in enumerate(folds) for s in f}
    return [BorderJob(sid=sid, page=data.page_path(*sid, work=work), zs=tuple(dev[sid]),
                      temperature=float(temperature), fold=fold_of[sid], labels=labels) for sid in sheets]


def border_measure(job: BorderJob) -> measure.PageMeasure | None:
    """A training sheet's `measure.page_measure` on its dev chances (`chances`, no long-line curve) and its label; None
    when the label is not one map outline (the frame decision fits one map)."""
    polys = data.load_label(*job.sid, root=job.labels)
    if len(polys) != 1:
        log.warning("%s/%s: %d map outlines in its label, not one: its border is not measured", *job.sid, len(polys))
        return None
    lum = data.load_luminance(job.page)
    return measure.page_measure(job.sid, job.fold, chances(job.zs, lum.shape, job.temperature), polys[0], lum)


def _measure_line(m: measure.PageMeasure | None) -> str:
    if m is None:
        return "not measured (its label is not one map outline)"
    kinds = ", ".join(m.label.corners[c].kind for c in CORNERS)
    return f"{m.sid[0]}/{m.sid[1]}: {len(m.points)} border points; corners {kinds}"


def measure_borders(jobs: Sequence[BorderJob]) -> list[measure.PageMeasure]:
    """`border_measure` of every job on `PROCESSES` workers (one log line per sheet), the sheets not measured left
    out."""
    got = pool_map(border_measure, jobs, label="border sheet", describe=_measure_line)
    return [m for m in got if m is not None]


def fit_border(train: Sequence[SheetId], dev: dict, temperature: float, folds: Sequence[Sequence],
               out: Path = OUT) -> dict:
    """The border model (spec section 6) from every training sheet's dev chances (`dev`: its dev logits) at
    `temperature` and its label (`measure_borders`), each sheet's fold its index in `folds`: the measures written to
    `out/model/BORDER_ROWS` (`measure.save_measures`; `score_dev` fits each fold's model on them), then
    `measure.fit_border_model` on all of them; returns the model as `model.json` keeps it
    (`spreads.BorderModel.to_json`, with what it was fitted on).  `scripts/frame_border_measure.py` measures and fits
    with these same functions."""
    t0 = time.perf_counter()
    measures = measure_borders(border_jobs(train, dev, temperature, folds, data.WORK, data.LABELS))
    d = out / MODEL_DIR
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (BORDER_ROWS + ".tmp")
    measure.save_measures(tmp, measures)
    os.replace(tmp, d / BORDER_ROWS)
    model = measure.fit_border_model(measures)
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
    """Fit the model (see the module): the dev logits, the temperature, the final heads, the learned chances and the
    border model; returns what it writes to `out/model/model.json`.  Refuses (ValueError) a sheet that is both a
    training and a test sheet, before anything is read or written.  The features (extracted, or refitted when the page
    list changed: the only place that may) and the heads run on `device` inside `turn()` (the CLI's GPU turn); the
    rest runs on cpu after it.  A model current but for its learned chances or its border model keeps its heads, dev
    logits and temperature and gets the missing ones only (no turn taken)."""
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
    """Why the model under `out/model/` is stale, or None when it is current: `model.json` missing (or an older
    model's), its training sheets not the labels' now, its reducer record not the pages' now or not `reducer.npz`,
    a file it needs missing, or no learned chances or no border model (`fit` then fits only those)."""
    reason = _heads_stale(out)
    if reason is not None:
        return reason
    meta = json.loads((out / MODEL_DIR / "model.json").read_text())
    if "chances" not in meta:
        return (f"{out / MODEL_DIR / 'model.json'} has no learned chances (amendment 6): they are fitted on its dev "
                "logits, its heads kept")
    return _border_stale(out, meta)


def _border_stale(out: Path, meta: dict) -> str | None:
    """Why the border model of `meta` (`model.json`'s) is not current, or None: none in it, or its measures
    (`BORDER_ROWS`) missing; `fit` then fits it on the dev logits, the heads kept."""
    if "border" not in meta:
        return (f"{out / MODEL_DIR / 'model.json'} has no border model (the measured spreads, spec section 6): it is "
                "fitted on its dev logits, its heads kept")
    if not (out / MODEL_DIR / BORDER_ROWS).is_file():
        return f"{out / MODEL_DIR / BORDER_ROWS} is missing: the border model is fitted again on the dev logits"
    return None


def _heads_stale(out: Path) -> str | None:
    """`model_stale` but for the learned chances and the border model: why the heads, dev logits, temperature,
    training sheets or reducer record under `out/model/` are not current, or None."""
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
    """The final heads (eval, cpu) and `model.json`, from `out/model/`."""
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
    """Every file `load_model`, `model_stale` and `score_dev` read under `out`: `model/model.json`,
    `model/dev_logits.npz`, each `model/head-<seed>.pt` of the seeds `model.json` names (none when it is missing or
    names none), `model/border_rows.npz` when it has a border model (`BORDER_ROWS`) and `reducer.npz`.  What the
    recorded model is (stage `frame-model`)."""
    d = out / MODEL_DIR
    meta = json.loads((d / "model.json").read_text()) if (d / "model.json").is_file() else {}
    rows = [d / BORDER_ROWS] if "border" in meta else []
    return [d / "model.json", d / DEV_LOGITS, *(d / f"head-{s}.pt" for s in meta.get("head_seeds", [])), *rows,
            out / REDUCER_FILE]


def load_dev_logits(out: Path = OUT) -> dict[SheetId, np.ndarray]:
    """Each training sheet's dev logits (`DEV_LOGITS`): float32 (seeds, classes, rows, cols), from the heads of the
    fold that held it out."""
    with np.load(out / MODEL_DIR / DEV_LOGITS) as z:
        return {tuple(k.split("/", 1)): z[k] for k in z.files}


def _bounds(meta_bounds: dict) -> blk.BlockBounds:
    return blk.BlockBounds(tuple(meta_bounds["rect_max"]), tuple(meta_bounds["ellipse_max"]))


# ---------------------------------------------------------------------------------------------------------------
# The year (design spec 2026-12-03-frame-year-level, section 5)
# ---------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class YearGroup:
    """One year to infer: `model` the border model it is inferred, and its pages' corners weighed, with; `members` its
    pages, each a key (source, sheet id) of `_with_years`' sources (one key per sheet id); `decide` the pages to decide
    given it, each key to its `PageJob` (a member of the year, or a page decided alone)."""

    model: spreads.BorderModel
    members: list[tuple[str, SheetId]]
    decide: dict[tuple[str, SheetId], PageJob]


def _infer(item: tuple) -> year.Year:
    """`year.infer_year` of (sheets, model) (a worker)."""
    sheets, model = item
    return year.infer_year(sheets, model)


def _sid(key: tuple[str, SheetId]) -> SheetId:
    return key[1]


def _with_years(groups: Sequence[YearGroup], sources: dict, label: str) -> dict:
    """Every group's pages to decide, each with its year (design section 5), as `PageJob`s by key.  `sources`: each
    member's key to the `PageJob` its sides and corner evidence are computed from (its scan, chances and border
    model).  The passes:
    1. `sides_page` on every member with one map on its page, on the workers;
    2. per group, its year: `year.infer_year` over the members' sheets sorted by sheet id, a page of several maps and
       one with no map region (no sides record) left out (they are decided alone, as is every page of a group with
       no page in its year), on the workers; the group's L_max the largest long side of the pages in its year;
    3. `corners_page`: each page in a year its corner evidence on the frame its year gives it (`shape.corners_pass`)
       for each year in which it shares (P(shares) > 1/2, the rule `infer_year` and `shape.decide` use) or is decided,
       a page loaded once for all its years, on the workers;
    4. per group, `corners.year_corners` over its sharing pages, sorted by sheet id.
    Every step in this process reads the records by key and the members sorted by sheet id, so the result is the
    same whatever order the pages or the pool's results come in."""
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
            if sy.shares > 0.5 or k in groups[i].decide:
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
        yc = corners.year_corners([page_corners[(i, k)] for k in in_year[i] if yr.sheets[_sid(k)].shares > 0.5],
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
    """The labelled boxes most of whose ink is deleted (a reporting count; each box's share is in `scores.json`)."""
    return sum(1 for b in boxes if b["deleted_share"] > 0.5)


def _split_line(name: str, shares: dict, boxes: list[dict]) -> str:
    pct = scores.percent
    return (f"{name}: frame left {pct(shares['frame_left_share'])} | boxes left {pct(shares['box_left_share'])} "
            f"({_deleted_boxes(boxes)} of {len(boxes)} deleted) | map cut by frame "
            f"{pct(shares['map_cut_frame_share'])}, by boxes {pct(shares['map_cut_boxes_share'])}")


def sheet_line(row: dict) -> str:
    """A scored sheet's line of `format_split`."""
    return _split_line(f"{row['series']}/{row['sheet']}", scores.pooled_split([row["split"]]), row["split"]["boxes"])


def format_split(result: dict) -> str:
    """A `score_dev` or `score_test` result for the owner: one line per sheet, then the pooled line (summed ink over
    summed ink)."""
    rows = result["sheets"]
    lo, hi = result["temperature_interval"]
    lines = [f"{result['set']}: {len(rows)} sheets, temperature {result['temperature']:.3f} ({lo:.3f}-{hi:.3f})"]
    lines += [sheet_line(r) for r in rows]
    lines.append(_split_line(f"pooled ({len(rows)} sheets)", result["pooled"],
                             [b for r in rows for b in r["split"]["boxes"]]))
    return "\n".join(lines)


def _score_set(name: str, jobs: list[PageJob], where: Path, meta: dict) -> dict:
    """`score_page` on every job (`PROCESSES` workers, one log line per finished sheet), then `SCORES_FILE` and
    `FITS_FILE` under `where`; returns what `SCORES_FILE` holds."""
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
    """Each of `sids`' `PageJob` with the final heads' patch logits (on its features under `out`), the model's
    temperature, block bounds, learned chances and border model, its number of maps (`counts`) and the label folder
    `labels`."""
    bounds, border = _bounds(meta["bounds"]), spreads.BorderModel.from_json(meta["border"])
    fitted = learned.Chances.from_json(meta["chances"])
    return {sid: PageJob(sid=sid, page=data.page_path(*sid, work=data.WORK),
                         zs=tuple(layout.head_logits(h, load_features(out, sid)) for h in heads),
                         temperature=float(meta["temperature"]), maps=counts[sid], bounds=bounds, chances=fitted,
                         border=border, labels=labels) for sid in sids}


def _series_pages(series, extra: Sequence[SheetId] = ()) -> list[SheetId]:
    """The map pages of `series` and the sheets `extra`, sorted."""
    keep = set(series)
    return sorted({sid for sid in data.map_pages(data.PAGE_KINDS, data.WORK) if sid[0] in keep} | set(extra))


FINAL = "final"   # `_with_years`' source of a page on the final heads and the model's border model


def score_dev(out: Path = OUT) -> dict:
    """Each training sheet cut from its dev logits at the model's temperature, with block bounds and a border model
    (`measure.fit_border_model` on the stored `BORDER_ROWS`) from its fold's other sheets (as its heads: plan decision
    11), and scored against its label; written under `out/dev/` (see the module).  Each sheet's year (`_with_years`)
    is inferred from its series' map pages with every other sheet of its fold left out and the sheet itself in, as a
    new page would be: the sheet on its dev chances and its fold's border model, the other pages on the final heads'
    chances and the model's border model (each page's sides computed once for all the folds), the year and the
    corners weighed with the fold's border model.  The final heads and border model saw the fold's sheets: that
    reaches the held-out sheet only at second order, through the other pages' evidence in its year; its own evidence
    is its fold's (design section 5 puts the other pages on the final model).  Refuses (`StaleFeatures`) a stale
    model."""
    _require_current(out)
    heads, meta = load_model(out)
    torch.set_num_threads(THREADS)
    train = [tuple(s) for s in meta["sheets"]]
    logits = load_dev_logits(out)
    counts = data.map_counts(data.PAGE_KINDS)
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
                                   labels=data.LABELS)
            others = [(FINAL, p) for p in pages if p[0] == sid[0] and p not in set(held)]
            groups.append(YearGroup(border, [*others, key], {key: sources[key]}))
    decided = _with_years(groups, sources, "dev")
    jobs = sorted(decided.values(), key=lambda j: j.sid)
    return _score_set("dev", jobs, out / DEV_DIR, meta)


def score_test(out: Path = OUT) -> dict:
    """Each test sheet cut by the final heads at the model's temperature, with the model's learned chances and border
    model, and scored against its label (under `data.TEST_LABELS`); written under `out/test/` (see the module).  Its
    year (`_with_years`) is inferred from its series' map pages with the test sheet in, as a new page: the test sheets
    fit and choose nothing, they take part in the inference as any page does.  Refuses (`StaleFeatures`) a stale
    model."""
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
    """Raise `DiskFull` with less than `MIN_FREE_GB` free under `out` (or its nearest existing parent)."""
    where = out
    while not where.exists() and where != where.parent:
        where = where.parent
    free = shutil.disk_usage(where).free
    if free < MIN_FREE_GB * 1e9:
        raise DiskFull(f"only {free / 1e9:.1f} GB free under {where}; predicting every page needs {MIN_FREE_GB} GB "
                       "free (a safety margin): free some space first")


def _rank_key(row: dict) -> tuple:
    """A page's place in `rank_pages`: first a page with no least certain side or corner (the per-pixel cut, several
    maps) or one whose least certain side or corner has a NaN certainty or log odds (no posterior, as
    `shape.Cut.least` takes it), as nothing says how sure their cut is; then by the least certain one's log odds, or
    logit(certainty) without them (`shape._odds`, coordinator ruling A: one measure for every side and corner),
    lowest first; then its certainty; then more dropped ink first."""
    least = row["least"]
    odds = None if least is None else shape._odds(least["log_odds"], least["certainty"])
    if least is None or math.isnan(odds) or math.isnan(least["certainty"]):
        return (0, 0.0, 0.0, -row["dropped_ink"])
    return (1, odds, least["certainty"], -row["dropped_ink"])


def rank_pages(rows: list[dict]) -> list[dict]:
    """The rows ordered least certain first (`_rank_key`; ties as given), each with its `rank` from 1: the pages to
    look at first (spec section 7; no threshold is applied)."""
    rows = sorted(rows, key=_rank_key)
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def predict_all(device: str, out: Path = OUT,
                turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> None:
    """Every map page, the training sheets too, decided with the final heads at the model's temperature, its border
    model and `PARAMS`.  Then `PAGES_FILE` (`rank_pages`).  Refuses (`DiskFull`) with less than
    `MIN_FREE_GB` free, and (`StaleFeatures`, before any extraction) a stale model.  Missing feature files are
    extracted on `device` inside `turn()`."""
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
    """`predict_page` of every one of `pages` with the final heads, the model's border model and `PARAMS`, each series'
    pages decided with their year (`_with_years`: the year is the series), their outputs written under `out`; the
    rows in the order of `pages`."""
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
    """Every one of `sids` extracted on `device` from its page as it is now, with the recorded reducer (`reducer.npz`,
    never refitted: only `fit` fits one), as `layout.extract_all`'s second pass writes it: a page whose content
    changed under the same name gets the features of its new content.  An unchanged page's file comes out the same."""
    fdir = layout.features_dir(out)
    reducer = layout.Reducer.load(out / REDUCER_FILE)
    backbone = layout.load_backbone(device)
    for sid in sids:
        target = fdir / sid[0] / f"{sid[1]}.npy"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, reducer.transform(layout.raw_features(backbone, _lum(sid), device)))
    log.info("features of %d page(s) extracted with the recorded reducer", len(sids))


def _remove_left_out(out: Path, series: Sequence[str], pages: Sequence[SheetId], featured: Sequence[SheetId]) -> None:
    """In each of `series`' folders of the stage's outputs, remove what belongs to a sheet that has left it: under
    `out/<series>/` the outputs of a page no longer one of its map pages (`pages`), under the features' folder the
    file of a page no longer one the reducer was fitted over (`featured`).  Another series' folders are never
    touched."""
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
    """`predict_all` for the map pages of `series` only (stage `frame`): the model is still checked against every
    page and label (`model_stale`), and a stale one is refused (`StaleFeatures`, naming `STALE_FOR_THE_STAGE`) before
    anything is extracted; then these pages' feature files are extracted again from the pages as they are, on
    `device` inside `turn()`, with the recorded reducer (never refitted), and only these pages are decided and
    written.  What a sheet that left one of these series had in their folders is removed (`_remove_left_out`).  No
    `PAGES_FILE` (it ranks every page).  Refuses (`DiskFull`) with less than `MIN_FREE_GB` free, and (`NoMapPage`) a
    series with no map page."""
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
    """Stage `frame` (`sfzmaps frame --predict-only --series S ...`): what the stage decides, here so that the
    stage's code (this module's import closure) holds it: the device (`device`, else the Mac's GPU where there is one,
    else the CPU), the labels' split checked (`data.check_split`), then `predict_series` in one exclusive GPU turn."""
    from sfzmaps import gpu

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    data.check_split(data.labelled_sheets(data.LABELS), data.test_sheets(data.TEST_LABELS))
    predict_series(device, series, out, turn=lambda: gpu.gpu_turn(True, device))
