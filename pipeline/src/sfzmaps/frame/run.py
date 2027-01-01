"""The frame finder's run: fit the model, score the dev and test sheets, cut every map page.

`fit`: prepare 6-channel canonical inputs for the training sheets (`data.LABELS`), dealt into `TEMPERATURE_FOLDS`
folds; per fold `layout.MODEL_SEEDS` `FrameNet` models trained on the other folds give the held-out dev logits; final
models on every training sheet; then the temperature (`calibrate`) and the learned chances (`learned.fit`), on the dev
logits; `model/model.json` last. Test sheets (`data.TEST_LABELS`) fit nothing (`data.check_split`).
Each page on its own (`shape.decide`): the rectangle from the network's logits, refined on page px with the learned
frame-ink curve (`sumrect.fit`), and its corners on the same field (`corners`, boxes bounded by the training labels),
the removed blocks on the learned chances (`learned.apply`).
Page work runs on `PROCESSES` spawned workers, one maths thread each.
Outputs under `out` (default `data/frame`): `PAGE_FILES` per page in `<series>/<sheet>/` (`write_outputs`; scored sheets
under `DEV_DIR` or `TEST_DIR`, with `SCORES_FILE` and `FITS_FILE`), the model in `MODEL_DIR`, `PAGES_FILE`.
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import gc
import hashlib
import json
import logging
import multiprocessing
import os
import shutil
import time
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from sfzmaps.frame import blocks as blk
from sfzmaps.frame import calibrate, corners, data, decide, layout, learned, scores, shape, sumrect
from sfzmaps.frame.data import OUT, SheetId
from sfzmaps.frame.geometry import CORNERS, SIDES
from sfzmaps import threads

log = logging.getLogger(__name__)

TEMPERATURE_FOLDS = 4   # computational: folds of the training sheets for the dev logits
PARAMS = shape.Params(lam_block=1e3)   # typed: the removed-block price, not yet measured
PROCESSES = min(6, os.cpu_count() or 4)  # computational: worker processes (bounded to keep peak tree RSS < 20 GB)
THREADS = 4             # computational: torch threads in this process
MIN_FREE_GB = 20        # computational: free disk `predict_all` needs under `out`

MODEL_DIR = "model"                   # model-<seed>.pt, DEV_LOGITS, model.json
DEV_LOGITS = "dev_logits.npz"         # per training sheet "series/sheet": float32 (seeds, classes, rows, cols)
DEV_DIR = "dev"
TEST_DIR = "test"
SCORES_FILE = "scores.json"           # per sheet and pooled (`scores.split_scores`)
FITS_FILE = "fits.json"               # per sheet `fit_json`
OUTSIDE_PNG = "outside.png"           # 1-bit: deleted (outside the frame or a removed block)
PROB_FILE = "outside_prob.npz"        # key q: learned p1 + p2 as uint8 round(255 q), for weighing ink downstream
ERASED_PNG = "erased.png"             # the scan in its mode (1-bit as 8-bit grey), deleted px the kept px's median
OUTLINE_FILE = "outline.json"         # {"polygons": `decide.outline`, "maps": n, "shape": `fit_json` or null}
PAGES_FILE = "pages.json"             # every map page's corners, ink and seconds, in page order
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
# The layout: FrameNet inputs, training, chances
# ---------------------------------------------------------------------------------------------------------------


def _prep_train_cpu(sid: SheetId) -> tuple[SheetId, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, tuple[np.ndarray, np.ndarray]]:
    lum = _lum(sid)
    cls = _cls(sid, lum.shape)
    ink_mean, ink_std, grad_hf, ink_u8, transposed = layout.make_input_cpu(lum)
    target = layout.make_targets(cls, lum, transposed)
    return sid, ink_mean, ink_std, grad_hf, ink_u8, transposed, target


def _inputs_and_targets(labelled: Sequence[SheetId], device: str) -> tuple[dict, dict, dict]:
    """`({sid: input}, {sid: target}, {sid: transposed})` for the labelled training sheets."""
    sids = list(labelled)
    xs: dict[SheetId, np.ndarray] = {}
    targets: dict[SheetId, tuple[np.ndarray, np.ndarray]] = {}
    trans: dict[SheetId, bool] = {}
    if len(sids) <= 2:
        items = [_prep_train_cpu(sid) for sid in sids]
        for sid, im, is_, gh, iu8, tr, tgt in items:
            xs[sid] = layout.finish_input(im, is_, gh, iu8, device)
            targets[sid] = tgt
            trans[sid] = tr
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(sids))) as ex:
            for sid, im, is_, gh, iu8, tr, tgt in ex.map(_prep_train_cpu, sids):
                xs[sid] = layout.finish_input(im, is_, gh, iu8, device)
                targets[sid] = tgt
                trans[sid] = tr
    return xs, targets, trans


def _model_device(device: str) -> str:
    """mps if `device` is mps, else cpu."""
    return "mps" if device == "mps" else "cpu"


def _chances_strips(zs: Sequence[np.ndarray], shape_: tuple[int, int], temperature: float, chunk: int = 512):
    """Yield `(y0, y1, p0, p1, p2)` float32 `(ch, w)` strips of calibrated network chances without materialising
    full-page upsampled logits (~35 MB working set vs ~1 GB).  Uses `cv2.warpAffine` (`INTER_LINEAR |
    WARP_INVERSE_MAP`, matching PyTorch `align_corners=False`)."""
    h, w = int(shape_[0]), int(shape_[1])
    inv_t = np.float32(1.0 / float(temperature))
    zs_c = [np.ascontiguousarray(z, np.float32) for z in zs]
    rows, cols = zs_c[0].shape[1:]
    sx, sy = cols / w, rows / h
    inv_n = np.float32(1.0 / len(zs_c))
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    for y0 in range(0, h, chunk):
        y1 = min(h, y0 + chunk)
        ch = y1 - y0
        M = np.array([[sx, 0.0, 0.5 * sx - 0.5],
                      [0.0, sy, (y0 + 0.5) * sy - 0.5]], dtype=np.float64)
        s0 = np.zeros((ch, w), dtype=np.float32)
        s1 = np.zeros((ch, w), dtype=np.float32)
        s2 = np.zeros((ch, w), dtype=np.float32)
        for z in zs_c:
            a0 = cv2.warpAffine(z[0], M, (w, ch), flags=flags, borderMode=cv2.BORDER_REPLICATE)
            a1 = cv2.warpAffine(z[1], M, (w, ch), flags=flags, borderMode=cv2.BORDER_REPLICATE)
            a2 = cv2.warpAffine(z[2], M, (w, ch), flags=flags, borderMode=cv2.BORDER_REPLICATE)
            a0 *= inv_t
            a1 *= inv_t
            a2 *= inv_t
            m = np.maximum(np.maximum(a0, a1), a2)
            a0 -= m
            a1 -= m
            a2 -= m
            np.exp(a0, out=a0)
            np.exp(a1, out=a1)
            np.exp(a2, out=a2)
            inv_s = np.float32(1.0) / (a0 + a1 + a2)
            s0 += a0 * inv_s
            s1 += a1 * inv_s
            s2 += a2 * inv_s
        s0 *= inv_n
        s1 *= inv_n
        s2 *= inv_n
        yield y0, y1, s0, s1, s2


def chances(zs: Sequence[np.ndarray], shape_: tuple[int, int], temperature: float) -> np.ndarray:
    """(3, h, w) chances: `layout.combine` of each seed's patch logits `zs` upsampled to `shape_` in 512-row strips."""
    h, w = int(shape_[0]), int(shape_[1])
    total = np.empty((3, h, w), dtype=np.float32)
    for y0, y1, s0, s1, s2 in _chances_strips(zs, (h, w), temperature):
        total[0, y0:y1] = s0
        total[1, y0:y1] = s1
        total[2, y0:y1] = s2
    return total


def _chances_learned_compact(zs: Sequence[np.ndarray], lum: np.ndarray, temperature: float,
                             curve: learned.Chances) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(D float32, p2_hi bool, q_u8 uint8)` directly from 512-row strips without allocating a full-page `(3, h, w)`
    float32 array (saves ~530 MB per worker on 44 MP sheets)."""
    h, w = lum.shape
    D = np.empty((h, w), dtype=np.float32)
    p2_hi = np.empty((h, w), dtype=bool)
    q_u8 = np.empty((h, w), dtype=np.uint8)
    level = decide.cut_level()
    c_map, c_frame = np.float32(decide.COST_MAP), np.float32(decide.COST_FRAME)
    for y0, y1, _, s1, s2 in _chances_strips(zs, (h, w), temperature):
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
        q_u8[y0:y1] = np.round(np.clip(p1_l + p2_l, np.float32(0.0), np.float32(1.0)) * np.float32(255.0)).astype(np.uint8)
    return D, p2_hi, q_u8


def sample_patch_logits(zs: Sequence[np.ndarray], cls: np.ndarray, lum: np.ndarray, rng,
                        n: int) -> tuple[np.ndarray, np.ndarray]:
    """`calibrate.sample` of the patch logits `zs` upsampled to the page, evaluated only at the drawn px."""
    idx = calibrate.draw(lum, rng, n)
    z = layout.sample_page_logits(zs, lum.shape, idx)
    return z, np.asarray(cls).ravel()[idx].astype(np.uint8)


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


def _load_page(page: Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode `page` once: `(lum float32 [0, 1], scan array)` where `scan` matches `write_outputs`'s converted mode."""
    with Image.open(page) as im:
        mode = {"1": "L", "P": "RGB"}.get(im.mode, im.mode)
        conv = im if mode == im.mode else im.convert(mode)
        scan = np.array(conv)
        if mode == "L":
            lum = scan.astype(np.float32) * np.float32(1.0 / 255.0)
        else:
            lum = np.asarray(im.convert("L"), dtype=np.float32) * np.float32(1.0 / 255.0)
    return lum, scan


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
    computing compact `(D, p2_hi, q_u8)` in strips so full-page probability planes never exist in RAM."""
    lum, scan = _load_page(job.page)
    if job.maps > 1:
        p_net = chances(job.zs, lum.shape, job.temperature)
        p_learned = learned.apply(p_net, job.chances)
        dec, cut = shape.decide(p_net, p_learned, lum, None, params, job.bounds, job.maps,
                                corner_bounds=job.corner_bounds)
        del p_net
        write_outputs(out, job.sid, p_learned, dec, job.maps, page=job.page, cut=cut, scan=scan)
        del p_learned, scan
    else:
        fit = sumrect.fit(job.zs, job.temperature, lum.shape, lum=lum, chances=job.chances)
        frame, cs = shape.fit_frame_and_corners(fit, job.corner_bounds)
        del fit
        D, p2_hi, q_u8 = _chances_learned_compact(job.zs, lum, job.temperature, job.chances)
        dec, cut = shape.decide_from_frame(frame, cs, None, lum, params, job.bounds, D=D, p2_hi=p2_hi)
        del D, p2_hi
        write_outputs(out, job.sid, None, dec, job.maps, page=job.page, cut=cut, scan=scan, q_u8=q_u8)
        del q_u8, scan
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


def _uint8_median(a: np.ndarray, keep_mask: np.ndarray | None) -> np.ndarray:
    """Exact `np.round(np.median(kept, axis=0)).astype(np.uint8)` via chunked 256-bin OpenCV histograms (O(N), 0 extra
    RAM). Row chunking keeps each `cv2.calcHist` float32 bin strictly below 2^23 so counts stay exact on 44+ MP scans."""
    mask_u8 = None if keep_mask is None else keep_mask.view(np.uint8)
    h, w = a.shape[:2]
    n_ch = 1 if a.ndim == 2 else a.shape[2]
    chunk_rows = max(1, (1 << 23) // max(1, w))
    vals = []
    for c in range(n_ch):
        hist = np.zeros(256, dtype=np.int64)
        for y0 in range(0, h, chunk_rows):
            y1 = min(h, y0 + chunk_rows)
            m_sub = None if mask_u8 is None else mask_u8[y0:y1]
            hist += cv2.calcHist([a[y0:y1]], [c], m_sub, [256], [0, 256]).ravel().astype(np.int64)
        cdf = np.cumsum(hist)
        total = int(cdf[-1])
        if total % 2 == 1:
            med = float(np.searchsorted(cdf, total // 2 + 1, side="left"))
        else:
            lo = int(np.searchsorted(cdf, total // 2, side="left"))
            hi = int(np.searchsorted(cdf, total // 2 + 1, side="left"))
            med = 0.5 * (lo + hi)
        vals.append(np.uint8(np.round(med)))
    return vals[0] if a.ndim == 2 else np.array(vals, dtype=np.uint8)


def _save_npz_fast(path: Path, **arrays: np.ndarray) -> None:
    """Standard `.npz` compressed with zlib level 1 (readable by `np.load`, 2-3x faster than default level 6)."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for name, arr in arrays.items():
            with zf.open(f"{name}.npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, arr, allow_pickle=False)


def write_outputs(out: Path, sid: SheetId, p: np.ndarray | None, decision: decide.Decision, maps: int,
                  page: Path | None = None, cut: shape.Cut | None = None,
                  scan: np.ndarray | None = None, q_u8: np.ndarray | None = None) -> None:
    """Write `PAGE_FILES` (see the constants). `p`: (3, h, w) learned chances (or pass precomputed `q_u8`); `page`:
    the scan (default under `data.WORK`); `cut`: None for the per-pixel cut."""
    d = sheet_dir(out, sid)
    d.mkdir(parents=True, exist_ok=True)
    deleted = decision.deleted
    page = data.page_path(*sid, work=data.WORK) if page is None else page

    def replace(name: str, write) -> None:
        tmp = d / (name + ".tmp")
        write(tmp)
        os.replace(tmp, d / name)

    replace(OUTSIDE_PNG, lambda f: Image.fromarray(deleted).save(f, format="PNG", compress_level=1))
    q = np.round(np.clip(p[1] + p[2], 0.0, 1.0) * 255.0).astype(np.uint8) if q_u8 is None else q_u8
    replace(PROB_FILE, lambda f: _save_npz_fast(f, q=q))
    del q

    if scan is None:
        with Image.open(page) as im:
            # 1-bit as 8-bit grey (the median may fall between 0 and 1); palette as RGB (no median of indices)
            a = np.array(im.convert({"1": "L", "P": "RGB"}.get(im.mode, im.mode)))
    else:
        a = scan.copy()
    if a.shape[:2] != deleted.shape:
        raise ValueError(f"{sid}: page is {a.shape[:2]}, the decision {deleted.shape}")
    if a.dtype == np.uint8:
        fill = _uint8_median(a, None if deleted.all() else ~deleted)
    else:
        kept = a[~deleted] if not deleted.all() else a.reshape(-1, *a.shape[2:])
        fill = np.round(np.median(kept, axis=0)).astype(a.dtype)
    a[deleted] = fill
    replace(ERASED_PNG, lambda f: Image.fromarray(a).save(f, format="PNG", compress_level=1))
    del a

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
    """`learned.ink_rows` and `learned.frame_ink_rows` of a training sheet's dev chances and label (a worker),
    accumulated in 512-row strips without allocating full-page probability planes."""
    lum = data.load_luminance(job.page)
    h, w = lum.shape
    cls = _cls(job.sid, (h, w), job.labels)
    ink_r = np.zeros((learned.INK_BINS, 3), dtype=np.float64)
    for y0, y1, _, s1, s2 in _chances_strips(job.zs, (h, w), job.temperature):
        ink = (1.0 - lum[y0:y1]).astype(np.float64)
        q = s1.astype(np.float64) + s2.astype(np.float64)
        ink_r += learned._binned_rows(q, ink, cls[y0:y1] != 0)
    p1_patch = np.ascontiguousarray(layout.combine(list(job.zs), job.temperature)[1], np.float32)
    rows, cols = p1_patch.shape
    sx, sy = cols / w, rows / h
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    f_ink = np.zeros((learned.INK_BINS, 3), dtype=np.float64)
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        M = np.array([[sx, 0.0, 0.5 * sx - 0.5],
                      [0.0, sy, (y0 + 0.5) * sy - 0.5]], dtype=np.float64)
        p1_s = cv2.warpAffine(p1_patch, M, (w, y1 - y0), flags=flags, borderMode=cv2.BORDER_REPLICATE)
        ink = 1.0 - np.clip(lum[y0:y1].astype(np.float64), 0.0, 1.0)
        f_ink += learned._binned_rows(p1_s, ink, cls[y0:y1] == 1)
    del lum, cls
    gc.collect()
    return {"series": job.sid[0], "sheet": job.sid[1], "ink": ink_r, "frame_ink": f_ink}


def fit_chances(train: Sequence[SheetId], dev: dict, temperature: float) -> dict:
    """`learned.fit` on every training sheet's dev chances (`dev` logits at `temperature`) and label: the
    `model.json` "chances" entry, with what it was fitted on."""
    t0 = time.perf_counter()
    jobs = [RowsJob(sid=sid, page=data.page_path(*sid, work=data.WORK), zs=tuple(dev[sid]),
                    temperature=float(temperature), labels=data.LABELS) for sid in train]
    rows = pool_map(chance_rows, jobs, label="chances sheet")
    ink = np.sum([r["ink"] for r in rows], axis=0)
    f_ink = np.sum([r["frame_ink"] for r in rows], axis=0)
    got = learned.fit(ink, f_ink)

    def _even(c: tuple[float, float]) -> float:
        return float("nan") if c[1] == 0 else float(learned._sigmoid(-c[0] / c[1]))

    i0, i1 = got.ink
    fi0, fi1 = got.frame_ink
    log.info("learned chances from %d sheets in %.0f s: ink (even %.3f, %.3f + %.3f logit), "
             "frame_ink (even %.3f, %.3f + %.3f logit)",
             len(rows), time.perf_counter() - t0, _even(got.ink), i0, i1, _even(got.frame_ink), fi0, fi1)
    return {**got.to_json(), "fitted_on": {"sheets": len(rows), "ink": float(ink[:, 0].sum())}}


# ---------------------------------------------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------------------------------------------


def _save_model(model: layout.FrameNet, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


def fit(device: str, out: Path = OUT,
        turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> dict:
    """Fit the single-stage `FrameNet` model and return `model.json` as written.

    ValueError, before any I/O, for a sheet both training and test. `FrameNet` training runs on `device` inside
    `turn()`; calibration and learned chances run after. `model.json` is deleted first, so an interrupted fit leaves
    no model. A model stale only for its learned chances (`_models_stale` None) gets those alone, checkpoints and
    temperature kept."""
    train, test = _sheet_lists()
    data.check_split(train, test)
    if len(train) < TEMPERATURE_FOLDS:
        raise ValueError(f"{len(train)} training sheet(s): {TEMPERATURE_FOLDS} folds need at least as many")
    d = out / MODEL_DIR
    torch.set_num_threads(THREADS)
    if _models_stale(out) is None:
        meta = json.loads((d / "model.json").read_text())
        if _chances_stale(out, meta) is not None:
            log.info("the models, dev logits and temperature (%.3f) are current: fitting the learned chances and corner "
                     "bounds only", meta["temperature"])
            meta["chances"] = fit_chances(train, load_dev_logits(out), float(meta["temperature"]))
            meta["corner_bounds"] = dataclasses.asdict(corners.corner_bounds(train, root=data.LABELS))
            meta["level"] = decide.cut_level()
            meta["params"] = dataclasses.asdict(PARAMS)
            _write_json(d / "model.json", meta)
            return json.loads((d / "model.json").read_text())
    (d / "model.json").unlink(missing_ok=True)
    seeds = list(layout.MODEL_SEEDS)
    folds = [train[k::TEMPERATURE_FOLDS] for k in range(TEMPERATURE_FOLDS)]
    dev: dict[SheetId, np.ndarray] = {}
    seconds = []
    mdev = _model_device(device)
    with turn():
        t_prep = time.perf_counter()
        xs, targets, trans = _inputs_and_targets(train, mdev)
        log.info("prepared %d training pages in %.1f s", len(train), time.perf_counter() - t_prep)
        for k, held in enumerate(folds):
            rest = [s for s in train if s not in set(held)]
            tf = time.perf_counter()
            fold_models = []
            for seed in seeds:
                ts = time.perf_counter()
                m = layout.train_model([xs[s] for s in rest], [targets[s] for s in rest], k * 10 + seed, mdev)
                seconds.append({"fold": k, "seed": seed, "seconds": time.perf_counter() - ts})
                fold_models.append(m)
            log.info("fold %d/%d (%d seeds): FrameNet on %d sheets, %.1f s on %s", k + 1, TEMPERATURE_FOLDS, len(seeds),
                     len(rest), time.perf_counter() - tf, mdev)
            dev_models = [m.to(mdev) for m in fold_models]
            for sid in held:
                dev[sid] = layout.predict_logits(dev_models, xs[sid], trans[sid], mdev)
            for m in dev_models:
                m.to("cpu")
            del dev_models, fold_models
            gc.collect()
            layout._empty_mps_cache(mdev)
        d.mkdir(parents=True, exist_ok=True)
        # Clean up any legacy head-*.pt files when replacing older models
        for old_head in d.glob("head-*.pt"):
            old_head.unlink(missing_ok=True)
        tf = time.perf_counter()
        for seed in seeds:
            ts = time.perf_counter()
            m = layout.train_model([xs[s] for s in train], [targets[s] for s in train], seed, mdev)
            seconds.append({"fold": None, "seed": seed, "seconds": time.perf_counter() - ts})
            _save_model(m, d / f"model-{seed}.pt")
            del m
        log.info("final FrameNet (%d seeds): on %d sheets, %.1f s on %s", len(seeds), len(train),
                 time.perf_counter() - tf, mdev)
        del xs, targets, trans
        gc.collect()
        layout._empty_mps_cache(mdev)
        tmp = d / (DEV_LOGITS + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **{_name(sid): z for sid, z in sorted(dev.items())})
        os.replace(tmp, d / DEV_LOGITS)

        t0 = time.perf_counter()
        rng = np.random.default_rng(0)            # one generator for the run, sheets in sorted order
        samples = []

        def _load_lum_cls(sid: SheetId) -> tuple[np.ndarray, np.ndarray]:
            lum_ = _lum(sid)
            return lum_, _cls(sid, lum_.shape)

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(train))) as ex:
            pending: list[tuple[SheetId, concurrent.futures.Future]] = []
            it = iter(train)
            for _ in range(min(4, len(train))):
                s = next(it)
                pending.append((s, ex.submit(_load_lum_cls, s)))
            while pending:
                sid, fut = pending.pop(0)
                try:
                    nxt = next(it)
                except StopIteration:
                    pass
                else:
                    pending.append((nxt, ex.submit(_load_lum_cls, nxt)))
                lum, cls = fut.result()
                samples.append(sample_patch_logits(list(dev[sid]), cls, lum, rng, calibrate.N_CAL))
                del lum, cls
        temperature = calibrate.fit_temperature(samples, device=mdev)
        t_lo, t_hi = calibrate.temperature_interval(samples, calibrate.CAL_BOOT, centre=temperature, device=mdev)
    reliability = calibrate.reliability(samples, temperature)
    del samples
    gc.collect()
    log.info("temperature %.3f (%.3f-%.3f), from the dev logits of %d sheets in %.0f s", temperature, t_lo, t_hi,
             len(train), time.perf_counter() - t0)
    fitted = fit_chances(train, dev, temperature)

    meta = {"architecture": "FrameNet", "input_size": [layout.IN_H, layout.IN_W],
            "model_seeds": seeds, "model_seconds": seconds,
            "temperature": temperature, "temperature_interval": [t_lo, t_hi], "reliability": reliability,
            "chances": fitted, "folds": [[list(s) for s in f] for f in folds],
            "bounds": dataclasses.asdict(blk.block_bounds(train, root=data.LABELS)),
            "corner_bounds": dataclasses.asdict(corners.corner_bounds(train, root=data.LABELS)),
            "sheets": [list(s) for s in train], "params": dataclasses.asdict(PARAMS),
            "level": decide.cut_level()}
    _write_json(d / "model.json", meta)
    return json.loads((d / "model.json").read_text())


def model_stale(out: Path = OUT) -> str | None:
    """Why the model under `out` is stale, or None: `_models_stale` or `_chances_stale`."""
    reason = _models_stale(out)
    if reason is not None:
        return reason
    meta = json.loads((out / MODEL_DIR / "model.json").read_text())
    return _chances_stale(out, meta)


def _chances_stale(out: Path, meta: dict) -> str | None:
    """Why `meta`'s learned chances or corner bounds are stale (absent or mismatched fields), or None."""
    want = set(learned.Chances((0.0, 0.0)).to_json()) | {"fitted_on"}
    if set(meta.get("chances") or ()) != want or set(meta.get("corner_bounds") or ()) != {"min_short_frac", "max_aspect"}:
        return (f"{out / MODEL_DIR / 'model.json'} has no current learned chances or corner bounds: they are fitted on "
                "its dev logits and labels, its models kept")
    return None


def _models_stale(out: Path) -> str | None:
    """Why the models are stale, or None: `model.json` missing or legacy, the training sheets changed, or a checkpoint
    or the dev logits missing."""
    d = out / MODEL_DIR
    f = d / "model.json"
    if not f.exists():
        return f"{f} is missing"
    meta = json.loads(f.read_text())
    if meta.get("architecture") != "FrameNet" or not {"folds", "model_seeds"} <= set(meta):
        return f"{f} is an older model's (not FrameNet)"
    train, _ = _sheet_lists()
    had = [tuple(s) for s in meta["sheets"]]
    if had != train:
        added, gone = _names(sorted(set(train) - set(had))), _names(sorted(set(had) - set(train)))
        return (f"the training sheets changed since the fit ({len(added)} added, e.g. {added[:3]}; {len(gone)} gone, "
                f"e.g. {gone[:3]})")
    for need in [d / DEV_LOGITS, *(d / f"model-{s}.pt" for s in meta["model_seeds"])]:
        if not need.exists():
            return f"{need} is missing"
    return None


def _require_current(out: Path) -> None:
    reason = model_stale(out)
    if reason is not None:
        raise StaleFeatures(f"{reason}: refit the model first (`sfzmaps frame` fits it when it is stale)")


def load_model(out: Path) -> tuple[list[layout.FrameNet], dict]:
    """(final `FrameNet` models in eval mode on cpu, `model.json`) from `out/model/`."""
    d = out / MODEL_DIR
    if not (d / "model.json").exists():
        raise FileNotFoundError(f"{d / 'model.json'} is missing: fit the model first (`sfzmaps frame`)")
    meta = json.loads((d / "model.json").read_text())
    if meta.get("architecture") != "FrameNet" or "model_seeds" not in meta:
        raise FileNotFoundError(f"{d / 'model.json'} is an older model's: fit the model first (`sfzmaps frame`)")
    models = []
    for s in meta["model_seeds"]:
        model = layout.new_model()
        model.load_state_dict(torch.load(d / f"model-{s}.pt", map_location="cpu", weights_only=True))
        models.append(model.eval())
    return models, meta


def model_files(out: Path = OUT) -> list[Path]:
    """The files of stage `frame-model`, all `load_model`, `model_stale` and `score_dev` read: model.json, DEV_LOGITS,
    and each model checkpoint `model.json` names."""
    d = out / MODEL_DIR
    meta = json.loads((d / "model.json").read_text()) if (d / "model.json").is_file() else {}
    return [d / "model.json", d / DEV_LOGITS, *(d / f"model-{s}.pt" for s in meta.get("model_seeds", []))]


def load_dev_logits(out: Path = OUT) -> dict[SheetId, np.ndarray]:
    """{sid: dev logits} from `DEV_LOGITS`: float32 (seeds, classes, rows, cols) from the heads that held it out."""
    with np.load(out / MODEL_DIR / DEV_LOGITS) as z:
        return {tuple(k.split("/", 1)): z[k] for k in z.files}


def _bounds(meta_bounds: dict) -> blk.BlockBounds:
    return blk.BlockBounds(tuple(meta_bounds["rect_max"]), tuple(meta_bounds["ellipse_max"]))


def _corner_bounds(meta_corner_bounds: dict | None) -> corners.CornerBounds:
    if not meta_corner_bounds:
        return corners.CornerBounds()
    ma = meta_corner_bounds["max_aspect"]
    return corners.CornerBounds(float(meta_corner_bounds["min_short_frac"]), None if ma is None else float(ma))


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
    """{sid: `PageJob`} on the final models' logits and the model's temperature, bounds and learned chances."""
    bounds = _bounds(meta["bounds"])
    cbounds = _corner_bounds(meta.get("corner_bounds"))
    fitted = learned.Chances.from_json(meta["chances"])
    return {sid: PageJob(sid=sid, page=data.page_path(*sid, work=data.WORK),
                         zs=tuple(logits[sid]),
                         temperature=float(meta["temperature"]), maps=counts[sid], bounds=bounds, chances=fitted,
                         corner_bounds=cbounds, labels=labels) for sid in sids}


def score_dev(out: Path = OUT) -> dict:
    """Cut and score each training sheet on its dev logits (models that did not train on it) and the block bounds of
    the other folds' labels, written under `out/dev/`. `StaleFeatures` if stale."""
    _require_current(out)
    _, meta = load_model(out)
    torch.set_num_threads(THREADS)
    train = [tuple(s) for s in meta["sheets"]]
    logits = load_dev_logits(out)
    counts = data.map_counts(data.PAGE_KINDS)
    fitted = learned.Chances.from_json(meta["chances"])
    jobs = []
    for fold in meta["folds"]:
        held = [tuple(s) for s in fold]
        rest = [s for s in train if s not in set(held)]
        bounds = blk.block_bounds(rest, root=data.LABELS)
        cbounds = corners.corner_bounds(rest, root=data.LABELS)
        jobs += [PageJob(sid=sid, page=data.page_path(*sid, work=data.WORK), zs=tuple(logits[sid]),
                         temperature=float(meta["temperature"]), maps=counts[sid], bounds=bounds, chances=fitted,
                         corner_bounds=cbounds, labels=data.LABELS) for sid in held]
    return _score_set("dev", sorted(jobs, key=lambda j: j.sid), out / DEV_DIR, meta)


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


STALE_FOR_THE_STAGE = "refit the model (`sfzmaps frame --train-only` or `sfzmaps build --force frame-model`)"


def predict_series(device: str, series: Sequence[str], out: Path = OUT,
                   turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> None:
    """`predict_all` for the map pages of `series` only (stage `frame`), with no `PAGES_FILE`.

    The model is checked against the training labels first (`StaleFeatures`, with `STALE_FOR_THE_STAGE`). Then
    `_remove_left_out`, `FrameNet` inference inside `turn()`, and `_predict`. `DiskFull`; `NoMapPage` for a series
    with no map page."""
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
