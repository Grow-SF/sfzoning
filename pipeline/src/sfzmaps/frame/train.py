"""FrameNet calibration (`frame-calibrate`) and production model training (`frame-model`).

Kept separate from `frame.run` (cutting, corners, blocks, mosaics) so DVC's import-closure tracker only invalidates
`frame-calibrate` and `frame-model` when training, architecture, or calibration code changes — never on edits to
cutting or mosaic rendering.

- `calibrate_model` (stage `frame-calibrate`): runs `TEMPERATURE_FOLDS`-fold out-of-fold CV (`layout.OOF_SEED`) on the
  labelled training sheets (`data.LABELS`), fits the 5 scalar calibration constants (`temperature`, `chances.ink`,
  `chances.frame_ink`), writes the git-tracked & DVC-tracked `artifacts/frame-calibration.json` (deterministic, no
  wall-clock timings), and caches `data/frame/dev_logits.npz` locally for `sfzmaps frame --dev`.
- `fit` (stage `frame-model`): reads `artifacts/frame-calibration.json`, trains only the final `layout.MODEL_SEEDS`
  production `FrameNet` models on all training sheets, and writes `data/frame/model/{model-*.pt,model.json}`.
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
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch

from sfzmaps import threads
from sfzmaps.frame import calibrate, data, layout, learned
from sfzmaps.frame.data import OUT, SheetId

log = logging.getLogger(__name__)

TEMPERATURE_FOLDS = 4   # computational: folds of the training sheets for the dev logits
PROCESSES = min(6, os.cpu_count() or 4)  # computational: worker processes (bounded to keep peak tree RSS < 20 GB)
THREADS = 4             # computational: torch threads in this process

MODEL_DIR = "model"                   # model-<seed>.pt, model.json
DEV_LOGITS = "dev_logits.npz"         # per training sheet "series/sheet": float32 (seeds, classes, rows, cols)


class StaleFeatures(RuntimeError):
    """The calibration or model is stale (`calibration_stale` or `model_stale`)."""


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


def _model_device(device: str) -> str:
    """mps if `device` is mps, else cpu."""
    return "mps" if device == "mps" else "cpu"


# ---------------------------------------------------------------------------------------------------------------
# Process pool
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
# FrameNet inputs, calibrated strips, and learned-chance fitting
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


def _chances_strips(zs: Sequence[np.ndarray], shape_: tuple[int, int], temperature: float, chunk: int = 512,
                    y_start: int = 0, y_end: int | None = None):
    """Yield `(y0, y1, p0, p1, p2)` float32 `(ch, w)` strips of calibrated network chances over `[y_start, y_end)`
    without materialising full-page upsampled logits (~35 MB working set vs ~1 GB).  Uses `cv2.warpAffine`
    (`INTER_LINEAR | WARP_INVERSE_MAP`, matching PyTorch `align_corners=False`)."""
    h, w = int(shape_[0]), int(shape_[1])
    y_stop = h if y_end is None else min(h, int(y_end))
    inv_t = np.float32(1.0 / float(temperature))
    zs_c = [np.ascontiguousarray(z, np.float32) for z in zs]
    rows, cols = zs_c[0].shape[1:]
    sx, sy = cols / w, rows / h
    inv_n = np.float32(1.0 / len(zs_c))
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    for y0 in range(max(0, int(y_start)), y_stop, chunk):
        y1 = min(y_stop, y0 + chunk)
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


def sample_patch_logits(zs: Sequence[np.ndarray], cls: np.ndarray, lum: np.ndarray, rng,
                        n: int) -> tuple[np.ndarray, np.ndarray]:
    """`calibrate.sample` of the patch logits `zs` upsampled to the page, evaluated only at the drawn px."""
    idx = calibrate.draw(lum, rng, n)
    z = layout.sample_page_logits(zs, lum.shape, idx)
    return z, np.asarray(cls).ravel()[idx].astype(np.uint8)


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
    calibration's "chances" entry, with what it was fitted on."""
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
# Calibration (`frame-calibrate`) and model training (`frame-model`)
# ---------------------------------------------------------------------------------------------------------------

def _save_model(model: layout.FrameNet, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


def calibration_digest(cal: dict) -> str:
    """Deterministic SHA-256 hex digest of a calibration dictionary."""
    raw = json.dumps(cal, sort_keys=True, separators=(",", ":"), default=_json_default).encode()
    return hashlib.sha256(raw).hexdigest()


def calibration_stale(cal_path: Path | None = None) -> str | None:
    """Why the git-tracked calibration artifact (`data.CALIBRATION`) is stale, or None."""
    p = data.CALIBRATION if cal_path is None else cal_path
    if not p.exists():
        return f"{p} is missing"
    cal = json.loads(p.read_text())
    if (cal.get("architecture") != "FrameNet"
            or cal.get("input_size") != [layout.IN_H, layout.IN_W]
            or cal.get("oof_seed") != layout.OOF_SEED
            or not {"temperature", "temperature_interval", "reliability", "folds", "sheets"} <= set(cal)):
        return f"{p} is an older calibration's (not current FrameNet)"
    want = set(learned.Chances((0.0, 0.0)).to_json()) | {"fitted_on"}
    if set(cal.get("chances") or ()) != want:
        return f"{p} has no current learned chances"
    train, _ = _sheet_lists()
    had = [tuple(s) for s in cal["sheets"]]
    if had != train:
        added, gone = _names(sorted(set(train) - set(had))), _names(sorted(set(had) - set(train)))
        return (f"the training sheets changed since calibration ({len(added)} added, e.g. {added[:3]}; "
                f"{len(gone)} gone, e.g. {gone[:3]})")
    return None


def dev_logits_stale(out: Path = OUT, cal_path: Path | None = None) -> str | None:
    """Why `out/dev_logits.npz` is missing or mismatched with the current calibration, or None."""
    p = data.CALIBRATION if cal_path is None else cal_path
    reason = calibration_stale(p)
    if reason is not None:
        return reason
    f = out / DEV_LOGITS
    if not f.exists():
        return f"{f} is missing"
    cal = load_calibration(p)
    want_sha = calibration_digest(cal)
    want_keys = {_name(tuple(s)) for s in cal["sheets"]}
    try:
        with np.load(f) as z:
            if "_calibration_sha256" not in z.files:
                return f"{f} has no calibration digest (stale)"
            if str(z["_calibration_sha256"].item()) != want_sha:
                return f"{f} does not match {p}"
            have_keys = {k for k in z.files if "/" in k}
            if have_keys != want_keys:
                return f"{f} sheets do not match {p}"
    except (OSError, ValueError) as e:
        return f"{f} is unreadable ({e})"
    return None


def load_calibration(cal_path: Path | None = None) -> dict:
    """Read the git-tracked calibration artifact (`data.CALIBRATION`)."""
    p = data.CALIBRATION if cal_path is None else cal_path
    if not p.exists():
        raise FileNotFoundError(f"{p} is missing: run `sfzmaps frame --calibrate-only` or `sfzmaps build frame-calibrate`")
    return json.loads(p.read_text())


def calibrate_model(device: str, out: Path = OUT, cal_path: Path | None = None,
                    turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> dict:
    """Run `TEMPERATURE_FOLDS`-fold OOF CV on `data.LABELS`, fit `temperature` and `chances`, write the git-tracked
    calibration artifact (`cal_path`, default `data.CALIBRATION`, deterministic with no wall-clock timings), and save
    `out/dev_logits.npz` locally for `sfzmaps frame --dev`."""
    p = data.CALIBRATION if cal_path is None else cal_path
    train, test = _sheet_lists()
    data.check_split(train, test)
    if len(train) < TEMPERATURE_FOLDS:
        raise ValueError(f"{len(train)} training sheet(s): {TEMPERATURE_FOLDS} folds need at least as many")
    torch.set_num_threads(THREADS)
    folds = [train[k::TEMPERATURE_FOLDS] for k in range(TEMPERATURE_FOLDS)]
    dev: dict[SheetId, np.ndarray] = {}
    mdev = _model_device(device)
    with turn():
        t_prep = time.perf_counter()
        xs, targets, trans = _inputs_and_targets(train, mdev)
        log.info("prepared %d training pages in %.1f s", len(train), time.perf_counter() - t_prep)
        for k, held in enumerate(folds):
            rest = [s for s in train if s not in set(held)]
            tf = time.perf_counter()
            m = layout.train_model([xs[s] for s in rest], [targets[s] for s in rest], k * 10 + layout.OOF_SEED, mdev)
            log.info("fold %d/%d (OOF seed %d): FrameNet on %d sheets, %.1f s on %s", k + 1, TEMPERATURE_FOLDS,
                     layout.OOF_SEED, len(rest), time.perf_counter() - tf, mdev)
            m_dev = m.to(mdev)
            for sid in held:
                dev[sid] = layout.predict_logits([m_dev], xs[sid], trans[sid], mdev)
            m_dev.to("cpu")
            del m_dev, m
            gc.collect()
            layout._empty_mps_cache(mdev)
        del xs, targets, trans
        gc.collect()
        layout._empty_mps_cache(mdev)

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

    cal = {
        "architecture": "FrameNet",
        "input_size": [layout.IN_H, layout.IN_W],
        "oof_seed": layout.OOF_SEED,
        "temperature": temperature,
        "temperature_interval": [t_lo, t_hi],
        "reliability": reliability,
        "chances": fitted,
        "folds": [[list(s) for s in f] for f in folds],
        "sheets": [list(s) for s in train],
    }
    _write_json(p, cal)
    written = json.loads(p.read_text())
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / (DEV_LOGITS + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez_compressed(
            fh,
            _calibration_sha256=np.array(calibration_digest(written)),
            **{_name(sid): z for sid, z in sorted(dev.items())},
        )
    os.replace(tmp, out / DEV_LOGITS)
    return written


def fit(device: str, out: Path = OUT, cal_path: Path | None = None,
        turn: Callable[[], contextlib.AbstractContextManager] = contextlib.nullcontext) -> dict:
    """Train the final `layout.MODEL_SEEDS` production `FrameNet` models on all training sheets (`data.LABELS`) using
    the git-tracked calibration artifact (`cal_path`, default `data.CALIBRATION`), writing `out/model/` and returning
    `model.json` as written.  Raises `StaleFeatures` if calibration is missing or stale."""
    p = data.CALIBRATION if cal_path is None else cal_path
    train, test = _sheet_lists()
    data.check_split(train, test)
    reason = calibration_stale(p)
    if reason is not None:
        raise StaleFeatures(f"{reason}: calibrate first (`sfzmaps frame --calibrate-only` or "
                            "`sfzmaps build --force frame-calibrate`)")
    cal = load_calibration(p)
    d = out / MODEL_DIR
    torch.set_num_threads(THREADS)
    (d / "model.json").unlink(missing_ok=True)
    seeds = list(layout.MODEL_SEEDS)
    seconds = []
    mdev = _model_device(device)
    with turn():
        t_prep = time.perf_counter()
        xs, targets, _ = _inputs_and_targets(train, mdev)
        log.info("prepared %d training pages in %.1f s", len(train), time.perf_counter() - t_prep)
        d.mkdir(parents=True, exist_ok=True)
        keep_ckpt = {f"model-{s}.pt" for s in seeds}
        for old_ckpt in list(d.glob("head-*.pt")) + list(d.glob("model-*.pt")) + [d / DEV_LOGITS]:
            if old_ckpt.name not in keep_ckpt:
                old_ckpt.unlink(missing_ok=True)
        tf = time.perf_counter()
        for seed in seeds:
            ts = time.perf_counter()
            m = layout.train_model([xs[s] for s in train], [targets[s] for s in train], seed, mdev)
            seconds.append({"seed": seed, "seconds": time.perf_counter() - ts})
            _save_model(m, d / f"model-{seed}.pt")
            del m
        log.info("final FrameNet (%d seeds): on %d sheets, %.1f s on %s", len(seeds), len(train),
                 time.perf_counter() - tf, mdev)
        del xs, targets
        gc.collect()
        layout._empty_mps_cache(mdev)

    meta = {
        "architecture": "FrameNet",
        "input_size": [layout.IN_H, layout.IN_W],
        "model_seeds": seeds,
        "model_seconds": seconds,
        "temperature": cal["temperature"],
        "temperature_interval": cal["temperature_interval"],
        "reliability": cal["reliability"],
        "chances": cal["chances"],
        "folds": cal["folds"],
        "sheets": [list(s) for s in train],
    }
    _write_json(d / "model.json", meta)
    return json.loads((d / "model.json").read_text())


def model_stale(out: Path = OUT, cal_path: Path | None = None) -> str | None:
    """Why the model under `out` is stale, or None: calibration stale, `model.json` missing/legacy, training sheets or
    calibration changed, or a checkpoint missing."""
    p = data.CALIBRATION if cal_path is None else cal_path
    reason = calibration_stale(p)
    if reason is not None:
        return reason
    cal = load_calibration(p)
    d = out / MODEL_DIR
    f = d / "model.json"
    if not f.exists():
        return f"{f} is missing"
    meta = json.loads(f.read_text())
    if (meta.get("architecture") != "FrameNet"
            or meta.get("input_size") != [layout.IN_H, layout.IN_W]
            or not {"model_seeds", "temperature_interval", "folds"} <= set(meta)):
        return f"{f} is an older model's (not FrameNet)"
    if list(meta["model_seeds"]) != list(layout.MODEL_SEEDS):
        return f"{f} has model_seeds {meta['model_seeds']}, expected {list(layout.MODEL_SEEDS)}"
    train, _ = _sheet_lists()
    had = [tuple(s) for s in meta["sheets"]]
    if had != train:
        added, gone = _names(sorted(set(train) - set(had))), _names(sorted(set(had) - set(train)))
        return (f"the training sheets changed since the fit ({len(added)} added, e.g. {added[:3]}; {len(gone)} gone, "
                f"e.g. {gone[:3]})")
    if meta.get("temperature") != cal["temperature"] or meta.get("chances") != cal["chances"]:
        return f"{f} calibration differs from {p}"
    for need in (d / f"model-{s}.pt" for s in meta["model_seeds"]):
        if not need.exists():
            return f"{need} is missing"
    return None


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
    """The files of stage `frame-model`: `model.json` and each checkpoint `model.json` names."""
    d = out / MODEL_DIR
    meta = json.loads((d / "model.json").read_text()) if (d / "model.json").is_file() else {}
    return [d / "model.json", *(d / f"model-{s}.pt" for s in meta.get("model_seeds", []))]


def load_dev_logits(out: Path = OUT) -> dict[SheetId, np.ndarray]:
    """{sid: dev logits} from `out/dev_logits.npz`: float32 (seeds, classes, rows, cols) from OOF CV."""
    with np.load(out / DEV_LOGITS) as z:
        return {tuple(k.split("/", 1)): z[k] for k in z.files if "/" in k}
