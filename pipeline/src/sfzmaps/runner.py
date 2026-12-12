"""Per-sheet page rendering and classification (`sfzmaps run`).

Stages, in order: `render` -> `classify`. Outputs live in `config.WORK_DIR/<series>/<sheet_id>/`:
  page.png   rendered scan (`pages.render`)
  page.json  page classification and mask boxes (`reading.classify_page`), storing `page_sha256`
             so a byte-identical re-render costs no vision API calls

Sheet placement and warping are handled citywide by `sfzmaps place series` (`place.stage`).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import traceback
from datetime import datetime
from pathlib import Path

from sfzmaps import answers, config, fresh, llm, pages, reading
from sfzmaps.pages import Page

log = logging.getLogger(__name__)

STAGES = ["render", "classify"]
last_timings: dict[str, float | None] = {}


def _write_json(path: Path, data) -> None:
    text = json.dumps(data, indent=1)
    try:
        if path.read_text() == text:
            return
    except OSError:
        pass
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _file_sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _add_page_sha(p: Path, sha: str) -> None:
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return
    d = {"page_sha256": sha, "labels": d} if isinstance(d, list) else {**d, "page_sha256": sha}
    st = p.stat()
    _write_json(p, d)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))


def run_sheet(page: Page, *, until: str | None = None, force: bool = False) -> str:
    """Render `page.png` and classify `page.json` for one page. Returns the classified kind (or `'render'`)."""
    if until is not None and until not in STAGES:
        raise ValueError(f"unknown stage {until!r}; expected one of {', '.join(STAGES)}")
    d = config.WORK_DIR / page.series / page.sheet_id
    d.mkdir(parents=True, exist_ok=True)
    png, pj = d / "page.png", d / "page.json"
    last_timings.clear()

    # render
    src_inputs = [page.source] + ([page.other] if page.other is not None else [])
    if fresh.is_fresh(png, src_inputs, force):
        last_timings["render"] = None
        log.info("%-8s skipped (fresh)", "render")
    else:
        t0 = time.monotonic()
        pages.render(page, png, force=True)
        fresh.record(png, src_inputs)
        last_timings["render"] = time.monotonic() - t0
        log.info("%-8s done in %.1fs", "render", last_timings["render"])
    if until == "render":
        return "render"

    # classify
    sha = _file_sha256(png)
    if not force and pj.exists() and answers.covered(pj):
        if fresh.is_fresh(pj, [png]):
            if reading.stored_page_sha256(pj) is None:
                _add_page_sha(pj, sha)
            last_timings["classify"] = None
            log.info("%-8s skipped (fresh)", "classify")
            _clear_error_score(d)
            return reading.load_page(pj).kind
        stored = reading.stored_page_sha256(pj)
        if stored is not None and stored == sha:
            last_timings["classify"] = None
            log.info("%-8s skipped (page.png content unchanged)", "classify")
            _clear_error_score(d)
            return reading.load_page(pj).kind

    t0 = time.monotonic()
    replay = not force and pj.exists() and not answers.covered(pj)
    try:
        with llm.recording() as keys, llm.cache_only(replay or llm.CACHE_ONLY):
            result = reading.classify_page(png)
    except llm.LLMCacheMiss:
        if not replay:
            raise
        log.info("%-8s kept as is (made before answers were recorded)", "classify")
        last_timings["classify"] = None
        return reading.load_page(pj).kind
    answers.write(pj, keys)
    text = reading.dumps(result, page_sha256=sha)
    if not (pj.exists() and pj.read_text() == text):
        reading.save(pj, result, page_sha256=sha)
    fresh.record(pj, [png])
    last_timings["classify"] = time.monotonic() - t0
    log.info("%-8s done in %.1fs", "classify", last_timings["classify"])
    _clear_error_score(d)
    return reading.load_page(pj).kind


def _clear_error_score(d: Path) -> None:
    """Remove a legacy error-only `score.json` once a sheet succeeds on retry."""
    sj = d / "score.json"
    try:
        reason = str(json.loads(sj.read_text()).get("reason") or "")
    except (OSError, ValueError):
        return
    if reason.startswith("error"):
        sj.unlink(missing_ok=True)


def run_series(series: str, *, sheet: str | None = None, until: str | None = None,
               force: bool = False, pages_list: list[Page] | None = None) -> dict[str, str]:
    """Render and classify every page of `series`. Errors on one sheet are logged and skipped."""
    todo = [p for p in (pages_list if pages_list is not None else pages.discover())
            if p.series == series and (sheet is None or p.sheet_id == sheet)]
    results: dict[str, str] = {}
    logfile: Path | None = None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for p in todo:
        log.info("== %s/%s", p.series, p.sheet_id)
        try:
            results[p.sheet_id] = run_sheet(p, until=until, force=force)
        except llm.FATAL:
            raise
        except Exception as e:  # noqa: BLE001 - one bad sheet must not stop the series
            if logfile is None:
                config.OUT_DIR.mkdir(parents=True, exist_ok=True)
                logfile = config.OUT_DIR / f"run-{stamp}.log"
            with logfile.open("a") as fh:
                fh.write(f"=== {p.series}/{p.sheet_id}\n{traceback.format_exc()}\n")
            results[p.sheet_id] = f"error: {type(e).__name__}: {e}"
    if logfile is not None:
        print(f"errors logged to {logfile}")
    return results
