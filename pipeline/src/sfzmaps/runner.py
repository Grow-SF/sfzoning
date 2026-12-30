"""Per-sheet scan rendering (`sfzmaps run`).

Renders each discovered raw map scan (`data/raw/`) into `config.WORK_DIR/<series>/<sheet_id>/page.png`
using `pages.render` (local pdftoppm/OpenCV, $0, zero external API calls).
"""
from __future__ import annotations

import logging
import time
import traceback
from datetime import datetime
from pathlib import Path

from sfzmaps import config, fresh, pages
from sfzmaps.pages import Page

log = logging.getLogger(__name__)

STAGES = ["render"]
last_timings: dict[str, float | None] = {}


def run_sheet(page: Page, *, until: str | None = None, force: bool = False) -> str:
    """Render `page.png` for one page. Returns `'render'`."""
    if until is not None and until not in STAGES:
        raise ValueError(f"unknown stage {until!r}; expected one of {', '.join(STAGES)}")
    d = config.WORK_DIR / page.series / page.sheet_id
    d.mkdir(parents=True, exist_ok=True)
    png = d / "page.png"
    last_timings.clear()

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
    return "render"


def run_series(series: str, *, sheet: str | None = None, until: str | None = None,
               force: bool = False, pages_list: list[Page] | None = None) -> dict[str, str]:
    """Render every page of `series` to `page.png`. Errors on one sheet are logged and skipped."""
    todo = [p for p in (pages_list if pages_list is not None else pages.discover())
            if p.series == series and (sheet is None or p.sheet_id == sheet)]
    results: dict[str, str] = {}
    logfile: Path | None = None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for p in todo:
        log.info("== %s/%s", p.series, p.sheet_id)
        try:
            results[p.sheet_id] = run_sheet(p, until=until, force=force)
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
