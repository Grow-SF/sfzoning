import json
import math
from pathlib import Path

import cv2
import typer

from sfzmaps import config, inputs
from sfzmaps.build import WARP_WORKERS
from sfzmaps.sources import drive

app = typer.Typer(no_args_is_help=True, help="Georeference historic SF zoning maps.")
solver_app = typer.Typer(no_args_is_help=True,
                         help="The 2000 solver: make its inputs (each a `sfzmaps build` stage) and solve.")
app.add_typer(solver_app, name="solver")
place_app = typer.Typer(no_args_is_help=True,
                        help="One placement process for every map (issue #69): place sheets and measure placements. "
                             "Writes only data/place/.")
app.add_typer(place_app, name="place")
# Exit status of a command stopped by llm.FATAL (quota, spend cap, missing key): `sfzmaps build`
# reports it as "needs a paid read". Not 2, which click uses for usage errors.
PAID_READ_EXIT = 75
# `sfzmaps build --system-tools` sets this for its stages, so a stage's command (`sfzmaps warp`) accepts the same
# tools. Same value as build.SYSTEM_TOOLS_ENV (a test keeps them equal).
SYSTEM_TOOLS_ENV = "SFZMAPS_SYSTEM_TOOLS"


@app.callback()
def main() -> None:
    """Georeference historic SF zoning maps."""


@solver_app.callback()
def solver_main(series: str = typer.Option(None, "--series",
                                           help="The series to solve (default the 2000 map, data/solver/); another "
                                                "series' outputs go to data/solver/<series>/.")
                ) -> None:
    """The solver of one series: the 2000 map unless --series names another."""
    import os
    import sys

    from sfzmaps.solver import paths, threads
    threads.limit_pools()
    if series is None or series == paths.SERIES:
        return
    if not (config.DATA_DIR / "warp" / series).is_dir():
        raise typer.BadParameter(f"no warped sheets of {series} under {config.DATA_DIR / 'warp'}",
                                 param_hint="--series")
    # Every module reads the series once, as it loads (`paths.SERIES`): start the command again in a process whose
    # environment names it, as do the processes it starts.
    cmd = threads.sfzmaps_command() + sys.argv[1:]
    os.execve(cmd[0], cmd, {**os.environ, paths.SERIES_ENV: series})


@app.command()
def fetch(
    only: str = typer.Option(
        None, "--only", help="Only fetch this top-level subfolder (by Drive title)."
    ),
) -> None:
    """Mirror the Drive tree into data/raw/."""
    root = drive.list_folder(config.ROOT_FOLDER_ID)
    folders = [e for e in root if e.is_folder]
    if only is not None:
        folders = [e for e in folders if e.title == only]
        if not folders:
            raise typer.BadParameter(f"no top-level folder titled {only!r}")
    for e in root:
        if not e.is_folder and only is None:
            config.RAW_DIR.mkdir(parents=True, exist_ok=True)
            p = config.RAW_DIR / drive._safe_name(e.title)
            if p.exists() and drive.looks_like_html(p):  # a saved Drive error page
                p.unlink()
            if not (p.exists() and p.stat().st_size > 0):
                drive.download(e.id, p)
    n = 0
    for e in folders:
        typer.echo(f"fetching {e.title}")
        n += len(drive.sync(e.id, config.RAW_DIR / drive._safe_name(e.title)))
    typer.echo(f"{n} files in {config.RAW_DIR}")


@app.command()
def refdata(
    force: bool = typer.Option(False, "--force", help="Re-download even if cached."),
) -> None:
    """Download DataSF parcels/streets and build blocks, corners, intersections."""
    from sfzmaps.sources import datasf

    if force or not (config.REF_DIR / "parcels.parquet").exists() \
            or not (config.REF_DIR / "streets.parquet").exists():
        datasf.fetch_reference(config.REF_DIR)
    # the park outlines behind inputs/parks.csv (`sfzmaps parks`)
    if force or not (config.REF_DIR / "rec_park_properties.parquet").exists():
        datasf.fetch_rec_park_properties(config.REF_DIR)
    if force or not (config.REF_DIR / "nps_tracts.parquet").exists():
        datasf.fetch_nps_tracts(config.REF_DIR)
    ref = datasf.load_reference()
    typer.echo(f"blocks: {len(ref.blocks)}")
    typer.echo(f"corners: {len(ref.corners)}")
    typer.echo(f"intersections: {len(ref.intersections)}")
    typer.echo(f"bounds: {list(ref.blocks.total_bounds)}")


@app.command()
def parks(
    out: Path = typer.Option(None, "--out", help="Write the CSV here instead of stdout."),
    maps: bool = typer.Option(False, "--maps", help="Write inputs/park_maps.csv instead: the first "
                              "published map showing each park lot as public."),
) -> None:
    """Park lots the reference data shows (Rec and Park properties, NPS tracts): the candidates
    for inputs/parks.csv, with the NPS conveyance year where there is one. Reads data/ref only.
    --maps: the first map showing each as public (inputs/park_maps.csv), from the published maps."""
    from sfzmaps import parks as park_lots

    if maps:
        path = park_lots.write_first_maps()
        typer.echo(f"{path}")
        return
    text = park_lots.candidates().to_csv(index=False)
    if out:
        out.write_text(text)
    else:
        typer.echo(text, nl=False)


def _page_png(page) -> Path:
    from sfzmaps import pages

    return pages.render(page, config.WORK_DIR / page.series / page.sheet_id / "page.png")


@app.command()
def calibrate(
    year: str = typer.Option(..., "--year", help="Series, e.g. 1948."),
    sheet: str = typer.Option(..., "--sheet", help="Sheet id of one representative map sheet."),
) -> None:
    """Find the smallest label-reading scale that keeps >= 95% of full-resolution recall."""
    from sfzmaps import llm, pages, reading

    match = [p for p in pages.discover() if p.series == year and p.sheet_id == sheet]
    if not match:
        raise typer.BadParameter(f"no page {year}/{sheet}")
    rep: dict[float, float] = {}
    try:
        best = reading.calibrate_scale(_page_png(match[0]), report=rep)
    except (llm.LLMAuthError, llm.LLMRefusal, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    for s, r in rep.items():
        typer.echo(f"scale {s}: recall {r:.1%}")
    config.save_label_scale(year, best)
    typer.echo(f"saved label scale {best} for {year} to {config._scale_file()} (commit it)")


@app.command()
def estimate(
    year: str = typer.Option(None, "--year", help="Only this series."),
    all_: bool = typer.Option(False, "--all", help="All series."),
) -> None:
    """Project API calls, image tokens and USD for classify + label reading (no API calls)."""
    from sfzmaps import llm, pages, reading

    if not (year or all_):
        raise typer.BadParameter("pass --year Y or --all")
    in_price, out_price, out_tokens = config.PRICE_IN_PER_M / 1e6, config.PRICE_OUT_PER_M / 1e6, config.EST_OUT_TOKENS
    calls = tokens = hits = npages = fallback = 0
    for page in pages.discover():
        if year and page.series != year:
            continue
        npages += 1
        png_path = _page_png(page)
        png = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        thumb, _ = reading.thumbnail(png)
        jobs = [thumb]
        # Use mask boxes when the classification is already cached (no call); else neatline only.
        info = None
        if llm.is_cached(thumb, reading.classify_prompt(thumb), reading.PageInfo):
            info = reading.classify_page(png_path)
        else:
            fallback += 1
        skip = reading.exclusion_mask(png, info)
        _, tiles = reading.select_tiles(png, scale=config.label_scale(page.series), skip=skip)
        jobs += [t for _, _, t in tiles]
        for i, img in enumerate(jobs):
            prompt, schema = (reading.classify_prompt(img), reading.PageInfo) if i == 0 \
                else (reading.label_prompt(img), reading._Labels)
            if llm.is_cached(img, prompt, schema):
                hits += 1
                continue
            calls += 1
            tokens += config.estimate_image_tokens(img.shape[1], img.shape[0])
    text_tokens = calls * config.EST_TEXT_TOKENS_PER_CALL
    usd = (tokens + text_tokens) * in_price + calls * out_tokens * out_price
    typer.echo(f"pages: {npages}")
    typer.echo(f"calls: {calls} (cache hits: {hits})")
    typer.echo(f"image tokens: {tokens:,.0f}")
    typer.echo(f"prompt text tokens: {text_tokens:,.0f} ({config.EST_TEXT_TOKENS_PER_CALL}/call)")
    typer.echo(f"projected cost (estimate): ${usd:,.2f}  (${config.PRICE_IN_PER_M:g}/M in, ${config.PRICE_OUT_PER_M:g}/M out, {out_tokens} output tokens/call)")
    if fallback:
        typer.echo(f"note: {fallback} of {npages} pages have no cached classification, so mask boxes "
                   "are unknown and their tiles are excluded by neatline only (upper bound).")


@app.command()
def run(
    year: str = typer.Option(None, "--year", help="Series, e.g. 1948."),
    all_: bool = typer.Option(False, "--all", help="All series."),
    sheet: str = typer.Option(None, "--sheet", help="Only this sheet id."),
    until: str = typer.Option(None, "--until", help="Stop after this stage."),
    force_auto: bool = typer.Option(False, "--force-auto", help="Ignore review.json for this run."),
    force: bool = typer.Option(False, "--force", help="Rerun every stage (config changes do not trigger reruns)."),
) -> None:
    """Run the pipeline per sheet (skips fresh stages; human reviews are kept)."""
    import logging

    from sfzmaps import pages, runner
    from sfzmaps.sources import datasf

    if not (year or all_):
        raise typer.BadParameter("pass --year Y or --all")
    if until is not None and until not in runner.STAGES:
        raise typer.BadParameter(f"--until must be one of {', '.join(runner.STAGES)}")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ref = datasf.load_reference()
    allp = pages.discover()
    from sfzmaps import llm

    failures: list[tuple[str, str]] = []
    todo = sorted({p.series for p in allp if all_ or p.series == year})
    for k, s in enumerate(todo):
        try:
            runner.run_series(s, sheet=sheet, until=until, force_auto=force_auto, force=force,
                              ref=ref, pages_list=allp)
            if sheet is None and until is None:  # a partial run must not republish the series
                _publish(s)
        except llm.FATAL as e:  # quota / auth: every later call fails too; stop the run
            _resume_hint(e, "run", todo[k:], all_)
            raise typer.Exit(PAID_READ_EXIT)
        except Exception as e:  # noqa: BLE001 - one failing series must not stop the others
            logging.getLogger(__name__).exception("series %s failed", s)
            failures.append((s, f"{type(e).__name__}: {e}"))
    if failures:
        typer.echo(f"{len(failures)} series failed:", err=True)
        for s, msg in failures:
            typer.echo(f"  {s}: {msg[:300]}", err=True)
        raise typer.Exit(1)


def _resume_hint(e: Exception, command: str, remaining: list[str], all_: bool) -> None:
    """Explain a fatal vision error (quota / spend limit / auth) and how to resume."""
    flag = "--year" if command == "run" else "--series"
    typer.echo(f"stopped: {type(e).__name__}: {e}", err=True)
    typer.echo(f"not finished: {', '.join(remaining)}", err=True)
    how = f"sfzmaps {command} --all" if all_ else \
        " ; ".join(f"sfzmaps {command} {flag} {s}" for s in remaining)
    typer.echo(f"resume when the API is usable again with: {how}  (answers already read are "
               "cached and not paid for twice)", err=True)


def _publish(series: str, min_zoom: int = 11, max_zoom: int = 18) -> None:
    """Stitch -> tiles -> manifest for one series (scores read from each sheet's score.json;
    an unchanged layer is not re-tiled: stitch.publish_layer)."""
    from sfzmaps import manifest, reviewpage, stitch, tiles

    scores = stitch.load_scores(series)
    out, report, rebuilt = stitch.publish_layer(series, scores, min_zoom=min_zoom, max_zoom=max_zoom)
    path = manifest.write(series, scores, report)
    typer.echo(f"{series}: {out} ({report.bytes_total / 1e6:.1f} MB of tiles"
               f"{'' if rebuilt else ', unchanged: not re-tiled'}); manifest {path}")
    for z, b in sorted(report.bytes_by_zoom.items()):
        typer.echo(f"  z{z}: {b / 1e6:.2f} MB")
    try:
        typer.echo(f"{series}: review page {reviewpage.write(series)}")
    except Exception as e:  # noqa: BLE001 - the review page is optional (needs GDAL/parcels)
        typer.echo(f"{series}: review page skipped ({type(e).__name__}: {e})", err=True)


@app.command()
def tiles(
    year: str = typer.Option(..., "--year", help="Series, e.g. 1948."),
    min_zoom: int = typer.Option(11, "--min-zoom"),
    max_zoom: int = typer.Option(18, "--max-zoom"),
) -> None:
    """(Re)build the stitched VRT, PMTiles and manifest for one series from existing warps."""
    try:
        _publish(year, min_zoom, max_zoom)
    except Exception as e:  # noqa: BLE001 - gdal/pmtiles subprocess errors, missing tools, ...
        typer.echo(f"error: {type(e).__name__}: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def paper(
    year: str = typer.Option(None, "--year", help="Series, e.g. 1948."),
    all_: bool = typer.Option(False, "--all", help="Every series with warped sheets."),
    min_zoom: int = typer.Option(11, "--min-zoom"),
    max_zoom: int = typer.Option(18, "--max-zoom"),
    force: bool = typer.Option(False, "--force", help="Re-warp sheets even when fresh."),
) -> None:
    """Warp every placed sheet as it looks on paper (opaque, untouched RGB) and publish
    out/<series>/<series>-paper.pmtiles, the layer the site shows as "the map as drawn"."""
    from sfzmaps import fresh, reading, runner, stitch, tiles as tiles_mod, warp
    from sfzmaps.transform import SheetTransform

    if not year and not all_:
        raise typer.BadParameter("pass --year or --all")
    series_list = sorted(p.name for p in config.WORK_DIR.iterdir() if p.is_dir()) if all_ else [year]
    for series in series_list:
        n = 0
        for d in sorted(p for p in (config.WORK_DIR / series).iterdir() if p.is_dir()):
            tj, png, pj = d / "transform.json", d / "page.png", d / "page.json"
            if not (tj.exists() and png.exists() and pj.exists() and (d / "warped.tif").exists()):
                continue
            out = d / stitch.raster_name(True)
            srcs = [tj, png, pj, Path(warp.__file__)]
            if fresh.is_fresh(out, srcs, force):  # by content, never mtime
                continue
            runner._warp_checked(png, SheetTransform.from_json(json.loads(tj.read_text())),
                                 reading.load_page(pj).mask_boxes, out, paper=True)
            fresh.record(out, srcs)
            n += 1
        try:
            out, report, rebuilt = stitch.publish_layer(series, paper=True, min_zoom=min_zoom,
                                                        max_zoom=max_zoom, force=force)
        except RuntimeError as e:
            typer.echo(f"{series}: skipped ({e})", err=True)
            continue
        typer.echo(f"{series}: {n} sheets warped; {out} ({report.bytes_total / 1e6:.1f} MB"
                   f"{'' if rebuilt else ', unchanged: not re-tiled'})")


@app.command()
def districts(
    series: str = typer.Option(None, "--series", help="Series (e.g. 1948, 1960-zoning) or `today`."),
    all_: bool = typer.Option(False, "--all", help="Every district series, plus today."),
    sheet: list[str] = typer.Option(None, "--sheet", help="Only these sheet ids (testing): writes a "
                                                         "partial artifact (districts-partial/), "
                                                         "never the full-series outputs."),
    validate: bool = typer.Option(False, "--validate", help="2000-digital-zoning vs DataSF today."),
    republish: bool = typer.Option(False, "--republish", help="Re-apply overrides, height and rules "
                                                             "to the saved reads (no vision calls)."),
    cache_only: bool = typer.Option(False, "--cache-only", help="Vision answers from the disk cache "
                                                               "only: region reads fall back to "
                                                               "inheritance, other misses fail."),
    status: bool = typer.Option(False, "--status", help="Provenance of every series' reads and "
                                                       "which need rerunning."),
    shared_archive: bool = typer.Option(False, "--shared", help="Merge every published series into "
                                                                "out/shared/ for the explorer (no "
                                                                "vision calls). Rerun after publishing."),
    force: bool = typer.Option(False, "--force", help="Read and publish even when the outputs are "
                                                     "current (their inputs haven't changed)."),
    check: bool = typer.Option(False, "--check", help="Print the $0 accuracy check of the saved "
                                                     "reads: review cases, answer keys, same-base and "
                                                     "adjacent-era agreement."),
    against: list[str] = typer.Option(None, "--against", help="With --check or --map: also these "
                                                             "dirs of <series>_raw.parquet (a "
                                                             "--snapshot or an experiment)."),
    snapshot: Path = typer.Option(None, "--snapshot", help="Copy every series' current raw reads "
                                                          "to this dir (the 'before' of a change)."),
    map_series: str = typer.Option(None, "--map", help="Draw this series' city map, one panel per "
                                                       "--against dir and one for the current "
                                                       "reads, to data/check/<series>.png."),
) -> None:
    """Read zoning districts per parcel, join the rules, publish out/<series>/districts/. A series
    whose read and outputs are current (nothing they're made from changed) is skipped."""
    import json
    import logging

    import pandas as pd

    from sfzmaps import llm, reviewpage
    from sfzmaps.districts import assemble, shared
    from sfzmaps.districts.series import SERIES

    if check or snapshot or map_series:
        if series or all_ or validate or status or republish or cache_only or sheet or force \
                or shared_archive:
            raise typer.BadParameter("--check, --snapshot and --map run alone")
        from sfzmaps.districts import check as chk

        if snapshot:
            typer.echo(f"{len(chk.snapshot(snapshot))} series copied to {snapshot}")
        panels = {Path(a).name: a for a in against or []}
        if map_series:
            out = chk.city_map(map_series, {**panels, "now": chk.WORK},
                               config.DATA_DIR / "check" / f"{map_series}.png")
            typer.echo(str(out))
        if check:
            typer.echo(chk.report({"now": chk.WORK, **panels}))
        return
    if shared_archive:
        if series or all_ or validate or status or republish or cache_only or sheet or force:
            raise typer.BadParameter("--shared runs alone")
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        names = [s for s, i in SERIES.items() if i.role == "use"] + ["today"]
        typer.echo(f"{shared.build(names)}")
        return
    if status:
        typer.echo(assemble.format_status(assemble.status_rows()))
        if not (series or all_ or validate):
            return
    if not (series or all_ or validate):
        raise typer.BadParameter("pass --series S, --all, --validate or --status")
    if series and series != "today" and SERIES.get(series, None) is None:
        raise typer.BadParameter(f"unknown series {series!r}")
    if series and series != "today" and SERIES[series].role == "skip":
        raise typer.BadParameter(f"{series}: special-use series are out of scope")
    if republish and sheet:
        raise typer.BadParameter("--republish works on whole series; drop --sheet")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if republish:
        todo = [s for s, i in SERIES.items() if i.role == "use"] + ["today"] if all_ else \
            ([series] if series else [])
    else:
        todo = [s for s, i in SERIES.items() if i.role != "skip"] + ["today"] if all_ else \
            ([series] if series else [])
    if republish or cache_only:
        llm.CACHE_ONLY = True       # nothing below may reach the network
    live0, in0, out0 = llm.CallCounter.live, llm.CallCounter.in_tokens, llm.CallCounter.out_tokens
    hits0 = llm.CallCounter.tile_hits
    failures: list[tuple[str, str]] = []
    for k, s in enumerate(todo):
        try:
            if republish:
                d = assemble.republish(s, force=force)
            else:
                d = assemble.run_series(s, sheets=sheet or None, cache_only=cache_only, force=force)
            st = d / "stats.json"
            if st.exists():
                j = json.loads(st.read_text())
                typer.echo(f"{s}: {d} (unknown share {j['unknown_share']:.1%})")
            else:
                typer.echo(f"{s}: {d}")
            page = s if s == "today" or SERIES[s].role != "height" else assemble.zoning_series_of(s)
            if page != "today" and not sheet:
                try:
                    typer.echo(f"{page}: review page {reviewpage.write(page)}")
                except Exception as e:  # noqa: BLE001 - the review page is optional
                    typer.echo(f"{page}: review page skipped ({type(e).__name__}: {e})", err=True)
        except llm.FATAL as e:  # quota / spend limit / auth: every later call fails too
            _resume_hint(e, "districts", todo[k:], all_)
            raise typer.Exit(PAID_READ_EXIT)
        except Exception as e:  # noqa: BLE001 - one failing series must not stop the others
            logging.getLogger(__name__).exception("series %s failed", s)
            failures.append((s, f"{type(e).__name__}: {e}"))
    if todo:
        tin, tout = llm.CallCounter.in_tokens - in0, llm.CallCounter.out_tokens - out0
        usd = tin * config.PRICE_IN_PER_M / 1e6 + tout * config.PRICE_OUT_PER_M / 1e6
        typer.echo(f"live vision calls: {llm.CallCounter.live - live0} "
                   f"({tin:,} in / {tout:,} out tokens, ~${usd:.2f})")
        if llm.CallCounter.tile_hits - hits0 > 0:
            typer.echo(f"tile cache: {llm.CallCounter.tile_hits - hits0} tiles reused")
    if validate:
        try:
            from sfzmaps.districts import validate as val
        except ImportError:
            typer.echo("error: validation is not implemented yet (districts/validate.py)", err=True)
            raise typer.Exit(1)
        import geopandas as gpd

        def table(s):
            return pd.DataFrame(gpd.read_file(assemble.out_dir(s) / "parcels.fgb").drop(columns="geometry"))

        a, b = table("2000-digital-zoning"), table("today")
        typer.echo(json.dumps(val.agreement(a, b), indent=1, default=str))
        keys = config.PIPELINE_DIR / "tests" / "fixtures" / "district_keys"
        typer.echo("series                 parcels  unknown  key_accuracy")
        for s in [s for s, i in SERIES.items() if i.role == "use"] + ["today"]:
            st = assemble.out_dir(s) / "stats.json"
            if not st.exists():
                continue
            j = json.loads(st.read_text())
            n = sum(j[c]["parcels"] for c in assemble.CATEGORIES)
            kf = keys / f"{s}.csv"
            acc = f"{val.key_accuracy(table(s), kf):.1%}" if kf.exists() else "-"
            typer.echo(f"{s:22} {n:8,} {j['unknown_share']:8.1%}  {acc}")
    if failures:
        typer.echo(f"{len(failures)} series failed:", err=True)
        for s, msg in failures:
            typer.echo(f"  {s}: {msg[:300]}", err=True)
        raise typer.Exit(1)


@app.command()
def crossref(
    year: str = typer.Option(None, "--year", help="Series, e.g. 1972."),
    all_: bool = typer.Option(False, "--all", help="Every series with flagged sheets."),
    sheet: str = typer.Option(None, "--sheet", help="Only this sheet id."),
    max_refs: int = typer.Option(4, "--max-refs", help="Passing counterparts to try per sheet."),
    publish: bool = typer.Option(True, "--publish/--no-publish", help="Republish improved series."),
) -> None:
    """Re-place flagged sheets by matching them to the same sheet in another edition that
    passed (sfzmaps.crossref); keep a result only if it scores better. No API calls."""
    import logging
    import shutil

    from sfzmaps import crossref as xr, manifest, pages, reading, runner, stitch
    from sfzmaps.sources import datasf

    if not (year or all_):
        raise typer.BadParameter("pass --year Y or --all")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ref = datasf.load_reference()
    allp = pages.discover()
    by_key = {(p.series, p.sheet_id): p for p in allp}
    numbers: dict[tuple[str, str], str | None] = {}
    passed: set[tuple[str, str]] = set()
    flagged: dict[str, list[str]] = {}
    for d in sorted(config.WORK_DIR.glob("*/*/page.json")):
        series, sid = d.parent.parent.name, d.parent.name
        info = reading.load_page(d)
        if info.kind != "map":
            continue
        numbers[(series, sid)] = info.sheet_number
    for series in sorted({s for s, _ in numbers}):
        for sid, sc in stitch.load_scores(series).items():
            st = manifest.status_of(series, sid, sc)
            if st != "needs_review":
                if (config.WORK_DIR / series / sid / "transform.json").exists():
                    passed.add((series, sid))
            elif not str(sc.reason or "").startswith(("skipped", "error")) \
                    and not inputs.review_path(series, sid).exists():
                flagged.setdefault(series, []).append(sid)
    todo = sorted(flagged) if all_ else [year]
    summary: list[str] = []

    def say(line: str) -> None:   # each sheet's outcome as soon as it's known
        summary.append(line)
        typer.echo(line)
    for series in todo:
        kept = 0
        for sid in flagged.get(series, []):
            if sheet and sid != sheet:
                continue
            d = config.WORK_DIR / series / sid
            old = stitch.load_scores(series).get(sid)
            cands = xr.candidates(series, numbers.get((series, sid)), passed, numbers)[:max_refs]
            best = None
            for rs, rid in cands:
                m = xr.match(d, config.WORK_DIR / rs / rid)
                if m and (best is None or m[1] > best[2]):
                    best = (rs, rid, m[1], m[0])
            if best is None:
                say(f"{series}/{sid} #{numbers.get((series, sid))}: no matching edition "
                               f"({len(cands)} tried)")
                continue
            rs, rid, n, H = best
            t = xr.composed_transform(d, config.WORK_DIR / rs / rid, H)
            if t is None:
                say(f"{series}/{sid}: match with {rs}/{rid} left too little overlap")
                continue
            saved = xr.backup(d)
            # The candidate is tried as the sheet's seed (the runner uses a seed over any
            # rough.json), and stays pinned if kept; otherwise the old seed comes back.
            seed_p = inputs.seed_path(series, sid)
            old_seed = seed_p.read_bytes() if seed_p.exists() else None
            runner._write_json(seed_p, {
                "transform": runner._transform_json(t, "crossref"), "scale_hint_ft_per_px": None,
                "crossref": {"series": rs, "sheet": rid, "inliers": n}})
            # refine + score only; the sheet is warped only if the result is kept
            new = runner.run_sheet(by_key[(series, sid)], ref, until="score")
            was = "unplaced" if old is None or not math.isfinite(old.holdout_p50_ft) else \
                f"{old.reason or 'pass'} {old.holdout_p50_ft:.1f} ft"
            now = f"{'pass' if new.passed else new.reason} {new.holdout_p50_ft:.1f} ft"
            if xr.better(old, new):
                shutil.rmtree(saved, ignore_errors=True)
                runner.run_sheet(by_key[(series, sid)], ref)   # warp (the rest is fresh)
                kept += 1
                say(f"{series}/{sid}: KEPT via {rs}/{rid} ({n} matches): {was} -> {now}; pinned as "
                    f"{seed_p.relative_to(config.PIPELINE_DIR)} (commit it)")
            else:
                xr.restore(d, saved)
                if old_seed is None:
                    seed_p.unlink(missing_ok=True)
                else:
                    seed_p.write_bytes(old_seed)
                say(f"{series}/{sid}: not better via {rs}/{rid} ({n} matches): "
                               f"{was} vs {now}")
        if kept and publish and not sheet:
            _publish(series)
            paper(year=series, all_=False, min_zoom=11, max_zoom=18, force=False)
    kept_n = sum(" KEPT " in x for x in summary)
    typer.echo(f"done: {kept_n} kept of {len(summary)} flagged sheets tried" if summary else "nothing flagged")


@app.command("eval")
def eval_(
    year: str = typer.Option(..., "--year", help="Series with an answer key: 1948 or 1960."),
) -> None:
    """Per-sheet score next to the distance from our transform to the owner's .points."""
    from sfzmaps import evaluate, pages

    if year not in ("1948", "1960"):
        raise typer.BadParameter("--year must be 1948 or 1960 (the series with answer keys)")
    rows = evaluate.evaluate_series(year, pages.discover())
    if not rows:
        typer.echo(f"no processed sheets for {year}; run `sfzmaps run --year {year}` first")
        raise typer.Exit(1)
    typer.echo(evaluate.format_eval_table(rows))


@app.command()
def bundle() -> None:
    """Bundle processed files into DATA_DIR/share/ for manual copying into Drive (no rclone needed)."""
    from sfzmaps import config as cfg, share

    dest = cfg.DATA_DIR / "share"
    zips = share.bundle(dest)
    typer.echo(f"bundle folder: {dest.resolve()}")
    for f in sorted([*zips, dest / "PROCESSED.json"]):
        typer.echo(f"  {f.name}  {f.stat().st_size:,} bytes")
    typer.echo("Copy these files into the Drive folder old-planning-maps/processed/")


@app.command()
def push() -> None:
    """Optional: bundle and upload to the Drive processed/ folder with rclone (needs rclone set up;
    otherwise use `sfzmaps bundle` and copy the files by hand)."""
    from sfzmaps import share

    share.push()
    typer.echo("pushed")


@app.command("corrections")
def corrections_cmd(
    issue: int = typer.Argument(..., help="The GitHub issue number the site's corrections tray opened."),
    apply: bool = typer.Option(False, "--apply", help="Write the corrections into inputs/ (overrides "
                               "and review cases). Without it, only check them and write scan crops."),
    file: Path = typer.Option(None, "--file", help="Read the corrections from this file (the tray's "
                              "download, or text pasted into the issue as an attachment) instead of the issue body."),
) -> None:
    """Import readers' corrections from a GitHub issue (districts/corrections.py). First run
    without --apply: check the crops in data/check/corrections/<issue>/ against the proposed codes;
    then --apply, build, and commit inputs/."""
    from sfzmaps.districts import check as chk
    from sfzmaps.districts import corrections as corr
    from sfzmaps.districts.read import load_parcels

    meta = ({"url": f"issue #{issue}", "body": file.read_text()} if file is not None else corr.fetch(issue))
    rows = corr.parse(meta["body"])
    if not rows:
        raise typer.BadParameter(f"issue #{issue} has no ```{corr.FENCE} block")
    parcels = load_parcels(every=True)    # a lot on an old map may since have been retired
    got = corr.check(rows, parcels)
    for p in got.problems:
        typer.echo(f"skipped: {p}", err=True)
    rows = corr.with_twins(got.ok)
    for r in rows:
        typer.echo(f"{r['series']:22} {r['blklot']:10} {r['shown'] or 'none':>8} -> {r['proposed']:8} {r['note']}")
    dest = config.DATA_DIR / "check" / "corrections" / str(issue)
    shots = corr.crops(rows, dest, parcels)
    typer.echo(f"{len(rows)} corrections from {meta['url']}; {len(shots)} scan crops in {dest}")
    if not apply:
        typer.echo("check the crops, then run again with --apply")
        return
    done = corr.write_overrides(rows, issue)
    n_cases = corr.write_cases(rows, issue, chk.centroids())
    typer.echo(f"overrides: {', '.join(f'{s} {n}' for s, n in done.items())}; review cases added: {n_cases}. "
               "Now build and commit inputs/.")


@app.command("answers")
def answers_cmd(
    check: bool = typer.Option(False, "--check", help="List live artifacts whose answers aren't "
                                                     "recorded (no sidecar, no baseline entry)."),
    baseline: bool = typer.Option(False, "--baseline", help="Record every artifact still without a "
                                                           "sidecar in pipeline/cache-baseline.json."),
) -> None:
    """Answer provenance (sfzmaps.answers): which artifacts know the answers they were made from.
    A build replays old artifacts from the cache at $0; --baseline records what's left."""
    from sfzmaps import answers, ship as ship_mod

    if baseline:
        n = answers.write_baseline(answers.all_artifacts())
        typer.echo(f"{answers.baseline_path()}: {n} artifact(s) accepted as they are (commit it)")
        return
    _, unknown = ship_mod.needed_answers()
    for p in unknown:
        typer.echo(str(p))
    typer.echo(f"{len(unknown)} live artifact(s) without recorded answers")
    if check and unknown:
        raise typer.Exit(1)


@app.command("pull-drive")
def pull_drive() -> None:
    """Older way to get data: the processed zips from the public Drive processed/ folder,
    extracted into data/. `sfzmaps pull` gets exactly this commit's cache instead."""
    from sfzmaps import share

    share.pull()
    typer.echo("pulled")


@app.command()
def pull(no_checkout: bool = typer.Option(False, "--no-checkout",
                                          help="Fetch into the caches but don't check data out.")) -> None:
    """This commit's cache from the Blob store (public, no token): the answer packs it records
    and the data its dvc.lock names. Then `sfzmaps build` finds nothing to do, at $0."""
    from sfzmaps import ship as ship_mod

    try:
        packs, objs = ship_mod.pull(dvc_checkout=not no_checkout)
    except ship_mod.ShipError as e:
        typer.echo(f"pull: {e}", err=True)
        raise typer.Exit(1)
    typer.echo(f"pulled: {packs} answer pack(s) applied, {objs} data object(s) fetched")


@app.command()
def ship(
    base: str = typer.Option("origin/main", "--base", help="What the branch merges into."),
    dry_run: bool = typer.Option(False, "--dry-run", "-n", help="Say what would upload; upload nothing."),
    yes: bool = typer.Option(False, "--yes", help="Ship even if it takes more than 500 requests."),
    repack: bool = typer.Option(False, "--repack", help="Also move small objects stored alone into "
                                "data packs (once, from the old one-object-per-request layout)."),
) -> None:
    """When a branch is ready to merge: upload the answers and data this commit needs that
    `--base` hasn't shipped, to the Blob store, and commit the new answer pack's record (push it
    with the branch). Small data objects travel in data packs, large ones alone. Needs
    site/.env.local (BLOB_READ_WRITE_TOKEN). Never calls the vision API."""
    from sfzmaps import ship as ship_mod

    try:
        r = ship_mod.ship(base, dry_run=dry_run, yes=yes, repack=repack)
    except ship_mod.ShipError as e:
        typer.echo(f"ship: {e}", err=True)
        raise typer.Exit(1)
    verb = "would upload" if dry_run else "uploaded"
    typer.echo(f"{verb} {r.objects_uploaded} of {r.objects_total} data object(s) "
               f"({r.bytes_uploaded / 1e9:.2f} GB) in {r.packs_new} new data pack(s) and "
               f"{r.singles_uploaded} single object(s), and {r.new_answers} new answer(s)"
               + (f" as pack {r.pack[:12]} (record committed; push the branch)" if r.pack else ""))
    typer.echo(f"{'would make' if dry_run else 'made'} about {r.requests} request(s) to the store")


@app.command()
def release(
    dry_run: bool = typer.Option(False, "--dry-run", "-n", help="Check and plan; publish, commit and push nothing."),
    no_pr: bool = typer.Option(False, "--no-pr", help="Commit the manifests on a release branch; don't push or open a PR."),
) -> None:
    """After a merge: check, export the GIS downloads, publish tiles and downloads to the Blob
    store, and open a PR with the updated manifests (merging it deploys). Needs site/.env.local
    (BLOB_READ_WRITE_TOKEN), or SFZMAPS_ENV_FILE, and `gh`. Never calls the vision API."""
    from sfzmaps import release as release_mod
    from sfzmaps import ship as ship_mod

    try:
        release_mod.release(dry_run=dry_run, no_pr=no_pr, d=release_mod.Deps(echo=typer.echo))
    except (release_mod.ReleaseError, ship_mod.ShipError) as e:
        typer.echo(f"release: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def edit(
    year: str = typer.Option(None, "--year", help="Only this series in the review queue."),
    sheet: str = typer.Option(None, "--sheet", help="Only this sheet id."),
    port: int = typer.Option(8765, "--port", help="Port on 127.0.0.1."),
    demo: bool = typer.Option(False, "--demo", help="Edit a generated, deliberately corrupted synthetic "
                                                    "sheet in a temporary work dir (no data needed)."),
) -> None:
    """Start the control-point editor (127.0.0.1 only)."""
    import tempfile

    from sfzmaps.editor import server

    if demo:
        from sfzmaps.editor import demo as demo_mod

        root = Path(tempfile.mkdtemp(prefix="sfzmaps-demo-"))
        d = demo_mod.build_demo(root)
        server.set_reference(d.ref)
        server.register_page(d.page)
        year, sheet = d.series, d.sheet_id
        typer.echo(f"demo sheet {d.series}/{d.sheet_id} in {root}")
    server.configure(year=year, sheet=sheet)
    typer.echo(f"editor at http://{server.HOST}:{port}/  (queue: /api/queue)")
    server.serve(port)


@app.command()
def review(
    year: str = typer.Option(..., "--year", help="Series, e.g. 1948."),
    port: int = typer.Option(8000, "--port"),
    no_open: bool = typer.Option(False, "--no-open", help="Do not open the browser."),
) -> None:
    """Serve OUT_DIR on 127.0.0.1 (with Range support) and open the series review page."""
    import webbrowser

    from sfzmaps import reviewpage
    from sfzmaps.districts import assemble

    try:
        assemble.review_tiles(year)     # the districts layer: made here, on demand, not by builds
        if reviewpage.is_stale(year):
            typer.echo(f"wrote {reviewpage.write(year)}")
    except RuntimeError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    srv = reviewpage.make_server(config.OUT_DIR, port)
    url = f"http://127.0.0.1:{srv.server_address[1]}/{year}/review.html"
    typer.echo(f"serving {config.OUT_DIR} at {url} (Ctrl-C to stop)")
    if not no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


@app.command()
def warp(
    series: list[str] = typer.Argument(None, help="Only these series (default: every series with placed sheets)."),
    jobs: int = typer.Option(WARP_WORKERS, "--jobs", "-j", help="Sheets fitted at once."),
    force: bool = typer.Option(False, "--force", help="Correct sheets again even when their inputs are unchanged."),
    system_tools: bool = typer.Option(False, "--system-tools", envvar=SYSTEM_TOOLS_ENV,
                                      help="Warp with tools that aren't from the pixi environment (not recommended)."),
) -> None:
    """Correct every placed sheet's placement and warp it, into data/warp/<series>/<sheet>/ (skips a sheet whose
    inputs haven't changed). Run inside `pixi shell` so gdalwarp is the pinned one. On the Mac's GPU the fits take a
    shared turn (`sfzmaps.gpu`): they wait while a text detector has the GPU."""
    import logging

    from sfzmaps import build as build_mod
    from sfzmaps import gpu
    from sfzmaps.districts.series import SERIES
    from sfzmaps.sheetwarp import run as sheetwarp
    from sfzmaps.sheetwarp.device import fit_device
    from sfzmaps.sheetwarp.sheet import placed_sheets

    unknown = [s for s in series or [] if s not in SERIES]
    if unknown:
        raise typer.BadParameter(f"unknown series {', '.join(unknown)}; known: {', '.join(SERIES)}")
    build_mod.require_toolchain(system_tools)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    failed = []
    with gpu.gpu_turn(False, fit_device()):
        for s in series or [s for s in SERIES if placed_sheets(s)]:
            try:
                sheetwarp.correct_series(s, jobs, force)
            except RuntimeError as e:
                typer.echo(f"error: {e}", err=True)
                failed.append(s)
    if failed:
        raise typer.Exit(1)


@app.command()
def stage(name: str = typer.Argument(..., help="A build stage, e.g. edition-1948, period-1980-1990, "
                                               "today, shared, warp-1948 (see `sfzmaps build --list`).")) -> None:
    """Run one build stage's commands, at $0 (what `sfzmaps build` and `dvc repro` run)."""
    from sfzmaps import build as build_mod

    if name not in build_mod.stages():
        raise typer.BadParameter(f"unknown stage {name!r}; stages: {', '.join(build_mod.stages())}")
    try:
        build_mod.run_stage(name)
    except build_mod.StageFailed as e:
        typer.echo(f"stage {name}: {e}", err=True)
        raise typer.Exit(PAID_READ_EXIT if e.paid_read else 1)


@app.command()
def build(
    targets: list[str] = typer.Argument(None, help="Only these stages (and what they depend on)."),
    jobs: int = typer.Option(4, "--jobs", "-j", help="Stages run at once."),
    dry_run: bool = typer.Option(False, "--dry-run", "-n", help="Say what would run; run nothing."),
    force: bool = typer.Option(False, "--force", help="Run the named stages even if up to date."),
    system_tools: bool = typer.Option(False, "--system-tools", help="Build with tools that aren't "
                                                                    "from the pixi environment (not recommended)."),
    write_dvc_yaml: bool = typer.Option(False, "--write-dvc-yaml", help="Regenerate pipeline/dvc.yaml."),
    list_: bool = typer.Option(False, "--list", help="List the stages."),
) -> None:
    """Rebuild what is stale (by DVC's content hashes), in parallel, never spending money."""
    import logging

    from sfzmaps import build as build_mod

    if write_dvc_yaml:
        build_mod.dvc_yaml_path().write_text(build_mod.dvc_yaml())
        typer.echo(f"wrote {build_mod.dvc_yaml_path()}")
        return
    if list_:
        for st in build_mod.stages().values():
            typer.echo(f"{st.name:24} {' '.join(c[0] + ' ' + c[-1] for c in build_mod.stage_commands(st.name))}")
        return
    if force and not targets:
        raise typer.BadParameter("--force needs the stages to run")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise typer.Exit(build_mod.build(targets or None, jobs, dry_run, force, system_tools))


@app.command()
def downloads(
    series: list[str] = typer.Option(None, "--series", "-s", help="Only this series (repeatable)."),
    system_tools: bool = typer.Option(False, "--system-tools", help="Use GDAL from outside the pixi "
                                                                    "environment (not recommended)."),
) -> None:
    """Write the GIS downloads (lot and district zips, citywide COG, sheet list) into
    data/downloads/ and its index.json; what is unchanged is left alone. $0, no API calls."""
    from sfzmaps import build as build_mod
    from sfzmaps import downloads as dl

    build_mod.require_toolchain(system_tools)
    try:
        index = dl.run(series or None, log=typer.echo)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--series")
    files = index["files"]
    typer.echo(f"{len(files)} files, {sum(f['bytes'] for f in files.values()):,} bytes; "
               f"{sum(len(v) for v in index['sheets'].values())} sheets listed; index {dl.DOWNLOADS_DIR / 'index.json'}")


@app.command("frame-labels")
def frame_labels(top: int = typer.Option(30, "--top", help="Stretches per sheet in its crop picture.")) -> None:
    """Rank the ink under every frame label's outline, the map polygons' and the removed blocks' (no GPU).  Writes
    data/frame/labels-qa/<series>/<sheet>.png from the top stretches and prints `series/sheet total-outline-ink
    top-stretch-ink`, highest first."""
    from sfzmaps.frame import data as fd
    from sfzmaps.frame import labels as fl

    rows = []
    for series, sheet in fd.labelled_sheets():
        lum = fd.load_luminance(fd.page_path(series, sheet))
        polys = fd.load_label(series, sheet) + fd.load_remove(series, sheet)
        st = fl.outline_stretches(lum, polys, series, sheet)
        if st:
            fl.qa_sheet(lum, polys, st[:top], fd.OUT / "labels-qa" / series / f"{sheet}.png")
        rows.append((sum(s.ink for s in st), st[0].ink if st else 0.0, series, sheet))
    for total, best, series, sheet in sorted(rows, reverse=True):
        typer.echo(f"{series}/{sheet} {total:.1f} {best:.1f}")


@app.command("frame")
def frame(
    device: str = typer.Option(None, "--device", help="cpu or mps (default: mps where available)."),
    dev: bool = typer.Option(False, "--dev", help="Score the training sheets, each cut by heads that did not train "
                                                  "on it; prints the table and draws the pictures."),
    test: bool = typer.Option(False, "--test", help="Score the test sheets (never trained on), cut by the final "
                                                    "heads; prints the table and draws the pictures."),
    predict_only: bool = typer.Option(False, "--predict-only", help="Decide every page with the saved model, then "
                                                                    "the pictures."),
) -> None:
    """The frame finder (issue #71), $0.  Every mode fits the model first when it is stale (new labels, new pages),
    except `--predict-only`, which refuses.  No flag: decide every map page with the model, draw the pictures.  The
    layout features and heads run on the device in an exclusive GPU turn (`sfzmaps.gpu`); the shape decisions run on
    cpu worker processes, after it.  A sheet labelled both for training and for testing is refused first."""
    import logging

    from sfzmaps import gpu
    from sfzmaps.frame import data as fd
    from sfzmaps.frame import look
    from sfzmaps.frame import run as fr
    from sfzmaps.solver.textnet.train import default_device

    if dev + test + predict_only > 1:
        raise typer.BadParameter("--dev, --test and --predict-only exclude each other")
    device = device or default_device()
    if device not in ("cpu", "mps"):
        raise typer.BadParameter(f"--device must be cpu or mps, not {device!r}")
    try:
        fd.check_split(fd.labelled_sheets(fd.LABELS), fd.test_sheets(fd.TEST_LABELS))
    except ValueError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    out = fd.OUT
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    shown, where = None, out

    def turn():
        return gpu.gpu_turn(True, device)

    try:
        if not (dev or test):
            fr.check_disk(out)
        stale = fr.model_stale(out)
        if stale is not None and predict_only:
            typer.echo(f"error: {stale}: fit the model first (`sfzmaps frame`)", err=True)
            raise typer.Exit(1)
        if stale is not None:
            typer.echo(f"fitting the model first: {stale}")
            fr.fit(device, out, turn=turn)
        if dev:
            shown, where = fr.format_split(fr.score_dev(out)), out / fr.DEV_DIR
        elif test:
            shown, where = fr.format_split(fr.score_test(out)), out / fr.TEST_DIR
        else:
            fr.predict_all(device, out, turn=turn)
    except (fr.DiskFull, fr.StaleFeatures) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1)
    if shown is not None:
        typer.echo(shown)
    look.series_mosaics(where)
    if dev or test:
        typer.echo(f"set mosaic: {look.set_mosaic(out, fr.DEV_DIR if dev else fr.TEST_DIR)}")
    else:
        look.closeups(out)


@app.command()
def doctor(
    renders: int = typer.Option(0, "--renders", help="Also re-render this many PDF pages per series "
                                                     "(into a temp folder) and compare them with "
                                                     "their recorded page_sha256."),
) -> None:
    """The system tools in use, where they come from, and (with --renders) whether they render
    pages byte for byte as the recorded ones (a different render means paid re-reads)."""
    from sfzmaps import toolchain

    ts = toolchain.tools()
    typer.echo(f"toolchain: {toolchain.toolchain_id()}")
    for t in ts:
        where = "pixi" if t.from_env else ("MISSING" if not t.path else "system")
        typer.echo(f"  {t.name:15} {t.version or '':10} {where:7} {t.path or ''}")
    for k, v in toolchain.python_libraries().items():
        typer.echo(f"  {k:26} {v}  (bundled in the Python wheel)")
    bad = toolchain.not_from_env(ts)
    if bad:
        typer.echo(f"{len(bad)} tool(s) not from the pixi environment: run `pixi run doctor`, or "
                   f"this inside `pixi shell` (see pipeline/README.md, Toolchain)")
    if renders:
        n, differ = toolchain.check_renders(renders)
        typer.echo(f"renders: {n} pages checked, {len(differ)} differ"
                   + (f": {', '.join(differ[:10])}" if differ else ""))
        if differ:
            typer.echo("these pages would be re-read (and billed) by labels/classify; don't switch "
                       "toolchains until that's understood", err=True)
            raise typer.Exit(1)
    if bad:
        raise typer.Exit(1)


@place_app.command("measure")
def place_measure(
    series: str = typer.Argument(..., help="The series, e.g. 2000-digital-zoning."),
    sheets: list[str] = typer.Argument(None, help="Only these sheets (default: every sheet with today's placement "
                                                  "and a frame cut, less the duplicate scans)."),
    against: str = typer.Option("today", "--against", help="The placement measured: today (data/warp: after the "
                                                           "warp) or before-warp (data/work: without the warp's "
                                                           "correction)."),
) -> None:
    """Measure a placement of each sheet on its frame cut.  The score: block-boundary offsets in ft by cuts across
    today's streets, with the share of block-number reads inside their own block; and the debugging aids (fit to
    print, print to lines, M2 bending of straight print), each with a tile-bootstrap interval.  Into
    data/place/baseline/<series>/<sheet>.json (before-warp: data/place/baseline-before-warp/), with the cuts' station
    table beside it and the offsets picture in data/place/look/<series>/.  $0: no API calls."""
    import logging

    from sfzmaps.place import inputs, measures

    if against not in measures.AGAINST:
        raise typer.BadParameter(f"no placement {against!r}: one of {', '.join(measures.AGAINST)}",
                                 param_hint="--against")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for s in sheets or []:
        try:
            inputs.require_sheet(series, s)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="SHEETS") from e
    known = inputs.sheets(series)
    if not known:
        raise typer.BadParameter(f"no sheet of {series} has today's placement under {config.DATA_DIR / 'warp'} and a "
                                 f"frame cut under {config.DATA_DIR / 'frame'}", param_hint="SERIES")
    unknown = [s for s in sheets or [] if s not in known]
    if unknown:
        raise typer.BadParameter(f"no placement or frame cut of {', '.join(unknown)} in {series}", param_hint="SHEETS")
    for s in sheets or known:
        path, out = measures.write_baseline(series, s, against)
        b, r = out["boundaries"], out["reads_in_blocks"]
        off = b["offset_ft"]
        typer.echo(f"{s} ({against}): block-boundary offsets median {off['median']} / p90 {off['p90']} / worst "
                   f"{off['max']} ft over {b['states']['measured']} measured sides (measured share "
                   f"{b['measured_share']} of the observed; {b['states']['not printed']} not printed, "
                   f"{b['states']['not observed']} not observed); reads in their block {r['share']} of "
                   f"{r['reads']} -> {path}")


@place_app.command("compare")
def place_compare(
    series: str = typer.Argument(..., help="The series, e.g. 2000-digital-zoning."),
    ref: str = typer.Option("today", "--ref", help="The reference placement (today or before-warp)."),
    cand: str = typer.Option("before-warp", "--cand", help="The candidate placement (today or before-warp)."),
) -> None:
    """Compare two placements' block-boundary offsets per sheet (`measures.compare_cuts`, on the units measured
    under the reference; a unit not measured under the candidate counts as beyond the worst), from the station
    tables `sfzmaps place measure` wrote, into data/place/baseline-compare/<series>/<sheet>.json.  $0."""
    import pandas as pd

    from sfzmaps.place import inputs, measures

    for k, v in (("--ref", ref), ("--cand", cand)):
        if v not in measures.AGAINST:
            raise typer.BadParameter(f"no placement {v!r}: one of {', '.join(measures.AGAINST)}", param_hint=k)
    folder = config.DATA_DIR / "place" / "baseline-compare" / series
    folder.mkdir(parents=True, exist_ok=True)
    for s in inputs.sheets(series):
        paths = [measures.stations_path(series, s, a) for a in (ref, cand)]
        if not all(p.exists() for p in paths):
            typer.echo(f"{s}: no station table for both placements: run `sfzmaps place measure {series} {s} "
                       f"--against` {ref} and {cand}", err=True)
            continue
        out = measures.compare_cuts(*(measures.units(pd.read_parquet(p)) for p in paths), measures.TILE_FT)
        out = {"series": series, "sheet": s, "ref": ref, "cand": cand, **out}
        (folder / f"{s}.json").write_text(json.dumps(out, indent=1, allow_nan=False))
        d = out["paired_diff_ft"]
        typer.echo(f"{s}: {cand} against {ref}: median {out['median_ft']} ft (in dropouts: "
                   f"{out['median_in_dropouts']}), dropouts {out['dropouts']} of {out['units']}, paired difference "
                   f"{d['median']} ft {d['median_interval']}")


@place_app.command("marks-check")
def place_marks_check(
    series: str = typer.Argument(..., help="The series, e.g. 2000-digital-zoning."),
) -> None:
    """The eye check of the score: per crossing marked by eye in inputs/<series>/crossing_marks.csv, the measure's
    printed crossing (where the two streets' measured printed middles meet) against each mark, and marker against
    marker (median and p90, px and ft), into data/place/marks/<series>/marks_check.json.  $0: no API calls."""
    from sfzmaps.place import measures

    out = measures.marks_check(series)
    mv, mm = out["measure_vs_marks"], out["marker_vs_marker"]
    good = out.get("good_only")
    if good:
        typer.echo(f"good-only ({good['crossings']} crossings): measure vs marks median "
                   f"{good['measure_vs_marks']['median_px']} / p90 {good['measure_vs_marks']['p90_px']} px; "
                   f"marker vs marker median {good['marker_vs_marker']['median_px']} / p90 "
                   f"{good['marker_vs_marker']['p90_px']} px")
    typer.echo(f"{out['crossings']} crossings marked, {out['measured']} measured; measure vs marks median "
               f"{mv['median_px']} / p90 {mv['p90_px']} px ({mv['median_ft']} / {mv['p90_ft']} ft, n {mv['n']}); "
               f"marker vs marker median {mm['median_px']} / p90 {mm['p90_px']} px ({mm['median_ft']} / "
               f"{mm['p90_ft']} ft, n {mm['n']}) -> {measures.marks_dir(series) / 'marks_check.json'}")


@place_app.command("start")
def place_start(
    series: str = typer.Argument(..., help="The series, e.g. 2000-digital-zoning."),
    sheets: list[str] = typer.Argument(..., help="The sheets to start."),
    workers: int = typer.Option(8, "--workers", help="Candidates searched side by side (one thread each)."),
) -> None:
    """The start of each sheet (issue #69, Task 3): its scale, rotation and shift on today's city from its raw reads
    and printed lines alone (`place.start.find_starts`).  Into data/place/<series>/<sheet>/start.json: every start,
    and for the best one its distance from today's placement (after the warp) at today's block faces, THE SCORE
    under it (block-boundary offsets in ft, before any warp), that score against today's on today's measured units,
    and the block reads inside their own block; with start.png (today's block faces through today's placement and
    through the start).  $0: no API calls."""
    import logging
    import time

    import numpy as np

    from sfzmaps.place import inputs, look, measures, start

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for s in sheets:
        try:
            inputs.require_sheet(series, s)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="SHEETS") from e

    def plain(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))

    for s in sheets:
        t0 = time.time()
        starts = start.find_starts(series, s, workers=workers)
        seconds = round(time.time() - t0, 1)
        out_dir = config.DATA_DIR / "place" / series / s
        out_dir.mkdir(parents=True, exist_ok=True)
        logging.getLogger(__name__).info("%s: starts found in %.1f s", s, seconds)   # timings to the log only
        doc = {"series": series, "sheet": s,
               "starts": [{"status": st.status,
                           "similarity": st.similarity.as_dict() if st.similarity is not None else None,
                           "log_post": st.log_post,
                           "cov_log_scale_rotation_shift_xy": st.cov, "info": st.info} for st in starts]}
        best = starts[0]
        if best.status == "ok":
            today = measures.today(series, s)
            for st, d in zip(starts, doc["starts"]):
                if st.status == "ok":
                    d["distance_to_today_ft"] = measures.distance_ft(st.similarity, today, series, s)
            cuts_today = measures.street_cuts(series, s, today)
            cuts_start = measures.street_cuts(series, s, best.similarity)
            doc["best"] = {
                "distance_to_today_ft (today: data/warp, after the warp; at today's block faces on kept paper)":
                    doc["starts"][0]["distance_to_today_ft"],
                "score_of_start (THE SCORE: block-boundary offsets in ft under the start, no warp)":
                    measures.summarise_cuts(cuts_start, measures.TILE_FT),
                "score_of_today_for_reference (today after the warp)":
                    measures.summarise_cuts(cuts_today, measures.TILE_FT),
                "score_start_vs_today (compare_cuts: on today's measured units, a unit the start loses counts as "
                "worst)": measures.compare_cuts(cuts_today, cuts_start, measures.TILE_FT),
                "reads_in_blocks_of_start": measures.reads_in_blocks(series, s, best.similarity),
                "reads_in_blocks_of_today_for_reference": measures.reads_in_blocks(series, s, today)}
            look.overlay(series, s, {"today": today, "start": best.similarity}, out_dir / "start.png")
        (out_dir / "start.json").write_text(json.dumps(doc, indent=1, default=plain))
        if best.status != "ok":
            typer.echo(f"{s}: {best.status} ({seconds} s) -> {out_dir / 'start.json'}")
            continue
        dist = doc["starts"][0]["distance_to_today_ft"]
        sim = best.similarity
        typer.echo(f"{s}: start {sim.scale_ft_per_px:.4f} ft/px, {np.degrees(sim.rotation_rad):.3f} deg; distance to "
                   f"today median {dist['median']} / p90 {dist['p90']} / max {dist['max']} ft ({seconds} s) -> "
                   f"{out_dir}")


@place_app.command("fine")
def place_fine(
    series: str = typer.Argument(..., help="The series, e.g. 2000-digital-zoning."),
    sheets: list[str] = typer.Argument(..., help="The sheets to fit (each needs its start: `sfzmaps place start`)."),
    thin_half_width: float = typer.Option(None, "--thin-half-width",
                                          help="Fix the thin-ink cut (the block lines' half width, px) instead of "
                                               "measuring it; the fit goes to fine-thin<px>/ (an ablation)."),
) -> None:
    """Today's line fit from the start (issue #69, Task 4): the sheet warp's own probabilistic correction run from
    the sheet's saved start (data/place/<series>/<sheet>/start.json), with no control points and nothing from the
    old corner-matching pipeline, on the GPU when there is one (an exclusive turn).  Into
    data/place/<series>/<sheet>/fine/ (correction.npz, placement.json).  $0: no API calls."""
    import logging
    import time

    from sfzmaps.place import finefit, inputs

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for s in sheets:
        try:
            inputs.require_sheet(series, s)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="SHEETS") from e
    for s in sheets:
        try:
            start = finefit.load_start(series, s)
        except (FileNotFoundError, ValueError) as e:
            typer.echo(f"{s}: {e}", err=True)
            continue
        t0 = time.time()
        finefit.fine_from_start(series, s, start, thin_half_width)
        typer.echo(f"{s}: fine fit from the start in {time.time() - t0:.0f} s -> "
                   f"{finefit.fine_dir(series, s, thin_half_width)}")


@place_app.command("warped")
def place_warped(
    series: str = typer.Argument(..., help="The series, e.g. 2000-digital-zoning."),
    sheets: list[str] = typer.Argument(..., help="The sheets to picture."),
    placement: str = typer.Option("fine", "--placement",
                                  help="Which placement warps the scan: fine (the start, then the warp's line fit: "
                                       "`sfzmaps place fine`), start (`sfzmaps place start`), today (data/warp) or "
                                       "before-warp (data/work)."),
) -> None:
    """The picture a placement is checked by: the sheet's scan WARPED onto today's map (north up), with today's
    block lines drawn thin in red on top, untouched.  Into data/place/<series>/<sheet>/warped_<placement>.png and
    ..._whole.jpg (reduced).  $0: no API calls."""
    from sfzmaps.place import finefit, inputs, look, measures

    names = ("fine", "start", "today", "before-warp")
    if placement not in names:
        raise typer.BadParameter(f"one of {', '.join(names)}", param_hint="--placement")
    for s in sheets:
        try:
            inputs.require_sheet(series, s)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="SHEETS") from e
    for s in sheets:
        try:
            if placement == "fine":
                p = finefit.load_fine(series, s)
            elif placement == "start":
                p = finefit.load_start(series, s)
            else:
                p = measures.placement(series, s, placement)
        except (FileNotFoundError, ValueError) as e:
            typer.echo(f"{s}: {e}", err=True)
            continue
        full, whole = look.warped_scan(series, s, p, finefit.place_dir(series, s) / f"warped_{placement}.png")
        typer.echo(f"{s}: {full} and {whole}")


@place_app.command("report")
def place_report(
    series: str = typer.Argument(..., help="The series, e.g. 2000-digital-zoning."),
    sheets: list[str] = typer.Argument(None, help="Only these sheets (default: every sheet with a start or a fine "
                                                  "fit under data/place/<series>/)."),
    workers: int = typer.Option(1, "--workers", help="Sheets scored side by side (one process each; set "
                                                     "OMP_NUM_THREADS=1)."),
) -> None:
    """Every placement of each sheet scored the same way (issue #69, Task 4): today (after the warp), today before
    the warp, the start and start + fine, each with its block-boundary offsets in ft, the same against today's on
    today's measured block sides, the labels inside their own block, the distance from today's placement and the
    bending of straight print.  Into data/place/<series>/report.md and report.json, with the overlay and offsets
    pictures in data/place/<series>/report/.  $0: no API calls."""
    import logging

    from sfzmaps.place import finefit, inputs, report

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for s in sheets or []:
        try:
            inputs.require_sheet(series, s)
        except ValueError as e:
            raise typer.BadParameter(str(e), param_hint="SHEETS") from e
    known = inputs.sheets(series)
    chosen = sheets or [s for s in known if (finefit.place_dir(series, s) / "start.json").exists()
                        or (finefit.fine_dir(series, s) / "placement.json").exists()]
    unknown = [s for s in chosen if s not in known]
    if unknown:
        raise typer.BadParameter(f"no placement or frame cut of {', '.join(unknown)} in {series}", param_hint="SHEETS")
    if not chosen:
        raise typer.BadParameter(f"no sheet of {series} has a start or a fine fit under "
                                 f"{config.DATA_DIR / 'place' / series}", param_hint="SERIES")
    path = report.report(series, chosen, workers=workers)
    typer.echo(f"{len(chosen)} sheets -> {path}")


@place_app.command("m0")
def place_m0(
    series: str = typer.Argument(..., help="The series, e.g. 2000-digital-zoning."),
    workers: int = typer.Option(1, "--workers", help="Sheets measured side by side (one process each; set "
                                                     "OMP_NUM_THREADS=1)."),
) -> None:
    """M0: the measurements the placement model draws on (ink noise and its correlation length, line width, today's
    correction spectrum, read misses, unprinted shares, ...), each with its source, into data/place/m0/<series>.json
    with report.md, tables and pictures in data/place/m0/<series>/.  $0: no API calls."""
    import logging

    from sfzmaps.place import inputs, m0

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not inputs.sheets(series):
        raise typer.BadParameter(f"no sheet of {series} has today's placement under {config.DATA_DIR / 'warp'} and a "
                                 f"frame cut under {config.DATA_DIR / 'frame'}", param_hint="SERIES")
    out = m0.m0(series, workers=workers)
    typer.echo(f"line spread {out['line_spread_px']['value']} px, ink noise correlation length "
               f"{out['ink_noise_corr_len_ft']['value']} ft -> {m0.m0_dir(series)}")


@solver_app.command("fetch-table")
def solver_fetch_table() -> None:
    """Download the April 2000 zoning table from DataSF into inputs/zoning-2000/, with its PROVENANCE.md."""
    from sfzmaps.solver import table
    info = table.fetch_table()
    typer.echo(f"{info['rows']} rows, sha256 {info['sha256']}")


@solver_app.command("page")
def solver_page() -> None:
    """Merge the warped 2000 sheets into one page on the solver's grid: data/solver/page/ink.png, sheets.png and
    frames.json."""
    import logging

    from sfzmaps.solver import page
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = page.build_page()
    typer.echo(f"{s['sheets']} sheets laid: {s['ink_px']:,} ink px, {s['covered_px']:,} px covered, {s['seconds']} s")


@solver_app.command("lots")
def solver_lots() -> None:
    """Paint the April 2000 lots on the solver's grid: data/solver/lots/lots.npz and table.parquet."""
    from sfzmaps.solver import lots
    s = lots.build_lots()
    typer.echo(f"{s['lots']:,} lots, {s['scored']:,} scored, {s['pairs']:,} neighbour pairs, median centroid of the "
               f"scored lots ({s['median_x']:.3f}, {s['median_y']:.3f}), {s['seconds']} s")


@solver_app.command("prints")
def solver_prints() -> None:
    """Find every printed zoning code on the 2000 sheets with its saved reads (no model is asked):
    data/solver/prints/prints.parquet, terra_boxes.json and summary.json."""
    from sfzmaps.solver import prints
    s = prints.build_prints()
    kinds = s["by_kind"]
    typer.echo(f"{s['prints']:,} prints: Terra and Sol {kinds['0']}, Terra only {kinds['1']}, Sol only {kinds['2']}, "
               f"turned pass only {kinds['3']}; {s['seconds']} s")
    for read, c in s["saved_answers"].items():
        typer.echo(f"  {read}: {c['found']:,} of {c['asked']:,} keys found ({c['missing']:,} missing); "
                   f"{c['unused']:,} of {c['saved']:,} saved answers asked by no print")


@solver_app.command("labels")
def solver_labels() -> None:
    """Fit what the solver knows about the printed labels (no model is asked): data/solver/labels/readings_<q>.npz,
    trust.json, streetside_<q>.npz, lotsize.npz and strokes.npz.  On a series other than 2000, from the 2000 map's
    models (`transfer`)."""
    from sfzmaps.solver import labels_stage, paths
    if not paths.is_2000():
        from sfzmaps.solver import transfer
        typer.echo(json.dumps(transfer.build_labels(), indent=1))
        return
    s = labels_stage.build_labels()
    t, side, size, ink = s["trust"], s["streetside"], s["lotsize"], s["strokes"]
    typer.echo(f"trust: {t['readings']:,} readings of {t['prints']:,} prints, {t['names']} names; held-out log loss "
               + ", ".join(f"{q} {v['held_out_log_loss']:.4f}" for q, v in t["quarters"].items()))
    typer.echo(f"street sides: {side['on_street']:,} prints on street ground ({side['by_freeway']} by a freeway), "
               f"{side['with_side_b']:,} with a lot across; side A / B right on ordinary streets: "
               + ", ".join(f"{q} {r['rA_st']:.3f} / {r['rB_st']:.3f}" for q, r in side["rates"].items()))
    typer.echo(f"lot size: {size['codes']} codes; codes with no training lots: "
               + ", ".join(f"{q} {n}" for q, n in size["codes_without_lots"].items()))
    typer.echo(f"strokes: {ink['strokes']:,} ({ink['spurs']:,} spurs), {ink['nodes']:,} nodes, {ink['miles']:,} miles")
    typer.echo("seconds: " + ", ".join(f"{k} {v}" for k, v in s["seconds"].items()))


_DEVICE_OPTION = typer.Option(None, "--device", help="cpu or mps (default: mps where available, else cpu).")


def _check_device(device: str | None) -> None:
    if device not in (None, "cpu", "mps"):
        raise typer.BadParameter("cpu or mps", param_hint="--device")


@solver_app.command("text")
def solver_text(device: str = _DEVICE_OPTION) -> None:
    """Train the text detector on every sheet Terra read of the training maps (the validation area included) and
    score every 2000 sheet's page with it: data/solver/text/model.pt and chance/<sheet>.png."""
    import logging

    from sfzmaps.solver.textnet import stage
    _check_device(device)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = stage.build_text(device=device)
    typer.echo(f"{s['iterations']:,} steps on {s['device']} over {s['trained_on']} sheets; {s['scored']} 2000 sheets "
               "scored")
    typer.echo("seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in s["seconds"].items()))


def _scores_line(s: dict) -> str:
    """One line of a detector's scores (`scores.score_sheets`' "all", or one map's)."""
    def pc(v, digits=1):
        return "-" if v is None else f"{v:.{digits}%}"

    words = "; ".join(f"{k} {v['found']:,}/{v['of']:,}" for k, v in s["words"].items())
    auc = "-" if s["auc"] is None else f"{s['auc']:.4f}"
    return (f"AUC {auc}, words found {pc(s['words_found'])} ({words}), text ink found {pc(s['text_ink_found'])}, "
            f"ink outside boxes called text {pc(s['ink_outside_boxes_called_text'], 2)}, long-line ink called text "
            f"{pc(s['long_lines']['called_text'], 2)} (of {s['long_lines']['ink_px']:,} px)")


@solver_app.command("text-scores")
def solver_text_scores(device: str = _DEVICE_OPTION) -> None:
    """Score the text detector (data/solver/text/model.pt) on the test drawings, every px of every sheet Terra read
    of them: data/solver/text-scores/scores.json."""
    import logging

    from sfzmaps.solver.textnet import score_stage
    _check_device(device)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = score_stage.build_scores(device)
    for name, v in [*s["scores"]["series"].items(), ("all", s["scores"]["all"])]:
        typer.echo(f"{name}: {_scores_line(v)}")
    typer.echo("seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in s["seconds"].items()))


@solver_app.command("text-reader")
def solver_text_reader(device: str = _DEVICE_OPTION) -> None:
    """Train the code reader's four text detectors, each with a quarter of the city and the answered blocks held out
    on every training map, and give every 2000 sheet's px the chance of text, the kind and the reading direction of
    the detector that never saw its quarter: data/solver/text-reader/."""
    import logging

    from sfzmaps.solver.textnet import reader_stage
    _check_device(device)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = reader_stage.build_reader_text(device=device)
    r = s["radius"]
    typer.echo(f"4 x {s['iterations']:,} steps on {s['device']} over {s['trained_on']} sheets; {s['scored']} 2000 "
               f"sheets scored; {s['blocks']} answered blocks held out")
    typer.echo(f"unknown radius {r['px']} px: {r['longest']['text']} ({r['longest']['series']} "
               f"{r['longest']['sheet']}, {r['longest']['length_px']} px), of {r['words']:,} code words "
               f"({r['left_out']:,} in answered blocks left out)")
    for name, v in s["scores"]["quarters"].items():
        words = "; ".join(f"{k} {w['found']:,}/{w['of']:,}" for k, w in v["words"].items())
        found = "-" if v["words_found"] is None else f"{v['words_found']:.1%}"
        typer.echo(f"{name} on its own quarter: words found {found} ({words})")
    typer.echo("seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in s["seconds"].items()))


@solver_app.command("text-trial")
def solver_text_trial(
    settings: list[str] = typer.Option(None, "--set", help="One setting of a recipe, name=value (repeatable): "
                                                          "together, one recipe over the old recipe (the quarter "
                                                          "models')."),
    recipes: list[str] = typer.Option(None, "--recipe",
                                      help="A whole recipe, its settings apart by spaces (\"half_size=True "
                                           "ink_only=ink\"; \"default\" for the old "
                                           "recipe, \"stage\" first to start from the stage's: \"stage "
                                           "iterations=2000\"); repeat for several, tried in turn on sheets "
                                           "read once."),
    seed: int = typer.Option(0, "--seed", min=0, help="The seed (its folder gets -seed=N when not 0)."),
    reuse: bool = typer.Option(False, "--reuse", help="Score the model already in each recipe's folder; train "
                                                      "nothing."),
    train_series: str = typer.Option(None, "--train-series",
                                     help="Train on these training maps only (comma-separated; default all six); "
                                          "the folder gets -train=<maps>."),
    test_series: str = typer.Option(None, "--test-series",
                                    help="Also score every px of these test drawings (comma-separated): "
                                         "test_scores.json."),
    device: str = _DEVICE_OPTION,
) -> None:
    """Try recipes for the text detector: each trained with the validation area held out on every training map and
    scored there, into data/solver/experiments/text-<recipe>/ (model.pt, recipe.json, scores.json, minutes.json).
    With neither --set nor --recipe, the old recipe (the quarter models'; `stage` as a --recipe's first word starts from
    the stage's)."""
    import logging

    from sfzmaps.solver.textnet import trial
    _check_device(device)

    def names(text: str | None) -> list[str] | None:
        return None if text is None else [s.strip() for s in text.split(",") if s.strip()]

    try:
        maps = trial.training_maps(names(train_series))
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--train-series")
    try:
        tests = trial.test_maps(names(test_series))
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--test-series")
    try:
        asked = ([trial.parse_recipe(settings)] if settings else []) + [trial.parse_recipe(r) for r in recipes or []]
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="--set / --recipe")
    asked = asked or [trial.parse_recipe([])]
    folders = [trial.folder(r, seed, maps) for r in asked]
    twice = sorted({f.name for f in folders if folders.count(f) > 1})
    if twice:
        raise typer.BadParameter(f"two of the recipes are one ({', '.join(twice)}; prefetch aside): they would write "
                                 "one folder", param_hint="--set / --recipe")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for r in trial.run_trials(asked, device, seed, reuse, maps, tests):
        typer.echo(f"{r['name']}: {_scores_line(r['scores']['all'])}")
        for name, v in (r["test_scores"] or {"series": {}})["series"].items():
            typer.echo(f"  test {name}: {_scores_line(v)}")
        typer.echo("  minutes: " + ", ".join(f"{k} {v:.1f}" for k, v in r["minutes"].items())
                   + f"; written to {r['folder']}")


def _in_one_thread(argv: list[str]) -> None:
    """Unless this process is pinned to one thread for the maths libraries (`sfzmaps.solver.threads`), run
    `sfzmaps <argv>` again in a process that is, and exit with its status: the libraries read their thread count
    only as they load, and the walls', the placement's and the report's numbers must not depend on how many cores
    the machine has."""
    from sfzmaps.solver import threads
    if not threads.pinned():
        raise typer.Exit(threads.run_pinned(argv))


@solver_app.command("boxes")
def solver_boxes(workers: int = typer.Option(4, "--workers", help="Sheets grouped at once, one thread each.")) -> None:
    """Word boxes on every 2000 sheet, grouped from the held-out detectors' chance (no outside input): each quarter's
    level chosen on the other three, boxes with their trimmed extent, kind probabilities and map place:
    data/solver/boxes/."""
    import logging

    from sfzmaps.solver import wordboxes
    _in_one_thread(["solver", "boxes", "--workers", str(workers)])
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = wordboxes.build_boxes(workers=workers)
    typer.echo(f"{s['boxes']:,} boxes kept; seconds {s['seconds']}")
    for q, v in s["quarters"].items():
        typer.echo(f"{q}: level {v['level']}, {v['words']:,} code words, found {v['recall']:.1%}, "
                   f"axis within 10 degrees {v['axis_within_10']:.1%}")
    typer.echo(f"answered labels: {s['answered']}")


@solver_app.command("text-crops")
def solver_text_crops(workers: int = typer.Option(4, "--workers", help="Sheets cropped at once, one thread each.")
                      ) -> None:
    """The text reader's inputs: crops at Terra's words and non-text windows on the 2000 drawing's three scans, each
    with the quarters and answered blocks it touches; the answered labels' crops; the template reader's font and
    prior; each quarter's synthetic code crops: data/solver/text-crops/."""
    import logging

    from sfzmaps.solver.textread import inputs
    _in_one_thread(["solver", "text-crops", "--workers", str(workers)])
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = inputs.build_inputs(workers=workers)
    typer.echo(f"{s['crops']['crops']:,} crops ({s['crops']['by_kind']}); {s['crops']['answered']} answered labels, "
               f"{s['crops']['answered_with_terra_box']} with Terra's box")
    typer.echo(f"template reader: {s['template']['training_labels']} training labels, {s['template']['forms']} forms "
               f"over {s['template']['codes']} codes; training crops per quarter {s['training_crops']}")
    typer.echo("seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in s["seconds"].items()))


@solver_app.command("text-train")
def solver_text_train(device: str = _DEVICE_OPTION) -> None:
    """Train the text reader: for each quarter a CTC reader and a 0/180 classifier that never saw that quarter or an
    answered block (each in its own GPU turn): data/solver/text-train/."""
    import logging

    from sfzmaps.solver.textread import train
    _check_device(device)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = train.build_train(device=device)
    for name, h in s["held"].items():
        typer.echo(f"{name}: {h['real_crops']:,} real + {h['synthetic_crops']:,} synthetic crops; monitor CER "
                   f"{h['monitor_cer_last']}")
    typer.echo(f"on {s['device']} in {s['seconds']:.0f} s")


@solver_app.command("text-read")
def solver_text_read(workers: int = typer.Option(4, "--workers", help="Processes reading, one thread each.")) -> None:
    """Read every word box (solver-boxes) with the text reader of its quarter, both ways along its axis, and measure
    on the owner's answers at Terra's boxes and at ours: data/solver/text-read/."""
    import logging

    from sfzmaps.solver.textread import read
    _in_one_thread(["solver", "text-read", "--workers", str(workers)])
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = read.build_read(workers=workers)
    t, o = s["terra_boxes"]["all"], s["our_boxes"]["all"]
    typer.echo(f"Terra's boxes, closed top-1: Terra's direction {t['terra_direction'].get('closed_top1')}, axis only "
               f"{t['axis_only'].get('closed_top1')} (n {t['axis_only']['n']})")
    typer.echo(f"our boxes: {o['box_found']} found, {o['box_missed']} missed; closed top-1 on found "
               f"{o['found'].get('closed_top1')}, every label {o['every_label_closed_top1']}")
    typer.echo(f"seconds {s['seconds']}")


@solver_app.command("walls")
def solver_walls(
    workers: int = typer.Option(None, "--workers", help="Processes for the closing paths (default half the CPUs)."),
    candidates: str = typer.Option(None, "--candidates",
                                   help="Fit with these candidate features (comma-separated, walls.CANDIDATES; 'none' "
                                        "for none) as an experiment, into data/solver/experiments/walls-<names>/ "
                                        "(for `solve RUN --walls`), never over the stage's walls."),
    evaluate: list[str] = typer.Option(None, "--evaluate",
                                       help="Only score a configuration (comma-separated candidates; 'none' for the "
                                            "default set) and print its held-out log loss; repeat for several, all "
                                            "fitted on inputs read once. Writes nothing."),
    chance: str = typer.Option(None, "--chance",
                               help="The text chance the candidates read: 'all-sheets' (the default, the stage's: "
                                    "solver-text's detector) or 'held-out' (solver-text-reader's four held-out "
                                    "detectors). A fit on 'held-out' is an experiment, into "
                                    "data/solver/experiments/walls-<names>-held-out/."),
) -> None:
    """Fit the wall odds, held out by quarter, from the raw page's strokes: the stage's walls, with
    walls.DEFAULT_CANDIDATES (data/solver/walls/walls_<q>.npz and evaluation.json), or with --candidates or
    --chance held-out an experiment's."""
    import logging

    from sfzmaps.solver import textgrid, walls
    textgrid.check_source(chance)
    _in_one_thread(["solver", "walls", *(["--workers", str(workers)] if workers is not None else []),
                    *(["--candidates", candidates] if candidates is not None else []),
                    *[a for c in evaluate or [] for a in ("--evaluate", c)],
                    *(["--chance", chance] if chance is not None else [])])
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    def names(text: str) -> list[str]:
        return [c.strip() for c in text.split(",") if c.strip() and c.strip() != "none"]

    from sfzmaps.solver import paths
    if not paths.is_2000():                     # another series: the 2000 map's weights on its own features
        from sfzmaps.solver import transfer
        typer.echo(json.dumps(transfer.build_walls(workers or 2), indent=1))
        return
    if evaluate:
        results = walls.evaluate_candidates([names(c) for c in evaluate], workers, chance)
    else:
        results = [walls.build_walls(workers, None if candidates is None else names(candidates), chance)]
    for s in results:
        typer.echo(f"{', '.join(s['candidates']) or 'no candidates'}: {s['pairs']:,} pairs, {s['features']} "
                   "features; held-out log loss "
                   + ", ".join(f"{q} {v['held_out_log_loss']:.4f} ({v['held_out_pairs']:,} pairs)"
                               for q, v in s["quarters"].items())
                   + (f"; {s['seconds']} s" if "seconds" in s else "")
                   + (f"; written to {s['folder']}" if "folder" in s else ""))


_WALLS_OPTION = typer.Option(None, "--walls", help="The folder of walls_<q>.npz (default data/solver/walls).")
_COMPOUND_FUSION_OPTION = typer.Option(
    True, "--compound-fusion/--no-compound-fusion",
    help="The compound fusion move in the search (search.compound_fusion_moves; on by default; 'final' needs it on).")


def _not_the_stage_run(run: str) -> None:
    from sfzmaps.solver import runs
    if run == runs.FINAL_RUN:
        raise typer.BadParameter(f"{runs.FINAL_RUN!r} is the solver-solve stage's run, made only by "
                                 f"`sfzmaps solver solve {runs.FINAL_RUN}`", param_hint="RUN")


@solver_app.command("placement")
def solver_placement(
    run: str = typer.Argument(..., help="The experiment's name (data/solver/experiments/RUN/); not 'final'."),
    walls: Path = _WALLS_OPTION,
) -> None:
    """Fit where each printed label belongs, held out by quarter (learning from the hand leader moves of
    inputs/hand-labels-2000/label_fixes.csv and the table): data/solver/experiments/RUN/placement.npz."""
    from sfzmaps.solver import placement, runs
    _not_the_stage_run(run)
    try:
        folder = runs.solve_dir(run)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="RUN")
    _in_one_thread(["solver", "placement", run, *(["--walls", str(walls)] if walls else [])])
    placement.fit(folder, walls)


@solver_app.command("solve")
def solver_solve(
    run: str = typer.Argument(..., help="A name for the run: 'final' is the solver-solve stage's (data/solver/solve/), "
                                        "any other an experiment (data/solver/experiments/RUN/)."),
    walls: Path = _WALLS_OPTION,
    true_borders: bool = typer.Option(False, "--true-borders",
                                      help="The ceiling check: the table's own borders as walls (not for 'final')."),
    compound_fusion: bool = _COMPOUND_FUSION_OPTION,
) -> None:
    """Fit the placement, solve the four held-out quarters side by side and join them, list the data errors among
    the run's holes, and score it against J7, into the run's folder made afresh: placement.npz, runs/RUN*.npz (with
    each solve's costs), data_errors.npz, data-errors-2000-digital.csv, report.json and report.md."""
    from sfzmaps.solver import report, runs, solve
    try:
        solve.check_run(run, walls, true_borders, compound_fusion)
        runs.solve_dir(run)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="RUN")
    _in_one_thread(["solver", "solve", run, *(["--walls", str(walls)] if walls else []),
                    *(["--true-borders"] if true_borders else []),
                    "--compound-fusion" if compound_fusion else "--no-compound-fusion"])
    try:
        found = solve.solve_and_report(run, walls, true_borders, compound_fusion=compound_fusion)
    except ValueError as e:
        raise typer.BadParameter(str(e), param_hint="RUN")
    except RuntimeError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)
    from sfzmaps.solver import paths
    typer.echo(report.markdown(found) if paths.is_2000() else json.dumps(found, indent=1))


@solver_app.command("text-chance")
def solver_text_chance(device: str = _DEVICE_OPTION) -> None:
    """Score every sheet of the series with the one text detector (the 2000 map's solver-text model), in one
    exclusive GPU turn: <series' solver folder>/text/chance/<sheet>.png."""
    import logging

    from sfzmaps.solver import transfer
    _check_device(device)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    typer.echo(json.dumps(transfer.build_text_chance(device)))


@solver_app.command("transfer-models")
def solver_transfer_models(
        workers: int = typer.Option(2, "--workers", help="Processes for the walls' closing paths.")) -> None:
    """Fit, on the 2000 map, the models every other series is solved with (walls, trust, street sides, lot sizes,
    placement): data/solver/models-2000/."""
    import logging

    from sfzmaps.solver import transfer
    _in_one_thread(["solver", "transfer-models", "--workers", str(workers)])
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    typer.echo(json.dumps(transfer.build_models(workers), indent=1))


@solver_app.command("solve-quarter")
def solver_solve_quarter(
    run: str = typer.Argument(..., help="The run's name."),
    quarter: str = typer.Argument(..., help="The quarter held out: nw, ne, sw or se."),
    walls: Path = _WALLS_OPTION,
    true_borders: bool = typer.Option(False, "--true-borders"),
    keep_costs: bool = typer.Option(False, "--keep-costs"),
    folder: Path = typer.Option(None, "--folder", help="Where the run is being built (default the run's folder)."),
    compound_fusion: bool = _COMPOUND_FUSION_OPTION,
) -> None:
    """Solve the whole city with one quarter's held-out inputs, with the placement in the run's folder:
    runs/RUN-QUARTER.npz there (no join)."""
    from sfzmaps.solver import paths, solve
    if quarter not in paths.QUARTERS:
        raise typer.BadParameter(f"one of {', '.join(paths.QUARTERS)}", param_hint="QUARTER")
    solve.solve_quarter(run, quarter, walls, true_borders, keep_costs, folder, compound_fusion=compound_fusion)


@solver_app.command("score")
def solver_score(
    runs: list[str] = typer.Argument(..., help="Runs to score."),
    with_data_errors: bool = typer.Option(False, "--with-data-errors", help="Count the data-error parcels too."),
) -> None:
    """Score runs against the April 2000 table (with its by-eye corrections), each leaving out its own data-error
    list (none for a run without one)."""
    _solver_score(runs, not with_data_errors)


def _solver_score(runs: list[str], exclude_data_errors: bool) -> None:
    from sfzmaps.solver.city import load_run
    from sfzmaps.solver.measures import report
    for r in runs:
        report(r, load_run(r), exclude_data_errors)


@solver_app.command("holes")
def solver_holes(
    run: str = typer.Argument(..., help="A run solved with --keep-costs."),
    picture: Path = typer.Option(None, "--picture", help="Write a picture of every hole, by cause."),
    save_data_errors: bool = typer.Option(False, "--save-data-errors",
                                          help="Write the data-error list into the run's folder (data_errors.npz and "
                                               "data-errors-2000-digital.csv); not for 'final', whose solve writes "
                                               "its own."),
) -> None:
    """Why each hole in a run's district lines is there, and the data errors among them."""
    from sfzmaps.solver.holes import report_causes
    if save_data_errors:
        _not_the_stage_run(run)
    report_causes(run, picture, save_data_errors)


@solver_app.command("published")
def solver_published(
    districts: Path = typer.Option(None, "--districts",
                                   help="districts_raw.parquet (default data/work/2000-digital-zoning/)."),
) -> None:
    """The published 2000 map as the run 'published', scored the same way."""
    from sfzmaps.solver.published import save_published
    _solver_score([save_published(districts)], True)


@solver_app.command("publish")
def solver_publish(
    series: str = typer.Option("2000-digital-zoning", "--series",
                               help="The zoning series to publish from its solve (1921 ... 2000-digital-zoning)."),
    root: Path = typer.Option(None, "--root", help="The series' solver outputs, in 2000's layout (solve/runs/final.npz, "
                              "solve/report.json, lots/table.parquet, lots/lots.npz); default data/solver for 2000, "
                              "data/solver/<series> for another."),
    page: Path = typer.Option(None, "--page", help="Then write the page of differences against the site's map into "
                              "this folder (index.html, crops/)."),
    published: str = typer.Option("shared", "--published", help="With --page: the map to compare against: 'shared' "
                                  "(the site's archive, data/out/shared) or a parcels.fgb."),
    force: bool = typer.Option(False, "--force", help="Publish even when the outputs are current."),
) -> None:
    """Publish a zoning map from its series' solve (the solver-publish stages): out/<series>/districts/, each lot of
    the read with the solve's code (districts/solved.py), then unzoned blocks, overrides, heights and parks as for
    every series.  Fails if a lot of the read outside the unzoned blocks has no code, or (2000 only) a code has no
    category; another series lists such codes in unknown_codes.json, as the old reader's publish does.
    With --page, then the page of the areas where it differs from the site's map (solver/differences.py)."""
    import logging

    import pandas as pd
    import pyogrio

    from sfzmaps import llm
    from sfzmaps.districts import assemble, solved
    from sfzmaps.districts.series import SERIES
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    llm.CACHE_ONLY = True                 # nothing here may reach the network
    if SERIES.get(series) is None or SERIES[series].role != "use":
        typer.echo(f"{series} is not a zoning series: {', '.join(s for s, i in SERIES.items() if i.role == 'use')}",
                   err=True)
        raise typer.Exit(2)
    if series not in solved.SOLVED:
        typer.echo(f"note: {series} is not in districts.solved.SOLVED, so its edition or period stage still owns "
                   f"data/out/{series}: add it there and `sfzmaps build --write-dvc-yaml` for a build to record this "
                   "publish", err=True)
    try:
        d = solved.publish(series, force=force, root=root)
        with solved.rooted(series, root):
            source = solved.confidence_source(series)
    except (ValueError, FileNotFoundError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1)
    unknown = json.loads((d / "unknown_codes.json").read_text())
    g = pyogrio.read_dataframe(d / "parcels.fgb", columns=["blklot", "code"], read_geometry=False)
    read = pd.read_parquet(assemble._raw_path(series), columns=["blklot"])["blklot"].astype(str)
    year = SERIES[series].year
    unzoned = assemble.blocks_of(read).map(lambda b: year < assemble.UNZONED_UNTIL.get(b, 0)).to_numpy(bool)
    blank = read[read.isin(set(g.loc[g["code"].isna() | (g["code"] == ""), "blklot"].astype(str))) & ~unzoned]
    typer.echo(f"{series}: {d}; {g['code'].notna().sum():,} of {len(g):,} lots coded; the read's lots "
               f"{len(read):,}, {len(blank):,} of them with no code; codes with no category {len(unknown)}; "
               f"confidence from the solve's {source}")
    if unknown:
        typer.echo(f"no category: {unknown}", err=True)
    # 2000 must publish every code with a category; another series keeps a code its era's research table can't
    # place, with category unknown and listed in unknown_codes.json, as the old reader's publish does
    if (unknown and series == solved.SERIES) or len(blank):
        typer.echo(f"no code: {list(blank[:10])}", err=True)
        raise typer.Exit(1)
    if page is not None:
        from sfzmaps.solver import differences
        out = differences.make(series, root=root, published=published, page_dir=page, new_dir=d)
        typer.echo(f"the page of differences: {out}")


if __name__ == "__main__":
    app()
