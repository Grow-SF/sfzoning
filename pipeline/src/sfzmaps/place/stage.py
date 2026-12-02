"""Stage `warp-<series>` for a series placed by the stitch (`place_series`, `sfzmaps place series`, design §5-§7): the
series' sheets (`streets.series_sheets`) placed together, then each written in today's per-sheet format.

  1. The inputs, every sheet checked before anything is read or written (refused by name, naming the stage to run):
     its page, its frame cut and erased page, its crossings (`data/streets/<series>/<sheet>.npz`) and that they were
     made from today's frame cut (the sidecar's `frame_cut_sha256`); its district (`rough.district_box`), its way
     up (`rough.way_up`) and its print turn (`rough.print_turn`); the
     reference (`data/placeref`, `placeref.load`).
  2. The rough starts (`rough.known_starts`: each kept frame laid on its box at the series' shared sizes and its
     known turn, then the street-crossing matching near it), the ties (`pairs.pair_seams`: each seam's own fit, one
     log line per seam, `seam_line`), the joint stitch
     (`stitch.fit_joint`, bent; `stitch.require_usable` its only gate; untied sheets keep their rough start), the
     stitched placements (`stitched.placements`) and the one warp of the stitched whole (`whole.fit_whole` with the
     reference's stretch spread), refused when any of its stages was cut off by the warp's step limit.  The whole is
     warped at the resolution of `whole_from`'s whole by its own rule (`whole_resolution`, from that series' rough
     starts; the command passes `place.switch.WHOLE_FT_SERIES`), or at its own when it is that series.
  3. The record into `<out>/stitch/.<series>.new` (first: it is cheap), then each sheet's composite placement
     (`compose.finals`), its correction grid (`compose.sheet_correction`) and its files (`compose.write_sheet`) into
     `<out>/warp/.<series>.new/<sheet>/`, the sheets side by side in worker processes (`compose_sheets`); once every
     sheet is written the series folder is swapped in with one rename (the stage owns it: nothing of the old one is
     kept), then the record. A refusal on the way removes the new folders and leaves the old ones as they were.

The record, `<out>/stitch/<series>/`, is for pictures and inspection only (no stage reads it): `starts.json` (each
sheet's rough start and its local candidates, best match score first, under `sheets`; the series' shared sizes and the
spread round the starts, measured from the anchored sheets, under `series`), `pairs.json` (the ties, each seam's facts
as `pairs.seam_rows` gives them with what its margin means in `seams_margin`, the overlaps of the rough footprints, the
groups the ties connect), `stitch/` (`stitched.save`'s files and `noise_model.json`) and
`whole/` (`frame.json`, `page.png`, `keep.png`, `correction.npz` in frame px, `fit.json`: the warp's record with each
stage's `settled`, the stretch spread). Nothing written holds a time, a path of this machine or the machine's memory
(`whole.WholeFit.for_the_log` goes to the log only), so the same inputs give the same bytes.
"""
import dataclasses
import json
import logging
import os
import shutil
import time
from concurrent.futures import as_completed
from pathlib import Path

import cv2
import numpy as np

from sfzmaps import config
from sfzmaps.place import compose, composeworker, crossings, pairs, placeref, rough, stitch, stitched, whole
from sfzmaps.place import inputs as place_inputs
from sfzmaps.place.crossings import save_npz
from sfzmaps.place.streets import frame_cut_path, series_sheets, sha256
from sfzmaps.sheetwarp import probabilistic

log = logging.getLogger(__name__)

# a record, not a number: the noise model the joint fit assumes
NOISE_MODEL = ("per tie: each tie's reading noise is independent of every other tie's; the per-crossing form (a "
               "crossing's reading noise shared by every tie that uses it) is pending (design §16, ledger item Task "
               "2b)")
WHOLE_KIND = "the stitched whole's correction (frame px)"


def _streets_stage(series: str) -> str:
    return f"run `sfzmaps build streets-{series}`"


def require_inputs(series: str, sheets: list[str]) -> None:
    """Refuse (ValueError, one line per sheet, each naming the stage to run) a sheet with no page image, no frame cut
    or no erased page (`erased.png`, which the whole reads), no crossings, or crossings made from another frame cut
    than today's."""
    bad = []
    for sheet in sheets:
        sid = f"{series}/{sheet}"
        page = config.WORK_DIR / series / sheet / "page.png"
        cut = frame_cut_path(series, sheet)
        erased = cut.with_name("erased.png")
        f = crossings.path(config.DATA_DIR / "streets", series, sheet)
        if not page.is_file():
            bad.append(f"{sid}: no page image ({page}); {_streets_stage(series)} (its upstreams make the page)")
        elif not cut.is_file() or not erased.is_file():
            bad.append(f"{sid}: no frame cut ({cut if not cut.is_file() else erased}); {_streets_stage(series)} "
                       "(its upstream `frame` cuts the page)")
        elif not (f.is_file() and f.with_suffix(".json").is_file()):
            bad.append(f"{sid}: no street crossings ({f}); {_streets_stage(series)}")
        elif crossings.meta(f).get("frame_cut_sha256") != sha256(cut):
            bad.append(f"{sid}: its street crossings ({f}) were made from another frame cut than today's ({cut}); "
                       f"{_streets_stage(series)}")
    if bad:
        raise ValueError("\n".join(bad) + "\nnothing placed")


def reference() -> tuple[placeref.City, placeref.Allowances, float]:
    """today's crossings, the allowances and the stretch spread from `data/placeref`, refused by name when missing"""
    root = config.DATA_DIR / "placeref"
    missing = [n for n in (placeref.TODAY, placeref.ALLOWANCES, placeref.STRETCH) if not (root / n).is_file()]
    if missing:
        raise ValueError(f"{root}: no {', '.join(missing)}; run `sfzmaps build place-reference`; nothing placed")
    return placeref.load(root)


def _checked_sheets(series: str) -> list[str]:
    """The series' map sheets (`series_sheets`), each refused by name before anything is read: its inputs
    (`require_inputs`), its district, way up and print turn (`rough`)."""
    sheets = series_sheets(series)
    if not sheets:
        raise ValueError(f"{series}: no map sheet in inputs/page_kinds.csv (less its duplicate scans); nothing placed")
    require_inputs(series, sheets)
    for sid in (f"{series}/{s}" for s in sheets):
        rough.district_box(sid)                                     # MissingDistrict names inputs/page_kinds.csv
        rough.way_up(sid)                                           # MissingWayUp names its `way_up` column
        rough.print_turn(sid)                                       # MissingPrintTurn names inputs/print_turns.csv
    return sheets


def _read_sheets(series: str, sheets: list[str]) -> tuple[dict, dict]:
    """each sheet's crossings and frame cut (kept paper), by sid"""
    sids = [f"{series}/{s}" for s in sheets]
    found = {sid: crossings.load(crossings.path(config.DATA_DIR / "streets", series, s)) for sid, s in zip(sids, sheets)}
    keeps = {sid: place_inputs.frame_cut(series, s) for sid, s in zip(sids, sheets)}
    return found, keeps


def _rough_starts(found: dict, keeps: dict, city: placeref.City, allow: placeref.Allowances) -> tuple[dict, dict]:
    """`rough.known_starts` of the sheets read by `_read_sheets`"""
    return rough.known_starts({sid: rough.RoughInput(sid, found[sid].scan_xy, found[sid].skeleton, keeps[sid])
                               for sid in found}, city, allow)


def _sheets_in(found: dict, keeps: dict, starts: dict) -> dict[str, pairs.SheetIn]:
    """each sheet as the seams, the stitch and the whole take it: its crossings, its rough start, its frame cut's
    shape and kept outline"""
    return {sid: pairs.SheetIn(sid, np.asarray(found[sid].xy, float), starts[sid].similarity,
                               (int(keeps[sid].shape[0]), int(keeps[sid].shape[1])), rough.kept_outline(keeps[sid]))
            for sid in found}


def whole_resolution(source: str, city: placeref.City, allow: placeref.Allowances) -> float:
    """The ft per px `source`'s stitched whole has by its own rule, as its own stage `warp-<source>` computes it:
    `whole.frame_ft` over its sheets' rough starts (the same inputs, the same `rough.known_starts`).  Reads its
    crossings and frame cuts, and its pages' size (each frame cut is checked against its page); refused by name, as
    `place_series`, when one is missing or stale.
    (Decision of 2026-12-01: every switched series' whole is warped at `place.switch.WHOLE_FT_SERIES`'s.)"""
    sheets = _checked_sheets(source)
    found, keeps = _read_sheets(source, sheets)
    starts, _ = _rough_starts(found, keeps, city, allow)
    ft = whole.frame_ft(_sheets_in(found, keeps, starts))
    log.info("%s's whole by its own rule: %r ft per px (the median of its %d sheets' rough starts)", source, ft,
             len(sheets))
    return ft


def stitch_sheets(sheets: dict[str, pairs.SheetIn], ev: stitch.Evidence) -> tuple[stitch.JointFit, dict]:
    """The joint stitch of the sheets from their ties `ev` (bent, every family), refused only by
    `stitch.require_usable`, and each sheet's stitched placement (an untied sheet: its rough start, no bend)."""
    fit = stitch.fit_joint(sheets, [ev], bend=True)
    stitch.require_usable(fit)
    return fit, stitched.placements(fit, sheets)


def warp_whole(series: str, placed: dict, sheets: dict, stretch_spread: float,
               whole_ft: float | None = None) -> whole.WholeFit:
    """`whole.fit_whole`, refused (ValueError naming the stages) when any stage of the warp was cut off by its step
    limit (`probabilistic.ITERS`); the machine's memory and the probe go to the log only. Each stage's record gets
    its `settled`. `whole_ft`: `whole.fit_whole`'s `ft` (None: the whole's own resolution)."""
    wf = whole.fit_whole(series, placed, sheets, stretch_spread, ft=whole_ft)
    log.info("%s: the whole's fit held %s (the probe) on a machine of %s bytes (logged, never saved)", series,
             wf.for_the_log.get("probe"), wf.for_the_log.get("machine_bytes"))
    for r in wf.info["stages"]:
        r["settled"] = bool(r["steps"] < probabilistic.ITERS)
    cut = [r for r in wf.info["stages"] if not r["settled"]]
    if cut or not wf.info["settled"]:
        raise ValueError(f"warp-{series}: the stitched whole's warp was cut off by its step limit ({probabilistic.ITERS} "
                         "steps) in stage(s) " + ", ".join(f"{r['stage']} (blur {r['s']:.3f} px, {r['steps']} steps)"
                                                         for r in cut)
                         + "; the fit did not settle; nothing placed")
    return wf


def _json(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, sort_keys=True, allow_nan=False) + "\n")


SEAMS_MARGIN = ("each seam side's margin_nats is log L(fit) - log L(rival): the rival is the next separated offset "
                "with the fit's own turn and scale held (shift and pi refitted), so it says how much better the chosen "
                "offset is than the next one, all else equal; null when the search disc holds none (seam.py)")


def seam_line(s: pairs.SeamRecord) -> str:
    """one seam for the log: its sheets, status and ties, and from each side that was fitted its offset (ft), turn
    (degrees) and margin (nats)"""
    sides = []
    for side in ("from_a", "from_b"):
        f = s.record.get(side)
        if f:
            margin = "none" if f["margin_nats"] is None else f"{f['margin_nats']:.1f} nats"
            sides.append(f"{side} offset ({f['offset_ft'][0]:.1f}, {f['offset_ft'][1]:.1f}) ft, turn "
                         f"{f['turn_deg']:.3f} deg, margin {margin}")
    return "; ".join([f"seam {s.a}|{s.b}: {s.record.get('status')}, {len(s.ties)} ties", *sides])


def write_record(folder: Path, starts: dict, start_info: dict, seams: list, sheets: dict, fit: stitch.JointFit,
                 placed: dict, wf: whole.WholeFit, stretch_spread: float) -> None:
    """the record `<out>/stitch/<series>/` (see the module) into `folder`; `starts`, `start_info` as
    `rough.known_starts` gives them, `seams` as `pairs.pair_seams` gives them"""
    folder = Path(folder)
    ties = [t for s in seams for t in s.ties]
    _json(folder / "starts.json", {
        "series": start_info,
        "sheets": {sid: {"similarity": s.similarity.as_dict(), "pick": s.pick, "candidates": s.candidates,
                         "pairs": s.pairs, "values": s.values} for sid, s in starts.items()}})
    _json(folder / "pairs.json", {"ties": pairs.tie_rows(ties), "seams": pairs.seam_rows(seams),
                                  "seams_margin": SEAMS_MARGIN,
                                  "overlaps": [{"a": a, "b": b, "area_ft2": float(ov.area)}
                                               for a, b, ov in pairs.overlaps(sheets)],
                                  "groups": pairs.components(list(sheets), ties)})
    stitched.save(fit, placed, folder / "stitch")
    _json(folder / "stitch" / "noise_model.json", {"noise_model": NOISE_MODEL})
    w = folder / "whole"
    _json(w / "frame.json", {"grid": wf.grid.as_dict(), "sheets": list(placed)})
    w.mkdir(parents=True, exist_ok=True)
    for path, img in ((w / "page.png", wf.page), (w / "keep.png", wf.keep.astype(np.uint8) * 255)):
        if not cv2.imwrite(str(path), img):
            raise OSError(f"could not write {path}")
    save_npz(w / "correction.npz", Gc=wf.correction.grid, spacing=np.float64(wf.correction.spacing),
             origin=np.asarray(wf.correction.origin, float), kind=WHOLE_KIND)
    _json(w / "fit.json", {**wf.info, "stretch_spread": float(stretch_spread)})


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    elif path.exists() or path.is_symlink():
        path.unlink()


def _swap_in(new: Path, final: Path) -> None:
    """put the folder `new` at `final` by rename: the old folder is moved aside first and put back if the rename
    fails, and removed only once `new` is in place.  Two renames, so a kill between them leaves no `final` (the old
    folder sits at `.<name>.old`, the new at `new`) until the next run, which rebuilds both; intended: there is
    never a `final` mixing old and new sheets."""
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


# ------------------------------------------------------------------------------------- the composites, per sheet
def _sheet_fit(fit: stitch.JointFit, sid: str) -> stitch.JointFit:
    """the joint fit cut down to what one sheet's composite reads (its similarity and, when bent, its tie ends and the
    kernel's hyperparameters): what a worker process is sent"""
    return dataclasses.replace(fit, names=[sid], sims={sid: fit.sims[sid]},
                               ends={sid: fit.ends[sid]} if sid in fit.ends else {},
                               ft_per_px={sid: fit.ft_per_px[sid]}, weights={}, families={}, corrections={},
                               components=[[sid]], untied=[sid] if sid in fit.untied else [])


def compose_sheets(jobs: list[dict], workers: int) -> dict[str, dict]:
    """`composeworker.compose_sheet` of every job, `workers` at a time in spawned worker processes
    (`composeworker.pool`: one BLAS thread each, the data and inputs folders passed by the environment, no torch;
    with 1, in this process). Each sheet writes only its own folder, so neither the number of workers nor the order
    they finish in reaches a file. Refused (ValueError, one line per failed sheet, naming it) after every sheet has
    finished, if any failed."""
    out, failed = {}, {}

    def finished(sid, get):
        try:
            out[sid] = get()
            log.info("%s: composite, correction grid (%.2f px, error %.3f px: grid %.3f, stitch %.3f) and files in "
                     "%.1f s", sid, out[sid]["grid_spacing_px"], out[sid]["error_px"], out[sid]["grid_error_px"],
                     out[sid]["stitch_error_px"], out[sid]["seconds"])
        except Exception as e:                       # every sheet's failure is collected and named, none dropped
            failed[sid] = str(e) if str(e).startswith(sid) else f"{sid}: {type(e).__name__}: {e}"
            log.error("%s failed", sid, exc_info=e)

    if workers <= 1:
        for job in jobs:
            finished(job["sid"], lambda job=job: composeworker.compose_sheet(job))
    else:
        with composeworker.pool(workers) as pool:
            futures = {pool.submit(composeworker.compose_sheet, job): job["sid"] for job in jobs}
            for f in as_completed(futures):
                finished(futures[f], f.result)
    if failed:
        raise ValueError("\n".join(failed[s] for s in sorted(failed)) + "\nnothing placed")
    return {job["sid"]: out[job["sid"]] for job in jobs}


def place_series(series: str, out_root: Path = config.DATA_DIR, workers: int | None = None,
                 whole_from: str | None = None) -> dict:
    """Stage `warp-<series>` (see the module): writes `out_root`/warp/<series>/ and `out_root`/stitch/<series>/.
    Every refusal is a ValueError naming the sheet (or the series) and what to run. `workers`: sheets composed at
    once (default: one per core, `os.cpu_count`, as the joint fit's starts; engineering, speed only). `whole_from`:
    the series whose whole's resolution this series' whole is warped at (`whole_resolution`; the stage's command
    passes `place.switch.WHOLE_FT_SERIES`); None or `series` itself: the whole's own (`whole.frame_ft`). Each sheet's
    composite files are made at the sheet's own resolution. Returns what was placed: per sheet its pick, ties,
    untied, pad, grid spacing and error; the ties, the untied sheets, the whole's stages; and the seconds of each
    step (returned and logged, never written)."""
    seconds: dict = {}
    t = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal t
        seconds[name] = round(time.perf_counter() - t, 1)
        log.info("%s: %s in %.1f s", series, name, seconds[name])
        t = time.perf_counter()

    sheets = _checked_sheets(series)
    sids = [f"{series}/{s}" for s in sheets]
    city, allow, stretch_spread = reference()
    found, keeps = _read_sheets(series, sheets)
    lap("inputs")
    whole_ft = None
    if whole_from is not None and whole_from != series:
        whole_ft = whole_resolution(whole_from, city, allow)
        lap(f"the whole's resolution, {whole_from}'s")
    starts, start_info = _rough_starts(found, keeps, city, allow)
    for s, info in start_info.items():
        log.info("%s: sizes %s ft (G, the kept frame's short side), spread round the starts %s ft east, north",
                 s, [round(g) for g in info["sizes_G"]], [round(x) for x in info["spread_ft"]])
    lap("rough start")
    sheets_in = _sheets_in(found, keeps, starts)
    seams = pairs.pair_seams(sheets_in, allow.cvec)
    for s in seams:
        log.info("%s: %s", series, seam_line(s))
    ties = [t for s in seams for t in s.ties]
    ev = stitch.crossing_evidence(ties)
    lap("ties")
    fit, placed = stitch_sheets(sheets_in, ev)
    lap("stitch")
    wf = warp_whole(series, placed, sheets_in, stretch_spread, whole_ft)
    lap("whole")

    # every sheet under one new series folder, swapped in with one rename once all are written (the stage owns the
    # folder: nothing of the old one is kept); the record likewise, after it
    warp_dir = Path(out_root) / "warp" / series
    rec_dir = Path(out_root) / "stitch" / series
    warp_new, rec_new = warp_dir.with_name(f".{series}.new"), rec_dir.with_name(f".{series}.new")
    records = {sid: compose.stitch_record(fit, [ev], sid) for sid in sids}
    jobs = [{"sid": sid, "fit": _sheet_fit(fit, sid), "grid": wf.grid, "whole": wf.correction, "keep": keeps[sid],
             "record": records[sid], "whole_info": wf.info, "out": warp_new / sheet} for sid, sheet in zip(sids, sheets)]
    try:
        _remove(warp_new)
        _remove(rec_new)
        write_record(rec_new, starts, start_info, seams, sheets_in, fit, placed, wf, stretch_spread)   # cheap first
        warp_new.mkdir(parents=True)
        made = compose_sheets(jobs, workers or min(len(jobs), os.cpu_count() or 1))
        _swap_in(warp_new, warp_dir)
        _swap_in(rec_new, rec_dir)
    except BaseException:
        _remove(warp_new)
        _remove(rec_new)
        raise
    done = {sid: {"pick": starts[sid].pick, "candidates": starts[sid].candidates, "ties": records[sid]["ties"],
                  "untied": records[sid]["untied"], **made[sid]} for sid in sids}
    lap("composites and files")
    return {"series": series, "sheets": done, "ties": len(ties), "untied": list(fit.untied),
            "fitted": bool(fit.fitted), "components": fit.components, "whole_stages": wf.info["stages"],
            "settled": bool(wf.info["settled"]), "warp": str(warp_dir), "record": str(rec_dir), "seconds": seconds}
