"""Tracked end-to-end builds: the stage table, pipeline/dvc.yaml, `sfzmaps stage` and `sfzmaps build`.

DVC (`pipeline/dvc.yaml` + `dvc.lock`) records the content hash of every input and output of every stage.
`sfzmaps build` runs stale stages in dependency order (up to `--jobs` at once, with separate GPU and
all-CPU resource slots so GPU stages overlap with CPU work) and commits each success to `dvc.lock`.

A fresh clone needs zero local data, zero trained weights, and zero API keys: `sfzmaps build` runs the
entire pipeline from scratch for every year:

  fetch                        public raw map scans from Google Drive (`data/raw`)
  refdata                      public DataSF parcels, streets, today's zoning, parks (`data/ref`)
  render-<S>                   render raw scans to `data/work/<S>/<sheet>/page.png` (all 22 series)
  frame-calibrate -> frame-model -> frame
                               OOF-calibrate 5 scalar constants (git+DVC tracked), train FrameNet, cut 22 series
  find-model                   train street-and-block finder on `inputs/find-labels/train`
  place-reference              today's street crossings (`data/placeref`)
  streets-<S> -> warp-<S>      find streets & coupled crossing-TPS warp (all 22 series)
  zonereader-*                 train `InkNet`, `WallMapNet`, `ZoneSpotter`+`ArrowNet`, `PatternNet`;
                               read & assemble all 18 zoning/height series (1921–2000)
  zonereader-publish-<S>       publish per-parcel zoning & height districts (all 14 zoning series)
  today                        publish DataSF today's zoning (`data/out/today/districts`)
  publish-<S>                  stitch & tile ink/paper PMTiles, manifest & review page (all 22 series)
  shared                       merge all 14 zoning series + `today` into `data/out/shared`
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from sfzmaps import config

log = logging.getLogger(__name__)

# DVC runs pinned outside the project environment so upgrading it doesn't churn uv.lock.
DVC = ["uv", "tool", "run", "--from", "dvc==3.67.1", "dvc"]
# Modules a stage imports that never change its outputs (GPU turn locking).
OUTPUT_NEUTRAL = ("sfzmaps.gpu",)
FIND_RUN = "data/find/runs/all-pieces"
# How `build --system-tools` reaches its stages' commands (matches cli.SYSTEM_TOOLS_ENV).
SYSTEM_TOOLS_ENV = "SFZMAPS_SYSTEM_TOOLS"


@dataclass(frozen=True)
class Stage:
    name: str
    command: tuple[str, ...]
    upstream: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()     # data and input deps relative to pipeline/
    writes: tuple[str, ...] = ()    # DVC-cached output paths relative to pipeline/ (`persist: true`)
    git_writes: tuple[str, ...] = ()  # git-tracked DVC outputs (`cache: false`, `persist: true`)
    code: tuple[str, ...] = ()      # entry modules (import closure tracked by DVC)
    cut: tuple[str, ...] = OUTPUT_NEUTRAL
    gpu: bool = False               # uses the GPU (at most one at a time)
    all_cpus: bool = False          # saturates all CPU cores (blocks other CPU stages)
    priority: int = 0               # higher runs first among ready stages (longest-job-first)


def _present(*rel_paths: str) -> tuple[str, ...]:
    """Optional hand-made inputs (relative to pipeline/) that exist in git."""
    return tuple(p for p in rel_paths if (config.PIPELINE_DIR / p).exists())


def _overlaps(a: str, b: str) -> bool:
    """Two pipeline paths: identical, or one inside the other."""
    return a == b or a.startswith(b + "/") or b.startswith(a + "/")


def _height_series(series: str) -> str | None:
    """The period's height series for a zoning series, or None."""
    from sfzmaps.districts.series import SERIES

    period = SERIES[series].period
    return next((h for h, i in SERIES.items() if i.period == period and i.role == "height"), None)


def _tile_files(series: str) -> tuple[str, ...]:
    """Files written in `data/out/<series>/` by `sfzmaps tiles --year S --with-paper` (`publish-<S>`)."""
    from sfzmaps import stitch

    layers = [series] + [
        stitch.layer_series_name(series, mt)
        for mt in stitch.extra_layers(series, inputs_dir=config.PIPELINE_DIR / "inputs")
    ]
    files: list[str] = []
    for stem in layers:
        files.extend((f"{stem}.pmtiles", f"{stem}.inputs.json", f"{stem}-paper.pmtiles", f"{stem}-paper.inputs.json"))
    files.extend(("changes.wgs84.geojson", "manifest.json", "review.html"))
    return tuple(files)


def _placement_stages(all_series: tuple[str, ...]) -> dict[str, Stage]:
    """Render, frame-model, frame, 2-pass find-model bootstrap, place-reference, streets-<S>, and warp-<S>."""
    from sfzmaps.find import data as find_data
    from sfzmaps.zonereader import paths as zr_paths

    pattern_series = set(zr_paths.PATTERN_SERIES)

    out: dict[str, Stage] = {}
    renders = tuple(f"render-{s}" for s in all_series)
    for s in all_series:
        out[f"render-{s}"] = Stage(
            f"render-{s}",
            command=("run", "--year", s, "--until", "render", "--no-publish"),
            upstream=("fetch",),
            reads=("data/raw", "../pixi.toml", "../pixi.lock"),
            writes=(f"data/work/{s}",),
            code=("sfzmaps.runner",),
        )
    out["frame-calibrate"] = Stage(
        "frame-calibrate",
        command=("frame", "--calibrate-only"),
        upstream=renders,
        reads=("inputs/frame-labels", "inputs/frame-labels-test",
               *(f"data/work/{s}" for s in all_series)),
        git_writes=("artifacts/frame-calibration.json",),
        code=("sfzmaps.frame.train",),
        gpu=True,
        all_cpus=True,
    )
    out["frame-model"] = Stage(
        "frame-model",
        command=("frame", "--train-only"),
        upstream=("frame-calibrate", *renders),
        reads=("artifacts/frame-calibration.json", "inputs/frame-labels", "inputs/frame-labels-test",
               *(f"data/work/{s}" for s in all_series)),
        writes=("data/frame/model",),
        code=("sfzmaps.frame.train",),
        gpu=True,
    )
    out["frame"] = Stage(
        "frame",
        command=("frame", "--predict-only", *(a for s in all_series for a in ("--series", s))),
        upstream=("frame-model", *renders),
        reads=("data/frame/model", "inputs/frame-labels", "inputs/frame-labels-test", "inputs/page_kinds.csv",
               *(f"data/work/{s}" for s in all_series)),
        writes=tuple(f"data/frame/{s}" for s in all_series),
        code=("sfzmaps.frame.run",),
        gpu=True,
        all_cpus=True,
    )
    out["place-reference"] = Stage(
        "place-reference",
        command=("place", "reference"),
        upstream=("refdata",),
        reads=("data/ref",),
        writes=("data/placeref",),
        code=("sfzmaps.place.reference",),
    )
    out["find-boot-model"] = Stage(
        "find-boot-model",
        command=("find", "train", "--run", "boot", "--no-resize", "--no-trace"),
        upstream=("frame",),
        reads=("inputs/find/label_sources.csv", "inputs/find-labels/train",
               "inputs/find-labels/choose", "inputs/find-labels/test", "inputs/page_kinds.csv",
               *(f"data/work/{s}" for s in all_series), *(f"data/frame/{s}" for s in all_series)),
        writes=("data/find/runs/boot/model.pt",),
        code=("sfzmaps.find.train",),
        gpu=True,
    )
    boot_dups = tuple(d for s in find_data.BOOT_SERIES for d in _present(f"inputs/{s}/duplicate_scans.csv"))
    out["find-boot-labels"] = Stage(
        "find-boot-labels",
        command=("find", "boot-labels"),
        upstream=("find-boot-model", "frame", "place-reference", "refdata"),
        reads=("data/find/runs/boot/model.pt", "data/placeref", "data/ref",
               "inputs/page_kinds.csv", "inputs/sheet_neighbours.csv",
               "inputs/find/label_sources.csv", "inputs/find/unlabelled_lots.csv",
               "inputs/zoning-2000/april2000.geojson.gz",
               *boot_dups,
               *(f"data/work/{s}" for s in find_data.BOOT_SERIES),
               *(f"data/frame/{s}" for s in find_data.BOOT_SERIES)),
        writes=("data/find/boot", "data/find/labels"),
        code=("sfzmaps.find.boot",),
        gpu=True,
        all_cpus=True,
    )
    out["find-model"] = Stage(
        "find-model",
        command=("find", "train", "--run", "all-pieces", "--placement", "boot", "--no-trace",
                 *(a for s, sh in find_data.TRAIN_SHEETS for a in ("--sheet", f"{s}/{sh}"))),
        upstream=("find-boot-labels", "frame"),
        reads=("data/find/boot", "data/find/labels",
               "inputs/find/label_sources.csv", "inputs/find/unlabelled_lots.csv",
               "inputs/find-labels/train", "inputs/find-labels/choose", "inputs/find-labels/test",
               "inputs/page_kinds.csv",
               *(f"data/work/{s}" for s in all_series), *(f"data/frame/{s}" for s in all_series)),
        writes=(f"{FIND_RUN}/model.pt",),
        code=("sfzmaps.find.train",),
        gpu=True,
    )
    for s in all_series:
        keep_reads = s in pattern_series
        out[f"streets-{s}"] = Stage(
            f"streets-{s}",
            command=("place", "streets", s) if keep_reads else ("place", "streets", s, "--no-save-reads"),
            upstream=("frame", "find-model", f"render-{s}"),
            reads=(f"{FIND_RUN}/model.pt", f"data/work/{s}", f"data/frame/{s}", "inputs/page_kinds.csv",
                   *_present(f"inputs/{s}/duplicate_scans.csv")),
            writes=(f"{FIND_RUN}/sheets/{s}", f"data/streets/{s}") if keep_reads else (f"data/streets/{s}",),
            code=("sfzmaps.place.streets",),
            gpu=True,
        )
    for s in all_series:
        out[f"warp-{s}"] = Stage(
            f"warp-{s}",
            command=("place", "series", s),
            upstream=(f"render-{s}", "frame", f"streets-{s}", "place-reference"),
            reads=(f"data/streets/{s}", f"data/frame/{s}", f"data/work/{s}", "data/placeref",
                   "inputs/page_kinds.csv", "inputs/sheet_neighbours.csv",
                   *_present(f"inputs/{s}/duplicate_scans.csv"),
                   "../pixi.toml", "../pixi.lock"),
            writes=(f"data/warp/{s}", f"data/stitch/{s}"),
            code=("sfzmaps.place.warp",),
            all_cpus=True,
        )
    return out


def _zonereader_stages() -> dict[str, Stage]:
    """Zone reader stages for all 18 series (4 pattern + 10 line zoning + 4 line height) in topological order."""
    from sfzmaps.zonereader import paths

    s2000 = paths.SERIES_2000
    r2000 = f"data/zonereader/{s2000}"
    pub = set(paths.PUBLISHED_SERIES)
    line_pub = tuple(s for s in paths.LINE_SERIES if s in pub)
    pat_pub = tuple(s for s in paths.PATTERN_SERIES if s in pub)
    out: dict[str, Stage] = {}

    # 1. Page and lots for every line series (2000 first so boundary + pattern can read 2000/lots).
    line_ordered = (s2000, *(s for s in line_pub if s != s2000))
    for s in line_ordered:
        root = f"data/zonereader/{s}"
        out[f"zonereader-page-{s}"] = Stage(
            f"zonereader-page-{s}",
            command=("zonereader", "--series", s, "page"),
            upstream=("frame", f"warp-{s}"),
            reads=(f"data/warp/{s}", f"data/work/{s}", f"data/frame/{s}",
                   "inputs/page_kinds.csv", *_present(f"inputs/{s}/duplicate_scans.csv")),
            writes=(f"{root}/page",),
            code=("sfzmaps.zonereader.page",),
        )
        out[f"zonereader-lots-{s}"] = Stage(
            f"zonereader-lots-{s}",
            command=("zonereader", "--series", s, "lots"),
            upstream=(f"zonereader-page-{s}",),
            reads=("inputs/zoning-2000/april2000.geojson.gz", f"{root}/page"),
            writes=(f"{root}/lots",),
            code=("sfzmaps.zonereader.lots",),
        )

    # 2. Shared cross-series learned models under data/zonereader/{inknet,boundary,codenet,pattern}/
    out["zonereader-inknet"] = Stage(
        "zonereader-inknet",
        command=("zonereader", "inknet-train"),
        upstream=(),
        reads=(),
        writes=("data/zonereader/inknet",),
        code=("sfzmaps.zonereader.codenet.inknet",),
        gpu=True,
    )
    out["zonereader-boundary"] = Stage(
        "zonereader-boundary",
        command=("zonereader", "boundary"),
        upstream=("zonereader-inknet", f"zonereader-lots-{s2000}", f"warp-{s2000}", "frame"),
        reads=("data/zonereader/inknet", f"{r2000}/lots", f"data/work/{s2000}", f"data/warp/{s2000}",
               f"data/frame/{s2000}"),
        writes=("data/zonereader/boundary",),
        code=("sfzmaps.zonereader.boundary.train",),
        gpu=True,
    )
    out["zonereader-codenet"] = Stage(
        "zonereader-codenet",
        command=("zonereader", "codenet-train"),
        upstream=("zonereader-inknet", "frame", *(f"warp-{s}" for s in paths.LINE_SERIES)),
        reads=("data/zonereader/inknet",
               "inputs/zoning-2000/april2000.geojson.gz",
               "inputs/hand-labels-2000/label_fixes.csv",
               "../docs/research/zoning-districts.csv",
               *_present("inputs/hand-labels-training/ocr_training_boxes.csv",
                         "inputs/hand-labels-training/code_crops.csv",
                         "inputs/hand-labels-training/leader_arrows.csv",
                         "inputs/hand-labels-training/arrow_crops.csv",
                         "inputs/code-check-2000/codecheck_answers.json",
                         "inputs/code-check-2000/codecheck_cases_published.json",
                         "inputs/code-check-2000/labeler_answers.json",
                         "inputs/code-check-2000/labeler_cases_published.json"),
               *(f"data/warp/{s}" for s in paths.LINE_SERIES),
               *(f"data/work/{s}" for s in paths.LINE_SERIES),
               *(f"data/frame/{s}" for s in paths.LINE_SERIES)),
        writes=("data/zonereader/codenet",),
        code=("sfzmaps.zonereader.codenet.spotter_train",),
        gpu=True,
    )
    out["zonereader-pattern"] = Stage(
        "zonereader-pattern",
        command=("zonereader", "pattern-train"),
        upstream=("frame", *(f"warp-{s}" for s in paths.PATTERN_SERIES),
                  *(f"streets-{s}" for s in paths.PATTERN_SERIES)),
        reads=(*_present("inputs/hand-labels-training/pattern_areas"),
               *(f"data/warp/{s}" for s in paths.PATTERN_SERIES),
               *(f"data/work/{s}" for s in paths.PATTERN_SERIES),
               *(f"data/frame/{s}" for s in paths.PATTERN_SERIES),
               *(f"data/streets/{s}" for s in paths.PATTERN_SERIES),
               *(f"{FIND_RUN}/sheets/{s}" for s in paths.PATTERN_SERIES)),
        writes=("data/zonereader/pattern",),
        code=("sfzmaps.zonereader.pattern.train",),
        gpu=True,
    )

    # 3. Pattern inference (all 4 pattern maps) -> pattern assembly (after all temporal neighbors finish infer)
    for s in pat_pub:
        root = f"data/zonereader/{s}"
        out[f"zonereader-pattern-infer-{s}"] = Stage(
            f"zonereader-pattern-infer-{s}",
            command=("zonereader", "--series", s, "pattern-infer"),
            upstream=("zonereader-pattern", f"zonereader-lots-{s2000}", f"warp-{s}", f"streets-{s}", "frame"),
            reads=("data/zonereader/pattern", f"{r2000}/lots", f"data/work/{s}", f"data/warp/{s}",
                   f"data/frame/{s}", f"data/streets/{s}", f"{FIND_RUN}/sheets/{s}",
                   "inputs/page_kinds.csv", *_present(f"inputs/{s}/duplicate_scans.csv")),
            writes=(f"{root}/pattern",),
            code=("sfzmaps.zonereader.pattern.infer",),
            gpu=True,
        )
    for s in pat_pub:
        root = f"data/zonereader/{s}"
        nbrs = tuple(nb for nb in paths.temporal_neighbours(s) if nb in pat_pub)
        out[f"zonereader-assemble-{s}"] = Stage(
            f"zonereader-assemble-{s}",
            command=("zonereader", "--series", s, "assemble", "final"),
            upstream=(f"zonereader-pattern-infer-{s}", *(f"zonereader-pattern-infer-{nb}" for nb in nbrs)),
            reads=(f"{root}/pattern", *(f"data/zonereader/{nb}/pattern" for nb in nbrs),
                   f"{r2000}/lots", *_present(f"inputs/zonereader-reviews/{s}.csv")),
            writes=(f"{root}/assemble",),
            code=("sfzmaps.zonereader.assemble",),
        )

    # 4. Line-map scoring + GPU wallgrid -> CPU wall-split sublots & wall odds (2000 first for weights) -> assembly
    for s in line_ordered:
        root = f"data/zonereader/{s}"
        out[f"zonereader-codenet-score-{s}"] = Stage(
            f"zonereader-codenet-score-{s}",
            command=("zonereader", "--series", s, "codenet-score"),
            upstream=("zonereader-inknet", "zonereader-codenet", f"zonereader-lots-{s}", "frame"),
            reads=("data/zonereader/inknet", "data/zonereader/codenet",
                   f"{root}/lots", f"{root}/page", f"data/work/{s}", f"data/warp/{s}", f"data/frame/{s}",
                   "inputs/page_kinds.csv", *_present(f"inputs/{s}/duplicate_scans.csv"),
                   "../docs/research/zoning-districts.csv"),
            writes=(f"{root}/prints", f"{root}/codenet"),
            code=("sfzmaps.zonereader.codenet.spotter",),
            gpu=True,
        )
        out[f"zonereader-wallgrid-{s}"] = Stage(
            f"zonereader-wallgrid-{s}",
            command=("zonereader", "--series", s, "wallgrid"),
            upstream=("zonereader-inknet", "zonereader-boundary", f"zonereader-lots-{s}", f"warp-{s}", "frame"),
            reads=("data/zonereader/inknet", "data/zonereader/boundary",
                   f"{root}/lots", f"data/work/{s}", f"data/warp/{s}", f"data/frame/{s}",
                   "inputs/page_kinds.csv", *_present(f"inputs/{s}/duplicate_scans.csv")),
            writes=(f"{root}/wallgrid",),
            code=("sfzmaps.zonereader.wallgrid",),
            gpu=True,
        )
        w_up = (
            (f"zonereader-wallgrid-{s}", f"zonereader-lots-{s}")
            if s == s2000 else
            (f"zonereader-wallgrid-{s}", f"zonereader-walls-{s2000}", f"zonereader-lots-{s}")
        )
        w_reads = (
            f"{root}/wallgrid",
            *((f"{r2000}/walls/weights.npz", f"{r2000}/walls/split_weights.npz") if s != s2000 else ()),
            f"{root}/lots",
        )
        out[f"zonereader-walls-{s}"] = Stage(
            f"zonereader-walls-{s}",
            command=("zonereader", "--series", s, "walls"),
            upstream=w_up,
            reads=w_reads,
            writes=(f"{root}/walls",),
            code=("sfzmaps.zonereader.walls",),
            gpu=False,
        )
    for s in line_ordered:
        root = f"data/zonereader/{s}"
        nbrs = tuple(nb for nb in paths.temporal_neighbours(s) if nb in line_pub)
        extra_reads = (
            ("inputs/zoning-2000/table-corrections.csv",)
            if s == s2000 else
            ("../docs/research/zoning-districts.csv", f"{r2000}/assemble/placement_weights.npz")
        )
        asm_up = (
            (f"zonereader-walls-{s}", *(f"zonereader-walls-{nb}" for nb in nbrs),
             f"zonereader-codenet-score-{s}")
            if s == s2000 else
            (f"zonereader-assemble-{s2000}", f"zonereader-walls-{s}",
             *(f"zonereader-walls-{nb}" for nb in nbrs), f"zonereader-codenet-score-{s}")
        )
        out[f"zonereader-assemble-{s}"] = Stage(
            f"zonereader-assemble-{s}",
            command=("zonereader", "--series", s, "assemble", "final"),
            upstream=asm_up,
            reads=(f"{root}/lots", f"{root}/page", f"{root}/prints/prints.parquet",
                   f"{root}/codenet", f"{root}/walls",
                   *(f"data/zonereader/{nb}/walls" for nb in nbrs),
                   *extra_reads,
                   *_present(f"inputs/zonereader-reviews/{s}.csv")),
            writes=(f"{root}/assemble",),
            code=("sfzmaps.zonereader.assemble",),
        )
    return out


def publish_stage(series: str, table: dict[str, Stage]) -> Stage:
    """`zonereader-publish-<S>`: publishes `data/out/<S>/districts/` from its zone-reader solve (and
    its period's height solve when present), with zero dependency on legacy OpenAI raw reads."""
    from sfzmaps.districts import solved
    from sfzmaps.districts.series import SERIES

    s = series
    if SERIES[s].role != "use":
        raise ValueError(f"{s} is not a zoning series: only a zoning map is published from a solve")
    height = _height_series(s)
    overrides = f"inputs/{s}/overrides.csv" if s == solved.SERIES else f"inputs/{s}"
    solve = [p.relative_to(config.PIPELINE_DIR).as_posix() for p in solved.solve_of(s).inputs()]
    height_solve = (
        [p.relative_to(config.PIPELINE_DIR).as_posix() for p in solved.solve_of(height).inputs()]
        if height else []
    )
    all_solve = [*solve, *height_solve]
    reads = (overrides, *((f"inputs/{height}",) if height else ()), "inputs/parks.csv", "inputs/park_maps.csv",
             "data/ref/parcels.parquet", "../docs/research/zoning-districts.csv", *all_solve)
    writers = [n for n, st in table.items() if any(_overlaps(r, o) for r in all_solve for o in st.writes)]
    missing = [r for r in all_solve if not any(_overlaps(r, o) for n in writers for o in table[n].writes)]
    if missing:
        raise ValueError(f"{s} is in districts.solved.SOLVED but no stage writes {', '.join(missing)}: add its "
                         "zonereader stages first (they write under solved.default_root)")
    return Stage(
        solved.stage_name(s),
        command=("zonereader", "publish", "--series", s),
        upstream=("refdata", *writers),
        reads=reads,
        writes=tuple(f"data/out/{s}/districts/{n}" for n in solved.PUBLISHED),
        code=("sfzmaps.districts.solved",),
    )


def seam_model_stage() -> Stage:
    """`seam-model`: train the learned pairwise conditional-logit + MRF seam model on CPU."""
    from sfzmaps import seam

    train_series = (seam.TRAIN_LABEL_SERIES, seam.TRAIN_BOUNDARY_SERIES)
    return Stage(
        "seam-model",
        command=("seam-model",),
        upstream=tuple(f"warp-{s}" for s in train_series),
        reads=(
            *(f"data/warp/{s}" for s in train_series),
            "inputs/page_kinds.csv",
            *(p for s in train_series for p in _present(f"inputs/{s}/duplicate_scans.csv")),
        ),
        writes=("data/stitch/seam_model.json",),
        code=("sfzmaps.seam",),
        all_cpus=True,
    )


def publish_tiles_stage(s: str) -> Stage:
    """`publish-<S>`: stitched ink & paper PMTiles, manifest, and review page from `data/warp/<S>`."""
    from sfzmaps.districts import solved
    from sfzmaps.districts.series import SERIES

    has_districts = SERIES[s].role == "use"
    upstream = (f"warp-{s}", f"render-{s}", "seam-model", *((solved.stage_name(s),) if s in solved.SOLVED else ()), "refdata")
    outs = tuple(f"data/out/{s}/{f}" for f in _tile_files(s))
    return Stage(
        f"publish-{s}",
        command=("tiles", "--year", s, "--with-paper"),
        upstream=upstream,
        reads=(f"data/warp/{s}", f"data/work/{s}", "data/stitch/seam_model.json", "inputs/page_kinds.csv",
               *_present(f"inputs/{s}/duplicate_scans.csv", f"inputs/{s}/reviews", f"inputs/{s}/pages"),
               *((f"data/out/{s}/districts",) if has_districts else ()),
               "data/ref/parcels.parquet", "src/sfzmaps/templates/review.html",
               "../pixi.toml", "../pixi.lock"),
        writes=outs,
        code=("sfzmaps.stitch", "sfzmaps.seam", "sfzmaps.manifest", "sfzmaps.reviewpage", "sfzmaps.tiles"),
        # Schedule multi-layer books (1964-1980, 1996-2000-su, 2000-digital-su) first to eliminate the tail
        priority=len(outs),
    )


def stages() -> dict[str, Stage]:
    """Every build stage in topological dependency order (`fetch` + `refdata` first, `shared` last)."""
    from sfzmaps.districts import solved
    from sfzmaps.districts.series import SERIES

    all_series = tuple(sorted(SERIES))
    use_series = tuple(s for s in all_series if SERIES[s].role == "use")

    out: dict[str, Stage] = {
        "fetch": Stage(
            "fetch",
            command=("fetch",),
            upstream=(),
            reads=(),
            writes=("data/raw",),
            code=("sfzmaps.sources.drive",),
        ),
        "refdata": Stage(
            "refdata",
            command=("refdata",),
            upstream=(),
            reads=(),
            writes=("data/ref",),
            code=("sfzmaps.sources.datasf",),
        ),
    }
    out.update(_placement_stages(all_series))
    out.update(_zonereader_stages())

    for s in use_series:
        if s in solved.SOLVED:
            st = publish_stage(s, out)
            out[st.name] = st

    out["today"] = Stage(
        "today",
        command=("districts", "--series", "today"),
        upstream=("refdata",),
        reads=("data/ref/parcels.parquet", "data/ref/zoning_current.parquet",
               "../docs/research/zoning-districts.csv", "inputs/parks.csv", "inputs/park_maps.csv"),
        writes=("data/out/today/districts",),
        code=("sfzmaps.districts.today", "sfzmaps.districts.assemble"),
    )

    out["seam-model"] = seam_model_stage()

    for s in all_series:
        out[f"publish-{s}"] = publish_tiles_stage(s)

    out["shared"] = Stage(
        "shared",
        command=("districts", "--shared"),
        upstream=("refdata", "today", *(solved.stage_name(s) for s in use_series if s in solved.SOLVED)),
        reads=(*(f"data/out/{s}/districts" for s in use_series),
               "data/out/today/districts", "data/ref", "inputs/park_maps.csv"),
        writes=("data/out/shared",),
        code=("sfzmaps.districts.shared",),
    )
    return out


def downstream(names: set[str], table: dict[str, Stage]) -> set[str]:
    """`names` plus every stage that (transitively) depends on one of them."""
    found = set(names)
    changed = True
    while changed:
        changed = False
        for st in table.values():
            if st.name not in found and found.intersection(st.upstream):
                found.add(st.name)
                changed = True
    return found


def upstream(names: set[str], table: dict[str, Stage]) -> set[str]:
    """`names` plus everything they (transitively) depend on."""
    found, todo = set(), list(names)
    while todo:
        n = todo.pop()
        if n not in found:
            found.add(n)
            todo.extend(table[n].upstream)
    return found


def plan_run(stale: set[str], targets: list[str] | None, table: dict[str, Stage],
             force: bool = False) -> list[str]:
    """Stages to run, in table order: stale ones and everything downstream of them; with `targets`,
    only those targets and their upstreams (`force`: include `targets` even if fresh)."""
    unknown = [t for t in targets or [] if t not in table]
    if unknown:
        raise ValueError(f"unknown stage(s): {', '.join(unknown)}; stages: {', '.join(table)}")
    run = downstream(set(stale) & set(table), table)
    if targets:
        run &= upstream(set(targets), table)
        if force:
            run |= set(targets)
    return [n for n in table if n in run]


# --- dvc.yaml --------------------------------------------------------------------------------

def stage_deps(st: Stage) -> list[str]:
    from sfzmaps import fresh

    files = [p.relative_to(config.PIPELINE_DIR).as_posix()
             for p in fresh.code_files(list(st.code), cut=frozenset(st.cut))]
    return sorted(files) + ["pyproject.toml", "uv.lock", *st.reads]


def stage_outs(st: Stage) -> list[str]:
    return [*st.writes, *st.git_writes]


def dvc_yaml() -> str:
    """`pipeline/dvc.yaml`, generated (`sfzmaps build --write-dvc-yaml`); a test keeps the committed file equal."""
    lines = ["# Generated by `sfzmaps build --write-dvc-yaml` from sfzmaps.build; don't edit.",
             "# Run builds with `uv run sfzmaps build` (parallel); `dvc repro` works too (serial).",
             "stages:"]
    for st in stages().values():
        lines += [f"  {st.name}:", f"    cmd: uv run --frozen sfzmaps stage {st.name}"]
        deps = stage_deps(st)
        if deps:
            lines += ["    deps:"] + [f"      - {d}" for d in deps]
        lines += ["    outs:"]
        for o in st.writes:
            lines += [f"      - {o}:", "          persist: true"]
        for o in st.git_writes:
            lines += [f"      - {o}:", "          cache: false", "          persist: true"]
    return "\n".join(lines) + "\n"


def dvc_yaml_path() -> Path:
    return config.PIPELINE_DIR / "dvc.yaml"


# --- sfzmaps stage ---------------------------------------------------------------------------

def stage_commands(name: str) -> list[list[str]]:
    return stage_commands_of(stages()[name])


def stage_commands_of(st: Stage) -> list[list[str]]:
    return [list(st.command)]


class StageFailed(Exception):
    pass


def _sfzmaps_exe() -> list[str]:
    exe = Path(sys.executable).with_name("sfzmaps")
    return [str(exe)] if exe.exists() else [sys.executable, "-m", "sfzmaps.cli"]


def run_stage(name: str, run: Callable[[list[str], dict], tuple[int, str]] | None = None) -> None:
    """Run one stage's command. Raises `StageFailed` on non-zero exit."""
    env = dict(os.environ)

    def default_run(argv: list[str], env: dict) -> tuple[int, str]:
        p = subprocess.Popen(_sfzmaps_exe() + argv, env=env, stderr=subprocess.PIPE, text=True)
        kept = []
        for line in p.stderr:
            sys.stderr.write(line)
            sys.stderr.flush()
            kept.append(line)
        return p.wait(), "".join(kept)

    run = run or default_run
    for argv in stage_commands(name):
        code, _ = run(argv, env)
        what = "sfzmaps " + " ".join(argv)
        if code != 0:
            raise StageFailed(f"{what} failed (exit {code})")


# --- sfzmaps build ---------------------------------------------------------------------------

def dvc(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(DVC + list(args), cwd=config.PIPELINE_DIR, check=check,
                          capture_output=True, text=True)


def stale_stages(status_json: str) -> set[str]:
    """Stage names from `dvc status --json` (keys may carry a dvc.yaml path prefix)."""
    data = json.loads(status_json or "{}")
    return {k.rsplit(":", 1)[-1] for k in data if not k.endswith(".dvc")}


def still_stale(name: str, run: Callable[..., subprocess.CompletedProcess] | None = None) -> tuple[bool, list[str]]:
    p = (run or dvc)("status", "--json", name, check=False)
    if p.returncode != 0:
        return True, []
    return name in stale_stages(p.stdout), changed_deps(p.stdout).get(name, [])


def changed_deps(status_json: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for k, items in json.loads(status_json or "{}").items():
        deps = [p for it in items if isinstance(it, dict) for p in (it.get("changed deps") or {})]
        out[k.rsplit(":", 1)[-1]] = sorted(deps)
    return out


_GUARD_PATHS = ("src", "inputs", "dvc.yaml", "pyproject.toml", "uv.lock", "../pixi.toml", "../pixi.lock")


def git_dirty(paths: tuple[str, ...] = (*_GUARD_PATHS, "artifacts")) -> list[str]:
    p = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=config.PIPELINE_DIR,
                       check=True, capture_output=True, text=True)
    return [line for line in p.stdout.splitlines() if line.strip()]


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.PIPELINE_DIR, check=True,
                          capture_output=True, text=True).stdout.strip()


@contextlib.contextmanager
def build_lock(path: Path | None = None):
    """One build per data folder at a time."""
    path = path or config.DATA_DIR / ".build.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another build holds {path}; wait for it to finish") from None
        yield


@dataclass
class BuildResult:
    ran: list[str]
    failed: dict[str, str]
    skipped: list[str]
    fresh: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failed and not self.skipped


def run_build(order: list[str], table: dict[str, Stage], jobs: int, *,
              run_stage: Callable[[str], None], commit: Callable[[str], None],
              guard: Callable[[], str | None] = lambda: None,
              recheck: Callable[[str], bool] | None = None, must_run: set[str] | None = None) -> BuildResult:
    """Run `order` up to `jobs` at once in dependency order, keeping GPU and all-CPU slots conflict-free."""
    todo = list(order)
    done: set[str] = set()
    failed: dict[str, str] = {}
    skipped: list[str] = []
    ran: list[str] = []
    fresh: list[str] = []
    stop: str | None = None
    check = set() if must_run is None or recheck is None else set(order) - set(must_run)

    def ready(n: str) -> bool:
        return all(u in done or u not in order for u in table[n].upstream)

    def blocked(n: str) -> bool:
        return any(u in failed or u in skipped for u in table[n].upstream)

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        running: dict[Future, str] = {}
        while todo or running:
            for n in [n for n in todo if blocked(n) or stop]:
                todo.remove(n)
                skipped.append(n)
            freed = False
            cpu_reserved = False
            ready_stages = sorted(
                (n for n in todo if ready(n)),
                key=lambda n: (not table[n].all_cpus, -table[n].priority),
            )
            for n in ready_stages:
                if len(running) >= max(1, jobs):
                    break
                st = table[n]
                gpu_busy = any(table[r].gpu for r in running.values())
                all_cpus_busy = any(table[r].all_cpus for r in running.values())
                cpu_busy = any(not table[r].gpu or table[r].all_cpus for r in running.values())
                if st.gpu and gpu_busy:
                    continue
                if st.all_cpus and cpu_busy:
                    cpu_reserved = True
                    continue
                if not st.gpu and (all_cpus_busy or cpu_reserved):
                    continue
                todo.remove(n)
                if n in check and not recheck(n):
                    fresh.append(n)
                    done.add(n)
                    freed = True
                    log.info("build: %s is up to date after its upstreams", n)
                    continue
                running[pool.submit(run_stage, n)] = n
                log.info("build: started %s", n)
            if freed:
                continue
            if not running:
                skipped.extend(todo)
                break
            finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fut in finished:
                n = running.pop(fut)
                err = fut.exception()
                if err is not None:
                    failed[n] = str(err)
                    log.error("build: %s failed: %s", n, err)
                    continue
                ran.append(n)
                stop = stop or guard()
                if stop:
                    failed[n] = f"not recorded: {stop}"
                    continue
                try:
                    commit(n)
                except Exception as e:  # noqa: BLE001 - reported with the rest of the build
                    failed[n] = f"ran, but recording it failed: {e}"
                    continue
                done.add(n)
                log.info("build: %s done", n)
    return BuildResult(ran, failed, skipped, fresh)


def require_toolchain(system_tools: bool) -> None:
    """Every system tool must come from the repository's pixi environment unless `system_tools`."""
    from sfzmaps import toolchain

    bad = toolchain.not_from_env()
    if not bad:
        return
    names = ", ".join(f"{t.name} ({t.path or 'missing'})" for t in bad)
    if system_tools:
        print(f"WARNING: --system-tools: building with tools outside pixi: {names}")
        return
    raise SystemExit(f"these tools aren't from the pixi environment: {names}\nRun the build "
                     "with `pixi run build`, or inside `pixi shell` (pipeline/README.md, Toolchain), "
                     "or pass --system-tools.")


def build(targets: list[str] | None, jobs: int, dry_run: bool, force: bool,
          system_tools: bool = False) -> int:
    """`sfzmaps build`: exit status."""
    table = stages()
    if not dvc_yaml_path().exists() or dvc_yaml_path().read_text() != dvc_yaml():
        raise SystemExit("pipeline/dvc.yaml is out of date: run `uv run sfzmaps build --write-dvc-yaml`")
    if not dry_run:
        require_toolchain(system_tools)
    dirty = git_dirty()
    if dirty and not dry_run:
        raise SystemExit("uncommitted changes in code or inputs; commit them first, so the build "
                         "records what it was built from:\n  " + "\n  ".join(dirty))
    with build_lock():
        st = dvc("status", "--json", check=False)
        if st.returncode != 0:
            raise SystemExit(f"dvc status failed:\n{st.stderr.strip()}")
        stale = stale_stages(st.stdout)
        order = plan_run(stale, targets, table, force)
        if not order:
            print("nothing to build: every stage is up to date")
            return 0
        must_run = (stale & set(order)) | (set(targets or []) if force else set())
        later = [n for n in order if n not in must_run]
        print(f"{'would build' if dry_run else 'building'} {len(order)} stage(s), "
              f"{jobs} at a time: {', '.join(order)}"
              + (f"\n  (of them, {', '.join(later)} only if still stale once their upstream stages have run)"
                 if later else ""))
        if dry_run:
            return 0
        head = git_head()
        logs = config.DATA_DIR / "build-logs"
        logs.mkdir(parents=True, exist_ok=True)

        from sfzmaps import fresh
        changed = changed_deps(st.stdout)

        n_cpus = os.cpu_count() or 4
        per_stage_threads = max(1, (n_cpus + max(1, jobs) - 1) // max(1, jobs))

        def one(name: str) -> None:
            st_obj = table[name]
            env = {**os.environ, fresh.CHANGED_DEPS_ENV: json.dumps(changed.get(name, [])),
                   SYSTEM_TOOLS_ENV: "1" if system_tools else "0"}
            if not st_obj.all_cpus and jobs > 1 and "SFZMAPS_STAGE_THREADS" not in env:
                env["SFZMAPS_STAGE_THREADS"] = str(per_stage_threads)
            with open(logs / f"{name}.log", "w") as f:
                p = subprocess.run(["uv", "run", "--frozen", "sfzmaps", "stage", name],
                                   cwd=config.PIPELINE_DIR, stdout=f, stderr=subprocess.STDOUT, env=env)
            if p.returncode != 0:
                tail = (logs / f"{name}.log").read_text().strip().splitlines()[-1:] or [""]
                raise StageFailed(f"exit {p.returncode}: {tail[0][:300]} (log: {logs / (name + '.log')})")

        def guard() -> str | None:
            if git_head() != head:
                return "HEAD moved during the build"
            if git_dirty(_GUARD_PATHS):
                return "code or inputs changed during the build"
            return None

        def commit(name: str) -> None:
            p = dvc("commit", "--force", name, check=False)
            if p.returncode != 0:
                raise RuntimeError(f"dvc commit: {p.stderr.strip()[-300:]}")

        def recheck(name: str) -> bool:
            again, deps = still_stale(name)
            changed[name] = deps
            return again

        t0 = time.monotonic()
        res = run_build(order, table, jobs, run_stage=one, commit=commit, guard=guard, recheck=recheck,
                        must_run=must_run)
        print(f"built {len(res.ran)} stage(s) in {(time.monotonic() - t0) / 60:.1f} min")
        git_updated = [o for n in res.ran for o in table[n].git_writes]
        if git_updated:
            print(f"updated git-tracked artifact(s): {', '.join(git_updated)} (commit alongside dvc.lock)")
        for n in res.fresh:
            print(f"up to date after its upstreams: {n}")
        for n, msg in res.failed.items():
            print(f"FAILED  {n}: {msg}")
        for n in res.skipped:
            print(f"skipped {n} (an upstream stage failed or the build stopped)")
        return 0 if res.ok else 1
