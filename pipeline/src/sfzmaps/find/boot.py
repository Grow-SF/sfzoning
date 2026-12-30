"""Pass-1 bootstrap placements & lot labels for `find-model` (stage `find-boot-labels`).

Breaks the `find-model <-> warp` cycle without sacrificing accuracy:
  1. `find-boot-model` trains a Pass-1 street finder on the 36 hand-labelled crops (`--no-resize`).
  2. `find-boot-labels` (this module) runs Pass-1 street crossings and transforms-only coupled
     placements (no GeoTIFF warping) for the 15 hand-crop + lot-labelled series into
     `data/find/boot/`, then generates the 7 lot-labelled training sheets into `data/find/labels/`.
  3. `find-model` trains `data/find/runs/all-pieces/model.pt` with `resize=True` on both the
     36 hand crops and the 7 lot-labelled sheets, reading placements from `data/find/boot/warp/`.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

from sfzmaps import config
from sfzmaps.find import data as find_data, lotlabels
from sfzmaps.place import streets, warp

log = logging.getLogger(__name__)


def run_boot_labels(device: str | None = None, *, root: Path | None = None) -> None:
    """Run Pass-1 streets + transforms-only placement for `BOOT_SERIES`, then build `TRAIN_SHEETS` lot labels."""
    data_root = Path(root) if root is not None else config.DATA_DIR
    boot_root = data_root / "find" / "boot"
    model_path = data_root / "find" / "runs" / "boot" / "model.pt"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"{model_path}: no Pass-1 boot model; run `sfzmaps build find-boot-model` first"
        )
    t0 = time.perf_counter()
    for s in find_data.BOOT_SERIES:
        ts = time.perf_counter()
        found = streets.streets_series(s, root=boot_root, device=device, run="boot", model_path=model_path)
        warp.place_series(
            s, out_root=boot_root, streets_root=boot_root / "streets", write_rasters=False,
        )
        log.info("boot-place %s: %d sheets placed in %.1f s", s, len(found), time.perf_counter() - ts)

    by_series: dict[str, list[str]] = {}
    for s, sh in find_data.TRAIN_SHEETS:
        by_series.setdefault(s, []).append(sh)
    for s, sheets in by_series.items():
        lotlabels.make_ground(s)
        for sh in sheets:
            lab = lotlabels.sheet_labels((s, sh), which="boot")
            log.info("boot-labels %s/%s: sigma %.3f px, %d cuts", s, sh, lab["sigma"], len(lab["cuts"].weight))
    log.info("find-boot-labels finished in %.1f s", time.perf_counter() - t0)
