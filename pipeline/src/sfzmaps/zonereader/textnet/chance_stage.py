"""Per-series text-chance maps (`sfzmaps zonereader --series S text-chance`, stage `zonereader-text-chance-<series>`).

Scores every warped sheet of `paths.SERIES` with the shared text detector (`paths.TEXT_MODEL`) in one exclusive GPU
turn, writing `paths.TEXT_CHANCE_DIR/<sheet>.png` atomically under `paths.TEXT_DIR`."""
import logging
import time

import cv2
import torch

from sfzmaps import gpu
from sfzmaps.zonereader import grid, paths, runs
from sfzmaps.zonereader.textnet import data, predict, train

log = logging.getLogger(__name__)


def build_text_chance(device: str | None = None) -> dict:
    """The one detector's (`paths.TEXT_MODEL`) chance of text on every sheet of `paths.SERIES`, written atomically
    into `paths.TEXT_CHANCE_DIR/<sheet>.png` in one exclusive turn on the GPU."""
    device = device or train.default_device()
    names = paths.check_sheets()
    t0 = time.perf_counter()
    part = runs.fresh_folder(paths.TEXT_DIR)
    chances = part / paths.TEXT_CHANCE_DIR.name
    chances.mkdir()
    with gpu.gpu_turn(True, device):
        net = predict.load_model(paths.TEXT_MODEL, device)
        for name in names:
            ink = data.load_page(name) < grid.INK_BELOW
            if not cv2.imwrite(str(chances / f"{name}.png"), predict.chance(net, ink, device)):
                raise OSError(f"can't write {chances / f'{name}.png'}")
            log.info("%s scored (%.0f s)", name, time.perf_counter() - t0)
        del net
        if gpu.on_gpu(device):
            torch.mps.empty_cache()
    runs.replace_folder(part, paths.TEXT_DIR)
    return {"sheets": len(names), "device": device, "seconds": round(time.perf_counter() - t0, 1)}
