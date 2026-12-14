"""The text detector, as its build stage makes it (`sfzmaps zonereader text`, stage `zonereader-text`): DEFAULT_RECIPE
trained on every sheet Terra read of the training maps (`paths.TEXT_TRAIN_SERIES`), the validation area included.
Per-series text-chance maps are scored uniformly for every series (including 2000) by `zonereader-text-chance-<series>`.

Writes `data/zonereader/text/model.pt` (`paths.TEXT_MODEL_DIR`), built atomically via `runs.fresh_folder` and
`runs.replace_folder`."""
import logging
import time

from sfzmaps import gpu
from sfzmaps.zonereader import paths, runs
from sfzmaps.zonereader.textnet import data, train

log = logging.getLogger(__name__)

# The recipe the detector trains with, chosen by trials with the validation area held out (`trial`).
DEFAULT_RECIPE = train.Recipe(iterations=4000, pct_start=0.1, ink_only="ink+1px", half_size=True, prefetch=True)


def build_text(recipe: train.Recipe | None = None, device: str | None = None, seed: int = 0) -> dict:
    """Train the detector by `recipe` (None: DEFAULT_RECIPE) on `device` (None: `train.default_device()`) and save
    `paths.TEXT_MODEL` atomically under `paths.TEXT_MODEL_DIR`."""
    recipe = DEFAULT_RECIPE if recipe is None else recipe
    device = device or train.default_device()
    seconds = {}
    t0 = time.perf_counter()
    sheets = data.load_sheets(paths.TEXT_TRAIN_SERIES, hold_out_validation=False, placement=False)
    trained = len(sheets)
    seconds["load"] = time.perf_counter() - t0
    log.info("%d sheets of %d maps read (%.0f s)", trained, len(paths.TEXT_TRAIN_SERIES), seconds["load"])
    part = runs.fresh_folder(paths.TEXT_MODEL_DIR)
    with gpu.gpu_turn(True, device):
        log.info("training on %s", device)
        t0 = time.perf_counter()
        net = train.fit(sheets, recipe, device, seed)
        train.save_model(part / paths.TEXT_MODEL.name, net, recipe, device, seed)
        seconds["train"] = time.perf_counter() - t0
    runs.replace_folder(part, paths.TEXT_MODEL_DIR)
    return {"iterations": recipe.iterations, "device": device, "trained_on": trained, "seconds": seconds}
