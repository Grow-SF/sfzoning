"""Where the walls and the assemble stage read and write: the stages' folders, the experiments' (each in its own folder,
never a stage's output), the hand-review constraints, and building a folder afresh."""
import os
import shutil
from pathlib import Path

from sfzmaps import config
from sfzmaps.zonereader import paths

WALLS_DIR = paths.ZONEREADER_DIR / "walls"
ASSEMBLE_DIR = paths.ZONEREADER_DIR / "assemble"
EXPERIMENTS_DIR = paths.ZONEREADER_DIR / "experiments"
FINAL_RUN = "final"
WALLS_PREFIX = "walls-"

ASSEMBLE_PRINTS_FILE = paths.PRINTS_DIR / "prints.parquet"
SCORING_PRINTS_FILE = paths.PRINTS_DIR / "prints.parquet"

# The owner's hand labels for the 2000 map (leader arrow endpoints and code fixes for CodeNet training).
LABEL_FIXES = config.INPUTS_DIR / "hand-labels-2000" / "label_fixes.csv"


def assemble_dir(run: str) -> Path:
    """The folder of an assemble run: ASSEMBLE_DIR for the stage's run (FINAL_RUN), EXPERIMENTS_DIR/<run> for any
    other.  A name starting with WALLS_PREFIX is refused: those folders hold walls fitted as experiments."""
    if not run or "/" in run or run.startswith("."):
        raise ValueError(f"{run!r} is not a run name")
    if run.startswith(WALLS_PREFIX):
        raise ValueError(f"{run!r} is not a run name: {WALLS_PREFIX}* folders hold experiments' walls")
    return ASSEMBLE_DIR if run == FINAL_RUN else EXPERIMENTS_DIR / run


def check_final(run: str, walls_dir=None, true_borders: bool = False) -> None:
    """The stage's run (FINAL_RUN) is assembled only with the stage's own walls (WALLS_DIR) and never
    as the ceiling check: refuse it with other walls or with the true borders."""
    if run == FINAL_RUN and (walls_dir is not None or true_borders):
        raise ValueError(f"the run {FINAL_RUN!r} is the zonereader-assemble stage's: assemble it without --walls and "
                         "--true-borders, or give the experiment another name")


def fresh_folder(folder: Path) -> Path:
    """An empty folder beside `folder` (.<name>.part) to build its next contents in, for `replace_folder`."""
    part = Path(folder).with_name(f".{Path(folder).name}.part")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    return part


def replace_folder(part: Path, folder: Path) -> None:
    """Put the folder `part` (from `fresh_folder`) in the place of `folder`: renamed over it atomically."""
    folder = Path(folder)
    old = folder.with_name(f".{folder.name}.old.{os.getpid()}")
    if folder.exists():
        os.replace(folder, old)
    os.replace(part, folder)
    shutil.rmtree(old, ignore_errors=True)
