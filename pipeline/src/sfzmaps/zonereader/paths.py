"""Where the zone reader's per-series stages and shared models read and write.

Every series lives at `data/zonereader/<series>/` (`zonereader_dir`), including `2000-digital-zoning`, with no
per-series path special cases.  Shared cross-series models (the text detector, test scores, and the 2000 transfer
models) sit directly under `data/zonereader/`.

The zone reader runs one series at a time: SERIES, `2000-digital-zoning` unless `SFZMAPS_ZONEREADER_SERIES` names
another (`sfzmaps zonereader --series S` sets it and re-execs so every module and subprocess sees the same series)."""
import os

from sfzmaps import config

SERIES_ENV = "SFZMAPS_ZONEREADER_SERIES"
SERIES_2000 = "2000-digital-zoning"
SERIES = os.environ.get(SERIES_ENV) or SERIES_2000
QUARTERS = ("nw", "ne", "sw", "se")

# Only 2000-digital-zoning carries April 2000 ground-truth codes in table.parquet for model fitting.
TABLE_SERIES = (SERIES_2000,)
TABLE_SCORED_SERIES = (SERIES_2000, "1996-2000-zoning")

# The pattern maps: districts are fill patterns keyed to a legend, with no printed codes.
PATTERN_SERIES = ("1921", "1929", "1935", "1948")

# The series currently published via `districts/solved.py` (2000 plus the 3 transfer series built in dvc.yaml).
TRANSFER_SERIES = ("1980-1990-zoning", "1990-1996-zoning", "1996-2000-zoning")
PUBLISHED_SERIES = (SERIES_2000, *TRANSFER_SERIES)


def is_2000() -> bool:
    """The series being read is the 2000 map, whose own April 2000 table fits learn from."""
    return SERIES == SERIES_2000


def has_table() -> bool:
    """The series being read loads the April 2000 table's codes (TABLE_SERIES: the 2000 map alone)."""
    return SERIES in TABLE_SERIES


ZONEREADER_ROOT = config.DATA_DIR / "zonereader"


def zonereader_dir(series: str):
    """Per-series zone-reader root: uniformly `data/zonereader/<series>` for every series."""
    return ZONEREADER_ROOT / series


def _pages(prefix: str, numbers) -> tuple[str, ...]:
    return tuple(f"{prefix}{i:02d}" for i in numbers)


# The text detector's training and test maps (fixed sheet lists match saved Terra reads so dvc.yaml is data-free).
TEXT_TRAIN_SERIES = ("2000-digital-zoning", "1980-1990-zoning", "1990-1996-zoning", "1960", "1964", "1968")
TEXT_TEST_SERIES = ("1980", "1972", "1975")
TEXT_SHEETS: dict[str, tuple[str, ...]] = {
    "2000-digital-zoning": _pages("2000-digital-zoning-p", range(1, 14)),
    "1980-1990-zoning": _pages("1980-1990-zoning-p", range(1, 14)),
    "1990-1996-zoning": _pages("1990-1996-zoning-p", range(22, 34)),     # 12 of its 33 pages
    "1960": tuple(str(i) for i in range(1, 14)),
    "1964": _pages("20180102105639444-p", range(2, 18)),
    "1968": _pages("20180102110513967-p", range(2, 22)),
    "1980": _pages("20180102115319417-p", [*range(2, 32), 33, 34]),
    "1972": _pages("20180102113004574-p", [*range(1, 30), 31]),
    "1975": _pages("20180102114142444-p", [*range(2, 31), 32]),
}

# Per-series directories (identical layout for every series, including 2000-digital-zoning).
ZONEREADER_DIR = zonereader_dir(SERIES)
PAGE_DIR = ZONEREADER_DIR / "page"
LOTS_DIR = ZONEREADER_DIR / "lots"
PRINTS_DIR = ZONEREADER_DIR / "prints"
TEXT_DIR = ZONEREADER_DIR / "text"
TEXT_CHANCE_DIR = TEXT_DIR / "chance"
LABELS_DIR = ZONEREADER_DIR / "labels"

# Shared cross-series model and evaluation directories under ZONEREADER_ROOT.
TEXT_MODEL_DIR = ZONEREADER_ROOT / "text"
TEXT_MODEL = TEXT_MODEL_DIR / "model.pt"
TEXT_SCORES_DIR = ZONEREADER_ROOT / "text-scores"
TRANSFER_DIR = ZONEREADER_ROOT / "models-2000"

TABLE_DIR = config.INPUTS_DIR / "zoning-2000"
SAVED_ANSWERS = config.PIPELINE_DIR / "saved-reads" / "answers"


def sheet_names(series: str | None = None) -> list[str]:
    """The sheets of `series` (default SERIES) the warp placed: folders of data/warp/<series> with transform.json,
    sorted by name."""
    root = config.DATA_DIR / "warp" / (series or SERIES)
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir() if (d / "transform.json").is_file())


def check_sheets() -> list[str]:
    """The placed sheets of SERIES, verified non-empty (and matching SHEETS when pinned in tests)."""
    placed = sheet_names()
    if SHEETS is not None:
        expected = list(SHEETS)
        if placed != expected:
            extra, missing = sorted(set(placed) - set(expected)), sorted(set(expected) - set(placed))
            raise ValueError(f"the warp placed {len(placed)} sheets of {SERIES}, not the {len(expected)} of "
                             f"sfzmaps.zonereader.paths.SHEETS (placed but not listed: {', '.join(extra) or 'none'}; "
                             f"listed but not placed: {', '.join(missing) or 'none'}): run the warp-{SERIES} stage")
        return expected
    if not placed:
        raise ValueError(f"the warp placed 0 sheets of {SERIES}: run the warp-{SERIES} stage")
    return placed


# Optional expected sheet list (None = accept whatever warp-<SERIES> placed; tests may pin a tuple).
SHEETS: tuple[str, ...] | None = None
