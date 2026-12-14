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


# Per-series directories (identical layout for every series, including 2000-digital-zoning).
ZONEREADER_DIR = zonereader_dir(SERIES)
PAGE_DIR = ZONEREADER_DIR / "page"
LOTS_DIR = ZONEREADER_DIR / "lots"
PRINTS_DIR = ZONEREADER_DIR / "prints"
LABELS_DIR = ZONEREADER_DIR / "labels"
BOUNDARY_MAPS_DIR = ZONEREADER_DIR / "boundary"

# Shared cross-series model directories under ZONEREADER_ROOT and finder reads.
BOUNDARY_MODEL_DIR = ZONEREADER_ROOT / "boundary"
TRANSFER_DIR = ZONEREADER_ROOT / "models-2000"
FIND_SHEETS_DIR = config.DATA_DIR / "find" / "runs" / "all-pieces" / "sheets"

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
