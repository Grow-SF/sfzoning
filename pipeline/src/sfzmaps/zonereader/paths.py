"""Where the zone reader's per-series stages and shared models read and write.

Every series lives at `data/zonereader/<series>/` (`zonereader_dir`), including `2000-digital-zoning`, with no
per-series path special cases.  Shared cross-series models (`boundary/`, `codenet/`, `pattern/`) sit directly under
`data/zonereader/`.

The zone reader runs one series at a time: SERIES, `2000-digital-zoning` unless `SFZMAPS_ZONEREADER_SERIES` names
another (`sfzmaps zonereader --series S` sets it and re-execs so every module and subprocess sees the same series)."""
import os
from pathlib import Path

from sfzmaps import config, inputs

SERIES_ENV = "SFZMAPS_ZONEREADER_SERIES"
SERIES_2000 = "2000-digital-zoning"
SERIES_2000_HEIGHT = "2000-digital-height"
SERIES = os.environ.get(SERIES_ENV) or SERIES_2000
QUARTERS = ("nw", "ne", "sw", "se")
OCR_FOLDS = ("f0", "f1", "f2", "f3")

# 2000-digital-zoning (`zoning`) and 2000-digital-height (`height_lim`) carry April 2000 ground-truth codes.
TABLE_SERIES = (SERIES_2000, SERIES_2000_HEIGHT)
TABLE_SCORED_SERIES = (SERIES_2000, "1996-2000-zoning", SERIES_2000_HEIGHT, "1996-2000-height")

# All 18 maps in scope: 4 pattern maps + 10 line zoning maps + 4 line height maps.
PATTERN_SERIES = ("1921", "1929", "1935", "1948")
LINE_ZONING_SERIES = (
    "1960", "1964", "1968", "1972", "1975", "1980",
    "1980-1990-zoning", "1990-1996-zoning", "1996-2000-zoning", SERIES_2000,
)
HEIGHT_SERIES = (
    "1980-1990-height", "1990-1996-height", "1996-2000-height", "2000-digital-height",
)
LINE_SERIES = (*LINE_ZONING_SERIES, *HEIGHT_SERIES)
ALL_SERIES = (*PATTERN_SERIES, *LINE_SERIES)

# Chronological chains for uncertainty-gated temporal consistency (never crossing between zoning/height/pattern).
TEMPORAL_CHAINS: tuple[tuple[str, ...], ...] = (
    PATTERN_SERIES,
    LINE_ZONING_SERIES,
    HEIGHT_SERIES,
)

# All 18 series built by `sfzmaps build` in dvc.yaml (4 pattern + 10 line zoning + 4 line height).
PUBLISHED_SERIES = ALL_SERIES


def is_2000() -> bool:
    """The series being read is the 2000 map, whose own April 2000 table fits learn from."""
    return SERIES == SERIES_2000


def is_pattern(series: str | None = None) -> bool:
    """Whether `series` (default SERIES) is a fill-pattern map (1921..1948)."""
    return (series or SERIES) in PATTERN_SERIES


def is_height(series: str | None = None) -> bool:
    """Whether `series` (default SERIES) is a height-and-bulk line map."""
    return (series or SERIES) in HEIGHT_SERIES


def has_table() -> bool:
    """The series being read loads the April 2000 table's codes (TABLE_SERIES: the 2000 map alone)."""
    return SERIES in TABLE_SERIES


def temporal_neighbours(series: str | None = None) -> tuple[str, ...]:
    """Chronologically adjacent series in the same map family (prev and/or next) for gated temporal blending."""
    s = series or SERIES
    for chain in TEMPORAL_CHAINS:
        if s in chain:
            i = chain.index(s)
            out = []
            if i > 0:
                out.append(chain[i - 1])
            if i + 1 < len(chain):
                out.append(chain[i + 1])
            return tuple(out)
    return ()


ZONEREADER_ROOT = config.DATA_DIR / "zonereader"
FIND_SHEETS_DIR = config.DATA_DIR / "find" / "runs" / "all-pieces" / "sheets"


def zonereader_dir(series: str) -> Path:
    """Per-series zone-reader root: uniformly `data/zonereader/<series>` for every series."""
    return ZONEREADER_ROOT / series


# Per-series directories (identical layout for every series, including 2000-digital-zoning).
ZONEREADER_DIR = zonereader_dir(SERIES)
PAGE_DIR = ZONEREADER_DIR / "page"
LOTS_DIR = ZONEREADER_DIR / "lots"
PRINTS_DIR = ZONEREADER_DIR / "prints"
CODENET_DIR = ZONEREADER_DIR / "codenet"
PATTERN_DIR = ZONEREADER_DIR / "pattern"
WALLGRID_DIR = ZONEREADER_DIR / "wallgrid"


def wallgrid_dir(series: str | None = None) -> Path:
    """Persisted `WallMapNet` 2D wall-grid folder for `series` (default `SERIES`)."""
    return zonereader_dir(series or SERIES) / "wallgrid"

# Shared cross-series learned model directories under ZONEREADER_ROOT.
BOUNDARY_MODEL_DIR = ZONEREADER_ROOT / "boundary"
CODENET_MODEL_DIR = ZONEREADER_ROOT / "codenet"
INKNET_MODEL_DIR = ZONEREADER_ROOT / "inknet"
PATTERN_MODEL_DIR = ZONEREADER_ROOT / "pattern"

TABLE_DIR = config.INPUTS_DIR / "zoning-2000"
REVIEWS_DIR = config.INPUTS_DIR / "zonereader-reviews"


def sheet_names(series: str | None = None) -> list[str]:
    """Placed sheets of `series` (default SERIES) belonging to its map family (`height` for height series,
    `zoning` for zoning series), filtered via `inputs/page_kinds.csv` and excluding `duplicate_scans.csv`."""
    ser = series or SERIES
    root = config.DATA_DIR / "warp" / ser
    if not root.is_dir():
        return []
    placed = sorted(d.name for d in root.iterdir() if (d / "transform.json").is_file())
    if not placed:
        return []
    dups = inputs.duplicate_scan_sheets(ser)
    mt = inputs.map_types(ser)
    want = "height" if is_height(ser) else "zoning"
    return [sh for sh in placed if sh not in dups and mt.get(sh, want) == want]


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
