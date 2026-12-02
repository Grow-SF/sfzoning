"""Which series are placed by the stitch, and where a series' placed sheets are (design §2, §5, §8).

A series in `SWITCHED` is placed by the stitch: `sfzmaps place series` (stage `warp-<series>`) writes its sheets to
`data/warp/<series>/<sheet>/`, and the old per-sheet warp (`sfzmaps warp`) never touches it.  Every other series keeps
the per-sheet warp.  `TRAINING_SERIES` is the map the placement's reference is measured on (`place.reference`): its
crossings are read too, so the shared stages read `placed_series()`, the switched series and it.

`placement_root` / `sheet_folder`: where the readers of a series' placed sheets (the tile layer, the manifest) find
them, `data/warp` for a switched series and `data/work` for the others.

This module imports only `config`: the stage table (`sfzmaps.build`) and the tile layer read it, and none of the
placement's stages imports it.
"""
from pathlib import Path

from sfzmaps import config

# engineering: the switch itself (design §2): the series placed by the stitch; 1921 first, then the owner's next
# series up through 1948 (2026-12-01), each shown on the map for his approval; 1960 added 2026-12-02 (the first
# series of the 13-sheet zoning map); 1964, 1968, 1972, 1975 and 1980 added 2026-12-02 (the later editions of that
# map: of the pages their books bind, only those typed `zoning` in inputs/page_kinds.csv are placed)
SWITCHED: frozenset[str] = frozenset({"1921", "1929", "1935", "1948", "1960", "1964", "1968", "1972", "1975", "1980"})
# decision (the coordinator's, 2026-12-01, so the build can run: at its own resolution 1929's whole needs about 97 GB,
# more than this machine's 64 GB): every switched series' stitched whole is warped at ONE ground resolution, the one
# this series' whole has by its own rule (`whole.frame_ft` over its sheets' rough starts, computed at run time by
# `place.stage.whole_resolution`); this series' own whole is placed as before.  `sfzmaps place series` hands it to
# the stage (the stage's code does not import this module); `build._placement_stages` declares its crossings and
# frame cuts as every other switched series' `warp-<S>` inputs.  It must be in SWITCHED (a test keeps it there).
WHOLE_FT_SERIES = "1921"
# measure-definition: the map the reference's allowances and stretch are measured on, with data/warp as truth (design
# call 7); the same series as `place.reference.TRAINING_SERIES` (a test keeps them equal)
TRAINING_SERIES = "2000-digital-zoning"


def placed_series() -> tuple[str, ...]:
    """The series whose street crossings are read (stage `streets-<series>`) and whose frame cuts are predicted (stage
    `frame`): the switched series and the training series, sorted."""
    return tuple(sorted(SWITCHED | {TRAINING_SERIES}))


def placement_root(series: str) -> Path:
    """The folder holding `<series>/<sheet>/` with a sheet's placed rasters and footprint: `data/warp` for a switched
    series, `data/work` for every other."""
    return config.DATA_DIR / "warp" if series in SWITCHED else config.WORK_DIR


def sheet_folder(series: str, sheet: str) -> Path:
    """A sheet's placed folder, `placement_root(series)/<series>/<sheet>`."""
    return placement_root(series) / series / sheet
