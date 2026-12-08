"""Which of a series' pages have a placement (`data/warp/<series>/<sheet>/transform.json` and the correction it names):
the one answer for which pages the text work that needs placements reads (the text detector's scores and trials, the
code reader's detectors: `solver.textnet`; the other pages are left out) and for the stage table that declares their
files (`sfzmaps.build`).

A series placed by the stitch (`switch.SWITCHED`) has a placement for the sheets the stitch places: its zoning pages
less its duplicate scans (`find.pages.series_sheets`); its other pages (height, special use, sign districts) have none.
Every other series is placed by the per-sheet warp, which places every page.  A page this calls placed must have its
placement: a missing file fails where it is read, never taken for "not placed".

It imports the page tables (`find.pages`) and the switch, nothing of the placement's stages.
"""
from pathlib import Path

from sfzmaps.find import pages
from sfzmaps.place import switch


def placed_sheets(series: str, sheets, inputs: Path | None = None) -> tuple[str, ...]:
    """Those of `sheets` (pages of `series`) that have a placement (see the module), in their order; the page tables
    read from `inputs` (by default config.INPUTS_DIR; the stage table passes the tree's own, `build`)."""
    if series not in switch.SWITCHED:
        return tuple(sheets)
    stitched = set(pages.series_sheets(series, inputs))
    return tuple(s for s in sheets if s in stitched)
