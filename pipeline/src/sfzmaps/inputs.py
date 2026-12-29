"""Hand-made pipeline inputs, kept in git under pipeline/inputs/ (config.INPUTS_DIR).

Everything a person decides lives here, beside the code, so every checkout has it; data/ holds
only what the pipeline can rebuild. Per series, inputs/<series>/:

  reviews/<sheet>.json   a reviewed fit (written by the editor): GCPs, status, smoothing
  seeds/<sheet>.json     a pinned rough fit ({"transform": ...}), used instead of the automatic
                         rough fit; refine still runs from it. For sheets placed by matching
                         another edition (crossref) or by hand-guided seeding.
  pages/<sheet>.json     hand-made page overrides (e.g. {"kind": "text"})
  overrides.csv          zoning corrections (blklot,block,code), applied by districts

and inputs/parks.csv (name,blklot,since,source), San Francisco's park lots with the year each
became a park: category `public` in every series whose year is `since` or later, whatever the map
zones them; earlier series keep the map's zoning (owner's decision, 2026-11-02). The optional last
column `public_since` is the year the land became public when that was before it became a park (the
Presidio: an Army post from 1776): `public` from then, counted as a park only from `since`.
Candidates come from `sfzmaps parks` (sfzmaps.parks); a park without a documented year is left out.

inputs/park_maps.csv (name,blklot,series) is generated, not hand-made (`sfzmaps parks --maps`):
the first zoning map showing each park lot of the reference data as public. That lot is a park
from that map on; with a `since` too, from the earlier of the two (assemble.park_starts).
"""
from __future__ import annotations

import csv
from pathlib import Path

from sfzmaps import config

MAP_TYPES = ("zoning", "height", "su", "ssd", "pd", "cz")


def series_dir(series: str) -> Path:
    return config.INPUTS_DIR / series


def review_path(series: str, sheet_id: str) -> Path:
    return series_dir(series) / "reviews" / f"{sheet_id}.json"


def seed_path(series: str, sheet_id: str) -> Path:
    return series_dir(series) / "seeds" / f"{sheet_id}.json"


def page_patch_path(series: str, sheet_id: str) -> Path:
    return series_dir(series) / "pages" / f"{sheet_id}.json"


def overrides_path(series: str) -> Path:
    return series_dir(series) / "overrides.csv"


def label_fixes_path(series: str) -> Path:
    return series_dir(series) / "label_fixes.csv"


def parks_path() -> Path:
    return config.INPUTS_DIR / "parks.csv"


def park_maps_path() -> Path:
    return config.INPUTS_DIR / "park_maps.csv"


def map_types(series: str) -> dict[str, str]:
    """`{sheet: map_type}` from `inputs/page_kinds.csv` for `series` (empty if file/column absent)."""
    p = config.INPUTS_DIR / "page_kinds.csv"
    if not p.is_file():
        return {}
    out: dict[str, str] = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("series") == series:
                mt = (r.get("map_type") or "").strip()
                if mt:
                    out[r["sheet"]] = mt
    return out


def duplicate_scan_sheets(series: str) -> set[str]:
    """Set of duplicate sheet IDs from `inputs/<series>/duplicate_scans.csv` (empty if file absent)."""
    p = series_dir(series) / "duplicate_scans.csv"
    if not p.is_file():
        return set()
    with open(p, newline="") as f:
        return {r["sheet"].strip() for r in csv.DictReader(f) if (r.get("sheet") or "").strip()}
