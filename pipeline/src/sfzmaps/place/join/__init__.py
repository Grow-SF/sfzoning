"""Stitch a series' scanned zoning-map sheets into one citywide frame.

Run from the CLI:
    uv run --project pipeline python -m sfzmaps.place.join <series>
"""
from __future__ import annotations

from . import anchor, match, run, solve
from .run import join_series, load_placement

__all__ = ["anchor", "join_series", "load_placement", "match", "run", "solve"]
