"""Parcel loading and era-year resolution shared across district publishing, placement, and the zone reader."""
from __future__ import annotations

import geopandas as gpd

from sfzmaps import config
from sfzmaps.districts.series import SERIES

MEDIUM = 0.6
COLUMNS = ["blklot", "code", "height_code", "confidence", "source_sheet"]


def load_parcels(year: float | None = None, *, every: bool = False) -> gpd.GeoDataFrame:
    """Today's lots (DataSF's active parcels); with `year`, the lots of that year instead
    (districts/lots.py: retired lots back, their successors out); with `every`, all lots ever
    recorded (to look up any lot's place)."""
    p = gpd.read_parquet(config.REF_DIR / "parcels.parquet")
    if every:
        return p.reset_index(drop=True)
    if year is None:
        return p[p["active"]].reset_index(drop=True)
    from sfzmaps.districts import lots

    t = lots.lives().set_index("blklot").reindex(p["blklot"].astype(str))
    return p[lots.valid_in(t.reset_index(), year + 0.5)].reset_index(drop=True)


def series_year(series: str) -> float | None:
    """The year whose lots a series is read and published on (None: today's lots)."""
    info = SERIES.get(series)
    return None if info is None or series == "today" else float(info.year)
