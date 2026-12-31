"""Today's zoning per parcel from DataSF zoning districts (3i4a-hu95)."""
from __future__ import annotations

from datetime import date

import geopandas as gpd
import pandas as pd

from sfzmaps.districts.categories import category_for


def _norm_zoning(zoning: gpd.GeoDataFrame, crs) -> gpd.GeoDataFrame:
    z = zoning.to_crs(crs)[["zoning", "zoning_sim", "geometry"]].copy()
    code = z["zoning"].where(z["zoning"].notna() & (z["zoning"].astype(str).str.strip() != ""),
                             z["zoning_sim"])
    z = gpd.GeoDataFrame({"code": code.astype(str).str.strip(), "geometry": z.geometry}, crs=crs)
    return z[z["code"].notna() & (z["code"] != "") & (z["code"].str.lower() != "none")]


def assign_today(parcels: gpd.GeoDataFrame, zoning: gpd.GeoDataFrame,
                 year: int | None = None) -> gpd.GeoDataFrame:
    """Code from the zoning polygon covering the largest share of each parcel."""
    year = year or date.today().year
    p = parcels[["blklot", "geometry"]].reset_index(drop=True)
    p["pid"] = p.index
    z = _norm_zoning(zoning, p.crs)
    ov = gpd.overlay(p[["pid", "geometry"]], z, how="intersection", keep_geom_type=False)
    ov["area"] = ov.geometry.area
    best = ov.sort_values("area", ascending=False).drop_duplicates("pid").set_index("pid")["code"]
    out = pd.DataFrame({"blklot": p["blklot"], "code": p["pid"].map(best)})
    out["category"] = [category_for(c, year) if isinstance(c, str) else "unknown"
                       for c in out["code"]]
    out["confidence"] = 1.0
    return out


def split_today_parcels(
    g: gpd.GeoDataFrame,
    zoning: gpd.GeoDataFrame,
    year: int | None = None,
) -> gpd.GeoDataFrame:
    """Split multi-zone parcels in `today` along DataSF's authoritative `Zoning Districts` (3i4a-hu95)
    polygons before dissolving into `districts.fgb` and overlaying in `shared`."""
    from sfzmaps.districts.solved import split_by_polygons

    if g.empty or zoning.empty:
        return g
    year = year or date.today().year
    keep_as_is = (g["category"] == "public") | g["code"].isna() | (g["code"].astype(str) == "")
    sub = g[~keep_as_is]
    if sub.empty:
        return g
    z = _norm_zoning(zoning, g.crs)
    if z.empty:
        return g
    cols = list(g.columns)
    split_sub = split_by_polygons(sub, z.geometry.to_numpy(), z["code"].to_numpy(dtype=str), year, fixed_conf=1.0)[cols]
    return gpd.GeoDataFrame(pd.concat([g[keep_as_is][cols], split_sub], ignore_index=True), geometry="geometry", crs=g.crs)
