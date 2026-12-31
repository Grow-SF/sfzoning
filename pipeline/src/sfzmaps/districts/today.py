"""Today's zoning per parcel from DataSF zoning districts (3i4a-hu95)."""
from __future__ import annotations

from datetime import date

import geopandas as gpd
import numpy as np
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
    polygons before dissolving into `districts.fgb` and overlaying in `shared`.

    Rejects 1–2 ft GIS edge-registration slivers using the same geometric rule as `_split_line_parcels`
    (>= 50% of the zoning polygon inside the parcel OR hydraulic thickness `2 * area / perim >= 4 ft`)."""
    import shapely
    from shapely import STRtree
    from shapely.ops import unary_union
    from sfzmaps.districts.solved import _polygonal_only, _valid
    from sfzmaps.zonereader import grid

    if g.empty or zoning.empty:
        return g
    year = year or date.today().year
    keep_as_is = (g["category"] == "public") | g["code"].isna() | (g["code"].astype(str) == "")
    sub = g[~keep_as_is].reset_index(drop=True)
    if sub.empty:
        return g

    z = _norm_zoning(zoning, g.crs)
    if z.empty:
        return g
    zg = _valid(z.geometry.to_numpy())
    zc = z["code"].to_numpy(dtype=str)
    z_areas = shapely.area(zg)
    lg = _valid(sub.geometry.to_numpy())

    tree = STRtree(zg)
    li, zi = tree.query(lg, predicate="intersects")
    if len(li) == 0:
        return g

    inter = shapely.intersection(lg[li], zg[zi])
    areas = shapely.area(inter)
    pos = areas > 0
    if not pos.any():
        return g
    li, zi, inter, areas = li[pos], zi[pos], inter[pos], areas[pos]
    perims = shapely.length(inter)
    real_ov = (areas >= 0.5 * z_areas[zi]) | ((perims > 0) & ((2.0 * areas / np.maximum(perims, 1e-6)) >= grid.FT_PER_PX))
    if not real_ov.any():
        return g
    li, zi, inter, areas = li[real_ov], zi[real_ov], inter[real_ov], areas[real_ov]

    ov = pd.DataFrame({"lot": li, "code": zc[zi], "area": areas})
    qual = ov.groupby(["lot", "code"], as_index=False)["area"].sum()
    counts = qual.groupby("lot")["code"].nunique()
    split_lots = set(counts[counts >= 2].index.tolist())
    if not split_lots:
        return g

    by_lot_idx: dict[int, list[int]] = {}
    for k, lot_i in enumerate(li.tolist()):
        if lot_i in split_lots:
            by_lot_idx.setdefault(lot_i, []).append(k)

    out_rows: list[dict] = []
    for row_i in range(len(sub)):
        base_row = sub.iloc[row_i].to_dict()
        if row_i not in split_lots:
            out_rows.append(base_row)
            continue
        g_valid = _polygonal_only(lg[row_i])
        if g_valid is None or g_valid.is_empty:
            out_rows.append(base_row)
            continue

        geoms_by_c: dict[str, list] = {}
        for k in by_lot_idx.get(row_i, []):
            geoms_by_c.setdefault(str(zc[zi[k]]), []).append(inter[k])
        pieces: list[tuple[str, object]] = []
        for c in sorted(geoms_by_c):
            u = _polygonal_only(shapely.make_valid(unary_union(geoms_by_c[c])))
            if u is not None and not u.is_empty and u.area >= 1.0:
                pieces.append((c, u))
        if len(pieces) < 2:
            out_rows.append(base_row)
            continue

        covered = unary_union([pg for _, pg in pieces])
        rem = _polygonal_only(shapely.make_valid(shapely.difference(g_valid, covered)))
        if rem is not None and not rem.is_empty and rem.area >= 1.0:
            piece_geoms = [pg for _, pg in pieces]
            for rp in [p for p in shapely.get_parts(rem) if p.geom_type == "Polygon" and not p.is_empty]:
                sh = [float(shapely.length(shapely.intersection(rp, pg))) for pg in piece_geoms]
                tgt = int(np.argmax(sh)) if max(sh) > 0 else int(
                    np.argmin([float(shapely.distance(rp, pg)) for pg in piece_geoms])
                )
                merged = _polygonal_only(shapely.make_valid(unary_union([piece_geoms[tgt], rp])))
                if merged is not None and not merged.is_empty:
                    piece_geoms[tgt] = merged
            pieces = [(c, pg) for (c, _), pg in zip(pieces, piece_geoms)]

        if len(pieces) < 2 or sum(pg.area for _, pg in pieces) < 0.99 * g_valid.area:
            out_rows.append(base_row)
            continue

        for c, pg in pieces:
            r_new = dict(base_row)
            r_new["code"] = c
            r_new["category"] = category_for(c, year)
            r_new["confidence"] = 1.0
            r_new["geometry"] = pg
            out_rows.append(r_new)

    cols = list(g.columns)
    split_sub = gpd.GeoDataFrame(out_rows, geometry="geometry", crs=g.crs)[cols]
    return gpd.GeoDataFrame(pd.concat([g[keep_as_is][cols], split_sub], ignore_index=True), geometry="geometry", crs=g.crs)
