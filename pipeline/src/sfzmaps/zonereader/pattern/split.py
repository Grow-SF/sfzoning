"""Lightweight Option-B multi-zone large-parcel splitter for 1921-1948 pattern maps.

Kept separate from `pattern.infer` (no torch/search/MRF imports) so `districts.solved` does not pull
training/inference code into line-map `zonereader-publish-*` build stage dependencies."""
from __future__ import annotations

import cv2
import geopandas as gpd
import numpy as np
from PIL import Image

from sfzmaps.zonereader import grid, paths

CLASSES = ("1R", "2R", "C", "LI", "HI", "U")
N_CLASSES = len(CLASSES)


def _polygonal_only(geom):
    """Extract only Polygon/MultiPolygon components from `geom`, discarding stray LineString/Point artifacts."""
    import shapely
    from shapely.ops import unary_union

    if geom is None or geom.is_empty:
        return None
    gt = geom.geom_type
    if gt in ("Polygon", "MultiPolygon"):
        return geom
    if gt == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        return unary_union(polys) if polys else None
    return None


def split_multi_zone_parcels(
    parcels: gpd.GeoDataFrame,
    base_codes: np.ndarray,
    series: str,
    min_parcel_sqft: float = 12_000.0,
    min_zone_share: float = 0.15,
    min_zone_sqft: float = 2_500.0,
    min_mean_conf: float = 0.70,
) -> gpd.GeoDataFrame:
    """Option B for pattern maps (`1921`..`1948`): starting from historic parcels (`load_parcels(year=Y)` including
    retired pre-merger lots), split any large parcel (`>= min_parcel_sqft`) where `PatternNet`'s dense 8 ft/px
    `class_grid.png` cleanly sees `>= 2` distinct high-confidence zones (e.g., Horace Mann's `C` frontage strip +
    `2R` interior) along `PatternNet`'s ink boundary.

    Returns a GeoDataFrame with columns `['blklot', 'code', 'geometry']` in `EPSG:2227`."""
    import shapely
    from shapely.ops import unary_union

    pdir = paths.zonereader_dir(series) / "pattern"
    cg_path = pdir / "class_grid.png"
    cf_path = pdir / "conf_grid.png"
    if not cg_path.is_file() or not cf_path.is_file():
        return gpd.GeoDataFrame(
            {"blklot": parcels["blklot"].astype(str).values, "code": np.asarray(base_codes, dtype=str)},
            geometry=parcels.geometry.values,
            crs=parcels.crs,
        )

    cg = np.asarray(Image.open(cg_path).convert("L"), dtype=np.uint8)
    cf = np.asarray(Image.open(cf_path).convert("L"), dtype=np.float32) / 255.0
    cg_h, cg_w = cg.shape
    px_ft = grid.FT_PER_PX * 2.0  # 8.0 ft per class_grid pixel
    px_area = px_ft * px_ft

    rows_bl: list[str] = []
    rows_cd: list[str] = []
    rows_geom: list = []

    blklots = parcels["blklot"].astype(str).values
    geoms = parcels.geometry.values
    areas = parcels.geometry.area.values

    for bl, cd, geom, area in zip(blklots, base_codes, geoms, areas):
        cd_s = str(cd or "")
        if not cd_s or geom is None or geom.is_empty or area < min_parcel_sqft:
            rows_bl.append(bl)
            rows_cd.append(cd_s)
            rows_geom.append(geom)
            continue

        minx, miny, maxx, maxy = geom.bounds
        c0 = max(0, int(np.floor((minx - grid.X0) / px_ft)) - 1)
        c1 = min(cg_w, int(np.ceil((maxx - grid.X0) / px_ft)) + 1)
        r0 = max(0, int(np.floor((grid.Y1 - maxy) / px_ft)) - 1)
        r1 = min(cg_h, int(np.ceil((grid.Y1 - miny) / px_ft)) + 1)
        if r1 <= r0 + 1 or c1 <= c0 + 1:
            rows_bl.append(bl)
            rows_cd.append(cd_s)
            rows_geom.append(geom)
            continue

        sub_c = cg[r0:r1, c0:c1]
        sub_f = cf[r0:r1, c0:c1]
        sh, sw = sub_c.shape
        pmask = np.zeros((sh, sw), dtype=np.uint8)
        polys = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        # `cv2.fillPoly` places integers at pixel centers, whereas grid cell `(c, r)` spans `[c, c+1) x [r, r+1)`:
        # subtract 0.5 (matching `lots.py:41`) so pixel centers align with zero half-pixel shift.
        for poly in polys:
            if poly.geom_type != "Polygon":
                continue
            ext = np.asarray(poly.exterior.coords, dtype=np.float64)
            pts = np.column_stack([(ext[:, 0] - grid.X0) / px_ft - c0 - 0.5, (grid.Y1 - ext[:, 1]) / px_ft - r0 - 0.5])
            cv2.fillPoly(pmask, [np.rint(pts * 16.0).astype(np.int32)], 1, shift=4)
            for hole in poly.interiors:
                hc = np.asarray(hole.coords, dtype=np.float64)
                hpts = np.column_stack([(hc[:, 0] - grid.X0) / px_ft - c0 - 0.5, (grid.Y1 - hc[:, 1]) / px_ft - r0 - 0.5])
                cv2.fillPoly(pmask, [np.rint(hpts * 16.0).astype(np.int32)], 0, shift=4)

        inside = (pmask > 0) & (sub_c < N_CLASSES)
        n_in = int(inside.sum())
        if n_in < 20:
            rows_bl.append(bl)
            rows_cd.append(cd_s)
            rows_geom.append(geom)
            continue

        counts = np.bincount(sub_c[inside], minlength=N_CLASSES)
        qual = [
            c for c in range(N_CLASSES)
            if counts[c] / n_in >= min_zone_share
            and counts[c] * px_area >= min_zone_sqft
            and float(sub_f[inside & (sub_c == c)].mean()) >= min_mean_conf
        ]
        if len(qual) < 2:
            rows_bl.append(bl)
            rows_cd.append(cd_s)
            rows_geom.append(geom)
            continue

        # Reassign minor/unqualified pixels inside (and 1-px around) parcel to nearest qualifying class
        dil_mask = cv2.dilate(pmask, np.ones((3, 3), np.uint8))
        assigned = np.full((sh, sw), -1, dtype=np.int16)
        for c in qual:
            assigned[(pmask > 0) & (sub_c == c)] = c
        unassigned = (dil_mask > 0) & (assigned < 0)
        if unassigned.any():
            best_d = np.full((sh, sw), 1e9, dtype=np.float32)
            best_c = np.full((sh, sw), qual[0], dtype=np.int16)
            for c in qual:
                d = cv2.distanceTransform((assigned != c).astype(np.uint8), cv2.DIST_L2, 3)
                better = d < best_d
                best_d[better] = d[better]
                best_c[better] = c
            assigned[unassigned] = best_c[unassigned]

        g_valid = _polygonal_only(shapely.make_valid(geom))
        if g_valid is None or g_valid.is_empty:
            rows_bl.append(bl)
            rows_cd.append(cd_s)
            rows_geom.append(geom)
            continue

        pieces: list[tuple[str, object]] = []
        for c in qual:
            ys, xs = np.nonzero(assigned == c)
            if not len(ys):
                continue
            wx0 = grid.X0 + (c0 + xs) * px_ft
            wy1 = grid.Y1 - (r0 + ys) * px_ft
            boxes = shapely.box(wx0, wy1 - px_ft, wx0 + px_ft, wy1)
            piece = _polygonal_only(shapely.make_valid(shapely.intersection(g_valid, unary_union(boxes))))
            if piece is not None and not piece.is_empty and piece.area >= 1.0:
                pieces.append((CLASSES[c], piece))

        # Keep split only when >= 2 polygonal pieces cleanly partition the parcel (never punch holes!)
        total_piece_area = sum(p.area for _, p in pieces)
        if len(pieces) >= 2 and total_piece_area >= 0.99 * g_valid.area:
            for p_code, p_geom in pieces:
                rows_bl.append(bl)
                rows_cd.append(p_code)
                rows_geom.append(p_geom)
        else:
            rows_bl.append(bl)
            rows_cd.append(cd_s)
            rows_geom.append(geom)

    return gpd.GeoDataFrame({"blklot": rows_bl, "code": rows_cd}, geometry=rows_geom, crs=parcels.crs)
