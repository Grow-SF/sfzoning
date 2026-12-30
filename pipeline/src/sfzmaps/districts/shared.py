"""One set of shapes holding every era's districts, so the explorer can switch years instantly.

Every series classifies the same DataSF lots, so its parcels have the same geometry, and most of
its district lines run along the same streets. The tiles store each shape once with a number, and
a small table says what each number looks like in each year:

  out/shared/districts-<hash>.pmtiles       lots (`i`) and district lines (`s`), geometry only
  out/shared/districts-<hash>.table.gz      each era's category per lot, and which line sets it draws
  out/shared/districts-<hash>.cards.json.gz each era's code, height, confidence and notes, for the lot card
  out/shared/districts.json                 the pointer the site reads

All are named by their inputs, so none is ever overwritten in place.

The per-series outputs stay the source of truth (and the story, stats and review pages use them).
Rebuild after publishing a series; `stale_series()` says when that is due. Makes no API calls.
"""
import gzip
import hashlib
import json
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from mapbox_vector_tile.Mapbox import vector_tile_pb2
from pmtiles.reader import MmapSource, all_tiles

from sfzmaps import config
from sfzmaps.districts.assemble import MAX_ZOOM, MIN_ZOOM, _has_pmtiles

log = logging.getLogger(__name__)

# Part of the archive's name: raise it when the same inputs would now build a different archive.
ARCHIVE_FORMAT = 7
# Minimum area (sq ft) of an atomic cross-era split piece so tiny scan-jitter slivers merge into a neighbour
# and survive z16 vector-tile quantization cleanly (`MIN_LOT_COVERAGE[16] = 0.9999`).
MIN_ATOM_SQFT = 250.0
# The site refuses a pointer whose version it doesn't know, and uses the per-year files instead.
MANIFEST_VERSION = 2
# Same order as the table's numbers; the pointer carries it, so the site never assumes it.
CATEGORIES = ("single_family", "two_unit", "three_unit", "homes_low", "homes_mid", "homes_high",
              "homes_top", "commercial_light", "commercial_dense", "industrial", "public",
              "unrestricted", "unknown")
NO_VALUE = 255
# District-line vertices match across years to a tenth of a foot (EPSG:2227 is in feet).
EDGE_SNAP = 10

# Well above the largest tile (22 MB raw at z11-12), so the writer never thins a tile to fit: at
# the per-series limit, 1948's z11 tile stops at 128,000 parcels and loses its district lines.
MAX_TILE_BYTES = 64_000_000
MAX_TILE_FEATURES = 1_000_000
# Lots too small for a zoom's tile resolution drop out: at z16, two slivers of 2-4 m2 do.
MIN_LOT_COVERAGE = {z: 0.9 for z in range(MIN_ZOOM, MAX_ZOOM)} | {MAX_ZOOM: 0.9999}


def shared_dir() -> Path:
    return config.OUT_DIR / "shared"


def _series_dir(series: str) -> Path:
    return config.OUT_DIR / series / "districts"


def era_key(prefix: str, series: str) -> str:
    return f"{prefix}_{series.replace('-', '_')}"


def published_series(candidates: list[str]) -> list[str]:
    """The candidates with full published outputs (a partial run writes districts-partial/)."""
    return [s for s in candidates if (_series_dir(s) / "parcels.fgb").exists()]


MERGE_COLUMNS = ["blklot", "category", "code", "height_code", "confidence", "note"]


def _read_all(series: list[str], name: str, columns: list[str] | None = None) -> list[gpd.GeoDataFrame]:
    """Each series' `name` file, read in parallel (the reader runs outside the GIL)."""
    with ThreadPoolExecutor(max_workers=min(8, len(series) or 1)) as pool:
        return list(pool.map(lambda s: pyogrio.read_dataframe(_series_dir(s) / name, columns=columns,
                                                               use_arrow=True), series))


def _read_parcel_layers(series: list[str], columns: list[str]) -> list[gpd.GeoDataFrame]:
    """Read each series' `historic_parcels.fgb` when present (carrying exact wall/pattern split sub-polygons),
    falling back to `parcels.fgb` (e.g. for `today` or legacy outputs)."""
    def _one(s: str) -> gpd.GeoDataFrame:
        d = _series_dir(s)
        p = d / "historic_parcels.fgb"
        if not p.exists():
            p = d / "parcels.fgb"
        return pyogrio.read_dataframe(p, columns=columns, use_arrow=True)

    with ThreadPoolExecutor(max_workers=min(8, len(series) or 1)) as pool:
        return list(pool.map(_one, series))


def _polygonal_only(geom):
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


def _absorb_tiny_atoms(atoms: list, min_atom_sqft: float = MIN_ATOM_SQFT) -> list:
    """Merge any tiny sliver atom (`< min_atom_sqft`, e.g. from 4-ft wall-ridge jitter between eras) into
    the neighbour sharing the longest boundary so every emitted atom survives z16 tile quantization."""
    from shapely.ops import unary_union

    if len(atoms) <= 1:
        return atoms
    cur = list(atoms)
    while len(cur) > 1:
        areas = [float(g.area) for g in cur]
        small_i = int(np.argmin(areas))
        if areas[small_i] >= min_atom_sqft:
            break
        sliver = cur.pop(small_i)
        shared = [float(shapely.length(shapely.intersection(sliver, g))) for g in cur]
        if max(shared) > 0:
            tgt = int(np.argmax(shared))
        else:
            tgt = int(np.argmin([float(shapely.distance(sliver, g)) for g in cur]))
        merged = _polygonal_only(shapely.make_valid(unary_union([cur[tgt], sliver])))
        if merged is not None and not merged.is_empty:
            cur[tgt] = merged
    return cur


def _atomic_overlay(parent_geom, era_piece_lists: list[list], min_atom_sqft: float = MIN_ATOM_SQFT) -> list:
    """Overlay all split partitions of one parcel across eras into non-overlapping atomic polygons that
    conserve 100% of `parent_geom` (no overlapping duplicates, no dropped remainders, no slivers below
    `min_atom_sqft`)."""
    from shapely.ops import unary_union

    p_valid = _polygonal_only(shapely.make_valid(parent_geom))
    if p_valid is None or p_valid.is_empty:
        return [parent_geom]
    atoms = [p_valid]
    for pieces in era_piece_lists:
        valid_p = [_polygonal_only(shapely.make_valid(g)) for g in pieces]
        valid_p = [g for g in valid_p if g is not None and not g.is_empty]
        if len(valid_p) < 2:
            continue
        next_atoms: list = []
        for a in atoms:
            remaining = a
            parts: list = []
            for p in valid_p:
                if remaining is None or remaining.is_empty or remaining.area < 1.0:
                    break
                inter = _polygonal_only(shapely.make_valid(shapely.intersection(remaining, p)))
                if inter is not None and not inter.is_empty and inter.area >= 1.0:
                    parts.append(inter)
                    remaining = _polygonal_only(shapely.make_valid(shapely.difference(remaining, inter)))
            if parts:
                # Absorb any leftover uncovered gap back into the part sharing the longest boundary
                if remaining is not None and not remaining.is_empty and remaining.area >= 1.0:
                    for rp in [g for g in shapely.get_parts(remaining) if g.geom_type == "Polygon" and not g.is_empty]:
                        shared = [float(shapely.length(shapely.intersection(rp, pg))) for pg in parts]
                        tgt = int(np.argmax(shared)) if max(shared) > 0 else int(
                            np.argmin([float(shapely.distance(rp, pg)) for pg in parts])
                        )
                        merged = _polygonal_only(shapely.make_valid(unary_union([parts[tgt], rp])))
                        if merged is not None and not merged.is_empty:
                            parts[tgt] = merged
                next_atoms.extend(parts)
            else:
                next_atoms.append(a)
        atoms = _absorb_tiny_atoms(next_atoms, min_atom_sqft=min_atom_sqft)
    return atoms


def merge(series: list[str]) -> gpd.GeoDataFrame:
    """One row per footprint with every era's columns. Unsplit parcels keep one shared geometry across all
    eras; parcels split in at least one era (`historic_parcels.fgb`) are overlaid into atomic sub-polygons
    present across every era so both two-tone historic fills and continuous per-spot timelines work cleanly.
    A row's position is its lot number; where lots overlap, the map draws the lowest number (smallest lot)."""
    from shapely.ops import unary_union

    layers = _read_parcel_layers(series, MERGE_COLUMNS)
    # Identify any blklot that splits (>= 2 rows) in at least one era
    split_lots: set[str] = set()
    for g in layers:
        vc = g["blklot"].astype(str).value_counts()
        split_lots.update(vc[vc >= 2].index.tolist())

    # 1. Fast path for unsplit parcels (~98-99% of lots)
    wkb: dict[str, bytes] = {}
    frames: list[pd.DataFrame] = []
    geoms: list[gpd.GeoDataFrame] = []
    split_by_era: dict[str, dict[str, gpd.GeoDataFrame]] = {}

    for s, g in zip(series, layers):
        g_blk = g["blklot"].astype(str)
        if split_lots:
            is_sp = g_blk.isin(split_lots)
            g_unsplit = g[~is_sp]
            g_sp = g[is_sp]
            if not g_sp.empty:
                for b, grp in g_sp.groupby(g_blk[is_sp], sort=False):
                    split_by_era.setdefault(str(b), {})[s] = grp.reset_index(drop=True)
        else:
            g_unsplit = g

        for lot, shape in zip(g_unsplit["blklot"].astype(str), g_unsplit.geometry.to_wkb()):
            if wkb.setdefault(lot, shape) != shape:
                raise ValueError(f"lot {lot} has different geometry in {s}; "
                                 "republish every series from the same parcels")
        geoms.append(g_unsplit[["blklot", "geometry"]])
        frames.append(pd.DataFrame({
            "blklot": g_unsplit["blklot"].astype(str),
            era_key("c", s): g_unsplit["category"],
            era_key("k", s): g_unsplit["code"],
            era_key("h", s): g_unsplit["height_code"],
            era_key("f", s): g_unsplit["confidence"],
            era_key("n", s): g_unsplit["note"] if "note" in g_unsplit else None,
        }).set_index("blklot"))

    crs = layers[0].crs
    lots_df = pd.concat(geoms, ignore_index=True).drop_duplicates("blklot").set_index("blklot")
    wide = pd.concat(frames, axis=1)
    unsplit_gdf = gpd.GeoDataFrame(lots_df.join(wide).reset_index(), geometry="geometry", crs=crs)

    # 2. Atomic cross-era overlay for the ~1-2% of split parcels
    if split_by_era:
        atom_rows: list[dict] = []
        for b in sorted(split_by_era):
            per_era = split_by_era[b]
            unsplit_items = [(s, grp.geometry.iloc[0]) for s, grp in per_era.items() if len(grp) == 1]
            if unsplit_items:
                parent_geom = unsplit_items[0][1]
                ref_wkb = shapely.to_wkb(parent_geom)
                for s_u, g_u in unsplit_items[1:]:
                    if shapely.to_wkb(g_u) != ref_wkb:
                        raise ValueError(f"lot {b} has different geometry in {s_u}; "
                                         "republish every series from the same parcels")
            else:
                first_grp = next(iter(per_era.values()))
                parent_geom = _polygonal_only(shapely.make_valid(unary_union(first_grp.geometry.tolist())))
            valid_by_era: dict[str, list] = {
                s: [_polygonal_only(shapely.make_valid(pg)) or pg for pg in grp.geometry]
                for s, grp in per_era.items()
                if len(grp) >= 2
            }
            piece_lists = list(valid_by_era.values())
            atoms = _atomic_overlay(parent_geom, piece_lists)
            for atom in atoms:
                row: dict[str, object] = {"blklot": b, "geometry": atom}
                for s, grp in per_era.items():
                    if len(grp) == 1:
                        src = grp.iloc[0]
                    else:
                        ov = [float(shapely.area(shapely.intersection(atom, pg))) for pg in valid_by_era[s]]
                        src = grp.iloc[int(np.argmax(ov))]
                    row[era_key("c", s)] = src["category"]
                    row[era_key("k", s)] = src["code"]
                    row[era_key("h", s)] = src["height_code"]
                    row[era_key("f", s)] = src["confidence"]
                    row[era_key("n", s)] = src["note"] if "note" in grp else None
                atom_rows.append(row)
        split_gdf = gpd.GeoDataFrame(atom_rows, geometry="geometry", crs=crs)
        parcels = gpd.GeoDataFrame(pd.concat([unsplit_gdf, split_gdf], ignore_index=True), geometry="geometry", crs=crs)
        log.info("overlaid %d split parcels into %d atomic footprints", len(split_by_era), len(split_gdf))
    else:
        parcels = unsplit_gdf

    parcels = parcels.dropna(axis=1, how="all")
    return _numbered(_one_per_footprint(parcels))


def _numbered(lots: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Lots that overlap another come first, smallest first; the rest keep their order, which runs
    block by block, because neighbours' similar values make the table compress several times better."""
    area = lots.geometry.area.to_numpy()
    a, b = lots.sindex.query(lots.geometry, predicate="intersects")
    touching = a != b
    shapes = np.asarray(lots.geometry.values)
    # interiors meet: the lots share area (a third of the time of measuring each intersection)
    overlap = shapely.relate_pattern(shapes[a[touching]], shapes[b[touching]], "T********")
    overlapping = np.unique(a[touching][overlap])
    first = overlapping[np.argsort(area[overlapping], kind="stable")]
    rest = np.setdiff1d(np.arange(len(lots)), overlapping)
    order = np.concatenate([first, rest])
    return gpd.GeoDataFrame(lots.iloc[order].reset_index(drop=True), geometry="geometry", crs=lots.crs)


def _ring_segments(geom) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """A polygon's edges, snapped to EDGE_SNAP and direction-free, so neighbours' edges compare equal."""
    out = []
    for ring in shapely.get_rings(shapely.get_parts(geom)):
        xy = np.round(shapely.get_coordinates(ring) * EDGE_SNAP).astype(np.int64).tolist()
        for a, b in zip(map(tuple, xy), map(tuple, xy[1:])):
            if a != b:
                out.append((a, b) if a < b else (b, a))
    return out


def _segments(geoms) -> np.ndarray:
    """_ring_segments of every geometry, in order, as an (n, 4) int64 array (ax, ay, bx, by)."""
    rings = shapely.get_rings(shapely.get_parts(np.asarray(geoms, dtype=object)))
    if not len(rings):
        return np.empty((0, 4), dtype=np.int64)
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    xy = np.round(xy * EDGE_SNAP).astype(np.int64)
    same_ring = ring[:-1] == ring[1:]
    a, b = xy[:-1][same_ring], xy[1:][same_ring]
    keep = (a != b).any(axis=1)
    a, b = a[keep], b[keep]
    swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))   # a < b as tuples
    lo, hi = np.where(swap[:, None], b, a), np.where(swap[:, None], a, b)
    return np.hstack([lo, hi])


def district_edges(series: list[str]) -> tuple[gpd.GeoDataFrame, list[list[int]]]:
    """Every era's district lines with each stretch stored once: most edges run along the same
    streets year after year. Returns (lines tagged `s`, each set `s`'s era positions)."""
    frames = _read_all(series, "districts.fgb", [])
    crs = next((d.crs for d in frames if d.crs is not None), None)
    segs = [_segments(d.geometry.values) for d in frames]
    allsegs = np.concatenate(segs) if segs else np.empty((0, 4), dtype=np.int64)
    bits = np.concatenate([np.full(len(x), 1 << e, dtype=np.int64) for e, x in enumerate(segs)]) \
        if segs else np.empty(0, dtype=np.int64)
    # one entry per distinct segment, in order of first appearance, with the eras that draw it
    order = np.lexsort(allsegs.T[::-1])                     # stable: a run starts at its first
    ranked = allsegs[order]
    starts = np.flatnonzero(np.r_[True, (ranked[1:] != ranked[:-1]).any(axis=1)]) \
        if len(ranked) else np.empty(0, dtype=np.int64)
    masks = np.bitwise_or.reduceat(bits[order], starts) if len(starts) else bits[:0]
    first = order[starts]
    by_first = np.argsort(first, kind="stable")
    uniq, masks = ranked[starts][by_first], masks[by_first]
    # grouped by era set (ascending), each group in order of first appearance
    by_mask = np.argsort(masks, kind="stable")
    uniq, masks = uniq[by_mask], masks[by_mask]
    cuts = np.flatnonzero(np.r_[True, masks[1:] != masks[:-1]]) if len(masks) else starts[:0]
    rows, geometry, sets = [], [], []
    for lo, hi in zip(cuts, [*cuts[1:], len(masks)]):
        mask = masks[lo]
        coords = uniq[lo:hi].reshape(-1, 2, 2).astype(float) / EDGE_SNAP
        chains = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(shapely.linestrings(coords))))
        rows += [len(sets)] * len(chains)
        geometry += list(chains)
        sets.append([e for e in range(len(series)) if int(mask) >> e & 1])
    log.info("%d edges in %d lines across %d year sets", len(uniq), len(geometry), len(sets))
    return gpd.GeoDataFrame({"s": rows}, geometry=geometry, crs=crs), sets


def _column(parcels: gpd.GeoDataFrame, name: str) -> pd.Series:
    """A value column; merge drops one that is empty for every lot (a map with no heights)."""
    return parcels[name] if name in parcels else pd.Series(index=parcels.index, dtype=object)


def colour_table(parcels: gpd.GeoDataFrame, series: list[str], sets: list[list[int]]) -> bytes:
    """What the map looks up: each era's category number per lot, then whether each era draws each
    line set. A byte each, era by era. NO_VALUE marks a lot the era doesn't cover."""
    numbers = {c: i for i, c in enumerate(CATEGORIES)}
    table = np.full((len(series), len(parcels)), NO_VALUE, dtype=np.uint8)
    for e, s in enumerate(series):
        col = _column(parcels, era_key("c", s))
        odd = set(col.dropna()) - set(CATEGORIES)
        if odd:
            raise ValueError(f"{s} has categories the map has no colour for: {sorted(odd)}")
        table[e] = col.map(numbers).fillna(NO_VALUE).astype(np.uint8).to_numpy()
    drawn = np.zeros((len(series), len(sets)), dtype=np.uint8)
    for i, eras in enumerate(sets):
        drawn[eras, i] = 1
    return table.tobytes() + drawn.tobytes()


def lot_cards(parcels: gpd.GeoDataFrame, series: list[str]) -> dict:
    """What a clicked lot's card reads, by lot number. Loaded only on the first click."""
    strings: dict[str, int] = {}

    def numbered(col: pd.Series) -> list:
        return [None if pd.isna(v) else strings.setdefault(str(v), len(strings)) for v in col]

    eras = {}
    for s in series:
        eras[s] = {
            "code": numbered(_column(parcels, era_key("k", s))),
            "height": numbered(_column(parcels, era_key("h", s))),
            "confidence": [None if pd.isna(v) else round(float(v), 2) for v in _column(parcels, era_key("f", s))],
        }
        # a handful of lots (parks shown as public), so by lot number rather than a column
        notes = _column(parcels, era_key("n", s)).dropna()
        if len(notes):
            eras[s]["notes"] = {str(i): strings.setdefault(str(v), len(strings)) for i, v in notes.items()}
    return {"blklot": parcels["blklot"].astype(str).tolist(), "strings": list(strings), "eras": eras}


def _one_per_footprint(parcels: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Condo lots stack on one footprint. Identical in every era, they would only add memory (a
    third of it) and darken the colour by blending over themselves, so one lot stands for them."""
    values = [c for c in parcels.columns if c not in ("blklot", "geometry")]
    keys = pd.DataFrame({"_shape": parcels.geometry.to_wkb()}).join(parcels[values])
    kept = parcels[~keys.duplicated()].reset_index(drop=True)
    log.info("%d lots drawn as %d footprints", len(parcels), len(kept))
    return gpd.GeoDataFrame(kept, geometry="geometry", crs=parcels.crs)


def source_hashes(series: list[str]) -> dict[str, str]:
    out = {}
    for s in series:
        h = hashlib.sha256()
        d = _series_dir(s)
        for name in ("parcels.fgb", "districts.fgb", "historic_parcels.fgb"):
            p = d / name
            if p.exists():
                h.update(p.read_bytes())
        out[s] = h.hexdigest()
    return out


def archive_name(hashes: dict[str, str]) -> str:
    digest = hashlib.sha256(json.dumps([ARCHIVE_FORMAT, hashes], sort_keys=True).encode()).hexdigest()[:12]
    return f"districts-{digest}.pmtiles"


def write_manifest(series: list[str], stem: str, lots: int, line_sets: int) -> Path:
    """The pointer the site reads. Written last, so it only ever names finished files."""
    d = shared_dir()
    d.mkdir(parents=True, exist_ok=True)
    path = d / "districts.json"
    path.write_text(json.dumps({
        "version": MANIFEST_VERSION,
        "archive": f"shared/{stem}.pmtiles",
        "table": f"shared/{stem}.table.gz",
        "cards": f"shared/{stem}.cards.json.gz",
        "categories": list(CATEGORIES),
        "lots": lots,
        "lineSets": line_sets,
        "eras": series,
        "sources": source_hashes(series),
    }, indent=1))
    return path


def stale_series() -> list[str]:
    """Series whose outputs changed, or were first published, since the archive was built."""
    path = shared_dir() / "districts.json"
    if not path.exists():
        return []
    built = json.loads(path.read_text())["sources"]
    now = source_hashes(published_series(list(built)))
    return [s for s, h in built.items() if now.get(s) != h]


def lots_by_zoom(path: Path) -> dict[int, set[int]]:
    """Every lot in each zoom's tiles: each `parcels` feature's `i`, read from the tile's protobuf
    the way the browser reads it (feature tags into the layer's keys and values), without
    decoding geometry, which is what made a full decode slow. (GDAL's own reader returns far too
    few lots from this archive's largest tiles, and reports no error.)"""
    found: dict[int, set[int]] = {}
    with path.open("rb") as f:
        get = MmapSource(f)
        for (z, _, _), data in all_tiles(get):
            raw = gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
            tile = vector_tile_pb2.tile()
            tile.ParseFromString(raw)
            got = found.setdefault(z, set())
            for layer in tile.layers:
                if layer.name != "parcels" or "i" not in layer.keys:
                    continue
                key, values = list(layer.keys).index("i"), layer.values
                for feature in layer.features:
                    tags = feature.tags
                    for j in range(0, len(tags) - 1, 2):
                        if tags[j] == key:
                            v = values[tags[j + 1]]
                            # an integer is in one of these (the others stay 0)
                            got.add(int(v.int_value + v.uint_value + v.sint_value))
    return found


def _check_coverage(path: Path, lots: set[int]) -> None:
    """Fail rather than publish a map that has silently lost lots at some zoom."""
    found = lots_by_zoom(path)
    for z, need in MIN_LOT_COVERAGE.items():
        share = len(found.get(z, set()) & lots) / len(lots)
        log.info("z%d holds %.3f%% of lots", z, 100 * share)
        if share < need:
            raise RuntimeError(f"z{z} holds only {share:.2%} of lots (need {need:.2%})")


def build(series: list[str]) -> Path:
    """Write the archive if these inputs have none yet, then the pointer. Returns the archive."""
    if not _has_pmtiles():
        raise RuntimeError("ogr2ogr has no PMTiles driver")
    series = published_series(series)
    if not series:
        raise ValueError("no published series to merge")
    # each series' parks depend on the earlier maps, through inputs/park_maps.csv
    from sfzmaps import parks
    parks.check_first_maps()
    name = archive_name(source_hashes(series))
    d = shared_dir()
    d.mkdir(parents=True, exist_ok=True)
    out = d / name
    table, cards = d / f"{out.stem}.table.gz", d / f"{out.stem}.cards.json.gz"
    meta = d / f"{out.stem}.counts.json"
    if not (out.exists() and table.exists() and cards.exists() and meta.exists()):
        parcels = merge(series)
        lines, sets = district_edges(series)
        gpkg = d / f"{out.stem}.tmp.gpkg"
        tmp = d / f"{out.stem}.tmp.pmtiles"
        for p in (gpkg, tmp):
            p.unlink(missing_ok=True)
        try:
            shapes = gpd.GeoDataFrame({"i": np.arange(len(parcels))}, geometry=parcels.geometry.values, crs=parcels.crs)
            shapes.to_crs("EPSG:3857").to_file(gpkg, layer="parcels", driver="GPKG")
            lines.to_crs("EPSG:3857").to_file(gpkg, layer="districts", driver="GPKG")
            subprocess.run(["ogr2ogr", "-f", "PMTiles", str(tmp), str(gpkg), "-t_srs", "EPSG:3857",
                            "-dsco", f"MINZOOM={MIN_ZOOM}", "-dsco", f"MAXZOOM={MAX_ZOOM}",
                            "-dsco", "NAME=SF zoning districts, all eras",
                            "-dsco", f"MAX_SIZE={MAX_TILE_BYTES}",
                            "-dsco", f"MAX_FEATURES={MAX_TILE_FEATURES}"],
                           check=True, capture_output=True)
            _check_coverage(tmp, set(range(len(parcels))))
            tmp.replace(out)
        finally:
            gpkg.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
        table.write_bytes(gzip.compress(colour_table(parcels, series, sets), 9, mtime=0))
        cards.write_bytes(gzip.compress(json.dumps(lot_cards(parcels, series), separators=(",", ":")).encode(), 9, mtime=0))
        meta.write_text(json.dumps({"lots": len(parcels), "lineSets": len(sets)}))
    counts = json.loads(meta.read_text())
    write_manifest(series, out.stem, counts["lots"], counts["lineSets"])
    return out
