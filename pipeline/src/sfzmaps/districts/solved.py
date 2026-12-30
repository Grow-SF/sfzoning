"""A zoning map's published codes from its series' solver solve (the `zonereader-publish*` stages, `sfzmaps zonereader publish
--series S`).

A series' solve sits under its root (`Solve`): its code for each of its lots
(<root>/assemble/runs/final.npz, in the row order of <root>/lots/table.parquet), its report (<root>/assemble/report.json) and
its lots' facts (<root>/lots/lots.npz).  Every series' default root is data/zonereader/<series> (`default_root`), or
any folder given with `--root`.  The map is published on DataSF's lots of
the series' year (`read.load_parcels`).  Each of those lots takes:

  - the code of the solve's lots covering the largest share of its area, their overlaps summed per code.  The solve's
    lots are taken row by row, never looked up by blklot: the 45 rows of the 2000 table whose blklot another row also
    has are each their own polygon with their own solved code;
  - where no solve lot overlaps it (vacated streets, Mission Bay's new lots), the code of the nearest one;
  - in the one spelling (`zonereader.codes.canon`), with " NCD" put back on a named Neighborhood Commercial District (the
    2000 table writes 'UPR MARKET', the research table knows 'UPPER MARKET NCD'; a solve that writes 'NOE VALLEY NCD'
    keeps it), so every code has its category in the series' era (`categories.category_for` at the series' year, as
    the old reader's codes get theirs) and unknown_codes.json stays empty.  A code with no category stops the 2000
    publish; another series publishes it with category unknown, listed in unknown_codes.json, as the old reader's
    publish does.

Solve lots the solve left blank take part in none of this.  A lot's confidence (`confidence_source`):
  - "score": the solve's measured share of scored lots right (report.json's every-lot wrong lots over lots.npz's
    scored lots), the same for every lot, wherever the solve was scored (2000, on the April 2000 table);
  - "posterior": otherwise the solve's own posterior, final.npz's `posterior` (the chance of the code it gave each of
    its lots), each published lot taking the area-weighted mean over the solve lots that give it its code (the
    nearest one's for a lot no solve lot overlaps);
  - neither: the publish stops (no confidence is made up).
Its height code and sheet stay the read's, and the series' other steps (unzoned blocks, overrides, heights, parks)
apply as for every series (`assemble.publish`).

A series' edition or period stage makes the sheets its solver reads, so it can't also read the solve (a cycle): for a
series of SOLVED it reads the zoning and the heights and leaves the published files (`PUBLISHED`) to the series'
publish stage (`stage_name`)."""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sfzmaps.districts.series import SERIES as SERIES_INFO
from sfzmaps.zonereader import paths, runs
from sfzmaps.zonereader.codes import NAMED_NCDS, canon

SERIES = "2000-digital-zoning"     # the first series published from a solve, and `zonereader publish`'s default
# Every zoning series is published from its zone-reader solve (`zonereader-publish-<series>`).
SOLVED = frozenset(s for s, info in SERIES_INFO.items() if info.role == "use")
# what a publish stage writes in out/<series>/districts/: assemble.PUBLISHED and the publish's fingerprint
PUBLISHED = ("parcels.fgb", "districts.fgb", "historic_parcels.fgb", "stats.json", "stats.json.inputs.json", "unknown_codes.json")
# how a stats.json provenance names a series' solver ("the 2000 solver's run final"); otherwise the series' name
LABELS = {SERIES: "2000"}

_ROOTS: dict[str, Path | None] = {}       # `rooted`: series published from a solve for the length of a block


def stage_name(series: str) -> str:
    """The publish stage of a series of SOLVED: uniformly `zonereader-publish-<series>`."""
    return f"zonereader-publish-{series}"


def default_root(series: str) -> Path:
    """Where a series' zone reader writes: uniformly `data/zonereader/<series>`."""
    return paths.zonereader_dir(series)


@dataclass(frozen=True)
class Solve:
    """A series' solve: its folder (runs/final.npz, report.json), its base lots (table.parquet, lots.npz),
    and for line series its wall-split sub-parcels (walls/subtable.parquet)."""
    series: str
    solve_dir: Path
    lots_dir: Path

    def run_file(self) -> Path:
        return self.solve_dir / "runs" / f"{runs.FINAL_RUN}.npz"

    def report_file(self) -> Path:
        return self.solve_dir / "report.json"

    def subtable_file(self) -> Path:
        return self.solve_dir.parent / "walls" / "subtable.parquet"

    def base_table_file(self) -> Path:
        return self.lots_dir / "table.parquet"

    def table_file(self) -> Path:
        """Wall-split `walls/subtable.parquet` for line series when present, else `lots/table.parquet`."""
        if not paths.is_pattern(self.series):
            st = self.subtable_file()
            if st.is_file():
                return st
        return self.base_table_file()

    def lots_file(self) -> Path:
        return self.lots_dir / "lots.npz"

    def inputs(self) -> list[Path]:
        """The zone reader's files a publish reads."""
        out = [self.run_file(), self.report_file(), self.base_table_file(), self.lots_file()]
        if paths.is_pattern(self.series):
            pdir = self.solve_dir.parent / "pattern"
            out.extend([pdir / "class_grid.png", pdir / "conf_grid.png"])
        else:
            out.append(self.subtable_file())
        return out


def solve_of(series: str = SERIES, root: Path | str | None = None) -> Solve:
    """A series' solve: under `root` if given (or set by `rooted`), else `default_root(series)`
    (`data/zonereader/<series>/{assemble,lots}`).  Pattern series (`1921`..`1948`) fall back to the shared
    2000 parcel raster when they have no per-series `lots/` directory."""
    root = root if root is not None else _ROOTS.get(series)
    r = Path(root) if root is not None else default_root(series)
    lots_dir = r / "lots"
    if paths.is_pattern(series) and root is None and not (lots_dir / "lots.npz").is_file():
        lots_dir = default_root(SERIES) / "lots"
    return Solve(series, r / "assemble", lots_dir)


def is_solved(series: str) -> bool:
    """A series published from its solve: one of SOLVED, or one `rooted` for the moment."""
    return series in SOLVED or series in _ROOTS


@contextmanager
def rooted(series: str, root: Path | str | None = None):
    """For the length of the block, publish `series` from the solve under `root` (its default when None), whether or
    not it is one of SOLVED: `sfzmaps zonereader publish --series S [--root DIR]` by hand, and the page of differences."""
    had, old = series in _ROOTS, _ROOTS.get(series)
    _ROOTS[series] = Path(root) if root is not None else None
    try:
        yield solve_of(series)
    finally:
        if had:
            _ROOTS[series] = old
        else:
            _ROOTS.pop(series, None)


def run_file(series: str = SERIES) -> Path:
    """The solve's code per solve lot: the series' solve stage's run."""
    return solve_of(series).run_file()


def report_file(series: str = SERIES) -> Path:
    return solve_of(series).report_file()


def table_file(series: str = SERIES) -> Path:
    return solve_of(series).table_file()


def lots_file(series: str = SERIES) -> Path:
    return solve_of(series).lots_file()


def inputs(series: str = SERIES) -> list[Path]:
    """The solver's files a publish of `series` reads."""
    return solve_of(series).inputs()


def solved_codes(series: str = SERIES) -> np.ndarray:
    """The assembled code per lot, in the one spelling (`"UNKNOWN"` preserved for unassigned bounded districts, `""` for blank)."""
    R = np.load(run_file(series))
    return np.array(["UNKNOWN" if x == "UNKNOWN" else canon(x) for x in R["names"].astype(str)], dtype=object)[R["pred"]].astype(str)


def score(series: str = SERIES) -> float | None:
    """The solve's share of scored lots right, every lot counted: 1 - report.json's every-lot wrong lots / lots.npz's
    scored lots.  None where the solve has no score: no report, no every-lot wrong lots in it, or no scored lot."""
    s = solve_of(series)
    if not s.report_file().is_file():
        return None
    wrong = json.loads(s.report_file().read_text()).get("measures", {}).get("every_lot", {}).get("wrong_lots")
    with np.load(s.lots_file()) as z:
        scored = int(z["scored"].sum()) if "scored" in z.files else 0
    if wrong is None or scored == 0:
        return None
    return round(1.0 - wrong / scored, 3)


def accuracy() -> float:
    """2000's solve's share of scored lots right (`score`)."""
    return score(SERIES)


def posterior(series: str = SERIES) -> np.ndarray | None:
    """The solve's own posterior per solve lot (final.npz `posterior`: the chance of the code it gave the lot), or None
    if the run has none.  ValueError for one of another length, or out of [0, 1] where the solve gave a code."""
    with np.load(run_file(series)) as R:
        if "posterior" not in R.files:
            return None
        p, pred, names = R["posterior"].astype(float), R["pred"], R["names"].astype(str)
    if p.shape != pred.shape:
        raise ValueError(f"{run_file(series)}: posterior has {p.shape} values and pred {pred.shape}")
    coded = np.array(["" if x == "UNKNOWN" else canon(x) for x in names], dtype=object)[pred] != ""
    if not (np.isfinite(p[coded]).all() and ((p[coded] >= 0) & (p[coded] <= 1)).all()):
        raise ValueError(f"{run_file(series)}: posterior outside [0, 1] where the solve gave a code")
    return p


def confidence_source(series: str = SERIES) -> str:
    """'score' where the solve was scored, else 'posterior' where the run gives one; ValueError otherwise."""
    if score(series) is not None:
        return "score"
    if posterior(series) is not None:
        return "posterior"
    s = solve_of(series)
    raise ValueError(f"{series}: the solve has no score ({s.report_file()} every_lot.wrong_lots over {s.lots_file()} "
                     f"scored lots) and no posterior ({s.run_file()} `posterior`), so no confidence to publish")


def provenance(series: str = SERIES) -> dict:
    """Where the published codes come from, for stats.json: the solve's run (its sha256) and the confidence given (the
    score's share right; or that it is the posterior per lot, and its mean over the solve's coded lots)."""
    from sfzmaps import fresh

    out = {"source": f"the {LABELS.get(series, series)} zone reader's run {runs.FINAL_RUN}",
           "run_sha256": fresh.sha256(run_file(series))}
    if confidence_source(series) == "score":
        out["confidence"] = score(series)
    else:
        p = posterior(series)
        sc = solved_codes(series)
        coded = (sc != "") & (sc != "UNKNOWN")
        out["confidence_from"] = "posterior"
        out["mean_confidence"] = round(float(np.nanmean(p[coded])), 3) if coded.any() else 0.0
    return out


def published_code(name: str, year: int, *, strict: bool = True) -> str | None:
    """The published spelling of a solved code: the one spelling, a named NCD with ' NCD' after it (one of the 2000
    table's NAMED_NCDS, or a code written with ' NCD').  None for no code.  A code the research table can't place in
    the series' era raises ValueError when `strict` (the 2000 map, whose unknown_codes.json must stay empty); otherwise
    it is published as it is and lands in unknown_codes.json with category unknown, as the old reader's publish does
    (the published 1996-2000 map itself carries MB-CF so)."""
    from sfzmaps.districts.categories import category_for
    from sfzmaps.zonereader.codes import tidy

    c = canon(name)
    if not c:
        return None
    if c in NAMED_NCDS or tidy(name).split(" & ")[0].strip().endswith(" NCD"):
        c = f"{c} NCD"
    if strict and category_for(c, year) == "unknown":
        raise ValueError(f"the solved code {c!r} has no published spelling: the research table has no category for it "
                         f"in {year}")
    return c


def majority_codes(lots, table, codes) -> tuple[np.ndarray, np.ndarray]:
    """Per lot (shapely geometries, None where a lot has none): the code of the table lots (`table` geometries,
    `codes` per row, "" for none) covering the largest share of it, their overlaps summed per code (a tie goes to the
    code first in sort order), or with no overlap the code of the nearest table lot; and how ('area', 'nearest', or
    '' for a lot with no geometry).  Only the table lots with a code take part."""
    code, how, _ = _majority(lots, table, codes, None)
    return code, how


def _majority(lots, table, codes, values) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """`majority_codes`, and with `values` (one per table row) each lot's value for its code: the mean over the table
    lots giving it that code, weighted by their overlap (the nearest lot's own; NaN for a lot with no geometry)."""
    import shapely
    from shapely import STRtree

    lots = np.asarray(lots, dtype=object)
    codes = np.asarray(codes).astype(str)
    keep = codes != ""
    tg, tc = _valid(np.asarray(table, dtype=object)[keep]), codes[keep]
    tv = None if values is None else np.asarray(values, float)[keep]
    has = np.array([isinstance(g, shapely.Geometry) and not shapely.is_empty(g) for g in lots], bool)
    idx = np.flatnonzero(has)
    lg = _valid(lots[idx])
    tree = STRtree(tg)
    li, ti = tree.query(lg, predicate="intersects")
    area = shapely.area(shapely.intersection(lg[li], tg[ti]))
    ov = pd.DataFrame({"lot": idx[li], "code": tc[ti], "area": area})
    if tv is None:
        ov = ov[ov["area"] > 0].groupby(["lot", "code"], as_index=False)["area"].sum()
    else:
        ov["weighted"] = area * tv[ti]
        ov = ov[ov["area"] > 0].groupby(["lot", "code"], as_index=False)[["area", "weighted"]].sum()
    best = ov.sort_values(["lot", "area", "code"], ascending=[True, False, True]).drop_duplicates("lot")
    out = np.full(len(lots), "", dtype=object)
    how = np.full(len(lots), "", dtype=object)
    val = None if tv is None else np.full(len(lots), np.nan)
    out[best["lot"].to_numpy()] = best["code"].to_numpy()
    how[best["lot"].to_numpy()] = "area"
    if val is not None:
        val[best["lot"].to_numpy()] = (best["weighted"] / best["area"]).to_numpy()
    rest = np.flatnonzero(has & (how == ""))
    if len(rest):
        coded_m = tc != "UNKNOWN"
        if coded_m.any():
            ntree = STRtree(tg[coded_m])
            ntc = tc[coded_m]
            ntv = None if tv is None else tv[coded_m]
            qi, qt = ntree.query_nearest(_valid(lots[rest]), all_matches=False)
            out[rest[qi]] = ntc[qt]
            how[rest[qi]] = "nearest"
            if val is not None:
                val[rest[qi]] = ntv[qt]
    return out.astype(str), how.astype(str), val


def _valid(geoms: np.ndarray) -> np.ndarray:
    import shapely

    geoms = np.asarray(geoms, dtype=object)
    bad = ~shapely.is_valid(geoms)
    if bad.any():
        geoms = geoms.copy()
        geoms[bad] = shapely.make_valid(geoms[bad])
    return geoms


def solved_read(raw: pd.DataFrame, parcels, year: int, series: str = SERIES) -> pd.DataFrame:
    """The read `raw` (read.COLUMNS) with each lot's code from the series' solve (`majority_codes` on the lots of
    `parcels`, published spelling at `year`) and its confidence (`confidence_source`); its height codes and sheets
    kept."""
    import geopandas as gpd

    s = solve_of(series)
    table = gpd.read_parquet(s.table_file())
    codes = solved_codes(series)
    if len(codes) != len(table):
        how = ("`sfzmaps zonereader assemble final` after `sfzmaps zonereader lots`" if series == SERIES else
               f"{series}'s solve after its lots")
        raise ValueError(f"{s.run_file()} codes {len(codes):,} lots and {s.table_file()} has {len(table):,}: rerun "
                         f"{how}")
    source = confidence_source(series)
    geom = parcels.drop_duplicates("blklot").set_index("blklot").geometry
    lots = geom.reindex(raw["blklot"].astype(str)).to_numpy()
    code, _, post = _majority(lots, table.geometry.to_numpy(), codes,
                              posterior(series) if source == "posterior" else None)
    spelled = {c: published_code(c, year, strict=series == SERIES) for c in set(code) if c and c != "UNKNOWN"}
    out = raw.copy()
    out["code"] = pd.Series([spelled.get(c) for c in code], index=out.index, dtype=object)
    given = score(series) if source == "score" else post
    out["confidence"] = np.where(out["code"].notna(), given, 0.0)
    return out


def _polygonal_only(geom):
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


def _split_line_parcels(
    sub,
    series: str,
    year: int,
    *,
    height_series: str | None = None,
    height_overridden: set[str] | None = None,
):
    """Split parcels in `sub` wherever the line-map solve's wall-split sub-parcels assign >= 2 distinct
    published codes (or a genuine `UNKNOWN` piece alongside a coded piece) that genuinely belong inside the
    parcel (either >= 50% of the sub-parcel lies inside the parcel — exact majority ownership — or the
    overlap's hydraulic thickness exceeds 1 grid pixel `FT_PER_PX = 4 ft`, rejecting 1–2 ft GIS
    polygon-registration slivers without magic area/share cutoffs)."""
    import geopandas as gpd
    import shapely
    from shapely import STRtree
    from shapely.ops import unary_union
    from sfzmaps.districts.categories import category_for
    from sfzmaps.zonereader import grid

    s = solve_of(series)
    if not s.table_file().is_file():
        return sub
    table = gpd.read_parquet(s.table_file())
    raw_codes = solved_codes(series)
    if len(raw_codes) != len(table):
        return sub

    # Spell each distinct non-empty/non-UNKNOWN sub-parcel code once; keep `"UNKNOWN"` as its own sentinel
    # so genuine unread sub-parcels inside a split lot are never silently painted over by a coded neighbor.
    spelled_map = {
        c: published_code(c, year, strict=series == SERIES)
        for c in set(raw_codes)
        if c and c != "UNKNOWN"
    }
    pub_codes = np.array(
        ["UNKNOWN" if c == "UNKNOWN" else (spelled_map.get(c) or "") for c in raw_codes],
        dtype=object,
    )
    keep = pub_codes != ""
    if not keep.any():
        return sub

    tg = _valid(table.geometry.to_numpy()[keep])
    tc = pub_codes[keep].astype(str)
    tg_areas = shapely.area(tg)
    source = confidence_source(series)
    tv = None
    if source == "posterior":
        p_arr = posterior(series)
        tv = None if p_arr is None else np.asarray(p_arr, dtype=float)[keep]
    fixed_conf = score(series) if source == "score" else None

    lg = _valid(sub.geometry.to_numpy())
    tree = STRtree(tg)
    li, ti = tree.query(lg, predicate="intersects")
    if len(li) == 0:
        return sub

    inter = shapely.intersection(lg[li], tg[ti])
    areas = shapely.area(inter)
    pos = areas > 0
    if not pos.any():
        return sub
    li, ti, inter, areas = li[pos], ti[pos], inter[pos], areas[pos]

    # Discard 1–2 ft GIS polygon-registration slivers: keep any overlap where either the sub-parcel's
    # majority (>= 50%) lies inside this parcel OR its hydraulic thickness (2 * area / perim) >= 1 grid pixel.
    perims = shapely.length(inter)
    real_ov = (areas >= 0.5 * tg_areas[ti]) | ((perims > 0) & ((2.0 * areas / np.maximum(perims, 1e-6)) >= grid.FT_PER_PX))
    if not real_ov.any():
        return sub
    li, ti, inter, areas = li[real_ov], ti[real_ov], inter[real_ov], areas[real_ov]

    # Sum qualifying intersection area per (parcel_row, code) to identify genuinely multi-code parcels
    ov = pd.DataFrame({"lot": li, "code": tc[ti], "area": areas})
    qual = ov.groupby(["lot", "code"], as_index=False)["area"].sum()
    counts = qual.groupby("lot")["code"].nunique()
    split_lots = set(counts[counts >= 2].index.tolist())
    if not split_lots:
        return sub

    # Index intersections for only the ~1-2% of parcels that actually split
    by_lot_idx: dict[int, list[int]] = {}
    for k, lot_i in enumerate(li.tolist()):
        if lot_i in split_lots:
            by_lot_idx.setdefault(lot_i, []).append(k)

    # Optional height sub-parcel lookup for split pieces
    h_geom = h_codes = None
    if height_series and solve_of(height_series).run_file().is_file():
        hs = solve_of(height_series)
        ht = gpd.read_parquet(hs.table_file())
        hc = solved_codes(height_series)
        if len(hc) == len(ht):
            h_geom = ht.geometry.to_numpy()
            h_codes = hc

    sub_reset = sub.reset_index(drop=True)
    out_rows: list[dict] = []
    split_piece_indices: list[int] = []
    split_piece_geoms: list = []

    for row_i in range(len(sub_reset)):
        base_row = sub_reset.iloc[row_i].to_dict()
        if row_i not in split_lots:
            out_rows.append(base_row)
            continue

        g_valid = _polygonal_only(lg[row_i])
        if g_valid is None or g_valid.is_empty:
            out_rows.append(base_row)
            continue

        qual_codes = set(qual.loc[qual["lot"] == row_i, "code"].tolist())
        geoms_by_c: dict[str, list] = {}
        area_by_c: dict[str, float] = {}
        wpost_by_c: dict[str, float] = {}
        for k in by_lot_idx.get(row_i, []):
            c = str(tc[ti[k]])
            if c not in qual_codes:
                continue
            geoms_by_c.setdefault(c, []).append(inter[k])
            a_k = float(areas[k])
            area_by_c[c] = area_by_c.get(c, 0.0) + a_k
            if tv is not None:
                wpost_by_c[c] = wpost_by_c.get(c, 0.0) + a_k * float(tv[ti[k]])

        pieces: list[tuple[str, object, float]] = []
        for c in sorted(geoms_by_c):
            u = _polygonal_only(shapely.make_valid(unary_union(geoms_by_c[c])))
            if u is not None and not u.is_empty and u.area >= 1.0:
                if c == "UNKNOWN":
                    conf_c = 0.0
                elif fixed_conf is not None:
                    conf_c = float(fixed_conf)
                elif tv is not None:
                    conf_c = wpost_by_c[c] / max(area_by_c[c], 1e-9)
                else:
                    conf_c = float(base_row["confidence"])
                pieces.append((c, u, round(conf_c, 3)))

        if len(pieces) < 2:
            out_rows.append(base_row)
            continue

        # Absorb any small residual sliver (e.g. from 1-ft parcel edge mismatch) into the most-touching piece
        covered = unary_union([p for _, p, _ in pieces])
        rem = _polygonal_only(shapely.make_valid(shapely.difference(g_valid, covered)))
        if rem is not None and not rem.is_empty and rem.area >= 1.0:
            rem_parts = [g for g in shapely.get_parts(rem) if g.geom_type == "Polygon" and not g.is_empty]
            piece_geoms = [p for _, p, _ in pieces]
            for rp in rem_parts:
                # Prefer longest shared boundary, fall back to nearest distance
                shared_len = [float(shapely.length(shapely.intersection(rp, pg))) for pg in piece_geoms]
                if max(shared_len) > 0:
                    best_k = int(np.argmax(shared_len))
                else:
                    best_k = int(np.argmin([float(shapely.distance(rp, pg)) for pg in piece_geoms]))
                merged = _polygonal_only(shapely.make_valid(unary_union([piece_geoms[best_k], rp])))
                if merged is not None and not merged.is_empty:
                    piece_geoms[best_k] = merged
            pieces = [(c, pg, cf) for (c, _, cf), pg in zip(pieces, piece_geoms)]

        total_area = sum(p.area for _, p, _ in pieces)
        if len(pieces) < 2 or total_area < 0.99 * g_valid.area:
            out_rows.append(base_row)
            continue

        h_ov = height_overridden is not None and str(base_row["blklot"]) in height_overridden
        for c, pg, cf in pieces:
            r_new = dict(base_row)
            if c == "UNKNOWN":
                r_new["code"] = None
                r_new["category"] = None
                r_new["confidence"] = 0.0
            else:
                r_new["code"] = c
                r_new["category"] = category_for(c, year)
                r_new["confidence"] = cf
            r_new["geometry"] = pg
            if not h_ov:
                split_piece_indices.append(len(out_rows))
                split_piece_geoms.append(pg)
            out_rows.append(r_new)

    if split_piece_geoms and h_geom is not None and h_codes is not None:
        hc_out, _ = majority_codes(split_piece_geoms, h_geom, h_codes)
        for out_i, hc_val in zip(split_piece_indices, hc_out.tolist()):
            if hc_val and hc_val != "UNKNOWN":
                out_rows[out_i]["height_code"] = hc_val

    return gpd.GeoDataFrame(out_rows, geometry="geometry", crs=sub.crs)


def split_historic_parcels(
    g,
    series: str,
    year: int,
    *,
    overridden: set[str] | None = None,
    height_series: str | None = None,
    height_overridden: set[str] | None = None,
):
    """Split multi-zone parcels into their exact historic zoning sub-polygons before dissolving into
    `districts.fgb` and rendering in `shared`:
      - Pattern series (`1921`..`1948`): splits along `PatternNet`'s dense 8 ft/px `class_grid.png`.
      - Line series (`1960`..`2000`): splits directly from solved `WallMapNet` wall-split sub-parcels.
    Parks (`category == 'public'`), uncoded parcels, and explicitly overridden parcels pass through unchanged."""
    import geopandas as gpd
    from sfzmaps.districts.categories import category_for
    from sfzmaps.zonereader.pattern.split import split_multi_zone_parcels

    if g.empty:
        return g
    ov_mask = g["blklot"].astype(str).isin(overridden) if overridden else np.zeros(len(g), dtype=bool)
    keep_as_is = (g["category"] == "public") | g["code"].isna() | (g["code"].astype(str) == "") | ov_mask
    sub = g[~keep_as_is]
    if sub.empty:
        return g

    cols = list(g.columns)
    if paths.is_pattern(series):
        split_gdf = split_multi_zone_parcels(sub, sub["code"].astype(str).to_numpy(), series)
        # Preserve metadata columns from each parent parcel row by blklot
        meta_cols = [c for c in cols if c not in ("blklot", "code", "category", "geometry")]
        meta = sub.drop_duplicates("blklot").set_index("blklot")[meta_cols]
        for c in meta_cols:
            split_gdf[c] = split_gdf["blklot"].map(meta[c])
        split_gdf["category"] = [category_for(c, year) for c in split_gdf["code"].astype(str)]
        split_sub = split_gdf[cols]
    else:
        split_sub = _split_line_parcels(
            sub, series, year, height_series=height_series, height_overridden=height_overridden,
        )[cols]

    parts = [g[keep_as_is][cols], split_sub[cols]]
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=g.crs)


def split_multi_zone(g, series: str, year: int):
    """Historic multi-zone parcel splitting (pattern and line series) for dissolving into `districts.fgb`."""
    return split_historic_parcels(g, series, year)


def solved_height_frame(parcels, height_series: str) -> pd.DataFrame:
    """Map assembled height codes from `zonereader/<height_series>/assemble/runs/final.npz` onto `parcels`."""
    import geopandas as gpd

    s = solve_of(height_series)
    table = gpd.read_parquet(s.table_file())
    codes = solved_codes(height_series)
    if len(codes) != len(table):
        raise ValueError(f"{s.run_file()} codes {len(codes):,} lots and {s.table_file()} has {len(table):,}")
    blklots = parcels["blklot"].astype(str).drop_duplicates().reset_index(drop=True)
    geom = parcels.drop_duplicates("blklot").set_index("blklot").geometry
    lots = geom.reindex(blklots).to_numpy()
    code, _ = majority_codes(lots, table.geometry.to_numpy(), codes)
    out_codes = [c if (c and c != "UNKNOWN") else None for c in code]
    return pd.DataFrame({"blklot": blklots, "height_code": pd.Series(out_codes, dtype=object)})


def publish(series: str = SERIES, *, force: bool = False, root: Path | str | None = None) -> Path:
    """Publish `series` from its solve (under `root`, else its own; `assemble.republish`): out/<series>/districts/,
    unless current."""
    from sfzmaps.districts import assemble

    with rooted(series, root):
        return assemble.republish(series, force=force)
