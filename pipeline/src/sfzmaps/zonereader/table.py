"""The April 2000 zoning table: SF Planning's "Historical Zoning Districts - April 2000" lots, the district the table
gives each lot.  Downloaded once from DataSF and checked in (`inputs/zoning-2000/`); the lot index everywhere in the
solver is the row order of that file."""
import csv
import functools
import gzip
import hashlib
import io
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import httpx
import numpy as np
import shapely

from sfzmaps.zonereader import codes, paths

DATASET = "cfhj-8c6b"
NAME = "Historical Zoning Districts - April 2000"
EXPORT_URL = f"https://data.sfgov.org/api/geospatial/{DATASET}?method=export&format=GeoJSON"
TABLE_FILE = "april2000.geojson.gz"
PROVENANCE_FILE = "PROVENANCE.md"
CORRECTIONS_FILE = "table-corrections.csv"
TABLE_CRS = "EPSG:2227"
COMMAND = "uv run sfzmaps zonereader fetch-table"


def _download(url: str) -> bytes:
    """The bytes at `url`, in one request."""
    with httpx.Client(timeout=600, follow_redirects=True) as client:
        r = client.get(url)
        r.raise_for_status()
        return r.content


def fetch_table(dest: Path | None = None) -> dict:
    """Download the whole table once and write `april2000.geojson.gz` (gzip with mtime 0, so the same bytes make the
    same file) and `PROVENANCE.md` into `dest`.  Returns the provenance."""
    dest = Path(dest or paths.TABLE_DIR)
    raw = _download(EXPORT_URL)
    rows = len(json.loads(raw)["features"])
    info = {
        "url": EXPORT_URL, "dataset": DATASET, "name": NAME,
        "publisher": "San Francisco Planning", "license": "PDDL 1.0",
        "fetched": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": rows, "sha256": hashlib.sha256(raw).hexdigest(), "command": COMMAND,
    }
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / TABLE_FILE, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as gz:
        gz.write(raw)
    lines = [f"# {NAME}", "",
             "The checked-in `april2000.geojson.gz` is the dataset's whole-table GeoJSON export, compressed with gzip.",
             "The sha256 is of the uncompressed bytes.", "",
             "| field | value |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in info.items()]
    (dest / PROVENANCE_FILE).write_text("\n".join(lines) + "\n")
    return info


def load_table() -> gpd.GeoDataFrame:
    """The checked-in table in EPSG:2227 feet, in file order: `zoning` and `height_lim` upper-cased and stripped
    ("" where blank), valid geometry, and an `area` column (square feet)."""
    with gzip.open(paths.TABLE_DIR / TABLE_FILE, "rb") as f:
        t = gpd.read_file(io.BytesIO(f.read())).to_crs(TABLE_CRS)
    t["zoning"] = t["zoning"].fillna("").str.strip().str.upper()
    if "height_lim" in t.columns:
        t["height_lim"] = t["height_lim"].fillna("").str.strip().str.upper()
    t["geometry"] = shapely.make_valid(t.geometry.values)
    t["area"] = t.geometry.area
    return t


@functools.lru_cache(maxsize=1)
def load_height_vocabulary(min_lots: int = 2) -> tuple[str, ...]:
    """Canonical SF Planning height/bulk district codes from `april2000.geojson.gz['height_lim']`:
    all single-district valid Article 2.5 height codes (even 1-lot municipal districts like `105-K` or
    split-parcel components), plus dual slash codes appearing on at least `min_lots` parcels."""
    p = paths.TABLE_DIR / TABLE_FILE
    if not p.is_file():
        return ()
    with gzip.open(p, "rt") as f:
        data = json.load(f)
    counts: Counter[str] = Counter()
    singles: set[str] = set()
    for feat in data.get("features", []):
        raw = str(feat.get("properties", {}).get("height_lim") or "").strip()
        if not raw:
            continue
        c = codes.canon_for_series(raw, paths.SERIES_2000_HEIGHT)
        if c and codes.is_valid_code(c, paths.SERIES_2000_HEIGHT):
            counts[c] += 1
            if "/" not in c:
                singles.add(c)
        for part in raw.split("/"):
            cp = codes.canon_for_series(part.strip(), paths.SERIES_2000_HEIGHT)
            if cp and "/" not in cp and codes.is_valid_code(cp, paths.SERIES_2000_HEIGHT):
                singles.add(cp)
    return tuple(sorted(singles | {c for c, n in counts.items() if n >= min_lots}))


def known_and_codes(
    table: gpd.GeoDataFrame,
    *,
    force_table: bool = False,
    series: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """`known`: lots whose zoning (or `height_lim` on a height series) is a single district (not blank; no "/"
    on zoning, valid SF height code on height).  `codes`: each lot's canonical code, "" where not known."""
    s = series or paths.SERIES
    is_h = paths.is_height(s)
    if is_h:
        col = table["height_lim"] if "height_lim" in table.columns else table["zoning"]
        raw = col.fillna("").astype(str).values
        code = np.array([codes.canon_for_series(c, s) if c.strip() else "" for c in raw], dtype=object)
        known = np.array([bool(c and codes.is_valid_code(c, s)) for c in code], dtype=bool)
    else:
        tidied = table["zoning"].map(codes.tidy)
        known = ((tidied != "") & ~tidied.str.contains("/")).values
        code = np.array([codes.canon(c) for c in tidied.values], dtype=object)
    if not (force_table or (s in paths.TABLE_SERIES)):
        known = np.zeros(len(code), bool)
    return known, np.where(known, code, "").astype(str)


def corrected_codes(
    table: gpd.GeoDataFrame,
    *,
    force_table: bool = False,
    series: str | None = None,
) -> np.ndarray:
    """The table's codes with the by-eye checks of `table-corrections.csv` applied (zoning only; a verdict "A"
    sets column A on the listed lots).  Used only to score; the solver never reads it."""
    s = series or paths.SERIES
    known, code = known_and_codes(table, force_table=force_table, series=s)
    if paths.is_height(s):
        return code
    code = code.astype(object)
    row = {b: i for i, b in enumerate(table["blklot"].astype(str).values)}
    with open(paths.TABLE_DIR / CORRECTIONS_FILE, newline="") as f:
        for r in csv.DictReader(f):
            if r["verdict"] == "A":
                for b in r["blklots"].split():
                    if b in row:
                        code[row[b]] = codes.canon(r["A"])
    return np.where(known, code, "").astype(str)
