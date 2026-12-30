"""GIS downloads: what is published (the catalog) and when it is out of date (fingerprints).

No network and no paid reads. Not a DVC stage.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from sfzmaps import config, stitch
from sfzmaps.districts.series import SERIES

DOWNLOADS_DIR = config.DATA_DIR / "downloads"
# Bump by hand only to force a refresh the code below doesn't show (say, a GDAL option that
# changes output while the code stays the same): the fingerprints already cover that code.
EXPORTER_VERSION = "2"
_HERE = Path(__file__).parent
# Two change checks per item. A change to the data code (or sources) re-runs GDAL/ogr2ogr; a change
# only to the README/LICENSE/packaging code rewrites the text files and leaves the data alone.
DATA_CODE: dict[str, list[Path]] = {
    "citywide": [_HERE / "rasters.py"],
    "lots": [_HERE / "vectors.py", _HERE / "fields.py"],
    "districts": [_HERE / "vectors.py", _HERE / "fields.py"],
}
# fields.py is in both: it shapes the data files and the README's field table shows it.
# __init__.py is here for latest_name/_EXT, which feed the README's NEWEST URLs.
TEXT_CODE = [_HERE / "readme.py", _HERE / "readme-template.txt", _HERE / "package.py", _HERE / "fields.py",
             _HERE / "__init__.py"]

VECTOR_FORMATS = ("geojson", "gpkg", "shp")
_EXT = {"geojson": "geojson.zip", "gpkg": "gpkg.zip", "shp": "shp.zip", "cog": "tif"}


@dataclass(frozen=True)
class Item:
    key: str  # "<series>/<layer>.<fmt>"
    series: str
    layer: Literal["lots", "districts", "citywide"]
    fmt: Literal["geojson", "gpkg", "shp", "cog"]
    filename: str
    sources: list[Path]
    source_series: str = ""
    map_type: str | None = None


def _item(series: str, layer: str, fmt: str, sources: list[Path],
          source_series: str = "", map_type: str | None = None) -> Item:
    return Item(f"{series}/{layer}.{fmt}", series, layer, fmt,  # type: ignore[arg-type]
                f"{series}-{layer}.{_EXT[fmt]}", sources, source_series or series, map_type)


def latest_name(series: str, layer: str, fmt: str) -> str:
    """The permanent name of the newest file: sfzoning-<series>-<layer>-latest.<ext>."""
    return f"sfzoning-{series}-{layer}-latest.{_EXT[fmt]}"


def scan_layers() -> list[tuple[str, str, str | None]]:
    """Every downloadable scan layer as `(download_series, source_series, map_type)`:
    each primary series in `SERIES`, plus its extra stitched layers (e.g. `1972-height`, `1972-su`,
    `1996-2000-pd`, `1996-2000-cz`)."""
    out: list[tuple[str, str, str | None]] = []
    for s in SERIES:
        out.append((s, s, None))
        for mt in stitch.extra_layers(s):
            out.append((stitch.layer_series_name(s, mt), s, mt))
    return out


def resolve_scan_layer(download_series: str) -> tuple[str, str | None]:
    """Map a download series name to `(source_series, map_type)`."""
    for ds, src, mt in scan_layers():
        if ds == download_series:
            return src, mt
    return download_series, None


def citywide_sources(series: str, map_type: str | None = None) -> list[Path]:
    """Every placed sheet's `data/warp/<series>/<sheet>/warped_paper.tif` and footprint for `map_type`
    (or the series' primary layer when None), plus the stitching code and fitted seam model."""
    from sfzmaps import seam

    warp_dir = config.DATA_DIR / "warp" / series
    all_tifs = sorted(warp_dir.glob("*/warped_paper.tif"))
    keep = set(stitch.layer_sheets(series, [t.parent.name for t in all_tifs], map_type=map_type))
    tifs = [t for t in all_tifs if t.parent.name in keep]
    out: list[Path] = []
    for t in tifs:
        out.append(t)
        for sibling in ("warped_paper.footprint.geojson", "warped.tif"):
            p = t.with_name(sibling)
            if p.exists():
                out.append(p)
    if not tifs:
        return []
    extra = [Path(stitch.__file__), Path(seam.__file__)]
    sm = seam.model_path()
    if sm.is_file():
        extra.append(sm)
    return out + extra


def catalog() -> list[Item]:
    items: list[Item] = []
    vector_series = [s for s, i in SERIES.items() if i.role == "use"] + ["today"]
    for s in vector_series:
        d = config.OUT_DIR / s / "districts"
        if not (d / "parcels.fgb").exists():
            continue
        for layer, name in (("lots", "parcels.fgb"), ("districts", "districts.fgb")):
            for fmt in VECTOR_FORMATS:
                items.append(_item(s, layer, fmt, [d / name]))
    for ds, src, mt in scan_layers():
        src_files = citywide_sources(src, map_type=mt)
        if src_files:
            items.append(_item(ds, "citywide", "cog", src_files, source_series=src, map_type=mt))
    return items


def _rel(p: Path) -> str:
    for base in (config.DATA_DIR, Path(stitch.__file__).parent):
        try:
            return str(p.relative_to(base))
        except ValueError:
            pass
    return p.name


def data_fingerprint(item: Item, exporter_version: str) -> str:
    """The item's sources, the code that writes its data, and the exporter version."""
    h = hashlib.sha256()
    for rel, digest in sorted((_rel(p), stitch._sha256(p)) for p in item.sources):
        h.update(f"{rel}\0{digest}\n".encode())
    for p in DATA_CODE[item.layer]:
        h.update(f"code:{p.name}\0{stitch._sha256(p)}\n".encode())
    # TIFFTAG_COPYRIGHT (rasters.py) also carries config.RUMSEY_CREDIT, which is deliberately not
    # hashed here: if that credit changes, bump EXPORTER_VERSION to re-run the images.
    h.update(f"exporter:{exporter_version}".encode())
    return h.hexdigest()


def fingerprint(item: Item, exporter_version: str) -> str:
    """The data fingerprint plus the README/LICENSE/packaging code."""
    h = hashlib.sha256(data_fingerprint(item, exporter_version).encode())
    for p in TEXT_CODE:
        h.update(f"text:{p.name}\0{stitch._sha256(p)}\n".encode())
    h.update(f"rumsey:{config.RUMSEY_CREDIT}".encode())  # feeds the README credit
    return h.hexdigest()


def run_tool(*cmd: str) -> None:
    """Run a GDAL command line; on failure raise with GDAL's own stderr in the message."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}): {r.stderr.strip() or r.stdout.strip()}")


def _commit() -> str:
    repo = Path(__file__).resolve().parent
    r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def _today() -> str:
    return datetime.date.today().isoformat()


def _sha256_file(p: Path) -> str:
    return stitch._sha256(p)


def run(series: list[str] | None = None, log=lambda line: None) -> dict:
    """Write what is out of date under DOWNLOADS_DIR and return (and write) index.json.

    An item whose fingerprint equals the previous index entry, and whose file exists, is left alone
    (not even its date changes). If only the README/LICENSE code changed (same data_fingerprint), just
    the text files are rewritten; GDAL does not run. `series` limits the work; entries of other series are kept.
    """
    import tempfile

    from sfzmaps.downloads import package, rasters, readme as readme_mod, sheets as sheets_mod, vectors

    root = DOWNLOADS_DIR
    root.mkdir(parents=True, exist_ok=True)
    index_path = root / "index.json"
    prev: dict = json.loads(index_path.read_text()) if index_path.exists() else {}
    prev_files = prev.get("files", {})
    commit = _commit()
    items = catalog()
    everything = {i.series for i in items}
    known = everything | set(prev.get("sheets", {})) | {s for s in SERIES if (config.WORK_DIR / s).is_dir()}
    unknown = sorted(set(series or []) - known)
    if unknown:
        raise ValueError(f"unknown series: {', '.join(unknown)} (known: {', '.join(sorted(known))})")
    wanted = set(series) if series else everything
    files: dict = {k: v for k, v in prev_files.items() if v.get("series") not in wanted}
    sheets: dict = {k: v for k, v in prev.get("sheets", {}).items() if k not in wanted}
    readmes: dict = {k: v for k, v in prev.get("readme", {}).items() if k not in wanted}
    updated = _today()
    for item in items:
        if item.series not in wanted:
            continue
        dfp = data_fingerprint(item, EXPORTER_VERSION)
        fp = fingerprint(item, EXPORTER_VERSION)
        out = root / item.series / item.filename
        old = prev_files.get(item.key)
        extra_ok = all((root / e).exists() for e in (old or {}).get("extra", []))
        reusable = bool(old and old.get("data_fingerprint") == dfp and out.exists() and extra_ok
                        and old.get("path") == f"{item.series}/{item.filename}")
        if reusable and old.get("fingerprint") == fp:
            files[item.key] = old
            log(f"same   {item.key}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        rel_path = f"{item.series}/{item.filename}"
        have_old = bool(old and out.exists() and old.get("path") == rel_path)
        if item.layer == "citywide":
            new_readme = package.item_readme(item, updated, commit)
            if reusable:  # text only: the image stays as it is
                tmp_img, size, sha = None, old["bytes"], old["sha256"]
            else:
                tmp_img = out.with_name(out.name + ".next")  # the old image survives for comparison
                rasters.write_image(item, tmp_img)
                size, sha = tmp_img.stat().st_size, _sha256_file(tmp_img)
            if have_old and extra_ok and sha == old["sha256"] and package.sidecar_text(out, item) == (
                    _undated(new_readme), package.LICENSE_TEXT):
                if tmp_img:
                    tmp_img.unlink()
                files[item.key] = {**old, "data_fingerprint": dfp, "fingerprint": fp}
                log(f"same   {item.key}  (content unchanged)")
                continue
            if tmp_img:
                if have_old and sha == old["sha256"]:
                    tmp_img.unlink()  # same pixels: keep the published file as it is
                    size = old["bytes"]
                else:
                    os.replace(tmp_img, out)
            extra = package.write_sidecars(out, item, updated, commit)
            log(f"{'text  ' if reusable else 'wrote '} {item.key}")
        else:
            if reusable:  # text only: the same data members
                members = package.data_members(out)
            else:
                with tempfile.TemporaryDirectory() as t:
                    members = {p.name: p.read_bytes() for p in vectors.write_layers(item, Path(t))}
            if have_old and package.zip_content(out) == (
                    members, _undated(package.item_readme(item, updated, commit)), package.LICENSE_TEXT):
                files[item.key] = {**old, "data_fingerprint": dfp, "fingerprint": fp}
                log(f"same   {item.key}  (content unchanged)")
                continue
            package.write_zip(out, members, item, updated, commit)
            extra, size, sha = [], out.stat().st_size, _sha256_file(out)
            log(f"{'text  ' if reusable else 'wrote '} {item.key}  ({size:,} bytes)")
        files[item.key] = {
            "series": item.series, "layer": item.layer, "fmt": item.fmt,
            "path": rel_path, "data_fingerprint": dfp, "fingerprint": fp,
            "bytes": size, "sha256": sha, "extra": extra, "made": updated,
        }
    for s in sorted(wanted & everything):
        entries = sheets_mod.sheet_entries(s, prev.get("sheets", {}).get(s))
        if not entries:
            continue
        sheets[s] = entries
        old_readme = prev.get("readme", {}).get(s)
        new_readme = readme_mod.readme(s, "sheets", updated, commit)
        if (old_readme is not None and prev.get("sheets", {}).get(s) == entries
                and _undated(old_readme) == _undated(new_readme)):
            readmes[s] = old_readme  # nothing changed, text included: keep its date
        else:
            readmes[s] = new_readme
    index = {
        "commit": prev.get("commit", commit) if not _anything_written(prev, files, sheets, readmes) else commit,
        "license": readme_mod.LICENSE_TEXT,
        "files": dict(sorted(files.items())),
        "sheets": dict(sorted(sheets.items())),
        "readme": dict(sorted(readmes.items())),
    }
    text = json.dumps(index, indent=2) + "\n"
    if not index_path.exists() or index_path.read_text() != text:
        part = index_path.with_name("index.json.part")
        part.write_text(text)
        os.replace(part, index_path)  # a reader never sees a half-written index
    return index


def _undated(readme_text: str) -> str:
    """A README without its LAST UPDATED line (date and build), to compare the rest."""
    return re.sub(r"(?m)^(LAST UPDATED\n).*$", r"\1", readme_text)


def _anything_written(prev: dict, files: dict, sheets: dict, readmes: dict) -> bool:
    return (prev.get("files"), prev.get("sheets"), prev.get("readme")) != (files, sheets, readmes) or "commit" not in prev
