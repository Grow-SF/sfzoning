"""Per-sheet download entries: one per placed sheet, with sizes and hashes (not part of any item's fingerprint)."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from sfzmaps import config, stitch


def sheet_entries(series: str, known: list[dict] | None = None) -> list[dict]:
    """One entry per placed sheet for `series` (filtered by `stitch.layer_sheets` when `series`
    is a layered download like `1972`, `1972-height`, `1972-su`, `1996-2000-pd`, `1996-2000-cz`),
    in natural order of sheet id, carrying `"root": "warp"`."""
    from sfzmaps.downloads import resolve_scan_layer

    src_series, map_type = resolve_scan_layer(series)
    all_tifs = sorted((config.DATA_DIR / "warp" / src_series).glob("*/warped_paper.tif"))
    keep = set(stitch.layer_sheets(src_series, [t.parent.name for t in all_tifs], map_type=map_type))
    entries = []
    old = {e["sheet"]: e for e in known or []}
    for tif in all_tifs:
        sheet = tif.parent.name
        if sheet not in keep:
            continue
        st = tif.stat()
        k = old.get(sheet)
        if k and k.get("bytes") == st.st_size and k.get("mtime_ns") == st.st_mtime_ns and k.get("root") == "warp":
            md5, sha = k["md5"], k["sha256"]  # unchanged since the last index: don't read GBs again
        else:
            md5, sha = _md5(tif), stitch._sha256(tif)
        entry = {"sheet": sheet, "name": f"{series}-sheet-{sheet}.tif", "md5": md5,
                 "bytes": st.st_size, "sha256": sha, "mtime_ns": st.st_mtime_ns, "root": "warp"}
        if src_series != series:
            entry["source_series"] = src_series
        entries.append(entry)
    return sorted(entries, key=lambda e: _natural(e["sheet"]))


def _natural(name: str) -> list:
    """"2" before "10", "5a" after "5"; digit runs compare as numbers (parts alternate str, int)."""
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


def _md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
