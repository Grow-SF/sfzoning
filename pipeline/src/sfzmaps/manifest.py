"""manifest.json for one series: the site and review page read it (sheet status, credit, tiles).

A sheet's bounds are those of its placed warped.tif (`place.switch.sheet_folder`: data/warp for a series placed by the
stitch, data/work for every other); a series placed by the stitch lists only the pages that have a placed folder (a
duplicate scan or a height page has none), and its score.json stays data/work's.  It holds no clock time: the same inputs write the same bytes (it is a
declared output of the publish stage)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds

from sfzmaps import config, inputs
from sfzmaps.place import switch
from sfzmaps.score import SheetScore


def _num(x) -> float | None:
    return None if x is None or not math.isfinite(float(x)) else float(x)


def _json(path: Path) -> dict | None:
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def status_of(series: str, sheet_id: str, score: SheetScore) -> str:
    """"edited" / "accepted" from the sheet's review (sfzmaps.inputs), else "passed" or "needs_review"."""
    r = _json(inputs.review_path(series, sheet_id))
    if r and r.get("status") in ("edited", "accepted"):
        return r["status"]
    return "passed" if score.passed else "needs_review"


def bounds_wgs84(warped: Path) -> list[float] | None:
    if not warped.exists():
        return None
    with rasterio.open(warped) as ds:
        b = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
    return [round(v, 6) for v in b]


def write(series: str, scores: dict[str, SheetScore], tile_report=None) -> Path:
    sheets = []
    for sid in sorted(scores, key=lambda s: (len(s), s)):
        if series in switch.SWITCHED and not switch.sheet_folder(series, sid).is_dir():
            continue                     # a page the stitch did not place (a duplicate, a height page) is not listed
        sc = scores[sid]
        d = config.WORK_DIR / series / sid
        extra = _json(d / "score.json") or {}
        sheets.append({
            "sheet_id": sid,
            "status": status_of(series, sid, sc),
            "holdout_p50_ft": _num(sc.holdout_p50_ft),
            "holdout_p95_ft": _num(sc.holdout_p95_ft),
            "ft_per_px": _num(sc.ft_per_px),
            "pass_scale_k": _num(sc.pass_scale_k),
            "pass_median_limit_ft": _num(sc.pass_median_limit_ft),
            "pass_p95_limit_ft": _num(sc.pass_p95_limit_ft),
            "reason": sc.reason,
            "answer_key_fallback": bool(extra.get("answer_key_fallback", False)),
            "bounds_wgs84": bounds_wgs84(switch.sheet_folder(series, sid) / "warped.tif"),
        })
    out = config.OUT_DIR / series / "manifest.json"
    if tile_report is None:   # a rewrite without a tile build keeps the last tile report
        prev = (_json(out) or {}).get("tile_report")
    else:
        prev = {"bytes_total": tile_report.bytes_total,
                "bytes_by_zoom": {str(z): b for z, b in sorted(tile_report.bytes_by_zoom.items())}}
    data = {
        "series": series,
        "credit": config.RUMSEY_CREDIT if series == "1948" else None,
        "pmtiles": f"{series}.pmtiles",
        "tile_report": prev,
        "sheets": sheets,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(out)
    return out
