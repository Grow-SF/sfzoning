"""SPIKE (2026-11-27): the sheets of a series tile the city.  Owner: "yes, I like #1. It can also help correct minor
mis-alignments".  This file measures; it changes no placement.

Every placed sheet's crossings are carried to the map.  For each sheet, against all the other sheets together:
  inside   its crossings that lie on another sheet's ground: within the zone radius (the distance inside which a
           crossing of today's map has 7 others, fingerprint.zone_ft) of one of the other sheets' crossings
  agree    of those, the ones that land on a crossing of another sheet (within the crossing-pair tolerance used
           throughout, 3 x sqrt 2 x the measured core spread): the same crossing drawn on both sheets
Neighbouring sheets repeat a strip along their shared edge, so a rightly placed sheet has a small share inside and
most of that agreeing.

With a sheet name, every candidate the placement fitted for that sheet is measured the same way against the other
sheets as placed (and its page centre's distance from today's placement, check only; "-" when the sheet has no
placement of today's).  The candidates are those of the three step 1 candidates, as in agree_series.py: the list
the picks chose from.  A series whose placements are cut short mid-write is refused (series_set.whole_set).

usage: tiling.py SERIES [SHEET]
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import fingerprint as fp  # noqa: E402
import run_series  # noqa: E402
import agree_series  # noqa: E402
import spectrum  # noqa: E402
import stitch  # noqa: E402
import place_sheet  # noqa: E402
from series_set import whole_set  # noqa: E402
import vote as oldvote  # noqa: E402
from sfzmaps import config  # noqa: E402
from sfzmaps.transform import GCP, SheetTransform  # noqa: E402


def placed_transform(sid: str):
    for kind in stitch.KINDS:
        f = sheetdata.OUT / kind / sid / "transform.json"
        if f.exists():
            return SheetTransform.from_json(json.loads(f.read_text()))
    return None


def against(W: np.ndarray, others: np.ndarray, zone: float, tol: float) -> tuple:
    """(inside, agree) of crossings W against the other sheets' crossings."""
    if not len(others) or not len(W):
        return 0, 0
    d, _ = cKDTree(others).query(W)
    return int((d <= zone).sum()), int((d <= tol).sum())


def main(series: str, sheet: str | None):
    whole_set(series, sheetdata.OUT)                   # reads placed_agree (stitch.KINDS): refuse a cut-short set
    city = sheetdata.city()
    nums = place_sheet.training_numbers()
    core = min(c["core"] for c in nums["table"]["bands"][-1]["cells"] if "core" in c)
    tol = 3 * math.sqrt(2) * core
    zone = fp.zone_ft(city["xy"])
    todo, _ = run_series.sheets_of(series)
    world = {}
    for sid in todo:
        T = placed_transform(sid)
        if T is not None:
            world[sid] = T.to_world(sheetdata.scan(sid)["xy"] * [1, -1])
    if len(world) < 2:
        raise SystemExit(f"{series}: fewer than two placed sheets, nothing to measure against")
    print(f"zone {zone:.0f} ft, agreement within {tol:.0f} ft")
    for sid, W in world.items():
        others = np.vstack([w for s, w in world.items() if s != sid])
        n_in, n_ag = against(W, others, zone, tol)
        print(f"{sid:28s} crossings {len(W):4d} | on another sheet's ground {n_in:4d} ({100 * n_in / len(W):3.0f}%) | "
              f"of those, the same crossing on both sheets {n_ag:4d} ({100 * n_ag / max(n_in, 1):3.0f}%)")
    if sheet is None:
        return
    sid = f"{series}/{sheet}"
    spectrum.MAX_SIDE = run_series.SIDE
    run_series.CANDIDATES = agree_series.CANDIDATES                   # the list the picks chose from
    cvec = oldvote.cells_vec_from_table(nums["table"], len(nums["table"]["bands"]) - 1)
    rec = run_series.place(sid, city, cKDTree(city["xy"]), nums, cvec, tol, zone)
    sc = sheetdata.scan(sid)
    page = sc["xy"] * [1, -1]
    others = np.vstack([w for s, w in world.items() if s != sid])
    wd = sheetdata.PIPE / "data" / "warp" / sid
    tf = wd / "transform.json"
    Tt = SheetTransform.from_json(json.loads(tf.read_text()), wd) if tf.exists() else None
    centre = np.array([[sc["w"] / 2, sc["h"] / 2]])
    print(f"\n{sid}: its {len(rec['_spikes'])} fitted candidates against the other sheets as placed")
    for k, r in enumerate(rec["_spikes"]):
        if len(r["pairs"]) < 4:
            continue
        g = [GCP(float(page[i, 0]), float(page[i, 1]), float(city["xy"][a, 0]), float(city["xy"][a, 1]), "auto")
             for i, a in r["pairs"]]
        T = SheetTransform(g, config.TPS_SMOOTHING)
        n_in, n_ag = against(T.to_world(page), others, zone, tol)
        off = "-" if Tt is None else f"{float(np.hypot(*(T.to_world(centre) - Tt.to_world(centre))[0])):.0f}"
        print(f"  candidate {k + 1:2d}: step 3 score {r['score']:6.0f} | {off:>6s} ft from today's | on another "
              f"sheet's ground {n_in:4d} ({100 * n_in / len(page):3.0f}%) | same crossing on both {n_ag:4d} "
              f"({100 * n_ag / max(n_in, 1):3.0f}%)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="how the placed sheets of a series tile the city")
    ap.add_argument("series")
    ap.add_argument("sheet", nargs="?", help="also measure every candidate fitted for this sheet")
    a = ap.parse_args()
    main(a.series, a.sheet)
