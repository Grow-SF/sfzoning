"""SPIKE (2026-11-27): pick each sheet's placement so the series tiles the city.  Owner: "yes, I like #1".

Step 3 picks, for each sheet alone, the fitted candidate whose matches agree most; that count favours the busier
parts of today's map (1921 Bayview landed on its neighbours' ground).  Here the sheets are picked together:

  a candidate's NEW GROUND is the today's crossings it matches that no other sheet's chosen placement matches.  A
  sheet laid on a neighbour's ground matches crossings the neighbour already has; laid on its own ground it matches
  crossings nobody else does.  A candidate is scored by step 3's own score counted on its new ground only (how much
  its new-ground matches agree with each other).  (Counting new-ground matches alone was tried first: it fixed
  Bayview and broke Lake Merced, whose few matches all lie in the strip it shares with the Sunset sheet.)

Start from step 3's picks; in turn, each sheet takes its candidate with the best new-ground score against the others'
current picks; repeat until no sheet changes (PASSES at most, reported).  Check only: each pick's page centre against
today's placement.

usage: repick.py SERIES [--write]   (--write: the picks' transform.json into data/place/street-fingerprint/repick/)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import eigen  # noqa: E402
import fingerprint as fp  # noqa: E402
import run_series  # noqa: E402
import spectrum  # noqa: E402
import place_sheet  # noqa: E402
import vote as oldvote  # noqa: E402
from sfzmaps import config, runner  # noqa: E402
from sfzmaps.transform import GCP, SheetTransform  # noqa: E402

PASSES = 10                # engineering: a stop for a loop that should settle by itself (passes used are printed)


def new_score(c: dict, taken: set) -> float:
    """Step 3's score of a candidate counted only on new ground: half the sum of its agreement table over the
    matches whose map crossing no other sheet's pick matches."""
    keep = np.array([a not in taken for a in c["ca"]])
    return float(c["M"][np.ix_(keep, keep)].sum()) / 2


def main(series: str, write: bool):
    spectrum.MAX_SIDE = run_series.SIDE
    city = sheetdata.city()
    tree = cKDTree(city["xy"])
    nums = place_sheet.training_numbers()
    cvec = oldvote.cells_vec_from_table(nums["table"], len(nums["table"]["bands"]) - 1)
    core = min(c["core"] for c in nums["table"]["bands"][-1]["cells"] if "core" in c)
    tol = 3 * math.sqrt(2) * core
    zone = fp.zone_ft(city["xy"])
    todo, _ = run_series.sheets_of(series)
    cands = {}
    for sid in todo:
        rec = run_series.place(sid, city, tree, nums, cvec, tol, zone)
        scan = sheetdata.scan(sid)["xy"]
        cands[sid] = []
        for r in rec.get("_spikes", []):
            if len(r["pairs"]) < 4:
                continue
            ci, ca = np.array([i for i, _ in r["pairs"]]), np.array([a for _, a in r["pairs"]])
            # step 3's own table of agreement between the accepted matches (its score is half this table's sum)
            M = eigen.affinity(scan, r["pl"], city["xy"], ci, ca, cvec)
            cands[sid].append({"score": r["score"], "pairs": r["pairs"], "map": {a for _, a in r["pairs"]},
                               "ca": ca, "M": M})
    pick = {sid: 0 for sid in cands if cands[sid]}
    for n_pass in range(1, PASSES + 1):
        changed = []
        for sid in pick:
            taken = set().union(*[cands[s][pick[s]]["map"] for s in pick if s != sid])
            new = [new_score(c, taken) for c in cands[sid]]
            best = int(np.argmax(new))
            if best != pick[sid]:
                changed.append((sid, pick[sid] + 1, best + 1))
                pick[sid] = best
        print(f"pass {n_pass}: " + ("no sheet changed" if not changed else
                                    "; ".join(f"{s} candidate {a} -> {b}" for s, a, b in changed)), flush=True)
        if not changed:
            break
    for sid in pick:
        sc = sheetdata.scan(sid)
        page = sc["xy"] * [1, -1]
        taken = set().union(*[cands[s][pick[s]]["map"] for s in pick if s != sid])
        rows = [(round(new_score(c, taken)), len(c["map"]), c["score"], len(c["map"] - taken)) for c in cands[sid]]
        c = cands[sid][pick[sid]]
        T = SheetTransform([GCP(float(page[i, 0]), float(page[i, 1]), float(city["xy"][a, 0]),
                                float(city["xy"][a, 1]), "auto") for i, a in c["pairs"]], config.TPS_SMOOTHING)
        wd = sheetdata.PIPE / "data" / "warp" / sid
        Tt = SheetTransform.from_json(json.loads((wd / "transform.json").read_text()), wd)
        centre = np.array([[sc["w"] / 2, sc["h"] / 2]])
        off = float(np.hypot(*(T.to_world(centre) - Tt.to_world(centre))[0]))
        second = sorted((r[0] for k, r in enumerate(rows) if k != pick[sid]), reverse=True)[:1]
        print(f"{sid:28s} picks candidate {pick[sid] + 1} of {len(rows)} (step 3 picked 1): score on new ground "
              f"{rows[pick[sid]][0]} ({rows[pick[sid]][3]} of its {rows[pick[sid]][1]} matches are on new ground; "
              f"whole score {rows[pick[sid]][2]:.0f}); next best candidate's {second[0] if second else '-'}; centre "
              f"{off:.0f} ft from today's", flush=True)
        if write:
            folder = sheetdata.OUT / "repick" / sid               # its own folder: the placements in use stay
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "transform.json").write_text(json.dumps(runner._transform_json(T, "auto")))


if __name__ == "__main__":
    main(sys.argv[1], "--write" in sys.argv)
