"""SPIKE debugging: the scan crossings a placement matched to nothing.  For each: how many streets meet there (as
read off the scan), and how far the placement puts it from the nearest crossing of today's map (retired streets'
crossings included).  The matching only considers a map crossing within 4 broad spreads (the allowance table).

usage: diag_unmatched.py SERIES SHEET
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import place_sheet  # noqa: E402
import vote as oldvote  # noqa: E402
from sfzmaps.transform import SheetTransform  # noqa: E402

sid = f"{sys.argv[1]}/{sys.argv[2]}"
T = SheetTransform.from_json(json.loads((sheetdata.OUT / "placed" / sid / "transform.json").read_text()))
sc = sheetdata.scan(sid)
city = sheetdata.city()
nums = place_sheet.training_numbers()
cvec = oldvote.cells_vec_from_table(nums["table"], len(nums["table"]["bands"]) - 1)
reach = 4 * float(cvec(np.array([0.0]))[1][0])
page = sc["xy"] * [1, -1]
matched = {(round(q.px, 3), round(q.py, 3)): (q.wx, q.wy) for q in T.gcps}
taken = cKDTree(np.array(list(matched.values())))
W = T.to_world(page)
d, j = cKDTree(city["xy"]).query(W)
rows = []
for i in range(len(page)):
    if (round(page[i, 0], 3), round(page[i, 1], 3)) in matched:
        continue
    used = taken.query(city["xy"][j[i]])[0] < 1e-6        # its nearest map crossing went to another scan crossing
    rows.append((d[i], len(sc["arms"][i]), bool(used), str(city["status"][j[i]])))
rows.sort()
print(f"{sid}: {len(page)} crossings read off the scan, {len(matched)} matched, {len(rows)} not; the matching looks "
      f"{reach:.0f} ft around each")
for dist, arms, used, st in rows:
    why = ("no crossing of today's map within reach" if dist > reach else
           "its nearest map crossing was given to another scan crossing" if used else
           "a map crossing within reach, but the pair agreed with none of the accepted ones")
    print(f"   {arms} streets meet; nearest map crossing {dist:5.0f} ft away ({st}): {why}")
n_far = sum(r[0] > reach for r in rows)
n_used = sum(r[0] <= reach and r[2] for r in rows)
print(f"summary: {n_far} with no map crossing within reach, {n_used} whose map crossing was taken, "
      f"{len(rows) - n_far - n_used} within reach but not agreeing")
