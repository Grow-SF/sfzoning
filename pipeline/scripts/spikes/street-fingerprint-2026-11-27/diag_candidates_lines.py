"""SPIKE debugging: do straight printed lines away from streets (a county line at a sheet's edge) tell a sheet's
candidate placements apart?  Evidence only.

For every candidate the placement fitted (run_series.place: step 3's score, best first), the long straight runs of
today's map that are not alongside a street are searched on the scan under that candidate (lines.py, 1,000 ft or
more, 400 ft either side).  Printed per candidate: step 3's score and matches, how far its page centre is from
today's placement (check only), and the printed lines found: how many, their summed length, and the longest.

usage: diag_candidates_lines.py SERIES SHEET
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import fingerprint as fp  # noqa: E402
import lines  # noqa: E402
import run_series  # noqa: E402
import spectrum  # noqa: E402
import place_sheet  # noqa: E402
import streetgraph  # noqa: E402
import vote as oldvote  # noqa: E402
from sfzmaps import config  # noqa: E402
from sfzmaps.place import inputs, look, measures  # noqa: E402
from sfzmaps.transform import GCP, SheetTransform  # noqa: E402

series, sheet = sys.argv[1], sys.argv[2]
sid = f"{series}/{sheet}"
spectrum.MAX_SIDE = run_series.SIDE
city = sheetdata.city()
tree = cKDTree(city["xy"])
nums = place_sheet.training_numbers()
cvec = oldvote.cells_vec_from_table(nums["table"], len(nums["table"]["bands"]) - 1)
core = min(c["core"] for c in nums["table"]["bands"][-1]["cells"] if "core" in c)
rec = run_series.place(sid, city, tree, nums, cvec, 3 * math.sqrt(2) * core, fp.zone_ft(city["xy"]))
sc = sheetdata.scan(sid)
page = inputs.erased_page(series, sheet)
shape = page.shape[:2]
keep_area = inputs.frame_cut(series, sheet)                        # True on the page's kept map area
ink =cv2.dilate((page < 128).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
mask, _ = streetgraph.street_mask(series, sheet)
street_dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
wd = sheetdata.PIPE / "data" / "warp" / sid
Tt = SheetTransform.from_json(json.loads((wd / "transform.json").read_text()), wd)
centre = np.array([[shape[1] / 2, shape[0] / 2]])
scan_page = sc["xy"] * [1, -1]
print(f"{sid}: {len(rec['_spikes'])} candidates")
for k, r in enumerate(rec["_spikes"]):
    if len(r["pairs"]) < 4:
        continue
    g = [GCP(float(scan_page[i, 0]), float(scan_page[i, 1]), float(city["xy"][a, 0]), float(city["xy"][a, 1]), "auto")
         for i, a in r["pairs"]]
    T = SheetTransform(g, config.TPS_SMOOTHING)
    off = float(np.hypot(*(T.to_world(centre) - Tt.to_world(centre))[0]))
    faces = look._faces_world(series, shape, {"p": measures.Today(T, shape)})
    runs = lines.off_street(lines.straight_runs(faces, 1000.0))
    found, printed, split = lines.search(T, shape, ink, runs, 400.0, street_dist)
    tot = sum(f["length_ft"] for f in printed)
    best = max(printed, key=lambda f: f["length_ft"], default=None)
    # the other side of the matching: today's crossings that fall on the map part of the page, and how many of
    # them a scan crossing was matched to
    q = np.asarray(measures.Today(T, shape).to_page(city["xy"]), float)
    ok = np.isfinite(q).all(1)
    qi = np.round(q[ok]).astype(int)
    inside = (qi[:, 0] >= 0) & (qi[:, 0] < shape[1]) & (qi[:, 1] >= 0) & (qi[:, 1] < shape[0])
    on_map = np.zeros(len(qi), bool)
    on_map[inside] = keep_area[qi[inside, 1], qi[inside, 0]]
    n_on = int(on_map.sum())
    print(f"  candidate {k + 1}: today's crossings on the sheet's map area {n_on}, matched {len(r['pairs'])} "
          f"({100 * len(r['pairs']) / max(n_on, 1):.0f}%), scan crossings {len(scan_page)}")
    print(f"  candidate {k + 1}: step 3 score {r['score']:.0f}, matched {len(r['pairs'])}, centre {off:.0f} ft from "
          f"today's | off-street runs of 1,000 ft or more on the page: {len(found)}; with a printed line: "
          f"{len(printed)}, {tot:.0f} ft in all"
          + (f"; longest {best['length_ft']:.0f} ft, cover {best['cover']:.2f}, found {best['offset_ft']:+.0f} ft "
             f"across" if best else ""), flush=True)
