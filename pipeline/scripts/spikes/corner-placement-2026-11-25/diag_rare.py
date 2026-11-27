"""SPIKE debugging: the scan's rarest crossings under today's placement (check only): is each a real crossing
(a map crossing within 30 ft), does its shape match that crossing's, is that crossing among its candidates, and how
many arms does each have."""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import place_sheet  # noqa: E402
import rare  # noqa: E402
import streetgraph  # noqa: E402

sid = sys.argv[1]
series, sheet = sid.split("/")
from sfzmaps.transform import SheetTransform
ref = pickle.load(open(place_sheet.OUT / "reference.pkl", "rb"))
al = json.loads((place_sheet.OUT / "allowances.json").read_text())
tol = 3 * math.sqrt(2) * al["sigma_arm_rad"]
shapes = rare.MapShapes(ref["xy"], ref["arms"], tol)
sc = streetgraph.street_crossings(series, sheet)
wdir = place_sheet.PIPE / "data" / "warp" / series / sheet
T = SheetTransform.from_json(json.loads((wdir / "transform.json").read_text()), wdir)
W = T.to_world(sc["xy"] * [1, -1])
d, j = cKDTree(ref["xy"]).query(W)
sh = [rare.shape(a) for a in sc["arms"]]
cands = [shapes.candidates(g) for _, g in sh]
order = sorted((len(c[0]), i) for i, c in enumerate(cands) if len(c[0]))
print(f"tolerance {math.degrees(tol):.1f} deg; scan crossings {len(W)}, with any shape match {len(order)}")
rows = []
for n, i in order[:20]:
    real = d[i] <= 30
    same = rare.match(sh[i][1], shapes.shapes[j[i]][1], tol)[0] <= tol if real else False
    inc = real and j[i] in set(cands[i][0].tolist())
    rows.append((n, len(sh[i][1]), real, same, inc))
    print(f"  look-alikes {n:4d}, arms {len(sh[i][1])}: real {real}, shape matches its map crossing {same}, "
          f"its map crossing among candidates {inc}; map crossing arms {len(shapes.shapes[j[i]][1])}, "
          f"{d[i]:.0f} ft away")
real_all = d <= 30
match_all = [rare.match(sh[i][1], shapes.shapes[j[i]][1], tol)[0] <= tol for i in np.flatnonzero(real_all)]
print(f"all real crossings: {real_all.sum()}; same arm count as their map crossing "
      f"{np.mean([len(sh[i][1]) == len(shapes.shapes[j[i]][1]) for i in np.flatnonzero(real_all)]):.0%}; "
      f"shape within tolerance {np.mean(match_all):.0%}")
