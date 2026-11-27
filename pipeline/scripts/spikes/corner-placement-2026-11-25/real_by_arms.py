"""SPIKE: on the training sheets (placed by #76 trial's placement, check only), the share of scan crossings with n
arms that are real AND whose shape matches their map crossing's within the tolerance: P(usable | n arms)."""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import allowances  # noqa: E402
import place_sheet  # noqa: E402
import rare  # noqa: E402
import streetgraph  # noqa: E402
from sfzmaps.transform import SheetTransform  # noqa: E402

ref = pickle.load(open(place_sheet.OUT / "reference.pkl", "rb"))
al = json.loads((place_sheet.OUT / "allowances.json").read_text())
tol = 3 * math.sqrt(2) * al["sigma_arm_rad"]
shapes = rare.MapShapes(ref["xy"], ref["arms"], tol)
tot, use = {}, {}
for sid in allowances.TRAINING:
    series, sheet = sid.split("/")
    sc = streetgraph.street_crossings(series, sheet)
    T = SheetTransform.from_json(json.loads((allowances.TRIAL / sid / "transform.json").read_text()))
    W = T.to_world(sc["xy"] * [1, -1])
    d, j = cKDTree(ref["xy"]).query(W)
    for i, a in enumerate(sc["arms"]):
        n = len(a)
        ok = d[i] <= 30 and rare.match(rare.shape(a)[1], shapes.shapes[j[i]][1], tol)[0] <= tol
        tot[n] = tot.get(n, 0) + 1
        use[n] = use.get(n, 0) + int(ok)
out = {n: {"n": tot[n], "usable": use[n], "p": use[n] / tot[n]} for n in sorted(tot)}
print(json.dumps(out))
(place_sheet.OUT / "usable_by_arms.json").write_text(json.dumps(out))
