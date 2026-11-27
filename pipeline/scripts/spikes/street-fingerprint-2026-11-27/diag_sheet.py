"""SPIKE debugging: where one sheet's placement goes wrong.  Evidence only.

usage: diag_sheet.py SHEET_NAME [SERIES]   (series default 1921)

1. Step 1 against the sheet's annotated district: the top candidates, and where the true turn and scale (today's
   placement, check only) ranks.
2. Step 2 at the TRUE turn and scale: is the true position the top spike?  (Separates a step 1 failure from a
   step 2 failure.)
3. Step 3 at the true placement: its score, to compare with the score the wrong winner got.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import districts  # noqa: E402
import eigen  # noqa: E402
import fingerprint as fp  # noqa: E402
import spectrum  # noqa: E402
import geom  # noqa: E402
import place_sheet  # noqa: E402
import seeded  # noqa: E402
import vote as oldvote  # noqa: E402

sid = f"{sys.argv[2] if len(sys.argv) > 2 else '1921'}/{sys.argv[1]}"
spectrum.MAX_SIDE = 2048
city = sheetdata.city()
tree = cKDTree(city["xy"])
nums = place_sheet.training_numbers()
cvec = oldvote.cells_vec_from_table(nums["table"], len(nums["table"]["bands"]) - 1)
core = min(c["core"] for c in nums["table"]["bands"][-1]["cells"] if "core" in c)
tol = 3 * math.sqrt(2) * core
sc = sheetdata.scan(sid)
scan = sc["xy"]
(s_true, th_true, t_true), box, home = sheetdata.truth(sid, sc["h"], sc["w"])
centre = np.array([[sc["w"] / 2, -sc["h"] / 2]])
dbox = districts.box(sid)
district = fp.District(city["xy"], dbox, fp.zone_ft(city["xy"]))
print(f"{sid}: {len(scan)} crossings, {int(sc['skeleton'].sum())} centre-line px; district "
      f"{districts.annotations()[sid]} holds {len(district.xy)} crossings; true {s_true:.3f} ft/px, turn "
      f"{math.degrees(th_true) % 360:.1f} deg")
LPd, rm0 = spectrum.map_log_polar(city["lines"], dbox)
LPs, rs0 = spectrum.scan_log_polar(sc["skeleton"])
cands = spectrum.turn_scale(LPs, rs0, LPd, rm0, n_top=400)
ok = lambda th, s: abs((math.degrees(th - th_true) + 90) % 180 - 90) <= 2 and abs(s / s_true - 1) <= 0.05
rank = next((i + 1 for i, (c, th, s) in enumerate(cands) if ok(th, s)), None)
print("step 1 top 6: " + "; ".join(f"{c:.3f} @ {math.degrees(th):.1f} deg x {s:.2f}" for c, th, s in cands[:6]))
print(f"step 1: the true turn and scale is candidate {rank} of {len(cands)}"
      + (f" (score {cands[rank - 1][0]:.3f})" if rank else ""))
# step 2 at the true turn and scale
peaks, info = fp.vote(fp.turned(scan, s_true, th_true), district, tol, budget=200_000)
print(f"step 2 at the true turn and scale: {info}")
for k, (v, shift) in enumerate(peaks[:5]):
    off = math.dist(geom.apply(s_true, th_true, shift, centre)[0], geom.apply(s_true, th_true, t_true, centre)[0])
    print(f"   spike {k + 1}: votes {v:.2f}, {off:.0f} ft from the true position")
# step 3 at the true placement
pl = seeded.tricp(scan, (s_true, th_true, t_true), city["xy"], tree, 1 - nums["extra"])[0]
res = eigen.match(scan, pl, city["xy"], tree, cvec)
print(f"step 3 from the true placement: fit lands {math.dist(geom.apply(*pl, centre)[0], home):.0f} ft from "
      f"today's centre; matched {len(res['pairs'])} of {len(scan)}; score {res['score']:.0f}")
r = json.loads((sheetdata.OUT / "placed" / sid / "result.json").read_text())
print(f"the run's winner: {r.get('placed_ft_per_px')} ft/px, turn {r.get('placed_turn_deg')}, matched "
      f"{r.get('matched')}, score {r.get('score')}, rival {r.get('rival_score')}")
