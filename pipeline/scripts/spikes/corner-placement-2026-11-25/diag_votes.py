"""SPIKE debugging: how much vote weight lands near the true placement (today's placement's best similarity, used
only to check), with one scan code per pair (m=2) and with all 28 (m=8); and the weight of the biggest wrong bin."""
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import calibrate  # noqa: E402
import geom  # noqa: E402
import place_sheet  # noqa: E402
import vote  # noqa: E402

sid = sys.argv[1]
with open(place_sheet.OUT / "prep.pkl", "rb") as f:
    ref0 = pickle.load(f)["ref0"]
nums = place_sheet.training_numbers()
with open(place_sheet.OUT / "locate_index.pkl", "rb") as f:
    idx = pickle.load(f)
rm = calibrate.real_matches_today(sid)
scan = rm["sc"]["xy"]
h, w = rm["page_shape"]
page_box = np.array([[0.0, -h], [w, 0.0]])
truth = geom.similarity(rm["P"], rm["W"])
c = page_box.mean(0)[None]
tC = geom.apply(*truth, c)[0]
cells = lambda bi: calibrate.cells_from_table(nums["table"], bi)
for m in (2, 8):
    dbg = {}
    res = vote.locate(scan, None, page_box, ref0["xy"], idx, cells, nums["extra"], nums["tau"], table=nums["table"],
                      debug=dbg, scan_m=m)
    wid = dbg["wid"]
    near = ((np.abs(np.log(dbg["s"]) - math.log(truth[0])) <= 1.5 * wid[0])
            & (np.abs(np.angle(np.exp(1j * (dbg["th"] - truth[1])))) <= 1.5 * wid[1])
            & (np.hypot(*(dbg["C"] - tC).T) <= 1.5 * wid[2]))
    print(f"m={m}: codes used {dbg['n_codes']} of {dbg['n_codes_all']}; votes {len(dbg['s'])}; weight near truth "
          f"{dbg['w'][near].sum():.1f} ({near.sum()} votes); winning peak weight {res['votes']:.1f}; result "
          f"{res['result']}; {res['seconds']} s; bins {np.round(wid, 4).tolist()}")
