"""SPIKE: where the voting's time goes, on one sheet alone (cProfile, top 15 by own time)."""
import cProfile
import pickle
import pstats
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import calibrate  # noqa: E402
import place_sheet  # noqa: E402
import streetgraph  # noqa: E402
import vote  # noqa: E402
import os
vote.V_MAX = int(os.environ.get("V_MAX", vote.V_MAX))

sid = sys.argv[1]
series, sheet = sid.split("/")
with open(place_sheet.OUT / "prep.pkl", "rb") as f:
    ref0 = pickle.load(f)["ref0"]
nums = place_sheet.training_numbers()
with open(place_sheet.OUT / "locate_index.pkl", "rb") as f:
    idx = pickle.load(f)
sel = os.environ.get("BANDSEL")
if sel:                       # keep the chosen code sizes (their positions stay, so cells(bi) stay right)
    keepb = {int(x) for x in sel.split(",")}
    for bi, b in enumerate(idx):
        if bi not in keepb:
            b["mq4"] = b["mq4"][:0]
            b["tree"] = b["tree"].__class__(np.zeros((1, 4)) + 1e9)
sc = streetgraph.street_crossings(series, sheet)
import cv2
h, w = cv2.imread(str(place_sheet.PIPE / "data" / "work" / series / sheet / "page.png"), 0).shape
page_box = np.array([[0.0, -h], [w, 0.0]])
cells = lambda bi: calibrate.cells_from_table(nums["table"], bi)
pr = cProfile.Profile()
pr.enable()
res = vote.locate(sc["xy"], None, page_box, ref0["xy"], idx, cells, nums["extra"], nums["tau"], table=nums["table"])
pr.disable()
print(res["result"], res["seconds"], "s; votes", res["seconds_vote"], "s; margins", round(res["margin_own"],1), res["margin_runner"], "votes total", res["votes_total"], "peak votes", round(res["votes"],1))
pstats.Stats(pr).sort_stats("tottime").print_stats(15)
