"""SPIKE: how rough may the rough position be?  For each of the 8 sheets, start the trimmed ICP from the located
placement moved by d ft (8 directions), or scaled / turned, and count the starts that come back to the same placement
(page centre within one street width, locate.STREET_FT).  Check only; writes seeded_range.json."""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import geom  # noqa: E402
import locate as loc  # noqa: E402
import place_sheet  # noqa: E402
import rough_vs_final  # noqa: E402
import seeded  # noqa: E402
import streetgraph  # noqa: E402

SHIFTS = [50, 100, 150, 200, 300, 400, 600, 800, 1600]
SCALES = [0.5, 1, 2, 3, 5, 10]            # per cent, both signs
TURNS = [0.25, 0.5, 1, 2, 3, 5]           # degrees, both signs


def main():
    import cv2
    with open(place_sheet.OUT / "prep.pkl", "rb") as f:
        map_xy = pickle.load(f)["ref0"]["xy"]
    mtree = cKDTree(map_xy)
    keep = 1 - place_sheet.training_numbers()["extra"]
    out = {}
    for sid in rough_vs_final.SHEETS:
        series, sheet = sid.split("/")
        scan = streetgraph.street_crossings(series, sheet)["xy"]
        h, w = cv2.imread(str(place_sheet.PIPE / "data" / "work" / series / sheet / "page.png"), 0).shape
        centre = np.array([[w / 2, -h / 2]])
        pl0, _ = rough_vs_final.rough_placement(sid)
        s, th, t = seeded.tricp(scan, pl0, map_xy, mtree, keep)[0]
        home = geom.apply(s, th, t, centre)[0]

        def back(pl):
            p = seeded.tricp(scan, pl, map_xy, mtree, keep)[0]
            return math.dist(geom.apply(*p, centre)[0], home) <= loc.STREET_FT

        def about_centre(s2, th2):
            """The placement with scale s2 and turn th2 that keeps the page centre where it is."""
            return s2, th2, home - geom.apply(s2, th2, np.zeros(2), centre)[0]
        rec = {"shift_ft": {}, "scale_pct": {}, "turn_deg": {}}
        for d in SHIFTS:
            rec["shift_ft"][d] = sum(back((s, th, t + d * np.array([math.cos(a), math.sin(a)])))
                                     for a in np.arange(8) * math.pi / 4)
        for p in SCALES:
            rec["scale_pct"][p] = sum(back(about_centre(s * (1 + sg * p / 100), th)) for sg in (-1, 1))
        for g in TURNS:
            rec["turn_deg"][g] = sum(back(about_centre(s, th + sg * math.radians(g))) for sg in (-1, 1))
        out[sid] = rec
        print(f"{sid:44s} shifts (of 8) " + " ".join(f"{d}:{n}" for d, n in rec["shift_ft"].items())
              + " | scale % (of 2) " + " ".join(f"{d}:{n}" for d, n in rec["scale_pct"].items())
              + " | turn deg (of 2) " + " ".join(f"{d}:{n}" for d, n in rec["turn_deg"].items()), flush=True)
    (place_sheet.OUT / "seeded_range.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
