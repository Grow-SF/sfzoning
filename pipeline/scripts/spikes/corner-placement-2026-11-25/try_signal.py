"""SPIKE: signal.locate on the 8 sheets; time of the matching only; check against today's placement."""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import calibrate  # noqa: E402
import geom  # noqa: E402
import place_sheet  # noqa: E402
import rare as sig  # noqa: E402
import streetgraph  # noqa: E402
import vote  # noqa: E402

SHEETS = ["1921/20180102094142210", "1921/20180102094149543", "1921/20180102094348509", "1921/20180102100525362",
          "1960/1", "1960/7", "2000-digital-zoning/2000-digital-zoning-p07", "2000-digital-zoning/2000-digital-zoning-p08"]


def main(use_streets: bool):
    import cv2
    import geopandas as gpd
    from shapely import STRtree

    import allowances
    from sfzmaps.transform import SheetTransform
    ref = pickle.load(open(place_sheet.OUT / "reference.pkl", "rb"))
    al = json.loads((place_sheet.OUT / "allowances.json").read_text())
    tol = 3 * math.sqrt(2) * al["sigma_arm_rad"]
    shapes = sig.MapShapes(ref["xy"], ref["arms"], tol)
    usable = {int(k): v["p"] for k, v in json.loads((place_sheet.OUT / "usable_by_arms.json").read_text()).items()}
    nums = place_sheet.training_numbers()
    cvec = vote.cells_vec_from_table(nums["table"], 2)
    st_v = None
    if use_streets:
        streets = gpd.read_parquet(place_sheet.PIPE / "data" / "ref" / "streets.parquet")
        lines = [g for g, a in zip(allowances._lines(streets),
                                   streets["active"].astype(str).str.lower() == "true") if a]
        stree = STRtree(lines)
        bgv = vote.bg_vec(stree, ref["xy"], np.random.default_rng(0))
    for sid in SHEETS:
        series, sheet = sid.split("/")
        sc = streetgraph.street_crossings(series, sheet)
        h, w = cv2.imread(str(place_sheet.PIPE / "data" / "work" / series / sheet / "page.png"), 0).shape
        page_box = np.array([[0.0, -h], [w, 0.0]])
        if use_streets:
            st_v = {"E": vote.street_arrays(calibrate.scan_streets(sc)), "tree": stree, "bgv": bgv,
                    "extra": nums["street_extra"]}
        r = sig.locate(sc["xy"], sc["arms"], page_box, ref["xy"], shapes, cvec, nums["extra"], nums["tau"], st_v, usable=usable)
        wdir = place_sheet.PIPE / "data" / "warp" / series / sheet
        T = SheetTransform.from_json(json.loads((wdir / "transform.json").read_text()), wdir)
        c = np.array([[w / 2, h / 2]])
        off = math.dist(geom.apply(*r["placement"], c * [1, -1])[0], T.to_world(c)[0]) if r else float("nan")
        print(f"{sid:44s} {r['result'] if r else 'none':10s} {r['ms'] if r else '-':>6} ms  centre vs today "
              f"{off:8.0f} ft  margins {r['margin_own']:.0f} / {r['margin_runner']}  "
              f"candidates {r['hypotheses']}" if r else f"{sid}: none", flush=True)


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "streets")
