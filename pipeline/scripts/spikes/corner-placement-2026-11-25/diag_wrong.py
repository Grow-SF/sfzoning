"""SPIKE debugging (2026-11-26): on the two sheets placed wrongly, does the right placement (today's placement's best
similarity, used only to check) score above the wrong one that was accepted?  Scored exactly as locate scores."""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import calibrate  # noqa: E402
import geom  # noqa: E402
import locate  # noqa: E402
import place_sheet  # noqa: E402


def main(sid):
    import cv2
    import geopandas as gpd
    from shapely import STRtree

    import allowances
    series, sheet = sid.split("/")
    with open(place_sheet.OUT / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    nums = place_sheet.training_numbers()
    rm = calibrate.real_matches_today(sid)
    sc = rm["sc"]
    scan = sc["xy"]
    h, w = rm["page_shape"]
    page_box = np.array([[0.0, -h], [w, 0.0]])
    streets = gpd.read_parquet(place_sheet.PIPE / "data" / "ref" / "streets.parquet")
    lines = [g for g, a in zip(allowances._lines(streets), streets["active"].astype(str).str.lower() == "true") if a]
    stree = STRtree(lines)
    st = {"paths": calibrate.scan_streets(sc), "tree": stree,
          "bg": calibrate.background_density(stree, ref0["xy"], np.random.default_rng(0)), "extra": nums["street_extra"]}
    right = geom.similarity(rm["P"], rm["W"])
    centre = page_box.mean(0)[None]
    for bi in range(3):
        cells_r = calibrate.cells_from_table(nums["table"], bi)
        cc = geom.apply(*right, centre)[0]
        s = locate._score(scan, right, cc, cells_r, ref0["xy"], nums["extra"], page_box, (), st)
        rv = max(locate._score(scan, r, geom.apply(*r, centre)[0], cells_r, ref0["xy"], nums["extra"], page_box, (), st)
                 for r in locate.rivals(scan, right, page_box))
        print(f"{sid} band {bi}: right placement score {s:.1f}, margin over its own rivals {s - rv:.1f}")
    rec = json.loads((place_sheet.OUT / f"placed__{series}__{sheet}.json").read_text())
    print(f"{sid}: accepted (wrong) score {rec['locate']['score']:.1f}, margin {rec['locate']['margin_own']:.1f}, "
          f"after {rec['locate']['tried']} candidates")


if __name__ == "__main__":
    main(sys.argv[1])
