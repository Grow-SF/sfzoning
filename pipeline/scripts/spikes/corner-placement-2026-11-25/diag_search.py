"""SPIKE debugging (2026-11-26): on a sheet, run the search without accepting for 10 minutes and record every
candidate past the gate: its score, its margin over its own rivals, and (to check only) whether its page centre is
within one street width of today's placement.  When does the right placement first come up, and is it the best?"""
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import calibrate  # noqa: E402
import geom  # noqa: E402
import locate  # noqa: E402
import place_sheet  # noqa: E402

MINUTES = 10               # engineering: how long the measuring search runs


def main(sid):
    import cv2
    import geopandas as gpd
    from shapely import STRtree

    import allowances
    import streetgraph
    from sfzmaps.transform import SheetTransform
    series, sheet = sid.split("/")
    with open(place_sheet.OUT / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    nums = place_sheet.training_numbers()
    cells = lambda bi: calibrate.cells_from_table(nums["table"], bi)
    with open(place_sheet.OUT / "locate_index.pkl", "rb") as f:
        idx = pickle.load(f)
    for b in idx:
        b["tree"] = cKDTree(calibrate._codes(ref0["xy"], b["mq4"]))
    sc = streetgraph.street_crossings(series, sheet)
    h, w = cv2.imread(str(place_sheet.PIPE / "data" / "work" / series / sheet / "page.png"), 0).shape
    page_box = np.array([[0.0, -h], [w, 0.0]])
    streets = gpd.read_parquet(place_sheet.PIPE / "data" / "ref" / "streets.parquet")
    lines = [g for g, a in zip(allowances._lines(streets), streets["active"].astype(str).str.lower() == "true") if a]
    stree = STRtree(lines)
    st = {"paths": calibrate.scan_streets(sc), "tree": stree,
          "bg": calibrate.background_density(stree, ref0["xy"], np.random.default_rng(0)), "extra": nums["street_extra"]}
    got = []
    locate.locate(sc["xy"], st, page_box, ref0["xy"], idx, cells, nums["extra"], nums["gate"], nums["tau"],
                  MINUTES * 60, collect=got)
    wdir = place_sheet.PIPE / "data" / "warp" / series / sheet
    T = SheetTransform.from_json(json.loads((wdir / "transform.json").read_text()), wdir)
    c = np.array([[w / 2, h / 2]])
    truth = T.to_world(c)[0]
    rows = []
    for tried, score, m_own, pl, secs in got:
        off = math.dist(geom.apply(*pl, c * [1, -1])[0], truth)
        rows.append((tried, score, m_own, off, secs))
    right = [r for r in rows if r[3] <= locate.STREET_FT]
    best = max(rows, key=lambda r: r[1]) if rows else None
    print(f"{sid}: {len(rows)} candidates past the gate in {MINUTES} min; right ones {len(right)}; first right at "
          f"candidate {right[0][0] if right else None} ({right[0][4]:.0f} s)" if right else f"{sid}: no right one")
    if best:
        print(f"  best score {best[1]:.1f} at candidate {best[0]}: {'RIGHT' if best[3] <= locate.STREET_FT else 'wrong'}"
              f" ({best[3]:.0f} ft off); best wrong score "
              f"{max([r[1] for r in rows if r[3] > locate.STREET_FT], default=float('nan')):.1f}; "
              f"best right score {max([r[1] for r in right], default=float('nan')):.1f}")
    (place_sheet.OUT / f"search__{series}__{sheet}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main(sys.argv[1])
