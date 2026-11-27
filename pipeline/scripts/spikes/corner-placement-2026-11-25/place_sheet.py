"""SPIKE (2026-11-26): place one sheet from its street crossings (locate.py) and write the placement into the spike
root so `sfzmaps warp` and `sfzmaps place measure | warped` run on it unchanged.

  uv run --with skan==0.12.2 python .../place_sheet.py index                 # today's codes, once
  SFZMAPS_DATA_DIR=<root> pixi run uv run --with skan==0.12.2 python .../place_sheet.py place <series/sheet>

Numbers: the allowance table, crossing and street extras, the gate and the threshold all come from the training
sheets' measurements (direct.py, calibrate.py); the ring's 7 neighbours from Task 2; the time cap is engineering.
"""
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import allowances  # noqa: E402
import calibrate  # noqa: E402
import geom  # noqa: E402
import locate  # noqa: E402

PIPE = Path(__file__).resolve().parents[3]
OUT = allowances.OUT                       # pipeline/data/place/corner-spike (this checkout's, not the root's)
ROOT = PIPE / "data" / "find" / "trial" / "corner-spike" / "finder"
TIME_CAP_S = 1800                          # engineering: candidates tried for at most 30 minutes, then "not placed"
RING_K = 7                                 # measured (direct.py ring: 7 on p08, 6 on Section 12; the larger)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def training_numbers() -> dict:
    """The table (the training sheet with the larger median landing error), extras (larger), the gate (lowest 5th
    percentile of right chance scores, crossings + streets) and the threshold (largest wrong margin)."""
    tabs, cal, mar = [], [], []
    for sid in allowances.TRAINING:
        sr, sh = sid.split("/")
        tabs.append(json.loads((OUT / f"direct_table__{sr}__{sh}.json").read_text()))
        cal.append(json.loads((OUT / f"calibration__{sr}__{sh}.json").read_text()))
        mar.append(json.loads((OUT / f"margins__{sr}__{sh}.json").read_text()))
    table = max(tabs, key=lambda tb: np.median([c["median"] for b in tb["bands"] for c in b["cells"]
                                                if "median" in c]))
    n = "points+streets"
    return {"table": table, "extra": max(c["extra"] for c in cal), "street_extra": max(c["street_extra"] for c in cal),
            "gate": min(c[n]["right_q"][1] for c in cal),
            "tau": max(max(m[k][n]) for m in mar for k in ("shift", "turn_scale", "lookalike"))}


def cmd_index():
    with open(OUT / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    nums = training_numbers()
    cells = lambda bi: calibrate.cells_from_table(nums["table"], bi)
    bands = locate.bands_for_map(ref0["xy"])
    log("bands", [(round(a), round(b)) for a, b in bands])
    idx = locate.build_index(ref0["xy"], bands, cells)
    with open(OUT / "locate_index.pkl", "wb") as f:
        pickle.dump(idx, f, protocol=pickle.HIGHEST_PROTOCOL)              # trees too: built once, loaded per sheet
    log("index", [len(b["mq4"]) for b in idx])


def cmd_place(sid: str):
    import cv2
    import geopandas as gpd
    from shapely import STRtree

    import streetgraph
    from sfzmaps import reading, runner
    from sfzmaps.refine import Match, RefineResult
    from sfzmaps.transform import SheetTransform
    series, sheet = sid.split("/")
    t0 = time.monotonic()
    rng = np.random.default_rng(0)
    with open(OUT / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    map_xy, status = ref0["xy"], ref0["status"]
    nums = training_numbers()
    cells = lambda bi: calibrate.cells_from_table(nums["table"], bi)
    with open(OUT / "locate_index.pkl", "rb") as f:
        idx = pickle.load(f)
    for b in idx:
        if "tree" not in b:
            b["tree"] = cKDTree(calibrate._codes(map_xy, b["mq4"]))
    log(sid, f"index loaded ({time.monotonic() - t0:.1f} s); crossings")
    sc = streetgraph.street_crossings(series, sheet)
    scan = sc["xy"]
    folder = ROOT / "work" / series / sheet
    h, w = cv2.imread(str(folder / "page.png"), cv2.IMREAD_GRAYSCALE).shape
    page_box = np.array([[0.0, -h], [w, 0.0]])
    streets = gpd.read_parquet(PIPE / "data" / "ref" / "streets.parquet")
    lines = [g for g, a in zip(allowances._lines(streets), streets["active"].astype(str).str.lower() == "true") if a]
    stree = STRtree(lines)
    st = {"paths": calibrate.scan_streets(sc), "tree": stree, "bg": calibrate.background_density(stree, map_xy, rng),
          "extra": nums["street_extra"]}
    log(sid, f"{len(scan)} crossings, {len(st['paths'])} streets ({time.monotonic() - t0:.1f} s); "
             f"threshold {nums['tau']:.1f}")
    import vote
    st_v = {"E": vote.street_arrays(st["paths"]), "tree": stree, "bgv": vote.bg_vec(stree, map_xy, rng),
            "extra": nums["street_extra"]}
    res = vote.locate(scan, st_v, page_box, map_xy, idx, cells, nums["extra"], nums["tau"], table=nums["table"],
                      log=lambda *a: log(sid, *a))
    rec = {"sheet": sid, "crossings": int(len(scan)), "streets": len(st["paths"]), "tau": nums["tau"]}
    if res is not None:
        log(sid, f"located: {res['result']} in {res['seconds']} s (votes {res['seconds_vote']} s); margin over own "
                 f"rivals {res['margin_own']:.1f}, over runner-up {res['margin_runner']}")
    if res is None or res["result"] != "placed":
        rec.update(result="not placed", seconds=round(time.monotonic() - t0, 1))
        _write(series, sheet, rec)
        return
    rec.update(result="placed", locate={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in res.items()
                                        if k != "placement"},
               ft_per_px=res["placement"][0], turn_deg=math.degrees(res["placement"][1]))
    g = locate.grow(scan, res["placement"], map_xy, status, cells(res["band"]), nums["extra"], k=RING_K,
                    code_centre=res["code_centre"], log=lambda *a: log(sid, *a))
    labels = g["labels"]
    rec.update(today=labels.count("today"), retired=labels.count("retired"), neither=labels.count("neither"),
               changed_by_final_pass=g["changed"], seeds=g["seeds"])
    # the placement: a TPS through the matched crossings (page px, y down)
    from sfzmaps import config
    from sfzmaps.transform import GCP
    page = scan * [1, -1]
    gcps = [GCP(float(page[i, 0]), float(page[i, 1]), float(map_xy[p, 0]), float(map_xy[p, 1]), "auto")
            for i, p in enumerate(g["partner"]) if p is not None]
    T = SheetTransform(gcps, config.TPS_SMOOTHING)
    Wt = T.to_world(page)
    d, j = cKDTree(map_xy).query(Wt)
    matches = [Match(float(page[i, 0]), float(page[i, 1]), float(map_xy[j[i], 0]), float(map_xy[j[i], 1]),
                     float(d[i]), "inlier" if g["partner"][i] is not None else "no_equivalent", int(j[i]))
               for i in range(len(page))]
    (folder / "transform.json").write_text(json.dumps(runner._transform_json(T, "auto")))
    (folder / "refine.json").write_text(json.dumps(runner._result_json(RefineResult(T, matches, iterations=1))))
    runner._warp_checked(folder / "page.png", T, reading.load_page(folder / "page.json").mask_boxes,
                         folder / "warped.tif")
    # check only: how far today's placement puts the page centre from this one
    wdir = PIPE / "data" / "warp" / series / sheet          # this checkout's data: today's placement
    if (wdir / "transform.json").exists():
        Tt = SheetTransform.from_json(json.loads((wdir / "transform.json").read_text()), wdir)
        c = np.array([[w / 2, h / 2]])
        rec["centre_vs_today_ft"] = float(math.dist(T.to_world(c)[0], Tt.to_world(c)[0]))
    rec["seconds"] = round(time.monotonic() - t0, 1)
    _write(series, sheet, rec)


def _write(series, sheet, rec):
    p = OUT / f"placed__{series}__{sheet}.json"
    p.write_text(json.dumps(rec, indent=1, default=float))
    log(f"{series}/{sheet}", {k: v for k, v in rec.items() if k != "locate"})


if __name__ == "__main__":
    {"index": lambda: cmd_index(), "place": lambda: cmd_place(sys.argv[2])}[sys.argv[1]]()
