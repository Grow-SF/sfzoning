"""SPIKE (2026-11-26): place a sheet from the rough position the pipeline already has.  Owner: "Rough ideas of where
the sheets should go ... Mapping old scans to modern map should be trivial, not millions of keys, and not tens of
seconds."

1. Put the scan's crossings on the map with the sheet's rough position (work/<sheet>/rough.json).
2. Trimmed ICP (Chetverikov, Stepanov & Krsek 2002): pair every crossing with its nearest map crossing, keep the
   closest (1 - extra) share (extra: the measured share of found crossings that are no real crossing), fit scale,
   turn and shift to them, repeat until the kept pairs stop changing.  No tolerance to pick.
3. The same check as before: the placement against its own shifts, turns and scales, by the measured threshold.
4. The same outward matching and TPS as before (locate.grow).

Times each step on the 8 sheets, one after another, in one process.  Writes seeded__<sheet>.json; no warped image.
"""
import json
import math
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
import locate as loc  # noqa: E402
import place_sheet  # noqa: E402
import rough_vs_final  # noqa: E402
import streetgraph  # noqa: E402
import vote  # noqa: E402

MAX_ITER = 200             # engineering: a stop for a loop that should end by itself (iterations used are reported)


def tricp(scan, pl, map_xy, mtree, keep_share):
    """Trimmed ICP from placement `pl`: (placement, kept scan ids, their map ids, iterations)."""
    n_keep = max(2, int(round(keep_share * len(scan))))
    prev = None
    for it in range(1, MAX_ITER + 1):
        d, j = mtree.query(geom.apply(*pl, scan))
        idx = np.sort(np.argsort(d, kind="stable")[:n_keep])
        cur = (idx.tobytes(), j[idx].tobytes())
        if cur == prev:
            break
        pl = geom.similarity(scan[idx], map_xy[j[idx]])
        prev = cur
    return pl, idx, j[idx], it


def main(sheets):
    import cv2
    import geopandas as gpd
    from shapely import STRtree

    from sfzmaps import config
    from sfzmaps.transform import GCP, SheetTransform
    t0 = time.perf_counter()
    with open(place_sheet.OUT / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    map_xy, status = ref0["xy"], ref0["status"]
    mtree = cKDTree(map_xy)
    nums = place_sheet.training_numbers()
    cvec = vote.cells_vec_from_table(nums["table"], 2)
    cells_r = calibrate.cells_from_table(nums["table"], 2)
    streets = gpd.read_parquet(place_sheet.PIPE / "data" / "ref" / "streets.parquet")
    lines = [g for g, a in zip(allowances._lines(streets), streets["active"].astype(str).str.lower() == "true") if a]
    stree = STRtree(lines)
    bgv = vote.bg_vec(stree, map_xy, np.random.default_rng(0))
    keep = 1 - nums["extra"]
    print(f"set-up once for all sheets: {time.perf_counter() - t0:.1f} s; kept share {keep:.2f}; "
          f"threshold {nums['tau']:.1f}", flush=True)
    for sid in sheets:
        series, sheet = sid.split("/")
        t = [time.perf_counter()]
        sc = streetgraph.street_crossings(series, sheet)
        scan = sc["xy"]
        t.append(time.perf_counter())                                   # 1: reading the crossings off the scan
        folder = place_sheet.PIPE / "data" / "work" / series / sheet
        h, w = cv2.imread(str(folder / "page.png"), cv2.IMREAD_GRAYSCALE).shape
        page_box = np.array([[0.0, -h], [w, 0.0]])
        centre = page_box.mean(0)[None]
        E = vote.street_arrays(calibrate.scan_streets(sc))
        pl0, origin = rough_vs_final.rough_placement(sid)
        t.append(time.perf_counter())                                   # 2: page size, street paths, rough position
        pl, idx, jdx, iters = tricp(scan, pl0, map_xy, mtree, keep)
        t.append(time.perf_counter())                                   # 3: locating (trimmed ICP)

        def full(p2, streets_too=True):
            cc = geom.apply(*p2, centre)[0]
            a = vote.score_points(scan, p2, cc, cvec, map_xy, mtree, nums["extra"], page_box)
            if streets_too:
                a += vote.score_streets(E, p2, cc, cvec, stree, bgv, nums["street_extra"])
            return a
        m_own = full(pl) - max(full(r) for r in loc.rivals(scan, pl, page_box))
        t.append(time.perf_counter())                                   # 4: the check against its own rivals
        cc = geom.apply(*pl, centre)[0]
        g = loc.grow(scan, pl, map_xy, status, cells_r, nums["extra"], k=place_sheet.RING_K, code_centre=cc)
        page = scan * [1, -1]
        gcps = [GCP(float(page[i, 0]), float(page[i, 1]), float(map_xy[p, 0]), float(map_xy[p, 1]), "auto")
                for i, p in enumerate(g["partner"]) if p is not None]
        T = SheetTransform(gcps, config.TPS_SMOOTHING)
        t.append(time.perf_counter())                                   # 5: outward matching and the TPS
        wdir = place_sheet.PIPE / "data" / "warp" / series / sheet
        Tt = SheetTransform.from_json(json.loads((wdir / "transform.json").read_text()), wdir)
        c = np.array([[w / 2, h / 2]])
        today = Tt.to_world(c)[0]
        ms = [round(1000 * (b - a)) for a, b in zip(t, t[1:])]
        labels = g["labels"]
        rec = {"sheet": sid, "crossings": int(len(scan)), "rough_origin": origin, "icp_iterations": iters,
               "result": "placed" if m_own > nums["tau"] else "not placed", "margin_own": m_own, "tau": nums["tau"],
               "rough_centre_vs_today_ft": float(math.dist(geom.apply(*pl0, centre)[0], today)),
               "icp_centre_vs_today_ft": float(math.dist(cc, today)),
               "centre_vs_today_ft": float(math.dist(T.to_world(c)[0], today)),
               "today": labels.count("today"), "retired": labels.count("retired"), "neither": labels.count("neither"),
               "ms": {"read_crossings": ms[0], "inputs": ms[1], "locate": ms[2], "check": ms[3], "grow_tps": ms[4]}}
        (place_sheet.OUT / f"seeded__{series}__{sheet}.json").write_text(json.dumps(rec, indent=1))
        print(f"{sid:44s} {rec['result']:10s} locate {ms[2]:4d} ms ({iters} rounds), check {ms[3]:5d} ms, "
              f"outward+TPS {ms[4]:5d} ms, reading crossings {ms[0]:5d} ms | centre vs today: rough "
              f"{rec['rough_centre_vs_today_ft']:.0f} ft -> located {rec['icp_centre_vs_today_ft']:.1f} ft -> final "
              f"{rec['centre_vs_today_ft']:.1f} ft | margin {m_own:.0f} | today/retired/neither "
              f"{rec['today']}/{rec['retired']}/{rec['neither']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or rough_vs_final.SHEETS)
