"""SPIKE (2026-11-27), approach A: straight printed lines as extra control where a sheet has no streets (the county
line, a reservation's straight borders).  Owner: "let's try A".

1. Today's long straight lines: the year's lots merged by block (the red lines of the pictures), each outline
   simplified, every straight run of a least length (PLAN: the longest first).
2. Each is carried onto the scan by the street placement.  Around where it should be, the scan's ink is summed
   along lines parallel to it (and turned a little): a printed straight line shows as one offset where most of the
   run has ink under it (its cover), standing out of the other offsets (the background: hatching, lettering).
3. The runs are split into "a printed line is there" and "not" by Otsu on that contrast (measured on the sheet);
   a printed line claimed by several of today's runs goes to the one found nearest to where it was expected.
4. Refit: points along each found scan line are added to the crossings' control points; a point's target is where
   the current placement puts it, moved straight across onto today's line (so it may slide along the line; two
   lines in different directions pin a corner).  Repeated until it settles.

Check only: the old warp's hand-placed control points in the sheet's south (py > SOUTH_PY), which the method never
sees.  Writes data/place/street-fingerprint/placed_lines/<series>/<sheet>/ (transform.json, lines.json, pictures).

usage: lines.py SERIES SHEET [--no-picture]
"""
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
from sfzmaps import config, runner  # noqa: E402
from sfzmaps.place import inputs, look, measures  # noqa: E402
from sfzmaps.transform import GCP, SheetTransform  # noqa: E402

# engineering, for this measurement: (shortest straight run tried, how far across it the scan is searched), in
# order: the longest lines first with a wide search, then shorter ones with a tighter search from the improved fit
PLAN = ((1000.0, 400.0), (500.0, 200.0), (300.0, 100.0))
TURNS_DEG = (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)   # engineering: small turns of the run tried
SIMPLIFY_FT = 2.0          # engineering: an outline's wiggle below this is one straight run
STEP_PX = 50               # engineering: spacing of the points taken along a found line
ROUNDS = 4                 # engineering: refits (the change in the last round is reported)
SOUTH_PY = 1300            # check only: the old warp's hand points below this row (Lake Merced sheet's south)


def straight_runs(faces: list, l_min: float) -> np.ndarray:
    """(n, 2, 2) world segments: every straight run of at least l_min ft on the simplified outlines."""
    out = []
    for ring in faces:
        if len(ring) < 2:
            continue
        c = shapely.get_coordinates(shapely.simplify(shapely.LineString(ring), SIMPLIFY_FT))
        d = np.hypot(*(c[1:] - c[:-1]).T)
        for i in np.flatnonzero(d >= l_min):
            out.append((c[i], c[i + 1]))
    seg = np.array(out).reshape(-1, 2, 2)
    # one run per line: outlines of neighbouring blocks repeat a shared edge
    key = np.round(np.sort(seg.reshape(-1, 4)[:, [0, 2]], 1) / 5).astype(int), \
        np.round(np.sort(seg.reshape(-1, 4)[:, [1, 3]], 1) / 5).astype(int)
    _, first = np.unique(np.c_[key[0], key[1]], axis=0, return_index=True)
    return seg[np.sort(first)]


def find_line(ink: np.ndarray, a: np.ndarray, b: np.ndarray, reach_px: float):
    """The best (cover, background, offset px, turn rad) of the run a-b (scan px) over offsets and small turns;
    None when less than 80% of it is on the page."""
    h, w = ink.shape
    L = float(np.hypot(*(b - a)))
    if L < 20:
        return None
    mid = (a + b) / 2
    t = np.arange(-L / 2, L / 2, 1.0)
    d = np.arange(-reach_px, reach_px + 1, 1.0)
    base = math.atan2(b[1] - a[1], b[0] - a[0])
    best = None
    for turn in np.radians(TURNS_DEG):
        u = np.array([math.cos(base + turn), math.sin(base + turn)])
        n = np.array([-u[1], u[0]])
        X = mid[0] + t[:, None] * u[0] + d[None] * n[0]
        Y = mid[1] + t[:, None] * u[1] + d[None] * n[1]
        xi, yi = np.round(X).astype(int), np.round(Y).astype(int)
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        if ok[:, len(d) // 2].mean() < 0.8:
            return None
        v = np.zeros(X.shape, bool)
        v[ok] = ink[yi[ok], xi[ok]]
        cover = v.sum(0) / np.maximum(ok.sum(0), 1)
        k = int(np.argmax(cover))
        cand = (float(cover[k]), float(np.median(cover)), float(d[k]), float(turn))
        if best is None or cand[0] > best[0]:
            best = cand
    return best


def otsu(x: np.ndarray) -> float:
    from skimage.filters import threshold_otsu
    return float(threshold_otsu(np.asarray(x, float)))


def off_street(runs: np.ndarray) -> np.ndarray:
    """Owner (2026-11-27): "it shouldn't match near a blockline or street".  Keeps the runs of today's map that are
    NOT a block's face on a street: a run is dropped when more than half of it lies within one street width
    (linework.STREET_FT) of a street centre line of today's map, retired streets included."""
    import geopandas as gpd

    from sfzmaps import linework
    streets = gpd.read_parquet(sheetdata.PIPE / "data" / "ref" / "streets.parquet")
    tree = shapely.STRtree(streets.geometry.values)
    keep = np.zeros(len(runs), bool)
    for i, (A, B) in enumerate(runs):
        n = max(2, int(np.hypot(*(B - A)) / 20.0) + 1)
        P = shapely.points(A[None] + np.linspace(0, 1, n)[:, None] * (B - A)[None])
        _, d = tree.query_nearest(P, return_distance=True, all_matches=False)
        keep[i] = np.mean(d <= linework.STREET_FT) <= 0.5
    return runs[keep]


def search(T, shape, ink, runs, reach_ft: float, street_dist=None) -> list:
    """Every run's best printed line under placement T, the split by contrast, and one of today's runs per printed
    line (the one found nearest to where it was expected)."""
    p = measures.Today(T, shape)
    ft = float(p.ft_per_px(shape))
    found = []
    for A, B in runs:
        ab = np.asarray(p.to_page(np.array([A, B])), float)
        if not np.isfinite(ab).all():
            continue
        r = find_line(ink, ab[0], ab[1], reach_ft / ft)
        if r is None:
            continue
        a, b = ab
        L = float(np.hypot(*(b - a)))
        ang = math.atan2(b[1] - a[1], b[0] - a[0]) + r[3]
        u = np.array([math.cos(ang), math.sin(ang)])
        mid = (a + b) / 2 + r[2] * np.array([-u[1], u[0]])
        if street_dist is not None:
            # nor a printed line that runs along what the finder calls street: more than half of it within one
            # street width of the street area
            from sfzmaps import linework
            n = max(2, int(L / 4) + 1)
            q = np.round((mid - L / 2 * u)[None] + np.linspace(0, 1, n)[:, None] * (L * u)[None]).astype(int)
            ok = (q[:, 0] >= 0) & (q[:, 0] < shape[1]) & (q[:, 1] >= 0) & (q[:, 1] < shape[0])
            if ok.any() and np.mean(street_dist[q[ok, 1], q[ok, 0]] <= linework.STREET_FT / ft) > 0.5:
                continue
        found.append({"A": A.tolist(), "B": B.tolist(), "cover": r[0], "background": r[1], "offset_ft": r[2] * ft,
                      "turn_deg": math.degrees(r[3]), "length_ft": float(np.hypot(*(B - A))),
                      "contrast": r[0] - r[1], "mid": mid.tolist(), "u": u.tolist(), "len_px": L,
                      "scan_line": [(mid - L / 2 * u).tolist(), (mid + L / 2 * u).tolist()]})
    split = otsu(np.array([f["contrast"] for f in found])) if len(found) > 2 else 1.0
    printed = []
    for f in sorted((f for f in found if f["contrast"] > split), key=lambda f: abs(f["offset_ft"])):
        m, u = np.array(f["mid"]), np.array(f["u"])
        same = False
        for g in printed:                                             # the same printed line already claimed?
            m2, u2 = np.array(g["mid"]), np.array(g["u"])
            along = abs(float((m - m2) @ u2))
            across = abs(float((m - m2) @ np.array([-u2[1], u2[0]])))
            if abs(float(u @ u2)) > math.cos(math.radians(2.0)) and across <= 3.0 \
                    and along <= (f["len_px"] + g["len_px"]) / 2:
                same = True
                break
        if not same:
            printed.append(f)
    return found, printed, split


def refit(T, base_gcps, printed):
    """A TPS through the street control points and points along the printed lines, each line point's target moved
    straight across onto today's line (it may slide along it); repeated ROUNDS times."""
    if not printed:
        return T, None
    Q, LN = [], []
    for f in printed:
        a, b = np.array(f["scan_line"])
        n = max(2, int(round(np.hypot(*(b - a)) / STEP_PX)) + 1)
        q = a[None] + np.linspace(0, 1, n)[:, None] * (b - a)[None]
        Q.append(q)
        LN.append(np.repeat(np.array([f["A"] + f["B"]]), len(q), axis=0))
    Q, LN = np.vstack(Q), np.vstack(LN)
    A, B = LN[:, :2], LN[:, 2:]
    U = (B - A) / np.hypot(*(B - A).T)[:, None]
    prev, moved = None, None
    for _ in range(ROUNDS):
        W = T.to_world(Q)
        target = A + ((W - A) * U).sum(1)[:, None] * U
        g = list(base_gcps) + [GCP(float(x), float(y), float(wx), float(wy), "auto")
                               for (x, y), (wx, wy) in zip(Q, target)]
        T = SheetTransform(g, config.TPS_SMOOTHING)
        moved = None if prev is None else float(np.hypot(*(target - prev).T).max())
        prev = target
    return T, moved


def main(series: str, sheet: str, picture: bool):
    sid = f"{series}/{sheet}"
    src = sheetdata.OUT / "placed" / sid
    out = sheetdata.OUT / "placed_lines" / sid
    out.mkdir(parents=True, exist_ok=True)
    T0 = SheetTransform.from_json(json.loads((src / "transform.json").read_text()))
    page = inputs.erased_page(series, sheet)
    shape = page.shape[:2]
    p0 = measures.Today(T0, shape)
    ink = cv2.dilate((page < 128).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    t0 = time.perf_counter()
    faces = look._faces_world(series, shape, {"p": p0})
    import streetgraph
    mask, _ = streetgraph.street_mask(series, sheet)
    street_dist = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)   # px to the finder's street area
    base_gcps = list(T0.gcps)
    T, moved, printed, found, split = T0, None, [], [], None
    t1 = time.perf_counter()
    for l_min, reach in PLAN:                                         # longest lines first, then a tighter search
        every = straight_runs(faces, l_min)
        runs = off_street(every)
        found, printed, split = search(T, shape, ink, runs, reach, street_dist)
        print(f"   ({len(every) - len(runs)} of {len(every)} runs dropped as a block's face on a street; "
              f"{len(runs) - len(found)} more dropped: off the page, or the printed line found runs along detected "
              f"street)", flush=True)
        T, moved = refit(T, base_gcps, printed)
        print(f"   runs of {l_min:.0f} ft or more, search {reach:.0f} ft either side: {len(runs)} runs, "
              f"{len(found)} on the page, {len(printed)} printed lines (contrast split {split:.2f})", flush=True)
    t2 = time.perf_counter()
    print(f"{sid}: today's lines {t1 - t0:.1f} s, the three passes {t2 - t1:.1f} s", flush=True)
    (out / "transform.json").write_text(json.dumps(runner._transform_json(T, "auto")))
    (out / "lines.json").write_text(json.dumps({"printed": printed, "split": split, "last_round_moved_ft": moved}))
    # check only: the old warp's hand points in the south
    wd = sheetdata.PIPE / "data" / "warp" / sid
    old = [x for x in json.loads((wd / "transform.json").read_text())["gcps"] if x["py"] > SOUTH_PY]
    P = np.array([[x["px"], x["py"]] for x in old])
    Wh = np.array([[x["wx"], x["wy"]] for x in old])
    e0, e1 = np.hypot(*(T0.to_world(P) - Wh).T), np.hypot(*(T.to_world(P) - Wh).T)
    print(f"the {len(P)} hand points in the south (check only): streets alone {e0.min():.0f}-{e0.max():.0f} ft off "
          f"(median {np.median(e0):.0f}); with the lines {e1.min():.0f}-{e1.max():.0f} ft off (median "
          f"{np.median(e1):.0f}); last refit moved the line targets by at most "
          f"{'-' if moved is None else f'{moved:.1f}'} ft")
    for f in sorted(printed, key=lambda f: -f["length_ft"])[:25]:
        print(f"   printed: {f['length_ft']:6.0f} ft run, cover {f['cover']:.2f} (background {f['background']:.2f}), "
              f"found {f['offset_ft']:+5.0f} ft across, turned {f['turn_deg']:+.1f} deg")
    if picture:
        p = measures.Today(T, shape)
        full, _ = look.warped_scan(series, sheet, p, out / "warped.png")
        img = cv2.imread(str(full))
        ft2 = float(p.ft_per_px(shape))
        c = np.asarray(p.to_world(np.array([[0, 0], [shape[1], 0], [shape[1], shape[0]], [0, shape[0]]], float)))
        x0, y1 = float(c[:, 0].min()), float(c[:, 1].max())
        k = min(1.0, 3000 / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        to_px = lambda w: np.c_[(w[:, 0] - x0) / ft2, (y1 - w[:, 1]) / ft2] * k
        for f in printed:                                             # the scan lines used, where the fit puts them
            q = to_px(T.to_world(np.array(f["scan_line"])))
            cv2.line(img, tuple(np.round(q[0]).astype(int)), tuple(np.round(q[1]).astype(int)), (255, 0, 255), 5,
                     cv2.LINE_AA)
        r = max(5, int(round(img.shape[1] / 260)))
        for x, y in to_px(T0.to_world(np.array([[q.px, q.py] for q in base_gcps]))):
            cv2.circle(img, (int(x), int(y)), r - 2, (255, 60, 0), -1, cv2.LINE_AA)
        for (x, y), (u, v) in zip(to_px(T.to_world(P)), to_px(Wh)):   # hand points: where placed, where they belong
            cv2.line(img, (int(x), int(y)), (int(u), int(v)), (0, 0, 0), 3, cv2.LINE_AA)
            cv2.rectangle(img, (int(u) - r, int(v) - r), (int(u) + r, int(v) + r), (0, 200, 255), -1)
            cv2.rectangle(img, (int(u) - r, int(v) - r), (int(u) + r, int(v) + r), (0, 0, 0), 2)
        cv2.imwrite(str(out / "lines.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(out / "lines.jpg")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--no-picture" not in sys.argv)
