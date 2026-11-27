"""SPIKE (2026-11-27), approach A: straight printed lines as extra control where a sheet has no streets (the county
line, a reservation's straight borders).  Owner: "let's try A".

1. Today's long straight lines: the year's lots merged by block (the red lines of the pictures), each outline
   simplified, every straight run of L_MIN_FT or more.
2. Each is carried onto the scan by the street placement.  Around where it should be, the scan's ink is summed
   along lines parallel to it (and turned a little): a printed straight line shows as one offset where most of the
   run has ink under it (its cover), standing out of the other offsets (the background: hatching, lettering).
3. The runs are split into "a printed line is there" and "not" by Otsu on that contrast (measured on the sheet).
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

L_MIN_FT = 300.0           # engineering, for this first measurement: the shortest straight run tried
REACH_FT = 400.0           # engineering, for this first measurement: how far across the run the scan is searched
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


def main(series: str, sheet: str, picture: bool):
    sid = f"{series}/{sheet}"
    src = sheetdata.OUT / "placed" / sid
    out = sheetdata.OUT / "placed_lines" / sid
    out.mkdir(parents=True, exist_ok=True)
    T0 = SheetTransform.from_json(json.loads((src / "transform.json").read_text()))
    page = inputs.erased_page(series, sheet)
    shape = page.shape[:2]
    p0 = measures.Today(T0, shape)
    ft = float(p0.ft_per_px(shape))
    ink = cv2.dilate((page < 128).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    t0 = time.perf_counter()
    runs = straight_runs(look._faces_world(series, shape, {"p": p0}), L_MIN_FT)
    t1 = time.perf_counter()
    found = []
    for A, B in runs:
        ab = np.asarray(p0.to_page(np.array([A, B])), float)
        if not np.isfinite(ab).all():
            continue
        r = find_line(ink, ab[0], ab[1], REACH_FT / ft)
        if r is not None:
            found.append({"A": A.tolist(), "B": B.tolist(), "a": ab[0].tolist(), "b": ab[1].tolist(),
                          "cover": r[0], "background": r[1], "offset_px": r[2], "turn_rad": r[3],
                          "length_ft": float(np.hypot(*(B - A)))})
    t2 = time.perf_counter()
    contrast = np.array([f["cover"] - f["background"] for f in found])
    split = otsu(contrast) if len(found) > 2 else 1.0
    for f, c in zip(found, contrast):
        f["contrast"], f["printed"] = float(c), bool(c > split)
    printed = [f for f in found if f["printed"]]
    print(f"{sid}: {len(runs)} straight runs of {L_MIN_FT:.0f} ft or more on today's map near the page "
          f"({t1 - t0:.1f} s), {len(found)} on the page; contrast split {split:.2f} (Otsu): {len(printed)} have a "
          f"printed line within {REACH_FT:.0f} ft; search {t2 - t1:.1f} s", flush=True)
    # the points along each found scan line
    pts, lines = [], []
    for f in printed:
        a, b = np.array(f["a"]), np.array(f["b"])
        L = float(np.hypot(*(b - a)))
        base = math.atan2(b[1] - a[1], b[0] - a[0]) + f["turn_rad"]
        u = np.array([math.cos(base), math.sin(base)])
        n = np.array([-u[1], u[0]])
        mid = (a + b) / 2 + f["offset_px"] * n
        tt = np.arange(-L / 2, L / 2 + 1e-9, STEP_PX)
        q = mid[None] + tt[:, None] * u[None]
        f["scan_line"] = [(mid - L / 2 * u).tolist(), (mid + L / 2 * u).tolist()]
        pts.append(q)
        lines.append(np.repeat(np.array([f["A"] + f["B"]]), len(q), axis=0))
    base_gcps = list(T0.gcps)
    T = T0
    moved = None
    if pts:
        Q, LN = np.vstack(pts), np.vstack(lines)
        A, B = LN[:, :2], LN[:, 2:]
        U = (B - A) / np.hypot(*(B - A).T)[:, None]
        prev = None
        for _ in range(ROUNDS):
            W = T.to_world(Q)
            target = A + ((W - A) * U).sum(1)[:, None] * U           # straight across onto today's line
            g = base_gcps + [GCP(float(x), float(y), float(wx), float(wy), "auto")
                             for (x, y), (wx, wy) in zip(Q, target)]
            T = SheetTransform(g, config.TPS_SMOOTHING)
            moved = None if prev is None else float(np.hypot(*(target - prev).T).max())
            prev = target
    (out / "transform.json").write_text(json.dumps(runner._transform_json(T, "auto")))
    (out / "lines.json").write_text(json.dumps({"found": found, "split": split, "last_round_moved_ft": moved}))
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
    for f in sorted(printed, key=lambda f: -f["length_ft"]):
        print(f"   printed: {f['length_ft']:6.0f} ft run, cover {f['cover']:.2f} (background {f['background']:.2f}), "
              f"found {f['offset_px'] * ft:+5.0f} ft across, turned {math.degrees(f['turn_rad']):+.1f} deg")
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
