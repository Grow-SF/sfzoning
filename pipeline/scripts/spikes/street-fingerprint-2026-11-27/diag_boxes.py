"""SPIKE debugging, the test of the cause found by diag_city.py ("the whole city's spectrum is a sum over districts,
so a sheet's own district is outvoted by several other districts that resemble each other").

If that is the cause, comparing the sheet with each part of the city separately and keeping the best should give the
right turn and scale with no district from the known answer.  The parts: 3 x 3 boxes, each half the city's width and
height, stepping a quarter (every box overlaps its neighbours by half).  Nothing here uses where the sheet is, except
the check.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import spectrum  # noqa: E402

city = sheetdata.city()
whole = np.array([city["xy"].min(0), city["xy"].max(0)])
size = (whole[1] - whole[0]) / 2
t0 = time.perf_counter()
boxes = {}
for a in range(3):
    for b in range(3):
        lo = whole[0] + size * [a / 2, b / 2]
        boxes[(a, b)] = (np.array([lo, lo + size]), spectrum.map_log_polar(city["lines"], np.array([lo, lo + size])))
print(f"9 boxes' spectra: {time.perf_counter() - t0:.1f} s (once for the city)")
for sid in sheetdata.SHEETS:
    sc = sheetdata.scan(sid)
    (s_true, th_true, _), box, _ = sheetdata.truth(sid, sc["h"], sc["w"])
    LPs, rs0 = spectrum.scan_log_polar(sc["skeleton"])
    t1 = time.perf_counter()
    rows = []
    for key, (bbox, (LPb, rm0)) in boxes.items():
        c, th, s = spectrum.turn_scale(LPs, rs0, LPb, rm0, n_top=1)[0]
        inside = np.prod(np.clip(np.minimum(bbox[1], box[1]) - np.maximum(bbox[0], box[0]), 0, None)) \
            / np.prod(box[1] - box[0])
        ok = abs((math.degrees(th - th_true) + 90) % 180 - 90) <= 2 and abs(s / s_true - 1) <= 0.05
        rows.append((c, key, inside, ok, math.degrees(th) % 180, s))
    ms = round(1000 * (time.perf_counter() - t1))
    rows.sort(reverse=True)
    print(f"{sid:44s} best box {rows[0][1]} holds {100 * rows[0][2]:3.0f}% of the sheet, right: {rows[0][3]} | "
          + " ".join(f"{c:.3f}{'R' if ok else 'w'}({100 * ins:.0f}%)" for c, _, ins, ok, _, _ in rows)
          + f" | {ms} ms", flush=True)
