"""SPIKE debugging: why step 1 fails against the whole city on 3 of 8 sheets.  Evidence only, no fix.

For each sheet, against (a) its district box and (b) the whole city:
  - the correlation at the true turn and scale (best within 1 degree and 1%), and how many local maxima beat it;
  - the top 5 candidates.
Then the city is cut into a 4 x 4 grid of tiles; for the top wrong candidate and for the true answer, each tile's
correlation at that turn and scale: which part of the city the wrong answer comes from.
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import spectrum  # noqa: E402

city = sheetdata.city()
whole = np.array([city["xy"].min(0), city["xy"].max(0)])
LPc, rm0 = spectrum.map_log_polar(city["lines"], whole)
edges_x = np.linspace(whole[0, 0], whole[1, 0], 5)
edges_y = np.linspace(whole[0, 1], whole[1, 1], 5)
tiles = {}
for a in range(4):
    for b in range(4):
        box = np.array([[edges_x[a], edges_y[b]], [edges_x[a + 1], edges_y[b + 1]]])
        if (((city["xy"] >= box[0]) & (city["xy"] <= box[1])).all(1)).sum() > 50:
            tiles[(a, b)] = (box, spectrum.map_log_polar(city["lines"], box)[0])


def at(C, rs0, th, s, wt=1.0, ws=0.01):
    """The best correlation within wt degrees and ws (relative) of turn th and scale s."""
    k0 = (math.log(s) + rm0 - rs0) / spectrum.D_RHO
    t0 = (math.degrees(th) % 180) / spectrum.D_THETA
    dk, dt = int(round(ws / spectrum.D_RHO)), int(round(wt / spectrum.D_THETA))
    ks = np.arange(max(0, int(round(k0)) - dk), min(len(C), int(round(k0)) + dk + 1))
    ts = np.arange(int(round(t0)) - dt, int(round(t0)) + dt + 1) % C.shape[1]
    return float(C[np.ix_(ks, ts)].max()) if len(ks) else float("nan")


def maxima(C):
    wt, wr = int(round(3 / spectrum.D_THETA)), int(round(0.03 / spectrum.D_RHO))
    pad = np.concatenate([C[:, -wt:], C, C[:, :wt]], 1)
    mx = ndimage.maximum_filter(pad, size=(2 * wr + 1, 2 * wt + 1), mode="nearest")[:, wt:-wt]
    return C[(C == mx) & (C > 0)]


for sid in sys.argv[1:] or sheetdata.SHEETS:
    sc = sheetdata.scan(sid)
    (s_true, th_true, _), box, _ = sheetdata.truth(sid, sc["h"], sc["w"])
    LPs, rs0 = spectrum.scan_log_polar(sc["skeleton"])
    half = (box[1] - box[0]) / 2
    LPd, _ = spectrum.map_log_polar(city["lines"], np.array([box[0] - half, box[1] + half]))
    print(f"\n{sid}: true {s_true:.3f} ft/px, turn {math.degrees(th_true) % 180:.2f} deg; the sheet covers "
          f"{100 * np.prod(box[1] - box[0]) / np.prod(whole[1] - whole[0]):.0f}% of the city's box")
    top_wrong = None
    for name, LPm in (("district", LPd), ("city", LPc)):
        C = spectrum.surface(LPs, LPm)
        v = at(C, rs0, th_true, s_true)
        m = maxima(C)
        cands = spectrum.turn_scale(LPs, rs0, LPm, rm0, n_top=5)
        print(f"  {name:8s} at the true answer {v:.3f}; local maxima above it: {(m > v + 1e-12).sum()} of {len(m)}; "
              "top 5: " + "; ".join(f"{c:.3f} @ {math.degrees(t):.1f} deg x {s:.2f} "
                                    f"({(math.degrees(t - th_true) + 90) % 180 - 90:+.1f} deg, "
                                    f"{100 * (s / s_true - 1):+.0f}%)" for c, t, s in cands))
        if name == "city":
            c, t, s = cands[0]
            if abs((math.degrees(t - th_true) + 90) % 180 - 90) > 2 or abs(s / s_true - 1) > 0.05:
                top_wrong = (t, s)
    rows = []
    for (a, b), (tbox, LPt) in tiles.items():
        C = spectrum.surface(LPs, LPt)
        ov = np.prod(np.clip(np.minimum(tbox[1], box[1]) - np.maximum(tbox[0], box[0]), 0, None)) \
            / np.prod(box[1] - box[0])
        rows.append(((a, b), ov, at(C, rs0, th_true, s_true), at(C, rs0, *top_wrong) if top_wrong else None,
                     float(C.max())))
    print("  tiles (column from west, row from south): share of the sheet inside | at the true answer | at the "
          "city's wrong winner | tile's own best")
    for (a, b), ov, vt, vw, vm in sorted(rows, key=lambda r: -r[2]):
        print(f"    tile {a},{b}: {100 * ov:3.0f}% | {vt:.3f} | {'-' if vw is None else f'{vw:.3f}'} | {vm:.3f}")
