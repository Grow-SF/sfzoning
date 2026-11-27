"""SPIKE debugging, second suspect: the fade towards the edges (Hann window) applied to the map picture before the
transform.  Over the whole city it leaves the middle at full weight and takes the edges to nothing, and the three
failing sheets all lie at the city's south, south-west and east edges.

One change only: the whole city's spectrum with and without that fade; the sheet's side is untouched.  For each
sheet: the fade's average weight over the sheet's own area, and whether the top candidate is right either way.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import spectrum  # noqa: E402

city = sheetdata.city()
whole = np.array([city["xy"].min(0), city["xy"].max(0)])
LP = {w: spectrum.map_log_polar(city["lines"], whole, window=w) for w in (True, False)}
span = whole[1] - whole[0]


def fade_weight(box):
    """The Hann window's mean value over the sheet's box (1 = full weight)."""
    out = 1.0
    for ax in (0, 1):
        u = np.linspace((box[0, ax] - whole[0, ax]) / span[ax], (box[1, ax] - whole[0, ax]) / span[ax], 200)
        out *= float(np.mean(0.5 - 0.5 * np.cos(2 * math.pi * np.clip(u, 0, 1))))
    return out


for sid in sheetdata.SHEETS:
    sc = sheetdata.scan(sid)
    (s_true, th_true, _), box, _ = sheetdata.truth(sid, sc["h"], sc["w"])
    LPs, rs0 = spectrum.scan_log_polar(sc["skeleton"])
    txt = []
    for w in (True, False):
        LPm, rm0 = LP[w]
        c, th, s = spectrum.turn_scale(LPs, rs0, LPm, rm0, n_top=1)[0]
        dth, ds = (math.degrees(th - th_true) + 90) % 180 - 90, 100 * (s / s_true - 1)
        ok = abs(dth) <= 2 and abs(ds) <= 5
        txt.append(f"{'with' if w else 'without'} fade: {'RIGHT' if ok else 'wrong'} ({dth:+.1f} deg, {ds:+.0f}%, "
                   f"score {c:.3f})")
    print(f"{sid:44s} fade weight over the sheet {fade_weight(box):.2f} | " + " | ".join(txt), flush=True)
