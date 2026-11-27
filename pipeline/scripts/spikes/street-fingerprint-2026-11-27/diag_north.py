"""SPIKE: would it help to be told which way north is on each scan?  The answer is simulated from today's placement
as one of up / right / down / left (the true turn rounded to a quarter turn), and step 1 may then only propose turns
within SLACK degrees of it.  Counted per sheet: how many different proposals the 25 windows make with and without
that, whether the right one is among them, and whether the whole city alone (no windows) then gets it right."""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import place_city  # noqa: E402
import spectrum  # noqa: E402

SLACK = 15.0               # engineering, for this test: San Francisco's grids sit up to about 10 degrees off north


def best(C, rs0, rm0, quarter=None, scale=None):
    """The best (turn, ft per px) of a surface; with `quarter` (degrees), only turns within SLACK of it (mod 180);
    with `scale` (ft per px), only scales within 5% of it (as if the series' scale were known from one sheet)."""
    if quarter is not None:
        t = np.arange(C.shape[1]) * spectrum.D_THETA
        C = np.where((np.abs((t - quarter + 90) % 180 - 90) <= SLACK)[None], C, -1.0)
    if scale is not None:
        k = spectrum.ft_per_px(np.arange(len(C)), rs0, rm0)
        C = np.where((np.abs(k / scale - 1) <= 0.05)[:, None], C, -1.0)
    k, t = np.unravel_index(np.argmax(C), C.shape)
    return math.radians(t * spectrum.D_THETA), float(spectrum.ft_per_px(k, rs0, rm0))


def merged(props):
    out = []
    for th, s in props:
        if not any(abs((math.degrees(th - a) + 90) % 180 - 90) <= 1 and abs(math.log(s / b)) <= 0.01 for a, b in out):
            out.append((th, s))
    return out


city = sheetdata.city()
whole = np.array([city["xy"].min(0), city["xy"].max(0)])
maps = [m for m, _ in (spectrum.map_log_polar(city["lines"], b) for b in place_city.windows(whole, 5)) if m.any()]
LPc, rm0 = spectrum.map_log_polar(city["lines"], whole)
for sid in sheetdata.SHEETS:
    sc = sheetdata.scan(sid)
    (s_true, th_true, _), _, _ = sheetdata.truth(sid, sc["h"], sc["w"])
    quarter = (round(math.degrees(th_true) / 90) * 90) % 360
    ok = lambda p: abs((math.degrees(p[0] - th_true) + 90) % 180 - 90) <= 2 and abs(p[1] / s_true - 1) <= 0.05
    LPs, rs0 = spectrum.scan_log_polar(sc["skeleton"])
    Fs2 = spectrum.scan_fft(LPs)
    Cs = [spectrum.surface(LPs, m, Fs2) for m in maps]
    free = merged([best(C, rs0, rm0) for C in Cs])
    told = merged([best(C, rs0, rm0, quarter) for C in Cs])
    Cc = spectrum.surface(LPs, LPc, Fs2)
    print(f"{sid:44s} true turn {math.degrees(th_true) % 360:6.1f} deg -> told north is at {quarter:3d} | windows: "
          f"{len(free)} proposals (right among them: {any(map(ok, free))}) -> told: {len(told)} (right among them: "
          f"{any(map(ok, told))}) | whole city alone: {ok(best(Cc, rs0, rm0))} -> told: "
          f"{ok(best(Cc, rs0, rm0, quarter))}", flush=True)
    sc_only = merged([best(C, rs0, rm0, None, s_true) for C in Cs])
    both = merged([best(C, rs0, rm0, quarter, s_true) for C in Cs])
    print(f"{'':44s} told the scale within 5%: {len(sc_only)} proposals (right among them: {any(map(ok, sc_only))}); "
          f"scale and north: {len(both)} (right: {any(map(ok, both))}) | whole city alone, told the scale: "
          f"{ok(best(Cc, rs0, rm0, None, s_true))}; scale and north: {ok(best(Cc, rs0, rm0, quarter, s_true))}",
          flush=True)
