"""SPIKE (2026-11-27), step 1: turn and scale from the frequency picture, before the sheet's position is known.

A street grid is a repeating pattern: the Fourier transform of its centre lines has sharp peaks whose angle is the
grid's direction and whose distance from the centre is 1 / the block spacing.  The size of the transform does not
change when the picture slides.  Both pictures' transforms are resampled on (angle, log frequency) (Reddy & Chatterji
1996); there a turn is a shift along the angle and feet per px is a shift along log frequency, found by correlating
the two.  A power spectrum cannot tell a picture from its half turn, so the turn is known up to 180 degrees.

`python spectrum.py` checks the 8 sheets against today's placement (check only), for the whole city and for a box
twice the sheet's width and height (a stand-in for "the district"; the spectrum does not depend on where in the box
the sheet is).
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402

MAX_SIDE = 4096            # engineering: the pictures are shrunk to at most this many px a side before the transform
MAP_FT = 8.0               # engineering: the map picture's ft per px (a street's spacing is 60 ft or more)
D_THETA = 0.5              # engineering: angle step, degrees
D_RHO = 0.005              # engineering: log-frequency step (0.5%)
SPACING_FT = (60.0, 1500.0)  # engineering: the block spacings compared (shortest alley block to longest block)


def power(img: np.ndarray, window: bool = True):
    """The power spectrum of a picture (rows = y up), centre in the middle; and the picture's side N in px.
    `window`: fade the picture to nothing towards its edges (a Hann window) before the transform."""
    h, w = img.shape
    a = img - img.mean()
    if window:
        a = a * np.hanning(h)[:, None] * np.hanning(w)[None]
    n = 1 << int(math.ceil(math.log2(max(h, w))))
    return np.abs(np.fft.fftshift(np.fft.fft2(a, s=(n, n)))) ** 2, n


def log_polar(P: np.ndarray, n: int, unit: float, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """sqrt(P) at frequencies exp(rho) (cycles per unit; one px of the picture is `unit`) and angles theta: (rho,
    theta).  Each frequency's row is divided by its median over the angles (a street's peaks stand out of it)."""
    f = np.exp(rho)[:, None] * n * unit
    rows, cols = n / 2 + f * np.sin(theta)[None], n / 2 + f * np.cos(theta)[None]
    A = np.sqrt(ndimage.map_coordinates(P, [rows, cols], order=1, mode="constant"))
    A = A / np.maximum(np.median(A, 1, keepdims=True), 1e-12) - 1.0
    return np.clip(A, 0, None)


def scan_picture(skel: np.ndarray):
    """The scan's centre lines shrunk by a whole factor d (counts per cell), rows = y up; and d."""
    h, w = skel.shape
    d = int(math.ceil(max(h, w) / MAX_SIDE))
    a = skel[:h // d * d, :w // d * d].reshape(h // d, d, w // d, d).sum((1, 3)).astype(np.float32)
    return a[::-1], d


def map_picture(lines, box: np.ndarray, ft: float = MAP_FT) -> np.ndarray:
    """Today's street centre lines inside `box` ((lo, hi), ft), drawn 1 px wide at `ft` per px, rows = y up."""
    import cv2
    lo, hi = box
    w, h = (np.ceil((hi - lo) / ft)).astype(int)
    img = np.zeros((h, w), np.uint8)
    pts = [np.round((ln - lo) / ft).astype(np.int32) for ln in lines
           if (ln.max(0) >= lo).all() and (ln.min(0) <= hi).all()]
    cv2.polylines(img, pts, False, 1, 1)
    return img.astype(np.float32)


def grids(d: int):
    theta = np.radians(np.arange(0, 180, D_THETA))
    rho_m = np.arange(math.log(1 / SPACING_FT[1]), math.log(1 / SPACING_FT[0]), D_RHO)
    return theta, rho_m


def surface_slow(LPs: np.ndarray, LPm: np.ndarray) -> np.ndarray:
    """`surface`, one shift at a time (kept for the test that the fast one equals it)."""
    n_s, n_m, n_t = len(LPs), len(LPm), LPs.shape[1]
    Fs, Fm = np.fft.rfft(LPs, axis=1), np.fft.rfft(LPm, axis=1)
    e_s = np.concatenate([[0.0], np.cumsum((LPs ** 2).sum(1))])
    e_m = float((LPm ** 2).sum())
    C = np.empty((n_s - n_m + 1, n_t))
    for k in range(len(C)):
        c = np.fft.irfft((Fm * np.conj(Fs[k:k + n_m])).sum(0), n_t)
        C[k] = c / math.sqrt(max(e_m * (e_s[k + n_m] - e_s[k]), 1e-30))
    return C


def surface(LPs: np.ndarray, LPm: np.ndarray, Fs2=None) -> np.ndarray:
    """The correlation of the two log-polar spectra at every (shift of LPm along LPs's log frequency, turn): the
    sum of products over the overlap, over the two parts' sizes.  One 2-D FFT.  `Fs2`: scan_fft(LPs), to reuse."""
    n_s, n_m, n_t = len(LPs), len(LPm), LPs.shape[1]
    Fs2 = scan_fft(LPs) if Fs2 is None else Fs2
    A = np.zeros((n_s, n_t // 2 + 1), complex)
    A[:n_m] = np.fft.rfft(LPm, axis=1)
    G = np.fft.ifft(np.conj(np.fft.fft(np.conj(A), axis=0)) * Fs2, axis=0)[:n_s - n_m + 1]
    C = np.fft.irfft(G, n_t, axis=1)
    e_s = np.concatenate([[0.0], np.cumsum((LPs ** 2).sum(1))])
    e_m = float((LPm ** 2).sum())
    k = np.arange(n_s - n_m + 1)
    return C / np.sqrt(np.maximum(e_m * (e_s[k + n_m] - e_s[k]), 1e-30))[:, None]


def scan_fft(LPs: np.ndarray) -> np.ndarray:
    return np.fft.fft(np.conj(np.fft.rfft(LPs, axis=1)), axis=0)


def ft_per_px(k, rho_s0: float, rho_m0: float):
    """rho_s = rho_m + log(ft per px): cycles per px = cycles per ft x ft per px."""
    return np.exp(rho_s0 + np.asarray(k) * D_RHO - rho_m0)


def turn_scale(LPs: np.ndarray, rho_s0: float, LPm: np.ndarray, rho_m0: float, n_top: int = 10, Fs2=None):
    """Candidates [(score, turn in radians mod pi, ft per px)], best first.  LPs is longer along rho than LPm; for
    each shift of LPm along LPs the two are correlated over every turn (FFT along the angle)."""
    C = surface(LPs, LPm, Fs2)
    # local maxima: the best in a neighbourhood of 3 degrees x 3% (the angle wraps)
    wt, wr = int(round(3 / D_THETA)), int(round(0.03 / D_RHO))
    pad = np.concatenate([C[:, -wt:], C, C[:, :wt]], 1)
    mx = ndimage.maximum_filter(pad, size=(2 * wr + 1, 2 * wt + 1), mode="nearest")[:, wt:-wt]
    ks, ts = np.nonzero((C == mx) & (C > 0))
    order = np.argsort(-C[ks, ts])[:n_top]
    return [(float(C[k, t]), float(np.radians(t * D_THETA)), float(ft_per_px(k, rho_s0, rho_m0)))
            for k, t in zip(ks[order], ts[order])]


def scan_log_polar(skel: np.ndarray):
    img, d = scan_picture(skel)
    P, n = power(img)
    theta, rho_m = grids(d)
    # the scan's frequencies, cycles per px: from 4 cells of the transform up to its half-sample limit
    rho_s = np.arange(math.log(4.0 / (n * d)), math.log(0.5 / d), D_RHO)
    return log_polar(P, n, d, rho_s, theta), float(rho_s[0])


def map_log_polar(lines, box, window: bool = True):
    P, n = power(map_picture(lines, box), window)
    theta, rho_m = grids(1)
    return log_polar(P, n, MAP_FT, rho_m, theta), float(rho_m[0])


def main():
    city = sheetdata.city()
    whole = np.array([city["xy"].min(0), city["xy"].max(0)])
    t0 = time.perf_counter()
    LPc, rm0 = map_log_polar(city["lines"], whole)
    print(f"whole-city spectrum: {time.perf_counter() - t0:.1f} s", flush=True)
    out = {}
    for sid in sheetdata.SHEETS:
        sc = sheetdata.scan(sid)
        (s_true, th_true, _), box, _ = sheetdata.truth(sid, sc["h"], sc["w"])
        t0 = time.perf_counter()
        LPs, rs0 = scan_log_polar(sc["skeleton"])
        t1 = time.perf_counter()
        half = (box[1] - box[0]) / 2
        LPd, _ = map_log_polar(city["lines"], np.array([box[0] - half, box[1] + half]))
        t2 = time.perf_counter()
        rec = {"true_ft_per_px": s_true, "true_turn_deg": math.degrees(th_true) % 180,
               "ms_scan_spectrum": round(1000 * (t1 - t0)), "ms_district_spectrum": round(1000 * (t2 - t1))}
        for name, LPm in (("district", LPd), ("city", LPc)):
            t3 = time.perf_counter()
            cands = turn_scale(LPs, rs0, LPm, rm0)
            ms = round(1000 * (time.perf_counter() - t3))
            rank = None
            rows = []
            for i, (c, th, s) in enumerate(cands):
                dth = abs((math.degrees(th - th_true) + 90) % 180 - 90)
                ds = 100 * (s / s_true - 1)
                rows.append({"score": c, "turn_deg": math.degrees(th), "ft_per_px": s, "turn_off_deg": dth,
                             "scale_off_pct": ds})
                if rank is None and dth <= 2 and abs(ds) <= 5:
                    rank = i + 1
            rec[name] = {"rank_of_right": rank, "ms": ms, "candidates": rows}
            r = rows[rank - 1] if rank else None
            print(f"{sid:44s} {name:8s} right one is candidate {rank} of {len(rows)}"
                  + (f": turn off {r['turn_off_deg']:.2f} deg, scale off {r['scale_off_pct']:+.2f}%, score "
                     f"{r['score']:.3f} (top {rows[0]['score']:.3f})" if r else
                     f"; top: turn off {rows[0]['turn_off_deg']:.1f} deg, scale off {rows[0]['scale_off_pct']:+.1f}%")
                  + f" | {ms} ms", flush=True)
        print(f"{'':44s} true {s_true:.3f} ft/px, turn {rec['true_turn_deg']:.2f} deg; scan spectrum "
              f"{rec['ms_scan_spectrum']} ms, district spectrum {rec['ms_district_spectrum']} ms", flush=True)
        out[sid] = rec
    (sheetdata.OUT / "spectrum.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
