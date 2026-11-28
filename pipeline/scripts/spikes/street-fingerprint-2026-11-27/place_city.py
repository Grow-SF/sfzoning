"""SPIKE (2026-11-27): the three steps with NO district: the city is compared window by window (a spectrogram of
the city, as Shazam windows a song), and step 1's score never chooses between windows.

  1. Each window of the city proposes its own best turn and scale for the sheet.  Proposals within 1 degree and 1% of
     each other are one proposal.
  2. Every proposal (both half turns) is voted against the whole city's crossing pairs and keeps its own top spike.
  3. The trimmed crossing fit from every spike; the few under which the most crossings land on a crossing go to the
     eigenvector matching; the one whose matches agree most wins.

Windows: W x W of them, each half the city's width and height, centres evenly spread over the city's box.  Nothing
uses where the sheet is, except the check against today's placement.

usage: place_city.py [--side N] [--budget V] [--spikes K] [--windows W] [sheet ...]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import eigen  # noqa: E402
import fingerprint as fp  # noqa: E402
import spectrum  # noqa: E402
import geom  # noqa: E402
import locate as loc  # noqa: E402
import place_sheet  # noqa: E402
import seeded  # noqa: E402
import vote as oldvote  # noqa: E402


def windows(whole: np.ndarray, n: int):
    """n x n windows, each half the city's width and height, their CENTRES evenly spread over the whole city box
    (so a window can be centred on a district at the city's edge; the fade to the window's edges leaves its middle
    at full weight)."""
    size = (whole[1] - whole[0]) / 2
    for a in range(n):
        for b in range(n):
            c = whole[0] + (whole[1] - whole[0]) * [a / (n - 1), b / (n - 1)]
            yield np.array([c - size / 2, c + size / 2])


def ways_up(th: float) -> list:
    """The spectrum gives the turn up to a half turn.  Owner (2026-11-27): no sheet is scanned upside down.  So a
    turn nearer upright than sideways is taken upright-side only; a turn nearer sideways (more than 45 degrees from
    upright) could be either sideways, and both are kept."""
    a = (th + math.pi / 2) % math.pi - math.pi / 2                    # the turn in (-90, 90] degrees
    return [a] if abs(a) <= math.pi / 4 else [a, a + math.pi]


def proposals(LPs, rs0, maps, rm0):
    """Each window's best (turn, ft per px); near-equal ones merged: [(turn, scale, windows that proposed it)]."""
    Fs2 = spectrum.scan_fft(LPs)
    out = []
    for LPm in maps:
        _, th, s = spectrum.turn_scale(LPs, rs0, LPm, rm0, n_top=1, Fs2=Fs2)[0]
        for o in out:
            if abs((math.degrees(th - o[0]) + 90) % 180 - 90) <= 1 and abs(math.log(s / o[1])) <= 0.01:
                o[2] += 1
                break
        else:
            out.append([th, s, 1])
    return out


def main(argv):
    from sfzmaps import config
    from sfzmaps.transform import GCP, SheetTransform
    ap = argparse.ArgumentParser(description="the three steps with no district, the city window by window")
    ap.add_argument("--side", type=int, default=spectrum.MAX_SIDE)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--spikes", type=int, default=4)
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("sheets", nargs="*")
    a = ap.parse_intermixed_args(argv)
    opt = {"--side": a.side, "--budget": a.budget, "--spikes": a.spikes, "--windows": a.windows}
    sheets = a.sheets
    spectrum.MAX_SIDE = opt["--side"]
    city = sheetdata.city()
    nums = place_sheet.training_numbers()
    keep = 1 - nums["extra"]
    cvec = oldvote.cells_vec_from_table(nums["table"], len(nums["table"]["bands"]) - 1)
    core = min(c["core"] for c in nums["table"]["bands"][-1]["cells"] if "core" in c)
    tol = 3 * math.sqrt(2) * core
    t0 = time.perf_counter()
    whole = np.array([city["xy"].min(0), city["xy"].max(0)])
    maps = []
    for box in windows(whole, opt["--windows"]):
        LPm, rm0 = spectrum.map_log_polar(city["lines"], box)
        if LPm.any():
            maps.append(LPm)
    district = fp.District(city["xy"], whole, fp.zone_ft(city["xy"]))
    print(f"once for the city: {len(maps)} windows and the pair keys, {time.perf_counter() - t0:.1f} s; "
          f"{len(district.step)} map pairs; options {opt}", flush=True)
    out = {}
    for sid in sheets or sheetdata.SHEETS:
        sc = sheetdata.scan(sid)
        scan = sc["xy"]
        truth_pl, _, home = sheetdata.truth(sid, sc["h"], sc["w"])
        centre = np.array([[sc["w"] / 2, -sc["h"] / 2]])
        t = [time.perf_counter()]
        LPs, rs0 = spectrum.scan_log_polar(sc["skeleton"])
        t.append(time.perf_counter())                                 # the sheet's spectrum
        props = proposals(LPs, rs0, maps, rm0)
        t.append(time.perf_counter())                                 # step 1 over the windows
        spikes = []
        for th, s, n_win in props:
            for flip, th2 in enumerate(ways_up(th)):
                peaks, info = fp.vote(fp.turned(scan, s, th2), district, tol, budget=opt["--budget"])
                # votes are not comparable between proposals (a wrong scale changes how many pairs there are):
                # every proposal keeps its own top spike
                spikes += [{"flip": flip, "votes": v, "pl": (s, th2, shift), "windows": n_win}
                           for v, shift in peaks[:1]]
        t.append(time.perf_counter())                                 # step 2
        for r in spikes:
            r["pl"] = seeded.tricp(scan, r["pl"], district.xy, district.points, keep)[0]
            r["centre"] = geom.apply(*r["pl"], centre)[0]
            d, _ = district.points.query(geom.apply(*r["pl"], scan))
            r["near"] = int((d <= tol).sum())                         # crossings that land on a crossing
        spikes.sort(key=lambda r: -r["near"])
        n_fitted = len(spikes)
        spikes = spikes[:opt["--spikes"]]
        t.append(time.perf_counter())                                 # the crossing fit per spike
        for r in spikes:
            r.update(eigen.match(scan, r["pl"], district.xy, district.points, cvec))
        spikes.sort(key=lambda r: -r["score"])
        win = spikes[0]
        rival = max((r["score"] for r in spikes[1:] if math.dist(r["centre"], win["centre"]) > loc.STREET_FT),
                    default=None)
        t.append(time.perf_counter())                                 # step 3
        page = scan * [1, -1]
        gcps = [GCP(float(page[i, 0]), float(page[i, 1]), float(district.xy[a, 0]), float(district.xy[a, 1]), "auto")
                for i, a in win["pairs"]]
        final = SheetTransform(gcps, config.TPS_SMOOTHING).to_world(centre * [1, -1])[0]
        t.append(time.perf_counter())                                 # the TPS
        ms = dict(zip(("spectrum", "step1", "step2", "fits", "step3", "tps"),
                      [round(1000 * (b - a)) for a, b in zip(t, t[1:])]))
        ok = lambda th, s: (abs((math.degrees(th - truth_pl[1]) + 90) % 180 - 90) <= 2
                            and abs(s / truth_pl[0] - 1) <= 0.05)
        right = [n for th, s, n in props if ok(th, s)]
        rec = {"ms": ms, "proposals": len(props), "windows_proposing_right": sum(right),
               "votes": win["votes"], "score": win["score"], "rival_score": rival, "matched": len(win["pairs"]),
               "crossings": int(len(scan)), "centre_vs_today_ft": float(math.dist(final, home)),
               "fitted": n_fitted,
               "spikes": [{"votes": r["votes"], "score": r["score"], "flip": r["flip"], "windows": r["windows"],
                           "near": r["near"],
                           "centre_vs_today_ft": float(math.dist(r["centre"], home))} for r in spikes]}
        out[sid] = rec
        print(f"{sid:44s} final {rec['centre_vs_today_ft']:7.1f} ft from today's | matched {rec['matched']} of "
              f"{rec['crossings']} | score {win['score']:.0f} vs rival {'none' if rival is None else round(rival)} | "
              f"{len(props)} proposals, the right one from {sum(right)} of {len(maps)} windows | ms: spectrum "
              f"{ms['spectrum']}, step 1 {ms['step1']}, step 2 {ms['step2']}, fits {ms['fits']}, step 3 "
              f"{ms['step3']}, TPS {ms['tps']}; all {sum(ms.values())}", flush=True)
    tag = "_".join(f"{k[2:]}{v}" for k, v in opt.items())
    (sheetdata.OUT / f"place_city__{tag}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
