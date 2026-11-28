"""SPIKE (2026-11-27): the three steps end to end on the 8 sheets, timed, checked against today's placement (check
only).  The district is a box twice the sheet's width and height around where the sheet is: a stand-in for the
hand-made district, the one thing here taken from the known answer.

  1. spectrum.py     turn and scale from the frequency picture
  2. fingerprint.py  position from the Shazam-style vote (both half turns), then the trimmed crossing fit per spike
  3. eigen.py        which crossing is which from the leading eigenvector; the spike whose matches agree most wins
  then a TPS through the matches.

usage: place_fp.py [--side N] [--budget V] [--spikes K] [--annotated 0|1] [sheet ...]
  --annotated 1: the district is the scan's hand-made one (inputs/page_kinds.csv), not the stand-in.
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
import districts  # noqa: E402
import eigen  # noqa: E402
import fingerprint as fp  # noqa: E402
import spectrum  # noqa: E402
import geom  # noqa: E402
import locate as loc  # noqa: E402
import place_sheet  # noqa: E402
import seeded  # noqa: E402
import vote as oldvote  # noqa: E402


def main(argv):
    from sfzmaps import config
    from sfzmaps.transform import GCP, SheetTransform
    ap = argparse.ArgumentParser(description="the three steps end to end, checked against today's placement")
    ap.add_argument("--side", type=int, default=spectrum.MAX_SIDE)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--spikes", type=int, default=4)
    ap.add_argument("--annotated", type=int, choices=(0, 1), default=0,
                    help="1: the district is the scan's hand-made one (inputs/page_kinds.csv)")
    ap.add_argument("sheets", nargs="*")
    a = ap.parse_intermixed_args(argv)
    opt = {"--side": a.side, "--budget": a.budget, "--spikes": a.spikes, "--annotated": a.annotated}
    sheets = a.sheets
    spectrum.MAX_SIDE = opt["--side"]
    city = sheetdata.city()
    nums = place_sheet.training_numbers()
    keep = 1 - nums["extra"]
    cvec = oldvote.cells_vec_from_table(nums["table"], len(nums["table"]["bands"]) - 1)
    core = min(c["core"] for c in nums["table"]["bands"][-1]["cells"] if "core" in c)
    tol = 3 * math.sqrt(2) * core
    zone = fp.zone_ft(city["xy"])
    from scipy.spatial import cKDTree
    # the district narrows steps 1 and 2 only; the fit and the matching use every crossing
    city_tree = cKDTree(city["xy"])
    print(f"city crossings {len(city['xy'])}; zone {zone:.0f} ft, key tolerance {tol:.1f} ft; options {opt}",
          flush=True)
    out = {}
    for sid in sheets or sheetdata.SHEETS:
        sc = sheetdata.scan(sid)
        scan = sc["xy"]
        truth_pl, box, home = sheetdata.truth(sid, sc["h"], sc["w"])
        centre = np.array([[sc["w"] / 2, -sc["h"] / 2]])
        if opt["--annotated"]:
            dbox = districts.box(sid)                                 # the hand-made district (inputs/page_kinds.csv)
        else:
            half = (box[1] - box[0]) / 2                              # the stand-in, from the known answer
            dbox = np.array([box[0] - half, box[1] + half])
        t = [time.perf_counter()]
        district = fp.District(city["xy"], dbox, zone)
        LPd, rm0 = spectrum.map_log_polar(city["lines"], dbox)
        t.append(time.perf_counter())                                 # the district's side (once per district)
        LPs, rs0 = spectrum.scan_log_polar(sc["skeleton"])
        _, th, s = spectrum.turn_scale(LPs, rs0, LPd, rm0, n_top=1)[0]
        t.append(time.perf_counter())                                 # step 1
        spikes = []
        for flip in (0, 1):
            th2 = th + flip * math.pi
            peaks, info = fp.vote(fp.turned(scan, s, th2), district, tol, budget=opt["--budget"])
            spikes += [{"flip": flip, "votes": v, "pl": (s, th2, shift)} for v, shift in peaks]
        spikes.sort(key=lambda r: -r["votes"])
        spikes = spikes[:opt["--spikes"]]
        t.append(time.perf_counter())                                 # step 2
        for r in spikes:
            r["pl"] = seeded.tricp(scan, r["pl"], city["xy"], city_tree, keep)[0]
            r["centre"] = geom.apply(*r["pl"], centre)[0]
        t.append(time.perf_counter())                                 # the crossing fit per spike
        for r in spikes:
            r.update(eigen.match(scan, r["pl"], city["xy"], city_tree, cvec))
        spikes.sort(key=lambda r: -r["score"])
        win = spikes[0]
        rival = max((r["score"] for r in spikes[1:] if math.dist(r["centre"], win["centre"]) > loc.STREET_FT),
                    default=None)
        t.append(time.perf_counter())                                 # step 3
        page = scan * [1, -1]
        gcps = [GCP(float(page[i, 0]), float(page[i, 1]), float(city["xy"][a, 0]), float(city["xy"][a, 1]), "auto")
                for i, a in win["pairs"]]
        T = SheetTransform(gcps, config.TPS_SMOOTHING)
        final = T.to_world(centre * [1, -1])[0]
        t.append(time.perf_counter())                                 # the TPS
        ms = dict(zip(("district", "step1", "step2", "fits", "step3", "tps"),
                      [round(1000 * (b - a)) for a, b in zip(t, t[1:])]))
        st = city["status"][[a for _, a in win["pairs"]]]
        rec = {"ms": ms, "ft_per_px": s, "turn_deg": math.degrees(th) % 360, "flip": win["flip"],
               "true_ft_per_px": truth_pl[0], "true_turn_deg": math.degrees(truth_pl[1]) % 360,
               "votes": win["votes"], "score": win["score"], "rival_score": rival, "candidates": win["candidates"],
               "matched": len(win["pairs"]), "today": int((st == "today").sum()), "retired": int((st != "today").sum()),
               "crossings": int(len(scan)), "fit_centre_vs_today_ft": float(math.dist(win["centre"], home)),
               "centre_vs_today_ft": float(math.dist(final, home)), "vote_info": info,
               "spikes": [{"votes": r["votes"], "score": r["score"], "flip": r["flip"],
                           "centre_vs_today_ft": float(math.dist(r["centre"], home))} for r in spikes]}
        out[sid] = rec
        locate_ms = ms["step1"] + ms["step2"] + ms["fits"] + ms["step3"] + ms["tps"]
        print(f"{sid:44s} final {rec['centre_vs_today_ft']:5.1f} ft from today's "
              f"(fit {rec['fit_centre_vs_today_ft']:5.1f}) | matched {rec['matched']} of {rec['crossings']} "
              f"({rec['today']} today, {rec['retired']} retired) | "
              f"score {win['score']:.0f} vs rival {'none' if rival is None else round(rival)} | ms: step 1 "
              f"{ms['step1']}, step 2 {ms['step2']}, fits {ms['fits']}, step 3 {ms['step3']}, TPS {ms['tps']}; all "
              f"{locate_ms}; district once {ms['district']}", flush=True)
    tag = f"side{opt['--side']}_budget{opt['--budget']}_spikes{opt['--spikes']}_annotated{opt['--annotated']}"
    (sheetdata.OUT / f"place_fp__{tag}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:])
