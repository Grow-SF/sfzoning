"""SPIKE (2026-11-27): place every annotated, non-duplicate map scan of a series by the street fingerprint and make
the picture each is checked by.

Per sheet (its district from inputs/page_kinds.csv; nothing from today's placement is used to place it):
  1. spectrum.py     turn and scale from the frequency picture, against the district
  2. fingerprint.py  position from the Shazam-style vote against the district's crossing pairs
  3. the trimmed crossing fit from the top spikes, eigen.py's matching against every crossing of the city; the spike
     whose matches agree most wins; a TPS through its matches is the placement.
Written to data/place/street-fingerprint/placed/<series>/<sheet>/: transform.json, result.json, and
warped.png / warped_whole.jpg (the scan warped onto today's map, today's block lines thin in red on top:
sfzmaps.place.look.warped_scan, as `sfzmaps place warped` draws it).  Where today's placement exists, the page
centre's distance from it is recorded (check only).

usage: run_series.py SERIES [--no-pictures] [sheet ...]   (FP_CANDIDATES=3: carry three step 1 candidates on)
"""
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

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

SIDE = 2048                # engineering: same placements as 4096 on the 8 sheets (place_fp.py)
BUDGET = 200_000           # engineering: same placements as no budget on the 8 sheets; 50,000 lost one
SPIKES = 4                 # engineering: spikes fitted and matched, per step 1 candidate
# step 1 candidates carried on (testing 1 against 3)
CANDIDATES = int(__import__("os").environ.get("FP_CANDIDATES", 1))
UPSIDE_DOWN = False        # owner 2026-11-27: no sheet is scanned upside down


def sheets_of(series: str) -> list:
    dup = set()
    p = sheetdata.PIPE / "inputs" / series / "duplicate_scans.csv"
    if p.exists():
        with open(p, newline="") as f:
            dup = {r["sheet"] for r in csv.DictReader(f)}
    ann = districts.annotations()
    with open(districts.KINDS, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["series"] == series and r["kind"] == "map"]
    out, skipped = [], []
    for r in rows:
        sid = f"{series}/{r['sheet']}"
        if r["sheet"] in dup:
            skipped.append((sid, "duplicate scan"))
        elif sid not in ann:
            skipped.append((sid, "no district"))
        else:
            out.append(sid)
    return out, skipped


def place(sid: str, city: dict, city_tree, nums: dict, cvec, tol: float, zone: float) -> dict:
    from sfzmaps import config
    from sfzmaps.transform import GCP, SheetTransform
    sc = sheetdata.scan(sid)
    scan = sc["xy"]
    centre = np.array([[sc["w"] / 2, -sc["h"] / 2]])
    keep = 1 - nums["extra"]
    t = [time.perf_counter()]
    dbox = districts.box(sid)
    district = fp.District(city["xy"], dbox, zone)
    LPd, rm0 = spectrum.map_log_polar(city["lines"], dbox)
    t.append(time.perf_counter())                                     # the district's side
    LPs, rs0 = spectrum.scan_log_polar(sc["skeleton"])
    cands = spectrum.turn_scale(LPs, rs0, LPd, rm0, n_top=CANDIDATES)
    c1, th, s = cands[0]
    t.append(time.perf_counter())                                     # step 1
    spikes = []
    for rank, (c, th_c, s_c) in enumerate(cands):
        # votes are not comparable between scales: every candidate keeps its own top spikes
        own = []
        for th2 in ([th_c, th_c + math.pi] if UPSIDE_DOWN else __import__("place_city").ways_up(th_c)):
            peaks, info = fp.vote(fp.turned(scan, s_c, th2), district, tol, budget=BUDGET)
            own += [{"votes": v, "pl": (s_c, th2, shift), "candidate": rank + 1} for v, shift in peaks]
        own.sort(key=lambda r: -r["votes"])
        spikes += own[:SPIKES]
    t.append(time.perf_counter())                                     # step 2
    rec = {"sheet": sid, "crossings": int(len(scan)), "district": districts.annotations()[sid],
           "district_crossings": int(len(district.xy)), "step1_score": c1, "ft_per_px": s,
           "turn_deg": math.degrees(th) % 180}
    if not spikes:
        rec["result"] = "no spike"
        return rec
    for r in spikes:
        r["pl"] = seeded.tricp(scan, r["pl"], city["xy"], city_tree, keep)[0]
        r["centre"] = geom.apply(*r["pl"], centre)[0]
        r.update(eigen.match(scan, r["pl"], city["xy"], city_tree, cvec))
    spikes.sort(key=lambda r: -r["score"])
    win = spikes[0]
    rival = max((r["score"] for r in spikes[1:] if math.dist(r["centre"], win["centre"]) > loc.STREET_FT),
                default=None)
    t.append(time.perf_counter())                                     # the fits and step 3
    if len(win["pairs"]) < 4:
        rec["result"] = "too few matches"
        return rec
    page = scan * [1, -1]
    gcps = [GCP(float(page[i, 0]), float(page[i, 1]), float(city["xy"][a, 0]), float(city["xy"][a, 1]), "auto")
            for i, a in win["pairs"]]
    T = SheetTransform(gcps, config.TPS_SMOOTHING)
    t.append(time.perf_counter())                                     # the TPS
    st = city["status"][[a for _, a in win["pairs"]]]
    ms = dict(zip(("district", "step1", "step2", "fit_and_step3", "tps"),
                  [round(1000 * (b - a)) for a, b in zip(t, t[1:])]))
    rec.update(result="placed", ms=ms, ms_placing=sum(v for k, v in ms.items() if k != "district"),
               votes=win["votes"], candidate=win["candidate"], score=win["score"], rival_score=rival,
               matched=len(win["pairs"]),
               today=int((st == "today").sum()), retired=int((st != "today").sum()),
               placed_ft_per_px=win["pl"][0], placed_turn_deg=math.degrees(win["pl"][1]) % 360)
    wd = sheetdata.PIPE / "data" / "warp" / sid
    if (wd / "transform.json").exists():                             # check only
        Tt = SheetTransform.from_json(json.loads((wd / "transform.json").read_text()), wd)
        g = np.array([[sc["w"] * a, sc["h"] * b] for a in (0.25, 0.5, 0.75) for b in (0.25, 0.5, 0.75)])
        d = np.hypot(*(T.to_world(g) - Tt.to_world(g)).T)
        rec.update(centre_vs_today_ft=float(d[4]), grid9_vs_today_ft_median=float(np.median(d)),
                   grid9_vs_today_ft_max=float(d.max()))
    rec["_T"] = T
    rec["_shape"] = (sc["h"], sc["w"])
    rec["_spikes"] = spikes                                           # every fitted candidate, best score first
    return rec


def main(series: str, pictures: bool, only=()):
    from sfzmaps import runner
    from sfzmaps.place import look, measures
    spectrum.MAX_SIDE = SIDE
    city = sheetdata.city()
    city_tree = cKDTree(city["xy"])
    nums = place_sheet.training_numbers()
    cvec = oldvote.cells_vec_from_table(nums["table"], len(nums["table"]["bands"]) - 1)
    core = min(c["core"] for c in nums["table"]["bands"][-1]["cells"] if "core" in c)
    tol = 3 * math.sqrt(2) * core
    zone = fp.zone_ft(city["xy"])
    todo, skipped = sheets_of(series)
    if only:
        todo, skipped = [t for t in todo if t.split("/")[1] in only], []
    for sid, why in skipped:
        print(f"{sid}: skipped ({why})", flush=True)
    out = {}
    for sid in todo:
        try:
            rec = place(sid, city, city_tree, nums, cvec, tol, zone)
        except FileNotFoundError as e:
            print(f"{sid}: no street reading ({e})", flush=True)
            continue
        folder = sheetdata.OUT / "placed" / sid
        folder.mkdir(parents=True, exist_ok=True)
        T, shape = rec.pop("_T", None), rec.pop("_shape", None)
        rec.pop("_spikes", None)
        (folder / "result.json").write_text(json.dumps(rec, indent=1, default=float))
        out[sid] = rec
        if T is None:
            print(f"{sid}: {rec['result']}", flush=True)
            continue
        (folder / "transform.json").write_text(json.dumps(runner._transform_json(T, "auto")))
        pic = ""
        if pictures:
            s, sh = sid.split("/")
            _, whole = look.warped_scan(s, sh, measures.Today(T, shape), folder / "warped.png")
            pic = f" | {whole}"
        chk = (f"centre {rec['centre_vs_today_ft']:.1f} ft from today's, 9 points median "
               f"{rec['grid9_vs_today_ft_median']:.1f}, worst {rec['grid9_vs_today_ft_max']:.1f}"
               if "centre_vs_today_ft" in rec else "no placement today to check against")
        print(f"{sid:28s} placed in {rec['ms_placing']} ms | {rec['placed_ft_per_px']:.3f} ft/px, turn "
              f"{rec['placed_turn_deg']:.1f} deg | matched {rec['matched']} of {rec['crossings']} | score "
              f"{rec['score']:.0f} vs rival {'none' if rec['rival_score'] is None else round(rec['rival_score'])} | "
              f"{chk}{pic}", flush=True)
    if not only:
        (sheetdata.OUT / f"series__{series}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1], "--no-pictures" not in sys.argv, [a for a in sys.argv[2:] if not a.startswith("--")])
