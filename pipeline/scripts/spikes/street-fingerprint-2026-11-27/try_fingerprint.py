"""SPIKE: steps 1 and 2 on the 8 sheets, checked against today's placement (check only).  The district is a box
twice the sheet's width and height around where the sheet is (a stand-in for the hand-made district)."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
import fingerprint as fp  # noqa: E402
import spectrum  # noqa: E402
import geom  # noqa: E402
import place_sheet  # noqa: E402
import seeded  # noqa: E402


def main(sheets):
    city = sheetdata.city()
    nums = place_sheet.training_numbers()
    keep = 1 - nums["extra"]
    core = min(c["core"] for c in nums["table"]["bands"][-1]["cells"] if "core" in c)
    tol = 3 * math.sqrt(2) * core
    zone = fp.zone_ft(city["xy"])
    print(f"zone {zone:.0f} ft, key tolerance {tol:.1f} ft (core spread {core:.1f} ft), bin {fp.BIN_FT:.0f} ft",
          flush=True)
    out = {}
    for sid in sheets:
        sc = sheetdata.scan(sid)
        scan = sc["xy"]
        truth_pl, box, home = sheetdata.truth(sid, sc["h"], sc["w"])
        centre = np.array([[sc["w"] / 2, -sc["h"] / 2]])
        half = (box[1] - box[0]) / 2
        dbox = np.array([box[0] - half, box[1] + half])
        t = [time.perf_counter()]
        district = fp.District(city["xy"], dbox, zone)
        LPd, rm0 = spectrum.map_log_polar(city["lines"], dbox)
        t.append(time.perf_counter())                                 # 1: the district's side (made once per district)
        LPs, rs0 = spectrum.scan_log_polar(sc["skeleton"])
        _, th, s = spectrum.turn_scale(LPs, rs0, LPd, rm0, n_top=1)[0]
        t.append(time.perf_counter())                                 # 2: step 1
        rows = []
        for flip in (0, 1):
            th2 = th + flip * math.pi
            X = fp.turned(scan, s, th2)
            peaks, info = fp.vote(X, district, tol)
            for rank, (v, shift) in enumerate(peaks):
                rows.append({"flip": flip, "rank": rank + 1, "votes": v, "pl": (s, th2, shift),
                             "vote_off_ft": math.dist(geom.apply(s, th2, shift, centre)[0], home)})
        t.append(time.perf_counter())                                 # 3: step 2, both half turns
        for r in rows:
            pl = seeded.tricp(scan, r["pl"], district.xy, district.points, keep)[0]
            r["pl_fit"] = pl
            r["fit_off_ft"] = math.dist(geom.apply(*pl, centre)[0], home)
        t.append(time.perf_counter())                                 # 4: the crossing fit from every spike
        rows.sort(key=lambda r: -r["votes"])
        ms = [round(1000 * (b - a)) for a, b in zip(t, t[1:])]
        right = next((k for k, r in enumerate(rows) if r["fit_off_ft"] <= 64.0), None)
        top = rows[0]
        print(f"{sid:44s} crossings {len(scan):4d}, district {len(district.xy):4d} | scan pairs {info['scan_pairs']}, "
              f"map pairs {info['map_pairs']}, votes {info['votes']} | top spike: votes {top['votes']:.1f}, "
              f"{top['vote_off_ft']:.0f} ft off, after the fit {top['fit_off_ft']:.1f} ft | right spike is number "
              f"{None if right is None else right + 1} of {len(rows)}"
              + (f" (votes {rows[right]['votes']:.1f}; next {rows[1 if right == 0 else 0]['votes']:.1f})"
                 if right is not None else "")
              + f" | ms: district {ms[0]}, step 1 {ms[1]}, step 2 {ms[2]}, fits {ms[3]}", flush=True)
        out[sid] = {"ms": dict(zip(("district", "step1", "step2", "fits"), ms)), "info": info,
                    "right_rank": None if right is None else right + 1,
                    "spikes": [{k: (v if not isinstance(v, tuple) else None) for k, v in r.items()
                                if k not in ("pl", "pl_fit")} for r in rows]}
    (sheetdata.OUT / "fingerprint.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1:] or sheetdata.SHEETS)
