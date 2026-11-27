"""SPIKE: how far is each sheet's existing rough.json (the old pipeline's automatic rough position, from label reads)
from today's transform.json, over every sheet that has both.  On a 3x3 grid of page points: the error at the centre,
the worst error, and how much the error varies across the page (worst difference from the centre's error).
Writes rough_error.json: per sheet, and the largest values over the sheets NOT in the spike's 8.  Check only."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import geom  # noqa: E402
from sfzmaps.transform import SheetTransform  # noqa: E402

PIPE = Path(__file__).resolve().parents[3]
OUT = PIPE / "data" / "place" / "corner-spike"
SHEETS = ["1921/20180102094142210", "1921/20180102094149543", "1921/20180102094348509", "1921/20180102100525362",
          "1960/1", "1960/7", "2000-digital-zoning/2000-digital-zoning-p07", "2000-digital-zoning/2000-digital-zoning-p08"]


def rough_placement(sid: str):
    """(s, theta, t) of the sheet's rough.json on scan coordinates (page px, y up), or None; and its origin."""
    d = PIPE / "data" / "work" / sid
    p = d / "rough.json"
    if not p.exists():
        return None, None
    rj = json.loads(p.read_text())
    if not rj.get("transform"):
        return None, None
    w, h = Image.open(d / "page.png").size
    g = np.array([[w * a, h * b] for a in (0.1, 0.5, 0.9) for b in (0.1, 0.5, 0.9)])
    R = SheetTransform.from_json(rj["transform"])
    return geom.similarity(g * [1, -1], R.to_world(g)), rj["transform"].get("origin")


def main():
    rows = {}
    for rp in sorted((PIPE / "data" / "work").glob("*/*/rough.json")):
        sid = f"{rp.parent.parent.name}/{rp.parent.name}"
        wd = PIPE / "data" / "warp" / sid
        if not (wd / "transform.json").exists() or not (rp.parent / "page.png").exists():
            continue
        pl, origin = rough_placement(sid)
        if pl is None:
            continue
        w, h = Image.open(rp.parent / "page.png").size
        g = np.array([[w * a, h * b] for a in (0.1, 0.5, 0.9) for b in (0.1, 0.5, 0.9)])
        try:
            T = SheetTransform.from_json(json.loads((wd / "transform.json").read_text()), wd)
        except Exception as e:  # noqa: BLE001
            print(f"{sid}: {e}")
            continue
        E = geom.apply(*pl, g * [1, -1]) - T.to_world(g)
        st, tt, _ = geom.similarity(g * [1, -1], T.to_world(g))
        rows[sid] = {"origin": origin, "centre_ft": float(np.hypot(*E[4])), "worst_ft": float(np.hypot(*E.T).max()),
                     "varies_ft": float(np.hypot(*(E - E[4]).T).max()), "scale_pct": 100 * (pl[0] / st - 1),
                     "turn_deg": math.degrees(geom.angle_diff(pl[1], tt))}
    auto = {k: v for k, v in rows.items() if v["origin"] == "auto"}
    other = {k: v for k, v in auto.items() if k not in SHEETS}
    by = {}
    for k, v in auto.items():
        by.setdefault(k.split("/")[0], []).append(v)
    for s, vs in sorted(by.items()):
        print(f"{s:22s} {len(vs):3d} sheets: centre median {np.median([v['centre_ft'] for v in vs]):6.0f} ft, "
              f"worst {max(v['worst_ft'] for v in vs):7.0f} ft, varies across the page up to "
              f"{max(v['varies_ft'] for v in vs):6.0f} ft")
    for k in SHEETS:
        if k in rows:
            v = rows[k]
            print(f"  {k:46s} centre {v['centre_ft']:5.0f} ft, worst {v['worst_ft']:5.0f} ft, varies "
                  f"{v['varies_ft']:5.0f} ft, scale {v['scale_pct']:+.2f}%, turn {v['turn_deg']:+.2f} deg")
    out = {"sheets": rows, "n_auto": len(auto), "n_other": len(other),
           "other_worst_ft": sorted(v["worst_ft"] for v in other.values()),
           "other_varies_ft": sorted(v["varies_ft"] for v in other.values())}
    print(f"automatic rough positions: {len(auto)} sheets ({len(other)} outside the 8); not automatic: "
          f"{len(rows) - len(auto)}")
    q = lambda a: [round(float(np.quantile(a, x))) for x in (0.5, 0.9, 0.99, 1.0)]
    print(f"outside the 8: worst error on the page, median/90%/99%/max {q(out['other_worst_ft'])} ft; "
          f"varies across the page {q(out['other_varies_ft'])} ft")
    (OUT / "rough_error.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
