"""SPIKE (2026-11-25): today's / retired crossings saved, and the first-look pictures (inputs, not results).

  uv run python scripts/spikes/corner-placement-2026-11-25/look.py reference
  uv run python scripts/spikes/corner-placement-2026-11-25/look.py look 1921/20180102094142210 1921/20180102100525362
"""
import collections
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import crossings  # noqa: E402

PIPE = Path(__file__).resolve().parents[3]
OUT = PIPE / "data" / "place" / "corner-spike"
ROOT = PIPE / "data" / "find" / "trial" / "corner-spike" / "finder"
MAX_SIDE = 7000                       # pictures under 8,000 px a side
COLOURS = {3: (0, 200, 255), 4: (60, 200, 60), 5: (255, 0, 255), 6: (255, 255, 0)}   # BGR; 7+ white
FOUND_FT = 32.0                        # counting only: a today crossing is "found" with a scan crossing this near


def reference():
    import geopandas as gpd
    r = crossings.reference_crossings(gpd.read_parquet(PIPE / "data" / "ref" / "streets.parquet"))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "reference.pkl", "wb") as f:
        pickle.dump(r, f)
    print(f"inactive segments dropped as bookkeeping {r['inactive_dropped']}, kept {r['inactive_kept']}")
    for st in ("today", "retired"):
        m = r["status"] == st
        c = collections.Counter(len(a) for a, k in zip(r["arms"], m) if k)
        print(st, int(m.sum()), dict(sorted(c.items())))


def _reduce(img):
    f = min(1.0, MAX_SIDE / max(img.shape[:2]))
    return (cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else img), f


def _dot(img, xy, f, colour, r):
    cv2.circle(img, (int(round(xy[0] * f)), int(round(xy[1] * f))), r, colour, -1, cv2.LINE_AA)
    cv2.circle(img, (int(round(xy[0] * f)), int(round(xy[1] * f))), r, (0, 0, 0), 2, cv2.LINE_AA)


def look(sids):
    from sfzmaps.transform import SheetTransform
    with open(OUT / "reference.pkl", "rb") as f:
        ref = pickle.load(f)
    tmask = ref["status"] == "today"
    today = ref["xy"][tmask]
    today_arms = np.array([len(a) for a, k in zip(ref["arms"], tmask) if k])
    for sid in sids:
        series, sheet = sid.split("/")
        folder = ROOT / "work" / series / sheet
        c = crossings.scan_crossings(json.loads((folder / "blocks_px.geojson").read_text()))
        page = cv2.imread(str(folder / "page.png"), cv2.IMREAD_GRAYSCALE)
        # kept page = where outside.png is zero (place/inputs.py frame_cut)
        keep = cv2.imread(str(PIPE / "data" / "frame" / series / sheet / "outside.png"), cv2.IMREAD_GRAYSCALE) == 0
        img, f = _reduce(cv2.cvtColor(page, cv2.COLOR_GRAY2BGR))
        img = (img * 0.75 + 64).astype(np.uint8)          # fade the scan so the dots stand out
        pix = c["xy"] * [1, -1]
        r = max(6, int(0.35 * c["street_px"] * f))
        for p, a in zip(pix, c["arms"]):
            _dot(img, p, f, COLOURS.get(len(a), (255, 255, 255)), r)
        # counting only: today's crossings put on the page by today's placement (data/warp), inside the frame cut
        wdir = PIPE / "data" / "warp" / series / sheet
        t = SheetTransform.from_json(json.loads((wdir / "transform.json").read_text()), wdir)
        tp = t.to_pixel(today)
        inside = (tp[:, 0] >= 0) & (tp[:, 1] >= 0) & (tp[:, 0] < page.shape[1]) & (tp[:, 1] < page.shape[0])
        tp_in, arms_in = tp[inside], today_arms[inside]
        kk = keep[tp_in[:, 1].astype(int), tp_in[:, 0].astype(int)]
        tp_in, arms_in = tp_in[kk], arms_in[kk]
        # printed ground only: within one street width of a block #76 outlined (blank paper prints no crossings)
        from shapely import STRtree
        from shapely.geometry import Point, shape
        outl = [shape(f["geometry"]) for f in json.loads((folder / "blocks_px.geojson").read_text())["features"]]
        st = STRtree(outl)
        printed = np.array([len(st.query(Point(*p).buffer(c["street_px"]), predicate="intersects")) > 0
                            for p in tp_in], bool)
        n_blank = int((~printed).sum())
        tp_in, arms_in = tp_in[printed], arms_in[printed]
        ft_per_px = float(np.median(np.hypot(*(t.to_world(pix[:1] + [[1, 0]]) - t.to_world(pix[:1])).T))) \
            if len(pix) else 1.0
        d = np.full(len(tp_in), np.inf)
        if len(pix):
            from scipy.spatial import cKDTree
            d, _ = cKDTree(pix).query(tp_in)
        found = d * ft_per_px <= FOUND_FT
        for p in tp_in[~found]:
            cv2.drawMarker(img, (int(p[0] * f), int(p[1] * f)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 2 * r, 4)
        n_arms = collections.Counter(len(a) for a in c["arms"])
        by = {n: f"{int(found[arms_in == n].sum())}/{int((arms_in == n).sum())}" for n in (3, 4, 5, 6)}
        print(f"  found by today's arm count (found/total): {by}; 7+: "
              f"{int(found[arms_in >= 7].sum())}/{int((arms_in >= 7).sum())}")
        out = OUT / "look" / f"{series}__{sheet}__crossings.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        print(f"{sid}: {len(pix)} crossings found {dict(sorted(n_arms.items()))}; today's crossings on printed ground "
              f"{len(tp_in)} (on blank paper, not counted: {n_blank}), of which a found crossing within "
              f"{FOUND_FT:.0f} ft: {int(found.sum())} "
              f"({found.mean():.0%}); picture {out}")
    city(ref)


def city(ref):
    """Today's crossings grey, retired streets and crossings bright red, on the whole city."""
    xy = ref["xy"]
    lo, hi = xy.min(0) - 500, xy.max(0) + 500
    f = MAX_SIDE / max(hi - lo)
    h, w = int((hi[1] - lo[1]) * f) + 1, int((hi[0] - lo[0]) * f) + 1
    img = np.full((h, w, 3), 255, np.uint8)
    to = lambda p: (int((p[0] - lo[0]) * f), int((hi[1] - p[1]) * f))
    for p in xy[ref["status"] == "today"]:
        cv2.circle(img, to(p), 4, (150, 150, 150), -1)
    for ln in ref["retired_lines"]:
        pts = np.array([to(p) for p in ln.coords], np.int32)
        cv2.polylines(img, [pts], False, (0, 0, 255), 6, cv2.LINE_AA)
    for p in xy[ref["status"] == "retired"]:
        cv2.circle(img, to(p), 12, (0, 0, 255), -1)
        cv2.circle(img, to(p), 12, (0, 0, 0), 2)
    out = OUT / "look" / "city__retired.png"
    cv2.imwrite(str(out), img)
    print(f"city picture {out}")


if __name__ == "__main__":
    if sys.argv[1] == "reference":
        reference()
    elif sys.argv[1] == "look":
        look(sys.argv[2:])
