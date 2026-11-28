"""SPIKE (2026-11-27): what the fingerprint spike reads, loaded once per sheet and kept in a pickle (the street
reading takes 1-4 s a sheet).  Scan coordinates are page px with y up (x, -row)."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PIPE = HERE.parents[2]
OLD = HERE.parent / "corner-placement-2026-11-25"
sys.path.insert(0, str(OLD))
OUT = PIPE / "data" / "place" / "street-fingerprint"
OUT.mkdir(parents=True, exist_ok=True)
SHEETS = ["1921/20180102094142210", "1921/20180102094149543", "1921/20180102094348509", "1921/20180102100525362",
          "1960/1", "1960/7", "2000-digital-zoning/2000-digital-zoning-p07",
          "2000-digital-zoning/2000-digital-zoning-p08"]


def scan(sid: str) -> dict:
    """{xy, arms, skeleton (bool, image rows), paths (each street's centre line, px y up), h, w}."""
    p = OUT / f"scan__{sid.replace('/', '__')}.pkl"
    if p.exists():
        with open(p, "rb") as f:
            d = pickle.load(f)
        d["skeleton"] = np.unpackbits(d.pop("bits"))[:d["h"] * d["w"]].reshape(d["h"], d["w"]).astype(bool)
        return d
    import streetgraph
    series, sheet = sid.split("/")
    sc = streetgraph.street_crossings(series, sheet)
    sk = np.asarray(sc["skeleton"], bool)
    d = {"xy": sc["xy"], "arms": sc["arms"], "h": sk.shape[0], "w": sk.shape[1],
         "paths": [np.asarray(path, float) * [1, -1] for _, _, path in sc["edges"]], "bits": np.packbits(sk)}
    with open(p, "wb") as f:
        pickle.dump(d, f)
    d.pop("bits")
    d["skeleton"] = sk
    return d


def city() -> dict:
    """{xy: today's and retired crossings (ft), status, lines: active street centre lines (list of (n, 2) ft)}."""
    p = OUT / "city.pkl"
    if p.exists():
        with open(p, "rb") as f:
            return pickle.load(f)
    import geopandas as gpd

    import allowances
    with open(PIPE / "data" / "place" / "corner-spike" / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    streets = gpd.read_parquet(PIPE / "data" / "ref" / "streets.parquet")
    act = streets["active"].astype(str).str.lower() == "true"
    lines = [np.asarray(g.coords)[:, :2] for g, a in zip(allowances._lines(streets), act) if a]
    d = {"xy": ref0["xy"], "status": ref0["status"], "lines": lines}
    with open(p, "wb") as f:
        pickle.dump(d, f)
    return d


def truth(sid: str, h: int, w: int):
    """Check only: today's placement as (ft per px, turn, shift) on scan coordinates (a fit to it: the paper's bend
    is left out), the page's box on the map, and where today's placement itself puts the page centre."""
    import geom
    from sfzmaps.transform import SheetTransform
    wd = PIPE / "data" / "warp" / sid
    T = SheetTransform.from_json(json.loads((wd / "transform.json").read_text()), wd)
    g = np.array([[w * a, h * b] for a in (0.0, 0.5, 1.0) for b in (0.0, 0.5, 1.0)])
    W = T.to_world(g)
    return geom.similarity(g * [1, -1], W), np.array([W.min(0), W.max(0)]), W[4]
