"""SPIKE (2026-11-26): how often a WRONG placement scores as well as a right one (plan Task 3), with the allowance
measured directly (direct.py, Task 1).  Two scores per placement: crossings only, and crossings plus streets.

  uv run --with skan==0.12.2 python scripts/spikes/corner-placement-2026-11-25/calibrate.py run <series/sheet> [truth]
  (truth: "trial" = #76 trial's placement says which crossing is which (training sheets); "today" = data/warp's)
"""
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MPath
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import allowances  # noqa: E402
import direct  # noqa: E402
import geom  # noqa: E402

PIPE = Path(__file__).resolve().parents[3]
OUT = allowances.OUT
N_RIGHT = 300              # engineering: right placements scored per sheet (sampling, reported with intervals)
N_SHIFT_BASES = 30         # engineering: right placements each wrong kind (a), (b) is made from
N_LOOKALIKE = 300          # engineering: look-alike placements scored per sheet at most
LOOK_BANDS = 2             # engineering: look-alike codes searched in the 2 middle code sizes (index size)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _f2(d2: np.ndarray, core: float, broad: float, share: float) -> np.ndarray:
    """2-D density of a landing error with squared length d2, two groups."""
    return ((1 - share) / (2 * math.pi * core ** 2) * np.exp(-d2 / (2 * core ** 2))
            + share / (2 * math.pi * broad ** 2) * np.exp(-d2 / (2 * broad ** 2)))


def _mapped_page(page_box: np.ndarray, placement):
    (x0, y0), (x1, y1) = page_box
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
    return geom.apply(*placement, corners)


def check_score(scan: np.ndarray, placement, code_centre: np.ndarray, cells, map_xy: np.ndarray, extra: float,
                page_box: np.ndarray, exclude=()) -> float:
    """Astrometry.net's log odds of `placement` (scan px y up -> map ft) over the scan's crossings (all found ones,
    less `exclude`, the code's own): each crossing's mapped point x, at distance r from the code's centre, scores
    log[(extra u + (1 - extra) / M sum_j f(x - m_j | r)) / u]; f the measured two-group landing density at r
    (`cells(r)` -> core, broad, share); u = 1 / the mapped page's area; M the map crossings on the mapped page."""
    poly = _mapped_page(page_box, placement)
    a, b = poly[1] - poly[0], poly[3] - poly[0]
    area = abs(a[0] * b[1] - a[1] * b[0])
    u = 1.0 / area
    lo, hi = poly.min(0), poly.max(0)
    box = np.all((map_xy >= lo) & (map_xy <= hi), 1)
    on = map_xy[box][MPath(poly).contains_points(map_xy[box])] if box.any() else np.zeros((0, 2))
    M = len(on)
    if M == 0:
        return float(len(scan)) * math.log(extra)
    tree = cKDTree(on)
    keep = np.setdiff1d(np.arange(len(scan)), np.asarray(exclude, int))
    X = geom.apply(*placement, scan[keep])
    r = np.hypot(*(X - code_centre).T)
    score = 0.0
    for x, rr in zip(X, r):
        core, broad, share = cells(rr)
        nb = tree.query_ball_point(x, 4 * broad)
        fg = extra * u
        if nb:
            fg += (1 - extra) / M * float(_f2(((on[nb] - x) ** 2).sum(1), core, broad, share).sum())
        score += math.log(fg / u)
    return score


def street_score(edges, placement, code_centre, cells, street_tree, bg_density, edge_extra) -> float:
    """Each scan street (between two crossings) sampled at 10 interior points, mapped; its median distance d to the
    nearest map street centre line scores log[((1 - e) g(d | r) + e b(d)) / b(d)]: g a two-group half-normal at the
    landing spread for its distance r from the code, b the measured background density of d (random points), e the
    measured share of scan streets with no map street."""
    s = 0.0
    for path in edges:
        X = geom.apply(*placement, path)
        _, d = street_tree.query_nearest(_points(X), return_distance=True, all_matches=False)
        dm = float(np.median(d))
        rr = float(np.hypot(*(X.mean(0) - code_centre)))
        core, broad, share = cells(rr)
        g = ((1 - share) * 2 / (math.sqrt(2 * math.pi) * core) * math.exp(-dm ** 2 / (2 * core ** 2))
             + share * 2 / (math.sqrt(2 * math.pi) * broad) * math.exp(-dm ** 2 / (2 * broad ** 2)))
        b = bg_density(dm)
        s += math.log(((1 - edge_extra) * g + edge_extra * b) / b)
    return s


def _points(X):
    import shapely
    return shapely.points(X)


# ---------------------------------------------------------------- the sheet's inputs

def cells_from_table(table: dict, band_index: int):
    """cells(r) for one code size: the two-group fit of the r bin holding r (the nearest bin outside the range)."""
    cells = [c for c in table["bands"][band_index]["cells"] if "core" in c]
    mids = np.array([c["r_mid"] for c in cells])
    params = [(c["core"], c["broad"], c["broad_share"]) for c in cells]

    def f(r):
        return params[int(np.argmin(np.abs(mids - r)))]
    return f


def scan_streets(sc: dict) -> list:
    """Each scan street's 10 interior sample points (px, y up), its two ends' 15% left out (they sit in crossings)."""
    out = []
    for a, b, path in sc["edges"]:
        n = len(path)
        if n < 8:
            continue
        i = np.linspace(int(0.15 * n), int(0.85 * n) - 1, 10).astype(int)
        out.append(path[i] * [1, -1])
    return out


def background_density(street_tree, map_xy, rng, n=50000):
    """The distance from a random point (uniform over the map crossings' bounding box) to the nearest street centre
    line: its density, from the sample's histogram on quantile bins (50 bins; a measured density, no bandwidth)."""
    lo, hi = map_xy.min(0), map_xy.max(0)
    P = rng.random((n, 2)) * (hi - lo) + lo
    _, d = street_tree.query_nearest(_points(P), return_distance=True, all_matches=False)
    edges = np.quantile(d, np.linspace(0, 1, 51))
    dens = 1 / 50 / np.maximum(np.diff(edges), 1e-9)

    def f(x):
        k = int(np.clip(np.searchsorted(edges, x) - 1, 0, 49))
        return float(dens[k])
    return f


def street_directions(sc: dict, placement) -> list:
    """The sheet's two main street directions (map, radians mod pi) and the median street length along each (ft):
    from the scan's streets mapped by the right placement, peaks of their direction histogram (1 deg bins)."""
    ang, length = [], []
    for a, b, path in sc["edges"]:
        X = geom.apply(*placement, (path * [1, -1])[[0, -1]])
        v = X[1] - X[0]
        ang.append(math.atan2(v[1], v[0]) % math.pi)
        length.append(math.hypot(*v))
    ang, length = np.array(ang), np.array(length)
    h, e = np.histogram(ang, bins=180, range=(0, math.pi), weights=length)
    k1 = int(np.argmax(h))
    far = np.abs(((np.arange(180) - k1 + 90) % 180) - 90) > 30
    k2 = int(np.argmax(np.where(far, h, -1)))
    out = []
    for k in (k1, k2):
        a = (e[k] + e[k + 1]) / 2
        near = np.abs(((ang - a + math.pi / 2) % math.pi) - math.pi / 2) < math.radians(10)
        out.append((a, float(np.median(length[near]))))
    return out


# ---------------------------------------------------------------- the run

N_MARGIN = 60              # engineering: candidates per kind whose margin against their rivals is measured


def run(sid: str, truth: str = "trial", margins: bool = False):
    import geopandas as gpd
    from shapely import STRtree

    import streetgraph
    from sfzmaps import linework
    series, sheet = sid.split("/")
    rng = np.random.default_rng(0)
    with open(OUT / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    map_xy = ref0["xy"]
    tables = {}
    for t in allowances.TRAINING:                      # the allowance: the larger median of the training sheets
        sr, sh = t.split("/")
        tables[t] = json.loads((OUT / f"direct_table__{sr}__{sh}.json").read_text())
    table = max(tables.values(), key=lambda tb: np.median([c["median"] for b in tb["bands"]
                                                             for c in b["cells"] if "median" in c]))
    log(sid, "crossings and streets")
    if truth == "trial":
        rm = direct.real_matches(sid)
        sc = rm["sc"]
    else:
        rm = real_matches_today(sid)
        sc = rm["sc"]
    P, W = rm["P"], rm["W"]
    scan = sc["xy"]
    page_box = np.array([[0, -rm["page_shape"][0]], [rm["page_shape"][1], 0]], float) if "page_shape" in rm else \
        np.array([scan.min(0), scan.max(0)])
    streets = gpd.read_parquet(PIPE / "data" / "ref" / "streets.parquet")
    lines = [g for g, a in zip(allowances._lines(streets), streets["active"].astype(str).str.lower() == "true")
             if a]
    stree = STRtree(lines)
    bg = background_density(stree, map_xy, rng)
    scan_st = scan_streets(sc)
    extra = rm["fd"]["extra"]
    bands = [(b["lo"], b["hi"]) for b in table["bands"]]

    def code_of(band_i):
        lo, hi = bands[band_i]
        codes = direct.band_codes(W, lo, hi)
        return codes

    # right placements: codes of real crossings, every band
    codes_by_band = {bi: code_of(bi) for bi in range(len(bands))}
    right, placements_right = [], []
    for k in range(N_RIGHT):
        bi = int(rng.choice([b for b in codes_by_band if len(codes_by_band[b])]))
        q = codes_by_band[bi][rng.integers(len(codes_by_band[bi]))]
        pl = geom.similarity(P[q], W[q])
        placements_right.append((bi, q, pl))
    # the share of scan streets with no map street, measured on right placements (EM with g and b fixed)
    dms, gs, bs = [], [], []
    for bi, q, pl in placements_right[:N_SHIFT_BASES]:
        cells = cells_from_table(table, bi)
        cc = W[q].mean(0)
        for path in scan_st:
            X = geom.apply(*pl, path)
            _, d = stree.query_nearest(_points(X), return_distance=True, all_matches=False)
            dm = float(np.median(d))
            core, broad, share = cells(float(np.hypot(*(X.mean(0) - cc))))
            gs.append((1 - share) * 2 / (math.sqrt(2 * math.pi) * core) * math.exp(-dm ** 2 / (2 * core ** 2))
                      + share * 2 / (math.sqrt(2 * math.pi) * broad) * math.exp(-dm ** 2 / (2 * broad ** 2)))
            bs.append(bg(dm))
    gs, bs = np.array(gs), np.array(bs)
    e_s = 0.5
    for _ in range(500):
        r = e_s * bs / (e_s * bs + (1 - e_s) * gs)
        e_s = float(r.mean())
    log(sid, f"{len(scan)} crossings, {len(scan_st)} streets; crossing extra {extra:.3f}, street extra {e_s:.3f}")

    def both(pl, bi, cc, exclude):
        cells = cells_from_table(table, bi)
        a = check_score(scan, pl, cc, cells, map_xy, extra, page_box, exclude)
        return a, a + street_score(scan_st, pl, cc, cells, stree, bg, e_s)

    scan_idx = rm["idx"]                                   # P = scan[scan_idx]
    out = {"right": [], "shift": [], "turn_scale": [], "lookalike": []}
    keep = {k: [] for k in out}                            # (placement, band, code centre, excluded) of each
    for bi, q, pl in placements_right:
        out["right"].append(both(pl, bi, W[q].mean(0), scan_idx[q]))
        keep["right"].append((pl, bi, W[q].mean(0), scan_idx[q]))
    log(sid, "right scored", np.percentile([x[0] for x in out["right"]], [5, 50]).round(1))
    # (a) shifts, (b) turns and scales, from N_SHIFT_BASES right placements
    centre_px = page_box.mean(0)
    for bi, q, pl in placements_right[:N_SHIFT_BASES]:
        s, th, t = pl
        cc = W[q].mean(0)
        for a, L in street_directions(sc, pl):
            for k in (-2, -1, 1, 2):
                dv = k * L * np.array([math.cos(a), math.sin(a)])
                out["shift"].append(both((s, th, t + dv), bi, cc + dv, ()))
                keep["shift"].append(((s, th, t + dv), bi, cc + dv, ()))
        c_map = geom.apply(*pl, centre_px[None])[0]
        for turn, scale in ((math.pi / 2, 1), (math.pi, 1), (3 * math.pi / 2, 1), (0, 2), (0, 0.5)):
            s2, th2 = s * scale, th + turn
            t2 = c_map - geom.apply(s2, th2, np.zeros(2), centre_px[None])[0]
            out["turn_scale"].append(both((s2, th2, t2), bi, c_map, ()))
            keep["turn_scale"].append(((s2, th2, t2), bi, c_map, ()))
    log(sid, "shifts, turns and scales scored")
    # (c) look-alike codes: map quads elsewhere whose code matches a right code within the code tolerance
    # the smallest code sizes with right codes on the sheet: where look-alikes are most common, and a city-wide
    # index stays small (the largest sizes run to hundreds of millions of codes)
    mid = [b for b in range(len(bands)) if any(b2 == b for b2, _, _ in placements_right)][:LOOK_BANDS]
    n_hits_total, n_queries = 0, 0
    for bi in mid:
        lo, hi = bands[bi]
        log(sid, f"look-alike index {lo:.0f}-{hi:.0f} ft")
        mq = direct.band_codes(map_xy, lo, hi)
        mcodes = np.r_[_codes(map_xy, mq), _codes(map_xy, mq[:, [1, 0, 3, 2]]),
                       _codes(map_xy, mq[:, [0, 1, 3, 2]]), _codes(map_xy, mq[:, [1, 0, 2, 3]])]
        mq4 = np.r_[mq, mq[:, [1, 0, 3, 2]], mq[:, [0, 1, 3, 2]], mq[:, [1, 0, 2, 3]]]
        tree = cKDTree(mcodes)
        cells = cells_from_table(table, bi)
        tol = 3 * math.sqrt(2) * cells(lo / 2)[0] / lo                # 3 spreads of a code point, in code units
        right_here = [(q, pl) for b2, q, pl in placements_right if b2 == bi]
        for q, pl in right_here:
            code = _codes(P, q[None])[0]
            hits = tree.query_ball_point(code, tol)
            n_queries += 1
            n_hits_total += len(hits)
            for h in rng.permutation(hits)[:5]:
                mq_h = mq4[h]
                pl2 = geom.similarity(P[q], map_xy[mq_h])
                c_right = geom.apply(*pl, centre_px[None])[0]
                c_wrong = geom.apply(*pl2, centre_px[None])[0]
                if math.dist(c_right, c_wrong) <= linework.STREET_FT:
                    continue
                out["lookalike"].append(both(pl2, bi, map_xy[mq_h].mean(0), scan_idx[q]))
                keep["lookalike"].append((pl2, bi, map_xy[mq_h].mean(0), scan_idx[q]))
                if len(out["lookalike"]) >= N_LOOKALIKE:
                    break
            if len(out["lookalike"]) >= N_LOOKALIKE:
                break
    log(sid, "look-alikes scored", len(out["lookalike"]))
    # calibration
    n_codes_scan = sum(len(codes_by_band[b]) for b in mid)
    n_candidates = n_hits_total / max(n_queries, 1) * n_codes_scan      # hypotheses the locate step would try
    res = {"sheet": sid, "truth": truth, "extra": extra, "street_extra": e_s, "n_candidates_est": n_candidates}
    for which, name in ((0, "points"), (1, "points+streets")):
        R = np.array([x[which] for x in out["right"]])
        Wr = np.concatenate([np.array([x[which] for x in out[k]]) for k in ("shift", "turn_scale", "lookalike")
                             if out[k]])
        per = {k: np.array([x[which] for x in out[k]]) for k in ("shift", "turn_scale", "lookalike")}

        def p_wrong(s):
            return float((Wr >= s).mean())
        res[name] = {
            "right_q": np.percentile(R, [1, 5, 25, 50]).tolist(),
            "wrong_max_by_kind": {k: float(v.max()) if len(v) else None for k, v in per.items()},
            "wrong_n_by_kind": {k: int(len(v)) for k, v in per.items()},
            "wrong_at_or_above_1e9": float((Wr >= math.log(1e9)).mean()),
            "right_at_or_above_1e9": float((R >= math.log(1e9)).mean()),
            "p_wrong_at_right_q5": p_wrong(np.percentile(R, 5)),
            "nfa_at_right_q5": n_candidates * p_wrong(np.percentile(R, 5)),
            "wrong_resolution": 1 / len(Wr),
            "scores": {"right": R.tolist(), **{k: v.tolist() for k, v in per.items()}},
        }
        log(sid, name, {k: v for k, v in res[name].items() if k != "scores"})
    (OUT / f"calibration__{series}__{sheet}.json").write_text(json.dumps(res, indent=1, default=float))
    if margins:
        # head to head: each candidate's score minus the best of its rivals (its own one- and two-block shifts along
        # the sheet's two street directions, three turns and two scales), both scores
        def rivals(pl, bi, cc):
            s, th, t = pl
            outr = []
            for a, L in street_directions(sc, pl):
                for k in (-2, -1, 1, 2):
                    dv = k * L * np.array([math.cos(a), math.sin(a)])
                    outr.append(((s, th, t + dv), cc + dv))
            c_map = geom.apply(*pl, centre_px[None])[0]
            for turn, scale in ((math.pi / 2, 1), (math.pi, 1), (3 * math.pi / 2, 1), (0, 2), (0, 0.5)):
                s2, th2 = s * scale, th + turn
                outr.append(((s2, th2, c_map - geom.apply(s2, th2, np.zeros(2), centre_px[None])[0]), c_map))
            return [both(p2, bi, c2, ()) for p2, c2 in outr]
        mres = {}
        for kind in ("right", "shift", "turn_scale", "lookalike"):
            items = keep[kind]
            if kind == "shift":                                # the one-block shifts: the closest rivals
                items = [x for i, x in enumerate(items) if i % 4 in (1, 2)]
            pick = rng.permutation(len(items))[:N_MARGIN]
            m0, m1 = [], []
            for i in pick:
                pl, bi, cc, ex = items[i]
                own = both(pl, bi, cc, ex)
                rv = rivals(pl, bi, cc)
                m0.append(own[0] - max(r[0] for r in rv))
                m1.append(own[1] - max(r[1] for r in rv))
            mres[kind] = {"points": m0, "points+streets": m1}
            log(sid, f"margins {kind}: points min/median {np.min(m0):.1f}/{np.median(m0):.1f}, "
                     f"points+streets min/median {np.min(m1):.1f}/{np.median(m1):.1f}, n {len(m0)}")
        (OUT / f"margins__{series}__{sheet}.json").write_text(json.dumps(mres, indent=1, default=float))
    log(sid, "done")


def _codes(xy: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """(uC, vC, uD, vD): C and D in the frame A -> (0, 0), B -> (1, 0)."""
    A, B, C, D = (xy[quads[:, k]] for k in range(4))
    v = B - A
    L2 = (v ** 2).sum(1)[:, None]
    fr = lambda X: np.c_[((X - A) * v).sum(1)[:, None] / L2, (v[:, 0:1] * (X - A)[:, 1:2]
                                                              - v[:, 1:2] * (X - A)[:, 0:1]) / L2]
    return np.c_[fr(C), fr(D)]


def real_matches_today(sid: str) -> dict:
    """As direct.real_matches, with today's placement (data/warp) saying which crossing is which (held-out sheets)."""
    import cv2

    import streetgraph
    from sfzmaps.transform import SheetTransform
    with open(OUT / "prep.pkl", "rb") as f:
        ref0 = pickle.load(f)["ref0"]
    series, sheet = sid.split("/")
    wdir = PIPE / "data" / "warp" / series / sheet
    T = SheetTransform.from_json(json.loads((wdir / "transform.json").read_text()), wdir)
    sc = streetgraph.street_crossings(series, sheet)
    page = sc["xy"] * [1, -1]
    Wp = T.to_world(page)
    from scipy.spatial import ConvexHull
    today = ref0["xy"][ref0["status"] == "today"]
    hull = ConvexHull(Wp)
    rho = sum(np.all(hull.equations[:, :2] @ p + hull.equations[:, 2] <= 0) for p in today) / hull.volume
    d, j = cKDTree(ref0["xy"]).query(Wp)
    fd = allowances.fit_distances3(d, np.full(len(d), rho))
    real = np.flatnonzero(fd["real"] > 0.5)
    keep = {}
    for i in real[np.argsort(d[real])]:
        keep.setdefault(int(j[i]), int(i))
    idx = np.array(sorted(keep.values()))
    shape = cv2.imread(str(PIPE / "data" / "work" / series / sheet / "page.png"), cv2.IMREAD_GRAYSCALE).shape
    return {"P": sc["xy"][idx], "W": ref0["xy"][j[idx]], "idx": idx, "found": len(d), "rho": rho,
            "fd": {k: v for k, v in fd.items() if k != "real"}, "sc": sc, "T": T, "page_shape": shape}


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "trial")
    elif sys.argv[1] == "margins":
        run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "trial", margins=True)
