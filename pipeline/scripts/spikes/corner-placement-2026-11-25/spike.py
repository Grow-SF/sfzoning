"""SPIKE (throwaway, 2026-11-25): place a sheet all at once from #76's block corners, the Astrometry.net way
(Lang et al. 2010, arXiv 0910.2233).  No rough placement, no labels, no scale hint.

  1. Corners, both maps: every block corner (turn > 30 deg, as datasf.block_corners) with the directions of its two
     sides.  Scan: from #76's outlines (ALL their corners, not only the "good" ones: corner_quality drops corners
     far from square, which are the distinctive ones).  Today: today's blocks.
  2. Code corners: corners whose inside angle is off square by more than 3 direction spreads (the signal: Market,
     diagonals, hills; the even grid has none).
  3. Codes: 4 code corners; the widest pair A, B frames them (A at 0, B at (1, 0)); the code is C and D's place in
     that frame.  Today's codes are made per band of |AB| (feet), the scan's for |AB| between 5% and 50% of the
     page's diagonal (scale is unknown).
  4. Candidates: each scan code against today's codes within the code spread whose four inside angles agree; the
     candidates are tried rarest first (fewest lookalikes = most signal).
  5. Check (Astrometry.net's): each of the sheet's other corners, nearest the code first, scores
     log[(eps u + (1 - eps)/M sum_j N(x - c_j; s) dir_j) / u]; accept the first candidate whose total passes
     log(1e9), drop one when it falls below -log(1e9).
  6. The accepted placement's matched corners -> a TPS (config.TPS_SMOOTHING) -> refine's labels (mutual nearest
     within 15 ft) -> refit on the inliers; written as transform.json and refine.json in the spike root, so
     `sfzmaps warp` and `sfzmaps place measure|warped` run on it unchanged.  (Real-change classification skipped.)

Spreads are measured on 2000 p08 (#76's trial, finder arm: its refine inliers and TPS).

  uv run python scripts/spikes/corner-placement-2026-11-25/spike.py spreads
  uv run python scripts/spikes/corner-placement-2026-11-25/spike.py index
  pixi run uv run python scripts/spikes/corner-placement-2026-11-25/spike.py place 1921/20180102094142210
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import i0e
from scipy.spatial import cKDTree
from shapely.geometry import MultiPolygon, Polygon, shape

PIPE = Path(__file__).resolve().parents[3]
OUT = PIPE / "data" / "place" / "corner-spike"
ROOT = PIPE / "data" / "find" / "trial" / "corner-spike" / "finder"
TRIAL = PIPE / "data" / "find" / "trial" / "all-pieces" / "finder" / "work"
TRAINING = ("2000-digital-zoning/2000-digital-zoning-p08", "1921/20180102100525362")  # least and most distorted

LOG_ACCEPT = math.log(1e9)    # Astrometry.net's acceptance odds (Lang et al. 2010, eq. 13)
LOG_BAIL = -math.log(1e9)     # spike: drop at the same odds the other way
BANDS_FT = [(700.0, 1000.0), (1000.0, 1414.0), (1414.0, 2000.0), (2000.0, 2828.0), (2828.0, 4000.0)]
CD_NEAREST = 4                # engineering: C, D from the 4 code corners nearest AB's middle (work limit)
SCAN_AB = (0.05, 0.5)         # engineering: scan |AB| as a share of the page diagonal (codes sized to the page)
TURN_DEG = 30.0               # datasf.CORNER_ANGLE_DEG
RAYLEIGH_MEDIAN = math.sqrt(2 * math.log(2))


# ---------------------------------------------------------------- corners

def ring_corners(ring: np.ndarray, min_edge: float) -> list[tuple[float, float, float, float]]:
    """(x, y, direction to the previous vertex, direction to the next) of each vertex turning > 30 deg with both
    edges >= min_edge."""
    pts = np.asarray(ring, float)[:-1]
    n = len(pts)
    out = []
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        v1, v2 = b - a, c - b
        l1, l2 = float(np.hypot(*v1)), float(np.hypot(*v2))
        if not (l1 and l2) or min(l1, l2) < min_edge:
            continue
        turn = math.degrees(abs(math.atan2(v1[0] * v2[1] - v1[1] * v2[0], v1 @ v2)))
        if turn > TURN_DEG:
            out.append((b[0], b[1], math.atan2(a[1] - b[1], a[0] - b[0]), math.atan2(c[1] - b[1], c[0] - b[0])))
    return out


def corners_of(polys, simplify: float, min_edge: float, flip_y: bool) -> dict:
    rows = []
    for g in polys:
        g = g.simplify(simplify)
        parts = [g] if isinstance(g, Polygon) else list(getattr(g, "geoms", []))
        for p in parts:
            if isinstance(p, Polygon) and not p.is_empty:
                ring = np.asarray(p.exterior.coords, float)
                if flip_y:
                    ring = ring * [1.0, -1.0]
                rows += ring_corners(ring, min_edge)
    a = np.asarray(rows, float).reshape(-1, 4)
    inside = np.abs(np.angle(np.exp(1j * (a[:, 3] - a[:, 2]))))
    return {"xy": a[:, :2], "sides": a[:, 2:4], "inside": inside}


def today_corners() -> dict:
    import geopandas as gpd

    from sfzmaps import config, linework
    from sfzmaps.sources import datasf
    blocks = datasf.build_blocks(gpd.read_parquet(config.REF_DIR / "parcels.parquet"))
    return corners_of(list(blocks.geometry), datasf.SIMPLIFY_FT,
                      linework.MIN_EDGE_STREET_FRAC * linework.STREET_FT, flip_y=False)


def scan_corners(folder: Path) -> tuple[dict, float]:
    from sfzmaps import linework
    polys = [shape(f["geometry"]) for f in json.loads((folder / "blocks_px.geojson").read_text())["features"]]
    street_px, _ = linework.estimate_street_px(polys)
    c = corners_of(polys, 1.0, linework.MIN_EDGE_STREET_FRAC * street_px, flip_y=True)
    return c, street_px


# ---------------------------------------------------------------- similarity

def similarity(P: np.ndarray, W: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Least-squares s, theta, t with W ~ s R(theta) P + t (Umeyama, no reflection)."""
    mp, mw = P.mean(0), W.mean(0)
    p, w = P - mp, W - mw
    a = (p * w).sum()
    b = (p[:, 0] * w[:, 1] - p[:, 1] * w[:, 0]).sum()
    th = math.atan2(b, a)
    s = math.hypot(a, b) / (p * p).sum()
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return s, th, mw - s * (R @ mp)


def apply(s, th, t, P):
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return s * (P @ R.T) + t


def side_diff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(n, 2) smallest absolute angle differences of side pairs a (n, 2) and b (n, 2), the better of the two
    pairings."""
    d = lambda x, y: np.abs(np.angle(np.exp(1j * (x - y))))
    straight = np.stack([d(a[:, 0], b[:, 0]), d(a[:, 1], b[:, 1])], 1)
    crossed = np.stack([d(a[:, 0], b[:, 1]), d(a[:, 1], b[:, 0])], 1)
    use = crossed.sum(1) < straight.sum(1)
    return np.where(use[:, None], crossed, straight)


# ---------------------------------------------------------------- spreads (2000 p08)

def spreads_of(sid: str) -> dict:
    """The allowances measured on one sheet #76's trial placed and passed (its refine inliers and TPS)."""
    from sfzmaps.transform import SheetTransform
    tdir = TRIAL / sid
    t = SheetTransform.from_json(json.loads((tdir / "transform.json").read_text()))
    m = [x for x in json.loads((tdir / "refine.json").read_text())["matches"] if x["label"] == "inlier"]
    px = np.array([[x["px"], x["py"]] for x in m], float)
    W = np.array([[x["wx"], x["wy"]] for x in m], float)
    d_tps = np.array([x["dist_ft"] for x in m], float)
    sig_c = float(np.median(d_tps) / RAYLEIGH_MEDIAN)       # the corner's own precision: the bent placement's misfit
    drift = drift_fit(px * [1, -1], W, sig_c)
    s, th, tt = similarity(px * [1, -1], W)
    d_sim = np.hypot(*(apply(s, th, tt, px * [1, -1]) - W).T)
    sc, _ = scan_corners(ROOT / "work" / sid)
    tc = np.load(OUT / "today.npz")
    tree = cKDTree(tc["xy"])
    dd, jj = tree.query(t.to_world(sc["xy"] * [1, -1]))
    near = dd <= 3.03 * sig_c                   # Rayleigh 99%: for measuring only
    dif = side_diff(sc["sides"][near] + th, tc["sides"][jj[near]]).ravel()
    return {"sheet": sid, "sigma_corner_ft": sig_c, "drift_ft_per_ft": drift,
            "sigma_whole_sheet_similarity_ft": float(np.median(d_sim) / RAYLEIGH_MEDIAN),
            "sigma_dir_rad": float(1.4826 * np.median(dif)), "extra": float(1 - near.mean()),
            "n_inliers": len(m), "n_scan_corners": int(len(sc["xy"])), "scale_ft_per_px": s}


def spreads() -> dict:
    """Each training sheet's allowances, and the larger of each (the worse-distorted map's) used for every sheet."""
    each = [spreads_of(sid) for sid in TRAINING]
    keys = ("sigma_corner_ft", "drift_ft_per_ft", "sigma_dir_rad", "extra")
    out = {k: max(e[k] for e in each) for k in keys}
    out["each"] = each
    out["rule"] = "the larger of the training sheets' values (owner 11-25: 2000 least distorted, 1921 most)"
    (OUT / "spreads.json").write_text(json.dumps(out, indent=1))
    return out


def drift_fit(P: np.ndarray, W: np.ndarray, sig_c: float, local_ft: float = 600.0, anchors: int = 300) -> float:
    """k in sigma(r)^2 = sig_c^2 + (k r)^2: around `anchors` corners spread over the sheet, a scale-turn-position
    placement fitted to the inliers within `local_ft` (engineering: about two blocks), then every inlier's misfit
    against its distance r from the anchor; per distance bin sigma = median misfit / Rayleigh median; k^2 by
    least squares of sigma^2 - sig_c^2 on r^2 over the bins (weighted by count)."""
    rng = np.random.default_rng(0)
    tree = cKDTree(W)
    rs, ds = [], []
    for a in rng.choice(len(W), size=min(anchors, len(W)), replace=False):
        nb = tree.query_ball_point(W[a], local_ft)
        if len(nb) < 6:
            continue
        s, th, t = similarity(P[nb], W[nb])
        rs.append(np.hypot(*(W - W[a]).T))
        ds.append(np.hypot(*(apply(s, th, t, P) - W).T))
    r, d = np.concatenate(rs), np.concatenate(ds)
    edges = np.quantile(r, np.linspace(0, 1, 21))
    rb, sb, nbn = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi)
        if m.sum() > 20:
            rb.append(np.median(r[m])), sb.append(np.median(d[m]) / RAYLEIGH_MEDIAN), nbn.append(m.sum())
    rb, sb, wgt = np.array(rb), np.array(sb), np.array(nbn, float)
    k2 = float((wgt * rb ** 2 * (sb ** 2 - sig_c ** 2)).sum() / (wgt * rb ** 4).sum())
    print("drift bins (r ft, sigma ft):", [(round(x), round(y, 1)) for x, y in zip(rb, sb)], flush=True)
    return math.sqrt(max(k2, 0.0))


def sigma_at(sp: dict, r_ft) -> np.ndarray:
    return np.sqrt(sp["sigma_corner_ft"] ** 2 + (sp["drift_ft_per_ft"] * np.asarray(r_ft, float)) ** 2)


# ---------------------------------------------------------------- codes

def frame(A, B, X):
    """X's place in the frame A -> (0, 0), B -> (1, 0)."""
    v = B - A
    L2 = v @ v
    r = X - A
    return np.stack([(r @ v) / L2, (v[0] * r[..., 1] - v[1] * r[..., 0]) / L2], -1)


def code_corner_mask(c: dict, sig_dir: float) -> np.ndarray:
    return np.abs(c["inside"] - math.pi / 2) > 3 * sig_dir


def make_codes(xy: np.ndarray, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each (A, B) in pairs (indices into xy), the CD_NEAREST corners nearest AB's middle inside AB's circle,
    every ordered (C, D): codes (n, 4) and quads (n, 4) [A, B, C, D]."""
    tree = cKDTree(xy)
    codes, quads = [], []
    for a, b in pairs:
        A, B = xy[a], xy[b]
        mid, rad = (A + B) / 2, math.dist(A, B) / 2
        k = min(CD_NEAREST + 2, len(xy))
        dist, idx = tree.query(mid, k=k)
        idx = [int(i) for i, dd in zip(np.atleast_1d(idx), np.atleast_1d(dist)) if dd < rad and i not in (a, b)]
        idx = idx[:CD_NEAREST]
        for i in idx:
            for j in idx:
                if i != j:
                    uv = frame(A, B, xy[[i, j]])
                    codes.append(uv.ravel())
                    quads.append((a, b, i, j))
    return np.asarray(codes, float).reshape(-1, 4), np.asarray(quads, np.int64).reshape(-1, 4)


def index():
    OUT.mkdir(parents=True, exist_ok=True)
    tc = today_corners()
    np.savez(OUT / "today.npz", **tc)
    spreads()
    sp = json.loads((OUT / "spreads.json").read_text())
    cm = np.flatnonzero(code_corner_mask(tc, sp["sigma_dir_rad"]))
    xy = tc["xy"][cm]
    tree = cKDTree(xy)
    allc, allq, allb = [], [], []
    for bi, (lo, hi) in enumerate(BANDS_FT):
        pairs = []
        for a, nb in enumerate(tree.query_ball_point(xy, hi)):
            for b in nb:
                if b != a and math.dist(xy[a], xy[b]) >= lo:
                    pairs.append((a, b))
        codes, quads = make_codes(xy, np.asarray(pairs, np.int64).reshape(-1, 2))
        allc.append(codes), allq.append(cm[quads]), allb.append(np.full(len(codes), bi))
        print(f"band {lo:.0f}-{hi:.0f} ft: {len(pairs)} pairs, {len(codes)} codes", flush=True)
    np.savez(OUT / "index.npz", codes=np.concatenate(allc), quads=np.concatenate(allq),
             band=np.concatenate(allb), code_corners=cm)
    print(f"today: {len(tc['xy'])} corners, {len(cm)} code corners", flush=True)


# ---------------------------------------------------------------- place

def place(sid: str):
    from sfzmaps import config, reading, runner
    from sfzmaps.refine import Match, RefineResult
    from sfzmaps.transform import GCP, SheetTransform
    t0 = time.monotonic()
    series, sheet = sid.split("/")
    folder = ROOT / "work" / series / sheet
    sp = json.loads((OUT / "spreads.json").read_text())
    s_dir, eps = sp["sigma_dir_rad"], sp["extra"]
    kappa = 1.0 / s_dir ** 2
    tc = dict(np.load(OUT / "today.npz"))
    ix = np.load(OUT / "index.npz")
    ttree = cKDTree(tc["xy"])
    sc, street_px = scan_corners(folder)
    import cv2
    h, w = cv2.imread(str(folder / "page.png"), cv2.IMREAD_GRAYSCALE).shape
    diag = math.hypot(w, h)
    rect = np.array([[0, 0], [w, 0], [w, -h], [0, -h]], float)

    # scan codes
    cm = np.flatnonzero(code_corner_mask(sc, s_dir))
    sxy = sc["xy"][cm]
    st = cKDTree(sxy)
    pairs = []
    for a, nb in enumerate(st.query_ball_point(sxy, SCAN_AB[1] * diag)):
        for b in nb:
            if b != a and math.dist(sxy[a], sxy[b]) >= SCAN_AB[0] * diag:
                pairs.append((a, b))
    scodes, squads = make_codes(sxy, np.asarray(pairs, np.int64).reshape(-1, 2))
    squads = cm[squads]
    # lookups per band, each with its own code spread (2 corners' error over the band's shortest |AB|)
    codes, iquads, band = ix["codes"], ix["quads"], ix["band"]
    hits = []   # (lookalikes, scan quad, index quad)
    ang_tol = 3 * math.sqrt(2) * s_dir
    for bi, (lo, hi) in enumerate(BANDS_FT):
        sel = np.flatnonzero(band == bi)
        tr = cKDTree(codes[sel])
        r = 3 * 2 * float(sigma_at(sp, hi)) / lo
        for q, nb in enumerate(tr.query_ball_point(scodes, r)):
            if not nb:
                continue
            iq = iquads[sel[np.asarray(nb)]]
            ok = np.all(np.abs(tc["inside"][iq] - sc["inside"][squads[q]][None, :]) <= ang_tol, axis=1)
            for k in np.flatnonzero(ok):
                hits.append((int(ok.sum()), q, iq[k]))
    hits.sort(key=lambda x: x[0])
    t_look = time.monotonic() - t0

    # checks, rarest first
    order_all = None
    accepted, tried = None, 0
    for look, q, iq in hits:
        tried += 1
        P = sc["xy"][squads[q]]
        W = tc["xy"][iq]
        s, th, tt = similarity(P, W)
        if not np.isfinite(s) or s <= 0:
            continue
        area = w * h * s * s
        u = 1.0 / area
        page_w = apply(s, th, tt, rect)
        lo_, hi_ = page_w.min(0), page_w.max(0)
        inbox = np.flatnonzero(np.all((tc["xy"] >= lo_) & (tc["xy"] <= hi_), 1))
        from matplotlib.path import Path as MPath
        M = int(MPath(page_w).contains_points(tc["xy"][inbox]).sum()) if len(inbox) else 0
        if M == 0:
            continue
        centre = P.mean(0)
        rest = np.setdiff1d(np.arange(len(sc["xy"])), squads[q])
        rest = rest[np.argsort(np.hypot(*(sc["xy"][rest] - centre).T))]
        Wr = apply(s, th, tt, sc["xy"][rest])
        sig = sigma_at(sp, np.hypot(*(Wr - W.mean(0)).T))   # the allowance grows with distance from the code
        nbs = ttree.query_ball_point(Wr, 4 * sig)
        L = 0.0
        for k, nb in enumerate(nbs):
            fg = eps * u
            if nb:
                d2 = ((tc["xy"][nb] - Wr[k]) ** 2).sum(1)
                g = np.exp(-d2 / (2 * sig[k] ** 2)) / (2 * math.pi * sig[k] ** 2)
                dif = side_diff(np.repeat(sc["sides"][rest[k]][None] + th, len(nb), 0), tc["sides"][nb])
                vm = np.exp(kappa * (np.cos(dif) - 1)) / (2 * math.pi * i0e(kappa))
                fg += (1 - eps) / M * float((g * (2 * math.pi) ** 2 * vm.prod(1)).sum())
            L += math.log(fg / u)
            if L > LOG_ACCEPT or L < LOG_BAIL:
                break
        if L > LOG_ACCEPT:
            accepted = dict(look=look, scan_quad=squads[q].tolist(), today_quad=iq.tolist(), s=s, th=th, t=tt,
                            log_odds=L, corners_checked=k + 1, M=M, centre=W.mean(0))
            break
    t_check = time.monotonic() - t0 - t_look
    rec = {"sheet": sid, "scan_corners": int(len(sc["xy"])), "code_corners": int(len(cm)),
           "scan_codes": int(len(scodes)), "candidates": len(hits), "tried": tried,
           "seconds_lookup": round(t_look, 1), "seconds_check": round(t_check, 1), "street_px": street_px}
    if accepted is None:
        rec["result"] = "no candidate reached the odds"
        _write(series, sheet, rec)
        return rec
    s, th, tt = accepted["s"], accepted["th"], accepted["t"]
    rec.update(result="placed", ft_per_px=s, turn_deg=math.degrees(th), lookalikes=accepted["look"],
               log_odds=accepted["log_odds"], corners_checked=accepted["corners_checked"])

    # matched corners under the similarity (more likely matched than extra) -> TPS -> refine's labels
    Wall = apply(s, th, tt, sc["xy"])
    d, j = ttree.query(Wall)
    area = w * h * s * s
    sg = sigma_at(sp, np.hypot(*(Wall - accepted["centre"]).T))
    g = np.exp(-d ** 2 / (2 * sg ** 2)) / (2 * math.pi * sg ** 2)
    first = (1 - eps) / max(accepted["M"], 1) * g > eps / area
    pix = sc["xy"] * [1, -1]
    def tps(mask, jj):
        gcps = [GCP(float(pix[i, 0]), float(pix[i, 1]), float(tc["xy"][jj[i], 0]), float(tc["xy"][jj[i], 1]),
                    "auto") for i in np.flatnonzero(mask)]
        return SheetTransform(gcps, config.TPS_SMOOTHING)
    T = tps(first, j)
    for _ in range(2):           # refine's final-radius labels: mutual nearest within 15 ft, then refit
        Wt = T.to_world(pix)
        d, j = ttree.query(Wt)
        back = cKDTree(Wt).query(tc["xy"][j])[1]
        inl = (d <= 15.0) & (back == np.arange(len(pix)))
        T = tps(inl, j)
    Wt = T.to_world(pix)
    d, j = ttree.query(Wt)
    back = cKDTree(Wt).query(tc["xy"][j])[1]
    inl = (d <= 15.0) & (back == np.arange(len(pix)))
    matches = [Match(float(pix[i, 0]), float(pix[i, 1]), float(tc["xy"][j[i], 0]), float(tc["xy"][j[i], 1]),
                     float(d[i]), "inlier" if inl[i] else ("outlier" if d[i] <= 15.0 else "no_equivalent"),
                     int(j[i])) for i in range(len(pix))]
    res = RefineResult(T, matches, iterations=1)
    rec.update(control_points=int(inl.sum()), first_matches=int(first.sum()),
               inlier_median_ft=float(np.median(d[inl])) if inl.any() else None)
    (folder / "transform.json").write_text(json.dumps(runner._transform_json(T, "auto")))
    (folder / "refine.json").write_text(json.dumps(runner._result_json(res)))
    runner._warp_checked(folder / "page.png", T, reading.load_page(folder / "page.json").mask_boxes,
                         folder / "warped.tif")
    rec["seconds_total"] = round(time.monotonic() - t0, 1)
    _write(series, sheet, rec)
    return rec


def _write(series, sheet, rec):
    p = OUT / series / f"{sheet}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec, default=float), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "spreads":
        print(json.dumps(spreads(), indent=1))
    elif cmd == "index":
        index()
    elif cmd == "place":
        for s in sys.argv[2:]:
            place(s)
