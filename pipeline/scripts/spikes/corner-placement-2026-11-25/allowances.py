"""SPIKE (2026-11-26): every allowance the street-crossing placement uses, measured; and today's / retired crossings.

Measured on two sheets #76's trial placed and passed (2000 zoning p08, least distorted; 1921 Section 12, most), with
the crossings read off #76's street marking (streetgraph.py) placed by the trial's own placement.  Nothing is set by
hand: each figure below says how it was measured.  The larger of each figure over the two sheets is used.

  uv run --with skan==0.12.2 python scripts/spikes/corner-placement-2026-11-25/allowances.py measure
"""
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import ConvexHull, cKDTree
from scipy.special import i0e, i1e

sys.path.insert(0, str(Path(__file__).parent))
import geom  # noqa: E402

PIPE = Path(__file__).resolve().parents[3]
OUT = PIPE / "data" / "place" / "corner-spike"
TRIAL = PIPE / "data" / "find" / "trial" / "all-pieces" / "finder" / "work"
TRAINING = ("2000-digital-zoning/2000-digital-zoning-p08", "1921/20180102100525362")
SAMPLE_FT = 10.0     # engineering: points every 10 ft along a retired segment (finer changes no median)


# ---------------------------------------------------------------- mixture fits

def fit_distances(d: np.ndarray, rho: np.ndarray, iters: int = 500) -> tuple[float, float, np.ndarray]:
    """EM: d = distance from a found crossing to the nearest map crossing.  Real: Rayleigh(sigma).  Extra (nothing
    there): the nearest-neighbour distance of a random point among crossings at density rho,
    2 pi rho d exp(-pi rho d^2).  Returns sigma, extra share, each point's chance of being real."""
    d, rho = np.asarray(d, float), np.asarray(rho, float)
    s, e = float(np.median(d)), 0.5
    for _ in range(iters):
        fr = (1 - e) * d / s ** 2 * np.exp(-d ** 2 / (2 * s ** 2))
        fb = e * 2 * math.pi * rho * d * np.exp(-math.pi * rho * d ** 2)
        r = fr / np.maximum(fr + fb, 1e-300)
        s_new = math.sqrt((r * d ** 2).sum() / (2 * r.sum()))
        e_new = 1 - r.mean()
        done = abs(s_new - s) < 1e-6 * s and abs(e_new - e) < 1e-7
        s, e = s_new, e_new
        if done:
            break
    return s, e, r


def _kappa(A: float) -> float:
    """von Mises kappa with I1(k)/I0(k) = A."""
    A = min(max(A, 1e-9), 1 - 1e-12)
    return brentq(lambda k: i1e(k) / i0e(k) - A, 1e-9, 1e9)


def fit_arms(diffs: np.ndarray, n_today: int, n_scan: int, iters: int = 500) -> tuple[float, float, float]:
    """EM over paired arms' |direction differences| in [0, pi]: real pairs follow a folded von Mises, pairs that are
    not real are uniform.  Returns the arm spread (1/sqrt(kappa)), the share of today's arms with no real partner
    (miss) and of the scan's (extra)."""
    x = np.asarray(diffs, float)
    k, p = 100.0, 0.5
    for _ in range(iters):
        fr = p * 2 * np.exp(k * (np.cos(x) - 1)) / (2 * math.pi * i0e(k))
        fu = (1 - p) / math.pi
        r = fr / (fr + fu)
        p_new = r.mean()
        k_new = _kappa((r * np.cos(x)).sum() / r.sum())
        done = abs(k_new - k) < 1e-6 * k and abs(p_new - p) < 1e-8
        k, p = k_new, p_new
        if done:
            break
    real = p * len(x)
    return 1 / math.sqrt(k), 1 - real / n_today, 1 - real / n_scan


def otsu_log(x: np.ndarray, plus: float) -> float:
    """The split between two groups of positive values, Otsu on log(x + plus); returned in x's units."""
    from skimage.filters import threshold_otsu
    return float(math.exp(threshold_otsu(np.log(np.asarray(x, float) + plus))) - plus)


# ---------------------------------------------------------------- today's and retired crossings

def _lines(streets):
    return [g if g.geom_type == "LineString" else max(g.geoms, key=lambda x: x.length) for g in streets.geometry]


def node_join_ft(lines) -> float:
    """Segment ends of one street node lie on top of each other; a dead end is far from any other end.  The split
    between the two is measured: each end's distance to the nearest other end, Otsu on log(d + 0.01 ft)."""
    ends = np.array([c for ln in lines for c in (ln.coords[0][:2], ln.coords[-1][:2])])
    d, _ = cKDTree(ends).query(ends, k=2)
    return otsu_log(d[:, 1], 0.01)


def retired_split_ft(lines, active: np.ndarray) -> float:
    """Retired (inactive) segments lying on an active street are bookkeeping; the split is measured: each inactive
    segment's median distance to the nearest active street, Otsu on log(d + 1 ft)."""
    from shapely import STRtree
    from shapely.geometry import Point
    act = [ln for ln, a in zip(lines, active) if a]
    tree = STRtree(act)
    med = []
    for ln, a in zip(lines, active):
        if a:
            continue
        n = max(2, int(ln.length / SAMPLE_FT) + 1)
        pts = [ln.interpolate(i / (n - 1), normalized=True) for i in range(n)]
        med.append(float(np.median([tree.geometries[tree.nearest(p)].distance(p) for p in pts])))
    return otsu_log(np.array(med), 1.0), np.array(med)


def _arm(line, at_start: bool, read_ft: float) -> float:
    L = line.length
    p0 = line.interpolate(0.0 if at_start else L)
    p1 = line.interpolate(min(read_ft, L) if at_start else max(L - read_ft, 0.0))
    return math.atan2(p1.y - p0.y, p1.x - p0.x)


def build_reference(streets, read_ft: float | None, join_ft: float, split_ft: float) -> dict:
    """Crossings of street centre lines: a node (segment ends within join_ft) with 3+ segment ends.  Today's: active
    ends only.  Retired: a node with a kept inactive end (inactive segments lying on an active street, median
    distance under split_ft, are dropped), all its ends, kept where its count of ends differs from today's.
    Arms (one per segment end, radians, y up) are read read_ft along each segment; none when read_ft is None."""
    from shapely import STRtree
    lines = _lines(streets)
    active = (streets["active"].astype(str).str.lower() == "true").to_numpy()
    tree = STRtree([ln for ln, a in zip(lines, active) if a])
    acts = tree.geometries
    keep = []
    for ln, a in zip(lines, active):
        if a:
            keep.append(True)
            continue
        n = max(2, int(ln.length / SAMPLE_FT) + 1)
        pts = [ln.interpolate(i / (n - 1), normalized=True) for i in range(n)]
        keep.append(float(np.median([acts[tree.nearest(p)].distance(p) for p in pts])) >= split_ft)
    ends, kind, owner = [], [], []
    for i, (ln, a, k) in enumerate(zip(lines, active, keep)):
        if not k or ln.length == 0:
            continue
        for at_start in (True, False):
            ends.append(ln.coords[0][:2] if at_start else ln.coords[-1][:2])
            kind.append(bool(a))
            owner.append((i, at_start))
    ends = np.array(ends)
    parent = list(range(len(ends)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(ends).query_pairs(join_ft):
        parent[root(i)] = root(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(ends)):
        groups.setdefault(root(i), []).append(i)
    xy, arms, status = [], [], []
    for idx in groups.values():
        p = ends[idx].mean(0)
        act_idx = [i for i in idx if kind[i]]
        arm = (lambda ii: np.array([_arm(lines[owner[i][0]], owner[i][1], read_ft) for i in ii])
               if read_ft is not None else np.zeros(len(ii)))
        if len(act_idx) >= 3:
            xy.append(p), arms.append(arm(act_idx)), status.append("today")
        if len(act_idx) < len(idx) and len(idx) >= 3:
            xy.append(p), arms.append(arm(idx)), status.append("retired")
    return {"xy": np.array(xy), "arms": arms, "status": np.array(status),
            "inactive_dropped": int(sum(1 for a, k in zip(active, keep) if not a and not k)),
            "inactive_kept": int(sum(1 for a, k in zip(active, keep) if not a and k)),
            "retired_lines": [ln for ln, a, k in zip(lines, active, keep) if not a and k]}


# ---------------------------------------------------------------- measuring on the training sheets

def _local(T, page_xy: np.ndarray):
    """ft per px and the map angle of the page's +x axis at each page point (finite differences of T)."""
    w0 = T.to_world(page_xy)
    wx = T.to_world(page_xy + [1.0, 0.0])
    wy = T.to_world(page_xy + [0.0, 1.0])
    jx, jy = wx - w0, wy - w0
    det = np.abs(jx[:, 0] * jy[:, 1] - jx[:, 1] * jy[:, 0])
    return np.sqrt(det), jx, jy


FAMILIES = {   # correlation of the paper's bending at distance r over length L (standard variogram families)
    "exponential": lambda r, L: np.exp(-r / L),
    "gaussian": lambda r, L: np.exp(-(r / L) ** 2),
    "matern32": lambda r, L: (1 + math.sqrt(3) * r / L) * np.exp(-math.sqrt(3) * r / L),
}


def fit_variogram(r: np.ndarray, v: np.ndarray, n: np.ndarray) -> dict:
    """The per-axis variance of the misfit between two crossings r apart: v(r) = 2 sigma^2 + 2 tau^2 (1 - c(r/L)):
    sigma the crossing's own precision, tau the size of the paper's bending, L how far it stays alike.  Each family's
    weighted least-squares fit (weights = pairs per bin); the family with the smallest weighted squared error."""
    from scipy.optimize import curve_fit
    best = None
    for name, c in FAMILIES.items():
        f = lambda rr, s2, t2, L: 2 * s2 + 2 * t2 * (1 - c(rr, L))
        try:
            p, _ = curve_fit(f, r, v, p0=[v[0] / 2, (v[-1] - v[0]) / 2 + 1, float(np.median(r))],
                             sigma=1 / np.sqrt(n), bounds=([0, 0, 1], [np.inf, np.inf, 1e6]), maxfev=20000)
        except RuntimeError:
            continue
        sse = float((n * (f(r, *p) - v) ** 2).sum())
        if best is None or sse < best["sse"]:
            best = {"family": name, "sigma_ft": math.sqrt(p[0]), "tau_ft": math.sqrt(p[1]),
                    "corr_len_ft": float(p[2]), "sse": sse}
    return best


def bending_var(fit: dict, r) -> np.ndarray:
    """2 tau^2 (1 - c(r/L)): the per-axis variance the bending adds between two points r apart."""
    return 2 * fit["tau_ft"] ** 2 * (1 - FAMILIES[fit["family"]](np.asarray(r, float), fit["corr_len_ft"]))


def drift_from_pairs(P: np.ndarray, W: np.ndarray, bins: int = 20) -> dict:
    """Pairs of matched crossings: e_ij = (W_j - W_i) - s R (P_j - P_i) under the sheet's best similarity.  Per
    distance bin (quantiles) the per-axis variance = median |e|^2 / (2 ln 2); then `fit_variogram`.  (A straight-line
    growth, 2 sigma^2 + (drift r)^2, was tried first and failed the check against the bins: 5 ft too high at 800 ft.)"""
    s, th, t = geom.similarity(P, W)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    i, j = np.triu_indices(len(P), 1)
    e = (W[j] - W[i]) - s * ((P[j] - P[i]) @ R.T)
    r = np.hypot(*(W[j] - W[i]).T)
    e2 = (e ** 2).sum(1)
    edges = np.quantile(r, np.linspace(0, 1, bins + 1))
    rb, vb, nb = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (r >= lo) & (r < hi)
        if m.sum() >= 20:
            rb.append(np.median(r[m])), vb.append(np.median(e2[m]) / (2 * math.log(2))), nb.append(m.sum())
    rb, vb, nb = map(np.array, (rb, vb, nb))
    fit = fit_variogram(rb, vb, nb.astype(float))
    return {"bending": fit, "bins": [(float(x), float(y), int(k)) for x, y, k in zip(rb, vb, nb)]}


KS = range(2, 21)


def ring_curve(P: np.ndarray, W: np.ndarray, fit: dict, sigma: float, boot: int = 200) -> dict:
    """Leave-one-out: each matched crossing predicted from a similarity fitted to its k nearest other matched
    crossings (on the scan).  Measured: per k the per-axis error variance = median |error|^2 / (2 ln 2), with a
    bootstrap 95% interval over crossings.  Theory: under the measured model (precision sigma, bending `fit`), the
    exact expected per-axis variance of that same prediction for each crossing's own neighbours, averaged."""
    tree = cKDTree(P)
    rng = np.random.default_rng(0)
    c = FAMILIES[fit["family"]]
    tau2, L = fit["tau_ft"] ** 2, fit["corr_len_ft"]
    out = {}
    for k in KS:
        _, nn = tree.query(P, k=k + 1)
        e2, th_var = [], []
        for i in range(len(P)):
            nb = nn[i, 1:]
            s, th, t = geom.similarity(P[nb], W[nb])
            e2.append(((geom.apply(s, th, t, P[i:i + 1])[0] - W[i]) ** 2).sum())
            # theory: e = z_i - G z_N, z = bending + noise (per axis independent), G the similarity's prediction
            q = W[nb]                                      # positions in ft (the scale of the design is irrelevant)
            A = np.zeros((2 * k, 4))
            A[0::2] = np.c_[q[:, 0], -q[:, 1], np.ones(k), np.zeros(k)]
            A[1::2] = np.c_[q[:, 1], q[:, 0], np.zeros(k), np.ones(k)]
            Ai = np.array([[W[i, 0], -W[i, 1], 1, 0], [W[i, 1], W[i, 0], 0, 1]])
            G = Ai @ np.linalg.solve(A.T @ A, A.T)          # 2 x 2k
            pts = np.vstack([W[i:i + 1], q])
            D = np.hypot(*(pts[:, None] - pts[None]).transpose(2, 0, 1))
            C1 = tau2 * c(D, L) + sigma ** 2 * np.eye(k + 1)
            C = np.kron(C1, np.eye(2))                      # [x0, y0, x1, y1, ...]
            M = np.hstack([np.eye(2), -G])                  # e = M z
            th_var.append(np.trace(M @ C @ M.T) / 2)
        e2 = np.array(e2)
        med = float(np.median(e2) / (2 * math.log(2)))
        bs = [np.median(rng.choice(e2, len(e2))) / (2 * math.log(2)) for _ in range(boot)]
        out[k] = {"measured": med, "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                  "theory": float(np.mean(th_var))}
    return out


def measure() -> dict:
    import geopandas as gpd

    import streetgraph
    from sfzmaps.transform import SheetTransform
    OUT.mkdir(parents=True, exist_ok=True)
    streets = gpd.read_parquet(PIPE / "data" / "ref" / "streets.parquet")
    lines = _lines(streets)
    active = (streets["active"].astype(str).str.lower() == "true").to_numpy()
    join_ft = node_join_ft(lines)
    split_ft, split_d = retired_split_ft(lines, active)
    ref0 = build_reference(streets, None, join_ft, split_ft)                 # places only
    rtree = cKDTree(ref0["xy"])
    tmask0 = ref0["status"] == "today"
    each, keep_for_arms = [], []
    for sid in TRAINING:
        series, sheet = sid.split("/")
        T = SheetTransform.from_json(json.loads((TRIAL / sid / "transform.json").read_text()))
        sc = streetgraph.street_crossings(series, sheet)
        page = sc["xy"] * [1, -1]
        W = T.to_world(page)
        hull = ConvexHull(W)
        inside = np.array([np.all(hull.equations[:, :2] @ p + hull.equations[:, 2] <= 0) for p in ref0["xy"][tmask0]])
        rho = inside.sum() / hull.volume                                      # today's crossings per sq ft
        d, j = rtree.query(W)
        sig, extra, resp = fit_distances(d, np.full(len(d), rho))
        m = resp > 0.5
        dr = drift_from_pairs(page[m] * [1, -1], ref0["xy"][j[m]])
        ft_px, jx, jy = _local(T, page)
        read = sc["reach_px"] * ft_px
        each.append({"sheet": sid, "found": int(len(W)), "matched": int(m.sum()), "rho_per_sqft": rho,
                     "sigma_crossing_ft": sig, "extra": extra, **dr,
                     "arm_read_ft_median": float(np.median(read[m]))})
        keep_for_arms.append((sc, T, page, m, j, ft_px, jx, jy, read))
        # the crossing's own precision is the variogram's (from pairs, no placement in it); the EM's sigma, measured
        # against the trial's placement, carries that placement's errors and is kept for the record only
        each[-1]["sigma_vs_trial_placement_ft"] = each[-1].pop("sigma_crossing_ft")
        each[-1]["sigma_crossing_ft"] = dr["bending"]["sigma_ft"]
        each[-1]["ring"] = ring_curve(page[m] * [1, -1], ref0["xy"][j[m]], dr["bending"], dr["bending"]["sigma_ft"])
    arm_read_ft = float(np.median(np.concatenate([x[8][x[3]] for x in keep_for_arms])))
    ref = build_reference(streets, arm_read_ft, join_ft, split_ft)
    assert np.allclose(ref["xy"], ref0["xy"])
    for e, (sc, T, page, m, j, ft_px, jx, jy, _) in zip(each, keep_for_arms):
        diffs, n_t, n_s = [], 0, 0
        for i in np.flatnonzero(m):
            a = np.asarray(sc["arms"][i])
            v = np.stack([np.cos(a), -np.sin(a)], 1)                          # page vectors (y down)
            wv = v[:, :1] * jx[i] + v[:, 1:] * jy[i]
            aw = np.arctan2(wv[:, 1], wv[:, 0])
            diffs += [x for _, _, x in geom.pair_arms(ref["arms"][j[i]], aw)]
            n_t += len(ref["arms"][j[i]])
            n_s += len(aw)
        e["sigma_arm_rad"], e["arm_miss"], e["arm_extra"] = fit_arms(np.array(diffs), n_t, n_s)
    keys = ("sigma_crossing_ft", "sigma_arm_rad", "extra", "arm_miss", "arm_extra")
    out = {k: max(e[k] for e in each) for k in keys}
    # bending: the sheet whose bending adds more misfit at the median pair distance (the worse-distorted map's)
    rmed = float(np.median([b[0] for e in each for b in e["bins"]]))
    worst = max(each, key=lambda e: float(bending_var(e["bending"], rmed)))
    out["bending"] = {**worst["bending"], "from": worst["sheet"]}
    # ring k: each sheet's measured minimum, its theory minimum, and whether theory lies in the measured interval
    rk = {}
    for e in each:
        ring = e["ring"]
        k_meas = min(ring, key=lambda k: ring[k]["measured"])
        k_theo = min(ring, key=lambda k: ring[k]["theory"])
        rk[e["sheet"]] = {"k_measured": k_meas, "k_theory": k_theo,
                          "theory_in_interval_at_k_measured":
                              ring[k_meas]["lo"] <= ring[k_meas]["theory"] <= ring[k_meas]["hi"],
                          "k_theory_within_measured_interval":
                              ring[k_theo]["measured"] <= ring[k_meas]["hi"]}
    out["ring"] = rk
    # ring_k: the theory's minimiser, used when every sheet's measurement cannot tell it from the measured minimum
    # (the measured curves are flat past their knee); otherwise none is chosen and the owner is asked
    ks_theory = [v["k_theory"] for v in rk.values()]
    ok = all(v["k_theory_within_measured_interval"] for v in rk.values())
    out["ring_k"] = int(round(float(np.median(ks_theory)))) if ok else None
    out.update(arm_read_ft=arm_read_ft, node_join_ft=join_ft, retired_split_ft=split_ft, each=each,
               how={"sigma_crossing_ft, extra": "EM: Rayleigh against nearest-neighbour background (fit_distances)",
                    "bending": "variogram of pairs of matched crossings, best of three families (fit_variogram)",
                    "ring": "leave-one-out prediction from k neighbours, measured (bootstrap 95%) and exact theory",
                    "sigma_arm_rad, arm_miss, arm_extra": "EM: folded von Mises against uniform (fit_arms)",
                    "arm_read_ft": "median of where the scan reads its arms, in ft, over matched crossings",
                    "node_join_ft": "Otsu split of segment ends' distance to the nearest other end",
                    "retired_split_ft": "Otsu split of inactive segments' median distance to active streets",
                    "rule": "the larger of the two training sheets' values"})
    (OUT / "allowances.json").write_text(json.dumps(out, indent=1, default=float))
    with open(OUT / "reference.pkl", "wb") as f:
        pickle.dump(ref, f)
    np.save(OUT / "retired_distances.npy", split_d)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        r = measure()
        print(json.dumps({k: v for k, v in r.items() if k not in ("each", "how")}, indent=1))
        for e in r["each"]:
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in e.items() if k not in ("bins", "ring")})
            for k, v in e["ring"].items():
                print(f"   k {k:2d}: measured {math.sqrt(v['measured']):5.2f} ft "
                      f"[{math.sqrt(v['lo']):5.2f}, {math.sqrt(v['hi']):5.2f}]  theory {math.sqrt(v['theory']):5.2f} ft")
