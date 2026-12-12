"""End-to-end sheet joiner: loads a series, runs Steps 1-5, writes outputs, and renders preview mosaics."""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from sfzmaps import config
from sfzmaps.place import crossings, fingerprint, placeref, rough
from sfzmaps.place import inputs as place_inputs
from sfzmaps.place.similarity import Similarity
from sfzmaps.place.streets import series_sheets

from . import anchor, match, solve

STREET_PX = 3                        # Working grid resolution: ~3 working px per street width
MAX_SIDE = 7999                      # Preview image size cap (px)
POOL = min(os.cpu_count() or 4, 8)   # Worker threads (cv2/scipy/PIL release the GIL)
ROUNDS = 3                           # Crossing match-and-solve refinement rounds
MIN_MATCHES = 3                      # Minimum crossing pairs for a 2-D similarity

Image.MAX_IMAGE_PIXELS = None
Image.preinit()


class Stop(SystemExit):
    """Clean pipeline stop naming the missing input or failed precondition."""


# ---------------------------------------------------------------- inputs & geometry helpers

def nat(s: str):
    """Natural sort key (`sheet_2` before `sheet_10`)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def neighbour_edges(series: str, sheets: list[str]) -> list[tuple[str, str, str, str]]:
    """Read unordered neighbour pairs `[(a, b, side_a, side_b)]` from `inputs/sheet_neighbours.csv`."""
    rows: dict[tuple[str, str], str] = {}
    with open(config.INPUTS_DIR / "sheet_neighbours.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["series"] != series:
                continue
            for x in (r["sheet"], r["neighbour"]):
                if x not in sheets:
                    raise Stop(f"{series}: inputs/sheet_neighbours.csv names unknown sheet {x!r}")
            key = (r["sheet"], r["neighbour"])
            if key in rows and rows[key] != r["side"]:
                raise Stop(f"{series}: conflicting sides for {key}: {rows[key]} vs {r['side']}")
            rows[key] = r["side"]
    if not rows:
        raise Stop(f"{series}: no rows in inputs/sheet_neighbours.csv")
    couples = sorted({tuple(sorted(k, key=nat)) for k in rows}, key=lambda c: (nat(c[0]), nat(c[1])))
    return [(a, b, rows.get((a, b)) or match.OPP[rows[(b, a)]], rows.get((b, a)) or match.OPP[rows[(a, b)]])
            for a, b in couples]


def labels(series: str, sheets: list[str]) -> dict[str, str]:
    """Short printed sheet label (e.g. `4`, `5a`) from `inputs/page_kinds.csv`, falling back to page id suffix."""
    dist = {}
    with open(config.INPUTS_DIR / "page_kinds.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["series"] == series:
                dist[r["sheet"]] = r.get("district") or ""
    out = {}
    for s in sheets:
        m = re.search(r"(?:_sheet_|^section_)([0-9]+[a-z]?)(?:_|$)", dist.get(s, ""))
        out[s] = m.group(1) if m else (s.rsplit("-", 1)[-1] if "-" in s else s[-4:])
    return out


def quarter(sid: str) -> int:
    """Counter-clockwise quarter turns (`np.rot90`) that orient a scan north-up."""
    return int(round(rough.way_up(sid) / (math.pi / 2)))


def north_up(arr: np.ndarray, k: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(arr, k)) if k else arr


def points_north_up(xy: np.ndarray, shape: tuple[int, int], k: int) -> np.ndarray:
    """Rotate `(x, y)` points on an `(h, w)` page to match `north_up(arr, k)`."""
    h, w = shape
    x, y = np.asarray(xy, float).reshape(-1, 2).T
    k %= 4
    if k == 1:
        x, y = y, w - 1 - x
    elif k == 2:
        x, y = w - 1 - x, h - 1 - y
    elif k == 3:
        x, y = h - 1 - y, x
    return np.stack([x, y], 1)


def frame_angle(series: str, s: str) -> float:
    """Frame cut tilt in `[-45, 45)` degrees clockwise from `outline.json`."""
    shape = json.loads((config.DATA_DIR / "frame" / series / s / "outline.json").read_text()).get("shape") or {}
    frame = shape.get("frame") or {}
    phi = frame["angle"] if "angle" in frame else frame.get("phi", 0.0)
    return (phi + 45.0) % 90.0 - 45.0


def load_series_data(series: str, sheets: list[str], ex=None) -> dict:
    """Load north-up `(keep, xy, skeleton, width_med, width_px, k)` once per sheet."""
    def _one(s):
        k = quarter(f"{series}/{s}")
        keep = north_up(place_inputs.frame_cut(series, s), k)
        c = crossings.load(config.DATA_DIR / "streets" / series / f"{s}.npz")
        return s, (keep, points_north_up(c.xy, c.skeleton.shape, k), north_up(c.skeleton, k),
                   float(np.median(c.width_px)) if len(c.width_px) else 1.0, c.width_px, k)

    return dict(ex.map(_one, sheets) if ex is not None else (_one(s) for s in sheets))


def working_scales(sheets: list[str], sheet_data: dict):
    """Per-sheet working pixel sizes `(d_base, ds, med_width)`. Gives a mixed-DPI sheet its own `d_s`."""
    hs = {s: sheet_data[s][0].shape[0] for s in sheets}
    w = {s: sheet_data[s][4] for s in sheets}
    h_med = float(np.median(list(hs.values())))
    ws_med = {s: float(np.median(w[s])) for s in sheets if len(w[s])}
    w_med = float(np.median(list(ws_med.values()))) if ws_med else 0.0
    # Split off a sheet only when BOTH height and street width diverge >20% (genuine DPI difference, not wider margins)
    base_set = {
        s for s in sheets
        if (h_med > 0 and abs(hs[s] / h_med - 1.0) <= 0.2)
        or (s in ws_med and w_med > 0 and abs(ws_med[s] / w_med - 1.0) <= 0.2)
    } or set(sheets)
    base_ws = [w[s] for s in sheets if s in base_set and len(w[s])] or [w[s] for s in sheets if len(w[s])]
    med = float(np.median(np.concatenate(base_ws)))
    d_base = max(1, int(round(med / STREET_PX)))
    ds = {s: d_base if s in base_set else max(1, int(round(d_base * hs[s] / h_med))) for s in sheets}
    return d_base, ds, med


def groups(sheets: list[str], edges) -> list[list[str]]:
    """Connected components of sheets with >= 1 edge, each in `nat` order (largest first)."""
    adj: dict[str, set[str]] = {}
    for e in edges:
        adj.setdefault(e[0], set()).add(e[1])
        adj.setdefault(e[1], set()).add(e[0])
    seen, out = set(), []
    for s in sorted(sheets, key=nat):
        if s in seen or not adj.get(s):
            continue
        comp, q = [], deque([s])
        seen.add(s)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in sorted(adj[u], key=nat):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        out.append(sorted(comp, key=nat))
    return sorted(out, key=lambda g: (-len(g), nat(g[0])))


def page_matrix(sim, d_root: int, d_s: int | None = None) -> np.ndarray:
    """Convert a working-grid similarity into a 3x3 page-px similarity (`sheet -> root`)."""
    d_s = d_root if d_s is None else d_s
    W2P_r = np.array([[d_root, 0, (d_root - 1) / 2], [0, d_root, (d_root - 1) / 2], [0, 0, 1]], float)
    W2P_s = np.array([[d_s, 0, (d_s - 1) / 2], [0, d_s, (d_s - 1) / 2], [0, 0, 1]], float)
    return W2P_r @ match.sim_matrix(sim) @ np.linalg.inv(W2P_s)


# ---------------------------------------------------------------- core pipeline

def _join_group(g: list[str], P: dict, sheet_data: dict, ex, T: dict) -> dict:
    """Run Step 4 (translation mixture) and Step 5 (full-res crossing refinement) for one connected group."""
    ds, results = P["ds"], P["results"]
    d_root = ds[g[0]]
    g_set = set(g)
    ge = [e for e in P["edges"] if e[0] in g_set and e[1] in g_set and (e[0], e[1]) in results]
    eds = [(e[0], e[1]) for e in ge]
    r0, th0 = P["rs"][g[0]]
    rs_g = {s: (P["rs"][s][0] / r0, ((P["rs"][s][1] - th0 + math.pi) % (2.0 * math.pi)) - math.pi) for s in g}
    rs_g[g[0]] = (1.0, 0.0)

    # Step 4: coarse translation mixture solve
    t0 = time.perf_counter()
    world, w_mix, sigma_mix, rounds, cur_sim, clog = solve.solve_mixture(g, eds, results, rs_g, d_root, peak_r=STREET_PX)
    T["mixture solve"] = T.get("mixture solve", 0.0) + time.perf_counter() - t0
    for line in clog:
        print(line, flush=True)

    # Step 5: ROUNDS rounds of full-res crossing matching & held similarity refinement
    t0 = time.perf_counter()
    M = {s: page_matrix(world[s], d_root, ds[s]) for s in g}
    hold_page = {s: (d_root / ds[s] * rs_g[s][0], rs_g[s][1]) for s in g}
    sig_c, stats_last, s_size_g, skipped = {}, {}, P["s_size"], None

    def _match_one(pair):
        a, b = pair
        Mab = np.linalg.inv(M[a]) @ M[b]
        try:
            got = match.match_crossings(P["pics"][a][0], ds[a], sheet_data[a][0], sheet_data[a][1],
                                        sheet_data[b][0], sheet_data[b][1], Mab)
        except Exception as err:  # noqa: BLE001
            return pair, f"{type(err).__name__}: {err}", Mab
        return pair, got, Mab

    for rnd in range(ROUNDS + 1):
        corr, radii, stats_last = {}, {}, {}
        for e, got, Mab in ex.map(_match_one, eds):
            if isinstance(got, str) or got[2] is None:
                stats_last[e] = {"n": 0, "R": None}
                continue
            pa, pb, R = got
            if len(pa):
                d_ep = np.hypot(*(pa - (pb @ Mab[:2, :2].T + Mab[:2, 2])).T)
                stats_last[e] = {"n": len(pa), "R": R, "med": float(np.median(d_ep)), "p90": float(np.percentile(d_ep, 90))}
            else:
                stats_last[e] = {"n": 0, "R": R}
            if not (rnd == 0 and w_mix.get(e, 1.0) < 0.5) and len(pa) >= MIN_MATCHES:
                corr[e], radii[e] = (pa, pb), R
        if corr:
            sig_c[rnd] = math.sqrt(match.crossing_sigma2(corr, M))
            if rnd == 0:
                dls = []
                for e, (pa, pb) in corr.items():
                    r_m, r_h = anchor.fit_similarity(pb, pa)[0], hold_page[e[1]][0] / hold_page[e[0]][0]
                    if r_m > 0 and r_h > 0:
                        dls.append(abs(math.log(r_m / r_h)))
                if dls:
                    s_size_g = max(1.4826 * float(np.median(dls)), fingerprint.D_RHO)
        if rnd == ROUNDS:
            break
        # Check connectivity before running the global crossing solve
        adj_c = {s: set() for s in g}
        for a, b in corr:
            adj_c[a].add(b)
            adj_c[b].add(a)
        seen, stack = {g[0]}, [g[0]]
        while stack:
            u = stack.pop()
            for v in adj_c[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        if len(seen) < len(g):
            skipped = "disconnected crossing graph"
            break
        try:
            M = solve.solve_held(g, corr, g[0], M, hold_page, P["s_rot"], s_size_g, sig_c[rnd] ** 2, radii=radii)
        except Exception as err:  # noqa: BLE001
            skipped = f"{type(err).__name__}: {err}"
            break
    T["year solve"] = T.get("year solve", 0.0) + time.perf_counter() - t0
    print(f"  crossing fit sigma_c (px): " + ", ".join(f"r{k}={v:.2f}" for k, v in sig_c.items())
          + (f" (skipped: {skipped})" if skipped else ""), flush=True)
    return {"sheets": g, "edges": ge, "M": M, "sigma_c": sig_c, "s_size": s_size_g, "stats": stats_last,
            "mixture": {"w": w_mix, "sigma": sigma_mix, "rounds": rounds, "sim": cur_sim}, "skipped": skipped}


def join_series(series: str, out: Path | None = None) -> dict:
    """Join a series' sheets into one citywide frame and write outputs to `out` (default `data/place/join/<series>`)."""
    dest = Path(out) if out is not None else (config.DATA_DIR / "place" / "join" / series)
    dest.mkdir(parents=True, exist_ok=True)
    T, t_all = {}, time.perf_counter()

    sheets = series_sheets(series)
    edges = neighbour_edges(series, sheets)
    lab = labels(series, sheets)
    in_table = {x for e in edges for x in e[:2]}
    not_joined = {s: "no neighbour in the table" for s in sheets if s not in in_table}
    joined = sorted([s for s in sheets if s in in_table], key=nat)

    with ThreadPoolExecutor(POOL) as ex:
        # Step 0: load sheets once and build working-resolution street pictures
        t0 = time.perf_counter()
        sheet_data = load_series_data(series, joined, ex)
        d, ds, med = working_scales(joined, sheet_data)
        phi = {s: frame_angle(series, s) for s in joined}

        def _work_pic(s):
            keep, _, skel, width, _, k = sheet_data[s]
            if skel.shape != keep.shape:
                raise ValueError(f"{series}/{s}: skeleton {skel.shape} and frame cut {keep.shape} differ")
            dist = cv2.distanceTransform((~skel).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
            pic, m = match.block_mean((dist <= width / 2).astype(np.uint8) * 255, keep, ds[s])
            return s, (pic, m, k)

        pics = dict(ex.map(_work_pic, joined))
        T["street pictures"] = time.perf_counter() - t0
        frontier_pics = dict(ex.map(lambda s: (s, match.frontier_pics(pics[s][0], pics[s][1], STREET_PX)), joined))

        # Step 1: pairwise rotation spectra + global rotation EM
        t0 = time.perf_counter()
        def _turn(e):
            a, b, sa, sb = e
            th, info = match.sheet_turn(pics[a][0], pics[a][1], phi[a], pics[b][0], pics[b][1], phi[b], sa, sb)
            C = info.pop("C", None)
            if C is not None:
                info["curve"] = np.asarray(C[0], dtype=np.float32)
            return (a, b), (th, info)

        meas = dict(ex.map(_turn, edges))
        rs, s_rots = {}, []
        for g in groups(joined, edges):
            got, sr_g, _, notes = solve.solve_turns(
                g, {e: (meas[e][0], meas[e][1]["height"], meas[e][1].get("curve")) for e in meas if e[0] in g}, lab,
            )
            rs.update(got)
            s_rots.append(sr_g)
            for n in notes:
                print("  " + n, flush=True)
        s_rot = float(np.median(s_rots)) if s_rots else math.radians(fingerprint.D_THETA)
        T["rotations"] = time.perf_counter() - t0

        # Step 2: coarse global prior against today.npz
        t0 = time.perf_counter()
        city_idx = anchor.load_city_index()
        if city_idx is None:
            raise Stop(f"{series}: missing modern street reference (data/placeref/today.npz)")
        pre = {s: (sheet_data[s][1], sheet_data[s][0].shape) for s in joined}
        anchors = anchor.anchor_series(groups(joined, edges), edges, pre, d, ds, med, rs_rot=rs, index=city_idx)
        T["today prior"] = time.perf_counter() - t0
        pair_priors = {}
        if anchors:
            print(f"today.npz prior: {len(anchors)}/{len(joined)} sheets "
                  f"(median {float(np.median([a.med_ft for a in anchors.values()])):.1f} ft, {T['today prior']:.1f}s)", flush=True)
            rs_rot = dict(rs)
            for g in groups(joined, edges):
                rs.update(anchor.anchor_rs(g, anchors, rs_rot, d, ds, s_rot=s_rot, d_block=city_idx.d_block))
            for a, b, _, _ in edges:
                pr = anchor.pair_prior(anchors, a, b, ds[a], ds[b], th_ba=rs[b][1] - rs[a][1],
                                       r_ba=rs[b][0] / rs[a][0], d_block=city_idx.d_block, peak_r=STREET_PX)
                if pr is not None:
                    pair_priors[(a, b)] = pr

        # Step 3: pairwise match maps + contradiction pruning + evidence selection
        t0 = time.perf_counter()
        def _run_maps(ev):
            def _one(e):
                a, b, sa, sb = e
                pa, pb = (frontier_pics[a][sa], frontier_pics[b][sb]) if ev == "frontier" else (pics[a][0], pics[b][0])
                res = match.pair_at(pa, pics[a][1], pb, pics[b][1], sa, STREET_PX,
                                    rs[b][1] - rs[a][1], rs[b][0] / rs[a][0], phi[a], ev=ev, keep_map=True)
                res.update(ev=ev, score_scale=1.0)
                return (a, b), res

            res_ev, fail_ev = {}, {}
            for k_e, res in ex.map(_one, edges):
                if res["peaks"]:
                    res_ev[k_e] = res
                else:
                    fail_ev[k_e] = "no positive spot on match map"
            return res_ev, fail_ev

        res_l, fail_l = _run_maps("lines")
        res_f, fail_f = _run_maps("frontier")
        if pair_priors:
            pair_priors = solve.prune_contradicted_priors(res_l, pair_priors, anchors, lab, peak_r=STREET_PX)
        evidence, results, failed = solve.select_anchored_evidence(res_l, fail_l, res_f, fail_f, pair_priors, peak_r=STREET_PX)
        for r in results.values():
            if r.get("map") is not None:
                r["map"].pop("agree", None)
        T["pairs"] = time.perf_counter() - t0

        # Steps 4 & 5: per-group global solve
        gs = groups(joined, [e for e in edges if (e[0], e[1]) in results])
        if not gs:
            raise Stop(f"{series}: no pair produced a match; nothing joined")
        in_group = {s for g in gs for s in g}
        for s in joined:
            if s not in in_group:
                not_joined[s] = "every pair failed"
        P = {"edges": edges, "ds": ds, "pics": pics, "results": results,
             "rs": rs, "s_rot": s_rot, "s_size": fingerprint.D_RHO}
        G = [_join_group(g, P, sheet_data, ex, T) for g in gs]
        M = {s: m for r in G for s, m in r["M"].items()}

        # Step 6: place each joined group once onto today.npz (today's + retired crossings) -> EPSG:2227 ft
        t0 = time.perf_counter()
        cr_by = {s: sheet_data[s][1] for s in joined}
        keep_by = {s: sheet_data[s][0] for s in joined}
        k_by = {s: sheet_data[s][5] for s in joined}
        W, W_groups = {}, []
        for grp in G:
            wg = anchor.place_group(grp["sheets"], grp["M"], cr_by, keep_by, k_by, anchors, city_idx)
            grp["world"] = wg
            W.update(wg["world"])
            W_groups.append(wg)
            print(f"  world placement ({len(grp['sheets'])} sheets): median {wg['med_ft']:.1f} ft, "
                  f"p90 {wg['p90_ft']:.1f} ft, inliers {wg['n_in']}/{wg['n_total']} ({wg['hit_in']:.0%})", flush=True)
        T["world placement"] = time.perf_counter() - t0
        T["total before pictures"] = time.perf_counter() - t_all

        # Outputs & preview mosaics
        S = {
            "series": series, "M": M, "world": W, "groups": G, "not_joined": not_joined, "failed_pairs": failed,
            "labels": lab, "edges": edges, "d": d, "ds": ds, "median_width": med, "phi": phi,
            "way_up_quarters": {s: pics[s][2] for s in joined},
            "pair_results": {e: {k: v for k, v in r.items() if k != "map"} for e, r in results.items()},
            "T": T, "evidence": evidence,
        }
        _write_reports(dest, P, S)
        t0 = time.perf_counter()
        render_previews(series, dest, P, gs, M, lab, sheet_data, ex, world=W, world_groups=W_groups)
        T["pictures"] = time.perf_counter() - t0
    T["total"] = time.perf_counter() - t_all
    print(f"{series}: done in {T['total']:.1f}s (core {T['total before pictures']:.1f}s)", flush=True)
    return S


# ---------------------------------------------------------------- outputs & preview renders

def load_placement(series: str, out: Path | None = None) -> dict[str, Similarity]:
    """Load `{sheet: Similarity}` (original scan px -> EPSG:2227 ft) written by `join_series`."""
    dest = Path(out) if out is not None else (config.DATA_DIR / "place" / "join" / series)
    doc = json.loads((dest / f"placement-{series}.json").read_text())
    return {
        s: Similarity(d["ft_per_px"], math.radians(d["rotation_deg"]), np.asarray(d["shift_ft"], float))
        for s, d in doc["sheets"].items()
    }


def _write_reports(out: Path, P: dict, S: dict) -> None:
    series, lab, rs = S["series"], S["labels"], P["rs"]
    gi = {s: i + 1 for i, g in enumerate(S["groups"]) for s in g["sheets"]}
    world = S.get("world") or {}
    per_sheet_w = {s: info for g in S["groups"] for s, info in (g.get("world") or {}).get("per_sheet", {}).items()}
    with open(out / "solve.pkl", "wb") as f:
        pickle.dump(S, f)
    if world:
        doc = {
            "series": series,
            "evidence": S["evidence"],
            "groups": [
                {
                    "group": i + 1, "sheets": g["sheets"],
                    "med_ft": round(g["world"]["med_ft"], 2), "p90_ft": round(g["world"]["p90_ft"], 2),
                    "hit_in": round(g["world"]["hit_in"], 4), "n_in": g["world"]["n_in"],
                    "n_total": g["world"]["n_total"], "llr": round(g["world"]["llr"], 1),
                }
                for i, g in enumerate(S["groups"]) if g.get("world")
            ],
            "sheets": {
                s: {
                    **world[s].as_dict(),
                    "group": gi[s],
                    "med_ft": round(per_sheet_w[s]["med_ft"], 2) if s in per_sheet_w and math.isfinite(per_sheet_w[s]["med_ft"]) else None,
                }
                for s in sorted(world, key=nat)
            },
        }
        (out / f"placement-{series}.json").write_text(json.dumps(doc, sort_keys=True, indent=2) + "\n")
    with open(out / f"sheets-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sheet", "page", "group", "status", "way_up_quarters", "rotation_deg_ccw", "size",
                     "x_page_px", "y_page_px", "ft_per_px", "world_rot_deg", "world_med_ft"])
        for s in sorted(lab, key=nat):
            if s in S["not_joined"]:
                wr.writerow([lab[s], s, "", f"not joined: {S['not_joined'][s]}", "", "", "", "", "", "", "", ""])
                continue
            sx, th, (x, y) = match.matrix_sim(S["M"][s])
            ws = world.get(s)
            wm = per_sheet_w.get(s, {}).get("med_ft")
            wr.writerow([
                lab[s], s, gi[s], "joined", S["way_up_quarters"][s], f"{-math.degrees(th):+.4f}", f"{sx:.5f}",
                f"{x:.1f}", f"{y:.1f}",
                f"{ws.scale_ft_per_px:.5f}" if ws else "",
                f"{math.degrees(ws.rotation_rad):+.4f}" if ws else "",
                f"{wm:.1f}" if (wm is not None and math.isfinite(wm)) else "",
            ])
    with open(out / f"pairs-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "pair", "sides", "status", "solved_rot_deg", "solved_size", "matched_crossings", "med_px", "p90_px"])
        for a, b, sa, sb in S["edges"]:
            e = (a, b)
            st_deg, sr = -math.degrees(rs[b][1] - rs[a][1]), rs[b][0] / rs[a][0]
            if e in S["failed_pairs"]:
                wr.writerow(["", f"{lab[a]}-{lab[b]}", f"{sa}/{sb}", S["failed_pairs"][e], f"{st_deg:+.3f}", f"{sr:.4f}", "", "", ""])
                continue
            G = S["groups"][gi[a] - 1]
            s1 = G["stats"].get(e, {})
            wr.writerow([gi[a], f"{lab[a]}-{lab[b]}", f"{sa}/{sb}", "used", f"{st_deg:+.3f}", f"{sr:.4f}",
                         s1.get("n", 0), f"{s1.get('med', float('nan')):.1f}", f"{s1.get('p90', float('nan')):.1f}"])


def _label(img, text: str, xy, scale: float, colour, thick: int):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    org = (int(xy[0] - tw / 2), int(xy[1] + th / 2))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick * 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def render_previews(series: str, out: Path, P: dict, gs, M: dict, lab: dict, sheet_data: dict, ex,
                    world: dict[str, Similarity] | None = None, world_groups: list[dict] | None = None) -> None:
    """Render `mosaic-<series>.jpg`, `seams-<series>.jpg`, and (when placed) `world-<series>.jpg`."""
    sheets = [s for g in gs for s in g]
    edges = [e for e in P["edges"] if (e[0], e[1]) in P["results"] and e[0] in M and e[1] in M]

    def _outline(s):
        keep = sheet_data[s][0]
        poly = rough.kept_outline(keep)
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        return s, keep.shape, np.asarray(poly.exterior.coords), np.asarray(poly.centroid.coords[0])

    shapes, outlines, centres = {}, {}, {}
    for s, shp, outl, cen in ex.map(_outline, sheets):
        shapes[s], outlines[s], centres[s] = shp, outl, cen

    boxes = [(c.min(0), c.max(0)) for g in gs
             for c in [np.vstack([(M[s][:2, :2] @ outlines[s].T).T + M[s][:2, 2] for s in g])]]
    hmax = max(hi[1] - lo[1] for lo, hi in boxes)
    gap = 0.1 * hmax if len(gs) > 1 else 0.0
    L, x = {}, 0.0
    for g, (lo, hi) in zip(gs, boxes):
        Tg = np.array([[1, 0, x - lo[0]], [0, 1, -lo[1]], [0, 0, 1]], float)
        for s in g:
            L[s] = Tg @ M[s]
        x += hi[0] - lo[0] + gap
    ext = np.array([x - gap, hmax])
    f = max(ext.max() / (MAX_SIDE - 2), 1.0)
    W, H = int(math.ceil(ext[0] / f)) + 1, int(math.ceil(ext[1] / f)) + 1
    D = np.array([[1 / f, 0, 0], [0, 1 / f, 0], [0, 0, 1]])

    # Tight destination ROI per sheet on the (H, W) canvas
    rois = {}
    for s in sheets:
        hs, ws = shapes[s]
        proj = (D @ L[s] @ np.array([[0, ws, 0, ws], [0, 0, hs, hs], [1, 1, 1, 1]], float))[:2].T
        x0, y0 = max(0, int(math.floor(proj[:, 0].min())) - 1), max(0, int(math.floor(proj[:, 1].min())) - 1)
        x1, y1 = min(W, int(math.ceil(proj[:, 0].max())) + 2), min(H, int(math.ceil(proj[:, 1].max())) + 2)
        rois[s] = (x0, y0, max(x1 - x0, 1), max(y1 - y0, 1))

    def _s2p(shp, sz):
        kx, ky = shp[1] / sz[0], shp[0] / sz[1]
        return np.array([[kx, 0, (kx - 1) / 2], [0, ky, (ky - 1) / 2], [0, 0, 1]])

    # 1. Blended scan mosaic
    def _warp_scan(s):
        x0, y0, rw, rh = rois[s]
        with Image.open(config.WORK_DIR / series / s / "page.png") as im:
            page = north_up(np.asarray(im.convert("L")), P["pics"][s][2])
        sz = (max(1, int(round(page.shape[1] / f))), max(1, int(round(page.shape[0] / f))))
        small = cv2.resize(page, sz, interpolation=cv2.INTER_AREA)
        ksmall = cv2.resize(sheet_data[s][0].astype(np.float32), sz, interpolation=cv2.INTER_AREA)
        T_roi = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
        A = (T_roi @ D @ L[s] @ _s2p(shapes[s], sz))[:2]
        return (x0, y0, rw, rh,
                cv2.warpAffine(small, A, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0),
                cv2.warpAffine(ksmall, A, (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0) > 0.5)

    acc, cnt = np.zeros((H, W), np.uint32), np.zeros((H, W), np.uint8)
    for x0, y0, rw, rh, g_img, kk in ex.map(_warp_scan, sheets):
        acc[y0:y0 + rh, x0:x0 + rw][kk] += g_img[kk]
        cnt[y0:y0 + rh, x0:x0 + rw][kk] += 1
    rgb = np.repeat(np.where(cnt > 0, acc // np.maximum(cnt, 1), 30).astype(np.uint8)[:, :, None], 3, 2)
    del acc, cnt
    hsv = np.zeros((1, len(sheets), 3), np.uint8)
    hsv[0, :, 0], hsv[0, :, 1], hsv[0, :, 2] = (np.arange(len(sheets)) * 180 // len(sheets)).astype(np.uint8), 255, 255
    cols = [tuple(int(v) for v in c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0]]
    thick = max(4, int(round(max(W, H) / 900)))
    for i, s in enumerate(sheets):
        q = (D @ L[s] @ np.vstack([outlines[s].T, np.ones(len(outlines[s]))]))[:2].T
        cv2.polylines(rgb, [np.round(q).astype(np.int32)], True, cols[i], thick, cv2.LINE_AA)
        _label(rgb, lab[s], (D @ L[s] @ np.append(centres[s], 1))[:2], max(W, H) / 700, cols[i], max(3, thick))
    Image.fromarray(rgb).save(out / f"mosaic-{series}.jpg", quality=88)
    del rgb

    # 2. Two-colour street seam overlay (green vs magenta; white = aligned overlap)
    adj: dict[str, set[str]] = {}
    for a, b, _, _ in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    col = {}
    for g in gs:
        col[g[0]] = 0
        q = deque([g[0]])
        while q:
            u = q.popleft()
            for v in sorted(adj.get(u, ()), key=nat):
                if v not in col:
                    col[v] = 1 - col[u]
                    q.append(v)

    def _warp_street(s):
        x0, y0, rw, rh = rois[s]
        skel, width = sheet_data[s][2], sheet_data[s][3]
        sz = (max(1, int(round(skel.shape[1] / f))), max(1, int(round(skel.shape[0] / f))))
        sk_s = cv2.resize(skel.astype(np.uint8) * 255, sz, interpolation=cv2.INTER_AREA)
        rad = max(1, int(round(width / (2.0 * f))))
        small = cv2.dilate((sk_s > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
        T_roi = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
        return s, x0, y0, rw, rh, cv2.warpAffine(small, (T_roi @ D @ L[s] @ _s2p(shapes[s], sz))[:2], (rw, rh),
                                                 flags=cv2.INTER_LINEAR, borderValue=0)

    img = np.zeros((H, W, 3), np.uint8)
    for s, x0, y0, rw, rh, g_img in ex.map(_warp_street, sheets):
        for c in ((1,) if col[s] == 0 else (0, 2)):
            sl = img[y0:y0 + rh, x0:x0 + rw, c]
            np.maximum(sl, g_img, out=sl)
    ds = P["ds"]
    Pm = np.array([[0, 1], [1, 0]])
    for a, b, _, _ in edges:
        ma, mb, da, db = P["pics"][a][1], P["pics"][b][1], ds[a], ds[b]
        W2P_a = np.array([[da, 0, (da - 1) / 2], [0, da, (da - 1) / 2], [0, 0, 1]], float)
        W2P_b = np.array([[db, 0, (db - 1) / 2], [0, db, (db - 1) / 2], [0, 0, 1]], float)
        inv = np.linalg.inv(np.linalg.inv(W2P_a) @ (np.linalg.inv(M[a]) @ M[b]) @ W2P_b)
        mb_on_a = ndimage.affine_transform(np.asarray(mb, np.float64), Pm @ inv[:2, :2] @ Pm,
                                           offset=Pm @ inv[:2, 2], output_shape=ma.shape, order=1, cval=0.0)
        ov = (ma > 0.5) & (mb_on_a > 0.5)
        if ov.any():
            c = match.centroid(ov.astype(float))
            _label(img, f"{lab[a]}-{lab[b]}", (D @ L[a] @ np.array([da * c[0] + (da - 1) / 2, da * c[1] + (da - 1) / 2, 1]))[:2],
                   max(W, H) / 1400, (255, 255, 0), max(2, thick // 2))
    for s in sheets:
        _label(img, lab[s], (D @ L[s] @ np.append(centres[s], 1))[:2], max(W, H) / 900, (255, 255, 255), max(3, thick))
    Image.fromarray(img).save(out / f"seams-{series}.jpg", quality=88)

    # 3. World street overlay (today.npz streets in cyan, joined historic streets in magenta; white = aligned)
    if world and (config.DATA_DIR / "placeref" / placeref.TODAY).is_file():
        city = placeref.load_city(config.DATA_DIR / "placeref")
        per_s = {s: info for wg in (world_groups or []) for s, info in wg.get("per_sheet", {}).items()}
        bounds_pts = []
        w_outlines, w_centres = {}, {}
        for s in sheets:
            if s not in world:
                continue
            k = sheet_data[s][5]
            h_nu, w_nu = shapes[s]
            orig_shp = (w_nu, h_nu) if (k % 2) else (h_nu, w_nu)
            inv_u = np.linalg.inv(anchor.north_up_matrix(orig_shp, k))
            out_scan = (inv_u[:2, :2] @ outlines[s].T).T + inv_u[:2, 2]
            cen_scan = inv_u[:2, :2] @ centres[s] + inv_u[:2, 2]
            w_out = world[s].to_world(out_scan)
            w_outlines[s] = w_out
            w_centres[s] = world[s].to_world(cen_scan)[0]
            bounds_pts.append(w_out)
        if bounds_pts:
            all_w = np.vstack(bounds_pts)
            x0_ft, y0_ft = all_w.min(0)
            x1_ft, y1_ft = all_w.max(0)
            pad_ft = 0.02 * max(x1_ft - x0_ft, y1_ft - y0_ft, 1.0)
            x0_ft, y0_ft, x1_ft, y1_ft = x0_ft - pad_ft, y0_ft - pad_ft, x1_ft + pad_ft, y1_ft + pad_ft
            ft_px = max((x1_ft - x0_ft) / 3600.0, (y1_ft - y0_ft) / 3600.0, 1.0)
            Ww = int(math.ceil((x1_ft - x0_ft) / ft_px)) + 1
            Hw = int(math.ceil((y1_ft - y0_ft) / ft_px)) + 1
            wimg = np.zeros((Hw, Ww, 3), np.uint8)

            def _ft_to_px(xy_ft: np.ndarray) -> np.ndarray:
                return np.column_stack([(xy_ft[:, 0] - x0_ft) / ft_px, (y1_ft - xy_ft[:, 1]) / ft_px])

            # Draw today's active street lines in cyan
            for ln in city.lines:
                if len(ln) < 2:
                    continue
                if ln[:, 0].max() < x0_ft or ln[:, 0].min() > x1_ft or ln[:, 1].max() < y0_ft or ln[:, 1].min() > y1_ft:
                    continue
                pts_i = np.round(_ft_to_px(ln)).astype(np.int32)
                cv2.polylines(wimg, [pts_i], False, (0, 200, 200), 1, cv2.LINE_AA)

            # Warp each placed sheet's north-up street skeleton onto the EPSG:2227 canvas in magenta
            def _warp_world_street(s):
                skel, width, k = sheet_data[s][2], sheet_data[s][3], sheet_data[s][5]
                h_nu, w_nu = shapes[s]
                orig_shp = (w_nu, h_nu) if (k % 2) else (h_nu, w_nu)
                inv_u = np.linalg.inv(anchor.north_up_matrix(orig_shp, k))
                M_ft_up = np.eye(3, dtype=np.float64)
                M_ft_up[:2, :2], M_ft_up[:2, 2] = world[s].matrix(), world[s].shift_ft
                M_px = np.array([[1.0 / ft_px, 0.0, -x0_ft / ft_px], [0.0, -1.0 / ft_px, y1_ft / ft_px], [0.0, 0.0, 1.0]])
                M_nu_to_wpx = M_px @ M_ft_up @ inv_u
                f_s = max(ft_px / max(world[s].scale_ft_per_px, 1e-6), 1.0)
                sz = (max(1, int(round(w_nu / f_s))), max(1, int(round(h_nu / f_s))))
                sk_s = cv2.resize(skel.astype(np.uint8) * 255, sz, interpolation=cv2.INTER_AREA)
                rad = max(1, int(round(width / (2.0 * f_s))))
                small = cv2.dilate((sk_s > 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
                A_full = M_nu_to_wpx @ _s2p(shapes[s], sz)
                proj = (A_full @ np.array([[0, sz[0], 0, sz[0]], [0, 0, sz[1], sz[1]], [1, 1, 1, 1]], float))[:2].T
                rx0, ry0 = max(0, int(math.floor(proj[:, 0].min())) - 1), max(0, int(math.floor(proj[:, 1].min())) - 1)
                rx1, ry1 = min(Ww, int(math.ceil(proj[:, 0].max())) + 2), min(Hw, int(math.ceil(proj[:, 1].max())) + 2)
                rw, rh = max(rx1 - rx0, 1), max(ry1 - ry0, 1)
                T_roi = np.array([[1.0, 0.0, -rx0], [0.0, 1.0, -ry0], [0.0, 0.0, 1.0]])
                warped = cv2.warpAffine(small, (T_roi @ A_full)[:2], (rw, rh), flags=cv2.INTER_LINEAR, borderValue=0)
                return rx0, ry0, rw, rh, warped

            placed_sheets = [s for s in sheets if s in world]
            for rx0, ry0, rw, rh, g_img in ex.map(_warp_world_street, placed_sheets):
                for c in (0, 2):
                    sl = wimg[ry0:ry0 + rh, rx0:rx0 + rw, c]
                    np.maximum(sl, g_img, out=sl)
            th_w = max(2, int(round(max(Ww, Hw) / 1200)))
            for s in placed_sheets:
                pts_o = np.round(_ft_to_px(w_outlines[s])).astype(np.int32)
                cv2.polylines(wimg, [pts_o], True, (255, 220, 0), th_w, cv2.LINE_AA)
                mf = per_s.get(s, {}).get("med_ft")
                txt = f"{lab[s]} ({mf:.0f}ft)" if (mf is not None and math.isfinite(mf)) else lab[s]
                _label(wimg, txt, _ft_to_px(w_centres[s][None])[0], max(Ww, Hw) / 1800, (255, 255, 255), max(2, th_w))
            Image.fromarray(wimg).save(out / f"world-{series}.jpg", quality=88)
