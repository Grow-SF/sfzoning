"""Join a year's scanned zoning-map sheets to each other from the print alone (spike, 2026-12-09; the approach the
owner accepted on 1960).

uv run --project pipeline python pipeline/scripts/spikes/join-by-neighbours-2026-12-09/run_nosweep.py run series=<S>

The evidence is each sheet's extracted street graph (data/streets/<S>/<sheet>.npz: centre lines and crossings); the
street picture of steps 1-2 is the centre lines drawn at the sheet's median crossing width_px (`run_year.graph_of`),
reduced to the working grid as each cell's street share (`join.block_mean`), a carrier for the Fourier steps only.
Each sheet's rotation and size are solved once, after step 1's measurement, by one least squares over the measured pairs
(`solve_turns`; a pair whose highest point lies on the size range's border is left out); steps 2-3 only move sheets
(`join.pair_at`, `join.solve_shift`); the final crossing fit (`s2_year.solve_held`) also corrects each sheet's rotation
and size, held firmly to the solved values by the spread the Fourier measurements show.  The scans are read for the
mosaic picture only.

1. Each neighbour pair (inputs/sheet_neighbours.csv) of the series' zoning sheets, every sheet north up by its way
   up: the rotation and size from one Fourier comparison of the two sheets' street pictures, each faded from its own
   joining side (`join.sheet_turn`); the match map (phase correlation x street-ink agreement) at every shift; its top
   and runner-up (`join.pair`).
2. Per group of sheets the pairs connect: each pair's q = 1 - runner-up/top, one weighted least-squares solve, pairs
   that contradict the rest discounted by a two-part mixture, each pair's final match read from its own map where the
   solve puts it (`mixture.choose`).
3. Every sheet's shift and a small correction to its rotation and size solved jointly from every seam's matched street
   crossings (mutual nearest within R, half the seam's shortest street repeat; `s2_year.match_crossings` /
   `solve_held`), each crossing weighted by 1 / sigma_c^2 (sigma_c^2 = the matched crossings' mean squared distance
   apart / 2 at the placement the round starts from), each sheet's rotation held to its solved value by s_rot and its
   log size by s_size (the RMS of the measured-minus-solved pairs that entered `solve_turns`; a zero RMS takes the
   Fourier grid step, fingerprint.D_THETA / D_RHO); ROUNDS rounds, POOL processes at once.
4. Pictures (`run_year.run_pictures`).
A sheet with no neighbour in the table, or whose every pair failed, is not joined (printed, and written in
sheets-<S>.csv); a pair whose match map has no positive spot is not used (printed, and written in pairs-<S>.csv).
Writes data/place/join-trial/<S>/final/: mosaic-<S>.jpg, seams-<S>.jpg, pairs-<S>.csv, mixture-<S>.csv,
loops-<S>.csv (every loop of three or four sheets in the table: report only), sheets-<S>.csv, solve.pkl.
"""
from __future__ import annotations

import csv
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import join  # noqa: E402
import mixture  # noqa: E402
import run_year  # noqa: E402
import s2_year  # noqa: E402

from sfzmaps.find.pages import series_sheets  # noqa: E402
from sfzmaps.place import fingerprint  # noqa: E402

POOL = 3                     # engineering (memory): worker processes at once (each holds one pair of full sheets,
                             # about 1-2 GB at its peak)
ROUNDS = 1                   # engineering: crossing match-and-solve rounds after the coarse join
MIN_MATCHES = 3              # the solve's need per pair, as the tile step had it (`len(pa) >= 3`): fewer matched
                             # crossings and the pair contributes nothing


def _measure_job(args):
    """One seam's matched street crossings (`s2_year.match_crossings`); a failure is returned as its message, never
    raised."""
    series, a, b, ka, kb, Mab = args
    t0 = time.perf_counter()
    try:
        got = s2_year.match_crossings(series, a, b, ka, kb, Mab)
    except Exception as err:           # noqa: BLE001  one broken pair never stops the year
        got = f"its crossing match failed: {type(err).__name__}: {err}"
    s2_year._cache.clear()
    return (a, b), got, time.perf_counter() - t0


def solvable(g, corr, lab):
    """None when every sheet of g is tied to g's first through pairs with tiles; else why the solve cannot run."""
    import networkx as nx
    H = nx.Graph()
    H.add_nodes_from(g)
    H.add_edges_from(corr)
    if nx.is_connected(H):
        return None
    left = [lab[s] for s in g if not nx.has_path(H, g[0], s)]
    return "no pair with tiles ties sheet(s) " + ", ".join(left) + f" to sheet {lab[g[0]]}"


def loop_sum(cyc, turn):
    """The sum of the pairs' measured rotations round a loop (deg ccw); turn[(a, b)]: B on A."""
    tot = 0.0
    for i in range(len(cyc)):
        a, b = cyc[i], cyc[(i + 1) % len(cyc)]
        tot += turn[(a, b)] if (a, b) in turn else -turn[(b, a)]
    return tot


def solve_turns(g, meas, lab):
    """Step 1's solve for one group g of sheets (the table's pairs connect them; `nat` order): each sheet's rotation th
    and size r from the measured pairs meas {(a, b): (th, r)} (B on A) by one plain least squares, every pair weighted
    alike: th_b - th_a = th_ab, log r_b - log r_a = log r_ab; g's first sheet at rotation 0 and size 1.  A sheet with no
    measured pair takes the first sheet's rotation and size (said in the returned notes).  Returns ({sheet: (r, th)},
    notes); stops when measured pairs leave a sheet that has some untied to the first sheet."""
    import networkx as nx
    root = g[0]
    H = nx.Graph()
    H.add_nodes_from(g)
    H.add_edges_from(meas)
    alone = [s for s in g if H.degree(s) == 0]
    notes = [f"sheet {lab[s]}: no measured pair: given the rotation and size of the group's first sheet {lab[root]} "
             "(rotation 0, size 1)" for s in alone if s != root]
    tied = nx.node_connected_component(H, root)
    loose = [s for s in g if s not in tied and s not in alone]
    if loose:
        raise run_year.Stop("the measured pairs do not tie sheet(s) " + ", ".join(lab[s] for s in loose)
                            + f" to sheet {lab[root]}: their rotation and size cannot be solved")
    out = {s: (1.0, 0.0) for s in g}
    free = [s for s in g if s != root and s not in alone]
    if free:
        col = {s: i for i, s in enumerate(free)}
        A, bt, br = [], [], []
        for (a, b), (th, r) in meas.items():
            row = np.zeros(len(free))
            if b != root:
                row[col[b]] += 1.0
            if a != root:
                row[col[a]] -= 1.0
            A.append(row)
            bt.append(th)
            br.append(math.log(r))
        A = np.array(A)
        xt = np.linalg.lstsq(A, np.array(bt), rcond=None)[0]
        xr = np.linalg.lstsq(A, np.array(br), rcond=None)[0]
        for s in free:
            out[s] = (math.exp(xr[col[s]]), float(xt[col[s]]))
    return out, notes


def join_group(series, g, P, ex, T, lab):
    """Steps 2-3 for one group g of sheets (`nat` order, the first fixed).  Returns the group's record."""
    d, results = P["d"], P["results"]
    ge = [e for e in P["edges"] if e[0] in g and (e[0], e[1]) in results]
    Pg = {"edges": ge, "sheets": g, "d": d, "pics": P["pics"], "rs": P["rs"], "phi": P["phi"],
          "results": {(e[0], e[1]): results[(e[0], e[1])] for e in ge},
          "evidence": P["evidence"], "edge_pics": P["edge_pics"]}
    eds = [(e[0], e[1]) for e in ge]
    ks = {s: P["pics"][s][2] for s in g}
    Y = run_year.Year(Pg)
    cyc = run_year.cycles(ge)
    before = Y.closures(cyc)
    final, mix, clog, (ts, tf) = mixture.choose(Y, Pg, ex, run_year.STREET_PX)
    T["mixture solve"] = T.get("mixture solve", 0.0) + ts
    T["final matches"] = T.get("final matches", 0.0) + tf
    for e, pk in final.items():
        Y.set(e[0], e[1], dict(results[e], peaks=[pk]), 0)
    after = Y.closures(cyc)
    print(f"mixture step ({ts:.1f} s solve, {tf:.1f} s final matches):")
    print("\n".join(clog))
    # one similarity per sheet from full-detail tiles
    t0 = time.perf_counter()
    world = Y.solve()[0]
    M = {s: run_year.page_matrix(world[s], d) for s in g}
    log, Ms, tiles_keep, sig_c = {}, [M], {}, {}
    broken, fallback = {}, None        # broken: {pair: why it gave no tiles}; fallback: why the solve could not run
    for rnd in range(ROUNDS + 1):
        tr = time.perf_counter()
        jobs = [(series, a, b, ks[a], ks[b], np.linalg.inv(M[a]) @ M[b]) for a, b in eds]
        found, corr, why = {}, {}, {}
        for e, got, sec in ex.map(_measure_job, jobs):
            Mab = np.linalg.inv(M[e[0]]) @ M[e[1]]
            if isinstance(got, str):                             # the job failed: its message
                why[e] = got
                found[e] = (np.zeros((0, 2)), np.zeros((0, 2)), None, Mab)
                continue
            pa, pb, R, reps, n_in = got
            found[e] = (pa, pb, R, Mab)
            if R is None:
                why[e] = "the placement leaves no overlap of the two kept frames: no crossings"
            elif len(pa) < MIN_MATCHES:
                why[e] = (f"{len(pa)} matched crossing(s) (crossings in the overlap: A {n_in[0]}, B {n_in[1]}; R {R} "
                          f"page px), fewer than the {MIN_MATCHES} the solve takes: contributes nothing")
            else:
                corr[e] = (pa, pb, np.ones(len(pa)))
            st = s2_year.crossing_stats(pa, pb, R, Mab)
            print(f"    round {rnd} pair {lab[e[0]]}-{lab[e[1]]}: crossings in the overlap A {n_in[0]}, B {n_in[1]}; "
                  f"R {R} page px (repeats x, y {reps}); matched {st['n']}, distance apart median "
                  f"{st.get('med', float('nan')):.1f} / 90th pct {st.get('p90', float('nan')):.1f} page px", flush=True)
        for e, msg in why.items():
            print(f"  round {rnd} pair {lab[e[0]]}-{lab[e[1]]}: {msg}", flush=True)
            broken[e] = broken.get(e, "") + ("; " if e in broken else "") + f"round {rnd}: {msg}"
        log[rnd] = {e: s2_year.crossing_stats(v[0], v[1], v[2], v[3]) for e, v in found.items()}
        tiles_keep[rnd] = {e: v[:3] for e, v in found.items()}
        meds = [log[rnd][e].get("med", np.nan) for e in eds]
        print(f"  round {rnd}: crossings matched at the {'coarse join' if rnd == 0 else f'solve {rnd}'}: median over "
              f"seams of each seam's median distance apart {np.nanmedian(meds):.2f} page px; "
              f"measure {time.perf_counter() - tr:.1f} s", flush=True)
        if corr:
            sig_c[rnd] = math.sqrt(s2_year.crossing_sigma2(corr, M))
            print(f"  round {rnd}: sigma_c {sig_c[rnd]:.2f} page px (per coordinate, over "
                  f"{sum(len(v[0]) for v in corr.values())} matched crossings of {len(corr)} seams)", flush=True)
        if rnd == ROUNDS:
            break
        fallback = solvable(g, corr, lab)
        if fallback is None:
            try:
                Mn = s2_year.solve_held(g, corr, g[0], M, P["rs"], P["s_rot"], P["s_size"], sig_c[rnd] ** 2)
            except Exception as err:   # noqa: BLE001  the year keeps the mixture step's placement
                fallback = f"{type(err).__name__}: {err}"
        if fallback is not None:
            print(f"  the full-detail solve cannot run ({fallback}): the sheets keep the mixture step's placement",
                  flush=True)
            break
        M = Mn
        Ms.append(M)
    T["year solve"] = T.get("year solve", 0.0) + time.perf_counter() - t0
    esim = {e: s2_year.edge_sim(*corr[e]) for e in corr}

    def pts_of(c):
        return np.vstack([corr[(c[0], c[1])][0] if (c[0], c[1]) in corr else corr[(c[1], c[0])][1],
                          corr[(c[0], c[-1])][0] if (c[0], c[-1]) in corr else corr[(c[-1], c[0])][1]])

    def has_all(c):
        return all((c[i], c[(i + 1) % len(c)]) in corr or (c[(i + 1) % len(c)], c[i]) in corr for i in range(len(c)))

    fine_cl = [s2_year.closures_from(esim, [c], pts_of)[0] if has_all(c) else float("nan") for c in cyc]
    return {"sheets": g, "edges": ge, "M": M, "Ms": Ms, "log": log, "fine_closures": fine_cl,
            "coarse_closures": (before, after), "cycles": cyc, "clog": clog, "esim": esim, "tiles": tiles_keep,
            "mixture": mix, "no_tiles": broken, "fine_solve_skipped": fallback, "sigma_c": sig_c}


def run(series, out, evidence="lines"):
    T = {}
    t_all = time.perf_counter()
    sheets = series_sheets(series)
    edges = run_year.neighbour_edges(series, sheets)
    lab = run_year.labels(series, sheets)
    in_table = {x for e in edges for x in e[:2]}
    not_joined = {s: "no neighbour in the table" for s in sheets if s not in in_table}
    for s in not_joined:
        print(f"sheet {lab[s]} ({s}) has no neighbour in the table: not joined", flush=True)
    joined = [s for s in sheets if s in in_table]
    joined.sort(key=run_year.nat)
    w = run_year.widths(series, joined)
    med = float(np.median(np.concatenate([w[s] for s in joined])))
    d = int(round(med / run_year.STREET_PX))
    phi = {s: run_year.frame_angle(series, s) for s in joined}
    print(f"{series}: {len(sheets)} sheets, {len(edges)} pairs; {POOL} processes; working px {d} page px (median "
          f"street width {med:.1f} page px / STREET_PX {run_year.STREET_PX})", flush=True)
    with ProcessPoolExecutor(POOL) as ex:
        t0 = time.perf_counter()
        pics = {s: (p, m, k) for s, p, m, k in ex.map(run_year.sheet_working, [(series, s, d) for s in joined])}
        T["street pictures"] = time.perf_counter() - t0
        print("way up (quarter turns to north up):", {lab[s]: pics[s][2] for s in joined}, flush=True)
        edge_pics, edge_counts, edge_xy = {}, {}, {}
        if evidence == "edge":
            t0 = time.perf_counter()
            for s, ep, cnt, bxy in ex.map(run_year.edge_working, [(series, s, d, phi[s]) for s in joined]):
                edge_pics[s], edge_counts[s], edge_xy[s] = ep, cnt, bxy
            T["crossing pictures"] = time.perf_counter() - t0
            print("evidence edge: boundary crossings per side / crossings inside the kept frame:", flush=True)
            for s in joined:
                c = edge_counts[s]
                print(f"  {lab[s]:>3} ({s}): N {c['N']}, S {c['S']}, E {c['E']}, W {c['W']} of {c['all']}", flush=True)
        # step 1: each pair's rotation and size measured; then every sheet's rotation and size solved together
        t0 = time.perf_counter()
        jobs = [(a, b, sa, sb, pics[a][0], pics[a][1], phi[a], pics[b][0], pics[b][1], phi[b])
                for a, b, sa, sb in edges]
        meas = {}
        side = {(a, b): (sa, sb) for a, b, sa, sb in edges}
        print("step 1, each pair's measured rotation and size:")
        for a, b, th, r, info in ex.map(run_year._turn_job, jobs):
            meas[(a, b)] = (th, r, info)
            sa, sb = side[(a, b)]
            print(f"  {lab[a]:>3}-{lab[b]:<3} {b} {sa} of {a}, {a} {sb} of {b}: rotation {-math.degrees(th):+.2f} deg "
                  f"ccw, size {r:.4f} (spectra correlation {info['height']:.2f})"
                  + ("; highest point ON THE BORDER of the size range: no measurement, left out of the rotation/"
                     "size solve" if info["border"] else ""), flush=True)
        border = [e for e in meas if meas[e][2]["border"]]
        rs = {}
        for g in run_year.groups(joined, edges):
            got, notes = solve_turns(g, {e: meas[e][:2] for e in meas if e[0] in g and e not in border}, lab)
            rs.update(got)
            for n in notes:
                print("  " + n, flush=True)
        print("each sheet's rotation (deg ccw) and size, solved from the measured pairs (steps 2-3 at these; the final "
              "crossing fit holds them firmly): "
              + ", ".join(f"{lab[s]} {-math.degrees(rs[s][1]):+.3f} {rs[s][0]:.4f}" for s in joined), flush=True)
        # the hold's spreads: RMS of measured minus solved over the pairs that entered solve_turns
        used = [e for e in meas if e not in border and e[0] in rs and e[1] in rs]
        d_th = np.array([meas[e][0] - (rs[e[1]][1] - rs[e[0]][1]) for e in used])
        d_ls = np.array([math.log(meas[e][1]) - math.log(rs[e[1]][0] / rs[e[0]][0]) for e in used])
        s_rot = float(np.sqrt(np.mean(d_th ** 2))) if len(used) else 0.0
        s_size = float(np.sqrt(np.mean(d_ls ** 2))) if len(used) else 0.0
        floors = []
        if s_rot == 0.0:
            s_rot = math.radians(fingerprint.D_THETA)
            floors.append(f"s_rot is 0: the Fourier angle step {fingerprint.D_THETA} deg taken")
        if s_size == 0.0:
            s_size = fingerprint.D_RHO
            floors.append(f"s_size is 0: the Fourier log-size step {fingerprint.D_RHO} taken")
        print(f"hold on rotation s_rot {math.degrees(s_rot):.4f} deg, on size s_size {100 * s_size:.4f} % (log), from "
              f"{len(used)} pairs" + ("; " + "; ".join(floors) if floors else ""), flush=True)
        T["rotations and sizes"] = time.perf_counter() - t0
        # step 2: each pair's match map at the solved sheets' relative rotation and size
        t0 = time.perf_counter()
        def ev_pics(a, b, sa, sb):
            if evidence == "edge":
                return (edge_pics[a][sa], edge_pics[a]["all"]), (edge_pics[b]["all"], edge_pics[b][sb])
            return pics[a][0], pics[b][0]

        jobs = [(a, b, sa, ev_pics(a, b, sa, sb)[0], pics[a][1], ev_pics(a, b, sa, sb)[1], pics[b][1],
                 rs[b][1] - rs[a][1], rs[b][0] / rs[a][0], run_year.STREET_PX, phi[a], evidence)
                for a, b, sa, sb in edges]
        print(f"step 2, each pair's match map (evidence {evidence}):", flush=True)
        results, failed = {}, {}
        for a, b, res in ex.map(run_year._map_job, jobs):
            th_m, r_m, info = meas[(a, b)]
            res.update(meas_turn=th_m, meas_ratio=r_m, turn_info=info, border=info["border"])
            if not res["peaks"]:
                failed[(a, b)] = "the match map has no positive spot on A's side: pair not used"
                print(f"  pair {lab[a]}-{lab[b]} ({a}-{b}): the match map has no positive spot: pair not used",
                      flush=True)
                continue
            results[(a, b)] = res
            print(f"  {lab[a]:>3}-{lab[b]:<3} match map at the solved rotation {-math.degrees(res['turn']):+.2f} "
                  f"deg ccw, size {res['ratio']:.4f}: top {res['peaks'][0]['score']:.4f}, runner-up "
                  f"{res['peaks'][1]['score'] if len(res['peaks']) > 1 else 0.0:.4f}; {res['seconds']:.2f} s",
                  flush=True)
        T["pairs"] = time.perf_counter() - t0
    gs = run_year.groups(joined, [e for e in edges if (e[0], e[1]) in results])
    if not gs:
        raise run_year.Stop(f"{series}: no pair has a positive spot on its match map; nothing joined")
    in_group = {s for g in gs for s in g}
    for s in joined:
        if s not in in_group:
            not_joined[s] = "every pair of it failed"
            print(f"sheet {lab[s]} ({s}): every pair of it failed: not joined", flush=True)
    if len(gs) > 1:
        print(f"the pairs split the year into {len(gs)} separate groups, each joined on its own: "
              + "; ".join(", ".join(lab[s] for s in g) for g in gs), flush=True)
    P = {"edges": edges, "sheets": joined, "d": d, "median_width": med, "pics": pics, "results": results,
         "phi": phi, "rs": rs, "border": border, "meas": meas, "s_rot": s_rot, "s_size": s_size, "floors": floors,
         "evidence": evidence, "edge_pics": edge_pics}
    G = []
    with ProcessPoolExecutor(POOL) as ex:
        for i, g in enumerate(gs):
            if len(gs) > 1:
                print(f"\ngroup {i + 1}: sheets " + ", ".join(lab[s] for s in g), flush=True)
            G.append(join_group(series, g, P, ex, T, lab))
    M = {s: m for r in G for s, m in r["M"].items()}
    T["total before pictures"] = time.perf_counter() - t_all
    S = {"series": series, "M": M, "groups": G, "not_joined": not_joined, "failed_pairs": failed, "labels": lab,
         "edges": edges, "d": d, "median_width": med, "phi": phi, "way_up_quarters": {s: pics[s][2] for s in joined},
         "pair_results": results, "T": T, "evidence": evidence, "boundary_counts": edge_counts,
         "boundary_xy": edge_xy}
    with open(out / "solve.pkl", "wb") as f:
        pickle.dump(S, f)
    report(out, P, S)
    t0 = time.perf_counter()
    run_year.run_pictures(series, out, P, gs, M, lab)
    T["pictures"] = time.perf_counter() - t0
    T["total"] = time.perf_counter() - t_all
    print("\ntimes (s):", {k: round(v, 1) for k, v in T.items()})


def report(out, P, S):
    series, d, lab = S["series"], P["d"], S["labels"]
    res_all = P["results"]
    turn = {e: -math.degrees(m[0]) for e, m in P["meas"].items()}          # each pair's measured rotation
    gi = {s: i + 1 for i, g in enumerate(S["groups"]) for s in g["sheets"]}
    name = lambda e: f"{lab[e[0]]}-{lab[e[1]]}"   # noqa: E731
    print("\nloops: closure page px (coarse, every pair at its top | coarse at the final matches | full detail: each "
          "seam's own tile similarity composed round the loop); measured rotations summed round the loop")
    with open(out / f"loops-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "loop", "loop_pages", "closure_top_matches_page_px", "closure_final_matches_page_px",
                     "closure_full_detail_page_px", "rotation_sum_deg"])
        for i, G in enumerate(S["groups"]):
            for c, b0, b1, fc in zip(G["cycles"], G["coarse_closures"][0], G["coarse_closures"][1],
                                     G["fine_closures"]):
                ls = loop_sum(c, turn)
                nm = "-".join(lab[x] for x in c)
                wr.writerow([i + 1, nm, "-".join(c), f"{b0 * d:.1f}", f"{b1 * d:.1f}", f"{fc:.1f}", f"{ls:+.3f}"])
                print(f"  {nm:16s} {b0 * d:8.1f} | {b1 * d:7.1f} | {fc:6.1f}    rotation sum {ls:+.3f} deg")
    print("\nmixture: per pair q, final weight w, leftover |r| (page px), final match = map's top? (else: distance "
          "from top page px, value as share of top)")
    with open(out / f"mixture-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "pair", "pair_pages", "q", "w_final", "leftover_r_page_px", "allowed_area_page_px2",
                     "final_is_top", "final_from_top_page_px", "final_value_share_of_top", "final_depth_share",
                     "sigma_end_page_px", "rounds"])
        for i, G in enumerate(S["groups"]):
            mix = G["mixture"]
            print(f"  group {i + 1}: {mix['rounds']} solves, sigma at the end {mix['sigma']:.1f} page px")
            for e in mix["info"]:
                a, b = e
                inf = mix["info"][e]
                wr.writerow([i + 1, name(e), f"{a}-{b}", f"{mix['q'][e]:.4f}", f"{mix['w'].get(e, float('nan')):.6g}",
                             f"{mix['r'].get(e, float('nan')):.1f}", f"{mix['A'].get(e, float('nan')):.0f}",
                             "yes" if inf["is_top"] else "no", f"{inf['from_top_w'] * d:.1f}", f"{inf['share']:.4f}",
                             f"{inf['depth']:.4f}", f"{mix['sigma']:.2f}", mix["rounds"]])
                print(f"    {name(e):>9} q {mix['q'][e]:.3f}  w {mix['w'].get(e, float('nan')):.4g}  |r| "
                      f"{mix['r'].get(e, float('nan')):7.1f}  depth share {inf['depth']:.3f}  "
                      + ("top" if inf["is_top"] else f"NOT top: {inf['from_top_w'] * d:.0f} page px from it")
                      + f", value {inf['share']:.3f} of top")
    rs = P["rs"]
    print("\npairs left out of the rotation/size solve (highest point on the border of the size range): "
          + (", ".join(name(e) for e in P["border"]) or "none"))
    print("\nper pair: sides; rotation (deg ccw) and size measured by the pair | implied by the solved sheets | "
          "difference (rotation deg, size ratio); final match; street crossings matched after the final fit: median / "
          "90th pct distance apart (page px), matched crossings (window R); what the seam's own crossings (as matched "
          "for the final fit) leave over (deg)")
    with open(out / f"pairs-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "pair", "pair_pages", "b_side_of_a", "a_side_of_b", "status", "border_peak",
                     "measured_rotation_deg_ccw", "measured_size", "solved_rotation_deg_ccw", "solved_size",
                     "rotation_difference_deg", "size_difference_ratio", "spectra_peak_height", "final_match",
                     "matched_crossings", "window_R_page_px", "median_distance_page_px", "p90_distance_page_px",
                     "crossings_leftover_rotation_deg"])
        for a, b, sa, sb in S["edges"]:
            e = (a, b)
            th_m, r_m, inf_m = P["meas"][e]
            st = -math.degrees(rs[b][1] - rs[a][1])
            sr = rs[b][0] / rs[a][0]
            mt = -math.degrees(th_m)
            cmp_cols = ["yes" if inf_m["border"] else "no", f"{mt:+.3f}", f"{r_m:.4f}", f"{st:+.3f}", f"{sr:.4f}",
                        f"{mt - st:+.3f}", f"{r_m / sr:.4f}", f"{inf_m['height']:.3f}"]
            cmp_txt = (f"measured {mt:+6.2f} {r_m:.4f} | solved {st:+6.2f} {sr:.4f} | diff {mt - st:+5.2f} "
                       f"{r_m / sr:.4f}" + (" (border: not used)" if inf_m["border"] else ""))
            if e in S["failed_pairs"]:
                wr.writerow(["", name(e), f"{a}-{b}", sa, sb, S["failed_pairs"][e]] + cmp_cols + [""] * 6)
                print(f"  {name(e):>9} {sa}/{sb}: {cmp_txt}; {S['failed_pairs'][e]}")
                continue
            i = gi[a]
            G = S["groups"][i - 1]
            M, log = G["M"], G["log"]
            s1 = log[max(log)][e]
            left = float("nan")
            if e in G["esim"]:
                _, _, _, left = s2_year.decompose(G["esim"][e] @ np.linalg.inv(np.linalg.inv(M[a]) @ M[b]))
            info = G["mixture"]["info"].get(e)
            top = "not in the solve (no overlap at its top)" if info is None else ("top" if info["is_top"] else "off-top")
            status = "used" + (f"; crossings: {G['no_tiles'][e]}" if e in G["no_tiles"] else "")
            if G["fine_solve_skipped"]:
                status += f"; crossing solve not run ({G['fine_solve_skipped']}): mixture step's placement"
            wr.writerow([i, name(e), f"{a}-{b}", sa, sb, status] + cmp_cols
                        + [top, s1.get("n", 0), s1.get("R", ""), f"{s1.get('med', float('nan')):.1f}",
                           f"{s1.get('p90', float('nan')):.1f}", f"{left:+.3f}"])
            print(f"  {name(e):>9} {sa}/{sb}: {cmp_txt}  {top:7s}  distance "
                  f"{s1.get('med', float('nan')):5.1f} / {s1.get('p90', float('nan')):5.1f}  matched "
                  f"{s1.get('n', 0):<4} (R {s1.get('R')})  crossings leave {left:+.3f}")
    print("\nfinal crossing fit: sigma_c per round (page px, per coordinate): "
          + "; ".join(f"group {i + 1}: " + ", ".join(f"round {k} {v:.2f}" for k, v in G["sigma_c"].items())
                      for i, G in enumerate(S["groups"])))
    print(f"hold: s_rot {math.degrees(P['s_rot']):.4f} deg, s_size {100 * P['s_size']:.4f} % (log)"
          + ("; " + "; ".join(P["floors"]) if P["floors"] else ""))
    print("\nsheets (relative to each group's first sheet): rotation deg ccw, size, position page px; Fourier-solved "
          "rotation and size; the final fit's correction (rotation deg, size %)")
    with open(out / f"sheets-{series}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sheet", "page", "group", "status", "way_up_quarter_turns", "rotation_deg_ccw", "size",
                     "x_page_px", "y_page_px", "fourier_rotation_deg_ccw", "fourier_size", "rotation_correction_deg",
                     "size_correction_pct", "s_rot_deg", "s_size_pct"])
        for s in sorted(lab, key=run_year.nat):
            if s in S["not_joined"]:
                wr.writerow([lab[s], s, "", "not joined: " + S["not_joined"][s]] + [""] * 11)
                print(f"  {lab[s]:>4}: not joined: {S['not_joined'][s]}")
                continue
            sx, _, _, t = s2_year.decompose(S["M"][s])
            x, y = S["M"][s][:2, 2]
            ft, fr = -math.degrees(rs[s][1]), rs[s][0]
            ct, cr = t - ft, 100 * math.log(sx / fr)
            wr.writerow([lab[s], s, gi[s], "joined", S["way_up_quarters"][s], f"{t:+.4f}", f"{sx:.5f}", f"{x:.1f}",
                         f"{y:.1f}", f"{ft:+.4f}", f"{fr:.5f}", f"{ct:+.4f}", f"{cr:+.4f}",
                         f"{math.degrees(P['s_rot']):.4f}", f"{100 * P['s_size']:.4f}"])
            print(f"  {lab[s]:>4} (group {gi[s]}): {t:+7.3f} {sx:.4f}  ({x:8.1f}, {y:8.1f})  Fourier {ft:+7.3f} "
                  f"{fr:.4f}  correction {ct:+.3f} deg, {cr:+.3f} %")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    args = dict(a.split("=", 1) for a in sys.argv[2:])
    if (what != "run" or "series" not in args or not set(args) <= {"series", "evidence"}
            or args.get("evidence", "lines") not in ("lines", "edge")):
        raise SystemExit("usage: run_nosweep.py run series=<S> [evidence=lines|edge]")
    series = args["series"]
    out = run_year.out_dir(series) / "final"
    print("writing", out, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    run(series, out, args.get("evidence", "lines"))
