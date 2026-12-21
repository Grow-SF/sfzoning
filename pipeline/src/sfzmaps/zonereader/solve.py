"""Solving the city across all 18 historic maps:
  - Pattern maps (`1921`, `1929`, `1935`, `1948`): delegates to `pattern.infer.solve_pattern_series`
    (held-out `PatternNet` posteriors + tightly gated temporal consistency + boundary-aware MRF + reviews).
  - Line zoning & height maps (`1960`..`2000-digital-zoning`, `1980-1990-height`..`2000-digital-height`):
    held-out `BoundaryNet` wall odds (with uncertainty-gated temporal wall blending) + `CodeNet` (`CodeReader` +
    `ArrowNet`) readings & placements + committed human review constraints -> joint energy minimization (`energy.py`,
    `search.py`), plus ranked district review queue (`review_queue.{json,html}`).
"""
from __future__ import annotations

import json
import logging
import subprocess
import time
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from sfzmaps import threads
from sfzmaps.zonereader import energy as E, lots as lots_mod, paths, reviews, runs, search, temporal
from sfzmaps.zonereader.city import city, load_run, run_file, save_run, wall_odds
from sfzmaps.zonereader.codes import canon_for_series, table_vocabulary
from sfzmaps.zonereader.labels import arrow_options, readings

TRUE_BORDER_ODDS = 6.0
DEFAULT_SAME_WEIGHT = 0.0   # Pure submodular Potts MRF: drawn walls (`odds > 0`) allow free transitions without
                            # repelling identical districts across highways/freeways (I-280/US-101) or sheet seams.
ROUNDS = 4
COMPOUND_FUSION_ROUNDS = 8


def check_run(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
    compound_fusion: bool = True,
) -> None:
    runs.check_final(run, walls_dir, true_borders)
    if run == runs.FINAL_RUN and not compound_fusion:
        raise ValueError(
            f"the run {runs.FINAL_RUN!r} is the zonereader-solve stage's: solve it with the compound fusion "
            "move (the default; not --no-compound-fusion), or give the experiment another name"
        )


def _blended_wall_odds(q: str, walls_dir: Path | None = None) -> np.ndarray:
    """Load quarter `q` wall log-odds for `paths.SERIES`, applying uncertainty-gated temporal blending
    with chronologically adjacent series' wall files if present."""
    lo = wall_odds(q, walls_dir)
    if walls_dir is not None:
        return lo
    nbrs = []
    for nb in paths.temporal_neighbours(paths.SERIES):
        nf = paths.zonereader_dir(nb) / "walls" / f"walls_{q}.npz"
        if nf.is_file():
            arr = wall_odds(q, nf.parent)
            if len(arr) == len(lo):
                nbrs.append(arr)
    return temporal.blend_walls(lo, nbrs)


def costs(n_lots, a, b, odds, rd, options=None, label_weight=1.0, tie_break=1e-4):
    """`(U, labels, label_terms)`: unary label costs + tiny cheapest-path tie-break, shifted to row minimum 0."""
    K = len(rd.names)
    if K == 0:
        return np.zeros((n_lots, 0), dtype=np.float64), 0, 0
    U, n_labels, n_terms = E.label_costs(n_lots, K, rd, options, label_weight)
    U = U + tie_break * E.path_costs(n_lots, K, a, b, odds, rd)
    U -= U.min(1, keepdims=True)
    return U, n_labels, n_terms


def polish(U, a, b, odds, same, p, compound_fusion=False, steps=None):
    for _ in range(COMPOUND_FUSION_ROUNDS if compound_fusion else ROUNDS):
        e0 = E.energy(U, a, b, odds, p, same)
        p = search.region_moves(U, a, b, odds, same, p, log=steps)
        p = search.compound_moves(U, a, b, odds, same, p, log=steps)
        if compound_fusion:
            p = search.compound_fusion_moves(U, a, b, odds, same, p, log=steps)
        p = search.expansion_moves(U, a, b, odds, same, p, log=steps)
        if E.energy(U, a, b, odds, p, same) >= e0 - 1e-6:
            break
    return p


def solve_joint(
    n_lots,
    a,
    b,
    odds,
    rd,
    options=None,
    label_weight=1.0,
    wall_weight=1.0,
    same_weight=DEFAULT_SAME_WEIGHT,
    tie_break=1e-4,
    table_codes=None,
    log=print,
    compound_fusion=True,
    U_override=None,
):
    """Minimize joint parcel-graph energy over `(U, odds)` via expansion, region, compound, and compound-fusion moves."""
    if U_override is not None:
        U = U_override
        n_labels, n_terms = len(np.unique(rd.label)), len(rd.lot)
    else:
        U, n_labels, n_terms = costs(n_lots, a, b, odds, rd, options, label_weight, tie_break)
    odds = wall_weight * odds
    same = same_weight / wall_weight
    steps = []
    p = U.argmin(1)
    e_start = E.energy(U, a, b, odds, p, same)
    if same > 0:
        p = search.expansion_moves(U, a, b, odds, 0.0, p, log=steps)
    p = search.expansion_moves(U, a, b, odds, same, p, log=steps)
    p = polish(U, a, b, odds, same, p, compound_fusion, steps)
    e_solve = E.energy(U, a, b, odds, p, same)
    log(f"labels {n_labels:,}, label terms on {n_terms:,} lots; energy at the start {e_start:,.1f}, solved {e_solve:,.1f}")
    log("search steps (kind, round, moved, energy): " + ", ".join(f"{s[0]} {s[1]} {s[2]} {s[3]:,.1f}" for s in steps))
    if table_codes is not None:
        t = np.where((table_codes >= 0) & (table_codes < U.shape[1]), table_codes, p)
        e_table = E.energy(U, a, b, odds, t, same)
        log(f"energy of the table's answer {e_table:,.1f} ({'lower' if e_table < e_solve else 'higher'} than the solve's)")
    return p, U


def solve_quarter(
    run: str,
    q: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
    keep_costs: bool = False,
    folder: Path | None = None,
    compound_fusion: bool = True,
) -> None:
    """Solve the whole city with holdout `q`'s inputs and write `runs/{run}-{q}.npz` into `folder`."""
    check_run(run, walls_dir, true_borders, compound_fusion)
    folder = Path(folder or runs.solve_dir(run))

    def log(s):
        print(f"{q}: {s}", flush=True)

    C = city()
    odds = _blended_wall_odds(q, walls_dir)
    if len(odds) != len(C.a):
        raise ValueError(
            f"walls_{q}.npz has {len(odds):,} odds for {len(C.a):,} neighbour pairs: rerun "
            "`sfzmaps zonereader walls` after `sfzmaps zonereader lots`"
        )
    if true_borders:
        both = C.known[C.a] & C.known[C.b]
        odds = np.where(both, np.where(C.table[C.a] != C.table[C.b], TRUE_BORDER_ODDS, -TRUE_BORDER_ODDS), odds)

    vocab = table_vocabulary(C.lots, paths.SERIES) if paths.is_2000() else None
    rd = readings(q, vocab)
    options = arrow_options(q)

    U, _, _ = costs(C.n, C.a, C.b, odds, rd, options)
    names = list(rd.names)
    constraints = reviews.load_reviews(paths.SERIES)
    if constraints:
        blklots = C.lots["blklot"].astype(str).values
        U, names, _ = reviews.apply_review_constraints(U, names, blklots, constraints)
    if U.shape[1] == 0:
        raise ValueError(f"{paths.SERIES} ({q}): no valid CodeNet label readings or review constraints to solve from")

    index = {n: i for i, n in enumerate(names)}
    table_codes = (
        np.array([index.get(canon_for_series(c, paths.SERIES), -1) if k else -1 for c, k in zip(C.table, C.known)])
        if paths.is_2000()
        else None
    )
    log(f"readings {len(rd.lot):,} on {len(np.unique(rd.lot)):,} lots (arrow options {len(options):,}, reviews {len(constraints)})")
    p, U = solve_joint(
        C.n, C.a, C.b, odds, rd, options, table_codes=table_codes, log=log,
        compound_fusion=compound_fusion, U_override=U,
    )
    names_out = names + [""]
    save_run(run_file(run, f"-{q}", folder), np.array(names_out)[p])
    if keep_costs:
        np.savez_compressed(
            run_file(run, f"-{q}-costs", folder),
            U=U.astype(np.float32), odds=odds.astype(np.float32), codes=p,
            names=np.array(names), table_codes=table_codes,
            lot=rd.lot, code=rd.code, trust=rd.trust,
        )
    log("done")


def join(run: str, folder: Path | None = None) -> None:
    """Join the four held-out quarter solves so every lot takes the answer that held its quarter out."""
    C = city()
    out = np.full(C.n, "", dtype=object)
    for k, q in enumerate(paths.QUARTERS):
        R = np.load(run_file(run, f"-{q}", folder), allow_pickle=True)
        m = C.quarter == k
        out[m] = R["names"].astype(str)[R["pred"]][m]
    save_run(run_file(run, folder=folder), out)


def solve_all(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
    keep_costs: bool = False,
    folder: Path | None = None,
    compound_fusion: bool = True,
) -> None:
    check_run(run, walls_dir, true_borders, compound_fusion)
    folder = Path(folder or runs.solve_dir(run))
    logs = run_file(run, folder=folder).parent
    logs.mkdir(parents=True, exist_ok=True)
    env = {**threads.environment(), paths.SERIES_ENV: paths.SERIES}
    flags = (
        ["--true-borders"] * true_borders
        + ["--keep-costs"] * keep_costs
        + ["--compound-fusion" if compound_fusion else "--no-compound-fusion"]
        + (["--walls", str(walls_dir)] if walls_dir else [])
        + ["--folder", str(folder)]
    )
    t0 = time.perf_counter()
    procs = []
    for q in paths.QUARTERS:
        logf = open(logs / f"{run}-{q}.log", "w")
        cmd = threads.sfzmaps_command() + ["zonereader", "solve-quarter", run, q] + flags
        procs.append((q, logf, subprocess.Popen(cmd, stdout=logf, env=env)))
    seconds = {}
    while len(seconds) < len(procs):
        for q, _, p in procs:
            if q not in seconds and p.poll() is not None:
                seconds[q] = time.perf_counter() - t0
        time.sleep(0.5)
    failed = []
    for q, logf, p in procs:
        if p.returncode != 0:
            failed.append(q)
        logf.close()
        print((logs / f"{run}-{q}.log").read_text().rstrip())
    print("solved in " + ", ".join(f"{q} {seconds[q]:.0f} s" for q in paths.QUARTERS), flush=True)
    if failed:
        raise RuntimeError(f"solve failed for {', '.join(failed)}; see {logs}/{run}-<quarter>.log")
    join(run, folder)
    print(f"joined: {run_file(run, folder=folder)}")


def posterior(run: str, folder: Path) -> np.ndarray:
    """Gibbs conditional posterior per lot from the solve that held its quarter out."""
    C = city()
    out = np.zeros(C.n)
    for k, q in enumerate(paths.QUARTERS):
        R = np.load(run_file(run, f"-{q}-costs", folder))
        U, odds, x = R["U"].astype(np.float64), R["odds"].astype(np.float64), R["codes"].astype(np.int64)
        K = U.shape[1]
        cost = U.copy()
        differ = np.maximum(-odds, 0)
        same = np.maximum(odds, 0) * DEFAULT_SAME_WEIGHT
        for i, j in ((C.a, C.b), (C.b, C.a)):
            np.add.at(cost, (i, np.minimum(x[j], K - 1)), np.where(x[j] < K, same - differ, 0.0))
        cost -= cost.min(1, keepdims=True)
        p = np.exp(-cost)
        p /= p.sum(1, keepdims=True)
        m = C.quarter == k
        xi = np.minimum(x, K - 1)
        out[m] = np.where(x[m] < K, p[np.flatnonzero(m), xi[m]], 0.0)
    return out


def _write_line_review_queue(folder: Path, pred_codes: np.ndarray) -> int:
    """Build and write `review_queue.{json,html}` for a solved line map."""
    C = city()
    same = pred_codes[C.a] == pred_codes[C.b]
    n_pd, pdist = connected_components(
        coo_matrix((np.ones(int(same.sum())), (C.a[same], C.b[same])), shape=(C.n, C.n)),
        directed=False,
    )
    rd = readings(paths.QUARTERS[0], table_vocabulary(C.lots) if paths.is_2000() else None)
    sup_cnt = np.zeros(n_pd, dtype=np.float64)
    con_cnt = np.zeros(n_pd, dtype=np.float64)
    conflict_codes: dict[int, list[str]] = {}
    for lot_i, c_i, tr, far in zip(rd.lot, rd.code, rd.trust, rd.far):
        if far or lot_i < 0:
            continue
        d_id = int(pdist[lot_i])
        cname = rd.names[int(c_i)]
        if cname == pred_codes[lot_i]:
            sup_cnt[d_id] += float(tr) * 10.0
        else:
            con_cnt[d_id] += float(tr) * 10.0
            conflict_codes.setdefault(d_id, []).append(cname)

    blklots = C.lots["blklot"].astype(str).values
    centroids = lots_mod.lot_centroids(C.lots.geometry.values)
    items = reviews.rank_line_review_queue(
        pdist, pred_codes, blklots, centroids, sup_cnt, con_cnt, conflict_codes,
        scored_mask=C.scored if paths.is_2000() else None,
    )
    reviews.write_review_queue(folder, paths.SERIES, items, ink_path=paths.PAGE_DIR / "ink.png")
    return len(items)


def solve_and_report(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
    compound_fusion: bool = True,
) -> dict:
    """Solve `paths.SERIES` cleanly and write `runs/{run}.npz`, `report.json`, and `review_queue.{json,html}`."""
    if paths.SERIES in paths.PATTERN_SERIES:
        from sfzmaps.zonereader.pattern import infer as pinfer
        return pinfer.solve_pattern_series(paths.SERIES, out_dir=runs.solve_dir(run))

    from sfzmaps.zonereader import holes, report

    check_run(run, walls_dir, true_borders, compound_fusion)
    target = runs.solve_dir(run)
    threads.warn_unless_pinned(logging.getLogger(__name__), "the solve and report")
    folder = runs.fresh_folder(target)

    solve_all(run, walls_dir, true_borders, keep_costs=True, folder=folder, compound_fusion=compound_fusion)
    solved_codes = load_run(run, folder)
    flagged = _write_line_review_queue(folder, solved_codes)

    if not paths.is_2000():
        chance = posterior(run, folder)
        names, pred = np.unique(solved_codes.astype(str), return_inverse=True)
        np.savez_compressed(run_file(run, folder=folder), pred=pred, names=names, posterior=chance)
        for q in paths.QUARTERS:
            run_file(run, f"-{q}-costs", folder).unlink(missing_ok=True)
        found = {
            "run": run,
            "series": paths.SERIES,
            "reader": "BoundaryNet+CodeNet",
            "flagged_districts": flagged,
            "posterior_mean": round(float(chance.mean()), 4),
            "codes": dict(Counter(solved_codes.tolist()).most_common()),
        }
        (folder / "report.json").write_text(json.dumps(found, indent=1) + "\n")
        runs.replace_folder(folder, target)
        return found

    rows = holes.causes(run, folder)
    holes.write_data_errors(holes.data_errors(rows), solved_codes, folder)
    found = report.build_report(run, {"reader": "ArrowNet", "flagged_districts": flagged}, dict(Counter(r["cause"] for r in rows)), walls_dir, folder)
    report.write_report(found, folder)
    runs.replace_folder(folder, target)
    return found
