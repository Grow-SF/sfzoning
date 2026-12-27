"""Assembling the city across all 18 historic maps (`sfzmaps zonereader assemble`):
  - Pattern maps (`1921`, `1929`, `1935`, `1948`): delegates to `pattern.infer.solve_pattern_series`
    (held-out `PatternNet` posteriors + tightly gated temporal consistency + boundary-aware MRF + reviews).
  - Line zoning & height maps (`1960`..`2000-digital-zoning`, `1980-1990-height`..`2000-digital-height`):
    **flood-free average-linkage wall-bounded region assembly** (`assemble_quarter_regions`):
      1. Aggregate calibrated `CodeNet` (`CodeReader` + `ArrowNet`) label votes per parcel.
      2. Pre-merge guaranteed interior parcel pairs (`odds <= DEFAULT_PREMERGE_ODDS`) without merging conflicting
         confident anchors.
      3. Average-linkage priority-queue merging: merge two adjacent regions ONLY while the average `BoundaryNet`
         wall log-odds across their ENTIRE shared border is `< DEFAULT_MERGE_CUTOFF` (sealing narrow wall cracks
         that otherwise let global graph cuts flood!) and respecting conflicting confident district codes.
      4. Assign each bounded district strictly from its own internal + leader-pointed label votes.  Bounded
         districts with no supporting prints are marked `UNKNOWN` (and ranked at the top of `review_queue.{json,html}`)
         rather than silently flooded by a neighbor.
"""
from __future__ import annotations

import heapq
import json
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from sfzmaps import threads
from sfzmaps.zonereader import energy as E, lots as lots_mod, paths, reviews, runs, temporal
from sfzmaps.zonereader.city import UNREAD_ODDS, city, load_run, run_file, save_run, wall_odds
from sfzmaps.zonereader.codes import canon_for_series, table_vocabulary
from sfzmaps.zonereader.labels import arrow_options, readings

_LOG = logging.getLogger(__name__)
_UNSET = object()

UNKNOWN_CODE = "UNKNOWN"
TRUE_BORDER_ODDS = 6.0
DEFAULT_PREMERGE_ODDS = -4.0         # p_wall <= 0.018: guaranteed open interior (pre-merges fast before PQ)
DEFAULT_MERGE_CUTOFF = -1.0          # stop merging when average shared-border wall prob >= sigmoid(-1.0) = 0.27
DEFAULT_CONFLICT_OVERRIDE_ODDS = -3.5  # never merge two conflicting confident districts unless border is purely open
DEFAULT_ANCHOR_CONF = 0.55
DEFAULT_MIN_REGION_VOTE = 0.35


def check_run(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
) -> None:
    runs.check_final(run, walls_dir, true_borders)


def _load_raw_wall_odds(q: str, walls_dir: Path | None = None) -> np.ndarray:
    """Load raw `lo_ab` float64 preserving `NaN` for unread/unmapped pairs so `temporal.blend_walls` ignores them."""
    f = Path(walls_dir or runs.WALLS_DIR) / f"walls_{q}.npz"
    if not f.is_file():
        raise FileNotFoundError(f"can't read {f}: run `sfzmaps zonereader walls`")
    return np.load(f)["lo_ab"].astype(np.float64)


def _blended_wall_odds(q: str, walls_dir: Path | None = None) -> np.ndarray:
    """Load quarter `q` wall log-odds for `paths.SERIES`, applying uncertainty-gated temporal blending
    with chronologically adjacent series' wall files if present (ignoring `NaN` missing-sheet pairs)."""
    if walls_dir is not None:
        return wall_odds(q, walls_dir)
    lo_raw = _load_raw_wall_odds(q, None)
    nbrs = []
    for nb in paths.temporal_neighbours(paths.SERIES):
        nf = paths.zonereader_dir(nb) / "walls" / f"walls_{q}.npz"
        if nf.is_file():
            arr = _load_raw_wall_odds(q, nf.parent)
            if len(arr) == len(lo_raw):
                nbrs.append(arr)
    blended = temporal.blend_walls(lo_raw, nbrs)
    return np.nan_to_num(blended, nan=UNREAD_ODDS)


def _collect_lot_votes_with_multi(
    n_lots: int,
    rd,
    options: dict | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], dict[int, list[tuple[int, float, np.ndarray]]]]:
    """Aggregate OOF-calibrated `ZoneSpotter v2` + `ArrowNet` label votes onto parcels without double-counting
    street-printed or multi-arrow labels inside any single merged district.

    Returns `(votes_by_lot, peak_by_lot, multi_by_lot)` where `multi_by_lot[lot]` lists `(label, pi, v)` for
    any physical print placed onto `>= 2` distinct lots so `assemble_quarter_regions` can cap each print's
    total vote mass within any single region to `<= 1.0 * v` (conserving exact `0.5 + 0.5 = 1.0` for merged
    street splits while preventing multi-arrow double-counting when two tips fall in the same district)."""
    K = len(rd.names)
    votes_by_lot: dict[int, np.ndarray] = {}
    peak_by_lot: dict[int, np.ndarray] = {}
    multi_by_lot: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    if K == 0 or len(rd.lot) == 0:
        return votes_by_lot, peak_by_lot, multi_by_lot

    by_label: dict[int, tuple[list[int], list[int]]] = {}
    for r in range(len(rd.lot)):
        own_rows, far_rows = by_label.setdefault(int(rd.label[r]), ([], []))
        if bool(rd.far[r]):
            far_rows.append(r)
        else:
            own_rows.append(r)

    for label, (own_rows, far_rows) in by_label.items():
        src_rows = own_rows if own_rows else far_rows
        T = np.zeros(K, dtype=np.float64)
        for r in src_rows:
            T[rd.code[r]] = max(T[rd.code[r]], float(rd.trust[r]))
        top = int(np.argmax(T))
        q_cal = float(np.clip(T[top], 1e-3, 1.0 - 1e-3))
        v = np.zeros(K, dtype=np.float64)
        v[top] = q_cal
        rest_sum = float(T.sum() - T[top])
        if rest_sum > 1e-9:
            rest = T.copy()
            rest[top] = 0.0
            v += (1.0 - q_cal) * (rest / rest_sum)

        own = int(rd.lot[src_rows[0]])
        where: list[tuple[int, float]] = [(own, 1.0)]
        is_street_split = False
        if own_rows and options is not None and label in options:
            stay = [o for o in options[label] if o[2]]
            if stay and stay[0][0] == own:
                where = [(int(o[0]), float(o[1])) for o in options[label]]
        elif own_rows and far_rows:
            opp = int(rd.lot[far_rows[0]])
            if opp != own:
                # Split one physical street-printed label cleanly 50/50 across both facing lots (no double-counting!)
                where = [(own, 0.5), (opp, 0.5)]
                is_street_split = True

        valid_where = [(lot_i, pi) for lot_i, pi in where if pi > 1e-4 and 0 <= lot_i < n_lots]
        track_multi = len(valid_where) >= 2 and sum(pi for _, pi in valid_where) > 1.0 + 1e-6
        for lot_i, pi in valid_where:
            cur = votes_by_lot.get(lot_i)
            if cur is None:
                votes_by_lot[lot_i] = pi * v
            else:
                cur += pi * v
            if track_multi:
                multi_by_lot.setdefault(lot_i, []).append((int(label), float(pi), v))
            # Street-split labels keep full reading confidence `v` on both facing sides;
            # arrow tips weight peak confidence by `pi * v` so a coin-flip 0.50 tip never becomes a hard anchor.
            if is_street_split or pi >= 0.5:
                pk_val = v if is_street_split else (pi * v)
                pk = peak_by_lot.get(lot_i)
                if pk is None:
                    peak_by_lot[lot_i] = pk_val.copy()
                else:
                    np.maximum(pk, pk_val, out=pk)
    return votes_by_lot, peak_by_lot, multi_by_lot


def _collect_lot_votes(
    n_lots: int,
    rd,
    options: dict | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Aggregate per-lot label votes and peak single-print confidence (see `_collect_lot_votes_with_multi`)."""
    v_by, pk_by, _ = _collect_lot_votes_with_multi(n_lots, rd, options)
    return v_by, pk_by


def assemble_quarter_regions(
    n_lots: int,
    a: np.ndarray,
    b: np.ndarray,
    odds: np.ndarray,
    rd,
    options: dict | None = None,
    *,
    premerge_odds: float = DEFAULT_PREMERGE_ODDS,
    merge_cutoff: float = DEFAULT_MERGE_CUTOFF,
    conflict_override_odds: float = DEFAULT_CONFLICT_OVERRIDE_ODDS,
    anchor_conf: float = DEFAULT_ANCHOR_CONF,
    min_region_vote: float = DEFAULT_MIN_REGION_VOTE,
    lot_mapped: np.ndarray | None = None,
    log=print,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Flood-free average-linkage wall-bounded region assembly.

    Returns `(pred_idx, posterior, region_id, names)` where `names[-1] == UNKNOWN_CODE` marks bounded districts
    that have no supporting printed label (never flooded from outside their walls) as well as any unmapped
    parcels (`lot_mapped[i] == False`, e.g. from a missing sheet — never allowed to conduct floods)."""
    t0 = time.perf_counter()
    K = len(rd.names)
    names = list(rd.names) + [UNKNOWN_CODE]
    unk_idx = K
    if K == 0 or n_lots == 0:
        return (
            np.full(n_lots, unk_idx, dtype=np.int32),
            np.zeros(n_lots, dtype=np.float32),
            np.arange(n_lots, dtype=np.int32),
            names,
        )

    mapped_mask = np.asarray(lot_mapped, dtype=bool) if lot_mapped is not None else None
    if mapped_mask is not None and len(mapped_mask) != n_lots:
        raise ValueError(f"lot_mapped length {len(mapped_mask)} != n_lots {n_lots}")

    votes_by_lot, peak_by_lot, multi_by_lot = _collect_lot_votes_with_multi(n_lots, rd, options)
    if mapped_mask is not None:
        for d in (votes_by_lot, peak_by_lot, multi_by_lot):
            for li in [k for k in d if not mapped_mask[k]]:
                del d[li]

    # Fast pre-merge of guaranteed interior edges (`odds <= min(premerge_odds, conflict_override_odds)`),
    # skipping any edge touching a labeled parcel or unmapped missing-sheet parcel!
    eff_pre = min(float(premerge_odds), float(conflict_override_odds))
    if len(a):
        has_lbl = np.zeros(n_lots, dtype=bool)
        if votes_by_lot:
            has_lbl[np.fromiter(votes_by_lot.keys(), dtype=np.int64)] = True
        pair_ok = (mapped_mask[a] & mapped_mask[b]) if mapped_mask is not None else np.ones(len(a), dtype=bool)
        pre = pair_ok & (odds <= eff_pre) & (~has_lbl[a]) & (~has_lbl[b])
        _, init_reg = connected_components(
            coo_matrix((np.ones(int(pre.sum()), dtype=np.int8), (a[pre], b[pre])), shape=(n_lots, n_lots)),
            directed=False,
        )
    else:
        init_reg = np.arange(n_lots, dtype=np.int32)
    R = int(init_reg.max()) + 1

    # Aggregate votes and peak single-print confidence onto initial super-parcels (capping multi-arrow mass <= 1.0)
    reg_votes: dict[int, np.ndarray] = {}
    reg_peak: dict[int, np.ndarray] = {}
    reg_multi: dict[int, dict[int, tuple[float, np.ndarray]]] = {}
    for lot_i, v in votes_by_lot.items():
        r = int(init_reg[lot_i])
        cur = reg_votes.get(r)
        if cur is None:
            reg_votes[r] = v.copy()
        else:
            cur += v
    for lot_i, entries in multi_by_lot.items():
        r = int(init_reg[lot_i])
        rm = reg_multi.setdefault(r, {})
        for lbl_i, pi_i, v_i in entries:
            prev = rm.get(lbl_i)
            if prev is None:
                rm[lbl_i] = (pi_i, v_i)
            else:
                new_pi = min(1.0, prev[0] + pi_i)
                excess = (prev[0] + pi_i) - new_pi
                if excess > 1e-9:
                    reg_votes[r] -= excess * v_i
                rm[lbl_i] = (new_pi, v_i)
    for lot_i, pk in peak_by_lot.items():
        r = int(init_reg[lot_i])
        cur = reg_peak.get(r)
        if cur is None:
            reg_peak[r] = pk.copy()
        else:
            np.maximum(cur, pk, out=cur)

    def region_anchor(r: int) -> int:
        v = reg_votes.get(r)
        if v is None:
            return -1
        s = float(v.sum())
        if s <= 1e-9:
            return -1
        bi = int(np.argmax(v))
        pk = reg_peak.get(r)
        eff = max(float(v[bi]), float(pk[bi]) if pk is not None else 0.0)
        return bi if (eff >= anchor_conf and float(v[bi]) / s >= 0.55) else -1

    # Build region adjacency graph: per pair (u, v), track [sum_odds, edge_count]
    adj: list[dict[int, list]] = [{} for _ in range(R)]
    heap: list[tuple[float, int, int, int]] = []
    if len(a):
        ra, rb = init_reg[a], init_reg[b]
        diff = (ra != rb) & pair_ok
        if diff.any():
            ra_d, rb_d, lo_d = ra[diff], rb[diff], odds[diff].astype(np.float64)
            lo_r = np.minimum(ra_d, rb_d)
            hi_r = np.maximum(ra_d, rb_d)
            keys = lo_r.astype(np.int64) * R + hi_r.astype(np.int64)
            uk, inv = np.unique(keys, return_inverse=True)
            sum_lo = np.bincount(inv, weights=lo_d)
            cnt_e = np.bincount(inv)
            u_r = (uk // R).astype(np.int32)
            v_r = (uk % R).astype(np.int32)
            for u, v, s_lo, c in zip(u_r.tolist(), v_r.tolist(), sum_lo.tolist(), cnt_e.tolist()):
                entry = [s_lo, c]
                adj[u][v] = entry
                adj[v][u] = entry
                m_lo = s_lo / c
                if m_lo < merge_cutoff:
                    heapq.heappush(heap, (m_lo, u, v, c))

    parent = list(range(R))
    alive = [True] * R

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # Average-linkage priority-queue merging with wall & conflicting-label barriers
    n_merges = 0
    while heap:
        m_lo, u, v, c_push = heapq.heappop(heap)
        if m_lo >= merge_cutoff:
            break
        ru, rv = find(u), find(v)
        if ru == rv or not alive[ru] or not alive[rv]:
            continue
        cur = adj[ru].get(rv)
        if cur is None or cur[1] != c_push:
            continue
        real_m = cur[0] / cur[1]
        if real_m >= merge_cutoff:
            continue

        au, av = region_anchor(ru), region_anchor(rv)
        if au >= 0 and av >= 0 and au != av and real_m > conflict_override_odds:
            continue

        if len(adj[ru]) < len(adj[rv]):
            ru, rv = rv, ru
        parent[rv] = ru
        alive[rv] = False
        n_merges += 1

        vv = reg_votes.pop(rv, None)
        if vv is not None:
            vu = reg_votes.get(ru)
            if vu is None:
                reg_votes[ru] = vv
            else:
                vu += vv
        pv = reg_peak.pop(rv, None)
        if pv is not None:
            pu = reg_peak.get(ru)
            if pu is None:
                reg_peak[ru] = pv
            else:
                np.maximum(pu, pv, out=pu)
        mv = reg_multi.pop(rv, None)
        if mv is not None:
            mu = reg_multi.get(ru)
            if mu is None:
                reg_multi[ru] = mv
            else:
                for lbl_i, (pi_v, v_i) in mv.items():
                    prev = mu.get(lbl_i)
                    if prev is None:
                        mu[lbl_i] = (pi_v, v_i)
                    else:
                        new_pi = min(1.0, prev[0] + pi_v)
                        excess = (prev[0] + pi_v) - new_pi
                        if excess > 1e-9 and ru in reg_votes:
                            reg_votes[ru] -= excess * v_i
                        mu[lbl_i] = (new_pi, v_i)

        adj[ru].pop(rv, None)
        nbrs_v = adj[rv]
        adj[rv] = {}
        for nb, sc in nbrs_v.items():
            if nb == ru or not alive[nb]:
                continue
            adj[nb].pop(rv, None)
            ex = adj[ru].get(nb)
            if ex is None:
                new_sc = [sc[0], sc[1]]
                adj[ru][nb] = new_sc
                adj[nb][ru] = new_sc
            else:
                ex[0] += sc[0]
                ex[1] += sc[1]
                new_sc = ex
                adj[nb][ru] = new_sc
            nm = new_sc[0] / new_sc[1]
            if nm < merge_cutoff:
                heapq.heappush(heap, (nm, ru, nb, new_sc[1]))

    roots = np.array([find(r) for r in range(R)], dtype=np.int32)
    lot_root = roots[init_reg]
    uniq_roots, reg_id = np.unique(lot_root, return_inverse=True)
    n_final = len(uniq_roots)

    reg_pred = np.full(n_final, unk_idx, dtype=np.int32)
    reg_post = np.zeros(n_final, dtype=np.float32)
    for fi, r in enumerate(uniq_roots.tolist()):
        v = reg_votes.get(int(r))
        if v is None:
            continue
        tot = float(v.sum())
        if tot <= 1e-9:
            continue
        bi = int(np.argmax(v))
        pk = reg_peak.get(int(r))
        eff = max(float(v[bi]), float(pk[bi]) if pk is not None else 0.0)
        if eff < min_region_vote:
            continue
        reg_pred[fi] = bi
        reg_post[fi] = float(v[bi] / (tot + 0.25))

    pred = reg_pred[reg_id]
    post = reg_post[reg_id]
    if mapped_mask is not None:
        pred = np.where(mapped_mask, pred, unk_idx)
        post = np.where(mapped_mask, post, 0.0)
    n_unk = int((pred == unk_idx).sum())
    # Deterministic log line (no wall-clock time so `runs/{run}-{q}.log` is byte-identical across runs)
    log(
        f"bounded districts: {R:,} -> {n_final:,} ({n_merges:,} merges); "
        f"assigned {n_lots - n_unk:,} ({100.0 * (n_lots - n_unk) / n_lots:.1f}%), UNKNOWN {n_unk:,}"
    )
    return pred, post, reg_id.astype(np.int32), names


def _apply_review_overrides(
    pred: np.ndarray,
    post: np.ndarray,
    names: list[str],
    blklots: np.ndarray,
    constraints: list[reviews.ReviewConstraint],
) -> tuple[np.ndarray, np.ndarray, list[str], int]:
    """Apply committed human review overrides (`block`, `blklot`, `district`) directly to assembled codes."""
    if not constraints:
        return pred, post, names, 0
    out_p = pred.copy()
    out_po = post.copy()
    out_names = list(names)
    c2i = {c: i for i, c in enumerate(out_names)}
    blklots_arr = np.asarray(blklots, dtype=str)
    touched = np.zeros(len(pred), dtype=bool)
    for rc in constraints:
        code = rc.code.strip()
        if not code:
            continue
        if code not in c2i:
            c2i[code] = len(out_names)
            out_names.append(code)
        ci = c2i[code]
        hits = reviews.resolve_constraint_lots(rc, blklots_arr)
        if len(hits):
            out_p[hits] = ci
            out_po[hits] = 1.0
            touched[hits] = True
    return out_p, out_po, out_names, int(touched.sum())


def _load_lot_mapped(n_lots: int) -> np.ndarray | None:
    """Return bool mask `(n_lots,)` of lots touched by at least one mapped sheet pixel in `page/sheets.png`."""
    sheets_png = paths.PAGE_DIR / "sheets.png"
    if not sheets_png.is_file():
        _LOG.warning("missing %s; skipping missing-sheet unmapped lot isolation", sheets_png)
        return None
    import cv2
    sh_im = cv2.imread(str(sheets_png), cv2.IMREAD_GRAYSCALE)
    if sh_im is None:
        _LOG.warning("unreadable %s; skipping missing-sheet unmapped lot isolation", sheets_png)
        return None
    L = lots_mod.load_lots()
    if sh_im.shape != L.lot.shape:
        _LOG.warning("shape mismatch between %s %s and lots raster %s; skipping unmapped lot isolation", sheets_png, sh_im.shape, L.lot.shape)
        return None
    lot_mapped = np.zeros(n_lots, dtype=bool)
    cov = L.lot[(L.lot >= 0) & (L.lot < n_lots) & (sh_im > 0)]
    if len(cov):
        lot_mapped[cov] = True
    return lot_mapped


def assemble_quarter(
    run: str,
    q: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
    keep_costs: bool = False,
    folder: Path | None = None,
    lot_mapped: np.ndarray | None | object = _UNSET,
) -> None:
    """Assemble the city with holdout `q`'s inputs and write `runs/{run}-{q}.npz` into `folder`."""
    check_run(run, walls_dir, true_borders)
    folder = Path(folder or runs.assemble_dir(run))
    lines: list[str] = []

    def log(s: str) -> None:
        line = f"{q}: {s}"
        lines.append(line)
        print(line, flush=True)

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
    constraints = reviews.load_reviews(paths.SERIES)
    log(
        f"readings {len(rd.lot):,} on {len(np.unique(rd.lot)):,} lots "
        f"(arrow options {len(options):,}, reviews {len(constraints):,})"
    )

    if lot_mapped is _UNSET:
        lot_mapped = _load_lot_mapped(C.n)
    lm_arr = lot_mapped if isinstance(lot_mapped, np.ndarray) else None
    if lm_arr is not None:
        n_uncov = int((~lm_arr).sum())
        if n_uncov:
            log(f"unmapped lots (missing sheet coverage): {n_uncov:,} isolated as {UNKNOWN_CODE}")

    pred, post, reg_id, names = assemble_quarter_regions(C.n, C.a, C.b, odds, rd, options, lot_mapped=lm_arr, log=log)
    pred, post, names, n_rev = _apply_review_overrides(
        pred, post, names, C.lots["blklot"].astype(str).values, constraints
    )
    if n_rev:
        log(f"applied {n_rev:,} human review parcel overrides")

    # Save per-quarter assembled run (`names`, `pred`, `posterior`, `region_id`)
    f_out = run_file(run, f"-{q}", folder)
    f_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f_out, pred=pred, names=np.asarray(names), posterior=post, region_id=reg_id)

    if keep_costs and paths.is_2000():
        K = len(names)
        U = np.zeros((C.n, K), dtype=np.float64)
        if len(rd.names):
            U_rd, _, _ = E.label_costs(C.n, len(rd.names), rd, options, 1.0)
            U[:, : len(rd.names)] = U_rd
        ix = {c: i for i, c in enumerate(names)}
        t_codes = np.array([ix.get(c, -1) for c in C.table], dtype=np.int64)
        np.savez_compressed(
            run_file(run, f"-{q}-costs", folder),
            U=U.astype(np.float32),
            odds=odds.astype(np.float32),
            codes=pred,
            names=np.asarray(names),
            table_codes=t_codes,
            lot=rd.lot,
            code=rd.code,
            trust=rd.trust,
        )
    log("done")
    run_file(run, f"-{q}", folder).with_suffix(".log").write_text("\n".join(lines) + "\n")


def join(run: str, folder: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Assemble the whole city by taking every lot's code & posterior from the quarter that held it out."""
    C = city()
    part_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    for q in paths.QUARTERS:
        with np.load(run_file(run, f"-{q}", folder), allow_pickle=True) as P:
            part_data[q] = (
                P["names"].astype(str),
                P["pred"].copy(),
                P["posterior"].astype(np.float32) if "posterior" in P.files else None,
            )
    names = sorted({str(c) for q_names, _, _ in part_data.values() for c in q_names})
    ix = {c: i for i, c in enumerate(names)}
    pred = np.full(C.n, -1, dtype=np.int32)
    post = np.zeros(C.n, dtype=np.float32)
    for qi, q in enumerate(paths.QUARTERS):
        q_names, q_pred, q_post = part_data[q]
        m = C.quarter == qi
        pred[m] = np.array([ix[c] for c in q_names[q_pred[m]]], dtype=np.int32)
        if q_post is not None:
            post[m] = q_post[m]
    f_out = run_file(run, folder=folder)
    f_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f_out, pred=pred, names=np.asarray(names), posterior=post)
    print(f"joined: {f_out}", flush=True)
    return np.asarray(names)[pred], post


def assemble_all(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
    keep_costs: bool = False,
    folder: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run all 4 held-out quarters (fast in-process, <1s total) and join into `runs/{run}.npz`."""
    check_run(run, walls_dir, true_borders)
    folder = Path(folder or runs.assemble_dir(run))
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    lot_mapped = _load_lot_mapped(city().n)
    t0 = time.perf_counter()
    for q in paths.QUARTERS:
        assemble_quarter(run, q, walls_dir=walls_dir, true_borders=true_borders, keep_costs=keep_costs, folder=folder, lot_mapped=lot_mapped)
    print(f"assembled 4 quarters in {time.perf_counter() - t0:.2f}s", flush=True)
    return join(run, folder)


def _write_line_review_queue(folder: Path, pred_codes: np.ndarray) -> int:
    """Rank assembled bounded districts for human review (UNKNOWN districts first, then conflicts/weak support)."""
    C = city()
    if C.n == 0:
        reviews.write_review_queue(folder, paths.SERIES, [], ink_path=paths.PAGE_DIR / "ink.png")
        return 0
    same = pred_codes[C.a] == pred_codes[C.b]
    _, pdist = connected_components(
        coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (C.a[same], C.b[same])), shape=(C.n, C.n)),
        directed=False,
    )
    n_pd = int(pdist.max()) + 1
    sup_cnt = np.zeros(n_pd, dtype=np.float64)
    con_cnt = np.zeros(n_pd, dtype=np.float64)
    conflict_codes: dict[int, list[str]] = {}

    vocab = table_vocabulary(C.lots, paths.SERIES) if paths.is_2000() else None
    rd = readings("nw", vocab)
    for lot_i, c_i, tr, far in zip(rd.lot, rd.code, rd.trust, rd.far):
        if far or lot_i < 0 or lot_i >= C.n:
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


def assemble_and_report(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
) -> dict:
    """Assemble `paths.SERIES` cleanly and write `runs/{run}.npz`, `report.json`, and `review_queue.{json,html}`."""
    if paths.SERIES in paths.PATTERN_SERIES:
        from sfzmaps.zonereader.pattern import infer as pinfer
        return pinfer.solve_pattern_series(paths.SERIES, out_dir=runs.assemble_dir(run))

    from sfzmaps.zonereader import holes, report

    check_run(run, walls_dir, true_borders)
    target = runs.assemble_dir(run)
    threads.warn_unless_pinned(logging.getLogger(__name__), "the assemble and report")
    folder = runs.fresh_folder(target)

    assembled_codes, chance = assemble_all(
        run, walls_dir=walls_dir, true_borders=true_borders, keep_costs=paths.is_2000(), folder=folder
    )
    flagged = _write_line_review_queue(folder, assembled_codes)
    n_unknown = int((assembled_codes == UNKNOWN_CODE).sum())

    if not paths.is_2000():
        found = {
            "run": run,
            "series": paths.SERIES,
            "reader": "WallMapNet+ZoneSpotter+Assemble",
            "flagged_districts": flagged,
            "unknown_lots": n_unknown,
            "posterior_mean": round(float(chance[assembled_codes != UNKNOWN_CODE].mean()), 4)
            if (assembled_codes != UNKNOWN_CODE).any() else 0.0,
            "codes": dict(Counter(assembled_codes.tolist()).most_common()),
        }
        (folder / "report.json").write_text(json.dumps(found, indent=1) + "\n")
        runs.replace_folder(folder, target)
        return found

    rows = holes.causes(run, folder)
    holes.write_data_errors(holes.data_errors(rows), assembled_codes, folder)
    found = report.build_report(
        run,
        {"reader": "ArrowNet+Assemble", "flagged_districts": flagged, "unknown_lots": n_unknown},
        dict(Counter(r["cause"] for r in rows)),
        walls_dir,
        folder,
    )
    report.write_report(found, folder)
    runs.replace_folder(folder, target)
    return found
