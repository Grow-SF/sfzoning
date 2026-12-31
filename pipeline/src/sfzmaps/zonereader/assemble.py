"""Assembling the city across all 18 historic maps (`sfzmaps zonereader assemble`):
  - Pattern maps (`1921`, `1929`, `1935`, `1948`): delegates to `pattern.infer.solve_pattern_series`
    (held-out `PatternNet` posteriors + tightly gated temporal consistency + boundary-aware MRF + reviews).
  - Line zoning & height maps (`1960`..`2000-digital-zoning`, `1980-1990-height`..`2000-digital-height`):
    **cliff-free Bayesian hierarchical wall-bounded region assembly** (`assemble_quarter_regions`):
      1. Aggregate calibrated `ZoneSpotter` + `ArrowNet` label votes and per-lot negative log-likelihoods
         (`energy.label_costs`) onto parcels.
      2. Pure average-linkage priority-queue merging directly from single parcels (no single-linkage pre-merge,
         which would let one split-parcel wormhole collapse adjacent districts before average-linkage sees the
         walls around it). Each candidate merge `(u, v)` is scored continuously by combining the mean shared-border
         `WallMapNet` log-odds with the Heller–Ghahramani Bayesian Hierarchical Clustering log Bayes factor
         against merging conflicting label evidence:
           `score(u, v) = (sum_lo / cnt) + bf_weight * max(0, BF_diff_same(u, v)) / sqrt(cnt)`
         merging while `score(u, v) < DEFAULT_MERGE_CUTOFF`.
      3. Assign each bounded district strictly from its own internal + leader-pointed label votes.  Bounded
         districts with no supporting prints are marked `UNKNOWN` (and ranked at the top of `review_queue.{json,html}`)
         rather than silently flooded by a neighbor.
"""
from __future__ import annotations

import heapq
import json
import logging
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp

from sfzmaps import threads
from sfzmaps.zonereader import energy as E, lots as lots_mod, paths, reviews, runs, sublots as sublots_mod, temporal
from sfzmaps.zonereader.city import UNREAD_ODDS, base_wall_odds, city, load_run, run_file, wall_odds
from sfzmaps.zonereader.codes import table_vocabulary
from sfzmaps.zonereader.labels import arrow_options, readings

_LOG = logging.getLogger(__name__)
_UNSET = object()

UNKNOWN_CODE = "UNKNOWN"
TRUE_BORDER_ODDS = 6.0
DEFAULT_MERGE_CUTOFF = -1.0          # stop merging when effective wall+label log-odds >= -1.0 (p >= 0.27)
DEFAULT_BF_WEIGHT = 1.0              # weight on the BHC log Bayes factor against merging conflicting labels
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


def _load_sublots_and_table(walls_dir: Path | None = None):
    """Load wall-split `(SubLots, subtable)` from `walls_dir` (falling back to identity unsplit `lots`)."""
    if sublots_mod.has_sublots(walls_dir=walls_dir):
        return sublots_mod.load_sublots(walls_dir=walls_dir), sublots_mod.load_subtable(walls_dir=walls_dir)
    sub = sublots_mod.identity_sublots(lots_mod.load_lots())
    sub_table = sublots_mod.load_subtable(walls_dir=walls_dir)
    return sub, sub_table


def _blended_wall_odds(
    q: str,
    walls_dir: Path | None = None,
    sub: sublots_mod.SubLots | None = None,
    nbr_sublots: dict[str, sublots_mod.SubLots] | None = None,
) -> np.ndarray:
    """Load quarter `q` wall log-odds for `paths.SERIES`, applying uncertainty-gated temporal blending
    with chronologically adjacent series' wall files if present (aligning heterogeneous sub-parcel graphs)."""
    if walls_dir is not None:
        return wall_odds(q, walls_dir)
    lo_raw = _load_raw_wall_odds(q, None)
    nbrs = []
    for nb in paths.temporal_neighbours(paths.SERIES):
        nf = paths.zonereader_dir(nb) / "walls" / f"walls_{q}.npz"
        if not nf.is_file():
            continue
        arr = _load_raw_wall_odds(q, nf.parent)
        nb_sub = nbr_sublots.get(nb) if nbr_sublots is not None else (
            sublots_mod.load_sublots(nb) if sublots_mod.has_sublots(nb) else None
        )
        if sub is not None and nb_sub is not None:
            nbrs.append(temporal.map_neighbour_walls(sub, nb_sub, arr))
        elif len(arr) == len(lo_raw):
            nbrs.append(arr)
    blended = temporal.blend_walls(lo_raw, nbrs)
    return np.nan_to_num(blended, nan=UNREAD_ODDS)


def _print_nll(pi: float, prob: np.ndarray, k: int) -> np.ndarray:
    """Negative log-likelihood vector `-log(pi * P + (1 - pi) / K)` for one physical print at placement mass `pi`."""
    return -np.log(pi * prob + (1.0 - pi) / k)


def _collect_lot_evidence(
    n_lots: int,
    rd,
    options: dict | None = None,
) -> tuple[
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, list[tuple[int, float, np.ndarray]]],
    dict[int, np.ndarray],
    dict[int, dict[int, tuple[float, np.ndarray]]],
]:
    """Aggregate out-of-fold calibrated `ZoneSpotter` + `ArrowNet` label votes and negative log-likelihoods onto
    parcels without double-counting street-printed or multi-arrow labels inside any single merged district.

    Returns `(votes_by_lot, peak_by_lot, multi_by_lot, nll_by_lot, multi_nll_by_lot)`:
      - `multi_by_lot[lot]` tracks `(label, pi, v)` for prints with `sum(pi) > 1.0` so `reg_votes` caps vote mass
        at `<= 1.0 * v` per physical print inside any merged region.
      - `nll_by_lot[lot]` holds the sparse per-lot NLL vector (no dense `(n_lots, K)` allocation), and
        `multi_nll_by_lot[lot]` tracks `(pi, P)` for EVERY print placed on `>= 2` lots (both multi-arrow prints
        and 50/50 street splits) so merging two halves of one print replaces their separate terms with a single
        `-log(min(1.0, pi_sum) * P + (1 - min(1.0, pi_sum)) / K)` term — preventing `K^2` or multi-tip inflation."""
    K = len(rd.names)
    votes_by_lot: dict[int, np.ndarray] = {}
    peak_by_lot: dict[int, np.ndarray] = {}
    multi_by_lot: dict[int, list[tuple[int, float, np.ndarray]]] = {}
    nll_by_lot: dict[int, np.ndarray] = {}
    multi_nll_by_lot: dict[int, dict[int, tuple[float, np.ndarray]]] = {}
    if K == 0 or len(rd.lot) == 0:
        return votes_by_lot, peak_by_lot, multi_by_lot, nll_by_lot, multi_nll_by_lot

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
            rest_v = T.copy()
            rest_v[top] = 0.0
            v += (1.0 - q_cal) * (rest_v / rest_sum)

        # Full probability distribution `P` matching `energy.label_costs` (smooth uniform floor so no code is 0).
        rest_p = T.copy()
        rest_p[top] = 0.0
        rest_p = (rest_p + 1.0 / K) / (float(rest_p.sum()) + 1.0)
        P = (1.0 - q_cal) * rest_p
        P[top] += q_cal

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

        # Deduplicate placements onto the same lot (capping total placement mass on one lot at 1.0).
        pi_per_lot: dict[int, float] = {}
        for lot_i, pi in where:
            if pi > 1e-4 and 0 <= lot_i < n_lots:
                pi_per_lot[lot_i] = min(1.0, pi_per_lot.get(lot_i, 0.0) + pi)
        valid_where = list(pi_per_lot.items())
        if not valid_where:
            continue

        track_multi_vote = len(valid_where) >= 2 and sum(pi for _, pi in valid_where) > 1.0 + 1e-6
        track_multi_nll = len(valid_where) >= 2
        for lot_i, pi in valid_where:
            cur = votes_by_lot.get(lot_i)
            if cur is None:
                votes_by_lot[lot_i] = pi * v
            else:
                cur += pi * v
            if track_multi_vote:
                multi_by_lot.setdefault(lot_i, []).append((int(label), float(pi), v))

            nll = _print_nll(pi, P, K)
            cur_l = nll_by_lot.get(lot_i)
            if cur_l is None:
                nll_by_lot[lot_i] = nll
            else:
                cur_l += nll
            if track_multi_nll:
                multi_nll_by_lot.setdefault(lot_i, {})[int(label)] = (float(pi), P)

            # Street-split labels keep full reading confidence `v` on both facing sides;
            # arrow tips weight peak confidence by `pi * v` so a coin-flip 0.50 tip never becomes a hard anchor.
            if is_street_split or pi >= 0.5:
                pk_val = v if is_street_split else (pi * v)
                pk = peak_by_lot.get(lot_i)
                if pk is None:
                    peak_by_lot[lot_i] = pk_val.copy()
                else:
                    np.maximum(pk, pk_val, out=pk)
    return votes_by_lot, peak_by_lot, multi_by_lot, nll_by_lot, multi_nll_by_lot


def _collect_lot_votes(
    n_lots: int,
    rd,
    options: dict | None = None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Aggregate per-lot label votes and peak single-print confidence (see `_collect_lot_evidence`)."""
    v_by, pk_by, _, _, _ = _collect_lot_evidence(n_lots, rd, options)
    return v_by, pk_by


def assemble_quarter_regions(
    n_lots: int,
    a: np.ndarray,
    b: np.ndarray,
    odds: np.ndarray,
    rd,
    options: dict | None = None,
    *,
    merge_cutoff: float = DEFAULT_MERGE_CUTOFF,
    bf_weight: float = DEFAULT_BF_WEIGHT,
    min_region_vote: float = DEFAULT_MIN_REGION_VOTE,
    lot_mapped: np.ndarray | None = None,
    log=print,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Cliff-free Bayesian hierarchical wall-bounded region assembly.

    Merges adjacent parcel regions in priority order by combining mean shared-border `WallMapNet` log-odds with
    the Heller–Ghahramani log Bayes factor against merging conflicting label log-likelihoods (`sqrt(cnt)` reflects
    sublinear effective degrees of freedom along spatially correlated parcel borders):

        score(u, v) = (sum_lo / cnt) + bf_weight * max(0, BF_diff_same(u, v)) / sqrt(cnt)

    Returns `(pred_idx, posterior, region_id, names)` where `names[-1] == UNKNOWN_CODE` marks bounded districts
    that have no supporting printed label (never flooded from outside their walls) as well as any unmapped
    parcels (`lot_mapped[i] == False`, e.g. from a missing sheet — never allowed to conduct floods)."""
    if bf_weight < 0.0:
        raise ValueError(f"bf_weight must be >= 0, got {bf_weight}")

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

    votes_by_lot, peak_by_lot, multi_by_lot, nll_by_lot, multi_nll_by_lot = _collect_lot_evidence(n_lots, rd, options)
    if mapped_mask is not None:
        for d in (votes_by_lot, peak_by_lot, multi_by_lot, nll_by_lot, multi_nll_by_lot):
            for li in [k for k in d if not mapped_mask[k]]:
                del d[li]

    reg_votes: dict[int, np.ndarray] = {li: v.copy() for li, v in votes_by_lot.items()}
    reg_peak: dict[int, np.ndarray] = {li: pk.copy() for li, pk in peak_by_lot.items()}
    reg_multi: dict[int, dict[int, tuple[float, np.ndarray]]] = {}
    for lot_i, entries in multi_by_lot.items():
        rm = reg_multi.setdefault(lot_i, {})
        for lbl_i, pi_i, v_i in entries:
            prev = rm.get(lbl_i)
            if prev is None:
                rm[lbl_i] = (pi_i, v_i)
            else:
                new_pi = min(1.0, prev[0] + pi_i)
                excess = (prev[0] + pi_i) - new_pi
                if excess > 1e-9:
                    reg_votes[lot_i] -= excess * v_i
                rm[lbl_i] = (new_pi, v_i)

    # Sparse per-region NLL vectors + multi-lot print deduplication for the continuous BHC conflict Bayes factor.
    reg_L: dict[int, np.ndarray] = {}
    reg_lse: dict[int, float] = {}
    reg_multi_L: dict[int, dict[int, tuple[float, np.ndarray]]] = {}
    log_k = math.log(K)
    if bf_weight > 0.0:
        for li, vec in nll_by_lot.items():
            v_min = float(vec.min())
            if float(vec.max()) - v_min > 1e-9:
                shifted = vec - v_min
                reg_L[li] = shifted
                reg_lse[li] = float(logsumexp(-shifted))
                if li in multi_nll_by_lot:
                    reg_multi_L[li] = dict(multi_nll_by_lot[li])

    def merge_score(u: int, v: int, s_lo: float, c: int) -> float:
        m_lo = s_lo / c
        # Fast path: since the conflict Bayes factor penalty is >= 0, a border already >= merge_cutoff can never pass.
        if bf_weight <= 0.0 or m_lo >= merge_cutoff:
            return m_lo
        lu = reg_L.get(u)
        if lu is None:
            return m_lo
        lv = reg_L.get(v)
        if lv is None:
            return m_lo
        bf = reg_lse[u] + reg_lse[v] - float(logsumexp(-(lu + lv))) - log_k
        return m_lo + (bf_weight * bf / math.sqrt(c)) if bf > 0.0 else m_lo

    # Build parcel adjacency graph: per pair (u, v), track [sum_odds, edge_count]
    R = n_lots
    adj: list[dict[int, list]] = [{} for _ in range(R)]
    lbl_ver = [0] * R
    heap: list[tuple[float, int, int, int, int, int]] = []
    if len(a):
        pair_ok = (mapped_mask[a] & mapped_mask[b]) if mapped_mask is not None else np.ones(len(a), dtype=bool)
        diff = (a != b) & pair_ok
        if diff.any():
            a_d, b_d, lo_d = a[diff], b[diff], odds[diff].astype(np.float64)
            lo_r = np.minimum(a_d, b_d)
            hi_r = np.maximum(a_d, b_d)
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
                sc_val = merge_score(u, v, s_lo, c)
                if sc_val < merge_cutoff:
                    heapq.heappush(heap, (sc_val, u, v, c, 0, 0))

    parent = list(range(R))
    alive = [True] * R

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def push_edge(x: int, y: int, entry: list) -> None:
        if x > y:
            x, y = y, x
        sc_val = merge_score(x, y, entry[0], entry[1])
        if sc_val < merge_cutoff:
            heapq.heappush(heap, (sc_val, x, y, entry[1], lbl_ver[x], lbl_ver[y]))

    # Priority-queue Bayesian average-linkage merging from single parcels
    n_merges = 0
    while heap:
        sc_push, u, v, c_push, vu_push, vv_push = heapq.heappop(heap)
        if sc_push >= merge_cutoff:
            break
        if not alive[u] or not alive[v]:
            continue
        cur = adj[u].get(v)
        if cur is None or cur[1] != c_push:
            continue
        if lbl_ver[u] != vu_push or lbl_ver[v] != vv_push:
            push_edge(u, v, cur)
            continue

        ru, rv = u, v
        if len(adj[ru]) < len(adj[rv]):
            ru, rv = rv, ru
        parent[rv] = ru
        alive[rv] = False
        n_merges += 1

        lv = reg_L.pop(rv, None)
        reg_lse.pop(rv, None)
        mlv = reg_multi_L.pop(rv, None)
        lbl_changed = lv is not None
        if lv is not None:
            lu = reg_L.get(ru)
            if lu is None:
                reg_L[ru] = lv
                if mlv is not None:
                    reg_multi_L[ru] = mlv
            else:
                lu += lv
                if mlv is not None:
                    mlu = reg_multi_L.get(ru)
                    if mlu is None:
                        reg_multi_L[ru] = mlv
                    else:
                        # Replace duplicate physical-print NLL terms (merged street splits or multi-arrow tips)
                        # with a single capped term at `min(1.0, old_pi + pi_v)`.
                        for lbl_i, (pi_v, p_vec) in mlv.items():
                            prev = mlu.get(lbl_i)
                            if prev is None:
                                mlu[lbl_i] = (pi_v, p_vec)
                            else:
                                old_pi = prev[0]
                                new_pi = min(1.0, old_pi + pi_v)
                                lu -= _print_nll(old_pi, p_vec, K) + _print_nll(pi_v, p_vec, K)
                                lu += _print_nll(new_pi, p_vec, K)
                                mlu[lbl_i] = (new_pi, p_vec)
                lu -= float(lu.min())
            reg_lse[ru] = float(logsumexp(-reg_L[ru]))
            lbl_ver[ru] += 1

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
        updated_nbrs: set[int] = set()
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
            push_edge(ru, nb, new_sc)
            updated_nbrs.add(nb)

        # If `ru`'s label likelihood changed, refresh existing labeled neighbors whose border is below cutoff.
        if lbl_changed:
            for nb, sc in adj[ru].items():
                if nb not in updated_nbrs and nb in reg_L and alive[nb] and (sc[0] / sc[1]) < merge_cutoff:
                    push_edge(ru, nb, sc)

    roots = np.array([find(r) for r in range(R)], dtype=np.int32)
    uniq_roots, reg_id = np.unique(roots, return_inverse=True)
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


def _load_lot_mapped(n_lots: int, lot_raster: np.ndarray | None = None) -> np.ndarray | None:
    """Return bool mask `(n_lots,)` of (sub-)lots touched by at least one mapped sheet pixel in `page/sheets.png`."""
    sheets_png = paths.PAGE_DIR / "sheets.png"
    if not sheets_png.is_file():
        _LOG.warning("missing %s; skipping missing-sheet unmapped lot isolation", sheets_png)
        return None
    import cv2
    sh_im = cv2.imread(str(sheets_png), cv2.IMREAD_GRAYSCALE)
    if sh_im is None:
        _LOG.warning("unreadable %s; skipping missing-sheet unmapped lot isolation", sheets_png)
        return None
    lr = lot_raster if lot_raster is not None else lots_mod.load_lots().lot
    if sh_im.shape != lr.shape:
        _LOG.warning("shape mismatch between %s %s and lots raster %s; skipping unmapped lot isolation", sheets_png, sh_im.shape, lr.shape)
        return None
    lot_mapped = np.zeros(n_lots, dtype=bool)
    cov = lr[(lr >= 0) & (lr < n_lots) & (sh_im > 0)]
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
    sub: sublots_mod.SubLots | None = None,
    sub_table=None,
    nbr_sublots: dict[str, sublots_mod.SubLots] | None = None,
) -> None:
    """Assemble the city on wall-split sub-parcels with holdout `q`'s inputs and write `runs/{run}-{q}.npz`."""
    check_run(run, walls_dir, true_borders)
    folder = Path(folder or runs.assemble_dir(run))
    lines: list[str] = []

    def log(s: str) -> None:
        line = f"{q}: {s}"
        lines.append(line)
        print(line, flush=True)

    C = city()
    if sub is None or sub_table is None:
        sub, sub_table = _load_sublots_and_table(walls_dir)
    odds = _blended_wall_odds(q, walls_dir, sub=sub, nbr_sublots=nbr_sublots)
    if len(odds) != len(sub.a):
        raise ValueError(
            f"walls_{q}.npz has {len(odds):,} odds for {len(sub.a):,} neighbour pairs: rerun "
            "`sfzmaps zonereader walls` after `sfzmaps zonereader lots`"
        )
    if true_borders:
        both = sub.known[sub.a] & sub.known[sub.b]
        tab_sub = C.table[sub.parent]
        odds = np.where(both, np.where(tab_sub[sub.a] != tab_sub[sub.b], TRUE_BORDER_ODDS, -TRUE_BORDER_ODDS), odds)

    vocab = table_vocabulary(C.lots, paths.SERIES) if paths.is_2000() else None
    rd = readings(q, vocab, lots_=sub)
    options = arrow_options(q, lots_=sub)
    constraints = reviews.load_reviews(paths.SERIES)
    log(
        f"readings {len(rd.lot):,} on {len(np.unique(rd.lot)):,} sub-lots "
        f"(total {sub.n:,}, arrow options {len(options):,}, reviews {len(constraints):,})"
    )

    if lot_mapped is _UNSET:
        lot_mapped = _load_lot_mapped(sub.n, sub.lot)
    lm_arr = lot_mapped if isinstance(lot_mapped, np.ndarray) else None
    if lm_arr is not None:
        n_uncov = int((~lm_arr).sum())
        if n_uncov:
            log(f"unmapped lots (missing sheet coverage): {n_uncov:,} isolated as {UNKNOWN_CODE}")

    pred, post, reg_id, names = assemble_quarter_regions(sub.n, sub.a, sub.b, odds, rd, options, lot_mapped=lm_arr, log=log)
    pred, post, names, n_rev = _apply_review_overrides(
        pred, post, names, sub_table["blklot"].astype(str).values, constraints
    )
    if n_rev:
        log(f"applied {n_rev:,} human review parcel overrides")

    # Save per-quarter assembled run (`names`, `pred`, `posterior`, `region_id`)
    f_out = run_file(run, f"-{q}", folder)
    f_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f_out, pred=pred, names=np.asarray(names), posterior=post, region_id=reg_id)

    if keep_costs and paths.is_2000():
        # `holes.py` diagnoses base April-2000 parcel borders, so project sub-lot predictions onto base lots.
        sub_areas = sub_table.geometry.area.to_numpy(dtype=np.float64)
        base_codes_q, _ = sublots_mod.project_sublots_to_base_lots(
            np.asarray(names)[pred], post, sub.parent, sub_areas, C.n, unknown_code=UNKNOWN_CODE,
        )
        ix = {c: i for i, c in enumerate(names)}
        base_pred_q = np.array([ix[c] for c in base_codes_q], dtype=np.int32)
        base_rd = readings(q, vocab)
        base_opts = arrow_options(q)
        K = len(names)
        U = np.zeros((C.n, K), dtype=np.float64)
        if len(base_rd.names):
            U_rd, _, _ = E.label_costs(C.n, len(base_rd.names), base_rd, base_opts, 1.0)
            for bi, cname in enumerate(base_rd.names):
                if cname in ix:
                    U[:, ix[cname]] = U_rd[:, bi]
        t_codes = np.array([ix.get(c, -1) for c in C.table], dtype=np.int64)
        base_odds_q = base_wall_odds(q, walls_dir)
        rd_codes_mapped = np.array([ix.get(base_rd.names[c], -1) for c in base_rd.code], dtype=np.int64)
        rd_keep = rd_codes_mapped >= 0
        np.savez_compressed(
            run_file(run, f"-{q}-costs", folder),
            U=U.astype(np.float32),
            odds=base_odds_q.astype(np.float32),
            codes=base_pred_q,
            names=np.asarray(names),
            table_codes=t_codes,
            lot=base_rd.lot[rd_keep],
            code=rd_codes_mapped[rd_keep],
            trust=base_rd.trust[rd_keep],
        )
    log("done")
    run_file(run, f"-{q}", folder).with_suffix(".log").write_text("\n".join(lines) + "\n")


def join(
    run: str,
    folder: Path | None = None,
    *,
    sub: sublots_mod.SubLots | None = None,
    sub_table=None,
    walls_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble the whole city by taking every sub-lot's code & posterior from the quarter that held it out,
    plus area-weighted majority `base_pred` / `base_posterior` on base April 2000 lots when sub-parcels exist."""
    part_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    for q in paths.QUARTERS:
        with np.load(run_file(run, f"-{q}", folder), allow_pickle=True) as P:
            part_data[q] = (
                P["names"].astype(str),
                P["pred"].copy(),
                P["posterior"].astype(np.float32) if "posterior" in P.files else None,
            )
    n_part = len(part_data[paths.QUARTERS[0]][1])
    if sub is None and sublots_mod.has_sublots(walls_dir=walls_dir):
        sub_cand, sub_table_cand = _load_sublots_and_table(walls_dir)
        if sub_cand.n == n_part:
            sub, sub_table = sub_cand, sub_table_cand
    if sub is not None:
        n_nodes, quarter = sub.n, sub.quarter
    else:
        C = city()
        n_nodes, quarter = C.n, C.quarter
    names = sorted({str(c) for q_names, _, _ in part_data.values() for c in q_names})
    ix = {c: i for i, c in enumerate(names)}
    pred = np.full(n_nodes, -1, dtype=np.int32)
    post = np.zeros(n_nodes, dtype=np.float32)
    for qi, q in enumerate(paths.QUARTERS):
        q_names, q_pred, q_post = part_data[q]
        m = quarter == qi
        pred[m] = np.array([ix[c] for c in q_names[q_pred[m]]], dtype=np.int32)
        if q_post is not None:
            post[m] = q_post[m]
    sub_codes = np.asarray(names)[pred]

    save_kwargs: dict[str, np.ndarray] = {"pred": pred, "names": np.asarray(names), "posterior": post}
    if sub is not None and sub_table is not None:
        sub_areas = sub_table.geometry.area.to_numpy(dtype=np.float64)
        base_codes, base_post = sublots_mod.project_sublots_to_base_lots(
            sub_codes, post, sub.parent, sub_areas, sub.n_base, unknown_code=UNKNOWN_CODE,
        )
        if UNKNOWN_CODE not in ix and np.any(base_codes == UNKNOWN_CODE):
            names = sorted(set(names) | {UNKNOWN_CODE})
            ix = {c: i for i, c in enumerate(names)}
            pred = np.array([ix[c] for c in sub_codes], dtype=np.int32)
            save_kwargs["pred"] = pred
            save_kwargs["names"] = np.asarray(names)
        base_pred = np.array([ix[c] for c in base_codes], dtype=np.int32)
        save_kwargs["parent_lot"] = sub.parent
        save_kwargs["base_pred"] = base_pred
        save_kwargs["base_posterior"] = base_post if base_post is not None else np.zeros(sub.n_base, dtype=np.float32)

    f_out = run_file(run, folder=folder)
    f_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f_out, **save_kwargs)
    print(f"joined: {f_out}", flush=True)
    return sub_codes, post


def assemble_all(
    run: str,
    walls_dir: Path | None = None,
    true_borders: bool = False,
    keep_costs: bool = False,
    folder: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run all 4 held-out quarters on wall-split sub-parcels and join into `runs/{run}.npz`."""
    check_run(run, walls_dir, true_borders)
    folder = Path(folder or runs.assemble_dir(run))
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    sub, sub_table = _load_sublots_and_table(walls_dir)
    nbr_sublots: dict[str, sublots_mod.SubLots] = {}
    if walls_dir is None:
        for nb in paths.temporal_neighbours(paths.SERIES):
            if sublots_mod.has_sublots(nb):
                nbr_sublots[nb] = sublots_mod.load_sublots(nb)
    lot_mapped = _load_lot_mapped(sub.n, sub.lot)
    t0 = time.perf_counter()
    for q in paths.QUARTERS:
        assemble_quarter(
            run, q, walls_dir=walls_dir, true_borders=true_borders, keep_costs=keep_costs,
            folder=folder, lot_mapped=lot_mapped, sub=sub, sub_table=sub_table, nbr_sublots=nbr_sublots,
        )
    print(f"assembled 4 quarters in {time.perf_counter() - t0:.2f}s", flush=True)
    return join(run, folder, sub=sub, sub_table=sub_table, walls_dir=walls_dir)


def _write_line_review_queue(
    folder: Path,
    pred_codes: np.ndarray,
    *,
    sub: sublots_mod.SubLots | None = None,
    sub_table=None,
    walls_dir: Path | None = None,
) -> int:
    """Rank assembled bounded districts for human review (UNKNOWN districts first, then conflicts/weak support)."""
    if sub is None or sub_table is None:
        sub, sub_table = _load_sublots_and_table(walls_dir)
    if sub.n == 0:
        reviews.write_review_queue(folder, paths.SERIES, [], ink_path=paths.PAGE_DIR / "ink.png")
        return 0
    same = pred_codes[sub.a] == pred_codes[sub.b]
    _, pdist = connected_components(
        coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (sub.a[same], sub.b[same])), shape=(sub.n, sub.n)),
        directed=False,
    )
    n_pd = int(pdist.max()) + 1
    sup_cnt = np.zeros(n_pd, dtype=np.float64)
    con_cnt = np.zeros(n_pd, dtype=np.float64)
    conflict_codes: dict[int, list[str]] = {}

    vocab = table_vocabulary(city().lots, paths.SERIES) if paths.is_2000() else None
    rd = readings("nw", vocab, lots_=sub)
    for lot_i, c_i, tr, far in zip(rd.lot, rd.code, rd.trust, rd.far):
        if far or lot_i < 0 or lot_i >= sub.n:
            continue
        d_id = int(pdist[lot_i])
        cname = rd.names[int(c_i)]
        if cname == pred_codes[lot_i]:
            sup_cnt[d_id] += float(tr) * 10.0
        else:
            con_cnt[d_id] += float(tr) * 10.0
            conflict_codes.setdefault(d_id, []).append(cname)

    blklots = sub_table["blklot"].astype(str).values
    centroids = lots_mod.lot_centroids(sub_table.geometry.values)
    items = reviews.rank_line_review_queue(
        pdist, pred_codes, blklots, centroids, sup_cnt, con_cnt, conflict_codes,
        scored_mask=sub.scored if paths.is_2000() else None,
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

    sub, sub_table = _load_sublots_and_table(walls_dir)
    assembled_codes, chance = assemble_all(
        run, walls_dir=walls_dir, true_borders=true_borders, keep_costs=paths.is_2000(), folder=folder
    )
    flagged = _write_line_review_queue(folder, assembled_codes, sub=sub, sub_table=sub_table, walls_dir=walls_dir)
    n_unknown = int((assembled_codes == UNKNOWN_CODE).sum())
    n_split_parents = int((np.bincount(sub.parent, minlength=sub.n_base) > 1).sum())

    if not paths.is_2000():
        found = {
            "run": run,
            "series": paths.SERIES,
            "reader": "WallMapNet+ZoneSpotter+Assemble",
            "sub_lots": int(sub.n),
            "split_parents": n_split_parents,
            "flagged_districts": flagged,
            "unknown_lots": n_unknown,
            "posterior_mean": round(float(chance[assembled_codes != UNKNOWN_CODE].mean()), 4)
            if (assembled_codes != UNKNOWN_CODE).any() else 0.0,
            "codes": dict(Counter(assembled_codes.tolist()).most_common()),
        }
        (folder / "report.json").write_text(json.dumps(found, indent=1) + "\n")
        runs.replace_folder(folder, target)
        return found

    base_codes = load_run(run, folder)
    rows = holes.causes(run, folder)
    holes.write_data_errors(holes.data_errors(rows), base_codes, folder)
    found = report.build_report(
        run,
        {
            "reader": "ArrowNet+Assemble",
            "sub_lots": int(sub.n),
            "split_parents": n_split_parents,
            "flagged_districts": flagged,
            "unknown_lots": n_unknown,
        },
        dict(Counter(r["cause"] for r in rows)),
        walls_dir,
        folder,
    )
    report.write_report(found, folder)
    runs.replace_folder(folder, target)
    return found
