"""The energy of a district map: one number over every lot's code, lower is better.

  E(codes) = sum over lots of label_cost[lot, code]
           + sum over borders whose two lots get different codes, where the odds say no line (odds < 0): -odds
           + sum over borders whose two lots get the same code, where the odds say a line (odds > 0): odds x same_weight

label_cost comes only from printed labels, each charged once (label_costs), plus a tiny tie-break."""
import numpy as np


def wall_terms(a, b, odds, same_weight):
    """the borders that can cost anything: (a, b, cost if codes differ) where odds < 0, and
    (a, b, cost if codes are the same) where odds > 0"""
    differ = np.maximum(-odds, 0)
    d, s = differ > 0, odds > 0
    return a[d], b[d], differ[d], a[s], b[s], odds[s].astype(np.float64) * same_weight


def energy(U, a, b, odds, codes, same_weight):
    da, db, dc, sa, sb, sc = wall_terms(a, b, odds, same_weight)
    return float(U[np.arange(len(U)), codes].sum() + dc[codes[da] != codes[db]].sum()
                 + sc[codes[sa] == codes[sb]].sum())


def label_costs(n_lots, n_codes, rd, options=None, weight=1.0):
    """U[lot, code]: each printed label charged once, spread over the lots it may stand for.
    A label's readings give P(code): the top reading is right with its calibrated chance q; the rest goes to the
    other readings by their trusts and evenly to every code, so no code is ever impossible.  At each lot l the label
    may stand for (chance pi_l), U[l] gets -weight log(pi_l P + (1 - pi_l) / K).
    options: label -> [(lot, chance, is_stay)] from `labels.arrow_options`; without options (or for a far-side copy, or
    when the options were made for another lot) a label stands for its own lot with chance 1."""
    K = n_codes
    U = np.zeros((n_lots, K))
    by_label = {}
    for r in range(len(rd.lot)):
        own_r, far_r = by_label.setdefault(int(rd.label[r]), ([], []))
        (far_r if bool(rd.far[r]) else own_r).append(r)
    p_code_arr = getattr(rd, "p_code", None)
    terms = 0
    for label, (own_r, far_r) in by_label.items():
        rows = own_r if own_r else far_r
        if p_code_arr is not None:
            raw_pc = float(p_code_arr[rows[0]])
            p_code = float(np.clip(raw_pc, 0.0, 1.0)) if np.isfinite(raw_pc) else 0.0
        else:
            p_code = 1.0
        if p_code <= 1e-4:
            continue
        T = np.zeros(K)
        for r in rows:
            T[rd.code[r]] = max(T[rd.code[r]], rd.trust[r])
        v_cond = np.clip(T / p_code, 0.0, 1.0) if p_code > 1e-6 else T
        c_sum = float(v_cond.sum())
        if c_sum > 1.0:
            v_cond = v_cond / c_sum
        top = int(np.argmax(v_cond))
        q = float(np.clip(v_cond[top], 1e-3, 1.0 - 1e-3))
        rest = v_cond.copy()
        rest[top] = 0.0
        rest = (rest + 1.0 / K) / (rest.sum() + 1.0)
        P = q * np.eye(K)[top] + (1 - q) * rest
        own = int(rd.lot[rows[0]])
        opp = int(rd.lot[far_r[0]]) if (own_r and far_r and int(rd.lot[far_r[0]]) != own) else None
        where = [(own, 1.0)]
        if own_r and options is not None and label in options:
            stay = [o for o in options[label] if o[2]]
            tips = [(int(o[0]), float(o[1])) for o in options[label] if not o[2]]
            if stay and stay[0][0] == own:
                stay_p = float(stay[0][1])
                where = (tips + [(own, 0.5 * stay_p), (opp, 0.5 * stay_p)]) if opp is not None else (tips + [(own, stay_p)])
        elif opp is not None:
            where = [(own, 0.5), (opp, 0.5)]
        pi_per_lot: dict[int, float] = {}
        for lot, pi in where:
            pi_eff = pi * p_code
            if pi_eff > 1e-4 and 0 <= lot < n_lots:
                pi_per_lot[lot] = min(p_code, pi_per_lot.get(lot, 0.0) + pi_eff)
        for lot, pi_eff in pi_per_lot.items():
            U[lot] -= weight * np.log(pi_eff * P + (1 - pi_eff) / K)
            terms += 1
    return U, len(by_label), terms
