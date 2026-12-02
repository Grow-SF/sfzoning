"""One seam: the street crossings two overlapping sheets both printed, paired by a likelihood of how one sheet sits on
the other (docs/superpowers/specs/2026-11-30-seam-pairing-design.md, "The model" and "Ties").

`A` and `B` are each sheet's crossings inside the overlap of the two rough footprints, in ft under the rough starts.
From A's side: T (scale s, turn th, shift t; `fingerprint.apply`) carries an A crossing to where B prints it, and the
seam's offset is T(c) - c with c the mean of A.  Two copies of one crossing differ by N(0, v I), each copy drawn well
(core) or badly (broad, share q) independently, from the allowance table's cell at the A crossing's distance from c
(`Allowances.cvec`, measured on the training sheets): v is one of {2 core^2, core^2 + broad^2, 2 broad^2} with weights
{(1-q)^2, 2q(1-q), q^2}; f_i is that mixture's density.  rho_B = n_B / overlap area is B's crossings per sq ft (from
the page), and pi, the share of A's crossings with a partner in B, is fitted.  The likelihood is

    L(T, pi) = prod_i [ pi sum_j f_i(b_j - T(a_i)) + (1 - pi) rho_B ]

Fitting one side:
  1. Search: T a shift only, on a square lattice anchored at zero offset of step STEP_SHARE x the narrowest pair
     spread (sqrt 2 x the smallest core at the overlap), over the disc of radius one block (`block_ft`, the sheets' own
     crossing spacing).  At each node pi is the exact maximiser (the score in pi falls monotonically: bisection to
     float resolution).  A best node within one step of the disc's edge means the offset is not determined inside the
     search: the side gives no fit (ON_EDGE).
  2. Refine: from the lattice's local maxima, highest first, an ECM: pi exactly given T, each pair's and each
     component's responsibility, then T by the weighted similarity (`fingerprint.similarity`, weight sum_c resp / v).
     It stops when log L changes by at most REL_TOL of itself; reaching MAX_ROUNDS refuses by name.
  3. The fit: the first refined maximum, and the first later one whose offset lies more than the narrowest pair spread
     from it; the higher of the two.  A fit whose refined offset lies beyond one step inside the disc's edge is not
     determined inside the search either (ON_EDGE).
  4. Its margin: log L(fit) - log L(rival) in nats, the rival the best separated offset with everything else equal:
     the refine from the lattice's local maxima (highest first, those within the narrowest pair spread of the fit's
     offset skipped) with the fit's own turn and scale held, shift and pi refined; the first whose offset lands more
     than that spread from the fit's.  So the margin says how much better the chosen offset is than the next separated
     one, all else equal (a rival free to turn and scale can run away on a small seam).  Null when there is none.  No
     threshold acts on it.
B's side is the same with the roles swapped.

Ties: under its side's fit each crossing has one explanation per possible partner, pi f_i(b_j - T(a_i)), and one for no
partner, (1 - pi) rho_B; the most probable wins.  A tie is (i, j) where a_i's explanation is b_j under A's fit and
b_j's is a_i under B's fit.  There is no probability cut and no window.

Each tie's disc (the stitch's chance term: a tie that is not the same spot is uniform over pi disc^2) is the smaller of
two measured radii: the acceptance radius, inside which this partner still beats "no partner" (pi f(r) = (1 - pi)
rho, from each side, the smaller; infinite on a side whose pi is 1), and the spacing radius sqrt(1 / (pi rho)) with
rho the larger of the two sheets' crossings per sq ft in the overlap, the disc that holds one crossing of the other
sheet (a chance pairing falls where another crossing happens to lie: density rho, the same as the model's "no
partner").  The spacing radius is finite whenever the seam has crossings, so every disc is.

A seam with fewer than MIN_CROSSINGS crossings on either side gives no ties (TOO_FEW), as does one whose side is
ON_EDGE.  Pure functions.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from sfzmaps.place import fingerprint

# measure-definition: two pairs fix a similarity (turn, scale, shift) exactly; a third is the first that can check it
MIN_CROSSINGS = 3
# engineering: the lattice step as a share of the narrowest pair spread; maxima further apart than that spread each
# get a node, finer changes no answer
STEP_SHARE = 0.5
REL_TOL = 1e-10        # engineering: settled when log L changes by less than this share of itself
MAX_ROUNDS = 1000      # engineering: a stop for the fit's rounds; reaching it refuses by name
CHUNK_BYTES = 1 << 28  # engineering: memory per lattice chunk; speed only
RADIUS_XTOL_FT = 1e-9  # engineering: brentq's absolute stop on the acceptance radius, ft (a billionth of a foot)
RADIUS_RTOL = 1e-12    # engineering: brentq's relative stop on the acceptance radius (near float resolution)

PAIRED, TOO_FEW, ON_EDGE = "paired", "too few crossings", "offset on the search edge"
ACCEPTANCE, SPACING = "acceptance", "spacing"
TWO_PI = 2 * math.pi   # measure-definition: the Gaussian's normalising constant, 2 pi


@dataclass(frozen=True)
class SideFit:
    """One side's fit: `pl` fingerprint's (s, th, t), carrying this side's crossings onto the other's."""
    pl: tuple[float, float, np.ndarray]
    centre: np.ndarray
    pi: float
    loglik: float
    margin_nats: float | None
    rival_offset_ft: np.ndarray | None
    rounds: int
    var: np.ndarray = field(repr=False, compare=False, default=None)     # (n, 3) the pair mixture's variances
    w: np.ndarray = field(repr=False, compare=False, default=None)       # (n, 3) and its weights
    rho: float = field(repr=False, compare=False, default=0.0)           # the other sheet's crossings per sq ft

    @property
    def offset_ft(self) -> np.ndarray:
        return fingerprint.apply(*self.pl, self.centre[None])[0] - self.centre

    def as_dict(self) -> dict:
        s, th, _ = self.pl
        return {"offset_ft": [float(v) for v in self.offset_ft], "turn_deg": math.degrees(th), "scale": float(s),
                "pi": float(self.pi), "loglik": float(self.loglik),
                "margin_nats": None if self.margin_nats is None else float(self.margin_nats),
                "rival_offset_ft": None if self.rival_offset_ft is None else [float(v) for v in self.rival_offset_ft],
                "rounds": int(self.rounds)}


@dataclass
class SeamResult:
    status: str
    n_a: int
    n_b: int
    search_radius_ft: float | None
    from_a: SideFit | None
    from_b: SideFit | None
    ties: list[tuple[int, int]]
    disc_ft: list[float]
    spacing_ft: float | None = None                                      # the disc's spacing limit
    disc_set_by: dict = field(default_factory=dict)                      # ACCEPTANCE / SPACING -> ties

    def as_dict(self) -> dict:
        return {"status": self.status, "crossings_a": int(self.n_a), "crossings_b": int(self.n_b),
                "search_radius_ft": None if self.search_radius_ft is None else float(self.search_radius_ft),
                "from_a": None if self.from_a is None else self.from_a.as_dict(),
                "from_b": None if self.from_b is None else self.from_b.as_dict(),
                "ties": len(self.ties), "spacing_ft": None if self.spacing_ft is None else float(self.spacing_ft),
                "disc_set_by": {k: int(v) for k, v in sorted(self.disc_set_by.items())}}


# ------------------------------------------------------------------------------------------------ the model

def _spreads(P, cvec):
    """centre c of P, per-crossing variances (n, 3) and weights (n, 3) of the two-copies mixture"""
    c = P.mean(0)
    core, broad, share = cvec(np.hypot(*(P - c).T))
    var = np.stack([2 * core ** 2, core ** 2 + broad ** 2, 2 * broad ** 2], 1)
    w = np.stack([(1 - share) ** 2, 2 * share * (1 - share), share ** 2], 1)
    return c, var, w


def _comp_dens(E2, var, w):
    """per component density, a list of 3 arrays shaped like E2 (..., nP, nQ); var, w (nP, 3)"""
    return [(w[:, k] / (TWO_PI * var[:, k]))[:, None] * np.exp(E2 * (-0.5 / var[:, k])[:, None]) for k in range(3)]


def _best_pi(S, rho):
    """the exact maximiser of sum_i log(pi S_i + (1 - pi) rho) for each row of S (k, n): the score in pi falls
    monotonically, so pi = 0 when it is <= 0 at 0, 1 when it is >= 0 at 1, else bisection to float resolution (a
    tiny S_i makes the score at 1 minus infinity, which says pi < 1)"""
    S = np.atleast_2d(S)
    g0 = ((S - rho) / rho).sum(1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        g1 = np.where(S > 0, (S - rho) / np.where(S > 0, S, 1.0), -np.inf).sum(1)
    pi = np.where(g0 <= 0, 0.0, np.where(g1 >= 0, 1.0, np.nan))
    todo = np.flatnonzero(np.isnan(pi))
    lo, hi = np.zeros(len(todo)), np.ones(len(todo))
    Sd = S[todo]
    while len(todo):
        mid = 0.5 * (lo + hi)
        done = (mid <= lo) | (mid >= hi)
        if done.all():
            break
        g = ((Sd - rho) / (rho + mid[:, None] * (Sd - rho))).sum(1)
        up = g > 0
        lo = np.where(up & ~done, mid, lo)
        hi = np.where(~up & ~done, mid, hi)
    if len(todo):
        pi[todo] = 0.5 * (lo + hi)
    return pi


def _loglik(S, pi, rho):
    return np.log(pi[:, None] * S + (1 - pi[:, None]) * rho).sum(1)


def _lattice(P, Q, var, w, rho, block, h):
    """profile log L (pi exact) of a shift d on a square lattice of step h anchored at 0, inside the disc |d| <= block;
    evaluated in chunks of nodes holding at most about CHUNK_BYTES"""
    n = int(math.ceil(block / h))
    ax = np.arange(-n, n + 1) * h
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    inside = np.hypot(X, Y) <= block
    idx = np.nonzero(inside)
    nodes = np.stack([X[idx], Y[idx]], 1)
    Dx = (Q[None, :, 0] - P[:, None, 0])
    Dy = (Q[None, :, 1] - P[:, None, 1])
    per = len(P) * len(Q) * 8
    k = max(1, CHUNK_BYTES // (8 * per))       # about eight (k, nP, nQ) float64 arrays live at once
    ll = np.empty(len(nodes))
    for s0 in range(0, len(nodes), k):
        d = nodes[s0:s0 + k]
        E2 = (Dx[None] - d[:, 0, None, None]) ** 2
        E2 += (Dy[None] - d[:, 1, None, None]) ** 2
        S = sum(f.sum(-1) for f in _comp_dens(E2, var, w))       # (k, nP)
        del E2
        pi = _best_pi(S, rho)
        ll[s0:s0 + k] = _loglik(S, pi, rho)
    G = np.full(X.shape, -np.inf)
    G[idx] = ll
    return nodes, ll, G, idx


def _local_maxima(G, idx, ll):
    """lattice nodes >= their 8 neighbours, highest first"""
    out = []
    for kk, (u, v) in enumerate(zip(*idx)):
        if ll[kk] >= G[max(u - 1, 0):u + 2, max(v - 1, 0):v + 2].max():
            out.append(kk)
    return sorted(out, key=lambda kk: -ll[kk])


def _side_state(P, Q, var, w, rho, s, th, t):
    TP = fingerprint.apply(s, th, t, P)
    E2 = ((Q[None] - TP[:, None]) ** 2).sum(-1)
    Fc = _comp_dens(E2, var, w)
    F = Fc[0] + Fc[1] + Fc[2]
    S = F.sum(1)
    pi = float(_best_pi(S[None], rho)[0])
    ll = float(_loglik(S[None], np.array([pi]), rho)[0])
    return TP, Fc, F, S, pi, ll


@dataclass
class _Refined:
    s: float
    th: float
    t: np.ndarray
    pi: float
    ll: float
    rounds: int
    offset: np.ndarray


def _refine(P, Q, var, w, rho, start, c, name, hold=False):
    """ECM from start (s, th, t): pi exactly given T; responsibilities; T by the weighted similarity, or with `hold`
    the shift alone (turn and scale held at the start's).  Stops when log L changes by at most REL_TOL of itself;
    at MAX_ROUNDS it refuses by name."""
    s, th, t = float(start[0]), float(start[1]), np.asarray(start[2], float).copy()
    nP, nQ = len(P), len(Q)
    Prep, Qrep = np.repeat(P, nQ, 0), np.tile(Q, (nP, 1))
    prev, rounds = None, 0
    while True:
        TP, Fc, F, S, pi, ll = _side_state(P, Q, var, w, rho, s, th, t)
        if prev is not None and abs(ll - prev) <= REL_TOL * abs(ll):
            break
        if rounds >= MAX_ROUNDS:
            raise ValueError(f"{name}: the seam's fit did not settle in {MAX_ROUNDS} rounds; nothing placed")
        prev = ll
        den = pi * S + (1 - pi) * rho
        Wt = sum(pi * Fc[k] / var[:, k][:, None] for k in range(3)) / den[:, None]      # (nP, nQ): sum_c resp / v
        if Wt.sum() <= 0:          # pi = 0: log L no longer depends on T
            break
        if hold:
            wv = Wt.ravel()
            t = t + (wv[:, None] * (Qrep - fingerprint.apply(s, th, t, Prep))).sum(0) / wv.sum()
        else:
            s, th, t = fingerprint.similarity(Prep, Qrep, Wt.ravel())
        rounds += 1
    return _Refined(s, th, t, pi, ll, rounds, fingerprint.apply(s, th, t, c[None])[0] - c)


def _fit_side(P, Q, area_ft2, cvec, block_ft, name) -> SideFit | None:
    """one side of a seam (the module's steps 1-4); None when the lattice's best node or the fit's refined offset is
    on the search edge"""
    c, var, w = _spreads(P, cvec)
    rho = len(Q) / area_ft2
    smin = float(np.sqrt(var.min()))
    h = STEP_SHARE * smin
    nodes, ll, G, idx = _lattice(P, Q, var, w, rho, block_ft, h)
    top = int(np.argmax(ll))
    if np.hypot(*nodes[top]) > block_ft - h:
        return None
    loc = _local_maxima(G, idx, ll)
    first = _refine(P, Q, var, w, rho, (1.0, 0.0, nodes[loc[0]]), c, name)
    rival = None
    for kk in loc[1:]:
        if np.hypot(*(nodes[kk] - first.offset)) <= smin:
            continue
        r = _refine(P, Q, var, w, rho, (1.0, 0.0, nodes[kk]), c, name)
        if np.hypot(*(r.offset - first.offset)) > smin:
            rival = r
            break
    fit = rival if rival is not None and rival.ll > first.ll else first
    if np.hypot(*fit.offset) > block_ft - h:          # the refined offset left the search: not determined inside it
        return None
    # the margin's rival: the next separated offset with the fit's own turn and scale held
    R = fit.s * np.array([[math.cos(fit.th), -math.sin(fit.th)], [math.sin(fit.th), math.cos(fit.th)]])
    held = None
    for kk in loc:
        if np.hypot(*(nodes[kk] - fit.offset)) <= smin:
            continue
        r = _refine(P, Q, var, w, rho, (fit.s, fit.th, c + nodes[kk] - R @ c), c, name, hold=True)
        if np.hypot(*(r.offset - fit.offset)) > smin:
            held = r
            break
    return SideFit((fit.s, fit.th, fit.t), c, fit.pi, fit.ll, None if held is None else fit.ll - held.ll,
                   None if held is None else held.offset, fit.rounds, var, w, rho)


def _explain(P, Q, side: SideFit) -> np.ndarray:
    """per P crossing: the index of its most probable explanation in Q, -1 for no partner"""
    _, _, F, _, _, _ = _side_state(P, Q, side.var, side.w, side.rho, *side.pl)
    Pm = side.pi * F
    none = (1 - side.pi) * side.rho
    j = Pm.argmax(1)
    return np.where(Pm[np.arange(len(j)), j] > none, j, -1)


def _accept_radius(side: SideFit, i: int) -> float:
    """r where pi f_i(r) = (1 - pi) rho (one answer: f_i falls with r); infinite when pi = 1"""
    pi, rho, v, w = side.pi, side.rho, side.var[i], side.w[i]
    none = (1 - pi) * rho
    if none <= 0:
        return math.inf

    def g(r):
        return pi * float((w / (TWO_PI * v) * np.exp(-r * r / (2 * v))).sum()) - none
    g0 = g(0.0) + none
    if g0 <= none:
        return 0.0
    r_hi = math.sqrt(2 * v.max() * math.log(g0 / none))
    return brentq(g, 0.0, r_hi, xtol=RADIUS_XTOL_FT, rtol=RADIUS_RTOL) if g(r_hi) < 0 else r_hi


def pair_seam(A: np.ndarray, B: np.ndarray, area_ft2: float, cvec, block_ft: float | None,
              name: str = "") -> SeamResult:
    """the seam of A's and B's crossings inside their overlap (ft under the rough starts; area in sq ft): each side's
    fit, the ties (indices into A and B) and each tie's disc.  `block_ft` is the search radius (unused, and may be
    None, when a side has fewer than MIN_CROSSINGS).  Refuses with ValueError when a fit does not settle."""
    A, B = np.asarray(A, float).reshape(-1, 2), np.asarray(B, float).reshape(-1, 2)
    res = SeamResult(PAIRED, len(A), len(B), None if block_ft is None else float(block_ft), None, None, [], [])
    if len(A) < MIN_CROSSINGS or len(B) < MIN_CROSSINGS:
        res.status = TOO_FEW
        return res
    res.from_a = _fit_side(A, B, area_ft2, cvec, block_ft, f"{name} (a)")
    res.from_b = _fit_side(B, A, area_ft2, cvec, block_ft, f"{name} (b)")
    if res.from_a is None or res.from_b is None:
        res.status = ON_EDGE
        return res
    ja, jb = _explain(A, B, res.from_a), _explain(B, A, res.from_b)
    res.ties = [(i, int(j)) for i, j in enumerate(ja) if j >= 0 and jb[j] == i]
    res.spacing_ft = math.sqrt(area_ft2 / (math.pi * max(len(A), len(B))))
    res.disc_set_by = {ACCEPTANCE: 0, SPACING: 0}
    for i, j in res.ties:
        acc = min(_accept_radius(res.from_a, i), _accept_radius(res.from_b, j))
        by = SPACING if res.spacing_ft < acc else ACCEPTANCE
        res.disc_ft.append(float(min(acc, res.spacing_ft)))
        res.disc_set_by[by] += 1
    return res
