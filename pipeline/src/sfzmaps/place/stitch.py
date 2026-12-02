"""The joint fit of a series' sheets to each other, each sheet with its own bend (the stitch).

The owner's question was "What if we stitched the sheets together before warping?"  Here every sheet k gets, in one
fit of every tie at once (never chained pair by pair), a similarity into one series frame and its own bend:

    F_k(p) = (a_k x + b_k r + tx_k, b_k x - a_k r + ty_k) + bend_k(p)        p = page px (x, r) about the page centre

(a = s cos turn, b = s sin turn; the similarity is linear in its four numbers).  The unknowns are the corrections d_k
of (a, b, tx, ty) from the sheet's stiff start.  A tie says that sheet a's crossing and sheet b's land on one spot:
y_t - X_t d = bend_a(pa) - bend_b(pb) + noise_t, with y_t = -(S0_a(pa) - S0_b(pb)) the stiff starts' disagreement.

THE MODEL
* The frame is pinned: in each group of sheets the ties connect, the corrections sum to zero (d = Z u), so the frame
  sits where the stiff starts sit on average.  No sheet is held toward its own stiff start.  d has a flat prior.
* Each sheet's bend is a zero-mean Gaussian field, per axis, with a Matern covariance of spread `sill` and length `ell`
  (nu 1/2, 3/2 or 5/2, the three closed forms).  The stiff fit has no bend.
* Each tie t is either "the same spot" (z_t = 1: its disagreement is the bends' difference plus Gaussian noise of
  variance sigma2_c Shape_t, c its evidence class) or "a chance pair" (z_t = 0: uniform over the area A_t a chance pair
  could fall in; for crossings the tie's acceptance disc, `pairs.Tie`), z_t = 0 with probability pi_c (the class's
  chance share).  A tie that does not fit is weighed, never dropped.

THE ITERATION: A VARIATIONAL EM THAT RAISES ONE STATED BOUND
The first form (weights from each tie's leave-one-out residual) oscillated: a down-weighted tie's own noise
sigma2 / w made it look plausible again the next round.  The controller ruled (2026-11-28) to replace it with a
variational EM.  Its belief about each tie is w_t = q(z_t = 1); its belief about the corrections and the bends is the
exact Gaussian posterior given w.  The bound it raises, the evidence lower bound on the mixture's marginal likelihood
(restricted: d integrated under its flat prior), is

  F = q/2 log 2pi - 1/2 log|B| - 1/2 log|G| - 1/2 y' alpha                 the Gaussian part: how well the bends and
                                                                           similarities explain the ties, each tie's
                                                                           noise precision scaled by w_t
      - sum_t w_t log(2 pi sigma2_c sqrt det Shape_t)                      the same-spot ties' noise normaliser
      + sum_t [w_t log(1 - pi_c) + (1 - w_t)(log pi_c - log A_t)]          the prior on z and the chance density
      - sum_t [w_t log w_t + (1 - w_t) log(1 - w_t)]                       the entropy of the beliefs about z

where L_t = (w_t / sigma2_c) Shape_t^-1 is tie t's noise precision, R = L^1/2 (2 x 2 blocks), K2 the bends'
covariance of the ties' disagreements (I2 (x) K), B = I + R K2 R, S^-1 = R B^-1 R, G = Z'X' S^-1 X Z (q its size),
and alpha = S^-1 (y - X d) with d the GLS corrections.  F is finite for w_t = 0 (a tie believed a chance pair then
simply carries no weight).  Each round makes three steps, none of which can lower F:
  1. the hyperparameters (log sigma2_c, log sill, log ell; only sigma2 for the stiff fit) by L-BFGS-B from the
     current point, within the table's bounds, with the analytic gradient (L-BFGS-B only accepts points that do not
     lower F, and the current point is kept if it ends lower);
  2. each w_t in closed form, w_t = sigmoid(log((1 - pi_c) / pi_c) + log A_t + E log N(y_t; mu_t, sigma2_c Shape_t)),
     the expectation under the current posterior of the tie's signal mu_t (its own weighted reading included, with
     the class's own sigma2 and the posterior variance term): the exact maximiser of the bound over the beliefs about
     z, so F cannot fall (the standard variational-EM argument);
  3. each pi_c = 1 - mean_c(w), the exact maximiser over pi.
The iteration stops when F changes by at most EM_REL of itself between rounds (converged), or after EM_ROUNDS rounds
(not converged: such a fit is refused for placements, pictures and passing on).
Start: w = 1 and the hyperparameters at the middle of the log bounds (and, as a check, at every corner of them; the
highest F is kept).  The chance share of round 1, which an EM starting at w = 1 would leave at its fixed point 0, is
the maximiser of the round-1 mixture likelihood sum_t log[(1 - pi) exp(E log N_t) + pi / A_t] (concave in pi: one
maximum, found by bisection to float precision, no start value; ruled 2026-11-28).
The families (stiff; bent nu 1/2, 3/2, 5/2) are compared by F: JointFit.loglik and family_loglik hold F.

UNTIED SHEETS (design §12).  A sheet in no tie is not refused: the fit runs on the tied sheets only (their problem,
bounds and starts are built from them alone, so an untied sheet cannot move the tied sheets' fit), and each untied
sheet is then added with its rough start unchanged (the same `Similarity`), no bend (it has no tie ends, and with no
ties the bend's posterior mean is its prior's, 0), and a group of its own.  With no tie at all nothing is fitted
(`JointFit.fitted` False): every sheet keeps its rough start.  A tied sheet the ties cannot place is refused by name
before any fit.

Every number here and its source: FAMILIES (measured: the three closed forms), the bounds (measured from the
inputs, see `_bounds`), the starts (engineering: middle of the log bounds and the corners), EM_REL and EM_ROUNDS
(engineering), and the floating-point rank of numpy.linalg.matrix_rank (engineering).
"""
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import scipy.linalg as sl
from scipy.linalg import lapack
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit, xlogy

from sfzmaps.place import pairs
from sfzmaps.place.similarity import Similarity

FAMILIES = (0.5, 1.5, 2.5)         # measure-definition: the Matern's three closed forms; the highest bound F picks
EM_REL = 1e-12                     # engineering: EM stop, relative change of the bound F (float precision)
EM_ROUNDS = 1000                   # engineering: EM guard; a fit that reaches it is not converged and is refused
# engineering: L-BFGS-B stops on the same relative change as the EM (float precision), never on a gradient size
LBFGS = {"ftol": EM_REL, "gtol": 0.0}
LOG2PI = math.log(2 * math.pi)    # measure-definition: the Gaussian's normalising constant, log(2 pi)


@dataclass
class Evidence:
    name: str                      # "crossings" | "windows"
    a: list[str]
    pa: np.ndarray                 # (n, 2) page px of the a-end
    b: list[str]
    pb: np.ndarray
    shape: np.ndarray              # (n, 2, 2) the noise's shape (identity for crossings)
    chance_area_ft2: np.ndarray    # (n,) the area a chance pair is uniform over


@dataclass
class Hyper:
    nu: float | None
    ell_ft: float | None
    sill_ft2: float | None         # sill 0 and nu None for the stiff fit
    sigma2_ft2: dict[str, float]
    share: dict[str, float]

    def as_dict(self) -> dict:
        return {"nu": self.nu, "ell_ft": self.ell_ft, "sill_ft2": self.sill_ft2,
                "sigma2_ft2": dict(self.sigma2_ft2), "share": dict(self.share)}


@dataclass
class JointFit:
    names: list[str]               # every sheet, tied or not, in the order given
    sims: dict[str, Similarity]    # an untied sheet's is its rough start itself
    bend: bool
    hyper: Hyper
    weights: dict[str, np.ndarray]
    loglik: float | None           # the bound F of the kept fit (see the module docstring); None when not fitted
    family_loglik: dict[str, float]   # each family's best F ("stiff", "0.5", "1.5", "2.5")
    rounds: int
    converged: bool                # the kept fit's EM stopped by its own rule (False when nothing was fitted)
    components: list[list[str]]    # the groups the ties connect, each untied sheet a group of its own
    seconds: float
    corrections: dict[str, np.ndarray] = field(default_factory=dict)   # d_k: (a, b, tx, ty) minus the stiff start's
    corner_check: dict = field(default_factory=dict)
    bounds: dict = field(default_factory=dict)
    families: dict = field(default_factory=dict)                       # per family: every start's run
    on_bound: list = field(default_factory=list)                       # the kept fit's parameters on a bound
    ft_per_px: dict[str, float] = field(default_factory=dict)          # each sheet's stiff ft/px (the bend's page ft)
    ends: dict[str, tuple] = field(default_factory=dict)               # sid -> (end page ft (m, 2), sgn * alpha)
    untied: list[str] = field(default_factory=list)                    # sheets in no tie: kept at their rough start
    fitted: bool = True                                                # False: no tie at all, nothing was fitted

    def bend_ft(self, sid: str, page_px: np.ndarray) -> np.ndarray:
        """(n, 2) ft: the bend's best estimate at page px; zeros when the fit has no bend"""
        px = np.atleast_2d(np.asarray(page_px, float))
        if not self.bend or sid not in self.ends:
            return np.zeros((len(px), 2))
        pos, coef = self.ends[sid]
        R = matern(cdist(px * self.ft_per_px[sid], pos), self.hyper.nu, self.hyper.ell_ft)
        return self.hyper.sill_ft2 * R @ coef


def crossing_evidence(ties: list) -> Evidence:
    """the crossings both sheets drew as evidence: identity noise shape, a chance pair uniform over the tie's
    acceptance disc (pi disc_ft^2; `pairs.Tie`, `seam`)"""
    n = len(ties)
    return Evidence("crossings", [t.a for t in ties], np.array([t.pa for t in ties], float).reshape(n, 2),
                    [t.b for t in ties], np.array([t.pb for t in ties], float).reshape(n, 2),
                    np.repeat(np.eye(2)[None], n, 0), np.array([math.pi * t.disc_ft ** 2 for t in ties], float))


def matern(h: np.ndarray, nu: float, ell: float) -> np.ndarray:
    """the Matern correlation at distance h (ft) for length ell (ft); nu in (0.5, 1.5, 2.5), the closed forms"""
    u = np.asarray(h, float) / ell
    if nu == 0.5:
        return np.exp(-u)
    if nu == 1.5:
        s = math.sqrt(3.0) * u
        return (1.0 + s) * np.exp(-s)
    if nu == 2.5:
        s = math.sqrt(5.0) * u
        return (1.0 + s + s * s / 3.0) * np.exp(-s)
    raise ValueError(f"nu {nu}: only the closed forms 0.5, 1.5, 2.5")


def _matern_dlog_ell(h: np.ndarray, nu: float, ell: float) -> np.ndarray:
    """d matern / d log ell"""
    u = np.asarray(h, float) / ell
    if nu == 0.5:
        return u * np.exp(-u)
    if nu == 1.5:
        s = math.sqrt(3.0) * u
        return s * s * np.exp(-s)
    s = math.sqrt(5.0) * u
    return s * s / 3.0 * (1.0 + s) * np.exp(-s)


def _linear(sim: Similarity, centre: np.ndarray) -> np.ndarray:
    """(a, b, tx, ty): a = s cos turn, b = s sin turn, t = where the page centre lands"""
    return np.r_[sim.scale_ft_per_px * math.cos(sim.rotation_rad), sim.scale_ft_per_px * math.sin(sim.rotation_rad),
                 sim.to_world(centre)[0]]


def _similarity(lin: np.ndarray, centre: np.ndarray) -> Similarity:
    a, b, tx, ty = lin
    M = np.array([[a, b], [b, -a]])
    return Similarity(math.hypot(a, b), math.atan2(b, a), np.array([tx, ty]) - M @ centre)


def _symmetric_inverse(c: np.ndarray) -> np.ndarray:
    """the inverse of a matrix from its lower Cholesky factor c"""
    inv, info = lapack.dpotri(c, lower=1)
    if info:
        raise np.linalg.LinAlgError(f"dpotri info {info}")
    inv = np.tril(inv)
    return inv + np.tril(inv, -1).T


class _Problem:
    """Every tie of every evidence class, with what the fit needs of it: the stiff starts' disagreement y, the design
    X of the corrections, the tie ends' page ft for the bend, and the bend's same-sheet distances."""

    def __init__(self, sheets: dict, evidence: list):
        self.names = list(sheets)
        idx = {k: n for n, k in enumerate(self.names)}
        self.classes = [ev.name for ev in evidence]
        if len(set(self.classes)) != len(self.classes):
            raise ValueError(f"evidence classes must differ: {self.classes}")
        self.cls = np.concatenate([np.full(len(ev.a), c, int) for c, ev in enumerate(evidence)])
        self.a = np.array([idx[s] for ev in evidence for s in ev.a], int)
        self.b = np.array([idx[s] for ev in evidence for s in ev.b], int)
        self.pa = np.vstack([np.asarray(ev.pa, float).reshape(-1, 2) for ev in evidence])
        self.pb = np.vstack([np.asarray(ev.pb, float).reshape(-1, 2) for ev in evidence])
        self.shape = np.vstack([np.asarray(ev.shape, float).reshape(-1, 2, 2) for ev in evidence])
        self.area = np.concatenate([np.asarray(ev.chance_area_ft2, float) for ev in evidence])
        self.n = len(self.a)
        self.identity = bool(np.all(self.shape == np.eye(2)))
        self.shape_inv = np.linalg.inv(self.shape)
        self.shape_logsqrtdet = 0.5 * np.log(np.linalg.det(self.shape))
        evals, evecs = np.linalg.eigh(self.shape_inv)          # Shape^-1/2 for the noise precision's square root
        self.shape_inv_half = np.einsum("tij,tj,tkj->tik", evecs, np.sqrt(evals), evecs)
        S0 = [sheets[k].stiff for k in self.names]
        self.centre = np.array([((s.shape[1] - 1) / 2.0, (s.shape[0] - 1) / 2.0) for s in sheets.values()])
        self.ftpx = np.array([sheets[k].ft_per_px for k in self.names], float)
        self.lin0 = np.array([_linear(S0[k], self.centre[k]) for k in range(len(self.names))])
        self.diag_ft = np.array([math.hypot(*(np.array(sheets[k].kept.bounds[2:]) - sheets[k].kept.bounds[:2]))
                                 * sheets[k].ft_per_px for k in self.names])
        wa = np.zeros((self.n, 2))
        wb = np.zeros((self.n, 2))
        for k in range(len(self.names)):
            wa[self.a == k] = S0[k].to_world(self.pa[self.a == k])
            wb[self.b == k] = S0[k].to_world(self.pb[self.b == k])
        self.y = -(wa - wb)
        self.xa = self.pa * self.ftpx[self.a][:, None]
        self.xb = self.pb * self.ftpx[self.b][:, None]
        # the bend's same-sheet end pairs: (a, a), (a, b), (b, b) as (rows, cols, distance ft)
        self.pairs_ = {}
        ends = {"aa": (self.a, self.xa, self.a, self.xa), "ab": (self.a, self.xa, self.b, self.xb),
                "bb": (self.b, self.xb, self.b, self.xb)}
        for key, (e1, x1, e2, x2) in ends.items():
            r, c = np.nonzero(e1[:, None] == e2[None, :])
            self.pairs_[key] = (r, c, np.hypot(*(x1[r] - x2[c]).T))

    def design(self, idx: np.ndarray, placed: list[int]) -> np.ndarray:
        """X (2m, 4 len(placed)), rows x-axis then y-axis, for ties idx: the columns of the sheets in placed (an end on
        any other sheet is held where it is)"""
        col = {k: n for n, k in enumerate(placed)}
        m = len(idx)
        X = np.zeros((2 * m, 4 * len(placed)))
        for end, p, sign in ((self.a, self.pa, 1.0), (self.b, self.pb, -1.0)):
            on = np.isin(end[idx], placed)
            rows = np.flatnonzero(on)
            k = end[idx][on]
            q = p[idx][on] - self.centre[k]
            c = 4 * np.array([col[kk] for kk in k], int)
            X[rows, c] += sign * q[:, 0]
            X[rows, c + 1] += sign * q[:, 1]
            X[rows, c + 2] += sign
            X[m + rows, c] -= sign * q[:, 1]
            X[m + rows, c + 1] += sign * q[:, 0]
            X[m + rows, c + 3] += sign
        return X

    @staticmethod
    def pin(groups: list[list[int]], placed: list[int]) -> np.ndarray:
        """Z: a basis of the corrections whose sum over each group is zero (columns as `design`)"""
        col = {k: n for n, k in enumerate(placed)}
        C = np.zeros((4 * len(groups), 4 * len(placed)))
        for g, group in enumerate(groups):
            for k in group:
                for j in range(4):
                    C[4 * g + j, 4 * col[k] + j] = 1.0
        return sl.null_space(C)

    def groups(self, idx: np.ndarray, among: list[int]) -> list[list[int]]:
        ties = [SimpleNamespace(a=int(self.a[t]), b=int(self.b[t])) for t in idx]
        return [g for g in pairs.components(sorted(among), ties)]

    def correlation(self, nu: float, ell: float, deriv: bool = False):
        """R (n, n) = sum over same-sheet ends e of t, f of u: sgn(e) sgn(f) rho(|x_e - x_f| / ell), and with deriv
        its d / d log ell (the last result is kept: the iteration asks for the same point more than once)"""
        cached = getattr(self, "_corr_cache", None)
        if cached is not None and cached[0] == (nu, ell) and (cached[2] is not None or not deriv):
            return [cached[1], cached[2]] if deriv else cached[1]
        if not hasattr(self, "_flat"):
            n = self.n
            (ra, ca, da), (rx, cx, dx), (rb, cb, db) = self.pairs_["aa"], self.pairs_["ab"], self.pairs_["bb"]
            # a-a ends +1, a-b ends -1 (and their transpose, b-a), b-b ends +1, summed into one n x n matrix
            self._flat = np.concatenate([ra * n + ca, rx * n + cx, cx * n + rx, rb * n + cb])
            self._sign = np.concatenate([np.ones(len(ra)), -np.ones(len(rx)), -np.ones(len(rx)), np.ones(len(rb))])
            self._dist = np.concatenate([da, dx, dx, db])
        out = [np.bincount(self._flat, self._sign * fn(self._dist, nu, ell), self.n * self.n).reshape(self.n, self.n)
               for fn in ((matern, _matern_dlog_ell) if deriv else (matern,))]
        self._corr_cache = ((nu, ell), out[0], out[1] if deriv else None)
        return out if deriv else out[0]


@dataclass
class _Spec:
    """which hyperparameters a fit has and which are held: logs of sigma2 per class, sill, ell"""
    keys: list                     # ("noise", c) ..., ("sill",), ("ell",)
    held: dict                     # key -> log value
    bounds: dict                   # key -> (log lo, log hi)

    @property
    def free(self) -> list:
        return [k for k in self.keys if k not in self.held]


def _bounds(prob: _Problem) -> dict:
    """the hyperparameters' bounds (measured): variances [finest (ft/px)^2 / 12, the per-axis
    variance of the stiff starts' disagreements]; ell [the closest two (distinct) tie ends on one sheet, the widest
    kept paper's diagonal]"""
    var_lo = float(prob.ftpx.min() ** 2 / 12.0)
    var_hi = float(0.5 * (np.var(prob.y[:, 0]) + np.var(prob.y[:, 1])))
    closest = math.inf
    for k in range(len(prob.names)):
        pos = np.unique(np.vstack([prob.xa[prob.a == k], prob.xb[prob.b == k]]), axis=0)
        if len(pos) > 1:
            d = cdist(pos, pos)
            closest = min(closest, float(d[d > 0].min()))
    return {"variance_ft2": (var_lo, var_hi), "ell_ft": (closest, float(prob.diag_ft.max()))}


def _refusals(prob: _Problem) -> None:
    """ValueError before any fit for ties that cannot place a sheet (or a group).  `fit_joint` builds the problem of
    the tied sheets only, so a sheet in no tie never reaches this (design §12)."""
    bad = _unplaceable(prob, np.arange(prob.n), list(range(len(prob.names))))
    if bad:
        raise ValueError(f"cannot be placed by its ties: {', '.join(prob.names[k] for k in bad)}")


def _unplaceable(prob: _Problem, idx: np.ndarray, among: list[int]) -> list[int]:
    """Sheets of `among` the ties idx cannot place: a sheet whose own corrections the ties leave free with every other
    sheet held (its columns of X not of full rank), then every sheet of a group whose pinned design X Z is not of full
    column rank.  engineering: numpy.linalg.matrix_rank's default tolerance, the floating-point rank."""
    bad = []
    for k in among:
        mine = idx[(prob.a[idx] == k) | (prob.b[idx] == k)]
        if not len(mine) or np.linalg.matrix_rank(prob.design(mine, [k])) < 4:
            bad.append(k)
    rest = [k for k in among if k not in bad]
    keep = idx[np.isin(prob.a[idx], rest) & np.isin(prob.b[idx], rest)]
    for group in prob.groups(keep, rest):
        mine = keep[np.isin(prob.a[keep], group)]
        XZ = prob.design(mine, group) @ prob.pin([group], group)
        if np.linalg.matrix_rank(XZ) < XZ.shape[1]:
            bad += group
    return sorted(bad)


class _Lin:
    """The Gaussian part of one fit for ties idx (sheets `placed`, pinned per `groups`): for hyperparameters and
    weights, the corrections, alpha, the bound's Gaussian part and its gradient, and the posterior of the ties'
    signal.  Works in the noise-precision form (B = I + R K2 R), so a weight of 0 is exact."""

    def __init__(self, prob: _Problem, idx: np.ndarray, placed: list[int], groups: list[list[int]]):
        self.prob, self.idx = prob, np.asarray(idx, int)
        self.m = len(self.idx)
        self.X = prob.design(self.idx, placed)
        self.Z = prob.pin(groups, placed)
        self.XZ = self.X @ self.Z
        self.y = np.r_[prob.y[self.idx, 0], prob.y[self.idx, 1]]
        self.cls = prob.cls[self.idx]
        self.identity = prob.identity

    # the noise precision's square root R, as 2 x 2 blocks per tie
    def _rblocks(self, w, s2):
        lam = np.sqrt(w / s2)
        return lam[:, None, None] * self.prob.shape_inv_half[self.idx]

    def _rapply(self, Rb, M):
        m = self.m
        top, bot = M[:m], M[m:]
        sh = (-1,) + (1,) * (M.ndim - 1)
        return np.concatenate([Rb[:, 0, 0].reshape(sh) * top + Rb[:, 0, 1].reshape(sh) * bot,
                               Rb[:, 1, 0].reshape(sh) * top + Rb[:, 1, 1].reshape(sh) * bot])

    def state(self, sigma2, sill, nu, ell, w, grad=False, post=False) -> dict:
        """everything the bound and the posterior need at these hyperparameters and weights"""
        m, prob = self.m, self.prob
        s2 = sigma2[self.cls]
        Rb = self._rblocks(w, s2)
        bend = sill is not None and sill > 0
        K = dK = None
        full = self.m == prob.n
        if bend:
            if grad:
                R, dR = prob.correlation(nu, ell, deriv=True)
                dK = sill * (dR if full else dR[np.ix_(self.idx, self.idx)])
            else:
                R = prob.correlation(nu, ell)
            K = sill * (R if full else R[np.ix_(self.idx, self.idx)])
        st = {"K": K, "dK": dK, "Rb": Rb, "s2": s2}
        if self.identity:
            r = Rb[:, 0, 0]
            if bend:
                Bn = r[:, None] * K * r[None, :]
                Bn[np.diag_indices(m)] += 1.0
                L = sl.cholesky(Bn, lower=True, check_finite=False)
                logdetB = 4.0 * np.log(np.diag(L)).sum()
                if grad or post:            # B^-1 itself only where a trace or the posterior needs it
                    Binv = _symmetric_inverse(L)

                    def bapply(M):
                        return np.concatenate([Binv @ M[:m], Binv @ M[m:]])
                else:
                    Binv = None

                    def bapply(M):
                        return np.concatenate([sl.cho_solve((L, True), M[:m], check_finite=False),
                                               sl.cho_solve((L, True), M[m:], check_finite=False)])
            else:
                Binv, logdetB = np.eye(m), 0.0

                def bapply(M):
                    return M
            if Binv is not None:
                st["Binv_diag_tr"] = 2.0 * np.diag(Binv)
                st["Binv_tr"] = 2.0 * np.trace(Binv)
        else:
            Rf = np.zeros((2 * m, 2 * m))
            t = np.arange(m)
            for i in range(2):
                for j in range(2):
                    Rf[i * m + t, j * m + t] = Rb[:, i, j]
            K2 = np.zeros((2 * m, 2 * m))
            if bend:
                K2[:m, :m] = K
                K2[m:, m:] = K
            L = sl.cholesky(np.eye(2 * m) + Rf @ K2 @ Rf, lower=True, check_finite=False)
            Binv = _symmetric_inverse(L)
            logdetB = 2.0 * np.log(np.diag(L)).sum()

            def bapply(M):
                return Binv @ M
            st["Binv_diag_tr"] = np.diag(Binv)[:m] + np.diag(Binv)[m:]
            st["Binv_tr"] = np.trace(Binv)
            st["Rf"] = Rf
        st["Binv"], st["bapply"] = Binv, bapply

        def sinv(M):
            return self._rapply(Rb, bapply(self._rapply(Rb, M)))

        V = sinv(self.XZ)
        cG = sl.cho_factor(self.XZ.T @ V, lower=True, check_finite=False)
        u = sl.cho_solve(cG, V.T @ self.y, check_finite=False)
        d = self.Z @ u
        res = self.y - self.X @ d
        alpha = sinv(res)
        q = self.XZ.shape[1]
        st.update(V=V, cG=cG, u=u, d=d, alpha=alpha, res=res)
        st["F_gp"] = (0.5 * q * LOG2PI - 0.5 * logdetB - np.log(np.diag(cG[0])).sum()
                      - 0.5 * float(self.y @ alpha))
        if grad:
            st["grad"] = self._grad(st, sill, w)
        if post:
            st["post"] = self._posterior(st)
        return st

    def _k2(self, K, M):
        m = self.m
        return np.concatenate([K @ M[:m], K @ M[m:]])

    def _grad(self, st, sill, w) -> dict:
        """d F_theta / d (log sigma2_c, log sill, log ell), F_theta = F_gp - sum_t w_t log(2 pi sigma2_c ...)"""
        m = self.m
        Rb, bapply, V, cG = st["Rb"], st["bapply"], st["V"], st["cG"]
        U = bapply(self._rapply(Rb, self.XZ))
        UG = sl.cho_solve(cG, U.T, check_finite=False).T
        ugu = (U * UG).sum(1)
        ugu_t = ugu[:m] + ugu[m:]
        a = bapply(self._rapply(Rb, st["res"]))
        aa_t = a[:m] ** 2 + a[m:] ** 2
        per_tie = -0.5 * (st["Binv_diag_tr"] - ugu_t - aa_t) + (1.0 - w)
        g = {("noise", c): float(per_tie[self.cls == c].sum()) for c in range(len(self.prob.classes))}
        if st["K"] is not None:
            K, dK, alpha = st["K"], st["dK"], st["alpha"]
            for key, D in ((("sill",), K), (("ell",), dK)):
                DV = self._k2(D, V)
                trGVDV = float(np.trace(sl.cho_solve(cG, V.T @ DV, check_finite=False)))
                aDa = float(alpha @ self._k2(D, alpha))
                if key == ("sill",):
                    trSD = 2.0 * m - st["Binv_tr"]
                elif self.identity:
                    r = Rb[:, 0, 0]
                    trSD = 2.0 * float((st["Binv"] * (r[:, None] * D * r[None, :])).sum())
                else:
                    D2 = np.zeros((2 * m, 2 * m))
                    D2[:m, :m] = D
                    D2[m:, m:] = D
                    trSD = float((st["Binv"] * (st["Rf"] @ D2 @ st["Rf"])).sum())
                g[key] = -0.5 * (trSD - trGVDV - aDa)
        return g

    def _posterior(self, st) -> dict:
        """the posterior of each tie's signal mu_t = X_t d + its bends' difference: the residual y_t - mean (m, 2) and
        the covariance (m, 2, 2)"""
        m = self.m
        K, V, cG, alpha = st["K"], st["V"], st["cG"], st["alpha"]
        g = self._k2(K, alpha) if K is not None else np.zeros(2 * m)
        resid = self.y - self.X @ st["d"] - g
        H = self.XZ - (self._k2(K, V) if K is not None else 0.0)
        HG = sl.cho_solve(cG, H.T, check_finite=False).T
        C = np.zeros((m, 2, 2))
        C[:, 0, 0] = (H[:m] * HG[:m]).sum(1)
        C[:, 1, 1] = (H[m:] * HG[m:]).sum(1)
        C[:, 0, 1] = C[:, 1, 0] = (H[:m] * HG[m:]).sum(1)
        if K is not None:
            if self.identity:
                M = st["Rb"][:, 0, 0][:, None] * K
                ksk = (M * (st["Binv"] @ M)).sum(0)
                kk = np.diag(K) - ksk
                C[:, 0, 0] += kk
                C[:, 1, 1] += kk
            else:
                K2 = np.zeros((2 * m, 2 * m))
                K2[:m, :m] = K
                K2[m:, m:] = K
                M2 = st["Rf"] @ K2
                T = M2.T @ (st["Binv"] @ M2)
                t = np.arange(m)
                C[:, 0, 0] += np.diag(K) - T[t, t]
                C[:, 1, 1] += np.diag(K) - T[m + t, m + t]
                C[:, 0, 1] -= T[t, m + t]
                C[:, 1, 0] -= T[m + t, t]
        return {"resid": np.c_[resid[:m], resid[m:]], "cov": C}


def _expected_log_density(lin: _Lin, st: dict) -> np.ndarray:
    """E log N(y_t; mu_t, sigma2_c Shape_t) under the posterior of mu_t (m,)"""
    prob, idx = lin.prob, lin.idx
    post = st["post"]
    prec = prob.shape_inv[idx] / st["s2"][:, None, None]
    quad = np.einsum("ti,tij,tj->t", post["resid"], prec, post["resid"])
    tr = np.einsum("tij,tji->t", prec, post["cov"])
    return -(LOG2PI + np.log(st["s2"]) + prob.shape_logsqrtdet[idx]) - 0.5 * (quad + tr)


def _share_start(elog: np.ndarray, area: np.ndarray) -> float:
    """the chance share maximising sum_t log((1 - pi) exp(elog_t) + pi / A_t): concave in pi, so one maximum, found by
    bisection on its derivative until the interval stops shrinking in float precision (no start value)"""
    lu = -np.log(area)
    m = np.maximum(elog, lu)
    N, u = np.exp(elog - m), np.exp(lu - m)

    def slope(pi):
        with np.errstate(divide="ignore", invalid="ignore"):
            return float(np.sum((u - N) / ((1.0 - pi) * N + pi * u)))

    if slope(0.0) <= 0.0:
        return 0.0
    if slope(1.0) >= 0.0:
        return 1.0
    lo, hi = 0.0, 1.0
    while True:
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            return mid
        if slope(mid) > 0.0:
            lo = mid
        else:
            hi = mid


class _Fit:
    """one fit's hyperparameter handling over a _Lin: the bound F and its gradient over the free log hyperparameters"""

    def __init__(self, lin: _Lin, bend: bool, nu: float | None, spec: _Spec):
        self.lin, self.bend, self.nu, self.spec = lin, bend, nu, spec
        self.nc = len(lin.prob.classes)

    def unpack(self, logs: dict):
        sigma2 = np.array([math.exp(logs[("noise", c)]) for c in range(self.nc)])
        if not self.bend:
            return sigma2, None, None
        return sigma2, math.exp(logs[("sill",)]), math.exp(logs[("ell",)])

    def state(self, logs, w, grad=False, post=False):
        sigma2, sill, ell = self.unpack(logs)
        return self.lin.state(sigma2, sill, self.nu, ell, w, grad=grad, post=post)

    def theta_part(self, st, w) -> float:
        """the part of F that depends on the hyperparameters"""
        prob, idx = self.lin.prob, self.lin.idx
        return st["F_gp"] - float((w * (LOG2PI + np.log(st["s2"]) + prob.shape_logsqrtdet[idx])).sum())

    def bound(self, st, w, pi) -> float:
        """F (module docstring) at the state st, weights w, shares pi (per class)"""
        prob, idx = self.lin.prob, self.lin.idx
        p = np.asarray(pi, float)[self.lin.cls]
        area = prob.area[idx]
        mix = float((xlogy(w, 1.0 - p) + xlogy(1.0 - w, p) - (1.0 - w) * np.log(area)).sum())
        ent = -float((xlogy(w, w) + xlogy(1.0 - w, 1.0 - w)).sum())
        return self.theta_part(st, w) + mix + ent

    def maximise(self, logs: dict, w: np.ndarray, start: dict) -> dict:
        """the hyperparameters by L-BFGS-B over the free ones (analytic gradient), from `start`; the better of the end
        and `start` is kept"""
        free = self.spec.free
        if not free:
            return dict(logs)

        def at(x):
            cur = dict(logs)
            cur.update(zip(free, x, strict=True))
            return cur

        def fun(x):
            st = self.state(at(x), w, grad=True)
            return -self.theta_part(st, w), -np.array([st["grad"][k] for k in free])

        x0 = np.array([start[k] for k in free])
        res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=[self.spec.bounds[k] for k in free],
                       options=LBFGS)
        f0 = fun(x0)[0]
        return at(res.x if res.fun <= f0 else x0)

    def em(self, start: dict, hold_share: dict, w0: np.ndarray | None = None, pi0: dict | None = None) -> dict:
        """the variational EM from hyperparameters `start` and w = 1 (module docstring); returns the run.  w0 and pi0
        (class -> share) replace the starting weights and the round-1 shares, for the check that the answer does not
        depend on them."""
        prob, idx = self.lin.prob, self.lin.idx
        w = np.ones(self.lin.m) if w0 is None else np.array(w0, float)
        logs = dict(start)
        pi = [hold_share.get(c, (pi0 or {}).get(c)) for c in range(self.nc)]
        trace, prev, converged, rounds = [], None, False, 0
        t0 = time.perf_counter()
        while rounds < EM_ROUNDS:
            rounds += 1
            logs = self.maximise(logs, w, logs)
            st = self.state(logs, w, post=True)
            elog = _expected_log_density(self.lin, st)
            for c in range(self.nc):
                m = self.lin.cls == c
                area = prob.area[idx][m]
                if pi[c] is None:
                    pi[c] = _share_start(elog[m], area)
                with np.errstate(divide="ignore"):
                    logit = math.log1p(-pi[c]) - math.log(pi[c]) if 0.0 < pi[c] < 1.0 else (
                        math.inf if pi[c] <= 0.0 else -math.inf)
                w[m] = expit(logit + np.log(area) + elog[m])
                if c not in hold_share:
                    pi[c] = float(1.0 - w[m].mean())
            F = self.bound(self.state(logs, w), w, pi)
            trace.append(F)
            if prev is not None and abs(F - prev) <= EM_REL * abs(F):
                converged = True
                break
            prev = F
        return {"logs": logs, "w": w, "pi": pi, "F": F, "rounds": rounds, "converged": converged, "trace": trace,
                "seconds": time.perf_counter() - t0}


def _hyper(fit: _Fit, logs: dict, pi) -> Hyper:
    sigma2, sill, ell = fit.unpack(logs)
    names = fit.lin.prob.classes
    return Hyper(fit.nu if fit.bend else None, ell, 0.0 if sill is None else sill,
                 {c: float(sigma2[i]) for i, c in enumerate(names)}, {c: float(pi[i]) for i, c in enumerate(names)})


def _natural(key, logv: float) -> float:
    """sigma (ft) for a variance, ft for ell"""
    return math.exp(0.5 * logv) if key[0] in ("noise", "sill") else math.exp(logv)


def _key_name(key, classes) -> str:
    if key[0] == "noise":
        return f"sigma_ft {classes[key[1]]}"
    return {"sill": "sill_sigma_ft", "ell": "ell_ft"}[key[0]]


def _spec(prob: _Problem, bend: bool, hold: Hyper | None) -> tuple[_Spec, dict, dict]:
    b = _bounds(prob)
    lv = tuple(math.log(v) for v in b["variance_ft2"])
    le = tuple(math.log(v) for v in b["ell_ft"])
    keys = [("noise", c) for c in range(len(prob.classes))] + ([("sill",), ("ell",)] if bend else [])
    bounds = {k: (le if k == ("ell",) else lv) for k in keys}
    held, hold_share = {}, {}
    if hold is not None:
        for c, name in enumerate(prob.classes):
            if name in hold.sigma2_ft2:
                held[("noise", c)] = math.log(hold.sigma2_ft2[name])
            if name in hold.share:
                hold_share[c] = float(hold.share[name])
        if bend and hold.sill_ft2 is not None:
            held[("sill",)] = math.log(hold.sill_ft2)
        if bend and hold.ell_ft is not None:
            held[("ell",)] = math.log(hold.ell_ft)
    return _Spec(keys, held, bounds), hold_share, b


def starts(spec: _Spec) -> list[dict]:
    """the middle of the free hyperparameters' log bounds, then every corner of them (the held ones as held)"""
    free = spec.free
    middle = dict(spec.held)
    middle.update({k: 0.5 * sum(spec.bounds[k]) for k in free})
    out = [middle]
    if free:
        for corner in np.array(np.meshgrid(*[spec.bounds[k] for k in free], indexing="ij")).reshape(len(free), -1).T:
            s = dict(spec.held)
            s.update(zip(free, corner, strict=True))
            out.append(s)
    return out


def run_family(sheets: dict, evidence: list, bend: bool, nu: float | None, hold: Hyper | None = None,
               which: list[int] | None = None, w0: np.ndarray | None = None,
               pi0: dict | None = None) -> list[dict]:
    """one family's EM runs from each start (all of `starts`, or those numbered in `which`); w0 / pi0 replace the
    starting weights / round-1 shares (for the check that the answer does not depend on them)"""
    prob = _Problem(sheets, evidence)
    _refusals(prob)
    spec, hold_share, _ = _spec(prob, bend, hold)
    allk = list(range(len(prob.names)))
    fit = _Fit(_Lin(prob, np.arange(prob.n), allk, prob.groups(np.arange(prob.n), allk)), bend, nu, spec)
    st = starts(spec)
    return [fit.em(st[i], hold_share, w0=w0, pi0=pi0) for i in (range(len(st)) if which is None else which)]


def _run_start(args):
    """one start's EM (run_family) with the parent's guard: the entry of a worker process (spawned workers import
    this module by its package name, `sfzmaps.place.stitch`)"""
    global EM_ROUNDS
    sheets, evidence, bend, nu, hold, i, rounds = args
    EM_ROUNDS = rounds
    return run_family(sheets, evidence, bend, nu, hold, which=[i])[0]


def _all_starts(sheets, evidence, bend, nu, hold, count) -> list[dict]:
    """every start's EM, side by side in worker processes, one BLAS thread each (engineering: speed only; the
    machine's own core count, os.cpu_count; each run is the same computation as in one process).  The workers enter
    through `_run_start`.  A script calling fit_joint needs the usual `if __name__ == "__main__":` guard: spawned
    workers re-import the main script."""
    if count == 1:
        return run_family(sheets, evidence, bend, nu, hold, which=[0])
    names = ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    old = {k: os.environ.get(k) for k in names}
    os.environ.update({k: "1" for k in names})
    try:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(count, os.cpu_count() or 1), mp_context=ctx) as pool:
            return list(pool.map(_run_start, [(sheets, evidence, bend, nu, hold, i, EM_ROUNDS)
                                              for i in range(count)]))
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def fit_joint(sheets: dict, evidence: list, bend: bool, families: tuple = FAMILIES,
              hold: Hyper | None = None) -> JointFit:
    """All sheets fitted to each other at once from the ties of every evidence class (see the module docstring).
    Each family is fitted from the middle of the bounds and from every corner; the highest F among converged runs is
    kept.  `hold`: nu, ell, sill and the classes' sigma2 / share present in it are kept, the rest fitted.

    Only the tied sheets are fitted (in the order given); each untied sheet is then added at its rough start, with no
    bend and a group of its own.  With no tie at all nothing is fitted (`fitted` False, `bend` False)."""
    t0 = time.perf_counter()
    in_a_tie = {s for ev in evidence for s in (*ev.a, *ev.b)}
    tied = {k: s for k, s in sheets.items() if k in in_a_tie}
    untied = [k for k in sheets if k not in in_a_tie]
    if not tied:
        return JointFit(names=list(sheets), sims={k: s.stiff for k, s in sheets.items()}, bend=False,
                        hyper=Hyper(None, None, None, {}, {}),
                        weights={ev.name: np.zeros(len(ev.a)) for ev in evidence}, loglik=None, family_loglik={},
                        rounds=0, converged=False, components=[[k] for k in sorted(sheets)],
                        seconds=time.perf_counter() - t0,
                        corrections={k: np.zeros(4) for k in sheets},
                        ft_per_px={k: float(s.ft_per_px) for k, s in sheets.items()}, untied=untied, fitted=False)
    fit = _fit_tied(tied, evidence, bend, families, hold, t0)
    if not untied:
        return fit
    fit.names = list(sheets)
    fit.sims = {k: fit.sims[k] if k in tied else sheets[k].stiff for k in sheets}
    fit.corrections = {k: fit.corrections[k] if k in tied else np.zeros(4) for k in sheets}
    fit.ft_per_px = {k: fit.ft_per_px[k] if k in tied else float(sheets[k].ft_per_px) for k in sheets}
    fit.components = sorted(fit.components + [[k] for k in untied])
    fit.untied = untied
    fit.seconds = time.perf_counter() - t0
    return fit


def _fit_tied(sheets: dict, evidence: list, bend: bool, families: tuple, hold: Hyper | None,
              t0: float) -> JointFit:
    """fit_joint over sheets that are every one in a tie"""
    prob = _Problem(sheets, evidence)
    _refusals(prob)
    spec, hold_share, b = _spec(prob, bend, hold)
    if bend and hold is not None and hold.nu is not None:
        families = (hold.nu,)
    allk = list(range(len(prob.names)))
    groups = prob.groups(np.arange(prob.n), allk)
    lin = _Lin(prob, np.arange(prob.n), allk, groups)
    fams, best = {}, None
    for nu in (families if bend else (None,)):
        fit = _Fit(lin, bend, nu, spec)
        runs = _all_starts(sheets, evidence, bend, nu, hold, len(starts(spec)))
        ok = [r for r in runs if r["converged"]]
        name = "stiff" if nu is None else str(nu)
        rows = [{"start": {_key_name(k, prob.classes): _natural(k, s[k]) for k in spec.free},
                 "end": {_key_name(k, prob.classes): _natural(k, r["logs"][k]) for k in spec.free},
                 "F": r["F"], "rounds": r["rounds"], "converged": r["converged"], "seconds": r["seconds"],
                 "trace": r["trace"]} for s, r in zip(starts(spec), runs, strict=True)]
        top = max(ok, key=lambda r: r["F"]) if ok else None
        on = [] if top is None else [_key_name(k, prob.classes) for k in spec.free
                                     if np.isclose(top["logs"][k], spec.bounds[k], rtol=EM_REL, atol=0.0).any()]
        fams[name] = {"runs": rows, "converged_runs": len(ok), "F": None if top is None else top["F"],
                      "hyper": None if top is None else _hyper(fit, top["logs"], top["pi"]).as_dict(),
                      "on_bound": on,
                      "F_spread": None if not ok else max(r["F"] for r in ok) - min(r["F"] for r in ok)}
        if top is not None and (best is None or top["F"] > best[1]["F"]):
            best = (fit, top, name, on)
    if best is None:                  # nothing converged: a fit that is refused for placements
        fit, top, name, on = _Fit(lin, bend, None if not bend else families[0], spec), runs[0], "none", []
        converged = False
    else:
        fit, top, name, on = best
        converged = True
    st = fit.state(top["logs"], top["w"])
    d = st["d"].reshape(-1, 4)
    alpha = np.c_[st["alpha"][:prob.n], st["alpha"][prob.n:]]
    lin_ = prob.lin0 + d
    sims = {k: _similarity(lin_[n], prob.centre[n]) for n, k in enumerate(prob.names)}
    ends = {}
    if bend:
        for n, k in enumerate(prob.names):
            ma, mb = prob.a == n, prob.b == n
            ends[k] = (np.vstack([prob.xa[ma], prob.xb[mb]]), np.vstack([alpha[ma], -alpha[mb]]))
    hyper = _hyper(fit, top["logs"], top["pi"])
    corner = {"family": name, "runs": len(fams.get(name, {}).get("runs", [])),
              "converged_runs": fams.get(name, {}).get("converged_runs", 0),
              "F_spread": fams.get(name, {}).get("F_spread")}
    return JointFit(names=list(prob.names), sims=sims, bend=bend, hyper=hyper,
                    weights={c: top["w"][prob.cls == i].copy() for i, c in enumerate(prob.classes)},
                    loglik=float(top["F"]), family_loglik={k: v["F"] for k, v in fams.items()},
                    rounds=int(top["rounds"]), converged=converged,
                    components=[[prob.names[k] for k in g] for g in groups],
                    seconds=time.perf_counter() - t0,
                    corrections={k: d[n].copy() for n, k in enumerate(prob.names)}, corner_check=corner,
                    bounds={"variance_ft2": list(b["variance_ft2"]), "ell_ft": list(b["ell_ft"])}, families=fams,
                    on_bound=on, ft_per_px={k: float(prob.ftpx[n]) for n, k in enumerate(prob.names)}, ends=ends)


def require_usable(fit: JointFit) -> None:
    """ValueError when a fitted joint fit cannot be passed on: its EM reached the guard (did not converge), or one of
    its preferred family's fitted parameters sits on a bound of its range (named).  A fit with nothing fitted (no tie
    at all) has nothing to refuse."""
    if not fit.fitted:
        return
    if not fit.converged:
        raise ValueError("the joint fit did not converge (its EM reached the guard): nothing placed")
    if fit.on_bound:
        raise ValueError(f"the joint fit's preferred family has {', '.join(fit.on_bound)} on a bound of its range: "
                         "nothing placed")
