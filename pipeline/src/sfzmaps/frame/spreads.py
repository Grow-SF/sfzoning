"""The frame decision's measured spreads and the `BorderModel` that stores them (the frame `model.json`).

`Family`: a 1-D Gaussian mixture on a stated scale. `fit_family` fits one by EM, optionally beside a uniform
"elsewhere" component whose share it estimates; the count of Gaussians grows from one while the held-out log
likelihood over page folds rises. Covered counts k of n columns: `BetaMix`, beta-binomial with its share from a
Beta mixture (a frame rule), and `LengthMix`, a log-normal length mixture cut by the span (any other line);
`fit_beta_mix`, `fit_length_mix` fit them weighted, their count chosen the same way. `Predictive`: the Student-t
predictive of a size seen a few times. `OverhangTable`: the overhang's distribution on fixed cells. All are fitted
by `measure.fit_border_model`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, digamma, gammaln, log_ndtr, logsumexp
from scipy.stats import norm

SCALES = ("px", "log share", "log px", "log ratio", "logit")
# "log share": log(size / page side); "log px": log(size in px); "log ratio": log(a sheet's frame size / its year's);
# "logit": logit of a reading in (0, 1)
NORM_LOG_C = np.log(np.sqrt(2 * np.pi))  # as `scipy.stats.norm` computes it


@dataclass(frozen=True)
class Family:
    """A 1-D Gaussian mixture on `scale`: weights (summing to 1), means and sds in the scale's units."""

    scale: str
    weights: tuple[float, ...]
    means: tuple[float, ...]
    sds: tuple[float, ...]

    def __post_init__(self):
        if self.scale not in SCALES:
            raise ValueError(f"unknown scale {self.scale!r}; one of {SCALES}")
        if not (len(self.weights) == len(self.means) == len(self.sds) >= 1):
            raise ValueError("a family needs one weight, mean and sd per component")
        if not all(s > 0 for s in self.sds):
            raise ValueError("a family's sds must be positive")

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """log sum_j w_j N(x; mean_j, sd_j) for each value of `x`.

        Bit for bit `scipy.special.logsumexp` over `log(w_j) + scipy.stats.norm.logpdf`, without their overhead; two
        components as larger + log1p(exp(smaller - larger))."""
        x = np.asarray(x, np.float64)
        if x.ndim == 0:
            return self.logpdf(x[None])[0]
        lj = []  # per component: log w_j + log N(x; mean_j, sd_j)
        with np.errstate(divide="ignore", over="ignore"):
            log_w, log_sd = np.log(np.asarray(self.weights, np.float64)), np.log(np.asarray(self.sds, np.float64))
            for m, s, lw, ls in zip(self.means, self.sds, log_w, log_sd):
                z = (x - m) / s
                z *= z
                z *= -0.5
                z -= NORM_LOG_C
                z -= ls
                z += lw
                lj.append(z)
        if len(lj) == 1:
            return lj[0]
        if len(lj) > 2:
            return logsumexp(np.stack(lj, axis=-1), axis=-1)
        top = np.maximum(lj[0], lj[1])
        total = np.minimum(lj[0], lj[1], out=lj[0])
        with np.errstate(invalid="ignore"):
            total -= top
        np.exp(total, out=total)
        np.log1p(total, out=total)
        total += top
        total[np.isneginf(top)] = -np.inf  # both terms -inf
        return total

    def px(self, size: float) -> Family:
        """A "log ratio" family about a size of `size` px as px offsets (its first-order form: means and sds times
        `size`)."""
        if self.scale != "log ratio":
            raise ValueError(f"px of a {self.scale!r} family")
        return Family("px", self.weights, tuple(m * size for m in self.means), tuple(s * size for s in self.sds))

    def to_json(self) -> dict:
        return {"scale": self.scale, "weights": [float(v) for v in self.weights],
                "means": [float(v) for v in self.means], "sds": [float(v) for v in self.sds]}

    @classmethod
    def from_json(cls, d: dict) -> Family:
        return cls(d["scale"], tuple(float(v) for v in d["weights"]), tuple(float(v) for v in d["means"]),
                   tuple(float(v) for v in d["sds"]))


@dataclass(frozen=True)
class BetaMix:
    """A covered count k of n columns, beta-binomial with its share drawn from sum_j w_j Beta(a_j, b_j):
        P(k | n) = C(n, k) sum_j w_j B(k + a_j, n - k + b_j) / B(a_j, b_j).
    Fitted by `fit_beta_mix`."""

    weights: tuple[float, ...]
    a: tuple[float, ...]
    b: tuple[float, ...]

    def __post_init__(self):
        if not (len(self.weights) == len(self.a) == len(self.b) >= 1):
            raise ValueError("a Beta mixture needs one weight, a and b per component")
        if not all(v > 0 for v in self.a + self.b + self.weights):
            raise ValueError("a Beta mixture's weights, a and b must be positive")

    def logpmf(self, k, n) -> np.ndarray:
        """log P(k | n) for each (k, n)."""
        k, n = np.broadcast_arrays(np.asarray(k, np.float64), np.asarray(n, np.float64))
        a, b, w = (np.asarray(v, np.float64) for v in (self.a, self.b, self.weights))
        lj = np.log(w) + betaln(k[..., None] + a, (n - k)[..., None] + b) - betaln(a, b)
        return logsumexp(lj, axis=-1) + log_comb(n, k)

    def to_json(self) -> dict:
        return {"form": "beta-binomial mixture", "weights": [float(v) for v in self.weights],
                "a": [float(v) for v in self.a], "b": [float(v) for v in self.b]}

    @classmethod
    def from_json(cls, d: dict) -> BetaMix:
        return cls(tuple(float(v) for v in d["weights"]), tuple(float(v) for v in d["a"]),
                   tuple(float(v) for v in d["b"]))


def log_comb(n, k) -> np.ndarray:
    """log C(n, k)."""
    return gammaln(np.asarray(n, np.float64) + 1) - gammaln(np.asarray(k, np.float64) + 1) - gammaln(
        np.asarray(n, np.float64) - np.asarray(k, np.float64) + 1)


def log_gauss_mass(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
    """log P(za < Z < zb) of a standard normal, za <= zb, from the nearer tail in logs (exact far into either tail)."""
    za, zb = np.broadcast_arrays(np.asarray(za, np.float64), np.asarray(zb, np.float64))
    flip = za > 0
    lo, hi = np.where(flip, -zb, za), np.where(flip, -za, zb)
    llo, lhi = log_ndtr(lo), log_ndtr(hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = lhi + np.log1p(-np.exp(llo - lhi))
    return np.where(np.isneginf(lhi) | (llo >= lhi), -np.inf, out)


@dataclass(frozen=True)
class LengthMix:
    """A line's covered columns k of a span of n, its length L (px) log-normal, sum_j w_j N(log L; mean_j, sd_j), cut
    by the span:
        P(k | n) = P(k - 1/2 < L < k + 1/2) for k < n,  P(L > n - 1/2) for k = n,  over P(L > 1/2)
    (a line in the span covers a column). Fitted by `fit_length_mix`."""

    weights: tuple[float, ...]
    means: tuple[float, ...]
    sds: tuple[float, ...]

    def __post_init__(self):
        if not (len(self.weights) == len(self.means) == len(self.sds) >= 1):
            raise ValueError("a length mixture needs one weight, mean and sd per component")
        if not all(v > 0 for v in self.weights + self.sds):
            raise ValueError("a length mixture's weights and sds must be positive")

    def logpmf(self, k, n) -> np.ndarray:
        """log P(k | n) for each (k, n), 1 <= k <= n."""
        k, n = np.broadcast_arrays(np.asarray(k, np.float64), np.asarray(n, np.float64))
        w, m, s = (np.asarray(v, np.float64) for v in (self.weights, self.means, self.sds))
        lo = np.log(k - 0.5)[..., None]
        hi = np.where(k < n, np.log(k + 0.5), np.inf)[..., None]
        lw = np.log(w)
        mass = logsumexp(lw + log_gauss_mass((lo - m) / s, (hi - m) / s), axis=-1)
        return mass - logsumexp(lw + log_ndtr((m - math.log(0.5)) / s), axis=-1)

    def to_json(self) -> dict:
        return {"form": "length mixture", "weights": [float(v) for v in self.weights],
                "means": [float(v) for v in self.means], "sds": [float(v) for v in self.sds]}

    @classmethod
    def from_json(cls, d: dict) -> LengthMix:
        return cls(tuple(float(v) for v in d["weights"]), tuple(float(v) for v in d["means"]),
                   tuple(float(v) for v in d["sds"]))


def count_from_json(d: dict) -> BetaMix | LengthMix:
    """A count mixture from its JSON, by its "form"."""
    return LengthMix.from_json(d) if d["form"] == "length mixture" else BetaMix.from_json(d)


# typed, computational: the box for log a, log b in the beta-binomial M step (1e-8 to 1e8) and for a length
# component's log sd (1e-8 to 1e8 in log px); a fit on an edge is reported. EM's stop: a relative rise under
# L-BFGS-B's default ftol (2.2e-9) on its own scale max(|ll|, 1), which its M step cannot resolve.
_LOG_AB = math.log(1e8)
_EM_RTOL = 2.2e-9


def _bb_terms(k, n, la, lb):
    """Per value: log B(k + a, n - k + b) - log B(a, b), and its gradient in (log a, log b)."""
    a, b = math.exp(la), math.exp(lb)
    ll = betaln(k + a, n - k + b) - betaln(a, b)
    common = digamma(a + b) - digamma(n + a + b)
    return ll, a * (digamma(k + a) - digamma(a) + common), b * (digamma(n - k + b) - digamma(b) + common)


def _m_step(k, n, r, start):
    """The (log a, log b) maximizing sum_i r_i log BB(k_i | n_i; a, b), L-BFGS-B from `start` in the box."""
    def f(t):
        ll, ga, gb = _bb_terms(k, n, t[0], t[1])
        return -float(r @ ll), -np.array([r @ ga, r @ gb])
    res = minimize(f, start, jac=True, method="L-BFGS-B", bounds=[(-_LOG_AB, _LOG_AB)] * 2)
    return res.x


def _bb_em(k, n, wt, m: int):
    """EM for `m` beta-binomial components on (k, n), each value weighted `wt`: (mixture, weighted log likelihood,
    components on the box's edge); None if a component empties. Start: values split into m runs of equal weight by
    share k / n, each run's maximum likelihood Beta."""
    order = np.argsort(k / n, kind="stable")
    cw = np.cumsum(wt[order])
    run = np.minimum((cw - wt[order] / 2) * m // cw[-1], m - 1).astype(np.int64) if cw[-1] > 0 else None
    if run is None:
        return None
    r = np.zeros((len(k), m))
    r[order, run] = 1.0
    theta = np.zeros((m, 2))
    ll_old = -np.inf
    while True:
        rw = r * wt[:, None]
        nk = rw.sum(axis=0)
        if not np.all(nk > 0):
            return None
        w = nk / nk.sum()
        theta = np.array([_m_step(k, n, rw[:, j], theta[j]) for j in range(m)])
        lj = np.log(w) + np.column_stack([_bb_terms(k, n, la, lb)[0] for la, lb in theta])
        lli = logsumexp(lj, axis=1)
        ll = float(wt @ lli)
        r = np.exp(lj - lli[:, None])
        if not ll - ll_old > _EM_RTOL * max(abs(ll), 1.0):
            break
        ll_old = ll
    edge = [j for j in range(m) if np.any(np.abs(theta[j]) >= _LOG_AB)]
    return BetaMix(tuple(float(v) for v in w), tuple(float(math.exp(v)) for v in theta[:, 0]),
                   tuple(float(math.exp(v)) for v in theta[:, 1])), ll, edge


def _log_phi_ratio(z: np.ndarray, log_den: np.ndarray) -> np.ndarray:
    """phi(z) / exp(log_den), 0 where z is infinite."""
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.exp(-0.5 * z ** 2 - 0.5 * math.log(2 * math.pi) - log_den)
    return np.where(np.isfinite(z), out, 0.0)


def _length_nll(th, lo, hi, wt, m: int):
    """`LengthMix`'s weighted negative log likelihood and its gradient in th = (weight logits, means, log sds), the
    counts' log interval ends `lo`, `hi` (n, 1) (`LengthMix.logpmf`)."""
    lw = th[:m] - logsumexp(th[:m])
    mu, ls = th[m:2 * m], th[2 * m:]
    sd = np.exp(ls)
    za, zb = (lo - mu) / sd, (hi - mu) / sd
    lm = log_gauss_mass(za, zb)  # (n, m)
    top = lw + lm
    num = logsumexp(top, axis=1)
    r = np.exp(top - num[:, None])
    pa, pb = _log_phi_ratio(za, lm), _log_phi_ratio(zb, lm)
    with np.errstate(invalid="ignore"):
        zpb = np.where(np.isfinite(zb), zb * pb, 0.0)
    c = (mu - math.log(0.5)) / sd
    lt = log_ndtr(c)
    den = float(logsumexp(lw + lt))
    sj = np.exp(lw + lt - den)
    pc = _log_phi_ratio(c, lt)
    W = float(wt.sum())
    rw = r * wt[:, None]
    g_w = rw.sum(axis=0) - W * sj
    with np.errstate(invalid="ignore"):  # a component with no mass at a value (r = 0) adds nothing there
        d_mu, d_ls = np.where(rw > 0, rw * (pa - pb), 0.0), np.where(rw > 0, rw * (za * pa - zpb), 0.0)
        t_mu, t_ls = np.where(sj > 0, sj * pc, 0.0), np.where(sj > 0, sj * c * pc, 0.0)
    g_mu = d_mu.sum(axis=0) / sd - W * t_mu / sd
    g_ls = d_ls.sum(axis=0) + W * t_ls
    return -(float(wt @ num) - W * den), -np.r_[g_w, g_mu, g_ls]


def _length_fit(k, n, wt, m: int):
    """Maximum likelihood `LengthMix` of `m` components on (k, n) weighted `wt`, L-BFGS-B on (weight logits, means,
    log sds) from means at m weighted quantiles of log k and sds their spread: (mixture, weighted log likelihood,
    components with a log sd on the box's edge); None if a weight underflows."""
    if not wt.sum() > 0:
        return None
    lk = np.log(k)
    order = np.argsort(lk, kind="stable")
    cw = np.cumsum(wt[order]) / wt.sum()
    q = np.interp((np.arange(m) + 0.5) / m, cw, lk[order])
    mu0 = float(wt @ lk / wt.sum())
    sd0 = math.sqrt(max(float(wt @ (lk - mu0) ** 2 / wt.sum()), np.spacing(1.0)))
    th0 = np.r_[np.zeros(m), q, np.full(m, math.log(sd0))]

    lo = np.log(k - 0.5)[:, None]
    hi = np.where(k < n, np.log(k + 0.5), np.inf)[:, None]
    res = minimize(_length_nll, th0, args=(lo, hi, wt, m), jac=True, method="L-BFGS-B",
                   bounds=[(None, None)] * (2 * m) + [(-_LOG_AB, _LOG_AB)] * m)
    lw = res.x[:m] - logsumexp(res.x[:m])
    if not np.all(np.isfinite(lw)) or not np.all(np.exp(lw) > 0):
        return None
    edge = [j for j in range(m) if abs(res.x[2 * m + j]) >= _LOG_AB]
    return LengthMix(tuple(map(float, np.exp(lw))), tuple(map(float, res.x[m:2 * m])),
                     tuple(map(float, np.exp(res.x[2 * m:])))), -float(res.fun), edge


def _grow(fit, k, n, wt, groups) -> tuple:
    """(mixture, record) of `fit` (`_bb_em` or `_length_fit`): the component count grows from one while the
    held-out weighted log likelihood over `groups` (page folds) rises, a fold whose fit fails scored at its best
    smaller count; then the mixture at that count (or the largest below that fits) on all values. The record gives
    the count, the held-out log likelihood per count tried and the components on the box's edge."""

    def held_out(m):
        total = 0.0
        for g in np.unique(groups):
            test = groups == g
            f = fit(k[~test], n[~test], wt[~test], m)
            if f is None:
                smaller = [x for x in (fit(k[~test], n[~test], wt[~test], j) for j in range(m - 1, 0, -1))
                           if x is not None]
                if not smaller:
                    return None
                f = max(smaller, key=lambda x: x[1])
            total += float(wt[test] @ f[0].logpmf(k[test], n[test]))
        return total

    m, held = 1, {}
    if len(np.unique(groups)) > 1:
        score = held_out(1)
        held["1"] = score
        while score is not None:
            nxt = held_out(m + 1)
            held[str(m + 1)] = nxt
            if nxt is None or not nxt > score:
                break
            m, score = m + 1, nxt
    while m >= 1:
        f = fit(k, n, wt, m)
        if f is not None:
            return f[0], {"values": int(len(k)), "weight": float(wt.sum()), "components": m,
                          "held_out_log_lik": held, "on_box_edge": f[2]}
        m -= 1
    raise ValueError("no mixture fits the counts")


def _count_args(k, n, groups, weights):
    k, n = np.asarray(k, np.float64).ravel(), np.asarray(n, np.float64).ravel()
    groups = np.asarray(groups).ravel()
    wt = np.ones(len(k)) if weights is None else np.asarray(weights, np.float64).ravel()
    if not (len(k) == len(n) == len(groups) == len(wt) >= 1) or not np.all((k >= 0) & (k <= n) & (n >= 1)):
        raise ValueError("counts need 0 <= k <= n, n >= 1, one group and weight each")
    if not (np.all(wt >= 0) and wt.sum() > 0):
        raise ValueError("count weights must be >= 0 with a positive sum")
    return k, n, wt, groups


def fit_beta_mix(k, n, groups, weights=None) -> tuple[BetaMix, dict]:
    """(`BetaMix` of covered counts `k` of `n` columns, each weighted `weights` (default 1), record), count by
    held-out likelihood over `groups` (`_grow`)."""
    k, n, wt, groups = _count_args(k, n, groups, weights)
    return _grow(_bb_em, k, n, wt, groups)


def fit_length_mix(k, n, groups, weights=None) -> tuple[LengthMix, dict]:
    """(`LengthMix` of covered counts `k` >= 1 of `n` columns, each weighted `weights` (default 1), record), count
    by held-out likelihood over `groups` (`_grow`)."""
    k, n, wt, groups = _count_args(k, n, groups, weights)
    if not np.all(k >= 1):
        raise ValueError("a length mixture needs counts k >= 1")
    return _grow(_length_fit, k, n, wt, groups)


def _robust_sd(x: np.ndarray) -> float:
    """MAD / Phi^-1(3/4); the plain sd if the MAD is 0."""
    mad = float(np.median(np.abs(x - np.median(x))))
    return mad / norm.ppf(0.75) if mad > 0 else float(np.std(x))


_HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)
_MSTEP = 4.0  # typed: SQUAREM's step-length bound factor (its published default)


class _Singular(Exception):
    """A component collapsed onto one value or emptied."""


def _em_step(theta: np.ndarray, x: np.ndarray, log_bg: np.ndarray | None, k: int, floor: float, wt: np.ndarray):
    """One EM step, value i weighted wt_i: (next theta, weighted log likelihood at `theta`), theta = (k weights
    [+ uniform's], k means, k sds). Raises `_Singular`."""
    w, mu, sd = theta[:-2 * k], theta[-2 * k:-k], theta[-k:]
    with np.errstate(divide="ignore"):
        lw = np.log(w)
    z = (x[:, None] - mu) / sd
    lj = lw[:k] - np.log(sd) - _HALF_LOG_2PI - 0.5 * z * z
    if log_bg is not None:
        lj = np.column_stack([lj, lw[k] + log_bg])
    lli = logsumexp(lj, axis=1)
    r = np.exp(lj - lli[:, None]) * wt[:, None]
    nk = r.sum(axis=0)
    if not np.all(nk[:k] > 0):
        raise _Singular
    g = r[:, :k]
    mu1 = (g * x[:, None]).sum(axis=0) / nk[:k]
    sd1 = np.sqrt((g * (x[:, None] - mu1) ** 2).sum(axis=0) / nk[:k])
    if not np.all(sd1 > floor):
        raise _Singular
    return np.r_[nk / wt.sum(), mu1, sd1], float(wt @ lli)


def _valid(theta: np.ndarray, k: int, floor: float) -> bool:
    w, sd = theta[:-2 * k], theta[-k:]
    return bool(np.all(np.isfinite(theta)) and np.all(w >= 0) and np.all(w[:k] > 0) and np.all(sd > floor))


def _em(x: np.ndarray, bg: np.ndarray | None, k: int, wt: np.ndarray) -> tuple[Family, float, float] | None:
    """EM for `k` Gaussians (beside a uniform of density `bg` per value, if given) on `x` weighted `wt`: (family,
    uniform share, log likelihood); None if a component collapses or empties.

    Start: means at the k-quantiles (weighted), sds the robust sd, equal weights. Accelerated by SQUAREM (Varadhan
    and Roland 2008), falling back to plain steps when it would not raise the likelihood; stops when the likelihood
    stops rising at float64 resolution."""
    n = len(x)
    ncomp = k + (bg is not None)
    log_bg = np.log(bg) if bg is not None else None
    floor = n * np.spacing(np.abs(x).max())  # narrower than a mean's rounding error: sits on one value
    p = (np.arange(k) + 0.5) / k
    if np.all(wt == wt[0]):
        q = np.quantile(x, p)
    else:  # weighted: each value at the middle of its weight's share of the cumulative weight
        order = np.argsort(x, kind="stable")
        q = np.interp(p, (np.cumsum(wt[order]) - wt[order] / 2) / wt.sum(), x[order])
    theta = np.r_[np.full(ncomp, 1.0 / ncomp), q, np.full(k, _robust_sd(x[wt > 0]))]
    if not _valid(theta, k, floor):
        return None
    step_max = 1.0
    try:
        t1, ll = _em_step(theta, x, log_bg, k, floor, wt)
        while True:
            t2, ll1 = _em_step(t1, x, log_bg, k, floor, wt)
            r, v = t1 - theta, t2 - 2 * t1 + theta
            nv = np.sqrt(v @ v)
            alpha = float(np.clip(np.sqrt(r @ r) / nv, 1.0, step_max)) if nv > 0 else 1.0
            new = theta + 2 * alpha * r + alpha * alpha * v
            nxt = None
            if _valid(new, k, floor):
                try:
                    t_new, _ = _em_step(new, x, log_bg, k, floor, wt)
                    t_next, ll_new = _em_step(t_new, x, log_bg, k, floor, wt)
                    if ll_new >= ll1:
                        nxt = (t_new, t_next, ll_new)
                except _Singular:
                    pass
            if nxt is None:
                t_next, ll2 = _em_step(t2, x, log_bg, k, floor, wt)
                nxt = (t2, t_next, ll2)
                if alpha == step_max:
                    step_max = max(1.0, step_max / _MSTEP)
            elif alpha == step_max:
                step_max *= _MSTEP
            if not nxt[2] > ll:
                break
            theta, t1, ll = nxt
    except _Singular:
        return None
    w, mu, sd = theta[:-2 * k], theta[-2 * k:-k], theta[-k:]
    share = float(w[k]) if bg is not None else 0.0
    fam = Family("px", tuple(float(v) for v in w[:k] / w[:k].sum()), tuple(float(v) for v in mu),
                 tuple(float(v) for v in sd))
    return fam, share, ll


def _log_lik(fam: Family, share: float, x: np.ndarray, bg: np.ndarray | None, wt: np.ndarray) -> float:
    """Log likelihood of `x` weighted `wt` under the family (weight 1 - share) beside the uniform (weight share)."""
    lp = np.log1p(-share) + fam.logpdf(x) if share < 1 else np.full(len(x), -np.inf)
    if bg is not None and share > 0:
        lp = np.logaddexp(lp, np.log(share) + np.log(bg))
    return float(wt @ lp)


def _fold_fit(x: np.ndarray, bg: np.ndarray | None, k: int, wt: np.ndarray) -> tuple[Family, float, float] | None:
    """A fold's fit at `k` components, or if that collapses, the fewer-component fit with the highest likelihood;
    None if none fits."""
    fit = _em(x, bg, k, wt)
    if fit is not None:
        return fit
    fits = [f for f in (_em(x, bg, j, wt) for j in range(k - 1, 0, -1)) if f is not None]
    return max(fits, key=lambda f: f[2]) if fits else None


def _held_out(x: np.ndarray, groups: np.ndarray, bg: np.ndarray | None, k: int, wt: np.ndarray) -> float | None:
    """Summed log likelihood of each group under `_fold_fit` on the other groups; None if some fold has no fit."""
    total = 0.0
    for g in np.unique(groups):
        test = groups == g
        fit = _fold_fit(x[~test], None if bg is None else bg[~test], k, wt[~test])
        if fit is None:
            return None
        fam, share, _ = fit
        total += _log_lik(fam, share, x[test], None if bg is None else bg[test], wt[test])
    return total


def fit_family(values: np.ndarray, groups: np.ndarray, scale: str, background: np.ndarray | None = None,
               weights: np.ndarray | None = None) -> tuple[Family, float]:
    """(family of `values` on `scale`, uniform "elsewhere" share). `background[i]`: the uniform's density at value i
    (none: share 0.0); `weights[i]` value i's weight (default 1).

    The count grows from one while the held-out log likelihood over `groups` (page folds) rises (one group: one
    Gaussian); the family is then fitted on all values, at a lower count if that one collapses."""
    x = np.asarray(values, np.float64).ravel()
    groups = np.asarray(groups).ravel()
    bg = None if background is None else np.asarray(background, np.float64).ravel()
    wt = np.ones(len(x)) if weights is None else np.asarray(weights, np.float64).ravel()
    if len(groups) != len(x) or (bg is not None and len(bg) != len(x)) or len(wt) != len(x):
        raise ValueError("values, groups, background and weights must have one entry per value")
    if not (np.all(wt >= 0) and wt.sum() > 0):
        raise ValueError("weights must be >= 0 with a positive sum")
    if len(x) == 0 or not np.all(np.isfinite(x)) or (bg is not None and not np.all(bg > 0)):
        raise ValueError("a family needs finite values (and positive background densities)")
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}; one of {SCALES}")
    k = 1
    if len(np.unique(groups)) > 1:
        score = _held_out(x, groups, bg, 1, wt)
        while score is not None:
            nxt = _held_out(x, groups, bg, k + 1, wt)
            if nxt is None or not nxt > score:
                break
            k, score = k + 1, nxt
    while k >= 1:
        fit = _em(x, bg, k, wt)
        if fit is not None:
            fam, share, _ = fit
            return Family(scale, fam.weights, fam.means, fam.sds), share
        k -= 1
    raise ValueError("the values have no spread: no Gaussian fits them")


@dataclass(frozen=True)
class Predictive:
    """Posterior predictive of the next of n d-dimensional Gaussian values (unknown mean and covariance, Jeffreys
    prior): a Student-t about their `mean` on `scale`,
        df = n - d,  cov = S (n + 1) / (n df),  S the values' scatter matrix."""

    scale: str
    df: float
    mean: tuple[float, ...]
    cov: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if self.scale not in SCALES:
            raise ValueError(f"unknown scale {self.scale!r}; one of {SCALES}")
        c = np.asarray(self.cov, np.float64)
        if not (self.df > 0 and c.shape == (len(self.mean), len(self.mean)) and np.all(np.linalg.eigvalsh(c) > 0)):
            raise ValueError("a predictive needs positive df and a positive definite d x d scale matrix")

    @classmethod
    def of(cls, values, scale: str) -> Predictive | None:
        """The predictive of `values` (n, d) or (n,); None if n <= d or there is no spread."""
        x = np.asarray(values, np.float64)
        x = x[:, None] if x.ndim == 1 else x
        n, d = x.shape
        if n <= d:
            return None
        m = x.mean(axis=0)
        S = (x - m).T @ (x - m)
        df = float(n - d)
        cov = S * (n + 1) / (n * df)
        if not np.all(np.linalg.eigvalsh(cov) > 0):
            return None
        return cls(scale, df, tuple(float(v) for v in m), tuple(tuple(float(v) for v in r) for r in cov))

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """Log density of each value (last axis of length d; optional when d = 1)."""
        d = len(self.mean)
        x = np.asarray(x, np.float64)
        x = x[..., None] if d == 1 and (x.ndim == 0 or x.shape[-1] != 1) else x
        c = np.asarray(self.cov, np.float64)
        z = x - np.asarray(self.mean)
        q = np.einsum("...i,ij,...j->...", z, np.linalg.inv(c), z)
        nu = self.df
        return (gammaln((nu + d) / 2) - gammaln(nu / 2) - d / 2 * np.log(nu * np.pi)
                - 0.5 * np.linalg.slogdet(c)[1] - (nu + d) / 2 * np.log1p(q / nu))

    def to_json(self) -> dict:
        return {"scale": self.scale, "df": float(self.df), "mean": [float(v) for v in self.mean],
                "cov": [[float(v) for v in r] for r in self.cov]}

    @classmethod
    def from_json(cls, d: dict) -> Predictive:
        return cls(d["scale"], float(d["df"]), tuple(float(v) for v in d["mean"]),
                   tuple(tuple(float(v) for v in r) for r in d["cov"]))


@dataclass(frozen=True)
class OverhangTable:
    """The overhang h (px of the year's frame a page edge cuts off) on fixed cells of o: `edges` 0 = o_0 < ... < o_n
    (px), `log_masses` log mass per cell (-inf: none), `log_beyond` log mass above o_n (past every page; no term sees
    it). Mass is even in o within the first cell, in log o within the rest (`year._h_log_mass`). Made by
    `measure.overhang_table`."""

    edges: tuple[float, ...]
    log_masses: tuple[float, ...]
    log_beyond: float

    def __post_init__(self):
        e = np.asarray(self.edges, np.float64)
        if len(e) != len(self.log_masses) + 1 or len(e) < 2:
            raise ValueError("an overhang table needs one more edge than cells, and a cell")
        if e[0] != 0.0 or not np.all(np.diff(e) > 0):
            raise ValueError("an overhang table's edges start at 0 and increase")

    def to_json(self) -> dict:
        lm = [None if math.isinf(v) else float(v) for v in self.log_masses]  # null: -inf (JSON has no -inf)
        return {"form": "table", "edges": [float(v) for v in self.edges], "log_masses": lm,
                "log_beyond": None if math.isinf(self.log_beyond) else float(self.log_beyond)}

    @classmethod
    def from_json(cls, d: dict) -> OverhangTable:
        return cls(tuple(float(v) for v in d["edges"]),
                   tuple(-math.inf if v is None else float(v) for v in d["log_masses"]),
                   -math.inf if d["log_beyond"] is None else float(d["log_beyond"]))


@dataclass(frozen=True)
class BorderModel:
    """Every measured number of the frame decision, fitted on the training frames by `measure.fit_border_model`.
    A family with no data is None.

    `point_*`, `fit_box`, `fit_arc`: offset (px) of single border points / of the fitted box edge or arc about the
    labelled one. `edge_share`: chance a side is the page edge, (count + 1/2) / (sides + 1) (Jeffreys predictive).
    `corner_counts`: labelled corners by kind (`square`, `box`, `fillet`). `box_depth`: a legend box's two depths
    (across its top/bottom, across its left/right side), log shares of the page's long side (d = 2). `radius`: a
    rounded page's radius, its fillets' mean log share of the frame's long side; `radius_within`: a fillet's sd
    about its page's mean.
    `page_counts`: training pages by corner style (`rounded`, `square`). `fitted_on`: what each number was fitted on.
    `cover_fillet`, `cover_square`: log printed-arc coverage (`corners.arc_cover`) at labelled fillets and at square
    corners between framed sides, excluding those with none (`*_none` in `cover_counts`) or all (`*_full`) covered.
    Side picking (`snap`; `measure.side_rows`, in the network's fitted rectangle and its sides' spans):
      `fit_side` the network's side less the labelled frame rule's inner face (px, + inward), beside a uniform across
        the page of share `side_off` (Jeffreys predictive as `edge_share`); `fit_edge`, `edge_off` the same less the
        paper's edge on labelled page-edge sides;
      `cover_frame` (`BetaMix`) the labelled frame rule's covered columns k of the span's n, each side weighted by its
        match to the label; `cover_near`, `cover_far` every other same-family line's, weighted by its offset from
        the network's side under `fit_side` against the uniform (near) or not (far), each a share (`BetaMix`) or a
        length (`LengthMix`), the form with the higher held-out likelihood (`count_from_json`);
      `read_inside_net_in`, `read_outside_net_in`, `read_inside_net_out`, `read_outside_net_out`: logit of a line's
        reading (network p1 + p2 over its ink) for lines inward / at or outward of the labelled side, inward / not of
        the network's side, each beside a uniform over every logit a float64 reading takes (`snap.LOGIT_SPAN`) of
        share `read_off[name]` (Jeffreys predictive);
      `line_rate`: other same-family lines per px across inward of the labelled side (Jeffreys gamma predictive,
        (count + 1/2) / px); `reading_power` tau, the power on the readings' summed log ratio that best picks the
        labelled sides' own candidates (`measure._reading_power`; None: 1);
      `side_slope`, `side_bow` (mean, sd) of the labelled side's slope (px inward per px along) about the network's
        rectangle and of its bow (px inward at the middle); `piece_slope`, `piece_bow` (a, b) of a piece's spread
        about its whole rule, sd(L) = exp(a + b log L) for a piece of L columns (slope: px per px; bow: px).
    Year frame (`year`): `year_size` log(sheet's frame size / the year's), centred components ("log ratio"),
    `year_sharing` "sheet" (each sheet's axis draws its own component) or "year" (each year's axis one), chosen by
    held-out likelihood (`measure._year_fields`); `free_width`, `free_height` log(frame size / page side); `overhang`
    (`OverhangTable`) the px a page edge cuts off a frame (`measure.overhang_fit`)."""

    point_side: Family | None
    point_box: Family | None
    point_arc: Family | None
    fit_side: Family | None
    fit_box: Family | None
    fit_arc: Family | None
    edge_share: float
    corner_counts: dict[str, int]
    box_depth: Predictive | None
    radius: Predictive | None
    fitted_on: dict
    page_counts: dict[str, int]
    radius_within: float | None
    cover_fillet: Family | None = None
    cover_square: Family | None = None
    cover_counts: dict | None = None
    side_off: float = 0.0
    year_size: Family | None = None
    free_width: Predictive | None = None
    free_height: Predictive | None = None
    overhang: OverhangTable | None = None
    cover_frame: BetaMix | None = None
    cover_near: BetaMix | LengthMix | None = None
    cover_far: BetaMix | LengthMix | None = None
    side_slope: tuple[float, float] | None = None
    side_bow: tuple[float, float] | None = None
    piece_slope: tuple[float, float] | None = None
    piece_bow: tuple[float, float] | None = None
    fit_edge: Family | None = None
    edge_off: float = 0.0
    read_inside_net_in: Family | None = None
    read_outside_net_in: Family | None = None
    read_inside_net_out: Family | None = None
    read_outside_net_out: Family | None = None
    line_rate: float | None = None
    year_sharing: str = "sheet"
    reading_power: float | None = None
    read_off: dict[str, float] | None = None

    FAMILIES = ("point_side", "point_box", "point_arc", "fit_side", "fit_box", "fit_arc", "cover_fillet",
                "cover_square", "year_size", "fit_edge", "read_inside_net_in", "read_outside_net_in",
                "read_inside_net_out", "read_outside_net_out")
    BETAS = ("cover_frame",)
    LENGTHS = ("cover_near", "cover_far")
    PREDICTIVES = ("box_depth", "radius", "free_width", "free_height")
    PAIRS = ("side_slope", "side_bow", "piece_slope", "piece_bow")
    RATES = ("line_rate", "reading_power")
    SHARINGS = ("sheet", "year")

    def __post_init__(self):
        if self.year_sharing not in self.SHARINGS:
            raise ValueError(f"year_sharing {self.year_sharing!r}: one of {self.SHARINGS}")

    def to_json(self) -> dict:
        d = {f: (None if getattr(self, f) is None else getattr(self, f).to_json())
             for f in self.FAMILIES + self.BETAS + self.LENGTHS + self.PREDICTIVES + ("overhang",)}
        d.update(edge_share=float(self.edge_share), corner_counts={k: int(v) for k, v in self.corner_counts.items()},
                 page_counts={k: int(v) for k, v in self.page_counts.items()},
                 radius_within=None if self.radius_within is None else float(self.radius_within),
                 cover_counts=None if self.cover_counts is None else {k: int(v) for k, v in self.cover_counts.items()},
                 side_off=float(self.side_off), edge_off=float(self.edge_off), year_sharing=self.year_sharing,
                 read_off=None if self.read_off is None else {k: float(v) for k, v in self.read_off.items()},
                 fitted_on=self.fitted_on)
        d.update({f: (None if getattr(self, f) is None else [float(v) for v in getattr(self, f)]) for f in self.PAIRS})
        d.update({f: (None if getattr(self, f) is None else float(getattr(self, f))) for f in self.RATES})
        return d

    @classmethod
    def from_json(cls, d: dict) -> BorderModel:
        fams = {f: (None if d[f] is None else Family.from_json(d[f])) for f in cls.FAMILIES}
        fams.update({f: (None if d[f] is None else BetaMix.from_json(d[f])) for f in cls.BETAS})
        fams.update({f: (None if d[f] is None else count_from_json(d[f])) for f in cls.LENGTHS})
        fams.update({f: (None if d[f] is None else Predictive.from_json(d[f])) for f in cls.PREDICTIVES})
        fams["overhang"] = None if d["overhang"] is None else OverhangTable.from_json(d["overhang"])
        fams.update({f: (None if d[f] is None else (float(d[f][0]), float(d[f][1]))) for f in cls.PAIRS})
        fams.update({f: (None if d[f] is None else float(d[f])) for f in cls.RATES})
        return cls(**fams, edge_share=float(d["edge_share"]),
                   corner_counts={k: int(v) for k, v in d["corner_counts"].items()}, fitted_on=d["fitted_on"],
                   page_counts={k: int(v) for k, v in d["page_counts"].items()},
                   radius_within=None if d["radius_within"] is None else float(d["radius_within"]),
                   cover_counts=None if d["cover_counts"] is None else {k: int(v)
                                                                        for k, v in d["cover_counts"].items()},
                   side_off=float(d["side_off"]), edge_off=float(d["edge_off"]), year_sharing=d["year_sharing"],
                   read_off=None if d["read_off"] is None else {k: float(v) for k, v in d["read_off"].items()})
