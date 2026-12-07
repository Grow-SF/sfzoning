"""The corner decision's measured spreads and the `BorderModel` that stores them (the frame `model.json`).

`Family`: a 1-D Gaussian mixture on a stated scale. `fit_family` fits one by EM, optionally beside a uniform
"elsewhere" component whose share it estimates; the count of Gaussians grows from one while the held-out log
likelihood over page folds rises. `Predictive`: the Student-t predictive of a value seen a few times. Both are fitted
by `measure.fit_border_model`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

SCALES = ("px", "log share")  # "log share": log(size / a side)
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

    def to_json(self) -> dict:
        return {"scale": self.scale, "weights": [float(v) for v in self.weights],
                "means": [float(v) for v in self.means], "sds": [float(v) for v in self.sds]}

    @classmethod
    def from_json(cls, d: dict) -> Family:
        return cls(d["scale"], tuple(float(v) for v in d["weights"]), tuple(float(v) for v in d["means"]),
                   tuple(float(v) for v in d["sds"]))


def _robust_sd(x: np.ndarray) -> float:
    """MAD / Phi^-1(3/4); the plain sd if the MAD is 0."""
    mad = float(np.median(np.abs(x - np.median(x))))
    return mad / norm.ppf(0.75) if mad > 0 else float(np.std(x))


_HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)
_MSTEP = 4.0  # typed: SQUAREM's step-length bound factor (its published default)


class _Singular(Exception):
    """A component collapsed onto one value or emptied."""


class _Data:
    """One EM problem's values and reused work arrays (components in rows, values in columns)."""

    def __init__(self, x: np.ndarray, bg: np.ndarray | None, k: int, wt: np.ndarray):
        self.x, self.k, self.wt = x, k, wt
        self.log_bg = np.log(bg) if bg is not None else None
        self.floor = len(x) * np.spacing(np.abs(x).max())  # narrower than a mean's rounding error: on one value
        n = len(x)
        self.a = np.empty((k + (bg is not None), n))
        self.d = np.empty((k, n))
        self.top, self.s = np.empty(n), np.empty(n)
        self.wsum = float(wt.sum())


def _em_step(theta: np.ndarray, p: _Data):
    """One EM step, value i weighted wt_i: (next theta, weighted log likelihood at `theta`), theta = (k weights
    [+ uniform's], k means, k sds). The responsibilities' log-sum-exp is shifted by each value's largest term (one
    exp, in place). Raises `_Singular`."""
    k, x, a = p.k, p.x, p.a
    w, mu, sd = theta[:-2 * k], theta[-2 * k:-k], theta[-k:]
    with np.errstate(divide="ignore"):
        lw = np.log(w)
    g = a[:k]
    np.subtract(x, mu[:, None], out=g)
    g /= sd[:, None]
    np.multiply(g, g, out=g)
    g *= -0.5
    g += (lw[:k] - np.log(sd) - _HALF_LOG_2PI)[:, None]
    if p.log_bg is not None:
        np.add(p.log_bg, lw[k], out=a[k])
    np.max(a, axis=0, out=p.top)
    top = np.where(np.isfinite(p.top), p.top, 0.0)
    a -= top
    np.exp(a, out=a)
    np.sum(a, axis=0, out=p.s)
    with np.errstate(divide="ignore"):
        ll = float(p.wt @ (np.log(p.s) + top))
    a *= p.wt / p.s
    nk = a.sum(axis=1)
    if not np.all(nk[:k] > 0):
        raise _Singular
    mu1 = (g @ x) / nk[:k]
    d = p.d
    np.subtract(x, mu1[:, None], out=d)
    np.multiply(d, d, out=d)
    sd1 = np.sqrt(np.einsum("ij,ij->i", g, d) / nk[:k])
    if not np.all(sd1 > p.floor):
        raise _Singular
    return np.r_[nk / p.wsum, mu1, sd1], ll


def _valid(theta: np.ndarray, k: int, floor: float) -> bool:
    w, sd = theta[:-2 * k], theta[-k:]
    return bool(np.all(np.isfinite(theta)) and np.all(w >= 0) and np.all(w[:k] > 0) and np.all(sd > floor))


def _em(x: np.ndarray, bg: np.ndarray | None, k: int, wt: np.ndarray) -> tuple[Family, float, float] | None:
    """EM for `k` Gaussians (beside a uniform of density `bg` per value, if given) on `x` weighted `wt`: (family,
    uniform share, log likelihood); None if a component collapses or empties.

    Start: means at the k-quantiles (weighted), sds the robust sd, equal weights. Accelerated by SQUAREM (Varadhan
    and Roland 2008), falling back to plain steps when it would not raise the likelihood; stops when the likelihood
    stops rising at float64 resolution."""
    p = _Data(x, bg, k, wt)
    ncomp = k + (bg is not None)
    q = (np.arange(k) + 0.5) / k
    if np.all(wt == wt[0]):
        q = np.quantile(x, q)
    else:  # weighted: each value at the middle of its weight's share of the cumulative weight
        order = np.argsort(x, kind="stable")
        q = np.interp(q, (np.cumsum(wt[order]) - wt[order] / 2) / wt.sum(), x[order])
    theta = np.r_[np.full(ncomp, 1.0 / ncomp), q, np.full(k, _robust_sd(x[wt > 0]))]
    if not _valid(theta, k, p.floor):
        return None
    step_max = 1.0
    try:
        t1, ll = _em_step(theta, p)
        while True:
            t2, ll1 = _em_step(t1, p)
            r, v = t1 - theta, t2 - 2 * t1 + theta
            nv = np.sqrt(v @ v)
            alpha = float(np.clip(np.sqrt(r @ r) / nv, 1.0, step_max)) if nv > 0 else 1.0
            new = theta + 2 * alpha * r + alpha * alpha * v
            nxt = None
            if _valid(new, k, p.floor):
                try:
                    t_new, _ = _em_step(new, p)
                    t_next, ll_new = _em_step(t_new, p)
                    if ll_new >= ll1:
                        nxt = (t_new, t_next, ll_new)
                except _Singular:
                    pass
            if nxt is None:
                t_next, ll2 = _em_step(t2, p)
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
class BorderModel:
    """Every measured number of the corner decision, fitted on the training frames by `measure.fit_border_model`,
    about each page's rectangle from its held-out network output (`sumrect`). A family with no data is None.

    `point_*`, `fit_box`, `fit_arc`: offset (px) of single border points / of the fitted box edge or arc about the
    labelled one. `corner_counts`: labelled corners by kind (`square`, `box`, `fillet`). `box_depth`: a legend box's
    two depths (across its top/bottom, across its left/right side), log shares of the page's long side (d = 2).
    `radius`: a rounded page's radius, its fillets' mean log share of the frame's long side; `radius_within`: a
    fillet's sd about its page's mean. `page_counts`: training pages by corner style (`rounded`, `square`).
    `cover_fillet`, `cover_square`: log printed-arc coverage (`corners.arc_cover`) at labelled fillets and at square
    corners between framed sides, excluding those with none (`*_none` in `cover_counts`) or all (`*_full`) covered.
    `fitted_on`: what each number was fitted on."""

    point_side: Family | None
    point_box: Family | None
    point_arc: Family | None
    fit_box: Family | None
    fit_arc: Family | None
    corner_counts: dict[str, int]
    box_depth: Predictive | None
    radius: Predictive | None
    fitted_on: dict
    page_counts: dict[str, int]
    radius_within: float | None
    cover_fillet: Family | None = None
    cover_square: Family | None = None
    cover_counts: dict | None = None

    FAMILIES = ("point_side", "point_box", "point_arc", "fit_box", "fit_arc", "cover_fillet", "cover_square")
    PREDICTIVES = ("box_depth", "radius")
    KEYS = FAMILIES + PREDICTIVES + ("corner_counts", "page_counts", "radius_within", "cover_counts", "fitted_on")

    def to_json(self) -> dict:
        d = {f: (None if getattr(self, f) is None else getattr(self, f).to_json())
             for f in self.FAMILIES + self.PREDICTIVES}
        d.update(corner_counts={k: int(v) for k, v in self.corner_counts.items()},
                 page_counts={k: int(v) for k, v in self.page_counts.items()},
                 radius_within=None if self.radius_within is None else float(self.radius_within),
                 cover_counts=None if self.cover_counts is None else {k: int(v) for k, v in self.cover_counts.items()},
                 fitted_on=self.fitted_on)
        return d

    @classmethod
    def from_json(cls, d: dict) -> BorderModel:
        fams = {f: (None if d[f] is None else Family.from_json(d[f])) for f in cls.FAMILIES}
        fams.update({f: (None if d[f] is None else Predictive.from_json(d[f])) for f in cls.PREDICTIVES})
        return cls(**fams, corner_counts={k: int(v) for k, v in d["corner_counts"].items()}, fitted_on=d["fitted_on"],
                   page_counts={k: int(v) for k, v in d["page_counts"].items()},
                   radius_within=None if d["radius_within"] is None else float(d["radius_within"]),
                   cover_counts=None if d["cover_counts"] is None else {k: int(v)
                                                                        for k, v in d["cover_counts"].items()})
