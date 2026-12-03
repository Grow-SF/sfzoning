"""The measured families of the frame decision (design spec section 6) and the border model that stores them.

Every spread the frame decision uses is a `Family`: one Gaussian, or a mixture of Gaussians, on a stated scale ("px",
or "log share" of the page's long side, the caller taking the log). `fit_family` fits one on values measured from the
training frames by EM, optionally beside a uniform "elsewhere" component whose density each value brings with it and
whose share the fit estimates. The number of Gaussians is chosen by held-out likelihood: it grows from one while the
summed log likelihood of each page fold, under a mixture fitted on the other folds, rises. Nothing is typed: no count,
no maximum count, no share, no floor on a spread (owner rule: probabilities with measured spreads, mixtures whose
count is chosen by held-out likelihood, every number measured on the training frames).

`BorderModel` holds every measured number of the frame decision (border offsets about sides, box edges and arcs, the
share of sides that are the page edge, the corner kinds' counts, box depths and fillet radii) and its JSON form, stored
in the frame `model.json`.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

SCALES = ("px", "log share")  # the scales a family's values are on


@dataclass(frozen=True)
class Family:
    """A 1-D Gaussian mixture on `scale`: component weights (summing to 1), means and sds, in the scale's units."""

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

    @classmethod
    def gaussian(cls, scale: str, mean: float, sd: float) -> Family:
        return cls(scale, (1.0,), (float(mean),), (float(sd),))

    def logpdf(self, x: np.ndarray) -> np.ndarray:
        """Log density of each value of `x` (on the family's scale)."""
        x = np.asarray(x, np.float64)
        lj = np.log(self.weights) + norm.logpdf(x[..., None], np.asarray(self.means), np.asarray(self.sds))
        return logsumexp(lj, axis=-1)

    def to_json(self) -> dict:
        return {"scale": self.scale, "weights": [float(v) for v in self.weights],
                "means": [float(v) for v in self.means], "sds": [float(v) for v in self.sds]}

    @classmethod
    def from_json(cls, d: dict) -> Family:
        return cls(d["scale"], tuple(float(v) for v in d["weights"]), tuple(float(v) for v in d["means"]),
                   tuple(float(v) for v in d["sds"]))


def _robust_sd(x: np.ndarray) -> float:
    """The median absolute deviation scaled to a Gaussian's sd (1 / Phi^-1(3/4)); the plain sd if half the values
    tie."""
    mad = float(np.median(np.abs(x - np.median(x))))
    return mad / norm.ppf(0.75) if mad > 0 else float(np.std(x))


_HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)
_MSTEP = 4.0  # computational: SQUAREM's step-length bound grows or shrinks by this factor (its published default)


class _Singular(Exception):
    """A component collapsed onto one value, or emptied: the likelihood is unbounded or the count too large."""


def _em_step(theta: np.ndarray, x: np.ndarray, log_bg: np.ndarray | None, k: int, floor: float):
    """One EM step from `theta` = (weights of the k Gaussians and of the uniform if any, k means, k sds): the next
    theta and the log likelihood at `theta`. Raises `_Singular` on a collapsed or emptied component."""
    w, mu, sd = theta[:-2 * k], theta[-2 * k:-k], theta[-k:]
    with np.errstate(divide="ignore"):
        lw = np.log(w)
    z = (x[:, None] - mu) / sd
    lj = lw[:k] - np.log(sd) - _HALF_LOG_2PI - 0.5 * z * z
    if log_bg is not None:
        lj = np.column_stack([lj, lw[k] + log_bg])
    lli = logsumexp(lj, axis=1)
    r = np.exp(lj - lli[:, None])
    nk = r.sum(axis=0)
    if not np.all(nk[:k] > 0):
        raise _Singular
    g = r[:, :k]
    mu1 = (g * x[:, None]).sum(axis=0) / nk[:k]
    sd1 = np.sqrt((g * (x[:, None] - mu1) ** 2).sum(axis=0) / nk[:k])
    if not np.all(sd1 > floor):
        raise _Singular
    return np.r_[nk / len(x), mu1, sd1], float(lli.sum())


def _valid(theta: np.ndarray, k: int, floor: float) -> bool:
    w, sd = theta[:-2 * k], theta[-k:]
    return bool(np.all(np.isfinite(theta)) and np.all(w >= 0) and np.all(w[:k] > 0) and np.all(sd > floor))


def _em(x: np.ndarray, bg: np.ndarray | None, k: int) -> tuple[Family, float, float] | None:
    """EM for `k` Gaussians (plus the uniform component of density `bg`, if given) on `x`: the family, the uniform
    share and the log likelihood; None when a component collapses onto one value or empties (the likelihood is
    unbounded there, so `k` components are more than the values can carry).

    Start: means at the k-quantiles, every sd the values' robust sd, equal weights over all components. Each round
    takes two EM steps, extrapolates along them and takes one EM step from there (SQUAREM, Varadhan and Roland 2008,
    with its step-length bound that grows or shrinks by `_MSTEP`; computational: it reaches the same fixed point as
    plain EM in far fewer steps, and a round that would not raise the likelihood takes the two plain steps instead).
    Iterates until the log likelihood stops rising at float64 resolution."""
    n = len(x)
    ncomp = k + (bg is not None)
    log_bg = np.log(bg) if bg is not None else None
    # computational: a component narrower than the rounding of a weighted mean of n values (n float spacings of the
    # largest value) sits on one value
    floor = n * np.spacing(np.abs(x).max())
    theta = np.r_[np.full(ncomp, 1.0 / ncomp), np.quantile(x, (np.arange(k) + 0.5) / k), np.full(k, _robust_sd(x))]
    if not _valid(theta, k, floor):
        return None
    step_max = 1.0
    try:
        t1, ll = _em_step(theta, x, log_bg, k, floor)
        while True:
            t2, ll1 = _em_step(t1, x, log_bg, k, floor)
            r, v = t1 - theta, t2 - 2 * t1 + theta
            nv = np.sqrt(v @ v)
            alpha = float(np.clip(np.sqrt(r @ r) / nv, 1.0, step_max)) if nv > 0 else 1.0
            new = theta + 2 * alpha * r + alpha * alpha * v
            nxt = None
            if _valid(new, k, floor):
                try:
                    t_new, _ = _em_step(new, x, log_bg, k, floor)
                    t_next, ll_new = _em_step(t_new, x, log_bg, k, floor)
                    if ll_new >= ll1:
                        nxt = (t_new, t_next, ll_new)
                except _Singular:
                    pass
            if nxt is None:
                t_next, ll2 = _em_step(t2, x, log_bg, k, floor)
                nxt = (t2, t_next, ll2)
                if alpha == step_max:
                    step_max = max(1.0, step_max / _MSTEP)
            elif alpha == step_max:
                step_max *= _MSTEP
            if not nxt[2] > ll:  # computational: the log likelihood stopped rising at float64 resolution
                break
            theta, t1, ll = nxt
    except _Singular:
        return None
    w, mu, sd = theta[:-2 * k], theta[-2 * k:-k], theta[-k:]
    share = float(w[k]) if bg is not None else 0.0
    fam = Family("px", tuple(float(v) for v in w[:k] / w[:k].sum()), tuple(float(v) for v in mu),
                 tuple(float(v) for v in sd))
    return fam, share, ll


def _log_lik(fam: Family, share: float, x: np.ndarray, bg: np.ndarray | None) -> float:
    """Summed log likelihood of `x` under the family (weight 1 - share) beside the uniform (weight share)."""
    lp = np.log1p(-share) + fam.logpdf(x) if share < 1 else np.full(len(x), -np.inf)
    if bg is not None and share > 0:
        lp = np.logaddexp(lp, np.log(share) + np.log(bg))
    return float(lp.sum())


def _held_out(x: np.ndarray, groups: np.ndarray, bg: np.ndarray | None, k: int) -> float | None:
    """Summed log likelihood of each group under `k` components fitted on the other groups; None if any fit is
    singular."""
    total = 0.0
    for g in np.unique(groups):
        test = groups == g
        fit = _em(x[~test], None if bg is None else bg[~test], k)
        if fit is None:
            return None
        fam, share, _ = fit
        total += _log_lik(fam, share, x[test], None if bg is None else bg[test])
    return total


def fit_family(values: np.ndarray, groups: np.ndarray, scale: str,
               background: np.ndarray | None = None) -> tuple[Family, float]:
    """The family of `values` on `scale` and the share of the uniform "elsewhere" component (0.0 without
    `background`; `background[i]` is that component's density at value i, in the family's units).

    The count of Gaussians grows from one while the summed held-out log likelihood rises, each of `groups` (the
    values' page folds) left out in turn; with one group there is nothing to hold out and the count stays one. The
    family is then fitted on all values at the chosen count."""
    x = np.asarray(values, np.float64).ravel()
    groups = np.asarray(groups).ravel()
    bg = None if background is None else np.asarray(background, np.float64).ravel()
    if len(groups) != len(x) or (bg is not None and len(bg) != len(x)):
        raise ValueError("values, groups and background must have one entry per value")
    if len(x) == 0 or not np.all(np.isfinite(x)) or (bg is not None and not np.all(bg > 0)):
        raise ValueError("a family needs finite values (and positive background densities)")
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}; one of {SCALES}")
    k = 1
    if len(np.unique(groups)) > 1:
        score = _held_out(x, groups, bg, 1)
        while score is not None:
            nxt = _held_out(x, groups, bg, k + 1)
            if nxt is None or not nxt > score:
                break
            k, score = k + 1, nxt
    while k >= 1:
        fit = _em(x, bg, k)
        if fit is not None:
            fam, share, _ = fit
            return Family(scale, fam.weights, fam.means, fam.sds), share
        k -= 1
    raise ValueError("the values have no spread: no Gaussian fits them")


@dataclass(frozen=True)
class BorderModel:
    """Every measured number of the frame decision (spec section 6), fitted on the training frames.

    `point_*`: offset of single border points about a side, box edge or arc (px); `fit_*`: offset of the fitted side,
    box edge or arc about the labelled one (px); `edge_share`: the share of sides that are the page edge;
    `corner_counts`: labelled corners by kind (`square`, `box`, `fillet`); `box_depth`, `radius`: box depth and fillet
    radius as log shares of the page's long side; `fitted_on`: what the numbers were fitted on. A family with no data
    is None (and its corner kind's count 0)."""

    point_side: Family | None
    point_box: Family | None
    point_arc: Family | None
    fit_side: Family | None
    fit_box: Family | None
    fit_arc: Family | None
    edge_share: float
    corner_counts: dict[str, int]
    box_depth: Family | None
    radius: Family | None
    fitted_on: dict

    FAMILIES = ("point_side", "point_box", "point_arc", "fit_side", "fit_box", "fit_arc", "box_depth", "radius")

    def to_json(self) -> dict:
        d = {f: (None if getattr(self, f) is None else getattr(self, f).to_json()) for f in self.FAMILIES}
        d.update(edge_share=float(self.edge_share), corner_counts={k: int(v) for k, v in self.corner_counts.items()},
                 fitted_on=self.fitted_on)
        return d

    @classmethod
    def from_json(cls, d: dict) -> BorderModel:
        fams = {f: (None if d[f] is None else Family.from_json(d[f])) for f in cls.FAMILIES}
        return cls(**fams, edge_share=float(d["edge_share"]),
                   corner_counts={k: int(v) for k, v in d["corner_counts"].items()}, fitted_on=d["fitted_on"])
