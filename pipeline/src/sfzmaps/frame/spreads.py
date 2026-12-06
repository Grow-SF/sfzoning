"""The frame decision's measured spreads and the `BorderModel` that stores them (the frame `model.json`).

`Family`: a 1-D Gaussian mixture on a stated scale. `fit_family` fits one by EM, optionally beside a uniform
"elsewhere" component whose share it estimates; the count of Gaussians grows from one while the held-out log
likelihood over page folds rises. `Predictive`: the Student-t predictive of a size seen a few times.
`OverhangTable`: the overhang's distribution on fixed cells. All are fitted by `measure.fit_border_model`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

SCALES = ("px", "log share", "log px", "logit cover")
# "log share": log(size / page side); "log px": log(size in px); "logit cover": `logit_cover`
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


def logit_cover(k, n) -> np.ndarray:
    """logit((k + 1/2) / (n + 1)) of k covered columns of n (the Jeffreys predictive share, finite at 0 and n)."""
    q = (np.asarray(k, np.float64) + 0.5) / (np.asarray(n, np.float64) + 1.0)
    return np.log(q) - np.log1p(-q)


def _robust_sd(x: np.ndarray) -> float:
    """MAD / Phi^-1(3/4); the plain sd if the MAD is 0."""
    mad = float(np.median(np.abs(x - np.median(x))))
    return mad / norm.ppf(0.75) if mad > 0 else float(np.std(x))


_HALF_LOG_2PI = 0.5 * np.log(2 * np.pi)
_MSTEP = 4.0  # typed: SQUAREM's step-length bound factor (its published default)


class _Singular(Exception):
    """A component collapsed onto one value or emptied."""


def _em_step(theta: np.ndarray, x: np.ndarray, log_bg: np.ndarray | None, k: int, floor: float):
    """One EM step: (next theta, log likelihood at `theta`), theta = (k weights [+ uniform's], k means, k sds).
    Raises `_Singular`."""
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
    """EM for `k` Gaussians (beside a uniform of density `bg` per value, if given) on `x`: (family, uniform share,
    log likelihood); None if a component collapses or empties.

    Start: means at the k-quantiles, sds the robust sd, equal weights. Accelerated by SQUAREM (Varadhan and Roland
    2008), falling back to plain steps when it would not raise the likelihood; stops when the likelihood stops
    rising at float64 resolution."""
    n = len(x)
    ncomp = k + (bg is not None)
    log_bg = np.log(bg) if bg is not None else None
    floor = n * np.spacing(np.abs(x).max())  # narrower than a mean's rounding error: sits on one value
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


def _log_lik(fam: Family, share: float, x: np.ndarray, bg: np.ndarray | None) -> float:
    """Summed log likelihood of `x` under the family (weight 1 - share) beside the uniform (weight share)."""
    lp = np.log1p(-share) + fam.logpdf(x) if share < 1 else np.full(len(x), -np.inf)
    if bg is not None and share > 0:
        lp = np.logaddexp(lp, np.log(share) + np.log(bg))
    return float(lp.sum())


def _fold_fit(x: np.ndarray, bg: np.ndarray | None, k: int) -> tuple[Family, float, float] | None:
    """A fold's fit at `k` components, or if that collapses, the fewer-component fit with the highest likelihood;
    None if none fits."""
    fit = _em(x, bg, k)
    if fit is not None:
        return fit
    fits = [f for f in (_em(x, bg, j) for j in range(k - 1, 0, -1)) if f is not None]
    return max(fits, key=lambda f: f[2]) if fits else None


def _held_out(x: np.ndarray, groups: np.ndarray, bg: np.ndarray | None, k: int) -> float | None:
    """Summed log likelihood of each group under `_fold_fit` on the other groups; None if some fold has no fit."""
    total = 0.0
    for g in np.unique(groups):
        test = groups == g
        fit = _fold_fit(x[~test], None if bg is None else bg[~test], k)
        if fit is None:
            return None
        fam, share, _ = fit
        total += _log_lik(fam, share, x[test], None if bg is None else bg[test])
    return total


def fit_family(values: np.ndarray, groups: np.ndarray, scale: str,
               background: np.ndarray | None = None) -> tuple[Family, float]:
    """(family of `values` on `scale`, uniform "elsewhere" share). `background[i]`: the uniform's density at value i
    (none: share 0.0).

    The count grows from one while the held-out log likelihood over `groups` (page folds) rises (one group: one
    Gaussian); the family is then fitted on all values, at a lower count if that one collapses."""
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

    `point_*`, `fit_*`: offset (px) of single border points / of the fitted side, box edge or arc about the labelled
    one. `edge_share`: chance a side is the page edge, (count + 1/2) / (sides + 1) (Jeffreys predictive).
    `corner_counts`: labelled corners by kind (`square`, `box`, `fillet`). `box_depth`: a legend box's two depths
    (across its top/bottom, across its left/right side), log shares of the page's long side (d = 2). `radius`: a
    rounded page's radius, mean log share of its fillets; `radius_within`: a fillet's sd about its page's mean.
    `page_counts`: training pages by corner style (`rounded`, `square`). `fitted_on`: what each number was fitted on.
    `cover_fillet`, `cover_square`: log printed-arc coverage (`corners.arc_cover`) at labelled fillets and at square
    corners between framed sides, excluding those with none (`*_none` in `cover_counts`) or all (`*_full`) covered.
    Year frame (`year`): `side_off` the share of `fit_side`'s uniform "network edge says nothing" component (density
    1 / page size across the side), Jeffreys predictive as `edge_share`; `year_size` sheet-to-sheet spread of a
    series' frame size about its mean (px; widths and heights pooled, page-edge axes left out); `free_width`,
    `free_height` log(frame size / page side); `overhang` (`OverhangTable`) the px a page edge cuts off a frame
    (`measure.overhang_fit`).
    Side picking (`snap`), per labelled ruled side (`measure.rule_sides`): `cover_frame`, `cover_other` the
    `logit_cover` of the frame rule's covered columns of the span and of every other same-family line's;
    `side_slope`, `side_bow` (mean, sd) of the labelled side's slope (px inward per px along) about the network's
    fitted rectangle and of its bow (px inward at the middle); `piece_slope`, `piece_bow` (a, b) of a piece's spread
    about its whole rule, sd(L) = exp(a + b log L) for a piece of L columns (slope: px per px; bow: px)."""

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
    cover_frame: Family | None = None
    cover_other: Family | None = None
    side_slope: tuple[float, float] | None = None
    side_bow: tuple[float, float] | None = None
    piece_slope: tuple[float, float] | None = None
    piece_bow: tuple[float, float] | None = None

    FAMILIES = ("point_side", "point_box", "point_arc", "fit_side", "fit_box", "fit_arc", "cover_fillet",
                "cover_square", "year_size", "cover_frame", "cover_other")
    PREDICTIVES = ("box_depth", "radius", "free_width", "free_height")
    PAIRS = ("side_slope", "side_bow", "piece_slope", "piece_bow")

    def to_json(self) -> dict:
        d = {f: (None if getattr(self, f) is None else getattr(self, f).to_json())
             for f in self.FAMILIES + self.PREDICTIVES + ("overhang",)}
        d.update(edge_share=float(self.edge_share), corner_counts={k: int(v) for k, v in self.corner_counts.items()},
                 page_counts={k: int(v) for k, v in self.page_counts.items()},
                 radius_within=None if self.radius_within is None else float(self.radius_within),
                 cover_counts=None if self.cover_counts is None else {k: int(v) for k, v in self.cover_counts.items()},
                 side_off=float(self.side_off), fitted_on=self.fitted_on)
        d.update({f: (None if getattr(self, f) is None else [float(v) for v in getattr(self, f)]) for f in self.PAIRS})
        return d

    @classmethod
    def from_json(cls, d: dict) -> BorderModel:
        fams = {f: (None if d[f] is None else Family.from_json(d[f])) for f in cls.FAMILIES}
        fams.update({f: (None if d[f] is None else Predictive.from_json(d[f])) for f in cls.PREDICTIVES})
        fams["overhang"] = None if d["overhang"] is None else OverhangTable.from_json(d["overhang"])
        fams.update({f: (None if d[f] is None else (float(d[f][0]), float(d[f][1]))) for f in cls.PAIRS})
        return cls(**fams, edge_share=float(d["edge_share"]),
                   corner_counts={k: int(v) for k, v in d["corner_counts"].items()}, fitted_on=d["fitted_on"],
                   page_counts={k: int(v) for k, v in d["page_counts"].items()},
                   radius_within=None if d["radius_within"] is None else float(d["radius_within"]),
                   cover_counts=None if d["cover_counts"] is None else {k: int(v)
                                                                        for k, v in d["cover_counts"].items()},
                   side_off=float(d["side_off"]))
