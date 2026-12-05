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

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import norm

SCALES = ("px", "log share", "log px")  # the scales a family's values are on ("log px": the log of a size in px)
NORM_LOG_C = np.log(np.sqrt(2 * np.pi))  # a Gaussian's log normalising constant, as `scipy.stats.norm` computes it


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
        """Log density of each value of `x` (on the family's scale): log sum_j w_j N(x; mean_j, sd_j), the sum taken
        about its largest term (log-sum-exp).

        Computational: the arithmetic of `scipy.special.logsumexp` over `log(w_j) + scipy.stats.norm.logpdf`, step
        for step (so to the last bit), without their per-call overhead: one array per component, and for one or two
        components no sum array at all (the larger term plus log1p(exp(smaller - larger)))."""
        x = np.asarray(x, np.float64)
        if x.ndim == 0:
            return self.logpdf(x[None])[0]
        lj = []  # each component's log weight + log density, one array the shape of x per component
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
        if len(lj) == 1:  # one Gaussian: no sum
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


def _fold_fit(x: np.ndarray, bg: np.ndarray | None, k: int) -> tuple[Family, float, float] | None:
    """The fit a held-out fold is scored with at `k` components: the `k`-component fit, or, when that one collapses
    (`_em` None: the training values cannot carry `k`), the valid fit of fewer components with the highest training
    log likelihood (owner ruling, 2026-12-03: a fold whose fit collapses is scored with its best valid fit of at most
    `k` components, not dropped); None when no count fits."""
    fit = _em(x, bg, k)
    if fit is not None:
        return fit
    fits = [f for f in (_em(x, bg, j) for j in range(k - 1, 0, -1)) if f is not None]
    return max(fits, key=lambda f: f[2]) if fits else None


def _held_out(x: np.ndarray, groups: np.ndarray, bg: np.ndarray | None, k: int) -> float | None:
    """Summed log likelihood of each group under at most `k` components fitted on the other groups (`_fold_fit`);
    None if no count fits some group's training values."""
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
class Predictive:
    """The posterior predictive of a size measured on few samples (owner ruling, 2026-12-03): `n` values of a
    `d`-dimensional Gaussian with unknown mean and covariance (Jeffreys prior) predict the next one as a Student-t
    with `df` = n - d degrees of freedom about the values' mean, scale matrix `cov` = S (n + 1) / (n df), S the
    values' scatter matrix (d = 1: n - 1 df about the mean, scale sd sqrt(1 + 1 / n)). Values on `scale`."""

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
        """The predictive of `values` (n, d) or (n,); None when they cannot carry one (n <= d, or no spread)."""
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
        """Log density of each value (last axis of length d; d = 1 may leave it out)."""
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
    """The overhang h (px of a year's frame a page edge cuts off) as its distribution on fixed cells of o: `edges`
    o_0 = 0 < o_1 < ... < o_n (px), `log_masses` the log of h's mass in each cell [o_c, o_c+1] (-inf: none),
    `log_beyond` the log of its mass above o_n (beyond every page: it counts in h's total, and no term sees it).
    Within the first cell h's mass is spread evenly in o (it lumps everything below o_1, where every term is flat),
    within the others evenly in log o (`year._h_log_mass` takes spans from it)."""

    edges: tuple[float, ...]
    log_masses: tuple[float, ...]
    log_beyond: float

    def __post_init__(self):
        e = np.asarray(self.edges, np.float64)
        if len(e) != len(self.log_masses) + 1 or len(e) < 2:
            raise ValueError("an overhang table needs one more edge than cells, and a cell")
        if e[0] != 0.0 or not np.all(np.diff(e) > 0):
            raise ValueError("an overhang table's edges start at 0 and increase")

    def total(self) -> float:
        """h's total mass (1 up to rounding: the cells and the mass beyond them)."""
        return float(np.exp(np.logaddexp(logsumexp(np.asarray(self.log_masses)), self.log_beyond)))

    def quantile(self, q: float) -> float:
        """The `q` quantile of o (px), each cell's mass spread as the table spreads it (inf where q falls beyond)."""
        m = np.exp(np.asarray(self.log_masses, np.float64))
        c = np.cumsum(m)
        k = int(np.searchsorted(c, q, side="left"))
        if k >= len(m):
            return math.inf
        f = (q - (c[k] - m[k])) / m[k]
        a, b = self.edges[k], self.edges[k + 1]
        return float(a + f * (b - a)) if k == 0 else float(math.exp(math.log(a) + f * math.log(b / a)))

    def to_json(self) -> dict:
        lm = [None if math.isinf(v) else float(v) for v in self.log_masses]  # JSON has no -inf: null is no mass
        return {"form": "table", "edges": [float(v) for v in self.edges], "log_masses": lm,
                "log_beyond": None if math.isinf(self.log_beyond) else float(self.log_beyond)}

    @classmethod
    def from_json(cls, d: dict) -> OverhangTable:
        return cls(tuple(float(v) for v in d["edges"]),
                   tuple(-math.inf if v is None else float(v) for v in d["log_masses"]),
                   -math.inf if d["log_beyond"] is None else float(d["log_beyond"]))


def _overhang_from_json(d: dict) -> Predictive | Family | OverhangTable:
    """The overhang in the form its JSON says: a table (`edges`), a mixture (`weights`) or a Student-t."""
    return (OverhangTable if "edges" in d else Family if "weights" in d else Predictive).from_json(d)


@dataclass(frozen=True)
class BorderModel:
    """Every measured number of the frame decision (spec section 6), fitted on the training frames.

    `point_*`: offset of single border points about a side, box edge or arc (px); `fit_*`: offset of the fitted side,
    box edge or arc about the labelled one (px); `edge_share`: the chance a side is the page edge (the
    labelled count's posterior predictive, Jeffreys prior: (count + 1/2) / (sides + 1));
    `corner_counts`: labelled corners by kind (`square`, `box`, `fillet`); `box_depth`: a legend box's two depths
    (across its top/bottom side, across its left/right side) as log shares of the page's long side, jointly
    (`Predictive`, d = 2); `radius`: a rounded page's radius (the mean of its fillets' log shares, `Predictive`);
    `fitted_on`: what the numbers were fitted on; `page_counts`: training pages by corner style (`rounded`: a page
    with filleted corners, `square`); `radius_within`: the sd of a fillet's log share about its page's mean (pooled
    within pages); `cover_fillet`, `cover_square`: the log printed-arc coverage (`corners.arc_cover`) at labelled
    fillets and at labelled square corners between two framed sides, `cover_counts` their counts (`fillet`, `square`),
    those with no arc stroke at all (`*_none`) and with the whole quarter arc covered (`*_full`); the
    families are of the rest. A family with no data is None (and its corner
    kind's count 0).

    The year's frame (one frame size per series): `side_off` the chance of `fit_side`'s uniform component, "the
    network's edge says nothing here" (density 1 / the page's size across the side): the posterior predictive of
    its count (Jeffreys prior, as `edge_share`: (summed responsibilities + 1/2) / (sides + 1)); `year_size` the
    sheet-to-sheet spread of a series' frame size (px) about the series' mean (widths and heights pooled, axes with a
    page-edge side left out); `free_width`, `free_height` the predictive of a frame's log size as a share of its
    page's width, height (`Predictive`, "log share" of the page's own side); `exception_share` the chance a sheet does
    not share its year's frame (the labelled sheets' expected count of exceptions under the year model, its Jeffreys
    predictive as `edge_share`: `measure.exception_share_field`; models before fix 8 hold the count typed as 0);
    `overhang` the predictive of o = W - d > 0, the px of its year's frame that a page edge cuts off a sheet, in one
    of three forms: a `Predictive` (Student-t on log o, "log px", ruling C: the positive values only), a `Family` on
    "log px" (a mixture of normals on log o), or an `OverhangTable` (its distribution on fixed cells of o: the form
    `measure.overhang_posterior` gives the posterior predictive under the year model; `fitted_on["overhang"]`).
    Models saved before these were measured load with `side_off` and `exception_share` 0 and the rest None."""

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
    exception_share: float = 0.0
    overhang: Predictive | Family | OverhangTable | None = None

    FAMILIES = ("point_side", "point_box", "point_arc", "fit_side", "fit_box", "fit_arc", "cover_fillet",
                "cover_square")
    PREDICTIVES = ("box_depth", "radius")
    YEAR_FAMILIES = ("year_size",)  # the year's fields: absent from models saved before they were measured
    YEAR_PREDICTIVES = ("free_width", "free_height", "overhang")  # `overhang` may be a Family or a table too

    def to_json(self) -> dict:
        d = {f: (None if getattr(self, f) is None else getattr(self, f).to_json())
             for f in self.FAMILIES + self.PREDICTIVES + self.YEAR_FAMILIES + self.YEAR_PREDICTIVES}
        d.update(edge_share=float(self.edge_share), corner_counts={k: int(v) for k, v in self.corner_counts.items()},
                 page_counts={k: int(v) for k, v in self.page_counts.items()},
                 radius_within=None if self.radius_within is None else float(self.radius_within),
                 cover_counts=None if self.cover_counts is None else {k: int(v) for k, v in self.cover_counts.items()},
                 side_off=float(self.side_off), exception_share=float(self.exception_share),
                 fitted_on=self.fitted_on)
        return d

    @classmethod
    def from_json(cls, d: dict) -> BorderModel:
        fams = {f: (None if d.get(f) is None else Family.from_json(d[f])) for f in cls.FAMILIES + cls.YEAR_FAMILIES}
        fams.update({f: (None if d[f] is None else Predictive.from_json(d[f])) for f in cls.PREDICTIVES})
        fams.update({f: (None if d.get(f) is None else _overhang_from_json(d[f]))
                     for f in cls.YEAR_PREDICTIVES})  # the overhang's form is as its JSON says
        return cls(**fams, edge_share=float(d["edge_share"]),
                   corner_counts={k: int(v) for k, v in d["corner_counts"].items()}, fitted_on=d["fitted_on"],
                   page_counts={k: int(v) for k, v in d["page_counts"].items()},
                   radius_within=None if d["radius_within"] is None else float(d["radius_within"]),
                   cover_counts=None if d.get("cover_counts") is None else {k: int(v) for k, v in
                                                                         d["cover_counts"].items()},
                   side_off=float(d.get("side_off", 0.0)), exception_share=float(d.get("exception_share", 0.0)))
