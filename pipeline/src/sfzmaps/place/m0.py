"""M0 (issue #69 spec, "What is measured before anything is built"): the measurements the placement model and its
synthetic cases draw on, measured on the scans and against today's placement (data/warp), $0 and with no fitting of
a placement.  Every value is written with its source: data/place/m0/<series>.json, with report.md, the per-read and
per-segment tables and three pictures in data/place/m0/<series>/.

Every sheet of `inputs.sheets` (duplicate scans left out) is read on the frame cut: its page is `inputs.erased_page`
and its map area `inputs.frame_cut`.  A point on a cut px is not observed: it is in no count (printed or unprinted,
reads, nodes, lines).

The measurements, in the order they run:
* phase A, per sheet: the stroke-centre residuals along M2's straight lines (ink noise, its correlation length, the
  line width); today's correction grids and today's whole non-affine part (Matérn tables), and the correction's
  local Jacobians (its stretch and shear); the reads' misses under today's placement; the old rough fit's error
  against today (reference only); the reads' counts;
* the series' ink-noise correlation length: the face points' spacing for phase B;
* phase B, per sheet: today's street segments with their face points that spacing apart (`inputs.segments`), each
  point's distance to the thin and the heavy same-way ink under today's placement: unprinted shares, district lines
  along streets, today's blocks beyond kept paper; and the angle between each face tangent and the nearest thin ink
  centre's direction (the direction spread);
* the Sunset's avenue and block spacing, from today's centre lines.

This module reads today's placement and the old rough fit (only for `start_error`): it is one of the reference
modules exempt from the clean-break test."""
from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import shapely
import shapely.ops
from PIL import Image, ImageDraw, ImageFont
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from scipy.special import ive, log_ndtr

from sfzmaps import config
from sfzmaps.place import inputs, measures
from sfzmaps.place.settings import m0_path
from sfzmaps.sheetwarp import probabilistic, targets
from sfzmaps.transform import Correction, SheetTransform

log = logging.getLogger(__name__)

# engineering: the keys of M0's file (the plan's Task 3)
KEYS = ("line_spread_px", "ink_jitter_sd_px", "ink_noise_corr_len_ft", "ink_noise_corr_len_straight_ft",
        "line_width_px", "correction_spectrum", "anchor_miss", "unprinted_share", "start_error", "reads_per_sheet",
        "grid_spacing_ft", "blank_beyond_map_ft",
        "district_lines_along_streets_ft", "names_in_corridor_share", "stretch_spread", "direction_spread")
QUANTILES = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)   # engineering: the quantiles reported (display)
BOOTSTRAP = 2000                 # engineering: bootstrap draws for a 95% interval (as measures.tile_interval)
SEED = 0                         # engineering: one fixed seed: the same numbers every run
FIRST_LAGS = 64                  # engineering: the lags first computed for Geyer's sum; doubled until it ends
MATERN_NUS = (0.5, 1.5, 2.5)     # engineering: the closed-form Matérn orders (as the field's own choice, plan Task 7)
N_LENGTHS = 25                   # engineering: lengths tried per order, log-spaced; the best is then refined
JITTER = 1e-6                    # engineering: added to a correlation matrix's diagonal, for a stable Cholesky
AFFINE_COLUMNS = 3               # engineering: a constant and two slopes per displacement component (an affine)
NOISE_SEARCH_LOW = 1e-3          # engineering: the noise sd's search range starts at this share of the whole RMS (a
                                 # range only: the result reports whether the best is inside it)
PROFILE_DROP = 1.920729          # engineering: half the 95% chi-square(1) quantile (a profile likelihood interval)
HESSIAN_STEP = 1e-2              # engineering: the finite-difference step in log parameters for the curvature
SEARCH_DECADES = 4               # engineering: amplitude and nugget searched 4 decades either side of the data's
                                 # spread (a range only; a result at its edge is reported as not identified)
ANCHOR_MAX_ITER = 4000           # engineering: a bound on run time only; the search converges well before
DMAX_PX = 255.0                  # engineering: targets' direction maps cap distances at 255 px: the uniform's support
TANGENT_FT = 3.0                 # measure-definition: issue #69 measures (fixed_sides' tangent ends, 3 ft either way)
SIDE_STEP_FT = 2.0               # measure-definition: measures.fixed_sides (block-side points every 2 ft)
START_STEP_PX = 50               # engineering: the page grid the rough and today's fits are compared on (as the
                                 # correction grid's spacing; both fits are smooth at that scale)
# measure-definition: spec M0 "Sunset avenue and block spacing": the Sunset's numbered avenues and lettered streets
SUNSET_AVES = tuple(f"{n}{'TH' if 10 <= n % 100 <= 20 else {1: 'ST', 2: 'ND', 3: 'RD'}.get(n % 10, 'TH')}"
                    for n in range(19, 49))
SUNSET_STREETS = ("IRVING", "JUDAH", "KIRKHAM", "LAWTON", "MORAGA", "NORIEGA", "ORTEGA", "PACHECO", "QUINTARA",
                  "RIVERA", "SANTIAGO", "TARAVAL", "ULLOA", "VICENTE", "WAWONA")   # measure-definition: as above
MODES_SHOWN = 3                  # engineering: the heavy-ink histogram's highest peaks listed (display only)
PICTURE_SHEET = "p05"           # measure-definition: issue #69 plan Task 3 (the unprinted share drawn on p05)
# engineering: the pictures' colours, the dataviz reference palette's categorical order (CVD-checked)
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")


# ---- small helpers ------------------------------------------------------------------------------------------------

def _clean(x):
    """JSON-safe: numpy to Python, non-finite to None"""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return round(x, 6) if np.isfinite(x) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _quantiles(v) -> dict | None:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    return {f"q{round(q * 100):02d}": float(np.quantile(v, q)) for q in QUANTILES} | {"n": int(len(v))}


def _short(sheet: str) -> str:
    """the sheet's own part: '2000-digital-zoning-p05' -> 'p05'"""
    return sheet.rsplit("-", 1)[-1]


def m0_dir(series: str) -> Path:
    return config.DATA_DIR / "place" / "m0" / series


# ---- ink noise: the correlation length by Geyer's initial positive sequence --------------------------------------

def _runs(runs) -> list[tuple[np.ndarray, np.ndarray]]:
    """runs as (integer position, value) pairs, each run's mean taken out; a bare array is positions 0, 1, ..."""
    out = []
    for r in runs:
        pos, val = (r if isinstance(r, tuple) else (np.arange(len(r)), r))
        pos = np.round(np.asarray(pos, float)).astype(np.int64)
        val = np.asarray(val, float)
        if len(val) >= 2:
            out.append((pos - pos.min(), val - val.mean()))
    return out


def lag_sums(runs, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Per run, for lags 0..max_lag: the sum of products of the values `lag` apart (by position) and the number of
    such pairs, (n_runs, max_lag + 1) each."""
    rs = _runs(runs)
    S = np.zeros((len(rs), max_lag + 1))
    C = np.zeros((len(rs), max_lag + 1))
    for i, (pos, val) in enumerate(rs):
        n = int(pos.max()) + 1
        x = np.zeros(n)
        m = np.zeros(n)
        x[pos] = val
        m[pos] = 1.0
        for k in range(min(max_lag, n - 1) + 1):
            S[i, k] = x[:n - k] @ x[k:]
            C[i, k] = m[:n - k] @ m[k:]
    return S, C


def _rho(S: np.ndarray, C: np.ndarray) -> np.ndarray:
    """pooled autocorrelation from summed lag sums (NaN where no pair)"""
    with np.errstate(invalid="ignore", divide="ignore"):
        g = S / C
    return g / g[0]


def geyer_tau(rho: np.ndarray) -> float | None:
    """The integrated autocorrelation time 1 + 2 sum rho_k by Geyer's initial positive sequence: the pair sums
    rho_2m + rho_2m+1 are added while they stay positive.  None when the sequence has not ended within rho."""
    if not len(rho) or not np.isfinite(rho[0]):
        return float("nan")                          # the values do not vary: no length
    total = 0.0
    for m in range(len(rho) // 2):
        g = rho[2 * m] + rho[2 * m + 1]
        if not np.isfinite(g) or g <= 0:
            return -1.0 + 2.0 * total
        total += g
    return None


def _tau_of(runs) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """tau (in position units) with the lag sums it came from, lags doubled until Geyer's sequence ends"""
    longest = max((int(np.ptp(np.round(np.asarray(r[0] if isinstance(r, tuple) else np.arange(len(r)), float))))
                   for r in runs), default=0)
    lags = FIRST_LAGS
    while True:
        S, C = lag_sums(runs, lags)
        rho = _rho(S.sum(0), C.sum(0))
        tau = geyer_tau(rho)
        if tau is not None or lags >= longest:
            return (tau if tau is not None else float("nan")), rho, S, C
        lags *= 2


def noise_corr_len(runs) -> float:
    """The correlation length of values along runs (in the positions' units; a bare array is 1 apart): the
    integrated autocorrelation time by Geyer's initial positive sequence, from autocorrelations pooled over runs,
    each run's mean taken out.  Independent samples give 1; AR(1) with rho gives (1 + rho) / (1 - rho)."""
    return _tau_of(runs)[0]


def _bootstrap_tau(S: np.ndarray, C: np.ndarray) -> tuple[float, float, int]:
    """95% interval of tau over resamples of whole runs, and how many resamples were dropped because Geyer's
    sequence had not ended within the lags computed"""
    rng = np.random.default_rng(SEED)
    n = len(S)
    taus, dropped = [], 0
    for _ in range(BOOTSTRAP):
        pick = rng.integers(0, n, n)
        t = geyer_tau(_rho(S[pick].sum(0), C[pick].sum(0)))
        if t is None:
            dropped += 1
        else:
            taus.append(t)
    if not taus:
        return float("nan"), float("nan"), dropped
    lo, hi = np.percentile(taus, [2.5, 97.5])
    return float(lo), float(hi), dropped


# ---- Matérn fits ----------------------------------------------------------------------------------------------------

def matern(r: np.ndarray, nu: float, length: float) -> np.ndarray:
    """Matérn correlation at distance r (Rasmussen & Williams' form): nu 1/2 exp(-r/l); 3/2 (1 + a) exp(-a),
    a = sqrt(3) r / l; 5/2 (1 + a + a^2 / 3) exp(-a), a = sqrt(5) r / l"""
    if nu == 0.5:
        return np.exp(-r / length)
    if nu == 1.5:
        a = np.sqrt(3.0) * r / length
        return (1 + a) * np.exp(-a)
    if nu == 2.5:
        a = np.sqrt(5.0) * r / length
        return (1 + a + a * a / 3.0) * np.exp(-a)
    raise ValueError(f"no closed form for nu {nu}")


def affine_design(xy: np.ndarray) -> np.ndarray:
    """(n, 3): a constant and the two coordinates, centred and scaled (an affine's columns, well conditioned)"""
    c = xy - xy.mean(0)
    return np.c_[np.ones(len(xy)), c / max(1.0, float(np.abs(c).max()))]


def reml_terms(R: np.ndarray, X: np.ndarray, Y: np.ndarray) -> tuple[float, float, float]:
    """Restricted-likelihood terms of the columns of Y, each an independent draw with correlation R about a mean in
    X's span: log det R, log det X'R^-1 X, and the sum over Y's columns of y' P y, P = R^-1 - R^-1 X (X'R^-1 X)^-1
    X'R^-1 (the residual quadratic form once each column's own X fit is taken out).  NaN where R is not positive."""
    try:
        cf = cho_factor(R, lower=True, check_finite=False)
    except LinAlgError:
        return float("nan"), float("nan"), float("nan")
    RiX, RiY = cho_solve(cf, X, check_finite=False), cho_solve(cf, Y, check_finite=False)
    A = X.T @ RiX
    try:
        ca = cho_factor(A, lower=True, check_finite=False)
    except LinAlgError:
        return float("nan"), float("nan"), float("nan")
    XtRiY = X.T @ RiY
    q = float((Y * RiY).sum() - (XtRiY * cho_solve(ca, XtRiY, check_finite=False)).sum())
    return (2.0 * float(np.log(np.diag(cf[0])).sum()), 2.0 * float(np.log(np.diag(ca[0])).sum()), q)


def _reml_ll(terms: list[tuple[int, int, int, float, float, float]]) -> tuple[float, float]:
    """the pooled restricted log-likelihood with the amplitude at its maximum, and that amplitude.  Per sheet:
    (values per column n, columns k, mean columns p, log det R, log det X'R^-1X, q); every column shares R"""
    if not terms or any(not np.isfinite(t[3]) or not np.isfinite(t[4]) for t in terms):
        return -np.inf, float("nan")
    m = sum(t[1] * (t[0] - t[2]) for t in terms)                    # values less mean parameters
    amp2 = sum(t[5] for t in terms) / m
    ll = -0.5 * (m * np.log(2 * np.pi * amp2) + sum(t[1] * (t[3] + t[4]) for t in terms) + m)
    return float(ll), float(np.sqrt(amp2))


def _fields_of_sheet(series: str, sheet: str, keep: np.ndarray, today) -> dict:
    """today's correction grid at its nodes on kept paper, and today's whole placement less its best affine there, both
    as page px displacements (n, 2), with the nodes (n, 2) px; and the correction's Jacobians there
    (`correction_jacobians`)"""
    corr = Correction.load(measures._warp(series, sheet) / "correction.npz")
    xy = _grid_nodes(corr)
    on = measures._on_map(keep, xy)
    xy = xy[on]
    u = np.c_[corr.grid[0].ravel()[on], corr.grid[1].ravel()[on]]
    w = today.to_world(xy)
    A = np.c_[xy, np.ones(len(xy))]
    B, *_ = np.linalg.lstsq(A, w, rcond=None)
    rest_ft = w - A @ B
    lin = B[:2].T                                   # d world / d px
    rest_px = rest_ft @ np.linalg.inv(lin).T
    return {"xy": xy, "correction": u, "nonaffine": rest_px, "spacing": float(corr.spacing),
            "jacobian": correction_jacobians(corr, keep)}


# ---- today's correction: its stretch and shear -------------------------------------------------------------------

def _grid_nodes(corr: Correction) -> np.ndarray:
    """the correction grid's nodes (page px), row-major"""
    gh, gw = corr.grid.shape[1:]
    cols, rows = np.meshgrid(np.arange(gw), np.arange(gh))
    return np.c_[corr.origin[0] + cols.ravel() * corr.spacing, corr.origin[1] + rows.ravel() * corr.spacing]


def correction_jacobians(corr: Correction, keep: np.ndarray) -> np.ndarray:
    """(n, 2, 2): the Jacobian I + du/dp of today's correction (the uncorrected placement's page px p goes to the
    corrected px p + u(p), `SheetTransform.to_pixel`) at the grid's nodes on kept paper, from the grid's own
    differences over its spacing (central inside the grid, one-sided at its edge: exact for an affine u).  Row k is
    the k-th page coordinate (x, y), column l the derivative along page x or y."""
    g = np.asarray(corr.grid, float)
    dux_dy, dux_dx = np.gradient(g[0], corr.spacing)
    duy_dy, duy_dx = np.gradient(g[1], corr.spacing)
    on = measures._on_map(keep, _grid_nodes(corr))
    J = np.empty((int(on.sum()), 2, 2))
    J[:, 0, 0] = 1.0 + dux_dx.ravel()[on]
    J[:, 0, 1] = dux_dy.ravel()[on]
    J[:, 1, 0] = duy_dx.ravel()[on]
    J[:, 1, 1] = 1.0 + duy_dy.ravel()[on]
    return J


def stretch_spread(jacobians: list[np.ndarray]) -> dict:
    """How much the corrections stretch and shear, as `probabilistic.probabilistic_inputs` measures `tau_j`: per
    sheet, each Jacobian against the sheet's median Jacobian (elementwise), K = J median(J)^-1 - I; the rms of K's
    entries, pooled over the sheets (and per sheet).  An affine correction has one Jacobian: 0."""
    sq, n, per = 0.0, 0, []
    for J in jacobians:
        if not len(J):
            per.append(None)
            continue
        K = J @ np.linalg.inv(np.median(J, axis=0)) - np.eye(2)
        sq += float((K ** 2).sum())
        n += K.size
        per.append(float(np.sqrt(np.mean(K ** 2))))
    return {"value": float(np.sqrt(sq / n)) if n else float("nan"), "per_sheet": per,
            "nodes": int(sum(len(J) for J in jacobians))}


# ---- the direction spread: an axial von Mises plus a uniform part -------------------------------------------------

def _mean_resultant(kappa: float) -> float:
    """A(kappa) = I1(kappa) / I0(kappa), the von Mises' mean cosine"""
    return float(ive(1, kappa) / ive(0, kappa))


def axial_von_mises(delta: np.ndarray, weights: np.ndarray | None = None) -> dict:
    """The angles `delta` (rad) between two axes (period pi) as an axial von Mises about 0, density
    exp(kappa cos 2 delta) / (pi I0(kappa)) on a half turn (a von Mises of concentration kappa on the doubled angle),
    plus a uniform part of share `uniform_share`, by EM from an even split; each angle counts by its weight (default
    1).  kappa's M-step solves A(kappa) = the weighted mean of cos 2 delta.  `sd_deg`: the axial part's circular sd in
    delta, sqrt(-2 ln A(kappa)) / 2."""
    c = np.cos(2.0 * np.asarray(delta, float))
    wt = np.ones(len(c)) if weights is None else np.asarray(weights, float)
    keep = np.isfinite(c) & (wt > 0)
    c, wt = c[keep], wt[keep]
    nan = float("nan")
    if not len(c):
        return {"kappa": nan, "uniform_share": nan, "sd_deg": nan, "n": 0, "rounds": 0}
    eps, kappa = 0.5, 1.0
    ll_prev, rounds = -np.inf, 0
    for rounds in range(1, inputs.EM_MAX_ROUNDS + 1):
        log_vm = kappa * (c - 1.0) - np.log(np.pi * ive(0, kappa))        # exp(k cos) / I0(k), stably
        a, b = np.log1p(-eps) + log_vm, np.full_like(c, np.log(eps / np.pi))
        lz = np.logaddexp(a, b)
        w = np.exp(a - lz)
        ll = float((wt * lz).sum() / wt.sum())
        eps = float(np.clip(1.0 - (wt * w).sum() / wt.sum(), 1e-12, 1 - 1e-12))
        r = float((wt * w * c).sum() / max((wt * w).sum(), 1e-300))
        if r <= 0:
            kappa = 0.0
        else:
            hi = 1.0
            while _mean_resultant(hi) < r and hi < 1e12:
                hi *= 2.0
            kappa = float(brentq(lambda k: _mean_resultant(k) - r, 0.0, hi, xtol=1e-12)) if hi < 1e12 else hi
        if ll - ll_prev < inputs.EM_TOL:
            break
        ll_prev = ll
    A = _mean_resultant(kappa) if kappa > 0 else 0.0
    sd = float(np.degrees(np.sqrt(-2.0 * np.log(A)) / 2.0)) if A > 0 else nan
    return {"kappa": kappa, "uniform_share": eps, "sd_deg": sd, "n": int(len(c)), "weight": float(wt.sum()),
            "rounds": rounds}


# ---- the reads' spreads: misread shares with the read-position spread held fixed -----------------------------------

def mixture_share(log_right: np.ndarray, log_misread: np.ndarray) -> tuple[float, np.ndarray]:
    """The share of the second part in a two-part mixture whose two densities are given per item (log), by EM from
    an even split; and each item's chance of the first part (right)."""
    lr, lm = np.asarray(log_right, float), np.asarray(log_misread, float)
    if not len(lr):
        return float("nan"), np.zeros(0)
    eps, ll_prev = 0.5, -np.inf
    for _ in range(inputs.EM_MAX_ROUNDS):
        a, b = np.log1p(-eps) + lr, np.log(eps) + lm
        lz = np.logaddexp(a, b)
        post = np.exp(a - lz)
        ll = float(lz.mean())
        eps = float(np.clip(1.0 - post.mean(), 1e-12, 1 - 1e-12))
        if ll - ll_prev < inputs.EM_TOL:
            break
        ll_prev = ll
    return eps, post


def block_misread_share(signed_ft: np.ndarray, block_area_ft2: np.ndarray, support_area_ft2: np.ndarray,
                        spread_ft: float) -> dict:
    """Block reads as a two-part model of where each read lies: right, uniform in its block softened by the
    read-position spread (density Phi(-s / spread) / the block's area, s the signed distance to the block's edge,
    negative inside: a uniform in the block blurred by a Gaussian, near a straight edge); misread, uniform over the
    support (the sheet's kept paper in the world).  The spread is held fixed; EM fits the misread share."""
    s = np.asarray(signed_ft, float)
    log_r = log_ndtr(-s / spread_ft) - np.log(np.asarray(block_area_ft2, float))
    eps, post = mixture_share(log_r, -np.log(np.asarray(support_area_ft2, float)))
    return {"eps": eps, "post_right": post}


def street_misread_share(dist_ft: np.ndarray, spread_ft: float, dmax_ft: float) -> dict:
    """Street reads as a two-part model of their distance across the street: right, a half-normal of the read-position
    spread (held fixed); misread, uniform over 0..dmax_ft.  EM fits the misread share."""
    d = np.minimum(np.asarray(dist_ft, float), dmax_ft)
    var = spread_ft * spread_ft
    log_r = np.log(2.0) - 0.5 * d * d / var - 0.5 * np.log(2 * np.pi * var)
    eps, post = mixture_share(log_r, np.full(len(d), -np.log(dmax_ft)))
    return {"eps": eps, "post_right": post}


def _matern_tables(xy: np.ndarray, fields: dict[str, np.ndarray], lengths: np.ndarray) -> dict:
    """per field, per order, at each length: log det R, log det X'R^-1X and the residual quadratic form (REML terms
    with each component's own affine, `reml_terms`)"""
    if len(xy) < 4:
        return {}
    D = squareform(pdist(xy))
    X = affine_design(xy)
    out = {f: {nu: np.full((len(lengths), 3), np.nan) for nu in MATERN_NUS} for f in fields}
    for nu in MATERN_NUS:
        for i, ell in enumerate(lengths):
            R = matern(D, nu, ell)
            R[np.diag_indices_from(R)] += JITTER
            for f, Y in fields.items():
                out[f][nu][i] = reml_terms(R, X, Y)
    return out


def _terms_of(s: dict, field: str, row) -> tuple:
    n, k = s["fields"][field].shape
    return (n, k, AFFINE_COLUMNS, float(row[0]), float(row[1]), float(row[2]))


def _fit_spectrum(field: str, sheets: list[dict], lengths: np.ndarray, ftpx: float) -> dict:
    """Pooled Matérn fit of one field over the sheets: every displacement component an independent draw with one
    amplitude, length and order about its own affine (mean and slopes, taken out by restricted likelihood, REML), so
    a sheet's overall shift or stretch is not read as field.  The order with the highest restricted likelihood on the
    length grid, its length refined by a bounded search between the grid's neighbours, the amplitude at its maximum.
    Per sheet: its own best grid length and amplitude at the chosen order."""
    have = [s for s in sheets if s.get("tables") and field in s["tables"]]
    if not have:
        return {}
    by_nu = {nu: np.array([_reml_ll([_terms_of(s, field, s["tables"][field][nu][i]) for s in have])[0]
                           for i in range(len(lengths))]) for nu in MATERN_NUS}
    nu = max(MATERN_NUS, key=lambda v: np.max(by_nu[v]))
    i = int(np.argmax(by_nu[nu]))
    lo, hi = np.log(lengths[max(0, i - 1)]), np.log(lengths[min(len(lengths) - 1, i + 1)])
    Ds = [squareform(pdist(s["fields"]["xy"])) for s in have]
    Xs = [affine_design(s["fields"]["xy"]) for s in have]

    def terms_at(ell):
        out = []
        for s, D, X in zip(have, Ds, Xs):
            R = matern(D, nu, ell)
            R[np.diag_indices_from(R)] += JITTER
            out.append(_terms_of(s, field, reml_terms(R, X, s["fields"][field])))
        return out

    ell = float(lengths[i])
    if hi > lo:
        res = minimize_scalar(lambda le: -_reml_ll(terms_at(float(np.exp(le))))[0], bounds=(lo, hi),
                              method="bounded")
        if -res.fun >= by_nu[nu][i]:
            ell = float(np.exp(res.x))
    ll, amp = _reml_ll(terms_at(ell))
    per_sheet = {}
    for s in have:
        rows = s["tables"][field][nu]
        lls = [_reml_ll([_terms_of(s, field, r)]) for r in rows]
        j = int(np.argmax([x[0] for x in lls]))
        per_sheet[_short(s["sheet"])] = {"length_px": float(lengths[j]), "amp_px": lls[j][1],
                                         "nodes": int(len(s["fields"]["xy"]))}
    return {"nu": nu, "amp_px": amp, "length_px": ell, "length_ft": ell * ftpx, "reml_log_lik": ll,
            "reml_log_lik_by_nu": {str(v): float(np.max(by_nu[v])) for v in MATERN_NUS},
            "per_sheet_on_grid": per_sheet}


# ---- the reads ------------------------------------------------------------------------------------------------------

def _blocks_near(series: str, area) -> tuple[shapely.STRtree, np.ndarray]:
    lots = inputs._year_lots(series)
    near = lots[lots.intersects(area)]
    blocks = np.asarray(near.dissolve(by="block_num").geometry.values, dtype=object) if len(near) else \
        np.zeros(0, dtype=object)
    return shapely.STRtree(blocks), blocks


def _page_area(today, shape) -> shapely.Polygon:
    corners = today.to_world(measures._border(shape))
    corners = corners[np.isfinite(corners).all(1)]
    return shapely.box(*corners.min(0), *corners.max(0))


def _tangent_at(line, at: float) -> np.ndarray:
    """the unit direction of the line's own edge at distance `at` along it"""
    xy = np.asarray(line.coords, float)[:, :2]
    d = np.diff(xy, axis=0)
    seg = np.hypot(d[:, 0], d[:, 1])
    k = int(np.clip(np.searchsorted(np.cumsum(seg), at), 0, len(d) - 1))
    while seg[k] == 0 and k > 0:
        k -= 1
    return d[k] / max(seg[k], 1e-12)


def _reads_of_sheet(series: str, sheet: str, keep: np.ndarray, today, ftpx: float) -> tuple[list[dict], dict]:
    """Each read on kept paper with its miss under today's placement, and the sheet's read counts.  A read on a cut
    px or off the page is not observed: left out (counted as `not_observed`)."""
    rs = inputs.reads(series, sheet)
    on = measures._on_map(keep, np.array([r.page_xy for r in rs])) if rs else np.zeros(0, bool)
    rs = [r for r, o in zip(rs, on) if o]
    kept_area_ft2 = float(keep.sum()) * ftpx * ftpx
    counts: dict = {"not_observed": int((~on).sum())}
    rows, paths = [], []
    w_all = today.to_world(np.array([r.page_xy for r in rs])) if rs else np.zeros((0, 2))
    for r, w in zip(rs, w_all):
        rec = {"sheet": _short(sheet), "kind": r.kind, "text": r.text, "x_px": float(r.page_xy[0]),
               "y_px": float(r.page_xy[1]), "wx": float(w[0]), "wy": float(w[1]), "matched": False,
               "inside": None, "signed_ft": np.nan, "dist_ft": np.nan, "vx_ft": np.nan, "vy_ft": np.nan,
               "in_corridor": None, "ox_ft": np.nan, "oy_ft": np.nan, "bw_ft": np.nan, "bh_ft": np.nan,
               "nx": np.nan, "ny": np.nan, "perp_ft": np.nan, "block_area_ft2": np.nan,
               "kept_area_ft2": kept_area_ft2}
        c = counts.setdefault(r.kind, {"count": 0, "matched": 0})
        c["count"] += 1
        pt = shapely.Point(w)
        if r.kind == "block_number" and r.block_poly is not None:
            rec["matched"] = True
            poly = r.block_poly
            cen = poly.centroid                  # the label's place in its block: offset from the centroid, and
            x0, y0, x1, y1 = poly.bounds         # the block's own extent (how far a label may sit off it)
            rec["ox_ft"], rec["oy_ft"], rec["bw_ft"], rec["bh_ft"] = cen.x - w[0], cen.y - w[1], x1 - x0, y1 - y0
            rec["block_area_ft2"] = float(poly.area)
            inside = bool(poly.contains(pt))
            rec["inside"] = inside
            if inside:
                rec["signed_ft"], rec["dist_ft"], rec["vx_ft"], rec["vy_ft"] = -poly.boundary.distance(pt), 0.0, 0, 0
            else:
                near = shapely.ops.nearest_points(poly, pt)[0]
                rec["signed_ft"] = rec["dist_ft"] = float(poly.distance(pt))
                rec["vx_ft"], rec["vy_ft"] = near.x - w[0], near.y - w[1]
        elif r.kind == "street_name" and r.street_lines:
            rec["matched"] = True
            ds = [ln.distance(pt) for ln in r.street_lines]
            ln = r.street_lines[int(np.argmin(ds))]
            ln = min(shapely.get_parts(ln), key=pt.distance)          # the part it is nearest (one if a line)
            at = ln.project(pt)
            foot = ln.interpolate(at)
            tang = _tangent_at(ln, at)
            rec["nx"], rec["ny"] = -tang[1], tang[0]  # the street's normal there (its sign is the line's own)
            rec["perp_ft"] = (foot.x - w[0]) * rec["nx"] + (foot.y - w[1]) * rec["ny"]
            rec["dist_ft"] = float(min(ds))
            rec["vx_ft"], rec["vy_ft"] = foot.x - w[0], foot.y - w[1]
            paths.append((len(rows), pt if rec["dist_ft"] == 0 else shapely.LineString([pt, foot])))
        if rec["matched"]:
            c["matched"] += 1
        rows.append(rec)
    if paths:
        # between the two faces: not inside a block, and nothing of a block between the read and its line (the
        # year's blocks that any of these paths reaches)
        tree, _ = _blocks_near(series, shapely.union_all([p for _, p in paths]).envelope)
        for i, path in paths:
            rows[i]["in_corridor"] = not len(tree.query(path, predicate="intersects"))
    unmatched = sorted({r["text"] for r in rows if r["kind"] == "street_name" and not r["matched"]})
    counts.setdefault("street_name", {"count": 0, "matched": 0})
    counts.setdefault("block_number", {"count": 0, "matched": 0})
    xy = np.array([[r["x_px"], r["y_px"]] for r in rows if r["kind"] != "place_name"])
    hull = shapely.MultiPoint(xy).convex_hull.area if len(xy) >= 3 else 0.0
    counts["hull_share_of_kept_paper"] = float(hull / max(1, keep.sum()))
    counts["unmatched_street_texts"] = unmatched
    return rows, counts


def _start_error(series: str, sheet: str, keep: np.ndarray, today) -> dict | None:
    """The old rough fit's error against today (reference only): on kept paper every START_STEP_PX, today's world
    point against the rough fit's, as the affine that best maps the rough fit onto today plus the rest."""
    path = config.WORK_DIR / series / sheet / "rough.json"
    if not path.exists():
        return None
    rough = SheetTransform.from_json(json.loads(path.read_text())["transform"])
    h, w = keep.shape
    xs, ys = np.meshgrid(np.arange(0, w, START_STEP_PX), np.arange(0, h, START_STEP_PX))
    px = np.c_[xs.ravel(), ys.ravel()].astype(float)
    px = px[measures._on_map(keep, px)]
    if len(px) < 3:
        return None
    wt, wr = today.to_world(px), rough.to_world(px)
    ok = np.isfinite(wt).all(1) & np.isfinite(wr).all(1)
    wt, wr = wt[ok], wr[ok]
    c = wr.mean(0)
    A = np.c_[wr - c, np.ones(len(wr))]
    B, *_ = np.linalg.lstsq(A, wt, rcond=None)
    M, t = B[:2].T, B[2]
    rest = wt - A @ B
    U, sv, Vt = np.linalg.svd(M)
    rot = U @ Vt
    moved = A @ B - wr
    err = np.linalg.norm(wt - wr, axis=1)
    return {"points": int(len(wt)),
            "error_ft": {"median": float(np.median(err)), "p90": float(np.percentile(err, 90))},
            "affine": {"shift_ft": moved.mean(0), "rotation_deg": float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))),
                       "scale": [float(sv[0]), float(sv[1])]},
            "rest_ft": {"median": float(np.median(np.linalg.norm(rest, axis=1))),
                        "p90": float(np.percentile(np.linalg.norm(rest, axis=1), 90))}}


# ---- distances to same-way print, in continuous px -------------------------------------------------------------

def thin_centres(series: str, sheet: str) -> tuple[np.ndarray, np.ndarray]:
    """The centres of thin ink on kept paper of the erased page, (n, 2) page px (x, y), with the direction each runs
    (degrees 0-180, `targets.ink_centres`): the same centres as measures.fit_to_print's maps (page < INK_BELOW, the
    thin stroke group's half width + LINE_HALF_WIDTH_PAD_PX)"""
    ink = (measures.erased_page(series, sheet) < measures.INK_BELOW) & measures.frame_cut(series, sheet)
    c = targets.ink_centres(ink)
    rows, cols = np.nonzero(c.skeleton)
    if not len(rows):
        return np.zeros((0, 2)), np.zeros(0)
    _, thin_width, _, _ = probabilistic.stroke_width_groups(2.0 * c.half_width)
    thin = c.half_width <= thin_width / 2 + measures.LINE_HALF_WIDTH_PAD_PX
    return np.c_[cols[thin], rows[thin]].astype(float), np.asarray(c.direction, float)[thin]


def _trees(xy: np.ndarray, direction: np.ndarray) -> list:
    """per direction of targets.DIRECTIONS, a k-d tree of the centres running within 20 degrees of it, or None"""
    out = []
    for b in targets.DIRECTIONS:
        on = targets.runs_within_20_degrees(direction, b)
        out.append(cKDTree(xy[on]) if on.any() else None)
    return out


def thin_trees(series: str, sheet: str) -> list:
    """Per direction of targets.DIRECTIONS, a k-d tree of `thin_centres` running within 20 degrees of it, or None"""
    return _trees(*thin_centres(series, sheet))


def same_way_distance(trees: list, shape: tuple[int, int], px: np.ndarray, pa: np.ndarray,
                      pb: np.ndarray) -> np.ndarray:
    """As targets.distances, but the Euclidean distance (px, not truncated to whole px) from each point to the
    nearest thin centre running its way (its tangent pa -> pb, to the nearest DIRECTIONS bin); capped at DMAX_PX;
    inf off the page"""
    h, w = shape
    dv = pb - pa
    b = np.round((np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) % 180) / 10.0).astype(int) % len(targets.DIRECTIONS)
    ok = np.isfinite(px).all(1) & (px[:, 0] >= 0) & (px[:, 0] < w - 1) & (px[:, 1] >= 0) & (px[:, 1] < h - 1)
    d = np.full(len(px), np.inf)
    for k in np.unique(b[ok]):
        idx = np.nonzero(ok & (b == k))[0]
        if trees[k] is None:
            d[idx] = DMAX_PX
            continue
        dist, _ = trees[k].query(px[idx], distance_upper_bound=DMAX_PX)
        d[idx] = np.minimum(dist, DMAX_PX)
    return d


# ---- phase A: per sheet -------------------------------------------------------------------------------------------

def phase_a(series: str, sheet: str, lengths: np.ndarray) -> dict:
    """the measurements of one sheet that need no face points, on kept paper (the frame cut)"""
    keep = measures.frame_cut(series, sheet)
    today = measures.today(series, sheet)
    ftpx = today.ft_per_px(keep.shape)
    lines = measures.straight_lines(series, sheet)
    runs = [(ln.t, ln.res) for ln in lines if ln.res is not None]
    widths = np.concatenate([ln.width for ln in lines if ln.width is not None]) if lines else np.zeros(0)
    fields = _fields_of_sheet(series, sheet, keep, today)
    tables = _matern_tables(fields["xy"], {k: fields[k] for k in ("correction", "nonaffine")}, lengths)
    rows, counts = _reads_of_sheet(series, sheet, keep, today, ftpx)
    # the printed lines about today's geometry: today's block-side points (every 2 ft, measures.fixed_sides) and
    # their continuous distance to the nearest thin same-way print under today's placement
    sides = measures.fixed_sides(series, sheet, [today])
    d_sides = same_way_distance(thin_trees(series, sheet), keep.shape, today.to_page(sides.pts),
                                today.to_page(sides.ta), today.to_page(sides.tb))
    fin = np.isfinite(d_sides)
    side_ids = sides.sid[fin]
    d_sides = d_sides[fin].astype(np.float32)
    log.info("M0 phase A %s: %d lines, %d nodes, %d reads, %d side points", sheet, len(lines), len(fields["xy"]),
             len(rows), len(d_sides))
    return {"sheet": sheet, "ftpx": ftpx, "runs": runs, "widths": widths, "fields": fields, "tables": tables,
            "reads": rows, "counts": counts, "start": _start_error(series, sheet, keep, today), "d_sides": d_sides,
            "side_ids": side_ids,
            "diag_ft": float(np.hypot(*keep.shape) * ftpx)}


# ---- the ink noise about the field's smooth curve ------------------------------------------------------------------

def _field_cov(pos: np.ndarray, nu: float, length_px: float, amp_px: float) -> np.ndarray:
    t = pos.astype(float)
    return amp_px ** 2 * matern(np.abs(t[:, None] - t[None, :]), nu, length_px)


def field_spectra(runs, nu: float, length_px: float, amp_px: float) -> tuple[np.ndarray, np.ndarray]:
    """every run's values in the eigenbasis of the field's covariance along it (a Matérn displacement across the
    line): all runs' eigenvalues and coefficients, concatenated"""
    lam, z = [np.zeros(0)], [np.zeros(0)]
    for pos, val in _runs(runs):
        lm, U = np.linalg.eigh(_field_cov(pos, nu, length_px, amp_px))
        lam.append(np.maximum(lm, 0.0))
        z.append(U.T @ val)
    return np.concatenate(lam), np.concatenate(z)


def noise_log_lik(lam: np.ndarray, z: np.ndarray, sd: float) -> float:
    """log-likelihood of the runs as the field plus white noise of `sd` (from `field_spectra`)"""
    v = lam + sd * sd
    return float(-0.5 * (np.log(2 * np.pi * v) + z * z / v).sum())


def noise_sd_by_evidence(lam: np.ndarray, z: np.ndarray, upper: float) -> dict:
    """the white noise's sd at the highest likelihood (the field's spectrum fixed), searched on (upper x
    NOISE_SEARCH_LOW, upper) with upper the runs' whole RMS; its 95% profile interval (log-likelihood within
    PROFILE_DROP of the best); `interior` False when the best is at the search's edge"""
    lo_b, hi_b = np.log(upper * NOISE_SEARCH_LOW), np.log(upper)

    def nll(ls):
        return -noise_log_lik(lam, z, float(np.exp(ls)))

    res = minimize_scalar(nll, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-6})
    best = float(res.fun)

    def edge(a, b):
        fa, fb = nll(a) - best - PROFILE_DROP, nll(b) - best - PROFILE_DROP
        return float(np.exp(brentq(lambda x: nll(x) - best - PROFILE_DROP, a, b))) if fa * fb < 0 else None

    span = hi_b - lo_b
    interior = lo_b + 1e-3 * span < res.x < hi_b - 1e-3 * span
    return {"sd_px": float(np.exp(res.x)), "interval": [edge(lo_b, res.x), edge(res.x, hi_b)],
            "interior": bool(interior), "log_lik": -best}


def about_field_curve_multi(runs, nu: float, length_px: float, amp_px: float, sds: list[float]) -> list:
    """For each white-noise sd in `sds`: each run's residuals less the smooth curve at the field's own scale (the
    Gaussian-process posterior mean under the field's Matérn with that noise): r - m = s^2 (K + s^2 I)^-1 r."""
    out = [[] for _ in sds]
    for pos, val in _runs(runs):
        lm, U = np.linalg.eigh(_field_cov(pos, nu, length_px, amp_px))
        lm = np.maximum(lm, 0.0)
        z = U.T @ val
        for k, s in enumerate(sds):
            out[k].append((pos, U @ (s * s / (lm + s * s) * z)))
    return out


def about_field_curve(runs, nu: float, length_px: float, amp_px: float, noise_sd_px: float):
    """`about_field_curve_multi` at one noise sd"""
    return about_field_curve_multi(runs, nu, length_px, amp_px, [noise_sd_px])[0]


# ---- phase B: per sheet, with face points ---------------------------------------------------------------------------

def _two_part_post(d: np.ndarray, eps: float, var: float, dmax: float) -> tuple[np.ndarray, np.ndarray]:
    a = (1 - eps) * 2 * np.exp(-0.5 * d * d / var) / np.sqrt(2 * np.pi * var)
    b = eps / dmax
    return a / (a + b), np.log(a + b)


def _radius(eps: float, var: float, dmax: float) -> float:
    """the distance where the two parts are equally likely: past it a distance is more likely other ink"""
    if not np.isfinite(eps):
        return float("nan")
    arg = 2 * (1 - eps) * dmax / (max(eps, 1e-300) * np.sqrt(2 * np.pi * var))
    return float(np.sqrt(var) * np.sqrt(2 * np.log(arg))) if arg > 1 else 0.0


def pooled_two_part(groups: list[np.ndarray], dmax: float) -> dict:
    """The two-part model of distances to the nearest same-way ink (as the warp's `em`), pooled over groups (sheets):
    a half-normal of ONE spread sigma (the printed lines about today's geometry), with each group's own share
    1 - eps_g, and a uniform over 0..dmax (other ink), by EM from an even split; the variance floored at rounding to
    whole px.  Returns sigma, and per group eps, the decision radius and each distance's chance of being the
    half-normal's."""
    gs = [np.asarray(g, float) for g in groups]
    n_all = sum(len(g) for g in gs)
    nan = float("nan")
    if not n_all:
        return {"sigma": nan, "eps": [nan] * len(gs), "radius": [nan] * len(gs), "post": [np.zeros(0) for _ in gs]}
    eps = [0.5 if len(g) else nan for g in gs]
    var = max(float(sum((g ** 2).sum() for g in gs) / n_all), inputs.ROUNDING_VAR)
    ll_prev = -np.inf
    for _ in range(inputs.EM_MAX_ROUNDS):
        ll, s_pd2, s_p = 0.0, 0.0, 0.0
        for k, g in enumerate(gs):
            if not len(g):
                continue
            post, lg = _two_part_post(g, eps[k], var, dmax)
            ll += float(lg.sum())
            eps[k] = float(1 - post.mean())
            s_pd2 += float((post * g * g).sum())
            s_p += float(post.sum())
        var = max(s_pd2 / max(s_p, 1e-300), inputs.ROUNDING_VAR)
        ll /= n_all
        if ll - ll_prev < inputs.EM_TOL:
            break
        ll_prev = ll
    posts = [_two_part_post(g, e, var, dmax)[0] if len(g) else np.zeros(0) for g, e in zip(gs, eps)]
    return {"sigma": float(np.sqrt(var)), "eps": eps, "radius": [_radius(e, var, dmax) for e in eps], "post": posts}


def pooled_side_states(groups: list[tuple[np.ndarray, np.ndarray]], dmax: float, temper: float) -> dict:
    """The printed lines' spread with each of today's block sides printed or unprinted as a whole (as
    `_pool_unprinted` models segments), pooled over groups (sheets), each group (distances, side ids):

    * a printed side's points: a half-normal of ONE spread sigma (shared by the groups), or with the group's share
      eps a gap (other ink, uniform over 0..dmax);
    * an unprinted side's points (a line of today's with no print, e.g. on blank paper): all other ink, uniform;
    * a side is printed with the group's rate `printed`.

    EM over the side states and the points' parts, from even splits (the variance starts at the mean square,
    floored at rounding to whole px); a side's log likelihood under each state is tempered by `temper` (its points
    are correlated along the line).  Returns sigma, and per group eps, printed, the decision radius and each side's
    chance of being printed (`side_post`, by sorted side id).  Blank-paper sides go to unprinted and leave sigma and
    eps alone, where the two-part fit (`pooled_two_part`) takes their points as other ink, raises eps and narrows
    sigma."""
    prep = []
    for d, side in groups:
        d = np.asarray(d, float)
        _, inv = np.unique(np.asarray(side), return_inverse=True)
        inv = inv.ravel()
        prep.append((d, inv, int(inv.max()) + 1 if len(inv) else 0))
    n_all = sum(len(d) for d, _, _ in prep)
    nan = float("nan")
    if not n_all:
        return {"sigma": nan, "eps": [nan] * len(prep), "printed": [nan] * len(prep), "radius": [nan] * len(prep),
                "side_post": [np.zeros(0) for _ in prep], "rounds": 0}
    var = max(float(sum((d ** 2).sum() for d, _, _ in prep) / n_all), inputs.ROUNDING_VAR)
    eps = [0.5 if len(d) else nan for d, _, _ in prep]
    printed = list(eps)
    posts = [np.zeros(ns) for _, _, ns in prep]
    ll_prev, rounds = -np.inf, 0
    log_u = -np.log(dmax)
    for rounds in range(1, inputs.EM_MAX_ROUNDS + 1):
        ll, s_pd2, s_p = 0.0, 0.0, 0.0
        for k, (d, inv, ns) in enumerate(prep):
            if not len(d):
                continue
            a = (1 - eps[k]) * 2 * np.exp(-0.5 * d * d / var) / np.sqrt(2 * np.pi * var)
            b = eps[k] / dmax
            r = a / (a + b)
            lp = np.bincount(inv, np.log(a + b), ns)
            lu = np.bincount(inv, minlength=ns) * log_u
            za, zb = np.log(printed[k]) + temper * lp, np.log1p(-printed[k]) + temper * lu
            lz = np.logaddexp(za, zb)
            w = np.exp(za - lz)
            posts[k] = w
            ll += float(lz.sum())
            wp = w[inv]
            printed[k] = float(np.clip(w.mean(), 1e-12, 1 - 1e-12))
            eps[k] = float(np.clip((wp * (1 - r)).sum() / max(wp.sum(), 1e-300), 1e-12, 1 - 1e-12))
            s_pd2 += float((wp * r * d * d).sum())
            s_p += float((wp * r).sum())
        var = max(s_pd2 / max(s_p, 1e-300), inputs.ROUNDING_VAR)
        ll /= n_all
        if ll - ll_prev < inputs.EM_TOL:
            break
        ll_prev = ll
    return {"sigma": float(np.sqrt(var)), "eps": eps, "printed": printed,
            "radius": [_radius(e, var, dmax) for e in eps], "side_post": posts, "rounds": rounds}


def two_part(d: np.ndarray, dmax: float) -> dict:
    """`pooled_two_part` of one group: eps, sigma, radius and each distance's chance of being the half-normal's"""
    f = pooled_two_part([d], dmax)
    return {"eps": f["eps"][0], "sigma": f["sigma"], "post": f["post"][0], "radius": f["radius"][0]}


def _heavy_maps(page: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """per direction, the distance (px, capped) to the nearest centre of HEAVY ink (the thick group of the stroke
    widths' two-group fit) running within 20 degrees of it"""
    ink = (page < measures.INK_BELOW) & keep
    c = targets.ink_centres(ink)
    rows, cols = np.nonzero(c.skeleton)
    maps = np.full((len(targets.DIRECTIONS), *ink.shape), 255, np.uint8)
    if not len(rows):
        return maps
    heavy = probabilistic.stroke_width_groups(2.0 * c.half_width)[0] < 0.5
    for i, b in enumerate(targets.DIRECTIONS):
        on = heavy & targets.runs_within_20_degrees(c.direction, b)
        centre = np.zeros(ink.shape, bool)
        centre[rows[on], cols[on]] = True
        maps[i] = targets.distance_transform(~centre, cap=255).astype(np.uint8)
    return maps


def phase_b(series: str, sheet: str, step_px: float) -> dict:
    """the face-point measurements of one sheet, face points `step_px` apart at the sheet's own ft/px, on kept paper
    (the frame cut: a face point on a cut px is not observed)"""
    keep = measures.frame_cut(series, sheet)
    today = measures.today(series, sheet)
    ftpx = today.ft_per_px(keep.shape)
    step_ft = step_px * ftpx
    page = measures.erased_page(series, sheet)
    segs = inputs.segments(series, _page_area(today, keep.shape), step_ft)
    px = today.to_page(segs.face_pts)
    h, w = keep.shape
    on_page = np.isfinite(px).all(1) & (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    on_map = measures._on_map(keep, px)
    # today's blocks beyond kept paper: page points on the cut, and how far (ft) from kept paper
    off = on_page & ~on_map
    dist_off = cv2.distanceTransform((~keep).astype(np.uint8), cv2.DIST_L2, 5)
    q = np.round(px[off]).astype(int)
    beyond_ft = dist_off[np.clip(q[:, 1], 0, h - 1), np.clip(q[:, 0], 0, w - 1)] * ftpx if len(q) else np.zeros(0)
    pts, tan, seg = segs.face_pts[on_map], segs.face_tan[on_map], segs.face_seg[on_map]
    sides = measures.SidePts(pts=pts, sid=seg, ta=pts - TANGENT_FT * tan, tb=pts + TANGENT_FT * tan)
    pp, pa, pb = today.to_page(sides.pts), today.to_page(sides.ta), today.to_page(sides.tb)
    cxy, cdir = thin_centres(series, sheet)
    d_thin = same_way_distance(_trees(cxy, cdir), keep.shape, pp, pa, pb)
    # the direction spread: each face tangent (on the page, under today's placement) against the direction of the
    # nearest thin ink centre, whatever its direction (the angle between two axes, rad, in (-pi/2, pi/2])
    dv = pb - pa
    fin = np.isfinite(pp).all(1) & np.isfinite(dv).all(1)
    delta = np.full(len(pp), np.nan)
    if len(cxy) and fin.any():
        _, near = cKDTree(cxy).query(pp[fin])
        face = np.arctan2(dv[fin, 1], dv[fin, 0])
        delta[fin] = (face - np.radians(cdir[near]) + np.pi / 2) % np.pi - np.pi / 2
    hm = _heavy_maps(page, keep)
    d_heavy = targets.distances(targets.Targets(maps=hm, origin=np.zeros(2, int), page_shape=hm.shape[1:]),
                                pp, pa, pb)
    del hm
    log.info("M0 phase B %s: %d face points on the map, %d segments", sheet, len(pts), len(np.unique(seg)))
    return {"sheet": sheet, "ftpx": ftpx, "step_ft": step_ft, "seg_id": segs.seg_id, "street_class": segs.street_class,
            "face_seg": seg, "pts": pts, "d_thin": d_thin, "d_heavy": d_heavy, "delta": delta[np.isfinite(delta)],
            "delta_seg": seg[np.isfinite(delta)],
            "page_points": int(on_page.sum()), "beyond_ft": beyond_ft}


# ---- the Sunset's grid ---------------------------------------------------------------------------------------------

def grid_spacing() -> dict:
    """The Sunset's avenue spacing (between consecutive numbered avenues, measured along each lettered street) and
    block spacing (between consecutive lettered streets, along each avenue), at today's centre-line crossings."""
    s = inputs._streets()
    st = s["st_type"].astype(str).str.upper()
    name = s["street"].astype(str).str.upper().str.strip()

    def line(n, typ):
        g = s.geometry[(name == n) & (st == typ)]
        return shapely.union_all(list(g)) if len(g) else None

    aves = [line(a, "AVE") for a in SUNSET_AVES]
    sts = [line(n, "ST") for n in SUNSET_STREETS]

    def gaps(cross, along):
        out = []
        for a, b in zip(cross[:-1], cross[1:]):
            if a is None or b is None:
                continue
            for ln in along:
                if ln is None:
                    continue
                pa, pb = a.intersection(ln), b.intersection(ln)
                if pa.geom_type == "Point" and pb.geom_type == "Point":
                    out.append(pa.distance(pb))
        return np.array(out)

    out = {}
    for key, v in (("avenue", gaps(aves, sts)), ("block", gaps(sts, aves))):
        out[key] = {"median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
                    "q75": float(np.percentile(v, 75)), "n": int(len(v))} if len(v) else None
    return out


# ---- pooling --------------------------------------------------------------------------------------------------------

def _misreads(reads: pd.DataFrame, dmax_ft: float) -> tuple[pd.Series, dict]:
    """Each matched read's chance of being right (not a misread), per kind, by the two-part model of its miss: a
    half-normal (the right target, near) against a uniform over 0..dmax_ft (a misread lands anywhere a page away).
    Block reads: inside their block they are right; outside, the two-part fit on the distance.  Street reads: the
    two-part fit on the perpendicular distance.  Returns P(right) per row (NaN when unmatched) and each fit."""
    p_ok = pd.Series(np.nan, index=reads.index)
    fits = {}
    blk = reads[(reads["kind"] == "block_number") & reads["matched"]]
    out = blk[blk["dist_ft"] > 0]
    f = two_part(np.minimum(out["dist_ft"].to_numpy(float), dmax_ft), dmax_ft)
    p_ok[blk.index] = 1.0
    p_ok[out.index] = f["post"]
    fits["block_number"] = {"eps_of_outside": f["eps"], "sigma_ft": f["sigma"],
                            "share_misread": float((p_ok[blk.index] <= 0.5).mean()) if len(blk) else None}
    st = reads[(reads["kind"] == "street_name") & reads["matched"]]
    f = two_part(np.minimum(st["dist_ft"].to_numpy(float), dmax_ft), dmax_ft)
    p_ok[st.index] = f["post"]
    fits["street_name"] = {"eps": f["eps"], "sigma_ft": f["sigma"],
                           "share_misread": float((p_ok[st.index] <= 0.5).mean()) if len(st) else None}
    return p_ok, fits


def _anchor_obs(g: pd.DataFrame) -> dict | None:
    """One sheet's right reads as scalar observations of the placement's displacement along their constrained
    directions: a block read gives two (x and y: the block's centroid less the read, with a nugget that scales with
    the block's own extent, a label being placed anywhere in its block), a street read one (across its street, along
    the street's normal).  With the affine mean's design (a displacement A p + t along each direction)."""
    rows = []
    for r in g.itertuples():
        if r.kind == "block_number":
            rows.append((r.wx, r.wy, 1.0, 0.0, r.ox_ft, 0, r.bw_ft ** 2 / 12.0))
            rows.append((r.wx, r.wy, 0.0, 1.0, r.oy_ft, 0, r.bh_ft ** 2 / 12.0))
        else:
            rows.append((r.wx, r.wy, r.nx, r.ny, r.perp_ft, 1, 1.0))
    if not rows:
        return None
    a = np.array(rows, float)
    p, n, y, kind, scale = a[:, :2], a[:, 2:4], a[:, 4], a[:, 5].astype(int), a[:, 6]
    q = affine_design(p)[:, 1:]
    X = np.c_[n[:, :1], n[:, :1] * q, n[:, 1:], n[:, 1:] * q]
    if len(y) <= X.shape[1]:
        return None
    return {"p": p, "n": n, "y": y, "kind": kind, "scale": scale, "X": X,
            "D": squareform(pdist(p)), "NN": n @ n.T}


def _anchor_cov(o: dict, nu: float, theta: np.ndarray) -> np.ndarray:
    """a^2 (n_k . n_l) rho(r_kl / l) + the nugget: block (tau_b^2 x the block's per-axis variance), street tau_s^2"""
    a, ell, tb, ts = np.exp(theta)
    K = a * a * o["NN"] * matern(o["D"], nu, ell)
    K[np.diag_indices_from(K)] += np.where(o["kind"] == 0, tb * tb * o["scale"], ts * ts)
    return K


def _anchor_nll(obs: list[dict], nu: float, theta: np.ndarray) -> float:
    total = 0.0
    for o in obs:
        logdet, logdet_a, q = reml_terms(_anchor_cov(o, nu, theta), o["X"], o["y"][:, None])
        if not (np.isfinite(logdet) and np.isfinite(logdet_a)):
            return np.inf
        total += 0.5 * (logdet + logdet_a + q + (len(o["y"]) - o["X"].shape[1]) * np.log(2 * np.pi))
    return total


def _hessian(f, x: np.ndarray, h: float) -> np.ndarray:
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            e_i, e_j = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = H[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j) - f(x - e_i + e_j)
                                 + f(x - e_i - e_j)) / (4 * h * h)
    return H


def _binned_cov(obs: list[dict], edges: np.ndarray) -> dict:
    """per separation bin, the least-squares estimate of c(r) from same-sheet pairs of affine-removed observations:
    sum y_k y_l (n_k . n_l) / sum (n_k . n_l)^2 (display; the fit uses the whole likelihood)"""
    nb = len(edges) - 1
    num, den, cnt = np.zeros(nb), np.zeros(nb), np.zeros(nb)
    for o in obs:
        beta, *_ = np.linalg.lstsq(o["X"], o["y"], rcond=None)
        e = o["y"] - o["X"] @ beta
        i, j = np.triu_indices(len(e), 1)
        w = o["NN"][i, j]
        b = np.digitize(o["D"][i, j], edges) - 1
        m = (b >= 0) & (b < nb) & (w != 0)
        num += np.bincount(b[m], e[i[m]] * e[j[m]] * w[m], nb)
        den += np.bincount(b[m], w[m] ** 2, nb)
        cnt += np.bincount(b[m], minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"edges_ft": edges, "cov_ft2": num / den, "pairs": cnt}


def _anchor_covariance(reads: pd.DataFrame, p_ok: pd.Series, max_sep: float,
                       kinds: tuple[str, ...] = ("block_number", "street_name")) -> dict:
    """The placement error's covariance as the reads see it, by restricted likelihood (REML) over the right reads
    of every sheet (P(right) > 0.5), each sheet's affine taken out: an isotropic field of independent components,
    a^2 rho_nu(r / l), seen along each read's constrained directions, plus a nugget per kind.  The order nu among the
    closed-form Matérns by the likelihood; 95% intervals of a and l from the curvature of the restricted likelihood
    (in log parameters)."""
    right = reads[(p_ok > 0.5).reindex(reads.index, fill_value=False) & reads["kind"].isin(kinds)]
    obs = [o for _, g in right.groupby("sheet") if (o := _anchor_obs(g)) is not None]
    if not obs:
        return {}
    ys = np.concatenate([o["y"][o["kind"] == 1] for o in obs])
    sy = float(np.std(np.concatenate([o["y"] for o in obs])))
    ts0 = float(np.std(ys)) if len(ys) else sy                      # starts only: the data's own spreads
    seps = np.concatenate([o["D"][np.triu_indices(len(o["y"]), 1)] for o in obs])
    seps = seps[seps > 0]
    # the search ranges: a length among the separations the reads have; amplitudes and nuggets SEARCH_DECADES either
    # side of the data's spread (ranges only: a result on an edge is reported as not identified)
    ell_lo, ell_hi = float(seps.min()), float(seps.max())
    span = [np.log(sy) - SEARCH_DECADES * np.log(10), np.log(sy) + SEARCH_DECADES * np.log(10)]
    bounds = [tuple(span), (np.log(ell_lo), np.log(ell_hi)), (-SEARCH_DECADES * np.log(10), SEARCH_DECADES *
                                                                np.log(10)), tuple(span)]
    theta0 = np.clip(np.log([0.5 * ts0, np.sqrt(ell_lo * ell_hi), 1.0, ts0]), [b[0] for b in bounds],
                     [b[1] for b in bounds])
    # only the nuggets of kinds present are free (an absent kind's nugget would leave the likelihood flat)
    present = {int(k) for o in obs for k in np.unique(o["kind"])}
    free = [0, 1] + [2] * (0 in present) + [3] * (1 in present)

    def full(tf):
        t = theta0.copy()
        t[free] = tf
        return t

    fits = {}
    for nu in MATERN_NUS:
        fits[nu] = minimize(lambda tf: _anchor_nll(obs, nu, full(tf)), theta0[free], method="Nelder-Mead",
                            bounds=[bounds[k] for k in free],
                            options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": ANCHOR_MAX_ITER})
    nu = min(MATERN_NUS, key=lambda v: fits[v].fun)
    tf = fits[nu].x
    th = full(tf)
    edge = [k for k in free if min(th[k] - bounds[k][0], bounds[k][1] - th[k]) < HESSIAN_STEP * 2]
    H = _hessian(lambda t: _anchor_nll(obs, nu, full(t)), tf, HESSIAN_STEP)
    try:
        sd_free = np.sqrt(np.diag(np.linalg.inv(H))) if np.all(np.linalg.eigvalsh(H) > 0) else None
    except np.linalg.LinAlgError:
        sd_free = None
    sd = None
    if sd_free is not None:
        sd = np.full(4, np.nan)
        sd[free] = sd_free

    def iv(k):
        return [float(np.exp(th[k] - 1.96 * sd[k])), float(np.exp(th[k] + 1.96 * sd[k]))] if sd is not None else None

    a, ell, tb, ts = np.exp(th)
    edges = measures.TILE_FT * np.arange(0, int(np.ceil(max_sep / measures.TILE_FT)) + 1)
    return {"nu": nu, "amp_ft": float(a), "amp_interval": iv(0), "length_ft": float(ell), "length_interval": iv(1),
            "nugget_block_scale": float(tb) if 0 in present else None,
            "nugget_street_ft": float(ts) if 1 in present else None,
            "reml_neg_log_lik_by_nu": {str(v): float(fits[v].fun) for v in MATERN_NUS},
            "converged": bool(fits[nu].success),
            "at_search_edge": [("amp", "length", "nugget_block", "nugget_street")[k] for k in edge],
            "identified": sd is not None and not {0, 1} & set(edge), "observations": int(sum(len(o["y"]) for o in obs)),
            "sheets": len(obs), "binned": _binned_cov(obs, edges) if len(edges) > 1 else {}}


def _read_spreads(blk: pd.DataFrame, st: pd.DataFrame, cov: dict, dmax_ft: float) -> dict:
    """READ_SPREADS (ruling P1): one read-position spread for both kinds, the street reads' covariance (amplitude and
    street nugget combined: a read's whole displacement about its sheet's affine); per kind the misread share by EM
    with that spread held fixed (`block_misread_share`, `street_misread_share`)."""
    amp, nug = cov.get("amp_ft"), cov.get("nugget_street_ft")
    spread = float(np.hypot(amp, nug)) if amp is not None and nug is not None else float("nan")
    out: dict = {"spread_from": {"amp_ft": amp, "nugget_street_ft": nug}}
    if not np.isfinite(spread) or spread <= 0:
        return out | {"block": None, "street": None, "source": "not measured: no street-read covariance"}
    fb = block_misread_share(blk["signed_ft"].to_numpy(float), blk["block_area_ft2"].to_numpy(float),
                             blk["kept_area_ft2"].to_numpy(float), spread)
    fs = street_misread_share(st["dist_ft"].to_numpy(float), spread, dmax_ft)
    for kind, f, d in (("block", fb, blk), ("street", fs, st)):
        out[kind] = {"spread_ft": spread, "misread": f["eps"], "reads": int(len(d)),
                     "share_posterior_misread": float((f["post_right"] <= 0.5).mean()) if len(d) else None}
    out["source"] = (
        "ruling P1. spread_ft: the read-position noise fitted on street reads, sqrt(amp_ft^2 + nugget_street_ft^2) of "
        "anchor_miss.covariance (REML, each sheet's affine taken out), the same for both kinds. misread: the share "
        "of the misread part by EM with the spread held fixed. Block reads (matched, on kept paper): right = uniform "
        "in its block softened by the spread, density Phi(-s / spread_ft) / the block's area (s: the signed distance "
        "to the block's edge, ft, negative inside); misread = uniform over the sheet's kept paper in the world "
        "(kept px x ft/px^2). Street reads (matched): right = a half-normal of spread_ft on the perpendicular "
        f"distance to the nearest same-name centre line; misread = uniform over 0-{dmax_ft:.0f} ft (misread_support"
        "_ft). share_posterior_misread: reads whose chance of being right is 0.5 or less.")
    return out


def _pool_anchors(reads: pd.DataFrame, max_sep: float, dmax_ft: float) -> tuple[dict, pd.Series]:
    blk = reads[(reads["kind"] == "block_number") & reads["matched"]]
    st = reads[(reads["kind"] == "street_name") & reads["matched"]]
    outside = blk["dist_ft"][blk["dist_ft"] > 0]

    def tail(v):
        q = _quantiles(v)
        return None if q is None or not q["q50"] else q["q95"] / q["q50"]

    p_ok, mis = _misreads(reads, dmax_ft)
    # the covariance from street reads: each a signed displacement across its street.  A block read inside its block
    # gives an inequality, not a displacement; as its block centroid's offset it carries the label's placement in
    # the block, which swamps the field (kept below as a diagnostic, fitted the same way)
    cov = _anchor_covariance(reads, p_ok, max_sep, ("street_name",))
    cov_blocks = _anchor_covariance(reads, p_ok, max_sep)
    spreads = _read_spreads(blk, st, cov, dmax_ft)
    return {
        "block_number": {"reads": int(len(blk)), "share_inside": float(blk["inside"].astype(bool).mean())
                         if len(blk) else None,
                         "signed_ft": _quantiles(blk["signed_ft"]), "outside_ft": _quantiles(outside),
                         "outside_tail_q95_over_q50": tail(outside), "misread": mis["block_number"]},
        "street_name": {"reads": int(len(st)), "perpendicular_ft": _quantiles(st["dist_ft"]),
                        "tail_q95_over_q50": tail(st["dist_ft"]), "misread": mis["street_name"]},
        "tail_reference": {"half_normal": 1.959964 / 0.674490, "exponential": float(np.log(20) / np.log(2))},
        "misread_support_ft": dmax_ft, "covariance": cov, "corr_len_ft": cov.get("length_ft"),
        "read_spreads": spreads,
        "covariance_with_block_centroids": {k: v for k, v in cov_blocks.items() if k != "binned"}}, p_ok


def segment_log_lr(d: np.ndarray, eps: float, sigma: float, dmax: float) -> np.ndarray:
    """Per face point, log [p(d | printed) / p(d | unprinted)]: printed, the distance is the line's half-normal
    (spread sigma) or, with the sheet's share eps, other ink (a gap in the line); unprinted, it is other ink alone
    (uniform over 0..dmax).  So log((1 - eps) hn(d) dmax + eps), never below log eps."""
    var = sigma * sigma
    hn = 2 * np.exp(-0.5 * d * d / var) / np.sqrt(2 * np.pi * var)
    return np.log((1 - eps) * hn * dmax + eps)


def _pool_unprinted(bs: list[dict], sigma: float, eps_of: dict[str, float],
                    temper: float) -> tuple[dict, pd.DataFrame, dict]:
    """Per segment and sheet, the posterior that it is unprinted, equal prior odds: the face points' log likelihood
    ratios (`segment_log_lr`, the series' line spread, the sheet's other-ink share) summed and tempered by `temper`
    (face spacing over the ink noise's correlation length, so correlated points count once per length)."""
    rows, fits = [], {}
    for b in bs:
        d = b["d_thin"]
        fin = np.isfinite(d)
        eps = eps_of[_short(b["sheet"])]
        fits[_short(b["sheet"])] = {"eps": eps, "sigma_px": sigma}
        llr = segment_log_lr(d[fin], eps, sigma, DMAX_PX)
        df = pd.DataFrame({"seg": b["face_seg"][fin], "llr": llr})
        g = df.groupby("seg")["llr"].agg(["size", "sum"])
        for seg, r in g.iterrows():
            z = temper * float(r["sum"])                     # tempered log odds printed : unprinted
            rows.append({"sheet": _short(b["sheet"]), "seg_id": b["seg_id"][seg],
                         "street_class": b["street_class"][seg] or "(none)", "points": int(r["size"]),
                         "log_odds_printed": z, "p_unprinted": float(1.0 / (1.0 + np.exp(np.clip(z, -700, 700))))})
    segs = pd.DataFrame(rows, columns=["sheet", "seg_id", "street_class", "points", "log_odds_printed",
                                       "p_unprinted"])
    segs["unprinted"] = segs["p_unprinted"] > 0.5
    by = {}
    for cls, g in segs.groupby("street_class"):
        by[cls] = {"segments": int(len(g)), "share_unprinted": float(g["unprinted"].mean()),
                   "mean_p_unprinted": float(g["p_unprinted"].mean())}
    by = dict(sorted(by.items(), key=lambda kv: -kv[1]["segments"]))
    total = {"segments": int(len(segs)),
             "share_unprinted": float(segs["unprinted"].mean()) if len(segs) else None,
             "mean_p_unprinted": float(segs["p_unprinted"].mean()) if len(segs) else None}
    return {"by_class": by, "all": total, "temper": temper, "per_sheet_fit": fits}, segs, fits


def _pool_heavy(bs: list[dict]) -> dict:
    d = np.concatenate([b["d_heavy"] for b in bs]) if bs else np.zeros(0)
    ft = np.concatenate([np.full(len(b["d_heavy"]), b["ftpx"]) for b in bs]) if bs else np.zeros(0)
    fin = np.isfinite(d)
    d, ft = d[fin], ft[fin]
    fit = two_part(d, DMAX_PX)
    along = fit["post"] > 0.5 if len(d) else np.zeros(0, bool)
    hist = np.bincount(np.clip(np.round(d).astype(int), 0, 255), minlength=256) if len(d) else np.zeros(256, int)
    # the histogram's local peaks, highest first: where heavy lines sit against block sides
    peak = [k for k in range(1, 255) if hist[k] > hist[k - 1] and hist[k] >= hist[k + 1]]
    if len(d) and hist[0] > hist[1]:
        peak.append(0)
    peak.sort(key=lambda k: -hist[k])
    med_ft = float(np.median(ft)) if len(d) else float("nan")
    modes = [{"px": k, "ft": k * med_ft, "points": int(hist[k])} for k in peak[:MODES_SHOWN]]
    return {"modes": modes, "share_along": 1 - fit["eps"] if len(d) else None, "sigma_px": fit["sigma"],
            "sigma_ft": fit["sigma"] * float(np.median(ft)) if len(d) else None, "radius_px": fit["radius"],
            "offset_ft_along": _quantiles(d[along] * ft[along]), "points": int(len(d)),
            "histogram_px_0_255": hist}


def _pool_beyond(bs: list[dict]) -> dict:
    out = {}
    for b in bs:
        v = b["beyond_ft"]
        out[_short(b["sheet"])] = {"page_points": b["page_points"], "share_off_map": len(v) / max(1, b["page_points"]),
                                   "beyond_ft": _quantiles(v), "max_ft": float(v.max()) if len(v) else 0.0}
    return out


# ---- m0 -------------------------------------------------------------------------------------------------------------

def _worker_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


def _map(fn, args: list[tuple], workers: int) -> list:
    if workers <= 1:
        return [fn(*a) for a in args]
    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_logging) as ex:
        return list(ex.map(fn, *zip(*args)))


def _lengths(series: str, sheets: list[str]) -> np.ndarray:
    """log-spaced Matérn lengths (px) from the correction grids' spacing to the largest page's diagonal"""
    spacing, diag = np.inf, 0.0
    for s in sheets:
        spacing = min(spacing, Correction.load(measures._warp(series, s) / "correction.npz").spacing)
        h, w = measures.today(series, s).page_shape
        diag = max(diag, float(np.hypot(h, w)))
    return np.geomspace(spacing, diag, N_LENGTHS)


def m0(series: str, workers: int = 1) -> dict:
    """M0 of a series (`inputs.sheets`: every sheet with today's placement and a frame cut, less the duplicate
    scans): data/place/m0/<series>.json and the folder beside it."""
    sheets = inputs.sheets(series)
    if not sheets:
        raise ValueError(f"no sheet of {series} has today's placement and a frame cut")
    names = ", ".join(_short(s) for s in sheets)
    lengths = _lengths(series, sheets)
    A = _map(phase_a, [(series, s, lengths) for s in sheets], workers)
    ftpx = float(np.median([a["ftpx"] for a in A]))

    # today's correction spectrum: the field's scale, which the ink noise is measured about
    spec = {}
    for field in ("correction", "nonaffine"):
        spec[field] = _fit_spectrum(field, A, lengths, ftpx)
    out: dict = {"correction_spectrum": {
        "value": spec["correction"] | {"today_nonaffine": spec["nonaffine"]},
        "source": f"data/warp/<series>/<sheet>/correction.npz of {names}: the correction grid's nodes on kept "
                  f"paper (the frame cut), each component (x, y page px) a Gaussian process with a Matérn correlation "
                  f"about its OWN affine (each sheet's and component's mean and two slopes taken out by restricted "
                  f"likelihood, REML: the placement field carries its own affine), amp = its sd (px), length in px (and ft at the "
                  f"median ft/px), pooled over sheets. nu chosen by the highest restricted likelihood among 1/2, 3/2, "
                  f"5/2 (the closed-form orders), the length over {N_LENGTHS} lengths from the grid spacing to the "
                  f"page diagonal ({lengths[0]:.0f}-{lengths[-1]:.0f} px) then a bounded search between the best's "
                  f"neighbours, the amplitude at its maximum. today_nonaffine (reference): the same fit to today's "
                  f"whole placement (control-point TPS + correction) less its best affine, in page px, at the same "
                  f"nodes. Used as FIELD_NU, FIELD_AMP_PX, FIELD_LENGTH_PX."}}

    # today's correction: how much it stretches and shears (STRETCH_SPREAD)
    stretch = stretch_spread([a["fields"]["jacobian"] for a in A])
    out["stretch_spread"] = {
        "value": stretch["value"], "nodes": stretch["nodes"],
        "per_sheet": {_short(a["sheet"]): v for a, v in zip(A, stretch["per_sheet"])},
        "source": f"data/warp/<series>/<sheet>/correction.npz of {names}: today's CORRECTION alone (the placement with "
                  f"its correction against the same placement without it: uncorrected page px p -> p + u(p)), its "
                  f"Jacobian I + du/dp at the correction grid's nodes on kept paper (the frame cut), from the grid's "
                  f"own differences over its spacing (central inside, one-sided at the grid's edge); per sheet K = J "
                  f"median(J)^-1 - I (elementwise median over the sheet's nodes); the rms of K's entries pooled over "
                  f"the sheets' nodes (per_sheet: each sheet's own rms). The quantity probabilistic.probabilistic_"
                  f"inputs calls tau_j, which it measures instead on today's WHOLE placement (control-point TPS + "
                  f"correction, world ft per px) at a 50 px grid within 100 px of the block sides, per sheet. Nodes "
                  f"on blank kept paper (beyond a sheet's printed map) carry the correction's smooth extrapolation "
                  f"and dilute the spread (on the old drawn-map outline it was 0.0105 against 0.0092 on the cut, "
                  f"2000). Used as STRETCH_SPREAD."}

    # ink jitter and its correlation, about the straight line and about the field's smooth curve
    runs = [r for a in A for r in a["runs"]]
    ftpx_runs = np.concatenate([np.full(len(a["runs"]), a["ftpx"]) for a in A])
    run_ftpx = float(np.average(ftpx_runs, weights=[len(r[1]) for r in runs])) if runs else ftpx
    res = np.concatenate([r[1] for r in runs]) if runs else np.zeros(0)
    rng = np.random.default_rng(SEED)

    def rms_with_interval(rs):
        sq = np.array([float((r[1] - r[1].mean()) @ (r[1] - r[1].mean())) for r in rs])
        cnt = np.array([len(r[1]) for r in rs], float)
        draws = [np.sqrt(sq[p].sum() / cnt[p].sum()) for p in (rng.integers(0, len(rs), len(rs))
                                                               for _ in range(BOOTSTRAP))]
        return float(np.sqrt(sq.sum() / cnt.sum())), list(np.percentile(draws, [2.5, 97.5]))

    def corr_len(rs):
        tau, rho, S, C = _tau_of(rs)
        lo, hi, dropped = _bootstrap_tau(S, C)
        return {"value": tau * run_ftpx if np.isfinite(tau) else None, "value_px": tau,
                "interval": [lo * run_ftpx, hi * run_ftpx], "bootstrap_dropped": dropped,
                "bootstrap_draws": BOOTSTRAP, "ft_per_px": run_ftpx,
                "rho": rho[:min(len(rho), 4 * int(np.ceil(tau)) + 2)] if np.isfinite(tau) else []}, rho

    widths = np.concatenate([a["widths"] for a in A])
    m2_src = (f"M2 straight lines (measures.straight_lines) of {names}, each line's stroke centres every "
              f"1 px from the detector's last pass")
    cs = spec["correction"]
    rho_straight, rho_curve = np.zeros(0), np.zeros(0)
    jitter, jitter_iv, straight, about = None, [None, None], {"value": None}, {"value": None}
    if runs:
        jitter, jitter_iv = rms_with_interval(runs)
        straight, rho_straight = corr_len(runs)
    if runs and cs:
        field = (cs["nu"], cs["length_px"], cs["amp_px"])
        parts = _map(field_spectra, [(a["runs"], *field) for a in A], workers)
        noise = noise_sd_by_evidence(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
                                     jitter)
        sds = [noise["sd_px"]] + [s for s in noise["interval"] if s is not None] + [jitter]
        curved = _map(about_field_curve_multi, [(a["runs"], *field, sds) for a in A], workers)
        by_sd = [[r for c in curved for r in c[k]] for k in range(len(sds))]
        about, rho_curve = corr_len(by_sd[0])
        about["sd_px"], about["sd_interval"] = rms_with_interval(by_sd[0])
        about["noise_sd_px"] = noise
        about["sensitivity"] = [{"noise_sd_px": s, "value": (lambda t: t * run_ftpx if np.isfinite(t) else None)(
            _tau_of(rs)[0])} for s, rs in zip(sds, by_sd)]
    out["ink_jitter_sd_px"] = {
        "value": jitter, "interval": jitter_iv, "lines": len(runs), "samples": int(len(res)),
        "source": f"{m2_src}: the RMS of every centre's residual from its line's total-least-squares fit, pooled; "
                  f"interval: 95% bootstrap over lines. Lines are those M2 keeps (every smoothed residual under 1 px). "
                  f"The ink's own jitter along straight print, not the lines' spread about today's geometry "
                  f"(line_spread_px)."}
    out["ink_noise_corr_len_ft"] = about | {
        "source": f"{m2_src}: each line's residuals less the smooth curve at the field's own scale (the Gaussian-"
                  f"process posterior mean under correction_spectrum's Matérn: nu, length, amp) with white noise "
                  f"whose "
                  f"sd is fitted by the lines' marginal likelihood with the field's spectrum fixed (noise_sd_px, with "
                  f"its 95% profile interval); then the integrated autocorrelation time 1 + 2 sum rho_k by Geyer's "
                  f"initial positive sequence, pooled over lines (lags by position, gaps skipped), times 1 px and the "
                  f"lines' sample-weighted ft/px; interval: 95% bootstrap over lines (bootstrap_dropped: resamples "
                  f"whose sequence had not ended). sensitivity: the length at the noise sd's interval ends and at "
                  f"the straight-line jitter. sd_px: the RMS about the curve. For tempering the ink data."}
    out["ink_noise_corr_len_straight_ft"] = straight | {
        "source": f"{m2_src}: as ink_noise_corr_len_ft but about each line's straight total-least-squares fit (the "
                  f"paper's low-frequency distortion left in). For comparison only."}
    out["line_width_px"] = {
        "value": float(np.median(widths)) if len(widths) else None, "quantiles": _quantiles(widths),
        "source": f"{m2_src}: the stroke's width across the line at each centre (bilinear profile at 0.5 px, "
                  f"inked > 0.5), pooled; the median."}

    # the printed lines' spread about today's geometry (SIGMA_LINE_PX), each block side printed or unprinted
    corr_ft = out["ink_noise_corr_len_ft"].get("value")
    temper_sides = min(1.0, SIDE_STEP_FT / corr_ft) if corr_ft else 1.0
    fit = pooled_side_states([(a["d_sides"], a["side_ids"]) for a in A], DMAX_PX, temper_sides)
    ref = pooled_two_part([a["d_sides"] for a in A], DMAX_PX)
    sigma_line = fit["sigma"]
    eps_of = {_short(a["sheet"]): e for a, e in zip(A, fit["eps"])}
    out["line_spread_px"] = {
        "value": sigma_line, "ft_per_px": ftpx, "value_ft": sigma_line * ftpx,
        "points": int(sum(len(a["d_sides"]) for a in A)),
        "sides": int(sum(len(np.unique(a["side_ids"])) for a in A)), "temper": temper_sides, "rounds": fit["rounds"],
        "per_sheet": {_short(a["sheet"]): {"points": int(len(a["d_sides"])), "eps": e,
                                           "printed_side_share": pr,
                                           "radius_px": r, "ft_per_px": a["ftpx"]}
                      for a, e, pr, r in zip(A, fit["eps"], fit["printed"], fit["radius"])},
        "two_part_reference": {"sigma": ref["sigma"],
                               "eps": {_short(a["sheet"]): e for a, e in zip(A, ref["eps"])}},
        "source": f"today's block-side points of {names} (measures.fixed_sides, every {SIDE_STEP_FT:.0f} ft, on kept "
                  f"paper) and their Euclidean distance (px, continuous: to the nearest centre px of thin same-way "
                  f"print, the centres of measures.fit_to_print's maps on the erased page, by k-d tree) under today's "
                  f"placement. Fitted by EM with each block side (one straight stretch of a block's edge: "
                  f"fixed_sides' sid) printed or unprinted as a whole (pooled_side_states): a printed side's points "
                  f"a half-normal of one spread (the printed lines about today's geometry, shared by the sheets) or, "
                  f"with the sheet's share eps, a gap (other ink, uniform 0-255 px); an unprinted side's points all "
                  f"other ink (today's lines on blank kept paper); each sheet's printed-side rate fitted; a side's "
                  f"log likelihood tempered by the points' spacing over ink_noise_corr_len_ft (temper). "
                  f"two_part_reference: the earlier per-point two-part fit on the same distances (its blank-paper "
                  f"points raise eps and narrow sigma). The centres are skeleton px, so the spread includes the "
                  f"skeleton's own placement (at most half a px). Used as SIGMA_LINE_PX; the face points are "
                  f"SIGMA_LINE_PX apart at each sheet's own ft/px (per_sheet.ft_per_px); eps is the per-sheet gap "
                  f"share the unprinted posteriors use."}

    reads = pd.DataFrame([r for a in A for r in a["reads"]])
    max_sep = max((float(np.hypot(*(lambda p: p.max(0) - p.min(0))(g[["wx", "wy"]].to_numpy())))
                   for _, g in reads.groupby("sheet")), default=0.0) if len(reads) else 0.0
    dmax_ft = max(a["diag_ft"] for a in A)
    anchors, p_ok = _pool_anchors(reads, max_sep, dmax_ft) if len(reads) else (None, pd.Series(dtype=float))
    if len(reads):
        reads["p_right"] = p_ok
    out["anchor_miss"] = {
        "value": anchors,
        "source": f"data/work/<series>/<sheet>/labels.json raw reads of {names} (inputs.reads) placed by today's "
                  f"placement (data/warp), reads on kept paper only (a read on a cut px is not observed). Block reads: "
                  f"signed distance to their block's edge (ft, negative "
                  f"inside), outside distance; street reads: perpendicular distance to the nearest same-name centre "
                  f"line. Misreads per kind by a two-part fit of the miss (half-normal: right; uniform over 0 to the "
                  f"largest page diagonal, {dmax_ft:.0f} ft: misread; a block read inside its block is right). "
                  f"Covariance: the right reads as observations of the placement error along their constrained "
                  f"directions (a block read: x and y of its block's centroid less the read, nugget tau_b^2 x the "
                  f"block's per-axis extent^2 / 12; a street read: across its street, along the line's normal, nugget "
                  f"tau_s^2), an isotropic field a^2 rho_nu(r / l) of independent components about each sheet's own "
                  f"affine, fitted by restricted likelihood (REML) over all sheets; nu among 1/2, 3/2, 5/2 by the "
                  f"likelihood; 95% intervals of a and l from the likelihood's curvature in log parameters. "
                  f"corr_len_ft = l. binned (display): least-squares c(r) per {measures.TILE_FT:.0f} ft bin from "
                  f"same-sheet pairs. read_spreads: READ_SPREADS, with its own source."}
    start = {_short(a["sheet"]): a["start"] for a in A}
    out["start_error"] = {
        "value": start,
        "source": f"REFERENCE ONLY. data/work/<series>/<sheet>/rough.json (the old rough fit) against today's "
                  f"placement on kept paper every {START_STEP_PX} px, {names}: the error (ft), the least-squares "
                  f"affine from the rough fit's world points to today's (mean shift, rotation, singular-value "
                  f"scales) and the rest after it."}
    out["reads_per_sheet"] = {
        "value": {_short(a["sheet"]): a["counts"] for a in A},
        "source": f"inputs.reads of {names}: per kind the reads and how many have a target (block: a block of the "
                  f"year's lots; street: a centre line of that normalize_street name and the read's type, or of no "
                  f"recorded type); the reads' convex hull as a share of kept paper; the street texts with no "
                  f"match; not_observed: reads on a cut px or off the page (left out of every read measure)."}
    out["names_in_corridor_share"] = {
        "value": float(reads.loc[reads["in_corridor"].notna(), "in_corridor"].astype(bool).mean())
        if len(reads) and reads["in_corridor"].notna().any() else None,
        "reads": int(reads["in_corridor"].notna().sum()) if len(reads) else 0,
        "source": f"matched street reads of {names} under today's placement: the share whose px lie between the two "
                  f"faces: not in one of the year's blocks, and no block between the read and the foot point on its "
                  f"nearest same-name centre line."}

    # phase B: face points SIGMA_LINE_PX apart at each sheet's own ft/px (the settings' own rule)
    step_px = sigma_line if np.isfinite(sigma_line) else None
    B = _map(phase_b, [(series, s, step_px) for s in sheets], workers) if step_px else []
    corr_px = out["ink_noise_corr_len_ft"].get("value_px")
    temper = min(1.0, step_px / corr_px) if step_px and corr_px else 1.0
    unprinted, segs, _ = _pool_unprinted(B, sigma_line, eps_of, temper) if B else ({}, pd.DataFrame(), {})
    out["unprinted_share"] = {
        "value": unprinted, "face_step_px": step_px,
        "face_step_ft": {_short(b["sheet"]): b["step_ft"] for b in B},
        "source": f"inputs.segments of {names} (streets.parquet rows, face points every SIGMA_LINE_PX at each "
                  f"sheet's own ft/px) under today's placement, points on kept paper only: each point's continuous "
                  f"distance to the nearest thin same-way print; per segment and sheet, the posterior that it is "
                  f"unprinted at equal prior odds: the points' log likelihood ratios (printed: the line's "
                  f"half-normal at line_spread_px, or with the sheet's other-ink share a gap; unprinted: other ink, "
                  f"uniform over 0-255 px) summed and tempered by face spacing / ink_noise_corr_len (temper). "
                  f"share_unprinted: segments whose posterior favours unprinted; mean_p_unprinted: the mean "
                  f"posterior. A segment on two sheets counts on each." if step_px else "not measured: no line spread"}
    out["district_lines_along_streets_ft"] = {
        "value": _pool_heavy(B) if B else None,
        "source": f"the same face points of {names}: distance (whole px, from the direction maps) to the nearest "
                  f"HEAVY same-way ink centre (the thick group of the stroke widths' two-group fit, within 20 "
                  f"degrees) under today's placement; the pooled histogram of distances (px) with its highest local "
                  f"peaks (modes: the offsets heavy lines sit at), and a one-spread two-part fit for reference (it "
                  f"cannot show two offsets)."}
    out["blank_beyond_map_ft"] = {
        "value": _pool_beyond(B) if B else None,
        "source": f"the same face points of {names} that today's placement puts on the page: the share on a cut px "
                  f"(off kept paper) and their distance (ft) from kept paper."}
    # each angle counts by its segment's chance of being printed (unprinted_share's posterior)
    p_printed = ({(r.sheet, r.seg_id): 1.0 - r.p_unprinted for r in segs.itertuples()} if len(segs) else {})
    weights = [np.array([p_printed.get((_short(b["sheet"]), sid), 0.0)
                         for sid in np.asarray(b["seg_id"], dtype=object)[b["delta_seg"]]]) for b in B]
    dir_fit = axial_von_mises(np.concatenate([b["delta"] for b in B]), np.concatenate(weights)) if B else \
        axial_von_mises(np.zeros(0))
    out["direction_spread"] = {
        "value": dir_fit,
        "per_sheet_points": {_short(b["sheet"]): int(len(b["delta"])) for b in B},
        "source": f"the same face points of {names} (inputs.segments, on kept paper): the angle between each face "
                  f"tangent (today's block side, placed on the page by today's placement: the points "
                  f"{TANGENT_FT:.0f} ft either way) and the direction of the nearest thin ink centre (Euclidean, any "
                  f"direction; thin_centres: the erased page's thin ink on kept paper, direction by targets.ink_"
                  f"centres' structure tensor), as the angle between two axes in (-90, 90] degrees; an axial von "
                  f"Mises about 0 (density exp(kappa cos 2 delta) / (pi I0(kappa)): kappa is the concentration of the "
                  f"doubled angle) plus a uniform part, by EM, pooled over the sheets, each angle weighted by its "
                  f"segment's chance of being printed (1 - unprinted_share's p_unprinted for that sheet and segment), "
                  f"so today's lines on blank paper do not count. sd_deg: the axial part's circular sd in the angle; "
                  f"weight: the summed weights. Used as DIRECTION_KAPPA."}
    out["grid_spacing_ft"] = {
        "value": grid_spacing(),
        "source": "today's centre lines (inputs._streets, streets.parquet): avenue spacing between consecutive "
                  "numbered avenues 19th-48th Ave, measured at their crossings with each lettered street Irving-"
                  "Wawona; block spacing between consecutive lettered streets at their crossings with each avenue "
                  "(centre to centre: a block plus a street)."}
    out["sheets"] = {"value": [_short(s) for s in sheets], "ft_per_px": {_short(a["sheet"]): a["ftpx"] for a in A},
                     "source": "inputs.sheets: data/warp/<series>/<sheet>/transform.json with a page in data/work "
                               "and a frame cut in data/frame, less inputs/<series>/duplicate_scans.csv"}
    missing = [k for k in KEYS if k not in out]
    if missing:
        raise RuntimeError(f"M0 left keys unmeasured: {missing}")
    out = _clean(out)

    path = m0_path(series)
    folder = m0_dir(series)
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    reads.to_csv(folder / "anchors.csv", index=False)
    segs.to_csv(folder / "segments.csv", index=False)
    (folder / "report.md").write_text(report_md(series, out))
    _pictures(series, out, reads, B, rho_straight, rho_curve, run_ftpx)
    return out


# ---- the report and pictures ----------------------------------------------------------------------------------------

def _f(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _cov_text(cv: dict) -> str:
    if not cv:
        return "-"
    li, ai = cv.get("length_interval") or [None, None], cv.get("amp_interval") or [None, None]
    return (f"nu {cv['nu']}, length {_f(cv['length_ft'], 0)} ft (95% {_f(li[0], 0)}-{_f(li[1], 0)}), amp "
            f"{_f(cv['amp_ft'], 1)} ft (95% {_f(ai[0], 1)}-{_f(ai[1], 1)}), street nugget "
            f"{_f(cv['nugget_street_ft'], 1)} "
            f"ft, block nugget scale {_f(cv['nugget_block_scale'], 3)}; identified {cv.get('identified')}")


def report_md(series: str, out: dict) -> str:
    L = [f"# M0: {series}", "", f"Sheets: {', '.join(out['sheets']['value'])}. $0; no fitting of a placement.", "",
         "| key | value | source |", "|---|---|---|"]

    def row(k, v):
        L.append(f"| {k} | {v} | {out[k]['source']} |")

    o = out
    ls = o["line_spread_px"]
    steps = (o['unprinted_share'].get('face_step_ft') or {}).values()
    row("line_spread_px", f"**{_f(ls['value'], 3)} px** = {_f(ls.get('value_ft'))} ft at the median ft/px "
        f"(SIGMA_LINE_PX "
        f"= FACE_STEP_PX; per sheet {_f(min(steps, default=None))}-{_f(max(steps, default=None))} ft), "
        f"{ls.get('points')} side points")
    j = o["ink_jitter_sd_px"]
    row("ink_jitter_sd_px", f"{_f(j['value'], 3)} px (95% {_f(j['interval'][0], 3)}-{_f(j['interval'][1], 3)}), "
        f"{j['lines']} lines")
    for k in ("ink_noise_corr_len_ft", "ink_noise_corr_len_straight_ft"):
        c = o[k]
        iv = c.get("interval") or [None, None]
        row(k, f"{_f(c['value'])} ft = {_f(c.get('value_px'))} px (95% {_f(iv[0])}-{_f(iv[1])} ft)"
            + (f"; bootstrap dropped {c.get('bootstrap_dropped')} of {c.get('bootstrap_draws')}")
            + (f"; sd about the curve {_f(c.get('sd_px'), 3)} px" if c.get("sd_px") is not None else "")
            + (f"; white-noise sd by evidence {_f(c['noise_sd_px']['sd_px'], 4)} px (95% "
               f"{_f(c['noise_sd_px']['interval'][0], 4)}-{_f(c['noise_sd_px']['interval'][1], 4)}; interior "
               f"{c['noise_sd_px']['interior']}); length at noise sd "
               + ", ".join(f"{_f(x['noise_sd_px'], 4)}: {_f(x['value'])} ft" for x in c.get('sensitivity') or [])
               if c.get("noise_sd_px") else ""))
    row("line_width_px", f"{_f(o['line_width_px']['value'])} px")
    row("stretch_spread", f"**{_f(o['stretch_spread']['value'], 5)}** (rms of K over {o['stretch_spread']['nodes']} "
        f"nodes); per sheet " + ", ".join(f"{k} {_f(v, 5)}" for k, v in o['stretch_spread']['per_sheet'].items()))
    ds = o["direction_spread"]["value"] or {}
    row("direction_spread", f"**kappa {_f(ds.get('kappa'), 1)}** (axial part sd {_f(ds.get('sd_deg'), 2)} deg), "
        f"uniform share {_f(ds.get('uniform_share'), 3)}, {ds.get('n')} face points")
    cs = o["correction_spectrum"]["value"]
    na = cs.get("today_nonaffine") or {}
    row("correction_spectrum", f"nu {cs.get('nu')}, amp {_f(cs.get('amp_px'))} px, length {_f(cs.get('length_px'), 0)} "
        f"px ({_f(cs.get('length_ft'), 0)} ft); today's whole non-affine part: nu {na.get('nu')}, amp "
        f"{_f(na.get('amp_px'))} px, length {_f(na.get('length_px'), 0)} px")
    a = o["anchor_miss"]["value"] or {}
    b, s = a.get("block_number", {}), a.get("street_name", {})
    bo, sp = b.get("outside_ft") or {}, s.get("perpendicular_ft") or {}
    row("anchor_miss", f"block: {b.get('reads')} reads, {_f(b.get('share_inside'), 3)} inside, outside q50/q90/q99 "
        f"{_f(bo.get('q50'), 1)}/{_f(bo.get('q90'), 1)}/{_f(bo.get('q99'), 1)} ft; street: {s.get('reads')} reads, "
        f"q50/q90/q99 {_f(sp.get('q50'), 1)}/{_f(sp.get('q90'), 1)}/{_f(sp.get('q99'), 1)} ft; misread share block "
        f"{_f((b.get('misread') or {}).get('share_misread'), 3)}, street "
        f"{_f((s.get('misread') or {}).get('share_misread'), 3)}"
        f"; covariance (REML): " + _cov_text(a.get('covariance') or {})
        + "; READ_SPREADS: " + ", ".join(f"{k} spread {_f(v['spread_ft'], 2)} ft, misread {_f(v['misread'], 3)}"
                                          for k in ("block", "street")
                                          if (v := (a.get('read_spreads') or {}).get(k))))
    u = o["unprinted_share"]["value"] or {}
    cls = ", ".join(f"{k} {_f(v['share_unprinted'], 3)} of {v['segments']}" for k, v in
                    list((u.get("by_class") or {}).items())[:8])
    row("unprinted_share", f"all {_f((u.get('all') or {}).get('share_unprinted'), 3)} (mean posterior "
        f"{_f((u.get('all') or {}).get('mean_p_unprinted'), 3)}, temper {_f(u.get('temper'), 3)}); {cls}")
    row("start_error", "per sheet below (reference only)")
    row("reads_per_sheet", "per sheet below")
    g = o["grid_spacing_ft"]["value"]
    row("grid_spacing_ft", f"avenue {_f((g.get('avenue') or {}).get('median'), 1)} ft, block "
        f"{_f((g.get('block') or {}).get('median'), 1)} ft")
    row("blank_beyond_map_ft", "per sheet below")
    h = o["district_lines_along_streets_ft"]["value"] or {}
    modes = ", ".join(f"{m['ft']:.0f} ft ({m['px']} px, {m['points']} points)" for m in h.get("modes") or [])
    row("district_lines_along_streets_ft", f"histogram peaks {modes or '-'}; one-spread fit: share along "
        f"{_f(h.get('share_along'), 3)}, spread {_f(h.get('sigma_ft'))} ft")
    row("names_in_corridor_share", f"{_f(o['names_in_corridor_share']['value'], 3)} of "
        f"{o['names_in_corridor_share']['reads']} matched street reads")

    L += ["", "## Per sheet", "",
          "| sheet | block reads (matched) | street reads (matched) | rough err median/p90 ft | rough affine shift ft"
          " / rot deg / scales | rest p90 ft | off-map share | beyond max ft |", "|---|---|---|---|---|---|---|---|"]
    for sh in o["sheets"]["value"]:
        r = o["reads_per_sheet"]["value"][sh]
        st = o["start_error"]["value"].get(sh) or {}
        bb = (o["blank_beyond_map_ft"]["value"] or {}).get(sh) or {}
        af = st.get("affine") or {}
        L.append(f"| {sh} | {r['block_number']['count']} ({r['block_number']['matched']}) | "
                 f"{r['street_name']['count']} ({r['street_name']['matched']}) | "
                 f"{_f((st.get('error_ft') or {}).get('median'), 1)}/{_f((st.get('error_ft') or {}).get('p90'), 1)} | "
                 f"{[round(v, 1) for v in af.get('shift_ft') or []]} / {_f(af.get('rotation_deg'), 3)} / "
                 f"{[round(v, 4) for v in af.get('scale') or []]} | {_f((st.get('rest_ft') or {}).get('p90'), 1)} | "
                 f"{_f(bb.get('share_off_map'), 3)} | {_f(bb.get('max_ft'), 0)} |")
    L += ["", "Unmatched street texts per sheet (normalize_street limits stand, ruling R16):", ""]
    for sh in o["sheets"]["value"]:
        L.append(f"- {sh}: {', '.join(o['reads_per_sheet']['value'][sh]['unmatched_street_texts']) or '-'}")
    return "\n".join(L) + "\n"


def _font(size):
    return ImageFont.load_default(size=size)


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


INK, MUTED, GRID = (11, 11, 11), (82, 81, 78), (225, 224, 220)   # engineering: the dataviz text and grid tokens
SURFACE = (252, 252, 251)                                         # engineering: the dataviz chart surface


def _nice_ticks(lo: float, hi: float) -> np.ndarray:
    """round tick values over lo..hi: steps of 1, 2 or 5 times a power of ten, about five of them"""
    raw = (hi - lo) / 5
    mag = 10.0 ** np.floor(np.log10(raw))
    step = mag * min((1, 2, 5, 10), key=lambda m: abs(m * mag - raw))
    return np.round(np.arange(np.ceil(lo / step) * step, hi + step * 1e-9, step) / step) * step + 0.0  # no -0


def _symlog(x):
    """sign(x) log10(1 + |x|): an axis that shows a few ft and thousands of ft together"""
    return np.sign(x) * np.log10(1 + np.abs(x))


def _label(t: float) -> str:
    return f"{t:,.0f}" if abs(t) >= 10 or t == int(t) else f"{t:.2g}"


class _Panel:
    """one chart panel: data (x, y) to image px; x linear or symlog, y linear or log"""

    def __init__(self, draw, box, xr, yr, title, xlabel, ylabel, ylog=False, xsym=False):
        self.d, self.box, self.xr, self.yr, self.ylog, self.xsym = draw, box, xr, yr, ylog, xsym
        x0, y0, x1, y1 = box
        f = _font(20)
        draw.text((x0, y0 - 64), title, fill=INK, font=_font(24))
        draw.text(((x0 + x1) / 2, y1 + 34), xlabel, fill=MUTED, font=f, anchor="mt")
        draw.text((x0 - 70, y0 - 30), ylabel, fill=MUTED, font=f)
        if xsym:
            dec = 10.0 ** np.arange(0, 7)
            xt = np.r_[-dec[::-1], 0.0, dec]
            xt = xt[(xt >= xr[0]) & (xt <= xr[1])]
        else:
            xt = _nice_ticks(*xr)
        for t in xt:
            X = self.X(t)
            draw.line([(X, y0), (X, y1)], fill=GRID)
            draw.text((X, y1 + 8), _label(t), fill=MUTED, font=_font(16), anchor="mt")
        ticks = 10.0 ** np.arange(np.floor(np.log10(yr[0])), np.ceil(np.log10(yr[1])) + 1) if ylog else \
            _nice_ticks(*yr)
        for t in ticks:
            if yr[0] <= t <= yr[1]:
                Y = self.Y(t)
                draw.line([(x0, Y), (x1, Y)], fill=GRID)
                draw.text((x0 - 8, Y), _label(t) if ylog else f"{t:.2g}", fill=MUTED, font=_font(16), anchor="rm")
        draw.line([(x0, y1), (x1, y1)], fill=MUTED, width=1)

    def X(self, x):
        x0, _, x1, _ = self.box
        f = _symlog if self.xsym else (lambda v: v)
        return x0 + (f(x) - f(self.xr[0])) / (f(self.xr[1]) - f(self.xr[0])) * (x1 - x0)

    def Y(self, y):
        _, y0, _, y1 = self.box
        if self.ylog:
            y = np.log10(max(y, self.yr[0]))
            lo, hi = np.log10(self.yr[0]), np.log10(self.yr[1])
        else:
            lo, hi = self.yr
        return y1 - (y - lo) / (hi - lo) * (y1 - y0)


def _hist_panel(draw, box, v, title, xlabel, color, qs):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        draw.text(box[:2], f"{title}: no data", fill=INK, font=_font(24))
        return
    lo, hi = float(min(0.0, v.min())), float(max(v.max(), 1.0))
    edges_s = np.linspace(_symlog(lo), _symlog(hi), 81)              # equal widths on the symlog axis
    edges = np.sign(edges_s) * (10.0 ** np.abs(edges_s) - 1)
    cnt, _ = np.histogram(v, edges)
    p = _Panel(draw, box, (lo, hi), (0.8, max(10.0, cnt.max() * 1.5)), title, xlabel, "reads (log)", ylog=True,
               xsym=True)
    for k in range(len(cnt)):
        if cnt[k]:
            draw.rectangle([p.X(edges[k]) + 1, p.Y(cnt[k]), p.X(edges[k + 1]) - 1, p.Y(0.8)], fill=_hex(color))
    for i, (name, q) in enumerate(qs):
        x = float(np.quantile(v, q))
        draw.line([(p.X(x), box[1]), (p.X(x), box[3])], fill=INK, width=2)
        draw.text((p.X(x) + 4, box[1] + 4 + 22 * i), f"{name} {x:,.1f}", fill=INK, font=_font(16))
    draw.text((box[2], box[1] - 30), f"n {len(v)}", fill=MUTED, font=_font(16), anchor="ra")


def _pictures(series: str, out: dict, reads: pd.DataFrame, B: list[dict], rho_straight, rho_curve,
              ftpx: float) -> None:
    folder = m0_dir(series)
    qs = (("q50", 0.5), ("q90", 0.9), ("q99", 0.99))
    # 1. the anchor-miss shapes
    img = Image.new("RGB", (1800, 760), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((40, 20), f"{series}: how far each read lands from its target under today's placement", fill=INK,
           font=_font(28))
    if len(reads):
        blk = reads[(reads["kind"] == "block_number") & reads["matched"]]
        st = reads[(reads["kind"] == "street_name") & reads["matched"]]
        _hist_panel(d, (130, 170, 860, 660), blk["signed_ft"], "Block numbers: distance to the block's edge",
                    "ft, log scale both ways (negative: inside the block)", COLORS[0], qs)
        _hist_panel(d, (1030, 170, 1760, 660), st["dist_ft"], "Street names: distance to the named centre line",
                    "ft, log scale (perpendicular)", COLORS[1], qs)
    img.save(folder / "anchor_miss.png")

    # 2. residual correlation against separation
    img = Image.new("RGB", (1800, 760), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((40, 20), f"{series}: how errors correlate with distance", fill=INK, font=_font(28))
    cv = ((out["anchor_miss"]["value"] or {}).get("covariance")) or {}
    bn = cv.get("binned") or {}
    if bn.get("edges_ft"):
        e = np.array(bn["edges_ft"], float)
        c = np.array([np.nan if v is None else v for v in bn["cov_ft2"]], float)
        mid = (e[:-1] + e[1:]) / 2
        a2 = cv["amp_ft"] ** 2
        fin = c[np.isfinite(c)]
        ylo = min(0.0, float(np.percentile(fin, 5))) if len(fin) else 0.0
        yhi = max(1.3 * a2, float(np.percentile(fin, 95))) if len(fin) else 1.3 * a2
        p = _Panel(d, (130, 170, 860, 660), (0, float(e[-1])), (ylo, yhi),
                   "Read misses: covariance against separation", "separation (ft)", "covariance (sq ft)")
        d.line([(p.X(0), p.Y(0)), (p.X(e[-1]), p.Y(0))], fill=MUTED)
        r = np.linspace(0, e[-1], 200)
        model = a2 * matern(r, cv["nu"], cv["length_ft"])
        d.line([(p.X(x), p.Y(y)) for x, y in zip(r, model)], fill=_hex(COLORS[1]), width=3)
        for x, y in zip(mid, c):
            if np.isfinite(y) and ylo <= y <= yhi:
                d.ellipse([p.X(x) - 5, p.Y(y) - 5, p.X(x) + 5, p.Y(y) + 5], fill=_hex(COLORS[0]))
        li = cv.get("length_interval") or [None, None]
        txt = (f"fit (REML, nu {cv['nu']}): length {cv['length_ft']:.0f} ft"
               + (f" ({li[0]:.0f}-{li[1]:.0f})" if li[0] else " (not identified)") + f", amp {cv['amp_ft']:.1f} ft")
        d.rectangle([520, 200, 540, 216], fill=_hex(COLORS[1]))
        d.text((548, 198), "fitted model", fill=INK, font=_font(16))
        d.ellipse([524, 230, 536, 242], fill=_hex(COLORS[0]))
        d.text((548, 228), f"binned pairs ({measures.TILE_FT:.0f} ft bins)", fill=INK, font=_font(16))
        d.text((860, 130), txt, fill=INK, font=_font(18), anchor="ra")
    rs, rc = np.asarray(rho_straight, float), np.asarray(rho_curve, float)
    tau_s, tau_c = out["ink_noise_corr_len_straight_ft"]["value"], out["ink_noise_corr_len_ft"]["value"]
    if len(rs) > 1 and tau_s:
        n = min(len(rs), max(8, int(2.5 * tau_s / ftpx) + 2))
        lag_ft = np.arange(n) * ftpx
        lo = min(-0.1, float(np.nanmin(rs[:n])), float(np.nanmin(rc[:n])) if len(rc) else 0.0)
        p = _Panel(d, (1030, 170, 1760, 660), (0, float(lag_ft[-1])), (lo, 1.0),
                   "Ink noise along straight print: autocorrelation", "lag along the line (ft)", "rho")
        d.line([(p.X(0), p.Y(0)), (p.X(lag_ft[-1]), p.Y(0))], fill=MUTED)
        for i, (r, tau, name) in enumerate(((rs, tau_s, "about the straight line"),
                                            (rc, tau_c, "about the field's smooth curve"))):
            m = min(n, len(r))
            if m < 2 or not tau:
                continue
            col = _hex(COLORS[1 + i])
            d.line([(p.X(x), p.Y(y)) for x, y in zip(lag_ft[:m], r[:m]) if np.isfinite(y)], fill=col, width=3)
            d.line([(p.X(tau), 170), (p.X(tau), 660)], fill=col, width=2)
            d.rectangle([1420, 200 + 30 * i, 1440, 216 + 30 * i], fill=col)
            d.text((1448, 198 + 30 * i), f"{name}: {tau:.1f} ft", fill=INK, font=_font(16))
    img.save(folder / "correlation.png")

    # 3. the unprinted share by street class, drawn over the scan of p05 (or the first sheet)
    if not B:
        return
    b = next((x for x in B if _short(x["sheet"]) == PICTURE_SHEET), B[0])
    sheet = b["sheet"]
    page = measures.erased_page(series, sheet)
    today = measures.today(series, sheet)
    base = (255 - (255 - page.astype(np.float32)) * 0.45).astype(np.uint8)     # the scan, lightened
    img = Image.fromarray(base).convert("RGB")
    d = ImageDraw.Draw(img)
    segs = pd.read_csv(m0_dir(series) / "segments.csv", dtype={"seg_id": str})
    segs = segs[segs["sheet"] == _short(sheet)]
    unprinted = set(segs.loc[segs["unprinted"], "seg_id"])
    classes = list((out["unprinted_share"]["value"]["by_class"]).keys())
    color_of = {c: _hex(COLORS[i + 1]) for i, c in enumerate(classes[:len(COLORS) - 1])}
    px = today.to_page(b["pts"])
    seg_ids = np.asarray(b["seg_id"], dtype=object)[b["face_seg"]]
    cls = np.asarray(b["street_class"], dtype=object)[b["face_seg"]]
    for (x, y), sid, c in zip(px, seg_ids, cls):
        if not np.isfinite(x):
            continue
        if sid in unprinted:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=color_of.get(c or "(none)", _hex(COLORS[-1])))
        else:
            d.ellipse([x - 1.5, y - 1.5, x + 1.5, y + 1.5], fill=_hex(COLORS[0]))
    d.rectangle([20, 20, 1300, 70 + 40 * (len(color_of) + 1)], fill=SURFACE, outline=MUTED)
    d.text((40, 30), f"{_short(sheet)}: face points of today's street segments with no ink on any face (large, by "
                     f"class); small blue: printed", fill=INK, font=_font(26))
    by_sheet = segs.groupby("street_class")["unprinted"].agg(["mean", "size"])
    for i, c in enumerate(color_of):
        y = 80 + 40 * i
        d.rectangle([40, y, 70, y + 26], fill=color_of[c])
        r = by_sheet.loc[c] if c in by_sheet.index else None
        txt = f"{c}: {r['mean'] * 100:.1f}% of {int(r['size'])} segments on this sheet" if r is not None else \
            f"{c}: none on this sheet"
        d.text((84, y), txt, fill=INK, font=_font(24))
    img.save(folder / f"unprinted_{_short(sheet)}.png")
