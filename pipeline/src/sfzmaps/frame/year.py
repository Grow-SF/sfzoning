"""The year's frame size from every sheet's side candidates (design spec sections 2 and 3).

The sheets of a year (series) share one frame size: a width W (between the left and right sides) and a height H
(between the top and bottom). Each sheet's side step scores every candidate of each side (`snap.side_candidates`: a
printed rule or the page edge, its score in logs). For an axis the sheet's pair options (i, j) are a candidate of
each of the two opposite sides, with spacing d_ij (`snap.spacing`) and pair score q_ij = score_i + score_j.

A sheet either shares the year's frame on both axes or is an exception (a text, inset or coastal sheet):

    A_s(W) = log sum_ij exp(q_ij) f(d_ij - W)       (f(.) replaced by its survival 1 - F(.) for a censored pair)
    A'_s   = log sum_ij exp(q_ij) g_s(d_ij)          (g_s likewise replaced by its survival for a censored pair)
    T_s(W, H) = logaddexp(log(1 - e) + A_s(W) + B_s(H), log(e) + A'_s + B'_s)

and the year's log posterior is sum_s T_s on a (W, H) grid (flat prior over the grid). B_s, B'_s are the same on the
height pairs. f is `year_size` (the measured sheet-to-sheet spread of a year's frame size about the year's, px); a
pair with a page-edge side is censored (the printed frame runs to or past the page, so its size is at least d_ij);
g_s is the measured free size of a frame on sheet s's page (`free_width`, `free_height`: a Student-t on
log(size / page side), so g(d) = t(log(d / P)) / d, a censored pair its survival at log(d / P)); e is the measured
`exception_share`. When an axis has no free predictive, no exception is possible on it (A' = -inf).

Each sheet's P(shares | data) integrates its two branches over the year as the other sheets see it: the posterior
from every sheet but s (sum_s' T_s' less T_s, on the same grid), against which (1 - e) A_s B_s is integrated and
e A'_s B'_s is not (it does not depend on the year). A sheet shares when that posterior is over one half (the two
hypotheses' maximum a posteriori; it then takes the pair given the year) and is otherwise an exception that keeps its
per-page choice. A sharing sheet takes, per axis, the pair maximising q_ij + log of the integral of its f (or
survival) term against that same leave-one-out posterior times the sheet's own term on the other axis (its pair's
posterior given that it shares); its sides carry that pair's posterior among the axis' pairs as their certainty and
its log score less the runner-up pair's as their log odds (as `snap.snap_edge` reports a side's).

A sheet alone in its year has no other sheet to see the year: its leave-one-out posterior is no information at all
(the flat improper prior), under which every uncensored pair's integral of f is 1 and a censored pair's survival
integral has no finite value. So its P(shares) is the prior 1 - e and its pairs are weighed by their scores alone:
its own per-page choice.

Computational, not measured: the grid runs from the least to the largest pair spacing of the year's sheets on each
axis, its step half the smallest sd of `year_size` (`step` overrides it; a test checks halving it changes no choice).
A pair whose spacing is not positive (two candidates crossing) has no frame between them and is not an option; a pair
with an impossible score (-inf) adds nothing to any sum and is left out. A sheet with no pair on an axis cannot share
and is an exception outside the year. The sums are exact to float64 resolution with two shortcuts that change no
result there: a narrower component of `year_size` is summed only where it is above eps of a wider one (`_reach`),
and a sharing sheet's pairs are scored exactly in order of an upper bound until the rest cannot move the best, the
runner-up or the certainty (`_pair_given_year`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp

from sfzmaps.frame.border import Rect
from sfzmaps.frame.snap import Candidate, EdgeChoice, spacing
from sfzmaps.frame.spreads import BorderModel, Family, Predictive

AXES = {"width": ("left", "right", 1), "height": ("top", "bottom", 0)}  # axis: its two sides, its index in shape
_LOG_2PI_HALF = 0.5 * math.log(2 * math.pi)
_BLOCK = 1 << 20  # computational: elements per block of a pairs x grid sum (memory only; the sums are unchanged)
_WINDOW_BLOCK = 64  # computational: grid points (or pairs) per block of a windowed sum (speed only; sums unchanged)
_PAIR_BLOCK = 256  # computational: pairs scored exactly per round of `_pair_given_year` (speed only)


@dataclass
class AxisPairs:
    """An axis' pair options: `d` spacing (px), `q` pair score (logs), `censored` either side a page edge, `a`, `b`
    the two candidates' indices in their sides' lists (left/top, right/bottom)."""

    d: np.ndarray
    q: np.ndarray
    censored: np.ndarray
    a: np.ndarray
    b: np.ndarray


@dataclass
class SheetSides:
    """A sheet's side candidates (`snap.candidates_of`) and its pair options per axis; `shape` the page's (h, w)."""

    sid: tuple
    shape: tuple[int, int]
    cands: dict[str, list[Candidate]]
    width: AxisPairs
    height: AxisPairs


@dataclass
class SheetYear:
    """A sheet given its year: `shares` P(shares | data); `sides` each side's choice given the year, or None (an
    exception: the sheet keeps its per-page choice)."""

    shares: float
    sides: dict[str, EdgeChoice] | None


@dataclass
class Year:
    """The year's frame: width `w` and height `h` (the posterior mode on the grid, px), `w_sd`, `h_sd` the posterior
    sds; each sheet's `SheetYear` by sid. Without a year (no measured spread, or no sheet with pairs on both axes)
    the sizes are NaN and every sheet is an exception."""

    w: float
    h: float
    w_sd: float
    h_sd: float
    sheets: dict[tuple, SheetYear]


def _pairs(ca: list[Candidate], cb: list[Candidate], side_a: str, rect: Rect | None) -> AxisPairs:
    a, b = np.meshgrid(np.arange(len(ca)), np.arange(len(cb)), indexing="ij")
    a, b = a.ravel(), b.ravel()
    d = np.array([spacing(ca[i], cb[j], side_a, rect) for i, j in zip(a, b)], np.float64)
    q = np.array([ca[i].score + cb[j].score for i, j in zip(a, b)], np.float64)
    cens = np.array([ca[i].kind == "page edge" or cb[j].kind == "page edge" for i, j in zip(a, b)], bool)
    keep = (d > 0) & np.isfinite(q)
    return AxisPairs(d[keep], q[keep], cens[keep], a[keep], b[keep])


def sheet_sides(sid: tuple, shape: tuple[int, int], cands: dict[str, list[Candidate]], rect: Rect | None) -> SheetSides:
    """The sheet's pair options on each axis from its sides' candidates (positions in `rect`'s frame)."""
    width = _pairs(cands["left"], cands["right"], "left", rect)
    height = _pairs(cands["top"], cands["bottom"], "top", rect)
    return SheetSides(sid, (int(shape[0]), int(shape[1])), cands, width, height)


def _lse(x: np.ndarray, axis: int | None = None):
    """log sum exp over `axis` (all, as a float, with None), about the largest term: scipy's `logsumexp` without its
    general-case overhead (computational; -inf where every term is -inf)."""
    top = np.max(x, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(x - top), axis=axis, keepdims=True)) + top
    return float(out.reshape(())) if axis is None else np.squeeze(out, axis=axis)


def _reach(fam: Family) -> list[tuple[float, float]]:
    """Per component k, the interval of x outside which its term w_k N_k(x) is below float64 resolution (a factor
    eps) of some wider component's term at the same x, so dropping it there leaves every sum it is in unchanged at
    float64 resolution (computational). For each wider component j, log(w_k N_k / w_j N_j)(x) >= log eps is a
    concave quadratic in x, true on an interval; k's reach is their intersection ((-inf, inf) for the widest, an
    empty interval (lo > hi) where k is below resolution everywhere)."""
    lim = math.log(np.finfo(np.float64).eps)
    out = []
    for wk, mk, sk in zip(fam.weights, fam.means, fam.sds):
        lo, hi = -math.inf, math.inf
        for wj, mj, sj in zip(fam.weights, fam.means, fam.sds):
            if not sj > sk:
                continue
            a = -0.5 / (sk * sk) + 0.5 / (sj * sj)
            b = mk / (sk * sk) - mj / (sj * sj)
            c = (math.log(wk * sj / (wj * sk)) - 0.5 * mk * mk / (sk * sk) + 0.5 * mj * mj / (sj * sj)) - lim
            disc = b * b - 4 * a * c
            if disc < 0:
                lo, hi = math.inf, -math.inf
                break
            r1, r2 = sorted(((-b + math.sqrt(disc)) / (2 * a), (-b - math.sqrt(disc)) / (2 * a)))
            lo, hi = max(lo, r1), min(hi, r2)
        out.append((lo, hi))
    return out


def _lse_density(lw: np.ndarray, u: np.ndarray, v: np.ndarray, fam: Family, sign: float) -> np.ndarray:
    """out[t] = log sum_s exp(lw[s]) f(sign (u[s] - v[t])), f the Gaussian mixture `fam` (in logs, exact to float64
    resolution).

    Per component, with u' = u - sign mean: log N(u' - v) = -log(sd sqrt(2 pi)) - u'^2 / 2sd^2 + u' v / sd^2
    - v^2 / 2sd^2, so the sum over s is a log-sum-exp of lines in v (one multiply-add per element). A component's
    terms are summed only over the u within its reach (`_reach`) of each block of v (u and v sorted; a block's slice
    of u may hold a few terms beyond the reach, which are summed exactly)."""
    out = np.full(len(v), -np.inf)
    if len(u) == 0 or len(v) == 0:
        return out
    ou, ov = np.argsort(u, kind="stable"), np.argsort(v, kind="stable")
    u, lw, vs = u[ou], lw[ou], v[ov]
    res = np.full(len(v), -np.inf)
    for (w, m, s), (lo, hi) in zip(zip(fam.weights, fam.means, fam.sds), _reach(fam)):
        if lo > hi:
            continue
        left, right = (lo, hi) if sign > 0 else (-hi, -lo)  # u - v in [left, right] keeps x in the reach
        up = u - sign * m
        inv = 1.0 / (s * s)
        comp = np.full(len(vs), -np.inf)
        wide = math.isinf(left) and math.isinf(right)
        blk = max(1, _BLOCK // len(u)) if wide else _WINDOW_BLOCK
        for t0 in range(0, len(vs), blk):
            vb = vs[t0:t0 + blk]
            i0 = int(np.searchsorted(u, vb[0] + left, "left")) if not math.isinf(left) else 0
            i1 = int(np.searchsorted(u, vb[-1] + right, "right")) if not math.isinf(right) else len(u)
            if i1 <= i0:
                continue
            # about the block's first v (computational: keeps the products small, so no precision is lost)
            ub, vc = up[i0:i1] - vb[0], vb - vb[0]
            e = np.multiply.outer(ub * inv, vc)
            e += (lw[i0:i1] - 0.5 * ub * ub * inv)[:, None]
            top = e.max(axis=0)
            e -= top
            np.exp(e, out=e)
            comp[t0:t0 + blk] = top + np.log(e.sum(axis=0)) - 0.5 * vc * vc * inv
        comp += math.log(w) - math.log(s) - _LOG_2PI_HALF
        res = np.logaddexp(res, comp)
    out[ov] = res
    return out


def _lse_survival(lw: np.ndarray, u: np.ndarray, v: np.ndarray, fam: Family, sign: float) -> np.ndarray:
    """out[t] = log sum_s exp(lw[s]) (1 - F(sign (u[s] - v[t]))), F the mixture `fam`'s distribution function."""
    out = np.full(len(v), -np.inf)
    if len(u) == 0 or len(v) == 0:
        return out
    blk = max(1, _BLOCK // len(u))
    for t0 in range(0, len(v), blk):
        x = sign * np.subtract.outer(u, v[t0:t0 + blk])
        out[t0:t0 + blk] = _lse(lw[:, None] + fam.logsf(x), axis=0)
    return out


def _share_term(p: AxisPairs, grid: np.ndarray, fam: Family) -> np.ndarray:
    """A_s on the grid: log sum_ij exp(q_ij) f(d_ij - W) (uncensored) + exp(q_ij) (1 - F(d_ij - W)) (censored)."""
    c = p.censored
    return np.logaddexp(_lse_density(p.q[~c], p.d[~c], grid, fam, 1.0),
                        _lse_survival(p.q[c], p.d[c], grid, fam, 1.0))


def _free_term(p: AxisPairs, page: float, free: Predictive | None) -> float:
    """A'_s: log sum_ij exp(q_ij) g(d_ij), g the free size on a page side of `page` px (a censored pair: its
    survival); -inf with no free predictive (no exception on this axis)."""
    if free is None or len(p.d) == 0:
        return -math.inf
    x = np.log(p.d / page)
    lg = np.where(p.censored, free.logsf(x), free.logpdf(x) - np.log(p.d))
    return float(logsumexp(p.q + lg))


def _pair_given_year(p: AxisPairs, grid: np.ndarray, m: np.ndarray, fam: Family) -> np.ndarray:
    """Each pair's posterior log score given that the sheet shares: q + the log integral of its f (or survival) term
    against the weights exp(m) on the grid, exact for every pair that can matter at float64 resolution, -inf for
    the rest (computational).

    log f is at most the sum of the components' peaks (survival at most 1), so a pair's score is at most
    q + logsumexp(m) + that bound. Pairs are scored exactly in order of that bound until the next bound is below
    both the runner-up's exact score and the best's less log(pairs / eps): then the best and the runner-up are exact,
    and all pairs left could add less than eps of the best to the scores' sum (the certainty)."""
    peak = float(logsumexp([math.log(w) - math.log(s) - _LOG_2PI_HALF for w, s in zip(fam.weights, fam.sds)]))
    ub = p.q + float(logsumexp(m)) + np.where(p.censored, 0.0, peak)
    order = np.argsort(-ub, kind="stable")
    margin = math.log(len(p.d)) - math.log(np.finfo(np.float64).eps)
    r = np.full(len(p.d), -np.inf)
    best = np.full(2, -np.inf)  # the two highest exact scores so far
    for k0 in range(0, len(order), _PAIR_BLOCK):
        idx = order[k0:k0 + _PAIR_BLOCK]
        c = p.censored[idx]
        val = np.empty(len(idx))
        val[~c] = _lse_density(m, grid, p.d[idx][~c], fam, -1.0)
        val[c] = _lse_survival(m, grid, p.d[idx][c], fam, -1.0)
        r[idx] = p.q[idx] + val
        best = np.sort(np.r_[best, r[idx]])[::-1][:2]
        nxt = k0 + _PAIR_BLOCK
        if nxt >= len(order) or ub[order[nxt]] < min(best[1], best[0] - margin):
            break
    return r


def _grid(ds: list[np.ndarray], step: float) -> np.ndarray:
    lo = min(float(d.min()) for d in ds)
    hi = max(float(d.max()) for d in ds)
    n = int(math.ceil((hi - lo) / step)) + 1 if hi > lo else 1
    return np.linspace(lo, hi, n)


def _edge(c: Candidate, certainty: float, log_odds: float | None) -> EdgeChoice:
    return EdgeChoice(c.kind, c.inner, c.line, certainty, log_odds, c.offset, c.coverage)


def _choose(sh: SheetSides, axis: str, r: np.ndarray) -> dict[str, EdgeChoice]:
    """The axis' two sides from the pair with the highest posterior score `r` (ties to the first)."""
    p = getattr(sh, axis)
    side_a, side_b, _ = AXES[axis]
    k = int(np.argmax(r))
    cert = float(np.exp(r[k] - logsumexp(r)))
    odds = float(r[k] - np.max(np.delete(r, k))) if len(r) > 1 else None
    return {side_a: _edge(sh.cands[side_a][p.a[k]], cert, odds), side_b: _edge(sh.cands[side_b][p.b[k]], cert, odds)}


def _sides(sh: SheetSides, rw: np.ndarray, rh: np.ndarray) -> dict[str, EdgeChoice]:
    ch = {**_choose(sh, "width", rw), **_choose(sh, "height", rh)}
    return {s: ch[s] for s in ("top", "bottom", "left", "right")}


def _marginal_sd(lp: np.ndarray, grid: np.ndarray) -> float:
    p = np.exp(lp - _lse(lp))
    mean = float(p @ grid)
    return float(math.sqrt(max(float(p @ (grid - mean) ** 2), 0.0)))


def infer_year(sheets: list[SheetSides], model: BorderModel, step: float | None = None) -> Year:
    """The year's (W, H) posterior from every sheet's pairs, and each sheet's P(shares) and sides given the year
    (module docstring). `step`: the grid step (px; computational, default half the smallest sd of `year_size`)."""
    fam, e = model.year_size, float(model.exception_share)
    in_year = [sh for sh in sheets if len(sh.width.d) and len(sh.height.d)]
    out = {sh.sid: SheetYear(0.0, None) for sh in sheets}
    if fam is None or not in_year:
        return Year(math.nan, math.nan, math.nan, math.nan, out)
    step = min(fam.sds) / 2 if step is None else float(step)
    gw = _grid([sh.width.d for sh in in_year], step)
    gh = _grid([sh.height.d for sh in in_year], step)
    with np.errstate(divide="ignore"):
        log_share, log_exc = math.log1p(-e), math.log(e)
    terms = []  # per sheet: A_s (grid W), B_s (grid H), log e + A'_s + B'_s
    for sh in in_year:
        a = _share_term(sh.width, gw, fam)
        b = _share_term(sh.height, gh, fam)
        free = (_free_term(sh.width, sh.shape[AXES["width"][2]], model.free_width)
                + _free_term(sh.height, sh.shape[AXES["height"][2]], model.free_height))
        terms.append((a, b, log_exc + free))

    def term(a, b, x):
        return np.logaddexp(log_share + a[:, None] + b[None, :], x)

    lp = np.zeros((len(gw), len(gh)))
    for a, b, x in terms:
        lp += term(a, b, x)
    i, j = np.unravel_index(int(np.argmax(lp)), lp.shape)
    w_sd = _marginal_sd(_lse(lp, axis=1), gw)
    h_sd = _marginal_sd(_lse(lp, axis=0), gh)

    for sh, (a, b, x) in zip(in_year, terms):
        if len(in_year) == 1:  # no other sheet sees the year: the prior, and the pairs by their scores alone
            shares = float(np.exp(log_share - np.logaddexp(log_share, log_exc)))
            out[sh.sid] = SheetYear(shares, _sides(sh, sh.width.q, sh.height.q) if shares > 0.5 else None)
            continue
        loo = lp - term(a, b, x)  # the year as the other sheets see it
        loo -= loo.max()
        s1 = log_share + _lse(a[:, None] + b[None, :] + loo) - _lse(loo)
        shares = float(np.exp(s1 - np.logaddexp(s1, x)))
        if not shares > 0.5:
            out[sh.sid] = SheetYear(shares, None)
            continue
        mw = _lse(b[None, :] + loo, axis=1)  # weight on W: the leave-one-out posterior x the own height term
        mh = _lse(a[:, None] + loo, axis=0)
        rw = _pair_given_year(sh.width, gw, mw, fam)
        rh = _pair_given_year(sh.height, gh, mh, fam)
        out[sh.sid] = SheetYear(shares, _sides(sh, rw, rh))
    return Year(float(gw[i]), float(gh[j]), w_sd, h_sd, out)
