"""The year's frame size from every sheet's side candidates (design spec sections 2 and 3).

The sheets of a year (series) share one frame size: a width W (between the left and right sides) and a height H
(between the top and bottom). Each sheet's side step scores every candidate of each side (`snap.side_candidates`: a
printed rule or the page edge, its score in logs). For an axis the sheet's pair options (i, j) are a candidate of
each of the two opposite sides with positive spacing d_ij (`snap.spacing`) and pair score q_ij = score_i + score_j.

Each year-axis follows ONE of `year_size`'s components k (a tight year or a loose one; spec section 2, ruling R2):
a latent k_w for the width and k_h for the height, with the components' measured weights pi_k as their prior. A sheet
either shares the year's frame on both axes or is an exception (a text, inset or coastal sheet):

    A_s^k(W) = log sum_ij exp(q_ij) f_k(d_ij - W)    (f_k component k's Gaussian; its survival for a censored pair)
    A'_s     = log sum_ij exp(q_ij) g_s(d_ij)        (g_s's density for every pair, censored or not: ruling R4)
    T_s^{k_w k_h}(W, H) = logaddexp(log(1 - e) + A_s^{k_w}(W) + B_s^{k_h}(H), log(e) + A'_s + B'_s)

and the year's log posterior over (k_w, k_h, W, H) is log pi_{k_w} + log pi_{k_h} + sum_s T_s on a (W, H) grid (flat
prior over the grid). B_s, B'_s are the same on the height pairs. A pair with a page-edge side is censored (the
printed frame runs to or past the page, so its size is at least d_ij). g_s is the measured free size of a frame on
sheet s's page (`free_width`, `free_height`: a Student-t on log(size / page side), so g(d) = t(log(d / P)) / d); e
is the measured `exception_share`. When an axis has no free predictive,
no exception is possible on it (A' = -inf).

A sheet's own choice (`own_choice`: the exception branch's pair, a lone sheet's, and every per-page decision with no
year) is per axis the best pair under q_ij + log g_s(d_ij), never each side's best alone: with the network's edge
allowed to be off a side alone can take a rule on the far side of the page (spec section 2, ruling R1). With no
shared size every pair, censored or not, is weighed by g's density at its spacing (ruling R4): there is no year's
size for a page-edge pair to bound, the cut a page-edge pair makes has that spacing (the per-page method takes the
page edge as the side's position), and a survival probability beside a density per px would favour page edges by
5-8 nats for units, not evidence. The exception branch's A'_s, B'_s use the same density, so the branch's evidence
and its choice agree. Only the year branch keeps the survival for a censored pair: there a page edge inside the
year's frame really is a lower bound on the size.

Each sheet's P(shares | data) integrates its two branches over the year as the other sheets see it: the posterior
from every sheet but s (the full log posterior less T_s, over (k_w, k_h, W, H)), against which (1 - e) A_s B_s is
integrated and e A'_s B'_s is not (it does not depend on the year). A sheet shares when that posterior is over one
half (the two hypotheses' maximum a posteriori) and takes the pair given the year; otherwise it is an exception and
takes its own choice. A sharing sheet takes, per axis, the pair maximising q_ij + log of the integral of its f_k (or
survival) term against that leave-one-out posterior times the sheet's own term on the other axis, summed over k (its
pair's posterior given that it shares; the own other-axis term is the coordinator's accepted reading); its sides
carry that pair's posterior among the axis' pairs as their certainty and its log score less the runner-up pair's as
their log odds (as `snap.snap_edge` reports a side's).

A sheet alone in its year has no other sheet to see the year: its leave-one-out posterior is no information at all
(the flat improper prior), under which every uncensored pair's integral of f is 1 and a censored pair's survival
integral has no finite value. So its P(shares) is the prior 1 - e and it takes its own choice (accepted by the
coordinator).

Computational, not measured: the grid runs from the least to the largest pair spacing of the year's sheets on each
axis, its step half the smallest sd of `year_size` (`step` overrides it; a test checks halving it changes no choice).
A pair whose spacing is not positive (two candidates crossing) has no frame between them and is not an option; a pair
with an impossible score (-inf) adds nothing to any sum and is left out. A sheet with no pair on an axis cannot share
and is an exception outside the year. A sharing sheet's pairs are scored exactly in order of an upper bound until the
rest cannot move the best, the runner-up or the certainty at float64 resolution (`_pair_given_year`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr

from sfzmaps.frame.border import Rect
from sfzmaps.frame.snap import Candidate, EdgeChoice, spacing
from sfzmaps.frame.spreads import BorderModel, Family, Predictive

AXES = {"width": ("left", "right", 1), "height": ("top", "bottom", 0)}  # axis: its two sides, its index in shape
SIDE_ORDER = ("top", "bottom", "left", "right")
_LOG_2PI_HALF = 0.5 * math.log(2 * math.pi)
_BLOCK = 1 << 20  # computational: elements per block of a pairs x grid sum (memory only; the sums are unchanged)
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
    """A sheet given its year: `shares` P(shares | data); `sides` each side's choice: given the year when the sheet
    shares (`shares` > 1/2), otherwise its own choice (`own_choice`: an exception, a lone sheet's or one outside the
    year)."""

    shares: float
    sides: dict[str, EdgeChoice]


@dataclass
class Year:
    """The year's frame: width `w` and height `h` (the mode of the (W, H) posterior on the grid, px), `w_sd`, `h_sd`
    the posterior sds; each sheet's `SheetYear` by sid. Without a year (no measured spread, or no sheet with pairs on
    both axes) the sizes are NaN and every sheet takes its own choice with `shares` 0."""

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


def _lse(x: np.ndarray, axis=None):
    """log sum exp over `axis` (all, as a float, with None), about the largest term: scipy's `logsumexp` without its
    general-case overhead (computational; -inf where every term is -inf)."""
    top = np.max(x, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(x - top), axis=axis, keepdims=True)) + top
    return float(out.reshape(())) if axis is None else np.squeeze(out, axis=axis)


def _lse_gauss(lw: np.ndarray, u: np.ndarray, v: np.ndarray, mean: float, sd: float, sign: float) -> np.ndarray:
    """out[t] = log sum_s exp(lw[s]) N(sign (u[s] - v[t]); mean, sd), exact in logs.

    With u' = u - sign mean: log N = -log(sd sqrt(2 pi)) - (u' - v)^2 / 2sd^2, expanded about each block's first v
    (computational: the products stay small, so no precision is lost) into a log-sum-exp of lines in v."""
    out = np.full(len(v), -np.inf)
    if len(u) == 0 or len(v) == 0:
        return out
    up = u - sign * mean
    inv = 1.0 / (sd * sd)
    blk = max(1, _BLOCK // len(u))
    for t0 in range(0, len(v), blk):
        vb = v[t0:t0 + blk]
        v0 = float(vb.min())
        ub, vc = up - v0, vb - v0
        e = np.multiply.outer(ub * inv, vc)
        e += (lw - 0.5 * ub * ub * inv)[:, None]
        top = e.max(axis=0)
        e -= top
        np.exp(e, out=e)
        out[t0:t0 + blk] = top + np.log(e.sum(axis=0)) - 0.5 * vc * vc * inv
    return out - math.log(sd) - _LOG_2PI_HALF


def _lse_gauss_sf(lw: np.ndarray, u: np.ndarray, v: np.ndarray, mean: float, sd: float, sign: float) -> np.ndarray:
    """out[t] = log sum_s exp(lw[s]) P(X > sign (u[s] - v[t])), X ~ N(mean, sd) (`log_ndtr`, exact in the tails)."""
    out = np.full(len(v), -np.inf)
    if len(u) == 0 or len(v) == 0:
        return out
    blk = max(1, _BLOCK // len(u))
    for t0 in range(0, len(v), blk):
        x = sign * np.subtract.outer(u, v[t0:t0 + blk])
        out[t0:t0 + blk] = _lse(lw[:, None] + log_ndtr((mean - x) / sd), axis=0)
    return out


def _share_terms(p: AxisPairs, grid: np.ndarray, fam: Family) -> np.ndarray:
    """A_s^k on the grid, one row per component k of `fam`: log sum_ij exp(q_ij) f_k(d_ij - W) (uncensored) +
    exp(q_ij) (1 - F_k(d_ij - W)) (censored)."""
    c = p.censored
    return np.stack([np.logaddexp(_lse_gauss(p.q[~c], p.d[~c], grid, m, s, 1.0),
                                  _lse_gauss_sf(p.q[c], p.d[c], grid, m, s, 1.0))
                     for m, s in zip(fam.means, fam.sds)])


def _free_log(p: AxisPairs, page: float, free: Predictive | None) -> np.ndarray | None:
    """Each pair's log g on a page side of `page` px, g's density for every pair, censored or not (ruling R4, module
    docstring); None with no free predictive."""
    if free is None:
        return None
    return free.logpdf(np.log(p.d / page)) - np.log(p.d)


def _free_term(p: AxisPairs, page: float, free: Predictive | None) -> float:
    """A'_s: log sum_ij exp(q_ij) g(d_ij); -inf with no free predictive (no exception on this axis) or no pair."""
    lg = _free_log(p, page, free)
    return -math.inf if lg is None or len(p.d) == 0 else _lse(p.q + lg)


def _pair_given_year(p: AxisPairs, grid: np.ndarray, m: np.ndarray, fam: Family) -> np.ndarray:
    """Each pair's posterior log score given that the sheet shares: q + log sum_k of the integral of its f_k (or
    survival) term against the weights exp(m[k]) on the grid, exact for every pair that can matter at float64
    resolution, -inf for the rest (computational).

    log f_k is at most its peak -log(sd_k sqrt(2 pi)) (a survival at most 0), so a pair's score is at most
    q + log sum_k exp(logsumexp(m[k]) + that peak). Pairs are scored exactly in order of that bound until the next
    bound is below both the runner-up's exact score and the best's less log(pairs / eps): then the best and the
    runner-up are exact, and all pairs left could add less than eps of the best to the scores' sum (the certainty)."""
    mass = np.array([_lse(mk) for mk in m])
    peak = np.array([-math.log(s) - _LOG_2PI_HALF for s in fam.sds])
    ub = p.q + np.where(p.censored, _lse(mass), _lse(mass + peak))
    order = np.argsort(-ub, kind="stable")
    margin = math.log(len(p.d)) - math.log(np.finfo(np.float64).eps)
    r = np.full(len(p.d), -np.inf)
    best = np.full(2, -np.inf)  # the two highest exact scores so far
    for k0 in range(0, len(order), _PAIR_BLOCK):
        idx = order[k0:k0 + _PAIR_BLOCK]
        c = p.censored[idx]
        dd = p.d[idx]
        val = np.empty((len(fam.sds), len(idx)))
        for k, (mu, s) in enumerate(zip(fam.means, fam.sds)):
            val[k, ~c] = _lse_gauss(m[k], grid, dd[~c], mu, s, -1.0)
            val[k, c] = _lse_gauss_sf(m[k], grid, dd[c], mu, s, -1.0)
        r[idx] = p.q[idx] + _lse(val, axis=0)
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


def _posterior(r: np.ndarray, k: int) -> tuple[float, float | None]:
    """The certainty (posterior) of option k among scores `r` and its log odds against the runner-up."""
    cert = float(np.exp(r[k] - _lse(r)))
    odds = float(r[k] - np.max(np.delete(r, k))) if len(r) > 1 else None
    return cert, odds


def _choose(sh: SheetSides, axis: str, r: np.ndarray) -> dict[str, EdgeChoice]:
    """The axis' two sides from the pair with the highest posterior score `r` (ties to the first)."""
    p = getattr(sh, axis)
    side_a, side_b, _ = AXES[axis]
    k = int(np.argmax(r))
    cert, odds = _posterior(r, k)
    return {side_a: _edge(sh.cands[side_a][p.a[k]], cert, odds), side_b: _edge(sh.cands[side_b][p.b[k]], cert, odds)}


def _sides(sh: SheetSides, rw: np.ndarray, rh: np.ndarray) -> dict[str, EdgeChoice]:
    ch = {**_choose(sh, "width", rw), **_choose(sh, "height", rh)}
    return {s: ch[s] for s in SIDE_ORDER}


def own_choice(sheet: SheetSides, model: BorderModel) -> dict[str, EdgeChoice]:
    """The sheet's own sides with no year (ruling R1): per axis the pair of opposite sides with positive spacing that
    maximises q_ij + log g(d_ij) (g's density for every pair, censored or not: ruling R4; with no free predictive on
    the axis, q_ij alone), its posterior among the axis' pairs the sides' certainty and its log odds against the
    runner-up pair. An axis with no pair at all (only possible when no page edge is offered) falls back to each side's best candidate alone (as
    `snap.snap_edge`); a side with no candidate is left out."""
    out = {}
    for axis, (side_a, side_b, dim) in AXES.items():
        p = getattr(sheet, axis)
        if len(p.d):
            lg = _free_log(p, sheet.shape[dim], getattr(model, f"free_{axis}"))
            out.update(_choose(sheet, axis, p.q if lg is None else p.q + lg))
            continue
        for s in (side_a, side_b):
            cs = sheet.cands.get(s) or []
            if cs:
                r = np.array([c.score for c in cs])
                k = int(np.argmax(r))
                out[s] = _edge(cs[k], *_posterior(r, k))
    return {s: out[s] for s in SIDE_ORDER if s in out}


def _marginal_sd(lp: np.ndarray, grid: np.ndarray) -> float:
    p = np.exp(lp - _lse(lp))
    mean = float(p @ grid)
    return float(math.sqrt(max(float(p @ (grid - mean) ** 2), 0.0)))


def infer_year(sheets: list[SheetSides], model: BorderModel, step: float | None = None) -> Year:
    """The year's (k_w, k_h, W, H) posterior from every sheet's pairs, and each sheet's P(shares) and sides given the
    year (module docstring). `step`: the grid step (px; computational, default half the smallest sd of
    `year_size`)."""
    fam, e = model.year_size, float(model.exception_share)
    in_year = [sh for sh in sheets if len(sh.width.d) and len(sh.height.d)]
    out = {sh.sid: SheetYear(0.0, own_choice(sh, model)) for sh in sheets}
    if fam is None or not in_year:
        return Year(math.nan, math.nan, math.nan, math.nan, out)
    step = min(fam.sds) / 2 if step is None else float(step)
    gw = _grid([sh.width.d for sh in in_year], step)
    gh = _grid([sh.height.d for sh in in_year], step)
    with np.errstate(divide="ignore"):
        log_share, log_exc = math.log1p(-e), math.log(e)
        log_pi = np.log(np.asarray(fam.weights, np.float64))
    terms = []  # per sheet: A_s^k (k x grid W), B_s^k (k x grid H), log e + A'_s + B'_s
    for sh in in_year:
        a = _share_terms(sh.width, gw, fam)
        b = _share_terms(sh.height, gh, fam)
        free = (_free_term(sh.width, sh.shape[AXES["width"][2]], model.free_width)
                + _free_term(sh.height, sh.shape[AXES["height"][2]], model.free_height))
        terms.append((a, b, log_exc + free))

    def term(a, b, x):  # T_s over (k_w, k_h, W, H)
        return np.logaddexp(log_share + a[:, None, :, None] + b[None, :, None, :], x)

    lp = np.broadcast_to(log_pi[:, None, None, None] + log_pi[None, :, None, None],
                         (len(log_pi), len(log_pi), len(gw), len(gh))).copy()
    for a, b, x in terms:
        lp += term(a, b, x)
    lwh = _lse(lp.reshape(-1, len(gw), len(gh)), axis=0)  # the (W, H) posterior, the components summed out
    i, j = np.unravel_index(int(np.argmax(lwh)), lwh.shape)
    w_sd = _marginal_sd(_lse(lwh, axis=1), gw)
    h_sd = _marginal_sd(_lse(lwh, axis=0), gh)

    for sh, (a, b, x) in zip(in_year, terms):
        if len(in_year) == 1:  # no other sheet sees the year: the prior, and the sheet's own choice
            out[sh.sid] = SheetYear(float(np.exp(log_share - np.logaddexp(log_share, log_exc))), out[sh.sid].sides)
            continue
        loo = lp - term(a, b, x)  # the year as the other sheets see it
        loo -= loo.max()
        ab = a[:, None, :, None] + b[None, :, None, :]
        s1 = log_share + _lse(ab + loo) - _lse(loo)
        shares = float(np.exp(s1 - np.logaddexp(s1, x)))
        if not shares > 0.5:
            out[sh.sid] = SheetYear(shares, out[sh.sid].sides)
            continue
        # weights on (k_w, W): the leave-one-out posterior x the own height term, summed over (k_h, H); likewise H
        mw = _lse(_lse(b[None, :, None, :] + loo, axis=3), axis=1)
        mh = _lse(_lse(a[:, None, :, None] + loo, axis=2), axis=0)
        rw = _pair_given_year(sh.width, gw, mw, fam)
        rh = _pair_given_year(sh.height, gh, mh, fam)
        out[sh.sid] = SheetYear(shares, _sides(sh, rw, rh))
    return Year(float(gw[i]), float(gh[j]), w_sd, h_sd, out)
