"""One frame size (W, H) per year (series): its posterior from every sheet's side candidates, and each sheet's sides.

A sheet's pairs on an axis: a candidate (`snap.Candidate`) of each opposite side with spacing d > 0 (`snap.spacing`),
score q = score_a + score_b (logs; + log X when either is a rule, as the pair's L_k takes the place of one rule's flat
position prior 1 / X), censored if either side is a page edge. With B the same on the height:
    A_s^k(W) = log sum exp(q) L_k(d; W)    L_k = f_k(d - W) ruled,  (f_k * h)(W - d) censored
  `year_sharing` "year" (one component per year axis):
    log p(k_w, k_h, W, H) = log pi_{k_w} + log pi_{k_h} + log g(W) + log g(H) + sum_s A_s^{k_w}(W) + B_s^{k_h}(H)
  "sheet" (each sheet's axis its own):
    log p(W, H) = log g(W) + log g(H) + sum_s log sum_k pi_k exp A_s^k(W) + log sum_k pi_k exp B_s^k(H)
  f_k, pi_k: `year_size` components, read in px about the year's size (a "log ratio" family's first-order form,
  `Family.px`: first at g's median, then at the posterior mode that gives); h: `overhang`, the px o = S - d > 0 a page
  edge cuts off the sheet's frame S, S - W ~ f_k; g = t(log(W / P)) / W, `free_width`/`free_height` on the year's
  median page side P (none: flat). All measured by `measure.fit_border_model`. No overhang: censored pairs drop out
  of A.
Axes are the year's: a scan lying on its side (`SheetSides.turned`, its way_up +-90 in inputs/page_kinds.csv)
measures the year's width with its top/bottom pairs and its height with its left/right pairs, its page sides (for
P and g) taken likewise (`page_axis`).
Pairs with d <= 0 or q = -inf are dropped. A sheet with pairs in both A and B is in the year: per axis it takes the
pair maximising q + log of its L_k integrated against the posterior without its own terms (a lone sheet's: the
prior).
Any other sheet takes `own_choice`. Sides report the pair's posterior among the axis' pairs as certainty and its log
score less the runner-up's as log odds.
Grid (computational; halving `step` moves no choice): see `_axis_cells` and `_conv_table`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, stdtr, stdtrit

from sfzmaps.frame.snap import Candidate, EdgeChoice, spacing
from sfzmaps.frame.spreads import BorderModel, Family, OverhangTable, Predictive
from sfzmaps.frame.spreads import log_gauss_mass as _log_gauss_mass

AXES = {"width": ("left", "right", 1), "height": ("top", "bottom", 0)}  # axis: (side a, side b, index in shape)
_ACROSS = {"width": "height", "height": "width"}
SIDE_ORDER = ("top", "bottom", "left", "right")
_LOG_2PI_HALF = 0.5 * math.log(2 * math.pi)
_EPS = float(np.finfo(np.float64).eps)
_Z_EPS = math.sqrt(-2.0 * math.log(_EPS))  # sds past which a Gaussian is below eps of its peak
_TINY_SUM = 1e-290  # typed: an exp-space sum below this is redone in logs (float64 ends near 1e-308)
_BLOCK = 1 << 20  # typed: elements per block of a pairs x grid sum (memory only)
_PAIR_BLOCK = 256  # typed: pairs scored exactly per round of `_pair_given_year` (speed only)
_BLOCK_REL = 1e-12  # typed: `_h_log_mass` sums a run of whole cells directly when the difference of cumulative sums
# could be off by more than this share of it


@dataclass
class AxisPairs:
    """An axis' pairs: `d` spacing (px), `q` score (logs), `censored` (a side is a page edge), `a`, `b` candidate
    indices on the left/top and right/bottom side."""

    d: np.ndarray
    q: np.ndarray
    censored: np.ndarray
    a: np.ndarray
    b: np.ndarray


def page_axis(axis: str, turned: bool) -> str:
    """The page axis measuring the year's `axis`: the other one on a scan lying on its side."""
    return _ACROSS[axis] if turned else axis


@dataclass
class SheetSides:
    """A sheet's side candidates (`snap.candidates_of`) and its pairs per page axis; `shape` the page's (h, w);
    `turned` the scan lies on its side, so its width pairs measure the year's height and its height pairs the year's
    width (`page_axis`)."""

    sid: tuple
    shape: tuple[int, int]
    cands: dict[str, list[Candidate]]
    width: AxisPairs
    height: AxisPairs
    turned: bool = False

    def on(self, axis: str) -> AxisPairs:
        """The pairs measuring the year's `axis`."""
        return getattr(self, page_axis(axis, self.turned))

    def page_side(self, axis: str) -> int:
        """The page's side (px) along the pairs measuring the year's `axis`."""
        return self.shape[AXES[page_axis(axis, self.turned)][2]]


@dataclass
class SheetYear:
    """A sheet's sides: given the year if `in_year`, else `own_choice`."""

    in_year: bool
    sides: dict[str, EdgeChoice]


@dataclass
class Year:
    """The year's frame: `w`, `h` the (W, H) posterior mode (px), `w_sd`, `h_sd` its sds; `sheets` each `SheetYear`
    by sid. `*_lower_only`: every pair on that axis is censored, so the size is a lower bound (the largest cut of the
    year's sheets) with sd NaN. No year (no `year_size`, or no sheet in it): sizes NaN, every sheet `own_choice`."""

    w: float
    h: float
    w_sd: float
    h_sd: float
    sheets: dict[tuple, SheetYear]
    w_lower_only: bool = False
    h_lower_only: bool = False


@dataclass
class _Cells:
    """An axis' contiguous grid cells: `pts` each cell's point (px), `edges` (cell c spans edges[c] to edges[c + 1]),
    `lmass` log prior mass per cell, `lattice` the slice of equal-width lattice cells."""

    pts: np.ndarray
    edges: np.ndarray
    lmass: np.ndarray
    lattice: slice

    @property
    def lo(self) -> np.ndarray:
        return self.edges[:-1]

    @property
    def hi(self) -> np.ndarray:
        return self.edges[1:]


def _pairs(ca: list[Candidate], cb: list[Candidate], side_a: str, extent: float) -> AxisPairs:
    """The axis' pairs; q = score_a + score_b + log `extent` when either is a rule: a rule's score carries the flat
    prior density 1 / extent of its position (`snap.side_candidates`), and the pair's own term (the year's L_k or the
    free size g) is a density in d that takes the place of one rule's."""
    a, b = np.meshgrid(np.arange(len(ca)), np.arange(len(cb)), indexing="ij")
    a, b = a.ravel(), b.ravel()
    d = np.array([spacing(ca[i], cb[j], side_a) for i, j in zip(a, b)], np.float64)
    ruled = np.array([ca[i].kind == "rule" or cb[j].kind == "rule" for i, j in zip(a, b)], bool)
    q = np.array([ca[i].score + cb[j].score for i, j in zip(a, b)], np.float64) + np.where(ruled, math.log(extent),
                                                                                         0.0)
    cens = np.array([ca[i].kind == "page edge" or cb[j].kind == "page edge" for i, j in zip(a, b)], bool)
    keep = (d > 0) & np.isfinite(q)
    return AxisPairs(d[keep], q[keep], cens[keep], a[keep], b[keep])


def sheet_sides(sid: tuple, shape: tuple[int, int], cands: dict[str, list[Candidate]],
                turned: bool = False) -> SheetSides:
    """The sheet's pairs on each page axis from its sides' candidates (positions in the fitted rectangle's frame);
    `turned`: the scan lies on its side (`SheetSides`)."""
    width = _pairs(cands["left"], cands["right"], "left", float(shape[1]))
    height = _pairs(cands["top"], cands["bottom"], "top", float(shape[0]))
    return SheetSides(sid, (int(shape[0]), int(shape[1])), cands, width, height, bool(turned))


def _lse(x: np.ndarray, axis=None):
    """log sum exp over `axis` (None: all, as a float); -inf where every term is. `scipy.special.logsumexp`, faster."""
    top = np.max(x, axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(x - top), axis=axis, keepdims=True)) + top
    return float(out.reshape(())) if axis is None else np.squeeze(out, axis=axis)


def _lse_gauss(lw: np.ndarray, u: np.ndarray, v: np.ndarray, mean: float, sd: float, sign: float) -> np.ndarray:
    """out[t] = log sum_s exp(lw[s]) N(sign (u[s] - v[t]); mean, sd).

    With u' = u - sign mean, -(u' - v)^2 / 2sd^2 is expanded about each block's least v into lines in v (one matrix
    product per block; small products, no precision lost)."""
    out = np.full(len(v), -np.inf)
    fin = np.isfinite(lw)
    if not fin.any() or len(v) == 0:
        return out
    lw, up = lw[fin], u[fin] - sign * mean
    inv = 1.0 / (sd * sd)
    blk = max(1, _BLOCK // len(up))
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


def _log_cell_mass(z: np.ndarray, df: float) -> np.ndarray:
    """log of a Student-t's (`df`) mass in each cell, `z` its edges (last axis; -inf allowed at the low end).
    Each mass comes from its edges' nearer tails, so no mass near 1 is subtracted from 1."""
    fin = np.isfinite(z)
    tail = np.zeros(z.shape)
    tail[fin] = stdtr(df, -np.abs(z[fin]))
    low = ~(z > 0)  # the edge's tail is its lower one (-inf: 0)
    ta, tb = tail[..., :-1], tail[..., 1:]
    la, lb = low[..., :-1], low[..., 1:]
    mass = np.where(la & lb, tb - ta, np.where(~la & ~lb, ta - tb, 1.0 - ta - tb))  # F(b)-F(a), S(a)-S(b), across
    with np.errstate(divide="ignore"):
        return np.log(np.maximum(mass, 0.0))


def _log_minus(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """log(e^x - e^y) for y <= x (-inf where they are equal)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = x + np.log(-np.expm1(y - x))
    return np.where(np.isneginf(x) | (y >= x), -np.inf, out)


def _h_log_mass(tab: OverhangTable, o: np.ndarray) -> np.ndarray:
    """log of h's mass between consecutive values of `o` (last axis, increasing): (..., n - 1). Nothing at o <= 0 or
    past the table's last edge.

    A span takes its share of its end cells (even in o in the first cell, in log o in the rest) plus the whole cells
    between, from the nearer cumulative sum in logs, or summed directly where that difference cannot resolve them."""
    e = np.asarray(tab.edges, np.float64)
    lm = np.asarray(tab.log_masses, np.float64)
    n = len(lm)
    le = np.full(n + 1, -np.inf)
    le[1:] = np.log(e[1:])
    lw = np.empty(n)  # each cell's width in o (first cell) or log o (the rest)
    lw[0], lw[1:] = e[1], le[2:] - le[1:-1]
    below = np.r_[-np.inf, np.logaddexp.accumulate(lm)]  # log mass of cells 0 .. k - 1, k = 0 .. n
    above = np.r_[np.logaddexp.accumulate(lm[::-1])[::-1], -np.inf]  # log mass of cells k .. n - 1

    oc = np.maximum(np.asarray(o, np.float64), 0.0)
    k = np.minimum(np.searchsorted(e, oc, side="right") - 1, n)  # each value's cell; n: past the last edge
    kc = np.minimum(k, n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pos = np.where(kc == 0, oc, np.log(np.where(oc > 0, oc, 1.0)))  # the value in its cell's variable
        start = np.where(kc == 0, 0.0, le[kc])
        end = np.where(kc == 0, e[1], le[kc + 1])
        frac_lo = np.where(k < n, (pos - start) / lw[kc], 1.0)  # the share of its cell below the value
        frac_hi = np.where(k < n, (end - pos) / lw[kc], 0.0)  # and above it
    ka, kb = k[..., :-1], k[..., 1:]
    pa, pb = pos[..., :-1], pos[..., 1:]
    with np.errstate(divide="ignore", invalid="ignore"):
        same = (ka == kb) & (ka < n)
        lm_a, lm_b = lm[np.minimum(ka, n - 1)], lm[np.minimum(kb, n - 1)]
        in_cell = lm_a + np.log((pb - pa) / lw[np.minimum(ka, n - 1)])
        part_a = np.where(ka < n, lm_a + np.log(frac_hi[..., :-1]), -np.inf)  # a's cell above a
        part_b = np.where(kb < n, lm_b + np.log(frac_lo[..., 1:]), -np.inf)  # b's cell below b
        i0, i1 = np.minimum(ka + 1, n), kb  # the whole cells between: i0 .. i1 - 1
        use_below = below[i1] <= above[i0]
        block = np.where(i1 > i0, np.where(use_below, _log_minus(below[i1], below[i0]),
                                            _log_minus(above[i0], above[i1])), -np.inf)
        near = np.where(use_below, below[i1], above[i0])
        redo = (i1 > i0) & ~(block - near > math.log(_EPS / _BLOCK_REL))
        for j in zip(*np.nonzero(redo)):
            block[j] = np.logaddexp.reduce(lm[i0[j]:i1[j]])
        out = np.logaddexp(np.logaddexp(part_a, block), part_b)
    out = np.where(same, in_cell, out)
    return np.where((ka >= n) | (oc[..., 1:] <= 0), -np.inf, out)


def _h_log_scale(tab: OverhangTable) -> float:
    """h's finest cell width in log o."""
    le = np.log(np.asarray(tab.edges[1:], np.float64))
    return float(np.diff(le).min()) if len(le) > 1 else math.inf


@dataclass
class _Conv:
    """log (f_k * h)(x), x = W - d, per `year_size` component k: nodes `logl[k]` at `x0[k] + step[k] * i`, linear in
    the log between them; `peak[k]` the largest node; -inf past `cap[k]`. Raises outside the nodes."""

    x0: list[float]
    step: list[float]
    logl: list[np.ndarray]
    peak: np.ndarray
    cap: list[float]

    def __call__(self, k: int, x: np.ndarray) -> np.ndarray:
        g = self.logl[k]
        x = np.asarray(x, np.float64)
        past = x > self.cap[k]
        u = np.where(past, 0.0, (x - self.x0[k]) / self.step[k])
        if u.size and (u.min() < -1e-9 or u.max() > len(g) - 1 + 1e-9):
            raise ValueError("_Conv: x outside the tabulated range")
        i = np.clip(np.floor(u).astype(np.int64), 0, len(g) - 2)
        f = u - i
        return np.where(past, -np.inf, g[i] * (1 - f) + g[i + 1] * f)


def _conv_table(fam: Family, tab: OverhangTable, x_lo: float, x_hi: float, fine: float = 1.0) -> _Conv:
    """`_Conv` of the overhang `tab` with each component of `fam` over x in [x_lo, x_hi]; `fine` divides every step.

        (f_k * h)(x) = sum over cells [a, b] of o:  h's mass in [a, b] * f_k's mean density over [a - x, b - x]
    Nodes every sd_k / 8 in x. Cells of o (typed): [0, o_lo], o_lo = max(h's first edge past 0, sd_k / 1024), then
    1/32 wide in log o up to x_max + mean_k + z_eps sd_k (h's mass beyond is below eps of every term). Past
    cap = h's last edge - mean_k + z_eps sd_k, f_k meets none of h's mass: -inf."""
    x0s, steps, tabs, caps = [], [], [], []
    for m, sd in zip(fam.means, fam.sds):
        step = sd / 8 / fine
        cap = tab.edges[-1] - m + sd * _Z_EPS
        caps.append(cap)
        n = max(2, math.ceil((min(x_hi, max(cap, x_lo)) - x_lo) / step) + 1)
        x = x_lo + step * np.arange(n, dtype=np.float64)
        o_lo = max(math.exp(max(math.log(tab.edges[1]), -700.0)), sd / 1024)
        o_top = max(float(x[-1]) + m + sd * _Z_EPS, 2 * o_lo)
        dlog = 1.0 / 32 / fine
        nlog = max(1, math.ceil(math.log(o_top / o_lo) / dlog))
        edges = np.r_[0.0, o_lo * np.exp(dlog * np.arange(nlog + 1))]
        lmass = _h_log_mass(tab, edges)
        keep = np.isfinite(lmass)
        a, b, lmass = edges[:-1][keep], edges[1:][keep], lmass[keep]
        lw = np.log(b - a)
        out = np.empty(n)
        blk = max(1, _BLOCK // max(1, len(a)))
        for t0 in range(0, n, blk):
            xb = x[t0:t0 + blk, None]
            lg = _log_gauss_mass((a[None, :] - xb - m) / sd, (b[None, :] - xb - m) / sd)
            out[t0:t0 + blk] = _lse(lmass[None, :] + lg - lw[None, :], axis=1)
        x0s.append(float(x_lo))
        steps.append(step)
        tabs.append(out)
    return _Conv(x0s, steps, tabs, np.array([float(t.max()) for t in tabs]), caps)


def _year_conv(fam: Family, hp: OverhangTable | None, cells: _Cells, sheets: list[AxisPairs],
               fine: float = 1.0) -> _Conv | None:
    """The axis' `_Conv` over every x = W - d of its cells and the year's censored pairs; None with no overhang or no
    censored pair."""
    ds = [p.d[p.censored] for p in sheets if p.censored.any()]
    if hp is None or not ds:
        return None
    dc = np.concatenate(ds)
    return _conv_table(fam, hp, float(cells.pts.min() - dc.max()), float(cells.pts.max() - dc.min()), fine)


def _pred_args(p: Predictive) -> tuple[float, float, float]:
    return float(p.mean[0]), math.sqrt(p.cov[0][0]), float(p.df)


def _axis_terms(p: AxisPairs, cells: _Cells, fam: Family, conv: _Conv | None) -> np.ndarray:
    """A_s^k at the cells' points, one row per component k: ruled pairs by f_k, censored ones by `conv` (none
    without it)."""
    c = p.censored
    rows = []
    for k, (m, s) in enumerate(zip(fam.means, fam.sds)):
        ruled = _lse_gauss(p.q[~c], p.d[~c], cells.pts, m, s, 1.0)
        if conv is not None and c.any():
            lc = conv(k, cells.pts[None, :] - p.d[c][:, None])
            ruled = np.logaddexp(ruled, _lse(p.q[c][:, None] + lc, axis=0))
        rows.append(ruled)
    return np.stack(rows)


def _free_log(p: AxisPairs, page: float, free: Predictive | None) -> np.ndarray | None:
    """Each pair's log g density on a page side of `page` px, censored or not; None with no free predictive."""
    if free is None:
        return None
    return free.logpdf(np.log(p.d / page)) - np.log(p.d)


def _gmass(cells: _Cells, page: float, free: Predictive) -> np.ndarray:
    """log of g's mass in each cell on a page side of `page` px."""
    mu, sc, df = _pred_args(free)
    e = cells.edges
    z = np.full(len(e), -np.inf)
    z[e > 0] = (np.log(e[e > 0] / page) - mu) / sc
    return _log_cell_mass(z, df)


def _pair_given_year(p: AxisPairs, cells: _Cells, m: np.ndarray, fam: Family, conv: _Conv | None) -> np.ndarray:
    """Each pair's log score given the year, q + log sum_k sum_cells exp(m[k]) L_k; -inf for pairs that cannot matter
    at float64 resolution.

    Pairs are scored in order of the bound q + log sum_k exp(lse(m[k]) + max L_k) until the next bound is below the
    runner-up's score and below the best's less log(pairs / eps): the best two are then exact and the rest add under
    eps to the certainty."""
    mass = np.array([_lse(mk) for mk in m])
    peak = np.array([-math.log(s) - _LOG_2PI_HALF for s in fam.sds])
    cens_ub = _lse(mass + conv.peak) if conv is not None else -math.inf
    ub = p.q + np.where(p.censored, cens_ub, _lse(mass + peak))
    order = np.argsort(-ub, kind="stable")
    margin = math.log(len(p.d)) - math.log(_EPS)
    r = np.full(len(p.d), -np.inf)
    best = np.full(2, -np.inf)  # the two highest exact scores so far
    for k0 in range(0, len(order), _PAIR_BLOCK):
        idx = order[k0:k0 + _PAIR_BLOCK]
        c = p.censored[idx]
        dd = p.d[idx]
        val = np.full(len(idx), -np.inf)
        if (~c).any():
            val[~c] = _lse(np.stack([_lse_gauss(m[k], cells.pts, dd[~c], mu, s, -1.0)
                                     for k, (mu, s) in enumerate(zip(fam.means, fam.sds))]), axis=0)
        if conv is not None and c.any():
            x = cells.pts[None, :] - dd[c][:, None]
            val[c] = _lse(np.stack([_lse(m[k][None, :] + conv(k, x), axis=1) for k in range(len(fam.sds))]),
                          axis=0)
        r[idx] = p.q[idx] + val
        best = np.sort(np.r_[best, r[idx]])[::-1][:2]
        nxt = k0 + _PAIR_BLOCK
        if nxt >= len(order) or ub[order[nxt]] < min(best[1], best[0] - margin):
            break
    return r


def _axis_cells(ds: list[np.ndarray], fam: Family, free: Predictive | None, hp: OverhangTable | None, page: float,
                step: float, pad: float) -> _Cells:
    """The axis' grid cells, with g's mass on the median page side `page` as the log prior mass.

    reach = max_k |mean_k| + z_eps sd_k (past it every f_k is below eps of its peak). Cells:
      [0, lattice): one tail cell holding the prior's mass beneath;
      lattice: multiples of `step` from min(d) - reach - `pad` to max(d) + reach + `pad`, clipped to g's eps tails;
      above: even in log W up to g's upper eps tail, log width step / min sd_k * min(g's log scale, h's finest cell).
    No free predictive: the unclipped lattice alone, flat prior."""
    lo_d = min(float(d.min()) for d in ds)
    hi_d = max(float(d.max()) for d in ds)
    reach = max(abs(m) + s * _Z_EPS for m, s in zip(fam.means, fam.sds))
    lo, hi = lo_d - reach - pad, hi_d + reach + pad
    if free is None:
        k0, k1 = math.ceil(max(lo, step) / step), math.floor(hi / step)
        pts = step * np.arange(k0, max(k0, k1) + 1, dtype=np.float64)
        return _Cells(pts, np.r_[pts - step / 2, pts[-1] + step / 2], np.zeros(len(pts)), slice(0, len(pts)))
    mu, sc, df = _pred_args(free)
    zt = -float(stdtrit(df, _EPS))  # g's tails beyond mu +- zt sc hold under eps each
    g_lo, g_hi = page * math.exp(mu - zt * sc), page * math.exp(mu + zt * sc)
    k0 = math.ceil(max(lo, g_lo) / step)
    k1 = max(k0, math.floor(min(hi, g_hi) / step))
    lat = step * np.arange(k0, k1 + 1, dtype=np.float64)
    edges = [np.array([0.0]), np.r_[lat - step / 2, lat[-1] + step / 2]]
    pts = [np.array([lat[0]]), lat]
    top = float(lat[-1] + step / 2)
    if top < g_hi:
        dlog = min([sc] + ([_h_log_scale(hp)] if hp is not None else [])) * step / min(fam.sds)
        n = math.ceil(math.log(g_hi / top) / dlog)
        up = top * np.exp(dlog * np.arange(n + 1))
        edges.append(up[1:])
        pts.append(np.sqrt(up[:-1] * up[1:]))
    cells = _Cells(np.concatenate(pts), np.concatenate(edges), np.empty(0), slice(1, 1 + len(lat)))
    cells.lmass = _gmass(cells, page, free)
    return cells


def _edge(c: Candidate, certainty: float, log_odds: float | None) -> EdgeChoice:
    return EdgeChoice(c.kind, c.inner, c.line, certainty, log_odds, c.offset, c.coverage)


def _posterior(r: np.ndarray, k: int) -> tuple[float, float | None]:
    """Option k's posterior among log scores `r` and its log odds against the runner-up (None if alone)."""
    cert = float(np.exp(r[k] - _lse(r)))
    odds = float(r[k] - np.max(np.delete(r, k))) if len(r) > 1 else None
    return cert, odds


def _choose(sh: SheetSides, axis: str, r: np.ndarray) -> dict[str, EdgeChoice]:
    """The page axis' two sides from the pair with the highest score `r` (ties to the first)."""
    p = getattr(sh, axis)
    side_a, side_b, _ = AXES[axis]
    k = int(np.argmax(r))
    cert, odds = _posterior(r, k)
    return {side_a: _edge(sh.cands[side_a][p.a[k]], cert, odds), side_b: _edge(sh.cands[side_b][p.b[k]], cert, odds)}


def _sides(sh: SheetSides, rw: np.ndarray, rh: np.ndarray) -> dict[str, EdgeChoice]:
    """The sheet's sides from scores `rw`, `rh` of the pairs measuring the year's width and height."""
    t = sh.turned
    ch = {**_choose(sh, page_axis("width", t), rw), **_choose(sh, page_axis("height", t), rh)}
    return {s: ch[s] for s in SIDE_ORDER}


def own_choice(sheet: SheetSides, model: BorderModel) -> dict[str, EdgeChoice]:
    """The sheet's sides with no year: per page axis the pair maximising q + log g_s(d), censored or not (q alone with
    no free predictive), never each side's best alone; g the free size of the year axis it measures (`page_axis`).

    An axis with no pair takes its two page edges at certainty 1, or is left out if a side has no page edge."""
    out = {}
    for axis, (side_a, side_b, dim) in AXES.items():
        p = getattr(sheet, axis)
        if len(p.d):
            lg = _free_log(p, sheet.shape[dim], getattr(model, f"free_{page_axis(axis, sheet.turned)}"))
            out.update(_choose(sheet, axis, p.q if lg is None else p.q + lg))
            continue
        edges = {s: next((c for c in sheet.cands.get(s) or [] if c.kind == "page edge"), None)
                 for s in (side_a, side_b)}
        if all(c is not None for c in edges.values()):
            out.update({s: _edge(c, 1.0, None) for s, c in edges.items()})
    return {s: out[s] for s in SIDE_ORDER if s in out}


def _mode_sd(lwh: np.ndarray, cw: _Cells, ch: _Cells) -> tuple[float, float, float, float]:
    """(w, h, w_sd, h_sd) of the (W, H) log posterior `lwh` (log mass per cell pair): the mode at the points of the
    cell pair with the highest density per px^2, the sds over cell midpoints. Raises if the mode is in a lower tail
    cell, which has no position."""
    dens = lwh - np.log(np.diff(cw.edges))[:, None] - np.log(np.diff(ch.edges))[None, :]
    i, j = np.unravel_index(int(np.argmax(dens)), dens.shape)
    for k, cells, axis in ((i, cw, "width"), (j, ch, "height")):
        if cells.lattice.start > 0 and k < cells.lattice.start:
            raise ValueError(f"infer_year: the {axis} posterior's mode is below the lattice (its tail cell)")
    mid_w, mid_h = (cw.lo + cw.hi) / 2, (ch.lo + ch.hi) / 2
    return (float(cw.pts[i]), float(ch.pts[j]), _marginal_sd(_lse(lwh, axis=1), mid_w),
            _marginal_sd(_lse(lwh, axis=0), mid_h))


def _marginal_sd(lp: np.ndarray, grid: np.ndarray) -> float:
    p = np.exp(lp - _lse(lp))
    mean = float(p @ grid)
    return float(math.sqrt(max(float(p @ (grid - mean) ** 2), 0.0)))


def _cut(sides: dict[str, EdgeChoice], axis: str) -> float:
    """The spacing of the page `axis`' chosen sides."""
    a, b, _ = AXES[axis]
    return float(sides[b].position - sides[a].position)


def _held(p: AxisPairs, hp: OverhangTable | None) -> bool:
    """True if a pair enters A: a ruled pair, or a censored one with an overhang."""
    return bool((~p.censored).any() or (hp is not None and p.censored.any()))


def _sum_terms(base: np.ndarray, terms: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray | None]:
    """(finite sum, count of -inf terms per cell or None if none): `base` plus every term, kept apart so a
    leave-one-out never computes -inf - -inf."""
    fin = np.array(base, np.float64, copy=True)
    n_inf = None
    for t in terms:
        out_t = np.isneginf(t)
        if out_t.any():
            if n_inf is None:
                n_inf = np.zeros(fin.shape, np.int32)
            n_inf += out_t
            t = np.where(out_t, 0.0, t)
        fin += t
    if np.isnan(fin).any():
        raise ValueError("infer_year: a NaN term in the year's log posterior")
    return fin, n_inf


def _without(fin: np.ndarray, n_inf: np.ndarray | None, t: np.ndarray) -> np.ndarray:
    """The sum `_sum_terms` kept, less term `t`."""
    if n_inf is None:
        return fin - t
    out_t = np.isneginf(t)
    return np.where(n_inf - out_t > 0, -np.inf, fin - np.where(out_t, 0.0, t))


def _with_inf(fin: np.ndarray, n_inf: np.ndarray | None) -> np.ndarray:
    return fin if n_inf is None else np.where(n_inf > 0, -np.inf, fin)


def _axis_fam(fam: Family, size: float) -> Family:
    """The year's size family as px offsets about a frame of `size` px (`Family.px`); a "px" family as it is."""
    return fam if fam.scale == "px" else fam.px(size)


def _first_size(model: BorderModel, axis: str, sheets: list[SheetSides]) -> float:
    """The frame size (px) a "log ratio" family is first read at: the median page side times g's median."""
    page = float(np.median([sh.page_side(axis) for sh in sheets]))
    free = getattr(model, f"free_{axis}")
    return page * math.exp(float(free.mean[0])) if free is not None else page


def infer_year(sheets: list[SheetSides], model: BorderModel, step: float | None = None, pad: float = 0.0,
               conv_fine: float = 1.0) -> Year:
    """The year's frame and each sheet's sides (module docstring).

    `step`: lattice step, px (default min sd_k / 2 per axis); `pad`: px added to the lattice range; `conv_fine`:
    divides `_Conv`'s steps. All three only refine the computation. A "log ratio" `year_size` is read as px offsets
    about a frame size per axis (`_axis_fam`): first g's median (`_first_size`), then the posterior mode that gives."""
    fam, hp = model.year_size, model.overhang
    in_year = [sh for sh in sheets if _held(sh.width, hp) and _held(sh.height, hp)]
    out = {sh.sid: SheetYear(False, own_choice(sh, model)) for sh in sheets}
    if fam is None or not in_year:
        return Year(math.nan, math.nan, math.nan, math.nan, out)
    if fam.scale == "px":
        return _infer(in_year, sheets, model, {a: fam for a in AXES}, step, pad, conv_fine, out)
    first = _infer(in_year, sheets, model, {a: _axis_fam(fam, _first_size(model, a, sheets)) for a in AXES}, step,
                   pad, conv_fine, dict(out))
    size = {"width": first.w, "height": first.h}
    return _infer(in_year, sheets, model, {a: _axis_fam(fam, size[a]) for a in AXES}, step, pad, conv_fine, out)


def _infer(in_year: list[SheetSides], sheets: list[SheetSides], model: BorderModel, fams: dict[str, Family],
           step: float | None, pad: float, conv_fine: float, out: dict) -> Year:
    """`infer_year` with the year's size family in px per axis (`fams`)."""
    hp = model.overhang
    fw, fh = fams["width"], fams["height"]
    cw = _axis_cells([sh.on("width").d for sh in in_year], fw, model.free_width, hp,
                     float(np.median([sh.page_side("width") for sh in sheets])),
                     min(fw.sds) / 2 if step is None else float(step), pad)
    ch = _axis_cells([sh.on("height").d for sh in in_year], fh, model.free_height, hp,
                     float(np.median([sh.page_side("height") for sh in sheets])),
                     min(fh.sds) / 2 if step is None else float(step), pad)
    with np.errstate(divide="ignore"):
        log_pi = np.log(np.asarray(fw.weights, np.float64))
    K = len(log_pi)
    vw = _year_conv(fw, hp, cw, [sh.on("width") for sh in in_year], conv_fine)
    vh = _year_conv(fh, hp, ch, [sh.on("height") for sh in in_year], conv_fine)
    terms = [(_axis_terms(sh.on("width"), cw, fw, vw), _axis_terms(sh.on("height"), ch, fh, vh))
             for sh in in_year]

    if model.year_sharing == "sheet":
        # each sheet's axis draws its own component: T_s = log sum_k pi_k A_s^k(W) + log sum_k pi_k B_s^k(H)
        own = [(_lse(log_pi[:, None] + a, axis=0), _lse(log_pi[:, None] + b, axis=0)) for a, b in terms]
        fw_sum, nw = _sum_terms(cw.lmass, [a for a, _ in own])
        fh_sum, nh = _sum_terms(ch.lmass, [b for _, b in own])
        lw_, lh_ = _with_inf(fw_sum, nw), _with_inf(fh_sum, nh)
        if not (np.isfinite(lw_).any() and np.isfinite(lh_).any()):
            raise ValueError("infer_year: no frame size fits every sheet of the year")
        w, h, w_sd, h_sd = _mode_sd(lw_[:, None] + lh_[None, :], cw, ch)
        for sh, (a, b) in zip(in_year, own):
            mw, mh = _without(fw_sum, nw, a), _without(fh_sum, nh, b)
            if not (np.isfinite(mw).any() and np.isfinite(mh).any()):
                raise ValueError(f"infer_year: the other sheets leave sheet {sh.sid} no possible year")
            rw = _pair_given_year(sh.on("width"), cw, log_pi[:, None] + mw[None, :], fw, vw)
            rh = _pair_given_year(sh.on("height"), ch, log_pi[:, None] + mh[None, :], fh, vh)
            out[sh.sid] = SheetYear(True, _sides(sh, rw, rh))
        return _lower(in_year, out, w, h, w_sd, h_sd)

    # one component per year axis: log p(k_w, k_h, W, H) = log pi_kw + log pi_kh + g + sum_s A_s^kw(W) + B_s^kh(H)
    combos = [(kw, kh) for kw in range(K) for kh in range(K)]

    def term(a, b, kw, kh):  # T_s over (W, H)
        return a[kw][:, None] + b[kh][None, :]

    fin = np.empty((K, K, len(cw.pts), len(ch.pts)))
    n_inf = None
    for kw, kh in combos:
        f, n = _sum_terms(log_pi[kw] + log_pi[kh] + cw.lmass[:, None] + ch.lmass[None, :],
                          [term(a, b, kw, kh) for a, b in terms])
        fin[kw, kh] = f
        if n is not None:
            if n_inf is None:
                n_inf = np.zeros(fin.shape, np.int32)
            n_inf[kw, kh] = n
    lp = _with_inf(fin, n_inf)
    lwh = lp[0, 0].copy()
    for kw, kh in combos[1:]:
        np.logaddexp(lwh, lp[kw, kh], out=lwh)
    if not np.isfinite(lwh).any():
        raise ValueError("infer_year: no frame size fits every sheet of the year")
    w, h, w_sd, h_sd = _mode_sd(lwh, cw, ch)

    for sh, (a, b) in zip(in_year, terms):
        loo = {c: _without(fin[c], None if n_inf is None else n_inf[c], term(a, b, *c)) for c in combos}
        top = max(float(v.max()) for v in loo.values())
        if not np.isfinite(top):
            raise ValueError(f"infer_year: the other sheets leave sheet {sh.sid} no possible year")
        ex = {c: np.exp(v - top) for c, v in loo.items()}
        a0, b0 = float(a.max()), float(b.max())
        with np.errstate(invalid="ignore"):
            ea = np.exp(a - a0) if np.isfinite(a0) else np.zeros_like(a)
            eb = np.exp(b - b0) if np.isfinite(b0) else np.zeros_like(b)
        # weights on (k_w, W): leave-one-out posterior x own height term, summed over (k_h, H); likewise on (k_h, H)
        with np.errstate(divide="ignore"):
            mw = np.log(np.stack([sum(ex[(kw, kh)] @ eb[kh] for kh in range(K)) for kw in range(K)]))
            mh = np.log(np.stack([sum(ea[kw] @ ex[(kw, kh)] for kw in range(K)) for kh in range(K)]))
        rw = _pair_given_year(sh.on("width"), cw, mw, fw, vw)
        rh = _pair_given_year(sh.on("height"), ch, mh, fh, vh)
        out[sh.sid] = SheetYear(True, _sides(sh, rw, rh))
    return _lower(in_year, out, w, h, w_sd, h_sd)


def _lower(in_year: list[SheetSides], out: dict, w: float, h: float, w_sd: float, h_sd: float) -> Year:
    """The `Year`, an axis whose every pair is censored reported as a lower bound (the largest cut)."""
    lower = {}
    for axis in AXES:
        if all(sh.on(axis).censored.all() for sh in in_year):
            lower[axis] = max(_cut(out[sh.sid].sides, page_axis(axis, sh.turned)) for sh in in_year)
    if "width" in lower:
        w, w_sd = lower["width"], math.nan
    if "height" in lower:
        h, h_sd = lower["height"], math.nan
    return Year(w, h, w_sd, h_sd, out, "width" in lower, "height" in lower)
