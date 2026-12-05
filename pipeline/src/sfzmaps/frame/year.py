"""The year's frame size from every sheet's side candidates (design spec sections 2 and 3).

The sheets of a year (series) share one frame size: a width W (between the left and right sides) and a height H
(between the top and bottom). Each sheet's side step scores every candidate of each side (`snap.side_candidates`: a
printed rule or the page edge, its score in logs). For an axis the sheet's pair options (i, j) are a candidate of
each of the two opposite sides with positive spacing d_ij (`snap.spacing`) and pair score q_ij = score_i + score_j.

Each year-axis follows ONE of `year_size`'s components k (a tight year or a loose one; spec section 2, ruling R2):
a latent k_w for the width and k_h for the height, with the components' measured weights pi_k as their prior. A sheet
either shares the year's frame on both axes or is an exception (a text, inset or coastal sheet):

    A_s^k(W) = log sum_ij exp(q_ij) L_k(d_ij | W)     L_k = f_k(d - W) for a ruled pair, (f_k * h)(W - d) censored
    A'_s     = log sum_ij exp(q_ij) L'(d_ij)         L' = g_s(d) for a ruled pair, (g_s * h)(d) for a censored one
    T_s^{k_w k_h}(W, H) = logaddexp(log(1 - e) + A_s^{k_w}(W) + B_s^{k_h}(H), log(e) + A'_s + B'_s)

and the year's log posterior over (k_w, k_h, W, H) is log pi_{k_w} + log pi_{k_h} + log p(W) + log p(H) + sum_s T_s.
B_s, B'_s are the same on the height pairs. f_k is component k's Gaussian of `year_size` (the sheet-to-sheet spread
of a year's frame size, px); e is the measured `exception_share`; g_s is the measured free size of a frame on sheet
s's page (`free_width`, `free_height`: a Student-t on log(size / page side), so g(d) = t(log(d / P)) / d). When an axis
has no free predictive, no exception is possible on it (A' = -inf).

A pair with a page-edge side is censored: the page edge cuts off part of the frame. The sheet's own frame is
S = W + eps, eps from the year's component f_k as for a ruled pair (the sheet-to-sheet spread), and its spacing d is S
less the overhang o = S - d > 0 the page edge cuts off; h is the measured overhang (`overhang`: the predictive of log
o on the training labels: a Student-t, `Predictive`, as ruling C fitted it on the positive values, a mixture of normals
on log o, `Family` on "log px", or its distribution on fixed cells of o, `OverhangTable`, the form in which
`measure.overhang_posterior` gives the posterior predictive under this same model; `_h_log_mass` takes any). So a
censored pair's term is the convolution (f_k * h)(W - d) = integral over o > 0 of h(o) f_k(o - (W - d)): a cropped
sheet may be wider than its year exactly as a ruled one may (no spacing is ruled out; ruling D, 2026-12-04, replacing
ruling C's "d >= W is impossible", which assumed every cropped sheet's frame is exactly the year's). Without a year a
censored pair's frame is a free size S cut by an overhang, (g_s * h)(d) = integral over S > d of g_s(S) h(S - d).
With no measured overhang a censored pair carries no share evidence (-inf) and the exception branch weighs it by g's
density at d. h is not truncated at o < W: the mass it puts on o >= W (a spacing
d <= 0, which no pair has) is left in, not renormalised away (reviewed and kept; at the measured overhang about 1.1%
at W = 6216 px, 1.4% at 4807, 5.9% at 1000).

The year's size has a proper prior (ruling R6): per axis the free size g on the series' median page side for that
axis, p(W) = t(log(W / P_median)) / W: a year's frame is a frame like any other before its sheets are seen. (With no
free predictive on an axis its prior is flat over the lattice.)

Units (rulings R4, R5, C, D). Every likelihood above is a density per px of the observed spacing d, in both
branches. h's density per px, t(log o) / o, is integrable but blows up as o -> 0, so it is never taken at a point:
in g_s * h each grid cell takes h's mass over the cell's span of o (`_h_log_mass`: distribution differences in log
o, from the nearer tails) over the cell's width, its mean density there; f_k * h is bounded (by f_k's peak) and smooth
on f_k's scale, so like f_k it is taken at the cell's point (`_Conv`: tabulated per component in W - d, each term h's
mass over a cell of o times f_k's mean density there); g is taken as its mass over the cell (the prior and the free size
in g_s * h). A sheet's own choice of
cut (`own_choice`: an exception's, a lone sheet's, and every per-page decision with no year) weighs every pair,
censored or not, by g's density at its spacing (ruling R4: with no year there is no overhang to charge, the cut a
page-edge pair makes has that spacing). The own choice is per axis the best pair under q_ij + log g_s(d_ij), never
each side's best alone: with the network's edge allowed to be off a side alone can take a rule on the far side of the
page (spec section 2, ruling R1).

Each sheet's P(shares | data) integrates its two branches over the year as the other sheets see it: the posterior
from every sheet but s (the full log posterior less T_s, over (k_w, k_h, W, H)), against which (1 - e) A_s B_s is
integrated and e A'_s B'_s is not (it does not depend on the year). A sheet shares when that posterior is over one
half (the two hypotheses' maximum a posteriori) and takes the pair given the year; otherwise it is an exception and
takes its own choice. A sharing sheet takes, per axis, the pair maximising q_ij + log of the integral of its L_k term
against that leave-one-out posterior times the sheet's own term on the other axis, summed over k (its pair's
posterior given that it shares; the own other-axis term is the coordinator's accepted reading); its sides carry that
pair's posterior among the axis' pairs as their certainty and its log score less the runner-up pair's as their log
odds (as `snap.snap_edge` reports a side's). A sheet alone in its year has no other sheet to see the year (its
leave-one-out posterior is the prior alone): its P(shares) is the prior 1 - e and it takes its own choice (accepted by
the coordinator).

The year's `w`, `h` are the mode of the (W, H) posterior's density per px over every cell (`_mode_sd`: on the
lattice, or in the log-even cells above it at that cell's resolution; a mode in the lower tail cell is raised), with
its sds. On an axis where every pair of every sheet in the year is censored the data bound the size from below only:
`Year` flags it (`w_lower_only`, `h_lower_only`) and reports the largest cut of the sheets that share (else of the
year's sheets' own choices) as that bound, with no sd.

Computational, not measured (tests check the step, the range and the sums):
- The grid's cells: the lattice of multiples of `step` (default half the smallest sd of `year_size`) from the least
  pair spacing of the year's sheets less f's reach to the largest plus f's reach (the largest |mean_k| +
  sd_k sqrt(-2 log eps): beyond it every component's density is below eps of its peak, so a ruled pair's term is
  constant there); above it, cells even in log W up to where g's tail is below eps, their log width step / min sd_k
  times the smaller of g's and h's log scales (a mixture h's: its smallest component sd; a table's: its cells' log
  width, `_h_log_scale`; half of it at the default step: the lattice's rule on the log scale, where f_k * h and g
  vary there); below it one tail cell with the prior's mass beneath, where every sheet's share term is negligible and
  so its term constant. The lower end is clipped where g's tail is below
  eps. Halving `step` refines every cell: on the tests' years it moves no choice and P(shares) by under 1e-6 (a
  test; the cell masses converge, as a density taken at a point would not). Padding the lattice range (`pad`, a test)
  moves nothing.
- The leave-one-out sums are taken about the leave-one-out maximum in exp space, as matrix products; a cell below
  float64's range there (under e^-745 of the maximum) is dropped, and a sum that comes out under 1e-290 is redone in
  logs, so every dropped cell is below eps of the sum. A leave-one-out weight on the size below float64's range drops
  out of the pair integrals the same way.
- `_Conv`'s table of log (f_k * h): per component a lattice in x = W - d at a step of sd_k / 8 over every x the
  year's censored pairs meet (linear interpolation of the log between nodes), each node a sum over cells of o even in
  log o, 1/32 wide (h's 1/o factor moves 3% across one), from where h's lower tail holds under eps or sd_k / 1024,
  whichever is larger (one cell from 0 beneath, where f_k is flat to z / 1024 of its sd) up to where f_k is below eps
  of its peak for every tabulated x (h's mass beyond is dropped: below eps of every term). A table h has no mass at
  any o past its last edge (its mass beyond is beyond every page), so past that edge plus f_k's reach the table is
  -inf: f_k is below eps of its peak at every o that holds mass. Each cell's term is h's mass there times f_k's mean
  density over it (normal distribution differences in logs, `log_ndtr`): exact where either is flat across the
  cell. The table converges as its steps are halved
  (a test, against a plain integral too).
- A sharing sheet's pairs are scored exactly in order of an upper bound until the rest cannot move the best, the
  runner-up or the certainty at float64 resolution (`_pair_given_year`).
- A pair whose spacing is not positive (two candidates crossing) has no frame between them and is not an option; a
  pair with an impossible score (-inf) adds nothing to any sum and is left out. A sheet with no pair on an axis cannot
  share and is an exception outside the year.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri, stdtr, stdtrit

from sfzmaps.frame.border import Rect
from sfzmaps.frame.snap import Candidate, EdgeChoice, spacing
from sfzmaps.frame.spreads import BorderModel, Family, OverhangTable, Predictive

AXES = {"width": ("left", "right", 1), "height": ("top", "bottom", 0)}  # axis: its two sides, its index in shape
SIDE_ORDER = ("top", "bottom", "left", "right")
_LOG_2PI_HALF = 0.5 * math.log(2 * math.pi)
_EPS = float(np.finfo(np.float64).eps)
_Z_EPS = math.sqrt(-2.0 * math.log(_EPS))  # a Gaussian's density below eps of its peak past it
_TINY_SUM = 1e-290  # computational: an exp-space sum this small is redone in logs (float64's range ends near 1e-308)
_BLOCK = 1 << 20  # computational: elements per block of a pairs x grid sum (memory only; the sums are unchanged)
_PAIR_BLOCK = 256  # computational: pairs scored exactly per round of `_pair_given_year` (speed only)
_BLOCK_REL = 1e-12  # computational: a table's run of whole cells is summed directly where a difference of its
# cumulative sums could be off by more than this share of it (eps times the sum over the run)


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
    """The year's frame: width `w` and height `h` (the mode of the (W, H) posterior, px; `_mode_sd`), `w_sd`,
    `h_sd` the posterior sds; on an axis flagged `*_lower_only` (every pair censored) the size is a lower bound with
    sd NaN (module docstring). Each sheet's `SheetYear` by sid. Without a year (no measured spread, or no sheet with
    pairs on both axes) the sizes are NaN and every sheet takes its own choice with `shares` 0."""

    w: float
    h: float
    w_sd: float
    h_sd: float
    sheets: dict[tuple, SheetYear]
    w_lower_only: bool = False
    h_lower_only: bool = False


@dataclass
class _Cells:
    """An axis' grid cells, contiguous: `pts` each cell's point (px), `edges` the cells' edges (one more than the
    cells: cell c spans edges[c] to edges[c + 1]), `lmass` each cell's log prior mass, `lattice` the slice of the
    lattice cells (equal widths)."""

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
    """out[t] = log sum_s exp(lw[s]) N(sign (u[s] - v[t]); mean, sd), exact in logs (terms with lw -inf add nothing).

    With u' = u - sign mean: log N = -log(sd sqrt(2 pi)) - (u' - v)^2 / 2sd^2, expanded about each block's least v
    (computational: the products stay small, so no precision is lost) into a log-sum-exp of lines in v."""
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
    """log of a Student-t's (`df`) mass over each cell, from its value `z` at the cells' edges (last axis; -inf
    allowed at the low end): one nearer tail per edge (`stdtr` at -|z|), each cell's mass from its two edges' tails,
    so no mass near 1 is subtracted from 1 (computational)."""
    fin = np.isfinite(z)
    tail = np.zeros(z.shape)
    tail[fin] = stdtr(df, -np.abs(z[fin]))
    low = ~(z > 0)  # the edge's tail is its lower one (-inf: 0)
    ta, tb = tail[..., :-1], tail[..., 1:]
    la, lb = low[..., :-1], low[..., 1:]
    mass = np.where(la & lb, tb - ta, np.where(~la & ~lb, ta - tb, 1.0 - ta - tb))  # F(b)-F(a), S(a)-S(b), across
    with np.errstate(divide="ignore"):
        return np.log(np.maximum(mass, 0.0))


def _log_gauss_mass(za: np.ndarray, zb: np.ndarray) -> np.ndarray:
    """log P(za < Z < zb) of a standard normal, za <= zb, from the nearer tail in logs (`log_ndtr`; computational:
    exact far into either tail)."""
    flip = za > 0
    lo, hi = np.where(flip, -zb, za), np.where(flip, -za, zb)
    llo, lhi = log_ndtr(lo), log_ndtr(hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = lhi + np.log1p(-np.exp(llo - lhi))
    return np.where(np.isneginf(lhi) | (llo >= lhi), -np.inf, out)


def _mix_log_tails(hp: Family, lo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """log F and log S (the mass below and above) of the mixture `hp` at log o values `lo` (-inf: o <= 0), summed over
    the components in logs (`log_ndtr`; computational: exact however far into either tail)."""
    low = np.full(lo.shape, -np.inf)
    up = np.full(lo.shape, -np.inf)
    with np.errstate(divide="ignore"):
        for w, m, s in zip(hp.weights, hp.means, hp.sds):
            z = (lo - m) / s
            lw = math.log(w)
            np.logaddexp(low, lw + log_ndtr(z), out=low)
            np.logaddexp(up, lw + log_ndtr(-z), out=up)
    return low, up


def _log_span(fa, fb, sa, sb, log: bool) -> np.ndarray:
    """log of the mass between two edges from their tails (F below, S above; in logs when `log`): the difference of
    the nearer tails, the smaller of F(b) and S(a), so no mass near 1 is subtracted from 1 (computational)."""
    use_low = fb <= sa
    with np.errstate(divide="ignore", invalid="ignore"):
        if log:
            out = np.where(use_low, fb + np.log1p(-np.exp(fa - fb)), sa + np.log1p(-np.exp(sb - sa)))
            empty = np.where(use_low, fa >= fb, sb >= sa)
        else:
            mass = np.where(use_low, fb - fa, sa - sb)
            out, empty = np.log(np.maximum(mass, 0.0)), ~(mass > 0)
    return np.where(empty | np.isnan(out), -np.inf, out)


def _h_log_mass(hp: Predictive | Family | OverhangTable, o: np.ndarray) -> np.ndarray:
    """log of the overhang h's mass over each span of o between consecutive values of `o` (last axis, increasing; an
    o <= 0 is no overhang, h has no mass below 0): (..., n - 1) from (..., n). h is either form the border model
    stores (module docstring): a `Predictive`, a Student-t on log o (`_log_cell_mass` of its standardised log
    edges), an `OverhangTable` (`_table_log_span`), or a `Family` on "log px", a mixture of normals on log o. For the
    mixture each edge's lower and upper tails are summed over the components, each component's nearer tail from
    `ndtr` at -|z| (its other tail 1 less it, never needed small: a mixture tail is small only where every
    component's is its nearer one), and each span's mass is the difference of its edges' nearer mixture tails
    (`_log_span`); a span whose nearer tail is under 1e-290 (`_TINY_SUM`) is redone in logs (`log_ndtr`, logsumexp
    over the components). Computational: exact far into either tail, as `_log_cell_mass`."""
    if isinstance(hp, OverhangTable):
        return _table_log_span(hp, o)
    pos = o > 0
    if isinstance(hp, Predictive):
        mu, sc, df = _pred_args(hp)
        z = np.full(o.shape, -np.inf)
        z[pos] = (np.log(o[pos]) - mu) / sc
        return _log_cell_mass(z, df)
    lo = np.full(o.shape, -np.inf)
    lo[pos] = np.log(o[pos])
    low = np.zeros(o.shape)  # F(o): the mixture's mass below each edge (0 at o <= 0)
    up = np.ones(o.shape)  # S(o): its mass above (1 at o <= 0)
    lp = lo[pos]
    fp, sp = np.zeros(len(lp)), np.zeros(len(lp))
    for w, m, s in zip(hp.weights, hp.means, hp.sds):
        z = (lp - m) / s
        t = ndtr(-np.abs(z))  # the component's nearer tail
        below = z <= 0
        fp += w * np.where(below, t, 1.0 - t)
        sp += w * np.where(below, 1.0 - t, t)
    low[pos], up[pos] = fp, sp
    fa, fb, sa, sb = low[..., :-1], low[..., 1:], up[..., :-1], up[..., 1:]
    out = _log_span(fa, fb, sa, sb, log=False)
    tiny = (np.minimum(fb, sa) < _TINY_SUM) & pos[..., 1:]  # (a span at o <= 0 holds nothing: no redo)
    if tiny.any():  # redone in logs: the edges of those spans only
        la, ua = _mix_log_tails(hp, lo[..., :-1][tiny])
        lb, ub = _mix_log_tails(hp, lo[..., 1:][tiny])
        out[tiny] = _log_span(la, lb, ua, ub, log=True)
    return out


def _log_minus(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """log(e^x - e^y) for y <= x (-inf where they are equal)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = x + np.log(-np.expm1(y - x))
    return np.where(np.isneginf(x) | (y >= x), -np.inf, out)


def _table_log_span(tab: OverhangTable, o: np.ndarray) -> np.ndarray:
    """log of a table h's mass over each span between consecutive values of `o` (last axis, increasing; o <= 0 holds
    nothing): (..., n - 1). Each span takes the part of its end cells it covers (the first cell's mass even in o, the
    others' even in log o) and the whole cells between, those from the nearer of the cumulative sums from below and
    from above, in logs; a run of whole cells under eps / `_BLOCK_REL` of that nearer sum, which the difference
    cannot resolve, is summed directly (exact far into either tail and between)."""
    e = np.asarray(tab.edges, np.float64)
    lm = np.asarray(tab.log_masses, np.float64)
    n = len(lm)
    le = np.full(n + 1, -np.inf)
    le[1:] = np.log(e[1:])
    lw = np.empty(n)  # each cell's width in its spreading variable (o for the first, log o for the rest)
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


def _h_log_scale(hp: Predictive | Family | OverhangTable) -> float:
    """h's scale on log o: the Student-t's scale, the mixture's smallest component sd, or a table's cells' log width
    (its finest log cell; computational: the finest scale it varies on)."""
    if isinstance(hp, OverhangTable):
        le = np.log(np.asarray(hp.edges[1:], np.float64))
        return float(np.diff(le).min()) if len(le) > 1 else math.inf
    return _pred_args(hp)[1] if isinstance(hp, Predictive) else float(min(hp.sds))


def _h_log_lower(hp: Predictive | Family | OverhangTable) -> float:
    """A log o below which h holds under eps: the Student-t's eps quantile, for the mixture the least of its
    components' eps quantiles (each component holds under eps there, so the mixture does too), for a table its first
    edge past 0 (every term is flat below it)."""
    if isinstance(hp, OverhangTable):
        return math.log(hp.edges[1])
    if isinstance(hp, Predictive):
        mu, sc, df = _pred_args(hp)
        return mu + float(stdtrit(df, _EPS)) * sc
    return min(m + float(ndtri(_EPS)) * s for m, s in zip(hp.means, hp.sds))


@dataclass
class _Conv:
    """log (f_k * h)(x), x = W - d, per component k of `year_size`: tabulated on `x0[k] + step[k] * arange(...)`
    (`logl[k]`), interpolated linearly in the log between nodes (module docstring); `peak[k]` its largest value;
    `cap[k]` (a table h) the x past which it is -inf (module docstring), None: no cap."""

    x0: list[float]
    step: list[float]
    logl: list[np.ndarray]
    peak: np.ndarray
    cap: list[float] | None = None

    def __call__(self, k: int, x: np.ndarray) -> np.ndarray:
        g = self.logl[k]
        x = np.asarray(x, np.float64)
        past = None if self.cap is None else x > self.cap[k]
        u = (x - self.x0[k]) / self.step[k]
        if past is not None:
            u = np.where(past, 0.0, u)
        if u.size and (u.min() < -1e-9 or u.max() > len(g) - 1 + 1e-9):
            raise ValueError("_Conv: x outside the tabulated range")
        i = np.clip(np.floor(u).astype(np.int64), 0, len(g) - 2)
        f = u - i
        out = g[i] * (1 - f) + g[i + 1] * f
        return out if past is None else np.where(past, -np.inf, out)


def _conv_table(fam: Family, hp: Predictive | Family | OverhangTable, x_lo: float, x_hi: float,
                fine: float = 1.0) -> _Conv:
    """`_Conv` of the overhang `hp` with each component of `fam` over x in [x_lo, x_hi] (module docstring; `fine`
    divides every step, a test that the table has converged)."""
    h_lo = _h_log_lower(hp)
    table = isinstance(hp, OverhangTable)
    x0s, steps, tabs, caps = [], [], [], []
    for m, sd in zip(fam.means, fam.sds):
        step = sd / 8 / fine
        cap = hp.edges[-1] - m + sd * _Z_EPS if table else math.inf  # past it f_k sees none of a table's mass
        caps.append(cap)
        n = max(2, math.ceil((min(x_hi, max(cap, x_lo)) - x_lo) / step) + 1)
        x = x_lo + step * np.arange(n, dtype=np.float64)
        # the first cell [0, o_lo]: below h's eps tail, or narrow enough that f_k moves under z / 1024 of its sd
        # across it (computational; h's heavy lower tail otherwise reaches o far below 1e-300)
        o_lo = max(math.exp(max(h_lo, -700.0)), sd / 1024)
        o_top = max(float(x[-1]) + m + sd * _Z_EPS, 2 * o_lo)
        dlog = 1.0 / 32 / fine
        nlog = max(1, math.ceil(math.log(o_top / o_lo) / dlog))
        edges = np.r_[0.0, o_lo * np.exp(dlog * np.arange(nlog + 1))]
        lmass = _h_log_mass(hp, edges)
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
    return _Conv(x0s, steps, tabs, np.array([float(t.max()) for t in tabs]), caps if table else None)


def _year_conv(fam: Family, hp: Predictive | Family | None, cells: _Cells, sheets: list[AxisPairs],
               fine: float = 1.0) -> _Conv | None:
    """The axis' `_Conv` over every x = W - d its cells and the year's censored pairs meet; None with no measured
    overhang (ruling R12: a censored pair then carries no share evidence) or no censored pair."""
    ds = [p.d[p.censored] for p in sheets if p.censored.any()]
    if hp is None or not ds:
        return None
    dc = np.concatenate(ds)
    return _conv_table(fam, hp, float(cells.pts.min() - dc.max()), float(cells.pts.max() - dc.min()), fine)


def _pred_args(p: Predictive) -> tuple[float, float, float]:
    return float(p.mean[0]), math.sqrt(p.cov[0][0]), float(p.df)


def _log_hbar(d: np.ndarray, cells: _Cells, hp: Predictive | Family) -> np.ndarray:
    """log of h's mean density per px over each cell, for each spacing d: (len(d), cells). The cell spans the year's
    sizes [lo, hi], so the overhang o = W - d spans [lo - d, hi - d]; only o > 0 is an overhang (ruling C)."""
    o = cells.edges[None, :] - d[:, None]
    return _h_log_mass(hp, o) - np.log(np.diff(cells.edges))[None, :]


def _cens_hbar(p: AxisPairs, cells: _Cells, hp: Predictive | Family | None) -> np.ndarray | None:
    """`_log_hbar` of the axis' censored pairs on the cells, (censored pairs, cells), computed once per sheet and axis
    for the exception branch's g_s * h (in blocks of spacings: memory only); None with no measured overhang or no
    censored pair."""
    dc = p.d[p.censored]
    if hp is None or len(dc) == 0:
        return None
    blk = max(1, _BLOCK // max(1, len(cells.pts)))
    return np.concatenate([_log_hbar(dc[i0:i0 + blk], cells, hp) for i0 in range(0, len(dc), blk)])


def _cens_conv(p: AxisPairs, cells: _Cells, conv: _Conv, k: int) -> np.ndarray:
    """log (f_k * h)(W - d) of the axis' censored pairs at the cells' points: (censored pairs, cells)."""
    return conv(k, cells.pts[None, :] - p.d[p.censored][:, None])


def _share_terms(p: AxisPairs, cells: _Cells, fam: Family, conv: _Conv | None) -> np.ndarray:
    """A_s^k on the cells, one row per component k of `fam`: log sum_ij exp(q_ij) f_k(d_ij - W) (ruled pairs) +
    exp(q_ij) (f_k * h)(W - d_ij) (censored pairs, `conv`; none without one)."""
    c = p.censored
    rows = []
    for k, (m, s) in enumerate(zip(fam.means, fam.sds)):
        ruled = _lse_gauss(p.q[~c], p.d[~c], cells.pts, m, s, 1.0)
        if conv is not None and c.any():
            ruled = np.logaddexp(ruled, _lse(p.q[c][:, None] + _cens_conv(p, cells, conv, k), axis=0))
        rows.append(ruled)
    return np.stack(rows)


def _free_log(p: AxisPairs, page: float, free: Predictive | None) -> np.ndarray | None:
    """Each pair's log g density on a page side of `page` px, censored or not (ruling R4: the own choice of cut);
    None with no free predictive."""
    if free is None:
        return None
    return free.logpdf(np.log(p.d / page)) - np.log(p.d)


def _gmass(cells: _Cells, page: float, free: Predictive) -> np.ndarray:
    """log of g's mass over each cell on a page side of `page` px (t distribution differences in log(size / page))."""
    mu, sc, df = _pred_args(free)
    e = cells.edges
    z = np.full(len(e), -np.inf)
    z[e > 0] = (np.log(e[e > 0] / page) - mu) / sc
    return _log_cell_mass(z, df)


def _free_term(p: AxisPairs, page: float, free: Predictive | None, cells: _Cells, hb: np.ndarray | None) -> float:
    """A'_s: log sum_ij exp(q_ij) L'(d_ij): g's density for a ruled pair, (g * h)(d) = sum over cells of g's mass x
    h's mean density (`hb` from `_cens_hbar`) for a censored one (g's density with no measured overhang); -inf with
    no free predictive (no exception on this axis) or no pair."""
    if free is None or len(p.d) == 0:
        return -math.inf
    lg = _free_log(p, page, free)
    if hb is not None:
        lg = lg.copy()
        lg[p.censored] = _lse(_gmass(cells, page, free)[None, :] + hb, axis=1)
    return _lse(p.q + lg)


def _pair_given_year(p: AxisPairs, cells: _Cells, m: np.ndarray, fam: Family, conv: _Conv | None) -> np.ndarray:
    """Each pair's posterior log score given that the sheet shares: q + log sum_k of the sum over cells of its L_k
    term times the weights exp(m[k]), exact for every pair that can matter at float64 resolution, -inf for the rest
    (computational).

    log f_k is at most its peak -log(sd_k sqrt(2 pi)), and log (f_k * h) at most its table's largest value, so a
    pair's score is at most q + log sum_k exp(logsumexp(m[k]) + that peak). Pairs are scored exactly in order of
    that bound until the next bound is below both the runner-up's exact score and the best's less log(pairs / eps):
    then the best and the runner-up are exact, and all pairs left could add less than eps of the best to the scores'
    sum (the certainty)."""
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


def _axis_cells(ds: list[np.ndarray], fam: Family, free: Predictive | None, hp: Predictive | Family | None,
                page: float,
                step: float, pad: float) -> _Cells:
    """The axis' grid cells and each cell's log prior mass (module docstring): a lower tail cell, the lattice of
    multiples of `step` over the pair spacings widened by f's reach (and `pad`), then cells even in log W up to g's
    upper eps bound, g on the median page side `page`; with no free predictive, the lattice alone with a flat
    prior."""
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
    edges = [np.array([0.0]), np.r_[lat - step / 2, lat[-1] + step / 2]]  # the lower tail cell, the lattice
    pts = [np.array([lat[0]]), lat]
    top = float(lat[-1] + step / 2)
    if top < g_hi:  # cells even in log W above the lattice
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
    runner-up pair. An axis with no valid pair (all crossed or impossible) takes its two page edges, certainty 1;
    with no page edge on a side the axis is left out."""
    out = {}
    for axis, (side_a, side_b, dim) in AXES.items():
        p = getattr(sheet, axis)
        if len(p.d):
            lg = _free_log(p, sheet.shape[dim], getattr(model, f"free_{axis}"))
            out.update(_choose(sheet, axis, p.q if lg is None else p.q + lg))
            continue
        edges = {s: next((c for c in sheet.cands.get(s) or [] if c.kind == "page edge"), None)
                 for s in (side_a, side_b)}
        if all(c is not None for c in edges.values()):
            out.update({s: _edge(c, 1.0, None) for s, c in edges.items()})
    return {s: out[s] for s in SIDE_ORDER if s in out}


def _mode_sd(lwh: np.ndarray, cw: _Cells, ch: _Cells) -> tuple[float, float, float, float]:
    """(w, h, w_sd, h_sd) of the (W, H) log posterior `lwh` (log mass per cell pair): the mode is the cell pair of
    the highest density per px^2 over every cell (the lattice, and the log-even cells above it, at their point; the
    lattice's equal widths make it its mass there), the sds over every cell at its midpoint. A mode in the lower tail
    cell has no position (a cell from 0 to the lattice): raised, never reported as the lattice's end."""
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
    a, b, _ = AXES[axis]
    return float(sides[b].position - sides[a].position)


def infer_year(sheets: list[SheetSides], model: BorderModel, step: float | None = None, pad: float = 0.0,
               conv_fine: float = 1.0) -> Year:
    """The year's (k_w, k_h, W, H) posterior from every sheet's pairs, and each sheet's P(shares) and sides given the
    year (module docstring). `step`: the lattice step (px; computational, default half the smallest sd of
    `year_size`); `pad`: px added to the lattice's reach on each side; `conv_fine`: divides `_Conv`'s steps
    (computational: checks that the range and the table move nothing)."""
    fam, e, hp = model.year_size, float(model.exception_share), model.overhang
    in_year = [sh for sh in sheets if len(sh.width.d) and len(sh.height.d)]
    out = {sh.sid: SheetYear(0.0, own_choice(sh, model)) for sh in sheets}
    if fam is None or not in_year:
        return Year(math.nan, math.nan, math.nan, math.nan, out)
    step = min(fam.sds) / 2 if step is None else float(step)
    cw = _axis_cells([sh.width.d for sh in in_year], fam, model.free_width, hp,
                     float(np.median([sh.shape[1] for sh in sheets])), step, pad)
    ch = _axis_cells([sh.height.d for sh in in_year], fam, model.free_height, hp,
                     float(np.median([sh.shape[0] for sh in sheets])), step, pad)
    with np.errstate(divide="ignore"):
        log_share, log_exc = math.log1p(-e), math.log(e)
        log_pi = np.log(np.asarray(fam.weights, np.float64))
    K = len(log_pi)
    combos = [(kw, kh) for kw in range(K) for kh in range(K)]
    terms = []  # per sheet: A_s^k (k x cells W), B_s^k (k x cells H), log e + A'_s + B'_s
    vw = _year_conv(fam, hp, cw, [sh.width for sh in in_year], conv_fine)
    vh = _year_conv(fam, hp, ch, [sh.height for sh in in_year], conv_fine)
    for sh in in_year:
        hw, hh = _cens_hbar(sh.width, cw, hp), _cens_hbar(sh.height, ch, hp)
        a = _share_terms(sh.width, cw, fam, vw)
        b = _share_terms(sh.height, ch, fam, vh)
        free = (_free_term(sh.width, sh.shape[AXES["width"][2]], model.free_width, cw, hw)
                + _free_term(sh.height, sh.shape[AXES["height"][2]], model.free_height, ch, hh))
        terms.append((a, b, log_exc + free))

    def term(a, b, x, kw, kh):  # T_s for components (k_w, k_h) over (W, H)
        return np.logaddexp(log_share + a[kw][:, None] + b[kh][None, :], x)

    # the log posterior as a finite sum and a count of impossible (-inf) terms per cell, so that a sheet's
    # leave-one-out takes its term out without ever computing -inf - -inf (the count is kept only once a term is
    # impossible somewhere: a sheet with no exception branch on an axis; memory only)
    fin = np.empty((K, K, len(cw.pts), len(ch.pts)))
    n_inf = None
    for kw, kh in combos:
        fin[kw, kh] = log_pi[kw] + log_pi[kh] + cw.lmass[:, None] + ch.lmass[None, :]
        for a, b, x in terms:
            t = term(a, b, x, kw, kh)
            out_t = np.isneginf(t)
            if out_t.any():
                if n_inf is None:
                    n_inf = np.zeros(fin.shape, np.int32)
                n_inf[kw, kh] += out_t
                t = np.where(out_t, 0.0, t)
            fin[kw, kh] += t
    if np.isnan(fin).any():
        raise ValueError("infer_year: a NaN term in the year's log posterior")
    lp = fin if n_inf is None else np.where(n_inf > 0, -np.inf, fin)
    lwh = lp[0, 0].copy()
    for kw, kh in combos[1:]:
        np.logaddexp(lwh, lp[kw, kh], out=lwh)
    w, h, w_sd, h_sd = _mode_sd(lwh, cw, ch)

    for sh, (a, b, x) in zip(in_year, terms):
        if len(in_year) == 1:  # no other sheet sees the year: the prior, and the sheet's own choice
            out[sh.sid] = SheetYear(float(np.exp(log_share - np.logaddexp(log_share, log_exc))), out[sh.sid].sides)
            continue
        loo = {}  # the year as the other sheets see it
        for c in combos:
            t = term(a, b, x, *c)
            if n_inf is None:
                loo[c] = fin[c] - t
            else:
                out_t = np.isneginf(t)
                loo[c] = np.where(n_inf[c] - out_t > 0, -np.inf, fin[c] - np.where(out_t, 0.0, t))
        top = max(float(v.max()) for v in loo.values())
        if not np.isfinite(top):
            raise ValueError(f"infer_year: the other sheets leave sheet {sh.sid} no possible year")
        ex = {c: np.exp(v - top) for c, v in loo.items()}
        a0, b0 = float(a.max()), float(b.max())
        with np.errstate(invalid="ignore"):
            ea = np.exp(a - a0) if np.isfinite(a0) else np.zeros_like(a)
            eb = np.exp(b - b0) if np.isfinite(b0) else np.zeros_like(b)
        z = sum(float(v.sum()) for v in ex.values())
        s = sum(float(ea[kw] @ ex[(kw, kh)] @ eb[kh]) for kw, kh in combos)
        if s > _TINY_SUM:
            s1 = log_share + math.log(s) + a0 + b0 - math.log(z)
        else:  # the sum under float64's range in exp space: redone in logs
            s1 = log_share + _lse(np.array([_lse(a[kw][:, None] + b[kh][None, :] + loo[(kw, kh)])
                                            for kw, kh in combos])) - (math.log(z) + top)
        if math.isnan(s1) or math.isnan(x):
            raise ValueError(f"infer_year: P(shares) of sheet {sh.sid} is NaN")
        if s1 == -math.inf and x == -math.inf:  # neither branch can hold the sheet's pairs: it cannot share
            shares = 0.0
        else:
            shares = float(np.exp(s1 - np.logaddexp(s1, x)))
        if not shares > 0.5:
            out[sh.sid] = SheetYear(shares, out[sh.sid].sides)
            continue
        # weights on (k_w, W): the leave-one-out posterior x the own height term, summed over (k_h, H); likewise H
        with np.errstate(divide="ignore"):
            mw = np.log(np.stack([sum(ex[(kw, kh)] @ eb[kh] for kh in range(K)) for kw in range(K)]))
            mh = np.log(np.stack([sum(ea[kw] @ ex[(kw, kh)] for kw in range(K)) for kh in range(K)]))
        rw = _pair_given_year(sh.width, cw, mw, fam, vw)
        rh = _pair_given_year(sh.height, ch, mh, fam, vh)
        out[sh.sid] = SheetYear(shares, _sides(sh, rw, rh))

    lower = {}
    for axis in AXES:
        if all(getattr(sh, axis).censored.all() for sh in in_year):
            cuts = [_cut(out[sh.sid].sides, axis) for sh in in_year if out[sh.sid].shares > 0.5]
            lower[axis] = max(cuts or [_cut(out[sh.sid].sides, axis) for sh in in_year])
    if "width" in lower:
        w, w_sd = lower["width"], math.nan
    if "height" in lower:
        h, h_sd = lower["height"], math.nan
    return Year(w, h, w_sd, h_sd, out, "width" in lower, "height" in lower)
