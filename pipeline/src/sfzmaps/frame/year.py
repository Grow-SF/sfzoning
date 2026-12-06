"""One frame shape per year (series): the posterior of its aspect a = log(W / H) from every sheet's side candidates,
and each sheet's sides. No px size is shared: scans of one year differ in resolution, so each sheet's scale is its
own.

A sheet's pairs on a page axis (`AxisPairs`): a candidate of each opposite side (`snap.Candidate`) with spacing d > 0
(`snap.spacing`), score q = score_a + score_b, censored if either is a page edge (the frame runs past it). On the
year's axes (a scan lying on its side, way_up +-90 in inputs/page_kinds.csv: `SheetSides.turned`, `page_axis`), a
width pair i (d_i, page extent X along it) and a height pair j (d_j, extent Y) make a combo with e = log(d_i / d_j).
Given the year's aspect a and the sheet's component k of `sheet_aspect` (its log aspect a + N(0, s_k)), the combo
scores q_i + q_j + T:
  both ruled  T = log N(e - a; s_k) + (log(X / d_i) + log(Y / d_j)) / 2: the density N(e - a; s_k) / d_i of d_i given
              d_j in place of one rule's flat position prior 1 / X (`snap`), the free axis' d_j as flat as a rule's
              position (1 / Y), taken half from each axis;
  width cut   T = log P(W > d_i | H = d_j) = log Phi((a - e) / s_k): the frame reaches past the page edge;
  height cut  T = log P(H > d_j | W = d_i) = log Phi((e - a) / s_k);
  both cut    T = 0: a free scale fits any aspect past both cuts.
So a cut axis is predicted from the other axis and the year's aspect. L_s^k(a) = log sum over combos exp(q_i + q_j +
T). With p(a) the `year_aspect` predictive:
  `year_sharing` "year"  log p(k, a) = log pi_k + log p(a) + sum_s L_s^k(a)
                 "sheet" log p(a) = log p(a) + sum_s log sum_k pi_k exp L_s^k(a)
Each sheet takes the combo maximising q_i + q_j + log of its T integrated against the posterior without its own terms
(a lone sheet: the prior); its sides report each axis' pair's posterior among the axis' pairs (summed over the other
axis' pairs) as certainty and its log score less the runner-up pair's as log odds. A sheet with no pair on an axis,
or a year with no `sheet_aspect` or `year_aspect`, takes `own_choice`.
Grid (computational; halving `step` moves no choice): a lattice in a, `_lattice`; L_s^k by linear binning of the
combos' e (`_sheet_terms`), the choice's integrals tabulated in e (`_choice_tables`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, stdtr, stdtrit

from sfzmaps.frame.snap import Candidate, EdgeChoice, spacing
from sfzmaps.frame.spreads import BorderModel, Family, Predictive

AXES = {"width": ("left", "right", 1), "height": ("top", "bottom", 0)}  # axis: (side a, side b, index in shape)
_ACROSS = {"width": "height", "height": "width"}
SIDE_ORDER = ("top", "bottom", "left", "right")
_LOG_2PI_HALF = 0.5 * math.log(2 * math.pi)
_EPS = float(np.finfo(np.float64).eps)
_Z_EPS = math.sqrt(-2.0 * math.log(_EPS))  # sds past which a Gaussian is below eps of its peak
_Z_TINY = math.sqrt(-2.0 * math.log(np.finfo(np.float64).tiny))  # sds past which it underflows float64
_STEPS_PER_SD = 8  # computational: lattice and bins per sd of a component (tests pin halving the step)
_BLOCK = 1 << 20  # computational: combos or matrix elements per block (memory only)
KINDS = ("rr", "cr", "rc", "cc")  # combo kinds: width ruled / cut, height ruled / cut


@dataclass
class AxisPairs:
    """An axis' pairs: `d` spacing (px), `q` score (logs), `censored` (a side is a page edge), `a`, `b` candidate
    indices on the left/top and right/bottom side, `own` the score `own_choice` weighs (q + log extent when either
    side is a rule: one rule's flat position prior 1 / extent taken as a flat density for d)."""

    d: np.ndarray
    q: np.ndarray
    censored: np.ndarray
    a: np.ndarray
    b: np.ndarray
    own: np.ndarray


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
    """The year's frame shape: `aspect` the posterior mode of a = log(W / H), `aspect_sd` its sd; `sheets` each
    `SheetYear` by sid. No year (no `sheet_aspect` or `year_aspect`, or no sheet in it): NaN, every sheet
    `own_choice`."""

    aspect: float
    aspect_sd: float
    sheets: dict[tuple, SheetYear]


def _pairs(ca: list[Candidate], cb: list[Candidate], side_a: str, extent: float) -> AxisPairs:
    """The axis' pairs (d > 0, finite q) on a page side of `extent` px."""
    a, b = np.meshgrid(np.arange(len(ca)), np.arange(len(cb)), indexing="ij")
    a, b = a.ravel(), b.ravel()
    d = np.array([spacing(ca[i], cb[j], side_a) for i, j in zip(a, b)], np.float64)
    ruled = np.array([ca[i].kind == "rule" or cb[j].kind == "rule" for i, j in zip(a, b)], bool)
    q = np.array([ca[i].score + cb[j].score for i, j in zip(a, b)], np.float64)
    cens = np.array([ca[i].kind == "page edge" or cb[j].kind == "page edge" for i, j in zip(a, b)], bool)
    keep = (d > 0) & np.isfinite(q)
    own = q + np.where(ruled, math.log(extent), 0.0)
    return AxisPairs(d[keep], q[keep], cens[keep], a[keep], b[keep], own[keep])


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
    """log of a Student-t's (`df`) mass in each cell, `z` its edges (+-inf allowed at the ends). Each mass comes from
    its edges' nearer tails, so no mass near 1 is subtracted from 1."""
    fin = np.isfinite(z)
    tail = np.zeros(z.shape)
    tail[fin] = stdtr(df, -np.abs(z[fin]))
    low = ~(z > 0)  # the edge's tail is its lower one (-inf: 0)
    ta, tb = tail[..., :-1], tail[..., 1:]
    la, lb = low[..., :-1], low[..., 1:]
    mass = np.where(la & lb, tb - ta, np.where(~la & ~lb, ta - tb, 1.0 - ta - tb))  # F(b)-F(a), S(a)-S(b), across
    with np.errstate(divide="ignore"):
        return np.log(np.maximum(mass, 0.0))


def _edge(c: Candidate, certainty: float, log_odds: float | None) -> EdgeChoice:
    return EdgeChoice(c.kind, c.inner, c.line, certainty, log_odds, c.offset, c.coverage)


def _posterior(r: np.ndarray, k: int) -> tuple[float, float | None]:
    """Option k's posterior among log scores `r` and its log odds against the runner-up (None if alone)."""
    cert = float(np.exp(r[k] - _lse(r)))
    odds = float(r[k] - np.max(np.delete(r, k))) if len(r) > 1 else None
    return cert, odds


def _choose(sh: SheetSides, axis: str, r: np.ndarray, k: int | None = None) -> dict[str, EdgeChoice]:
    """The page axis' two sides from its pair `k` (None: the highest score `r`, ties to the first), certainty and log
    odds from the scores `r`."""
    p = getattr(sh, axis)
    side_a, side_b, _ = AXES[axis]
    k = int(np.argmax(r)) if k is None else int(k)
    cert, odds = _posterior(r, k)
    return {side_a: _edge(sh.cands[side_a][p.a[k]], cert, odds), side_b: _edge(sh.cands[side_b][p.b[k]], cert, odds)}


def own_choice(sheet: SheetSides, model: BorderModel) -> dict[str, EdgeChoice]:
    """The sheet's sides with no year: per page axis the pair with the highest `AxisPairs.own`, never each side's
    best alone.

    An axis with no pair takes its two page edges at certainty 1, or is left out if a side has no page edge."""
    out = {}
    for axis, (side_a, side_b, _) in AXES.items():
        p = getattr(sheet, axis)
        if len(p.d):
            out.update(_choose(sheet, axis, p.own))
            continue
        edges = {s: next((c for c in sheet.cands.get(s) or [] if c.kind == "page edge"), None)
                 for s in (side_a, side_b)}
        if all(c is not None for c in edges.values()):
            out.update({s: _edge(c, 1.0, None) for s, c in edges.items()})
    return {s: out[s] for s in SIDE_ORDER if s in out}


# ---------------------------------------------------------------------------------------------- a sheet's combos

@dataclass
class _Combos:
    """A sheet's pairs on the year's axes, split by censoring: per axis the pair indices `wi`/`hj` of each part
    (`r` ruled, `c` cut), log d (`u`, `v`), q (`qw`, `qh`), and q + (log X - log d) / 2 for a both-ruled combo
    (`rr_w`, `rr_h`)."""

    wi: dict
    hj: dict
    u: np.ndarray
    v: np.ndarray
    qw: np.ndarray
    qh: np.ndarray
    rr_w: np.ndarray
    rr_h: np.ndarray

    def parts(self, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(width pair indices, height pair indices, their log weights) of a combo kind's two axes, as (i, j, a_i,
        b_j): a combo's log weight is a_i + b_j and its e = u_i - v_j."""
        i, j = self.wi[kind[0]], self.hj[kind[1]]
        if kind == "rr":
            return i, j, self.rr_w[i], self.rr_h[j]
        return i, j, self.qw[i], self.qh[j]

    def e_range(self) -> tuple[float, float] | None:
        """(least, largest) e over every combo with a term in a (all but both cut); None if none."""
        lo, hi = math.inf, -math.inf
        for kind in ("rr", "cr", "rc"):
            i, j, _, _ = self.parts(kind)
            if len(i) and len(j):
                lo = min(lo, float(self.u[i].min() - self.v[j].max()))
                hi = max(hi, float(self.u[i].max() - self.v[j].min()))
        return (lo, hi) if lo <= hi else None


def _combos(sh: SheetSides) -> _Combos:
    pw, ph = sh.on("width"), sh.on("height")
    X, Y = float(sh.page_side("width")), float(sh.page_side("height"))
    u, v = np.log(pw.d), np.log(ph.d)
    wi = {"r": np.flatnonzero(~pw.censored), "c": np.flatnonzero(pw.censored)}
    hj = {"r": np.flatnonzero(~ph.censored), "c": np.flatnonzero(ph.censored)}
    return _Combos(wi, hj, u, v, pw.q, ph.q, pw.q + 0.5 * (math.log(X) - u), ph.q + 0.5 * (math.log(Y) - v))


def _blocks(c: _Combos, kind: str):
    """Yield (i, j, log weights, e) of the kind's combos in blocks of about `_BLOCK`: i (n_i,) and j (n_j,) pair
    indices on the year's width and height, and (n_i, n_j) arrays."""
    i, j, a, b = c.parts(kind)
    if not (len(i) and len(j)):
        return
    step = max(1, _BLOCK // len(j))
    for t in range(0, len(i), step):
        ii = i[t:t + step]
        yield ii, j, a[t:t + step, None] + b[None, :], c.u[ii][:, None] - c.v[j][None, :]


def _whole(c: _Combos, kind: str, M: float) -> float:
    """sum over the kind's combos of exp(log weight - M), factorised by axis."""
    _, _, a, b = c.parts(kind)
    if not (len(a) and len(b)):
        return 0.0
    ma, mb = float(a.max()), float(b.max())
    return float(np.exp(a - ma).sum() * np.exp(b - mb).sum() * math.exp(ma + mb - M))


def _top(c: _Combos) -> float:
    """The largest combo log weight (-inf with no combo)."""
    out = -math.inf
    for kind in KINDS:
        _, _, a, b = c.parts(kind)
        if len(a) and len(b):
            out = max(out, float(a.max() + b.max()))
    return out


# ------------------------------------------------------------------------------------------- the year's lattice

@dataclass
class _Lattice:
    """Points a_g = lo + h g (g < n), each the middle of its cell; `low`, `high`: whether a tail cell (-inf, lo - h/2]
    or [a_last + h/2, inf) holds prior mass; `lprior` log prior mass per cell, tails first and last when present."""

    lo: float
    h: float
    n: int
    low: bool
    high: bool
    lprior: np.ndarray

    @property
    def pts(self) -> np.ndarray:
        return self.lo + self.h * np.arange(self.n)


def _pred(p: Predictive) -> tuple[float, float, float]:
    return float(p.mean[0]), math.sqrt(p.cov[0][0]), float(p.df)


def _lattice(ranges: list[tuple[float, float]], prior: Predictive, fam: Family, step: float) -> _Lattice:
    """Every combo's e range widened by z_eps of the widest sd (past it a sheet's terms are constant to eps), within
    the prior's eps tails, `step` apart. Prior mass beyond is held by tail cells."""
    mu, sc, df = _pred(prior)
    zt = -float(stdtrit(df, _EPS))
    reach = _Z_EPS * max(fam.sds)
    lo = max(min(r[0] for r in ranges) - reach, mu - zt * sc)
    hi = min(max(r[1] for r in ranges) + reach, mu + zt * sc)
    if not lo < hi:
        lo = hi = 0.5 * (lo + hi)
    n = int(math.floor((hi - lo) / step)) + 1
    edges = np.r_[-np.inf, lo - step / 2 + step * np.arange(n + 1), np.inf]
    lp = _log_cell_mass((edges - mu) / sc, df)
    low, high = bool(np.isfinite(lp[0])), bool(np.isfinite(lp[-1]))
    return _Lattice(lo, step, n, low, high, lp[slice(0 if low else 1, None if high else -1)])


# ------------------------------------------------------------------------------------- a sheet's terms in a

def _bin(e: np.ndarray, w: np.ndarray, b0: float, h: float, nb: int) -> np.ndarray:
    """Linear binning: each weight split between the two bins about its e (bins b0 + h m, m < nb), by distance; e in
    [b0, b0 + h (nb - 1))."""
    p = (e - b0) / h
    m = np.floor(p).astype(np.int64)
    f = p - m
    out = np.bincount(m, w * (1 - f), minlength=nb + 1)[:nb]
    out[1:] += np.bincount(m + 1, w * f, minlength=nb + 1)[1:nb]
    return out


def _above(B: np.ndarray, nk: int, T: int) -> np.ndarray:
    """Per point g < nk, the binned weight past its window (bins m > g + 2T)."""
    tail = np.r_[np.cumsum(B[::-1])[::-1], 0.0]  # tail[m] = sum of B[m:]
    return tail[np.arange(nk) + 2 * T + 1]


def _sheet_terms(c: _Combos, lat: _Lattice, fam: Family) -> np.ndarray:
    """L_s^k (K, cells): the sheet's log terms per component at each lattice point, the tail cells' first and last
    (beyond every combo's reach: both ruled 0, a cut width 1 above and 0 below, a cut height the reverse, both cut 1).

    Per component, on points h_k = r h apart (r = max(1, floor(s_k / min s)): about s_k / `_STEPS_PER_SD` at the
    default step, and finer with it): the combos' weights
    exp(log weight - M) linearly binned in e (`_bin`), correlated with the kind's kernel (N, Phi or 1 - Phi, out to
    `_Z_TINY` sds, past which it is 0 or 1 in float64; combos past it where Phi is 1 counted whole), then
    interpolated linearly in logs onto the lattice (`_interp_log`)."""
    M = _top(c)
    K, n = len(fam.sds), lat.n
    whole = {kind: _whole(c, kind, M) for kind in KINDS}
    grids = []  # per component: (h_k, points, taps T, first bin b0, bins)
    for s in fam.sds:
        r = max(1, int(math.floor(s / min(fam.sds))))
        hk = lat.h * r
        nk = (n - 1) // r + 2  # the component's points, to past the lattice's end
        T = int(math.ceil(_Z_TINY * s / hk))
        grids.append((hk, nk, T, lat.lo - T * hk, nk + 2 * T))
    acc = [np.full(g[1], whole["cc"]) for g in grids]
    for kind in ("rr", "cr", "rc"):
        B = [np.zeros(g[4]) for g in grids]
        below, above = np.zeros(K), np.zeros(K)
        for _, _, lw, e in _blocks(c, kind):  # each combo block made once, binned for every component
            w, e = np.exp(lw - M).ravel(), e.ravel()
            for k, (hk, _, _, b0, nb) in enumerate(grids):
                lo_m, hi_m = e < b0, e >= b0 + hk * (nb - 1)
                below[k] += float(w[lo_m].sum())
                above[k] += float(w[hi_m].sum())
                mid = ~(lo_m | hi_m)
                B[k] += _bin(e[mid], w[mid], b0, hk, nb)
        for k, ((hk, nk, T, _, _), s) in enumerate(zip(grids, fam.sds)):
            x = hk * np.arange(-T, T + 1)  # e - a at each tap
            kern = {"rr": np.exp(-0.5 * (x / s) ** 2 - _LOG_2PI_HALF) / s, "cr": ndtr(-x / s), "rc": ndtr(x / s)}[kind]
            acc[k] += np.correlate(B[k], kern, "valid")
            if kind == "cr":  # e below the window: Phi((a - e) / s) = 1
                acc[k] += below[k] + np.r_[0.0, np.cumsum(B[k])[:nk - 1]]
            elif kind == "rc":  # e above the window: Phi((e - a) / s) = 1
                acc[k] += above[k] + _above(B[k], nk, T)
    out = np.zeros((K, n))
    for k, (hk, nk, _, _, _) in enumerate(grids):
        with np.errstate(divide="ignore"):
            out[k] = _interp_log(lat.pts, lat.lo + hk * np.arange(nk), M + np.log(np.maximum(acc[k], 0.0)))
    with np.errstate(divide="ignore"):
        lo_t, hi_t = (M + math.log(whole[a] + whole["cc"]) if whole[a] + whole["cc"] > 0 else -math.inf
                      for a in ("rc", "cr"))
    cols = ([np.full((K, 1), lo_t)] if lat.low else []) + [out] + ([np.full((K, 1), hi_t)] if lat.high else [])
    return np.concatenate(cols, axis=1)


# ---------------------------------------------------------------------------------------- a sheet's choice

def _cells_a(lat: _Lattice) -> tuple[np.ndarray, slice]:
    """(each cell's a: lattice points, tails at -inf / inf; the lattice's slice of the cells)."""
    a = np.r_[[-np.inf] if lat.low else [], lat.pts, [np.inf] if lat.high else []]
    s = slice(1 if lat.low else 0, (1 if lat.low else 0) + lat.n)
    return a, s


def _choice_tables(lw: np.ndarray, lat: _Lattice, fam: Family, e_lo: float, e_hi: float):
    """Per combo kind, log of its T integrated against the cells' weights, log sum_k sum_cells exp(lw[k, c])
    K_k(e, a_c), at points covering e_lo .. e_hi, as (points, log values); "cc" a float.

    Per component, on points h_k = r h apart (as `_sheet_terms`): the lattice cells' weights exp(lw - its largest)
    linearly binned, then convolved with the kind's kernel (N, Phi or 1 - Phi) out to `_Z_TINY` sds, past which it
    is 0 or 1 in float64 (sums of non-negative terms: no precision lost far from the cells); tail cells add a cut
    term 1 (a cut width above, a cut height below)."""
    _, on = _cells_a(lat)
    out = {"cc": _lse(lw)}
    t0, t1 = math.floor((e_lo - lat.lo) / lat.h), math.ceil((e_hi - lat.lo) / lat.h)
    e = lat.lo + lat.h * np.arange(t0, t1 + 1)
    tab = {kind: np.full(len(e), -np.inf) for kind in ("rr", "cr", "rc")}
    for k, s in enumerate(fam.sds):
        x = lw[k][on]
        top = float(x.max())
        if np.isfinite(top):
            r = max(1, int(math.floor(s / min(fam.sds))))
            hk = lat.h * r
            nb = (lat.n - 1) // r + 2
            B = _bin(np.arange(lat.n) * lat.h, np.exp(x - top), 0.0, hk, nb)
            D = int(math.ceil(_Z_TINY * s / hk))
            lo_t, hi_t = math.floor((e[0] - lat.lo) / hk), math.ceil((e[-1] - lat.lo) / hk)
            ek = lat.lo + hk * np.arange(lo_t, hi_t + 1)
            L = lo_t - D  # Bp[j] = B[j + L]
            Bp = np.zeros(hi_t - lo_t + 1 + 2 * D)
            src = np.arange(max(0, L), min(nb, L + len(Bp)))
            Bp[src - L] = B[src]
            d = hk * np.arange(-D, D + 1)  # e - a at each tap
            kern = {"rr": np.exp(-0.5 * (d / s) ** 2 - _LOG_2PI_HALF) / s, "cr": ndtr(-d / s), "rc": ndtr(d / s)}
            cum = np.r_[0.0, np.cumsum(B)]  # cum[m] = sum of B[:m]
            t = np.arange(lo_t, hi_t + 1)
            past = {"cr": cum[-1] - cum[np.clip(t + D + 1, 0, nb)],  # cells above every tap: Phi = 1
                    "rc": cum[np.clip(t - D, 0, nb)]}  # cells below every tap
            for kind, kv in kern.items():
                got = np.convolve(Bp, kv, "valid") + past.get(kind, 0.0)
                with np.errstate(divide="ignore"):
                    tab[kind] = np.logaddexp(tab[kind], _interp_log(e, ek, top + np.log(np.maximum(got, 0.0))))
        if lat.low:  # a = -inf: a cut height reaches past it
            tab["rc"] = np.logaddexp(tab["rc"], lw[k][0])
        if lat.high:
            tab["cr"] = np.logaddexp(tab["cr"], lw[k][-1])
    out.update({kind: (e, v) for kind, v in tab.items()})
    return out


def _interp_log(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Linear interpolation of log values `fp` (-inf allowed: -inf between a -inf and anything) at evenly spaced
    points `xp` covering `x`."""
    if len(xp) == 1:
        return np.full(np.shape(x), fp[0])
    step = (xp[-1] - xp[0]) / (len(xp) - 1)
    t = (x - xp[0]) / step
    i = np.clip(np.floor(t).astype(np.int64), 0, len(xp) - 2)
    f = t - i
    y0, y1 = fp[i], fp[i + 1]
    both = np.isfinite(y0) & np.isfinite(y1)
    z0, z1 = np.where(both, y0, 0.0), np.where(both, y1, 0.0)
    mid = np.where(both, z0 + f * (z1 - z0), -np.inf)
    return np.where(f <= 0, y0, np.where(f >= 1, y1, mid))


def _choice(sh: SheetSides, c: _Combos, lw: np.ndarray, lat: _Lattice, fam: Family) -> dict[str, EdgeChoice]:
    """The sheet's sides from the cells' weights `lw` (K, cells): the best combo, and per axis each pair's score
    summed over the other axis' pairs (`_choose`)."""
    pw, ph = sh.on("width"), sh.on("height")
    rng = c.e_range() or (0.0, 0.0)
    tab = _choice_tables(lw, lat, fam, *rng)
    rw, rh = np.full(len(pw.d), -np.inf), np.full(len(ph.d), -np.inf)
    best, at = -math.inf, None
    for kind in KINDS:
        for i, j, lwc, e in _blocks(c, kind):
            r = lwc + (tab["cc"] if kind == "cc" else _interp_log(e, *tab[kind]))
            rw[i] = np.logaddexp(rw[i], _lse(r, axis=1))
            rh[j] = np.logaddexp(rh[j], _lse(r, axis=0))
            m = int(np.argmax(r))
            if r.flat[m] > best:
                best, at = float(r.flat[m]), (int(i[m // r.shape[1]]), int(j[m % r.shape[1]]))
    if at is None:
        raise ValueError(f"infer_year: sheet {sh.sid} has no combo the year allows")
    t = sh.turned
    ch = {**_choose(sh, page_axis("width", t), rw, at[0]), **_choose(sh, page_axis("height", t), rh, at[1])}
    return {s: ch[s] for s in SIDE_ORDER}


# -------------------------------------------------------------------------------------------------- the year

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


def _mode_sd(lp: np.ndarray, lat: _Lattice) -> tuple[float, float]:
    """(mode, sd) of a over the lattice cells of the log posterior `lp` (cells); tail cells hold no position."""
    _, on = _cells_a(lat)
    x = lp[on]
    if not np.isfinite(x).any():
        raise ValueError("infer_year: the posterior has no mass on the lattice")
    p = np.exp(x - _lse(x))
    pts = lat.pts
    mean = float(p @ pts)
    return float(pts[int(np.argmax(x))]), float(math.sqrt(max(float(p @ (pts - mean) ** 2), 0.0)))


def infer_year(sheets: list[SheetSides], model: BorderModel, step: float | None = None) -> Year:
    """The year's aspect and each sheet's sides (module docstring). `step`: the lattice step in a (default
    min s_k / `_STEPS_PER_SD`); it only refines the computation."""
    fam, prior = model.sheet_aspect, model.year_aspect
    in_year = [sh for sh in sheets if len(sh.width.d) and len(sh.height.d)]
    out = {sh.sid: SheetYear(False, own_choice(sh, model)) for sh in sheets}
    if fam is None or prior is None or not in_year:
        return Year(math.nan, math.nan, out)
    combos = [_combos(sh) for sh in in_year]
    lat = _lattice([r for r in (c.e_range() for c in combos) if r is not None] or [(_pred(prior)[0],) * 2], prior,
                   fam, min(fam.sds) / _STEPS_PER_SD if step is None else float(step))
    with np.errstate(divide="ignore"):
        log_pi = np.log(np.asarray(fam.weights, np.float64))[:, None]
    terms = [_sheet_terms(c, lat, fam) for c in combos]
    if model.year_sharing == "sheet":
        own = [_lse(log_pi + t, axis=0) for t in terms]  # each sheet's own component summed out
        fin, n_inf = _sum_terms(lat.lprior, own)
        lp = _with_inf(fin, n_inf)
        if not np.isfinite(lp).any():
            raise ValueError("infer_year: no aspect fits every sheet of the year")
        mode, sd = _mode_sd(lp, lat)
        for sh, c, t in zip(in_year, combos, own):
            loo = _without(fin, n_inf, t)
            if not np.isfinite(loo).any():
                raise ValueError(f"infer_year: the other sheets leave sheet {sh.sid} no possible aspect")
            out[sh.sid] = SheetYear(True, _choice(sh, c, log_pi + loo[None, :], lat, fam))
        return Year(mode, sd, out)
    fin, n_inf = _sum_terms(log_pi + lat.lprior[None, :], terms)
    lpk = _with_inf(fin, n_inf)
    if not np.isfinite(lpk).any():
        raise ValueError("infer_year: no aspect fits every sheet of the year")
    mode, sd = _mode_sd(_lse(lpk, axis=0), lat)
    for sh, c, t in zip(in_year, combos, terms):
        loo = _without(fin, n_inf, t)
        if not np.isfinite(loo).any():
            raise ValueError(f"infer_year: the other sheets leave sheet {sh.sid} no possible aspect")
        out[sh.sid] = SheetYear(True, _choice(sh, c, loo, lat, fam))
    return Year(mode, sd, out)
