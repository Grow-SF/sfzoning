"""Each side of the fitted rectangle onto a printed rule or the page edge (design spec section 3).

A side is a printed line or the page edge: blank paper never moves it (owner, 2026-12-03). The candidates for a side
are the straight rule lines of its family (`rules.rule_labels`' pieces seen in the rectangle's frame, the pieces
lying on one line pooled) and the page edge. Each gets a score from measured numbers only:

- a rule k: (1 - edge share) x cov_k x family(off_k) x prod_j (1 - cov_j r_j);
- the page edge: edge share x family(off_edge) x prod_j (1 - cov_j r_j);

with `cov` the share of the side's span its ink covers, `off` the fitted side's offset inward of the candidate's
inner edge, `family` the measured spread of the fitted side about the labelled side, the edge share the measured
share of sides that are the page edge, and the product over the same-family lines j inward of the candidate that
overlap the span, `r_j` the network's reading of j as outside: the chance that the rules the candidate would keep
between itself and the map are map (label rule 1, "the edge lies between the innermost rule and the first map ink",
as a probability: "nearly tied, the one nearer the map wins", with no cut-off). The posterior is the score over the
sum; the best candidate wins and its posterior is the side's certainty (owner rule: probabilities with measured
spreads, no thresholds, windows or limits).

The side then follows the chosen rule's inner edge (toward the map), fitted from that rule's own ink as a straight
line with a bow; a page-edge side is the page's own edge (offset 0). No tilt or bow bound and no slide: the printed
rule decides.

Coordinates are the rectangle's (`Canvas.page(rect.phi, h, w)`): for top and bottom the along coordinate is u and
the across coordinate v, for left and right along is v and across u; `inward` is +1 for top and left (across grows
toward the map) and -1 for bottom and right. A px of ink covers its centre +- 1/2 across (the pixel-centre rule of
`Canvas.uv`), so a rule's inner edge is its innermost ink px's inner face, and a side on it keeps the first px
inward of the rule and none of the rule's own.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from scipy.special import logsumexp

from sfzmaps.frame import rules
from sfzmaps.frame.border import Rect, RectFit
from sfzmaps.frame.geometry import SIDES, Canvas, Frame, Lines, half
from sfzmaps.frame.spreads import BorderModel, Family

INWARD = {"top": 1, "bottom": -1, "left": 1, "right": -1}


@dataclass(frozen=True)
class RuleLine:
    """One printed straight line in the rectangle's frame: `horizontal` (top/bottom family) or not; per along column
    `cols` (int px, ascending, each once) the least and greatest across coordinate of its ink (`inner_min`,
    `inner_max`: the ink px's outer and inner faces); `reading` the ink-weighted mean of the network's p1 + p2 over
    its px (each strictly between 0 and 1, `open_chance`); `ink` its summed ink (1 - lum)."""

    horizontal: bool
    cols: np.ndarray
    inner_min: np.ndarray
    inner_max: np.ndarray
    reading: float
    ink: float


@dataclass(frozen=True)
class EdgeChoice:
    """A side's (or an edge's) chosen candidate: `kind` "rule" or "page edge"; `position` its inner edge's across
    coordinate (median over the span); `line` its index in the lines given (None for the page edge); `certainty` its
    posterior; `log_odds` its log score less the runner-up's (None with one candidate: consumers then use
    logit(certainty), +inf for the sole candidate, which had nothing to be weighed against); `offset` the fitted
    side's offset inward of it (px); `coverage` the share of the span its ink covers (1 for the page edge)."""

    kind: str
    position: float
    line: int | None
    certainty: float
    log_odds: float | None
    offset: float
    coverage: float


def rule_lines(labels: tuple[np.ndarray, int], lum: np.ndarray, p_net: np.ndarray, rect: Rect) -> list[RuleLine]:
    """The rule pieces of `labels` (`rules.rule_labels(lum)`) in `rect`'s frame, pooled into lines.

    A piece's family is the direction its stroke runs: horizontal when the ink runs through its px (ink as
    `rules.rule_labels` takes it) are longer, in the median, along the page's rows than along its columns (a tie:
    horizontal, as `rule_labels` numbers a px of both families). Its own extent cannot tell: where two rules cross
    a double rule, `rule_labels` leaves the crossing rule's piece between the two (as long across as the gap, as
    thick as the rule), and taken by its extent that piece would join the double rule's two lines into one. Per
    family, pieces whose across ranges (the medians of their per-column outer and inner faces) overlap, taken in
    across order, are one line. `p_net` (3, h, w): the network's chances. Order: horizontal lines then vertical,
    each by across position."""
    lab, _ = labels
    ink_all = 1.0 - np.asarray(lum, np.float64)
    out_all = open_chance(np.asarray(p_net[1], np.float64) + np.asarray(p_net[2], np.float64), np.asarray(p_net).dtype)
    stroke = ink_all > rules.INK
    run_row, run_col = _run_lengths(stroke, 1), _run_lengths(stroke, 0)
    cv = Canvas.page(rect.phi, *rect.shape)
    pieces = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        if sl is None:
            continue
        ys, xs = np.nonzero(lab[sl] == i + 1)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        u, v = cv.uv(xs, ys)
        horizontal = bool(np.median(run_row[ys, xs]) >= np.median(run_col[ys, xs]))
        along, across = (u, v) if horizontal else (v, u)
        col = np.rint(along).astype(np.int64)
        cols, lo, hi = _per_column(col, across - 0.5, across + 0.5)
        ink = ink_all[ys, xs]
        pieces.append(dict(horizontal=horizontal, cols=cols, lo=lo, hi=hi, a=float(np.median(lo)),
                           b=float(np.median(hi)), ink=float(ink.sum()), out=float((ink * out_all[ys, xs]).sum()),
                           n=i))
    lines = []
    for fam in (True, False):
        group = sorted((q for q in pieces if q["horizontal"] == fam), key=lambda q: (q["a"], q["b"], q["n"]))
        cur, top = [], -math.inf
        for q in group + [None]:
            if q is not None and cur and q["a"] <= top:
                cur.append(q)
                top = max(top, q["b"])
                continue
            if cur:
                cols, lo, hi = _per_column(np.concatenate([c["cols"] for c in cur]),
                                           np.concatenate([c["lo"] for c in cur]),
                                           np.concatenate([c["hi"] for c in cur]))
                ink = sum(c["ink"] for c in cur)
                reading = sum(c["out"] for c in cur) / ink if ink > 0 else 0.0
                lines.append(RuleLine(fam, cols, lo, hi, float(reading), float(ink)))
            if q is not None:
                cur, top = [q], q["b"]
    return lines


def open_chance(q: np.ndarray, dtype) -> np.ndarray:
    """The chances `q` (held in float type `dtype`) clipped to the open interval (0, 1) as that type represents it:
    [epsneg, 1 - epsneg], epsneg the gap below 1 in `dtype` (float64 for a non-float type). Computational: a chance
    stored as exactly 0 or 1 is one rounded there from within that gap, so this moves no chance by more than the
    rounding that made it; it keeps every reading strictly between 0 and 1, so that no single reading vetoes a
    candidate (a factor 1 - cov r of exactly 0 in `snap_edge` or the arc strokes would make every candidate
    outward of that rule impossible, whatever the rest of the evidence)."""
    dt = np.dtype(dtype) if np.issubdtype(np.dtype(dtype), np.floating) else np.dtype(np.float64)
    tol = float(np.finfo(dt).epsneg)
    return np.clip(q, tol, 1.0 - tol)


def _run_lengths(mask: np.ndarray, axis: int) -> np.ndarray:
    """Int32, per px of `mask` the length of the run of True px through it along `axis` (1: along a row, 0: along a
    column); 0 off the mask."""
    m = mask if axis == 1 else mask.T
    h, w = m.shape
    padded = np.zeros((h, w + 1), bool)  # a False column ends every row's last run
    padded[:, :w] = m
    flat = padded.ravel()
    start = flat & ~np.r_[False, flat[:-1]]
    ids = np.cumsum(start, dtype=np.int32) * flat  # a page holds fewer than 2^31 runs
    out = np.bincount(ids)[ids].astype(np.int32) * flat
    out = out.reshape(h, w + 1)[:, :w]
    return np.ascontiguousarray(out if axis == 1 else out.T)


def _per_column(col: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """(cols, least lo, greatest hi) per distinct column."""
    order = np.lexsort((lo, col))
    col, lo, hi = col[order], lo[order], hi[order]
    cols, start = np.unique(col, return_index=True)
    return cols, np.minimum.reduceat(lo, start), np.maximum.reduceat(hi, start)


def _in_span(cols: np.ndarray, span: tuple[float, float]) -> np.ndarray:
    return (cols >= math.ceil(span[0])) & (cols <= math.floor(span[1]))


def snap_edge(fitted: float, inward: int, span: tuple[float, float], lines: list[RuleLine], horizontal: bool,
              family: Family, edge: float | None, edge_share: float) -> EdgeChoice | None:
    """The candidate a side (or an edge) at across coordinate `fitted` snaps to, over the along `span` (lo, hi):
    every line of the `horizontal` family with ink in the span, and the page edge at across coordinate `edge` when
    given. Scores as in the module docstring, compared in logs; ties go to the first (lines in order, then the page
    edge). None when there is no candidate at all. When every candidate is impossible under the model (all scores
    -inf), the page edge at certainty `edge_share` and no log odds, or None when no page edge is offered."""
    n_span = math.floor(span[1]) - math.ceil(span[0]) + 1
    cands = []  # (kind, inner, line index, coverage, offset, log prior x coverage x likelihood)
    if n_span > 0:
        for k, ln in enumerate(lines):
            if ln.horizontal != horizontal:
                continue
            m = _in_span(ln.cols, span)
            if not m.any():
                continue
            cov = float(m.sum()) / n_span
            inner = float(np.median((ln.inner_max if inward > 0 else ln.inner_min)[m]))
            off = inward * (fitted - inner)
            with np.errstate(divide="ignore"):
                base = math.log1p(-edge_share) + math.log(cov) + float(family.logpdf(off))
            cands.append(("rule", inner, k, cov, off, base))
    if edge is not None:
        off = inward * (fitted - edge)
        with np.errstate(divide="ignore"):
            base = float(np.log(edge_share)) + float(family.logpdf(off))
        cands.append(("page edge", float(edge), None, 1.0, off, base))
    if not cands:
        return None
    rules_ = [(c[1], c[3], lines[c[2]].reading) for c in cands if c[0] == "rule"]
    score = np.empty(len(cands))
    for i, (_, inner, _, _, _, base) in enumerate(cands):
        # the same-family lines inward of this candidate: the chance that each, kept between it and the map, is map
        keep = sum(math.log1p(-cov * r) if cov * r < 1 else -math.inf
                   for pos, cov, r in rules_ if inward * (pos - inner) > 0)
        score[i] = base + keep
    total = logsumexp(score)
    if not np.isfinite(total):
        # every candidate impossible under the model (no posterior: 0/0); never NaN. A side takes the page edge at
        # its prior share, with nothing weighed against it; an edge with no page edge offered has no candidate
        if edge is None:
            return None
        return EdgeChoice("page edge", float(edge), None, float(edge_share), None, inward * (fitted - edge), 1.0)
    best = int(np.argmax(score))
    post = float(np.exp(score[best] - total))
    log_odds = None
    if len(cands) > 1:
        log_odds = float(score[best] - np.max(np.delete(score, best)))
    kind, inner, line, cov, off, _ = cands[best]
    return EdgeChoice(kind, inner, line, post, log_odds, off, cov)


def fit_rule_edge(line: RuleLine, inward: int, span: tuple[float, float]) -> tuple[float, float, float]:
    """(c0, c1, c2): the least-squares quadratic across = c0 + c1 a + c2 a^2 in the along coordinate a of the line's
    per-column inner edge (`inner_max` for inward +1, `inner_min` for -1) over its columns in `span` (all its columns
    if none lie in it). Solved in a centred, scaled coordinate and expanded exactly (computational: conditioning);
    fewer than three columns give the least-norm solution there (a flat or straight edge)."""
    m = _in_span(line.cols, span)
    if not m.any():
        m = np.ones(len(line.cols), bool)
    a = line.cols[m].astype(np.float64)
    y = (line.inner_max if inward > 0 else line.inner_min)[m].astype(np.float64)
    a0 = float(a.mean())
    s = max(float(np.abs(a - a0).max()), 1.0)  # computational: the scale of the centred coordinate (any > 0)
    t = (a - a0) / s
    d0, d1, d2 = np.linalg.lstsq(np.column_stack([np.ones_like(t), t, t * t]), y, rcond=None)[0]
    c2 = d2 / s ** 2
    c1 = d1 / s - 2 * d2 * a0 / s ** 2
    c0 = d0 - d1 * a0 / s + d2 * a0 ** 2 / s ** 2
    return float(c0), float(c1), float(c2)


def page_edge_across(rect: Rect, side: str, span: tuple[float, float]) -> float:
    """The page edge's across coordinate behind `side`: per integer column of the span, where the across line through
    it leaves the page (faces 0..w, 0..h) on the side's outward end; the median over the span (the span's middle if
    it holds no integer column)."""
    h, w = rect.shape
    cv = Canvas.page(rect.phi, h, w)
    lo_c, hi_c = math.ceil(span[0]), math.floor(span[1])
    a = np.arange(lo_c, hi_c + 1, dtype=np.float64) if hi_c >= lo_c else np.array([(span[0] + span[1]) / 2.0])
    horizontal = side in ("top", "bottom")
    # page position of (along a, across t) = P0(a) + t D
    if horizontal:
        x0, y0 = cv.xy(a, 0.0)
        dx, dy = -cv.sn, cv.c
    else:
        x0, y0 = cv.xy(0.0, a)
        dx, dy = cv.c, cv.sn
    lo, hi = np.full(len(a), -np.inf), np.full(len(a), np.inf)
    for p0, d, size in ((x0, dx, w), (y0, dy, h)):
        if d == 0:
            continue
        t1, t2 = (0.0 - p0) / d, (size - p0) / d
        lo, hi = np.maximum(lo, np.minimum(t1, t2)), np.minimum(hi, np.maximum(t1, t2))
    return float(np.median(lo if INWARD[side] > 0 else hi))


def snap_frame(fit: RectFit, lines: list[RuleLine], model: BorderModel,
               shape: tuple[int, int]) -> tuple[Frame, dict[str, EdgeChoice]]:
    """The frame of the fitted rectangle with each side snapped (`snap_edge` with the measured `fit_side` family and
    `edge_share`, the page edge always offered) and, on a rule, following that rule's inner edge (`fit_rule_edge`)
    converted exactly to the `Frame` side: with m, hw the middle and half length of the side between its neighbours'
    lines (`Lines.ends`, as `Lines.bound` takes them), bow = -c2 hw^2, slope = c1 + 2 c2 m, beta = q(m) - bow in the
    side's inward coordinate. The ends move with the neighbours' betas, so this repeats until the betas repeat
    exactly (computational). A page-edge side has offset 0. `phi` is the rectangle's, or 0 when no side is on a
    rule. A rule side whose offset comes out at or beyond the page edge is the page edge (offset 0, its choice's kind
    "page edge", at the page edge's position, with the rule's posterior); with no side left on a rule, `phi` is 0."""
    h, w = shape
    rect = fit.rect
    choices, quad = {}, {}
    for s in SIDES:
        inward, span = INWARD[s], rect.ends(s)
        edge = page_edge_across(rect, s, span)
        ch = snap_edge(inward * rect.beta[s], inward, span, lines, s in ("top", "bottom"), model.fit_side, edge,
                       model.edge_share)
        choices[s] = ch
        if ch.kind == "rule":
            c0, c1, c2 = fit_rule_edge(lines[ch.line], inward, span)
            quad[s] = (inward * c0, inward * c1, inward * c2)  # in the side's inward coordinate e
    if not quad:
        return Frame(), choices
    phi = rect.phi
    cosp = math.cos(math.radians(phi))
    fr = Frame(phi)
    for s in quad:
        fr.offset[s] = rect.beta[s] + cosp * half(s, h, w)
    seen = set()
    while True:
        g = Lines(fr, h, w)
        state = tuple(g.beta[s] for s in SIDES)
        if state in seen:
            break
        seen.add(state)
        for s, (c0, c1, c2) in quad.items():
            lo, hi = g.ends(s)
            m, hw = (lo + hi) / 2.0, max((hi - lo) / 2.0, 1.0)  # as `Lines.bound` takes them
            bow = -c2 * hw * hw
            slope = c1 + 2 * c2 * m
            beta = c0 + c1 * m + c2 * m * m - bow
            fr.offset[s] = g.offset_of(s, beta)
            fr.tilt[s] = math.degrees(math.atan(slope))
            fr.bow[s] = bow
    for s in quad:
        if fr.framed(s):
            continue
        # the rule's inner edge lies at or beyond the page edge: `Frame` cuts nothing there (offset 0), so the side is
        # the page edge, and its choice says so (its posterior is the rule's: the chance of this cut)
        fr.offset[s], fr.tilt[s], fr.bow[s] = 0.0, 0.0, 0.0
        inward, span = INWARD[s], rect.ends(s)
        edge = page_edge_across(rect, s, span)
        choices[s] = dataclasses.replace(choices[s], kind="page edge", position=edge, line=None,
                                         offset=inward * (inward * rect.beta[s] - edge), coverage=1.0)
    if not any(fr.framed(s) for s in SIDES):
        return Frame(), choices
    return fr, choices
