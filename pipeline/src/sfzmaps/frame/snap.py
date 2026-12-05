"""Each side of the fitted rectangle onto a printed rule or the page edge (design spec section 3).

A side is a printed line or the page edge: blank paper never moves it (owner, 2026-12-03). The candidates for a side
are the straight rule lines of its family (`rules.rule_labels`' pieces seen in the rectangle's frame, the pieces
lying on one line pooled) and the page edge. Each gets a score from measured numbers only:

- a rule k: (1 - edge share) x cov_k x family(off_k) x prod_j (1 - cov_j r_j);
- the page edge: edge share x family(off_edge) x prod_j (1 - cov_j r_j);

with `cov` the share of the side's span its ink covers, `off` the fitted side's offset inward of the candidate's
inner edge, `family` the measured spread of the fitted side about the labelled side (with the measured chance
`side_off` that the network's edge says nothing here, the mixture (1 - side_off) family(off) + side_off / the page's
size across the side, design 1b), the edge share the measured
share of sides that are the page edge, and the product over the same-family lines j that overlap the span and lie
between the candidate and the map, `r_j` j's reading as outside: the chance that the rules the candidate would keep
between itself and the map are map (label rule 1, "the edge lies between the innermost rule and the first map ink",
as a probability: "nearly tied, the one nearer the map wins", with no cut-off). "Between the candidate and the map"
is inward of the candidate and short of the opposite side: the map ends there, so the opposite side's own rules and
anything beyond them are never charged (with the learned chances a frame rule reads about 1, and charging it made
every candidate but the far frame rule pay about 10 nats for it, 1935 p06). For a side the opposite side is the
fitted rectangle's (`_side_args`), the one place the side step knows it before the sides are paired; for a box edge
it is the frame's (`corners._box`), and a box edge's candidates are only the lines strictly between its corner's side
and that opposite side (a box lies inside the frame). The posterior is the score over the
sum; the best candidate wins and its posterior is the side's certainty (owner rule: probabilities with measured
spreads, no thresholds, windows or limits).

A line's reading is taken from the learned chances (`learned.apply`), not from the network's raw chances: the
network under-reads whole printed rules, and `learned` measured how far on the training sheets (its rule curve, a
logistic on the rule's raw reading and length fitted to the share of the rule's ink the labels call frame or box).
`learned.apply` gives every px of a `rules.rule_labels` piece its piece's calibrated chance, so a line pooled from
those pieces reads as the ink-weighted mean over its pieces of the chance that the piece's ink is frame or box: the
quantity that curve was fitted to predict.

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
OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}


@dataclass(frozen=True)
class RuleLine:
    """One printed straight line in the rectangle's frame: `horizontal` (top/bottom family) or not; per along column
    `cols` (int px, ascending, each once) the least and greatest across coordinate of its ink (`inner_min`,
    `inner_max`: the ink px's outer and inner faces); `reading` the ink-weighted mean of p1 + p2 of the chances it was
    read from (`rule_lines`' `p_read`: the learned chances) over its px (each strictly between 0 and 1,
    `open_chance`); `ink` its summed ink (1 - lum)."""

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


def rule_lines(labels: tuple[np.ndarray, int], lum: np.ndarray, p_read: np.ndarray, rect: Rect) -> list[RuleLine]:
    """The rule pieces of `labels` (`rules.rule_labels(lum)`) in `rect`'s frame, pooled into lines.

    A piece's family is the direction its stroke runs: horizontal when the ink runs through its px (ink as
    `rules.rule_labels` takes it) are longer, in the median, along the page's rows than along its columns (a tie:
    horizontal, as `rule_labels` numbers a px of both families). Its own extent cannot tell: where two rules cross
    a double rule, `rule_labels` leaves the crossing rule's piece between the two (as long across as the gap, as
    thick as the rule), and taken by its extent that piece would join the double rule's two lines into one. Per
    family, pieces whose across ranges (the medians of their per-column outer and inner faces) overlap, taken in
    across order, are one line. `p_read` (3, h, w): the chances each line's reading is taken from, the learned
    chances (`learned.apply` with these `labels`: every px of a piece its piece's calibrated chance of being frame
    or box, see the module), not the network's raw chances. Order: horizontal lines then vertical, each by across
    position."""
    lab, _ = labels
    ink_all = 1.0 - np.asarray(lum, np.float64)
    out_all = open_chance(np.asarray(p_read[1], np.float64) + np.asarray(p_read[2], np.float64),
                          np.asarray(p_read).dtype)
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


@dataclass(frozen=True)
class Candidate:
    """One candidate of a side (or an edge), as `side_candidates` scores it: `kind` "rule" or "page edge"; `inner`
    its inner edge's across coordinate (as `EdgeChoice.position`); `line` its index in the lines given (None for the
    page edge); `coverage` the share of the span its ink covers (1 for the page edge); `offset` the fitted side's
    offset inward of it (px); `score` its log score (module docstring, with the network's edge allowed to be off)."""

    kind: str
    inner: float
    line: int | None
    coverage: float
    offset: float
    score: float


def _distance(family: Family, off: float, off_share: float, extent: float) -> float:
    """The log density of the fitted side lying `off` px inward of a candidate (design 1b): the measured `family`
    (the network's edge is right) beside, with chance `off_share`, the uniform over the page's `extent` px across the
    side (the network's edge says nothing here). With `off_share` 0 exactly `family.logpdf(off)`."""
    with np.errstate(divide="ignore"):
        return float(np.logaddexp(math.log1p(-off_share) + float(family.logpdf(off)),
                                  float(np.log(off_share)) - math.log(extent)))


def side_candidates(fitted: float, inward: int, span: tuple[float, float], lines: list[RuleLine], horizontal: bool,
                    family: Family, edge: float | None, edge_share: float, off_share: float, extent: float, *,
                    opposite: float, own: float | None = None) -> list[Candidate]:
    """Every candidate a side (or an edge) at across coordinate `fitted` may snap to, over the along `span` (lo, hi),
    each with its log score: every line of the `horizontal` family with ink in the span (in the lines' order), then
    the page edge at across coordinate `edge` when given. Scores as in the module docstring, the distance term
    `_distance` (the network's edge off with chance `off_share`, uniform over `extent` px). `opposite`: the across
    coordinate of the opposite side (a side's: the fitted rectangle's; a box edge's: the frame's); a candidate is
    charged only for the lines strictly inward of it and strictly short of `opposite` (between it and the map).
    `own`: for a box edge, the across coordinate of its corner's side: only the candidates whose ink lies strictly
    between `own` and `opposite` are offered, the face toward `own` inward of it and the face toward `opposite` (the
    inner edge) short of it (a box lies inside the frame; the side on its own rule lies on that rule's inner face, so
    the rule's ink is at or outward of the side however its faces scatter; None: every candidate, as for a side). A
    line's position is its inner edge as seen from this side (the median over the span). Empty when there is no
    candidate."""
    n_span = math.floor(span[1]) - math.ceil(span[0]) + 1
    cands = []  # (kind, inner, line index, coverage, offset, log prior x coverage x likelihood, outer)
    if n_span > 0:
        for k, ln in enumerate(lines):
            if ln.horizontal != horizontal:
                continue
            m = _in_span(ln.cols, span)
            if not m.any():
                continue
            cov = float(m.sum()) / n_span
            inner = float(np.median((ln.inner_max if inward > 0 else ln.inner_min)[m]))
            outer = float(np.median((ln.inner_min if inward > 0 else ln.inner_max)[m]))
            off = inward * (fitted - inner)
            with np.errstate(divide="ignore"):
                base = math.log1p(-edge_share) + math.log(cov) + _distance(family, off, off_share, extent)
            cands.append(("rule", inner, k, cov, off, base, outer))
    if edge is not None:
        off = inward * (fitted - edge)
        with np.errstate(divide="ignore"):
            base = float(np.log(edge_share)) + _distance(family, off, off_share, extent)
        cands.append(("page edge", float(edge), None, 1.0, off, base, float(edge)))
    rules_ = [(c[1], c[3], lines[c[2]].reading) for c in cands if c[0] == "rule"]
    out = []
    for kind, inner, line, cov, off, base, outer in cands:
        if own is not None and not (inward * (outer - own) > 0 and inward * (opposite - inner) > 0):
            continue  # a box edge's ink reaching its corner's side (that side's own rule or beyond) or the opposite's
        # the same-family lines between this candidate and the map (inward of it, short of the opposite side): the
        # chance that each, kept between it and the map, is map
        keep = sum(math.log1p(-c * r) if c * r < 1 else -math.inf
                   for pos, c, r in rules_ if inward * (pos - inner) > 0 and inward * (opposite - pos) > 0)
        out.append(Candidate(kind, inner, line, cov, off, float(base + keep)))
    return out


def spacing(a: Candidate, b: Candidate, side_a: str, rect: Rect) -> float:
    """The distance (px) between the frame lines of `a`, a candidate of `side_a`, and `b`, one of the opposite side
    (left/right or top/bottom), along `rect`'s own axis: positive when the frame between them is open. Both inner
    positions are across coordinates of `rect`'s frame (`Canvas.page(rect.phi, ...)`, as `candidates_of` gives
    them), and a side keeps e - beta >= 0 with e = inward x across, so the size -(beta_a + beta_b) is
    inward_a x (b - a)."""
    del rect  # the positions are already in its frame
    return INWARD[side_a] * (b.inner - a.inner)


def snap_edge(fitted: float, inward: int, span: tuple[float, float], lines: list[RuleLine], horizontal: bool,
              family: Family, edge: float | None, edge_share: float, off_share: float = 0.0,
              extent: float = 1.0, *, opposite: float, own: float | None = None) -> EdgeChoice | None:
    """The candidate a side (or an edge) at across coordinate `fitted` snaps to, over the along `span` (lo, hi):
    the best of `side_candidates` (the network's edge off with chance `off_share`, uniform over `extent` px; 0: never
    off; `opposite` and `own` as there). Ties go to the first (lines in order, then the page edge). None when there
    is no candidate at all. When
    every candidate is impossible under the model (all scores -inf), the page edge at certainty `edge_share` and no
    log odds, or None when no page edge is offered."""
    cands = side_candidates(fitted, inward, span, lines, horizontal, family, edge, edge_share, off_share, extent,
                            opposite=opposite, own=own)
    if not cands:
        return None
    score = np.array([c.score for c in cands])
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
    c = cands[best]
    return EdgeChoice(c.kind, c.inner, c.line, post, log_odds, c.offset, c.coverage)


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


def _side_args(fit: RectFit, lines: list[RuleLine], model: BorderModel, shape: tuple[int, int],
               s: str) -> tuple[tuple, dict]:
    """`side_candidates`' arguments for side `s` of the fitted rectangle as `snap_frame` offers them, (positional,
    keyword): the side's span between its neighbours, the page edge behind it, the measured `fit_side`, `edge_share`
    and `side_off`, the page's size across the side (its height for top and bottom, its width for left and right: the
    extent of `side_off`'s uniform as `measure` fitted it), and the opposite side: the fitted rectangle's (each
    side's candidates are scored before the sides are paired, so the fitted rectangle is where the side step knows
    the opposite side to lie), its across coordinate in this side's frame as `spacing` takes a pair's."""
    rect = fit.rect
    inward, span = INWARD[s], rect.ends(s)
    edge = page_edge_across(rect, s, span)
    horizontal = s in ("top", "bottom")
    o = OPPOSITE[s]
    return ((inward * rect.beta[s], inward, span, lines, horizontal, model.fit_side, edge, model.edge_share,
             model.side_off, float(shape[0] if horizontal else shape[1])), dict(opposite=INWARD[o] * rect.beta[o]))


def candidates_of(fit: RectFit, lines: list[RuleLine], model: BorderModel,
                  shape: tuple[int, int]) -> dict[str, list[Candidate]]:
    """Each side's candidates with their log scores (`side_candidates`), as `snap_frame` offers them."""
    out = {}
    for s in SIDES:
        args, kw = _side_args(fit, lines, model, shape, s)
        out[s] = side_candidates(*args, **kw)
    return out


def snap_frame(fit: RectFit, lines: list[RuleLine], model: BorderModel, shape: tuple[int, int],
               chosen: dict[str, EdgeChoice] | None = None) -> tuple[Frame, dict[str, EdgeChoice]]:
    """The frame of the fitted rectangle with each side snapped (`snap_edge` with the measured `fit_side` family,
    `edge_share` and `side_off` over the page's size across the side, the page edge always offered; with `chosen`,
    each side takes its choice there instead) and, on a rule, following that rule's inner edge (`fit_rule_edge`)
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
        if chosen is not None:
            ch = chosen[s]
        else:
            args, kw = _side_args(fit, lines, model, shape, s)
            ch = snap_edge(*args, **kw)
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
