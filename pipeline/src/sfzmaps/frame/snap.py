"""Snap each side of the fitted rectangle onto a printed rule or the page edge.

Candidates for a side: the rule lines of its family (`rules.rule_labels` pieces pooled per line) and the page edge.
Score of rule k:  (1 - e) * g1(x_k) / g0(x_k) * f(off_k) * prod_j (1 - cov_j * r_j)
Score of the edge:      e * f(off_edge) * prod_j (1 - cov_j * r_j)
  e: share of sides on the page edge (`edge_share`); x = `spreads.logit_cover` of the columns of the side's span the
  line covers; g1, g0: x's density for a side's frame rule and for any other line in the span (`cover_frame`,
  `cover_other`); cov: the covered share; off: fitted side's offset inward of the candidate's inner face;
  f(off) = (1 - s) fit_side(off) + s / extent, with s = `side_off` (the network's edge says nothing) and extent the
  page's size across the side; r_j: line j's reading on the learned chances (`learned.apply`); j runs over the
  same-family lines between the candidate and the map (inward of it and short of the opposite side). Every number:
  `measure.fit_border_model`; a family it could not fit (no ruled training side) adds no evidence.
`year` pairs opposite sides from these scores; a box edge takes its best candidate (`snap_edge`). A side on a rule
runs through the rule's inner face with the slope and bow of their Gaussian posterior, the prior the labelled sides
about the network's rectangle and the evidence the rule's own fit, spread for its length (`fit_rule_edge`,
`snap_frame`); a side on the page edge has offset 0.

Coordinates: the rectangle's frame (`Canvas.page(rect.phi, h, w)`); for top/bottom along = u, across = v, for
left/right along = v, across = u; inward = +1 top/left, -1 bottom/right. A px of ink covers its centre +- 1/2 across.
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
from sfzmaps.frame.spreads import BorderModel, Family, logit_cover

INWARD = {"top": 1, "bottom": -1, "left": 1, "right": -1}
OPPOSITE = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}


@dataclass(frozen=True)
class RuleLine:
    """One printed straight line in the rectangle's frame.

    `horizontal`: top/bottom family. Per along column `cols` (int, ascending, unique): `inner_min`, `inner_max` the
    least and greatest across coordinate of its ink faces. `reading`: ink-weighted mean of p1 + p2 over its px,
    strictly inside (0, 1)."""

    horizontal: bool
    cols: np.ndarray
    inner_min: np.ndarray
    inner_max: np.ndarray
    reading: float


@dataclass(frozen=True)
class EdgeChoice:
    """The chosen candidate of a side or box edge.

    `kind`: "rule" or "page edge". `position`: inner face's across coordinate (median over the span). `line`: index
    in the lines given, None for the page edge. `certainty`: posterior. `log_odds`: log score less the runner-up's;
    None with one candidate (consumers use logit(certainty)). `offset`: fitted side's px inward of it. `coverage`:
    share of the span its ink covers (1 for the page edge)."""

    kind: str
    position: float
    line: int | None
    certainty: float
    log_odds: float | None
    offset: float
    coverage: float


def rule_lines(labels: tuple[np.ndarray, int], lum: np.ndarray, p_read: np.ndarray, rect: Rect) -> list[RuleLine]:
    """The rule pieces of `labels` (`rules.rule_labels(lum)`) in `rect`'s frame, pooled into lines.

    A piece is horizontal when the median ink run through its px is at least as long along rows as along columns (its
    extent would merge a double rule through the crossing rule's piece between them). Per family, pieces whose across
    ranges (medians of their per-column faces) overlap, in across order, form one line. `p_read` (3, h, w): the learned
    chances (`learned.apply` with these `labels`). Returns horizontal lines then vertical, each in across order."""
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
                lines.append(RuleLine(fam, cols, lo, hi, float(reading)))
            if q is not None:
                cur, top = [q], q["b"]
    return lines


def open_chance(q: np.ndarray, dtype) -> np.ndarray:
    """`q` clipped to [epsneg, 1 - epsneg] of float type `dtype` (float64 for a non-float type).

    Keeps every reading strictly inside (0, 1) so no factor 1 - cov r is exactly 0 and no single rule vetoes every
    candidate beyond it; moves no chance by more than its rounding."""
    dt = np.dtype(dtype) if np.issubdtype(np.dtype(dtype), np.floating) else np.dtype(np.float64)
    tol = float(np.finfo(dt).epsneg)
    return np.clip(q, tol, 1.0 - tol)


def _run_lengths(mask: np.ndarray, axis: int) -> np.ndarray:
    """Int32 per px: length of the run of True through it along `axis` (1: rows, 0: columns); 0 off the mask."""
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
    """One scored candidate of a side or box edge: fields as `EdgeChoice` (`inner` is its `position`), and `score`
    its log score (module docstring)."""

    kind: str
    inner: float
    line: int | None
    coverage: float
    offset: float
    score: float


def _distance(family: Family, off: float, off_share: float, extent: float) -> float:
    """log f(off): log((1 - off_share) family(off) + off_share / extent)."""
    with np.errstate(divide="ignore"):
        return float(np.logaddexp(math.log1p(-off_share) + float(family.logpdf(off)),
                                  float(np.log(off_share)) - math.log(extent)))


def cover_ratio(k: int, n: int, cover: tuple[Family, Family]) -> float:
    """log g1(x) - log g0(x), x = `spreads.logit_cover(k, n)`: a line covering k of the span's n columns, the density
    of a side's frame rule over that of any other line in the span (`cover` = (g1, g0), `BorderModel.cover_frame`,
    `cover_other`). 0 when either is None (the training labels had no ruled side: no coverage evidence)."""
    if cover[0] is None or cover[1] is None:
        return 0.0
    x = logit_cover(k, n)
    return float(cover[0].logpdf(x) - cover[1].logpdf(x))


def side_candidates(fitted: float, inward: int, span: tuple[float, float], lines: list[RuleLine], horizontal: bool,
                    family: Family, edge: float | None, edge_share: float, off_share: float, extent: float, *,
                    opposite: float, cover: tuple[Family, Family]) -> list[Candidate]:
    """Every candidate for a side at across coordinate `fitted` over the along `span` (lo, hi), scored as in the
    module docstring.

    Candidates: each `horizontal`-family line with ink in the span (in `lines` order), then the page edge at `edge`
    if given. `opposite`: across coordinate of the opposite side; only lines strictly between a candidate and it are
    charged. `cover`: (g1, g0) for `cover_ratio`. Empty when there is no candidate."""
    n_span = math.floor(span[1]) - math.ceil(span[0]) + 1
    cands = []  # (kind, inner, line index, coverage, offset, log prior x coverage ratio x likelihood)
    if n_span > 0:
        for k, ln in enumerate(lines):
            if ln.horizontal != horizontal:
                continue
            m = _in_span(ln.cols, span)
            if not m.any():
                continue
            covered = int(m.sum())
            inner = float(np.median((ln.inner_max if inward > 0 else ln.inner_min)[m]))
            off = inward * (fitted - inner)
            with np.errstate(divide="ignore"):
                base = (math.log1p(-edge_share) + cover_ratio(covered, n_span, cover)
                        + _distance(family, off, off_share, extent))
            cands.append(("rule", inner, k, covered / n_span, off, base))
    if edge is not None:
        off = inward * (fitted - edge)
        with np.errstate(divide="ignore"):
            base = float(np.log(edge_share)) + _distance(family, off, off_share, extent)
        cands.append(("page edge", float(edge), None, 1.0, off, base))
    rules_ = [(c[1], c[3], lines[c[2]].reading) for c in cands if c[0] == "rule"]
    out = []
    for kind, inner, line, cov, off, base in cands:
        keep = sum(math.log1p(-c * r) if c * r < 1 else -math.inf
                   for pos, c, r in rules_ if inward * (pos - inner) > 0 and inward * (opposite - pos) > 0)
        out.append(Candidate(kind, inner, line, cov, off, float(base + keep)))
    return out


def spacing(a: Candidate, b: Candidate, side_a: str) -> float:
    """Px between candidate `a` of `side_a` and candidate `b` of the opposite side, positive when the frame between
    them is open: INWARD[side_a] * (b.inner - a.inner)."""
    return INWARD[side_a] * (b.inner - a.inner)


def snap_edge(fitted: float, inward: int, span: tuple[float, float], lines: list[RuleLine], horizontal: bool,
              family: Family, edge_share: float, *, opposite: float,
              cover: tuple[Family, Family]) -> EdgeChoice | None:
    """A box edge's best rule: `side_candidates` with no page edge and `side_off` 0; ties go to the first line.

    None when there is no candidate or every score is -inf."""
    cands = side_candidates(fitted, inward, span, lines, horizontal, family, None, edge_share, 0.0, 1.0,
                            opposite=opposite, cover=cover)
    if not cands:
        return None
    score = np.array([c.score for c in cands])
    total = logsumexp(score)
    if not np.isfinite(total):
        return None
    best = int(np.argmax(score))
    post = float(np.exp(score[best] - total))
    log_odds = None
    if len(cands) > 1:
        log_odds = float(score[best] - np.max(np.delete(score, best)))
    c = cands[best]
    return EdgeChoice(c.kind, c.inner, c.line, post, log_odds, c.offset, c.coverage)


def _posterior(piece: float | None, piece_sd: float | None, prior: float, prior_sd: float | None) -> float:
    """The Gaussian posterior mean of a value seen as `piece` (spread `piece_sd`; None: not seen) with prior
    N(`prior`, `prior_sd`). A spread the training labels could not measure (None) leaves the piece alone."""
    if piece is None:
        return prior
    if piece_sd is None or prior_sd is None:
        return piece
    w = prior_sd ** 2 / (prior_sd ** 2 + piece_sd ** 2)
    return w * piece + (1.0 - w) * prior


def _piece_sd(law: tuple[float, float] | None, n: int) -> float | None:
    """sd(n) = exp(a + b log n) of `law` (a, b); None without one."""
    return None if law is None else math.exp(law[0] + law[1] * math.log(n))


def fit_rule_edge(line: RuleLine, inward: int, span: tuple[float, float],
                  model: BorderModel) -> tuple[float, float, float]:
    """(c0, c1, c2) of the side across = c0 + c1 a + c2 a^2 on the line's inner face.

    Inner face: `inner_max` for inward +1, `inner_min` for -1, over its L columns in `span` (all columns if none
    are). With m, hw the span's middle and half length, the side's slope (at m) and bow (across px at m) are each the
    Gaussian posterior (`_posterior`) of
      piece: slope of a line fit (L >= 2), bow -c2' hw^2 of a quadratic fit (L >= 3), spreads sd(L) =
        exp(a + b log L) (`model.piece_slope`, `piece_bow`);
      prior: the labelled sides about the network's rectangle, inward * mean and sd (`model.side_slope`, `side_bow`;
        stored inward, here across).
    The side runs through the face's mean (a_bar, y_bar): q(a) = y_bar + slope (a - a_bar) + c2 ((a - m)^2 -
    (a_bar - m)^2), c2 = -bow / hw^2. A prior or spread the labels could not measure (None) is left out: the prior
    mean is then 0 (the rectangle, no bow) and the piece's own fit stands."""
    m = _in_span(line.cols, span)
    if not m.any():
        m = np.ones(len(line.cols), bool)
    a = line.cols[m].astype(np.float64)
    y = (line.inner_max if inward > 0 else line.inner_min)[m].astype(np.float64)
    n = len(a)
    mid, hw = (span[0] + span[1]) / 2.0, max((span[1] - span[0]) / 2.0, 1.0)
    slope_piece = float(np.polyfit(a, y, 1)[0]) if n >= 2 else None
    bow_piece = float(-np.polyfit(a - mid, y, 2)[0] * hw * hw) if n >= 3 else None
    (sm, ssd), (bm, bsd) = model.side_slope or (0.0, None), model.side_bow or (0.0, None)
    slope = _posterior(slope_piece, _piece_sd(model.piece_slope, n), inward * sm, ssd)
    bow = _posterior(bow_piece, _piece_sd(model.piece_bow, n), inward * bm, bsd)
    c2 = -bow / (hw * hw)
    a_bar, y_bar = float(a.mean()), float(y.mean())
    c1 = slope - 2.0 * c2 * mid
    c0 = y_bar - c1 * a_bar - c2 * a_bar * a_bar
    return float(c0), float(c1), float(c2)


def page_edge_across(rect: Rect, side: str, span: tuple[float, float]) -> float:
    """Across coordinate where the page (faces 0..w, 0..h) ends behind `side`: median over the span's integer
    columns (its middle if it has none)."""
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
    """`side_candidates`' (args, kwargs) for side `s`: span between its neighbours, page edge behind it, the model's
    `fit_side`, `edge_share`, `side_off`, extent (page height for top/bottom, width for left/right), the fitted
    rectangle's opposite side and the coverage families."""
    rect = fit.rect
    inward, span = INWARD[s], rect.ends(s)
    edge = page_edge_across(rect, s, span)
    horizontal = s in ("top", "bottom")
    o = OPPOSITE[s]
    return ((inward * rect.beta[s], inward, span, lines, horizontal, model.fit_side, edge, model.edge_share,
             model.side_off, float(shape[0] if horizontal else shape[1])),
            dict(opposite=INWARD[o] * rect.beta[o], cover=(model.cover_frame, model.cover_other)))


def candidates_of(fit: RectFit, lines: list[RuleLine], model: BorderModel,
                  shape: tuple[int, int]) -> dict[str, list[Candidate]]:
    """Each side's scored candidates (`side_candidates`)."""
    out = {}
    for s in SIDES:
        args, kw = _side_args(fit, lines, model, shape, s)
        out[s] = side_candidates(*args, **kw)
    return out


def snap_frame(fit: RectFit, lines: list[RuleLine], shape: tuple[int, int], chosen: dict[str, EdgeChoice],
               model: BorderModel) -> tuple[Frame, dict[str, EdgeChoice]]:
    """The `Frame` with each side on its choice in `chosen`, and the choices as applied.

    A rule side follows `fit_rule_edge` q(a) (`model`'s slope and bow spreads), converted with m, hw the middle and
    half length between the
    neighbours' lines (`Lines.ends`):
        bow = -c2 hw^2,  slope = c1 + 2 c2 m,  beta = q(m) - bow
    repeated until the betas repeat, as the ends move with the neighbours. A page-edge side has offset 0. A rule side
    that lands at or beyond the page edge becomes "page edge" (keeping the rule's certainty). `phi` is the
    rectangle's, or 0 when no side is on a rule."""
    h, w = shape
    rect = fit.rect
    choices, quad = {}, {}
    for s in SIDES:
        inward, span = INWARD[s], rect.ends(s)
        ch = chosen[s]
        choices[s] = ch
        if ch.kind == "rule":
            c0, c1, c2 = fit_rule_edge(lines[ch.line], inward, span, model)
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
        fr.offset[s], fr.tilt[s], fr.bow[s] = 0.0, 0.0, 0.0
        inward, span = INWARD[s], rect.ends(s)
        edge = page_edge_across(rect, s, span)
        choices[s] = dataclasses.replace(choices[s], kind="page edge", position=edge, line=None,
                                         offset=inward * (inward * rect.beta[s] - edge), coverage=1.0)
    if not any(fr.framed(s) for s in SIDES):
        return Frame(), choices
    return fr, choices
