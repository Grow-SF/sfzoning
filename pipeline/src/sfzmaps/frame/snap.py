"""Snap each side of the fitted rectangle onto a printed rule or the page edge.

Candidates for a side: the rule lines of its family (`rules.rule_labels` pieces pooled per line) with ink in its
span, short of the opposite network side (`span_lines`), and the page edge at the paper's edge (`paper_runs`). In e,
the side's inward coordinate (net: the network's side; E: the paper's edge), the log score of
  rule j:  log(1 - e) - log X - log l + log P1(k_j | n) / P0(k_j | n) + log f(off_j) + R(j)
  edge:    log e + log f_E(off_E) + R(E)
  e: share of sides on the page edge (`edge_share`); X: the page across the side (a flat prior 1 / X on the frame's
  position); l: other lines per px inward of a side (`line_rate`: under the page edge, line j is one of them); k of
  n: the columns of the span the line covers; P1: a frame rule's (`cover_frame`, beta-binomial), P0 another line's,
  near (`cover_near`) or far (`cover_far`) by `near_share` of its offset, each a share (beta-binomial) or a length
  (log-normal cut by the span), the form that held out better;
  off = net - e_face; f(off) = (1 - s) fit_side(off) + s / X, s = `side_off` (the network's edge says nothing); f_E
  the same with `fit_edge`, `edge_off`; R(c) = sum over the lines at or outward of c of log g_out(x) / g_in(x),
  x = logit of the line's network reading, g given whether the line lies inward of the network's side, times tau
  (`reading_ratio`; neighbouring lines read alike, so tau, measured, discounts their sum). Every number:
  `measure.fit_border_model` on `measure.side_rows`, in the network's rectangle and spans as here; a family it could
  not fit adds no evidence.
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

import cv2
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

    Keeps every reading strictly inside (0, 1), so its logit (`reading_ratio`) is finite; moves no chance by more
    than its rounding."""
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


def near_share(fit_side: Family | None, side_off: float, off: float, extent: float) -> float:
    """The chance a line `off` px outward of the network's side is "near" it: `fit_side`'s share of f(off) beside the
    uniform `side_off` / extent (`measure` weighs other lines so for `cover_near`); 0 without `fit_side`."""
    if fit_side is None:
        return 0.0
    near = math.log1p(-side_off) + float(fit_side.logpdf(off)) if side_off < 1 else -math.inf
    far = math.log(side_off) - math.log(extent) if side_off > 0 else -math.inf
    tot = np.logaddexp(near, far)
    return float(math.exp(near - tot)) if np.isfinite(tot) else 0.0


def cover_ratio(k: int, n: int, model: BorderModel, near: float) -> float:
    """log P1(k | n) - log P0(k | n): a line covering k of the span's n columns, its chance as a side's frame rule
    (`cover_frame`) over that as another line, near * `cover_near` + (1 - near) * `cover_far`. 0 without them."""
    p1, p_near, p_far = model.cover_frame, model.cover_near, model.cover_far
    if p1 is None or p_near is None or p_far is None:
        return 0.0
    with np.errstate(divide="ignore"):
        p0 = np.logaddexp(math.log(near) + float(p_near.logpmf(k, n)) if near > 0 else -math.inf,
                          math.log1p(-near) + float(p_far.logpmf(k, n)) if near < 1 else -math.inf)
    return float(p1.logpmf(k, n)) - float(p0)


LOGIT_SPAN = 2 * math.log((1 - float(np.finfo(np.float64).epsneg)) / float(np.finfo(np.float64).epsneg))
# computational: the width of every logit a float64 reading takes (`open_chance`), a reading family's uniform's


def reading_ratio(reading: float, inward_of_net: bool, model: BorderModel) -> float:
    """tau (log g_out(x) - log g_in(x)), x = logit(reading): a line's reading as one at or outward of the frame's
    side over one inward of it, given which side of the network's side it lies (`read_*_net_in` / `read_*_net_out`,
    each (1 - s) family + s / `LOGIT_SPAN`, s its `read_off`), tau `reading_power` (None: 1); 0 without both
    families."""
    tag = "net_in" if inward_of_net else "net_out"
    g_out, g_in = getattr(model, f"read_outside_{tag}"), getattr(model, f"read_inside_{tag}")
    if g_out is None or g_in is None:
        return 0.0
    x = math.log(reading) - math.log1p(-reading)
    tau = 1.0 if model.reading_power is None else model.reading_power
    if tau == 0:
        return 0.0
    off = model.read_off or {}

    def lg(name, g):
        s = off.get(name, 0.0)
        with np.errstate(divide="ignore"):
            return float(np.logaddexp(math.log1p(-s) + float(g.logpdf(x)),
                                      math.log(s) - math.log(LOGIT_SPAN) if s > 0 else -math.inf))
    return tau * (lg(f"read_outside_{tag}", g_out) - lg(f"read_inside_{tag}", g_in))


def span_lines(lines: list[RuleLine], inward: int, span: tuple[float, float], horizontal: bool,
               opposite: float | None = None) -> list[tuple[int, int, float, float]]:
    """(line index, covered columns, inner face across, e = inward * face) of each `horizontal`-family line with ink
    in the along `span` (lo, hi), short of the opposite side (e < inward * `opposite`, its across coordinate: lines
    past it lie outside the network's rectangle on the far side; None: no bound), in `lines` order."""
    n_span = math.floor(span[1]) - math.ceil(span[0]) + 1
    lim = math.inf if opposite is None else inward * opposite
    rows = []
    if n_span > 0:
        for k, ln in enumerate(lines):
            if ln.horizontal != horizontal:
                continue
            m = _in_span(ln.cols, span)
            if m.any():
                inner = float(np.median((ln.inner_max if inward > 0 else ln.inner_min)[m]))
                if inward * inner < lim:
                    rows.append((k, int(m.sum()), inner, inward * inner))
    return rows


def side_candidates(fitted: float, inward: int, span: tuple[float, float], lines: list[RuleLine], horizontal: bool,
                    model: BorderModel, edge: float | None, extent: float, opposite: float | None = None, *,
                    family: Family | None = None, off_share: float | None = None) -> list[Candidate]:
    """Every candidate for a side at across coordinate `fitted` over the along `span` (lo, hi), scored as in the
    module docstring: each line of `span_lines` (short of the `opposite` network side's across coordinate), then the
    page edge at `edge` (the paper's edge, across) if given. `family`, `off_share`: a rule's offset spread (default
    `fit_side`, `side_off`; a box edge passes its own). Empty when there is no candidate."""
    family = model.fit_side if family is None else family
    off_share = model.side_off if off_share is None else off_share
    n_span = math.floor(span[1]) - math.ceil(span[0]) + 1
    rows = span_lines(lines, inward, span, horizontal, opposite)
    e_net = inward * fitted
    lr = np.array([reading_ratio(lines[k].reading, e > e_net, model) for k, _, _, e in rows])
    es = np.array([e for *_, e in rows])
    which = -math.log(model.line_rate) if model.line_rate is not None else 0.0
    e_edge = None if edge is None else inward * edge
    out = []
    for k, covered, inner, e in rows:
        off = e_net - e
        with np.errstate(divide="ignore"):
            score = (math.log1p(-model.edge_share) - math.log(extent) + which
                     + cover_ratio(covered, n_span, model, near_share(model.fit_side, model.side_off, off, extent))
                     + _distance(family, off, off_share, extent) + float(lr[es <= e].sum()))
        out.append(Candidate("rule", inner, k, covered / n_span, off, float(score)))
    if edge is not None:
        off = e_net - e_edge
        fam, share = (model.fit_edge, model.edge_off) if model.fit_edge is not None else (family, off_share)
        with np.errstate(divide="ignore"):
            score = (float(np.log(model.edge_share)) + _distance(fam, off, share, extent)
                     + float(lr[es <= e_edge].sum()))
        out.append(Candidate("page edge", float(edge), None, 1.0, off, score))
    return out


def spacing(a: Candidate, b: Candidate, side_a: str) -> float:
    """Px between candidate `a` of `side_a` and candidate `b` of the opposite side, positive when the frame between
    them is open: INWARD[side_a] * (b.inner - a.inner)."""
    return INWARD[side_a] * (b.inner - a.inner)


def snap_edge(fitted: float, inward: int, span: tuple[float, float], lines: list[RuleLine], horizontal: bool,
              family: Family, model: BorderModel, opposite: float | None = None) -> EdgeChoice | None:
    """A box edge's best rule: `side_candidates` with no page edge, `family` its offset spread, no uniform (extent
    1) and lines short of `opposite` (across); ties go to the first line. None when there is no candidate or every
    score is -inf."""
    cands = side_candidates(fitted, inward, span, lines, horizontal, model, None, 1.0, opposite, family=family,
                            off_share=0.0)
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


def _edge_cols(rect: Rect, side: str, span: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(t, x, y) per integer column of the span (its middle if it has none): the across coordinate t where the image
    (faces 0..w, 0..h) ends behind `side`, and that point's image x, y."""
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
    t = lo if INWARD[side] > 0 else hi
    return t, x0 + t * dx, y0 + t * dy


def page_edge_across(rect: Rect, side: str, span: tuple[float, float]) -> float:
    """Across coordinate where the image ends behind `side`: median over the span's integer columns (`_edge_cols`)."""
    return float(np.median(_edge_cols(rect, side, span)[0]))


def paper_runs(lum: np.ndarray | None, shape) -> dict[str, np.ndarray]:
    """Per side, how far in from the image's edge the paper begins (px), per column (top, bottom) or row (left,
    right): the run of px from the edge at or below the page's Otsu threshold (luminance in 1/255 steps), i.e. scanner
    background. 0 where the paper reaches the edge; all 0 when `lum` is None."""
    h, w = int(shape[0]), int(shape[1])
    if lum is None:
        return {"top": np.zeros(w), "bottom": np.zeros(w), "left": np.zeros(h), "right": np.zeros(h)}
    g = np.clip(np.rint(np.asarray(lum, np.float64) * 255.0), 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = g <= t

    def run(a):  # a: rows in from the edge, columns along it
        return np.where(a.all(axis=0), a.shape[0], np.argmin(a, axis=0)).astype(np.float64)
    return {"top": run(dark), "bottom": run(dark[::-1]), "left": run(dark.T), "right": run(dark.T[::-1])}


def paper_edge_across(rect: Rect, side: str, span: tuple[float, float], runs: dict[str, np.ndarray]) -> float:
    """Across coordinate where the paper begins behind `side`: per column of the span the image's edge
    (`_edge_cols`) moved inward by the paper run (`paper_runs`) at that image column (top, bottom) or row (left,
    right), times cos(phi) (the run is along the image's axis); the median."""
    t, x, y = _edge_cols(rect, side, span)
    h, w = rect.shape
    if side in ("top", "bottom"):
        idx = np.clip(np.floor(x), 0, w - 1).astype(np.int64)
    else:
        idx = np.clip(np.floor(y), 0, h - 1).astype(np.int64)
    c = math.cos(math.radians(rect.phi))
    return float(np.median(t + INWARD[side] * c * runs[side][idx]))


def side_args(rect: Rect, lines: list[RuleLine], model: BorderModel, shape: tuple[int, int], s: str,
              runs: dict[str, np.ndarray] | None = None) -> tuple:
    """`side_candidates`' args for side `s` of `rect`: its fitted across coordinate, span between its neighbours, the
    paper's edge behind it (`paper_edge_across` with `runs`; the image's edge without), the extent (page height for
    top/bottom, width for left/right) and the opposite side's across coordinate."""
    inward, span = INWARD[s], rect.ends(s)
    edge = page_edge_across(rect, s, span) if runs is None else paper_edge_across(rect, s, span, runs)
    horizontal = s in ("top", "bottom")
    o = OPPOSITE[s]
    return (inward * rect.beta[s], inward, span, lines, horizontal, model, edge,
            float(shape[0] if horizontal else shape[1]), INWARD[o] * rect.beta[o])


def candidates_of(fit: RectFit, lines: list[RuleLine], model: BorderModel, shape: tuple[int, int],
                  runs: dict[str, np.ndarray] | None = None) -> dict[str, list[Candidate]]:
    """Each side's scored candidates (`side_candidates`), the page edge at the paper's edge (`runs`, `paper_runs`)."""
    return {s: side_candidates(*side_args(fit.rect, lines, model, shape, s, runs)) for s in SIDES}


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
