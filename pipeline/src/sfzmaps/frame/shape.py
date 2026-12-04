"""The frame cut of a page, from the network's border turned into straight printed lines (design spec 2026-12-03, "The
frame from the network's border").

The frame of a map is one rectangle near the paper's edges, each side a printed rule or the page edge, each corner
square, a legend box or a fillet (owner, 2026-12-03: "shouldn't the first step be using your neural network to
determine what is frame and what is not frame and then, starting from that border, drawing a straight line?").
`decide` chains the parts, each from measured numbers only (`spreads.BorderModel`):

1. the network's own border (`border.network_kept`, `border.border_points`): the largest region the network's
   calibrated chances, without the long-line curve, read as map at even odds, and its outer contour;
2. one rectangle fitted to that border by EM (`border.fit_rectangle`): its tilt comes out of the fit, nothing is
   searched over angles;
3. each side onto a printed rule or the page edge, following the rule's inner edge (`snap.rule_lines`,
   `snap.snap_frame`): every side's candidates scored (`snap.candidates_of`), each rule line's reading (the chance
   it is outside, which charges the candidates outward of it) taken from the learned chances (`learned.apply`: the
   network under-reads whole printed rules, `learned`'s rule curve corrects it), the sides taken in opposite pairs, per
   axis the best pair with positive spacing (`year.own_choice`, the sheet's own choice: a side alone could take a
   rule on the far side of the page, design spec 2026-12-03-frame-year-level section 2, ruling R1), or the sides its
   year gives the sheet (`year.infer_year`);
4. the corners, square, legend box or fillet, the page's corner style decided from all four (`corners.decide_corners`),
   or, on a sheet that shares its year's frame, the year's style and radius (`corners.year_corners`); the arc
   strokes' readings, as the rule lines', from the learned chances;
5. the removed blocks (compass roses, badges, floating legends): today's step (`blocks`), unchanged, inside the cut,
   on today's learned chances (spec section 5: a separate detection problem, owner 2026-12-03);
6. the kept region is one piece, the removed blocks its only holes.

Each side and corner keeps its posterior (`Cut`), so the least certain pages can be listed for the eye (spec section
7). No threshold, window, bound or price is typed here; `Params.lam_block` and the blocks' bounds belong to the block
step (spec "Known remainder"). A page listed with several maps keeps the per-pixel decision (`decide.decide`) on the
network's chances.

The year (design spec 2026-12-03-frame-year-level, section 5) runs the chain in passes over a series' pages:
`sides_pass` (steps 1-3's candidates, a `SidesRecord`) on every page, `year.infer_year` over the records' sheets,
`corners_pass` (the corner evidence on the frame the year gives the sheet) on every page, `corners.year_corners` over
the sharing sheets, then `decide` with the record and the year. `decide` with no record runs `sides_pass` itself;
with no year it cuts the sheet on its own choice of sides and decides its corners alone.

`cost_field`'s D (`geometry`) is the blocks' cost: D = ink x (p0 - p1 - p2), so D > 0 means "cheaper kept".
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from sfzmaps.frame import blocks as blk
from sfzmaps.frame import border, corners, rules, snap, year
from sfzmaps.frame import decide as pixel
from sfzmaps.frame.geometry import (
    CORNERS,
    SIDES,
    CornerBox,
    Frame,
    boxes_mask,
    cost_field,
    half,
)
from sfzmaps.frame.spreads import BorderModel

log = logging.getLogger(__name__)

ANGLE_MAX = 2.5  # degrees: read only by `rules._angles` (issue 72), the rule finder's trial setting


@dataclass(frozen=True)
class Params:
    """The block step's number (spec section 5, unchanged from today's step): the cost of a removed block."""

    lam_block: float


@dataclass
class Cut:
    """What the frame decision chose on a page: the `frame` (sides, tilt, bows and the fillets' radii, `Frame.arc`),
    the corner legend `boxes`, the removed `blocks`, each side's choice (`sides`, `snap.EdgeChoice`) and each corner's
    (`corners`, `corners.CornerChoice`), the fitted rectangle `rect` and the share of the border's points the fit put
    elsewhere than on a side (`elsewhere_share`). Decided with a year: `shares` the sheet's P(shares | data)
    (`year.SheetYear`), and `year` the year's frame (`w`, `h`, `w_sd`, `h_sd`, `w_lower_only`, `h_lower_only`, from
    `year.Year`; None without it) and corner style (`p_round`, from `corners.YearCorners`; None without it); both None
    for a page decided alone."""

    frame: Frame
    boxes: list[CornerBox]
    blocks: list[blk.Block]
    sides: dict[str, snap.EdgeChoice]
    corners: dict[tuple, corners.CornerChoice]
    rect: border.Rect
    elsewhere_share: float
    shares: float | None = None
    year: dict | None = None

    def least(self) -> tuple[str, float | None, float]:
        """(what, log_odds, certainty) of the least certain side or corner (a corner named by its two sides, "top
        left"): by its `log_odds`, or logit(certainty) where it has none (coordinator ruling A: one measure for every
        side and corner; a sole candidate, certainty 1, is +inf), then by certainty; a NaN certainty or log odds (no
        posterior) is the least certain of all, never skipped; ties: sides first in `SIDES` order, then corners in
        `CORNERS` order."""
        items = [(s, c.log_odds, c.certainty) for s, c in self.sides.items()]
        items += [(" ".join(k), c.log_odds, c.certainty) for k, c in self.corners.items()]

        def key(t):
            odds = _odds(t[1], t[2])
            if math.isnan(odds) or math.isnan(t[2]):
                return (0, 0.0, 0.0)
            return (1, odds, t[2])
        return min(items, key=key)


def _odds(log_odds: float | None, certainty: float) -> float:
    """`log_odds`, or logit(certainty) without it (+inf at certainty 1, -inf at 0)."""
    if log_odds is not None:
        return float(log_odds)
    if certainty >= 1.0:
        return math.inf
    if certainty <= 0.0:
        return -math.inf
    return math.log(certainty) - math.log1p(-certainty)


def _one_region(K: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """The largest 8-connected piece of the kept region less the removed blocks (a corner box or a block can cut a
    piece off; the map is one region, by definition)."""
    inside = K & ~removed
    comp, m = ndi.label(inside, structure=ndi.generate_binary_structure(2, 2))
    if m <= 1:
        return inside
    sizes = np.bincount(comp.ravel(), minlength=m + 1)
    sizes[0] = 0
    return comp == int(np.argmax(sizes))


def _page(shape: tuple[int, int], model: BorderModel) -> tuple[Frame, dict, dict, border.Rect]:
    """The cut of a page with no map region (the network reads every px outside or block, or its map region spans
    no rectangle): the four page edges, each
    side the page edge at the measured prior share of page-edge sides and no runner-up (it ranks the page first for
    the eye, spec Review Focus 2), the page's own corners square, the sole kind (no border point, so no corner
    piece)."""
    h, w = shape
    rect = border.Rect(0.0, {s: -half(s, h, w) for s in SIDES}, (int(h), int(w)))
    sides = {}
    for s in SIDES:
        span = rect.ends(s)
        sides[s] = snap.EdgeChoice("page edge", snap.page_edge_across(rect, s, span), None, float(model.edge_share),
                                   None, 0.0, 1.0)
    cs = {c: corners.CornerChoice(c, "square", 1.0, None, None, 0.0) for c in CORNERS}
    return Frame(), sides, cs, rect


@dataclass
class SidesRecord:
    """A page's sides pass (`sides_pass`), carried to the later passes so that none of it is computed again: the
    network's border `points` ((N, 2) page x, y), the rectangle `fit`, the rule `lines` in its frame, every side's
    candidates `cands` (`snap.candidates_of`), the page's `shape` (h, w), its pair options `sheet`
    (`year.sheet_sides`, keyed by the sheet's id) and its rule `labels` (`rules.rule_labels`, which `decide` reads
    again for the blocks)."""

    points: np.ndarray
    fit: border.RectFit
    lines: list[snap.RuleLine]
    cands: dict[str, list[snap.Candidate]]
    shape: tuple[int, int]
    sheet: year.SheetSides
    labels: tuple[np.ndarray, int]


def _no_region(pts: np.ndarray) -> bool:
    """No map region, or one a single px row or column across (it spans no rectangle, `border.fit_rectangle`)."""
    return len(pts) == 0 or not (np.ptp(pts[:, 0]) > 0 and np.ptp(pts[:, 1]) > 0)


def sides_pass(p_net: np.ndarray, p_read: np.ndarray, lum: np.ndarray, model: BorderModel,
               labels: tuple[np.ndarray, int] | None = None, sid: tuple = (),
               timing: dict | None = None) -> SidesRecord | None:
    """Steps 1-3's evidence of a page (see the module): the network's border points, the fitted rectangle, the rule
    lines and every side's scored candidates, with the page's pair options as sheet `sid` of its year. None for a
    page with no map region (it stays out of the year, `decide` cuts it at the page edges). `p_net`: the network's
    chances (the border and the rectangle); `p_read`: the chances the rule lines' readings are taken from, the
    learned chances (`learned.apply` with the same `labels`; `snap.rule_lines`). `labels`, `timing`: as `decide`'s
    (`timing` gets "border", "rectangle" and "sides")."""
    timing = {} if timing is None else timing
    if labels is None:
        labels = rules.rule_labels(lum)
    lum = np.asarray(lum, np.float32)
    shape = (int(lum.shape[0]), int(lum.shape[1]))
    t = time.perf_counter()
    pts = border.border_points(border.network_kept(p_net))
    timing["border"] = time.perf_counter() - t
    if _no_region(pts):
        return None
    t = time.perf_counter()
    fit = border.fit_rectangle(pts, shape, model.point_side)
    timing["rectangle"] = time.perf_counter() - t
    t = time.perf_counter()
    lines = snap.rule_lines(labels, lum, p_read, fit.rect)
    cands = snap.candidates_of(fit, lines, model, shape)
    timing["sides"] = time.perf_counter() - t
    return SidesRecord(pts, fit, lines, cands, shape, year.sheet_sides(sid, shape, cands, fit.rect), labels)


def _framed(record: SidesRecord, model: BorderModel,
            sheet_year: year.SheetYear | None) -> tuple[Frame, dict[str, snap.EdgeChoice]]:
    """The snapped frame and its sides (`snap.snap_frame`) on the sides the year gives the sheet (`sheet_year`), or
    with none its own choice (`year.own_choice`: per axis the best pair with positive spacing, ruling R1). The page
    edge is always a candidate (`snap.candidates_of`), so either names all four sides."""
    chosen = year.own_choice(record.sheet, model) if sheet_year is None else sheet_year.sides
    return snap.snap_frame(record.fit, record.lines, model, record.shape, chosen=chosen)


def _net_out(p_net: np.ndarray) -> np.ndarray:
    """The network's outside: p1 + p2 > p0."""
    return np.asarray(p_net[0]) < np.asarray(p_net[1]) + np.asarray(p_net[2])


def corners_pass(record: SidesRecord, p_net: np.ndarray, p_read: np.ndarray, lum: np.ndarray, model: BorderModel,
                 sheet_year: year.SheetYear, L_max: float) -> corners.PageCorners:
    """The page's corner evidence for its year (`corners.corner_evidence` on the radius grid of `L_max`, the largest
    long side of the year's pages) on the frame its year gives it (`sheet_year.sides`: given the year when it shares,
    its own choice otherwise), as `decide` snaps it; the frame is kept on it (`PageCorners.frame`), and `decide`
    refuses page corners from another frame. `p_net`: the network's chances (the corner pieces); `p_read`: the
    chances the arc strokes' readings are taken from, the learned chances (as `sides_pass`'s)."""
    frame, _ = _framed(record, model, sheet_year)
    return corners.corner_evidence(frame, record.fit, _net_out(p_net), record.points, np.asarray(lum, np.float32),
                                   p_read, record.lines, model, record.shape, L_max=L_max)


def _year_of(year_frame: year.Year | None, year_corners: corners.YearCorners | None) -> dict | None:
    """`Cut.year`: the year's frame size and corner style, each None where not given; None with neither."""
    if year_frame is None and year_corners is None:
        return None
    out = dict.fromkeys(("w", "h", "w_sd", "h_sd", "w_lower_only", "h_lower_only", "p_round"))
    if year_frame is not None:
        out.update(w=year_frame.w, h=year_frame.h, w_sd=year_frame.w_sd, h_sd=year_frame.h_sd,
                   w_lower_only=year_frame.w_lower_only, h_lower_only=year_frame.h_lower_only)
    if year_corners is not None:
        out["p_round"] = year_corners.p_round
    return out


def decide(
    p_net: np.ndarray,
    p_learned: np.ndarray,
    lum: np.ndarray,
    model: BorderModel,
    params: Params,
    bounds: blk.BlockBounds,
    maps: int = 1,
    labels: tuple[np.ndarray, int] | None = None,
    timing: dict | None = None,
    record: SidesRecord | None = None,
    sheet_year: year.SheetYear | None = None,
    year_corners: corners.YearCorners | None = None,
    page_corners: corners.PageCorners | None = None,
    year_frame: year.Year | None = None,
) -> tuple[pixel.Decision, Cut | None]:
    """The frame decision of a page of luminance `lum` (see the module): (Decision, Cut).

    `p_net` (3, h, w): the network's calibrated chances (map, outside, removed block), without the long-line curve:
    they decide the frame. `p_learned`: the learned chances (`learned.apply`, with the same `labels`): the rule
    lines' and arc strokes' readings are taken from them (`sides_pass`, `corners_pass`), and, every printed rule's
    px sharing its rule's mean (`rules.share`), they decide the removed blocks, today's step. `model`: the measured
    numbers.
    `labels`: the page's `rules.rule_labels(lum)` when the caller has them (else the record's, else computed here).
    A page of several `maps` keeps the
    per-pixel decision on the network's chances with the rules shared (Cut None). `timing`, if given, gets the seconds
    of each step.

    With its year (the module's passes): `record` the page's `sides_pass` (computed here when None; a page with no
    map region has none and is cut at the page edges); `sheet_year` the sheet's sides and P(shares) from
    `year.infer_year` (None: the sheet's own choice, as alone); `year_corners` the year's corner style and radius
    (`corners.year_corners`), taken by a sheet that shares (`sheet_year.shares` > 1/2), an exception deciding its
    corners alone; `page_corners` the page's `corners_pass` with the same `sheet_year` (computed here when None;
    ValueError when computed on another frame); `year_frame` the year's `year.Year`, recorded in `Cut.year` with
    `year_corners`' style. With none of them, the page alone: its own choice of sides and its own corners. A page
    with no record has neither `shares` nor `year`."""
    timing = {} if timing is None else timing
    t = time.perf_counter()
    if labels is None:
        labels = record.labels if record is not None else rules.rule_labels(lum)
    timing["rules"] = time.perf_counter() - t
    if maps > 1:
        log.info("%d maps on the page: the per-pixel decision (the frame cut fits one map)", maps)
        return pixel.decide(rules.share(p_net, lum, labels), lum, maps), None
    lum = np.asarray(lum, np.float32)
    shape = lum.shape

    if record is None:
        record = sides_pass(p_net, p_learned, lum, model, labels, timing=timing)
    shares = None
    if record is None:
        log.info("no map region in the network's chances: the frame is the four page edges")
        frame, sides, cs, rect = _page(shape, model)
        boxes, elsewhere = [], 0.0  # no border points: none of them elsewhere
    else:
        t = time.perf_counter()
        frame, sides = _framed(record, model, sheet_year)
        timing["sides"] = timing.get("sides", 0.0) + time.perf_counter() - t
        if page_corners is not None and page_corners.frame != frame:
            raise ValueError("the page corners were computed on another frame than the sides given decide")
        t = time.perf_counter()
        # the sheet shares its year's frame as `year.infer_year` decides it: P(shares) over P(exception)
        shared = sheet_year is not None and sheet_year.shares > 0.5 and year_corners is not None
        cs = corners.decide_corners(frame, record.fit, _net_out(p_net), record.points, lum, p_learned, record.lines,
                                    model, shape, year=year_corners if shared else None, page=page_corners)
        for c, ch in cs.items():
            if ch.kind == "fillet":
                frame.arc[c] = ch.radius
        boxes = [ch.box for ch in cs.values() if ch.kind == "box"]
        timing["corners"] = time.perf_counter() - t
        rect, elsewhere = record.fit.rect, record.fit.elsewhere_share
        shares = None if sheet_year is None else float(sheet_year.shares)

    t = time.perf_counter()
    K = frame.mask(shape) & ~boxes_mask(boxes, shape)
    p_blk = rules.share(p_learned, lum, labels)
    D = cost_field(p_blk, lum)
    cands = blk.candidates(p_blk, D, K, frame, bounds)
    removed, bs = blk.accept(cands, D, K, params.lam_block)
    removed &= K
    timing["blocks"] = time.perf_counter() - t

    kept = _one_region(K, removed)
    outside = ~kept & ~removed
    dropped = K & ~removed & ~kept
    ink = 1.0 - lum
    dec = pixel.Decision(
        outside,
        removed,
        0.0,
        float(ink[dropped].sum(dtype=np.float64)),
        float(ink[removed].sum(dtype=np.float64)),
    )
    cut = Cut(frame, boxes, bs, sides, cs, rect, float(elsewhere), shares,
              None if record is None else _year_of(year_frame, year_corners))
    log.info("frame: sides %s; corners %s; %d boxes, %d blocks%s",
             ", ".join(f"{s} {sides[s].kind}" for s in SIDES), ", ".join(cs[c].kind for c in CORNERS), len(boxes),
             len(bs), "" if shares is None else f"; P(shares) {shares:.3f}")
    return dec, cut
