"""The frame cut of a one-map page: a rectangle fitted to the network's border, its sides snapped to printed rules.

`decide`, every number from the measured `spreads.BorderModel`:
1. the largest region with p0 >= p1 + p2 in the network's chances (no long-line curve) and its contour (`border`);
2. one rectangle fitted to it by EM, tilt included (`border.fit_rectangle`);
3. each side onto a rule line, read on the learned chances, or the page edge (`snap`); per axis the best pair
   (`year.own_choice`) or the year's (`year.infer_year`);
4. each corner square, a legend box or a fillet (`corners.decide_corners`), the year's style on a sharing sheet;
5. removed blocks inside the cut on the learned chances (`blocks`), cost D = ink x (p0 - p1 - p2), D > 0 cheaper kept;
6. kept: the largest 8-connected piece, removed blocks its only holes.
Over a series: `sides_pass` per page, `year.infer_year`, `corners_pass` per page, `corners.year_corners`, `decide`.
Typed numbers: `Params.lam_block`, the block bounds, `rules.ANGLE_MAX`. Several maps: `decide.decide` per pixel.
"""

from __future__ import annotations

import logging
import math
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

@dataclass(frozen=True)
class Params:
    """`lam_block`: the price of one removed block (typed, `run.PARAMS`)."""

    lam_block: float


@dataclass
class Cut:
    """A page's frame decision: `frame` (fillet radii in `Frame.arc`), corner `boxes`, removed `blocks`, each side's
    and corner's choice. With a year: `shares` the sheet's P(shares | data); `year` the year's `w`, `h`, `w_sd`,
    `h_sd`, `w_lower_only`, `h_lower_only` (`year.Year`) and `p_round` (`corners.YearCorners`), each None where not
    given. Both None for a page decided alone."""

    frame: Frame
    boxes: list[CornerBox]
    blocks: list[blk.Block]
    sides: dict[str, snap.EdgeChoice]
    corners: dict[tuple, corners.CornerChoice]
    shares: float | None = None
    year: dict | None = None

    def least(self) -> tuple[str, float | None, float]:
        """(what, log_odds, certainty) of the least certain side or corner ("top", "top left").

        Ordered by `_odds`, then certainty; a NaN in either comes first. Ties: sides in `SIDES` order, then corners."""
        items = [(s, c.log_odds, c.certainty) for s, c in self.sides.items()]
        items += [(" ".join(k), c.log_odds, c.certainty) for k, c in self.corners.items()]

        def key(t):
            odds = _odds(t[1], t[2])
            if math.isnan(odds) or math.isnan(t[2]):
                return (0, 0.0, 0.0)
            return (1, odds, t[2])
        return min(items, key=key)


def _odds(log_odds: float | None, certainty: float) -> float:
    """`log_odds`, else logit(certainty): +inf at certainty 1 (a sole candidate), -inf at 0."""
    if log_odds is not None:
        return float(log_odds)
    if certainty >= 1.0:
        return math.inf
    if certainty <= 0.0:
        return -math.inf
    return math.log(certainty) - math.log1p(-certainty)


def _one_region(K: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """The largest 8-connected piece of `K & ~removed` (a box or block can cut a piece off; the map is one region)."""
    inside = K & ~removed
    comp, m = ndi.label(inside, structure=ndi.generate_binary_structure(2, 2))
    if m <= 1:
        return inside
    sizes = np.bincount(comp.ravel(), minlength=m + 1)
    sizes[0] = 0
    return comp == int(np.argmax(sizes))


def _page(shape: tuple[int, int], model: BorderModel) -> tuple[Frame, dict, dict]:
    """(frame, sides, corners) of a page with no map region: every side the page edge at certainty
    `model.edge_share`, no log odds; every corner square, certainty 1."""
    h, w = shape
    rect = border.Rect(0.0, {s: -half(s, h, w) for s in SIDES}, (int(h), int(w)))
    sides = {s: snap.EdgeChoice("page edge", snap.page_edge_across(rect, s, rect.ends(s)), None,
                                float(model.edge_share), None, 0.0, 1.0) for s in SIDES}
    cs = {c: corners.CornerChoice(c, "square", 1.0, None, None, 0.0) for c in CORNERS}
    return Frame(), sides, cs


@dataclass
class SidesRecord:
    """A page's `sides_pass`, reused by the later passes: border `points` ((N, 2) page x, y), the rectangle `fit`,
    rule `lines` in its frame, each side's `cands`, the page `shape` (h, w), the pair options `sheet`
    (`year.sheet_sides`) and the rule `labels` (`rules.rule_labels`; `decide` reuses them for the blocks)."""

    points: np.ndarray
    fit: border.RectFit
    lines: list[snap.RuleLine]
    cands: dict[str, list[snap.Candidate]]
    shape: tuple[int, int]
    sheet: year.SheetSides
    labels: tuple[np.ndarray, int]


def _no_region(pts: np.ndarray) -> bool:
    """True with no border points, or all on one row or column (no rectangle fits)."""
    return len(pts) == 0 or not (np.ptp(pts[:, 0]) > 0 and np.ptp(pts[:, 1]) > 0)


def sides_pass(p_net: np.ndarray, p_read: np.ndarray, lum: np.ndarray, model: BorderModel,
               labels: tuple[np.ndarray, int] | None = None, sid: tuple = ()) -> SidesRecord | None:
    """Steps 1-3 of the module on one page, as sheet `sid` of its year; None with no map region (then the page stays
    out of the year and `decide` cuts it at the page edges).

    `p_net` (3, h, w): the network's chances, for the border; `p_read`: the learned chances (`learned.apply` with the
    same `labels`), for the rule lines' readings. `labels`: `rules.rule_labels(lum)`, computed when None."""
    if labels is None:
        labels = rules.rule_labels(lum)
    lum = np.asarray(lum, np.float32)
    shape = (int(lum.shape[0]), int(lum.shape[1]))
    pts = border.border_points(border.network_kept(p_net))
    if _no_region(pts):
        return None
    fit = border.fit_rectangle(pts, shape, model.point_side)
    lines = snap.rule_lines(labels, lum, p_read, fit.rect)
    cands = snap.candidates_of(fit, lines, model, shape)
    return SidesRecord(pts, fit, lines, cands, shape, year.sheet_sides(sid, shape, cands), labels)


def _framed(record: SidesRecord, model: BorderModel,
            sheet_year: year.SheetYear | None) -> tuple[Frame, dict[str, snap.EdgeChoice]]:
    """(frame, sides) snapped (`snap.snap_frame`) on `sheet_year.sides`, or with no year on `year.own_choice`."""
    chosen = year.own_choice(record.sheet, model) if sheet_year is None else sheet_year.sides
    return snap.snap_frame(record.fit, record.lines, record.shape, chosen)


def _net_out(p_net: np.ndarray) -> np.ndarray:
    """Bool, the network's outside: p1 + p2 > p0."""
    return np.asarray(p_net[0]) < np.asarray(p_net[1]) + np.asarray(p_net[2])


def corners_pass(record: SidesRecord, p_net: np.ndarray, p_read: np.ndarray, lum: np.ndarray, model: BorderModel,
                 sheet_year: year.SheetYear, L_max: float) -> corners.PageCorners:
    """The page's corner evidence (`corners.corner_evidence`) on the frame `decide` snaps for `sheet_year`.

    `L_max`: the largest long side of the year's pages, px (sets the radius grid). `p_net`: the network's chances, for
    the corner pieces; `p_read`: the learned chances, for the arc strokes' readings. `PageCorners.frame` records the
    frame; `decide` refuses evidence from another frame."""
    frame, _ = _framed(record, model, sheet_year)
    return corners.corner_evidence(frame, record.fit, _net_out(p_net), record.points, np.asarray(lum, np.float32),
                                   p_read, record.lines, model, record.shape, L_max=L_max)


def _year_of(year_frame: year.Year | None, year_corners: corners.YearCorners | None) -> dict | None:
    """`Cut.year` (see `Cut`); None with neither given."""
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
    record: SidesRecord | None = None,
    sheet_year: year.SheetYear | None = None,
    year_corners: corners.YearCorners | None = None,
    page_corners: corners.PageCorners | None = None,
    year_frame: year.Year | None = None,
) -> tuple[pixel.Decision, Cut | None]:
    """(Decision, Cut) of a page of luminance `lum` in [0, 1] (see the module).

    `p_net` (3, h, w): the network's calibrated chances (map, outside, removed block), no long-line curve; they
    decide the frame and corners. `p_learned`: the learned chances (`learned.apply`); they give the rule and arc
    readings and, with rules shared (`rules.share`), the removed blocks. `labels`: `rules.rule_labels(lum)`; else the
    record's, else computed. `maps` > 1: the per-pixel cut on `p_net` with rules shared, Cut None.

    Year inputs, all None for a page alone: `record` its `sides_pass` (computed when None); `sheet_year` its sides and
    P(shares) (`year.infer_year`; None: its own choice); `year_corners` the year's corner style, used when
    `sheet_year.shares` > 1/2; `page_corners` its `corners_pass` for `sheet_year` (computed when None; ValueError if
    from another frame); `year_frame` the `year.Year`, recorded in `Cut.year`. A page with no map region gets the page
    edges and no `shares` or `year`."""
    if labels is None:
        labels = record.labels if record is not None else rules.rule_labels(lum)
    if maps > 1:
        log.info("%d maps on the page: the per-pixel decision (the frame cut fits one map)", maps)
        return pixel.decide(rules.share(p_net, lum, labels), lum, maps), None
    lum = np.asarray(lum, np.float32)
    shape = lum.shape

    if record is None:
        record = sides_pass(p_net, p_learned, lum, model, labels)
    shares = None
    if record is None:
        log.info("no map region in the network's chances: the frame is the four page edges")
        frame, sides, cs = _page(shape, model)
        boxes = []
    else:
        frame, sides = _framed(record, model, sheet_year)
        if page_corners is not None and page_corners.frame != frame:
            raise ValueError("the page corners were computed on another frame than the sides given decide")
        shared = sheet_year is not None and sheet_year.shares > 0.5 and year_corners is not None
        cs = corners.decide_corners(frame, record.fit, _net_out(p_net), record.points, lum, p_learned, record.lines,
                                    model, shape, year=year_corners if shared else None, page=page_corners)
        for c, ch in cs.items():
            if ch.kind == "fillet":
                frame.arc[c] = ch.radius
        boxes = [ch.box for ch in cs.values() if ch.kind == "box"]
        shares = None if sheet_year is None else float(sheet_year.shares)

    K = frame.mask(shape) & ~boxes_mask(boxes, shape)
    p_blk = rules.share(p_learned, lum, labels)
    D = cost_field(p_blk, lum)
    cands = blk.candidates(p_blk, D, K, frame, bounds)
    removed, bs = blk.accept(cands, D, K, params.lam_block)
    removed &= K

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
    cut = Cut(frame, boxes, bs, sides, cs, shares, None if record is None else _year_of(year_frame, year_corners))
    log.info("frame: sides %s; corners %s; %d boxes, %d blocks%s",
             ", ".join(f"{s} {sides[s].kind}" for s in SIDES), ", ".join(cs[c].kind for c in CORNERS), len(boxes),
             len(bs), "" if shares is None else f"; P(shares) {shares:.3f}")
    return dec, cut
