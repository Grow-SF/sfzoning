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
   `snap.snap_frame`);
4. the corners, square, legend box or fillet, the page's corner style decided from all four (`corners.decide_corners`);
5. the removed blocks (compass roses, badges, floating legends): today's step (`blocks`), unchanged, inside the cut,
   on today's learned chances (spec section 5: a separate detection problem, owner 2026-12-03);
6. the kept region is one piece, the removed blocks its only holes.

Each side and corner keeps its posterior (`Cut`), so the least certain pages can be listed for the eye (spec section
7). No threshold, window, bound or price is typed here; `Params.lam_block` and the blocks' bounds belong to the block
step (spec "Known remainder"). A page listed with several maps keeps the per-pixel decision (`decide.decide`) on the
network's chances.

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
from sfzmaps.frame import border, corners, rules, snap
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
    elsewhere than on a side (`elsewhere_share`)."""

    frame: Frame
    boxes: list[CornerBox]
    blocks: list[blk.Block]
    sides: dict[str, snap.EdgeChoice]
    corners: dict[tuple, corners.CornerChoice]
    rect: border.Rect
    elsewhere_share: float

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
) -> tuple[pixel.Decision, Cut | None]:
    """The frame decision of a page of luminance `lum` (see the module): (Decision, Cut).

    `p_net` (3, h, w): the network's calibrated chances (map, outside, removed block), without the long-line curve:
    they decide the frame. `p_learned`: the learned chances (`learned.apply`), every printed rule's px sharing its
    rule's mean (`rules.share`): they decide only the removed blocks, today's step. `model`: the measured numbers.
    `labels`: the page's `rules.rule_labels(lum)` when the caller has them. A page of several `maps` keeps the
    per-pixel decision on the network's chances with the rules shared (Cut None). `timing`, if given, gets the seconds
    of each step."""
    timing = {} if timing is None else timing
    t = time.perf_counter()
    if labels is None:
        labels = rules.rule_labels(lum)
    timing["rules"] = time.perf_counter() - t
    if maps > 1:
        log.info("%d maps on the page: the per-pixel decision (the frame cut fits one map)", maps)
        return pixel.decide(rules.share(p_net, lum, labels), lum, maps), None
    lum = np.asarray(lum, np.float32)
    shape = lum.shape

    t = time.perf_counter()
    pts = border.border_points(border.network_kept(p_net))
    timing["border"] = time.perf_counter() - t
    if len(pts) == 0 or not (np.ptp(pts[:, 0]) > 0 and np.ptp(pts[:, 1]) > 0):
        # no map region, or one a single px row or column across (it spans no rectangle, `border.fit_rectangle`)
        log.info("no map region in the network's chances: the frame is the four page edges")
        frame, sides, cs, rect = _page(shape, model)
        boxes, elsewhere = [], 0.0  # no border points: none of them elsewhere
    else:
        t = time.perf_counter()
        fit = border.fit_rectangle(pts, shape, model.point_side)
        timing["rectangle"] = time.perf_counter() - t
        t = time.perf_counter()
        lines = snap.rule_lines(labels, lum, p_net, fit.rect)
        frame, sides = snap.snap_frame(fit, lines, model, shape)
        timing["sides"] = time.perf_counter() - t
        t = time.perf_counter()
        net_out = np.asarray(p_net[0]) < np.asarray(p_net[1]) + np.asarray(p_net[2])
        cs = corners.decide_corners(frame, fit, net_out, pts, lum, p_net, lines, model, shape)
        for c, ch in cs.items():
            if ch.kind == "fillet":
                frame.arc[c] = ch.radius
        boxes = [ch.box for ch in cs.values() if ch.kind == "box"]
        timing["corners"] = time.perf_counter() - t
        rect, elsewhere = fit.rect, fit.elsewhere_share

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
    cut = Cut(frame, boxes, bs, sides, cs, rect, float(elsewhere))
    log.info("frame: sides %s; corners %s; %d boxes, %d blocks",
             ", ".join(f"{s} {sides[s].kind}" for s in SIDES), ", ".join(cs[c].kind for c in CORNERS), len(boxes),
             len(bs))
    return dec, cut
