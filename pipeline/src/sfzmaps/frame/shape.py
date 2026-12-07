"""The frame cut of a one-map page: the network's rectangle, its corners and its removed blocks.

1. the rectangle (`sumrect.fit`, on the network's logits) as the frame (`frame_of`): a side whose line lies outside
   the page at the page edge's middle is the page edge and cuts nothing; a rectangle with no side on the page is the
   page itself (tilt 0: nothing on the page says how it turns);
2. each corner square, a legend box or a fillet (`corners`), the year's style and radius on a page in a year;
3. removed blocks inside the cut on the learned chances (`blocks`), cost D = ink x (p0 - p1 - p2), D > 0 cheaper kept;
4. kept: the largest 8-connected piece, removed blocks its only holes.
Over a series: `page_pass` per page (frame, border points' shares, corner evidence), `corners.year_corners`, then
`decide`. Typed numbers: `Params.lam_block`, the block bounds. Several maps: `decide.decide` per pixel.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from sfzmaps.frame import blocks as blk
from sfzmaps.frame import border, corners
from sfzmaps.frame import decide as pixel
from sfzmaps.frame.border import Rect, RectFit
from sfzmaps.frame.geometry import CORNERS, SIDES, CornerBox, Frame, boxes_mask, cost_field, half
from sfzmaps.frame.spreads import BorderModel

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Params:
    """`lam_block`: the price of one removed block (typed, `run.PARAMS`)."""

    lam_block: float


@dataclass
class Cut:
    """A page's frame decision: `frame` (fillet radii in `Frame.arc`), corner `boxes`, removed `blocks`, each corner's
    choice; `year` {"p_round"} of the year's corners (`corners.YearCorners`), None for a page decided alone."""

    frame: Frame
    boxes: list[CornerBox]
    blocks: list[blk.Block]
    corners: dict[tuple, corners.CornerChoice]
    year: dict | None = None

    def least(self) -> tuple[str, float | None, float]:
        """(what, log_odds, certainty) of the least certain corner ("top left"), by `_odds` then certainty; a NaN in
        either comes first. Ties: `CORNERS` order."""
        items = [(" ".join(k), c.log_odds, c.certainty) for k, c in self.corners.items()]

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


def frame_of(rect: Rect) -> Frame:
    """The frame of a rectangle: per side its offset inward of the page edge's middle, beta + cos(phi) half(side)
    (`geometry`), the page edge (offset 0, cuts nothing) where that is <= 0; with no side on the page, the page
    (`Frame()`, tilt 0)."""
    h, w = rect.shape
    c = math.cos(math.radians(rect.phi))
    off = {s: rect.beta[s] + c * half(s, h, w) for s in SIDES}
    if not any(v > 0 for v in off.values()):
        return Frame()
    return Frame(rect.phi, {s: (v if v > 0 else 0.0) for s, v in off.items()})


def _one_region(K: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """The largest 8-connected piece of `K & ~removed` (a box or block can cut a piece off; the map is one region)."""
    inside = K & ~removed
    comp, m = ndi.label(inside, structure=ndi.generate_binary_structure(2, 2))
    if m <= 1:
        return inside
    sizes = np.bincount(comp.ravel(), minlength=m + 1)
    sizes[0] = 0
    return comp == int(np.argmax(sizes))


def _net_out(p_net: np.ndarray) -> np.ndarray:
    """Bool, the network's outside: p1 + p2 > p0."""
    return np.asarray(p_net[0]) < np.asarray(p_net[1]) + np.asarray(p_net[2])


@dataclass
class PagePass:
    """A page's first pass, reused by `decide`: its `frame` (`frame_of`), the rectangle with its border points'
    shares `fit` (`border.side_shares`), the network's border `points` ((N, 2) page x, y) and its corner evidence
    `corners` (`corners.corner_evidence`)."""

    frame: Frame
    fit: RectFit
    points: np.ndarray
    corners: corners.PageCorners


def page_pass(rect: Rect | None, p_net: np.ndarray, p_learned: np.ndarray, lum: np.ndarray, model: BorderModel,
              L_max: float | None = None) -> PagePass | None:
    """The page's `PagePass` on its rectangle `rect` (None: no map region, and None back). `p_net` (3, h, w): the
    network's chances (border points, corner pieces); `p_learned`: the learned chances (arc readings); `L_max`: the
    year's largest page side, px (the radius grid's reference; None: the frame's long side)."""
    if rect is None:
        return None
    lum = np.asarray(lum, np.float32)
    shape = (int(lum.shape[0]), int(lum.shape[1]))
    pts = border.border_points(border.network_kept(p_net))
    fit = border.side_shares(pts, rect, model.point_side)
    frame = frame_of(rect)
    ev = corners.corner_evidence(frame, fit, _net_out(p_net), pts, lum, p_learned, model, shape, L_max=L_max)
    return PagePass(frame, fit, pts, ev)


def decide(
    p_net: np.ndarray,
    p_learned: np.ndarray,
    lum: np.ndarray,
    model: BorderModel,
    params: Params,
    bounds: blk.BlockBounds,
    maps: int = 1,
    page: PagePass | None = None,
    year_corners: corners.YearCorners | None = None,
) -> tuple[pixel.Decision, Cut | None]:
    """(Decision, Cut) of a page of luminance `lum` in [0, 1] (see the module).

    `p_net` (3, h, w): the network's calibrated chances (map, outside, removed block); `p_learned`: the learned chances
    (`learned.apply`), for the arc readings and the removed blocks. `maps` > 1: the per-pixel cut on `p_net`, Cut None.
    `page`: its `page_pass` (None: no map region, the frame is the four page edges and every corner square);
    `year_corners`: its year's corner style and radius (None: the page's own)."""
    if maps > 1:
        log.info("%d maps on the page: the per-pixel decision (the frame cut fits one map)", maps)
        return pixel.decide(p_net, lum, maps), None
    lum = np.asarray(lum, np.float32)
    shape = lum.shape
    if page is None:
        log.info("no map region in the network's chances: the frame is the four page edges")
        frame, boxes = Frame(), []
        cs = {c: corners.CornerChoice(c, "square", 1.0, None, None, 0.0) for c in CORNERS}
    else:
        frame = Frame(page.frame.phi, dict(page.frame.offset))
        cs = corners.decide_corners(frame, page.fit, _net_out(p_net), page.points, lum, p_learned, model, shape,
                                    year=year_corners, page=page.corners)
        for c, ch in cs.items():
            if ch.kind == "fillet":
                frame.arc[c] = ch.radius
        boxes = [ch.box for ch in cs.values() if ch.kind == "box"]

    K = frame.mask(shape) & ~boxes_mask(boxes, shape)
    D = cost_field(p_learned, lum)
    cands = blk.candidates(p_learned, D, K, frame, bounds)
    removed, bs = blk.accept(cands, D, K, params.lam_block)
    removed &= K

    kept = _one_region(K, removed)
    outside = ~kept & ~removed
    dropped = K & ~removed & ~kept
    ink = 1.0 - lum
    dec = pixel.Decision(outside, removed, 0.0, float(ink[dropped].sum(dtype=np.float64)),
                         float(ink[removed].sum(dtype=np.float64)))
    year = None if year_corners is None or page is None else {"p_round": year_corners.p_round}
    cut = Cut(frame, boxes, bs, cs, year)
    log.info("frame: sides %s; corners %s; %d boxes, %d blocks",
             ", ".join(f"{s} {'frame' if frame.framed(s) else 'page edge'}" for s in SIDES),
             ", ".join(cs[c].kind for c in CORNERS), len(boxes), len(bs))
    return dec, cut
