"""The frame cut of a one-map page, from the network's output and learned ink chances.

1. the rectangle holding the most evidence of "inside the frame" (`sumrect.fit`: network log odds coarse-to-fine, then
   calibrated frame log odds on page px) as the frame (`frame_of`): a side whose line lies outside the page at
   the page edge's middle is the page edge and cuts nothing; a rectangle with no side on the page is the page itself
   (tilt 0: nothing on the page says how it turns);
2. each corner square, rounded or a legend box, whichever keeps the most of the same field (`corners.decide`, corner
   boxes bounded by `corners.CornerBounds` from the training labels);
3. removed blocks inside the cut on the learned chances (`blocks`), cost D = ink x (p0 - p1 - p2), D > 0 cheaper kept;
4. kept: the largest 8-connected piece, removed blocks its only holes.
Typed numbers: `Params.lam_block`, the block bounds. Several maps: `decide.decide` per pixel.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np

from sfzmaps.frame import blocks as blk
from sfzmaps.frame import corners
from sfzmaps.frame import decide as pixel
from sfzmaps.frame.geometry import CORNERS, SIDES, CornerBox, Frame, boxes_mask, cost_field, half
from sfzmaps.frame.sumrect import Fit, Rect

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Params:
    """`lam_block`: the price of one removed block (typed, `run.PARAMS`)."""

    lam_block: float


@dataclass
class Cut:
    """A page's frame decision: `frame` (rounded corners' radii in `Frame.arc`), corner `boxes`, removed `blocks` and
    each corner's `corners.Corner`."""

    frame: Frame
    boxes: list[CornerBox]
    blocks: list[blk.Block]
    corners: dict[tuple, corners.Corner]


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
    n_cc, comp, stats, _ = cv2.connectedComponentsWithStats(inside.view(np.uint8), connectivity=8)
    if n_cc <= 2:
        return inside
    return comp == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def fit_frame_and_corners(fit: Fit | None, corner_bounds: corners.CornerBounds | None = None) -> tuple[Frame, dict]:
    """Extract the `(Frame, {corner: Corner})` from `fit` so `fit` (including `fit.L`) can be freed before allocating
    full-page learned chances."""
    if fit is None:
        log.info("no map region in the network's chances: the frame is the four page edges")
        return Frame(), {c: corners.Corner(c, "square") for c in CORNERS}
    frame = frame_of(fit.rect)
    cs = corners.decide(fit, frame, bounds=corner_bounds) if any(frame.framed(s) for s in SIDES) else \
        {c: corners.Corner(c, "square") for c in CORNERS}
    for c, ch in cs.items():
        if ch.kind == "rounded":
            frame.arc[c] = ch.radius
    return frame, cs


def decide_from_frame(frame: Frame, cs: dict, p_learned: np.ndarray | None, lum: np.ndarray, params: Params,
                      bounds: blk.BlockBounds, *, D: np.ndarray | None = None,
                      p2_hi: np.ndarray | None = None) -> tuple[pixel.Decision, Cut]:
    """Finish a single-map page's decision given its fitted `frame` and corners `cs`.  Accepts either full
    `p_learned` `(3, h, w)` or precomputed `(D, p2_hi)` to avoid holding a 3-plane float32 array in RAM."""
    lum = np.asarray(lum, np.float32)
    shape = lum.shape
    boxes = [ch.box for ch in cs.values() if ch.kind == "box"]

    K = frame.mask(shape) & ~boxes_mask(boxes, shape)
    if p2_hi is not None and not p2_hi.any():
        removed = np.zeros(shape, bool)
        bs: list[blk.Block] = []
    else:
        if (D is None or p2_hi is None) and p_learned is None:
            raise ValueError("decide_from_frame requires p_learned when D or p2_hi is omitted")
        if D is None:
            D = cost_field(p_learned, lum)
        cands = blk.candidates(p_learned if p2_hi is None else p2_hi, D, K, frame, bounds)
        removed, bs = blk.accept(cands, D, K, params.lam_block)
        removed &= K

    kept = _one_region(K, removed) if (bs or boxes) else K
    outside = ~kept & ~removed
    dropped = K & ~removed & ~kept
    ink = 1.0 - lum
    dec = pixel.Decision(outside, removed, 0.0, float(ink[dropped].sum(dtype=np.float64)),
                         float(ink[removed].sum(dtype=np.float64)))
    log.info("frame: sides %s; corners %s; %d blocks",
             ", ".join(f"{s} {'frame' if frame.framed(s) else 'page edge'}" for s in SIDES),
             ", ".join(cs[c].kind for c in CORNERS), len(bs))
    return dec, Cut(frame, boxes, bs, cs)


def decide(p_net: np.ndarray, p_learned: np.ndarray, lum: np.ndarray, fit: Fit | None, params: Params,
           bounds: blk.BlockBounds, maps: int = 1,
           corner_bounds: corners.CornerBounds | None = None) -> tuple[pixel.Decision, Cut | None]:
    """(Decision, Cut) of a page of luminance `lum` in [0, 1] (see the module).

    `p_net` (3, h, w): the network's calibrated chances (map, outside, removed block), for the per-pixel cut of a page
    of `maps` > 1 maps (Cut None); `p_learned`: the learned chances (`learned.apply`), for the removed blocks. `fit`:
    the page's `sumrect.fit` (None: no map region, the frame is the four page edges, every corner square)."""
    if maps > 1:
        log.info("%d maps on the page: the per-pixel decision (the frame cut fits one map)", maps)
        return pixel.decide(p_net, lum, maps), None
    frame, cs = fit_frame_and_corners(fit, corner_bounds)
    return decide_from_frame(frame, cs, p_learned, lum, params, bounds)
