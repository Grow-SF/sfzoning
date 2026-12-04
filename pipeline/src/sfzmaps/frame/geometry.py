"""What the frame decision's parts share: the cost field, the turned frame's coordinates (`Canvas`), the frame itself
(`Frame`, drawn by `Lines`), the corner legend boxes (`CornerBox`) and a pooling helper.  `shape` chains the decision;
`border`, `snap` and `corners` fit the frame, `blocks` the removed blocks.

**Sign.** `cost_field` gives, per pixel, D = ink x (COST_MAP p0 - COST_FRAME (p1 + p2)): the expected cost of deleting
the pixel less the expected cost of keeping it, so D > 0 means "cheaper kept" (map ink), D < 0 "cheaper deleted"
(frame or block ink), and paper (no ink) costs nothing either way.

**Geometry.**  The frame is turned by `phi` degrees about the page centre.  With (u, v) the turned coordinates of a
pixel's centre, each side measures e, the distance inward from it (top: v, bottom: -v, left: u, right: -u), and
"along", the coordinate along it.  A side keeps the pixels with e >= its line, beta + tilt x (along - m) + bow x
(1 - t^2), where m is the middle of the side between its neighbours and t runs from -1 to 1 along it.  A side's
`offset` is its line's distance inward from the page edge's midpoint (beta = offset - cos(phi) x half the page across
it).  **An offset of 0 means the side has no frame: it is the page's own edge** (label rule 5), not turned by phi,
tilted or bowed, and it cuts nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from sfzmaps.frame.decide import COST_FRAME, COST_MAP

SIDES = ("top", "bottom", "left", "right")
CORNERS = (("top", "left"), ("top", "right"), ("bottom", "left"), ("bottom", "right"))


def cost_field(p: np.ndarray, lum: np.ndarray) -> np.ndarray:
    """D = ink x (COST_MAP p0 - COST_FRAME (p1 + p2)), float32, ink = 1 - lum.  D > 0: cheaper kept."""
    p = np.asarray(p, np.float32)
    ink = 1.0 - np.asarray(lum, np.float32)
    return (ink * (np.float32(COST_MAP) * p[0] - np.float32(COST_FRAME) * (p[1] + p[2]))).astype(np.float32)


def pool(a: np.ndarray, s: int) -> np.ndarray:
    """Sums over s x s cells (the page padded with zeros to a multiple of s)."""
    if s == 1:
        return np.ascontiguousarray(a, np.float32)
    h, w = a.shape
    H, W = -(-h // s) * s, -(-w // s) * s
    b = np.zeros((H, W), np.float32)
    b[:h, :w] = a
    return b.reshape(H // s, s, W // s, s).sum((1, 3), dtype=np.float32)


def half(side: str, h: int, w: int) -> float:
    """Half the page across `side`."""
    return h / 2.0 if side in ("top", "bottom") else w / 2.0


def e_along(side, u, v):
    """(e, along) of frame coordinates (u, v) seen from `side`."""
    return {"top": (v, u), "bottom": (-v, u), "left": (u, v), "right": (-u, v)}[side]


def uv_of(side, e, along):
    """The inverse of `e_along`: (u, v) of (e, along) seen from `side`."""
    return {"top": (along, e), "bottom": (along, -e), "left": (e, along), "right": (-e, along)}[side]


class Canvas:
    """Page coordinates -> the frame turned by `phi` degrees about (cx, cy): u = c dx + s dy, v = -s dx + c dy, with
    (dx, dy) from (cx, cy) to a pixel's centre.  Canvas pixel (j, i) covers u in [i - U, i - U + 1) and v in
    [j - V, j - V + 1); U and V are multiples of 8 and exceed the turned page's half extents, so cells of s | 8 line up
    and the canvas edge lies outside the page."""

    def __init__(self, phi: float, cx: float, cy: float, hu: float, hv: float):
        self.phi, self.cx, self.cy = float(phi), float(cx), float(cy)
        t = math.radians(phi)
        self.c, self.sn = math.cos(t), math.sin(t)
        self.U = int(math.ceil((hu + 2) / 8.0) * 8)
        self.V = int(math.ceil((hv + 2) / 8.0) * 8)

    @classmethod
    def page(cls, phi: float, h: int, w: int) -> Canvas:
        t = math.radians(phi)
        c, s = abs(math.cos(t)), abs(math.sin(t))
        return cls(phi, w / 2.0, h / 2.0, c * w / 2 + s * h / 2, s * w / 2 + c * h / 2)

    def uv(self, x, y):
        """(u, v) of the centres of page pixels (x, y)."""
        dx = np.asarray(x, np.float64) + 0.5 - self.cx
        dy = np.asarray(y, np.float64) + 0.5 - self.cy
        return self.c * dx + self.sn * dy, -self.sn * dx + self.c * dy

    def xy(self, u, v):
        """Page coordinates (continuous) of (u, v)."""
        return self.cx + self.c * u - self.sn * v, self.cy + self.sn * u + self.c * v

    def cells(self, s: int) -> tuple[int, int]:
        return 2 * self.V // s, 2 * self.U // s

    def EA(self, side: str) -> tuple[int, int]:
        """(E, A): seen from `side`, row k covers e in [k - E, k - E + 1), column a covers along in [a - A, ...)."""
        return (self.V, self.U) if side in ("top", "bottom") else (self.U, self.V)

    def warp(self, src: np.ndarray, s_src: int, s: int, window=None, x_off: float = 0.0, y_off: float = 0.0):
        """`src` (page pixels pooled by s_src, its pixel (0, 0) at page (x_off, y_off)) drawn on the canvas at cells of
        s px, bilinear, over window (j0, j1, i0, i1) in cells (default the whole canvas)."""
        nj, ni = self.cells(s)
        j0, j1, i0, i1 = window or (0, nj, 0, ni)
        c, sn = self.c, self.sn
        ox, oy = x_off + s_src / 2.0 - self.cx, y_off + s_src / 2.0 - self.cy
        M = np.array(
            [
                [c * s_src / s, sn * s_src / s, (c * ox + sn * oy + self.U - s / 2.0) / s - i0],
                [-sn * s_src / s, c * s_src / s, (-sn * ox + c * oy + self.V - s / 2.0) / s - j0],
            ]
        )
        return cv2.warpAffine(
            np.ascontiguousarray(src, np.float32),
            M,
            (int(i1 - i0), int(j1 - j0)),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )


@dataclass
class Frame:
    """The frame: turned by `phi` degrees; per side the offset (px inward of the page edge's midpoint; 0 = the page's
    own edge), a tilt deviation (degrees) and a bow (px at the middle, + = inward); per corner a fillet radius (px)."""

    phi: float = 0.0
    offset: dict = field(default_factory=lambda: dict.fromkeys(SIDES, 0.0))
    tilt: dict = field(default_factory=lambda: dict.fromkeys(SIDES, 0.0))
    bow: dict = field(default_factory=lambda: dict.fromkeys(SIDES, 0.0))
    arc: dict = field(default_factory=lambda: dict.fromkeys(CORNERS, 0.0))

    def framed(self, side: str) -> bool:
        return self.offset[side] > 0

    def mask(self, shape: tuple[int, int], chunk: int = 1024) -> np.ndarray:
        """Bool, True = kept by the frame (before corner boxes and blocks), by the pixel-centre rule."""
        h, w = shape
        g = Lines(self, h, w)
        K = np.zeros((h, w), bool)
        for y0 in range(0, h, chunk):
            y1 = min(h, y0 + chunk)
            y, x = np.mgrid[y0:y1, 0:w]
            K[y0:y1] = g.kept(*g.cv.uv(x, y))
        return K


class Lines:
    """A frame's lines on a page of h x w: the canvas, each side's beta (page-edge sides: the canvas edge, which cuts
    nothing), the tilts as slopes, and the bound of each side along it."""

    def __init__(self, fr: Frame, h: int, w: int):
        self.fr, self.h, self.w = fr, h, w
        self.cv = Canvas.page(fr.phi, h, w)
        c = math.cos(math.radians(fr.phi))
        self.beta = {s: fr.offset[s] - c * half(s, h, w) if fr.framed(s) else -float(self.cv.EA(s)[0]) for s in SIDES}
        self.slope = {s: math.tan(math.radians(fr.tilt[s])) if fr.framed(s) else 0.0 for s in SIDES}
        self.bow = {s: fr.bow[s] if fr.framed(s) else 0.0 for s in SIDES}

    def offset_of(self, side: str, beta: float) -> float:
        return beta + math.cos(math.radians(self.fr.phi)) * half(side, self.h, self.w)

    def ends(self, side: str) -> tuple[float, float]:
        b = self.beta
        return (b["left"], -b["right"]) if side in ("top", "bottom") else (b["top"], -b["bottom"])

    def bound(self, side: str, along):
        lo, hi = self.ends(side)
        m, hw = (lo + hi) / 2.0, max((hi - lo) / 2.0, 1.0)
        t = (along - m) / hw
        return self.beta[side] + self.slope[side] * (along - m) + self.bow[side] * (1.0 - t * t)

    def kept(self, u, v) -> np.ndarray:
        """Kept by the frame at frame coordinates (u, v)."""
        keep = np.ones(np.shape(u), bool)
        dist = {}
        for side in SIDES:
            if not self.fr.framed(side):
                continue
            e, al = e_along(side, u, v)
            dist[side] = e - self.bound(side, al)
            keep &= dist[side] >= 0
        for c in CORNERS:
            r = self.fr.arc[c]
            if r <= 0 or c[0] not in dist or c[1] not in dist:
                continue
            a, b = dist[c[0]], dist[c[1]]
            near = keep & (a >= 0) & (b >= 0) & (a < r) & (b < r)
            if near.any():
                an, bn = a[near], b[near]
                idx = np.flatnonzero(near.ravel())[an + bn + np.sqrt(2.0 * an * bn) < r]
                keep.ravel()[idx] = False
        return keep


@dataclass(frozen=True)
class CornerBox:
    """A legend box cut from a corner of the frame: on `Canvas.page(phi, h, w)`, the px whose inward coordinate `e`
    (`e_along`) is below `inner[s]` for both of the corner's sides s are cut.  `inner[s]` is the box's edge parallel
    to s, on its map side; a page-edge side's box reaches the page's own edge."""

    corner: tuple[str, str]
    phi: float
    inner: dict[str, float]


def boxes_mask(boxes: list[CornerBox], shape: tuple[int, int], chunk: int = 1024) -> np.ndarray:
    """Bool, True = cut by one of the corner `boxes`, by the pixel-centre rule (`chunk` rows at a time,
    computational)."""
    h, w = shape
    out = np.zeros((h, w), bool)
    for bx in boxes:
        cv = Canvas.page(bx.phi, h, w)
        for y0 in range(0, h, chunk):
            y1 = min(h, y0 + chunk)
            y, x = np.mgrid[y0:y1, 0:w]
            u, v = cv.uv(x, y)
            cut = np.ones(u.shape, bool)
            for s in bx.corner:
                cut &= e_along(s, u, v)[0] < bx.inner[s]
            out[y0:y1] |= cut
    return out
