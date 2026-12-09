"""The frame rectangle from the network's output: the rectangle holding the most evidence of "inside the frame".

Coarse-to-fine search runs on the network's log odds alone: per cell, L = log P(inside) - log P(outside), inside =
class 0 (map) + class 2 (removed block), outside = class 1, P the mean over heads of softmax(logits / T) as
`run.chances` combines them, kept in logs (`log_odds`; nothing clipped). L at a cell is L of the logits bilinearly
sampled at its centre, as `layout.page_logits` upsamples them, times the cell's share of its area on the page
(`on_page`): off the page says nothing either way, so a side past the page's edge adds nothing at any tilt and only
printed evidence turns the rectangle. It maximises the sum over its cells:

1. coarse: cells of the network's own patch (w / cols by h / rows px) on a lattice turned phi degrees about the page
   centre (`geometry.Canvas`), every tilt k d0 in (-45, 45], d0 = atan(min cell / half the page's long side) (the
   tilt that moves a side's far end one cell); per tilt the exact maximum-sum sub-rectangle (`max_sum_rect`);
2. fine: per level the cells and the tilt step halve, the tilts best - dk, best, best + dk each start from the
   level before's rectangle and climb (`ascend`: each side's exact 1-D best, the others held, until none moves);
   while cells are over 1 px;
3. page px: the sides alone on page px at the best tilt (`ascend`). When the scan's luminance `lum` and the model's
   learned `chances` are given, this step and the corners (`corners.decide`) use `frame_log_odds`: bilinearly upsampled
   patch probability p1 = P(outside) blended with its calibrated ink outside chance `chances.frame_ink` according to
   each pixel's ink share (`c = ink * c_ink(p1) + (1 - ink) * p1`, `L = log((1 - c) / c)`), so printed frame bars sit
   outside the cut while blank paper and rounded corners keep the network's own probability log odds.
At one tilt, ties go to the smaller rectangle, so a side the scan cuts off runs past the page's edge and stops at its
first cell wholly off the page (`shape.frame_of` then takes it as the page edge); across tilts a tie keeps the tilt
found first (the coarse sweep's lowest, a fine level's current). A best sum <= 0 is no rectangle: an empty one scores 0.
No scan is upside down and a quarter turn only renames the sides (`_QUARTER`), so (-45, 45] covers every
rectangle. No number here is set by hand: `CHUNK` only bounds memory.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
import shapely
import torch
from torch.nn import functional as F

from sfzmaps.frame import layout, learned
from sfzmaps.frame.geometry import SIDES

CHUNK = 1 << 20  # computational (memory only): lattice cells sampled at a time, and max-sum rows' working block
# a quarter turn's side renaming: for phi +- 90 degrees, (top, bottom, left, right) take the old sides at these indices
_QUARTER = {+1: (3, 2, 0, 1), -1: (2, 3, 1, 0)}


@dataclass(frozen=True)
class Rect:
    """A rectangle on a page of `shape` (h, w), turned `phi` degrees about the page centre; side s keeps
    e_s - beta[s] >= 0 (e from `geometry.e_along` on `Canvas.page(phi, h, w)`)."""

    phi: float
    beta: dict[str, float]
    shape: tuple[int, int]


@dataclass(frozen=True)
class Lattice:
    """Cells su x sv px turned `phi` degrees about the centre of a page `shape` (h, w): column i spans u in
    [-w/2 + (i0 + i) su, ... + su), row j spans v in [-h/2 + (j0 + j) sv, ... + sv), over the turned page's extent.
    (u, v) as `geometry.Canvas.page`: u = c dx + s dy, v = -s dx + c dy about the page centre."""

    phi: float
    su: float
    sv: float
    shape: tuple[int, int]
    i0: int
    ni: int
    j0: int
    nj: int

    @classmethod
    def of(cls, phi: float, su: float, sv: float, shape: tuple[int, int]) -> Lattice:
        h, w = shape
        t = math.radians(phi)
        c, s = abs(math.cos(t)), abs(math.sin(t))
        hu, hv = c * w / 2 + s * h / 2, s * w / 2 + c * h / 2
        i0, i1 = math.floor((w / 2 - hu) / su), math.ceil((w / 2 + hu) / su)
        j0, j1 = math.floor((h / 2 - hv) / sv), math.ceil((h / 2 + hv) / sv)
        return cls(float(phi), float(su), float(sv), (int(h), int(w)), i0, i1 - i0, j0, j1 - j0)

    def u_edge(self, i):
        return -self.shape[1] / 2 + (self.i0 + np.asarray(i, np.float64)) * self.su

    def v_edge(self, j):
        return -self.shape[0] / 2 + (self.j0 + np.asarray(j, np.float64)) * self.sv

    def rect(self, r0: int, r1: int, c0: int, c1: int) -> Rect:
        """The `Rect` of rows r0..r1 and columns c0..c1 (inclusive)."""
        beta = {"top": float(self.v_edge(r0)), "bottom": float(-self.v_edge(r1 + 1)),
                "left": float(self.u_edge(c0)), "right": float(-self.u_edge(c1 + 1))}
        return Rect(self.phi, beta, self.shape)

    def cells(self, rect: Rect) -> tuple[int, int, int, int]:
        """(r0, r1, c0, c1): `rect` (at this lattice's tilt) to the nearest cell edges, inside the lattice, one cell at
        least."""
        h, w = self.shape
        b = rect.beta
        c0 = int(np.clip(round((b["left"] + w / 2) / self.su) - self.i0, 0, self.ni - 1))
        c1 = int(np.clip(round((-b["right"] + w / 2) / self.su) - self.i0 - 1, c0, self.ni - 1))
        r0 = int(np.clip(round((b["top"] + h / 2) / self.sv) - self.j0, 0, self.nj - 1))
        r1 = int(np.clip(round((-b["bottom"] + h / 2) / self.sv) - self.j0 - 1, r0, self.nj - 1))
        return r0, r1, c0, c1


def on_page(lat: Lattice, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Each cell's share of its area on the page, cells centred at page points (x, y): 1 or 0 for cells wholly on or
    off it (centre farther than half the cell's diagonal from the page's edge), else the exact share of the turned
    cell inside [0, w] x [0, h] (polygon clipping)."""
    h, w = lat.shape
    r = math.hypot(lat.su, lat.sv) / 2
    out = ((x > r) & (x < w - r) & (y > r) & (y < h - r)).astype(np.float64)
    near = ~((x < -r) | (x > w + r) | (y < -r) | (y > h + r)) & (out == 0)
    if near.any():
        t = math.radians(lat.phi)
        c, s = math.cos(t), math.sin(t)
        corners = []
        for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):  # the cell's corners, turned as `Canvas.xy`
            a, b = du * lat.su / 2, dv * lat.sv / 2
            corners.append(np.stack([x[near] + c * a - s * b, y[near] + s * a + c * b], -1))
        cells = shapely.polygons(np.stack(corners, 1))
        out[near] = shapely.area(shapely.intersection(cells, shapely.box(0, 0, w, h))) / (lat.su * lat.sv)
    return out


def log_odds(zs: Sequence[np.ndarray], temperature: float, lat: Lattice) -> np.ndarray:
    """(nj, ni) float64 per cell: L at its centre (module docstring) times its share on the page (`on_page`), so the
    page's edge adds nothing at any tilt and off the page is 0. `zs`: each head's (3, rows, cols) patch logits."""
    h, w = lat.shape
    z = torch.from_numpy(np.concatenate([np.asarray(a, np.float32) for a in zs]))[None] / float(temperature)
    n = len(zs)
    t = math.radians(lat.phi)
    c, s = math.cos(t), math.sin(t)
    u = lat.u_edge(np.arange(lat.ni) + 0.5)
    out = np.zeros((lat.nj, lat.ni))
    step = max(1, CHUNK // max(lat.ni, 1))
    for a in range(0, lat.nj, step):
        v = lat.v_edge(np.arange(a, min(lat.nj, a + step)) + 0.5)
        U, V = np.meshgrid(u, v)
        x, y = w / 2 + c * U - s * V, h / 2 + s * U + c * V  # `Canvas.xy`
        share = on_page(lat, x, y)
        on = share > 0
        if not on.any():
            continue
        # grid_sample's x = -1 / +1 are the page's outer edges (align_corners False): page x maps to 2 x / w - 1;
        # a centre off the page reads the edge's logits (border padding, as `layout.page_logits` clamps)
        g = torch.from_numpy(np.stack([2 * x[on] / w - 1, 2 * y[on] / h - 1], -1).astype(np.float32))
        q = F.grid_sample(z, g[None, None], mode="bilinear", padding_mode="border", align_corners=False)
        q = q[0, :, 0].reshape(n, 3, -1)
        norm = torch.logsumexp(q, dim=1)  # float32: logits to ~1e-6, far below a cell's L
        inside = torch.logsumexp(torch.logaddexp(q[:, 0], q[:, 2]) - norm, dim=0)
        outside = torch.logsumexp(q[:, 1] - norm, dim=0)
        block = np.zeros(U.shape)
        block[on] = (inside - outside).numpy() * share[on]
        out[a:a + len(v)] = block
    return out


def frame_log_odds(zs: Sequence[np.ndarray], temperature: float, lum: np.ndarray, chances: learned.Chances,
                   lat: Lattice) -> np.ndarray:
    """(nj, ni) float64 per cell on `lat`: calibrated inside-vs-outside log odds combining bilinearly-upsampled patch
    probability p1 = P(outside) with the scan's luminance `lum` through the learned `frame_ink` curve
    (`c = ink * c_ink(p1) + (1 - ink) * p1`, `L = log((1 - c) / c)`), times each cell's share on the page
    (`on_page`)."""
    h, w = lat.shape
    p1_patch = layout.combine(zs, temperature)[1]
    rows, cols = p1_patch.shape
    t = math.radians(lat.phi)
    c, s = math.cos(t), math.sin(t)
    pw, ph = w / cols, h / rows
    # Affine from patch pixel centres ((pc + 0.5)*pw, (pr + 0.5)*ph) to lattice cell centres (i, j)
    ox, oy = 0.5 * pw - w / 2.0, 0.5 * ph - h / 2.0
    M_p = np.array([
        [c * pw / lat.su, s * ph / lat.su, (c * ox + s * oy + w / 2.0) / lat.su - lat.i0 - 0.5],
        [-s * pw / lat.sv, c * ph / lat.sv, (-s * ox + c * oy + h / 2.0) / lat.sv - lat.j0 - 0.5],
    ], dtype=np.float64)
    p1 = cv2.warpAffine(np.ascontiguousarray(p1_patch, np.float32), M_p, (lat.ni, lat.nj),
                        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Affine from page pixel centres (x + 0.5, y + 0.5) to lattice cell centres (i, j)
    lx, ly = 0.5 - w / 2.0, 0.5 - h / 2.0
    M_l = np.array([
        [c / lat.su, s / lat.su, (c * lx + s * ly + w / 2.0) / lat.su - lat.i0 - 0.5],
        [-s / lat.sv, c / lat.sv, (-s * lx + c * ly + h / 2.0) / lat.sv - lat.j0 - 0.5],
    ], dtype=np.float64)
    lum_w = cv2.warpAffine(np.ascontiguousarray(lum, np.float32), M_l, (lat.ni, lat.nj),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    u = lat.u_edge(np.arange(lat.ni) + 0.5)
    out = np.zeros((lat.nj, lat.ni), np.float64)
    step = max(1, CHUNK // max(lat.ni, 1))
    for a in range(0, lat.nj, step):
        b = min(lat.nj, a + step)
        v = lat.v_edge(np.arange(a, b) + 0.5)
        U, V = np.meshgrid(u, v)
        x, y = w / 2 + c * U - s * V, h / 2 + s * U + c * V
        share = on_page(lat, x, y)
        on = share > 0
        if not on.any():
            continue
        p1_b = np.clip(p1[a:b][on].astype(np.float64), learned.EPS, 1.0 - learned.EPS)
        ink_b = np.clip(1.0 - lum_w[a:b][on].astype(np.float64), 0.0, 1.0)
        c_ink = learned.outside_chance(p1_b, chances.frame_ink)
        c_mix = np.clip(ink_b * c_ink + (1.0 - ink_b) * p1_b, learned.EPS, 1.0 - learned.EPS)
        val = np.log((1.0 - c_mix) / c_mix)
        block = np.zeros(U.shape, np.float64)
        block[on] = val * share[on]
        out[a:b] = block
    return out


def max_sum_rect(L: np.ndarray) -> tuple[float, int, int, int, int]:
    """(sum, r0, r1, c0, c1), inclusive, of the maximum-sum sub-rectangle of `L`, exact: every top row against every
    bottom row, the best column interval by prefix sums; then `trim` (ties to the smaller)."""
    R, C = L.shape
    S = np.vstack([np.zeros((1, C)), np.cumsum(L, axis=0)])  # running sums down the rows
    best = (-math.inf, 0, 0, 0, 0)
    step = max(1, CHUNK // max(R * C, 1))
    for a in range(0, R, step):
        r0 = np.arange(a, min(R, a + step))
        col = S[None, 1:, :] - S[r0, None, :]  # (k, R, C): rows r0..r1 summed per column
        P = np.concatenate([np.zeros(col.shape[:2] + (1,)), np.cumsum(col, axis=2)], axis=2)
        m = np.minimum.accumulate(P[:, :, :-1], axis=2)
        val = P[:, :, 1:] - m  # the best interval ending at each column
        val = np.where((np.arange(R)[None, :] >= r0[:, None])[:, :, None], val, -np.inf)
        k, r1, c1 = np.unravel_index(int(np.argmax(val)), val.shape)
        if val[k, r1, c1] > best[0]:
            p = P[k, r1, :c1 + 1]
            c0 = int(np.flatnonzero(p == p.min())[-1])
            best = (float(val[k, r1, c1]), int(r0[k]), int(r1), c0, int(c1))
    return (best[0], *trim(L, *best[1:]))


def trim(L: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> tuple[int, int, int, int]:
    """The rectangle less every edge row or column summing to exactly 0 (it adds nothing), one cell at least."""
    while True:
        if r1 > r0 and L[r0, c0:c1 + 1].sum() == 0:
            r0 += 1
        elif r1 > r0 and L[r1, c0:c1 + 1].sum() == 0:
            r1 -= 1
        elif c1 > c0 and L[r0:r1 + 1, c0].sum() == 0:
            c0 += 1
        elif c1 > c0 and L[r0:r1 + 1, c1].sum() == 0:
            c1 -= 1
        else:
            return r0, r1, c0, c1


def _best_span(x: np.ndarray, lo: int, hi: int, move_lo: bool) -> int:
    """With the other end held, the end maximising sum(x[lo..hi]): `move_lo` picks lo in [0, hi], else hi in
    [lo, len(x) - 1]; ties to the shorter span."""
    if move_lo:
        s = np.cumsum(x[hi::-1])[::-1]  # s[k] = sum x[k..hi]
        return int(np.flatnonzero(s == s.max())[-1])
    s = np.cumsum(x[lo:])
    return lo + int(np.flatnonzero(s == s.max())[0])


def ascend(L: np.ndarray, r0: int, r1: int, c0: int, c1: int) -> tuple[float, int, int, int, int]:
    """(sum, r0, r1, c0, c1): from the given rectangle, each side in turn to its exact 1-D best with the others held
    (`_best_span`), until no side moves. The sum never falls, and at an equal sum the rectangle only shrinks."""
    while True:
        old = (r0, r1, c0, c1)
        rows = L[:, c0:c1 + 1].sum(axis=1)
        r0 = _best_span(rows, r0, r1, True)
        r1 = _best_span(rows, r0, r1, False)
        cols = L[r0:r1 + 1].sum(axis=0)
        c0 = _best_span(cols, c0, c1, True)
        c1 = _best_span(cols, c0, c1, False)
        if (r0, r1, c0, c1) == old:
            return float(L[r0:r1 + 1, c0:c1 + 1].sum()), r0, r1, c0, c1


def _upright(phi: float, beta: dict[str, float]) -> tuple[float, dict[str, float]]:
    """The same rectangle with phi in (-45, 45], its sides renamed by quarter turns (`_QUARTER`)."""
    b = [beta[s] for s in SIDES]
    while not -45.0 < phi <= 45.0:
        turn = 1 if phi <= -45.0 else -1
        phi += 90.0 * turn
        b = [b[i] for i in _QUARTER[turn]]
    return phi, dict(zip(SIDES, b))


@dataclass(frozen=True, eq=False)
class Fit:
    """The fitted `rect`, its summed log odds `score`, and the page-px `lattice` it was found on with its cells' L
    (`log_odds`), the rectangle's `cells` (r0, r1, c0, c1) there and the network's `patch` (height, width, px), for
    the corners (`corners.decide`)."""

    rect: Rect
    score: float
    lattice: Lattice
    L: np.ndarray
    cells: tuple[int, int, int, int]
    patch: tuple[float, float]


def fit(zs: Sequence[np.ndarray], temperature: float, shape: tuple[int, int],
        lum: np.ndarray | None = None, chances: learned.Chances | None = None) -> Fit | None:
    """The page's rectangle (module docstring) from each head's patch logits `zs` at `temperature` on a page of
    `shape` (h, w); None when no rectangle has a positive sum. When both `lum` and `chances` are given, the final
    page-px lattice uses `frame_log_odds` so frame-border ink is cut while blank map paper stays kept."""
    if (lum is None) != (chances is None):
        raise ValueError("pass both lum and chances, or neither")
    h, w = int(shape[0]), int(shape[1])
    if lum is not None and np.shape(lum) != (h, w):
        raise ValueError(f"lum shape {np.shape(lum)} does not match page shape {(h, w)}")
    rows, cols = np.shape(zs[0])[1:]
    su, sv = w / cols, h / rows
    half_long = max(h, w) / 2.0

    def d(cell: float) -> float:  # degrees turning a side's far end by one cell
        return math.degrees(math.atan(cell / half_long))

    d0 = d(min(su, sv))
    best = None
    for k in range(math.floor(-45.0 / d0) + 1, math.floor(45.0 / d0) + 1):
        lat = Lattice.of(k * d0, su, sv, (h, w))
        sc, *idx = max_sum_rect(log_odds(zs, temperature, lat))
        if best is None or sc > best[0]:
            best = (sc, lat.rect(*idx))
    if best is None or not best[0] > 0:
        return None
    rect = best[1]
    level = 1
    while min(su, sv) / 2 ** level > 1.0:
        cu, cv = su / 2 ** level, sv / 2 ** level
        step = d(min(cu, cv))
        tried = None
        for dphi in (0.0, -step, step):  # the current tilt first: it keeps ties
            phi, beta = _upright(rect.phi + dphi, rect.beta)
            lat = Lattice.of(phi, cu, cv, (h, w))
            sc, *idx = ascend(log_odds(zs, temperature, lat), *lat.cells(Rect(phi, beta, (h, w))))
            if tried is None or sc > tried[0]:
                tried = (sc, lat.rect(*idx))
        rect = tried[1]
        level += 1
    lat = Lattice.of(rect.phi, 1.0, 1.0, (h, w))
    L = log_odds(zs, temperature, lat) if lum is None else frame_log_odds(zs, temperature, lum, chances, lat)
    sc, *idx = ascend(L, *lat.cells(rect))
    return Fit(lat.rect(*idx), sc, lat, L, tuple(idx), (sv, su)) if sc > 0 else None
