"""Each corner of the frame: square, rounded or a legend box, whichever keeps the most of the network's log odds.

On the page-px lattice the rectangle was found on (`sumrect.Fit`), each cell's L = log P(inside) - log P(outside)
(area-weighted at the page's edge). Seen from a corner, a cell's centre lies a, b px inward of the corner's two sides:
  box A x B (whole px) cuts the cells with a < A and b < B: every A, B inside the frame, by 2-D running sums;
  rounded r (whole px) cuts the cells whose fillet radius a + b + sqrt(2 a b) is below r (as `geometry.Lines.kept`
    cuts px), at most r (1 - 1/sqrt 2) deep from each side: every r up to the frame's shorter side, by running sums.
A cut must reach at least one network patch (`Fit.patch`) into the frame in each direction: a thinner one lies
between the network's own cells (its logits are interpolated there), so the network does not say it. The corner
takes the cut removing the lowest sum when that sum is below 0 (cutting it keeps more L); among equal sums the smaller
cut; else it stays square. A rounded corner needs both sides framed, a box one; between two page-edge sides the
corner is square. Each corner is decided on its own. No number here is set by hand.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from sfzmaps.frame.geometry import CORNERS, CornerBox, Frame
from sfzmaps.frame.sumrect import Fit

_DEPTH = 1.0 - 1.0 / math.sqrt(2.0)  # a rounded corner's cut, deepest at the diagonal: r (1 - 1/sqrt 2) from each side


@dataclass(frozen=True)
class Corner:
    """A corner's decision: `kind` "square", "rounded" or "box"; `radius` (px, rounded), `box` (box), `size` the box's
    depths (across its top/bottom side, across its left/right side, px), `cut` the summed L the cut removes."""

    corner: tuple[str, str]
    kind: str
    radius: float = 0.0
    box: CornerBox | None = None
    size: tuple[float, float] = (0.0, 0.0)
    cut: float = 0.0


def quadrant(L: np.ndarray, cells: tuple[int, int, int, int], corner: tuple[str, str]) -> np.ndarray:
    """The rectangle's cells of `L` turned so the corner is [0, 0]: row i lies i px from the corner's top/bottom side,
    column j j px from its left/right side."""
    r0, r1, c0, c1 = cells
    q = L[r0:r1 + 1, c0:c1 + 1]
    if corner[0] == "bottom":
        q = q[::-1]
    if corner[1] == "right":
        q = q[:, ::-1]
    return q


def best_box(q: np.ndarray, least: tuple[int, int] = (1, 1)) -> tuple[float, int, int]:
    """(summed L, A, B) of the box {i < A, j < B}, A >= least[0], B >= least[1], with the lowest sum; ties to the
    smallest. (0, 0, 0) when no box that large fits."""
    S = q.cumsum(0).cumsum(1)[least[0] - 1:, least[1] - 1:]
    if S.size == 0:
        return 0.0, 0, 0
    low = S.min()
    i, j = np.nonzero(S == low)
    i, j = i + least[0], j + least[1]
    k = int(np.argmin(i * j))
    return float(low), int(i[k]), int(j[k])


def best_round(q: np.ndarray, least: int = 1) -> tuple[float, int]:
    """(summed L, r) of the rounded corner cutting the cells of fillet radius rho < r with the lowest sum, r in
    least .. the shorter side; ties to the smallest r; (0, 0) when none fits. Cell centres at a = i + 1/2, b = j + 1/2."""
    n = min(q.shape)
    if least > n:
        return 0.0, 0
    a = np.arange(n) + 0.5
    rho = a[:, None] + a[None, :] + np.sqrt(2.0 * a[:, None] * a[None, :])
    # cut by r iff rho < r, i.e. floor(rho) < r for whole r: running sums over floor(rho)
    k = np.floor(rho).astype(np.int64)
    inside = k < n
    S = np.cumsum(np.bincount(k[inside], weights=q[:n, :n][inside], minlength=n)[:n])[least - 1:]
    r = int(np.argmin(S))
    return float(S[r]), r + least


def decide(fit: Fit, frame: Frame) -> dict[tuple[str, str], Corner]:
    """The four corners of `frame` (the rectangle of `fit` with its page-edge sides unframed), see the module."""
    ph, pw = fit.patch
    least_box = (math.ceil(ph), math.ceil(pw))
    least_r = math.ceil(max(ph, pw) / _DEPTH)
    out = {}
    for c in CORNERS:
        framed = [frame.framed(s) for s in c]
        if not any(framed):
            out[c] = Corner(c, "square")
            continue
        q = quadrant(fit.L, fit.cells, c)
        best = Corner(c, "square")
        b_sum, A, B = best_box(q, least_box)
        if b_sum < 0:
            inner = {c[0]: fit.rect.beta[c[0]] + A, c[1]: fit.rect.beta[c[1]] + B}
            best = Corner(c, "box", box=CornerBox(c, fit.rect.phi, inner), size=(float(A), float(B)), cut=b_sum)
        if all(framed):
            r_sum, r = best_round(q, least_r)
            if r_sum < min(best.cut, 0.0) or (r_sum < 0 and r_sum == best.cut and _fillet_area(r) < A * B):
                best = Corner(c, "rounded", radius=float(r), cut=r_sum)
        out[c] = best
    return out


def _fillet_area(r: int) -> int:
    """The cells a rounded corner of radius r cuts (rho < r)."""
    a = np.arange(r) + 0.5
    return int(np.count_nonzero(a[:, None] + a[None, :] + np.sqrt(2.0 * a[:, None] * a[None, :]) < r))
