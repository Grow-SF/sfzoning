"""The network's border, rectangles on a page, and the border points' shares about a rectangle.

Kept region: the largest 8-connected region with p0 >= p1 + p2. Border: every px of its outer contour (the corners'
evidence, `corners`). Each point lies on a side or elsewhere, with per-page shares:
    side s:     share_s * family(e_s - beta_s) / extent_s   (extent: page width for top/bottom, height for left/right)
    elsewhere:  share_e / (h w)                              (corner pieces, wobbles over blank paper)
`side_shares`: the shares about a fixed rectangle (the frame's, `sumrect`), family `BorderModel.point_side`.
`fit_rectangle`: a rectangle (tilt and four betas) fitted by EM with one Gaussian of fitted sd, for a label's outline
(`measure.label_frame`). Coordinates as `geometry`: phi degrees about the page centre (`Canvas.page`), e from
`geometry.e_along`, a side keeps e - beta >= 0. Points are page (column, row), taken at px centres.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.special import logsumexp

from sfzmaps.frame.geometry import SIDES, Canvas, e_along
from sfzmaps.frame.spreads import Family

_EIGHT = ndi.generate_binary_structure(2, 2)
_HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)
_RAD = math.pi / 180.0


def network_kept(p: np.ndarray) -> np.ndarray:
    """Bool mask of the largest 8-connected region with p0 >= p1 + p2 (size ties: first in raster order); all False
    when nothing reads as map."""
    p = np.asarray(p)
    mapped = p[0] >= p[1] + p[2]
    lab, n = ndi.label(mapped, structure=_EIGHT)
    if n == 0:
        return np.zeros(mapped.shape, bool)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    return lab == 1 + int(np.argmax(sizes))


def border_points(kept: np.ndarray) -> np.ndarray:
    """(N, 2) float64 page (column, row) of the kept region's outer contour px, unique and sorted; holes excluded.
    (0, 2) when nothing is kept."""
    cs, _ = cv2.findContours(np.asarray(kept, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2), np.float64)
    return np.unique(np.concatenate([c[:, 0, :] for c in cs]), axis=0).astype(np.float64)


@dataclass(frozen=True)
class Rect:
    """A rectangle on a page of `shape` (h, w), turned `phi` degrees about the page centre; side s keeps
    e_s - beta[s] >= 0 (e from `geometry.e_along` on `Canvas.page(phi, h, w)`)."""

    phi: float
    beta: dict[str, float]
    shape: tuple[int, int]

    def distances(self, x, y) -> dict[str, np.ndarray]:
        """Per side e - beta at page px (x, y) = (column, row), taken at px centres."""
        u, v = Canvas.page(self.phi, *self.shape).uv(x, y)
        return {s: e_along(s, u, v)[0] - self.beta[s] for s in SIDES}

    def ends(self, side: str) -> tuple[float, float]:
        """(lo, hi): the side's ends along it, at its neighbours' lines (as `Lines.ends`)."""
        b = self.beta
        return (b["left"], -b["right"]) if side in ("top", "bottom") else (b["top"], -b["bottom"])


@dataclass(frozen=True)
class RectFit:
    """The fitted rectangle, the fitted share of points elsewhere, and `resp` (N, 5): each point's responsibilities
    (top, bottom, left, right, elsewhere)."""

    rect: Rect
    elsewhere_share: float
    resp: np.ndarray


class _Problem:
    """One outline's points for the EM: offsets from the page centre; one Gaussian at mean 0 whose sd the EM fits."""

    def __init__(self, points: np.ndarray, shape: tuple[int, int]):
        h, w = shape
        self.dx = points[:, 0] + 0.5 - w / 2.0  # the centre rule of `Canvas.uv`
        self.dy = points[:, 1] + 0.5 - h / 2.0
        self.log_area = math.log(h * w)
        # along density: uniform over the page's extent, not the side's length, which would let the fit collapse
        self.log_along = np.log(np.array([w, w, h, h], np.float64))
        self.w, self.mu, self.sd = np.ones(1), np.zeros(1), np.ones(1)

    def e(self, phi: float) -> tuple[np.ndarray, np.ndarray]:
        """(N, 4) e per side (SIDES order) at tilt `phi`, and de/dphi per degree."""
        t = phi * _RAD
        c, s = math.cos(t), math.sin(t)
        u, v = c * self.dx + s * self.dy, -s * self.dx + c * self.dy
        return np.column_stack([v, -v, u, -u]), np.column_stack([-u, u, v, -v]) * _RAD


def _lengths(beta: np.ndarray) -> np.ndarray:
    """Each side's length (SIDES order) between its neighbours' lines; all positive for a rectangle."""
    across, down = -beta[3] - beta[2], -beta[1] - beta[0]
    return np.array([across, across, down, down])


def _side_logpdf(pb: _Problem, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 4) log family density of each point's offset `r` per side, and (N, 4, J) each component's log weight +
    log normal."""
    z = (r[..., None] - pb.mu) / pb.sd
    lj = np.log(pb.w) - np.log(pb.sd) - _HALF_LOG_2PI - 0.5 * z * z
    return logsumexp(lj, axis=-1), lj


def _e_step(pb: _Problem, phi: float, beta: np.ndarray, share: np.ndarray):
    """(resp (N, 5), nested component responsibilities (N, 4, J), log likelihood) at (phi, beta, share); None when
    beta is not a rectangle."""
    if not np.all(_lengths(beta) > 0):
        return None
    e, _ = pb.e(phi)
    lf, lj = _side_logpdf(pb, e - beta)
    with np.errstate(divide="ignore"):
        lshare = np.log(share)
    lk = np.column_stack([lshare[:4] + lf - pb.log_along, np.full(len(e), lshare[4] - pb.log_area)])
    lli = logsumexp(lk, axis=1)
    resp = np.exp(lk - lli[:, None])
    nested = resp[:, :4, None] * np.exp(lj - lf[..., None])
    return resp, nested, float(lli.sum())


def _objective(pb: _Problem, phi: float, beta: np.ndarray, nested: np.ndarray) -> float:
    """Weighted negative log likelihood of the offsets at (phi, beta), responsibilities held; inf when not a
    rectangle."""
    if not np.all(_lengths(beta) > 0):
        return math.inf
    e, _ = pb.e(phi)
    z = ((e - beta)[..., None] - pb.mu) / pb.sd
    return float(0.5 * (nested * z * z).sum())


def _m_step_shape(pb: _Problem, phi: float, beta: np.ndarray, nested: np.ndarray):
    """(phi, beta) minimising `_objective`: Gauss-Newton steps, each halved until the objective falls, until no step
    changes (phi, beta) at float64 resolution."""
    a = (nested / pb.sd ** 2).sum(axis=2)  # (N, 4): each point's weight per side
    f = _objective(pb, phi, beta, nested)
    while True:
        e, de = pb.e(phi)
        b = (nested * ((e - beta)[..., None] - pb.mu) / pb.sd ** 2).sum(axis=2)  # (N, 4)
        H = np.zeros((5, 5))
        g = np.zeros(5)
        H[0, 0] = (a * de * de).sum()
        H[0, 1:] = H[1:, 0] = -(a * de).sum(axis=0)
        H[1:, 1:] = np.diag(a.sum(axis=0))
        g[0] = (b * de).sum()
        g[1:] = -b.sum(axis=0)
        step = -np.linalg.lstsq(H, g, rcond=None)[0]
        if not np.all(np.isfinite(step)):
            return phi, beta
        t = 1.0
        while True:
            phi1, beta1 = phi + t * step[0], beta + t * step[1:]
            if phi1 == phi and np.array_equal(beta1, beta):
                return phi, beta
            f1 = _objective(pb, phi1, beta1, nested)
            if f1 < f:
                phi, beta, f = phi1, beta1, f1
                break
            t /= 2


def fit_rectangle(points: np.ndarray, shape: tuple[int, int]) -> RectFit:
    """The rectangle fitted by EM (module docstring, one Gaussian of fitted sd) to `points` (N, 2) of a page of
    `shape` (h, w): from tilt 0, each side at the points' extreme, equal shares, sd the RMS offset from the nearest
    side; stops when the log likelihood stops rising. ValueError with no points or no rectangle."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if len(pts) == 0:
        raise ValueError("no border points: there is no rectangle to fit")
    pb = _Problem(pts, shape)
    e, _ = pb.e(0.0)
    beta = e.min(axis=0)
    if not np.all(_lengths(beta) > 0):
        raise ValueError("the border points span no rectangle")
    # sd floor: the rounding of a mean of the points' coordinates
    floor = len(pts) * np.spacing(np.abs(e).max())
    pb.sd = np.array([max(float(np.sqrt(((e - beta).min(axis=1) ** 2).mean())), floor)])
    return _upright(_em(pb, 0.0, beta, floor, shape))


def side_shares(points: np.ndarray, rect: Rect, family: Family) -> RectFit:
    """The shares (module docstring) of border `points` (N, 2) about the fixed `rect`, sides scored by `family`: EM on
    the shares alone from equal ones, until the log likelihood stops rising. `RectFit(rect, elsewhere share, resp)`."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    h, w = rect.shape
    d = rect.distances(pts[:, 0], pts[:, 1])
    lf = np.column_stack([family.logpdf(d[s]) for s in SIDES]) - np.log(np.array([w, w, h, h], np.float64))
    share, best, out = np.full(5, 0.2), -math.inf, None
    while True:
        with np.errstate(divide="ignore"):
            lk = np.column_stack([np.log(share[:4]) + lf, np.full(len(pts), math.log(share[4]) - math.log(h * w))])
        lli = logsumexp(lk, axis=1)
        ll = float(lli.sum())
        if not ll > best:
            break
        resp = np.exp(lk - lli[:, None])
        best, out = ll, (share, resp)
        share = resp.mean(axis=0)
    if out is None:
        return RectFit(rect, 1.0, np.zeros((len(pts), 5)))
    return RectFit(rect, float(out[0][4]), out[1])


# side renaming for phi +- 90 degrees: (top, bottom, left, right) take the old sides at these indices
_QUARTER = {+1: (3, 2, 0, 1), -1: (2, 3, 1, 0)}


def _upright(fit: RectFit) -> RectFit:
    """The same rectangle with phi in (-45, 45] degrees, its sides renamed by quarter turns so each is named for the
    page edge it faces. Only a speckle-sized border leaves the EM beyond 45 degrees."""
    phi, beta, resp = fit.rect.phi, [fit.rect.beta[s] for s in SIDES], fit.resp
    if -45.0 < phi <= 45.0:
        return fit
    while not -45.0 < phi <= 45.0:
        turn = 1 if phi <= -45.0 else -1
        idx = _QUARTER[turn]
        phi += 90.0 * turn
        beta = [beta[i] for i in idx]
        resp = resp[:, list(idx) + [4]]
    return RectFit(Rect(float(phi), dict(zip(SIDES, beta)), fit.rect.shape), fit.elsewhere_share, resp)


def _em(pb: _Problem, phi: float, beta: np.ndarray, floor: float, shape: tuple[int, int]) -> RectFit:
    """The rectangle EM from (phi, beta) and equal shares; `floor`: least fitted sd."""
    share = np.full(5, 0.2)
    state = _e_step(pb, phi, beta, share)
    while True:
        resp, nested, ll = state
        n_side = resp[:, :4].sum(axis=0)
        share1 = resp.mean(axis=0)
        phi1, beta1 = _m_step_shape(pb, phi, beta, nested)
        sd0 = pb.sd
        e, _ = pb.e(phi1)
        sd = math.sqrt(float((resp[:, :4] * (e - beta1) ** 2).sum() / n_side.sum()))
        pb.sd = np.array([max(sd, floor)])
        nxt = _e_step(pb, phi1, beta1, share1)
        if nxt is None or not nxt[2] > ll:
            pb.sd = sd0
            break
        phi, beta, share, state = phi1, beta1, share1, nxt
    rect = Rect(float(phi), {s: float(b) for s, b in zip(SIDES, beta)}, (int(shape[0]), int(shape[1])))
    return RectFit(rect, float(share[4]), state[0])
