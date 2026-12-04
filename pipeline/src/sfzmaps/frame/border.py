"""The network's border and the one rectangle fitted to it (design spec sections 1 and 2): where the frame decision
starts.

The kept region is the largest 8-connected region the network calls map at even odds (P(map) >= P(outside) +
P(removed block), no long-line curve); its outer contour, every px, is the **border**. One rectangle (one tilt, four
side offsets) is fitted to the border points by EM: each point is on one of the four sides (offset from that side
spread by the measured family, uniform along the page's own extent across that side: its width for top and bottom,
its height for left and right) or **elsewhere** (a corner piece, a wobble over blank paper: uniform over the page), and the share of each is estimated per page. So corner pieces and wobbles do not pull
the sides, and nothing is cut off at a typed number of sds; the tilt comes out of the fit, with no bound and no
search over angles (owner, 2026-12-03: "starting from that border, drawing a straight line"; probabilities with
measured spreads, never cut-offs).

The rectangle uses `geometry`'s conventions: turned by `phi` degrees about the page centre (`Canvas.page`), each
side's inward coordinate `e` from `geometry.e_along`, and per side `beta` as in `geometry.Lines` (kept where
e - beta >= 0). Points are page px (column, row), placed at their centres as `Canvas.uv` does.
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
    """Bool, True = the kept region: the largest 8-connected region where p0 >= p1 + p2 (ties in size: the region
    first in raster order). All False when nothing reads as map."""
    p = np.asarray(p)
    mapped = p[0] >= p[1] + p[2]
    lab, n = ndi.label(mapped, structure=_EIGHT)
    if n == 0:
        return np.zeros(mapped.shape, bool)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    return lab == 1 + int(np.argmax(sizes))


def border_points(kept: np.ndarray) -> np.ndarray:
    """(N, 2) float64 page (x, y) = (column, row) of the kept region's outer contour px, each once, in (x, y) order;
    the contour of holes (removed blocks) is not part of it. Empty (0, 2) when nothing is kept."""
    cs, _ = cv2.findContours(np.asarray(kept, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2), np.float64)
    return np.unique(np.concatenate([c[:, 0, :] for c in cs]), axis=0).astype(np.float64)


@dataclass(frozen=True)
class Rect:
    """A rectangle on a page of `shape` (h, w): turned by `phi` degrees about the page centre, and per side `beta` as
    in `geometry.Lines` (the side keeps the px whose inward coordinate e, `geometry.e_along` on
    `Canvas.page(phi, h, w)`, has e - beta >= 0)."""

    phi: float
    beta: dict[str, float]
    shape: tuple[int, int]

    def distances(self, x, y) -> dict[str, np.ndarray]:
        """Per side the inward signed distance e - beta of page px (x, y) (column, row; at their centres)."""
        u, v = Canvas.page(self.phi, *self.shape).uv(x, y)
        return {s: e_along(s, u, v)[0] - self.beta[s] for s in SIDES}

    def ends(self, side: str) -> tuple[float, float]:
        """(lo, hi): the side's ends in its along coordinate (the neighbouring sides' lines), as `Lines.ends`."""
        b = self.beta
        return (b["left"], -b["right"]) if side in ("top", "bottom") else (b["top"], -b["bottom"])


@dataclass(frozen=True)
class RectFit:
    """The fitted rectangle, each side's share of the border points, the elsewhere share, and `resp`: (N, 5) each
    point's responsibilities (top, bottom, left, right, elsewhere)."""

    rect: Rect
    side_share: dict[str, float]
    elsewhere_share: float
    resp: np.ndarray


class _Problem:
    """The border points of one page, seen by the rectangle EM: their offsets from the page centre, and the side
    family's components (or one Gaussian about the side with its sd fitted, `family=None`)."""

    def __init__(self, points: np.ndarray, shape: tuple[int, int], family: Family | None):
        h, w = shape
        self.dx = points[:, 0] + 0.5 - w / 2.0  # the centre rule of `Canvas.uv`
        self.dy = points[:, 1] + 0.5 - h / 2.0
        self.log_area = math.log(h * w)
        # each side's along density: uniform over the page's own extent across it (fixed, so the fit gains nothing by
        # shrinking a side: a side's own length here would make every collapsed rectangle infinitely likely)
        self.log_along = np.log(np.array([w, w, h, h], np.float64))
        self.fitted_sd = family is None
        if family is None:
            self.w, self.mu, self.sd = np.ones(1), np.zeros(1), np.ones(1)
        else:
            self.w, self.mu = np.asarray(family.weights), np.asarray(family.means)
            self.sd = np.asarray(family.sds)

    def e(self, phi: float) -> tuple[np.ndarray, np.ndarray]:
        """(N, 4) inward coordinates e of the points per side (SIDES order) at tilt `phi`, and their derivative in
        phi (per degree)."""
        t = phi * _RAD
        c, s = math.cos(t), math.sin(t)
        u, v = c * self.dx + s * self.dy, -s * self.dx + c * self.dy
        return np.column_stack([v, -v, u, -u]), np.column_stack([-u, u, v, -v]) * _RAD


def _lengths(beta: np.ndarray) -> np.ndarray:
    """Each side's length (SIDES order) between its neighbours' lines, from beta = (top, bottom, left, right); a
    rectangle is one where all four are positive."""
    across, down = -beta[3] - beta[2], -beta[1] - beta[0]
    return np.array([across, across, down, down])


def _side_logpdf(pb: _Problem, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 4) log density of each point's offset from each side under the family, and (N, 4, J) its components' log
    terms (log weight + log normal)."""
    z = (r[..., None] - pb.mu) / pb.sd
    lj = np.log(pb.w) - np.log(pb.sd) - _HALF_LOG_2PI - 0.5 * z * z
    return logsumexp(lj, axis=-1), lj


def _e_step(pb: _Problem, phi: float, beta: np.ndarray, share: np.ndarray):
    """Responsibilities (N, 5), the side components' nested responsibilities (N, 4, J) and the log likelihood at
    (phi, beta) with the shares `share` (top, bottom, left, right, elsewhere)."""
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
    """The M step's objective in (phi, beta), responsibilities held: the weighted negative log likelihood of the
    offsets (the along density is fixed); not a rectangle: infinite."""
    if not np.all(_lengths(beta) > 0):
        return math.inf
    e, _ = pb.e(phi)
    z = ((e - beta)[..., None] - pb.mu) / pb.sd
    return float(0.5 * (nested * z * z).sum())


def _m_step_shape(pb: _Problem, phi: float, beta: np.ndarray, nested: np.ndarray):
    """(phi, beta) minimising `_objective` with the responsibilities held: Gauss-Newton steps (each a weighted least
    squares), halved until the objective falls, until it stops falling at float64 resolution (computational)."""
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
                return phi, beta  # computational: no step falls at float64 resolution
            f1 = _objective(pb, phi1, beta1, nested)
            if f1 < f:
                phi, beta, f = phi1, beta1, f1
                break
            t /= 2


def fit_rectangle(points: np.ndarray, shape: tuple[int, int], family: Family | None) -> RectFit:
    """The rectangle fitted by EM to the border `points` ((N, 2) page column, row) of a page of `shape` (h, w), each
    point on a side (density share x family(offset) / the page's extent across the side, w or h) or elsewhere
    (share / (h w)).

    `family`: the spread of border points about a side (a measured `Family` on "px"); None fits one Gaussian
    about the side (mean 0) whose sd the M step estimates. Start: tilt 0, each side at the points' extreme, equal
    shares, the fitted sd at the root mean square of each point's offset from its nearest side. With a measured
    family, its EM starts from the fitted-sd fit's rectangle (and equal shares): from the extremes, a family of
    fixed spread stays on any thin map-read reach to the page edge (a local optimum: the side's own points are then
    all "elsewhere"), while the fitted sd starts as wide as the points and narrows onto the sides. Iterates until
    the log likelihood stops rising at float64 resolution (computational). Raises ValueError with no points."""
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    if len(pts) == 0:
        raise ValueError("no border points: there is no rectangle to fit")
    pb = _Problem(pts, shape, None)
    e, _ = pb.e(0.0)
    beta = e.min(axis=0)
    if not np.all(_lengths(beta) > 0):
        raise ValueError("the border points span no rectangle")
    # computational: an sd below the rounding of a mean of the points' coordinates is a collapse onto one value
    floor = len(pts) * np.spacing(np.abs(e).max())
    pb.sd = np.array([max(float(np.sqrt(((e - beta).min(axis=1) ** 2).mean())), floor)])
    fit = _em(pb, 0.0, beta, floor, shape)
    if family is None:
        return _upright(fit)
    start = fit.rect
    return _upright(_em(_Problem(pts, shape, family), start.phi, np.array([start.beta[s] for s in SIDES]), floor,
                        shape))


# a rectangle turned a quarter more, its sides renamed: (top, bottom, left, right) take the old sides at these indices
_QUARTER = {+1: (3, 2, 0, 1), -1: (2, 3, 1, 0)}  # +1: phi + 90 degrees, -1: phi - 90 degrees


def _upright(fit: RectFit) -> RectFit:
    """The same rectangle with its tilt in (-45, 45] degrees: a rectangle turned by phi is the one turned by phi +- 90
    with its sides renamed (at phi + 90 the top is the old right, the bottom the old left, the left the old top, the
    right the old bottom), so this moves no side and adds no bound; it names each side by the page edge it faces, as
    `snap` and `corners` read them. The EM leaves the tilt beyond 45 degrees only on a border too small to have a
    shape (the speckle of a page read all but outside)."""
    phi, beta = fit.rect.phi, [fit.rect.beta[s] for s in SIDES]
    share, resp = [fit.side_share[s] for s in SIDES], fit.resp
    if -45.0 < phi <= 45.0:
        return fit
    while not -45.0 < phi <= 45.0:
        turn = 1 if phi <= -45.0 else -1
        idx = _QUARTER[turn]
        phi += 90.0 * turn
        beta, share = [beta[i] for i in idx], [share[i] for i in idx]
        resp = resp[:, list(idx) + [4]]
    return RectFit(Rect(float(phi), dict(zip(SIDES, beta)), fit.rect.shape), dict(zip(SIDES, share)),
                   fit.elsewhere_share, resp)


def _em(pb: _Problem, phi: float, beta: np.ndarray, floor: float, shape: tuple[int, int]) -> RectFit:
    """The rectangle EM from (phi, beta) and equal shares (see `fit_rectangle`); `floor` bounds a fitted sd."""
    share = np.full(5, 0.2)
    state = _e_step(pb, phi, beta, share)
    while True:
        resp, nested, ll = state
        n_side = resp[:, :4].sum(axis=0)
        share1 = resp.mean(axis=0)
        phi1, beta1 = _m_step_shape(pb, phi, beta, nested)
        sd0 = pb.sd
        if pb.fitted_sd:
            e, _ = pb.e(phi1)
            sd = math.sqrt(float((resp[:, :4] * (e - beta1) ** 2).sum() / n_side.sum()))
            pb.sd = np.array([max(sd, floor)])
        nxt = _e_step(pb, phi1, beta1, share1)
        if nxt is None or not nxt[2] > ll:  # computational: the log likelihood stopped rising at float64 resolution
            pb.sd = sd0
            break
        phi, beta, share, state = phi1, beta1, share1, nxt
    rect = Rect(float(phi), {s: float(b) for s, b in zip(SIDES, beta)}, (int(shape[0]), int(shape[1])))
    return RectFit(rect, {s: float(v) for s, v in zip(SIDES, share[:4])}, float(share[4]), state[0])
