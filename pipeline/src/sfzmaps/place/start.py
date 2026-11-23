"""The start (issue #69 plan, Task 3; spec "The placement model", "How it is fitted": "The global start"): a sheet's
scale, rotation and shift on today's city from its raw reads and its printed lines, with nothing from any earlier
placement.

* `Similarity`: page px -> world ft (EPSG:2227): world = shift_ft + scale * R(rotation) @ (x, -y), page y running down
  the page and world y north, so rotation 0 is north up; a `measures.Placed`.
* `find_starts(series, sheet)`: the starts, best first, each a `Start` (similarity, log posterior, 4x4 cov over (log
  scale, rotation, shift x, shift y), status "ok" or "cannot place: <why>"):
  1. votes from the reads alone: every pair of matched block reads on kept paper gives one similarity (the two labels'
     px against their blocks' centroids), accumulated in (log scale, rotation) over the full circle and whatever
     scale range the votes span; each vote a Gaussian whose spread is its two blocks' own spread (a label uniform in
     its block) over the pair's distance; the modes are the density's local maxima with at least two read pairs that
     share no read and whose votes lie within their own spread of the mode (`_disjoint_agreeing`), and each mode's
     shift is the densest of the reads' shifts under it;
  2. each mode refined on every read by EM (`READ_SPREADS`): a block read lies inside its block softened by its
     spread, a street read near a centre line of its name (a 1-D distance, free along the street), each otherwise
     misread at its kind's share; every density is of the read's page px (M0's world densities times the page to
     world Jacobian).  A mode whose optimum leaves most block reads misread is "cannot place: reads disagree".  A
     block read's likelihood is flat inside its block, so the reads' posterior is flat-topped and the curvature at
     its optimum is no measure of its spread: the mode's mean and 4x4 cov are the posterior's own, by adaptive
     Metropolis from the optimum (`_sample`; the curvature only starts the proposal);
  3. the printed lines: candidates of (log scale, rotation) drawn from the mode's cov; per candidate today's face
     points are splatted into direction layers (as many as make each layer no wider than the direction spread), and
     correlated by FFT with the thin ink's map per layer, L = log((1 - eps) D + eps u): D the thin ink (weighted by
     thin x ink) spread by the direction factor and blurred by s^2 = SIGMA_LINE_PX^2 + the position variance at the
     page's centre, u uniform over kept paper and direction; the line term tempered by the face points' spacing over
     INK_NOISE_CORR_FT; plus the reads' term on the same shift grid.  Each candidate's best shift at eps = 1/2, eps
     fitted there by EM, the surface again at that eps and its best shift, eps fitted there; the candidates ranked
     by log posterior.  The best one is moved to the log posterior's maximum nearby (L-BFGS, eps held, central
     differences a fraction of the blur wide; eps fitted again there), and the curvature there gives the next cov;
     the step runs again while the best left the cloud the candidates were drawn as (then round the best, from that
     cloud's cov plus the move's outer product, so the next candidates span both) or the new cov's blur allows a
     finer grid (then from the curvature; spec "Continuation without a stop rule").  A start that leaves most block reads
     misread is "cannot place: reads disagree";
  4. fewer than two matched block reads on kept paper cannot fix a similarity: one Start, "cannot place: ...".

Reads only the frame cut's page, its kept paper, the raw reads and today's streets and lots (`inputs`); never an
earlier placement."""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
import scipy.fft as sfft
import shapely
from scipy import ndimage
from scipy.optimize import minimize
from scipy.special import i0e, log_ndtr

from sfzmaps.place import inputs
from sfzmaps.place.inputs import erased_page, frame_cut, ink_probability, reads, strokes
from sfzmaps.place.settings import Settings, for_series

log = logging.getLogger(__name__)

N_MODES = 3                      # engineering: search effort: vote modes refined and searched (the log posterior chooses)
N_CANDIDATES = 32                # engineering: search effort; the choice among them is the log posterior
VOTE_BINS_PER_SPREAD = 4         # engineering: the vote grid's bin is a quarter of the median vote's spread
BANDWIDTH_STEP = np.sqrt(2.0)    # engineering: votes blurred in classes of spread a factor sqrt(2) apart
VOTE_REACH_SD = 4.0              # engineering: the vote kernels' reach on the grid (it only finds modes)
FLOAT_EPS = float(np.finfo(np.float64).eps)  # engineering: a term under float precision of another adds nothing
EM_TOL = 1e-9                    # engineering: EM converged when the log likelihood moves less (float precision)
EM_MAX_ROUNDS = 500              # engineering: a bound on run time only; EM stops at EM_TOL long before
HALF_RISE = 0.5                  # measure-definition: a flat direction's spread is where -log lik rises by 1/2 (1 sd)
MAX_DOUBLINGS = 60               # engineering: a bound on the search for that rise only
MAX_PASSES = 8                   # engineering: search effort: a bound on the passes while the best keeps leaving the draws or the grid gets finer
N_BURN = 3000                    # engineering: search effort: the reads' posterior sampler's steps while its proposal adapts
N_SAMPLES = 6000                 # engineering: search effort: its kept steps (the mean's error is its sd / sqrt(n_eff))
TARGET_ACCEPT = 0.234            # measure-definition: Roberts, Gelman & Gilks 1997, the random walk's best acceptance
ADAPT_EVERY = 100                # engineering: the proposal's cov is re-estimated every this many burn-in steps
PROPOSAL_FLOOR = 1e-6            # engineering: keeps the proposal's cov positive definite (in read spreads squared)
DRAW_SEED = 0                    # engineering: fixed draws, so the same answer every run
FD_STEP_OF_BLUR = 0.25           # engineering: a fraction of the blur, so the difference sees the map's slope and not float32 noise


# ---------------------------------------------------------------------------------------------------- the placement

@dataclass
class Similarity:
    """page px -> world ft: world = shift_ft + scale_ft_per_px * R(rotation_rad) @ (x, -y); shift_ft is the world
    position of page px (0, 0).  A `measures.Placed`."""
    scale_ft_per_px: float
    rotation_rad: float
    shift_ft: np.ndarray

    def __post_init__(self):
        self.scale_ft_per_px = float(self.scale_ft_per_px)
        self.rotation_rad = float(self.rotation_rad)
        self.shift_ft = np.asarray(self.shift_ft, float).reshape(2)

    def matrix(self) -> np.ndarray:
        """page px -> world ft, the linear part: scale * R(rotation) @ diag(1, -1)"""
        c, s = np.cos(self.rotation_rad), np.sin(self.rotation_rad)
        return self.scale_ft_per_px * np.array([[c, s], [s, -c]])

    def to_world(self, px: np.ndarray) -> np.ndarray:
        return np.asarray(px, float).reshape(-1, 2) @ self.matrix().T + self.shift_ft

    def to_page(self, w: np.ndarray) -> np.ndarray:
        c, s = np.cos(self.rotation_rad), np.sin(self.rotation_rad)
        inv = np.array([[c, s], [s, -c]]) / self.scale_ft_per_px          # the reflection is its own inverse
        return (np.asarray(w, float).reshape(-1, 2) - self.shift_ft) @ inv.T

    def ft_per_px(self, shape: tuple[int, int]) -> float:
        return self.scale_ft_per_px

    def as_dict(self) -> dict:
        return {"ft_per_px": self.scale_ft_per_px, "rotation_deg": float(np.degrees(self.rotation_rad)),
                "shift_ft": [float(v) for v in self.shift_ft]}


@dataclass
class Start:
    """A start: `similarity` (None when the status is "cannot place: ..."), `log_post` (the reads' and the printed lines' log likelihood there, the lines'
    tempered), `cov` (4x4 over (log scale, rotation, shift x, shift y), shift_ft at page px (0, 0)), `status` ("ok"
    or "cannot place: <why>"), and `info` (how it was found).

    `cov` is the curvature of the log posterior at the start.  The line term counts every face point, tempered by
    the face points' spacing over the ink noise's correlation length (INK_NOISE_CORR_FT): a first-order correction
    for neighbouring points that see the same ink, so `cov` is still approximate (too confident where the ink's
    errors run longer than that length, as along a straight line)."""
    similarity: Similarity | None
    log_post: float
    cov: np.ndarray
    status: str
    info: dict = field(default_factory=dict)


class _Params:
    """The search's parameters z, every component in page px: (log scale * edge, rotation * edge, centre x / s_ref,
    centre y / s_ref): scale and rotation as the px of motion they cause at the page's edge (`edge_px`, half the
    page's diagonal), and the page centre's world position in px of the mode's scale `s_ref`."""

    def __init__(self, centre_px: np.ndarray, edge_px: float, s_ref: float):
        self.pc = np.asarray(centre_px, float)
        self.edge = float(edge_px)
        self.s_ref = float(s_ref)

    def sim(self, z: np.ndarray) -> Similarity:
        with np.errstate(over="ignore"):
            s, th = np.exp(z[0] / self.edge), z[1] / self.edge
        m = Similarity(s, th, np.zeros(2)).matrix()
        return Similarity(s, th, np.asarray(z[2:4], float) * self.s_ref - m @ self.pc)

    def z(self, sim: Similarity) -> np.ndarray:
        c = sim.to_world(self.pc[None])[0] / self.s_ref
        return np.array([np.log(sim.scale_ft_per_px) * self.edge, sim.rotation_rad * self.edge, c[0], c[1]])

    def cov_out(self, sim: Similarity, cov_z: np.ndarray) -> np.ndarray:
        """cov over z -> cov over (log scale, rotation, shift x, shift y) (shift at page px (0, 0), ft)"""
        m = sim.matrix()
        c, s = np.cos(sim.rotation_rad), np.sin(sim.rotation_rad)
        dm_dth = sim.scale_ft_per_px * np.array([[-s, c], [c, s]])
        J = np.zeros((4, 4))
        J[0, 0] = J[1, 1] = 1.0 / self.edge
        J[2:4, 0] = -(m @ self.pc) / self.edge                      # shift = centre - M pc
        J[2:4, 1] = -(dm_dth @ self.pc) / self.edge
        J[2:4, 2:4] = np.eye(2) * self.s_ref
        return J @ cov_z @ J.T


# --------------------------------------------------------------------------------------------------------- the reads

def _moments(poly) -> tuple[np.ndarray, float, float]:
    """a polygon's centroid, area and the isotropic variance of a point uniform in it (half the trace of its second
    moments about the centroid), exact from its rings"""
    poly = shapely.normalize(poly)
    ref = np.asarray(shapely.bounds(poly)[:2], float)
    area = sx = sy = sxx = syy = 0.0
    for part in shapely.get_parts(poly):
        part = shapely.geometry.polygon.orient(part, 1.0)          # exterior anticlockwise, holes clockwise
        for ring in [part.exterior, *part.interiors]:
            q = np.asarray(ring.coords, float)[:, :2] - ref
            x0, y0, x1, y1 = q[:-1, 0], q[:-1, 1], q[1:, 0], q[1:, 1]
            cr = x0 * y1 - x1 * y0
            area += cr.sum() / 2
            sx += ((x0 + x1) * cr).sum() / 6
            sy += ((y0 + y1) * cr).sum() / 6
            sxx += ((x0 * x0 + x0 * x1 + x1 * x1) * cr).sum() / 12
            syy += ((y0 * y0 + y0 * y1 + y1 * y1) * cr).sum() / 12
    cx, cy = sx / area, sy / area
    var = 0.5 * ((sxx / area - cx * cx) + (syy / area - cy * cy))
    return np.array([cx, cy]) + ref, float(area), float(var)


@dataclass
class _Reads:
    """The matched reads on kept paper, with what the likelihood needs."""
    blk_px: np.ndarray
    blk_poly: np.ndarray
    blk_edge: np.ndarray
    blk_area: np.ndarray
    blk_centroid: np.ndarray
    blk_var: np.ndarray
    blk_text: list
    st_px: np.ndarray
    st_lines: np.ndarray
    st_text: list
    kept_px: float
    diag_px: float
    spread_b: float
    mis_b: float
    spread_s: float
    mis_s: float
    counts: dict


def _on_paper(keep: np.ndarray, px: np.ndarray) -> np.ndarray:
    h, w = keep.shape
    q = np.round(px).astype(np.int64)
    ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    ok[ok] = keep[q[ok, 1], q[ok, 0]]
    return ok


def _prepare_reads(rs: list, keep: np.ndarray, st: Settings) -> _Reads:
    counts = {"block_number": sum(r.kind == "block_number" for r in rs),
              "street_name": sum(r.kind == "street_name" for r in rs)}
    blk = [r for r in rs if r.kind == "block_number" and r.block_poly is not None and not r.block_poly.is_empty]
    sts = [r for r in rs if r.kind == "street_name" and r.street_lines]
    bpx = np.array([r.page_xy for r in blk], float).reshape(-1, 2)
    spx = np.array([r.page_xy for r in sts], float).reshape(-1, 2)
    bon, son = _on_paper(keep, bpx), _on_paper(keep, spx)
    counts |= {"block_matched": len(blk), "block_matched_on_kept_paper": int(bon.sum()),
               "street_matched": len(sts), "street_matched_on_kept_paper": int(son.sum())}
    blk = [r for r, o in zip(blk, bon) if o]
    sts = [r for r, o in zip(sts, son) if o]
    mom = [_moments(r.block_poly) for r in blk]
    polys = np.array([r.block_poly for r in blk], dtype=object)
    shapely.prepare(polys)
    lines = np.array([shapely.MultiLineString([g for ln in r.street_lines for g in shapely.get_parts(ln)])
                      for r in sts], dtype=object)
    spread_b = st.READ_SPREADS["block"]["spread_ft"]
    h, w = keep.shape
    return _Reads(blk_px=bpx[bon], blk_poly=polys, blk_edge=shapely.boundary(polys) if len(polys) else polys,
                  blk_area=np.array([m[1] for m in mom], float),
                  blk_centroid=np.array([m[0] for m in mom], float).reshape(-1, 2),
                  blk_var=np.array([m[2] for m in mom], float) + spread_b ** 2, blk_text=[r.text for r in blk],
                  st_px=spx[son], st_lines=lines, st_text=[r.text for r in sts], kept_px=float(keep.sum()),
                  diag_px=float(np.hypot(h, w)), spread_b=spread_b, mis_b=st.READ_SPREADS["block"]["misread"],
                  spread_s=st.READ_SPREADS["street"]["spread_ft"], mis_s=st.READ_SPREADS["street"]["misread"],
                  counts=counts)


def _log_mis(R: _Reads) -> tuple[float, float]:
    """the misread densities of the reads' page px: a block read uniform over the sheet's kept paper (M0
    anchor_miss), per px^2; a street read's distance uniform over 0 to the page's diagonal (M0 misread_support_ft,
    a page's diagonal), per px"""
    return -np.log(R.kept_px), -np.log(R.diag_px)


def _read_terms(R: _Reads, sim: Similarity) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """per read the log density of its page px being right and being misread (blocks, then streets).  The right
    parts are M0's world densities (per ft^2 of a block read, per ft of a street read's distance) times the page to
    world Jacobian (scale^2, scale), since the data are page px."""
    s = sim.scale_ft_per_px
    ls = np.log(s)
    lmb, lms = _log_mis(R)
    if len(R.blk_px):
        wb = shapely.points(sim.to_world(R.blk_px))
        d = shapely.distance(R.blk_edge, wb)
        sd = np.where(shapely.contains(R.blk_poly, wb), -d, d)
        rb = log_ndtr(-sd / R.spread_b) - np.log(R.blk_area) + 2 * ls
    else:
        rb = np.zeros(0)
    if len(R.st_px):
        d = shapely.distance(R.st_lines, shapely.points(sim.to_world(R.st_px)))
        rs = 0.5 * np.log(2 / np.pi) - np.log(R.spread_s) - 0.5 * (d / R.spread_s) ** 2 + ls
    else:
        rs = np.zeros(0)
    right = np.r_[np.log1p(-R.mis_b) + rb, np.log1p(-R.mis_s) + rs]
    mis = np.r_[np.full(len(rb), np.log(R.mis_b) + lmb), np.full(len(rs), np.log(R.mis_s) + lms)]
    return right, mis, rb, rs


def _block_misread_share(R: _Reads, sim: Similarity) -> float:
    """the block reads' mean chance of being misread under `sim` (the EM responsibilities)"""
    right, mis, rb, _ = _read_terms(R, sim)
    n = len(rb)
    return float(np.mean(np.exp(mis[:n] - np.logaddexp(right[:n], mis[:n])))) if n else 1.0


def reads_loglik(R: _Reads, sim: Similarity) -> float:
    if not (np.isfinite(sim.scale_ft_per_px) and sim.scale_ft_per_px > 0 and np.isfinite(sim.shift_ft).all()):
        return float("-inf")
    right, mis, _, _ = _read_terms(R, sim)
    return float(np.logaddexp(right, mis).sum())


# --------------------------------------------------------------------------------------------- step 1: the votes

def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _votes(R: _Reads) -> dict:
    """one similarity per pair of block reads: log scale, rotation, and the spread of both (radians = relative)"""
    i, j = np.triu_indices(len(R.blk_px), 1)
    dp = R.blk_px[j] - R.blk_px[i]
    dp[:, 1] *= -1                                                # page y runs down, world y north
    dw = R.blk_centroid[j] - R.blk_centroid[i]
    lp, lw = np.hypot(*dp.T), np.hypot(*dw.T)
    ok = (lp > 0) & (lw > 0)
    i, j, dp, dw, lp, lw = i[ok], j[ok], dp[ok], dw[ok], lp[ok], lw[ok]
    return {"log_scale": np.log(lw / lp), "rotation": _wrap(np.arctan2(dw[:, 1], dw[:, 0]) - np.arctan2(dp[:, 1], dp[:, 0])),
            "sd": np.sqrt(R.blk_var[i] + R.blk_var[j]) / lw, "i": i, "j": j}


def _disjoint_agreeing(v: dict, ls: float, th: float) -> int:
    """How many read pairs that share no read have a vote within its own spread (one sd) of (ls, th): a greedy
    matching, closest votes first (a lower bound on the most such pairs); when it finds one, whether any two
    agreeing pairs are disjoint is checked exactly (two is the structural minimum for an independent check)."""
    d2 = ((v["log_scale"] - ls) ** 2 + _wrap(v["rotation"] - th) ** 2) / v["sd"] ** 2
    ok = np.nonzero(d2 <= 1.0)[0]
    ok = ok[np.argsort(d2[ok], kind="stable")]
    i, j = v["i"][ok], v["j"][ok]
    used: set = set()
    n = 0
    for a, b in zip(i.tolist(), j.tolist()):
        if a not in used and b not in used:
            used |= {a, b}
            n += 1
    if n == 1 and len(ok) > 1:                         # all agreeing pairs touch the first one's two reads
        a, b = int(i[0]), int(j[0])
        only_a = {int(y) if x == a else int(x) for x, y in zip(i, j) if (a in (x, y)) and b not in (x, y)}
        only_b = {int(y) if x == b else int(x) for x, y in zip(i, j) if (b in (x, y)) and a not in (x, y)}
        if any(p != q for p in only_a for q in only_b):
            n = 2
    return n


def _vote_modes(v: dict) -> list[dict]:
    """the vote density on a (log scale, rotation) grid spanning the votes' scales and the full circle, its local
    maxima with at least two disjoint agreeing read pairs (`_disjoint_agreeing`), densest first"""
    sd = v["sd"]
    b = float(np.median(sd)) / VOTE_BINS_PER_SPREAD
    lo, hi = float(v["log_scale"].min()), float(v["log_scale"].max())
    nr = int(np.ceil((hi - lo) / b)) + 1
    nc = int(np.ceil(2 * np.pi / b))
    bc = 2 * np.pi / nc
    ri = np.clip(np.round((v["log_scale"] - lo) / b).astype(np.int64), 0, nr - 1)
    ci = np.floor((v["rotation"] + np.pi) / bc).astype(np.int64) % nc
    cls = np.maximum(np.floor(np.log(sd / b) / np.log(BANDWIDTH_STEP)), 0).astype(np.int64)
    dens = np.zeros((nr, nc))
    for c in np.unique(cls):
        m = cls == c
        hist = np.bincount(ri[m] * nc + ci[m], minlength=nr * nc).reshape(nr, nc).astype(float)
        sig = b * BANDWIDTH_STEP ** (c + 0.5) / b
        dens += ndimage.gaussian_filter(hist, (sig, sig * b / bc), mode=("constant", "wrap"), truncate=VOTE_REACH_SD)
    peak = (dens == ndimage.maximum_filter(dens, size=3, mode=("constant", "wrap"))) & (dens > 0)
    pr, pc = np.nonzero(peak)
    order = np.argsort(-dens[pr, pc], kind="stable")
    modes = []
    for k in order:
        ls, th = lo + pr[k] * b, _wrap(-np.pi + (pc[k] + 0.5) * bc)
        n = _disjoint_agreeing(v, ls, th)
        if n >= 2:
            modes.append({"log_scale": float(ls), "rotation": float(th), "density": float(dens[pr[k], pc[k]]),
                          "disjoint_agreeing_pairs": n})
        if len(modes) >= N_MODES:
            break
    return modes


def _mode_centre(R: _Reads, ls: float, th: float, pc: np.ndarray) -> np.ndarray:
    """the page centre's world position under (ls, th): the densest of the reads' own (each block read's centroid
    less its label's offset from the centre), each with its block's spread, then the mean of the reads near it"""
    m = Similarity(np.exp(ls), th, np.zeros(2)).matrix()
    c = R.blk_centroid - (R.blk_px - pc) @ m.T
    var = R.blk_var[:, None] + R.blk_var[None, :]
    d2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    dens = (np.exp(-0.5 * d2 / var) / var).sum(1)
    best = c[int(np.argmax(dens))]
    w = np.exp(-0.5 * ((c - best) ** 2).sum(1) / R.blk_var) / R.blk_var
    return (w[:, None] * c).sum(0) / w.sum()


# ------------------------------------------------------------------------------------ step 2: refined on every read

def _hessian(f, z: np.ndarray, h: float) -> np.ndarray:
    n = len(z)
    H = np.zeros((n, n))
    f0 = f(z)
    for i in range(n):
        ei = np.eye(n)[i] * h
        H[i, i] = (f(z + ei) - 2 * f0 + f(z - ei)) / h ** 2
        for j in range(i + 1, n):
            ej = np.eye(n)[j] * h
            H[i, j] = H[j, i] = (f(z + ei + ej) - f(z + ei - ej) - f(z - ei + ej) + f(z - ei - ej)) / (4 * h * h)
    return H


def _half_rise(f, z: np.ndarray, v: np.ndarray, h: float) -> float:
    """how far along unit direction v (both ways, averaged) f rises by HALF_RISE from f(z)"""
    f0 = f(z)
    out = []
    for sign in (1.0, -1.0):
        a = h
        for _ in range(MAX_DOUBLINGS):
            if f(z + sign * a * v) - f0 >= HALF_RISE:
                break
            a *= 2
        lo, hi = 0.0, a
        for _ in range(MAX_DOUBLINGS):
            mid = (lo + hi) / 2
            if f(z + sign * mid * v) - f0 >= HALF_RISE:
                hi = mid
            else:
                lo = mid
        out.append(hi)
    return float(np.mean(out))


def _laplace(f, z: np.ndarray, h: float) -> np.ndarray:
    """the cov of z from the curvature of f (a negative log posterior) at its optimum, by finite differences of step
    h; along a direction with no positive curvature, the spread is where f rises by one half"""
    H = _hessian(f, z, h)
    lam, vec = np.linalg.eigh(H)
    var = np.empty(len(z))
    for k in range(len(z)):
        var[k] = 1.0 / lam[k] if lam[k] > 0 else _half_rise(f, z, vec[:, k], h) ** 2
    return (vec * var) @ vec.T


def _sample(logp, z0: np.ndarray, cov0: np.ndarray, floor: float, rng: np.random.Generator) -> dict:
    """The posterior's mean and cov by adaptive random-walk Metropolis (Haario et al. 2001) from z0: during N_BURN
    steps the proposal's cov is the chain's own (every ADAPT_EVERY steps, plus `floor` on the diagonal) and its
    scale is tuned toward TARGET_ACCEPT (Robbins-Monro); then N_SAMPLES steps are kept."""
    d = len(z0)
    lam = np.log(2.38 ** 2 / d)
    C = cov0 + floor * np.eye(d)
    L = np.linalg.cholesky(C)
    z, lp = np.asarray(z0, float), logp(z0)
    chain = np.empty((N_BURN + N_SAMPLES, d))
    acc = 0
    for t in range(N_BURN + N_SAMPLES):
        prop = z + np.exp(lam / 2) * (L @ rng.standard_normal(d))
        lpp = logp(prop)
        a = np.isfinite(lpp) and np.log(rng.uniform()) < lpp - lp
        if a:
            z, lp = prop, lpp
        chain[t] = z
        if t < N_BURN:
            lam += ((1.0 if a else 0.0) - TARGET_ACCEPT) / np.sqrt(t + 1)
            if (t + 1) % ADAPT_EVERY == 0:
                C = np.cov(chain[:t + 1].T) + floor * np.eye(d)
                L = np.linalg.cholesky(C)
        else:
            acc += a
    kept = chain[N_BURN:]
    return {"mean": kept.mean(0), "cov": np.cov(kept.T), "accept": acc / N_SAMPLES}


def _refine(R: _Reads, par: _Params, z0: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int]:
    """EM on the reads' mixture (shares fixed at READ_SPREADS'): z, the curvature's cov there (only a first
    proposal for `_sample`), the log likelihood, the rounds"""
    z = np.asarray(z0, float)
    ll_prev = -np.inf
    rounds = 0
    for rounds in range(1, EM_MAX_ROUNDS + 1):
        right, mis, _, _ = _read_terms(R, par.sim(z))
        ll = float(np.logaddexp(right, mis).sum())
        if ll - ll_prev < EM_TOL:
            break
        ll_prev = ll
        resp = np.exp(right - np.logaddexp(right, mis))

        def neg(zz):
            r_, m_, _, _ = _read_terms(R, par.sim(zz))
            return -float((resp * r_ + (1 - resp) * m_).sum())
        z = minimize(neg, z, method="L-BFGS-B").x
    f = lambda zz: -reads_loglik(R, par.sim(zz))                     # noqa: E731
    cov = _laplace(f, z, R.spread_b / par.s_ref)
    return z, cov, reads_loglik(R, par.sim(z)), rounds


# -------------------------------------------------------------------------------------- step 3: the printed lines

def _reduced(x: np.ndarray, r: int) -> np.ndarray:
    """page px coordinates on a grid r times coarser (px centres to px centres)"""
    return (np.asarray(x, float) + 0.5) / r - 0.5


def _splat(shape: tuple[int, int], x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """bilinear splat of weights w at (x, y) onto a grid of `shape`"""
    h, wd = shape
    out = np.zeros(h * wd)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    for dx, dy, ww in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < wd) & (yi >= 0) & (yi < h)
        out += np.bincount(yi[ok] * wd + xi[ok], weights=(w * ww)[ok], minlength=h * wd)
    return out.reshape(h, wd)


@dataclass
class _Ink:
    """The page's thin ink, once per sheet: centres (x, y px), direction (rad, 0-pi), weight (thin x ink)."""
    x: np.ndarray
    y: np.ndarray
    phi: np.ndarray
    w: np.ndarray
    keep: np.ndarray


def _ink(series: str, sheet: str, keep: np.ndarray) -> _Ink:
    page = erased_page(series, sheet)
    p_ink, _ = ink_probability(page)
    s = strokes(p_ink, keep)
    w = s.thin * s.ink
    on = w > 0
    return _Ink(x=s.cols[on].astype(float), y=s.rows[on].astype(float), phi=np.radians(s.direction_deg[on]) % np.pi,
                w=w[on], keep=keep)


def _n_layers(kappa: float) -> int:
    """direction layers no wider than the direction spread: the axial von Mises exp(kappa cos 2d) has sd 1/(2 sqrt
    kappa) in d"""
    return int(np.ceil(np.pi * 2.0 * np.sqrt(kappa)))


class _Lines:
    """One pass's ink side: per direction layer the density D of thin ink, blurred, on a grid `r` times coarser,
    with its log ratio to u and its FFT.  `temper` (the face points' spacing over INK_NOISE_CORR_FT, both ft)
    multiplies the line term's log likelihood."""

    def __init__(self, ink: _Ink, st: Settings, blur_px: float, r: int, eps0: float, temper: float):
        self.ink, self.st, self.blur, self.r, self.eps0, self.temper = ink, st, blur_px, r, eps0, temper
        h, w = ink.keep.shape
        self.shape = (int(np.ceil(h / r)), int(np.ceil(w / r)))
        if r == 1:
            keep = ink.keep
        else:
            keep = cv2.resize(ink.keep.astype(np.float32), (self.shape[1], self.shape[0]),
                              interpolation=cv2.INTER_AREA) >= 0.5
        self.keep = keep
        self.n_kept = float(keep.sum())
        self.fft_shape = (sfft.next_fast_len(self.shape[0], real=True), sfft.next_fast_len(self.shape[1], real=True))
        self.K = _n_layers(st.DIRECTION_KAPPA)
        self.ix, self.iy = _reduced(ink.x, r), _reduced(ink.y, r)
        self.W = float(ink.w.sum())
        self.D: dict[int, np.ndarray] = {}
        self.spec: dict[tuple[int, float], np.ndarray] = {}

    def layer_of(self, phi: np.ndarray) -> np.ndarray:
        return np.floor((phi % np.pi) / (np.pi / self.K)).astype(np.int64) % self.K

    def ratio(self, k: int) -> np.ndarray:
        """D_k / u on the reduced grid: D the density over position (per reduced px^2) and direction (per rad) of
        thin ink, u uniform over kept paper and direction"""
        if k not in self.D:
            kap = self.st.DIRECTION_KAPPA
            phk = (k + 0.5) * np.pi / self.K
            f = np.exp(kap * (np.cos(2 * (phk - self.ink.phi)) - 1.0)) / (np.pi * i0e(kap))
            g = _splat(self.shape, self.ix, self.iy, self.ink.w * f)
            g = ndimage.gaussian_filter(g, self.blur / self.r, mode="constant")
            self.D[k] = (g / self.W * self.n_kept * np.pi).astype(np.float32)
        return self.D[k]

    def spectrum(self, k: int, eps: float, cache: bool = True) -> np.ndarray:
        """the FFT of layer k's log((1 - eps) D/u + eps), 0 off kept paper; kept (by layer and eps) when `cache`"""
        key = (k, float(eps))
        if key in self.spec:
            return self.spec[key]
        L = np.log((1 - eps) * self.ratio(k).astype(np.float64) + eps)
        L[~self.keep] = 0.0                                            # not observed: no evidence
        out = sfft.rfft2(L.astype(np.float32), s=self.fft_shape, workers=1)
        if cache:
            self.spec[key] = out
        return out

    def at(self, k: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """D/u at reduced (x, y) in layers k (bilinear) and whether each is observed (on kept reduced paper)"""
        out = np.zeros(len(x))
        xi, yi = np.round(x).astype(np.int64), np.round(y).astype(np.int64)
        h, w = self.shape
        obs = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        obs[obs] = self.keep[yi[obs], xi[obs]]
        for kk in np.unique(k[obs]):
            m = obs & (k == kk)
            out[m] = ndimage.map_coordinates(self.ratio(int(kk)), [y[m], x[m]], order=1, mode="constant")
        return out, obs


def _fit_eps(rho: np.ndarray) -> tuple[float, int]:
    """the not-printed share by EM from one half: each observed face point printed (density ratio rho) or not (1)"""
    eps, prev = 0.5, -np.inf
    rounds = 0
    if not len(rho):                                   # nothing observed: no evidence either way
        return eps, rounds
    for rounds in range(1, EM_MAX_ROUNDS + 1):
        mix = (1 - eps) * rho + eps
        ll = float(np.log(mix).sum())
        if ll - prev < EM_TOL:
            break
        prev = ll
        eps = float(np.mean(eps / mix))
    return eps, rounds


def _line_loglik(lines: _Lines, faces: dict, sim: Similarity, eps: float | None = None) -> tuple[float, float, int]:
    """the printed lines' log likelihood ratio (to "nothing printed") at `sim` over the observed face points,
    tempered (`lines.temper`), with eps fitted there by EM (or given); eps; and the observed count"""
    P = sim.to_page(faces["pts"])
    k = lines.layer_of(_faces_dir(faces, sim))
    rho, obs = lines.at(k, _reduced(P[:, 0], lines.r), _reduced(P[:, 1], lines.r))
    rho = rho[obs]
    if eps is None:
        eps, _ = _fit_eps(rho)
    return lines.temper * float(np.log((1 - eps) * rho + eps).sum()), eps, int(obs.sum())


def _faces_dir(faces: dict, sim: Similarity) -> np.ndarray:
    """the page direction (rad, 0-pi, y down) of each face point's tangent under `sim`"""
    c, s = np.cos(sim.rotation_rad), np.sin(sim.rotation_rad)
    v = faces["tan"] @ np.array([[c, s], [s, -c]]).T
    return np.arctan2(v[:, 1], v[:, 0]) % np.pi


def _add_wrapped(T: np.ndarray, patch: np.ndarray, r0: int, c0: int) -> None:
    """T[r0 + i, c0 + j] += patch[i, j], indices modulo T's shape (the shift grid is circular)"""
    H, W = T.shape
    rows = (r0 + np.arange(patch.shape[0])) % H
    cols = (c0 + np.arange(patch.shape[1])) % W
    T[np.ix_(rows, cols)] += patch


def _reach(log_ratio: float, spread: float) -> float:
    """how far past a target a Gaussian-tailed term of peak log ratio `log_ratio` over its misread density stays
    above float precision of it"""
    return spread * np.sqrt(2.0 * max(log_ratio - np.log(FLOAT_EPS), 0.0))


def _box(lo: np.ndarray, hi: np.ndarray, o: np.ndarray, fft_shape) -> tuple[int, int, int, int] | None:
    """the patch box (x0, y0, x1, y1) in reduced px, clipped so its shifts from o stay within half the shift grid"""
    half = np.array([fft_shape[1] // 2, fft_shape[0] // 2])
    lo = np.maximum(np.floor(lo), o - half).astype(int)
    hi = np.minimum(np.ceil(hi), o + half - 1).astype(int)
    if np.any(hi < lo):
        return None
    return int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])


def _reads_surface(R: _Reads, lines: _Lines, sim: Similarity) -> np.ndarray:
    """the reads' log likelihood as a function of the shift (reduced px, the FFT's circular grid), less its value
    with every read misread: each read's term is nonzero only near its target (to float precision)"""
    r, s = lines.r, sim.scale_ft_per_px
    T = np.zeros(lines.fft_shape)
    lmb, lms = _log_mis(R)
    js = np.log(s)                                     # the page to world Jacobian's log, per ft
    ft_per_cell = r * s
    for i in range(len(R.blk_px)):
        o = np.round(_reduced(R.blk_px[i], r)).astype(int)
        q = _reduced(sim.to_page(shapely.get_coordinates(R.blk_edge[i])), r)
        base = np.log(R.mis_b) + lmb
        peak = np.log1p(-R.mis_b) - np.log(R.blk_area[i]) + 2 * js - base
        m = _reach(peak, R.spread_b) / ft_per_cell + 1
        box = _box(q.min(0) - m, q.max(0) + m, o, lines.fft_shape)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
        for part in shapely.get_parts(R.blk_poly[i]):
            rings = [part.exterior, *part.interiors]
            for k, ring in enumerate(rings):
                pts = _reduced(sim.to_page(np.asarray(ring.coords)[:, :2]), r) - [x0, y0]
                cv2.fillPoly(mask, [np.round(pts * 16).astype(np.int32)], 0 if k else 1, cv2.LINE_8, shift=4)
        d_out = cv2.distanceTransform((mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
        d_in = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        sd = np.where(mask > 0, -(d_in - 0.5), d_out - 0.5) * ft_per_cell
        right = np.log1p(-R.mis_b) + log_ndtr(-sd / R.spread_b) - np.log(R.blk_area[i]) + 2 * js
        _add_wrapped(T, np.logaddexp(right, base) - base, y0 - o[1], x0 - o[0])
    base = np.log(R.mis_s) + lms
    peak = np.log1p(-R.mis_s) + 0.5 * np.log(2 / np.pi) - np.log(R.spread_s) + js - base
    m = _reach(peak, R.spread_s) / ft_per_cell + 1
    for i in range(len(R.st_px)):
        o = np.round(_reduced(R.st_px[i], r)).astype(int)
        half = np.array([lines.fft_shape[1] // 2, lines.fft_shape[0] // 2])
        win = shapely.box(*(o - half - m), *(o + half - 1 + m))
        polys = []
        for g in shapely.get_parts(R.st_lines[i]):
            q = _reduced(sim.to_page(np.asarray(g.coords)[:, :2]), r)
            clipped = shapely.intersection(shapely.LineString(q), win)
            polys += [np.asarray(p.coords) for p in shapely.get_parts(clipped)
                      if not p.is_empty and p.geom_type == "LineString"]
        if not polys:
            continue
        allp = np.vstack(polys)
        box = _box(allp.min(0) - m, allp.max(0) + m, o, lines.fft_shape)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        mask = np.full((y1 - y0 + 1, x1 - x0 + 1), 255, np.uint8)
        for p in polys:
            cv2.polylines(mask, [np.round((p - [x0, y0]) * 16).astype(np.int32)], False, 0, 1, cv2.LINE_8, shift=4)
        d = cv2.distanceTransform(mask, cv2.DIST_L2, 5) * ft_per_cell
        right = np.log1p(-R.mis_s) + 0.5 * np.log(2 / np.pi) - np.log(R.spread_s) - 0.5 * (d / R.spread_s) ** 2 + js
        _add_wrapped(T, np.logaddexp(right, base) - base, y0 - o[1], x0 - o[0])
    return T


def _peak(S: np.ndarray) -> np.ndarray:
    """the surface's maximum as a shift (dx, dy) in grid cells, sub-cell by a parabola through it and its neighbours
    on each axis, the grid read circularly (index i is shift i, or i - n past half)"""
    i, j = np.unravel_index(int(np.argmax(S)), S.shape)
    H, W = S.shape
    off = []
    for (a, b, c), n, idx in (((S[(i - 1) % H, j], S[i, j], S[(i + 1) % H, j]), H, i),
                              ((S[i, (j - 1) % W], S[i, j], S[i, (j + 1) % W]), W, j)):
        den = a - 2 * b + c
        frac = 0.5 * (a - c) / den if den < 0 else 0.0
        v = idx + frac
        off.append(v - n if v >= n / 2 else v)
    return np.array([off[1], off[0]])


def _line_surface(lines: _Lines, x: np.ndarray, y: np.ndarray, k: np.ndarray, eps: float, cached: bool) -> np.ndarray:
    """the tempered line term at every shift of the circular grid: per layer the face points' splat correlated by
    FFT with log((1 - eps) D/u + eps), summed over layers"""
    acc = None
    for kk in np.unique(k):
        m = k == kk
        F = _splat(lines.shape, x[m], y[m], np.ones(int(m.sum())))
        if not F.any():
            continue
        term = np.conj(sfft.rfft2(F.astype(np.float32), s=lines.fft_shape, workers=1)) * lines.spectrum(
            int(kk), eps, cache=cached)
        acc = term if acc is None else acc + term
    if acc is None:
        return np.zeros(lines.fft_shape)
    return lines.temper * sfft.irfft2(acc, s=lines.fft_shape, workers=1)


def _candidate(R: _Reads, lines: _Lines, faces: dict, sim: Similarity) -> dict:
    """one candidate (scale and rotation fixed): the best shift on the lines' FFT surface (at eps0) plus the reads'
    term; eps fitted there by EM; the surface again at that eps and its best shift; eps fitted there, and the log
    posterior"""
    P = sim.to_page(faces["pts"])
    x, y = _reduced(P[:, 0], lines.r), _reduced(P[:, 1], lines.r)
    k = lines.layer_of(_faces_dir(faces, sim))
    T = _reads_surface(R, lines, sim)

    def moved_by(S):
        d = _peak(S) * lines.r                                         # page px
        return Similarity(sim.scale_ft_per_px, sim.rotation_rad, sim.shift_ft - sim.matrix() @ d), d

    first, _ = moved_by(_line_surface(lines, x, y, k, lines.eps0, True) + T)
    eps_first = _line_loglik(lines, faces, first)[1]
    moved, d = moved_by(_line_surface(lines, x, y, k, eps_first, False) + T)
    line_ll, eps, n_obs = _line_loglik(lines, faces, moved)
    read_ll = reads_loglik(R, moved)
    return {"sim": moved, "log_post": read_ll + line_ll, "reads_ll": read_ll, "lines_ll": line_ll, "eps": eps,
            "eps_of_surface": eps_first, "observed_faces": n_obs, "shift_px": d.tolist()}


def _faces(series: str, st: Settings, sims: list[Similarity], shape: tuple[int, int], scale: float) -> dict:
    """today's face points and tangents over the union of the candidates' pages, FACE_STEP_PX apart on the page"""
    h, w = shape
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    area = shapely.union_all([shapely.Polygon(s.to_world(corners)) for s in sims])
    seg = inputs.segments(series, area, st.face_step_ft(scale))
    return {"pts": seg.face_pts, "tan": seg.face_tan}


def _reduction(st: Settings, cov_z: np.ndarray, par: _Params, scale: float) -> tuple[float, int, float]:
    """the blur (px): s^2 = SIGMA_LINE_PX^2 + the position variance at the page's centre (cov_z's centre part, in
    page px^2 at `scale`); the reduction that keeps the blur at least one reduced px; the position variance"""
    pos_var_px = 0.5 * float(np.trace(cov_z[2:4, 2:4])) * (par.s_ref / scale) ** 2
    blur = float(np.sqrt(st.SIGMA_LINE_PX ** 2 + pos_var_px))
    return blur, max(1, int(np.floor(blur))), pos_var_px


def _fd_grad(f, z: np.ndarray, h: float) -> np.ndarray:
    """central differences of step h in every component"""
    g = np.zeros(len(z))
    for i in range(len(z)):
        e = np.zeros(len(z))
        e[i] = h
        g[i] = (f(z + e) - f(z - e)) / (2 * h)
    return g


def _mahalanobis2(a: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = np.atleast_2d(a) - mean
    return np.einsum("ij,jk,ik->i", d, np.linalg.pinv(cov), d)


def _pass(R: _Reads, ink: _Ink, st: Settings, par: _Params, z: np.ndarray, cov_z: np.ndarray, workers: int,
          rng: np.random.Generator, series: str) -> dict:
    """one pass of step 3 from (z, cov_z): candidates, their best shifts and log posteriors, the best one moved to
    the log posterior's maximum nearby, and the cov from the curvature there"""
    t0 = time.time()
    s0 = par.sim(z).scale_ft_per_px
    blur, r, pos_var_px = _reduction(st, cov_z, par, s0)
    temper = st.face_step_ft(s0) / st.INK_NOISE_CORR_FT
    lines = _Lines(ink, st, blur, r, eps0=0.5, temper=temper)
    # candidates: (log scale, rotation) drawn from the cov, the centre at its conditional mean
    a_cov = cov_z[:2, :2]
    draws = np.vstack([z[:2], rng.multivariate_normal(z[:2], a_cov, size=N_CANDIDATES - 1, method="eigh")])
    gain = cov_z[2:4, :2] @ np.linalg.pinv(a_cov)
    zs = [np.r_[a, z[2:4] + gain @ (a - z[:2])] for a in draws]
    sims = [par.sim(zz) for zz in zs]
    faces = _faces(series, st, sims, ink.keep.shape, s0)
    layers = set()
    for sm in sims:
        layers |= set(np.unique(lines.layer_of(_faces_dir(faces, sm))).tolist())
    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(lambda kk: lines.spectrum(kk, lines.eps0), sorted(layers)))
        t1 = time.time()
        cands = list(ex.map(lambda sm: _candidate(R, lines, faces, sm), sims))
    best = max(cands, key=lambda c: c["log_post"])
    # the best candidate moved to the log posterior's maximum nearby (eps held at the best's; L-BFGS with central
    # differences a fraction of the blur wide), eps fitted again there; the next cov from the curvature there
    eps = best["eps"]

    def f(zz):
        sm = par.sim(zz)
        return -(reads_loglik(R, sm) + _line_loglik(lines, faces, sm, eps)[0])
    h = FD_STEP_OF_BLUR * blur
    zb = minimize(f, par.z(best["sim"]), jac=lambda zz: _fd_grad(f, zz, h), method="L-BFGS-B").x
    moved = par.sim(zb)
    line_ll, eps, n_obs = _line_loglik(lines, faces, moved)
    read_ll = reads_loglik(R, moved)
    polished = read_ll + line_ll >= best["log_post"]
    if polished:
        best = best | {"sim": moved, "log_post": read_ll + line_ll, "reads_ll": read_ll, "lines_ll": line_ll,
                       "eps": eps, "observed_faces": n_obs}
    zb = par.z(best["sim"])
    eps = best["eps"]
    cov_next = _laplace(f, zb, blur)
    # whether the best lies outside the cloud the candidates were drawn as (in log scale and rotation)
    outside = bool(_mahalanobis2(zb[:2], z[:2], a_cov)[0] > _mahalanobis2(draws, z[:2], a_cov).max())
    drawn = {"ft_per_px": [float(np.exp(draws[:, 0].min() / par.edge)), float(np.exp(draws[:, 0].max() / par.edge))],
             "rotation_deg": [float(np.degrees(draws[:, 1].min() / par.edge)),
                              float(np.degrees(draws[:, 1].max() / par.edge))],
             "centre": par.sim(z).as_dict()}
    info = {"blur_px": blur, "reduction": r, "grid": list(lines.shape), "position_sd_px": float(np.sqrt(pos_var_px)),
            "temper": temper, "layers": lines.K, "layers_used": len(layers), "face_points": int(len(faces["pts"])),
            "candidates": len(cands), "draws": drawn, "polished": polished, "best_outside_the_draws": outside,
            "best": {k: v for k, v in best.items() if k != "sim"} | best["sim"].as_dict(),
            "log_posts": sorted((float(c["log_post"]) for c in cands), reverse=True)[:5]}
    log.info("  pass: blur %.2f px, reduction %d, %d layers of %d, %d face points, best %.4f ft/px %.3f deg, eps %.3f, "
             "outside the draws %s (ink side %.0f s, %.0f s)", blur, r, len(layers), lines.K, len(faces["pts"]),
             best["sim"].scale_ft_per_px, np.degrees(best["sim"].rotation_rad), eps, outside, t1 - t0,
             time.time() - t0)
    return {"best": best, "z": zb, "cov_z": cov_next, "z_in": np.asarray(z, float), "draw_cov": np.asarray(cov_z, float),
            "reduction": r, "outside": outside, "info": info}


# --------------------------------------------------------------------------------------------------------- the start

def _cannot(why: str, info: dict) -> list[Start]:
    return [Start(similarity=None, log_post=float("-inf"), cov=np.full((4, 4), np.nan),
                  status=f"cannot place: {why}", info=info)]


def _disagree(R: _Reads, sim: Similarity) -> str | None:
    """"cannot place: reads disagree ..." when most block reads are misread under `sim`, else None"""
    share = _block_misread_share(R, sim)
    if share > 0.5:
        return f"cannot place: reads disagree ({share:.0%} of {len(R.blk_px)} block reads misread)"
    return None


def find_starts(series: str, sheet: str, workers: int = 1) -> list[Start]:
    """The sheet's starts, "ok" ones first, each group best first (see the module's doc); `workers` candidates are
    searched side by side (one thread each)."""
    st = for_series(series)
    keep = frame_cut(series, sheet)
    R = _prepare_reads(reads(series, sheet), keep, st)
    n = len(R.blk_px)
    info: dict = {"reads": R.counts}
    if n < 2:
        return _cannot(f"{n} block reads matched on kept paper (a similarity needs two)", info)
    v = _votes(R)
    modes = _vote_modes(v)
    info["votes"] = {"pairs": int(len(v["sd"])), "median_sd": float(np.median(v["sd"])),
                     "log_scale_span": [float(v["log_scale"].min()), float(v["log_scale"].max())],
                     "modes": [m | {"ft_per_px": float(np.exp(m["log_scale"])),
                                    "rotation_deg": float(np.degrees(m["rotation"]))} for m in modes]}
    if not modes:
        return _cannot(f"no mode of the votes has two disjoint agreeing read pairs ({n} block reads matched, "
                       f"{len(v['sd'])} pairs)", info)
    h, w = keep.shape
    pc = np.array([(w - 1) / 2, (h - 1) / 2])
    edge_px = float(np.hypot(w, h) / 2)
    ink = None
    rng = np.random.default_rng(DRAW_SEED)
    found, starts = [], []
    for mi, m in enumerate(modes):
        t0 = time.time()
        par = _Params(pc, edge_px, float(np.exp(m["log_scale"])))
        c0 = _mode_centre(R, m["log_scale"], m["rotation"], pc) / par.s_ref
        z0 = np.array([m["log_scale"] * par.edge, m["rotation"] * par.edge, *c0])
        z_map, cov_map, ll_reads, rounds = _refine(R, par, z0)
        refined = par.sim(z_map)
        mode_info = {"vote": info["votes"]["modes"][mi],
                     "reads_only": {"optimum": refined.as_dict() | {"log_lik": ll_reads, "em_rounds": rounds,
                                                                     "block_misread_share":
                                                                         _block_misread_share(R, refined)}},
                     "passes": []}
        why = _disagree(R, refined)
        if why:
            log.info("mode %d: votes %.4f ft/px %.2f deg -> %s", mi, np.exp(m["log_scale"]), np.degrees(m["rotation"]),
                     why)
            starts.append(Start(similarity=None, log_post=ll_reads, cov=np.full((4, 4), np.nan), status=why,
                                info=info | {"mode": mode_info}))
            continue
        post = _sample(lambda zz, par=par: reads_loglik(R, par.sim(zz)), z_map, cov_map,
                       (R.spread_b / par.s_ref) ** 2 * PROPOSAL_FLOOR, rng)
        z, cov_z = post["mean"], post["cov"]
        sd = np.sqrt(np.diag(cov_z))
        ls_th = np.array([z[0], z[1]]) / par.edge                      # log scale, rotation
        ls_th_sd = sd[:2] / par.edge
        if any(abs(ls_th[0] - f["ls_th"][0]) <= f["ls_th_sd"][0] and
               abs(_wrap(ls_th[1] - f["ls_th"][1])) <= f["ls_th_sd"][1] for f in found):
            log.info("mode %d: within an earlier mode's posterior spread after refining; dropped", mi)
            continue
        found.append({"ls_th": ls_th, "ls_th_sd": ls_th_sd})
        log.info("mode %d: votes %.4f ft/px %.2f deg (%d disjoint agreeing pairs) -> reads %.4f ft/px %.3f deg, EM %d "
                 "rounds", mi, np.exp(m["log_scale"]), np.degrees(m["rotation"]), m["disjoint_agreeing_pairs"],
                 refined.scale_ft_per_px, np.degrees(refined.rotation_rad), rounds)
        mode_info["reads_only"] |= {"posterior_mean": par.sim(z).as_dict(), "accept": post["accept"],
                                    "sd": {"log_scale": float(ls_th_sd[0]), "rotation_deg": float(np.degrees(ls_th_sd[1])),
                                           "centre_ft": [float(sd[2] * par.s_ref), float(sd[3] * par.s_ref)]}}
        if ink is None:
            ink = _ink(series, sheet, keep)
        res = _pass(R, ink, st, par, z, cov_z, workers, rng, series)
        mode_info["passes"].append(res["info"])
        for _ in range(MAX_PASSES - 1):
            if res["outside"]:
                # the best left the cloud the candidates were drawn as: draw again round it from that cloud's cov
                # plus the move (delta delta^T), so the candidates span both where they were drawn and where the
                # log posterior led
                d = res["z"] - res["z_in"]
                z_next, cov_next = res["z"], res["draw_cov"] + np.outer(d, d)
            elif _reduction(st, res["cov_z"], par, res["best"]["sim"].scale_ft_per_px)[1] < res["reduction"]:
                z_next, cov_next = res["z"], res["cov_z"]                   # a finer grid: again from the curvature
            else:
                break
            res = _pass(R, ink, st, par, z_next, cov_next, workers, rng, series)
            mode_info["passes"].append(res["info"])
        best = res["best"]
        log.info("mode %d done (%.0f s)", mi, time.time() - t0)
        why = _disagree(R, best["sim"])
        mode_info["block_misread_share"] = _block_misread_share(R, best["sim"])
        if why:
            mode_info["rejected"] = best["sim"].as_dict()
            starts.append(Start(similarity=None, log_post=float(best["log_post"]), cov=np.full((4, 4), np.nan),
                                status=why, info=info | {"mode": mode_info}))
            continue
        starts.append(Start(similarity=best["sim"], log_post=float(best["log_post"]),
                            cov=par.cov_out(best["sim"], res["cov_z"]), status="ok", info=info | {"mode": mode_info}))
    ok = sorted((s for s in starts if s.status == "ok"), key=lambda s: -s.log_post)
    kept: list[Start] = []                             # an ok start within a better one's posterior spread is that one
    for s in ok:
        if not any(_same(s, k) for k in kept):
            kept.append(s)
    rest = sorted((s for s in starts if s.status != "ok"), key=lambda s: -s.log_post)
    return kept + rest


def _same(a: Start, b: Start) -> bool:
    """whether a lies within b's posterior spread (one sd) in log scale, rotation and shift"""
    d = np.r_[np.log(a.similarity.scale_ft_per_px / b.similarity.scale_ft_per_px),
              _wrap(a.similarity.rotation_rad - b.similarity.rotation_rad), a.similarity.shift_ft - b.similarity.shift_ft]
    sd = np.sqrt(np.diag(b.cov))
    return bool(np.all(np.abs(d) <= sd))
