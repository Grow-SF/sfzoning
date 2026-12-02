"""The probabilistic correction of a sheet's placement.

Every block-side point (placed by today's placement) is explained by the print with a probability:
  printed      it lies on a printed block line running its way: the density across the line, N(d; 0, s), summed over
               every such line's centre pixels (`block_line_weights`: each weighted by how likely it is a block line),
               weight 1 - eps
  not printed  missing from the print or hidden under heavy ink: uniform over every distance a point can have, weight eps
The placement's control points are evidence too: a 2-D Gaussian around each one's matched page pixel (a placement
with none, such as a start from the reads and the print alone, is fitted on the points alone).  The correction is
a smooth displacement field (a grid every 50 px, bilinear) that makes all of it together most probable, with a prior
keeping each grid point's correction near zero where no printed line is near, a prior on how much the field may
stretch and shear (the spread of today's own placement), and a steep penalty where it would fold the scan over.  The
spread s starts at half a street width and halves each stage; after each stage eps and sigma (the printed lines' own
spread) are re-estimated from the points; the last stage is at s = sigma.  A caller may give its own `Schedule` of
blurs instead (`ThinLineFloor`: halving down to the printed thin line's own width).  A stage stops when its loss has
settled (`StopWhenSettled`), after 800 steps at most.
Points with weights (street edges and later blocks) each count by their weight; only the block sides (kind 0)
measure how well the print is fitted.
The fit runs on `device.fit_device()`: the Mac's GPU when there is one, else the CPU."""
import json
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import shapely
from scipy.spatial import cKDTree

from sfzmaps import linework
from sfzmaps.sheetwarp.sheet import NothingToFit, Sheet
from sfzmaps.sheetwarp.targets import DIRECTIONS, SidePoints, Targets, runs_within_20_degrees
from sfzmaps.transform import Correction

log = logging.getLogger(__name__)

ITERS = 800                        # optimiser steps per stage, at most
GRID_SPACING = 50
SETTLE_STEPS = 25                  # a stage has settled when its loss fell by SETTLE_FALL of itself or less over
SETTLE_FALL = 1e-4                 # the last SETTLE_STEPS steps, once it has taken SETTLE_MIN_STEPS
SETTLE_MIN_STEPS = 50
SIGMA_FLOOR_PX = 1e-3              # an EM round's sigma never goes below this: at 0 the next round would divide 0 by 0


class StopWhenSettled:
    """A stage's stop rule.  Every SETTLE_STEPS steps it reads the loss (so the GPU is waited for only then) and
    compares it with the loss SETTLE_STEPS steps before; from SETTLE_MIN_STEPS steps on, the stage has settled once
    the loss fell by no more than SETTLE_FALL of its size over those steps (or rose)."""

    def __init__(self):
        self.loss_before = None

    def settled(self, steps: int, loss) -> bool:
        """`loss` (a float or a 0-d tensor) after `steps` optimiser steps of the stage"""
        if steps % SETTLE_STEPS:
            return False
        before, self.loss_before = self.loss_before, float(loss)
        return steps >= SETTLE_MIN_STEPS and before - self.loss_before <= SETTLE_FALL * abs(self.loss_before)


@dataclass
class StageRecord:
    """One stage of a fit as its schedule is told it: its number (from 0), its blur `s` (px), the optimiser steps it
    took, and the eps and sigma (px) re-estimated from the points after it."""
    stage: int
    s: float
    steps: int
    eps: float
    sigma: float


class Schedule(Protocol):
    """The blurs of a fit's stages, in place of today's (half a street width, halved, the last at sigma).  `start`
    gives the first stage's blur and whether it is the last, from the street width and the first sigma (px); `after`
    is told every stage once it has run, the last one too; `next` gives the next stage's blur and whether it is the
    last, and is asked only after a stage that was not the last."""

    def start(self, street_px: float, sigma: float) -> tuple[float, bool]: ...

    def after(self, stage: StageRecord) -> None: ...

    def next(self) -> tuple[float, bool]: ...


@dataclass
class ThinLineFloor:
    """Halve the blur down to the page's own printed line (the approved stopping rule "c2").  The floor is the spread
    of a point anywhere across a stroke of the thin line's width w (`thin_width_px`, the thin group's mean width from
    `stroke_width_groups`, as `block_line_weights` measures it): w / sqrt(12).  The first blur is the larger of half
    a street width and the first sigma; each next one is half the last; the stage whose blur would reach the floor
    or below runs at the floor and is the last.  It never stops because the blur reached sigma.  `stages` keeps
    every stage it was told.  A width that is not a positive number is refused: a NaN or negative floor is never
    reached, and a floor of 0 only after about a thousand halvings."""
    thin_width_px: float
    stages: list[StageRecord] = field(default_factory=list)

    def __post_init__(self):
        if not (math.isfinite(self.thin_width_px) and self.thin_width_px > 0):
            raise ValueError(f"ThinLineFloor: thin_width_px (the printed thin line's width) must be a positive number, "
                             f"not {self.thin_width_px!r}")

    @property
    def floor_px(self) -> float:
        return self.thin_width_px / math.sqrt(12.0)

    def _at_most_the_floor(self, s: float) -> tuple[float, bool]:
        if s <= self.floor_px:
            return self.floor_px, True
        return s, False

    def start(self, street_px: float, sigma: float) -> tuple[float, bool]:
        return self._at_most_the_floor(max(street_px / 2, sigma))

    def after(self, stage: StageRecord) -> None:
        self.stages.append(stage)

    def next(self) -> tuple[float, bool]:
        return self._at_most_the_floor(self.stages[-1].s / 2)


@dataclass
class ProbabilisticInputs:
    """`P`: the points on the crop (float32); `bin`: their direction (one of 18); `street_px`: the street width;
    `origin`: the crop's top-left page pixel; `gbase`, `gpx`: the control points where today's placement puts them
    and where they are matched on the scan; `tau_j`: how much today's placement stretches and shears; `wt`, `kind`:
    each point's weight and kind, for street edges and later blocks."""
    P: np.ndarray
    bin: np.ndarray
    street_px: float
    origin: np.ndarray
    gbase: np.ndarray
    gpx: np.ndarray
    tau_j: float
    wt: np.ndarray | None = None
    kind: np.ndarray | None = None


def probabilistic_inputs(sheet: Sheet, points: SidePoints, targets: Targets) -> ProbabilisticInputs:
    """The inputs on the crop of the targets: every point placed by today's placement, with its direction (one of
    18, every 10 degrees); the street width (blocks_px.geojson); the placement's control points, where today's
    placement puts them and where they are matched on the scan; and how much today's placement stretches and shears
    across the sheet (the spread the correction's own stretch is held to)."""
    T0 = sheet.transform
    TJ = json.loads((sheet.folder / "transform.json").read_text())
    x0, y0 = (int(v) for v in targets.origin)
    B, h, w = targets.maps.shape
    blocks_px = json.loads((sheet.folder / "blocks_px.geojson").read_text())["features"]
    SW, _ = linework.estimate_street_px([shapely.geometry.shape(f["geometry"]) for f in blocks_px])
    pts, ta, tb = points.px, points.pa, points.pb
    P = pts - [x0, y0]
    dv = tb - ta
    pbin = np.round((np.degrees(np.arctan2(dv[:, 1], dv[:, 0])) % 180) / 10.0).astype(int) % B
    ok = np.isfinite(P).all(1) & np.isfinite(dv).all(1) & (P[:, 0] >= 0) & (P[:, 0] < w) & (P[:, 1] >= 0) & (P[:, 1] < h)
    gc = [q for q in TJ["gcps"] if q.get("enabled", True)]
    GBASE = T0.to_pixel(np.array([[q["wx"], q["wy"]] for q in gc])) - [x0, y0]
    GPX = np.array([[q["px"], q["py"]] for q in gc]) - [x0, y0]
    # stretch and shear: today's placement's local Jacobian on a 50 px grid near the block sides, against its median
    gy_, gx_ = np.mgrid[0:h:50, 0:w:50]
    gq = np.c_[gx_.ravel(), gy_.ravel()].astype(float)
    weighted = points.kind is not None
    near = cKDTree(P[ok & (points.kind == 0)] if weighted else P[ok]).query(gq)[0] <= 100
    gq = gq[near] + [x0, y0]
    J = np.stack([(T0.to_world(gq + [0.5, 0]) - T0.to_world(gq - [0.5, 0])),
                  (T0.to_world(gq + [0, 0.5]) - T0.to_world(gq - [0, 0.5]))], -1)
    K = J @ np.linalg.inv(np.median(J, axis=0)) - np.eye(2)
    TAU_J = float(np.sqrt(np.mean(K ** 2)))
    extra = dict(wt=points.wt[ok].astype(np.float32), kind=points.kind[ok]) if weighted else {}
    log.info("%s/%s: points %d of %d; control points %d; street width %.1f px; stretch spread %.4f; crop %d x %d at "
             "(%d, %d)", sheet.series, sheet.name, ok.sum(), len(ok), len(gc), SW, TAU_J, w, h, x0, y0)
    return ProbabilisticInputs(P=P[ok].astype(np.float32), bin=pbin[ok], street_px=SW, origin=np.array([x0, y0]),
                               gbase=GBASE.astype(np.float32), gpx=GPX.astype(np.float32), tau_j=TAU_J, **extra)


def stroke_width_groups(widths: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """The stroke widths fitted as two Gaussian groups, thin block lines and heavier ink (EM, 200 rounds, from the
    25th and 95th percentiles).  Fitted on the widths' histogram (a skeleton's widths take few values), the same fit
    as on every width.  Returns each width's chance of being in the thin group, the thin and the heavy group's mean
    width, and the thin group's share."""
    m = np.array([np.percentile(widths, 25), np.percentile(widths, 95)])
    s = np.array([1.0, 1.0])
    pi = np.array([0.7, 0.3])
    values, value_of, counts = np.unique(widths, return_inverse=True, return_counts=True)
    counts = counts.astype(np.float64)[:, None]
    for _ in range(200):
        lk = pi[None] * np.exp(-(values[:, None] - m[None]) ** 2 / (2 * s[None] ** 2)) / (np.sqrt(2 * np.pi) * s[None])
        r = lk / np.maximum(lk.sum(1, keepdims=True), 1e-300)
        counted = r * counts
        pi = counted.sum(0) / len(widths)
        m = (counted * values[:, None]).sum(0) / counted.sum(0)
        s = np.sqrt((counted * (values[:, None] - m[None]) ** 2).sum(0) / counted.sum(0)) + 1e-3
    thin = int(np.argmin(m))
    return r[value_of, thin], float(m[thin]), float(m[1 - thin]), float(pi[thin])


def block_line_weights(sheet: Sheet, targets: Targets) -> np.ndarray:
    """How likely each inked centre pixel is to be a block line, from its stroke width: the stroke widths of the
    crop's ink centres (`targets.ink_centres`), fitted as two groups (`stroke_width_groups`); each centre pixel's
    weight is its chance of being in the thin group.  All ink counts as printed, text included (its width speaks
    for it).  Kept per direction (18, every 10 degrees: the ink's direction within 20 degrees).  Returns (18, h, w)
    float16."""
    centres = targets.ink_centres
    B, h, w = targets.maps.shape
    thin_share, thin_width, heavy_width, block_share = stroke_width_groups(2.0 * centres.half_width)
    weight = thin_share.astype(np.float32)
    rows, cols = np.nonzero(centres.skeleton)
    W8 = np.zeros((B, h, w), np.float16)
    for i, b in enumerate(DIRECTIONS):
        W8[i, rows, cols] = (weight * runs_within_20_degrees(centres.direction, b)).astype(np.float16)
    log.info("%s/%s: block line width %.2f px, heavy ink %.2f px, block share %.2f", sheet.series, sheet.name,
             thin_width, heavy_width, block_share)
    return W8


def observation_count(wt: np.ndarray | None, n_points: int, n_control_points: int) -> float:
    """How many observations the fit counts: the points by their weights (each 1 where there are none) and each
    control point as one (there may be none).  Summed in float64 by numpy: a float32 sum by torch on the CPU splits the work by the
    threads it has, so its last bits depend on them."""
    return (float(np.sum(wt, dtype=np.float64)) if wt is not None else float(n_points)) + n_control_points


def probabilistic_correction(inputs: ProbabilisticInputs, targets: Targets, weights: np.ndarray,
                             stop_when_settled: bool = True, schedule: Schedule | None = None) -> Correction:
    """The displacement field that makes every point and control point together most probable (PyTorch, on
    `fit_device()`; the grid comes back as float32 on the CPU).  Everything the fit put on the device is given back
    before it returns (a worker fits sheet after sheet).  With `stop_when_settled` False every stage runs the full
    ITERS steps (the street-edge fit needs that: its low-weight points pull slowly).  With a `schedule` the
    schedule gives every stage's blur and says which is the last; with none, today's (half a street width, halved,
    the last at sigma) runs as it always has."""
    from sfzmaps.sheetwarp.device import fit_device, release_device_memory

    try:
        return _fit_probabilistic(inputs, targets, weights, stop_when_settled, schedule)
    finally:
        release_device_memory(fit_device())


def _fit_probabilistic(inputs: ProbabilisticInputs, targets: Targets, weights: np.ndarray,
                       stop_when_settled: bool = True, schedule: Schedule | None = None) -> Correction:
    import torch

    from sfzmaps.sheetwarp.device import MapSampler, PointField, blur, fit_device

    device = fit_device()
    if device.type == "cpu":
        torch.set_num_threads(3)       # fixed: the same threads every run
    T8 = targets.maps
    B, h, w = T8.shape
    Pp, PB, SW = inputs.P.astype(np.float32), inputs.bin, float(inputs.street_px)
    N = len(Pp)
    GB_, GX_ = inputs.gbase.astype(np.float32), inputs.gpx.astype(np.float32)
    NG = len(GB_)
    x0, y0 = (int(v) for v in inputs.origin)
    # every point is one observation, counted by its weight; only the block sides (kind 0) measure how well the print
    # is fitted
    WPT = torch.from_numpy(inputs.wt.astype(np.float32)) if inputs.wt is not None else torch.ones(N)
    NOBS = observation_count(inputs.wt, N, NG)
    WPT = WPT.to(device)
    BASE = (inputs.kind == 0) if inputs.kind is not None else np.ones(N, bool)
    DMAX = float(T8.max())
    SP = GRID_SPACING
    gh, gw = int(np.ceil((h - 1) / SP)) + 1, int(np.ceil((w - 1) / SP)) + 1
    field_at_points = PointField(Pp, (gh, gw), SP, device)
    # no control points (a placement that has none): their term, and their EM, are left out
    field_at_control_points = PointField(GB_, (gh, gw), SP, device) if NG else None
    on_maps = MapSampler(PB, h, w, device)     # each point's value on the density map of its direction

    def jdet(G):
        """determinant of the map p -> p + u(p) on each grid cell (forward differences averaged over the cell's
        sides): below 0 the scan folds over itself"""
        ux_x = (G[0, 0, :, 1:] - G[0, 0, :, :-1]) / SP
        uy_x = (G[0, 1, :, 1:] - G[0, 1, :, :-1]) / SP
        ux_y = (G[0, 0, 1:, :] - G[0, 0, :-1, :]) / SP
        uy_y = (G[0, 1, 1:, :] - G[0, 1, :-1, :]) / SP
        ax, ay = 0.5 * (ux_x[1:, :] + ux_x[:-1, :]), 0.5 * (uy_x[1:, :] + uy_x[:-1, :])
        bx, by = 0.5 * (ux_y[:, 1:] + ux_y[:, :-1]), 0.5 * (uy_y[:, 1:] + uy_y[:, :-1])
        return (1 + ax) * (1 + by) - bx * ay

    def nearest_d(xy, m=None):
        xi = np.clip(np.round(xy[:, 0]).astype(int), 0, w - 1)
        yi = np.clip(np.round(xy[:, 1]).astype(int), 0, h - 1)
        return T8[PB if m is None else PB[m], yi, xi].astype(np.float64)

    def em(d, eps, sig, rounds=50):
        """eps, sigma of the two-part model on the distances d to the nearest same-way centre (half-normal + uniform
        over 0..DMAX)"""
        for _ in range(rounds):
            pl = (1 - eps) * 2 * np.exp(-d * d / (2 * sig * sig)) / (np.sqrt(2 * np.pi) * sig)
            pu = eps / DMAX
            r = pl / np.maximum(pl + pu, 1e-300)
            eps = float(1 - r.mean())
            sig = max(float(np.sqrt((r * d * d).sum() / max(r.sum(), 1e-9))), SIGMA_FLOOR_PX)
        return eps, max(sig, 0.5)

    def estimate(d, eps, sig):
        """`em`, or NothingToFit where its estimate isn't a number (no point to measure on): a sigma that isn't a
        number never lets the stages reach it"""
        eps, sig = em(d, eps, sig)
        if not (np.isfinite(eps) and np.isfinite(sig)):
            raise NothingToFit(f"the points' spread from the printed lines can't be estimated (eps {eps}, sigma "
                               f"{sig})")
        return eps, sig

    def share(xy):
        d = nearest_d(xy[BASE], BASE)
        return np.mean(d <= 1), np.mean(d <= 2), np.mean(d <= 4)

    eps, sig = estimate(nearest_d(Pp[BASE], BASE), 0.5, SW / 4)
    TAU = sig          # prior on the correction: today's fit is believed close; spread = today's measured misfit
    AREA = float(h * w)

    def em2(r, eps, sig, rounds=50):
        """control points: 2-D Gaussian of spread sig around their matched px, or anywhere in the crop (eps)"""
        for _ in range(rounds):
            pl = (1 - eps) * np.exp(-r * r / (2 * sig * sig)) / (2 * np.pi * sig * sig)
            pu = eps / AREA
            q = pl / np.maximum(pl + pu, 1e-300)
            eps = float(np.clip(1 - q.mean(), 1e-4, 0.5))
            sig = max(float(np.sqrt((q * r * r).sum() / max(2 * q.sum(), 1e-9))), SIGMA_FLOOR_PX)
        return eps, max(sig, 0.25)

    if NG:
        geps, gsig = em2(np.linalg.norm(GB_ - GX_, axis=1), 0.05, 2.0)
        log.info("control points %d: today eps %.3f, sigma %.2f px", NG, geps, gsig)
    else:
        log.info("no control points: the points alone")
    log.info("points %d; street width %.1f px; grid %d px; start (today): eps %.2f, sigma %.2f px; within 1/2/4 px "
             "%.1f%% %.1f%% %.1f%%", N, SW, SP, eps, sig, *(100 * a for a in share(Pp)))
    TAU_J = float(inputs.tau_j)         # how much today's placement stretches and shears across the sheet
    G = torch.zeros(1, 2, gh, gw, device=device, requires_grad=True)
    GBt, GXt = torch.from_numpy(GB_).to(device), torch.from_numpy(GX_).to(device)
    Pt = torch.from_numpy(Pp).to(device)
    weights_on_device = torch.from_numpy(np.ascontiguousarray(weights)).to(device)    # uploaded once; each stage blurs

    def loss(G, maps, s):
        v = on_maps.sample(maps, Pt + field_at_points.field(G))
        nll = -torch.log((1 - eps) * torch.clamp(v, min=0) + eps / DMAX)
        if NG:
            rg = torch.sum((GBt + field_at_control_points.field(G) - GXt) ** 2, dim=1)
            nllg = -torch.log((1 - geps) * torch.exp(-rg / (2 * gsig * gsig)) / (2 * np.pi * gsig * gsig) + geps / AREA)
            data = (torch.sum(nll * WPT) + torch.sum(nllg)) / NOBS * 2 * s * s
        else:
            data = torch.sum(nll * WPT) / NOBS * 2 * s * s
        prior = torch.sum(G ** 2) / (2 * TAU * TAU) / NOBS * 2 * s * s
        fold = torch.sum(torch.relu(-jdet(G)) ** 2) * 1e6
        ux_x = (G[0, 0, :, 1:] - G[0, 0, :, :-1]) / SP
        uy_x = (G[0, 1, :, 1:] - G[0, 1, :, :-1]) / SP
        ux_y = (G[0, 0, 1:, :] - G[0, 0, :-1, :]) / SP
        uy_y = (G[0, 1, 1:, :] - G[0, 1, :-1, :]) / SP
        shape = (torch.sum(ux_x ** 2) + torch.sum(uy_x ** 2) + torch.sum(ux_y ** 2) + torch.sum(uy_y ** 2)) / (2 * TAU_J ** 2) / NOBS * 2 * s * s
        return data + prior + shape + fold

    log.info("fitting on %s", device)
    t0 = time.time()
    if schedule is None:
        s = SW / 2          # the two printed edges of a street (one street width apart) stay two ridges, not one
    else:
        s, last = schedule.start(SW, sig)
    stage = 0
    while True:
        if schedule is None:
            last = s <= sig
            if last:
                s = sig
        maps = blur(weights_on_device, s, device)       # summed 2-D Gaussians: along a line, N(d; 0, s)
        opt = torch.optim.Adam([G], lr=0.25)
        stop = StopWhenSettled()
        steps = 0
        while steps < ITERS:
            opt.zero_grad()
            stage_loss = loss(G, maps, s)
            if stop_when_settled and stop.settled(steps, stage_loss.detach()):
                break
            stage_loss.backward()
            opt.step()
            steps += 1
        del maps
        with torch.no_grad():
            u = field_at_points.field(G).cpu().numpy()
            umax = float(torch.linalg.norm(G[0], dim=0).max())
            dmin = float(jdet(G).min())
            ug = field_at_control_points.field(G).cpu().numpy() if NG else np.zeros((0, 2), np.float32)
        eps, sig = estimate(nearest_d((Pp + u)[BASE], BASE), eps, sig)
        a1, a2, a4 = share(Pp + u)
        log.info("  stage %d: s %.2f px; steps %d; within 1/2/4 px %.1f%% %.1f%% %.1f%%; eps %.2f, sigma %.2f px; "
                 "control points off p99 %.1f px; moved p50 %.1f p90 %.1f px, biggest correction %.1f px; smallest "
                 "cell determinant %.2f; %.0fs", stage, s, steps, 100 * a1, 100 * a2, 100 * a4, eps, sig,
                 np.percentile(np.linalg.norm(GB_ + ug - GX_, axis=1), 99) if NG else float("nan"), np.median(np.linalg.norm(u, axis=1)),
                 np.percentile(np.linalg.norm(u, axis=1), 90), umax, dmin, time.time() - t0)
        if schedule is not None:
            schedule.after(StageRecord(stage, float(s), steps, float(eps), float(sig)))
        stage += 1
        if last:
            break
        if schedule is None:
            s = s / 2
        else:
            s, last = schedule.next()
    return Correction(grid=G.detach().cpu().numpy()[0], spacing=SP, origin=np.array([x0, y0]))
