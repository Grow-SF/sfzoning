"""Smooth, regularized pixel -> EPSG:2227 mapping fit from control points.

Model: world = affine(px) + thin-plate-spline(px), the TPS fit by least squares with
smoothing to the residuals left after the affine. The affine carries scale, rotation and
shear; the TPS corrects paper and drafting distortion smoothly over areas. Smoothing is
never zero, so the warp never interpolates every control point and a single bad point
cannot drag it (and individual historic edges are not snapped onto modern ones).

Units of `smoothing`: pixel inputs are centered and divided by their max half-extent, so
they lie in about [-1, 1]; the TPS targets are the affine residuals in world feet.
scipy adds `smoothing` to the diagonal of the TPS kernel matrix (kernel r^2 log r, r in
those normalized units), so it is a ridge penalty on the residual field in ft^2 per
unit-normalized-kernel. Measured on a SPARSE 10x10 GCP grid over a 7000 px sheet (the
density of hand-placed points; distortion about +-100 ft), one interior GCP moved by 40 ft
shifts the fit at that pixel by (a grid-corner GCP moves it about 2.5x as much):
    smoothing 0.1 -> 16.2 ft   1 -> 5.5 ft   5 -> 2.6 ft   50 -> 0.85 ft   (0.01 -> 32 ft)
and the max error against the true distortion field (60 ft peak affine misfit) is
    0.1 -> 3.3 ft   1 -> 15 ft   5 -> 31 ft   50 -> 53 ft (essentially affine only).
Sparse (hand-placed) point sets use config.MANUAL_TPS_SMOOTHING = 1.0 for that reason.
The automatic warp is DENSE: 600-2500 corner GCPs ~100-300 ft apart. There 1.0 was too
stiff (block-held-out cross-validation improves down to 0.01-0.1) and config.TPS_SMOOTHING
is 0.1: a lone 40 ft GCP moves the fit about 3-4 ft (4.1 ft on a 40x40 grid) and a whole
block moved 15 ft about 5 ft (measured on 1948/1, 1960/1; see the tuning notes). Effect
scales with GCP density (denser grids resist outliers more).

Fewer than MIN_GCPS enabled GCPs is an error. With MIN_GCPS..TPS_MIN_GCPS-1 (3-9) the
fit is affine only: a TPS on so few points is unstable.

Conditioning: EPSG:2227 coordinates are ~6e6/2e6 ft. Both pixel and world coordinates
are centered internally (world by its mean, pixels also scaled) before any fit.

Smoothing is ignored with fewer than 10 GCPs (affine only). Its effect depends on GCP
count and density, so a value tuned on one sheet does not transfer to another.

Fit state: fit() returns self. to_world/to_pixel fit lazily and keep a signature of
(enabled GCP tuples, smoothing) taken at fit time; if GCPs or smoothing change afterwards
(including from_json, which does not fit) the next evaluation refits automatically.
Collinear or degenerate GCPs raise ValueError.

to_pixel: rather than fit an independent reverse TPS (which cannot guarantee a round
trip), invert the forward model numerically: start from the inverse of the affine part and
run fixed-point iterations p += A^-1 (w - to_world(p)). For gentle warps this converges to
far below 0.5 px in a few steps and is exactly consistent with to_world. Points whose
residual stays above 0.1 px afterwards get damped Newton steps (numerical Jacobian); any
still unconverged are returned as NaN with one warnings.warn naming the count (never
raises, never returns a wrong value).

grid_to_pixel: to_pixel for large batches (the sheet warp's hundreds of thousands of points). to_world is
sampled every `step` px over the page and GRID_MARGIN_STEPS steps beyond it, once per page shape and step, and read
between the samples as its affine part plus a cubic spline of the rest; to_pixel's own iteration inverts that from
to_pixel's own start, and one fixed-point step on to_world itself finishes. With 32 px steps, within 7e-5 px of
to_pixel on the two sheets measured (1948 sheet 11, 1964 p17: 1.5 and 1.8 million points); the exact step is most of
its time.
"""
from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import map_coordinates, spline_filter

MIN_GCPS = 3
TPS_MIN_GCPS = 10
_INV_ITERS = 25
_INV_TOL_PX = 1e-6
_CONVERGED_PX = 0.1
_MIN_COND = 1e-6
GRID_MARGIN_STEPS = 16   # grid_to_pixel samples this many steps beyond the page each way, and reads the spline up
                         # to half as far: near the samples' edge it bends away (its ends are mirrored)


# SheetTransform.check_warpable: any real scan's ft/px lies well inside this range.
WARPABLE_FT_PER_PX = (0.05, 200.0)   # real scans 1.9-9.2; tests use 0.4; the broken fit was 0.0005

@dataclass

class GCP:
    px: float
    py: float
    wx: float
    wy: float
    source: Literal["anchor", "auto", "manual", "answer_key"]
    enabled: bool = True


@dataclass(eq=False)
class Correction:
    """A small displacement field laid over a placement: page px -> extra page px, bilinear between
    grid nodes and 0 outside the grid. grid[0] is the x displacement and grid[1] the y displacement
    at each node (row = y, column = x); node (0, 0) sits at page px `origin`, nodes `spacing` px apart."""
    grid: np.ndarray
    spacing: float
    origin: np.ndarray
    file: str | None = None

    def u(self, p: np.ndarray) -> np.ndarray:
        """Displacement (n, 2) at page px (n, 2)."""
        rows = (p[:, 1] - self.origin[1]) / self.spacing
        cols = (p[:, 0] - self.origin[0]) / self.spacing
        return np.stack([map_coordinates(self.grid[k], [rows, cols], order=1, mode="constant", cval=0.0)
                         for k in (0, 1)], -1)

    def save(self, path: Path, **extra) -> None:
        np.savez(path, Gc=self.grid, spacing=self.spacing, origin=self.origin, **extra)

    @classmethod
    def load(cls, path: Path) -> "Correction":
        path = Path(path)
        with np.load(path) as z:
            return cls(grid=z["Gc"], spacing=float(z["spacing"]),
                       origin=np.asarray(z["origin"], float), file=path.name)


class _SampledPlacement:
    """A placement's to_world on a page of `page_shape` (h, w) and up to GRID_MARGIN_STEPS / 2 steps beyond it (where
    it `covers`), read from samples every `step` px over the page and GRID_MARGIN_STEPS steps beyond it: its affine
    part exactly, the rest (the smooth TPS part) by a cubic spline through the samples."""

    def __init__(self, transform: "SheetTransform", page_shape: tuple[int, int], step: int):
        h, w = page_shape
        self.transform = transform
        self.step, self.margin = float(step), float(GRID_MARGIN_STEPS * step)
        xs = np.arange(-self.margin, w + self.margin + step, step)
        ys = np.arange(-self.margin, h + self.margin + step, step)
        self.low, self.high = -0.5 * self.margin, np.array([w, h]) + 0.5 * self.margin
        gx, gy = np.meshgrid(xs, ys)
        samples = np.c_[gx.ravel(), gy.ravel()]
        rest = transform.to_world(samples) - transform._affine_to_world(samples)
        self.coefficients = [spline_filter(rest[:, k].reshape(gx.shape), order=3, mode="mirror") for k in (0, 1)]

    def covers(self, p: np.ndarray) -> np.ndarray:
        return ((p >= self.low) & (p <= self.high)).all(axis=1)

    def to_world(self, p: np.ndarray) -> np.ndarray:
        rows_cols = [(p[:, 1] + self.margin) / self.step, (p[:, 0] + self.margin) / self.step]
        rest = np.stack([map_coordinates(c, rows_cols, order=3, mode="mirror", prefilter=False)
                         for c in self.coefficients], -1)
        return self.transform._affine_to_world(p) + rest


@dataclass
class SheetTransform:
    gcps: list[GCP]
    smoothing: float  # TPS ridge in ft^2 (see module docstring); 0 is forbidden
    correction: Correction | None = None  # laid over the fitted placement; nothing is re-fitted

    def __post_init__(self):
        self._fitted = False
        self._rbf = None
        self._sig = None
        self._uncorrected = None
        self._sampled = {}           # grid_to_pixel's samples of to_world, per (page shape, step); dropped by fit()

    def uncorrected(self) -> "SheetTransform":
        """The same placement without the correction (kept while the GCPs and smoothing are unchanged)."""
        base = self._uncorrected
        if base is None or base.gcps is not self.gcps or base.smoothing != self.smoothing:
            base = self._uncorrected = SheetTransform(self.gcps, self.smoothing)
        return base

    def _signature(self):
        return (tuple((g.px, g.py, g.wx, g.wy) for g in self._enabled()), self.smoothing)

    def _ensure_fit(self):
        if not self._fitted or self._sig != self._signature():
            self.fit()

    # -- fitting -----------------------------------------------------------
    def _enabled(self) -> list[GCP]:
        return [g for g in self.gcps if g.enabled]

    def fit(self) -> "SheetTransform":
        if not self.smoothing > 0:
            raise ValueError(f"smoothing must be > 0 (got {self.smoothing}); "
                             "0 would interpolate every control point exactly")
        gs = self._enabled()
        if len(gs) < MIN_GCPS:
            raise ValueError(f"need at least {MIN_GCPS} enabled GCPs, got {len(gs)}")
        P = np.array([[g.px, g.py] for g in gs], float)
        W = np.array([[g.wx, g.wy] for g in gs], float)
        self._pm = P.mean(0)
        self._ps = float(np.abs(P - self._pm).max()) or 1.0
        self._wm = W.mean(0)
        Pn = (P - self._pm) / self._ps
        sv = np.linalg.svd(Pn, compute_uv=False)
        if len(sv) < 2 or sv[0] == 0 or sv[1] / sv[0] < _MIN_COND:
            raise ValueError("GCPs are collinear/degenerate")
        A = np.c_[Pn, np.ones(len(Pn))]
        coef, *_ = np.linalg.lstsq(A, W - self._wm, rcond=None)
        self._coef = coef  # (3,2): ft per normalized unit
        resid = W - self._wm - A @ coef
        self._rbf = None
        if len(gs) >= TPS_MIN_GCPS:
            self._rbf = RBFInterpolator(Pn, resid, kernel="thin_plate_spline",
                                        smoothing=self.smoothing)
        # d(world)/d(px) of the affine part, for inversion
        self._lin = coef[:2].T / self._ps
        self._lin_inv = np.linalg.inv(self._lin)
        self._sampled = {}
        self._sig = self._signature()
        self._fitted = True
        return self

    # -- evaluation --------------------------------------------------------
    def to_world(self, px: np.ndarray) -> np.ndarray:
        if self.correction is not None:
            return self._corrected_to_world(px)
        self._ensure_fit()
        p = np.atleast_2d(np.asarray(px, float))
        pn = (p - self._pm) / self._ps
        out = np.c_[pn, np.ones(len(pn))] @ self._coef
        if self._rbf is not None:
            out = out + self._rbf(pn)
        return out + self._wm

    def _affine_to_world(self, px: np.ndarray) -> np.ndarray:
        """to_world's affine part alone (no correction)"""
        self._ensure_fit()
        pn = (np.atleast_2d(np.asarray(px, float)) - self._pm) / self._ps
        return np.c_[pn, np.ones(len(pn))] @ self._coef + self._wm

    def _corrected_to_world(self, px: np.ndarray) -> np.ndarray:
        """Uncorrected to_world(p), p solving p + u(p) = q: damped fixed-point steps that keep the best p
        found (where the correction changes sharply between nodes this is the closest it gets)."""
        u = self.correction.u
        q = np.atleast_2d(np.asarray(px, float))
        if not len(q):
            return self.uncorrected().to_world(q)
        p = q - u(q)
        best, err = p.copy(), np.linalg.norm(p + u(p) - q, axis=1)
        for _ in range(60):
            p = p + 0.5 * (q - u(p) - p)
            e = np.linalg.norm(p + u(p) - q, axis=1)
            better = e < err
            best[better], err[better] = p[better], e[better]
            if err.max() < 1e-4:
                break
        return self.uncorrected().to_world(best)

    def to_pixel(self, w: np.ndarray) -> np.ndarray:
        if self.correction is not None:
            # the correction's own direction: the uncorrected pixel plus u there, no inverting
            p = self.uncorrected().to_pixel(w)
            ok = np.isfinite(p).all(axis=1)
            out = p.copy()
            out[ok] = p[ok] + self.correction.u(p[ok])
            return out
        self._ensure_fit()
        w = np.atleast_2d(np.asarray(w, float))
        p = self._pm + (w - self.to_world(self._pm[None])) @ self._lin_inv.T
        for _ in range(_INV_ITERS):
            step = (w - self.to_world(p)) @ self._lin_inv.T
            p = p + step
            if np.abs(step).max() < _INV_TOL_PX:
                break

        def err(q, ww):
            return np.linalg.norm((ww - self.to_world(q)) @ self._lin_inv.T, axis=1)

        e = err(p, w)
        bad = ~(e <= _CONVERGED_PX)
        if bad.any():
            p = p.copy()
            p[bad] = self._newton(p[bad], w[bad])
            e = err(np.nan_to_num(p), w)
            bad = ~(e <= _CONVERGED_PX) | ~np.isfinite(p).all(axis=1)
            if bad.any():
                p[bad] = np.nan
                warnings.warn(f"to_pixel: {int(bad.sum())} point(s) did not converge; "
                              "returned NaN", RuntimeWarning, stacklevel=2)
        return p

    def grid_to_pixel(self, w: np.ndarray, page_shape: tuple[int, int], step: int = 32) -> np.ndarray:
        """to_pixel(w) for a large batch on a page of `page_shape` (h, w), through to_world sampled every `step` px
        (see the module docstring).  A point the spline's iteration leaves off the samples, or whose exact step is
        more than 0.1 px (more than to_pixel allows a point it calls converged), or that isn't finite, is placed by
        to_pixel itself: the result is non-finite exactly where to_pixel's is."""
        if self.correction is not None:
            # the correction's own direction, as to_pixel: the uncorrected pixel plus u there
            p = self.uncorrected().grid_to_pixel(w, page_shape, step)
            ok = np.isfinite(p).all(axis=1)
            out = p.copy()
            out[ok] = p[ok] + self.correction.u(p[ok])
            return out
        self._ensure_fit()
        w = np.atleast_2d(np.asarray(w, float))
        key = (tuple(int(n) for n in page_shape), int(step))
        if key not in self._sampled:
            self._sampled[key] = _SampledPlacement(self, page_shape, step)
        sampled = self._sampled[key]
        p = np.full(w.shape, np.nan)
        placed = np.isfinite(w).all(axis=1)
        wf = w[placed]
        q = self._pm + (wf - self.to_world(self._pm[None])) @ self._lin_inv.T
        for _ in range(_INV_ITERS if len(q) else 0):
            st = (wf - sampled.to_world(q)) @ self._lin_inv.T
            q = q + st
            if np.abs(st).max() < _INV_TOL_PX:
                break
        on = sampled.covers(q)
        exact_step = (wf[on] - self.to_world(q[on])) @ self._lin_inv.T
        q[on] = q[on] + exact_step
        converged = np.zeros(len(q), bool)
        converged[on] = np.linalg.norm(exact_step, axis=1) <= _CONVERGED_PX
        placed[placed] = converged
        p[placed] = q[converged]
        if not placed.all():
            p[~placed] = self.to_pixel(w[~placed])
        return p

    def _newton(self, p, w, iters=60):
        """Damped Newton with numerical Jacobian, per point (vectorized over points)."""
        p = p.copy()
        h = 0.5  # px
        for _ in range(iters):
            f0 = self.to_world(p)
            r = w - f0
            ex = (self.to_world(p + [h, 0]) - f0) / h
            ey = (self.to_world(p + [0, h]) - f0) / h
            det = ex[:, 0] * ey[:, 1] - ey[:, 0] * ex[:, 1]
            det = np.where(np.abs(det) < 1e-12, np.nan, det)
            dx = (r[:, 0] * ey[:, 1] - ey[:, 0] * r[:, 1]) / det
            dy = (ex[:, 0] * r[:, 1] - r[:, 0] * ex[:, 1]) / det
            d = np.c_[dx, dy]
            d = np.where(np.isfinite(d), d, 0.0)
            r0 = np.linalg.norm(r, axis=1)
            t = np.ones(len(p))
            for _ in range(12):  # backtracking line search
                cand = p + d * t[:, None]
                ok = np.linalg.norm(w - self.to_world(cand), axis=1) < r0
                if ok.all():
                    break
                t = np.where(ok, t, t * 0.5)
            cand = p + d * t[:, None]
            ok = np.linalg.norm(w - self.to_world(cand), axis=1) < r0
            p = np.where(ok[:, None], cand, p)
            if np.abs(d * t[:, None]).max() < _INV_TOL_PX:
                break
        return p

    def residuals_ft(self) -> np.ndarray:
        """Distance in ft between fitted and given world position, per enabled GCP."""
        gs = self._enabled()
        P = np.array([[g.px, g.py] for g in gs], float)
        W = np.array([[g.wx, g.wy] for g in gs], float)
        return np.linalg.norm(self.to_world(P) - W, axis=1)

    def dense_grid(self, shape: tuple[int, int], step: int = 150, pad: int = 0) -> list[GCP]:
        """Auto GCPs on a regular pixel grid over (h, w), including the last row/column.  With `pad`, over the page
        grown by `pad` px on every side: page px from -pad to the last px plus pad, every `step` px from -pad."""
        h, w = shape
        xs = sorted(set(range(-pad, w + pad, step)) | {w + pad - 1})
        ys = sorted(set(range(-pad, h + pad, step)) | {h + pad - 1})
        P = np.array([[x, y] for y in ys for x in xs], float)
        W = self.to_world(P)
        return [GCP(float(p[0]), float(p[1]), float(q[0]), float(q[1]), "auto")
                for p, q in zip(P, W)]

    def check_warpable(self, shape: tuple[int, int]) -> float:
        """The transform's ft/px over a page of `shape`; raises if it is outside
        WARPABLE_FT_PER_PX. Every real scan is 1.9-9.2 ft/px; anything else is a degenerate
        transform, and warping it would build an enormous (or empty) raster."""
        res = self.median_scale_ft_per_px(shape)
        lo, hi = WARPABLE_FT_PER_PX
        if not (lo <= res <= hi):
            raise RuntimeError(f"transform scale {res:.4g} ft/px is outside {lo}-{hi}; refusing to warp")
        return res

    def median_scale_ft_per_px(self, shape: tuple[int, int], step: int = 150) -> float:
        """Median world distance (ft) per pixel between adjacent dense-grid points over (h, w)."""
        gs = self.dense_grid(shape, step)
        nx = len({round(g.px) for g in gs})
        P = np.array([[g.px, g.py] for g in gs]).reshape(-1, nx, 2)
        W = np.array([[g.wx, g.wy] for g in gs]).reshape(-1, nx, 2)
        ratios = []
        for ax in (0, 1):
            dp = np.linalg.norm(np.diff(P, axis=ax), axis=2)
            dw = np.linalg.norm(np.diff(W, axis=ax), axis=2)
            ratios.append((dw / np.maximum(dp, 1e-9)).ravel())
        return float(np.median(np.concatenate(ratios)))

    # -- serialization -----------------------------------------------------
    def to_json(self) -> dict:
        """The placement as transform.json holds it; a correction is named by its file (beside transform.json), so a
        correction that has no file yet can't be written."""
        d = {"smoothing": self.smoothing, "gcps": [asdict(g) for g in self.gcps]}
        if self.correction is not None:
            if self.correction.file is None:
                raise ValueError("this placement's correction has no file to name in transform.json (only a "
                                 "correction loaded from its file has one)")
            d["correction"] = {"file": self.correction.file}
        return d

    @classmethod
    def from_json(cls, d: dict, folder: Path | None = None) -> "SheetTransform":
        """`folder` is where a correction file named in `d` lives (beside the placement's transform.json)."""
        correction = None
        if d.get("correction"):
            if folder is None:
                raise ValueError("this placement carries a correction file; pass the folder it is in")
            correction = Correction.load(Path(folder) / d["correction"]["file"])
        return cls([GCP(**g) for g in d["gcps"]], float(d["smoothing"]), correction)
