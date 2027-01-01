"""Temperature scaling and reliability for the frame finder's chances.

The seeds' logits are averaged as chances (`combine`); a single temperature T divides every logit first.  T is
the one number fitted to held-out labels, by minimising the multiclass log-loss, a proper scoring rule (Gneiting &
Raftery 2007), as in temperature scaling (Guo et al. 2017).  The sheet is the unit of resampling for its interval
(Efron & Tibshirani 1993).  Pixels are drawn in proportion to their ink, since ink amounts are what the scores count.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from sfzmaps.frame.layout import combine

log = logging.getLogger(__name__)

N_CAL = 200_000    # computational: px per sheet; its sampling error is far below the spread between sheets
CAL_BOOT = 200     # computational: sheet resamples for the temperature interval
LOG_T_BOUNDS = (-3.0, 3.0)  # numerical search bounds on log T
EPS = 1e-6         # numerical clip for log-loss
CURVE_STEP = 0.02  # numerical: log T step of the per-sheet loss curves `temperature_interval` refits on
CURVE_REACH = 0.6  # numerical: ... and their reach either side of the fit (a resample beyond it is searched afresh)
_DRAW_CHUNK_ROWS = 256


def draw(lum, rng, n: int = N_CAL) -> np.ndarray:
    """The flat indices of n px drawn with replacement, probability proportional to 1 - lum (uniform on a page with
    no ink).  Draws in row chunks to avoid materialising full-page float64 weight & CDF arrays."""
    arr = np.asarray(lum, np.float32)
    if arr.ndim != 2 or arr.size <= 1 << 18:
        w = np.maximum(1.0 - np.asarray(arr, np.float64).ravel(), 0.0)
        total = float(w.sum())
        if total <= 0.0:
            return rng.integers(0, w.size, size=n)
        cdf = np.cumsum(w)
        cdf /= cdf[-1]
        return np.minimum(np.searchsorted(cdf, rng.random(n), side="right"), w.size - 1)
    h, w_cols = arr.shape
    bounds = list(range(0, h, _DRAW_CHUNK_ROWS))
    if bounds[-1] != h:
        bounds.append(h)
    chunk_sums = np.empty(len(bounds) - 1, dtype=np.float64)
    for k in range(len(chunk_sums)):
        r0, r1 = bounds[k], bounds[k + 1]
        chunk_sums[k] = float(np.maximum(1.0 - arr[r0:r1].astype(np.float64), 0.0).sum())
    total = float(chunk_sums.sum())
    if total <= 0.0:
        return rng.integers(0, arr.size, size=n)
    counts = rng.multinomial(n, chunk_sums / total)
    parts = []
    for k, cnt in enumerate(counts):
        cnt = int(cnt)
        if cnt <= 0:
            continue
        r0, r1 = bounds[k], bounds[k + 1]
        wc = np.maximum(1.0 - arr[r0:r1].astype(np.float64).ravel(), 0.0)
        cdf = np.cumsum(wc)
        cdf /= cdf[-1]
        local = np.minimum(np.searchsorted(cdf, rng.random(cnt), side="right"), wc.size - 1)
        parts.append(r0 * w_cols + local)
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)


def sample(zs: Sequence[np.ndarray], cls: np.ndarray, lum, rng, n: int = N_CAL) -> tuple[np.ndarray, np.ndarray]:
    """(z (seeds, 3, n) float32, y (n,) uint8): the px of `draw`, each seed's logits there and the class."""
    idx = draw(lum, rng, n)
    z = np.stack([np.asarray(a).reshape(a.shape[0], -1)[:, idx] for a in zs]).astype(np.float32)
    return z, np.asarray(cls).ravel()[idx].astype(np.uint8)


def _cal_device(samples, device: str = "cpu") -> str:
    if device == "mps" and torch.backends.mps.is_available():
        total = sum(int(y.size) for _, y in samples)
        if total >= 100_000:
            return "mps"
    return "cpu"


@torch.no_grad()
def _sheet_loss_t(z: torch.Tensor, y: torch.Tensor, temperature: float) -> float:
    p = torch.softmax(z / float(temperature), dim=1).mean(dim=0)
    py = p.gather(0, y[None])[0].clamp(min=EPS, max=1.0)
    neg_log = -torch.log(py)
    if z.device.type == "mps":
        # Two-level sum avoids float32 accumulation drift over 200k elements
        n = neg_log.numel()
        b = 256
        m = (n // b) * b
        s = float(neg_log[:m].view(-1, b).sum(dim=1).sum().item()) if m else 0.0
        if m < n:
            s += float(neg_log[m:].sum().item())
        return s
    return float(neg_log.sum(dtype=torch.float64).item())


def _loss(samples, temperature: float) -> float:
    total = count = 0
    for z, y in samples:
        p = np.clip(combine(list(z), temperature).astype(np.float64), EPS, 1.0)
        total += float(-np.log(np.take_along_axis(p, y[None].astype(np.int64), axis=0)).sum())
        count += y.size
    return total / count


def fit_temperature(samples: list[tuple[np.ndarray, np.ndarray]], device: str = "cpu") -> float:
    """The T minimising the pooled mean log-loss of combine(list(z), T) against y."""
    lo, hi = LOG_T_BOUNDS
    dev = _cal_device(samples, device)
    count = sum(int(y.size) for _, y in samples)
    total_bytes = sum(int(z.nbytes) for z, _ in samples)
    preload = dev == "cpu" or total_bytes <= 800_000_000
    dev_samples = ([(torch.from_numpy(np.ascontiguousarray(z, np.float32)).to(dev),
                     torch.from_numpy(np.ascontiguousarray(y, np.int64)).to(dev)) for z, y in samples]
                   if preload else None)
    try:
        def obj(t: float) -> float:
            temp = float(np.exp(t))
            tot = 0.0
            if dev_samples is not None:
                for zt, yt in dev_samples:
                    tot += _sheet_loss_t(zt, yt, temp)
            else:
                for z, y in samples:
                    zt = torch.from_numpy(np.ascontiguousarray(z, np.float32)).to(dev)
                    yt = torch.from_numpy(np.ascontiguousarray(y, np.int64)).to(dev)
                    tot += _sheet_loss_t(zt, yt, temp)
            return tot / count

        res = minimize_scalar(obj, bounds=(lo, hi), method="bounded")
    finally:
        del dev_samples
        if dev == "mps":
            torch.mps.empty_cache()
    if min(res.x - lo, hi - res.x) < 1e-3:
        log.warning("temperature fit hit a search bound (log T = %.3f)", res.x)
    return float(np.exp(res.x))


def _sheet_loss(z: np.ndarray, y: np.ndarray, temperature: float) -> float:
    p = np.clip(combine(list(z), temperature).astype(np.float64), EPS, 1.0)
    return float(-np.log(np.take_along_axis(p, y[None].astype(np.int64), axis=0)).sum())


def temperature_interval(samples, n: int = CAL_BOOT, seed: int = 0, centre: float | None = None,
                         device: str = "cpu") -> tuple[float, float]:
    """5th/95th percentiles of the temperature refitted on sheets resampled with replacement.

    Each sheet's summed log-loss is tabulated once on a grid of log T (`CURVE_STEP` apart, `CURVE_REACH` either side
    of log `centre`, the fit on every sheet; fitted here when not given), and a resample's refit is the minimum of its
    sheets' summed curves, refined by the parabola through the lowest grid point and its two neighbours.  That is the
    same minimum as a fresh search to well within the grid step, at one search's cost instead of `n`.  A resample
    whose minimum lies at the grid's end is refitted by `fit_temperature`."""
    if centre is None:
        centre = fit_temperature(samples, device=device)
    grid = np.log(centre) + np.arange(-CURVE_REACH, CURVE_REACH + CURVE_STEP / 2, CURVE_STEP)
    temps = [float(np.exp(t)) for t in grid]
    dev = _cal_device(samples, device)
    curves = np.empty((len(samples), len(temps)), dtype=np.float64)
    try:
        for idx_s, (z, y) in enumerate(samples):
            zt = torch.from_numpy(np.ascontiguousarray(z, np.float32)).to(dev)
            yt = torch.from_numpy(np.ascontiguousarray(y, np.int64)).to(dev)
            for idx_t, temp in enumerate(temps):
                curves[idx_s, idx_t] = _sheet_loss_t(zt, yt, temp)
            del zt, yt
    finally:
        if dev == "mps":
            torch.mps.empty_cache()
    counts = np.array([y.size for _, y in samples], np.float64)
    rng = np.random.default_rng(seed)
    ts = []
    for _ in range(n):
        pick = rng.integers(0, len(samples), len(samples))
        c = curves[pick].sum(axis=0) / counts[pick].sum()
        i = int(np.argmin(c))
        if i == 0 or i == len(grid) - 1:
            ts.append(fit_temperature([samples[k] for k in pick], device=device))
            continue
        den = c[i - 1] - 2 * c[i] + c[i + 1]
        shift = 0.5 * (c[i - 1] - c[i + 1]) / den if den > 0 else 0.0
        ts.append(float(np.exp(grid[i] + shift * CURVE_STEP)))
    lo, hi = np.percentile(ts, (5, 95))
    return float(lo), float(hi)


def reliability(samples, temperature: float, bins: int = 10) -> list[dict]:
    """One row per equal-width bin of the chance of deletion (outside + removed): lo, hi, mean_q, share_outside, n."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    cnt = np.zeros(bins, dtype=np.int64)
    sum_q = np.zeros(bins, dtype=np.float64)
    sum_gone = np.zeros(bins, dtype=np.float64)
    for z, y in samples:
        p = combine(list(z), temperature)
        q = p[1] + p[2]
        which = np.clip(np.digitize(q, edges[1:-1]), 0, bins - 1)
        cnt += np.bincount(which, minlength=bins)
        sum_q += np.bincount(which, weights=q.astype(np.float64), minlength=bins)
        sum_gone += np.bincount(which, weights=(y != 0).astype(np.float64), minlength=bins)
    rows = []
    for b in range(bins):
        n_b = int(cnt[b])
        rows.append({"lo": float(edges[b]), "hi": float(edges[b + 1]),
                     "mean_q": float(sum_q[b] / n_b) if n_b else float("nan"),
                     "share_outside": float(sum_gone[b] / n_b) if n_b else float("nan"), "n": n_b})
    return rows
