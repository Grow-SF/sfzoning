"""The learned chances: how often ink really is frame or box, given the network's reading of it.

On training sheets read by heads that did not train on them, the network under-reads deletion on ink (frame bars sit
on the blurry edge between patches, while blank paper just inside the frame reads similarly). So logistic curves
    c = sigmoid(i0 + i1 logit(q))
are fitted on those sheets, summed in `INK_BINS` equal bins of the reading, each bin at its weighted mean reading,
weighted by its ink, its target the share the label calls deleted:
- `ink`: P(frame or box | p1 + p2, ink) on the logit-upsampled chances (`apply`, for `blocks` and `outside_prob.npz`);
- `frame_ink`: P(outside the frame | p1, ink) on the bilinearly upsampled patch probability p1 (`frame_ink_rows`,
  `outside_chance`, for `sumrect` and `corners`).
Nothing here is set by hand: the curves are refitted whenever the labels change.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

EPS = 1e-4  # numerical: readings are clipped to [EPS, 1 - EPS] before the logit
INK_BINS = 100  # computational: weights are summed in this many equal bins of the reading
_CHUNK_ROWS = 512  # computational (memory only): rows processed at a time to bound peak RSS


@dataclass(frozen=True)
class Chances:
    """The fitted curves, each (intercept, coefficient of logit(reading)): `ink` (blocks) and `frame_ink` (frame
    boundary on ink)."""

    ink: tuple[float, float]
    frame_ink: tuple[float, float] = (0.0, 1.0)

    def to_json(self) -> dict:
        return {
            "ink": [float(v) for v in self.ink],
            "frame_ink": [float(v) for v in self.frame_ink],
        }

    @classmethod
    def from_json(cls, d: dict) -> Chances:
        return cls(
            ink=tuple(float(v) for v in d["ink"]),
            frame_ink=tuple(float(v) for v in d["frame_ink"]),
        )


def _logit(x):
    x = np.clip(np.asarray(x, np.float64), EPS, 1 - EPS)
    return np.log(x / (1 - x))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def outside_chance(q, coeffs: tuple[float, float]) -> np.ndarray:
    """Calibrated chance sigmoid(c0 + c1 logit(q)), float64."""
    return _sigmoid(coeffs[0] + coeffs[1] * _logit(q))


def _binned_rows(q: np.ndarray, weight: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(INK_BINS, 3) float64: per equal bin of `q`, total `weight`, weighted sum of `q`, and weighted `target`."""
    q = np.asarray(q, np.float64).ravel()
    w = np.asarray(weight, np.float64).ravel()
    b = np.clip((q * INK_BINS).astype(np.int64), 0, INK_BINS - 1)
    t = np.asarray(target, bool).ravel()
    return np.stack([np.bincount(b, weights=w, minlength=INK_BINS),
                     np.bincount(b, weights=w * q, minlength=INK_BINS),
                     np.bincount(b, weights=w * t, minlength=INK_BINS)], 1)


def ink_rows(p: np.ndarray, lum: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """(INK_BINS, 3) float64: per equal bin of the reading p1 + p2, its ink (1 - lum), the ink-weighted sum of the
    reading, and the ink the label `cls` calls frame or box (cls != 0)."""
    lum_a = np.asarray(lum, np.float32)
    cls_a = np.asarray(cls)
    h = lum_a.shape[0]
    acc = np.zeros((INK_BINS, 3), dtype=np.float64)
    for y0 in range(0, h, _CHUNK_ROWS):
        y1 = min(h, y0 + _CHUNK_ROWS)
        ink = (1.0 - lum_a[y0:y1]).astype(np.float64)
        q = np.asarray(p[1, y0:y1], np.float64) + np.asarray(p[2, y0:y1], np.float64)
        acc += _binned_rows(q, ink, cls_a[y0:y1] != 0)
    return acc


def frame_ink_rows(p1: np.ndarray, lum: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """(INK_BINS, 3) float64: per equal bin of the bilinearly-upsampled patch probability `p1` of class 1 (outside the
    frame), weighted by ink (1 - lum), target `cls == 1`."""
    lum_a = np.asarray(lum, np.float32)
    cls_a = np.asarray(cls)
    p1_a = np.asarray(p1)
    h = lum_a.shape[0]
    acc = np.zeros((INK_BINS, 3), dtype=np.float64)
    for y0 in range(0, h, _CHUNK_ROWS):
        y1 = min(h, y0 + _CHUNK_ROWS)
        ink = 1.0 - np.clip(lum_a[y0:y1].astype(np.float64), 0.0, 1.0)
        acc += _binned_rows(p1_a[y0:y1], ink, cls_a[y0:y1] == 1)
    return acc


def _fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted logistic regression with soft targets y in [0, 1]: the coefficients, from zeros by BFGS."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    w = np.asarray(w, np.float64) / np.sum(w)

    def nll(b):
        z = X @ b
        return float(np.sum(w * (np.logaddexp(0, z) - y * z)))

    return minimize(nll, np.zeros(X.shape[1]), method="BFGS").x


def _fit_rows(rows: np.ndarray, kind: str) -> tuple[float, float]:
    b = np.asarray(rows, np.float64).reshape(-1, 3)
    b = b[b[:, 0] > 0]
    if not len(b):
        raise ValueError(f"the learned chances need {kind} to fit on")
    bo = _fit_logistic(np.stack([np.ones(len(b)), _logit(b[:, 1] / b[:, 0])], 1), b[:, 2] / b[:, 0], b[:, 0])
    return tuple(float(v) for v in bo)


def fit(ink_rows: np.ndarray, frame_ink_rows: np.ndarray | None = None) -> Chances:
    """The curves (see the module) from every training sheet's binned rows, summed or stacked (bins are pooled by
    their weighted mean reading either way). ValueError when a required set of rows has no weight."""
    ink = _fit_rows(ink_rows, "ink")
    frame_ink = (0.0, 1.0) if frame_ink_rows is None else _fit_rows(frame_ink_rows, "frame ink")
    return Chances(ink=ink, frame_ink=frame_ink)


def apply(p: np.ndarray, chances: Chances, out: np.ndarray | None = None) -> np.ndarray:
    """The page's chances `p` (3, h, w) after the learned curve, float32 (3, h, w): the chance of deletion c is the
    curve's at every px; then p0 = 1 - c, and c is split between classes 1 and 2 as the network split p1 + p2 (class 1
    where p1 + p2 is ~0). Does not modify `p` unless `out is p`."""
    p = np.asarray(p)
    if out is None:
        out = np.empty(p.shape, dtype=np.float32)
    h = p.shape[1]
    for y0 in range(0, h, _CHUNK_ROWS):
        y1 = min(h, y0 + _CHUNK_ROWS)
        p1 = np.asarray(p[1, y0:y1], np.float64)
        p2 = np.asarray(p[2, y0:y1], np.float64)
        q = p1 + p2
        c = outside_chance(q, chances.ink)
        share2 = np.where(q > 1e-6, p2 / np.maximum(q, 1e-6), 0.0)
        out[0, y0:y1] = (1.0 - c).astype(np.float32)
        out[1, y0:y1] = (c * (1.0 - share2)).astype(np.float32)
        out[2, y0:y1] = (c * share2).astype(np.float32)
    return out
