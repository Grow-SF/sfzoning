"""The learned chances: how often ink really is frame or box, given the network's reading of it.

On training sheets read by heads that did not train on them, the network under-reads deletion on ink. So the chance
of deletion the blocks' cost and the arc readings run on is learned from those sheets: a logistic fit
    c = sigmoid(i0 + i1 logit(q)),  q = p1 + p2 the network's reading,
on the ink summed in `INK_BINS` equal bins of the reading, each bin at its ink-weighted mean reading, weighted by its
ink, its target the share of its ink the label calls frame or box. `fit` makes it from every training sheet's rows
(`ink_rows`); `apply` puts it on a page's chances. The split between "outside" and "removed block" within the chance
of deletion stays as the network gave it. Nothing here is set by hand: the fit is refitted whenever the labels change.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

EPS = 1e-4  # numerical: readings are clipped to [EPS, 1 - EPS] before the logit
INK_BINS = 100  # computational: ink is summed in this many equal bins of the reading


@dataclass(frozen=True)
class Chances:
    """The fitted curve: `ink` (intercept, coefficient of logit(reading))."""

    ink: tuple[float, float]

    def to_json(self) -> dict:
        return {"ink": [float(v) for v in self.ink]}

    @classmethod
    def from_json(cls, d: dict) -> Chances:
        return cls(ink=tuple(float(v) for v in d["ink"]))


def _logit(x):
    x = np.clip(np.asarray(x, np.float64), EPS, 1 - EPS)
    return np.log(x / (1 - x))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def ink_rows(p: np.ndarray, lum: np.ndarray, cls: np.ndarray) -> np.ndarray:
    """(INK_BINS, 3) float64: per equal bin of the reading p1 + p2, its ink (1 - lum), the ink-weighted sum of the
    reading, and the ink the label `cls` calls frame or box (cls != 0)."""
    ink = (1.0 - np.asarray(lum, np.float32)).astype(np.float64).ravel()
    q = (np.asarray(p[1], np.float64) + np.asarray(p[2], np.float64)).ravel()
    b = np.clip((q * INK_BINS).astype(np.int64), 0, INK_BINS - 1)
    really = np.asarray(cls).ravel() != 0
    return np.stack([np.bincount(b, weights=ink, minlength=INK_BINS),
                     np.bincount(b, weights=ink * q, minlength=INK_BINS),
                     np.bincount(b, weights=ink * really, minlength=INK_BINS)], 1)


def _fit_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted logistic regression with soft targets y in [0, 1]: the coefficients, from zeros by BFGS."""
    X, y = np.asarray(X, np.float64), np.asarray(y, np.float64)
    w = np.asarray(w, np.float64) / np.sum(w)

    def nll(b):
        z = X @ b
        return float(np.sum(w * (np.logaddexp(0, z) - y * z)))

    return minimize(nll, np.zeros(X.shape[1]), method="BFGS").x


def fit(ink_rows: np.ndarray) -> Chances:
    """The curve (see the module) from every training sheet's `ink_rows`, summed or stacked (bins are pooled by their
    ink-weighted mean reading either way). ValueError with no ink."""
    b = np.asarray(ink_rows, np.float64).reshape(-1, 3)
    b = b[b[:, 0] > 0]
    if not len(b):
        raise ValueError("the learned chances need ink to fit on")
    bo = _fit_logistic(np.stack([np.ones(len(b)), _logit(b[:, 1] / b[:, 0])], 1), b[:, 2] / b[:, 0], b[:, 0])
    return Chances(ink=tuple(float(v) for v in bo))


def apply(p: np.ndarray, chances: Chances) -> np.ndarray:
    """The page's chances `p` (3, h, w) after the learned curve, float32 (3, h, w): the chance of deletion c is the
    curve's at every px; then p0 = 1 - c, and c is split between classes 1 and 2 as the network split p1 + p2 (class 1
    where p1 + p2 is ~0). Does not modify `p`."""
    p = np.asarray(p)
    q = np.asarray(p[1], np.float64) + np.asarray(p[2], np.float64)
    i0, i1 = chances.ink
    c = _sigmoid(i0 + i1 * _logit(q))
    share2 = np.where(q > 1e-6, np.asarray(p[2], np.float64) / np.maximum(q, 1e-6), 0.0)
    return np.stack([1.0 - c, c * (1.0 - share2), c * share2]).astype(np.float32)
