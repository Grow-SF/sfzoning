"""SPIKE (2026-11-26): small geometry shared by the street-crossing placement."""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def similarity(P: np.ndarray, W: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float, np.ndarray]:
    """Least-squares s, theta, t with W ~ s R(theta) P + t (no reflection), points weighted by w."""
    w = np.ones(len(P)) if w is None else np.asarray(w, float)
    w = w / w.sum()
    mp, mw = (P * w[:, None]).sum(0), (W * w[:, None]).sum(0)
    p, q = P - mp, W - mw
    a = (w * (p * q).sum(1)).sum()
    b = (w * (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])).sum()
    th = math.atan2(b, a)
    s = math.hypot(a, b) / (w * (p * p).sum(1)).sum()
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return s, th, mw - s * (R @ mp)


def apply(s: float, th: float, t: np.ndarray, P: np.ndarray) -> np.ndarray:
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return s * (np.asarray(P, float) @ R.T) + t


def angle_diff(a, b):
    """|a - b| wrapped to [0, pi]."""
    return np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b)))))


def pair_arms(a: np.ndarray, b: np.ndarray) -> list[tuple[int, int, float]]:
    """One-to-one pairs of arm directions a, b with the smallest total angle (Hungarian): (i, j, |difference|)."""
    if len(a) == 0 or len(b) == 0:
        return []
    cost = angle_diff(np.asarray(a)[:, None], np.asarray(b)[None, :])
    r, c = linear_sum_assignment(cost)
    return [(int(i), int(j), float(cost[i, j])) for i, j in zip(r, c)]
