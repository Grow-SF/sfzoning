"""The similarity that places a page on today's map: page px -> world ft (EPSG:2227)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Similarity:
    """page px -> world ft: world = shift_ft + scale_ft_per_px * R(rotation_rad) @ (x, -y); shift_ft is the world
    position of page px (0, 0).  A placement (`to_world`, `to_page`)."""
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

    def as_dict(self) -> dict:
        return {"ft_per_px": self.scale_ft_per_px, "rotation_deg": float(np.degrees(self.rotation_rad)),
                "shift_ft": [float(v) for v in self.shift_ft]}
