"""Lightweight handle to a sheet's `data/work/<series>/<sheet>/` files for `sheetwarp.apply`."""
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from sfzmaps import config
from sfzmaps.transform import SheetTransform


@dataclass
class Sheet:
    series: str
    name: str

    @property
    def folder(self) -> Path:
        return config.WORK_DIR / self.series / self.name

    @cached_property
    def transform(self) -> SheetTransform:
        return SheetTransform.from_json(json.loads((self.folder / "transform.json").read_text()))

    @cached_property
    def page(self) -> np.ndarray:
        return cv2.imread(str(self.folder / "page.png"), cv2.IMREAD_GRAYSCALE)
