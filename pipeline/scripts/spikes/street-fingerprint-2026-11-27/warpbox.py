"""SPIKE (2026-11-27): one sheet's page warped into a north-up box of today's map, for pictures of a few hundred ft.

The stitched picture of a series draws every sheet at one ft per px and lets the darker px win where sheets overlap,
so it cannot show what ONE sheet prints at a spot that two sheets both drew.  This warps a single sheet's page (after
the frame cut) by one of the spike's placements (data/place/street-fingerprint/<kind>/<series>/<sheet>/
transform.json) into any box of today's map, every px through the exact warp (the box is small, so no coarse grid),
and gives the frame cut's kept area alongside, so a picture can tell paper the sheet printed from paper it never had.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402
from sfzmaps.place import inputs, measures  # noqa: E402
from sfzmaps.transform import SheetTransform  # noqa: E402


def world_grid(x0: float, y1: float, ft: float, W: int, H: int) -> np.ndarray:
    """(H*W, 2) world ft of the px centres of a north-up box W x H px of ft per px whose top-left corner is (x0, y1),
    row by row from the top."""
    X, Y = np.meshgrid(x0 + (np.arange(W) + 0.5) * ft, y1 - (np.arange(H) + 0.5) * ft)
    return np.c_[X.ravel(), Y.ravel()]


def placement(sid: str, kind: str) -> SheetTransform:
    """The sheet's placement in the result folder kind."""
    folder = sheetdata.OUT / kind / sid
    return SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder)


def own_ft_per_px(sid: str, kind: str) -> float:
    """The sheet's own ft per px under that placement (its median over the page)."""
    sc = sheetdata.scan(sid)
    return placement(sid, kind).median_scale_ft_per_px((sc["h"], sc["w"]))


def warp_box(sid: str, kind: str, world: np.ndarray, H: int, W: int,
             nearest: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The page at the world points (H*W, 2) ft (row by row, as world_grid gives them): grey (H, W) uint8 sampled
    bilinearly (with nearest, each point takes its scan px as scanned: for a magnifier finer than the scan), white off
    the page; kept (H, W) bool, the frame cut's kept area sampled nearest, False off the page."""
    series, sheet = sid.split("/")
    page = inputs.erased_page(series, sheet)
    kept = inputs.frame_cut(series, sheet)
    q = np.asarray(measures.Today(placement(sid, kind), page.shape[:2]).to_page(np.asarray(world, float)), float)
    q[~np.isfinite(q).all(1)] = -1e6               # no warp there: off the page
    mx = q[:, 0].reshape(H, W).astype(np.float32)
    my = q[:, 1].reshape(H, W).astype(np.float32)
    grey = cv2.remap(page, mx, my, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    k = cv2.remap(kept.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return grey, k.astype(bool)
