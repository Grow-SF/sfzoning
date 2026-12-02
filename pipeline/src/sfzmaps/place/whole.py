"""The stitched series as one page (the whole), the check that its warp fits in the machine's memory, and the one
run of the existing sheet warp on it with the thin-line stopping rule (design §§10, 14).

* `FrameGrid`: the whole's grid, north up; `base()` is the frame px -> frame ft similarity (frame ft = world ft, the
  stitch's pin), px (x, row) -> (x0 + ft x, y1 - ft row).  `frame_ft`: its ft per px, the sheets' median stiff ft per
  px (computed: the design's "frame resolution", §13 group 5, a computed choice); `frame_grid`: the grid over the
  union of the sheets' stitched footprints (kept paper).
* `mosaic` warps each sheet over its own footprint's box only (`warp_box`) and merges them by the owner's ink rule
  (11-12), dark on any sheet counts: 1 - prod(1 - darkness), darkness (255 - grey) / 255 on a sheet's kept paper and 0
  off it; no number; the kept paper is the union.  Each sheet is carried by its
  `stitched.Stitched` (the bend sampled every `GRID_SPACING` page px, as the approved whole was made).
* `StitchedWhole`: `finefit.PlacedSheet` with only `page` and `keep` replaced (name `NAME`).
* `memory_need` / `check_memory`: what the warp holds at once, read from the code, against the machine's memory
  (`machine_bytes`, macOS `hw.memsize`: memory is unified, so the GPU's share is part of it).  Measured on the whole
  page, before anything of the whole's size is allocated: the crop the warp fits is known only inside
  `targets.fit_targets` and is never larger.  A whole that cannot fit is refused (`WholeTooBig`): pieces are not built.
* `fit_whole`: the grid, the memory check, the mosaic, the warp's inputs in the order the approved run made them
  (block sides, targets, `finefit.fine_inputs`, block-line weights, the thin-line width w), then in one exclusive GPU
  turn a probe of what one blur holds and `probabilistic_correction` with `ThinLineFloor(w)`.
"""
import logging
import math
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from functools import cached_property

import cv2
import numpy as np

from sfzmaps.place import finefit
from sfzmaps.place import inputs as place_inputs
from sfzmaps.place.similarity import Similarity
from sfzmaps.sheetwarp import probabilistic, targets
from sfzmaps.transform import Correction

log = logging.getLogger(__name__)

NAME = "stitched-whole"
GB = 2 ** 30                           # engineering: bytes in a gibibyte, for the memory messages only

# What the warp holds at once, read from the code (engineering: it decides only whether the fit is refused).
DIRECTIONS = len(targets.DIRECTIONS)   # engineering: the warp's direction maps (18)
WEIGHT_BYTES = 2                       # engineering: block_line_weights' float16, kept on the CPU and uploaded once to
                                       # the device
BLUR_COPIES, FLOAT_BYTES = 5, 4        # engineering: device.blur's _blur_by_convolution: five float32 copies held
                                       # at once (the float copy, two padded index_selects, two convolutions); it
                                       # decides whether a series is refused (WholeTooBig)
MAP_BYTES = 1                          # engineering: targets.direction_maps: the distance maps, uint8
PAGE_BYTES, KEEP_BYTES = 1, 1          # engineering: the whole's page (uint8) and kept paper (bool)
MERGE_BYTES = 8                        # engineering: mosaic's merge buffer (float64)


@dataclass
class FrameGrid:
    x0: float
    y1: float
    ft: float
    W: int
    H: int

    def base(self) -> Similarity:
        """frame px (x, row) -> frame ft (= world ft)"""
        return Similarity(float(self.ft), 0.0, np.array([self.x0, self.y1], float))

    def as_dict(self) -> dict:
        return {"x0": float(self.x0), "y1": float(self.y1), "ft": float(self.ft), "W": int(self.W), "H": int(self.H)}


def frame_ft(sheets: dict) -> float:
    """the whole's ft per px: the sheets' median stiff ft per px (computed)"""
    return float(np.median([s.stiff.scale_ft_per_px for s in sheets.values()]))


def frame_grid(placed: dict, sheets: dict, ft: float) -> FrameGrid:
    """the grid over the union of the sheets' stitched footprints (kept paper), px (0, 0) at its top-left corner"""
    b = np.array([sheets[k].foot(placed[k].to_world).bounds for k in placed])
    X0, Y0, X1, Y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    return FrameGrid(float(X0), float(Y1), float(ft), int(math.ceil((X1 - X0) / ft)) + 1,
                     int(math.ceil((Y1 - Y0) / ft)) + 1)


def _light(grey: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """1 - darkness: 1 - (255 - grey) / 255 on kept paper, 1 off it (float64)"""
    return 1.0 - (255.0 - grey.astype(np.float64)) / 255.0 * kept


def _box_px(foot, grid: FrameGrid) -> tuple[int, int, int, int]:
    """the frame px box (c0, r0, c1, r1), end exclusive, holding a footprint's bounds"""
    bx0, by0, bx1, by1 = foot.bounds
    c0 = max(0, int(math.floor((bx0 - grid.x0) / grid.ft)))
    c1 = min(grid.W, int(math.ceil((bx1 - grid.x0) / grid.ft)) + 1)
    r0 = max(0, int(math.floor((grid.y1 - by1) / grid.ft)))
    r1 = min(grid.H, int(math.ceil((grid.y1 - by0) / grid.ft)) + 1)
    return c0, r0, c1, r1


def px_world(grid: FrameGrid, c0: int, r0: int, c1: int, r1: int) -> np.ndarray:
    """(n, 2) world ft of the frame px (c, r) of a box, row by row from the top (cv2's px centres)"""
    cc, rr = np.meshgrid(np.arange(c0, c1, dtype=float), np.arange(r0, r1, dtype=float))
    return grid.base().to_world(np.c_[cc.ravel(), rr.ravel()])


def warp_box(p, sid: str, world: np.ndarray, H: int, W: int) -> tuple[np.ndarray, np.ndarray]:
    """the sheet `sid` (its erased page and frame cut) resampled at `world` (H x W points, row by row) through the
    placement p (`to_page`): grey (H, W) uint8, bilinear, white off the page, and the kept paper (H, W) bool"""
    series, sheet = sid.split("/")
    page = place_inputs.erased_page(series, sheet)
    kept = place_inputs.frame_cut(series, sheet)
    q = np.asarray(p.to_page(np.asarray(world, float)), float)
    q[~np.isfinite(q).all(1)] = -1e6
    mx = q[:, 0].reshape(H, W).astype(np.float32)
    my = q[:, 1].reshape(H, W).astype(np.float32)
    grey = cv2.remap(page, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    k = cv2.remap(kept.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return grey, k.astype(bool)


def mosaic(placed: dict, grid: FrameGrid, sheets: dict) -> tuple[np.ndarray, np.ndarray]:
    """every sheet's erased page in the frame by its stitch (`warp_box` over its footprint's box only), merged by the
    owner's rule in `placed`'s order; the kept paper is the union.  -> (grey uint8 (H, W), keep bool (H, W))"""
    light = np.ones((grid.H, grid.W))
    keep = np.zeros((grid.H, grid.W), bool)
    for sid, st in placed.items():
        c0, r0, c1, r1 = _box_px(sheets[sid].foot(st.to_world), grid)
        grey, kept = warp_box(st, sid, px_world(grid, c0, r0, c1, r1), r1 - r0, c1 - c0)
        light[r0:r1, c0:c1] *= _light(grey, kept)
        keep[r0:r1, c0:c1] |= kept
    return np.round(255.0 * light).astype(np.uint8), keep


class StitchedWhole(finefit.PlacedSheet):
    """the merged page as a sheet for the warp: only `page` and `keep` differ from PlacedSheet"""

    def __init__(self, series: str, page: np.ndarray, keep: np.ndarray, base: Similarity):
        super().__init__(series, NAME, base)
        self._page, self._keep = page, keep

    @cached_property
    def page(self) -> np.ndarray:
        return self._page

    @cached_property
    def keep(self) -> np.ndarray:
        return self._keep


# ------------------------------------------------------------------------------------------------------ memory
class WholeTooBig(ValueError):
    """the stitched whole's warp needs more memory than the machine has"""


def memory_need(H: int, W: int) -> dict:
    """bytes held at once by the warp of an H x W px whole (see the constants): on the device, the blur's float16
    weights and its five float32 copies, 18 H W (2 + 5 x 4); on the host, the CPU weights and the distance maps,
    18 H W (2 + 1), and the page, the kept paper and the merge buffer, H W (1 + 1 + 8); and their total"""
    px = int(H) * int(W)
    device = DIRECTIONS * px * (WEIGHT_BYTES + BLUR_COPIES * FLOAT_BYTES)
    host = DIRECTIONS * px * (WEIGHT_BYTES + MAP_BYTES) + px * (PAGE_BYTES + KEEP_BYTES + MERGE_BYTES)
    return {"device": device, "host": host, "total": device + host}


def machine_bytes() -> int:
    """the machine's memory: macOS's `hw.memsize` (elsewhere the physical pages times the page size)"""
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout
        return int(out.strip())
    return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))


def check_memory(series: str, grid: FrameGrid, need: dict, machine: int) -> None:
    """refuse (WholeTooBig) a whole whose warp holds more than `machine` bytes at once"""
    if need["total"] > machine:
        raise WholeTooBig(
            f"warp-{series}: the stitched whole is {grid.H} x {grid.W} px at {grid.ft:.3f} ft/px; the warp holds about "
            f"{need['total'] / GB:.1f} GB at once; this machine has {machine / GB:.1f} GB. A series this large needs "
            f"the warp in overlapping pieces, which is not built yet "
            f"(docs/superpowers/specs/2026-11-28-stitch-warp-in-pipeline-design.md, §10).")


# --------------------------------------------------------------------------------------------------- the warp
@dataclass
class WholeFit:
    """the whole (its grid, page and kept paper) and the warp's correction of it (frame px), with what the fit used
    and did: `info`, the record a stage may save (the same inputs give the same values), and `for_the_log`, what
    this machine and this run's allocator held (the probe's device bytes, the machine's memory), which differ between
    runs and machines: logged, never saved."""
    grid: FrameGrid
    page: np.ndarray
    keep: np.ndarray
    correction: Correction
    info: dict
    for_the_log: dict


def _probe(weights: np.ndarray, street_px: float, device) -> dict:
    """one blur at half a street of the weights on the device, and what the device then holds"""
    import torch

    from sfzmaps.sheetwarp.device import blur, release_device_memory
    on = torch.from_numpy(np.ascontiguousarray(weights)).to(device)
    maps = blur(on, street_px / 2, device)
    out = {"device": device.type, "blur_px": float(street_px / 2)}
    if device.type == "mps":
        torch.mps.synchronize()
        out["driver_allocated_bytes"] = int(torch.mps.driver_allocated_memory())
        out["current_allocated_bytes"] = int(torch.mps.current_allocated_memory())
    del maps, on
    release_device_memory(device)
    log.info("probe: one blur of %.2f px on %s; the device holds %.1f GB (driver), %.1f GB (tensors)", out["blur_px"],
             out["device"], out.get("driver_allocated_bytes", 0) / GB, out.get("current_allocated_bytes", 0) / GB)
    return out


def whole_grid(placed: dict, sheets: dict, ft: float | None = None) -> FrameGrid:
    """the whole's grid: `frame_grid` at `ft` ft per px, or with None at `frame_ft(sheets)` (see `fit_whole`)"""
    return frame_grid(placed, sheets, frame_ft(sheets) if ft is None else float(ft))


def fit_whole(series: str, placed: dict, sheets: dict, stretch_spread: float, ft: float | None = None) -> WholeFit:
    """The series' stitched sheets (`placed`: sid -> `stitched.Stitched`; `sheets`: sid -> `pairs.SheetIn`) as one
    whole, warped once by the existing warp with the thin-line stopping rule (see the module).  Refuses a whole that
    cannot fit in memory before anything of its size is allocated (WholeTooBig), and a correction that is not finite
    (NothingToFit).  `stretch_spread` is the stretch the correction is held to (`finefit.fine_inputs`).  The probe
    and the machine's memory go to the log and `WholeFit.for_the_log`, never into `info`.
    `ft`: the whole's ft per px (`whole_grid`).  None, the default, is the whole's own resolution (`frame_ft`).
    Stage `warp-<S>` passes the resolution of `place.switch.WHOLE_FT_SERIES`'s whole (`place.stage.
    whole_resolution`) for every other switched series, and None for that series itself (decision of 2026-12-01:
    1929's whole was refused for memory at its own)."""
    from sfzmaps import gpu
    from sfzmaps.sheetwarp.device import fit_device

    grid = whole_grid(placed, sheets, ft)
    need = memory_need(grid.H, grid.W)
    machine = machine_bytes()
    check_memory(series, grid, need, machine)
    page, keep = mosaic(placed, grid, sheets)
    s = StitchedWhole(series, page, keep, grid.base())
    sides = targets.block_side_points(s)
    aim = targets.fit_targets(s)
    fi = finefit.fine_inputs(s, sides, aim, stretch_spread)
    weights = probabilistic.block_line_weights(s, aim)
    # w: the thin group's mean width, from the stroke-width fit block_line_weights makes (the same call, the same
    # widths: the crop's ink centres)
    _, thin_width, _, _ = probabilistic.stroke_width_groups(2.0 * aim.ink_centres.half_width)
    schedule = probabilistic.ThinLineFloor(float(thin_width))
    device = fit_device()
    with gpu.gpu_turn(True, device):
        probe = _probe(weights, fi.street_px, device)
        corr = probabilistic.probabilistic_correction(fi, aim, weights, schedule=schedule)
    if not (np.isfinite(corr.grid).all() and np.isfinite(corr.origin).all()):
        raise targets.NothingToFit(f"{series}: the stitched whole's correction has values that aren't finite")
    B, h, w = aim.maps.shape
    info = {"stages": [asdict(r) for r in schedule.stages],
            "settled": all(r.steps < probabilistic.ITERS for r in schedule.stages),
            "floor_px": float(schedule.floor_px), "thin_width_px": float(thin_width),
            "street_px": float(fi.street_px), "street_ft": float(fi.street_px * grid.ft), "points": int(len(fi.P)),
            "crop_origin": [int(v) for v in aim.origin], "crop_hw": [int(h), int(w)],
            "memory_need": need, "device": device.type}
    return WholeFit(grid, page, keep, corr, info, {"machine_bytes": int(machine), "probe": probe})
