"""Reading a page with the finder: the network's two chances (street, block edge) at every px.

`read_page` reads a page TILE px square at a time, each square seen with CONTEXT px of page round it (the network's
whole reach, model.REACH, rounded up to model.MULTIPLE) and the page's end padded with paper to model.MULTIPLE, as one
pass over the whole page pads it: the squares' corners and the context are multiples of model.MULTIPLE, so the
poolings fall on the whole page's grid and every px gets the numbers one pass over the whole page gives it (as
the 1921 hatching reader's trainer, `solver.hatchnet.train` on branch `hatch-experiments-archive`, reads a sheet).
A whole sheet is read so by `find.wholesheet` (`sfzmaps find read`).

The network's answer at a px depends on where its MULTIPLE px grid falls (it pools four times by 2 x 2): a window read
with its corner off the page's grid gives other numbers at the same px (measured on a trained run: up to 0.4 in
chance).  So every read in this code is made on the page's grid: a part of a page (a hand crop, `find.counts`) is
read through `window`, the box grown by at least model.REACH px with its corner on the page's grid, and its px get
exactly the numbers the whole sheet's read gives them.

A read is stored as uint8 levels round(255 p) (`save`, `load`; `stored` gives the same levels in memory), so every
reading downstream (`find.areas`, `find.counts`) sees only the 256 levels a stored read can tell apart.  A read stored
before the finder dropped its zoning-border answer (2026-11-23) holds a third key, which `load` does not read.

Reads nothing itself; `save` writes the path its caller gives (data/find/runs/<run>/reads/...)."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from sfzmaps.find import model
from sfzmaps.find.store import save_npz

TILE = 2048                 # engineering setting: the side of the square read at once, px (memory only)
CONTEXT = math.ceil(model.REACH / model.MULTIPLE) * model.MULTIPLE     # px of page seen round each square (128)
LEVELS = 255                # a stored chance is round(LEVELS p) / LEVELS


def fuse_net(net: model.FindNet) -> model.FindNet:
    """Return an eval copy of `net` with each Conv2d+BatchNorm2d pair folded into Conv2d (idempotent)."""
    if not isinstance(net, model.FindNet) or getattr(net, "_sfzmaps_fused", False):
        return net
    fused = copy.deepcopy(net).eval()
    for block_list in (fused.down, fused.up):
        for seq in block_list:
            for ci, bi in ((0, 1), (3, 4)):
                if isinstance(seq[ci], nn.Conv2d) and isinstance(seq[bi], nn.BatchNorm2d):
                    seq[ci] = nn.utils.fusion.fuse_conv_bn_eval(seq[ci], seq[bi])
                    seq[bi] = nn.Identity()
    fused._sfzmaps_fused = True
    return fused


@torch.no_grad()
def _read_tiles(
    net: model.FindNet,
    lum: np.ndarray,
    keep: np.ndarray,
    device,
    tile: int,
    *,
    levels_out: bool,
) -> np.ndarray:
    if tile % model.MULTIPLE or tile <= 0:
        raise ValueError(f"the tile must be a positive multiple of {model.MULTIPLE}, not {tile}")
    lum = np.asarray(lum, np.float32)
    keep = np.asarray(keep, bool)
    if keep.shape != lum.shape:
        raise ValueError(f"keep is {keep.shape}, the page {lum.shape}")
    net = fuse_net(net).to(device).eval()
    h, w = lum.shape
    out = np.zeros((len(model.ANSWERS), h, w), np.uint8 if levels_out else np.float32)
    for y in range(0, h, tile):
        th = min(tile, h - y)
        for x in range(0, w, tile):
            tw = min(tile, w - x)
            if not keep[y:y + th, x:x + tw].any():
                continue
            y0, x0 = max(y - CONTEXT, 0), max(x - CONTEXT, 0)
            y1, x1 = min(y + tile + CONTEXT, h), min(x + tile + CONTEXT, w)
            rh, rw = y1 - y0, x1 - x0
            ph, pw = rh + (-rh % model.MULTIPLE), rw + (-rw % model.MULTIPLE)
            if ph == rh and pw == rw:
                win = np.ascontiguousarray(lum[y0:y1, x0:x1])
            else:
                win = np.ones((ph, pw), np.float32)                    # paper
                win[:rh, :rw] = lum[y0:y1, x0:x1]
            p = torch.sigmoid(net(torch.from_numpy(win)[None, None].to(device)))[0]
            crop = p[:, y - y0:y - y0 + th, x - x0:x - x0 + tw]
            if levels_out:
                crop = torch.round(torch.clamp(crop, 0.0, 1.0) * LEVELS).to(torch.uint8)
            out[:, y:y + th, x:x + tw] = crop.cpu().numpy()
    out[:, ~keep] = 0
    return out


@torch.no_grad()
def read_page(net: model.FindNet, lum: np.ndarray, keep: np.ndarray, device, tile: int = TILE) -> np.ndarray:
    """Float32 (2, h, w): the chance of each answer (model.ANSWERS order) at every px of the page `lum` (1 paper, 0 ink,
    as stored), 0 off `keep` (the frame cut's map area; the scan is shown there all the same).  Runs an eval fused copy
    of `net` on `device` (leaving an unfused caller `net` untouched).  ValueError for a `tile` that is not a multiple
    of model.MULTIPLE."""
    return _read_tiles(net, lum, keep, device, tile, levels_out=False)


@torch.no_grad()
def read_page_levels(net: model.FindNet, lum: np.ndarray, keep: np.ndarray, device, tile: int = TILE) -> np.ndarray:
    """Uint8 (2, h, w): `levels(read_page(...))` quantized directly on `device` before host transfer (4x smaller D2H
    and host buffer, zero outside `keep`)."""
    return _read_tiles(net, lum, keep, device, tile, levels_out=True)


def window(box: tuple[int, int, int, int], shape: tuple[int, int]) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    """The page slices of the window a box (x0, y0, w, h) is read through on a page of `shape`, and the box's own slices
    within it: the box grown by model.REACH px on every side where the page allows, its top-left corner then moved
    up and left onto the page's MULTIPLE px grid, so that every px of the box gets the numbers the whole page's read
    gives it (see the module)."""
    x0, y0, w, h = box
    gx0 = max(0, x0 - model.REACH) // model.MULTIPLE * model.MULTIPLE
    gy0 = max(0, y0 - model.REACH) // model.MULTIPLE * model.MULTIPLE
    gx1, gy1 = min(shape[1], x0 + w + model.REACH), min(shape[0], y0 + h + model.REACH)
    return ((slice(gy0, gy1), slice(gx0, gx1)),
            (slice(y0 - gy0, y0 - gy0 + h), slice(x0 - gx0, x0 - gx0 + w)))


def levels(chances: np.ndarray) -> np.ndarray:
    """Uint8: round(255 p) of each chance."""
    return np.rint(np.clip(np.asarray(chances, np.float32), 0, 1) * LEVELS).astype(np.uint8)


def stored(chances: np.ndarray) -> np.ndarray:
    """Float32: the chances as a stored read gives them back (`levels` / 255)."""
    return levels(chances).astype(np.float32) / LEVELS


def save_levels(path: Path, lv: np.ndarray) -> Path:
    """Write pre-quantized uint8 levels `(2, h, w)` to compressed `.npz` at `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_npz(path, **{name: lv[i] for i, name in enumerate(model.ANSWERS)})
    return path


def save(path: Path, chances: np.ndarray) -> Path:
    """The read (2, h, w) at `path` (a compressed .npz, its folders made), as `levels` under the keys street and
    edge."""
    return save_levels(path, levels(chances))


def load(path: Path) -> np.ndarray:
    """Float32 (2, h, w): a read `save` stored, each level / 255 (the keys street and edge; any other key is not
    read)."""
    with np.load(path) as z:
        return np.stack([z[name] for name in model.ANSWERS]).astype(np.float32) / LEVELS
