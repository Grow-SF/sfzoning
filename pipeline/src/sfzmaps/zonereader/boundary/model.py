"""4-channel era-invariant 2D zoning-wall U-Net (`WallMapNet`) and length-invariant crossing loss.

Input `(N, 4, H, W)` at fixed `3.0 ft/px`:
  `[x_raw (norm ink), x_zbd (InkNet border), x_blk (InkNet block), x_txt (InkNet text)]` in `[0, 1]`.
Output `(N, 1, H, W)`: clean unbroken 2D zoning-wall logit per pixel (with a learnable residual shortcut
from `InkNet zbd` so training starts at `InkNet`'s ~95.5% recall and learns to erase false positives
and bridge text crossings cleanly across 1960-2000 scans).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WALL_FT_PER_PX = 3.0
LEVELS = 5
MULTIPLE = 2 ** (LEVELS - 1)   # 16
WIDTH = 16
CONTEXT = 128                  # 128 px at 3 ft/px = 384 ft tile halo
TILE = 1024


def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class _ResBlock(nn.Module):
    """GroupNorm + SiLU residual block (immune to BatchNorm crop-vs-sheet stat drift)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(_gn_groups(c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_gn_groups(c_out), c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1, bias=False) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)), inplace=True)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class WallMapNet(nn.Module):
    """5-level stride-16 GroupNorm U-Net over `[x_raw, x_zbd, x_blk, x_txt]` -> 2D `wall_logit`."""

    def __init__(self, in_channels: int = 4, width: int = WIDTH):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        ch = [width * min(2 ** i, 8) for i in range(LEVELS)]
        self.down = nn.ModuleList(
            [_ResBlock(in_channels, ch[0])] + [_ResBlock(ch[i], ch[i + 1]) for i in range(LEVELS - 1)]
        )
        self.up = nn.ModuleList(
            [_ResBlock(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(LEVELS - 1))]
        )
        self.head = nn.Conv2d(ch[0], 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.zbd_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        h = x
        for i, d in enumerate(self.down):
            h = d(h if i == 0 else F.max_pool2d(h, 2))
            skips.append(h)
        h = skips.pop()
        for u in self.up:
            s = skips.pop()
            h = u(torch.cat([F.interpolate(h, size=s.shape[-2:], mode="nearest"), s], dim=1))
        out = self.head(h)
        if self.in_channels >= 2:
            zbd = x[:, 1:2].clamp(0.02, 0.98)
            zbd_logit = torch.log(zbd / (1.0 - zbd))
            out = out + self.zbd_scale * zbd_logit
        return out


def crossing_logits(
    logits: torch.Tensor,
    b_idx: torch.Tensor,
    ys: torch.Tensor,
    xs: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    """Length-invariant crossing logit `0.5 * max(z) + 0.5 * top3_mean(z)` along each padded segment.

    Completely invariant to segment length (so 80-px wide streets suffer zero negative length bias) while
    rewarding solid ~3-px thick continuous walls instead of brittle 1-px spikes.
    """
    z = logits[b_idx[:, None], 0, ys, xs]                       # (N, L)
    z_masked = torch.where(valid, z, torch.full_like(z, -1e4))
    k = min(3, z.shape[1])
    top_k = torch.topk(z_masked, k=k, dim=1).values             # (N, k)
    n_val = valid.sum(dim=1).clamp(min=1, max=k)                # (N,)
    k_mask = (torch.arange(k, device=z.device)[None, :] < n_val[:, None]).to(z.dtype)
    top_mean = (top_k * k_mask).sum(dim=1) / n_val.to(z.dtype)
    return 0.5 * top_k[:, 0] + 0.5 * top_mean


def pack_sheet_4ch(
    ink_u8: np.ndarray,
    layers_u8: np.ndarray,
    ft_per_px: float,
) -> tuple[np.ndarray, float]:
    """Resample `(ink_u8, layers_u8=[txt, zbd, blk])` to fixed `WALL_FT_PER_PX = 3.0 ft/px` -> `(4, H3, W3)` uint8."""
    h0, w0 = ink_u8.shape
    scale = float(ft_per_px) / WALL_FT_PER_PX
    ch_src = [ink_u8, layers_u8[:, :, 1], layers_u8[:, :, 2], layers_u8[:, :, 0]]  # [raw, zbd, blk, txt]
    if abs(scale - 1.0) > 0.04:
        w3 = max(16, int(round(w0 * scale)))
        h3 = max(16, int(round(h0 * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        ch_out = [cv2.resize(c, (w3, h3), interpolation=interp) for c in ch_src]
        return np.stack(ch_out, axis=0), scale
    return np.stack(ch_src, axis=0), 1.0


@torch.no_grad()
def read_page_multi(
    nets: list[WallMapNet],
    ink_u8: np.ndarray,
    layers_u8: np.ndarray,
    keep: np.ndarray,
    ft_per_px: float,
    device: torch.device | str,
    tile: int = TILE,
) -> list[np.ndarray]:
    """Tiled inference at fixed `3.0 ft/px` across multiple `WallMapNet` checkpoints in a single sweep
    (packing `arr4` and transferring each input tile to `device` once), returning float32 `(H, W)` maps
    at native sheet shape."""
    if tile % MULTIPLE or tile <= 0:
        raise ValueError(f"tile must be a positive multiple of {MULTIPLE}, not {tile}")
    h0, w0 = ink_u8.shape
    keep = np.asarray(keep, bool)
    if layers_u8.shape[:2] != (h0, w0) or keep.shape != (h0, w0):
        raise ValueError(f"channel shapes must match: ink={ink_u8.shape}, layers={layers_u8.shape}, keep={keep.shape}")
    if not nets:
        return []
    arr4, _ = pack_sheet_4ch(ink_u8, layers_u8, ft_per_px)
    _, h, w = arr4.shape

    dev = torch.device(device)
    dev_nets = [n.to(dev).eval() for n in nets]
    outs3 = [np.zeros((h, w), dtype=np.float32) for _ in dev_nets]

    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(y - CONTEXT, 0), max(x - CONTEXT, 0)
            y1, x1 = min(y + tile + CONTEXT, h), min(x + tile + CONTEXT, w)
            pad_h = -(y1 - y0) % MULTIPLE
            pad_w = -(x1 - x0) % MULTIPLE
            patch = arr4[:, y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
            if pad_h or pad_w:
                patch = np.pad(patch, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=0.0)
            xt = torch.from_numpy(np.ascontiguousarray(patch[None])).to(dev)
            th, tw = min(tile, h - y), min(tile, w - x)
            ry0, rx0 = y - y0, x - x0
            for out3, net in zip(outs3, dev_nets):
                p_np = torch.sigmoid(net(xt))[0, 0].cpu().numpy()
                out3[y:y + th, x:x + tw] = p_np[ry0:ry0 + th, rx0:rx0 + tw]

    outs: list[np.ndarray] = []
    for out3 in outs3:
        out = cv2.resize(out3, (w0, h0), interpolation=cv2.INTER_LINEAR) if (h, w) != (h0, w0) else out3
        out[~keep] = 0.0
        outs.append(out)
    return outs


@torch.no_grad()
def read_page(
    net: WallMapNet,
    ink_u8: np.ndarray,
    layers_u8: np.ndarray,
    keep: np.ndarray,
    ft_per_px: float,
    device: torch.device | str,
    tile: int = TILE,
) -> np.ndarray:
    """Tiled inference at fixed `3.0 ft/px`, returning float32 `(H, W)` wall probability at native sheet shape."""
    return read_page_multi([net], ink_u8, layers_u8, keep, ft_per_px, device, tile=tile)[0]


def save_checkpoint(path: Path, net: WallMapNet, *, quarter: str, step: int, metrics: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": "wallmapnet_v2_4ch_gn",
        "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "in_channels": net.in_channels,
        "width": net.width,
        "quarter": quarter,
        "step": step,
        "metrics": metrics,
    }, path)
    return path


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> WallMapNet:
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    if ck.get("arch") != "wallmapnet_v2_4ch_gn":
        raise ValueError(
            f"Checkpoint {path} has arch={ck.get('arch')!r}, expected 'wallmapnet_v2_4ch_gn'; "
            "retrain with `sfzmaps zonereader boundary`"
        )
    net = WallMapNet(in_channels=int(ck.get("in_channels", 4)), width=int(ck.get("width", WIDTH)))
    net.load_state_dict(ck["state_dict"])
    return net.to(torch.device(device)).eval()
