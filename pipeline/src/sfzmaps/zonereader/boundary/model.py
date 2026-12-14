"""3-channel native-resolution zoning-boundary U-Net (`BoundaryNet`) and MPS-safe cut MIL likelihood.

Input (N, 3, H, W): [luminance (1 paper -> 0 ink), find street prob, find edge prob] in [0, 1].
Output (N, 1, H, W): zoning boundary logit per pixel.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LEVELS = 5
MULTIPLE = 2 ** (LEVELS - 1)   # 16
WIDTH = 24


def reach(levels: int = LEVELS) -> int:
    """Receptive field radius (px, each way) of the `levels`-level U-Net."""
    down = sum(2 * 2 ** lv for lv in range(levels))
    up = sum(2 * 2 ** lv for lv in range(levels - 1))
    shifts = 2 * sum(2 * 2 ** lv for lv in range(levels - 1))
    return down + up + shifts


REACH = reach()                                         # 120 px each way
CONTEXT = math.ceil(REACH / MULTIPLE) * MULTIPLE        # 128 px
TILE = 1024


def _conv(i: int, o: int) -> list[nn.Module]:
    return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]


def _block(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(*_conv(i, o), *_conv(o, o))


class BoundaryNet(nn.Module):
    """5-level U-Net over [lum, street_prob, edge_prob] -> border_logit (1 channel)."""

    def __init__(self, in_channels: int = 3, width: int = WIDTH):
        super().__init__()
        self.in_channels = in_channels
        self.width = width
        ch = [width * min(2 ** i, 8) for i in range(LEVELS)]
        self.down = nn.ModuleList([_block(in_channels, ch[0])] + [_block(ch[i], ch[i + 1]) for i in range(LEVELS - 1)])
        self.up = nn.ModuleList([_block(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(LEVELS - 1))])
        self.head = nn.Conv2d(ch[0], 1, 1)
        nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, d in enumerate(self.down):
            x = d(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for u in self.up:
            s = skips.pop()
            x = u(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="nearest"), s], 1))
        return self.head(x)


def padded_cut_log_chance(
    logits: torch.Tensor,
    b_idx: torch.Tensor,
    ys: torch.Tensor,
    xs: torch.Tensor,
    valid: torch.Tensor,
    prior: torch.Tensor,
    says: torch.Tensor,
) -> torch.Tensor:
    """Exact log statement chance per cut in float32 (MPS-safe).

    For `says=False` ("no boundary crosses"): log prod_{valid} (1 - p_i) = -sum softplus(z_i).
    For `says=True` ("a boundary crosses"): log (1 - prod_{valid} (1 - prior_i * p_i)), computed
    via the exact telescoping identity sum_i a_i prod_{j<i} (1 - a_j) in log space so gradients stay
    finite and non-vanishing even when logits are strongly negative.
    """
    z = logits[b_idx[:, None], 0, ys, xs]                       # (N, L)
    vf = valid.to(z.dtype)

    sp = F.softplus(z)
    log_off = -(sp * vf).sum(dim=1)

    p_clamped = prior.clamp(0.0, 1.0)
    one_minus_p = (1.0 - p_clamped).clamp(min=1e-6)
    miss_lt1 = torch.logaddexp(torch.zeros_like(z), z + torch.log(one_minus_p)) - sp
    miss = torch.where(p_clamped >= 1.0 - 1e-6, -sp, miss_lt1)
    miss = torch.where(valid, miss, torch.zeros_like(z))

    before = torch.cumsum(miss, dim=1) - miss

    active = valid & (p_clamped > 1e-7)
    log_p_safe = torch.log(p_clamped.clamp(min=1e-7))
    terms = torch.where(active, log_p_safe + F.logsigmoid(z) + before, torch.full_like(z, -1e9))
    crosses = torch.logsumexp(terms, dim=1)

    return torch.where(says, crosses, log_off)


@torch.no_grad()
def read_page(
    net: BoundaryNet,
    lum: np.ndarray,
    street: np.ndarray,
    edge: np.ndarray,
    keep: np.ndarray,
    device: torch.device | str,
    tile: int = TILE,
) -> np.ndarray:
    """Grid-aligned tiled inference matching `find.read.read_page`.

    Returns float32 (H, W) predicted boundary probability in [0, 1], zeroed outside `keep`.
    """
    if tile % MULTIPLE or tile <= 0:
        raise ValueError(f"tile must be a positive multiple of {MULTIPLE}, not {tile}")
    lum = np.asarray(lum, np.float32)
    street = np.asarray(street, np.float32)
    edge = np.asarray(edge, np.float32)
    keep = np.asarray(keep, bool)
    if not (lum.shape == street.shape == edge.shape == keep.shape):
        raise ValueError(f"channel shapes must match: lum={lum.shape}, street={street.shape}, "
                         f"edge={edge.shape}, keep={keep.shape}")

    dev = torch.device(device)
    net = net.to(dev).eval()
    h, w = lum.shape
    out = np.zeros((h, w), dtype=np.float32)

    for y in range(0, h, tile):
        for x in range(0, w, tile):
            y0, x0 = max(y - CONTEXT, 0), max(x - CONTEXT, 0)
            y1, x1 = min(y + tile + CONTEXT, h), min(x + tile + CONTEXT, w)
            pad_h = -(y1 - y0) % MULTIPLE
            pad_w = -(x1 - x0) % MULTIPLE

            c0 = np.pad(lum[y0:y1, x0:x1], ((0, pad_h), (0, pad_w)), constant_values=1.0)
            c1 = np.pad(street[y0:y1, x0:x1], ((0, pad_h), (0, pad_w)), constant_values=0.0)
            c2 = np.pad(edge[y0:y1, x0:x1], ((0, pad_h), (0, pad_w)), constant_values=0.0)
            inp = np.stack([c0, c1, c2], axis=0)[None]
            prob = torch.sigmoid(net(torch.from_numpy(np.ascontiguousarray(inp)).to(dev)))[0, 0]
            prob_np = prob.cpu().numpy()
            th, tw = min(tile, h - y), min(tile, w - x)
            out[y:y + th, x:x + tw] = prob_np[y - y0:y - y0 + th, x - x0:x - x0 + tw]

    out[~keep] = 0.0
    return out


def save_checkpoint(path: Path, net: BoundaryNet, *, quarter: str, step: int, metrics: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "in_channels": net.in_channels,
        "width": net.width,
        "quarter": quarter,
        "step": step,
        "metrics": metrics,
    }, path)
    return path


def load_checkpoint(path: Path, device: torch.device | str = "cpu") -> BoundaryNet:
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    net = BoundaryNet(in_channels=int(ck.get("in_channels", 3)), width=int(ck.get("width", WIDTH)))
    net.load_state_dict(ck["state_dict"])
    return net.to(torch.device(device)).eval()
