"""5-level U-Net `PatternNet` over `[lum, street_prob, edge_prob]` at canonical 2.5 ft/px -> 6 fill-pattern classes
(`1R`, `2R`, `C`, `LI`, `HI`, `U`) trained strictly on human-verified dense area masks."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sfzmaps.zonereader import codes

CLASSES = codes.PATTERN_CLASSES  # ("1R", "2R", "C", "LI", "HI", "U")
N_CLASSES = len(CLASSES)
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}
TARGET_FT_PER_PX = 2.5

LEVELS = 5
MULTIPLE = 16
CONTEXT = 128
TILE = 1024
CROP_SIZE = 320


def _conv(i: int, o: int) -> list[nn.Module]:
    return [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.SiLU(inplace=True)]


def _block(i: int, o: int, drop: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = [*_conv(i, o), *_conv(o, o)]
    if drop > 0.0:
        layers.append(nn.Dropout2d(drop))
    return nn.Sequential(*layers)


class PatternNet(nn.Module):
    """5-level U-Net over `[lum, street_prob, edge_prob]` -> 6 pattern class logits."""

    def __init__(self, in_channels: int = 3, n_classes: int = N_CLASSES, width: int = 24, dropout: float = 0.10):
        super().__init__()
        self.in_channels = in_channels
        self.n_classes = n_classes
        self.width = width
        ch = [width * min(2 ** i, 8) for i in range(LEVELS)]
        self.down = nn.ModuleList(
            [_block(in_channels, ch[0])]
            + [_block(ch[i], ch[i + 1], drop=dropout if i >= LEVELS - 3 else 0.0) for i in range(LEVELS - 1)]
        )
        self.up = nn.ModuleList([_block(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(LEVELS - 1))])
        self.head = nn.Conv2d(ch[0], n_classes, 1)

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


@torch.no_grad()
def read_pattern_page(
    net: PatternNet,
    lum: np.ndarray,
    street: np.ndarray,
    edge: np.ndarray,
    keep: np.ndarray,
    device: torch.device,
    tile: int = TILE,
    tta: bool = False,
    active: np.ndarray | None = None,
) -> np.ndarray:
    """Tiled inference (with optional 4-way 90-degree rotation TTA) -> float32 `(6, H, W)` probabilities,
    0 outside `keep`.  When `active` is supplied, skips tiles containing no `keep & active` pixels."""
    net = net.to(device).eval()
    h, w = lum.shape
    out = np.zeros((N_CLASSES, h, w), dtype=np.float32)
    need = keep if active is None else (keep & active)
    ks = (0, 1, 2, 3) if tta else (0,)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            th, tw = min(tile, h - y), min(tile, w - x)
            if not need[y : y + th, x : x + tw].any():
                continue
            y0, x0 = max(y - CONTEXT, 0), max(x - CONTEXT, 0)
            y1, x1 = min(y + tile + CONTEXT, h), min(x + tile + CONTEXT, w)
            pad_h = -(y1 - y0) % MULTIPLE
            pad_w = -(x1 - x0) % MULTIPLE
            c0 = np.pad(lum[y0:y1, x0:x1], ((0, pad_h), (0, pad_w)), constant_values=1.0)
            c1 = np.pad(street[y0:y1, x0:x1], ((0, pad_h), (0, pad_w)), constant_values=0.0)
            c2 = np.pad(edge[y0:y1, x0:x1], ((0, pad_h), (0, pad_w)), constant_values=0.0)
            inp = np.stack([c0, c1, c2], axis=0)
            acc = np.zeros((N_CLASSES, c0.shape[0], c0.shape[1]), dtype=np.float32)
            for k in ks:
                arr = np.rot90(inp, k=k, axes=(1, 2)) if k else inp
                t_in = torch.from_numpy(np.ascontiguousarray(arr[None])).to(device)
                prob = F.softmax(net(t_in), dim=1)[0].cpu().numpy()
                if k:
                    prob = np.rot90(prob, k=-k, axes=(1, 2))
                acc += prob
            p_np = acc / float(len(ks))
            out[:, y : y + th, x : x + tw] = p_np[:, y - y0 : y - y0 + th, x - x0 : x - x0 + tw]
    out[:, ~keep] = 0.0
    return out
