"""Shared CodeNet / ZoneSpotter building blocks:
  - Character-level Seq2Seq alphabet (`ATTN_PAD`, `CHARS`, `ATTN_BOS`, `ATTN_EOS`, `ATTN_VOCAB_SIZE`).
  - `ResBlock` backbone block used by both `ZoneSpotter` and `ArrowNet`.
  - 360-degree + mirror-equivariant `ArrowNet` (leader-arrow detection + 32x32 spatial arrow-tip heatmap)
    plus `warp_batch` for dual-scale 8-channel linework crops.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAW_SIZE = 256  # wide crop spans 256 * 5.0 = 1,280 ft (covers 1,170-ft NCDs without truncation!)
IN_SIZE = 128
CLOSE_FT_PER_PX = 2.5
WIDE_FT_PER_PX = 5.0
WIDE_HALF_FT = (IN_SIZE * 0.5) * WIDE_FT_PER_PX  # 320.0 ft

CANDIDATE_FONTS = (
    # 1960-1975 classic serif zoning fonts (R-5, R-4, C-M, M-2, C-3)
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
    "/System/Library/Fonts/Supplemental/Baskerville.ttc",
    "/System/Library/Fonts/Palatino.ttc",
    "/System/Library/Fonts/Supplemental/Bodoni 72.ttc",
    "/System/Library/Fonts/Supplemental/Didot.ttc",
    # 1980-2000 bold, italic, and narrow sans-serif zoning & height fonts (RH-2, RM-1, NC-2, 300-H, 500-I)
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold Italic.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Avenir Next Condensed.ttc",
    "/System/Library/Fonts/Avenir Next.ttc",
    "/System/Library/Fonts/Courier.ttc",
)

# Representative SF zoning & height strings covering every era's syntax (1960..2000 zoning + 1980..2000 height)
BASE_CODES = (
    "R-1", "R-1-D", "R-2", "R-3", "R-3.5", "R-4", "R-5", "R-5-C",
    "RH-1", "RH-1(D)", "RH-1(S)", "RH-2", "RH-3", "RM-1", "RM-2", "RM-3", "RM-4",
    "RC-3", "RC-4", "NC-1", "NC-2", "NC-3", "NC-S",
    "C-1", "C-2", "C-3", "C-3-O", "C-3-R", "C-3-G", "C-3-S", "C-3-O(SD)", "C-M",
    "M-1", "M-2", "P", "SLR", "SLI", "RED", "SSO", "RSD", "SPD", "WSR", "OS", "CCB", "CRNC", "CVR",
    "25-X", "26-X", "26-40-X", "28-X", "30-X", "32-X", "40-X", "45-X", "50-X", "55-X", "65-A", "65-A-1", "65-B", "65-D", "65-D-2", "65-E", "65-N", "65-X",
    "65-85-N", "75-X", "80-A", "80-B", "80-D", "80-E", "80-F", "80-J", "80-K", "80-T", "80-X", "80-130-E", "80-130-F",
    "84-E", "84-J", "84-R", "84-X", "85-B", "85-X", "88-X", "90-X", "96-X",
    "100-G", "105-A", "105-D", "105-E", "105-F", "105-J", "105-K", "105-R", "105-X", "118-K",
    "120-F", "120-X", "128-K", "130-D", "130-E", "130-F", "130-G", "130-L", "130-V", "140-H",
    "150-R", "150-S", "160-B", "160-E", "160-F", "160-H", "160-I", "160-S", "180-S",
    "200-E", "200-I", "200-R", "200-S", "200-400-S", "220-F", "225-S", "240-F", "240-G", "240-S", "250-S", "275-E",
    "300-G", "300-H", "300-S", "320-E", "320-I", "330-S", "340-I", "350-S", "400-I",
    "400-S", "450-S", "500-I", "500-S", "550-S", "40-X/50-X", "40-X/65-A", "40-X/65-B", "40-X/85-B",
    "HZ-1A", "HZ-3", "HZ-4A", "HZ-5", "HZ-6",
    "24TH MISSION", "HAYES-GOUGH", "NORTH BEACH", "UPPER MARKET", "UPPER FILLMORE",
    "INNER CLEMENT", "OUTER CLEMENT", "CASTRO", "VALENCIA", "HAIGHT", "POLK", "UNION",
    "SACRAMENTO", "BROADWAY", "WEST PORTAL", "24TH-NOE VALLEY",
)

# Character-level Seq2Seq alphabet: 0=PAD, 1..42=printable code chars, 43=BOS, 44=EOS.
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-/(). "
ATTN_PAD = 0
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(CHARS)}
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(CHARS)}
ATTN_BOS = len(CHARS) + 1          # 43
ATTN_EOS = len(CHARS) + 2          # 44
ATTN_VOCAB_SIZE = len(CHARS) + 3   # 45
MAX_DEC_STEPS = 28                 # supports up to 27-char spellings (`WEST PORTAL AVENUE NCD` = 22) + EOS


def encode_text(text: str) -> list[int]:
    """Encode canonical code string into character token indices `1..len(CHARS)` (ignoring unknown punctuation)."""
    return [CHAR_TO_IDX[ch] for ch in str(text).upper() if ch in CHAR_TO_IDX]


def decode_tokens(tokens: list[int] | np.ndarray) -> str:
    """Decode sequence token IDs into canonical uppercase string, stopping at `ATTN_EOS` or `ATTN_PAD`."""
    out: list[str] = []
    for tok in tokens:
        iv = int(tok)
        if iv == ATTN_EOS or iv == ATTN_PAD:
            break
        if iv in IDX_TO_CHAR:
            out.append(IDX_TO_CHAR[iv])
    return "".join(out).strip()


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int | tuple[int, int] = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        need_skip = (stride != 1 and stride != (1, 1)) or c_in != c_out
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
            if need_skip
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


class ArrowNet(nn.Module):
    """360-degree + mirror-equivariant leader-arrow detector and 32x32 spatial arrow-tip predictor.
    Takes dual-scale `InkNet` channels (`in_ch=8`: `[raw, text, zoning_border, block_line]` x `{close, wide}`,
    plus centered `focus_map`) so it directly distinguishes leader arrows from block/street lines and walls."""

    def __init__(self, in_ch: int = 8):
        super().__init__()
        self.in_ch = in_ch
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch + 1, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.layer1 = nn.Sequential(ResBlock(32, 48, 1), ResBlock(48, 48, 1))
        self.layer2 = nn.Sequential(ResBlock(48, 96, 2), ResBlock(96, 96, 1))
        self.layer3 = nn.Sequential(ResBlock(96, 192, 2), ResBlock(192, 192, 1))
        self.layer4 = nn.Sequential(ResBlock(192, 256, 2), ResBlock(256, 256, 1))

        self.leader_head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(256 * 3, 192),
            nn.SiLU(inplace=True),
            nn.Linear(192, 1),
        )

        self.lat4 = nn.Conv2d(256, 64, 1)
        self.lat3 = nn.Conv2d(192, 64, 1)
        self.lat2 = nn.Conv2d(96, 64, 1)
        self.arrow_dec = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 1, 1),
        )

        u = torch.linspace(-1.0 + 1.0 / 32.0, 1.0 - 1.0 / 32.0, 32)
        v = torch.linspace(1.0 - 1.0 / 32.0, -1.0 + 1.0 / 32.0, 32)
        grid_v, grid_u = torch.meshgrid(v, u, indexing="ij")
        self.register_buffer("grid_u", grid_u.contiguous().clone())
        self.register_buffer("grid_v", grid_v.contiguous().clone())

        fu = torch.linspace(-1.0, 1.0, IN_SIZE)
        fv = torch.linspace(-1.0, 1.0, IN_SIZE)
        gfv, gfu = torch.meshgrid(fv, fu, indexing="ij")
        focus = torch.exp(-(gfu ** 2 + gfv ** 2) / (2.0 * 0.18 ** 2)).contiguous().clone()
        self.register_buffer("focus_map", focus.view(1, 1, IN_SIZE, IN_SIZE))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.shape[1] < self.in_ch:
            pad = torch.zeros((x.shape[0], self.in_ch - x.shape[1], x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
            x = torch.cat([x, pad], dim=1)
        elif x.shape[1] > self.in_ch:
            x = x[:, : self.in_ch]
        focus = self.focus_map.expand(x.shape[0], -1, -1, -1)
        f1 = self.layer1(self.stem(torch.cat([x, focus], dim=1)))
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        feat = torch.cat([f4.mean(dim=(2, 3)), f4.amax(dim=(2, 3)), f4[:, :, 2:6, 2:6].mean(dim=(2, 3))], dim=1)
        leader_logit = self.leader_head(feat).squeeze(-1)

        p4 = self.lat4(f4)
        p3 = self.lat3(f3) + F.interpolate(p4, size=(16, 16), mode="bilinear", align_corners=False)
        p2 = self.lat2(f2) + F.interpolate(p3, size=(32, 32), mode="bilinear", align_corners=False)
        arrow_logits = self.arrow_dec(p2).squeeze(1)

        prob = F.softmax(arrow_logits.flatten(1), dim=1).view(-1, 32, 32)
        pred_u = (prob * self.grid_u).sum(dim=(1, 2))
        pred_v = (prob * self.grid_v).sum(dim=(1, 2))
        return leader_logit, arrow_logits, torch.stack([pred_u, pred_v], dim=-1)


def warp_batch(
    raw: torch.Tensor,
    angles_rad: torch.Tensor,
    scales: torch.Tensor,
    jx_ft: torch.Tensor,
    jy_ft: torch.Tensor,
    dx_ft: torch.Tensor | None = None,
    dy_ft: torch.Tensor | None = None,
    flip_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Vectorized affine crop `(B, C, RAW_SIZE, RAW_SIZE) -> (B, C, IN_SIZE, IN_SIZE)` (`C=8` for `ArrowNet`
    `[raw, text, border, block]` x `{close, wide}`, or `C=2` for raw-only), with exact matching world-coordinate
    arrow vector transform `(dx_ft, dy_ft) -> (u, v)` in `[-1, 1]`."""
    B, C = raw.shape[0], raw.shape[1]
    device = raw.device
    cos_t = torch.cos(angles_rad)
    sin_t = torch.sin(angles_rad)
    fx = torch.where(flip_x, -1.0, 1.0) if flip_x is not None else torch.ones(B, device=device)

    out_half_px = (IN_SIZE - 1) * 0.5
    raw_half_px = (raw.shape[-1] - 1) * 0.5
    lin = torch.linspace(-1.0, 1.0, IN_SIZE, device=device)
    g_row, g_col = torch.meshgrid(lin, lin, indexing="ij")

    grids = []
    for scale_ft in (CLOSE_FT_PER_PX, WIDE_FT_PER_PX):
        rx_p = (g_col.unsqueeze(0) * fx.view(B, 1, 1) * out_half_px) * (scale_ft / scales.view(B, 1, 1))
        ry_p = -(g_row.unsqueeze(0) * out_half_px) * (scale_ft / scales.view(B, 1, 1))
        rx = rx_p * cos_t.view(B, 1, 1) + ry_p * sin_t.view(B, 1, 1)
        ry = -rx_p * sin_t.view(B, 1, 1) + ry_p * cos_t.view(B, 1, 1)
        px_ft = rx + jx_ft.view(B, 1, 1)
        py_ft = ry + jy_ft.view(B, 1, 1)
        src_g_col = (px_ft / scale_ft) / raw_half_px
        src_g_row = -(py_ft / scale_ft) / raw_half_px
        grids.append(torch.stack([src_g_col, src_g_row], dim=-1))

    outs = [
        F.grid_sample(raw[:, ch : ch + 1], grids[ch % 2], mode="bilinear", padding_mode="zeros", align_corners=True)
        for ch in range(C)
    ]
    out = torch.cat(outs, dim=1)

    uv = None
    if dx_ft is not None and dy_ft is not None:
        rx = dx_ft - jx_ft
        ry = dy_ft - jy_ft
        dx_p = scales * (rx * cos_t - ry * sin_t) * fx
        dy_p = scales * (rx * sin_t + ry * cos_t)
        uv = torch.stack([dx_p / WIDE_HALF_FT, dy_p / WIDE_HALF_FT], dim=-1)
    return out, uv
