"""Shared ZoneSpotter / ArrowNet / InkNet building blocks:
  - Character-level Seq2Seq alphabet (`CHARS`, `ATTN_*`, `encode_text`, `decode_tokens`).
  - Shared ResBlock / GroupNorm helper (`ResBlock`, `_gn_groups`).
  - Exact rotated-rectangle geometry (`obb_overlap`, `point_in_obb`).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SPOTTER_RAW_SIZE = 448   # 448 * 3.0 = 1,344 ft single-scale 3.0 ft/px (covers 1,170-ft NCDs with 0.00% dual-scale seam!)
SPOTTER_FT_PER_PX = 3.0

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


def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int | tuple[int, int] = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(_gn_groups(c_out), c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_gn_groups(c_out), c_out)
        need_skip = (stride != 1 and stride != (1, 1)) or c_in != c_out
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.GroupNorm(_gn_groups(c_out), c_out))
            if need_skip
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)), inplace=True)
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x), inplace=True)


def obb_overlap(
    cx1: float, cy1: float, w1: float, h1: float, a1_deg: float,
    cx2: float, cy2: float, w2: float, h2: float, a2_deg: float,
    pad_scale: float = 1.0,
) -> tuple[float, float]:
    """Exact rotated-rectangle overlap `(iou, iomin)` in world `(East, North)` feet via OpenCV C++
    `rotatedRectangleIntersection`.  `a_deg` is clockwise image reading angle (`-a_deg` CCW in Cartesian)."""
    rw1, rh1 = max(1.0, float(w1) * pad_scale), max(1.0, float(h1) * pad_scale)
    rw2, rh2 = max(1.0, float(w2) * pad_scale), max(1.0, float(h2) * pad_scale)
    r_max = 0.5 * (math.hypot(rw1, rh1) + math.hypot(rw2, rh2))
    if (cx1 - cx2) ** 2 + (cy1 - cy2) ** 2 > r_max * r_max:
        return 0.0, 0.0
    r1 = ((0.0, 0.0), (rw1, rh1), float(-a1_deg))
    r2 = ((float(cx2 - cx1), float(cy2 - cy1)), (rw2, rh2), float(-a2_deg))
    ret, pts = cv2.rotatedRectangleIntersection(r1, r2)
    if ret == cv2.INTERSECT_NONE or pts is None or len(pts) < 3:
        return 0.0, 0.0
    hull = cv2.convexHull(pts.astype(np.float32))
    inter = float(cv2.contourArea(hull))
    if inter <= 0.0:
        return 0.0, 0.0
    area1, area2 = rw1 * rh1, rw2 * rh2
    union = max(area1 + area2 - inter, 1e-6)
    return inter / union, inter / max(min(area1, area2), 1e-6)


def point_in_obb(
    px: float, py: float, cx: float, cy: float,
    w_ft: float, h_ft: float, angle_deg: float,
    w_scale: float = 1.0, h_scale: float = 1.0,
) -> bool:
    dx = px - cx
    dy = py - cy
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    u = dx * ca - dy * sa
    v = dx * sa + dy * ca
    return abs(u) <= 0.5 * w_ft * w_scale and abs(v) <= 0.5 * h_ft * h_scale
