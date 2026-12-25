"""Shared CodeNet / ZoneSpotter building blocks:
  - Character-level Seq2Seq alphabet (`ATTN_PAD`, `CHARS`, `ATTN_BOS`, `ATTN_EOS`, `ATTN_VOCAB_SIZE`).
  - `ResBlock` backbone block used by `ZoneSpotter`.
  - Source-tracing single-scale pixel-aligned `3.0 ft/px` GroupNorm U-Net `ArrowNet` (CenterNet `64x64` owner/any tip
    heatmaps + auxiliary shaft mask + tip-to-source offset field + local `5x5` peak-pooled calibrated `leader_head`)
    plus `warp_arrow_batch`.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAW_SIZE = 256  # wide crop spans 256 * 5.0 = 1,280 ft (covers 1,170-ft NCDs without truncation!)
CLOSE_FT_PER_PX = 2.5
WIDE_FT_PER_PX = 5.0

ARROW_RAW_SIZE = 416  # 416 * 3.0 = 1,248 ft (±622.5 ft half-extent) -> unpadded ±175 ft shifts at scale >= 0.92
ARROW_IN_SIZE = 256
ARROW_IN_CH = 7       # [raw, code_txt, other_txt, zbd, blk, arr_shaft, arr_tip]
ARROW_FT_PER_PX = 3.0
ARROW_HALF_FT = (ARROW_IN_SIZE * 0.5) * ARROW_FT_PER_PX  # 384.0 ft
ARROW_HM_STRIDE = 4
ARROW_HM_SIZE = ARROW_IN_SIZE // ARROW_HM_STRIDE         # 64 (12.0 ft/px)
ARROW_WIDTH = 16
ARROW_ARCH = "arrowmapnet_v4_src_6ch_gn"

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


def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class _ResBlockGN(nn.Module):
    """GroupNorm + SiLU residual block (immune to BatchNorm crop-vs-sheet stat drift)."""

    def __init__(self, ci: int, co: int):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, padding=1, bias=False)
        self.g1 = nn.GroupNorm(_gn_groups(co), co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1, bias=False)
        self.g2 = nn.GroupNorm(_gn_groups(co), co)
        self.skip = nn.Conv2d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.g1(self.c1(x)), inplace=True)
        h = self.g2(self.c2(h))
        return F.silu(h + self.skip(x), inplace=True)


def _local_peak_weights(logit: torch.Tensor, scale: float = 1.0, radius: int = 2) -> torch.Tensor:
    """Vectorized `(B, H, W) -> (B, H*W)` softmax strictly inside the `(2*radius+1)x(2*radius+1)` window
    around each sample's argmax peak (zero background-cell dilution toward `(0, 0)` and zero CPU-GPU sync)."""
    B, H, W = logit.shape
    flat_idx = logit.flatten(1).argmax(dim=1)
    pr = (flat_idx // W).view(B, 1, 1)
    pc = (flat_idx % W).view(B, 1, 1)
    rr = torch.arange(H, device=logit.device).view(1, H, 1)
    cc = torch.arange(W, device=logit.device).view(1, 1, W)
    in_win = (rr - pr).abs().le(radius) & (cc - pc).abs().le(radius)
    masked = (logit * scale).masked_fill(~in_win, float("-inf"))
    return F.softmax(masked.flatten(1), dim=1)


class ArrowNet(nn.Module):
    """360-degree + mirror-equivariant single-scale `3.0 ft/px` (`256x256`, `±384 ft`) GroupNorm U-Net that
    traces every arrow from its tip back to its source/tail.

    Takes 7 pixel-aligned channels `[raw, code_txt, other_txt, zbd, blk, arr_shaft, arr_tip]` (+ centered `focus`)
    and outputs `(leader_logit, tip_logit [64x64], any_tip_logit [64x64], shaft_logit [64x64], source_off [2x64x64])`:
      - `tip_logit`: CenterNet focal heatmap of the arrow tip belonging to the CENTER label.
      - `any_tip_logit`: CenterNet focal heatmap of ANY arrow tip (center-owned OR neighbor-owned).
      - `shaft_logit`: auxiliary mask of the center-owned arrow shaft.
      - `source_off`: predicted 2D vector `(u_src - u_tip, v_src - v_tip)` tracing each tip back to its source label.
      - `leader_head`: pools features & traced source strictly within the local `5x5` window around each argmax peak."""

    def __init__(self, in_ch: int = ARROW_IN_CH, width: int = ARROW_WIDTH):
        super().__init__()
        self.in_ch = in_ch
        self.width = width
        w = width
        self.d0 = _ResBlockGN(in_ch + 1, w)  # 256
        self.d1 = _ResBlockGN(w, w * 2)      # 128
        self.d2 = _ResBlockGN(w * 2, w * 4)  # 64
        self.d3 = _ResBlockGN(w * 4, w * 8)  # 32
        self.d4 = _ResBlockGN(w * 8, w * 8)  # 16 (RF > 600 ft!)

        self.u3 = _ResBlockGN(w * 16, w * 4)  # 32
        self.u2 = _ResBlockGN(w * 8, w * 2)   # 64
        # 5 dense channels at 64x64: [tip_logit, any_tip_logit, shaft_logit, src_du, src_dv]
        self.head = nn.Conv2d(w * 2, 5, 1)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[:3].fill_(-2.5)

        in_f = 2 * (w * 2) + 3 * (w * 8) + 11
        self.leader_head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(in_f, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )

        lin = torch.linspace(-1.0, 1.0, ARROW_IN_SIZE)
        gv, gu = torch.meshgrid(lin, lin, indexing="ij")
        focus = torch.exp(-(gu ** 2 + gv ** 2) / (2.0 * 0.16 ** 2)).contiguous()
        self.register_buffer("focus", focus.view(1, 1, ARROW_IN_SIZE, ARROW_IN_SIZE))

        hl = torch.linspace(-1.0 + 1.0 / ARROW_HM_SIZE, 1.0 - 1.0 / ARROW_HM_SIZE, ARROW_HM_SIZE)
        h_v, h_u = torch.meshgrid(-hl, hl, indexing="ij")
        self.register_buffer("hm_u", h_u.contiguous())
        self.register_buffer("hm_v", h_v.contiguous())

    def forward(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_in.shape[1] < self.in_ch:
            pad = torch.zeros((x_in.shape[0], self.in_ch - x_in.shape[1], x_in.shape[2], x_in.shape[3]), device=x_in.device, dtype=x_in.dtype)
            x_in = torch.cat([x_in, pad], dim=1)
        elif x_in.shape[1] > self.in_ch:
            x_in = x_in[:, : self.in_ch]
        B = x_in.shape[0]
        x = torch.cat([x_in, self.focus.expand(B, -1, -1, -1)], dim=1)
        s0 = self.d0(x)
        s1 = self.d1(F.max_pool2d(s0, 2))
        s2 = self.d2(F.max_pool2d(s1, 2))
        s3 = self.d3(F.max_pool2d(s2, 2))
        b = self.d4(F.max_pool2d(s3, 2))

        h = self.u3(torch.cat([F.interpolate(b, size=s3.shape[-2:], mode="nearest"), s3], dim=1))
        h = self.u2(torch.cat([F.interpolate(h, size=s2.shape[-2:], mode="nearest"), s2], dim=1))
        out = self.head(h)
        tip_logit = out[:, 0]
        any_tip_logit = out[:, 1]
        shaft_logit = out[:, 2]
        source_off = out[:, 3:5]

        # Local 5x5 peak-window pooling prevents 4,095 background cells from diluting traced source toward (0,0)
        att_own = _local_peak_weights(tip_logit.detach(), scale=2.0)
        att_any = _local_peak_weights(any_tip_logit.detach(), scale=2.0)
        h_flat = h.flatten(2)
        tip_feat = (h_flat * att_own.unsqueeze(1)).sum(dim=2)
        any_feat = (h_flat * att_any.unsqueeze(1)).sum(dim=2)

        u_flat = self.hm_u.flatten().unsqueeze(0)
        v_flat = self.hm_v.flatten().unsqueeze(0)
        any_u = (u_flat * att_any).sum(dim=1)
        any_v = (v_flat * att_any).sum(dim=1)
        src_u = any_u + (source_off[:, 0].flatten(1) * att_any).sum(dim=1)
        src_v = any_v + (source_off[:, 1].flatten(1) * att_any).sum(dim=1)
        src_dist = torch.sqrt(src_u * src_u + src_v * src_v + 1e-6)
        tip_dist = torch.sqrt(any_u * any_u + any_v * any_v + 1e-6)

        own_u = (u_flat * att_own).sum(dim=1) + (source_off[:, 0].flatten(1) * att_own).sum(dim=1)
        own_v = (v_flat * att_own).sum(dim=1) + (source_off[:, 1].flatten(1) * att_own).sum(dim=1)
        own_src_dist = torch.sqrt(own_u * own_u + own_v * own_v + 1e-6)

        tip_max = tip_logit.flatten(1).amax(dim=1)
        any_max = any_tip_logit.flatten(1).amax(dim=1)
        sh_ctr = shaft_logit[:, 24:40, 24:40].flatten(1).amax(dim=1)
        stats = torch.stack([
            tip_max,
            tip_logit.flatten(1).mean(dim=1),
            any_max,
            tip_max - any_max,
            shaft_logit.flatten(1).amax(dim=1),
            shaft_logit.flatten(1).mean(dim=1),
            sh_ctr,
            src_dist,
            own_src_dist,
            tip_dist,
            src_dist - tip_dist,
        ], dim=1)
        feat = torch.cat([
            tip_feat,
            any_feat,
            b.mean(dim=(2, 3)),
            b.amax(dim=(2, 3)),
            b[:, :, 5:11, 5:11].mean(dim=(2, 3)),
            stats,
        ], dim=1)
        leader_logit = self.leader_head(feat).squeeze(-1)
        return leader_logit, tip_logit, any_tip_logit, shaft_logit, source_off


def decode_tip_uv(tip_logit: torch.Tensor) -> torch.Tensor:
    """Local `5x5` (`±24 ft`) soft-argmax refinement around the argmax peak of `tip_logit`."""
    _, H, W = tip_logit.shape
    att = _local_peak_weights(tip_logit, scale=1.0)
    hl_r = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=tip_logit.device, dtype=tip_logit.dtype)
    hl_c = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=tip_logit.device, dtype=tip_logit.dtype)
    h_v, h_u = torch.meshgrid(-hl_r, hl_c, indexing="ij")
    u = (att * h_u.flatten().unsqueeze(0)).sum(dim=1)
    v = (att * h_v.flatten().unsqueeze(0)).sum(dim=1)
    return torch.stack([u, v], dim=-1)


def decode_traced_source_uv(any_tip_logit: torch.Tensor, source_off: torch.Tensor) -> torch.Tensor:
    """Follow the detected arrow tip (`any_tip_logit` local `5x5` peak) back to its traced source `(u_src, v_src)`."""
    _, H, W = any_tip_logit.shape
    att = _local_peak_weights(any_tip_logit, scale=2.0)
    hl_r = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=any_tip_logit.device, dtype=any_tip_logit.dtype)
    hl_c = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=any_tip_logit.device, dtype=any_tip_logit.dtype)
    h_v, h_u = torch.meshgrid(-hl_r, hl_c, indexing="ij")
    su = (att * (h_u.flatten().unsqueeze(0) + source_off[:, 0].flatten(1))).sum(dim=1)
    sv = (att * (h_v.flatten().unsqueeze(0) + source_off[:, 1].flatten(1))).sum(dim=1)
    return torch.stack([su, sv], dim=-1)


def centernet_focal_loss(tip_logit: torch.Tensor, gt_hm: torch.Tensor, is_peak: torch.Tensor) -> torch.Tensor:
    """Exact CenterNet / CornerNet modified focal loss (`alpha=2, beta=4`), normalized by `max(N_pos, 1)`."""
    p = torch.sigmoid(tip_logit)
    pos_loss = -((1.0 - p) ** 2) * F.logsigmoid(tip_logit) * is_peak
    neg_w = ((1.0 - gt_hm).clamp(0.0, 1.0) ** 4) * (1.0 - is_peak)
    neg_loss = -neg_w * (p ** 2) * F.logsigmoid(-tip_logit)
    return (pos_loss.sum() + neg_loss.sum()) / is_peak.sum().clamp_min(1.0)


def build_aligned_3ft_crops(crops_dual: np.ndarray) -> np.ndarray:
    """Convert `(N, C, 256, 256)` dual-scale raw cache (`ch0=close 2.5 ft/px`, `ch1=wide 5.0 ft/px`) into ONE
    pixel-aligned `(N, 416, 416)` `uint8` raw array at exact `3.0 ft/px`, mapping both close and wide centers
    directly onto pixel center `207.5` with zero half-pixel shift or seam jump."""
    N, _, S, _ = crops_dual.shape
    out = np.zeros((N, ARROW_RAW_SIZE, ARROW_RAW_SIZE), dtype=np.uint8)
    s_center = (S - 1) * 0.5
    d_center = (ARROW_RAW_SIZE - 1) * 0.5
    # Exact center-aligned affine maps: `dst = scale * (src - s_center) + d_center`.
    sw = WIDE_FT_PER_PX / ARROW_FT_PER_PX
    sc = CLOSE_FT_PER_PX / ARROW_FT_PER_PX
    M_wide = np.array([[sw, 0.0, d_center - sw * s_center], [0.0, sw, d_center - sw * s_center]], dtype=np.float32)
    M_close = np.array([[sc, 0.0, d_center - sc * s_center], [0.0, sc, d_center - sc * s_center]], dtype=np.float32)
    # Paste close crop strictly inside its interior `[1, S-2]` so bilinear interpolation never touches padded zeros.
    half_valid = int(math.floor(((S - 2) * 0.5) * sc))
    c0 = max(0, min(ARROW_RAW_SIZE, int(math.ceil(d_center - half_valid))))
    c1 = max(c0, min(ARROW_RAW_SIZE, int(math.floor(d_center + half_valid)) + 1))
    for i in range(N):
        wide_3 = cv2.warpAffine(
            crops_dual[i, 1], M_wide, (ARROW_RAW_SIZE, ARROW_RAW_SIZE),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        )
        if c1 > c0:
            close_3 = cv2.warpAffine(
                crops_dual[i, 0], M_close, (ARROW_RAW_SIZE, ARROW_RAW_SIZE),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            wide_3[c0:c1, c0:c1] = close_3[c0:c1, c0:c1]
        out[i] = wide_3
    return out


def warp_arrow_batch(
    raw: torch.Tensor,
    angles_rad: torch.Tensor,
    scales: torch.Tensor,
    jx_ft: torch.Tensor,
    jy_ft: torch.Tensor,
    dx_ft: torch.Tensor | None = None,
    dy_ft: torch.Tensor | None = None,
    flip_x: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Vectorized affine crop `(B, C, ARROW_RAW_SIZE, ARROW_RAW_SIZE) -> (B, C, ARROW_IN_SIZE, ARROW_IN_SIZE)` at
    single pixel-aligned `3.0 ft/px`, with exact matching world-coordinate arrow tip transform `(dx_ft, dy_ft) -> (u, v)`."""
    B = raw.shape[0]
    dev = raw.device
    cos_t, sin_t = torch.cos(angles_rad), torch.sin(angles_rad)
    fx = torch.where(flip_x, -1.0, 1.0) if flip_x is not None else torch.ones(B, device=dev)
    out_half = (ARROW_IN_SIZE - 1) * 0.5
    raw_half = (raw.shape[-1] - 1) * 0.5
    lin = torch.linspace(-1.0, 1.0, ARROW_IN_SIZE, device=dev)
    g_row, g_col = torch.meshgrid(lin, lin, indexing="ij")
    rx_p = (g_col.unsqueeze(0) * fx.view(B, 1, 1) * out_half) * (ARROW_FT_PER_PX / scales.view(B, 1, 1))
    ry_p = -(g_row.unsqueeze(0) * out_half) * (ARROW_FT_PER_PX / scales.view(B, 1, 1))
    rx = rx_p * cos_t.view(B, 1, 1) + ry_p * sin_t.view(B, 1, 1)
    ry = -rx_p * sin_t.view(B, 1, 1) + ry_p * cos_t.view(B, 1, 1)
    px_ft = rx + jx_ft.view(B, 1, 1)
    py_ft = ry + jy_ft.view(B, 1, 1)
    grid_s = torch.stack([(px_ft / ARROW_FT_PER_PX) / raw_half, -(py_ft / ARROW_FT_PER_PX) / raw_half], dim=-1)
    out = F.grid_sample(raw, grid_s, mode="bilinear", padding_mode="zeros", align_corners=True)
    uv = None
    if dx_ft is not None and dy_ft is not None:
        if dx_ft.ndim == 2:
            rx_v, ry_v = dx_ft - jx_ft.unsqueeze(1), dy_ft - jy_ft.unsqueeze(1)
            dx_p = scales.unsqueeze(1) * (rx_v * cos_t.unsqueeze(1) - ry_v * sin_t.unsqueeze(1)) * fx.unsqueeze(1)
            dy_p = scales.unsqueeze(1) * (rx_v * sin_t.unsqueeze(1) + ry_v * cos_t.unsqueeze(1))
        else:
            rx_v, ry_v = dx_ft - jx_ft, dy_ft - jy_ft
            dx_p = scales * (rx_v * cos_t - ry_v * sin_t) * fx
            dy_p = scales * (rx_v * sin_t + ry_v * cos_t)
        uv = torch.stack([dx_p / ARROW_HALF_FT, dy_p / ARROW_HALF_FT], dim=-1)
    return out, uv
