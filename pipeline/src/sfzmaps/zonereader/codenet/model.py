"""CodeNet architectures:
  - Character-level CTC CRNN `CodeReader` (+ `is_code` + `is_upright` heads) over a `480 x 240 ft` (`160 x 80 px`
    at `3.0 ft/px`) centered ink strip, reading arbitrary zoning & height codes across all 14 line maps.
  - 360-degree + mirror-equivariant `ArrowNet` (leader-arrow detection + 32x32 spatial arrow-tip heatmap).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RAW_SIZE = 184
IN_SIZE = 128
CLOSE_FT_PER_PX = 2.5
WIDE_FT_PER_PX = 5.0
WIDE_HALF_FT = (IN_SIZE * 0.5) * WIDE_FT_PER_PX  # 320.0 ft

# Dedicated CodeReader strip geometry: 160 x 80 px at 3.0 ft/px = 480 x 240 ft
# Fits huge 425-ft height codes (`300-H`, `500-I`), tall vertical `RH-1(D)`, and multi-line NCDs (`HAYES-GOUGH`)!
STRIP_W = 160
STRIP_H = 80
STRIP_FT_PER_PX = 3.0

# CTC character alphabet: index 0 is CTC blank, 1..42 are printable code characters.
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-/(). "
BLANK_IDX = 0
CHAR_TO_IDX = {ch: i + 1 for i, ch in enumerate(CHARS)}
IDX_TO_CHAR = {i + 1: ch for i, ch in enumerate(CHARS)}
VOCAB_SIZE = len(CHARS) + 1  # 43


def encode_text(text: str) -> list[int]:
    """Encode canonical code string into CTC token indices (ignoring unknown punctuation)."""
    return [CHAR_TO_IDX[ch] for ch in str(text).upper() if ch in CHAR_TO_IDX]


def decode_ctc_greedy(log_probs_tv: np.ndarray) -> tuple[str, float]:
    """Greedy CTC decode on `(T, V)` log-probabilities -> `(text, mean_char_prob)`."""
    ids = log_probs_tv.argmax(axis=1)
    best_lp = log_probs_tv[np.arange(len(ids)), ids]
    out: list[str] = []
    char_lps: list[float] = []
    prev = BLANK_IDX
    for idx, lp in zip(ids, best_lp):
        iv = int(idx)
        if iv != BLANK_IDX and iv != prev:
            out.append(IDX_TO_CHAR[iv])
            char_lps.append(float(lp))
        prev = iv
    conf = float(np.exp(np.mean(char_lps))) if char_lps else 0.0
    return "".join(out).strip(), conf


def ctc_vocab_log_probs(log_probs_tv: np.ndarray, token_lists: list[list[int]]) -> np.ndarray:
    """Exact vectorized C++ CTC log-likelihood `log P(cand | log_probs_tv)` for all candidate codes in one call."""
    if not token_lists:
        return np.empty(0, dtype=np.float64)
    M = len(token_lists)
    T, V = log_probs_tv.shape
    lp_t = torch.from_numpy(np.ascontiguousarray(log_probs_tv, dtype=np.float32))
    lp_rep = lp_t.unsqueeze(1).expand(T, M, V)
    tgt_flat = torch.tensor([tok for tl in token_lists for tok in tl], dtype=torch.long)
    tgt_lens = torch.tensor([len(tl) for tl in token_lists], dtype=torch.long)
    in_lens = torch.full((M,), T, dtype=torch.long)
    with torch.no_grad():
        neg_ll = F.ctc_loss(lp_rep, tgt_flat, in_lens, tgt_lens, blank=BLANK_IDX, reduction="none", zero_infinity=True)
    return -neg_ll.numpy().astype(np.float64)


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


class CodeReader(nn.Module):
    """Character-level CTC CRNN over a single-scale `480 x 240 ft` (`160 x 80 px`) ink strip + center focus.

    Forward returns:
      ctc_log_probs:    `(T=40, B, VOCAB_SIZE)` log-softmax probabilities along horizontal reading axis
      is_code_logit:    `(B,)` logit predicting whether a real zoning/height code sits at the crosshair
      is_upright_logit: `(B,)` logit predicting whether the code is right-side-up (`0 deg`) vs `90/180/270 deg`
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE):
        super().__init__()
        self.vocab_size = vocab_size
        self.stem = nn.Sequential(
            nn.Conv2d(2, 32, 3, stride=2, padding=1, bias=False),                      # (32, 40, 80)
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.layer1 = nn.Sequential(ResBlock(32, 64, 1), ResBlock(64, 64, 1))          # (64, 40, 80)
        self.layer2 = nn.Sequential(ResBlock(64, 128, 2), ResBlock(128, 128, 1))       # (128, 20, 40)
        self.layer3 = nn.Sequential(ResBlock(128, 192, (2, 1)), ResBlock(192, 192, 1)) # (192, 10, 40)
        self.layer4 = nn.Sequential(ResBlock(192, 256, (2, 1)), ResBlock(256, 256, 1)) # (256,  5, 40)

        # Preserve vertical structure across the 5 height rows (upper band, center band, lower band, and center-max)
        # so 2-line stacked codes (`350-\nS`, `NORTH BEACH\nNCD`) and overlapping block numbers (`266` over `450-S`)
        # are NOT smashed into a single 1D average before the BiGRU!
        self.seq_proj = nn.Sequential(
            nn.Linear(256 * 4, 320),
            nn.LayerNorm(320),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.rnn = nn.GRU(320, 192, num_layers=2, batch_first=False, bidirectional=True, dropout=0.15)
        self.ctc_head = nn.Linear(384, vocab_size)

        # Dual classification heads: (1) is_code (rejects streets/blocks/noise), (2) is_upright (rejects 90/180/270)
        self.cls_head = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(256 * 3, 192),
            nn.SiLU(inplace=True),
            nn.Linear(192, 2),
        )

        # Center-row emphasis over the 5 height rows
        row_w = torch.tensor([0.12, 0.22, 0.32, 0.22, 0.12], dtype=torch.float32).view(1, 1, 5, 1).contiguous().clone()
        self.register_buffer("row_w", row_w)

        fu = torch.linspace(-1.0, 1.0, STRIP_W)
        fv = torch.linspace(-1.0, 1.0, STRIP_H)
        gfv, gfu = torch.meshgrid(fv, fu, indexing="ij")
        focus = torch.exp(-(gfu ** 2 / (2.0 * 0.55 ** 2) + gfv ** 2 / (2.0 * 0.45 ** 2))).contiguous().clone()
        self.register_buffer("focus_map", focus.view(1, 1, STRIP_H, STRIP_W))

    def forward(self, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        focus = self.focus_map.expand(x1.shape[0], -1, -1, -1)
        f = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(torch.cat([x1, focus], dim=1))))))
        # f: (B, 256, 5, 40) -> 4 vertical bands: top (0:2), middle (1:4 weighted), bottom (3:5), center max (1:4)
        h_top = f[:, :, 0:2, :].mean(dim=2)           # (B, 256, 40)
        h_mid = (f * self.row_w).sum(dim=2)           # (B, 256, 40)
        h_bot = f[:, :, 3:5, :].mean(dim=2)           # (B, 256, 40)
        h_cmax = f[:, :, 1:4, :].amax(dim=2)          # (B, 256, 40)
        seq = torch.cat([h_top, h_mid, h_bot, h_cmax], dim=1).permute(2, 0, 1)  # (T=40, B, 1024)
        seq = self.seq_proj(seq)
        rnn_out, _ = self.rnn(seq)
        ctc_log_probs = F.log_softmax(self.ctc_head(rnn_out), dim=-1)

        cls_feat = torch.cat([
            f.mean(dim=(2, 3)),
            f.amax(dim=(2, 3)),
            f[:, :, 1:4, 12:28].mean(dim=(2, 3)),
        ], dim=1)
        cls_out = self.cls_head(cls_feat)
        return ctc_log_probs, cls_out[:, 0], cls_out[:, 1]


class ArrowNet(nn.Module):
    """360-degree + mirror-equivariant leader-arrow detector and 32x32 spatial arrow-tip predictor."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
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

    def forward(self, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        focus = self.focus_map.expand(x2.shape[0], -1, -1, -1)
        f1 = self.layer1(self.stem(torch.cat([x2, focus], dim=1)))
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


def warp_strip_batch(
    raw: torch.Tensor,
    angles_rad: torch.Tensor,
    scales: torch.Tensor,
    jx_ft: torch.Tensor,
    jy_ft: torch.Tensor,
) -> torch.Tensor:
    """Extract a `STRIP_H x STRIP_W` (`80 x 160 px` = `240 x 480 ft` at `3.0 ft/px`) ink strip from
    `(B, 2, RAW_SIZE, RAW_SIZE)` `[close(2.5 ft/px), wide(5.0 ft/px)]`.
    Samples high-res `close` everywhere inside its footprint and seamlessly falls back to `wide` near the far
    `+/-240 ft` wings so huge 425-ft codes (`300-H`, `500-I`, `RH-1(D)`) are never clipped!"""
    B = raw.shape[0]
    device = raw.device
    cos_t = torch.cos(angles_rad).view(B, 1, 1)
    sin_t = torch.sin(angles_rad).view(B, 1, 1)
    sc = scales.view(B, 1, 1)

    half_w_ft = (STRIP_W - 1) * 0.5 * STRIP_FT_PER_PX
    half_h_ft = (STRIP_H - 1) * 0.5 * STRIP_FT_PER_PX
    xs = torch.linspace(-half_w_ft, half_w_ft, STRIP_W, device=device)
    ys = torch.linspace(half_h_ft, -half_h_ft, STRIP_H, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    rx_p = gx.unsqueeze(0) / sc
    ry_p = gy.unsqueeze(0) / sc
    px_ft = rx_p * cos_t + ry_p * sin_t + jx_ft.view(B, 1, 1)
    py_ft = -rx_p * sin_t + ry_p * cos_t + jy_ft.view(B, 1, 1)

    raw_half_px = (RAW_SIZE - 1) * 0.5
    c_col = (px_ft / CLOSE_FT_PER_PX) / raw_half_px
    c_row = -(py_ft / CLOSE_FT_PER_PX) / raw_half_px
    grid_c = torch.stack([c_col, c_row], dim=-1)
    in_c = (c_col.abs() <= 0.98) & (c_row.abs() <= 0.98)
    s_close = F.grid_sample(raw[:, 0:1], grid_c, mode="bilinear", padding_mode="zeros", align_corners=True)

    w_col = (px_ft / WIDE_FT_PER_PX) / raw_half_px
    w_row = -(py_ft / WIDE_FT_PER_PX) / raw_half_px
    grid_w = torch.stack([w_col, w_row], dim=-1)
    s_wide = F.grid_sample(raw[:, 1:2], grid_w, mode="bilinear", padding_mode="zeros", align_corners=True)

    return torch.where(in_c.unsqueeze(1), s_close, s_wide)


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
    """Vectorized affine crop `(B, 2, RAW_SIZE, RAW_SIZE) -> (B, 2, IN_SIZE, IN_SIZE)` for `ArrowNet`,
    with exact matching world-coordinate arrow vector transform `(dx_ft, dy_ft) -> (u, v)` in `[-1, 1]`."""
    B = raw.shape[0]
    device = raw.device
    cos_t = torch.cos(angles_rad)
    sin_t = torch.sin(angles_rad)
    fx = torch.where(flip_x, -1.0, 1.0) if flip_x is not None else torch.ones(B, device=device)

    out_half_px = (IN_SIZE - 1) * 0.5
    raw_half_px = (RAW_SIZE - 1) * 0.5
    lin = torch.linspace(-1.0, 1.0, IN_SIZE, device=device)
    g_row, g_col = torch.meshgrid(lin, lin, indexing="ij")

    outs = []
    for ch, scale_ft in enumerate((CLOSE_FT_PER_PX, WIDE_FT_PER_PX)):
        rx_p = (g_col.unsqueeze(0) * fx.view(B, 1, 1) * out_half_px) * (scale_ft / scales.view(B, 1, 1))
        ry_p = -(g_row.unsqueeze(0) * out_half_px) * (scale_ft / scales.view(B, 1, 1))
        rx = rx_p * cos_t.view(B, 1, 1) + ry_p * sin_t.view(B, 1, 1)
        ry = -rx_p * sin_t.view(B, 1, 1) + ry_p * cos_t.view(B, 1, 1)
        px_ft = rx + jx_ft.view(B, 1, 1)
        py_ft = ry + jy_ft.view(B, 1, 1)
        src_g_col = (px_ft / scale_ft) / raw_half_px
        src_g_row = -(py_ft / scale_ft) / raw_half_px
        grid = torch.stack([src_g_col, src_g_row], dim=-1)
        outs.append(F.grid_sample(raw[:, ch : ch + 1], grid, mode="bilinear", padding_mode="zeros", align_corners=True))
    out = torch.cat(outs, dim=1)

    uv = None
    if dx_ft is not None and dy_ft is not None:
        rx = dx_ft - jx_ft
        ry = dy_ft - jy_ft
        dx_p = scales * (rx * cos_t - ry * sin_t) * fx
        dy_p = scales * (rx * sin_t + ry * cos_t)
        uv = torch.stack([dx_p / WIDE_HALF_FT, dy_p / WIDE_HALF_FT], dim=-1)
    return out, uv
