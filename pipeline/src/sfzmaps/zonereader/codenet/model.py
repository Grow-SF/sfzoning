"""Shared CodeNet / ZoneSpotter building blocks:
  - Character-level Seq2Seq alphabet (`ATTN_PAD`, `CHARS`, `ATTN_BOS`, `ATTN_EOS`, `ATTN_VOCAB_SIZE`).
  - `ResBlock` backbone block used by `ZoneSpotter`.
  - Unified per-tip single-scale pixel-aligned `3.0 ft/px` GroupNorm U-Net `ArrowNet v5`:
    7-ch input `[raw, 6 InkNet v5 channels]`, 3 dense `64x64` geometric maps
    (`own_tip_logit`, `any_tip_logit`, `source_off`), `3x3` local-max Euclidean Voronoi peak NMS with learned
    temperature, and one shared per-candidate-tip verifier MLP (`score_candidate_tips`) handling 1, 2, or 3+ arrows identically.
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

ARROW_RAW_SIZE = 544  # 544 * 3.0 = 1,632 ft (±816 ft half-extent, 544 % 16 == 0): 0.00% corner clipping even at r=205 ft shift + 45 deg rot + scl=0.92 (205 + 590.3 = 795.3 < 816.0 ft)
ARROW_IN_SIZE = 256
ARROW_IN_CH = 7       # [raw, code_txt, other_txt, zbd, blk, arr_shaft, arr_tip]
ARROW_FT_PER_PX = 3.0
ARROW_HALF_FT = (ARROW_IN_SIZE * 0.5) * ARROW_FT_PER_PX  # 384.0 ft (exact with align_corners=False!)
ARROW_HM_STRIDE = 4
ARROW_HM_SIZE = ARROW_IN_SIZE // ARROW_HM_STRIDE         # 64 (12.0 ft/px)
ARROW_MAX_TIPS = 3                                       # supports single, dual, and triple leader arrows per label
ARROW_WIDTH = 16
ARROW_ARCH = "arrowmapnet_v5_pertip_7ch_gn"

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


def _sample_uv_2d(feat: torch.Tensor, tip_uvs: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample `(B, C, H, W)` feature map at `(B, M, 2)` `(u, v)` coordinates (`u` left->right,
    `v` bottom->top in `[-1, 1]`, matching `hm_u`/`hm_v` with `align_corners=False`). Returns `(B, M, C)`."""
    grid_uv = torch.stack([tip_uvs[..., 0], -tip_uvs[..., 1]], dim=-1).unsqueeze(2)  # (B, M, 1, 2)
    samp = F.grid_sample(feat, grid_uv, mode="bilinear", padding_mode="border", align_corners=False)  # (B, C, M, 1)
    return samp.squeeze(-1).transpose(1, 2)


def decode_multi_tip_uvs(
    tip_logit: torch.Tensor,
    max_tips: int = ARROW_MAX_TIPS,
    nms_radius_px: float = 3.0,
    temp: float | torch.Tensor = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode up to `max_tips` distinct peaks via greedy iterative **Euclidean** NMS (`d > nms_radius_px` cells =
    `> 36 ft` isotropic separation), then refine each peak with **non-overlapping Voronoi `5x5` soft-argmax** so
    adjacent tips never pull toward each other.
    Returns `(uvs [B, max_tips, 2], peak_logits [B, max_tips])`; exhausted slots carry `peak_logit = -inf`."""
    B, H, W = tip_logit.shape
    dev, dt = tip_logit.device, tip_logit.dtype
    hl_r = torch.linspace(-1.0 + 1.0 / H, 1.0 - 1.0 / H, H, device=dev, dtype=dt)
    hl_c = torch.linspace(-1.0 + 1.0 / W, 1.0 - 1.0 / W, W, device=dev, dtype=dt)
    h_v, h_u = torch.meshgrid(-hl_r, hl_c, indexing="ij")
    hu_f = h_u.flatten().unsqueeze(0)
    hv_f = h_v.flatten().unsqueeze(0)
    rr = torch.arange(H, device=dev, dtype=dt).view(1, H, 1)
    cc = torch.arange(W, device=dev, dtype=dt).view(1, 1, W)
    r_sq = float(nms_radius_px) ** 2

    # Restrict candidate peaks strictly to `3x3` local maxima (standard CenterNet peak extraction) so a single
    # arrow's Gaussian skirt can NEVER trigger fake secondary peaks 24-36 ft away!
    is_lm = tip_logit == F.max_pool2d(tip_logit.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    work = tip_logit.masked_fill(~is_lm, float("-inf"))
    prs: list[torch.Tensor] = []
    pcs: list[torch.Tensor] = []
    vals_list: list[torch.Tensor] = []
    for _ in range(max_tips):
        flat_w = work.flatten(1)
        pk_val, flat_idx = flat_w.max(dim=1)
        pr = (flat_idx // W).to(dt).view(B, 1, 1)
        pc = (flat_idx % W).to(dt).view(B, 1, 1)
        prs.append(pr)
        pcs.append(pc)
        vals_list.append(pk_val)
        supp = ((rr - pr) ** 2 + (cc - pc) ** 2) <= r_sq
        work = work.masked_fill(supp, float("-inf"))

    # Voronoi-masked 5x5 refinement: each cell inside peak k's 5x5 window belongs strictly to its closest valid peak
    vals = torch.stack(vals_list, dim=1)  # (B, K)
    valid_all = torch.isfinite(vals)      # (B, K)
    pr_all = torch.stack([p.squeeze(-1).squeeze(-1) for p in prs], dim=1)  # (B, K)
    pc_all = torch.stack([p.squeeze(-1).squeeze(-1) for p in pcs], dim=1)  # (B, K)
    d2_all = (rr.unsqueeze(1) - pr_all.view(B, max_tips, 1, 1)) ** 2 + (cc.unsqueeze(1) - pc_all.view(B, max_tips, 1, 1)) ** 2
    d2_masked = d2_all.masked_fill(~valid_all.view(B, max_tips, 1, 1), float("inf"))
    closest_k = d2_masked.argmin(dim=1)  # (B, H, W)

    uvs_list: list[torch.Tensor] = []
    for k in range(max_tips):
        in_win = ((rr - prs[k]).abs() <= 2.0) & ((cc - pcs[k]).abs() <= 2.0) & (closest_k == k)
        is_pk = (rr == prs[k]) & (cc == pcs[k])
        mask_k = in_win | is_pk
        safe_logits = torch.where(mask_k, tip_logit * temp, torch.full_like(tip_logit, -1e9))
        att_k = F.softmax(safe_logits.flatten(1), dim=1)
        u_k = (att_k * hu_f).sum(dim=1)
        v_k = (att_k * hv_f).sum(dim=1)
        uv_k = torch.where(valid_all[:, k].unsqueeze(-1), torch.stack([u_k, v_k], dim=-1), torch.zeros((B, 2), device=dev, dtype=dt))
        uvs_list.append(uv_k)
    return torch.stack(uvs_list, dim=1), vals


class ArrowNet(nn.Module):
    """360-degree + mirror-equivariant unified per-tip `ArrowNet v5` (`3.0 ft/px`, `256x256`, `±384 ft`).

    Takes 7 era-invariant pixel-aligned channels `[raw, code_txt, other_txt, zbd, blk, arr_shaft, arr_tip]`
    plus 2 exact 360-deg & mirror-invariant radial anchor channels `[r, exp(-r^2/(2*sigma_r^2))]` (learned `log_sigma_r`):
      - Dense U-Net (`forward_dense`) predicts `(h [2w, 64, 64], b [8w, 16, 16], own_tip_logit [64, 64],
        any_tip_logit [64, 64], source_off [2, 64, 64])`, where `source_off` traces every arrow tip to its owning label.
      - Shared per-candidate-tip verifier (`score_candidate_tips`) evaluates EVERY candidate `3x3` local-max peak `k`
        identically from `[h@peak_k, h@center, h@traced_src_k, b@peak_k, b@center, b_mean, b_max, code_txt@src_k,
        detached_geom_k]`, handling single, dual, and triple arrows through one unified head and one Platt calibrator."""

    def __init__(self, in_ch: int = ARROW_IN_CH, width: int = ARROW_WIDTH):
        super().__init__()
        self.in_ch = in_ch
        self.width = width
        w = width
        # 2 exact 360-deg & mirror-invariant radial channels `[r, exp(-r^2/(2*sigma_r^2))]` with LEARNED `log_sigma_r`
        # so the translation-equivariant U-Net explicitly knows where the queried center (0, 0) sits!
        self.d0 = _ResBlockGN(in_ch + 2, w)  # 256
        self.d1 = _ResBlockGN(w, w * 2)      # 128
        self.d2 = _ResBlockGN(w * 2, w * 4)  # 64
        self.d3 = _ResBlockGN(w * 4, w * 8)  # 32
        self.d4 = _ResBlockGN(w * 8, w * 8)  # 16 (RF > 600 ft)

        self.u3 = _ResBlockGN(w * 16, w * 4)  # 32
        self.u2 = _ResBlockGN(w * 8, w * 2)   # 64
        # 4 dense channels at 64x64: [own_tip_logit, any_tip_logit, src_du, src_dv]
        self.head = nn.Conv2d(w * 2, 4, 1)
        nn.init.zeros_(self.head.bias)
        prior_bias = -math.log((1.0 - 0.01) / 0.01)  # exact analytic prior init (~ -4.595)
        with torch.no_grad():
            self.head.bias[:2].fill_(prior_bias)

        # Learned radial anchor width `sigma_r` (in normalized [-1, 1] radius, initialized at ~0.20 = 77 ft)
        self.log_sigma_r = nn.Parameter(torch.tensor(math.log(0.20)))
        # Learned softmax temperature for Voronoi peak refinement (exp(clamped) in [0.5, 4.0])
        self.log_peak_temp = nn.Parameter(torch.zeros(()))

        # Shared per-tip verifier MLP:
        # [h_peak(2w), h_ctr(2w), h_src(2w), b_peak(8w), b_ctr(8w), b_mean(8w), b_max(8w), ct_src(1), geom(5)]
        in_ver = 3 * (w * 2) + 4 * (w * 8) + 6
        self.tip_verifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(in_ver, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )
        # Analytic prior bias for ~7.6% positive rate across 4 mined candidates/sample (prevents step-0 negative shock)
        nn.init.constant_(self.tip_verifier[-1].bias, -2.5)

        lin_in = torch.linspace(-1.0 + 1.0 / ARROW_IN_SIZE, 1.0 - 1.0 / ARROW_IN_SIZE, ARROW_IN_SIZE)
        in_v, in_u = torch.meshgrid(-lin_in, lin_in, indexing="ij")
        self.register_buffer("in_r", torch.sqrt(in_u * in_u + in_v * in_v).view(1, 1, ARROW_IN_SIZE, ARROW_IN_SIZE).contiguous())

        hl = torch.linspace(-1.0 + 1.0 / ARROW_HM_SIZE, 1.0 - 1.0 / ARROW_HM_SIZE, ARROW_HM_SIZE)
        h_v, h_u = torch.meshgrid(-hl, hl, indexing="ij")
        self.register_buffer("hm_u", h_u.contiguous())
        self.register_buffer("hm_v", h_v.contiguous())

    def peak_temp(self) -> torch.Tensor:
        return torch.exp(self.log_peak_temp.clamp(-0.7, 1.4))

    def forward_dense(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if x_in.shape[1] != self.in_ch:
            raise ValueError(f"ArrowNet expected {self.in_ch} input channels, got {x_in.shape[1]}")
        B = x_in.shape[0]
        r_map = self.in_r.expand(B, -1, -1, -1)
        sig_r = torch.exp(self.log_sigma_r.clamp(-3.0, 0.5))
        focus = torch.exp(-(r_map * r_map) / (2.0 * sig_r * sig_r))
        x = torch.cat([x_in, r_map, focus], dim=1)
        s0 = self.d0(x)
        s1 = self.d1(F.max_pool2d(s0, 2))
        s2 = self.d2(F.max_pool2d(s1, 2))
        s3 = self.d3(F.max_pool2d(s2, 2))
        b = self.d4(F.max_pool2d(s3, 2))

        h = self.u3(torch.cat([F.interpolate(b, size=s3.shape[-2:], mode="nearest"), s3], dim=1))
        h = self.u2(torch.cat([F.interpolate(h, size=s2.shape[-2:], mode="nearest"), s2], dim=1))
        out = self.head(h)
        return h, b, out[:, 0], out[:, 1], out[:, 2:4]

    def score_candidate_tips(
        self,
        h: torch.Tensor,
        b: torch.Tensor,
        own_tip_logit: torch.Tensor,
        any_tip_logit: torch.Tensor,
        source_off: torch.Tensor,
        code_txt_hm: torch.Tensor,
        tip_uvs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score `M` candidate tip coordinates `tip_uvs (B, M, 2)` identically through the shared `tip_verifier`.
        Returns `(own_logits [B, M], traced_src_uv [B, M, 2])`. Geometric maps (`source_off`, `own_tip_logit`,
        `any_tip_logit`) are strictly detached so negative classification BCE never corrupts source tracing."""
        B, M, _ = tip_uvs.shape
        zero_uv = torch.zeros((B, 1, 2), device=h.device, dtype=h.dtype)
        h_ctr = _sample_uv_2d(h, zero_uv).expand(B, M, -1)
        h_peak = _sample_uv_2d(h, tip_uvs)
        off_k = _sample_uv_2d(source_off.detach(), tip_uvs)  # (B, M, 2)
        traced_src = tip_uvs + off_k
        src_cl = traced_src.clamp(-1.0, 1.0)
        h_src = _sample_uv_2d(h, src_cl)

        # Deep 600-ft bottleneck context (`b` at 16x16): tip + center label + global mean/max!
        b_peak = _sample_uv_2d(b, tip_uvs)
        b_ctr = b[:, :, 5:11, 5:11].mean(dim=(2, 3)).unsqueeze(1).expand(B, M, -1)
        b_mean = b.mean(dim=(2, 3)).unsqueeze(1).expand(B, M, -1)
        b_max = b.amax(dim=(2, 3)).unsqueeze(1).expand(B, M, -1)

        ct_src = _sample_uv_2d(code_txt_hm, src_cl)
        own_z = _sample_uv_2d(own_tip_logit.detach().unsqueeze(1), tip_uvs)
        any_z = _sample_uv_2d(any_tip_logit.detach().unsqueeze(1), tip_uvs)
        src_dist = torch.sqrt((traced_src[..., 0] ** 2 + traced_src[..., 1] ** 2) + 1e-6).unsqueeze(-1)
        tip_dist = torch.sqrt((tip_uvs[..., 0] ** 2 + tip_uvs[..., 1] ** 2) + 1e-6).unsqueeze(-1)
        arr_len = torch.sqrt((off_k[..., 0] ** 2 + off_k[..., 1] ** 2) + 1e-6).unsqueeze(-1)

        feat = torch.cat([h_peak, h_ctr, h_src, b_peak, b_ctr, b_mean, b_max, ct_src, own_z, any_z, src_dist, tip_dist, arr_len], dim=-1)
        own_logits = self.tip_verifier(feat).squeeze(-1)
        return own_logits, traced_src

    def forward(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, b, own_tip, any_tip, source_off = self.forward_dense(x_in)
        ct_hm = F.avg_pool2d(x_in[:, 1:2], ARROW_HM_STRIDE)
        tips_uv, _ = decode_multi_tip_uvs(own_tip.detach(), max_tips=ARROW_MAX_TIPS, temp=self.peak_temp().detach())
        own_logits, traced_src = self.score_candidate_tips(h, b, own_tip, any_tip, source_off, ct_hm, tips_uv)
        return own_logits, tips_uv, traced_src, own_tip, any_tip, source_off


def centernet_focal_loss(tip_logit: torch.Tensor, gt_hm: torch.Tensor, is_peak: torch.Tensor) -> torch.Tensor:
    """Exact CenterNet / CornerNet modified focal loss (`alpha=2, beta=4`), normalized by `max(N_pos, 1)`."""
    p = torch.sigmoid(tip_logit)
    pos_loss = -((1.0 - p) ** 2) * F.logsigmoid(tip_logit) * is_peak
    neg_w = ((1.0 - gt_hm).clamp(0.0, 1.0) ** 4) * (1.0 - is_peak)
    neg_loss = -neg_w * (p ** 2) * F.logsigmoid(-tip_logit)
    return (pos_loss.sum() + neg_loss.sum()) / is_peak.sum().clamp_min(1.0)


def extract_arrow_crop_7ch(
    ink_u8: np.ndarray,
    layers6_u8: np.ndarray,
    tr,
    wx: float,
    wy: float,
    out_size: int = ARROW_RAW_SIZE,
    ft_per_px: float = ARROW_FT_PER_PX,
) -> np.ndarray:
    """Single-warp `3.0 ft/px` extraction of `(7, out_size, out_size)` uint8 ArrowNet v5 crop directly from sheet
    `ink_u8` and cached `InkNet v5` `layers6_u8`, with exact `align_corners=False` pixel centers.
    100% era-invariant (zero external OBB box-size mismatch and zero `5.0 -> 3.0` seam artifacts)."""
    S = int(out_size)
    out = np.zeros((ARROW_IN_CH, S, S), dtype=np.uint8)
    h, w = ink_u8.shape
    half_c = (S * 0.5 - 0.5) * ft_per_px
    wpts = np.array([
        [wx - half_c, wy + half_c],
        [wx + half_c, wy + half_c],
        [wx - half_c, wy - half_c],
        [wx + half_c, wy - half_c],
    ], dtype=np.float64)
    ppts = np.asarray(tr.to_pixel(wpts), dtype=np.float64)
    if np.all(np.isfinite(ppts)):
        x0 = max(0, int(math.floor(float(ppts[:, 0].min()))) - 4)
        y0 = max(0, int(math.floor(float(ppts[:, 1].min()))) - 4)
        x1 = min(w, int(math.ceil(float(ppts[:, 0].max()))) + 5)
        y1 = min(h, int(math.ceil(float(ppts[:, 1].max()))) + 5)
        if x1 > x0 and y1 > y0:
            src3 = (ppts[:3] - np.array([x0, y0], dtype=np.float64)).astype(np.float32)
            dst3 = np.array([[0.0, 0.0], [S - 1.0, 0.0], [0.0, S - 1.0]], dtype=np.float32)
            M = cv2.getAffineTransform(src3, dst3)
            out[0] = cv2.warpAffine(ink_u8[y0:y1, x0:x1], M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            l_a = cv2.warpAffine(layers6_u8[y0:y1, x0:x1, :3], M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            l_b = cv2.warpAffine(layers6_u8[y0:y1, x0:x1, 3:6], M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            out[1:4] = np.transpose(l_a, (2, 0, 1))
            out[4:7] = np.transpose(l_b, (2, 0, 1))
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
    """Vectorized affine crop `(B, C, R, R) -> (B, C, ARROW_IN_SIZE, ARROW_IN_SIZE)` at exact `3.0 ft/px` using
    `align_corners=False` pixel centers so world coordinates and `hm_u`/`hm_v` agree to `0.000 ft`."""
    B = raw.shape[0]
    dev, dt = raw.device, raw.dtype
    cos_t, sin_t = torch.cos(angles_rad), torch.sin(angles_rad)
    fx = torch.where(flip_x, -1.0, 1.0) if flip_x is not None else torch.ones(B, device=dev, dtype=dt)
    raw_half_ft = raw.shape[-1] * 0.5 * ARROW_FT_PER_PX
    lin = torch.linspace(-1.0 + 1.0 / ARROW_IN_SIZE, 1.0 - 1.0 / ARROW_IN_SIZE, ARROW_IN_SIZE, device=dev, dtype=dt)
    g_row, g_col = torch.meshgrid(lin, lin, indexing="ij")
    rx_p = (g_col.unsqueeze(0) * fx.view(B, 1, 1) * ARROW_HALF_FT) / scales.view(B, 1, 1)
    ry_p = -(g_row.unsqueeze(0) * ARROW_HALF_FT) / scales.view(B, 1, 1)
    rx = rx_p * cos_t.view(B, 1, 1) + ry_p * sin_t.view(B, 1, 1)
    ry = -rx_p * sin_t.view(B, 1, 1) + ry_p * cos_t.view(B, 1, 1)
    px_ft = rx + jx_ft.view(B, 1, 1)
    py_ft = ry + jy_ft.view(B, 1, 1)
    grid_s = torch.stack([px_ft / raw_half_ft, -py_ft / raw_half_ft], dim=-1)
    out = F.grid_sample(raw, grid_s, mode="bilinear", padding_mode="zeros", align_corners=False)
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
