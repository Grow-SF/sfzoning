"""`ZoneSpotter` architecture: single-scale 3-channel `[raw, text_all, zbd]` GroupNorm dense oriented-box
detector (`3.0 ft/px -> stride-2 6.0 ft/px`, `180°` box axis `(cos 2θ, sin 2θ)`), proportional
differentiable 3-ch `RoIRotate`, unified full-res `3.0 ft/px` RoI encoder with learned continuous `360°`
`roi_ori_head` (`K=36` circular bins + sub-bin residual), `is_code_head`,
2D Cross-Attention Seq2Seq recognizer, and KV-cached Trie beam + free greedy decoder."""
from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sfzmaps.zonereader import grid
from sfzmaps.zonereader.codenet.calibration import _sigmoid
from sfzmaps.zonereader.codenet.infer import EraTrie
from sfzmaps.zonereader.codenet.model import (
    ATTN_BOS,
    ATTN_EOS,
    ATTN_PAD,
    ATTN_VOCAB_SIZE,
    MAX_DEC_STEPS,
    ResBlock,
    _gn_groups,
    decode_tokens,
    obb_overlap,
)

DETECT_FT_PER_PX = 3.0
DENSE_STRIDE = 2
DENSE_FT_PER_PX = DETECT_FT_PER_PX * DENSE_STRIDE   # 6.0 ft/px
PATCH_PX = 384                                      # 384 * 3.0 = 1,152 ft (384/32 = 12 exact; dense: 192 x 192)
DENSE_PATCH_PX = PATCH_PX // DENSE_STRIDE           # 192
EVAL_WIDE_PATCH_PX = 448                            # 448 * 3.0 = 1,344 ft for >550 ft NCDs (matches INFER_TILE_PX!)
INFER_TILE_PX = 448                                 # 1,344 ft inference tile
INFER_OVERLAP_PX = 128                              # 384 ft tile overlap
OFFSET_SCALE_FT = 200.0
BOX_W_REF_FT = 260.0                                # empirical geometric median of audited SF code widths
BOX_H_REF_FT = 95.0                                 # empirical geometric median of audited SF code heights
HALO_FT = 650.0                                     # > 0.5 * max NCD width (1,170 ft)
MAX_PARCEL_DIST_FT = 120.0

SPOTTER_IN_CH = 3                                   # [raw, text_all, zbd]
ROI_IN_CH = 3                                       # [raw, text_all, in_box_mask]
DENSE_OUT_CH = 8                                    # [box, core, dx, dy, log_w, log_h, cos 2θ, sin 2θ]
SPOTTER_ARCH = "zonespotter_v4_3ch_gn_roiori2"
ROI_ORI_BINS = 36                                   # 10-deg circular bins centered at -180,-170,...,0,...,+170
ROI_ORI_BIN_W = 360.0 / ROI_ORI_BINS

ROI_H = 64
ROI_W = 256

DEFAULT_WIDTH = 24


def smooth_swap_wh(w_ft: float, h_ft: float, delta_deg: float) -> tuple[float, float]:
    """Smooth analytic `(w, h)` update when rotating a proposal box by `delta_deg`:
    exact identity at `0°/180°` and exact `(w, h) <-> (h, w)` swap at `±90°` with zero thresholds."""
    rad = math.radians(delta_deg)
    c2 = math.cos(rad) ** 2
    s2 = math.sin(rad) ** 2
    return float(w_ft * c2 + h_ft * s2), float(w_ft * s2 + h_ft * c2)


def roi_ori_bin_centers(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """`K=36` circular bin centers `[-180°, -170°, ..., 0°, ..., +170°]` placing `0°`, `±90°`, and `±180°`
    at bin centers (zero seam tie and zero `tanh` saturation at exact `0°/±180°`)."""
    return torch.arange(ROI_ORI_BINS, device=device, dtype=dtype) * ROI_ORI_BIN_W - 180.0


def decode_roi_ori_delta_deg(ori_logits: torch.Tensor, ori_res: torch.Tensor) -> torch.Tensor:
    """Decode continuous `360°` residual angle `Δθ ∈ (-180°, 180°]` from `(K=36)` bin logits + sub-bin residual."""
    k = ori_logits.shape[-1]
    bin_w = 360.0 / float(k)
    bi = ori_logits.argmax(dim=-1)
    base = bi.float() * bin_w - 180.0
    off = ori_res.gather(1, bi.unsqueeze(1)).squeeze(1)
    return ((base + off + 180.0) % 360.0) - 180.0


def _oriented_rect_poly(cx: float, cy: float, w_px: float, h_px: float, cw_deg: float) -> np.ndarray:
    rad = math.radians(cw_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    hw, hh = 0.5 * w_px, 0.5 * h_px
    pts = [[cx + su * ca - sv * sa, cy + su * sa + sv * ca] for su, sv in ((-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh))]
    return np.rint(np.array(pts, dtype=np.float32)).astype(np.int32)


def _box_touches_fold(wx: float, wy: float, bw: float, bh: float, ba: float, fold: int) -> bool:
    if not (np.isfinite(bw) and np.isfinite(bh) and np.isfinite(ba) and bw > 0 and bh > 0):
        return False
    rad = math.radians(ba)
    hx = 0.5 * (abs(bw * math.cos(rad)) + abs(bh * math.sin(rad)))
    hy = 0.5 * (abs(bw * math.sin(rad)) + abs(bh * math.cos(rad)))
    bx0, by0, bx1, by1 = wx - hx, wy - hy, wx + hx, wy + hy
    for lx0, ly0, lx1, ly1, _ in grid.ocr_fold_leaves(fold):
        if bx1 > lx0 and bx0 < lx1 and by1 > ly0 and by0 < ly1:
            return True
    return False


def _roi_framing_scalar(bw_ft: float, bh_ft: float) -> tuple[float, float, float, float, float, float, float]:
    """Single source of truth for proportional RoI framing `(bw, bh, su, sv, w_ctx, h_ctx, taper)`."""
    bw = float(np.clip(bw_ft, 24.0, 1600.0))
    bh = float(np.clip(bh_ft, 24.0, 600.0))
    pad_w = float(np.clip(0.18 * bw, 10.0, 32.0))
    pad_h = float(np.clip(0.24 * bh, 8.0, 28.0))
    taper = float(np.clip(0.14 * min(bw, bh), 6.0, 16.0))
    w_ctx = bw + 2.0 * pad_w
    h_ctx = bh + 2.0 * pad_h
    su_full = float(ROI_W) / w_ctx
    sv_full = float(ROI_H) / h_ctx
    s_iso = min(su_full, sv_full)
    # Keep tall glyphs readable (>= 62.5% of ROI_H -> 40 px at ROI_H=64) on ultra-wide 12:1 NCDs
    h_floor = float(ROI_H) * 0.625
    sv = min(sv_full, h_floor / bh) if (s_iso * bh < h_floor and sv_full > s_iso) else s_iso
    su = s_iso
    return bw, bh, su, sv, w_ctx, h_ctx, taper


def _2d_sincos_pos_emb(H: int, W: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    d4 = dim // 4
    omega = torch.exp(-math.log(10000.0) * torch.arange(d4, device=device, dtype=torch.float32) / float(d4))
    ys = torch.arange(H, device=device, dtype=torch.float32)[:, None] * omega[None, :]
    xs = torch.arange(W, device=device, dtype=torch.float32)[:, None] * omega[None, :]
    ey = torch.cat([torch.sin(ys), torch.cos(ys)], dim=-1)[:, None, :].expand(H, W, dim // 2)
    ex = torch.cat([torch.sin(xs), torch.cos(xs)], dim=-1)[None, :, :].expand(H, W, dim // 2)
    return torch.cat([ey, ex], dim=-1).reshape(1, H * W, dim).to(dtype=dtype)


# ---------------------------------------------------------------------------
# Proportional 3-Channel Differentiable RoIRotate + ZoneSpotter Model
# ---------------------------------------------------------------------------


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c_out), c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c_out), c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def roi_rotate_differentiable(
    feat_map: torch.Tensor,
    x_img: torch.Tensor,
    batch_idx: torch.Tensor,
    cx_px: torch.Tensor,
    cy_px: torch.Tensor,
    w_ft: torch.Tensor,
    h_ft: torch.Tensor,
    angle_rad: torch.Tensor,
    mask_drop: torch.Tensor | None = None,
    neutral_mask: bool = False,
    batch_idx_np: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Proportional 3-channel Differentiable Rotated RoI-Align (`F.grid_sample`) returning:
      - `roi_x`: `(N_roi, 3, ROI_H=64, ROI_W=256)` (`[raw, text_all, smooth_in_box_mask]`) at `3.0 ft/px`
      - `roi_u`: `(N_roi, C_f, ROI_H//2=32, ROI_W//2=128)` sampled from stride-2 `feat_map` at its native `6.0 ft/px`!

    Uses proportional context padding (`0.18*w`, `0.24*h`) and exact `align_corners=False` + `2x2` grid midpoints."""
    N = len(batch_idx)
    device = feat_map.device
    dtype = feat_map.dtype
    C_f = feat_map.shape[1]
    H, W = x_img.shape[2], x_img.shape[3]
    if N == 0:
        return (
            torch.empty((0, ROI_IN_CH, ROI_H, ROI_W), device=device, dtype=dtype),
            torch.empty((0, C_f, ROI_H // 2, ROI_W // 2), device=device, dtype=dtype),
        )

    if x_img.shape[1] >= 2:
        x_pair = x_img[:, :2]
    else:
        x_pair = x_img[:, :1].expand(-1, 2, -1, -1)

    bw = w_ft.clamp(min=24.0, max=1600.0)
    bh = h_ft.clamp(min=24.0, max=600.0)
    pad_w = (0.18 * bw).clamp(min=10.0, max=32.0)
    pad_h = (0.24 * bh).clamp(min=8.0, max=28.0)
    taper = (0.14 * torch.minimum(bw, bh)).clamp(min=6.0, max=16.0)
    w_ctx = bw + 2.0 * pad_w
    h_ctx = bh + 2.0 * pad_h
    su_full = float(ROI_W) / w_ctx
    sv_full = float(ROI_H) / h_ctx
    s_iso = torch.minimum(su_full, sv_full)
    h_floor = float(ROI_H) * 0.625
    sv_floor = torch.minimum(sv_full, h_floor / bh)
    sv = torch.where((s_iso * bh < h_floor) & (sv_full > s_iso), sv_floor, s_iso)
    su = s_iso

    xs_px = torch.linspace(-0.5 * (ROI_W - 1), 0.5 * (ROI_W - 1), ROI_W, device=device, dtype=dtype)
    ys_px = torch.linspace(-0.5 * (ROI_H - 1), 0.5 * (ROI_H - 1), ROI_H, device=device, dtype=dtype)
    gy_px, gx_px = torch.meshgrid(ys_px, xs_px, indexing="ij")

    u_ft = gx_px.unsqueeze(0) / su.view(N, 1, 1)
    v_ft = gy_px.unsqueeze(0) / sv.view(N, 1, 1)

    ca = torch.cos(angle_rad).view(N, 1, 1)
    sa = torch.sin(angle_rad).view(N, 1, 1)
    col_px = cx_px.view(N, 1, 1) + (u_ft * ca - v_ft * sa) / DETECT_FT_PER_PX
    row_px = cy_px.view(N, 1, 1) + (u_ft * sa + v_ft * ca) / DETECT_FT_PER_PX

    # Account for odd-dim right/bottom padding inside `forward_dense` (`feat_map` spans `Hd*2 x Wd*2`)
    Hf_full = feat_map.shape[2] * DENSE_STRIDE
    Wf_full = feat_map.shape[3] * DENSE_STRIDE
    g_col_x = (2.0 * (col_px + 0.5) / float(W)) - 1.0
    g_row_x = (2.0 * (row_px + 0.5) / float(H)) - 1.0
    grid_x = torch.stack([g_col_x, g_row_x], dim=-1)

    g_col_u = (2.0 * (col_px + 0.5) / float(Wf_full)) - 1.0
    g_row_u = (2.0 * (row_px + 0.5) / float(Hf_full)) - 1.0
    grid_u_full = torch.stack([g_col_u, g_row_u], dim=-1)
    grid_u_half = F.avg_pool2d(grid_u_full.permute(0, 3, 1, 2), kernel_size=2, stride=2).permute(0, 2, 3, 1)

    B = feat_map.shape[0]
    b_cpu = batch_idx_np if batch_idx_np is not None else batch_idx.detach().cpu().numpy()
    u_chunks: list[torch.Tensor] = []
    t_chunks: list[torch.Tensor] = []
    out_order: list[np.ndarray] = []
    for b in range(B):
        sel_np = np.flatnonzero(b_cpu == b)
        if len(sel_np) == 0:
            continue
        sel = torch.from_numpy(sel_np).to(device=device, dtype=torch.long)
        u_chunks.append(F.grid_sample(feat_map[b : b + 1].expand(len(sel_np), -1, -1, -1), grid_u_half[sel], mode="bilinear", padding_mode="zeros", align_corners=False))
        t_chunks.append(F.grid_sample(x_pair[b : b + 1].expand(len(sel_np), -1, -1, -1), grid_x[sel], mode="bilinear", padding_mode="zeros", align_corners=False))
        out_order.append(sel_np)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[np.concatenate(out_order)] = np.arange(N, dtype=np.int64)
    inv_t = torch.from_numpy(inv_perm).to(device=device, dtype=torch.long)
    out_u = torch.cat(u_chunks, dim=0)[inv_t]
    out_t = torch.cat(t_chunks, dim=0)[inv_t]

    if neutral_mask is True:
        mask = torch.full((N, 1, ROI_H, ROI_W), 0.5, device=device, dtype=dtype)
    else:
        hw = (0.5 * bw).view(N, 1, 1)
        hh = (0.5 * bh).view(N, 1, 1)
        du = (u_ft.abs() - hw).clamp_min(0.0)
        dv = (v_ft.abs() - hh).clamp_min(0.0)
        dist = torch.sqrt(du * du + dv * dv + 1e-6)
        mask = (1.0 - dist / taper.view(N, 1, 1)).clamp(0.0, 1.0).unsqueeze(1)
        if mask_drop is not None:
            mask = torch.where(mask_drop.view(N, 1, 1, 1), torch.full_like(mask, 0.5), mask)

    return torch.cat([out_t, mask], dim=1), out_u


class _CrossAttnBlock(nn.Module):
    """Pre-LN Causal Cross-Attention Decoder layer with precomputed `(K_mem, V_mem)` and incremental KV-cache.

    Uses `F.scaled_dot_product_attention(..., dropout_p=0.0)` + post-projection `nn.Dropout` so it is 100%
    compatible with Apple Silicon Metal (`mps`) in both `train()` and `eval()` modes!"""

    def __init__(self, dm: int = 256, nhead: int = 8, dff: int = 512, drop: float = 0.10):
        super().__init__()
        assert dm % nhead == 0
        self.dm = dm
        self.nhead = nhead
        self.hd = dm // nhead

        self.norm1 = nn.LayerNorm(dm)
        self.self_qkv = nn.Linear(dm, dm * 3, bias=True)
        self.self_out = nn.Linear(dm, dm, bias=True)

        self.norm2 = nn.LayerNorm(dm)
        self.cross_q = nn.Linear(dm, dm, bias=True)
        self.cross_kv = nn.Linear(dm, dm * 2, bias=True)
        self.cross_out = nn.Linear(dm, dm, bias=True)

        self.norm3 = nn.LayerNorm(dm)
        self.ffn = nn.Sequential(
            nn.Linear(dm, dff),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dff, dm),
        )
        self.drop = nn.Dropout(drop)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        N, L, _ = t.shape
        return t.view(N, L, self.nhead, self.hd).transpose(1, 2)  # (N, H, L, hd)

    def precompute_mem_kv(self, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        kv = self.cross_kv(mem)
        k, v = kv.chunk(2, dim=-1)
        return self._split(k), self._split(v)

    def forward_teacher(self, y: torch.Tensor, mem: torch.Tensor) -> torch.Tensor:
        N, L, _ = y.shape
        h1 = self.norm1(y)
        q, k, v = self.self_qkv(h1).chunk(3, dim=-1)
        sa = F.scaled_dot_product_attention(self._split(q), self._split(k), self._split(v), is_causal=True, dropout_p=0.0)
        y = y + self.drop(self.self_out(sa.transpose(1, 2).reshape(N, L, self.dm)))

        h2 = self.norm2(y)
        km, vm = self.precompute_mem_kv(mem)
        ca = F.scaled_dot_product_attention(self._split(self.cross_q(h2)), km, vm, is_causal=False, dropout_p=0.0)
        y = y + self.drop(self.cross_out(ca.transpose(1, 2).reshape(N, L, self.dm)))

        return y + self.drop(self.ffn(self.norm3(y)))

    def forward_step(
        self,
        y_step: torch.Tensor,
        mem_kv: tuple[torch.Tensor, torch.Tensor],
        self_kv: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Decode 1 timestep `(N_beams, 1, dm)` with incremental self-attention KV-cache and precomputed `mem_kv`.
        Supports shared `mem_kv` of batch size `N_items` when `N_beams == N_items * Bt` (`Bt >= 1`), avoiding
        `Bt`-fold duplication of the `(512, dm)` cross-attention memory K/V tensors."""
        NB = y_step.shape[0]
        h1 = self.norm1(y_step)
        q, k_new, v_new = self.self_qkv(h1).chunk(3, dim=-1)
        qh, kh, vh = self._split(q), self._split(k_new), self._split(v_new)
        if self_kv is not None:
            kh = torch.cat([self_kv[0], kh], dim=2)
            vh = torch.cat([self_kv[1], vh], dim=2)
        sa = F.scaled_dot_product_attention(qh, kh, vh, is_causal=False, dropout_p=0.0)
        y = y_step + self.drop(self.self_out(sa.transpose(1, 2).reshape(NB, 1, self.dm)))

        h2 = self.norm2(y)
        km, vm = mem_kv
        n_mem = km.shape[0]
        if n_mem == NB:
            ca = F.scaled_dot_product_attention(self._split(self.cross_q(h2)), km, vm, is_causal=False, dropout_p=0.0)
            ca_flat = ca.transpose(1, 2).reshape(NB, 1, self.dm)
        else:
            bt = NB // n_mem
            q_c = self.cross_q(h2).view(n_mem, bt, self.nhead, self.hd).transpose(1, 2)
            ca = F.scaled_dot_product_attention(q_c, km, vm, is_causal=False, dropout_p=0.0)
            ca_flat = ca.transpose(1, 2).reshape(NB, 1, self.dm)
        y = y + self.drop(self.cross_out(ca_flat))

        return y + self.drop(self.ffn(self.norm3(y))), (kh, vh)


class _ASPPBottleneck(nn.Module):
    """Multi-scale dilated context bottleneck (`1x1` + `3x3 d=1,2,3` + residual) giving `>1,400 ft` receptive
    field on `11x11..14x14` stride-32 feature maps so wide NCDs (`NORTH BEACH NCD`) unify cleanly into one box."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        mid = max(out_ch // 2, 32)
        self.proj_in = _ConvBlock(in_ch, out_ch)
        self.b0 = nn.Sequential(nn.Conv2d(out_ch, mid, 1, bias=False), nn.GroupNorm(_gn_groups(mid), mid), nn.SiLU(inplace=True))
        self.b1 = nn.Sequential(nn.Conv2d(out_ch, mid, 3, padding=1, dilation=1, bias=False), nn.GroupNorm(_gn_groups(mid), mid), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(out_ch, mid, 3, padding=2, dilation=2, bias=False), nn.GroupNorm(_gn_groups(mid), mid), nn.SiLU(inplace=True))
        self.b3 = nn.Sequential(nn.Conv2d(out_ch, mid, 3, padding=3, dilation=3, bias=False), nn.GroupNorm(_gn_groups(mid), mid), nn.SiLU(inplace=True))
        self.fuse = nn.Sequential(nn.Conv2d(mid * 4, out_ch, 1, bias=False), nn.GroupNorm(_gn_groups(out_ch), out_ch), nn.SiLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x)
        cat = torch.cat([self.b0(h), self.b1(h), self.b2(h), self.b3(h)], dim=1)
        return h + self.fuse(cat)


class ZoneSpotter(nn.Module):
    """Unified GroupNorm 3-ch 2D-Attention rotated text spotter (`ZoneSpotter`):
      - `forward_dense(x3)` -> `(dense [B, 8, ceil(H/2), ceil(W/2)], u1 [B, 32, ceil(H/2), ceil(W/2)])`
        where channels `6:8` predict the `180°` box axis `(cos 2θ, sin 2θ)`.
      - `predict_roi_delta_deg(roi_x, roi_u)` -> learned continuous `360°` residual `Δθ ∈ (-180°, 180°]`
        from shared full-res `3.0 ft/px` RoI features (`roi_ori_head`).
      - `encode_rois(roi_x, roi_u)` -> `(mem [N, 512, 256], is_code_logit [N])`
      - `decode_teacher(mem, tgt_in)` -> `logits [N, L, ATTN_VOCAB_SIZE]`
      - `decode_beam_trie(mem, trie)` + `greedy_decode_mem(mem)` -> KV-cached Trie beam + free greedy."""

    def __init__(self, width: int = DEFAULT_WIDTH, vocab_size: int = ATTN_VOCAB_SIZE):
        super().__init__()
        w = int(width)
        self.width = w
        self.feat_ch = 32
        self.dm = 256
        self.vocab_size = int(vocab_size)

        # Exact-centered stride-2 stem (`k=4, s=2, p=1` -> output k aligns to exact input 2k + 0.5!) on 3-ch `[raw, text_all, zbd]`
        self.stem = nn.Sequential(
            nn.Conv2d(SPOTTER_IN_CH, w, 4, stride=DENSE_STRIDE, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(w), w),
            nn.SiLU(inplace=True),
        )
        self.e1 = _ConvBlock(w, w)
        self.e2 = _ConvBlock(w, w * 2)
        self.e3 = _ConvBlock(w * 2, w * 4)
        self.e4 = _ConvBlock(w * 4, w * 6)
        self.bot = _ASPPBottleneck(w * 6, w * 8)
        self.d4 = _ConvBlock(w * 14, w * 4)
        self.d3 = _ConvBlock(w * 8, w * 2)
        self.d2 = _ConvBlock(w * 4, self.feat_ch)
        self.d1 = _ConvBlock(self.feat_ch + w, self.feat_ch)
        self.pool = nn.MaxPool2d(2)

        self.seg_head = nn.Sequential(
            nn.Conv2d(self.feat_ch, self.feat_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(self.feat_ch), self.feat_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.feat_ch, 2, 1),
        )
        ctx_ch = self.feat_ch + w * 2
        self.geom_head = nn.Sequential(
            nn.Conv2d(ctx_ch, w * 2, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(w * 2), w * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(w * 2, 4, 1),
        )
        self.ori_head = nn.Sequential(
            nn.Conv2d(ctx_ch, w * 2, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(w * 2), w * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(w * 2, 2, 1),
        )
        nn.init.constant_(self.seg_head[-1].bias[0], -2.5)
        nn.init.constant_(self.seg_head[-1].bias[1], -3.0)
        nn.init.zeros_(self.geom_head[-1].bias)
        nn.init.zeros_(self.ori_head[-1].bias)

        # 2D Recognizer Encoder: exact-centered `k=4, s=2, p=1` on 3-ch `[raw, text_all, mask]` + native `1x1` on `u1`
        self.rec_stem_x = nn.Sequential(
            nn.Conv2d(ROI_IN_CH, 48, 4, stride=2, padding=1, bias=False),      # (48, 32, 128)
            nn.GroupNorm(_gn_groups(48), 48),
            nn.SiLU(inplace=True),
        )
        self.rec_stem_u = nn.Sequential(
            nn.Conv2d(self.feat_ch, 16, 1, bias=False),                        # (16, 32, 128)
            nn.GroupNorm(_gn_groups(16), 16),
            nn.SiLU(inplace=True),
        )
        nn.init.constant_(self.rec_stem_u[1].weight, 0.10)
        self.rec_l1 = nn.Sequential(ResBlock(64, 96, 2), ResBlock(96, 96, 1))          # (96, 16, 64)
        self.rec_l2 = nn.Sequential(ResBlock(96, 160, (2, 1)), ResBlock(160, 160, 1))  # (160, 8, 64) -> 512 2D tokens!
        self.mem_proj = nn.Sequential(nn.Linear(160, self.dm), nn.LayerNorm(self.dm))

        # 2-Layer KV-cached Causal Cross-Attention Seq2Seq Decoder
        self.tok_emb = nn.Embedding(self.vocab_size, self.dm)
        self.pos_dec = nn.Parameter(torch.randn(1, MAX_DEC_STEPS + 2, self.dm) * 0.02)
        self.dec_layers = nn.ModuleList([
            _CrossAttnBlock(dm=self.dm, nhead=8, dff=self.dm * 2, drop=0.15) for _ in range(2)
        ])
        self.dec_norm = nn.LayerNorm(self.dm)
        self.out_proj = nn.Linear(self.dm, self.vocab_size)

        # Learned 2D Mask-Weighted `is_code_head`: separates upright zoning/height codes from street names,
        # block numbers, overlays, empty boxes, and mis-oriented boxes directly on pooled 2D memory!
        self.is_code_head = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(self.dm * 5 + 160, 160),
            nn.SiLU(inplace=True),
            nn.Linear(160, 1),
        )

        # Learned Continuous `360°` RoI Orientation Head (`K=36` circular bins + sub-bin residual in `[-5°, +5°]`):
        # shares `rec_stem_x + rec_l1 + rec_l2` full-res `3.0 ft/px` features with zero extra CNN backbone!
        self.roi_ori_head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(160 * 16 + 160, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(256, ROI_ORI_BINS * 2),
        )

    def forward_dense(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        C = x.shape[1]
        if C == 1:
            x = torch.cat([x, x, torch.zeros_like(x)], dim=1)
        elif C == 2:
            x = torch.cat([x, torch.zeros_like(x[:, :1])], dim=1)
        elif C > SPOTTER_IN_CH:
            x = x[:, :SPOTTER_IN_CH]
        H, W = x.shape[2], x.shape[3]
        if (H % DENSE_STRIDE) != 0 or (W % DENSE_STRIDE) != 0:
            x = F.pad(x, (0, W % DENSE_STRIDE, 0, H % DENSE_STRIDE))
        s1 = self.e1(self.stem(x))
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        s4 = self.e4(self.pool(s3))
        b = self.bot(self.pool(s4))
        u4 = self.d4(torch.cat([F.interpolate(b, size=s4.shape[2:], mode="bilinear", align_corners=False), s4], dim=1))
        u3 = self.d3(torch.cat([F.interpolate(u4, size=s3.shape[2:], mode="bilinear", align_corners=False), s3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[2:], mode="bilinear", align_corners=False), s1], dim=1))

        seg = self.seg_head(u1)
        u3_up = F.interpolate(u3, size=s1.shape[2:], mode="bilinear", align_corners=False)
        ctx = torch.cat([u1, u3_up], dim=1)
        geom = self.geom_head(ctx)
        ori = torch.tanh(self.ori_head(ctx))
        return torch.cat([seg, geom, ori], dim=1), u1

    @torch.no_grad()
    def forward_dense_tta4(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact 4x 90-degree equivariant dense TTA (`0, 90, 180, 270 deg`):
          - Pads odd `(H, W)` to even BEFORE rotating (`0.00 px` shift under `Conv2d(k=4, s=2, p=1)`!).
          - Un-rotates and averages the equivariant 8-ch `dense` output `(seg, dx, dy, log_w, log_h, cos 2θ, sin 2θ)`.
          - Returns `u1` strictly from `k=0` (NEVER averages oriented CNN feature channels across rotations!)."""
        H, W = x.shape[2], x.shape[3]
        if (H % DENSE_STRIDE) != 0 or (W % DENSE_STRIDE) != 0:
            x = F.pad(x, (0, W % DENSE_STRIDE, 0, H % DENSE_STRIDE))
        B, _, He, We = x.shape

        def _unrotate_dense(dk: torch.Tensor, k: int) -> torch.Tensor:
            if k == 0:
                return dk
            dr = torch.rot90(dk, -k, dims=(2, 3))
            du = dr.clone()
            if k == 1:
                du[:, 2] = -dr[:, 3]
                du[:, 3] = dr[:, 2]
                du[:, 6] = -dr[:, 6]
                du[:, 7] = -dr[:, 7]
            elif k == 2:
                du[:, 2] = -dr[:, 2]
                du[:, 3] = -dr[:, 3]
            elif k == 3:
                du[:, 2] = dr[:, 3]
                du[:, 3] = -dr[:, 2]
                du[:, 6] = -dr[:, 6]
                du[:, 7] = -dr[:, 7]
            return du

        if He == We and B <= 2:
            x4 = torch.cat([torch.rot90(x, k, dims=(2, 3)) for k in range(4)], dim=0)
            d4, u4 = self.forward_dense(x4)
            u0 = u4[:B]
            d_sum = sum(_unrotate_dense(d4[k * B : (k + 1) * B], k) for k in range(4))
            return d_sum * 0.25, u0

        d_sum = None
        u0 = None
        for k in range(4):
            dk, uk = self.forward_dense(torch.rot90(x, k, dims=(2, 3)) if k else x)
            if k == 0:
                u0 = uk
            du = _unrotate_dense(dk, k)
            d_sum = du if d_sum is None else (d_sum + du)
        assert d_sum is not None and u0 is not None
        return d_sum * 0.25, u0

    def _encode_roi_feats(self, roi_x: torch.Tensor, roi_u: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        s_x = self.rec_stem_x(roi_x)  # (N, 48, 32, 128)
        if roi_u is None or roi_u.shape[0] == 0:
            s_u = s_x.new_zeros(s_x.shape[0], 16, s_x.shape[2], s_x.shape[3])
        elif roi_u.shape[0] == s_x.shape[0]:
            s_u = self.rec_stem_u(roi_u)
        else:
            s_u_part = self.rec_stem_u(roi_u)
            s_u = torch.cat([s_u_part, s_x.new_zeros(s_x.shape[0] - roi_u.shape[0], 16, s_x.shape[2], s_x.shape[3])], dim=0)
        f = self.rec_l2(self.rec_l1(torch.cat([s_x, s_u], dim=1)))  # (N, 160, 8, 64)
        Hf, Wf = f.shape[2], f.shape[3]
        m = F.avg_pool2d(roi_x[:, -1:], kernel_size=(roi_x.shape[2] // Hf, roi_x.shape[3] // Wf), stride=(roi_x.shape[2] // Hf, roi_x.shape[3] // Wf))
        return f, m

    def _predict_roi_ori_from_feats(self, f: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f_glob = (f * m).sum(dim=(2, 3)) / m.sum(dim=(2, 3)).clamp_min(1e-3)
        fm_num = F.avg_pool2d(f * m, kernel_size=(4, 8), stride=(4, 8))
        fm_den = F.avg_pool2d(m, kernel_size=(4, 8), stride=(4, 8)).clamp_min(1e-3)
        f_grid = (fm_num / fm_den).flatten(1)
        out = self.roi_ori_head(torch.cat([f_grid, f_glob], dim=1))
        return out[:, :ROI_ORI_BINS], torch.tanh(out[:, ROI_ORI_BINS:]) * (0.5 * ROI_ORI_BIN_W)

    def _encode_roi_mem_and_code(self, f: torch.Tensor, m: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        N, _, Hf, Wf = f.shape
        mem_raw = self.mem_proj(f.flatten(2).transpose(1, 2))  # (N, Hf*Wf, dm)
        mem = mem_raw + _2d_sincos_pos_emb(Hf, Wf, self.dm, device, mem_raw.dtype)

        f_roi = (f * m).sum(dim=(2, 3)) / m.sum(dim=(2, 3)).clamp_min(1e-3)
        mem_2d = mem_raw.view(N, Hf, Wf, self.dm)
        m_2d = m.squeeze(1).unsqueeze(-1)  # (N, 8, 64, 1)

        def _mpool(ys_sl: slice, xs_sl: slice) -> torch.Tensor:
            w_sub = m_2d[:, ys_sl, xs_sl, :]
            return (mem_2d[:, ys_sl, xs_sl, :] * w_sub).sum(dim=(1, 2)) / w_sub.sum(dim=(1, 2)).clamp_min(1e-3)

        h_mid = Hf // 2
        w1, w2 = Wf // 3, (2 * Wf) // 3
        code_feat = torch.cat([
            _mpool(slice(0, h_mid), slice(None)),
            _mpool(slice(h_mid, Hf), slice(None)),
            _mpool(slice(None), slice(0, w1)),
            _mpool(slice(None), slice(w1, w2)),
            _mpool(slice(None), slice(w2, Wf)),
            f_roi,
        ], dim=1)
        is_code_logit = self.is_code_head(code_feat).squeeze(-1)
        return mem, is_code_logit

    def encode_rois_with_ori(
        self, roi_x: torch.Tensor, roi_u: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode `(N, 3, 64, 256)` + optional `(N_u, 32, 32, 128)` ->
        `(mem [N, 512, 256], is_code_logit [N], ori_logits [N, 36], ori_res_deg [N, 36])` in ONE pass."""
        f, m = self._encode_roi_feats(roi_x, roi_u)
        mem, is_code_logit = self._encode_roi_mem_and_code(f, m, roi_x.device)
        ori_logits, ori_res = self._predict_roi_ori_from_feats(f, m)
        return mem, is_code_logit, ori_logits, ori_res

    def encode_rois(self, roi_x: torch.Tensor, roi_u: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(N, 3, 64, 256)` + optional `(N_u, 32, 32, 128)` (`N_u <= N`) -> `(mem [N, 512, 256], is_code_logit [N])`."""
        f, m = self._encode_roi_feats(roi_x, roi_u)
        return self._encode_roi_mem_and_code(f, m, roi_x.device)

    @torch.no_grad()
    def predict_roi_delta_deg(self, roi_x: torch.Tensor, roi_u: torch.Tensor | None = None) -> torch.Tensor:
        """Fast batched continuous `360°` residual angle prediction `Δθ ∈ (-180°, 180°]` (skips Seq2Seq projections)."""
        f, m = self._encode_roi_feats(roi_x, roi_u)
        ori_logits, ori_res = self._predict_roi_ori_from_feats(f, m)
        return decode_roi_ori_delta_deg(ori_logits, ori_res)

    def decode_teacher(self, mem: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Parallel causal teacher-forced decoding `(N, L) -> (N, L, vocab_size)`."""
        L = tgt_in.shape[1]
        y = self.tok_emb(tgt_in) + self.pos_dec[:, :L, :]
        for blk in self.dec_layers:
            y = blk.forward_teacher(y, mem)
        return self.out_proj(self.dec_norm(y))

    def precompute_mem_kv(self, mem: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [blk.precompute_mem_kv(mem) for blk in self.dec_layers]

    def decode_step(
        self,
        tok_t: torch.Tensor,
        step_idx: int,
        mem_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        self_kvs: list[tuple[torch.Tensor, torch.Tensor] | None] | None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Incremental 1-step decoding `(N,) -> (logits [N, vocab_size], next_self_kvs)`."""
        y = self.tok_emb(tok_t).unsqueeze(1) + self.pos_dec[:, step_idx : step_idx + 1, :]
        nxt_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li, blk in enumerate(self.dec_layers):
            skv = None if self_kvs is None else self_kvs[li]
            y, skv_new = blk.forward_step(y, mem_kvs[li], skv)
            nxt_kvs.append(skv_new)
        return self.out_proj(self.dec_norm(y)).squeeze(1), nxt_kvs

    @torch.no_grad()
    def greedy_decode_mem(
        self,
        mem: torch.Tensor,
        max_steps: int = MAX_DEC_STEPS,
        mem_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[list[str], np.ndarray]:
        """Fast KV-cached batched greedy decode over encoded memory `(N, 512, 256)` with active-item compaction.
        Masks `ATTN_PAD` and `ATTN_BOS` and bounds `free_ll >= log P(EOS | BOS)` so looping garbage cannot
        produce artificially low `free_ll` (which would falsely clip `seq_llr` to `0.0`)."""
        N = mem.shape[0]
        dev = mem.device
        if N == 0:
            return [], np.empty(0, dtype=np.float64)
        cur_mem_kvs = self.precompute_mem_kv(mem) if mem_kvs is None else mem_kvs
        self_kvs = None
        active_idx = torch.arange(N, dtype=torch.long, device=dev)
        tok = torch.full((N,), ATTN_BOS, dtype=torch.long, device=dev)
        ll_tot = torch.zeros(N, dtype=torch.float32, device=dev)
        eos0_ll = torch.full((N,), -1e9, dtype=torch.float32, device=dev)
        toks_full = torch.full((N, max_steps), ATTN_EOS, dtype=torch.long, device=dev)
        steps_run = 0
        for step in range(max_steps):
            logits, self_kvs = self.decode_step(tok, step, cur_mem_kvs, self_kvs)
            lp = F.log_softmax(logits.float(), dim=-1)
            if step == 0:
                eos0_ll = lp[:, ATTN_EOS]
            lp[:, ATTN_PAD] = -1e9
            lp[:, ATTN_BOS] = -1e9
            val, nxt = lp.max(dim=-1)
            ll_tot.index_add_(0, active_idx, val)
            toks_full[active_idx, step] = nxt
            steps_run = step + 1
            keep = nxt != ATTN_EOS
            n_keep = int(keep.sum().item())
            if n_keep == 0:
                break
            if n_keep < active_idx.shape[0]:
                keep_pos = torch.nonzero(keep, as_tuple=False).squeeze(1)
                active_idx = active_idx[keep_pos]
                tok = nxt[keep_pos]
                cur_mem_kvs = [(k.index_select(0, keep_pos), v.index_select(0, keep_pos)) for k, v in cur_mem_kvs]
                if self_kvs is not None:
                    self_kvs = [(k.index_select(0, keep_pos), v.index_select(0, keep_pos)) for k, v in self_kvs]
            else:
                tok = nxt
        arr = toks_full[:, :steps_run].cpu().numpy() if steps_run else np.empty((N, 0), dtype=np.int64)
        best_ll = torch.maximum(ll_tot, eos0_ll).cpu().numpy().astype(np.float64)
        return [decode_tokens(row) for row in arr], best_ll

    @torch.no_grad()
    def score_forced_mem(self, mem_1: torch.Tensor, token_lists: list[list[int]]) -> list[float]:
        """Exact teacher-forced sequence log-likelihood `log P(toks + EOS | mem_1)` for 1 RoI `(1, S, dm)`."""
        if not token_lists:
            return []
        dev = mem_1.device
        M = len(token_lists)
        L = min(MAX_DEC_STEPS, max(len(t) for t in token_lists) + 1)
        tin = np.full((M, L), ATTN_PAD, dtype=np.int64)
        tout = np.full((M, L), ATTN_PAD, dtype=np.int64)
        for i, tl in enumerate(token_lists):
            t_c = tl[: L - 1]
            tin[i, 0] = ATTN_BOS
            if t_c:
                tin[i, 1 : 1 + len(t_c)] = t_c
                tout[i, : len(t_c)] = t_c
            tout[i, len(t_c)] = ATTN_EOS
        logits = self.decode_teacher(mem_1.expand(M, -1, -1), torch.from_numpy(tin).to(dev))
        lp = F.log_softmax(logits.float(), dim=-1)
        tgt_t = torch.from_numpy(tout).to(dev)
        mask = tgt_t != ATTN_PAD
        gathered = lp.gather(-1, tgt_t.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        return (gathered * mask.float()).sum(dim=1).cpu().tolist()

    @torch.no_grad()
    def decode_beam_trie(
        self,
        mem: torch.Tensor,
        trie: EraTrie,
        beam_trie: int = 6,
        top_fin: int = 12,
        mem_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> list[list[tuple[float, tuple[int, ...], int]]]:
        """Single batched KV-cached Trie-constrained beam search over `mem (N, 512, 256)` with active-beam
        compaction (step 0 runs `N` instead of `N*Bt`, and finished beams/items drop out immediately) and a
        separate `top_fin=12` finished buffer so completed short prefixes (`R-1`, `C-3`, `HAIGHT`) NEVER evict
        unfinished longer extensions (`R-1-D`, `HAIGHT NCD`). Returns `trie_finished_per_item`."""
        N = mem.shape[0]
        dev = mem.device
        if N == 0:
            return []

        base_mem_kvs = self.precompute_mem_kv(mem) if mem_kvs is None else mem_kvs
        trans = trie.transitions
        v_toks = trie.valid_toks
        Bt = beam_trie
        trie_fin: list[list[tuple[float, tuple[int, ...], int]]] = [[] for _ in range(N)]

        # Step 0 runs 1 root beam per item (batch size N, Bt=1); steps 1+ share mem_kv across Bt beams
        # per active item (zero Bt-fold mem_kv duplication!) and drop finished items from cur_mem_kvs.
        act_item_ids = list(range(N))
        act_scores = np.zeros((N, 1), dtype=np.float64)
        act_nodes = np.zeros((N, 1), dtype=np.int32)
        act_seqs: list[list[tuple[int, ...]]] = [[()] for _ in range(N)]
        cur_mem_kvs = base_mem_kvs
        cur_self_kvs = None
        tok_t = torch.full((N,), ATTN_BOS, dtype=torch.long, device=dev)

        for step in range(trie.max_len):
            n_act = len(act_item_ids)
            if n_act == 0:
                break
            cur_bt = act_nodes.shape[1]
            logits, self_kvs_out = self.decode_step(tok_t, step, cur_mem_kvs, cur_self_kvs)
            lp = F.log_softmax(logits.float(), dim=-1).view(n_act, cur_bt, self.vocab_size).cpu().numpy()

            nxt_item_ids: list[int] = []
            keep_mem_pos: list[int] = []
            nxt_scores_rows: list[list[float]] = []
            nxt_nodes_rows: list[list[int]] = []
            nxt_seqs_rows: list[list[tuple[int, ...]]] = []
            nxt_toks_flat: list[int] = []
            parent_slots: list[int] = []

            for loc_i, orig_i in enumerate(act_item_ids):
                cands_act: list[tuple[float, int, int, int]] = []
                for b in range(cur_bt):
                    nd = int(act_nodes[loc_i, b])
                    if nd < 0:
                        continue
                    sc_b = float(act_scores[loc_i, b])
                    lp_b = lp[loc_i, b]
                    row_tr = trans[nd]
                    seq_b = act_seqs[loc_i][b]
                    for tk in v_toks[nd]:
                        nxt_nd = int(row_tr[tk])
                        n_sc = sc_b + float(lp_b[tk])
                        if nxt_nd <= -2:
                            trie_fin[orig_i].append((n_sc, seq_b, -(nxt_nd + 2)))
                        else:
                            cands_act.append((n_sc, nxt_nd, b, tk))
                if len(trie_fin[orig_i]) > top_fin * 2:
                    trie_fin[orig_i].sort(key=lambda x: -x[0])
                    trie_fin[orig_i] = trie_fin[orig_i][:top_fin]
                if not cands_act:
                    continue
                cands_act.sort(key=lambda x: -x[0])
                top_c = cands_act[:Bt]
                nxt_item_ids.append(orig_i)
                keep_mem_pos.append(loc_i)
                sc_row = [-1e9] * Bt
                nd_row = [-1] * Bt
                sq_row: list[tuple[int, ...]] = [() for _ in range(Bt)]
                base_slot = loc_i * cur_bt
                for nb_i, (n_sc, n_nd, pb, tk) in enumerate(top_c):
                    sc_row[nb_i] = n_sc
                    nd_row[nb_i] = n_nd
                    sq_row[nb_i] = act_seqs[loc_i][pb] + (tk,)
                    nxt_toks_flat.append(tk)
                    parent_slots.append(base_slot + pb)
                for _ in range(len(top_c), Bt):
                    nxt_toks_flat.append(ATTN_PAD)
                    parent_slots.append(base_slot)
                nxt_scores_rows.append(sc_row)
                nxt_nodes_rows.append(nd_row)
                nxt_seqs_rows.append(sq_row)

            act_item_ids = nxt_item_ids
            if not act_item_ids or step + 1 >= trie.max_len:
                break
            act_scores = np.asarray(nxt_scores_rows, dtype=np.float64)
            act_nodes = np.asarray(nxt_nodes_rows, dtype=np.int32)
            act_seqs = nxt_seqs_rows
            p_idx_t = torch.tensor(parent_slots, dtype=torch.long, device=dev)
            cur_self_kvs = [(k.index_select(0, p_idx_t), v.index_select(0, p_idx_t)) for k, v in self_kvs_out]
            if len(keep_mem_pos) < n_act:
                m_idx_t = torch.tensor(keep_mem_pos, dtype=torch.long, device=dev)
                cur_mem_kvs = [(k.index_select(0, m_idx_t), v.index_select(0, m_idx_t)) for k, v in cur_mem_kvs]
            tok_t = torch.tensor(nxt_toks_flat, dtype=torch.long, device=dev)

        for i in range(N):
            trie_fin[i].sort(key=lambda x: -x[0])
            trie_fin[i] = trie_fin[i][:top_fin]
        return trie_fin


# ---------------------------------------------------------------------------
# Proposal extraction from unified dense 8-ch predictions
# ---------------------------------------------------------------------------


def extract_proposals(
    dense_8ch: np.ndarray,
    prob_thr: float = 0.35,
    min_core_px: int = 3,
    dense_stride: int = DENSE_STRIDE,
) -> list[dict]:
    """Extract oriented box proposals (in full-res `3.0 ft/px` `(cx_px, cy_px)` coordinates) from stride-2
    dense 8-ch `ZoneSpotter` predictions (`6.0 ft/px`), storing `det_logit = 0.5*(box_logit + core_logit)`
    for nested-OOF calibration."""
    H, W = dense_8ch.shape[1], dense_8ch.shape[2]
    if H == 0 or W == 0:
        return []
    box_l = dense_8ch[0]
    core_l = dense_8ch[1]
    p_box = _sigmoid(box_l)
    p_core = _sigmoid(core_l)
    if float(p_core.max()) <= prob_thr:
        return []

    core_bin = ((p_core > prob_thr) & (p_box > prob_thr)).astype(np.uint8)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(core_bin, connectivity=8)
    if n_cc <= 1:
        return []

    raw_props: list[dict] = []
    scale_full_px = OFFSET_SCALE_FT / DETECT_FT_PER_PX
    s_f = float(dense_stride)
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_core_px:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        ly, lx = np.nonzero(lab[y0 : y0 + bh_c, x0 : x0 + bw_c] == cid)
        ys = ly + y0
        xs = lx + x0
        w_pix = p_core[ys, xs].astype(np.float64)
        w_sum = max(float(w_pix.sum()), 1e-6)
        xs_full = (xs.astype(np.float64) + 0.5) * s_f - 0.5
        ys_full = (ys.astype(np.float64) + 0.5) * s_f - 0.5
        cx = float(((xs_full + dense_8ch[2, ys, xs] * scale_full_px) * w_pix).sum() / w_sum)
        cy = float(((ys_full + dense_8ch[3, ys, xs] * scale_full_px) * w_pix).sum() / w_sum)
        lw = float(np.clip((dense_8ch[4, ys, xs] * w_pix).sum() / w_sum, -2.4, 2.0))
        lh = float(np.clip((dense_8ch[5, ys, xs] * w_pix).sum() / w_sum, -1.6, 2.0))
        w_ft = float(np.clip(BOX_W_REF_FT * math.exp(lw), 24.0, 1600.0))
        h_ft = float(np.clip(BOX_H_REF_FT * math.exp(lh), 24.0, 600.0))
        c2 = float((dense_8ch[6, ys, xs] * w_pix).sum() / w_sum)
        s2 = float((dense_8ch[7, ys, xs] * w_pix).sum() / w_sum)
        ang_deg = 0.5 * math.degrees(math.atan2(s2, c2))
        oc = min(1.0, math.hypot(c2, s2))
        b_log = float(box_l[ys, xs].mean())
        c_log = float(core_l[ys, xs].max())
        raw_props.append({
            "cx_px": cx, "cy_px": cy, "w_ft": w_ft, "h_ft": h_ft,
            "angle_deg": ang_deg, "orient_conf": oc,
            "box_logit": b_log, "core_logit": c_log,
            "det_logit": 0.5 * b_log + 0.5 * c_log,
            "det_score": float(0.5 * p_box[ys, xs].mean() + 0.5 * float(p_core[ys, xs].max())),
            "ys": ys, "xs": xs,
        })

    if len(raw_props) <= 1:
        for p in raw_props:
            p.pop("ys", None); p.pop("xs", None)
        return raw_props

    # Merge split cores that vote for the SAME physical box (`iou >= 0.40` or `iomin >= 0.60`)
    raw_props.sort(key=lambda d: -d["det_logit"])
    merged: list[dict] = []
    used = [False] * len(raw_props)
    for i in range(len(raw_props)):
        if used[i]:
            continue
        pi = raw_props[i]
        group_ys = [pi["ys"]]
        group_xs = [pi["xs"]]
        used[i] = True
        for j in range(i + 1, len(raw_props)):
            if used[j]:
                continue
            pj = raw_props[j]
            iou, iomin = obb_overlap(
                pi["cx_px"] * DETECT_FT_PER_PX, -pi["cy_px"] * DETECT_FT_PER_PX, pi["w_ft"], pi["h_ft"], pi["angle_deg"],
                pj["cx_px"] * DETECT_FT_PER_PX, -pj["cy_px"] * DETECT_FT_PER_PX, pj["w_ft"], pj["h_ft"], pj["angle_deg"],
            )
            if iou >= 0.40:
                group_ys.append(pj["ys"])
                group_xs.append(pj["xs"])
                used[j] = True
        if len(group_ys) == 1:
            merged.append({k: v for k, v in pi.items() if k not in ("ys", "xs")})
        else:
            ys = np.concatenate(group_ys)
            xs = np.concatenate(group_xs)
            w_pix = p_core[ys, xs].astype(np.float64)
            w_sum = max(float(w_pix.sum()), 1e-6)
            xs_full = (xs.astype(np.float64) + 0.5) * s_f - 0.5
            ys_full = (ys.astype(np.float64) + 0.5) * s_f - 0.5
            cx = float(((xs_full + dense_8ch[2, ys, xs] * scale_full_px) * w_pix).sum() / w_sum)
            cy = float(((ys_full + dense_8ch[3, ys, xs] * scale_full_px) * w_pix).sum() / w_sum)
            lw = float(np.clip((dense_8ch[4, ys, xs] * w_pix).sum() / w_sum, -2.4, 2.0))
            lh = float(np.clip((dense_8ch[5, ys, xs] * w_pix).sum() / w_sum, -1.6, 2.0))
            c2 = float((dense_8ch[6, ys, xs] * w_pix).sum() / w_sum)
            s2 = float((dense_8ch[7, ys, xs] * w_pix).sum() / w_sum)
            ang_m = 0.5 * math.degrees(math.atan2(s2, c2))
            oc = min(1.0, math.hypot(c2, s2))
            b_log = float(box_l[ys, xs].mean())
            c_log = float(core_l[ys, xs].max())
            merged.append({
                "cx_px": cx, "cy_px": cy,
                "w_ft": float(np.clip(BOX_W_REF_FT * math.exp(lw), 24.0, 1600.0)),
                "h_ft": float(np.clip(BOX_H_REF_FT * math.exp(lh), 24.0, 600.0)),
                "angle_deg": ang_m,
                "orient_conf": oc,
                "box_logit": b_log, "core_logit": c_log,
                "det_logit": 0.5 * b_log + 0.5 * c_log,
                "det_score": float(0.5 * p_box[ys, xs].mean() + 0.5 * float(p_core[ys, xs].max())),
            })
    merged.sort(key=lambda d: -d["det_logit"])
    return merged
