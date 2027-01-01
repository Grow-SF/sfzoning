"""Single-stage FrameNet: compact 5-level BN+ReLU U-Net with axial row/column strip context (~527K params).

Replaces the legacy 3-stage pipeline (frozen DINOv2 ViT-B/14 -> streaming 3072x3072 PCA reducer -> per-page feature
cache -> Conv2d heads) with a single pure-PyTorch model trained locally from scratch on the labelled pages.  Zero
external checkpoints, zero PCA, and zero on-disk feature cache.

Input: 6 physical channels on a canonical landscape `(IN_H, IN_W) = (384, 512)` grid (portrait pages are transposed
before the network and their output logits transposed back):
  0  ink_mean   area-averaged ink `(1 - lum)`
  1  ink_max    block-max ink (preserves 1-px frame rules and fine box outlines)
  2  ink_std    2x local ink standard deviation (separates crisp text/hatching from uniform fills)
  3  grad_hf    high-frequency spatial gradient density at 2x grid (preserves scale bars & compass ticks)
  4  dy_edge    distance to nearest top/bottom page edge in [0, 0.5]
  5  dx_edge    distance to nearest left/right page edge in [0, 0.5]

Output: `(CLASSES, OUT_H, OUT_W) = (3, 96, 128)` logits for classes `0 = map`, `1 = outside frame`, `2 = removed
interior block`, evaluated with 4-way flip test-time augmentation across `MODEL_SEEDS` independently trained seeds.
"""
from __future__ import annotations

import concurrent.futures
import gc
import logging
from collections.abc import Sequence

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sfzmaps.frame import data

log = logging.getLogger(__name__)

CLASSES = 3
IN_H, IN_W = 384, 512
OUT_STRIDE = 4
OUT_H, OUT_W = IN_H // OUT_STRIDE, IN_W // OUT_STRIDE
IN_CHANNELS = 6
MODEL_CHANNELS = (16, 32, 48, 64, 96)

MODEL_SEEDS = (0, 1)
OOF_SEED = 0                 # single seed per CV fold suffices to fit the 5 scalar calibration params
EPOCHS = 240
BATCH_SIZE = 14
LR = 3e-3
ETA_MIN = 1e-4
WEIGHT_DECAY = 3e-4
DICE_WEIGHT = 0.25
WEIGHT_FLOOR = 0.1           # a cell's weight is this plus its mean ink: blank paper still counts, ink counts more
PREFETCH_WORKERS = 4


def _empty_mps_cache(device: str) -> None:
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def _sync_device(device: str) -> None:
    if device == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _lum(sid: data.SheetId) -> np.ndarray:
    return data.load_luminance(data.page_path(*sid, work=data.WORK))


def make_input_cpu(lum: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """CPU half of input preparation: `(ink_mean, ink_std, grad_hf, ink_u8, transposed)` from Rec. 601 `lum`."""
    transposed = lum.shape[0] > lum.shape[1]
    if transposed:
        lum = lum.T
    ink = np.ascontiguousarray(1.0 - lum, dtype=np.float32)
    ink_mean = cv2.resize(ink, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    ink_sq = cv2.resize(ink * ink, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    ink_std = np.sqrt(np.maximum(0.0, ink_sq - ink_mean * ink_mean)).astype(np.float32)
    ink_2x = cv2.resize(ink, (IN_W * 2, IN_H * 2), interpolation=cv2.INTER_AREA)
    gx = np.abs(np.diff(ink_2x, axis=1, prepend=ink_2x[:, :1]))
    gy = np.abs(np.diff(ink_2x, axis=0, prepend=ink_2x[:1, :]))
    grad_hf = cv2.resize(np.minimum(1.0, (gx + gy) * 1.5), (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    ink_u8 = np.clip(np.rint(ink * 255.0), 0, 255).astype(np.uint8)
    return ink_mean, ink_std, grad_hf, ink_u8, transposed


def _edge_coords() -> tuple[np.ndarray, np.ndarray]:
    y = (np.arange(IN_H, dtype=np.float32) + 0.5) / IN_H
    x = (np.arange(IN_W, dtype=np.float32) + 0.5) / IN_W
    dy = np.broadcast_to(np.minimum(y, 1.0 - y)[:, None], (IN_H, IN_W))
    dx = np.broadcast_to(np.minimum(x, 1.0 - x)[None, :], (IN_H, IN_W))
    return dy, dx


_DY_EDGE, _DX_EDGE = _edge_coords()


@torch.no_grad()
def finish_input(ink_mean: np.ndarray, ink_std: np.ndarray, grad_hf: np.ndarray, ink_u8: np.ndarray,
                 device: str = "cpu") -> np.ndarray:
    """Finish the `(IN_CHANNELS, IN_H, IN_W)` float32 input tensor via block max-pool on `device`."""
    t = torch.from_numpy(ink_u8)[None, None].to(device=device, dtype=torch.float32) * (1.0 / 255.0)
    ink_max = F.adaptive_max_pool2d(t, (IN_H, IN_W))[0, 0].cpu().numpy()
    del t
    return np.stack([ink_mean, ink_max, ink_std * 2.0, grad_hf, _DY_EDGE, _DX_EDGE], axis=0).astype(np.float32, copy=True)


def make_input(lum: np.ndarray, device: str = "cpu") -> tuple[np.ndarray, bool]:
    """`(feat (6, IN_H, IN_W) float32, transposed)` for a single page luminance."""
    ink_mean, ink_std, grad_hf, ink_u8, transposed = make_input_cpu(lum)
    return finish_input(ink_mean, ink_std, grad_hf, ink_u8, device), transposed


def make_targets(cls: np.ndarray, lum: np.ndarray, transposed: bool) -> tuple[np.ndarray, np.ndarray]:
    """`(shares (CLASSES, OUT_H, OUT_W) float32, weight (OUT_H, OUT_W) float32)` on the canonical output grid."""
    if transposed:
        cls = cls.T
        lum = lum.T
    shares = np.stack([
        cv2.resize((cls == k).astype(np.float32), (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        for k in range(CLASSES)
    ]).astype(np.float32)
    ink = cv2.resize((1.0 - lum).astype(np.float32), (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    return shares, (WEIGHT_FLOOR + ink).astype(np.float32)


def _block(ci: int, co: int, stride: int = 1, drop: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
        nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
    ]
    if drop > 0:
        layers.append(nn.Dropout2d(drop))
    return nn.Sequential(*layers)


class AxialContext(nn.Module):
    """Row + column mean/max strip pooling plus global pooling so straight page borders span the whole page."""

    def __init__(self, c: int):
        super().__init__()
        mid = max(16, c // 4)
        self.row_p = nn.Sequential(nn.Conv2d(c * 2, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.col_p = nn.Sequential(nn.Conv2d(c * 2, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.glb_p = nn.Sequential(nn.Conv2d(c, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True))
        self.fuse = nn.Sequential(nn.Conv2d(c + 3 * mid, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        r = self.row_p(torch.cat([x.mean(dim=3, keepdim=True), x.amax(dim=3, keepdim=True)], dim=1)).expand(-1, -1, h, w)
        c = self.col_p(torch.cat([x.mean(dim=2, keepdim=True), x.amax(dim=2, keepdim=True)], dim=1)).expand(-1, -1, h, w)
        g = self.glb_p(x.mean(dim=(2, 3), keepdim=True)).expand(-1, -1, h, w)
        return self.fuse(torch.cat([x, r, c, g], dim=1))


class FrameNet(nn.Module):
    """Compact 5-level BN+ReLU U-Net with axial strip context (~527K params).

    Input: `(N, 6, 384, 512)` -> Output: `(N, 3, 96, 128)` class logits.
    """

    def __init__(self, ch: Sequence[int] = MODEL_CHANNELS):
        super().__init__()
        self.d1 = _block(IN_CHANNELS, ch[0], stride=2)       # 1/2 (192x256)
        self.d2 = _block(ch[0], ch[1], stride=2)             # 1/4 (96x128)
        self.d3 = _block(ch[1], ch[2], stride=2)             # 1/8 (48x64)
        self.d4 = _block(ch[2], ch[3], stride=2, drop=0.10)  # 1/16 (24x32)
        self.ax4 = AxialContext(ch[3])
        self.d5 = _block(ch[3], ch[4], stride=2, drop=0.15)  # 1/32 (12x16)
        self.ax5 = AxialContext(ch[4])
        self.u4 = _block(ch[4] + ch[3], ch[3], drop=0.10)
        self.u3 = _block(ch[3] + ch[2], ch[2])
        self.u2 = _block(ch[2] + ch[1], ch[1])
        self.head = nn.Conv2d(ch[1], CLASSES, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.d1(x)
        s2 = self.d2(s1)
        s3 = self.d3(s2)
        s4 = self.ax4(self.d4(s3))
        b = self.ax5(self.d5(s4))
        u4 = self.u4(torch.cat([F.interpolate(b, size=s4.shape[-2:], mode="bilinear", align_corners=False), s4], dim=1))
        u3 = self.u3(torch.cat([F.interpolate(u4, size=s3.shape[-2:], mode="bilinear", align_corners=False), s3], dim=1))
        u2 = self.u2(torch.cat([F.interpolate(u3, size=s2.shape[-2:], mode="bilinear", align_corners=False), s2], dim=1))
        return self.head(u2)


def new_model() -> FrameNet:
    return FrameNet()


def _augment(x: torch.Tensor, sh: torch.Tensor, wt: torch.Tensor,
             rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if rng.random() < 0.5:
        x, sh, wt = x.flip(-1), sh.flip(-1), wt.flip(-1)
    if rng.random() < 0.5:
        x, sh, wt = x.flip(-2), sh.flip(-2), wt.flip(-2)
    if rng.random() < 0.7:
        n = x.shape[0]
        ang = rng.uniform(-0.06, 0.06, size=n)
        sc = rng.uniform(0.93, 1.07, size=n)
        tx = rng.uniform(-0.04, 0.04, size=n)
        ty = rng.uniform(-0.04, 0.04, size=n)
        c, s = np.cos(ang) * sc, np.sin(ang) * sc
        theta = np.zeros((n, 2, 3), dtype=np.float32)
        theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = c, -s, tx
        theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = s, c, ty
        theta_t = torch.from_numpy(theta).to(x.device)
        gx = F.affine_grid(theta_t, x.size(), align_corners=False)
        go = F.affine_grid(theta_t, sh.size(), align_corners=False)
        x_ink = F.grid_sample(x[:, :4], gx, mode="bilinear", padding_mode="border", align_corners=False)
        x = torch.cat([x_ink, x[:, 4:]], dim=1)
        sh = F.grid_sample(sh, go, mode="bilinear", padding_mode="border", align_corners=False)
        wt = F.grid_sample(wt[:, None], go, mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0]
    if rng.random() < 0.7:
        x = x.clone()
        gamma = float(np.exp(rng.uniform(-0.3, 0.3)))
        scale = float(rng.uniform(0.85, 1.15))
        x[:, :2] = (x[:, :2].clamp(0.0, 1.0) ** gamma * scale).clamp(0.0, 1.0)
        x[:, 2:4] = (x[:, 2:4] * scale).clamp(0.0, 1.0)
    return x, sh, wt


def _loss_fn(out: torch.Tensor, sh: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    """Ink-weighted soft-target cross-entropy + symmetric macro SoftDice over all 3 classes."""
    log_p = F.log_softmax(out, dim=1)
    ce = (-(sh * log_p).sum(1) * wt).sum() / wt.sum().clamp(min=1.0)
    p = log_p.exp()
    w = wt[:, None]
    inter = (p * sh * w).sum(dim=(0, 2, 3))
    denom = ((p + sh) * w).sum(dim=(0, 2, 3))
    dice = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return ce + DICE_WEIGHT * dice


def train_model(xs: Sequence[np.ndarray], targets: Sequence[tuple[np.ndarray, np.ndarray]], seed: int, device: str,
                epochs: int = EPOCHS) -> FrameNet:
    """Train one `FrameNet` seed on `xs` and `targets` on `device`; returns the model in eval mode on cpu."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 100)
    model = new_model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=ETA_MIN)

    X_all = torch.from_numpy(np.stack(xs)).to(device)
    SH_all = torch.from_numpy(np.stack([t[0] for t in targets])).to(device)
    WT_all = torch.from_numpy(np.stack([t[1] for t in targets])).to(device)
    n = len(xs)
    if n < 2:
        raise ValueError(f"train_model requires at least 2 training pages (got {n})")
    n_batches = max(1, round(n / BATCH_SIZE))

    model.train()
    for ep in range(epochs):
        perm = rng.permutation(n)
        for batch in np.array_split(perm, n_batches):
            idx = torch.from_numpy(batch).to(device)
            xb, shb, wtb = _augment(X_all[idx], SH_all[idx], WT_all[idx], rng)
            opt.zero_grad(set_to_none=True)
            loss = _loss_fn(model(xb), shb, wtb)
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 30 == 0:
            _sync_device(device)
    _sync_device(device)
    del X_all, SH_all, WT_all, opt, sched
    model.eval().to("cpu")
    _empty_mps_cache(device)
    return model


@torch.no_grad()
def predict_logits(models: Sequence[FrameNet], x_np: np.ndarray, transposed: bool, device: str) -> np.ndarray:
    """Float32 `(len(models), CLASSES, rows, cols)` logits from 4-way flip TTA; `models` are assumed on `device`."""
    x = torch.from_numpy(x_np)[None].to(device)
    xb = torch.cat([x, x.flip(-1), x.flip(-2), x.flip(-1, -2)], dim=0)
    zs = []
    for m in models:
        zb = m(xb)
        z = ((zb[0] + zb[1].flip(-1) + zb[2].flip(-2) + zb[3].flip(-1, -2)) * 0.25).cpu().numpy().astype(np.float32)
        if transposed:
            z = np.ascontiguousarray(z.transpose(0, 2, 1))
        zs.append(z)
    return np.stack(zs, axis=0)


def _prep_page_cpu(sid: data.SheetId) -> tuple[data.SheetId, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    ink_mean, ink_std, grad_hf, ink_u8, transposed = make_input_cpu(_lum(sid))
    return sid, ink_mean, ink_std, grad_hf, ink_u8, transposed


def predict_pages(sids: Sequence[data.SheetId], models: Sequence[FrameNet], device: str) -> dict[data.SheetId, np.ndarray]:
    """Run 4-thread CPU-prefetched `FrameNet` inference on `device` over `sids`, returning `{sid: (seeds, 3, r, c)}`."""
    sids = list(sids)
    if not sids:
        return {}
    dev_models = [m.eval().to(device) for m in models]
    out: dict[data.SheetId, np.ndarray] = {}
    try:
        workers = min(PREFETCH_WORKERS, len(sids))
        if workers <= 1:
            for sid in sids:
                _, im, is_, gh, iu8, tr = _prep_page_cpu(sid)
                x = finish_input(im, is_, gh, iu8, device)
                out[sid] = predict_logits(dev_models, x, tr, device)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                it = iter(sids)
                pending: list[concurrent.futures.Future] = []
                for _ in range(workers):
                    pending.append(ex.submit(_prep_page_cpu, next(it)))
                while pending:
                    fut = pending.pop(0)
                    try:
                        nxt = next(it)
                    except StopIteration:
                        pass
                    else:
                        pending.append(ex.submit(_prep_page_cpu, nxt))
                    sid, im, is_, gh, iu8, tr = fut.result()
                    x = finish_input(im, is_, gh, iu8, device)
                    out[sid] = predict_logits(dev_models, x, tr, device)
        _sync_device(device)
    finally:
        for m in dev_models:
            m.to("cpu")
        gc.collect()
        _empty_mps_cache(device)
    return out


# ---- probabilities and upsampling to full page resolution ----


def combine(zs: Sequence[np.ndarray], temperature: float) -> np.ndarray:
    """Mean over `zs` of `softmax(z / temperature)` along axis 0, float32 `(CLASSES, ...)`."""
    inv_t = np.float32(1.0 / float(temperature))
    total: np.ndarray | None = None
    for z in zs:
        e = np.asarray(z, dtype=np.float32) * inv_t
        e -= e.max(axis=0, keepdims=True)
        np.exp(e, out=e)
        e /= e.sum(axis=0, keepdims=True)
        if total is None:
            total = e
        else:
            total += e
    total /= np.float32(len(zs))
    return total


def page_logits(z: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinearly upsample `(CLASSES, rows, cols)` logits to `(CLASSES, *shape)` float32."""
    t = torch.from_numpy(np.ascontiguousarray(z, np.float32))[None]
    return F.interpolate(t, size=shape, mode="bilinear", align_corners=False)[0].numpy()


def sample_page_logits(zs: Sequence[np.ndarray], shape: tuple[int, int], idx: np.ndarray) -> np.ndarray:
    """Bilinearly sample `zs` at flat pixel indices `idx` of a page with `shape=(h, w)`.

    Returns float32 `(len(zs), CLASSES, len(idx))` matching `page_logits(..., shape).reshape(CLASSES, -1)[:, idx]`
    without allocating full-page `(CLASSES, h, w)` upsampled arrays.
    """
    h, w = int(shape[0]), int(shape[1])
    rows, cols = zs[0].shape[1], zs[0].shape[2]
    idx = np.asarray(idx, dtype=np.int64)
    ys, xs = np.divmod(idx, w)
    # Match F.interpolate(..., mode="bilinear", align_corners=False): src = (dst + 0.5) * (in_size / out_size) - 0.5
    sx = np.clip((xs.astype(np.float32) + 0.5) * (cols / w) - 0.5, 0.0, cols - 1.0)
    sy = np.clip((ys.astype(np.float32) + 0.5) * (rows / h) - 0.5, 0.0, rows - 1.0)
    gx = (2.0 * sx + 1.0) / cols - 1.0
    gy = (2.0 * sy + 1.0) / rows - 1.0
    grid_t = torch.from_numpy(np.stack([gx, gy], axis=-1))[None, None]
    out = np.empty((len(zs), CLASSES, len(idx)), dtype=np.float32)
    for k, z in enumerate(zs):
        t = torch.from_numpy(np.ascontiguousarray(z, np.float32))[None]
        s = F.grid_sample(t, grid_t, mode="bilinear", padding_mode="border", align_corners=False)
        out[k] = s[0, :, 0, :].numpy()
    return out
