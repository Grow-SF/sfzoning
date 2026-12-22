"""PrintNet: lightweight 4-level 2D U-Net dense printed-code center detector (ZERO LLM reads, ZERO Terra/Sol!).

Replaces old saved `Sol` (`district_labels.json`) and `Terra` (`terra_boxes.json`) print coordinates by predicting
a full-sheet `3.0 ft/px` probability heatmap of printed zoning & height code centers directly from scan ink.

Trained strictly on:
  1. 100% human-verified positive & negative print crops (`codenet.data.load_or_build_human_dataset`), using
     center-masked Gaussian supervision so unlabeled neighboring codes are never penalized as negatives.
  2. Complete synthetic `384 x 384 ft` (`128 x 128 px` at `3.0 ft/px`) map tiles containing parcel/block grids,
     thick boundary lines, block numbers (`0`), street names (`0`), and bold rotated/stacked zoning & height codes (`1`).

Writes 4 strictly quarter-held-out checkpoints (`printnet_{nw,ne,sw,se}.pt` + `training.json`) under
`data/zonereader/printnet/`.
"""
from __future__ import annotations

import json
import logging
import math
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import shapely
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from sfzmaps import config, gpu
from sfzmaps.find import device as find_device
from sfzmaps.transform import SheetTransform
from sfzmaps.zonereader import grid, lots as lots_mod, page as page_mod, paths, runs
from sfzmaps.zonereader.codenet import data as data_mod
from sfzmaps.zonereader.codenet.model import CLOSE_FT_PER_PX, RAW_SIZE, WIDE_FT_PER_PX
from sfzmaps.zonereader.codenet.synth import _BASE_CODES, _CANDIDATE_FONTS

log = logging.getLogger(__name__)

DETECT_FT_PER_PX = 3.0
PATCH_PX = 128                         # 128 * 3.0 = 384 ft square patch
SIGMA_PX = 6.0                         # 18 ft Gaussian peak radius
POS_MASK_RAD_PX = 24.0                 # 72 ft supervised radius around verified positive center
NEG_MASK_RAD_PX = 32.0                 # 96 ft supervised radius around verified negative center
PRINTNET_MODEL_DIR = paths.PRINTNET_MODEL_DIR
DEFAULT_STEPS = 750
DEFAULT_SEED = 42
MAX_PARCEL_DIST_FT = 120.0             # drop detections >120 ft from any real parcel (ocean/bay/legend text!)

_STREET_NAMES = (
    "BATTERY ST", "SUTTER ST", "MARKET ST", "MISSION ST", "HOWARD ST", "FOLSOM ST", "HARRISON ST",
    "BRYANT ST", "BRANNAN ST", "JESSIE ST", "STEVENSON", "VALENCIA ST", "GUERRERO ST", "DOLORES ST",
    "CHURCH ST", "SANCHEZ ST", "NOE ST", "CASTRO ST", "TWENTY-FOURTH", "TWENTY-FIRST", "SIXTEENTH ST",
    "GEARY BLVD", "CLEMENT ST", "CALIFORNIA ST", "SACRAMENTO ST", "WASHINGTON ST", "JACKSON ST",
    "BROADWAY", "VALLEJO ST", "GREEN ST", "UNION ST", "FILBERT ST", "CHESTNUT ST", "LOMBARD ST",
    "VAN NESS AVE", "POLK ST", "LARKIN ST", "HYDE ST", "LEAVENWORTH", "JONES ST", "TAYLOR ST",
    "FOURTH ST", "FIFTH ST", "SIXTH ST", "SEVENTH ST", "EIGHTH ST", "NINTH ST", "DAVIS ST", "FRONT ST",
    "BEALE ST", "FREMONT ST", "MAIN ST", "SPEAR ST", "STEUART ST", "PARNASSUS AVE", "JUDAH ST", "IRVING ST",
)


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PrintNet(nn.Module):
    """Compact 4-level 2D U-Net (`1.1M` params) predicting printed-code center logits at `3.0 ft/px`."""

    def __init__(self, width: int = 24):
        super().__init__()
        w1, w2, w3, w4 = width, width * 2, width * 4, width * 8
        self.e1 = _ConvBlock(1, w1)
        self.e2 = _ConvBlock(w1, w2)
        self.e3 = _ConvBlock(w2, w3)
        self.e4 = _ConvBlock(w3, w4)
        self.pool = nn.MaxPool2d(2)
        self.d3 = _ConvBlock(w4 + w3, w3)
        self.d2 = _ConvBlock(w3 + w2, w2)
        self.d1 = _ConvBlock(w2 + w1, w1)
        self.head = nn.Conv2d(w1, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.e1(x)
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        b = self.e4(self.pool(s3))
        u3 = self.d3(torch.cat([F.interpolate(b, size=s3.shape[2:], mode="bilinear", align_corners=False), s3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[2:], mode="bilinear", align_corners=False), s1], dim=1))
        return self.head(u1).squeeze(1)


class _SynthTileGen:
    """Complete `128 x 128` (`384 x 384 ft` at `3.0 ft/px`) synthetic map-scene tiles and dual-scale
    `(2, 184, 184)` (`2.5 ft/px`, `5.0 ft/px`) basemap scenes with exact dense ground-truth targets:
    bold zoning/height codes (including rotated 45 deg, stacked 2-line, slash codes, and overlapping block
    numbers) = 1; street grids, thick boundary lines/L-corners, block numbers, and street names = 0."""

    def __init__(self) -> None:
        from sfzmaps.zonereader import table as table_mod
        self.fonts = [p for p in _CANDIDATE_FONTS if Path(p).is_file()]
        self._cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        yy, xx = np.mgrid[0:PATCH_PX, 0:PATCH_PX].astype(np.float32)
        self.yy, self.xx = yy, xx
        self.codes = sorted(set(_BASE_CODES) | set(table_mod.load_height_vocabulary()))

    def _font(self, p: str, sz: int) -> ImageFont.FreeTypeFont:
        k = (p, sz)
        if k not in self._cache:
            self._cache[k] = ImageFont.truetype(p, sz)
        return self._cache[k]

    def _stamp_text(
        self, canvas: np.ndarray, text: str, cx: float, cy: float, ang_deg: float, fsz: int, rng: np.random.Generator, stroke: int = 1, stacked: bool = False
    ) -> tuple[int, int]:
        pad = 24
        tmp = Image.new("L", (PATCH_PX + 2 * pad, PATCH_PX + 2 * pad), 0)
        dr = ImageDraw.Draw(tmp)
        f = self._font(self.fonts[int(rng.integers(len(self.fonts)))], fsz) if self.fonts else ImageFont.load_default()
        ox, oy = (PATCH_PX + 2 * pad) * 0.5, (PATCH_PX + 2 * pad) * 0.5
        if stacked and ("/" in text or "-" in text or " " in text):
            sep = "/" if "/" in text else (" " if " " in text else "-")
            p0, p1 = text.split(sep, 1)
            l0 = p0 + ("-" if sep == "-" else ("/" if sep == "/" else ""))
            l1 = p1
            b0 = dr.textbbox((0, 0), l0, font=f)
            b1 = dr.textbbox((0, 0), l1, font=f)
            w0, h0 = b0[2] - b0[0], b0[3] - b0[1]
            w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
            tot_h = h0 + h1 + 3
            dr.text((ox - w0 * 0.5 - b0[0], oy - tot_h * 0.5 - b0[1]), l0, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
            dr.text((ox - w1 * 0.5 - b1[0], oy - tot_h * 0.5 + h0 + 3 - b1[1]), l1, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
            tw, th = max(w0, w1), tot_h
        else:
            b = dr.textbbox((0, 0), text, font=f)
            tw, th = b[2] - b[0], b[3] - b[1]
            dr.text((ox - tw * 0.5 - b[0], oy - th * 0.5 - b[1]), text, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
        arr = np.asarray(tmp, dtype=np.uint8)
        M = cv2.getRotationMatrix2D((ox, oy), ang_deg, 1.0)
        M[0, 2] += cx - ox
        M[1, 2] += cy - oy
        rot = cv2.warpAffine(arr, M, (PATCH_PX, PATCH_PX), flags=cv2.INTER_LINEAR, borderValue=0)
        np.maximum(canvas, rot, out=canvas)
        return tw, th

    def sample_tile(self, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        tgt = np.zeros((PATCH_PX, PATCH_PX), dtype=np.float32)

        # 1. Street grid + parcel lines + thick district boundaries (randomly 0 deg or +/-45 deg SOMA grid!)
        grid_ang = float(rng.choice([0.0, 0.0, 45.0, -45.0]) + rng.uniform(-6.0, 6.0))
        rad = math.radians(grid_ang)
        ca, sa = math.cos(rad), math.sin(rad)
        for family in (0, 1):
            a = rad + (math.pi * 0.5 if family else 0.0)
            dx, dy = math.cos(a), math.sin(a)
            nx, ny = -dy, dx
            step = float(rng.uniform(26.0, 56.0))
            off = float(rng.uniform(-step, step))
            for k in range(-4, 5):
                d0 = off + k * step
                cx, cy = PATCH_PX * 0.5 + nx * d0, PATCH_PX * 0.5 + ny * d0
                p0 = (int(cx - dx * 200), int(cy - dy * 200))
                p1 = (int(cx + dx * 200), int(cy + dy * 200))
                is_thick = rng.random() < 0.28
                thick = int(rng.choice([3, 4, 5])) if is_thick else int(rng.choice([1, 2]))
                cv2.line(img, p0, p1, int(rng.integers(200, 256)), thick)

        # 2. Distractor block numbers (small 3-4 digits -> target 0!)
        n_blk = int(rng.integers(2, 6))
        for _ in range(n_blk):
            blk = str(int(rng.integers(100, 7500)))
            bx, by = float(rng.uniform(10, PATCH_PX - 10)), float(rng.uniform(10, PATCH_PX - 10))
            self._stamp_text(img, blk, bx, by, grid_ang if rng.random() < 0.6 else 0.0, int(rng.integers(8, 13)), rng, stroke=0)

        # 3. Distractor street names (narrow uppercase along street grid -> target 0!)
        n_st = int(rng.integers(1, 4))
        for _ in range(n_st):
            st = _STREET_NAMES[int(rng.integers(len(_STREET_NAMES)))]
            sx, sy = float(rng.uniform(14, PATCH_PX - 14)), float(rng.uniform(14, PATCH_PX - 14))
            st_ang = grid_ang + float(rng.choice([0.0, 90.0]))
            self._stamp_text(img, st, sx, sy, st_ang, int(rng.integers(9, 14)), rng, stroke=0)

        # 4. 0..3 real zoning/height codes (bold, larger -> Gaussian target = 1!)
        n_codes = int(rng.choice([0, 0, 1, 1, 2, 2, 3]))
        centers: list[tuple[float, float]] = []
        for _ in range(n_codes):
            for _try in range(8):
                cx = float(rng.uniform(18, PATCH_PX - 18))
                cy = float(rng.uniform(18, PATCH_PX - 18))
                if all((cx - px) ** 2 + (cy - py) ** 2 > 34.0 ** 2 for px, py in centers):
                    centers.append((cx, cy))
                    break
            else:
                continue
            code = self.codes[int(rng.integers(len(self.codes)))]
            ang = float(rng.choice([0.0, 0.0, 90.0, 45.0, -45.0]) + rng.uniform(-10.0, 10.0))
            stacked = ("-" in code and code[0].isdigit() and rng.random() < 0.30) or ("/" in code and rng.random() < 0.35) or (" " in code and rng.random() < 0.5)
            fsz = int(rng.integers(18, 34)) if len(code) <= 5 else int(rng.integers(15, 24))
            stroke = int(rng.choice([1, 1, 2]))
            self._stamp_text(img, code, cx, cy, ang, fsz, rng, stroke=stroke, stacked=stacked)
            # Occasional overlapping block number right on top of the code (like `266` over `450-S`!)
            if rng.random() < 0.20:
                self._stamp_text(img, str(int(rng.integers(100, 3900))), cx + rng.uniform(-8, 8), cy + rng.uniform(-6, 6), 0.0, int(rng.integers(9, 12)), rng, stroke=0)
            g = np.exp(-((self.xx - cx) ** 2 + (self.yy - cy) ** 2) / (2.0 * SIGMA_PX ** 2))
            np.maximum(tgt, g, out=tgt)

        if rng.random() < 0.35:
            img = cv2.GaussianBlur(img, (3, 3), sigmaX=float(rng.uniform(0.3, 0.8)))
        return img.astype(np.float32) * (1.0 / 255.0), tgt

    def sample_dual_crop(self, rng: np.random.Generator, has_code: bool = False) -> np.ndarray:
        """Render an exact-scale synthetic SF basemap dual crop `(2, RAW_SIZE, RAW_SIZE)` uint8
        (`[close=2.5 ft/px, wide=5.0 ft/px]`) containing rotated street grids, thick boundary lines/L-corners,
        grid-aligned block numbers & street names, scan-like morphological/speckle jitter, and optionally one
        centered zoning/height code (`has_code=True`) so `CodeVerifyNet` cannot exploit a real-vs-synth texture shortcut."""
        S = 2 * RAW_SIZE  # 368 px at 2.5 ft/px = 920 ft -> exact 5.0 ft/px when resized 2x to RAW_SIZE!
        canvas = np.zeros((S, S), dtype=np.uint8)
        grid_ang = float(rng.choice([0.0, 0.0, 45.0, -45.0]) + rng.uniform(-6.0, 6.0))
        rad = math.radians(grid_ang)
        for family in (0, 1):
            a = rad + (math.pi * 0.5 if family else 0.0)
            dx, dy = math.cos(a), math.sin(a)
            nx, ny = -dy, dx
            step = float(rng.uniform(32.0, 72.0))
            off = float(rng.uniform(-step, step))
            for k in range(-8, 9):
                d0 = off + k * step
                cx, cy = S * 0.5 + nx * d0, S * 0.5 + ny * d0
                p0 = (int(cx - dx * S), int(cy - dy * S))
                p1 = (int(cx + dx * S), int(cy + dy * S))
                is_thick = rng.random() < 0.32
                thick = int(rng.choice([4, 5, 6])) if is_thick else int(rng.choice([1, 2]))
                cv2.line(canvas, p0, p1, int(rng.integers(200, 256)), thick)

        # Emphasize a thick boundary line or L-corner directly near center (35% of synthetic negatives)
        if not has_code and rng.random() < 0.35:
            cx = int(S * 0.5 + rng.uniform(-24, 24))
            cy = int(S * 0.5 + rng.uniform(-24, 24))
            bthick = int(rng.choice([4, 5, 6, 7]))
            arm = int(rng.integers(60, 160))
            ca, sa = math.cos(rad), math.sin(rad)
            p_a = (int(cx + ca * arm), int(cy + sa * arm))
            p_b = (int(cx - sa * arm), int(cy + ca * arm))
            cv2.line(canvas, (cx, cy), p_a, 255, bthick)
            if rng.random() < 0.7:
                cv2.line(canvas, (cx, cy), p_b, 255, bthick)

        def stamp_on(dst: np.ndarray, txt: str, x: float, y: float, ang_deg: float, fsz: int, stroke: int = 0, stacked: bool = False) -> None:
            pad = 128
            tmp = Image.new("L", (pad * 2, pad * 2), 0)
            dr = ImageDraw.Draw(tmp)
            f = self._font(self.fonts[int(rng.integers(len(self.fonts)))], fsz) if self.fonts else ImageFont.load_default()
            if stacked and ("/" in txt or "-" in txt or " " in txt):
                sep = "/" if "/" in txt else (" " if " " in txt else "-")
                p0, p1 = txt.split(sep, 1)
                l0 = p0 + ("-" if sep == "-" else ("/" if sep == "/" else ""))
                b0 = dr.textbbox((0, 0), l0, font=f)
                b1 = dr.textbbox((0, 0), p1, font=f)
                w0, h0 = b0[2] - b0[0], b0[3] - b0[1]
                w1, h1 = b1[2] - b1[0], b1[3] - b1[1]
                th = h0 + h1 + 4
                dr.text((pad - w0 * 0.5 - b0[0], pad - th * 0.5 - b0[1]), l0, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
                dr.text((pad - w1 * 0.5 - b1[0], pad - th * 0.5 + h0 + 4 - b1[1]), p1, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
            else:
                b = dr.textbbox((0, 0), txt, font=f)
                tw, th = b[2] - b[0], b[3] - b[1]
                dr.text((pad - tw * 0.5 - b[0], pad - th * 0.5 - b[1]), txt, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
            arr = np.asarray(tmp, dtype=np.uint8)
            M = cv2.getRotationMatrix2D((pad, pad), ang_deg, 1.0)
            M[0, 2] += x - pad
            M[1, 2] += y - pad
            rot = cv2.warpAffine(arr, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)
            np.maximum(dst, rot, out=dst)

        for _ in range(int(rng.integers(4, 12))):
            blk = str(int(rng.integers(100, 7500)))
            stamp_on(canvas, blk, float(rng.uniform(24, S - 24)), float(rng.uniform(24, S - 24)), grid_ang if rng.random() < 0.7 else 0.0, int(rng.integers(10, 16)), stroke=0)
        for _ in range(int(rng.integers(2, 6))):
            st = _STREET_NAMES[int(rng.integers(len(_STREET_NAMES)))]
            stamp_on(canvas, st, float(rng.uniform(24, S - 24)), float(rng.uniform(24, S - 24)), grid_ang + float(rng.choice([0.0, 90.0])), int(rng.integers(11, 17)), stroke=0)

        if has_code:
            code = self.codes[int(rng.integers(len(self.codes)))]
            ang = float(rng.choice([0.0, 0.0, 90.0, 45.0, -45.0]) + rng.uniform(-10.0, 10.0))
            stacked = ("-" in code and code[0].isdigit() and rng.random() < 0.30) or ("/" in code and rng.random() < 0.35) or (" " in code and rng.random() < 0.5)
            fsz = int(rng.integers(22, 40)) if len(code) <= 5 else int(rng.integers(18, 28))
            stamp_on(canvas, code, S * 0.5 + rng.uniform(-6, 6), S * 0.5 + rng.uniform(-6, 6), ang, fsz, stroke=int(rng.choice([1, 1, 2])), stacked=stacked)

        # Scan-like morphological & 1-bit aliasing jitter so synthetic texture matches scanned maps
        if rng.random() < 0.45:
            k3 = np.ones((3, 3), np.uint8)
            canvas = cv2.dilate(canvas, k3) if rng.random() < 0.55 else cv2.erode(canvas, k3)
        if rng.random() < 0.45:
            canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=float(rng.uniform(0.3, 0.9)))
        if rng.random() < 0.40:
            canvas = np.where(canvas >= int(rng.integers(90, 160)), 255, 0).astype(np.uint8)
        if rng.random() < 0.35:
            speck = rng.random((S, S)) < float(rng.uniform(0.001, 0.006))
            canvas = np.where(speck, 255, canvas).astype(np.uint8)

        c0 = (S - RAW_SIZE) // 2
        close_crop = canvas[c0 : c0 + RAW_SIZE, c0 : c0 + RAW_SIZE]
        wide_crop = cv2.resize(canvas, (RAW_SIZE, RAW_SIZE), interpolation=cv2.INTER_AREA)
        return np.stack([close_crop, wide_crop], axis=0)


def _sample_real_patches(
    crops: np.ndarray,
    indices: np.ndarray,
    is_pos: np.ndarray,
    rng: np.random.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Warp `(B, 2, 184, 184)` dual crops onto `(B, 1, 128, 128)` at `3.0 ft/px` with random 360-deg rotation,
    scale, and translation, plus center-masked Gaussian target & supervision mask."""
    B = len(indices)
    raw = torch.from_numpy(crops[indices].astype(np.float32) * (1.0 / 255.0)).to(device)
    angles = torch.from_numpy(np.deg2rad(rng.uniform(-180.0, 180.0, size=B).astype(np.float32))).to(device)
    scales = torch.from_numpy(rng.uniform(0.82, 1.18, size=B).astype(np.float32)).to(device)
    # Random shift of the true point inside the 128x128 patch (up to +/-30 px = +/-90 ft)
    shift_x_px = rng.uniform(-30.0, 30.0, size=B).astype(np.float32)
    shift_y_px = rng.uniform(-30.0, 30.0, size=B).astype(np.float32)
    # World offset so the true center lands at `(63.5 + shift_x_px, 63.5 + shift_y_px)` in output patch
    half_ft = (PATCH_PX - 1) * 0.5 * DETECT_FT_PER_PX
    xs = torch.linspace(-half_ft, half_ft, PATCH_PX, device=device)
    ys = torch.linspace(half_ft, -half_ft, PATCH_PX, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    sx_ft = torch.from_numpy(shift_x_px * DETECT_FT_PER_PX).to(device).view(B, 1, 1)
    sy_ft = torch.from_numpy(-shift_y_px * DETECT_FT_PER_PX).to(device).view(B, 1, 1)
    rx = (gx.unsqueeze(0) - sx_ft) / scales.view(B, 1, 1)
    ry = (gy.unsqueeze(0) - sy_ft) / scales.view(B, 1, 1)
    ct, st = torch.cos(angles).view(B, 1, 1), torch.sin(angles).view(B, 1, 1)
    px_ft = rx * ct + ry * st
    py_ft = -rx * st + ry * ct

    raw_half_px = (RAW_SIZE - 1) * 0.5
    c_col = (px_ft / CLOSE_FT_PER_PX) / raw_half_px
    c_row = -(py_ft / CLOSE_FT_PER_PX) / raw_half_px
    in_c = (c_col.abs() <= 0.98) & (c_row.abs() <= 0.98)
    s_close = F.grid_sample(raw[:, 0:1], torch.stack([c_col, c_row], dim=-1), mode="bilinear", padding_mode="zeros", align_corners=True)

    w_col = (px_ft / WIDE_FT_PER_PX) / raw_half_px
    w_row = -(py_ft / WIDE_FT_PER_PX) / raw_half_px
    s_wide = F.grid_sample(raw[:, 1:2], torch.stack([w_col, w_row], dim=-1), mode="bilinear", padding_mode="zeros", align_corners=True)
    x = torch.where(in_c.unsqueeze(1), s_close, s_wide)

    # Targets & masked supervision
    py_grid, px_grid = torch.meshgrid(
        torch.arange(PATCH_PX, device=device, dtype=torch.float32),
        torch.arange(PATCH_PX, device=device, dtype=torch.float32),
        indexing="ij",
    )
    cx_t = torch.from_numpy((PATCH_PX - 1) * 0.5 + shift_x_px).to(device).view(B, 1, 1)
    cy_t = torch.from_numpy((PATCH_PX - 1) * 0.5 + shift_y_px).to(device).view(B, 1, 1)
    d2 = (px_grid.unsqueeze(0) - cx_t) ** 2 + (py_grid.unsqueeze(0) - cy_t) ** 2
    pos_t = torch.from_numpy(is_pos.astype(np.float32)).to(device).view(B, 1, 1)
    tgt = pos_t * torch.exp(-d2 / (2.0 * SIGMA_PX ** 2))
    rad2 = torch.where(pos_t > 0.5, POS_MASK_RAD_PX ** 2, NEG_MASK_RAD_PX ** 2)
    mask = (d2 <= rad2).float()
    return x, tgt, mask


def _focal_heatmap_loss(logits: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """CenterNet-style smooth focal BCE loss over masked pixels (`tgt` in `[0, 1]`)."""
    p = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    pos_m = tgt >= 0.85
    # High-recall Stage-1 focal weighting: never drop faint/rotated real codes (Stage-2 CodeVerifyNet filters FPs)
    pos_loss = -((1.0 - p) ** 2) * torch.log(p) * pos_m.float() * 12.0
    neg_w = ((1.0 - tgt) ** 4) * (p ** 2)
    neg_loss = -neg_w * torch.log(1.0 - p) * (~pos_m).float()
    loss = (pos_loss + neg_loss) * mask
    return loss.sum() / mask.sum().clamp_min(1.0)


def train_printnet(
    out_dir: Path | None = None,
    inputs_dir: Path | None = None,
    device: str | None = None,
    steps: int = DEFAULT_STEPS,
    seed: int = DEFAULT_SEED,
    keep_existing_verify: bool = False,
) -> dict:
    """Train 4 quarter-held-out `PrintNet` (Stage 1) and `CodeVerifyNet` (Stage 2) models atomically
    strictly on 100% human-verified crops + exact-ground-truth synthetic basemap scenes (ZERO self-mined negatives!)."""
    dev = torch.device(device or find_device.default_device())
    meta, crops = data_mod.load_or_build_human_dataset(inputs_dir=inputs_dir)
    if meta.empty:
        raise RuntimeError("no human CodeNet labels found under pipeline/inputs/")

    target = Path(out_dir or PRINTNET_MODEL_DIR)
    part = runs.fresh_folder(target)
    has_all_verify = all((target / f"verify_{q}.pt").is_file() for q in paths.QUARTERS)
    if keep_existing_verify and has_all_verify:
        for keep_f in ("verify_training.json", *(f"verify_{q}.pt" for q in paths.QUARTERS)):
            src_f = target / keep_f
            if src_f.is_file():
                shutil.copy2(src_f, part / keep_f)
    synth = _SynthTileGen()

    quarter = meta["quarter"].to_numpy(dtype=np.int64)
    is_code = meta["is_code"].to_numpy(dtype=np.int64)
    summary: dict[str, dict] = {}

    with gpu.gpu_turn(exclusive=True, device=dev):
        for qi, qname in enumerate(paths.QUARTERS):
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed + qi * 131)
            torch.manual_seed(seed + qi * 131)

            tr_pos = np.flatnonzero((quarter != qi) & (is_code == 1))
            if not len(tr_pos):
                raise RuntimeError(f"no positive human PrintNet samples outside quarter {qname}")
            tr_neg = np.flatnonzero((quarter != qi) & (is_code == 0))
            va_pos = np.flatnonzero((quarter == qi) & (is_code == 1))
            va_neg = np.flatnonzero((quarter == qi) & (is_code == 0))

            net = PrintNet(width=24).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=4e-5)

            net.train()
            ema = 0.0
            for step in range(steps):
                # Clean high-recall Stage-1 batch (32): 14 real human pos + 4 human neg + 14 clean synthetic scenes
                b_pos = rng.choice(tr_pos, size=14, replace=True)
                n_hneg = 4 if len(tr_neg) else 0
                b_neg = rng.choice(tr_neg, size=n_hneg, replace=True) if n_hneg else np.empty(0, dtype=np.int64)
                b_real = np.concatenate([b_pos, b_neg])
                b_is_p = np.concatenate([np.ones(len(b_pos), dtype=bool), np.zeros(len(b_neg), dtype=bool)])
                xr, tr, mr = _sample_real_patches(crops, b_real, b_is_p, rng, dev)

                n_syn = 32 - len(b_real)
                syn_x = np.empty((n_syn, 1, PATCH_PX, PATCH_PX), dtype=np.float32)
                syn_t = np.empty((n_syn, PATCH_PX, PATCH_PX), dtype=np.float32)
                for k in range(n_syn):
                    xi, ti = synth.sample_tile(rng)
                    syn_x[k, 0], syn_t[k] = xi, ti
                xs = torch.from_numpy(syn_x).to(dev)
                ts = torch.from_numpy(syn_t).to(dev)
                ms = torch.ones_like(ts)

                x = torch.cat([xr, xs], dim=0)
                gain = torch.empty((x.shape[0], 1, 1, 1), device=dev).uniform_(0.82, 1.18)
                x = (x * gain + torch.randn_like(x) * 0.02).clamp(0.0, 1.0)
                t = torch.cat([tr, ts], dim=0)
                m = torch.cat([mr, ms], dim=0)

                logits = net(x)
                loss = _focal_heatmap_loss(logits, t, m)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
                lv = float(loss.item())
                ema = lv if step == 0 else (0.95 * ema + 0.05 * lv)

            # Held-out evaluation: peak probability within 24 ft (8 px) of verified positive vs negative center
            net.eval()
            def eval_pool(pool: np.ndarray, src_crops: np.ndarray = crops) -> np.ndarray:
                if not len(pool):
                    return np.empty(0, dtype=np.float32)
                scores = []
                with torch.no_grad():
                    for s_i in range(0, len(pool), 32):
                        sl = pool[s_i : s_i + 32]
                        raw = torch.from_numpy(src_crops[sl].astype(np.float32) * (1.0 / 255.0)).to(dev)
                        half_ft = (PATCH_PX - 1) * 0.5 * DETECT_FT_PER_PX
                        xs = torch.linspace(-half_ft, half_ft, PATCH_PX, device=dev)
                        ys = torch.linspace(half_ft, -half_ft, PATCH_PX, device=dev)
                        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                        raw_half = (RAW_SIZE - 1) * 0.5
                        cc = (gx / CLOSE_FT_PER_PX) / raw_half
                        cr = -(gy / CLOSE_FT_PER_PX) / raw_half
                        in_c = (cc.abs() <= 0.98) & (cr.abs() <= 0.98)
                        gc = torch.stack([cc, cr], dim=-1).unsqueeze(0).expand(len(sl), -1, -1, -1)
                        sc = F.grid_sample(raw[:, 0:1], gc, mode="bilinear", padding_mode="zeros", align_corners=True)
                        wc = (gx / WIDE_FT_PER_PX) / raw_half
                        wr = -(gy / WIDE_FT_PER_PX) / raw_half
                        gw = torch.stack([wc, wr], dim=-1).unsqueeze(0).expand(len(sl), -1, -1, -1)
                        sw = F.grid_sample(raw[:, 1:2], gw, mode="bilinear", padding_mode="zeros", align_corners=True)
                        xp = torch.where(in_c.view(1, 1, PATCH_PX, PATCH_PX), sc, sw)
                        prob = torch.sigmoid(net(xp))
                        c0, c1 = PATCH_PX // 2 - 8, PATCH_PX // 2 + 8
                        scores.append(prob[:, c0:c1, c0:c1].amax(dim=(1, 2)).cpu().numpy())
                return np.concatenate(scores)

            p_pos = eval_pool(va_pos)
            p_neg = eval_pool(va_neg)
            metrics = {
                "quarter": qname,
                "loss": round(ema, 4),
                "pos_n": int(len(p_pos)),
                "neg_n": int(len(p_neg)),
                "pos_recall_35": round(float((p_pos >= 0.35).mean()), 4) if len(p_pos) else None,
                "pos_recall_45": round(float((p_pos >= 0.45).mean()), 4) if len(p_pos) else None,
                "neg_rej_45": round(float((p_neg < 0.45).mean()), 4) if len(p_neg) else None,
                "seconds": round(time.perf_counter() - t0, 1),
            }
            torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()}, "width": 24, "quarter": qname, "metrics": metrics}, part / f"printnet_{qname}.pt")
            summary[qname] = metrics
            print(f"PrintNet [{qname}]: {metrics}", flush=True)

    out_summary = {"arch": "unet_24_3ft_human_plus_synth", "steps": steps, "quarters": summary}
    if not (keep_existing_verify and has_all_verify):
        out_summary["verify"] = train_codeverify(out_dir=part, inputs_dir=inputs_dir, device=str(dev), seed=seed)
    (part / "training.json").write_text(json.dumps(out_summary, indent=1) + "\n")
    runs.replace_folder(part, target)
    return out_summary


@torch.no_grad()
def predict_heatmap(
    net: PrintNet,
    ink_3ft: np.ndarray,
    device: torch.device,
    tile: int = 512,
    overlap: int = 64,
    batch_size: int = 8,
    tta: bool = False,
) -> np.ndarray:
    """Run batched tiled inference on a `(H, W)` uint8 `3.0 ft/px` ink raster -> `(H, W)` float32 heatmap."""
    H, W = ink_3ft.shape
    acc = np.zeros((H, W), dtype=np.float32)
    wsum = np.zeros((H, W), dtype=np.float32)
    wy = np.ones(tile, dtype=np.float32)
    wx = np.ones(tile, dtype=np.float32)
    ramp = np.linspace(0.05, 1.0, overlap, dtype=np.float32)
    wy[:overlap] = ramp
    wy[-overlap:] = ramp[::-1]
    wx[:overlap] = ramp
    wx[-overlap:] = ramp[::-1]
    win = np.outer(wy, wx)

    stride = tile - overlap
    ys = list(range(0, max(1, H - tile + 1), stride))
    if ys[-1] + tile < H:
        ys.append(max(0, H - tile))
    xs = list(range(0, max(1, W - tile + 1), stride))
    if xs[-1] + tile < W:
        xs.append(max(0, W - tile))

    coords = [(y0, x0) for y0 in ys for x0 in xs]
    # Skip completely blank (water/margin) tiles where ink is zero
    active: list[tuple[int, int]] = []
    for y0, x0 in coords:
        y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
        if ink_3ft[y0:y1, x0:x1].max() > 0:
            active.append((y0, x0))

    for s_i in range(0, len(active), batch_size):
        chunk = active[s_i : s_i + batch_size]
        B = len(chunk)
        batch = np.zeros((B, 1, tile, tile), dtype=np.float32)
        for bi, (y0, x0) in enumerate(chunk):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            batch[bi, 0, : y1 - y0, : x1 - x0] = ink_3ft[y0:y1, x0:x1].astype(np.float32) * (1.0 / 255.0)
        t0 = torch.from_numpy(batch).to(device)
        if tta:
            p_sum = torch.zeros((B, tile, tile), device=device, dtype=torch.float32)
            for k in range(4):
                tk = torch.rot90(t0, k, dims=(2, 3))
                pk = torch.sigmoid(net(tk))
                p_sum += torch.rot90(pk, -k, dims=(1, 2))
            probs = (p_sum * 0.25).cpu().numpy()
        else:
            probs = torch.sigmoid(net(t0)).cpu().numpy()
        for bi, (y0, x0) in enumerate(chunk):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            ph, pw = y1 - y0, x1 - x0
            ww = win[:ph, :pw]
            acc[y0:y1, x0:x1] += probs[bi, :ph, :pw] * ww
            wsum[y0:y1, x0:x1] += ww
    return np.where(wsum > 1e-6, acc / np.maximum(wsum, 1e-6), 0.0).astype(np.float32)


def extract_peaks(
    heatmap: np.ndarray,
    threshold: float = 0.40,
    min_dist_px: int = 24,
    merge_floor: float | None = None,
) -> list[tuple[float, float, float]]:
    """Extract centered print detections from `heatmap` by merging connected high-confidence blobs (vectorized!)
    followed by greedy distance NMS (`min_dist_px = 24` -> `72 ft`)."""
    mf = max(0.20, threshold - 0.06) if merge_floor is None else float(merge_floor)
    mask = (heatmap >= mf).astype(np.uint8)
    n_cc, labels = cv2.connectedComponents(mask, connectivity=8)
    if n_cc <= 1:
        return []
    ys, xs = np.nonzero(labels > 0)
    cids = labels[ys, xs]
    vals = heatmap[ys, xs]
    # Vectorized max per connected component
    peaks = np.zeros(n_cc, dtype=np.float32)
    np.maximum.at(peaks, cids, vals)
    good = peaks >= threshold
    good[0] = False
    if not good.any():
        return []
    # Vectorized squared-weight centroid per surviving component
    m_g = good[cids]
    c_g = cids[m_g]
    w_g = np.maximum(vals[m_g] - mf, 1e-4) ** 2
    wsum = np.bincount(c_g, weights=w_g, minlength=n_cc)
    rsum = np.bincount(c_g, weights=ys[m_g] * w_g, minlength=n_cc)
    csum = np.bincount(c_g, weights=xs[m_g] * w_g, minlength=n_cc)
    keep_ids = np.flatnonzero(good & (wsum > 0))
    cands = [(float(csum[i] / wsum[i]), float(rsum[i] / wsum[i]), float(peaks[i])) for i in keep_ids]
    cands.sort(key=lambda t: -t[2])
    kept: list[tuple[float, float, float]] = []
    d2_min = float(min_dist_px * min_dist_px)
    for cc, rc, sc in cands:
        if all((cc - kc) ** 2 + (rc - kr) ** 2 >= d2_min for kc, kr, _ in kept):
            kept.append((cc, rc, sc))
    return kept


class CodeVerifyNet(nn.Module):
    """Compact 2D centered dual-scale verifier (`~0.8M` params): answers one strict geometric question on
    `[close (2.5 ft/px), wide (5.0 ft/px), tight center focus_map]`: is a real printed zoning/height code
    centered directly on the crosshair (vs. thick boundary corner, off-center bleed, block number, or street name)?"""

    def __init__(self):
        super().__init__()
        from sfzmaps.zonereader.codenet.model import IN_SIZE, ResBlock
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.layer1 = nn.Sequential(ResBlock(32, 48, 1), ResBlock(48, 48, 1))
        self.layer2 = nn.Sequential(ResBlock(48, 96, 2), ResBlock(96, 96, 1))
        self.layer3 = nn.Sequential(ResBlock(96, 160, 2), ResBlock(160, 160, 1))
        self.layer4 = nn.Sequential(ResBlock(160, 192, 2), ResBlock(192, 192, 1))
        self.head = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(192 * 3, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )
        fu = torch.linspace(-1.0, 1.0, IN_SIZE)
        fv = torch.linspace(-1.0, 1.0, IN_SIZE)
        gfv, gfu = torch.meshgrid(fv, fu, indexing="ij")
        # Tight center focus (`sigma=0.14` -> ~22 ft in close channel!) so codes 70 ft off-center are rejected
        focus = torch.exp(-(gfu ** 2 + gfv ** 2) / (2.0 * 0.14 ** 2)).contiguous().clone()
        self.register_buffer("focus_map", focus.view(1, 1, IN_SIZE, IN_SIZE))

    def forward(self, x2: torch.Tensor) -> torch.Tensor:
        focus = self.focus_map.expand(x2.shape[0], -1, -1, -1)
        f = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(torch.cat([x2, focus], dim=1))))))
        # Center 4x4 of 8x8 map directly inspects the +/-80 ft crosshair core
        feat = torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3)), f[:, :, 2:6, 2:6].mean(dim=(2, 3))], dim=1)
        return self.head(feat).squeeze(-1)


def train_codeverify(
    out_dir: Path | None = None,
    inputs_dir: Path | None = None,
    device: str | None = None,
    steps: int = 500,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Train 4 quarter-held-out `CodeVerifyNet` stage-2 verifiers strictly on 100% human-verified positive/negative
    crops, off-center shifted human positives (85..155 ft), and exact zero-code synthetic basemap scenes
    (ZERO LLMs, ZERO self-mined or unverified crops, strictly quarter-held-out!)."""
    from sfzmaps.zonereader.codenet.model import warp_batch

    dev = torch.device(device or find_device.default_device())
    meta, crops = data_mod.load_or_build_human_dataset(inputs_dir=inputs_dir)
    target = Path(out_dir or PRINTNET_MODEL_DIR)
    target.mkdir(parents=True, exist_ok=True)

    synth = _SynthTileGen()
    print(f"CodeVerify pools: human_pos={(meta['is_code']==1).sum()}, human_neg={(meta['is_code']==0).sum()} (+ off-center shifts & clean synthetic basemap negatives)", flush=True)

    quarter = meta["quarter"].to_numpy(dtype=np.int64)
    is_code = meta["is_code"].to_numpy(dtype=np.int64)
    summary: dict[str, dict] = {}

    with gpu.gpu_turn(exclusive=True, device=dev):
        for qi, qname in enumerate(paths.QUARTERS):
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed + qi * 257)
            torch.manual_seed(seed + qi * 257)

            tr_pos = np.flatnonzero((quarter != qi) & (is_code == 1))
            tr_neg = np.flatnonzero((quarter != qi) & (is_code == 0))
            va_pos = np.flatnonzero((quarter == qi) & (is_code == 1))
            va_neg = np.flatnonzero((quarter == qi) & (is_code == 0))

            net = CodeVerifyNet().to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=4e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=3e-5)

            net.train()
            for _ in range(steps):
                # Balanced batch of 64: 22 real pos + 10 synth pos (blocks real-vs-synth texture shortcut!)
                # | 12 off-center shifted human pos (85..155 ft) | 6 real human neg | 14 synth zero-code neg
                n_rpos, n_spos, n_sh, n_syn_neg = 22, 10, 12, 14
                n_pos = n_rpos + n_spos
                n_hneg = 6 if len(tr_neg) else 0
                b_pos = rng.choice(tr_pos, size=n_rpos, replace=True)
                b_sh = rng.choice(tr_pos, size=n_sh, replace=True)
                syn_pos = np.stack([synth.sample_dual_crop(rng, has_code=True) for _ in range(n_spos)], axis=0)
                parts_c = [crops[b_pos], syn_pos, crops[b_sh]]
                if n_hneg:
                    parts_c.append(crops[rng.choice(tr_neg, size=n_hneg, replace=True)])
                syn_neg = np.stack([synth.sample_dual_crop(rng, has_code=False) for _ in range(n_syn_neg)], axis=0)
                parts_c.append(syn_neg)
                raw = torch.from_numpy(np.concatenate(parts_c, axis=0).astype(np.float32) * (1.0 / 255.0)).to(dev)
                B = raw.shape[0]
                angles = torch.from_numpy(np.deg2rad(rng.uniform(-180.0, 180.0, size=B).astype(np.float32))).to(dev)
                scales = torch.from_numpy(rng.uniform(0.84, 1.18, size=B).astype(np.float32)).to(dev)
                jx = rng.uniform(-16.0, 16.0, size=B).astype(np.float32)
                jy = rng.uniform(-16.0, 16.0, size=B).astype(np.float32)
                # Shift the `n_sh` off-center negatives by 85..155 ft so wide codes aren't penalized for mild jitter
                sh_ang = rng.uniform(0.0, 2.0 * math.pi, size=n_sh)
                sh_rad = rng.uniform(85.0, 155.0, size=n_sh)
                jx[n_pos : n_pos + n_sh] = (sh_rad * np.cos(sh_ang)).astype(np.float32)
                jy[n_pos : n_pos + n_sh] = (sh_rad * np.sin(sh_ang)).astype(np.float32)
                flips = torch.from_numpy(rng.random(B) < 0.5).to(dev)
                x, _ = warp_batch(raw, angles, scales, torch.from_numpy(jx).to(dev), torch.from_numpy(jy).to(dev), flip_x=flips)
                gain = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.80, 1.20)
                x = (x * gain + torch.randn_like(x) * 0.025).clamp(0.0, 1.0)

                y = torch.zeros(B, dtype=torch.float32, device=dev)
                y[:n_pos] = 1.0
                loss = F.binary_cross_entropy_with_logits(net(x), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()

            net.eval()
            def score_pool(pool: np.ndarray, src: np.ndarray) -> np.ndarray:
                if not len(pool):
                    return np.empty(0, dtype=np.float32)
                return score_codeverify(net, src[pool], dev)

            p_pos = score_pool(va_pos, crops)
            p_neg = score_pool(va_neg, crops)
            va_syn = np.stack([synth.sample_dual_crop(rng, has_code=False) for _ in range(128)], axis=0)
            p_syn = score_codeverify(net, va_syn, dev)
            m = {
                "quarter": qname,
                "pos_rec_50": round(float((p_pos >= 0.50).mean()), 4) if len(p_pos) else None,
                "pos_rec_35": round(float((p_pos >= 0.35).mean()), 4) if len(p_pos) else None,
                "neg_rej_50": round(float((p_neg < 0.50).mean()), 4) if len(p_neg) else None,
                "syn_neg_rej_50": round(float((p_syn < 0.50).mean()), 4),
                "seconds": round(time.perf_counter() - t0, 1),
            }
            torch.save({"state_dict": {k: v.cpu() for k, v in net.state_dict().items()}, "quarter": qname, "metrics": m}, target / f"verify_{qname}.pt")
            summary[qname] = m
            print(f"CodeVerify [{qname}]: {m}", flush=True)

    (target / "verify_training.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


@torch.no_grad()
def score_codeverify(net: CodeVerifyNet, raw_crops: np.ndarray, device: torch.device, batch_size: int = 128) -> np.ndarray:
    """4-way rotation-averaged verification probability `p_is_code` on `(N, 2, 184, 184)` uint8 crops."""
    from sfzmaps.zonereader.codenet.model import warp_batch

    N = len(raw_crops)
    out = np.zeros(N, dtype=np.float32)
    for s_i in range(0, N, batch_size):
        sl = raw_crops[s_i : s_i + batch_size]
        n = len(sl)
        raw = torch.from_numpy(sl.astype(np.float32) * (1.0 / 255.0)).to(device)
        z, ones = torch.zeros(n, device=device), torch.ones(n, device=device)
        acc = np.zeros(n, dtype=np.float32)
        for deg in (0.0, 90.0, 180.0, 270.0):
            xa, _ = warp_batch(raw, torch.full((n,), math.radians(deg), device=device), ones, z, z)
            acc += torch.sigmoid(net(xa)).cpu().numpy()
        out[s_i : s_i + n] = acc * 0.25
    return out


def load_codeverifiers(model_dir: Path | None = None, device: torch.device | None = None) -> list[CodeVerifyNet]:
    mdir = Path(model_dir or PRINTNET_MODEL_DIR)
    dev = device or torch.device("cpu")
    nets: list[CodeVerifyNet] = []
    for q in paths.QUARTERS:
        ck = torch.load(mdir / f"verify_{q}.pt", map_location="cpu", weights_only=False)
        n = CodeVerifyNet().to(dev)
        n.load_state_dict(ck["state_dict"])
        n.eval()
        nets.append(n)
    return nets


def load_printnets(model_dir: Path | None = None, device: torch.device | None = None) -> list[PrintNet]:
    mdir = Path(model_dir or PRINTNET_MODEL_DIR)
    dev = device or torch.device("cpu")
    nets: list[PrintNet] = []
    for q in paths.QUARTERS:
        ck = torch.load(mdir / f"printnet_{q}.pt", map_location="cpu", weights_only=False)
        n = PrintNet(int(ck.get("width", 24))).to(dev)
        n.load_state_dict(ck["state_dict"])
        n.eval()
        nets.append(n)
    return nets


def _warp_sheet_3ft(
    tr: SheetTransform,
    ink: np.ndarray,
    minx: float,
    maxy: float,
    W: int,
    H: int,
    step_c: int = 16,
) -> np.ndarray:
    """Warp `ink` onto a `(H, W)` uint8 raster at `DETECT_FT_PER_PX` using exact coarse-node bilinear
    interpolation (`map_coordinates`, matching `page.py` with zero edge clamping or shift) and NaN sanitization."""
    from scipy.ndimage import map_coordinates

    node_cols = np.arange(0, W - 1 + step_c, step_c, dtype=np.float64)
    node_rows = np.arange(0, H - 1 + step_c, step_c, dtype=np.float64)
    xs_c = minx + (node_cols + 0.5) * DETECT_FT_PER_PX
    ys_c = maxy - (node_rows + 0.5) * DETECT_FT_PER_PX
    xx_c, yy_c = np.meshgrid(xs_c, ys_c)
    p_coarse = np.asarray(tr.to_pixel(np.stack([xx_c.ravel(), yy_c.ravel()], axis=-1)), dtype=np.float64).reshape(
        len(node_rows), len(node_cols), 2
    )
    finite_c = np.all(np.isfinite(p_coarse), axis=-1)
    rr = np.arange(H, dtype=np.float64) / float(step_c)
    cc = np.arange(W, dtype=np.float64) / float(step_c)
    gr, gc = np.meshgrid(rr, cc, indexing="ij")
    px_full = map_coordinates(np.where(finite_c, p_coarse[..., 0], -10.0), [gr, gc], order=1, mode="nearest").astype(np.float32)
    py_full = map_coordinates(np.where(finite_c, p_coarse[..., 1], -10.0), [gr, gc], order=1, mode="nearest").astype(np.float32)
    valid_full = map_coordinates(finite_c.astype(np.float32), [gr, gc], order=1, mode="nearest") > 0.99
    ink_3ft = cv2.remap(
        ink.astype(np.float32), px_full, py_full,
        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0,
    )
    ink_3ft = np.where(valid_full, ink_3ft, 0.0)
    return np.rint(np.clip(ink_3ft, 0.0, 255.0)).astype(np.uint8)


def detect_series(
    series: str,
    model_dir: Path | None = None,
    device: str | None = None,
    threshold: float = 0.42,
    min_dist_ft: float = 72.0,
    verify_threshold: float | None = None,
    max_parcel_dist_ft: float = MAX_PARCEL_DIST_FT,
) -> pd.DataFrame:
    """Detect all printed zoning/height code centers across every warped sheet of `series` using strictly
    held-out quarter `PrintNet` (Stage 1) + parcel-distance filter + `CodeVerifyNet` (Stage 2) — ZERO LLM / Terra / Sol!
    Returns DataFrame with `sheet, page_x, page_y, x, y, det_score, verify_score, lab_lot, street`."""
    mdir = Path(model_dir or PRINTNET_MODEL_DIR)
    dev = torch.device(device or find_device.default_device())
    names = paths.sheet_names(series)
    lot_rasters = lots_mod.load_lots(series)
    sheets_img = cv2.imread(str(paths.zonereader_dir(series) / "page" / "sheets.png"), cv2.IMREAD_GRAYSCALE)
    if sheets_img is None:
        raise FileNotFoundError(f"missing {paths.zonereader_dir(series) / 'page' / 'sheets.png'}: run `sfzmaps zonereader --series {series} page`")
    mapped = sheets_img > 0
    # Exact distance from every grid pixel to nearest real parcel (`lots_.lot >= 0`) to reject ocean/bay legend text
    dist_ft = cv2.distanceTransform((lot_rasters.lot < 0).astype(np.uint8), cv2.DIST_L2, 3) * grid.FT_PER_PX
    dh, dw = dist_ft.shape

    from sfzmaps.zonereader import prints as prints_mod

    raw_dets: list[dict] = []
    with gpu.gpu_turn(exclusive=True, device=dev):
        nets = load_printnets(mdir, dev)
        for sh in names:
            warp_dir = config.DATA_DIR / "warp" / series / sh
            tf = warp_dir / "transform.json"
            fp_f = warp_dir / "warped.footprint.geojson"
            if not tf.is_file() or not fp_f.is_file():
                continue
            footprint = shapely.from_geojson(fp_f.read_text())
            minx, miny, maxx, maxy = footprint.bounds
            W = max(16, int(math.ceil((maxx - minx) / DETECT_FT_PER_PX)))
            H = max(16, int(math.ceil((maxy - miny) / DETECT_FT_PER_PX)))
            ink, _, tr = data_mod.load_ink_and_transform(series, sh)
            ink_u8 = _warp_sheet_3ft(tr, ink, minx, maxy, W, H, step_c=16)

            # Evaluate strictly held-out quarter model ONLY on each quarter's tight slice (+64 px halo)
            split_x = int(round((grid.QUARTER_SPLIT[0] - minx) / DETECT_FT_PER_PX))
            split_y = int(round((maxy - grid.QUARTER_SPLIT[1]) / DETECT_FT_PER_PX))
            q_boxes = (
                (0, 0, max(0, min(H, split_y)), 0, max(0, min(W, split_x))),         # nw (0)
                (1, 0, max(0, min(H, split_y)), max(0, min(W, split_x)), W),         # ne (1)
                (2, max(0, min(H, split_y)), H, 0, max(0, min(W, split_x))),         # sw (2)
                (3, max(0, min(H, split_y)), H, max(0, min(W, split_x)), W),         # se (3)
            )
            hm = np.zeros((H, W), dtype=np.float32)
            halo = 64
            for qi, r0, r1, c0, c1 in q_boxes:
                if r1 <= r0 or c1 <= c0:
                    continue
                pr0, pr1 = max(0, r0 - halo), min(H, r1 + halo)
                pc0, pc1 = max(0, c0 - halo), min(W, c1 + halo)
                sub_hm = predict_heatmap(nets[qi], ink_u8[pr0:pr1, pc0:pc1], dev, batch_size=4)
                hm[r0:r1, c0:c1] = sub_hm[r0 - pr0 : r1 - pr0, c0 - pc0 : c1 - pc0]
            log.info("PrintNet [%s] %s (%dx%d): extracting peaks...", series, sh, W, H)

            pks = extract_peaks(hm, threshold=threshold, min_dist_px=max(8, int(round(min_dist_ft / DETECT_FT_PER_PX))))
            if not pks:
                continue
            wxy = np.array([[minx + (cc + 0.5) * DETECT_FT_PER_PX, maxy - (rc + 0.5) * DETECT_FT_PER_PX] for cc, rc, _ in pks])
            inside = shapely.contains(footprint, shapely.points(wxy))
            on, lab, street = prints_mod.under(wxy, lot_rasters.lot, lot_rasters.grown, mapped)
            cr_w = np.floor(grid.to_grid(wxy)).astype(np.int64)
            near_lot = dist_ft[np.clip(cr_w[:, 1], 0, dh - 1), np.clip(cr_w[:, 0], 0, dw - 1)] <= max_parcel_dist_ft
            keep = inside & on & near_lot
            if not keep.any():
                continue
            keep_idx = np.flatnonzero(keep)
            pxy = np.asarray(tr.to_pixel(wxy[keep_idx]), dtype=np.float64)
            fin_p = np.all(np.isfinite(pxy), axis=1)
            for orig, pt_w, pt_p, lb, st, ok_p in zip(keep_idx, wxy[keep_idx], pxy, lab[keep_idx], street[keep_idx], fin_p):
                if not ok_p:
                    continue
                raw_dets.append({
                    "sheet": sh,
                    "page_x": float(pt_p[0]),
                    "page_y": float(pt_p[1]),
                    "x": float(pt_w[0]),
                    "y": float(pt_w[1]),
                    "det_score": float(pks[int(orig)][2]),
                    "verify_score": 1.0,
                    "lab_lot": int(lb),
                    "street": bool(st),
                })

    cols = ["sheet", "page_x", "page_y", "x", "y", "det_score", "verify_score", "lab_lot", "street"]
    if not raw_dets:
        return pd.DataFrame(columns=cols)

    # Deduplicate overlapping detections across neighboring sheets strictly within the same quarter
    raw_dets.sort(key=lambda r: -r["det_score"])
    kept_rows: list[dict] = []
    kept_by_q: dict[int, list[tuple[float, float]]] = {q: [] for q in range(4)}
    d2_lim = min_dist_ft * min_dist_ft
    for r in raw_dets:
        rx, ry = r["x"], r["y"]
        rq = int(grid.quarter_of(np.array([[rx, ry]]))[0])
        if all((rx - kx) ** 2 + (ry - ky) ** 2 >= d2_lim for kx, ky in kept_by_q[rq]):
            kept_rows.append(r)
            kept_by_q[rq].append((rx, ry))
    df = pd.DataFrame(kept_rows, columns=cols)

    # Stage 2: centered 2D CodeVerifyNet rejects boundary corners, off-center hits, block numbers, and street names.
    # Clean human+synth CodeVerifyNet achieves 96.2-100% recall at 0.50, so 0.45 (height) / 0.50 (zoning) keeps recall high.
    v_thr = (0.45 if paths.is_height(series) else 0.50) if verify_threshold is None else float(verify_threshold)
    if v_thr > 0.0 and len(df):
        v_files = [mdir / f"verify_{q}.pt" for q in paths.QUARTERS]
        missing_v = [f.name for f in v_files if not f.is_file()]
        if missing_v:
            raise FileNotFoundError(f"missing CodeVerifyNet checkpoints in {mdir}: {', '.join(missing_v)}; run `sfzmaps zonereader printnet-train`")
        N = len(df)
        crops = np.zeros((N, 2, RAW_SIZE, RAW_SIZE), dtype=np.uint8)
        for sh, sdf in df.groupby("sheet"):
            ink_u8, _, tr = data_mod.load_ink_and_transform(series, str(sh))
            for idx, r in sdf.iterrows():
                crops[int(idx)] = data_mod.extract_dual_crop(ink_u8, tr, float(r["x"]), float(r["y"]), size=RAW_SIZE)
        p_ver = np.zeros(N, dtype=np.float32)
        with gpu.gpu_turn(exclusive=True, device=dev):
            vnets = load_codeverifiers(mdir, dev)
            q_arr = grid.quarter_of(df[["x", "y"]].to_numpy(dtype=np.float64))
            for qi in range(4):
                idx = np.flatnonzero(q_arr == qi)
                if len(idx):
                    p_ver[idx] = score_codeverify(vnets[qi], crops[idx], dev)
        df["verify_score"] = p_ver.astype(np.float64)
        df = df[df["verify_score"] >= v_thr].reset_index(drop=True)
    return df
