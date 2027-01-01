"""InkNet: 4-level dilated-ASPP 2D U-Net pixel separator for historic SF line maps (`3.0 ft/px`).

Trained strictly on synthetic SF-style map tiles so it is held out across every geographic fold and map era.

Predicts 6 independent, non-mutually-exclusive pixel probabilities over scan ink pixels:
  ch0: `code_text`     — zoning & height codes (including slanted hand-lettered CAD/plotter glyphs)
  ch1: `other_text`    — block numbers & street names (thin historic and bold corridor lettering)
  ch2: `zoning_border` — thick district walls, including short mid-block stair-step lot jogs
  ch3: `block_line`    — thin street/block outlines, alleys, corners, and dashed lot/waterfront lines
  ch4: `arrow_shaft`   — leader arrow shafts crossing thick walls into enclosed pockets
  ch5: `arrow_tip`     — leader arrow tips (dot, filled triangle, open V)

Downstream 3-channel helpers (`predict_ink_layers`, `load_or_predict_ink_layers`) expose
`[max(code_text, other_text), zoning_border, block_line]` for `ZoneSpotter` and `WallMapNet`, while
`predict_ink_layers_6ch` and `load_or_predict_ink_layers_6ch` expose all 6 channels to `ArrowNet`.

Writes atomically into `paths.INKNET_MODEL_DIR` (`data/zonereader/inknet/`):
  inknet.pt
  training.json
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import math
import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from sfzmaps import gpu
from sfzmaps.find import device as find_device
from sfzmaps.zonereader import paths, runs
from sfzmaps.zonereader.codenet.model import (
    BASE_CODES as _BASE_CODES,
    CANDIDATE_FONTS as _CANDIDATE_FONTS,
    _gn_groups,
)

log = logging.getLogger(__name__)

INKNET_FT_PER_PX = 3.0
INKNET_VERSION = 5
INKNET_CHANNELS = 6
INKNET_PAPER_CUTOFF = 15  # ~6% ink: separates real anti-aliased strokes from blank paper identically across train & infer
DEFAULT_STEPS = 2400
DEFAULT_WIDTH = 24
DEFAULT_TILE_SIZE = 320
DEFAULT_SEED = 42

_STREETS = (
    "FELL ST", "OAK ST", "PAGE ST", "HAIGHT ST", "MARKET ST", "MISSION ST", "HOWARD ST",
    "FOLSOM ST", "HARRISON ST", "BRYANT ST", "STEVENSON", "JESSIE ST", "MOSS ST", "SHERMAN",
    "COLUMBIA SQUARE ST", "SIXTH ST", "SEVENTH ST", "FOURTH ST", "BATTERY ST", "SUTTER ST",
    "VALENCIA ST", "GUERRERO ST", "DOLORES ST", "CHURCH ST", "NOE ST", "CASTRO ST",
    "HAYES ST", "GROVE ST", "FULTON ST", "LAGUNA ST", "OCTAVIA ST", "GOUGH ST",
    "GEARY BLVD", "CALIFORNIA ST", "WASHINGTON ST", "BROADWAY", "POLK ST", "VAN NESS AVE",
    "PERALTA AVE.", "SEVENTEENTH ST.", "POST ST.", "TRINITY", "VERONA", "CLARION", "SYCAMORE",
    "DEARBORN", "ALBION ST.", "STOCKTON", "GRANT AVE.",
)

_BORDER_COLLISION_CODES = (
    "R-2", "R-3", "R-4", "C-2", "C-3-O", "RH-1", "RH-2", "RH-3", "RM-1", "RM-2", "NC-1", "NC-2",
    "NC-3", "OS", "P", "40-X", "50-X", "80-X", "80-130-X", "240-H", "250-S", "300-S", "350-S",
)

_STACKED_CODES = (
    ("350-", "S"), ("400-", "S"), ("500-", "S"), ("200-", "S"), ("150-", "S"),
    ("NORTH", "BEACH"), ("UPPER", "MARKET"), ("HAYES-", "GOUGH"), ("CASTRO", "ST"),
)

_DEFAULT_FONT_TAG = "__pil_default__"
_LINUX_FALLBACK_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)
_FONT_CACHE_TLS = threading.local()
_MODEL_CACHE: dict[tuple[str, str], "InkNet"] = {}
_TAG_CACHE: dict[tuple[str, int, int], str] = {}
_TAG_CACHE_LOCK = threading.Lock()


def _available_fonts() -> list[str]:
    found = [p for p in (*_CANDIDATE_FONTS, *_LINUX_FALLBACK_FONTS) if Path(p).is_file()]
    return found if found else [_DEFAULT_FONT_TAG]


def _get_font(path: str, sz: int) -> ImageFont.FreeTypeFont:
    cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = getattr(_FONT_CACHE_TLS, "fonts", None)
    if cache is None:
        cache = {}
        _FONT_CACHE_TLS.fonts = cache
    key = (path, sz)
    if key not in cache:
        if path == _DEFAULT_FONT_TAG:
            cache[key] = ImageFont.load_default(size=sz)
        else:
            cache[key] = ImageFont.truetype(path, sz)
    return cache[key]


def _draw_rotated_text(
    canvas: np.ndarray,
    text: str,
    cx: float,
    cy: float,
    ang_deg: float,
    font: ImageFont.FreeTypeFont,
    stroke_w: int = 0,
    shear_x: float = 0.0,
) -> None:
    bb = font.getbbox(text, stroke_width=stroke_w)
    tw, th = max(1, bb[2] - bb[0] + 8), max(1, bb[3] - bb[1] + 8)
    im = Image.new("L", (tw, th), 0)
    dr = ImageDraw.Draw(im)
    dr.text((4 - bb[0], 4 - bb[1]), text, fill=255, font=font, stroke_width=stroke_w, stroke_fill=255)
    arr = np.array(im, dtype=np.uint8)
    if abs(shear_x) > 0.02:
        pad_x = int(math.ceil(abs(shear_x) * th)) + 2
        M_sh = np.array([[1.0, shear_x, pad_x - shear_x * th * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        arr = cv2.warpAffine(arr, M_sh, (tw + 2 * pad_x, th), flags=cv2.INTER_LINEAR, borderValue=0)
    if abs(ang_deg) > 0.5:
        th0, tw0 = arr.shape
        rad = math.radians(ang_deg)
        c, s = abs(math.cos(rad)), abs(math.sin(rad))
        nw = int(math.ceil(tw0 * c + th0 * s)) + 4
        nh = int(math.ceil(tw0 * s + th0 * c)) + 4
        M = cv2.getRotationMatrix2D((tw0 * 0.5, th0 * 0.5), -ang_deg, 1.0)
        M[0, 2] += (nw - tw0) * 0.5
        M[1, 2] += (nh - th0) * 0.5
        arr = cv2.warpAffine(arr, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
    rh, rw = arr.shape
    x0 = int(round(cx - rw * 0.5))
    y0 = int(round(cy - rh * 0.5))
    H, W = canvas.shape
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw = min(rw - sx0, W - dx0)
    ch = min(rh - sy0, H - dy0)
    if cw > 0 and ch > 0:
        canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = np.maximum(
            canvas[dy0 : dy0 + ch, dx0 : dx0 + cw], arr[sy0 : sy0 + ch, sx0 : sx0 + cw]
        )


def _draw_hand_stroke_text(
    canvas: np.ndarray,
    text: str,
    cx: float,
    cy: float,
    ang_deg: float,
    scale_h: float,
    thick: int,
    shear_x: float = 0.0,
) -> None:
    """Render OpenCV Hershey stroke-font lettering mimicking hand-drawn plotter/CAD SF map typography
    (including standalone slanted `1` stems in `RM-1`/`RH-1`/`NC-1` and chunky block numbers)."""
    fscale = max(0.45, scale_h / 22.0)
    font_face = cv2.FONT_HERSHEY_SIMPLEX if (int(round(cx + cy)) % 2 == 0) else cv2.FONT_HERSHEY_DUPLEX
    (tw, th), bl = cv2.getTextSize(text, font_face, fscale, thick)
    pad = thick + 8
    w0, h0 = tw + 2 * pad, th + bl + 2 * pad
    arr = np.zeros((h0, w0), dtype=np.uint8)
    cv2.putText(arr, text, (pad, pad + th), font_face, fscale, 255, thick, cv2.LINE_AA)
    if abs(shear_x) > 0.02:
        px = int(math.ceil(abs(shear_x) * h0)) + 2
        M_sh = np.array([[1.0, shear_x, px - shear_x * h0 * 0.5], [0.0, 1.0, 0.0]], dtype=np.float32)
        arr = cv2.warpAffine(arr, M_sh, (w0 + 2 * px, h0), flags=cv2.INTER_LINEAR, borderValue=0)
    if abs(ang_deg) > 0.5:
        hh, ww = arr.shape
        diag = int(math.ceil(math.hypot(ww, hh))) + 4
        M_r = cv2.getRotationMatrix2D((ww * 0.5, hh * 0.5), -ang_deg, 1.0)
        M_r[0, 2] += (diag - ww) * 0.5
        M_r[1, 2] += (diag - hh) * 0.5
        arr = cv2.warpAffine(arr, M_r, (diag, diag), flags=cv2.INTER_LINEAR, borderValue=0)
    h1, w1 = arr.shape
    x0, y0 = int(round(cx - w1 * 0.5)), int(round(cy - h1 * 0.5))
    H, W = canvas.shape
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw, ch = min(w1 - sx0, W - dx0), min(h1 - sy0, H - dy0)
    if cw > 0 and ch > 0:
        canvas[dy0 : dy0 + ch, dx0 : dx0 + cw] = np.maximum(
            canvas[dy0 : dy0 + ch, dx0 : dx0 + cw], arr[sy0 : sy0 + ch, sx0 : sx0 + cw]
        )


def make_synth_tile(
    rng: np.random.Generator, size: int = DEFAULT_TILE_SIZE, fonts: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one synthetic SF-style map tile (`size x size` at `3.0 ft/px`) with exact 6-channel masks
    `[code_text, other_text, zoning_border, block_line, arrow_shaft, arrow_tip]`."""
    font_list = fonts if fonts is not None else _available_fonts()
    pad = 96  # S = size + 192 >= 512 -> half-width 256 > 160*sqrt(2) = 226.3 (zero corner clipping at ±45 deg)
    S = size + 2 * pad
    block = np.zeros((S, S), np.uint8)
    border = np.zeros((S, S), np.uint8)
    code_txt = np.zeros((S, S), np.uint8)
    other_txt = np.zeros((S, S), np.uint8)
    arr_shaft = np.zeros((S, S), np.uint8)
    arr_tip = np.zeros((S, S), np.uint8)

    # 1. Street/block grid (spans thin 1960s 1-px scans through crisp 2000-digital 2-3 px block grids)
    xs = [int(rng.integers(10, 45))]
    while xs[-1] < S - 20:
        xs.append(xs[-1] + int(rng.integers(45, 135)))
        xs.append(xs[-1] + int(rng.integers(15, 32)))
    ys = [int(rng.integers(10, 45))]
    while ys[-1] < S - 20:
        ys.append(ys[-1] + int(rng.integers(32, 95)))
        ys.append(ys[-1] + int(rng.integers(15, 30)))

    blk_t = int(rng.choice([1, 2, 2, 2, 3]))
    blocks: list[tuple[int, int, int, int]] = []
    for ix in range(0, len(xs) - 1, 2):
        for iy in range(0, len(ys) - 1, 2):
            x0, x1 = xs[ix], xs[ix + 1]
            y0, y1 = ys[iy], ys[iy + 1]
            if x1 - x0 < 18 or y1 - y0 < 14:
                continue
            blocks.append((x0, y0, x1, y1))
            cv2.rectangle(block, (x0, y0), (x1, y1), 255, thickness=blk_t)
            if rng.random() < 0.25 and (y1 - y0) > 42:
                ay = int(rng.integers(y0 + 14, y1 - 14))
                aw = int(rng.integers(5, 12))
                cv2.rectangle(block, (x0, ay), (x1, min(ay + aw, y1 - 4)), 0, thickness=-1)
                cv2.line(block, (x0, ay), (x1, ay), 255, thickness=blk_t)
                cv2.line(block, (x0, min(ay + aw, y1 - 4)), (x1, min(ay + aw, y1 - 4)), 255, thickness=blk_t)

    diag_street: tuple[float, float, float, float] | None = None
    if rng.random() < 0.25:
        y_a = int(rng.integers(0, S // 2))
        y_b = int(rng.integers(S // 2, S))
        st_w = int(rng.integers(18, 30))
        cv2.line(block, (0, y_a), (S - 1, y_b), 255, thickness=blk_t)
        cv2.line(block, (0, min(S - 1, y_a + st_w)), (S - 1, min(S - 1, y_b + st_w)), 255, thickness=blk_t)
        diag_street = (0.0, y_a + st_w * 0.5, float(S - 1), y_b + st_w * 0.5)
    if rng.random() < 0.22:
        y_d = int(rng.integers(40, S - 40))
        for dx in range(0, S, 16):
            cv2.line(block, (dx, y_d), (min(dx + 9, S - 1), y_d), 255, thickness=2)

    # 2. Thick zoning boundaries + small enclosed pockets + tight enclosed-box codes (no arrow!)
    wt_lo = max(3, blk_t + 2)
    wt_choices = list(range(wt_lo, min(10, wt_lo + 5)))
    pockets: list[tuple[float, float, float]] = []
    n_walls = int(rng.integers(3, 7))
    for w_i in range(n_walls):
        wt = int(rng.choice(wt_choices))
        mode = "box" if (w_i == 0 and rng.random() < 0.75) else str(rng.choice(["stair", "micro_stair", "straight", "street_cross", "box"]))
        if mode in ("stair", "micro_stair"):
            horiz_first = bool(rng.random() < 0.5)
            cx = int(rng.integers(0, 60)) if horiz_first else int(rng.integers(40, S - 40))
            cy = int(rng.integers(40, S - 40)) if horiz_first else int(rng.integers(0, 60))
            max_steps = 36 if mode == "micro_stair" else 18
            for _s in range(max_steps):
                if mode == "micro_stair":
                    step_l, jog_l = int(rng.integers(5, 18)), int(rng.integers(4, 15))
                else:
                    step_l, jog_l = int(rng.integers(14, 65)), int(rng.integers(10, 48))
                if horiz_first:
                    nx = min(S - 1, cx + step_l)
                    cv2.line(border, (cx, cy), (nx, cy), 255, thickness=wt)
                    cx = nx
                    ny = int(np.clip(cy + int(rng.choice([-1, 1]) * jog_l), 0, S - 1))
                    cv2.line(border, (cx, cy), (cx, ny), 255, thickness=wt)
                    cy = ny
                else:
                    ny = min(S - 1, cy + step_l)
                    cv2.line(border, (cx, cy), (cx, ny), 255, thickness=wt)
                    cy = ny
                    nx = int(np.clip(cx + int(rng.choice([-1, 1]) * jog_l), 0, S - 1))
                    cv2.line(border, (cx, cy), (nx, cy), 255, thickness=wt)
                    cx = nx
                if cx >= S - 2 or cy >= S - 2:
                    break
        elif mode == "street_cross":
            if rng.random() < 0.5 and len(xs) >= 4:
                ix = int(rng.integers(0, (len(xs) - 1) // 2)) * 2
                wx = int(rng.integers(xs[ix] + 6, max(xs[ix] + 7, xs[ix + 1] - 6)))
                if rng.random() < 0.45:
                    aw = int(rng.integers(4, 10))
                    cv2.line(block, (max(0, wx - aw), 0), (max(0, wx - aw), S - 1), 255, thickness=blk_t)
                    cv2.line(block, (min(S - 1, wx + aw), 0), (min(S - 1, wx + aw), S - 1), 255, thickness=blk_t)
                if rng.random() < 0.55 and len(ys) >= 4:
                    iy = int(rng.integers(1, len(ys) - 1))
                    jog = int(rng.choice([-1, 1]) * rng.integers(14, 40))
                    wx2 = int(np.clip(wx + jog, 8, S - 9))
                    cv2.line(border, (wx, 0), (wx, ys[iy]), 255, thickness=wt)
                    cv2.line(border, (wx, ys[iy]), (wx2, ys[iy]), 255, thickness=wt)
                    cv2.line(border, (wx2, ys[iy]), (wx2, S - 1), 255, thickness=wt)
                else:
                    cv2.line(border, (wx, 0), (wx, S - 1), 255, thickness=wt)
            elif len(ys) >= 4:
                iy = int(rng.integers(0, (len(ys) - 1) // 2)) * 2
                wy = int(rng.integers(ys[iy] + 6, max(ys[iy] + 7, ys[iy + 1] - 6)))
                if rng.random() < 0.45:
                    aw = int(rng.integers(4, 10))
                    cv2.line(block, (0, max(0, wy - aw)), (S - 1, max(0, wy - aw)), 255, thickness=blk_t)
                    cv2.line(block, (0, min(S - 1, wy + aw)), (S - 1, min(S - 1, wy + aw)), 255, thickness=blk_t)
                cv2.line(border, (0, wy), (S - 1, wy), 255, thickness=wt)
        elif mode == "straight":
            if rng.random() < 0.5:
                y_w = int(rng.integers(20, S - 20))
                cv2.line(border, (0, y_w), (S - 1, y_w), 255, thickness=wt)
            else:
                x_w = int(rng.integers(20, S - 20))
                cv2.line(border, (x_w, 0), (x_w, S - 1), 255, thickness=wt)
        elif blocks:
            bx0, by0, bx1, by1 = blocks[int(rng.integers(0, len(blocks)))]
            if rng.random() < 0.65 and (bx1 - bx0) >= 32 and (by1 - by0) >= 22:
                pw = int(rng.integers(14, min(38, (bx1 - bx0) - 6)))
                ph = int(rng.integers(12, min(30, (by1 - by0) - 6)))
                px0 = int(rng.integers(bx0, max(bx0 + 1, bx1 - pw)))
                py0 = int(rng.integers(by0, max(by0 + 1, by1 - ph)))
                cv2.rectangle(border, (px0, py0), (px0 + pw, py0 + ph), 255, thickness=wt)
                pockets.append((px0 + pw * 0.5, py0 + ph * 0.5, min(pw, ph) * 0.35))
            else:
                ins = int(rng.integers(-4, 6))
                cv2.rectangle(border, (bx0 + ins, by0 + ins), (bx1 - ins, by1 - ins), 255, thickness=wt)
                pockets.append(((bx0 + bx1) * 0.5, (by0 + by1) * 0.5, min(bx1 - bx0, by1 - by0) * 0.3))
                if font_list and rng.random() < 0.65 and (bx1 - bx0) >= 22 and (by1 - by0) >= 18:
                    tight_c = str(rng.choice(["P", "OS", "C-M", "NC-1", "RC-4", "40-X", "50-X", "RM-1", "RM-2", "RH-2", "RH-3"]))
                    t_box_ang = float(rng.choice([-90.0, 90.0])) if ((by1 - by0) > (bx1 - bx0) * 1.15 or rng.random() < 0.35) else 0.0
                    if rng.random() < 0.5:
                        _draw_hand_stroke_text(code_txt, tight_c, (bx0 + bx1) * 0.5, (by0 + by1) * 0.5, t_box_ang, float(rng.uniform(14, 24)), int(rng.choice([2, 3])), float(rng.uniform(-0.22, 0.22)))
                    else:
                        _draw_rotated_text(
                            code_txt, tight_c, (bx0 + bx1) * 0.5, (by0 + by1) * 0.5, t_box_ang,
                            _get_font(str(rng.choice(font_list)), int(rng.integers(14, 28))),
                            stroke_w=int(rng.choice([1, 2])), shear_x=float(rng.uniform(-0.25, 0.25)),
                        )

    # 3. Separate `code_text` (zoning/height codes, including slanted hand-drawn `1`s) vs `other_text`
    #    (chunky bold & thin 3-4 digit block numbers + street names inside street corridors).
    code_anchors: list[tuple[float, float]] = []
    if font_list:
        for bx0, by0, bx1, by1 in blocks:
            bcx, bcy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
            if rng.random() < 0.78:
                bnum = str(int(rng.integers(100, 7999))) + (str(rng.choice(["A", "B"])) if rng.random() < 0.08 else "")
                jx = float(rng.uniform(-0.28, 0.28) * (bx1 - bx0))
                jy = float(rng.uniform(-0.28, 0.28) * (by1 - by0))
                if rng.random() < 0.45:
                    _draw_hand_stroke_text(other_txt, bnum, bcx + jx, bcy + jy, 0.0, float(rng.uniform(10.0, 17.0)), int(rng.choice([1, 2, 2])), float(rng.uniform(-0.12, 0.12)))
                else:
                    fp = str(rng.choice(font_list))
                    fs = int(rng.integers(11, 20))
                    _draw_rotated_text(other_txt, bnum, bcx + jx, bcy + jy, 0.0, _get_font(fp, fs), stroke_w=int(rng.choice([0, 1, 2])))
            if rng.random() < 0.58:
                if rng.random() < 0.45:
                    px = float(rng.choice([bx0, bx1, bcx])) + float(rng.uniform(-12, 12))
                    py = float(rng.choice([by0, by1, bcy])) + float(rng.uniform(-12, 12))
                else:
                    px = bcx + float(rng.uniform(-0.22, 0.22) * (bx1 - bx0))
                    py = bcy + float(rng.uniform(-0.22, 0.22) * (by1 - by0))
                t_ang = 0.0 if rng.random() < 0.85 else float(rng.choice([-90.0, 90.0]))
                code_anchors.append((px, py))
                if rng.random() < 0.14:
                    # Perpendicular unit vector for rotated stacked lines (`t_ang` is PIL CCW degrees)
                    rad_s = math.radians(-t_ang)
                    nx_s, ny_s = -math.sin(rad_s), math.cos(rad_s)
                    if rng.random() < 0.35:
                        ncd_lines = str(rng.choice(["UPPER FILLMORE", "UNION", "INNER CLEMENT", "NORTH BEACH", "WEST PORTAL", "HAYES-GOUGH"]))
                        fs_n = int(rng.integers(16, 26))
                        fnt = _get_font(str(rng.choice(font_list)), fs_n)
                        sw = int(rng.choice([1, 2]))
                        dy = fs_n * 0.58 + sw
                        _draw_rotated_text(code_txt, ncd_lines, px - dy * nx_s, py - dy * ny_s, t_ang, fnt, stroke_w=sw)
                        _draw_rotated_text(code_txt, "NCD", px + dy * nx_s, py + dy * ny_s, t_ang, fnt, stroke_w=sw)
                    else:
                        l1, l2 = _STACKED_CODES[int(rng.integers(0, len(_STACKED_CODES)))]
                        fs = int(rng.integers(14, 24))
                        sw = int(rng.choice([0, 1]))
                        fnt = _get_font(str(rng.choice(font_list)), fs)
                        dy = fs * 0.58 + sw
                        _draw_rotated_text(code_txt, l1, px - dy * nx_s, py - dy * ny_s, t_ang, fnt, stroke_w=sw)
                        _draw_rotated_text(code_txt, l2, px + dy * nx_s, py + dy * ny_s, t_ang, fnt, stroke_w=sw)
                else:
                    code = (
                        str(rng.choice(["RH-1", "RM-1", "NC-1", "RH-1(D)", "RH-1(S)", "R-1", "M-1", "C-1", "RC-1", "RH-2", "RH-3", "RM-2", "RM-4", "NC-2", "NC-3", "P", "OS", "C-2", "C-M", "C-3-G", "40-X", "50-X", "80-130-F", "250-S"]))
                        if rng.random() < 0.55
                        else str(rng.choice(_BASE_CODES))
                    )
                    shear = float(rng.uniform(-0.28, 0.28)) if rng.random() < 0.65 else 0.0
                    is_giant = rng.random() < 0.22
                    if rng.random() < 0.50:
                        if is_giant:
                            sh_h = float(rng.uniform(42.0, 68.0))
                            sh_t = int(rng.choice([4, 5, 6, 7]))
                        else:
                            sh_h = float(rng.uniform(22.0, 42.0)) if rng.random() < 0.45 else float(rng.uniform(14.0, 24.0))
                            sh_t = int(rng.choice([2, 3, 4]))
                        _draw_hand_stroke_text(code_txt, code, px, py, t_ang, sh_h, sh_t, shear)
                    else:
                        fp = str(rng.choice(font_list))
                        if is_giant:
                            fs = int(rng.integers(48, 76))
                            sw = int(rng.choice([2, 3, 4]))
                        else:
                            fs = int(rng.integers(28, 50)) if rng.random() < 0.35 else int(rng.integers(16, 30))
                            sw = int(rng.choice([1, 2, 2])) if fs >= 28 else int(rng.choice([0, 1]))
                        _draw_rotated_text(code_txt, code, px, py, t_ang, _get_font(fp, fs), stroke_w=sw, shear_x=shear)

        for iy in range(1, len(ys) - 1, 2):
            if rng.random() < 0.65:
                sy = (ys[iy] + ys[iy + 1]) * 0.5
                sx = float(rng.uniform(45, S - 45))
                st = str(rng.choice(_STREETS))
                if rng.random() < 0.45:
                    _draw_hand_stroke_text(other_txt, st, sx, sy, 0.0, float(rng.uniform(9.5, 16.0)), int(rng.choice([1, 2])), float(rng.uniform(-0.1, 0.1)))
                else:
                    _draw_rotated_text(other_txt, st, sx, sy, 0.0, _get_font(str(rng.choice(font_list)), int(rng.integers(10, 17))), stroke_w=int(rng.choice([0, 1, 2])))
        for ix in range(1, len(xs) - 1, 2):
            if rng.random() < 0.52:
                sx = (xs[ix] + xs[ix + 1]) * 0.5
                sy = float(rng.uniform(45, S - 45))
                st = str(rng.choice(_STREETS))
                if rng.random() < 0.45:
                    _draw_hand_stroke_text(other_txt, st, sx, sy, -90.0, float(rng.uniform(9.5, 16.0)), int(rng.choice([1, 2])), 0.0)
                else:
                    _draw_rotated_text(other_txt, st, sx, sy, -90.0, _get_font(str(rng.choice(font_list)), int(rng.integers(10, 17))), stroke_w=int(rng.choice([0, 1, 2])))
        if diag_street is not None:
            x0d, y0d, x1d, y1d = diag_street
            ang_d = math.degrees(math.atan2(y1d - y0d, x1d - x0d))
            for frac in (0.30, 0.65):
                mx, my = x0d + frac * (x1d - x0d), y0d + frac * (y1d - y0d)
                _draw_hand_stroke_text(other_txt, str(rng.choice(["MARKET ST", "COLUMBUS AVE", "SILVER AVE", "MISSION ST"])), mx, my, ang_d, float(rng.uniform(13.0, 20.0)), int(rng.choice([2, 3])), 0.0)

        # Explicit text-on-zoning-border collisions so InkNet keeps BOTH text AND zoning_border through overlaps
        b_pts = np.argwhere(border[pad : pad + size : 4, pad : pad + size : 4] > 0)
        if len(b_pts):
            for _ in range(int(rng.integers(3, 6))):
                by_s, bx_s = b_pts[int(rng.integers(0, len(b_pts)))]
                px = float(pad + bx_s * 4) + float(rng.uniform(-6.0, 6.0))
                py = float(pad + by_s * 4) + float(rng.uniform(-6.0, 6.0))
                fp = str(rng.choice(font_list))
                if rng.random() < 0.35:
                    _draw_rotated_text(other_txt, str(rng.choice(_STREETS)), px, py, float(rng.choice([0.0, -90.0, 90.0])), _get_font(fp, int(rng.integers(10, 16))), stroke_w=int(rng.choice([0, 1])))
                else:
                    s_txt = str(rng.choice(_BORDER_COLLISION_CODES))
                    _draw_rotated_text(code_txt, s_txt, px, py, float(rng.choice([0.0, 0.0, 90.0, -90.0])), _get_font(fp, int(rng.integers(16, 40))), stroke_w=int(rng.choice([1, 2])), shear_x=float(rng.uniform(-0.22, 0.22)))
                    code_anchors.append((px, py))

    # 4. Realistic SF leader arrows (68% of tiles, 1-3 arrows, >= 12 px = 36 ft long covering real short arrows
    #    as well as non-box sliver/corridor targets and occasional dual flanking arrows!)
    def _stamp_arrow(sx: float, sy: float, tx: float, ty: float) -> None:
        dx, dy = tx - sx, ty - sy
        chord = max(math.hypot(dx, dy), 1e-3)
        if chord < 12.0:
            return
        ux, uy = dx / chord, dy / chord
        nx, ny = -uy, ux
        u_sh = float(rng.random())
        if u_sh < 0.22:
            pts = np.array([[sx, sy], [tx, ty]], dtype=np.float64)
            tan_x, tan_y = ux, uy
        elif u_sh < 0.85:
            b_lo = min(4.0, 0.25 * chord)
            b_hi = max(b_lo + 1.0, min(36.0, 0.65 * chord))
            bend = float(rng.choice([-1.0, 1.0]) * rng.uniform(b_lo, b_hi))
            tm = float(rng.uniform(0.30, 0.70))
            mx, my = sx + tm * dx + bend * nx, sy + tm * dy + bend * ny
            ts = np.linspace(0.0, 1.0, 24, dtype=np.float64)[:, None]
            pts = ((1.0 - ts) ** 2) * np.array([sx, sy]) + 2.0 * (1.0 - ts) * ts * np.array([mx, my]) + (ts ** 2) * np.array([tx, ty])
            tvx, tvy = tx - mx, ty - my
            tvn = max(math.hypot(tvx, tvy), 1e-3)
            tan_x, tan_y = tvx / tvn, tvy / tvn
        else:
            b_lo = min(5.0, 0.25 * chord)
            b_hi = max(b_lo + 1.0, min(30.0, 0.55 * chord))
            bend = float(rng.choice([-1.0, 1.0]) * rng.uniform(b_lo, b_hi))
            tm = float(rng.uniform(0.35, 0.70))
            mx, my = sx + tm * dx + bend * nx, sy + tm * dy + bend * ny
            pts = np.array([[sx, sy], [mx, my], [tx, ty]], dtype=np.float64)
            tvx, tvy = tx - mx, ty - my
            tvn = max(math.hypot(tvx, tvy), 1e-3)
            tan_x, tan_y = tvx / tvn, tvy / tvn

        tnx, tny = -tan_y, tan_x
        thick = int(rng.choice([1, 2, 2, 3]))
        cv2.polylines(arr_shaft, [np.rint(pts).astype(np.int32)], False, 255, thickness=thick, lineType=cv2.LINE_AA)
        u_tip = float(rng.random())
        tc, tr = int(round(tx)), int(round(ty))
        if u_tip < 0.65:
            rad = int(rng.choice([3, 3, 4, 4, 5]))
            cv2.circle(arr_tip, (tc, tr), rad, 255, thickness=-1, lineType=cv2.LINE_AA)
        elif u_tip < 0.86:
            hl = min(float(rng.uniform(6.5, 11.5)), 0.45 * chord)
            hw = min(float(rng.uniform(3.0, 5.0)), 0.25 * chord)
            tri = np.array([[tx, ty], [tx - hl * tan_x + hw * tnx, ty - hl * tan_y + hw * tny], [tx - hl * tan_x - hw * tnx, ty - hl * tan_y - hw * tny]])
            cv2.fillConvexPoly(arr_tip, np.rint(tri).astype(np.int32), 255, lineType=cv2.LINE_AA)
        else:
            hl = min(float(rng.uniform(6.5, 11.0)), 0.45 * chord)
            hw = min(float(rng.uniform(3.0, 4.8)), 0.25 * chord)
            b1 = (int(round(tx - hl * tan_x + hw * tnx)), int(round(ty - hl * tan_y + hw * tny)))
            b2 = (int(round(tx - hl * tan_x - hw * tnx)), int(round(ty - hl * tan_y - hw * tny)))
            cv2.line(arr_tip, (tc, tr), b1, 255, thickness=thick, lineType=cv2.LINE_AA)
            cv2.line(arr_tip, (tc, tr), b2, 255, thickness=thick, lineType=cv2.LINE_AA)

    if rng.random() < 0.68:
        n_arr = int(rng.integers(1, 4))
        for a_i in range(n_arr):
            placed = False
            short_mode = rng.random() < 0.25
            anc_xy: tuple[float, float] | None = None
            if pockets and code_anchors and (a_i == 0 or rng.random() < 0.55):
                px_p, py_p, pr_p = pockets[int(rng.integers(0, len(pockets)))]
                tx = px_p + float(rng.uniform(-pr_p * 0.4, pr_p * 0.4))
                ty = py_p + float(rng.uniform(-pr_p * 0.4, pr_p * 0.4))
                d_lo, d_hi = (16.0, 46.0) if short_mode else (28.0, 125.0)
                cands = [i for i, (ax, ay) in enumerate(code_anchors) if d_lo <= math.hypot(ax - tx, ay - ty) <= d_hi]
                if cands:
                    ax, ay = code_anchors[cands[int(rng.integers(0, len(cands)))]]
                    d_at = math.hypot(tx - ax, ty - ay)
                    ang = math.atan2(ty - ay, tx - ax)
                    r_off = float(rng.uniform(4.0, min(20.0, max(4.5, d_at - 12.5))))
                    sx, sy = ax + r_off * math.cos(ang), ay + r_off * math.sin(ang)
                    anc_xy = (ax, ay)
                    placed = True
                else:
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    seg = float(rng.uniform(13.0, 32.0)) if short_mode else float(rng.uniform(32.0, 105.0))
                    sx, sy = tx - seg * math.cos(ang), ty - seg * math.sin(ang)
                    anc_xy = (sx - 16.0 * math.cos(ang), sy - 16.0 * math.sin(ang))
                    if font_list:
                        ac = str(rng.choice(["RM-1", "RM-2", "RM-3", "RH-2", "RH-3", "NC-1", "C-3-G", "P"]))
                        _draw_hand_stroke_text(code_txt, ac, anc_xy[0], anc_xy[1], 0.0, float(rng.uniform(15.0, 25.0)), int(rng.choice([2, 3])), float(rng.uniform(-0.2, 0.2)))
                    placed = True
            if not placed:
                z_pts = np.argwhere(border[pad : pad + size : 6, pad : pad + size : 6] > 0)
                if len(z_pts):
                    zy, zx = z_pts[int(rng.integers(0, len(z_pts)))]
                    wx_z, wy_z = float(pad + zx * 6), float(pad + zy * 6)
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    r_back = float(rng.uniform(8.0, 22.0)) if short_mode else float(rng.uniform(22.0, 75.0))
                    r_fwd = float(rng.uniform(6.0, 18.0)) if short_mode else float(rng.uniform(12.0, 38.0))
                    sx, sy = wx_z - r_back * math.cos(ang), wy_z - r_back * math.sin(ang)
                    tx, ty = wx_z + r_fwd * math.cos(ang), wy_z + r_fwd * math.sin(ang)
                    anc_xy = (sx - 16.0 * math.cos(ang), sy - 16.0 * math.sin(ang))
                    if font_list and rng.random() < 0.7:
                        ac = str(rng.choice(["RM-1", "RH-2", "NC-1", "RH-1(S)", "C-2", "P"]))
                        _draw_hand_stroke_text(code_txt, ac, anc_xy[0], anc_xy[1], 0.0, float(rng.uniform(15.0, 25.0)), int(rng.choice([2, 3])), float(rng.uniform(-0.2, 0.2)))
                else:
                    sx, sy = float(rng.uniform(pad, pad + size)), float(rng.uniform(pad, pad + size))
                    ang = float(rng.uniform(0.0, 2.0 * math.pi))
                    seg = float(rng.uniform(13.0, 32.0)) if short_mode else float(rng.uniform(32.0, 105.0))
                    tx, ty = sx + seg * math.cos(ang), sy + seg * math.sin(ang)
                    anc_xy = (sx - 12.0 * math.cos(ang), sy - 12.0 * math.sin(ang))
            _stamp_arrow(sx, sy, tx, ty)
            # ~15% dual-arrow label: add a second flanking arrow starting from the same code anchor!
            if a_i == 0 and anc_xy is not None and rng.random() < 0.15:
                ang2 = math.atan2(ty - sy, tx - sx) + float(rng.choice([-1.0, 1.0]) * rng.uniform(1.0, math.pi))
                seg2 = float(rng.uniform(16.0, 52.0))
                sx2 = anc_xy[0] + 10.0 * math.cos(ang2)
                sy2 = anc_xy[1] + 10.0 * math.sin(ang2)
                _stamp_arrow(sx2, sy2, sx2 + seg2 * math.cos(ang2), sy2 + seg2 * math.sin(ang2))

    # Full [-90, +90] sheet/street orientation coverage (arrows already span full 360 deg via `_stamp_arrow`).
    ang = float(rng.choice([-90.0, -45.0, -37.0, -9.0, 0.0, 0.0, 9.0, 37.0, 45.0, 90.0, float(rng.uniform(-90.0, 90.0))]))
    M = cv2.getRotationMatrix2D((S * 0.5, S * 0.5), -ang, 1.0)
    layers_raw = [code_txt, other_txt, border, block, arr_shaft, arr_tip]
    # Binarize every layer identically BEFORE forming `raw_f` so `LINE_8` borders/blocks and `LINE_AA` text/arrows
    # share identical edge sharpness (no anti-aliasing shortcut!); scan optics are applied uniformly to `raw_f` below.
    warped_f: list[np.ndarray] = []
    for im in layers_raw:
        w_im = cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_LINEAR, borderValue=0)
        warped_f.append((w_im[pad : pad + size, pad : pad + size] > 110).astype(np.float32))

    raw_f = np.zeros((size, size), dtype=np.float32)
    for wf in warped_f:
        raw_f = np.maximum(raw_f, wf)
    # Symmetric 3x3 cross morphology (zero 0.5-px shift!)
    if rng.random() < 0.35:
        k_sym = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        if rng.random() < 0.55:
            raw_f = cv2.dilate(raw_f, k_sym)
            warped_f = [cv2.dilate(wf, k_sym) for wf in warped_f]
        else:
            raw_f = cv2.erode(raw_f, k_sym)
            warped_f = [np.minimum(wf, raw_f) for wf in warped_f]
    # Multi-era shared optics applied uniformly to `raw_f`:
    #   - ~40% crisp digital / resampled 1-bit scan (`2000-digital-zoning`, `1996-2000-zoning`),
    #   - ~60% scanned grayscale PSF blur + ink-contrast jitter (`1948`..`1996`).
    u_opt = float(rng.random())
    if u_opt < 0.25:
        pass  # crisp 1-bit strokes
    elif u_opt < 0.45:
        # Realistic sheet-to-3ft/px resampling anti-aliasing (e.g. 4.03 -> 3.0 ft/px)
        ds_s = int(round(size * float(rng.uniform(0.68, 0.88))))
        small = cv2.resize(raw_f, (ds_s, ds_s), interpolation=cv2.INTER_AREA)
        raw_f = cv2.resize(small, (size, size), interpolation=cv2.INTER_LINEAR)
    else:
        sig = float(rng.uniform(0.35, 0.85))
        raw_f = cv2.GaussianBlur(raw_f, (3, 3), sigmaX=sig)
        gain = float(rng.uniform(0.76, 1.10))
        raw_f = np.clip(raw_f * gain, 0.0, 1.0)
    if rng.random() < 0.30:
        holes = rng.random((size, size)) < 0.012
        raw_f[holes] *= float(rng.uniform(0.0, 0.35))
    if rng.random() < 0.25:
        noise = rng.random((size, size)) < 0.002
        raw_f[noise] = np.maximum(raw_f[noise], float(rng.uniform(0.35, 0.95)))

    ink_vis = raw_f > (INKNET_PAPER_CUTOFF / 255.0)
    tgt = np.stack([((wf > 0.5) & ink_vis).astype(np.float32) for wf in warped_f], axis=0)
    return raw_f[None, :, :].astype(np.float32), tgt


class _ConvBlock(nn.Module):
    """GroupNorm + SiLU double-conv block (immune to synthetic-vs-real BatchNorm stat drift)."""

    def __init__(self, ci: int, co: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(co), co),
            nn.SiLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(co), co),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ASPP(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        mid = c // 2
        self.b0 = nn.Sequential(nn.Conv2d(c, mid, 1, bias=False), nn.GroupNorm(_gn_groups(mid), mid), nn.SiLU(inplace=True))
        self.b1 = nn.Sequential(nn.Conv2d(c, mid, 3, padding=2, dilation=2, bias=False), nn.GroupNorm(_gn_groups(mid), mid), nn.SiLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(c, mid, 3, padding=4, dilation=4, bias=False), nn.GroupNorm(_gn_groups(mid), mid), nn.SiLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(mid * 3, c, 1, bias=False), nn.GroupNorm(_gn_groups(c), c), nn.SiLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x)], dim=1))


class InkNet(nn.Module):
    """4-level dilated-ASPP 2D U-Net (`~2.29M` params at `width=24`, receptive field `> 700 ft` at `3 ft/px`)
    predicting 6 independent logits `[code_text, other_text, zoning_border, block_line, arrow_shaft, arrow_tip]`."""

    def __init__(self, width: int = DEFAULT_WIDTH, out_ch: int = INKNET_CHANNELS):
        super().__init__()
        self.width = width
        self.out_ch = out_ch
        w = width
        self.e1 = _ConvBlock(1, w)
        self.e2 = _ConvBlock(w, w * 2)
        self.e3 = _ConvBlock(w * 2, w * 4)
        self.e4 = _ConvBlock(w * 4, w * 8)
        self.e5 = _ConvBlock(w * 8, w * 8)
        self.aspp = _ASPP(w * 8)
        self.pool = nn.MaxPool2d(2)
        self.d4 = _ConvBlock(w * 16, w * 4)
        self.d3 = _ConvBlock(w * 8, w * 2)
        self.d2 = _ConvBlock(w * 4, w)
        self.d1 = _ConvBlock(w * 2, w)
        self.head = nn.Conv2d(w, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.e1(x)
        s2 = self.e2(self.pool(s1))
        s3 = self.e3(self.pool(s2))
        s4 = self.e4(self.pool(s3))
        b = self.aspp(self.e5(self.pool(s4)))
        u4 = self.d4(torch.cat([F.interpolate(b, size=s4.shape[2:], mode="bilinear", align_corners=False), s4], dim=1))
        u3 = self.d3(torch.cat([F.interpolate(u4, size=s3.shape[2:], mode="bilinear", align_corners=False), s3], dim=1))
        u2 = self.d2(torch.cat([F.interpolate(u3, size=s2.shape[2:], mode="bilinear", align_corners=False), s2], dim=1))
        u1 = self.d1(torch.cat([F.interpolate(u2, size=s1.shape[2:], mode="bilinear", align_corners=False), s1], dim=1))
        return self.head(u1)


def _blend_window(h: int, w: int, overlap: int) -> np.ndarray:
    """2D raised-cosine taper window for seamless overlapping tile stitching."""
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    ramp = min(overlap, h // 2, w // 2)
    if ramp > 1:
        t = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, ramp, dtype=np.float32))
        t = np.maximum(t, 1e-3)
        wy[:ramp] = t
        wy[-ramp:] = t[::-1]
        wx[:ramp] = t
        wx[-ramp:] = t[::-1]
    return wy[:, None] * wx[None, :]


def load_inknet(model_dir: Path | None = None, device: torch.device | str | None = None) -> InkNet:
    """Load the trained `InkNet` checkpoint (cached in memory per `(dir, device)`)."""
    mdir = Path(model_dir or paths.INKNET_MODEL_DIR)
    dev = torch.device(device or find_device.default_device())
    key = (str(mdir.resolve()), str(dev))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    ckpt_p = mdir / "inknet.pt"
    if not ckpt_p.is_file():
        raise FileNotFoundError(
            f"missing InkNet checkpoint {ckpt_p}; run `sfzmaps zonereader inknet-train` first"
        )
    ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
    ck_ver = int(ck.get("version", 0))
    if ck_ver != INKNET_VERSION:
        raise ValueError(
            f"Checkpoint {ckpt_p} has version={ck_ver}, expected INKNET_VERSION={INKNET_VERSION}; "
            "retrain with `sfzmaps zonereader inknet-train`"
        )
    net = InkNet(width=int(ck.get("width", DEFAULT_WIDTH)), out_ch=int(ck.get("out_ch", INKNET_CHANNELS))).to(dev)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    _MODEL_CACHE[key] = net
    return net


@torch.no_grad()
def predict_ink_layers_6ch(
    net: InkNet,
    ink_u8: np.ndarray,
    ft_per_px: float = INKNET_FT_PER_PX,
    device: torch.device | str | None = None,
    tile: int = 384,
    overlap: int = 64,
    batch_size: int = 8,
) -> np.ndarray:
    """Run 6-channel continuous-ink `InkNet` over a full sheet (`ink_u8` uint8, `0..255`), automatically scaling
    to `3.0 ft/px` with zero binarization threshold cliff and returning `(H, W, 6)` uint8
    `[code_text, other_text, zoning_border, block_line, arrow_shaft, arrow_tip]` masked to `ink_u8 > INKNET_PAPER_CUTOFF`."""
    H0, W0 = ink_u8.shape
    ink_mask0 = ink_u8 > INKNET_PAPER_CUTOFF
    if not ink_mask0.any():
        return np.zeros((H0, W0, INKNET_CHANNELS), dtype=np.uint8)

    dev = torch.device(device) if device is not None else next(net.parameters()).device
    scale = float(ft_per_px) / INKNET_FT_PER_PX
    resized = abs(scale - 1.0) > 0.08
    if resized:
        w3 = max(16, int(round(W0 * scale)))
        h3 = max(16, int(round(H0 * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        work = cv2.resize(ink_u8, (w3, h3), interpolation=interp).astype(np.float32) * (1.0 / 255.0)
    else:
        work = ink_u8.astype(np.float32) * (1.0 / 255.0)

    H, W = work.shape
    if H <= tile and W <= tile:
        ph = ((H + 15) // 16) * 16 - H
        pw = ((W + 15) // 16) * 16 - W
        inp = np.pad(work, ((0, ph), (0, pw)), mode="constant") if (ph or pw) else work
        pr = torch.sigmoid(net(torch.from_numpy(inp[None, None]).to(dev)))[0, :, :H, :W].cpu().numpy()
    else:
        step = max(64, tile - overlap)
        ys = list(range(0, max(1, H - tile + 1), step))
        if not ys or ys[-1] + tile < H:
            ys.append(max(0, H - tile))
        xs = list(range(0, max(1, W - tile + 1), step))
        if not xs or xs[-1] + tile < W:
            xs.append(max(0, W - tile))

        acc = np.zeros((INKNET_CHANNELS, H, W), dtype=np.float32)
        wgt = np.zeros((H, W), dtype=np.float32)
        win_cache: dict[tuple[int, int], np.ndarray] = {}

        coords: list[tuple[int, int, int, int]] = []
        for y0 in ys:
            y1 = min(H, y0 + tile)
            for x0 in xs:
                x1 = min(W, x0 + tile)
                if work[y0:y1, x0:x1].any():
                    coords.append((y0, y1, x0, x1))

        by_shape: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for c in coords:
            by_shape.setdefault((c[1] - c[0], c[3] - c[2]), []).append(c)

        for (th, tw), clist in by_shape.items():
            ph = ((th + 15) // 16) * 16 - th
            pw = ((tw + 15) // 16) * 16 - tw
            if (th, tw) not in win_cache:
                win_cache[(th, tw)] = _blend_window(th, tw, overlap)
            win = win_cache[(th, tw)]
            for s in range(0, len(clist), batch_size):
                batch_c = clist[s : s + batch_size]
                arr = np.zeros((len(batch_c), 1, th + ph, tw + pw), dtype=np.float32)
                for bi, (y0, y1, x0, x1) in enumerate(batch_c):
                    arr[bi, 0, :th, :tw] = work[y0:y1, x0:x1]
                probs = torch.sigmoid(net(torch.from_numpy(arr).to(dev)))[:, :, :th, :tw].cpu().numpy()
                for bi, (y0, y1, x0, x1) in enumerate(batch_c):
                    acc[:, y0:y1, x0:x1] += probs[bi] * win[None, :, :]
                    wgt[y0:y1, x0:x1] += win

        pr = acc / np.maximum(wgt[None, :, :], 1e-6)

    if dev.type == "mps":
        torch.mps.empty_cache()

    out = np.zeros((H0, W0, INKNET_CHANNELS), dtype=np.uint8)
    for ch in range(INKNET_CHANNELS):
        p = pr[ch]
        if resized:
            p = cv2.resize(p, (W0, H0), interpolation=cv2.INTER_LINEAR)
        u8 = np.clip(np.rint(p * 255.0), 0, 255).astype(np.uint8)
        u8[~ink_mask0] = 0
        out[..., ch] = u8
    return out


@torch.no_grad()
def predict_ink_layers(
    net: InkNet,
    ink_u8: np.ndarray,
    ft_per_px: float = INKNET_FT_PER_PX,
    device: torch.device | str | None = None,
    tile: int = 384,
    overlap: int = 64,
    batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run `InkNet` and return the 3 consolidated layers `(all_text_u8, border_u8, block_u8)` at `ink_u8.shape`."""
    l6 = predict_ink_layers_6ch(net, ink_u8, ft_per_px=ft_per_px, device=device, tile=tile, overlap=overlap, batch_size=batch_size)
    return np.maximum(l6[..., 0], l6[..., 1]), l6[..., 2], l6[..., 3]


def _inknet_cache_tag(model_dir: Path | None = None) -> str:
    mdir = Path(model_dir or paths.INKNET_MODEL_DIR)
    ckpt_p = mdir / "inknet.pt"
    if not ckpt_p.is_file():
        return f"v{INKNET_VERSION}"
    st = ckpt_p.stat()
    key = (str(ckpt_p.resolve()), int(st.st_mtime_ns), int(st.st_size))
    with _TAG_CACHE_LOCK:
        tag = _TAG_CACHE.get(key)
    if tag is None:
        tag = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()[:16]
        with _TAG_CACHE_LOCK:
            _TAG_CACHE[key] = tag
    return tag


def try_load_cached_ink_layers_6ch(
    series: str,
    sheet: str,
    shape: tuple[int, int],
    model_dir: Path | None = None,
) -> np.ndarray | None:
    """Return cached `(H, W, 6)` uint8 `InkNet` layers from disk if present and matching `shape`, else `None`.
    Pure CPU/IO (never invokes MPS), safe to run on a background prefetch thread."""
    tag = _inknet_cache_tag(model_dir)
    cdir = paths.ZONEREADER_ROOT / "_inknet_cache" / tag / series
    p1 = cdir / f"{sheet}_layers.png"
    p2 = cdir / f"{sheet}_layers2.png"
    if p1.is_file() and p2.is_file():
        b1 = cv2.imread(str(p1), cv2.IMREAD_COLOR)
        b2 = cv2.imread(str(p2), cv2.IMREAD_COLOR)
        if b1 is not None and b2 is not None and b1.shape[:2] == shape and b2.shape[:2] == shape:
            cv2.cvtColor(b1, cv2.COLOR_BGR2RGB, dst=b1)
            cv2.cvtColor(b2, cv2.COLOR_BGR2RGB, dst=b2)
            out = np.empty((shape[0], shape[1], 6), dtype=np.uint8)
            out[..., :3] = b1
            out[..., 3:6] = b2
            return out
    return None


def load_or_predict_ink_layers_6ch(
    series: str,
    sheet: str,
    ink_u8: np.ndarray,
    ft_per_px: float,
    model_dir: Path | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Return cached `(H, W, 6)` uint8 `[code_text, other_text, zoning_border, block_line, arrow_shaft, arrow_tip]`
    predicted by `InkNet` for `(series, sheet)` (packed as two lossless RGB PNGs keyed by `inknet.pt` hash)."""
    cached = try_load_cached_ink_layers_6ch(series, sheet, ink_u8.shape, model_dir=model_dir)
    if cached is not None:
        return cached
    tag = _inknet_cache_tag(model_dir)
    cdir = paths.ZONEREADER_ROOT / "_inknet_cache" / tag / series
    p1 = cdir / f"{sheet}_layers.png"
    p2 = cdir / f"{sheet}_layers2.png"
    model = load_inknet(model_dir=model_dir, device=device)
    l6 = predict_ink_layers_6ch(model, ink_u8, ft_per_px=ft_per_px, device=device)
    cdir.mkdir(parents=True, exist_ok=True)
    for dst, rgb in ((p1, l6[..., :3]), (p2, l6[..., 3:6])):
        tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.tmp.png")
        if not cv2.imwrite(str(tmp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            tmp.unlink(missing_ok=True)
            raise OSError(f"failed to write InkNet layer cache {tmp}")
        os.replace(tmp, dst)
    return l6


def load_or_predict_ink_layers(
    series: str,
    sheet: str,
    ink_u8: np.ndarray,
    ft_per_px: float,
    model_dir: Path | None = None,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Return cached `(H, W, 3)` uint8 `[all_text, zoning_border, block_line]` from the 6-channel `InkNet` cache."""
    l6 = load_or_predict_ink_layers_6ch(series, sheet, ink_u8, ft_per_px, model_dir=model_dir, device=device)
    return np.stack([np.maximum(l6[..., 0], l6[..., 1]), l6[..., 2], l6[..., 3]], axis=-1)


def sheet_ft_per_px(tr, shape: tuple[int, int]) -> float:
    """Measure approximate feet-per-pixel of a sheet from its `SheetTransform` near the image center."""
    h, w = shape
    cx, cy = w * 0.5, h * 0.5
    pts = np.array([[cx, cy], [cx + 200.0, cy], [cx, cy + 200.0]], dtype=np.float64)
    wpts = np.asarray(tr.to_world(pts), dtype=np.float64)
    if np.all(np.isfinite(wpts)):
        dx = float(np.hypot(wpts[1, 0] - wpts[0, 0], wpts[1, 1] - wpts[0, 1])) / 200.0
        dy = float(np.hypot(wpts[2, 0] - wpts[0, 0], wpts[2, 1] - wpts[0, 1])) / 200.0
        fpp = 0.5 * (dx + dy)
        if 0.2 <= fpp <= 20.0:
            return fpp
    return INKNET_FT_PER_PX


def load_ink_and_transform(series: str, sheet: str):
    """Return `(ink_u8 [0=paper, 255=ink], keep_mask, SheetTransform)` normalized per sheet so 1-bit and 8-bit scans
    share identical dynamic range."""
    from sfzmaps import config
    from sfzmaps.transform import SheetTransform
    from sfzmaps.zonereader import page as page_mod

    img = page_mod.load_page(sheet, series=series)
    crop = page_mod.load_crop(sheet, shape=img.shape, series=series)
    if img.dtype == np.uint8:
        mask_u8 = crop.view(np.uint8) if crop.dtype == np.bool_ else (crop != 0).astype(np.uint8)
        hist = cv2.calcHist([img], [0], mask_u8, [256], [0, 256]).ravel().astype(np.int64)
        n_pix = int(hist.sum())
        if n_pix > 0:
            cdf = np.cumsum(hist)

            def _hist_pct(q: float) -> float:
                pos = (q / 100.0) * (n_pix - 1)
                lo = int(math.floor(pos))
                hi = int(math.ceil(pos))
                v_lo = int(np.searchsorted(cdf, lo + 1))
                v_hi = int(np.searchsorted(cdf, hi + 1))
                return v_lo + (pos - lo) * (v_hi - v_lo)

            p01, p90 = _hist_pct(1.0), _hist_pct(90.0)
        else:
            p01, p90 = 0.0, 255.0
        denom = max(float(p90 - p01), 40.0)
        lut = np.rint(np.clip((float(p90) - np.arange(256, dtype=np.float32)) / denom, 0.0, 1.0) * 255.0).astype(np.uint8)
        ink_u8 = lut[img]
        ink_u8[~crop] = 0
    else:
        vals = img[crop]
        p01, p90 = np.percentile(vals, [1, 90])
        denom = max(float(p90 - p01), 40.0)
        ink = np.clip((float(p90) - img.astype(np.float32)) / denom, 0.0, 1.0)
        ink[~crop] = 0.0
        ink_u8 = np.rint(ink * 255.0).astype(np.uint8)
    folder = config.DATA_DIR / "warp" / series / sheet
    tr = SheetTransform.from_json(json.loads((folder / "transform.json").read_text()), folder=folder)
    return ink_u8, crop, tr


def load_ink_stripped_and_transform(series: str, sheet: str, device: str | None = None):
    """Return `(ink_u8, layers_u8, keep_mask, SheetTransform)` where `layers_u8` is `(H, W, 3)` uint8
    `[text, zoning_border, block_line]` predicted by `InkNet` and cached per sheet."""
    ink_u8, crop, tr = load_ink_and_transform(series, sheet)
    fpp = sheet_ft_per_px(tr, ink_u8.shape)
    layers_u8 = load_or_predict_ink_layers(series, sheet, ink_u8, fpp, device=device)
    return ink_u8, layers_u8, crop, tr


def train_inknet(
    out_dir: Path | None = None,
    device: str | None = None,
    steps: int = DEFAULT_STEPS,
    width: int = DEFAULT_WIDTH,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Train `InkNet` strictly on synthetic SF-style map tiles and write atomically to `paths.INKNET_MODEL_DIR`."""
    t0 = time.time()
    dev = torch.device(device or find_device.default_device())
    target = Path(out_dir or paths.INKNET_MODEL_DIR)
    part = runs.fresh_folder(target)
    fonts = _available_fonts()
    if not fonts:
        raise RuntimeError("no system fonts found for InkNet synthetic tile generation")

    torch.manual_seed(seed)
    net = InkNet(width=width, out_ch=INKNET_CHANNELS).to(dev)
    nn.init.constant_(net.head.bias, -2.0)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=3e-5)

    def _gen_batch(batch_seed: int, n_items: int) -> tuple[np.ndarray, np.ndarray]:
        brng = np.random.default_rng(batch_seed)
        xs_b, ys_b = [], []
        for _ in range(n_items):
            x1, y1 = make_synth_tile(brng, size=DEFAULT_TILE_SIZE, fonts=fonts)
            xs_b.append(x1)
            ys_b.append(y1)
        return np.stack(xs_b), np.stack(ys_b)

    ink_thr = INKNET_PAPER_CUTOFF / 255.0
    with gpu.gpu_turn(exclusive=True, device=dev), concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        net.train()
        ema_loss = 0.0
        futs = [pool.submit(_gen_batch, seed + 300_000 + s, 10) for s in range(min(4, steps))]
        for step in range(steps):
            if step + 4 < steps:
                futs.append(pool.submit(_gen_batch, seed + 300_000 + step + 4, 10))
            x_np, y_np = futs.pop(0).result()
            x = torch.from_numpy(x_np).to(dev)
            y = torch.from_numpy(y_np).to(dev)

            logits = net(x)
            ink_m = (x > ink_thr).float()
            ink_sum = ink_m.sum().clamp_min(1.0)
            p_sig = torch.sigmoid(logits)
            bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            bce_ch = (bce * ink_m).sum(dim=(0, 2, 3)) / ink_sum
            probs = p_sig * ink_m
            y_ink = y * ink_m
            inter = (probs * y_ink).sum(dim=(0, 2, 3))
            denom = probs.sum(dim=(0, 2, 3)) + y_ink.sum(dim=(0, 2, 3))
            dice_ch = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            # Equal-weight per-channel (BCE + Soft-Dice): Soft-Dice is naturally prevalence-invariant across 0.2%-32%
            # channels without hand-tuned multipliers or homoscedastic downweighting of rare deterministic channels.
            loss = (bce_ch + dice_ch).mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            sched.step()
            lv = float(loss.item())
            ema_loss = lv if step == 0 else (0.95 * ema_loss + 0.05 * lv)
            if (step + 1) % 400 == 0 or step == 0 or step + 1 == steps:
                print(f"InkNet step {step+1}/{steps}: ema_loss={ema_loss:.4f} ({time.time()-t0:.1f}s)", flush=True)

        # Held-out synthetic validation across 64 fresh tiles
        net.eval()
        val_rng = np.random.default_rng(seed + 9999)
        tp = np.zeros(INKNET_CHANNELS, dtype=np.float64)
        fp = np.zeros(INKNET_CHANNELS, dtype=np.float64)
        fn = np.zeros(INKNET_CHANNELS, dtype=np.float64)
        cross_tp = cross_tot = 0.0
        zbd_cross_tp = zbd_cross_tot = 0.0
        with torch.no_grad():
            for _ in range(8):
                xs, ys = [], []
                for _ in range(8):
                    x1, y1 = make_synth_tile(val_rng, size=DEFAULT_TILE_SIZE, fonts=fonts)
                    xs.append(x1)
                    ys.append(y1)
                x = torch.from_numpy(np.stack(xs)).to(dev)
                y = np.stack(ys)
                pr = torch.sigmoid(net(x)).cpu().numpy()
                ink = np.stack(xs)[:, 0] > ink_thr
                for ch in range(INKNET_CHANNELS):
                    p_b = (pr[:, ch] >= 0.5) & ink
                    t_b = (y[:, ch] > 0.5) & ink
                    tp[ch] += float((p_b & t_b).sum())
                    fp[ch] += float((p_b & ~t_b).sum())
                    fn[ch] += float((~p_b & t_b).sum())
                all_t_y = (y[:, 0] > 0.5) | (y[:, 1] > 0.5)
                all_t_p = np.maximum(pr[:, 0], pr[:, 1])
                cross = ink & all_t_y & ((y[:, 2] > 0.5) | (y[:, 3] > 0.5))
                cross_tot += float(cross.sum())
                cross_tp += float(((all_t_p >= 0.5) & cross).sum())
                zcross = ink & all_t_y & (y[:, 2] > 0.5)
                zbd_cross_tot += float(zcross.sum())
                zbd_cross_tp += float(((pr[:, 2] >= 0.5) & zcross).sum())

    f1 = [round(float(2 * tp[c] / max(2 * tp[c] + fp[c] + fn[c], 1.0)), 4) for c in range(INKNET_CHANNELS)]
    metrics = {
        "version": INKNET_VERSION,
        "arch": f"unet4_aspp_gn_w{width}_6ch_3ft",
        "out_ch": INKNET_CHANNELS,
        "ft_per_px": INKNET_FT_PER_PX,
        "steps": steps,
        "ema_loss": round(ema_loss, 4),
        "synth_code_text_f1": f1[0],
        "synth_other_text_f1": f1[1],
        "synth_border_f1": f1[2],
        "synth_block_f1": f1[3],
        "synth_arrow_shaft_f1": f1[4],
        "synth_arrow_tip_f1": f1[5],
        "synth_crossing_text_recall": round(float(cross_tp / max(cross_tot, 1.0)), 4),
        "synth_crossing_border_recall": round(float(zbd_cross_tp / max(zbd_cross_tot, 1.0)), 4),
        "seconds": round(time.time() - t0, 1),
    }
    torch.save(
        {
            "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
            "width": width,
            "out_ch": INKNET_CHANNELS,
            "version": INKNET_VERSION,
            "ft_per_px": INKNET_FT_PER_PX,
            "metrics": metrics,
        },
        part / "inknet.pt",
    )
    (part / "training.json").write_text(json.dumps(metrics, indent=1) + "\n")
    runs.replace_folder(part, target)
    _MODEL_CACHE.clear()
    log.info("InkNet trained: %s", metrics)
    return metrics
