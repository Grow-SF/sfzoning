"""Synthetic multi-era SF map scene & strip generator (`_SynthSceneGen`) for `ZoneSpotter v2`."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sfzmaps.zonereader import codes
from sfzmaps.zonereader.codenet import glyphbank
from sfzmaps.zonereader.codenet.infer import era_code_vocabulary
from sfzmaps.zonereader.codenet.model import (
    BASE_CODES as _BASE_CODES,
    CANDIDATE_FONTS as _CANDIDATE_FONTS,
    MAX_DEC_STEPS,
    encode_text,
    obb_overlap,
)
from sfzmaps.zonereader.codenet.spotter_model import (
    BOX_H_REF_FT,
    BOX_W_REF_FT,
    DENSE_PATCH_PX,
    DENSE_STRIDE,
    DETECT_FT_PER_PX,
    OFFSET_SCALE_FT,
    PATCH_PX,
    ROI_H,
    ROI_W,
    _is_compact_square,
    _oriented_rect_poly,
    _roi_framing_scalar,
)

_LONG_NCD_STRIPS = (
    "NORTH BEACH NCD", "NORTH BEACH", "HAYES-GOUGH NCD", "HAYES GOUGH NCD",
    "24TH MISSION NCD", "24TH-MISSION NCD", "24TH-NOE VALLEY NCD", "24TH NOE VALLEY NCD", "NOE VALLEY NCD",
    "WEST PORTAL AVENUE NCD", "WEST PORTAL NCD", "UPPER MARKET NCD", "VALENCIA NCD",
    "INNER CLEMENT NCD", "OUTER CLEMENT NCD", "INNER SUNSET NCD", "CASTRO NCD",
    "UNION NCD", "HAIGHT NCD", "POLK NCD", "SACRAMENTO NCD", "PACIFIC AVENUE NCD",
    "BROADWAY NCD", "JAPANTOWN NCD", "CR NC", "40-X/85-B", "200-400-S",
)

_STREET_NAMES = (
    "BATTERY ST", "SUTTER ST", "MARKET ST", "MISSION ST", "HOWARD ST", "FOLSOM ST", "HARRISON ST",
    "BRYANT ST", "BRANNAN ST", "JESSIE ST", "STEVENSON", "VALENCIA ST", "GUERRERO ST", "DOLORES ST",
    "CHURCH ST", "SANCHEZ ST", "NOE ST", "CASTRO ST", "TWENTY-FOURTH", "TWENTY-FIRST", "SIXTEENTH ST",
    "GEARY BLVD", "CLEMENT ST", "CALIFORNIA ST", "SACRAMENTO ST", "WASHINGTON ST", "JACKSON ST",
    "BROADWAY", "VALLEJO ST", "GREEN ST", "UNION ST", "FILBERT ST", "CHESTNUT ST", "LOMBARD ST",
    "VAN NESS AVE", "POLK ST", "LARKIN ST", "HYDE ST", "LEAVENWORTH", "JONES ST", "TAYLOR ST",
    "FOURTH ST", "FIFTH ST", "SIXTH ST", "SEVENTH ST", "EIGHTH ST", "NINTH ST", "DAVIS ST", "FRONT ST",
    "BEALE ST", "FREMONT ST", "MAIN ST", "SPEAR ST", "STEUART ST", "PARNASSUS AVE", "JUDAH ST", "IRVING ST",
    "CENTRAL", "SHERMAN", "CLEMENTINA", "HARRIET ST", "BOARDMAN PL", "GARDEN PL", "DODGE", "DALE",
    "LANGTON ST", "RITCH ST", "MINNA ST", "NATOMA ST", "TEHAMA ST", "CLARA ST", "SHIPLEY ST",
    "S.U.D.", "FINANCIAL RUSD", "ALCOHOL RUSD", "CIVIC CENTER", "JAMES LICK", "FREEWAY",
    "NCD", "NCD", "NCD", "ENCIA", "RAYCLIFF", "ARTHUR AVE", "3RD & A", "A.F. SUD", "13H", "1SUA", "1SUB",
)

_STACKED_EXAMPLES = (
    ("350-", "S"), ("400-", "S"), ("400-", "S"), ("500-", "S"), ("300-", "S"), ("250-", "S"), ("150-", "S"),
    ("105", "-K"), ("105-", "K"), ("200-", "400-S"), ("200-", "400-S"), ("26-", "40-X"), ("26", "-40-X"),
    ("80-", "130-F"), ("40-X/", "85-B"), ("40-X/", "65-B"),
    ("RH", "-3"), ("RM", "-2"), ("CR", "NC"),
    ("NORTH BEACH", "NCD"), ("NORTH BEACH", "NCD"), ("UPPER MARKET", "NCD"), ("HAYES-GOUGH", "NCD"),
    ("HAYES", "GOUGH", "NCD"), ("CASTRO", "NCD"), ("VALENCIA", "NCD"), ("VALENCIA", "NCD"),
    ("WEST PORTAL", "NCD"), ("HAIGHT", "NCD"), ("UNION", "NCD"), ("INNER CLEMENT", "NCD"),
    ("OUTER CLEMENT", "NCD"), ("24TH-NOE VALLEY", "NCD"), ("24TH-MISSION", "NCD"),
)


def _synthesize_lines_and_inknet_dim(text_u8: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Given clean `text_u8` (uint8 0..255), synthesize realistic crossing parcel/border lines in `raw_u8`
    AND simulate `InkNet` crossing-dimming (`x0.0..0.45` on 30-55% of intersections) in `out_txt` so the
    3-ch recognizer learns to trust `x_text` for clean ink while recovering crossed strokes from `x_raw`!"""
    H, W = text_u8.shape
    lines = np.zeros((H, W), dtype=np.uint8)
    if rng.random() < 0.78:
        n_lines = int(rng.integers(1, 5))
        for _ in range(n_lines):
            thick = int(rng.choice([1, 2, 2, 3, 5]))
            mode = int(rng.integers(0, 3))
            if mode == 0:  # horizontal or near-horizontal parcel line
                y = int(rng.integers(2, max(3, H - 2)))
                dy = int(rng.integers(-6, 7))
                cv2.line(lines, (0, y), (W - 1, int(np.clip(y + dy, 0, H - 1))), 255, thick)
            elif mode == 1:  # vertical or near-vertical parcel/block line
                x = int(rng.integers(2, max(3, W - 2)))
                dx = int(rng.integers(-6, 7))
                cv2.line(lines, (x, 0), (int(np.clip(x + dx, 0, W - 1)), H - 1), 255, thick)
            else:  # diagonal line
                p1 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
                p2 = (int(rng.integers(0, W)), int(rng.integers(0, H)))
                cv2.line(lines, p1, p2, 255, thick)
    raw_u8 = np.maximum(text_u8, lines)
    out_txt = text_u8.copy()
    if lines.any() and rng.random() < 0.55:
        cross = (text_u8 > 20) & (lines > 120)
        if cross.any():
            keep_f = float(rng.uniform(0.10, 0.55))
            out_txt[cross] = np.rint(out_txt[cross].astype(np.float32) * keep_f).astype(np.uint8)
    # Simulate faint/partial InkNet line leakage stubs (`alpha=0.25..0.85`) in BOTH `x_text` and `x_raw`
    # so the recognizer learns NOT to misread touching vertical parcel borders as leading `'1'` (`50-X -> 150-X`)!
    if lines.any() and rng.random() < 0.35:
        leak_f = float(rng.uniform(0.25, 0.85))
        stub_mask = np.zeros((H, W), dtype=np.uint8)
        for _ in range(int(rng.integers(1, 3))):
            sx = int(rng.integers(0, W))
            sy = int(rng.integers(0, H))
            sw = int(rng.integers(3, max(4, min(28, W))))
            sh = int(rng.integers(6, max(7, min(36, H))))
            stub_mask[max(0, sy - sh // 2) : min(H, sy + sh // 2), max(0, sx - sw // 2) : min(W, sx + sw // 2)] = 1
        leak_px = (lines > 120) & (stub_mask > 0)
        if leak_px.any():
            out_txt[leak_px] = np.maximum(out_txt[leak_px], np.rint(lines[leak_px].astype(np.float32) * leak_f).astype(np.uint8))
    # Occasional 1-px scan ink-bleed / contrast erosion augmentation
    if rng.random() < 0.20:
        k2 = np.ones((2, 2), dtype=np.uint8)
        if rng.random() < 0.55:
            out_txt = cv2.dilate(out_txt, k2, iterations=1)
            raw_u8 = cv2.dilate(raw_u8, k2, iterations=1)
        else:
            out_txt = cv2.erode(out_txt, k2, iterations=1)
    return out_txt, raw_u8


def _random_oov_string(rng: np.random.Generator) -> str:
    """Diverse OOV uppercase strings (SF street names, 3-4 digit block numbers, and random alphanumeric strings)
    so the 2D-Attention recognizer learns general character-level OCR instead of memorizing templates!"""
    r = rng.random()
    if r < 0.35:
        return str(int(rng.integers(100, 9500)))
    if r < 0.70:
        return _STREET_NAMES[int(rng.integers(len(_STREET_NAMES)))]
    # Random character-diverse uppercase string (`3..12` chars) covering all letters, digits, `-`, `/`
    pool = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-/"
    L = int(rng.integers(3, 12))
    chars = [pool[int(rng.integers(len(pool)))] for _ in range(L)]
    if L >= 6 and rng.random() < 0.45:
        chars[int(rng.integers(2, L - 2))] = " "
    return "".join(chars).strip()


class _SynthSceneGen:
    """Generates 2-ch `[x_text, x_raw]` synthetic map scenes & 3-ch `[x_text, x_raw, mask]` warm-up strips
    matched to the empirical size distribution of audited SF human boxes!"""

    def __init__(self, glyph_bank: glyphbank.GlyphBank | None = None):
        self.fonts = [p for p in _CANDIDATE_FONTS if Path(p).is_file()]
        self._fc: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        seen_c: set[str] = set()
        merged_codes: list[str] = []
        for src_list in (
            _BASE_CODES,
            era_code_vocabulary("2000-digital-zoning"),
            era_code_vocabulary("2000-digital-height"),
        ):
            for c in src_list:
                if c not in seen_c and len(encode_text(c)) > 0:
                    seen_c.add(c)
                    merged_codes.append(c)
        self.codes = merged_codes
        self.glyph_bank = glyph_bank
        # Default empirical real box heights (ft) before fold-specific stats are set
        self._real_h_ft = np.array([70.0, 82.0, 95.0, 112.0, 132.0], dtype=np.float32)

    def set_glyph_bank(self, bank: glyphbank.GlyphBank | None) -> None:
        self.glyph_bank = bank

    def set_real_box_stats(self, box_h_ft: np.ndarray) -> None:
        valid = box_h_ft[np.isfinite(box_h_ft) & (box_h_ft >= 35.0) & (box_h_ft <= 260.0)]
        if len(valid) >= 10:
            self._real_h_ft = valid.astype(np.float32)

    def _font(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        k = (path, size)
        if k not in self._fc:
            self._fc[k] = ImageFont.truetype(path, size)
        return self._fc[k]

    def _render_tight_glyph_patch(
        self,
        text: str | tuple[str, ...],
        cap_h_px: int,
        rng: np.random.Generator,
        *,
        stacked: bool = False,
        letter_space: int = 0,
        use_glyph_bank: bool = False,
    ) -> np.ndarray:
        """Render `text` (1, 2, or 3 lines) tightly cropped to its exact inked bounding box `(gh, gw)` uint8."""
        if isinstance(text, tuple):
            lines_g = list(text)
            first_s = text[0]
        elif stacked and ("/" in text or "-" in text or " " in text):
            sep = "/" if "/" in text else (" " if " " in text else "-")
            p0, p1 = text.split(sep, 1)
            lines_g = [p0 + ("-" if sep == "-" else ("/" if sep == "/" else "")), p1]
            first_s = text
        else:
            lines_g = [text]
            first_s = text

        if use_glyph_bank and self.glyph_bank is not None and rng.random() < 0.65:
            # Fix P1-3: use exact `_HEIGHT_CODE` regex, never `first_s[0].isdigit()` (which mis-tagged `24TH MISSION`!)
            full_s = "".join(lines_g).strip().upper()
            is_h = bool(codes._HEIGHT_CODE.fullmatch(full_s)) or (full_s == "OS") or full_s.startswith("HZ-")
            st_g = "height" if is_h else ("zoning_modern" if rng.random() < 0.85 else "zoning_historic")
            rend = self.glyph_bank.render_lines(
                lines_g, max(12, cap_h_px), st_g, rng,
                letter_space_px=float(letter_space) if letter_space > 0 else None,
            )
            if rend is not None and rend.size > 0 and rend.shape[0] >= 6 and rend.shape[1] >= 4:
                return rend

        fsz = max(12, int(round(cap_h_px / 0.76)))
        f = self._font(self.fonts[int(rng.integers(len(self.fonts)))], fsz) if self.fonts else ImageFont.load_default()
        stroke = 0 if fsz < 20 else (int(rng.choice([0, 1])) if fsz < 32 else int(rng.choice([1, 1, 2])))

        # Compute tight canvas size dynamically
        cw = max(128, int(max(len(ln) for ln in lines_g) * (fsz + letter_space) * 1.3 + 48))
        ch = max(64, int(len(lines_g) * fsz * 1.6 + 48))
        tmp = Image.new("L", (cw, ch), 0)
        dr = ImageDraw.Draw(tmp)
        ox, oy = cw * 0.5, ch * 0.5
        if len(lines_g) > 1:
            bbs = [dr.textbbox((0, 0), ln, font=f) for ln in lines_g]
            ws = [max(2, b[2] - b[0]) for b in bbs]
            hs = [max(4, b[3] - b[1]) for b in bbs]
            gap = max(2, int(round(fsz * rng.uniform(0.16, 0.30))))
            tot_h = sum(hs) + gap * (len(lines_g) - 1)
            y_cur = oy - tot_h * 0.5
            for ln, b, wi, hi in zip(lines_g, bbs, ws, hs):
                dr.text((ox - wi * 0.5 - b[0], y_cur - b[1]), ln, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
                y_cur += hi + gap
        elif letter_space > 0 and len(lines_g[0]) > 1:
            s0 = lines_g[0]
            bbs = [dr.textbbox((0, 0), c, font=f) for c in s0]
            ws = [max(4, b[2] - b[0]) for b in bbs]
            hs = [max(4, b[3] - b[1]) for b in bbs]
            tw_c = sum(ws) + letter_space * (len(s0) - 1)
            x_cur = ox - tw_c * 0.5
            for c, b, wi, hi in zip(s0, bbs, ws, hs):
                dr.text((x_cur - b[0], oy - hi * 0.5 - b[1]), c, fill=255, font=f, stroke_width=stroke, stroke_fill=255)
                x_cur += wi + letter_space
        else:
            s0 = lines_g[0]
            b = dr.textbbox((0, 0), s0, font=f)
            tw_c, th_c = b[2] - b[0], b[3] - b[1]
            dr.text((ox - tw_c * 0.5 - b[0], oy - th_c * 0.5 - b[1]), s0, fill=255, font=f, stroke_width=stroke, stroke_fill=255)

        arr = np.asarray(tmp, dtype=np.uint8)
        nz_y, nz_x = np.nonzero(arr > 8)
        if len(nz_y) >= 4:
            return arr[int(nz_y.min()) : int(nz_y.max()) + 1, int(nz_x.min()) : int(nz_x.max()) + 1]
        return np.zeros((16, 24), dtype=np.uint8)

    def _stamp_patch(
        self, canvas: np.ndarray, glyph: np.ndarray, cx: float, cy: float, ang_deg: float
    ) -> None:
        gh, gw = glyph.shape
        ox, oy = gw * 0.5, gh * 0.5
        M = cv2.getRotationMatrix2D((ox, oy), ang_deg, 1.0)
        M[0, 2] += cx - ox
        M[1, 2] += cy - oy
        rot = cv2.warpAffine(glyph, M, (canvas.shape[1], canvas.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
        np.maximum(canvas, rot, out=canvas)

    def sample_tile(self, rng: np.random.Generator) -> dict:
        """Generate one 3-ch `[x_text, x_raw, x_zbd]` synthetic scene `(3, PATCH_PX, PATCH_PX)` with exact per-box
        normalized regression weights, tight `0.42w x 0.30h` cores, realistic background + between-code `x_zbd`
        zoning borders (`x_zbd <= x_raw`), simulated `InkNet` text dimming, and OOV + empty distractors."""
        code_txt_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        code_raw_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        neg_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        zbd_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        raw_div_img = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)
        t_box = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        t_core = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        t_off = np.zeros((2, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        t_size = np.zeros((2, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        t_ori = np.zeros((2, DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        w_reg = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.float32)
        m_in_full = np.zeros((PATCH_PX, PATCH_PX), dtype=np.uint8)

        grid_ang = float(rng.choice([0.0, 0.0, 7.5, -37.0, 37.0, 45.0, -45.0]) + rng.uniform(-3.0, 3.0))
        # Draw realistic thick background zoning borders (`4..9 px`, straight & stair-step) across 80% of tiles
        # (including over empty/distractor regions so `x_zbd > 0` NEVER becomes a shortcut for `code nearby`!)
        if rng.random() < 0.80:
            g_rad = math.radians(-grid_ang)
            cg, sg = math.cos(g_rad), math.sin(g_rad)
            for _ in range(int(rng.integers(2, 6))):
                thick = int(rng.integers(4, 9))
                val_z = int(rng.integers(190, 256))
                cx_z = float(rng.uniform(20, PATCH_PX - 20))
                cy_z = float(rng.uniform(20, PATCH_PX - 20))
                orth = rng.random() < 0.5
                ux, uy = (-sg, cg) if orth else (cg, sg)
                p1 = (int(round(cx_z - 220 * ux)), int(round(cy_z - 220 * uy)))
                p2 = (int(round(cx_z + 220 * ux)), int(round(cy_z + 220 * uy)))
                if rng.random() < 0.45:
                    # L-shaped / stair-stepped zoning border
                    pm = (int(round(cx_z)), int(round(cy_z)))
                    vx, vy = (-uy, ux)
                    p3 = (int(round(cx_z + float(rng.choice([-1, 1])) * 180 * vx)), int(round(cy_z + float(rng.choice([-1, 1])) * 180 * vy)))
                    cv2.line(zbd_img, p1, pm, val_z, thick)
                    cv2.line(zbd_img, pm, p3, val_z, thick)
                else:
                    cv2.line(zbd_img, p1, p2, val_z, thick)
        if rng.random() < 0.55:
            for _ in range(int(rng.integers(2, 8))):
                p1 = (int(rng.integers(4, PATCH_PX - 4)), int(rng.integers(4, PATCH_PX - 4)))
                p2 = (int(np.clip(p1[0] + rng.integers(-16, 17), 0, PATCH_PX - 1)), int(np.clip(p1[1] + rng.integers(-16, 17), 0, PATCH_PX - 1)))
                cv2.line(neg_img, p1, p2, int(rng.integers(45, 130)), int(rng.choice([1, 2])))

        neg_boxes: list[tuple[float, float, float, float, float, list[int]]] = []
        # Dense realistic SF block numbers & street names scaled for `PATCH_PX=352` (1.89x area vs 256)
        for _ in range(int(rng.integers(11, 20))):
            blk = str(int(rng.integers(100, 8999)))
            bx, by = float(rng.uniform(18, PATCH_PX - 18)), float(rng.uniform(18, PATCH_PX - 18))
            cap_b = int(rng.integers(9, 17))
            ang_b = grid_ang if rng.random() < 0.70 else 0.0
            g_b = self._render_tight_glyph_patch(blk, cap_b, rng, use_glyph_bank=(rng.random() < 0.35))
            self._stamp_patch(neg_img, g_b, bx, by, ang_b)
            neg_boxes.append((bx, by, max(45.0, (g_b.shape[1] + 6) * DETECT_FT_PER_PX), max(36.0, (g_b.shape[0] + 6) * DETECT_FT_PER_PX), -ang_b, encode_text(blk)))
        for _ in range(int(rng.integers(6, 13))):
            st = _STREET_NAMES[int(rng.integers(len(_STREET_NAMES)))]
            sx, sy = float(rng.uniform(24, PATCH_PX - 24)), float(rng.uniform(24, PATCH_PX - 24))
            cap_s = int(rng.integers(9, 16))
            ang_s = grid_ang + float(rng.choice([0.0, 90.0]))
            g_s = self._render_tight_glyph_patch(st, cap_s, rng, use_glyph_bank=(rng.random() < 0.25))
            self._stamp_patch(neg_img, g_s, sx, sy, ang_s)
            neg_boxes.append((sx, sy, max(60.0, (g_s.shape[1] + 6) * DETECT_FT_PER_PX), max(36.0, (g_s.shape[0] + 6) * DETECT_FT_PER_PX), -ang_s, encode_text(st)))
        for _ in range(3):
            ex, ey = float(rng.uniform(28, PATCH_PX - 28)), float(rng.uniform(28, PATCH_PX - 28))
            neg_boxes.append((ex, ey, float(rng.uniform(80.0, 240.0)), float(rng.uniform(45.0, 100.0)), float(rng.uniform(-90.0, 90.0)), []))

        yy_d, xx_d = np.mgrid[0:DENSE_PATCH_PX, 0:DENSE_PATCH_PX].astype(np.float32)
        xx_full = (xx_d + 0.5) * float(DENSE_STRIDE) - 0.5
        yy_full = (yy_d + 0.5) * float(DENSE_STRIDE) - 0.5
        n_codes = int(rng.choice([5, 6, 6, 7, 8]))
        pos_boxes: list[dict] = []
        placed_boxes: list[tuple[float, float, float, float, float]] = []

        for _ in range(n_codes):
            r_kind = rng.random()
            letter_space = 0
            stacked = False
            # Sample cap height directly from the empirical real-box height distribution (`self._real_h_ft`)!
            h_ft_emp = float(self._real_h_ft[int(rng.integers(len(self._real_h_ft)))]) * float(rng.uniform(0.85, 1.15))
            if r_kind < 0.18:
                code: str | tuple[str, ...] = str(rng.choice([
                    "P", "P", "P", "OS", "OS", "OS", "C-M", "C-2", "C-3-O", "C-3-G",
                    "NC-1", "RC-4", "CRNC", "CCB", "CVR", "40-X", "40-I", "50-X", "55-X", "80-X",
                    "80-D", "80-E", "RH-1", "RH-2", "RH-3", "RM-1", "RM-2", "RM-3", "350-S",
                    "HZ-1A", "HZ-3", "HZ-4A", "HZ-5", "HZ-6", "28-X", "118-K", "130-V",
                ]))
                cap_h = int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * 0.72), 14, 36))
            elif r_kind < 0.32:
                # Wide printed NCDs (`NORTH BEACH NCD`, `24TH-MISSION NCD`, `WEST PORTAL AVENUE NCD`, etc.)
                code = _LONG_NCD_STRIPS[int(rng.integers(len(_LONG_NCD_STRIPS)))]
                cap_h = int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * 0.72), 16, 30))
                letter_space = int(rng.integers(2, 10)) if rng.random() < 0.45 else 0
            elif r_kind < 0.54:
                code = _STACKED_EXAMPLES[int(rng.integers(len(_STACKED_EXAMPLES)))]
                cap_h = int(np.clip(round((h_ft_emp / DETECT_FT_PER_PX) * rng.uniform(0.75, 1.05)), 14, 34))
            elif r_kind < 0.78:
                code = self.codes[int(rng.integers(len(self.codes)))]
                cap_h = int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * 0.85), 18, 44)) if len(code) <= 6 else int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * 0.70), 15, 28))
                letter_space = int(rng.integers(4, 16)) if (len(code) <= 6 and rng.random() < 0.50) else 0
            else:
                code = self.codes[int(rng.integers(len(self.codes)))]
                stacked = ("-" in code and code[0].isdigit() and rng.random() < 0.28) or ("/" in code and rng.random() < 0.35)
                cap_h = int(np.clip(round(h_ft_emp / DETECT_FT_PER_PX * (0.55 if stacked else 0.78)), 14, 34))

            if isinstance(code, tuple):
                parts = list(code)
                ctc_str = ""
                for idx_p, p_s in enumerate(parts):
                    if idx_p == 0:
                        ctc_str = p_s
                    elif ctc_str.endswith("-") or ctc_str.endswith("/") or p_s.startswith("-"):
                        ctc_str += p_s
                    else:
                        ctc_str += " " + p_s
            else:
                ctc_str = str(code)
            toks = encode_text(ctc_str)
            if not toks or len(toks) >= MAX_DEC_STEPS:
                continue

            glyph = self._render_tight_glyph_patch(code, cap_h, rng, stacked=stacked, letter_space=letter_space, use_glyph_bank=True)
            max_span_px = float(PATCH_PX - 24)
            if glyph.shape[1] + 4.0 > max_span_px or glyph.shape[0] + 4.0 > max_span_px:
                s_fit = min((max_span_px - 4.0) / max(float(glyph.shape[1]), 1.0), (max_span_px - 4.0) / max(float(glyph.shape[0]), 1.0))
                nw = max(4, int(round(glyph.shape[1] * s_fit)))
                nh = max(4, int(round(glyph.shape[0] * s_fit)))
                if nh < 10 or nw < 8:
                    continue
                glyph = cv2.resize(glyph, (nw, nh), interpolation=cv2.INTER_AREA)
            w_px = max(14.0, float(glyph.shape[1]) + 4.0)
            h_px = max(14.0, float(glyph.shape[0]) + 4.0)
            if w_px > PATCH_PX - 16 or h_px > PATCH_PX - 16:
                continue

            ang = float(rng.choice([0.0, 0.0, 7.5, 90.0, 37.0, -37.0, 45.0, -45.0]) + rng.uniform(-6.0, 6.0))
            cw_deg = -ang
            rad = math.radians(cw_deg)
            hx = 0.5 * (abs(w_px * math.cos(rad)) + abs(h_px * math.sin(rad)))
            hy = 0.5 * (abs(w_px * math.sin(rad)) + abs(h_px * math.cos(rad)))
            if hx >= PATCH_PX * 0.5 - 6.0 or hy >= PATCH_PX * 0.5 - 6.0:
                continue

            placed = False
            wall_to_draw = None
            wall_is_thin_raw = False
            if placed_boxes and rng.random() < 0.55:
                px0, py0, pw0, ph0, pa0 = placed_boxes[-1]
                cw_deg = pa0
                ang = -cw_deg
                rad = math.radians(cw_deg)
                hx = 0.5 * (abs(w_px * math.cos(rad)) + abs(h_px * math.sin(rad)))
                hy = 0.5 * (abs(w_px * math.sin(rad)) + abs(h_px * math.cos(rad)))
                sgn = float(rng.choice([-1.0, 1.0]))
                if rng.random() < 0.55:
                    # Horizontally side-by-side adjacent district codes (`100-G | 140-H`, `C-2 | RC-4`, `80-E | 130-F`)
                    # separated 50% by a thick `x_zbd` wall and 50% by a thin `x_raw`-only (`x_zbd=0`) vertical divider!
                    gap_px = float(rng.uniform(7.0, 16.0))
                    sep = 0.5 * (pw0 + w_px) + gap_px
                    jx_sep = float(rng.uniform(-2.0, 2.0))
                    jy_sep = float(rng.uniform(-5.0, 5.0))
                    cx = px0 + sgn * sep * math.cos(rad) + jx_sep
                    cy = py0 + sgn * sep * math.sin(rad) + jy_sep
                    # Exact post-jitter midpoint between box 0's edge and box 1's edge along the reading axis
                    dx_pair, dy_pair = cx - px0, cy - py0
                    proj_u = dx_pair * math.cos(rad) + dy_pair * math.sin(rad)
                    mid_u = 0.5 * (sgn * 0.5 * pw0 + (proj_u - sgn * 0.5 * w_px))
                    mid_v = 0.5 * (-dx_pair * math.sin(rad) + dy_pair * math.cos(rad))
                    wx_m = px0 + mid_u * math.cos(rad) - mid_v * math.sin(rad)
                    wy_m = py0 + mid_u * math.sin(rad) + mid_v * math.cos(rad)
                    wall_len = max(ph0, h_px) * float(rng.uniform(1.3, 2.4))
                    wall_to_draw = (
                        (int(round(wx_m - wall_len * math.sin(rad))), int(round(wy_m + wall_len * math.cos(rad)))),
                        (int(round(wx_m + wall_len * math.sin(rad))), int(round(wy_m - wall_len * math.cos(rad)))),
                    )
                    wall_is_thin_raw = bool(rng.random() < 0.50)
                else:
                    # Vertically parallel neighbor codes (`50-X / OS`, `RH-2 / RM-2`)
                    gap_px = float(rng.uniform(5.0, 12.0))
                    sep = 0.5 * (ph0 + h_px) + gap_px
                    cx = px0 - sgn * sep * math.sin(rad) + float(rng.uniform(-10.0, 10.0))
                    cy = py0 + sgn * sep * math.cos(rad) + float(rng.uniform(-10.0, 10.0))
                    if rng.random() < 0.65:
                        wx_m = px0 - sgn * (0.5 * ph0 + 0.5 * gap_px) * math.sin(rad)
                        wy_m = py0 + sgn * (0.5 * ph0 + 0.5 * gap_px) * math.cos(rad)
                        wall_len = max(pw0, w_px) * float(rng.uniform(1.0, 1.8))
                        wall_to_draw = (
                            (int(round(wx_m - wall_len * math.cos(rad))), int(round(wy_m - wall_len * math.sin(rad)))),
                            (int(round(wx_m + wall_len * math.cos(rad))), int(round(wy_m + wall_len * math.sin(rad)))),
                        )
                        wall_is_thin_raw = bool(rng.random() < 0.35)
                if cx - hx >= 4.0 and cx + hx <= PATCH_PX - 4.0 and cy - hy >= 4.0 and cy + hy <= PATCH_PX - 4.0:
                    if all(obb_overlap(cx, -cy, w_px + 3, h_px + 3, cw_deg, px, -py, pw + 3, ph + 3, pa)[0] == 0.0 for px, py, pw, ph, pa in placed_boxes):
                        placed = True
            if not placed:
                wall_to_draw = None
                wall_is_thin_raw = False
                for _try in range(14):
                    cx = float(rng.uniform(hx + 4.0, PATCH_PX - hx - 4.0))
                    cy = float(rng.uniform(hy + 4.0, PATCH_PX - hy - 4.0))
                    if all(obb_overlap(cx, -cy, w_px + 5, h_px + 5, cw_deg, px, -py, pw + 5, ph + 5, pa)[0] == 0.0 for px, py, pw, ph, pa in placed_boxes):
                        placed = True
                        break
            if not placed:
                continue

            # Clip-before-stamp guarantee: ONLY stamp after confirming bounds & non-overlap!
            # On 20% of codes, simulate heavy/full `InkNet` text dimming (`0.00..0.50`) in `x_text` while keeping `x_raw` intact!
            self._stamp_patch(code_raw_img, glyph, cx, cy, ang)
            if rng.random() < 0.20:
                dim_f = float(rng.uniform(0.0, 0.50))
                self._stamp_patch(code_txt_img, np.rint(glyph.astype(np.float32) * dim_f).astype(np.uint8), cx, cy, ang)
            else:
                self._stamp_patch(code_txt_img, glyph, cx, cy, ang)
            if wall_to_draw is not None:
                if wall_is_thin_raw:
                    cv2.line(raw_div_img, wall_to_draw[0], wall_to_draw[1], int(rng.integers(200, 256)), int(rng.integers(2, 4)))
                else:
                    cv2.line(zbd_img, wall_to_draw[0], wall_to_draw[1], int(rng.integers(200, 256)), int(rng.integers(4, 8)))
            placed_boxes.append((cx, cy, w_px, h_px, cw_deg))

            cv2.fillConvexPoly(m_in_full, _oriented_rect_poly(cx, cy, w_px, h_px, cw_deg), 1)
            cx_d = (cx + 0.5) / float(DENSE_STRIDE) - 0.5
            cy_d = (cy + 0.5) / float(DENSE_STRIDE) - 0.5
            w_d = w_px / float(DENSE_STRIDE)
            h_d = h_px / float(DENSE_STRIDE)

            box_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(box_m, _oriented_rect_poly(cx_d, cy_d, max(4.0, w_d), max(4.0, h_d), cw_deg), 1)
            bm = box_m > 0
            area_b = int(bm.sum())
            if area_b < 2:
                continue
            t_box[bm] = 1.0
            # Per-box area-normalized regression weight (`sum(w_reg[bm]) == 1.0` for EVERY box!)
            w_reg[bm] = 1.0 / float(area_b)

            # Geometry-aware `0.48w x 0.46h` core (min 4.0 cells = 24 ft): keeps side-by-side codes split while
            # spanning both lines of 2-line stacked labels & preserving tiny `P`/`OS` cores!
            core_m = np.zeros((DENSE_PATCH_PX, DENSE_PATCH_PX), dtype=np.uint8)
            cv2.fillConvexPoly(core_m, _oriented_rect_poly(cx_d, cy_d, max(4.0, w_d * 0.48), max(4.0, h_d * 0.46), cw_deg), 1)
            cm = core_m > 0
            t_core[cm] = 1.0

            w_ft = w_px * DETECT_FT_PER_PX
            h_ft = h_px * DETECT_FT_PER_PX
            t_off[0, bm] = (cx - xx_full[bm]) * (DETECT_FT_PER_PX / OFFSET_SCALE_FT)
            t_off[1, bm] = (cy - yy_full[bm]) * (DETECT_FT_PER_PX / OFFSET_SCALE_FT)
            t_size[0, bm] = math.log(max(w_ft, 24.0) / BOX_W_REF_FT)
            t_size[1, bm] = math.log(max(h_ft, 24.0) / BOX_H_REF_FT)

            is_sq = _is_compact_square(w_px, h_px, ctc_str)
            if not is_sq:
                t_ori[0, bm] = math.cos(2.0 * rad)
                t_ori[1, bm] = math.sin(2.0 * rad)
            else:
                t_ori[0, bm] = 0.0
                t_ori[1, bm] = 0.0

            cy_i, cx_i = np.nonzero(cm)
            if len(cy_i) >= 2:
                pos_boxes.append({
                    "cx_px": cx, "cy_px": cy, "w_ft": w_ft, "h_ft": h_ft,
                    "cw_deg": cw_deg, "tokens": toks, "core_ys": cy_i, "core_xs": cx_i,
                    "is_square": is_sq, "is_real": False,
                })

        clean_negs = [
            nb for nb in neg_boxes
            if all(
                obb_overlap(nb[0] * 3, -nb[1] * 3, nb[2], nb[3], nb[4], pb["cx_px"] * 3, -pb["cy_px"] * 3, pb["w_ft"] + 30, pb["h_ft"] + 30, pb["cw_deg"])[0] == 0.0
                for pb in pos_boxes
            )
        ]

        if rng.random() < 0.80:
            neg_img[m_in_full > 0] = 0
        # Prevent background `zbd_img` from accidentally slicing right through the interior of a wide NCD
        zbd_img[m_in_full > 0] = np.where(rng.random() < 0.25, zbd_img[m_in_full > 0], 0)
        text_clean = np.maximum(code_txt_img, neg_img)
        text_img, raw_img = _synthesize_lines_and_inknet_dim(text_clean, rng)
        # Physical invariants: `x_raw` ALWAYS contains all undimmed code ink, thick `zbd` borders, & thin `raw_div_img`!
        raw_img = np.maximum(raw_img, code_raw_img)
        raw_img = np.maximum(raw_img, zbd_img)
        raw_img = np.maximum(raw_img, raw_div_img)
        if rng.random() < 0.30:
            sig_b = float(rng.uniform(0.3, 0.70))
            text_img = cv2.GaussianBlur(text_img, (3, 3), sigmaX=sig_b)
            raw_img = cv2.GaussianBlur(raw_img, (3, 3), sigmaX=sig_b)
            zbd_img = cv2.GaussianBlur(zbd_img, (3, 3), sigmaX=sig_b)
        x3 = np.stack([text_img, raw_img, zbd_img], axis=0).astype(np.float32) * (1.0 / 255.0)
        return {
            "x": x3, "t_box": t_box, "t_core": t_core,
            "t_off": t_off, "t_size": t_size, "t_ori": t_ori, "w_reg": w_reg,
            "pos_boxes": pos_boxes, "neg_boxes": clean_negs,
        }

    def sample_strip_batch(self, n: int, rng: np.random.Generator, oov_heavy: bool = False) -> tuple[np.ndarray, list[list[int]]]:
        """Fast pure-CPU generator of `(n, 3, ROI_H=48, ROI_W=256)` `[x_text, x_raw, in_box_mask]` strips matching
        `roi_rotate_differentiable`'s EXACT proportional framing, crossing-line `x_raw` + `InkNet` dimming,
        neighboring clutter outside `in_box_mask`, OOV strings, stacked 2/3-line codes, and empty strips!
        Set `oov_heavy=True` for fine-tuning anchor regularization (50% OOV + 20% empty + 30% confusable codes)."""
        out = np.zeros((n, 3, ROI_H, ROI_W), dtype=np.float32)
        toks_list: list[list[int]] = []
        xs_px = np.linspace(-0.5 * (ROI_W - 1), 0.5 * (ROI_W - 1), ROI_W, dtype=np.float32)
        ys_px = np.linspace(-0.5 * (ROI_H - 1), 0.5 * (ROI_H - 1), ROI_H, dtype=np.float32)

        for i in range(n):
            r_kind = rng.random()
            # Truly empty / dashed-line-only strips (`tokens=[]` -> `[EOS]`!)
            emp_p = 0.20 if oov_heavy else 0.08
            if r_kind < emp_p:
                blank_txt = np.zeros((ROI_H, ROI_W), dtype=np.uint8)
                txt_im, raw_im = _synthesize_lines_and_inknet_dim(blank_txt, rng)
                if rng.random() < 0.45:
                    for _ in range(int(rng.integers(1, 4))):
                        p1 = (int(rng.integers(0, ROI_W)), int(rng.integers(0, ROI_H)))
                        p2 = (int(np.clip(p1[0] + rng.integers(-14, 15), 0, ROI_W - 1)), int(np.clip(p1[1] + rng.integers(-10, 11), 0, ROI_H - 1)))
                        cv2.line(txt_im, p1, p2, int(rng.integers(30, 110)), 1)
                out[i, 0] = txt_im.astype(np.float32) * (1.0 / 255.0)
                out[i, 1] = raw_im.astype(np.float32) * (1.0 / 255.0)
                bw_p = float(rng.uniform(40.0, 180.0))
                bh_p = float(rng.uniform(0.46 * ROI_H, 0.79 * ROI_H))
                du = np.maximum(np.abs(xs_px)[None, :] - 0.5 * bw_p, 0.0)
                dv = np.maximum(np.abs(ys_px)[:, None] - 0.5 * bh_p, 0.0)
                out[i, 2] = np.clip(1.0 - np.hypot(du, dv) / 6.0, 0.0, 1.0)
                toks_list.append([])
                continue

            letter_space = 0
            stacked = False
            if oov_heavy:
                if r_kind < 0.70:
                    code: str | tuple[str, ...] = _random_oov_string(rng)
                    cap_h = int(rng.integers(14, 28))
                elif r_kind < 0.85:
                    code = str(rng.choice([
                        "RH-1", "RH-2", "RH-3", "RM-1", "RM-2", "RM-3", "RM-4",
                        "C-3-O", "C-3-G", "C-M", "NC-1", "RC-1", "CRNC", "CVR", "CCB", "M-1",
                        "350-S", "550-S", "55-X", "35-X", "80-D", "80-E", "80-X", "40-I", "105-F", "105-K",
                        "HZ-1A", "HZ-3", "HZ-4A", "HZ-5", "HZ-6", "28-X", "118-K", "130-V", "26-40-X",
                    ]))
                    cap_h = int(rng.integers(16, 32))
                else:
                    code = _LONG_NCD_STRIPS[int(rng.integers(len(_LONG_NCD_STRIPS)))]
                    cap_h = int(rng.integers(14, 26))
                    letter_space = int(rng.integers(2, 10)) if rng.random() < 0.45 else 0
            elif r_kind < 0.30:
                # 22% diverse OOV strings (SF streets + block numbers + random character-diverse strings)
                code: str | tuple[str, ...] = _random_oov_string(rng)
                cap_h = int(rng.integers(14, 28))
            elif r_kind < 0.44:
                code = str(rng.choice([
                    "P", "P", "P", "OS", "OS", "OS", "C-M", "C-2", "C-3-O", "C-3-G",
                    "NC-1", "RC-4", "CRNC", "CCB", "CVR", "40-X", "50-X", "55-X", "80-X",
                    "80-D", "80-E", "RH-1", "RH-2", "RH-3", "RM-1", "RM-2", "RM-3", "350-S", "550-S",
                ]))
                cap_h = int(rng.integers(18, 34))
            elif r_kind < 0.58:
                # 14% long multi-word printed NCDs (`12..22 chars`, aspect `8..14:1`) -> kills attention repetition loops!
                code = _LONG_NCD_STRIPS[int(rng.integers(len(_LONG_NCD_STRIPS)))]
                cap_h = int(rng.integers(14, 26))
                letter_space = int(rng.integers(2, 10)) if rng.random() < 0.45 else 0
            elif r_kind < 0.76:
                code = _STACKED_EXAMPLES[int(rng.integers(len(_STACKED_EXAMPLES)))]
                cap_h = int(rng.integers(14, 24))
            else:
                code = self.codes[int(rng.integers(len(self.codes)))]
                stacked = ("-" in code and code[0].isdigit() and rng.random() < 0.25) or ("/" in code and rng.random() < 0.35)
                letter_space = int(rng.integers(4, 14)) if (not stacked and len(code) <= 6 and rng.random() < 0.45) else 0
                cap_h = int(rng.integers(16, 36)) if len(code) <= 6 else int(rng.integers(14, 26))

            if isinstance(code, tuple):
                parts = list(code)
                ctc_str = ""
                for idx_p, p_s in enumerate(parts):
                    if idx_p == 0:
                        ctc_str = p_s
                    elif ctc_str.endswith("-") or ctc_str.endswith("/") or p_s.startswith("-"):
                        ctc_str += p_s
                    else:
                        ctc_str += " " + p_s
            else:
                ctc_str = str(code)
            toks = encode_text(ctc_str)
            if not toks or len(toks) >= MAX_DEC_STEPS:
                code = "40-X"; toks = encode_text(code); stacked = False; letter_space = 0

            raw_glyph = self._render_tight_glyph_patch(code, cap_h, rng, stacked=stacked, letter_space=letter_space, use_glyph_bank=True)
            gh, gw = raw_glyph.shape
            bw_ft = max(24.0, (float(gw) + 4.0) * DETECT_FT_PER_PX)
            bh_ft = max(24.0, (float(gh) + 4.0) * DETECT_FT_PER_PX)
            bw, bh, su, sv, _, _, taper = _roi_framing_scalar(bw_ft, bh_ft)

            tw = max(4, min(ROI_W - 4, int(round(gw * DETECT_FT_PER_PX * su))))
            th = max(4, min(ROI_H - 4, int(round(gh * DETECT_FT_PER_PX * sv))))
            scaled = cv2.resize(raw_glyph, (tw, th), interpolation=cv2.INTER_LINEAR)
            strip = np.zeros((ROI_H, ROI_W), dtype=np.uint8)
            x0 = (ROI_W - tw) // 2
            y0 = (ROI_H - th) // 2
            strip[y0 : y0 + th, x0 : x0 + tw] = scaled

            # Realistic detector shift/scale/angle jitter (`+-10%` shift, `0.86..1.14` scale, `+-9 deg`)!
            ox_s, oy_s = ROI_W * 0.5, ROI_H * 0.5
            jx_px = float(rng.uniform(-0.10, 0.10) * tw)
            jy_px = float(rng.uniform(-0.08, 0.08) * th)
            M_s = cv2.getRotationMatrix2D((ox_s, oy_s), float(rng.uniform(-9.0, 9.0)), float(rng.uniform(0.86, 1.14)))
            M_s[0, 2] += jx_px
            M_s[1, 2] += jy_px
            strip = cv2.warpAffine(strip, M_s, (ROI_W, ROI_H), flags=cv2.INTER_LINEAR, borderValue=0)

            # Add realistic neighboring block-number/street clutter OUTSIDE the box on 45% of strips!
            if rng.random() < 0.45:
                clut = str(int(rng.integers(100, 7999))) if rng.random() < 0.65 else _STREET_NAMES[int(rng.integers(len(_STREET_NAMES)))][:6]
                cg = self._render_tight_glyph_patch(clut, int(rng.integers(10, 16)), rng, use_glyph_bank=False)
                ch_c, cw_c = min(ROI_H - 2, cg.shape[0]), min(ROI_W // 4, cg.shape[1])
                if ch_c >= 6 and cw_c >= 6:
                    cg_r = cv2.resize(cg, (cw_c, ch_c))
                    side = int(rng.choice([-1, 1]))
                    cx_c = int(np.clip(x0 - cw_c - int(rng.integers(2, 10)) if side < 0 else x0 + tw + int(rng.integers(2, 10)), 0, ROI_W - cw_c))
                    cy_c = int(rng.integers(0, max(1, ROI_H - ch_c)))
                    strip[cy_c : cy_c + ch_c, cx_c : cx_c + cw_c] = np.maximum(strip[cy_c : cy_c + ch_c, cx_c : cx_c + cw_c], cg_r)

            txt_im, raw_im = _synthesize_lines_and_inknet_dim(strip, rng)
            if rng.random() < 0.30:
                sb = float(rng.uniform(0.3, 0.7))
                txt_im = cv2.GaussianBlur(txt_im, (3, 3), sigmaX=sb)
                raw_im = cv2.GaussianBlur(raw_im, (3, 3), sigmaX=sb)

            out[i, 0] = txt_im.astype(np.float32) * (1.0 / 255.0)
            out[i, 1] = raw_im.astype(np.float32) * (1.0 / 255.0)
            if rng.random() < 0.10:
                out[i, 2] = 0.5
            else:
                bw_p = max(14.0, bw * su * float(rng.uniform(0.90, 1.12)))
                bh_p = max(12.0, bh * sv * float(rng.uniform(0.90, 1.12)))
                du = np.maximum(np.abs(xs_px)[None, :] - 0.5 * bw_p, 0.0)
                dv = np.maximum(np.abs(ys_px)[:, None] - 0.5 * bh_p, 0.0)
                out[i, 2] = np.clip(1.0 - np.hypot(du, dv) / max(taper * su, 1.0), 0.0, 1.0)
            toks_list.append(toks)
        return out, toks_list
