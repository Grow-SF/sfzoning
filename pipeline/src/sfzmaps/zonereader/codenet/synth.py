"""Clean synthetic map-font text strip renderer (`80 x 160` ink strips matching `3.0 ft/px` historic SF zoning
and height maps) for co-training the character-level CTC `CodeReader` alongside 100% human-labeled real crops.

ZERO LLM reads are used here — only PIL/OpenCV font rendering of legal zoning/height code strings and random
alphanumeric combinations so every character (`0-9`, `A-Z`, `-`, `/`, `(`, `)`, `.`) has abundant multi-font coverage
even when a geographic quarter holds out most examples of a rare height code (e.g. `500-I`, `300-H`, `105-K`).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sfzmaps.zonereader.codenet.model import STRIP_H, STRIP_W

_CANDIDATE_FONTS = (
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
_BASE_CODES = (
    "R-1", "R-1-D", "R-2", "R-3", "R-3.5", "R-4", "R-5", "R-5-C",
    "RH-1", "RH-1(D)", "RH-1(S)", "RH-2", "RH-3", "RM-1", "RM-2", "RM-3", "RM-4",
    "RC-3", "RC-4", "NC-1", "NC-2", "NC-3", "NC-S",
    "C-1", "C-2", "C-3", "C-3-O", "C-3-R", "C-3-G", "C-3-S", "C-3-O(SD)", "C-M",
    "M-1", "M-2", "P", "SLR", "SLI", "RED", "SSO", "RSD", "SPD", "WSR", "OS",
    "26-X", "26-40-X", "30-X", "32-X", "40-X", "45-X", "50-X", "55-X", "65-A", "65-A-1", "65-B", "65-D", "65-D-2", "65-E", "65-N", "65-X",
    "65-85-N", "75-X", "80-A", "80-B", "80-D", "80-E", "80-F", "80-J", "80-K", "80-T", "80-X", "80-130-E", "80-130-F",
    "84-E", "84-J", "84-R", "84-X", "85-B", "85-X", "88-X", "90-X", "96-X",
    "100-G", "105-A", "105-D", "105-E", "105-F", "105-J", "105-K", "105-R", "105-X", "118-K",
    "120-F", "120-X", "130-D", "130-E", "130-F", "130-G", "130-L", "130-V", "140-H",
    "150-R", "150-S", "160-B", "160-E", "160-F", "160-H", "160-I", "160-S", "180-S",
    "200-E", "200-I", "200-R", "200-S", "200-400-S", "220-F", "225-S", "240-F", "240-G", "240-S", "250-S", "275-E",
    "300-G", "300-H", "300-S", "320-E", "320-I", "330-S", "340-I", "350-S", "400-I",
    "400-S", "450-S", "500-I", "500-S", "550-S", "40-X/50-X", "40-X/65-A", "40-X/65-B", "40-X/85-B",
    "HZ-1A", "HZ-3", "HZ-4A", "HZ-5", "HZ-6",
    "24TH MISSION", "HAYES-GOUGH", "NORTH BEACH", "UPPER MARKET", "UPPER FILLMORE",
    "INNER CLEMENT", "OUTER CLEMENT", "CASTRO", "VALENCIA", "HAIGHT", "POLK", "UNION",
    "SACRAMENTO", "BROADWAY", "WEST PORTAL", "24TH-NOE VALLEY",
)
_HEIGHT_LETTERS = tuple("ABCDEFGHIKLMRSTVXZ")


class SynthStripGenerator:
    """Fast CPU generator of realistic `(80, 160)` uint8 map-ink strips (`0=paper, 255=ink`)."""

    def __init__(self) -> None:
        from sfzmaps.zonereader import table as table_mod
        self.font_paths = [p for p in _CANDIDATE_FONTS if Path(p).is_file()]
        self._font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
        # Include every valid SF April 2000 height_lim code (`28-X`, `65-J`, `50-N`, `130-V`, `80-130-F`, `110-MB`, etc.)
        self.all_codes = tuple(sorted(set(_BASE_CODES) | set(table_mod.load_height_vocabulary())))
        self.priority_heights = (
            "28-X", "65-J", "50-N", "65-N", "130-V", "80-130-F", "80-120-T", "80-130-T",
            "160-D", "130-B", "100-A", "110-MB", "250-R", "25-X", "350-S", "330-S", "300-S",
            "40-X/85-B", "40-X/65-B", "40-X/65-J", "50-X/65-B", "200-400-S", "118-K", "84-X",
        )

    def _get_font(self, path: str, size: int) -> ImageFont.FreeTypeFont:
        key = (path, size)
        f = self._font_cache.get(key)
        if f is None:
            f = ImageFont.truetype(path, size=size)
            self._font_cache[key] = f
        return f

    def _sample_code(self, rng: np.random.Generator) -> str:
        r = rng.random()
        if r < 0.22:
            return str(self.priority_heights[int(rng.integers(0, len(self.priority_heights)))])
        if r < 0.78:
            return str(self.all_codes[int(rng.integers(0, len(self.all_codes)))])
        if r < 0.94:
            # Random valid-looking height code covering every digit 0-9 and bulk letter A-Z!
            num = int(rng.choice([25, 26, 28, 30, 32, 40, 45, 50, 55, 65, 70, 75, 80, 84, 85, 88, 96, 100, 105, 118, 120, 130, 150, 160, 175, 200, 220, 240, 250, 275, 300, 320, 330, 340, 350, 375, 400, 450, 500, 550]))
            let = _HEIGHT_LETTERS[int(rng.integers(0, len(_HEIGHT_LETTERS)))]
            return f"{num}-{let}"
        # Random zoning-like string covering parentheses / decimal / slash
        p = str(rng.choice(["R", "RH", "RM", "RC", "NC", "C", "M"]))
        d = int(rng.integers(1, 10))
        if rng.random() < 0.35:
            suf = str(rng.choice(["D", "S", "O", "R", "G", "C"]))
            return f"{p}-{d}({suf})" if rng.random() < 0.5 else f"{p}-{d}-{suf}"
        return f"{p}-{d}"

    def render_one(self, rng: np.random.Generator, text: str | None = None) -> tuple[np.ndarray, str]:
        code = text or self._sample_code(rng)
        # Render slightly oversized on canvas then apply random slant/rotation/map lines/morphology
        img = Image.new("L", (STRIP_W, STRIP_H), 0)
        dr = ImageDraw.Draw(img)

        use_pil = bool(self.font_paths) and (rng.random() < 0.80)
        if use_pil:
            fpath = self.font_paths[int(rng.integers(0, len(self.font_paths)))]
            # Scale font size inversely with string length; include extra-large bold height codes (up to 60 px!)
            max_sz = 60 if len(code) <= 5 else (48 if len(code) <= 6 else 36)
            min_sz = 26 if len(code) <= 5 else 22
            fsz = int(rng.integers(min_sz, max_sz + 1))
            font = self._get_font(fpath, fsz)
            bbox = dr.textbbox((0, 0), code, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            # Render multi-word NCDs (`NORTH\nBEACH` or `NORTH BEACH\nNCD`) OR stacked height codes (`350-\nS`)!
            stack_lines = None
            if (" " in code or code in ("CASTRO", "VALENCIA", "HAIGHT", "POLK", "UNION", "SACRAMENTO", "BROADWAY")) and rng.random() < 0.60:
                if rng.random() < 0.45:
                    stack_lines = [code, "NCD"]
                elif " " in code:
                    stack_lines = code.split(" ", 1)
            elif "-" in code and code[0].isdigit() and "/" not in code and rng.random() < 0.30:
                parts = code.split("-", 1)
                stack_lines = [parts[0] + "-", parts[1]] if rng.random() < 0.7 else [parts[0], parts[1]]
            if stack_lines is not None:
                lines = stack_lines
                fsz2 = max(16, int(rng.integers(20, 32)))
                font2 = self._get_font(fpath, fsz2)
                b0 = dr.textbbox((0, 0), lines[0], font=font2)
                b1 = dr.textbbox((0, 0), lines[1], font=font2)
                mw = max(b0[2] - b0[0], b1[2] - b1[0])
                if mw > STRIP_W - 14:
                    fsz2 = max(14, int(fsz2 * (STRIP_W - 16) / max(mw, 1)))
                    font2 = self._get_font(fpath, fsz2)
                    b0 = dr.textbbox((0, 0), lines[0], font=font2)
                    b1 = dr.textbbox((0, 0), lines[1], font=font2)
                h0, h1 = b0[3] - b0[1], b1[3] - b1[1]
                gap = int(rng.integers(2, 7))
                tot_h = h0 + gap + h1
                y_top = int((STRIP_H - tot_h) * 0.5 + rng.uniform(-5, 5))
                stroke_w = int(rng.choice([0, 0, 1, 1]))
                x_a = int((STRIP_W - (b0[2] - b0[0])) * 0.5 - b0[0] + rng.uniform(-8, 8))
                x_b = int((STRIP_W - (b1[2] - b1[0])) * 0.5 - b1[0] + rng.uniform(-8, 8))
                dr.text((x_a, y_top - b0[1]), lines[0], fill=255, font=font2, stroke_width=stroke_w, stroke_fill=255)
                dr.text((x_b, y_top + h0 + gap - b1[1]), lines[1], fill=255, font=font2, stroke_width=stroke_w, stroke_fill=255)
                arr = np.asarray(img, dtype=np.uint8)
            else:
                # Keep inside horizontal strip with realistic slight center jitter
                if tw > STRIP_W - 10:
                    fsz = max(18, int(fsz * (STRIP_W - 12) / max(tw, 1)))
                    font = self._get_font(fpath, fsz)
                    bbox = dr.textbbox((0, 0), code, font=font)
                    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                x0 = int((STRIP_W - tw) * 0.5 - bbox[0] + rng.uniform(-10, 10))
                y0 = int((STRIP_H - th) * 0.5 - bbox[1] + rng.uniform(-8, 8))
                stroke_w = int(rng.choice([0, 0, 1, 1, 2, 2]))
                dr.text((x0, y0), code, fill=255, font=font, stroke_width=stroke_w, stroke_fill=255)
                arr = np.asarray(img, dtype=np.uint8)
        else:
            arr = np.zeros((STRIP_H, STRIP_W), dtype=np.uint8)
            cv_font = int(rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX]))
            scale = float(rng.uniform(0.95, 1.65) * (0.78 if len(code) > 5 else 1.0))
            thick = int(rng.integers(2, 5))
            (tw, th), _ = cv2.getTextSize(code, cv_font, scale, thick)
            if tw > STRIP_W - 14:
                scale *= (STRIP_W - 16) / max(tw, 1)
                (tw, th), _ = cv2.getTextSize(code, cv_font, scale, thick)
            x0 = int((STRIP_W - tw) * 0.5 + rng.uniform(-10, 10))
            y0 = int((STRIP_H + th) * 0.5 + rng.uniform(-8, 8))
            cv2.putText(arr, code, (x0, y0), cv_font, scale, 255, thick, cv2.LINE_AA)

        # Optional italic shear (common on 1980-2000 zoning maps like RH-3, RM-1!) + small rotation
        # Keep within +/-12 deg so upright stays cleanly separated from 45-deg SOMA diagonals!
        ang = float(rng.uniform(-12.0, 12.0))
        shear = float(rng.uniform(-0.22, 0.08)) if rng.random() < 0.55 else 0.0
        M = cv2.getRotationMatrix2D((STRIP_W * 0.5, STRIP_H * 0.5), ang, float(rng.uniform(0.84, 1.14)))
        M[0, 1] += shear
        M[0, 2] -= shear * (STRIP_H * 0.5)
        arr = cv2.warpAffine(arr, M, (STRIP_W, STRIP_H), flags=cv2.INTER_LINEAR, borderValue=0)

        # Realistic map clutter: street/lot lines crossing straight through or framing the code (just like real scans!)
        if rng.random() < 0.85:
            n_lines = int(rng.integers(1, 5))
            for _ in range(n_lines):
                thick = int(rng.choice([1, 2, 2, 3, 4]))
                if rng.random() < 0.5:
                    # Near-horizontal or diagonal line
                    y1 = int(rng.integers(0, STRIP_H))
                    y2 = int(np.clip(y1 + rng.integers(-24, 25), 0, STRIP_H - 1))
                    cv2.line(arr, (0, y1), (STRIP_W - 1, y2), int(rng.integers(180, 256)), thick)
                else:
                    # Near-vertical or diagonal line
                    x1 = int(rng.integers(0, STRIP_W))
                    x2 = int(np.clip(x1 + rng.integers(-24, 25), 0, STRIP_W - 1))
                    cv2.line(arr, (x1, 0), (x2, STRIP_H - 1), int(rng.integers(180, 256)), thick)

        # Optional nearby OR overlapping distractor block number (like `266` overlapping `450-S`!)
        if rng.random() < 0.45:
            blk = str(int(rng.integers(100, 7500)))
            bx = int(rng.integers(8, STRIP_W - 45))
            by = int(rng.integers(18, STRIP_H - 12)) if rng.random() < 0.30 else int(rng.choice([10, 14, STRIP_H - 4, STRIP_H - 8]))
            cv2.putText(arr, blk, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.48, 225, 1, cv2.LINE_AA)

        # Morphological ink-weight variation + slight blur
        r_m = rng.random()
        if r_m < 0.25:
            arr = cv2.dilate(arr, np.ones((2, 2), np.uint8))
        elif r_m < 0.45:
            arr = cv2.erode(arr, np.ones((2, 2), np.uint8))
        if rng.random() < 0.45:
            arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=float(rng.uniform(0.3, 0.9)))
        return arr, code

    def render_batch(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
        imgs = np.empty((n, 1, STRIP_H, STRIP_W), dtype=np.float32)
        texts: list[str] = []
        for i in range(n):
            a, t = self.render_one(rng)
            imgs[i, 0] = a.astype(np.float32) * (1.0 / 255.0)
            texts.append(t)
        return imgs, texts

    def render_negative_batch(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Render realistic hard-negative strips (`is_code = 0`): 3-4 digit block numbers (`260`, `265`, `3709`),
        street names (`ELIM`, `JESSIE ST`, `BATTERY ST`, `HALLAM`), and bare parcel/boundary lines with NO code."""
        _STREETS = (
            "ELIM", "JESSIE ST", "STEVENSON", "BATTERY ST", "SUTTER ST", "MARKET ST", "MISSION ST", "HOWARD ST",
            "FOLSOM ST", "HARRISON ST", "BRYANT ST", "HALLAM", "CAPP ST", "VALENCIA ST", "DOLORES ST", "CHURCH ST",
            "DAVIS ST", "FRONT ST", "BEALE ST", "FREMONT ST", "MAIN ST", "SPEAR ST", "GEARY BLVD", "CLEMENT ST",
            "TWENTY-FOURTH", "SIXTEENTH ST", "BROADWAY", "VALLEJO ST", "JACKSON ST", "CALIFORNIA ST", "PINE ST",
            "BUSH ST", "POST ST", "MINNA ST", "NATOMA ST", "CLEMENTINA", "TEHAMA ST", "CLARA ST", "SHIPLEY ST",
            "MOSS ST", "RUSS ST", "LANGTON", "SHERMAN", "DORE ST", "HARRIET", "GILBERT", "LUCERNE", "BRANNAN",
        )
        imgs = np.zeros((n, 1, STRIP_H, STRIP_W), dtype=np.float32)
        for i in range(n):
            img = Image.new("L", (STRIP_W, STRIP_H), 0)
            dr = ImageDraw.Draw(img)
            r = rng.random()
            if r < 0.48:
                # 3- or 4-digit assessor block number inside a parcel box (e.g. `260`, `265`, `268`, `3709`)
                txt = str(int(rng.integers(100, 7600)))
                if rng.random() < 0.15:
                    txt += str(rng.choice(["A", "B"]))
                fsz = int(rng.integers(14, 28))
            elif r < 0.84:
                # Street name along street corridor
                txt = _STREETS[int(rng.integers(len(_STREETS)))]
                fsz = int(rng.integers(14, 24))
            else:
                txt = ""
                fsz = 16

            if txt:
                if self.font_paths:
                    fpath = self.font_paths[int(rng.integers(len(self.font_paths)))]
                    font = self._get_font(fpath, fsz)
                    b = dr.textbbox((0, 0), txt, font=font)
                    tw, th = b[2] - b[0], b[3] - b[1]
                    x0 = int((STRIP_W - tw) * 0.5 - b[0] + rng.uniform(-18, 18))
                    y0 = int((STRIP_H - th) * 0.5 - b[1] + rng.uniform(-12, 12))
                    dr.text((x0, y0), txt, fill=255, font=font, stroke_width=int(rng.choice([0, 0, 1])), stroke_fill=255)
                    arr = np.asarray(img, dtype=np.uint8)
                else:
                    arr = np.zeros((STRIP_H, STRIP_W), dtype=np.uint8)
                    sc_f = max(0.45, fsz / 26.0)
                    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, sc_f, 1)
                    x0 = int((STRIP_W - tw) * 0.5 + rng.uniform(-18, 18))
                    y0 = int((STRIP_H + th) * 0.5 + rng.uniform(-12, 12))
                    cv2.putText(arr, txt, (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, sc_f, 255, 1, cv2.LINE_AA)
            else:
                arr = np.asarray(img, dtype=np.uint8)
            ang = float(rng.uniform(-45.0, 45.0))
            M = cv2.getRotationMatrix2D((STRIP_W * 0.5, STRIP_H * 0.5), ang, float(rng.uniform(0.85, 1.15)))
            arr = cv2.warpAffine(arr, M, (STRIP_W, STRIP_H), flags=cv2.INTER_LINEAR, borderValue=0)

            # Parcel / street / thick boundary lines
            for _ in range(int(rng.integers(2, 6))):
                thick = int(rng.choice([1, 2, 2, 3, 5]))
                if rng.random() < 0.5:
                    y1 = int(rng.integers(0, STRIP_H))
                    y2 = int(np.clip(y1 + rng.integers(-35, 36), 0, STRIP_H - 1))
                    cv2.line(arr, (0, y1), (STRIP_W - 1, y2), int(rng.integers(190, 256)), thick)
                else:
                    x1 = int(rng.integers(0, STRIP_W))
                    x2 = int(np.clip(x1 + rng.integers(-35, 36), 0, STRIP_W - 1))
                    cv2.line(arr, (x1, 0), (x2, STRIP_H - 1), int(rng.integers(190, 256)), thick)
            r_m = rng.random()
            if r_m < 0.25:
                arr = cv2.dilate(arr, np.ones((2, 2), np.uint8))
            elif r_m < 0.45:
                arr = cv2.erode(arr, np.ones((2, 2), np.uint8))
            if rng.random() < 0.45:
                arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=float(rng.uniform(0.3, 0.9)))
            imgs[i, 0] = arr.astype(np.float32) * (1.0 / 255.0)
        return imgs
