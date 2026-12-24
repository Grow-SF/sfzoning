"""Real SF map glyph bank harvested directly from human-audited oriented bounding boxes + `InkNet`'s
line-stripped text channel — strictly isolated by 16x16 checkerboard `ocr_fold` (ZERO fold leakage, ZERO LLM!).

Self-verifying extraction:
  1. De-rotate each single-line audited box (`status == 'ok'`, `not stacked`, `-65 <= angle_deg <= 65` so
     reading direction is 100% unambiguous) from `InkNet`'s clean `text` channel.
  2. Segment connected components, filter debris, merge vertically stacked fragments of broken strokes,
     and sort left-to-right.
  3. Keep ONLY boxes where `len(components) == len(code_no_spaces)` AND every component passes strict
     character geometry checks (dash centered & flat; digits/letters full cap-height & sane aspect ratio).
     Touching/smudged/block-number-polluted boxes automatically fail the exact-count gate and are skipped!

The harvested glyphs are bucketed by cartographic style (`height`, `zoning_modern`, `zoning_historic`) so
synthesizing rare codes (e.g. `550-S`, `200-400-S`, `118-K`, `128-K`, `CCB`, `CRNC`, `CVR`, `RM-4`)
composes the map's OWN real Leroy / italic-sans / serif lettering at arbitrary scale, kerning, and line noise.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd

from sfzmaps.zonereader.codenet.model import CLOSE_FT_PER_PX, RAW_SIZE, WIDE_FT_PER_PX

log = logging.getLogger(__name__)

CANON_H = 48
_MODERN_ZONING_SERIES = frozenset({
    "2000-digital-zoning", "1996-2000-zoning", "1990-1996-zoning", "1980-1990-zoning",
})


@dataclass(frozen=True)
class HarvestedGlyph:
    char: str
    style: str         # "height" | "zoning_modern" | "zoning_historic"
    ocr_fold: int      # 0..3 (for strict fold-isolated training!)
    ink: np.ndarray    # uint8 (gh, gw) pure single-glyph grayscale ink (0=paper, 255=ink)
    rel_h: float       # glyph height / word median cap-height (≈1.0 for caps/digits, ≈0.18 for '-')
    rel_y: float       # (glyph y_center - word cap_mid_y) / word median cap-height
    src_idx: int = -1  # dataset row index (so inner-val boxes can also be excluded cleanly!)


def _style_for(series: str, is_height: bool) -> str:
    if is_height:
        return "height"
    return "zoning_modern" if series in _MODERN_ZONING_SERIES else "zoning_historic"


def _extract_upright_box_text(
    crop8: np.ndarray,
    w_ft: float,
    h_ft: float,
    angle_deg: float,
) -> np.ndarray:
    """Sample `InkNet`'s clean `text` channel inside the exact oriented box onto an upright strip of height `CANON_H`."""
    use_close = max(w_ft, h_ft) <= 580.0 and crop8.shape[0] >= 4
    ch_idx = 2 if use_close else (3 if crop8.shape[0] >= 4 else 0)
    ft_per_px = CLOSE_FT_PER_PX if use_close else WIDE_FT_PER_PX
    src = crop8[ch_idx].astype(np.float32)

    out_h = CANON_H
    out_w = int(np.clip(round(out_h * (w_ft / max(h_ft, 1.0))), 24, 340))
    # Slight 6% pad so edge strokes never clip before CC segmentation
    pad_w = w_ft * 1.06
    pad_h = h_ft * 1.06
    us = np.linspace(-0.5 * pad_w, 0.5 * pad_w, out_w, dtype=np.float32)
    vs = np.linspace(-0.5 * pad_h, 0.5 * pad_h, out_h, dtype=np.float32)
    vv, uu = np.meshgrid(vs, us, indexing="ij")

    # Reading axis along (+cos a, +sin a) in image (col, row); down axis along (-sin a, +cos a)
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    ctr = (crop8.shape[-1] - 1) * 0.5
    map_x = ctr + (uu * ca - vv * sa) / ft_per_px
    map_y = ctr + (uu * sa + vv * ca) / ft_per_px
    warped = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    return np.rint(np.clip(warped, 0.0, 255.0)).astype(np.uint8)


def _segment_single_line(text_u8: np.ndarray, code_str: str) -> list[tuple[str, np.ndarray, float, float]] | None:
    """Strictly self-verifying 1-to-1 CC segmentation of `text_u8` against `code_str` (spaces ignored).
    Returns `[(char, glyph_u8, rel_h, rel_y), ...]` ONLY when component count & every character's geometry
    match `code_str` cleanly; otherwise returns `None`."""
    chars = [ch for ch in code_str.strip().upper() if ch != " "]
    K = len(chars)
    if K == 0 or K > 12:
        return None
    H, W = text_u8.shape
    mask = (text_u8 >= 120).astype(np.uint8)
    n_cc, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_cc <= 1:
        return None

    # Gather non-tiny components (keep dashes too!)
    raw_comps: list[dict] = []
    for cid in range(1, n_cc):
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 10 or (w < 3 and h < 6):
            continue
        raw_comps.append({"cids": [cid], "x0": x, "y0": y, "x1": x + w, "y1": y + h, "area": area})
    if not raw_comps:
        return None

    # Merge vertically broken fragments of the same glyph ONLY when x-intervals strongly overlap (>= 60%)
    raw_comps.sort(key=lambda d: d["x0"])
    merged: list[dict] = []
    for comp in raw_comps:
        did_merge = False
        for prev in merged:
            ov = min(prev["x1"], comp["x1"]) - max(prev["x0"], comp["x0"])
            min_w = max(1, min(prev["x1"] - prev["x0"], comp["x1"] - comp["x0"]))
            if ov >= 0.60 * min_w:
                prev["cids"].extend(comp["cids"])
                prev["x0"] = min(prev["x0"], comp["x0"])
                prev["y0"] = min(prev["y0"], comp["y0"])
                prev["x1"] = max(prev["x1"], comp["x1"])
                prev["y1"] = max(prev["y1"], comp["y1"])
                prev["area"] += comp["area"]
                did_merge = True
                break
        if not did_merge:
            merged.append(comp)

    # Estimate main cap height from the tallest non-dash expected count
    n_tall = max(1, sum(1 for ch in chars if ch not in ("-", ".")))
    tall_hs = sorted((c["y1"] - c["y0"] for c in merged), reverse=True)[:n_tall]
    if not tall_hs:
        return None
    med_h = float(np.median(tall_hs))
    if med_h < 14.0:
        return None

    # Filter out small off-band debris (e.g., fragments of tiny block numbers at top/bottom edge)
    n_dashes = sum(1 for ch in chars if ch == "-")
    kept: list[dict] = []
    for c in merged:
        cw = c["x1"] - c["x0"]
        ch_h = c["y1"] - c["y0"]
        yc = 0.5 * (c["y0"] + c["y1"])
        is_tall = ch_h >= 0.52 * med_h and c["area"] >= 24
        is_dash = (n_dashes > 0) and (0.25 * H <= yc <= 0.78 * H) and (ch_h <= 0.48 * med_h) and (cw >= 0.85 * ch_h) and (cw >= 5) and (c["area"] >= 12)
        is_dot = ("." in chars) and (yc >= 0.58 * H) and (ch_h <= 0.35 * med_h) and (cw <= 0.35 * med_h)
        if is_tall or is_dash or is_dot:
            kept.append(c)

    if len(kept) != K:
        return None

    kept.sort(key=lambda c: 0.5 * (c["x0"] + c["x1"]))
    # Cap-band vertical center (from tall characters only)
    tall_ys = [0.5 * (c["y0"] + c["y1"]) for ch, c in zip(chars, kept) if ch not in ("-", ".")]
    cap_mid_y = float(np.median(tall_ys)) if tall_ys else 0.5 * H

    # Strict per-character geometry verification (rejects any mismatched/merged glyph!)
    out: list[tuple[str, np.ndarray, float, float]] = []
    k3 = np.ones((3, 3), dtype=np.uint8)
    for ch, c in zip(chars, kept):
        x0, y0, x1, y1 = c["x0"], c["y0"], c["x1"], c["y1"]
        cw, ch_h = x1 - x0, y1 - y0
        yc = 0.5 * (y0 + y1)
        ar = cw / max(float(ch_h), 1.0)
        if ch == "-":
            if not (ch_h <= 0.48 * med_h and ar >= 0.85 and abs(yc - cap_mid_y) <= 0.35 * med_h):
                return None
        elif ch == ".":
            if not (ch_h <= 0.35 * med_h and cw <= 0.35 * med_h):
                return None
        elif ch in ("I", "1"):
            if not (0.55 * med_h <= ch_h <= 1.35 * med_h and 0.10 <= ar <= 0.90):
                return None
        elif ch in ("(", ")"):
            if not (0.55 * med_h <= ch_h <= 1.40 * med_h and 0.14 <= ar <= 0.85):
                return None
        elif ch == "/":
            if not (0.55 * med_h <= ch_h <= 1.45 * med_h and 0.15 <= ar <= 1.20):
                return None
        else:
            if not (0.55 * med_h <= ch_h <= 1.38 * med_h and 0.25 <= ar <= 1.42):
                return None

        # Isolate THIS glyph's pure ink pixels (zero neighboring glyph bleed!)
        bx0, by0 = max(0, x0 - 1), max(0, y0 - 1)
        bx1, by1 = min(W, x1 + 1), min(H, y1 + 1)
        sub_lab = lab[by0:by1, bx0:bx1]
        sub_m = np.isin(sub_lab, c["cids"]).astype(np.uint8)
        sub_m = cv2.dilate(sub_m, k3, iterations=1)
        # Exclude any pixel owned by a DIFFERENT component
        other = (sub_lab > 0) & (~np.isin(sub_lab, c["cids"]))
        sub_m[other] = 0
        glyph = np.where(sub_m > 0, text_u8[by0:by1, bx0:bx1], 0).astype(np.uint8)
        # Tight trim zero rows/cols
        nz_y, nz_x = np.nonzero(glyph >= 32)
        if len(nz_y) == 0:
            return None
        glyph = glyph[nz_y.min() : nz_y.max() + 1, nz_x.min() : nz_x.max() + 1]
        # Reject smudged/merged blotches (e.g. a border or block number fused onto `K`, `A`, or `N`)
        fg = glyph >= 120
        if not fg.any():
            return None
        if float(glyph[fg].mean()) < 165.0:
            return None
        if ch not in ("-", ".", "I", "1") and float(fg.mean()) > 0.72:
            return None
        rel_h = float(glyph.shape[0]) / max(med_h, 1.0)
        rel_y = (yc - cap_mid_y) / max(med_h, 1.0)
        out.append((ch, glyph, rel_h, rel_y))
    return out


class GlyphBank:
    """Fold-isolated, style-bucketed bank of real SF map glyphs harvested from audited bounding boxes."""

    def __init__(self, glyphs: list[HarvestedGlyph]) -> None:
        self.glyphs = glyphs
        # Index by `(style, char)` and `(None, char)` for fast O(1) lookup
        self._by_sc: dict[tuple[str, str], list[HarvestedGlyph]] = {}
        self._by_c: dict[str, list[HarvestedGlyph]] = {}
        for g in glyphs:
            self._by_sc.setdefault((g.style, g.char), []).append(g)
            self._by_c.setdefault(g.char, []).append(g)

    @classmethod
    def from_dataset(cls, meta: pd.DataFrame, crops: np.ndarray) -> "GlyphBank":
        glyphs: list[HarvestedGlyph] = []
        n_tried = 0
        n_ok = 0
        has_box = meta["has_box"].to_numpy(dtype=bool) if "has_box" in meta.columns else np.zeros(len(meta), dtype=bool)
        stacked = meta["stacked"].to_numpy(dtype=bool) if "stacked" in meta.columns else np.zeros(len(meta), dtype=bool)
        is_code = meta["is_code"].to_numpy(dtype=np.int64)
        is_height = meta["is_height"].to_numpy(dtype=bool)
        folds = meta["ocr_fold"].to_numpy(dtype=np.int64) if "ocr_fold" in meta.columns else np.zeros(len(meta), dtype=np.int64)
        series_arr = meta["series"].astype(str).to_numpy()
        txt_col = "ctc_text" if "ctc_text" in meta.columns else "code"
        texts = meta[txt_col].astype(str).to_numpy()
        bw = meta["box_w_ft"].to_numpy(dtype=np.float32) if "box_w_ft" in meta.columns else np.full(len(meta), np.nan)
        bh = meta["box_h_ft"].to_numpy(dtype=np.float32) if "box_h_ft" in meta.columns else np.full(len(meta), np.nan)
        ba = meta["box_angle_deg"].to_numpy(dtype=np.float32) if "box_angle_deg" in meta.columns else np.full(len(meta), np.nan)

        for i in range(len(meta)):
            if is_code[i] != 1 or not has_box[i] or stacked[i]:
                continue
            if not (np.isfinite(bw[i]) and np.isfinite(bh[i]) and np.isfinite(ba[i]) and bw[i] > 0 and bh[i] > 0):
                continue
            # Strictly unambiguous left-to-right orientation (zero risk of harvesting 180-deg flipped vertical glyphs!)
            if abs(float(ba[i])) > 65.0:
                continue
            code_s = texts[i].strip().upper()
            if not code_s or len(code_s.replace(" ", "")) > 12:
                continue
            n_tried += 1
            text_u8 = _extract_upright_box_text(crops[i], float(bw[i]), float(bh[i]), float(ba[i]))
            seg = _segment_single_line(text_u8, code_s)
            if seg is None:
                continue
            n_ok += 1
            st = _style_for(series_arr[i], bool(is_height[i]))
            f_i = int(folds[i])
            for ch, gl, rh, ry in seg:
                glyphs.append(HarvestedGlyph(char=ch, style=st, ocr_fold=f_i, ink=gl, rel_h=rh, rel_y=ry, src_idx=i))

        log.info(
            "Harvested real SF map GlyphBank: %d clean glyphs across %d unique chars from %d/%d single-line audited boxes",
            len(glyphs),
            len({g.char for g in glyphs}),
            n_ok,
            n_tried,
        )
        return cls(glyphs)

    def for_fold(self, exclude_fold: int, exclude_indices: set[int] | None = None) -> "GlyphBank":
        """Return a strictly fold-isolated sub-bank excluding every glyph from `exclude_fold` and `exclude_indices`."""
        ex = exclude_indices or set()
        return GlyphBank([g for g in self.glyphs if g.ocr_fold != exclude_fold and g.src_idx not in ex])

    def _pick(self, ch: str, style: str, rng: np.random.Generator) -> HarvestedGlyph | None:
        pool = self._by_sc.get((style, ch))
        if not pool:
            pool = self._by_c.get(ch)
        if not pool:
            return None
        return pool[int(rng.integers(len(pool)))]

    def can_render(self, text: str, style: str | None = None) -> bool:
        chars = [ch for ch in text.strip().upper() if ch != " "]
        if not chars:
            return False
        if style is not None:
            # Prefer style match, allow cross-style fallback only if char exists somewhere in bank
            return all((style, ch) in self._by_sc or ch in self._by_c for ch in chars)
        return all(ch in self._by_c for ch in chars)

    def _fallback_char(self, ch: str, target_h: int, style: str) -> tuple[np.ndarray, float] | None:
        """Render a single missing rare character (e.g. `/`, `V`, `L`, `Y`) in a matching bold/italic font
        so the rest of the string still uses 100% real harvested SF map glyphs!"""
        from pathlib import Path
        from PIL import Image, ImageDraw, ImageFont

        cands = (
            ("/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf", "/System/Library/Fonts/Helvetica.ttc")
            if style == "zoning_modern"
            else ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc")
        )
        fpath = next((p for p in cands if Path(p).is_file()), None)
        if fpath is None:
            return None
        fsz = max(8, int(round(target_h * 1.25)))
        f = ImageFont.truetype(fpath, fsz)
        sz = max(24, fsz * 2)
        im = Image.new("L", (sz, sz), 0)
        dr = ImageDraw.Draw(im)
        bb = dr.textbbox((0, 0), ch, font=f)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        dr.text(((sz - tw) * 0.5 - bb[0], (sz - th) * 0.5 - bb[1]), ch, fill=255, font=f, stroke_width=1, stroke_fill=255)
        arr = np.asarray(im, dtype=np.uint8)
        nz_y, nz_x = np.nonzero(arr >= 24)
        if len(nz_y) == 0:
            return None
        gl = arr[nz_y.min() : nz_y.max() + 1, nz_x.min() : nz_x.max() + 1]
        gh_t = max(4, int(round(target_h * (0.22 if ch == "-" else 1.0))))
        gw_t = max(2, int(round(gl.shape[1] * (gh_t / max(float(gl.shape[0]), 1.0)))))
        rz = cv2.resize(gl, (gw_t, gh_t), interpolation=cv2.INTER_AREA if gh_t < gl.shape[0] else cv2.INTER_LINEAR)
        return rz, 0.0

    def render_line(
        self,
        text: str,
        target_h: int,
        style: str,
        rng: np.random.Generator,
        letter_space_px: float | None = None,
    ) -> np.ndarray | None:
        """Render one horizontal line of `text` composed from real harvested glyphs at cap height `target_h`
        (falling back per-character only if a single rare symbol like `/` or `V` wasn't in the fold bank,
        requiring at least 60% of characters to come from real harvested SF map glyphs)."""
        s = text.strip().upper()
        if not s:
            return None
        items: list[tuple[np.ndarray | None, float]] = []
        n_real = 0
        n_tot = 0
        for ch in s:
            if ch == " ":
                items.append((None, 0.0))
                continue
            n_tot += 1
            g = self._pick(ch, style, rng)
            if g is not None:
                n_real += 1
                gh_t = max(3, int(round(target_h * np.clip(g.rel_h, 0.14, 1.25) * float(rng.uniform(0.96, 1.04)))))
                gw_t = max(2, int(round(g.ink.shape[1] * (gh_t / max(float(g.ink.shape[0]), 1.0)))))
                interp = cv2.INTER_AREA if gh_t < g.ink.shape[0] else cv2.INTER_LINEAR
                rz = cv2.resize(g.ink, (gw_t, gh_t), interpolation=interp)
                items.append((rz, g.rel_y))
            else:
                fb = self._fallback_char(ch, target_h, style)
                if fb is None:
                    return None
                items.append(fb)
        if n_tot == 0 or (n_real / n_tot) < 0.60:
            return None

        kern = float(letter_space_px) if letter_space_px is not None else float(target_h * rng.uniform(0.06, 0.20))
        space_w = float(target_h * rng.uniform(0.32, 0.55))
        # Compute canvas extents
        pad_y = max(6, int(round(target_h * 0.45)))
        ch_canvas = target_h + 2 * pad_y
        mid_y = ch_canvas * 0.5
        total_w = 4.0
        for rz, _ in items:
            total_w += space_w if rz is None else (rz.shape[1] + kern)
        cw_canvas = max(8, int(math.ceil(total_w)) + 4)
        canvas = np.zeros((ch_canvas, cw_canvas), dtype=np.uint8)

        x_cur = 2.0
        for rz, rel_y in items:
            if rz is None:
                x_cur += space_w
                continue
            gh, gw = rz.shape
            yc = mid_y + rel_y * target_h + float(rng.uniform(-0.03, 0.03) * target_h)
            y0 = int(np.clip(round(yc - 0.5 * gh), 0, ch_canvas - gh))
            x0 = int(np.clip(round(x_cur), 0, cw_canvas - gw))
            np.maximum(canvas[y0 : y0 + gh, x0 : x0 + gw], rz, out=canvas[y0 : y0 + gh, x0 : x0 + gw])
            x_cur += gw + kern

        # Optional subtle stroke-weight variation (matching scan ink bleed / thinning)
        r_m = rng.random()
        if r_m < 0.20:
            canvas = cv2.dilate(canvas, np.ones((2, 2), dtype=np.uint8), iterations=1)
        elif r_m < 0.32 and target_h >= 22:
            canvas = cv2.erode(canvas, np.ones((2, 2), dtype=np.uint8), iterations=1)

        nz_y, nz_x = np.nonzero(canvas >= 24)
        if len(nz_y) == 0:
            return None
        return canvas[nz_y.min() : nz_y.max() + 1, nz_x.min() : nz_x.max() + 1]

    def render_lines(
        self,
        lines: list[str] | tuple[str, ...],
        target_h: int,
        style: str,
        rng: np.random.Generator,
        letter_space_px: float | None = None,
    ) -> np.ndarray | None:
        """Render 1 or more stacked horizontal lines centered horizontally."""
        rendered: list[np.ndarray] = []
        for ln in lines:
            im = self.render_line(ln, target_h, style, rng, letter_space_px=letter_space_px)
            if im is None:
                return None
            rendered.append(im)
        if len(rendered) == 1:
            return rendered[0]
        gap = max(3, int(round(target_h * rng.uniform(0.16, 0.34))))
        tot_h = sum(im.shape[0] for im in rendered) + gap * (len(rendered) - 1)
        max_w = max(im.shape[1] for im in rendered)
        out = np.zeros((tot_h, max_w), dtype=np.uint8)
        y = 0
        for im in rendered:
            h, w = im.shape
            x = (max_w - w) // 2
            np.maximum(out[y : y + h, x : x + w], im, out=out[y : y + h, x : x + w])
            y += h + gap
        return out
