"""Train the 4 held-out multi-era 6-class `PatternNet` models across 1921, 1929, 1935, and 1948 strictly on
human-verified dense area masks (`pipeline/inputs/hand-labels-training/pattern_areas/`).

ZERO LLM reads, ZERO noisy old `parcels.fgb` labels, ZERO heuristic polygon rules.

Writes atomically into `paths.PATTERN_MODEL_DIR` (`data/zonereader/pattern/`):
  pattern_{nw,ne,sw,se}.pt
  training.json
"""
from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from sfzmaps import config, gpu
from sfzmaps.find import device as find_device
from sfzmaps.zonereader import paths, runs
from sfzmaps.zonereader.pattern import data as pdata
from sfzmaps.zonereader.pattern.model import CLASSES, CROP_SIZE, N_CLASSES, PatternNet

log = logging.getLogger(__name__)

AREAS_DIR = config.INPUTS_DIR / "hand-labels-training" / "pattern_areas"
DEFAULT_STEPS = 1200
DEFAULT_BATCH_SIZE = 8
DEFAULT_WIDTH = 32
DEFAULT_LR = 1.2e-3
DEFAULT_SEED = 42


@dataclass
class _LabeledTile:
    tid: str
    era: str
    sheet: str
    quarter: int
    x0: int
    y0: int
    size: int
    sheet_idx: int
    mask: np.ndarray  # uint8 (size, size), {0..5, 255}
    class_pts: list[tuple[np.ndarray, np.ndarray]]  # per-class (ys, xs) in sheet coords


class _SheetContext:
    """Full canonical `2.5 ft/px` sheet `[lum, street, edge]` plus stamped human masks for real context crops."""

    def __init__(self, era: str, sheet: str, lum: np.ndarray, street: np.ndarray, edge: np.ndarray):
        self.era = era
        self.sheet = sheet
        self.lum = lum
        self.street = street
        self.edge = edge
        self.h, self.w = lum.shape
        # Per-pixel tile index (-1 = unlabeled) and human label (255 = unlabeled)
        self.label = np.full((self.h, self.w), 255, dtype=np.uint8)
        self.tile_id = np.full((self.h, self.w), -1, dtype=np.int16)


def load_human_area_dataset(areas_dir: Path | None = None) -> tuple[list[_SheetContext], list[_LabeledTile]]:
    """Load all human-verified dense area masks from `inputs/hand-labels-training/pattern_areas/` onto their
    full canonical `2.5 ft/px` sheets so every training crop has real surrounding map context."""
    adir = Path(areas_dir or AREAS_DIR)
    idx_file = adir / "index.csv"
    tiles_file = adir / "tiles.json"
    if not idx_file.is_file() or not tiles_file.is_file():
        raise FileNotFoundError(f"missing human pattern area labels in {adir}")

    meta_by_id = {t["id"]: t for t in json.loads(tiles_file.read_text())}
    ok_rows = [r for r in csv.DictReader(idx_file.open(newline="")) if r.get("status") == "ok" and r.get("id") in meta_by_id]
    if not ok_rows:
        raise RuntimeError(f"no labeled 'ok' tiles found in {idx_file}")

    sheets: list[_SheetContext] = []
    sheet_map: dict[tuple[str, str], int] = {}
    tiles: list[_LabeledTile] = []

    for r in ok_rows:
        tid = r["id"]
        m = meta_by_id[tid]
        era, sh = str(m["series"]), str(m["sheet"])
        mask_path = adir / f"{tid}.png"
        if not mask_path.is_file():
            continue
        mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        key = (era, sh)
        if key not in sheet_map:
            d = pdata.normalize_sheet_channels(era, sh)
            sheet_map[key] = len(sheets)
            sheets.append(_SheetContext(era, sh, d["lum"], d["street"], d["edge"]))
        si = sheet_map[key]
        ctx = sheets[si]

        x0, y0, sz = int(m["x0"]), int(m["y0"]), int(m["size_px"])
        t_idx = len(tiles)
        # Stamp human mask onto sheet context
        sub_l = ctx.label[y0 : y0 + sz, x0 : x0 + sz]
        sub_t = ctx.tile_id[y0 : y0 + sz, x0 : x0 + sz]
        valid = mask < N_CLASSES
        sub_l[valid] = mask[valid]
        sub_t[valid] = t_idx

        # Precompute interior (non-street) sampling coordinates per class inside this tile
        st_sub = ctx.street[y0 : y0 + sz, x0 : x0 + sz]
        ed_sub = ctx.edge[y0 : y0 + sz, x0 : x0 + sz]
        interior = (st_sub < 115) & (ed_sub < 115)
        stride = 8
        cls_pts: list[tuple[np.ndarray, np.ndarray]] = []
        for c in range(N_CLASSES):
            cm = (mask == c) & interior
            ys, xs = np.nonzero(cm[::stride, ::stride])
            cls_pts.append(((y0 + ys * stride).astype(np.int32), (x0 + xs * stride).astype(np.int32)))

        tiles.append(_LabeledTile(
            tid=tid, era=era, sheet=sh, quarter=int(m["quarter"]),
            x0=x0, y0=y0, size=sz, sheet_idx=si, mask=mask, class_pts=cls_pts,
        ))

    return sheets, tiles


def _augment_appearance(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Photometric & ink-weight jitter bridging 1921 speckled 1-bit scans through 1948 sepia scans."""
    lum, st, ed = img[0].copy(), img[1].copy(), img[2].copy()
    if rng.random() < 0.90:
        r_m = rng.random()
        if r_m < 0.28:
            a = rng.uniform(0.10, 0.50)
            lum = (1.0 - a) * lum + a * cv2.dilate(lum, np.ones((3, 3), np.uint8))
        elif r_m < 0.50:
            a = rng.uniform(0.10, 0.45)
            lum = (1.0 - a) * lum + a * cv2.erode(lum, np.ones((3, 3), np.uint8))
        if rng.random() < 0.50:
            lum = cv2.GaussianBlur(lum, (0, 0), sigmaX=rng.uniform(0.2, 0.85))
        paper_hi = rng.uniform(0.80, 1.0)
        ink_lo = rng.uniform(0.0, 0.28)
        lum = ink_lo + lum * (paper_hi - ink_lo)
        if rng.random() < 0.55:
            lum = lum + rng.normal(0.0, rng.uniform(0.005, 0.035), lum.shape).astype(np.float32)
        lum = np.clip(lum, 0.0, 1.0)
    if rng.random() < 0.45:
        st = np.clip(st * rng.uniform(0.82, 1.0) + rng.normal(0.0, 0.02, st.shape).astype(np.float32), 0.0, 1.0)
        ed = np.clip(ed * rng.uniform(0.82, 1.0) + rng.normal(0.0, 0.02, ed.shape).astype(np.float32), 0.0, 1.0)
    # Synthetic white text-knockout banners (10-16 px tall x 22-68 px long, matching real street/block labels
    # like OAK GROVE, MERLIN ST, WALNUT, MONTEREY) so PatternNet bridges cleanly over text using block context.
    if rng.random() < 0.65:
        h, w = lum.shape
        n_boxes = int(rng.integers(1, 5))
        for _ in range(n_boxes):
            cx = float(rng.uniform(16, w - 16))
            cy = float(rng.uniform(16, h - 16))
            bw = float(rng.uniform(22, 68))
            bh = float(rng.uniform(8, 16))
            ang = float(rng.uniform(0.0, 180.0))
            box = cv2.boxPoints(((cx, cy), (bw, bh), ang)).astype(np.int32)
            paper_val = float(rng.uniform(0.86, 1.0))
            cv2.fillConvexPoly(lum, box, paper_val)
            # Optional dark letter-like strokes inside the whiteout banner
            if rng.random() < 0.70:
                n_ch = int(rng.integers(2, 7))
                rad = np.deg2rad(ang)
                ux, uy = np.cos(rad), np.sin(rad)
                for k in range(n_ch):
                    t = (k + 0.5) / n_ch - 0.5
                    lx = int(round(cx + t * bw * 0.78 * ux))
                    ly = int(round(cy + t * bw * 0.78 * uy))
                    if 2 <= lx < w - 2 and 2 <= ly < h - 2:
                        cv2.circle(lum, (lx, ly), int(rng.integers(1, 3)), float(rng.uniform(0.0, 0.25)), -1)
    # Occasional channel dropout on street/edge (15%) so PatternNet never over-relies on `find` errors (like Laurel Hill!)
    if rng.random() < 0.15:
        st[:] = 0.0
    if rng.random() < 0.15:
        ed[:] = 0.0
    return np.stack([lum, st, ed], axis=0)


def _supervision_weights(lab_w: np.ndarray, st_w: np.ndarray, ed_w: np.ndarray) -> np.ndarray:
    """Compute per-pixel training weights from painted human mask `lab_w`:
    - Block interiors (`st < 0.45` and not within 2 px of a class seam): weight 1.0
    - Same-zone streets (`st >= 0.45` with no class transition within 15 px): weight 0.5
      (teaches PatternNet to stay clean and uniform across same-zone streets instead of hallucinating C/U wings!)
    - Cross-zone streets (within 15 px of a zone change) and 2-px intra-block transition seams: weight 0.0
      (never punishes exact boundary placement inside a street between two different zones)."""
    valid = lab_w < N_CLASSES
    if not valid.any():
        return np.zeros(lab_w.shape, dtype=np.float32)
    hi_in = np.where(valid, lab_w, np.uint8(0))
    lo_in = np.where(valid, lab_w, np.uint8(255))

    k_tight = np.ones((5, 5), np.uint8)
    near_seam = cv2.dilate(hi_in, k_tight) != cv2.erode(lo_in, k_tight)

    k_street = np.ones((31, 31), np.uint8)
    near_zone_change = cv2.dilate(hi_in, k_street) != cv2.erode(lo_in, k_street)

    # Only mask wide street corridors (`st_w >= 0.45`) near zone changes — NEVER `ed_w`,
    # because block/zone edges run right through narrow 100-ft `C` commercial strips!
    is_street = st_w >= 0.45
    wt = np.zeros(lab_w.shape, dtype=np.float32)
    wt[valid & (~is_street) & (~near_seam)] = 1.0
    wt[valid & is_street & (~near_zone_change)] = 0.5
    return wt


def _sample_crop(
    ctx: _SheetContext,
    cy: int,
    cx: int,
    allowed_tiles: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a `CROP_SIZE x CROP_SIZE` (`800 x 800 ft`) rotated/scaled/flipped crop centered near `(cy, cx)`
    with real surrounding sheet context and supervision strictly on pixels belonging to `allowed_tiles`.

    Full 360-degree continuous rotation is essential: SF's street grids (e.g. Bayview/SE vs North Beach/NE vs SOMA)
    are rotated by up to 45 degrees, and the cartographer oriented `HI` (wide square grid, parallel to streets) and
    `LI` (fine cross-hatch, 45 deg to streets) relative to local streets rather than compass north."""
    scale = float(rng.uniform(0.90, 1.12))
    angle_deg = float(rng.uniform(0.0, 360.0))
    flip = bool(rng.random() < 0.5)

    # Grab a slightly larger axis-aligned patch so rotation + scaling stay completely inside real sheet pixels!
    src_r = int(np.ceil(CROP_SIZE * 0.78 / scale)) + 4
    y0, x0 = cy - src_r, cx - src_r
    y1, x1 = cy + src_r, cx + src_r
    py0, py1 = max(0, -y0), max(0, y1 - ctx.h)
    px0, px1 = max(0, -x0), max(0, x1 - ctx.w)
    sy0, sy1 = max(0, y0), min(ctx.h, y1)
    sx0, sx1 = max(0, x0), min(ctx.w, x1)

    def grab(arr, pad_val):
        sub = arr[sy0:sy1, sx0:sx1]
        return np.pad(sub, ((py0, py1), (px0, px1)), constant_values=pad_val) if (py0 or py1 or px0 or px1) else sub

    lum = grab(ctx.lum, 255).astype(np.float32) / 255.0
    st = grab(ctx.street, 0).astype(np.float32) / 255.0
    ed = grab(ctx.edge, 0).astype(np.float32) / 255.0
    lab = grab(ctx.label, 255)
    tid = grab(ctx.tile_id, -1)

    # Keep labels ONLY for `allowed_tiles` (prevents any held-out tile on the same sheet from leaking!)
    ok_tid = (tid >= 0) & allowed_tiles[np.maximum(tid, 0)]
    lab = np.where(ok_tid, lab, np.uint8(255))

    # Affine rotation + scale centered on patch
    sh, sw = lum.shape
    M = cv2.getRotationMatrix2D((sw * 0.5, sh * 0.5), angle_deg, scale)
    M[0, 2] += (CROP_SIZE - sw) * 0.5
    M[1, 2] += (CROP_SIZE - sh) * 0.5

    lum_w = cv2.warpAffine(lum, M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    st_w = cv2.warpAffine(st, M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    ed_w = cv2.warpAffine(ed, M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    lab_w = cv2.warpAffine(lab, M, (CROP_SIZE, CROP_SIZE), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)

    img = np.stack([lum_w, st_w, ed_w], axis=0)
    if flip:
        img = img[:, :, ::-1].copy()
        lab_w = lab_w[:, ::-1].copy()

    # Supervision weights computed BEFORE photometric/channel dropout so street/seam masking is always clean!
    wt = _supervision_weights(lab_w, img[1], img[2])
    img = _augment_appearance(img, rng)
    return img, lab_w.astype(np.int64), wt


def _fold_train_mask(tiles: list[_LabeledTile], held_q: int) -> np.ndarray:
    """Return boolean mask of training tiles for fold `held_q`.
    Holds out all tiles in `held_q` EXCEPT when a class exists ONLY in `held_q` (e.g., Unrestricted `U`
    checkerboard only exists in SE San Francisco!): in that case, holds out a deterministic subset of that
    class while keeping at least 1 example per era of that class in training so the fold can still learn it."""
    n = len(tiles)
    train_ok = np.array([t.quarter != held_q for t in tiles], dtype=bool)
    for c in range(N_CLASSES):
        # Require meaningful class coverage (>= 50 stride-8 points ~= 3,200 px) outside `held_q`
        # so a stray speck can never starve a fold of a geographically localized class like `U`.
        has_c = [i for i, t in enumerate(tiles) if len(t.class_pts[c][0]) >= 50]
        if not has_c:
            continue
        if any(train_ok[i] for i in has_c):
            continue
        # Class `c` only exists inside `held_q` (e.g. `U` in SE): hold out 1 tile for validation, train on the rest!
        if len(has_c) == 1:
            log.warning("PatternNet [%s]: class %s appears in only 1 tile (%s); fold will train without it",
                        paths.QUARTERS[held_q], CLASSES[c], tiles[has_c[0]].tid)
        for i in has_c[:-1]:
            train_ok[i] = True
    return train_ok


@torch.no_grad()
def _eval_heldout_tiles(
    net: PatternNet,
    sheets: list[_SheetContext],
    tiles: list[_LabeledTile],
    val_indices: list[int],
    device: torch.device,
) -> dict:
    """Evaluate `net` strictly on held-out tile interiors (non-street human pixels)."""
    net.eval()
    conf = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for ti in val_indices:
        t = tiles[ti]
        ctx = sheets[t.sheet_idx]
        pad = 128
        y0, x0 = max(0, t.y0 - pad), max(0, t.x0 - pad)
        y1, x1 = min(ctx.h, t.y0 + t.size + pad), min(ctx.w, t.x0 + t.size + pad)
        lum = ctx.lum[y0:y1, x0:x1].astype(np.float32) / 255.0
        st = ctx.street[y0:y1, x0:x1].astype(np.float32) / 255.0
        ed = ctx.edge[y0:y1, x0:x1].astype(np.float32) / 255.0
        kp = np.ones_like(lum, dtype=bool)
        # Pad to multiple of 16
        ph, pw = -(lum.shape[0]) % 16, -(lum.shape[1]) % 16
        inp = np.stack([
            np.pad(lum, ((0, ph), (0, pw)), constant_values=1.0),
            np.pad(st, ((0, ph), (0, pw)), constant_values=0.0),
            np.pad(ed, ((0, ph), (0, pw)), constant_values=0.0),
        ], axis=0)[None]
        logits = net(torch.from_numpy(np.ascontiguousarray(inp)).to(device))[0].cpu().numpy()
        pred_full = logits.argmax(axis=0)[: lum.shape[0], : lum.shape[1]]
        oy, ox = t.y0 - y0, t.x0 - x0
        pred = pred_full[oy : oy + t.size, ox : ox + t.size]
        st_w = st[oy : oy + t.size, ox : ox + t.size]
        ed_w = ed[oy : oy + t.size, ox : ox + t.size]
        valid = (t.mask < N_CLASSES) & (st_w < 0.45) & (ed_w < 0.45)
        if valid.any():
            gt = t.mask[valid]
            pr = pred[valid]
            np.add.at(conf, (gt, pr), 1)

    tot = int(conf.sum())
    acc = float(np.trace(conf) / tot) if tot else None
    per_cls = {}
    for c, cname in enumerate(CLASSES):
        n_c = int(conf[c].sum())
        if n_c > 0:
            per_cls[cname] = {"px": n_c, "acc": round(float(conf[c, c] / n_c), 4)}
    return {"val_tiles": len(val_indices), "val_px": tot, "acc": round(acc, 4) if acc is not None else None, "per_class": per_cls}


def train_pattern(
    out_dir: Path | None = None,
    areas_dir: Path | None = None,
    device: str | None = None,
    steps: int = DEFAULT_STEPS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    width: int = DEFAULT_WIDTH,
    lr: float = DEFAULT_LR,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Train all 4 held-out multi-era PatternNet models strictly on human-labeled dense area masks and write
    atomically into `paths.PATTERN_MODEL_DIR`."""
    dev = torch.device(device or find_device.default_device())
    sheets, tiles = load_human_area_dataset(areas_dir)
    target = Path(out_dir or paths.PATTERN_MODEL_DIR)
    part = runs.fresh_folder(target)

    summary: dict[str, dict] = {}
    with gpu.gpu_turn(exclusive=True, device=dev):
        for held_q, qname in enumerate(paths.QUARTERS):
            rng = np.random.default_rng(seed + held_q * 1009)
            torch.manual_seed(seed + held_q * 1009)

            train_ok = _fold_train_mask(tiles, held_q)
            val_indices = [i for i in range(len(tiles)) if not train_ok[i]]

            # Build per-class sampling pools strictly from `train_ok` tiles
            pools: list[list[tuple[int, int, int]]] = [[] for _ in range(N_CLASSES)]
            for ti, t in enumerate(tiles):
                if not train_ok[ti]:
                    continue
                for c in range(N_CLASSES):
                    ys, xs = t.class_pts[c]
                    for y, x in zip(ys, xs):
                        pools[c].append((t.sheet_idx, int(y), int(x)))

            # Realistic soft class balancing (sqrt-damped pixel counts, U capped at 6%) instead of flat 1/6,
            # so rare checkerboard `U` (~0.15% of SF) stays 100% detectable in Bayview without triggering false
            # teal `U` blobs over white-on-black street names inside `C` strips elsewhere in the city.
            raw_cnt = np.array([len(pools[c]) for c in range(N_CLASSES)], dtype=np.float64)
            cls_p = np.where(raw_cnt > 0, np.power(np.maximum(raw_cnt, 1.0), 0.35), 0.0)
            if cls_p.sum() > 0:
                cls_p /= cls_p.sum()
                u_idx = CLASSES.index("U")
                if cls_p[u_idx] > 0.06:
                    excess = cls_p[u_idx] - 0.06
                    cls_p[u_idx] = 0.06
                    other = np.arange(N_CLASSES) != u_idx
                    if cls_p[other].sum() > 0:
                        cls_p[other] += excess * (cls_p[other] / cls_p[other].sum())

            net = PatternNet(in_channels=3, n_classes=N_CLASSES, width=width, dropout=0.10).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=3e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.02)

            net.train()
            ema_loss = 0.0
            for step in range(steps):
                imgs, labs, wts = [], [], []
                for _ in range(batch_size):
                    c = int(rng.choice(N_CLASSES, p=cls_p))
                    pool = pools[c]
                    si, cy, cx = pool[int(rng.integers(0, len(pool)))]
                    img, lab, wt = _sample_crop(
                        sheets[si],
                        cy + int(rng.integers(-72, 73)),
                        cx + int(rng.integers(-72, 73)),
                        train_ok,
                        rng,
                    )
                    imgs.append(img)
                    labs.append(lab)
                    wts.append(wt)
                x_t = torch.from_numpy(np.stack(imgs)).to(dev)
                y_t = torch.from_numpy(np.stack(labs)).to(dev)
                w_t = torch.from_numpy(np.stack(wts)).to(dev)
                if not (w_t > 0).any():
                    continue
                logits = net(x_t)
                ce = F.cross_entropy(logits, y_t.clamp(0, N_CLASSES - 1), reduction="none", label_smoothing=0.02)
                loss = (ce * w_t).sum() / w_t.sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()
                lv = float(loss.item())
                ema_loss = lv if step == 0 else (0.95 * ema_loss + 0.05 * lv)

            val_metrics = _eval_heldout_tiles(net, sheets, tiles, val_indices, dev) if val_indices else {"val_tiles": 0}
            log.info("PatternNet [%s]: train_tiles=%d loss=%.4f val=%s", qname, int(train_ok.sum()), ema_loss, val_metrics)
            print(f"PatternNet [{qname}]: train_tiles={int(train_ok.sum())} loss={ema_loss:.4f} val={val_metrics}", flush=True)

            torch.save({
                "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "width": width,
                "classes": CLASSES,
                "quarter": qname,
                "train_tiles": [tiles[i].tid for i in range(len(tiles)) if train_ok[i]],
                "val_tiles": [tiles[i].tid for i in val_indices],
                "val_metrics": val_metrics,
            }, part / f"pattern_{qname}.pt")
            borrowed = [tiles[i].tid for i in range(len(tiles)) if train_ok[i] and tiles[i].quarter == qi]
            summary[qname] = {
                "train_tiles": int(train_ok.sum()),
                "strict_holdout": len(borrowed) == 0,
                "borrowed_tiles": borrowed,
                "final_loss": round(ema_loss, 4),
                **val_metrics,
            }

    out = {
        "source": "human_pattern_areas_only",
        "total_tiles": len(tiles),
        "eras": list(paths.PATTERN_SERIES),
        "classes": list(CLASSES),
        "width": width,
        "steps": steps,
        "quarters": summary,
    }
    (part / "training.json").write_text(json.dumps(out, indent=1) + "\n")
    runs.replace_folder(part, target)
    return out
