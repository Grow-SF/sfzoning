"""Train the 4 quarter-held-out `CodeNet` (`CodeReader` character-level CTC CRNN + `ArrowNet`) models
strictly on 100% human-verified labels (plus clean synthetic map-font strips for rare-character CTC coverage).

ZERO LLM reads (`Terra`/`Sol`/`third`) are used anywhere in training.

Writes atomically into `paths.CODENET_MODEL_DIR` (`data/zonereader/codenet/`):
  codenet_{nw,ne,sw,se}.pt
  training.json
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sfzmaps import gpu
from sfzmaps.find import device as find_device
from sfzmaps.zonereader import codes, paths, runs
from sfzmaps.zonereader.codenet import data as data_mod
from sfzmaps.zonereader.codenet.model import (
    ArrowNet,
    BLANK_IDX,
    CHARS,
    CodeReader,
    VOCAB_SIZE,
    WIDE_HALF_FT,
    ctc_vocab_log_probs,
    decode_ctc_greedy,
    encode_text,
    warp_batch,
    warp_strip_batch,
)
from sfzmaps.zonereader.codenet.synth import SynthStripGenerator

log = logging.getLogger(__name__)

DEFAULT_PRETRAIN_STEPS = 3000
DEFAULT_READER_STEPS = 950
DEFAULT_ARROW_STEPS = 700
DEFAULT_SEED = 42
SYNTH_VERSION = 4
SYNTH_BASE_PATH = paths.ZONEREADER_DIR / "codenet_synth_base.pt"
ORIENTATIONS_DEG = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
PYRAMID_SCALES = (1.30, 1.0, 0.68)  # 370 ft (tight), 480 ft (med), 705 ft (wide for C-3-R, 450-S, NORTH BEACH NCD)


def augment_photometric(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    device = x.device
    gamma = torch.empty((B, 1, 1, 1), device=device).uniform_(0.68, 1.48)
    x = x.clamp(1e-4, 1.0).pow(gamma)
    gain = torch.empty((B, 1, 1, 1), device=device).uniform_(0.84, 1.16)
    x = (x * gain).clamp(0.0, 1.0)
    dil_mask = (torch.rand((B, 1, 1, 1), device=device) < 0.22).float()
    if dil_mask.any():
        dil = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        alpha = torch.empty((B, 1, 1, 1), device=device).uniform_(0.15, 0.50) * dil_mask
        x = x * (1.0 - alpha) + dil * alpha
    ero_mask = (torch.rand((B, 1, 1, 1), device=device) < 0.15).float()
    if ero_mask.any():
        ero = -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)
        alpha = torch.empty((B, 1, 1, 1), device=device).uniform_(0.10, 0.35) * ero_mask
        x = x * (1.0 - alpha) + ero * alpha
    return (x + torch.randn_like(x) * 0.025).clamp(0.0, 1.0)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = cur
    return prev[-1]


@torch.no_grad()
def _align_upright_rotations(
    reader: CodeReader,
    crops: np.ndarray,
    indices: np.ndarray,
    encoded: list[list[int]],
    cur_rot: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """For each positive real crop, check all 8 orientations (`0, 45, ..., 315` deg) and snap to whichever
    minimizes exact CTC loss for its known human label (requiring >1.0 nat gain to flip away from 0 deg)."""
    was_training = reader.training
    reader.eval()
    out_rot = cur_rot.copy()
    degs = ORIENTATIONS_DEG
    bs = 64
    for s in range(0, len(indices), bs):
        sl = indices[s : s + bs]
        n = len(sl)
        raw = torch.from_numpy(crops[sl].astype(np.float32) * (1.0 / 255.0)).to(device)
        z, ones = torch.zeros(n, device=device), torch.ones(n, device=device)
        tgts = [encoded[int(i)] for i in sl]
        tgt_flat = torch.tensor([tok for t in tgts for tok in t], dtype=torch.long, device=device)
        tgt_lens = torch.tensor([len(t) for t in tgts], dtype=torch.long, device=device)

        losses = np.full((n, len(degs)), 1e9, dtype=np.float32)
        for di, deg in enumerate(degs):
            x = warp_strip_batch(raw, torch.full((n,), math.radians(deg), device=device), ones, z, z)
            lp, _, _ = reader(x)
            in_lens = torch.full((n,), lp.shape[0], dtype=torch.long, device=device)
            l_per = F.ctc_loss(lp, tgt_flat, in_lens, tgt_lens, blank=BLANK_IDX, reduction="none", zero_infinity=True)
            losses[:, di] = l_per.cpu().numpy()

        for k, idx in enumerate(sl):
            best_d = int(np.argmin(losses[k]))
            if best_d != 0 and losses[k, best_d] + 1.0 < losses[k, 0]:
                out_rot[int(idx)] = int(degs[best_d])
            else:
                out_rot[int(idx)] = 0
    if was_training:
        reader.train()
    return out_rot


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return None
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y) + 1, dtype=np.float64)
    u = ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2.0
    return float(u / (pos.sum() * neg.sum()))


def pretrain_synth_reader(
    device: torch.device,
    steps: int = DEFAULT_PRETRAIN_STEPS,
    seed: int = DEFAULT_SEED,
    save_path: Path | None = SYNTH_BASE_PATH,
    cache_path: Path | None = None,
) -> dict[str, torch.Tensor]:
    """Pre-train ONE shared `CodeReader` base strictly on synthetic map-font strips (zero real scan pixels ->
    100% strictly held-out for every geographic quarter fold!).  Teaches sharp character shapes `0-9, A-Z, -, /, (, )`
    and upright-vs-rotated orientation before quarter-held-out fine-tuning on real human labels."""
    import os

    if steps <= 0:
        return {k: v.cpu() for k, v in CodeReader(VOCAB_SIZE).state_dict().items()}
    for cand in (save_path, cache_path):
        if cand is not None and cand.is_file():
            ck = torch.load(cand, map_location="cpu", weights_only=False)
            if ck.get("vocab_size") == VOCAB_SIZE and ck.get("synth_version") == SYNTH_VERSION and ck.get("steps", 0) >= steps:
                print(f"Loaded cached synthetic CodeReader base ({cand}, synth_acc={ck.get('synth_acc')})", flush=True)
                if save_path is not None and cand != save_path:
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = save_path.with_name(f".{save_path.name}.{os.getpid()}.tmp")
                    torch.save(ck, tmp)
                    os.replace(tmp, save_path)
                return ck["state_dict"]

    rng = np.random.default_rng(seed + 7777)
    torch.manual_seed(seed + 7777)
    synth = SynthStripGenerator()
    reader = CodeReader(VOCAB_SIZE).to(device)
    opt = torch.optim.AdamW(reader.parameters(), lr=1.8e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=8e-5)

    import cv2

    reader.train()
    ema_ctc = 0.0
    for step in range(steps):
        syn_np, syn_texts = synth.render_batch(52, rng)
        # 52 upright + 12 non-upright rotated across {45, 90, 135, 180, 225, 270, 315} deg so `is_upright`
        # cleanly rejects both cardinal turns and +/-45-deg SOMA diagonals!
        rot_np, _ = synth.render_batch(12, rng)
        for rk in range(12):
            ang = float(rng.choice([45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]))
            M = cv2.getRotationMatrix2D((rot_np.shape[3] * 0.5, rot_np.shape[2] * 0.5), ang, 1.0)
            rot_np[rk, 0] = cv2.warpAffine(rot_np[rk, 0], M, (rot_np.shape[3], rot_np.shape[2]), flags=cv2.INTER_LINEAR, borderValue=0.0)
        x = torch.from_numpy(np.concatenate([syn_np, rot_np], axis=0)).to(device)
        x = augment_photometric(x)

        ctc_lp, _, up_logit = reader(x)
        tgt_lists = [encode_text(t) for t in syn_texts]
        tgt_flat = torch.tensor([tok for t in tgt_lists for tok in t], dtype=torch.long, device=device)
        tgt_lens = torch.tensor([len(t) for t in tgt_lists], dtype=torch.long, device=device)
        in_lens = torch.full((52,), ctc_lp.shape[0], dtype=torch.long, device=device)
        loss_ctc = F.ctc_loss(ctc_lp[:, :52, :], tgt_flat, in_lens, tgt_lens, blank=BLANK_IDX, zero_infinity=True)
        y_up = torch.cat([torch.ones(52, device=device), torch.zeros(12, device=device)])
        loss = loss_ctc + 0.35 * F.binary_cross_entropy_with_logits(up_logit, y_up)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 2.0)
        opt.step()
        sched.step()
        lv = float(loss_ctc.item())
        ema_ctc = lv if step == 0 else (0.95 * ema_ctc + 0.05 * lv)

        if (step + 1) % 550 == 0 or step + 1 == steps:
            reader.eval()
            ev_np, ev_tx = synth.render_batch(80, np.random.default_rng(12345))
            with torch.no_grad():
                elp, _, _ = reader(torch.from_numpy(ev_np).to(device))
                elp_np = elp.cpu().numpy()
            hits = sum(decode_ctc_greedy(elp_np[:, i, :])[0] == ev_tx[i] for i in range(80))
            print(f"Synth pretrain step {step+1}/{steps}: ema_ctc={ema_ctc:.4f} fresh_synth_acc={hits}/80 ({100*hits/80:.1f}%)", flush=True)
            reader.train()

    state = {k: v.cpu() for k, v in reader.state_dict().items()}
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_path.with_name(f".{save_path.name}.{os.getpid()}.tmp")
        torch.save({"state_dict": state, "vocab_size": VOCAB_SIZE, "synth_version": SYNTH_VERSION, "steps": steps, "synth_acc": round(hits / 80.0, 4)}, tmp)
        os.replace(tmp, save_path)
    return state


def train_fold(
    fold_q: int,
    meta: pd.DataFrame,
    crops: np.ndarray,
    device: torch.device,
    reader_steps: int = DEFAULT_READER_STEPS,
    arrow_steps: int = DEFAULT_ARROW_STEPS,
    seed: int = DEFAULT_SEED,
    base_reader_state: dict[str, torch.Tensor] | None = None,
    existing_arrow_state: dict[str, torch.Tensor] | None = None,
) -> tuple[dict, dict]:
    from sfzmaps.zonereader.codenet.infer import era_code_vocabulary

    qname = paths.QUARTERS[fold_q]
    rng = np.random.default_rng(seed + fold_q * 101)
    torch.manual_seed(seed + fold_q * 101)

    quarter = meta["quarter"].to_numpy(dtype=np.int64)
    is_code = meta["is_code"].to_numpy(dtype=np.int64)
    is_height = meta["is_height"].to_numpy(dtype=bool)
    series_arr = meta["series"].astype(str).to_numpy()
    code_arr = meta["code"].astype(str).to_numpy()
    rot_arr = meta["rot_deg"].to_numpy(dtype=np.int64).copy()
    has_leader = meta["has_leader"].to_numpy(dtype=np.int64)
    dx_arr = meta["dx_ft"].to_numpy(dtype=np.float32)
    dy_arr = meta["dy_ft"].to_numpy(dtype=np.float32)
    has_vec = np.isfinite(dx_arr) & np.isfinite(dy_arr)

    encoded = [encode_text(c) if ic == 1 else [] for ic, c in zip(is_code, code_arr)]

    is_train = quarter != fold_q
    is_val = quarter == fold_q

    # ------------------------------------------------------------------
    # 1. Train character-level CTC CodeReader (+ is_code + is_upright)
    # ------------------------------------------------------------------
    pool_pos = np.flatnonzero(is_train & (is_code == 1))
    pool_neg = np.flatnonzero(is_train & (is_code == 0))

    # Smooth square-root domain balance so small pools (e.g. held-out NE height) are never over-memorized 450x!
    code_counts = pd.Series(code_arr[pool_pos]).value_counts().to_dict()
    grp = np.where(is_height[pool_pos], 0, np.where(series_arr[pool_pos] == paths.SERIES_2000, 2, 1))
    grp_counts = np.bincount(grp, minlength=3).astype(np.float64)
    grp_target = np.sqrt(np.maximum(grp_counts, 1.0))
    grp_boost = (grp_target / grp_target.sum()) / np.maximum(grp_counts, 1.0)
    pos_w = np.array(
        [grp_boost[g] * (float(code_counts[code_arr[i]]) ** -0.35) for i, g in zip(pool_pos, grp)],
        dtype=np.float64,
    )
    pos_w /= pos_w.sum()

    synth = SynthStripGenerator()
    reader = CodeReader(VOCAB_SIZE).to(device)
    if base_reader_state is not None:
        reader.load_state_dict(base_reader_state)
    opt_r = torch.optim.AdamW(reader.parameters(), lr=5e-4 if base_reader_state is not None else 1.4e-3, weight_decay=3e-4)
    sched_r = torch.optim.lr_scheduler.CosineAnnealingLR(opt_r, T_max=max(reader_steps, 1), eta_min=1.5e-5)

    reader.train()
    ema_ctc = 0.0
    for step in range(reader_steps):
        if step in (100, 350) and len(pool_pos):
            rot_arr = _align_upright_rotations(reader, crops, pool_pos, encoded, rot_arr, device)

        # Composition per batch (76 total, balanced across real AND synthetic domains so `is_code`
        # cannot take a real-vs-synthetic shortcut!):
        #   28 real upright positives (CTC + is_code=1 + is_upright=1)
        #   14 synthetic map-font upright positives (CTC + is_code=1 + is_upright=1; covers all 171 SF height codes!)
        #    8 real rotated non-upright positives {45..315} (is_code=1, is_upright=0)
        #   16 real negatives: 12 human `not_a_code` + 4 far-shifted (is_code=0, is_upright=0)
        #   10 synthetic hard negatives: block numbers + street names + bare lines (is_code=0, is_upright=0)
        n_real, n_syn, n_rot = 28, 14, 8
        n_neg_h = 12 if len(pool_neg) else 0
        n_neg_s = 4
        n_neg_syn = 10
        b_real = rng.choice(pool_pos, size=n_real, replace=True, p=pos_w)
        b_rot = rng.choice(pool_pos, size=n_rot, replace=True, p=pos_w)
        b_neg_h = rng.choice(pool_neg, size=n_neg_h, replace=True) if n_neg_h else np.empty(0, dtype=np.int64)
        b_neg_s = rng.choice(pool_pos, size=n_neg_s, replace=True)
        b_all_real = np.concatenate([b_real, b_rot, b_neg_h, b_neg_s])
        nr = len(b_all_real)

        raw = torch.from_numpy(crops[b_all_real].astype(np.float32) * (1.0 / 255.0)).to(device)
        rot_offsets = rng.choice([45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0], size=n_rot).astype(np.float32)
        base_deg = np.concatenate([
            rot_arr[b_real].astype(np.float32),
            (rot_arr[b_rot].astype(np.float32) + rot_offsets) % 360.0,
            rng.choice(ORIENTATIONS_DEG, size=n_neg_h).astype(np.float32),
            rng.uniform(0.0, 360.0, size=n_neg_s).astype(np.float32),
        ])
        angles = torch.from_numpy(np.deg2rad(base_deg + rng.uniform(-12.0, 12.0, size=nr).astype(np.float32))).to(device)
        scales = torch.from_numpy(rng.uniform(0.62, 1.35, size=nr).astype(np.float32)).to(device)
        jx = rng.uniform(-16.0, 16.0, size=nr).astype(np.float32)
        jy = rng.uniform(-14.0, 14.0, size=nr).astype(np.float32)
        if n_neg_s:
            ang_s = rng.uniform(0.0, 2.0 * math.pi, size=n_neg_s)
            rad_s = rng.uniform(110.0, 160.0, size=n_neg_s)
            jx[-n_neg_s:] = (rad_s * np.cos(ang_s)).astype(np.float32)
            jy[-n_neg_s:] = (rad_s * np.sin(ang_s)).astype(np.float32)

        x_real = warp_strip_batch(raw, angles, scales, torch.from_numpy(jx).to(device), torch.from_numpy(jy).to(device))
        syn_np, syn_texts = synth.render_batch(n_syn, rng)
        x_syn = torch.from_numpy(syn_np).to(device)
        x_nsyn = torch.from_numpy(synth.render_negative_batch(n_neg_syn, rng)).to(device)

        # Order: [real_upright (28), syn_upright (10), real_rotated (8), real_neg (16), syn_neg (10)]
        x = torch.cat([x_real[:n_real], x_syn, x_real[n_real:], x_nsyn], dim=0)
        x = augment_photometric(x)

        ctc_lp, code_logit, up_logit = reader(x)
        n_ctc = n_real + n_syn
        tgt_lists = [encoded[int(i)] for i in b_real] + [encode_text(t) for t in syn_texts]
        tgt_flat = torch.tensor([tok for t in tgt_lists for tok in t], dtype=torch.long, device=device)
        tgt_lens = torch.tensor([len(t) for t in tgt_lists], dtype=torch.long, device=device)
        in_lens = torch.full((n_ctc,), ctc_lp.shape[0], dtype=torch.long, device=device)
        loss_ctc = F.ctc_loss(ctc_lp[:, :n_ctc, :], tgt_flat, in_lens, tgt_lens, blank=BLANK_IDX, zero_infinity=True)

        B = x.shape[0]
        y_code = torch.zeros(B, dtype=torch.float32, device=device)
        y_code[: n_ctc + n_rot] = 1.0
        y_up = torch.zeros(B, dtype=torch.float32, device=device)
        y_up[:n_ctc] = 1.0
        # Train `is_code` and `is_upright` on ALL items (both real and synthetic positives + negatives)
        # so the network learns genuine code vs block-number/street-name discrimination with zero domain shortcut.
        loss_code = F.binary_cross_entropy_with_logits(code_logit, y_code)
        loss_up = F.binary_cross_entropy_with_logits(up_logit, y_up)

        loss = loss_ctc + 0.75 * loss_code + 0.6 * loss_up
        opt_r.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 2.0)
        opt_r.step()
        sched_r.step()
        lv = float(loss_ctc.item())
        ema_ctc = lv if step == 0 else (0.95 * ema_ctc + 0.05 * lv)

    # ------------------------------------------------------------------
    # 2. Train 360-deg + mirror-equivariant ArrowNet strictly on human arrows
    #    Use realistic negative-heavy batches (32 general neg + 8 height neg + 8 pos) with
    #    true-prior pos_weight=0.40 (~7.4% effective prior) so ArrowNet does not hallucinate
    #    leader arrows on rotated height codes, slashes, or street/block lines!
    # ------------------------------------------------------------------
    pool_lneg = np.flatnonzero(is_train & (has_leader == 0))
    pool_lneg_h = np.flatnonzero(is_train & (has_leader == 0) & is_height)
    pool_lpos = np.flatnonzero(is_train & (has_leader == 1))
    pool_lvec = np.flatnonzero(is_train & has_vec)

    arrow = ArrowNet().to(device)
    if existing_arrow_state is not None:
        arrow.load_state_dict(existing_arrow_state)
    else:
        opt_a = torch.optim.AdamW(arrow.parameters(), lr=1.4e-3, weight_decay=4e-4)
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=max(arrow_steps, 1), eta_min=3e-5)
        gu, gv = arrow.grid_u.unsqueeze(0), arrow.grid_v.unsqueeze(0)
        pos_w = torch.tensor(0.55, dtype=torch.float32, device=device)

        arrow.train()
        if len(pool_lneg) and len(pool_lpos) and len(pool_lvec):
            for _ in range(arrow_steps):
                n_nh = 8 if len(pool_lneg_h) else 0
                b_parts = [rng.choice(pool_lneg, size=40 - n_nh, replace=True)]
                if n_nh:
                    b_parts.append(rng.choice(pool_lneg_h, size=n_nh, replace=True))
                b_parts.append(rng.choice(pool_lvec, size=8, replace=True))
                b_idx = np.concatenate(b_parts)
                B = len(b_idx)
                raw = torch.from_numpy(crops[b_idx].astype(np.float32) * (1.0 / 255.0)).to(device)
                angles = torch.from_numpy(np.deg2rad(rng.uniform(-180.0, 180.0, size=B).astype(np.float32))).to(device)
                scales = torch.from_numpy(rng.uniform(0.84, 1.18, size=B).astype(np.float32)).to(device)
                jx = torch.from_numpy(rng.uniform(-18.0, 18.0, size=B).astype(np.float32)).to(device)
                jy = torch.from_numpy(rng.uniform(-18.0, 18.0, size=B).astype(np.float32)).to(device)
                flips = torch.from_numpy(rng.random(B) < 0.5).to(device)
                b_dx = torch.from_numpy(np.nan_to_num(dx_arr[b_idx], nan=0.0)).to(device)
                b_dy = torch.from_numpy(np.nan_to_num(dy_arr[b_idx], nan=0.0)).to(device)
                x, target_uv = warp_batch(raw, angles, scales, jx, jy, b_dx, b_dy, flip_x=flips)
                x = augment_photometric(x)

                l_log, a_log, a_uv = arrow(x)
                loss_ldr = F.binary_cross_entropy_with_logits(
                    l_log, torch.from_numpy(has_leader[b_idx]).to(device).float(), pos_weight=pos_w
                )
                vec_mask = torch.from_numpy(has_vec[b_idx]).to(device) & (target_uv.abs().amax(dim=-1) < 0.95)
                if vec_mask.any():
                    tu = target_uv[vec_mask, 0].view(-1, 1, 1)
                    tv = target_uv[vec_mask, 1].view(-1, 1, 1)
                    g_tgt = torch.exp(-((gu - tu) ** 2 + (gv - tv) ** 2) / (2.0 * 0.08 ** 2))
                    g_tgt = g_tgt / g_tgt.sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)
                    log_p = F.log_softmax(a_log[vec_mask].flatten(1), dim=1).view(-1, 32, 32)
                    loss_vec = 0.5 * (-(g_tgt * log_p).sum(dim=(1, 2)).mean()) + 4.0 * F.smooth_l1_loss(
                        a_uv[vec_mask], target_uv[vec_mask], beta=0.07
                    )
                else:
                    loss_vec = torch.tensor(0.0, device=device)

                loss = loss_ldr + loss_vec
                opt_a.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(arrow.parameters(), 2.0)
                opt_a.step()
                sched_a.step()

    # ------------------------------------------------------------------
    # 3. Strictly held-out evaluation on quarter `fold_q` (4-way rotation)
    # ------------------------------------------------------------------
    reader.eval()
    arrow.eval()
    val_idx = np.flatnonzero(is_val)
    metrics: dict = {"quarter": qname, "val_samples": int(len(val_idx)), "ctc_loss": round(ema_ctc, 4)}
    if len(val_idx):
        best_text = [""] * len(val_idx)
        best_lp: list[np.ndarray | None] = [None] * len(val_idx)
        best_pcode = np.zeros(len(val_idx), dtype=np.float32)
        p_ldr = np.zeros(len(val_idx), dtype=np.float32)
        pred_uv = np.zeros((len(val_idx), 2), dtype=np.float32)

        with torch.no_grad():
            for s in range(0, len(val_idx), 64):
                sl = val_idx[s : s + 64]
                n = len(sl)
                raw = torch.from_numpy(crops[sl].astype(np.float32) * (1.0 / 255.0)).to(device)
                z, ones = torch.zeros(n, device=device), torch.ones(n, device=device)
                best_sc = np.full(n, -1.0, dtype=np.float32)
                l_acc = np.zeros(n, dtype=np.float32)
                u_acc = np.zeros(n, dtype=np.float32)
                v_acc = np.zeros(n, dtype=np.float32)
                for deg in ORIENTATIONS_DEG:
                    ang = math.radians(deg)
                    ang_t = torch.full((n,), ang, device=device)
                    for sc_val in PYRAMID_SCALES:
                        sc_t = ones if sc_val == 1.0 else torch.full((n,), sc_val, device=device)
                        xs = warp_strip_batch(raw, ang_t, sc_t, z, z)
                        lp, clog, ulog = reader(xs)
                        lp_np = lp.cpu().numpy()
                        pc = torch.sigmoid(clog).cpu().numpy()
                        pu = torch.sigmoid(ulog).cpu().numpy()
                        for k in range(n):
                            txt, conf = decode_ctc_greedy(lp_np[:, k, :])
                            ser_k = series_arr[int(sl[k])]
                            c_can = codes.canon_for_series(txt, ser_k) if txt else ""
                            is_ok_k = bool(c_can and (codes.is_valid_code(c_can, ser_k) or codes._HEIGHT_CODE.fullmatch(c_can)))
                            v_bonus = 1.0 if is_ok_k else 0.55
                            sc = float(pu[k] * (0.4 + 0.6 * conf) * v_bonus) if txt else float(0.05 * pu[k])
                            if sc > best_sc[k]:
                                best_sc[k] = sc
                                best_text[s + k] = txt
                                best_lp[s + k] = lp_np[:, k, :]
                                best_pcode[s + k] = float(pc[k])

                    if deg in (0.0, 90.0, 180.0, 270.0):
                        xa, _ = warp_batch(raw, ang_t, ones, z, z)
                        ll, _, auv = arrow(xa)
                        l_acc += torch.sigmoid(ll).cpu().numpy()
                        uv_np = auv.cpu().numpy()
                        ca, sa = math.cos(-ang), math.sin(-ang)
                        u_acc += uv_np[:, 0] * ca - uv_np[:, 1] * sa
                        v_acc += uv_np[:, 0] * sa + uv_np[:, 1] * ca
                p_ldr[s : s + n] = l_acc / 4.0
                pred_uv[s : s + n, 0] = u_acc / 4.0
                pred_uv[s : s + n, 1] = v_acc / 4.0

        pos_m = is_code[val_idx] == 1
        neg_m = is_code[val_idx] == 0
        if pos_m.any():
            vocab_cache: dict[str, tuple[list[str], list[list[int]]]] = {}
            hits_g, hits_v = [], []
            ed_sum = ch_sum = 0
            by_dom_g: dict[str, list[bool]] = {"height": [], "early": [], "2000": []}
            by_dom_v: dict[str, list[bool]] = {"height": [], "early": [], "2000": []}
            for k in np.flatnonzero(pos_m):
                gi = int(val_idx[k])
                gt = code_arr[gi]
                ser = "2000-digital-height" if is_height[gi] else series_arr[gi]
                pr_g = codes.canon_for_series(best_text[k], ser)
                ok_g = pr_g == gt
                hits_g.append(ok_g)
                ed_sum += _levenshtein(pr_g, gt)
                ch_sum += max(len(gt), 1)
                if ser not in vocab_cache:
                    vc = era_code_vocabulary(ser)
                    vocab_cache[ser] = (vc, [encode_text(c) for c in vc])
                vc, vt = vocab_cache[ser]
                lp_k = best_lp[k]
                if lp_k is not None and vc:
                    cands, toks = list(vc), list(vt)
                    if not is_height[gi] and pr_g and codes.is_valid_code(pr_g, ser) and pr_g not in cands:
                        cands.append(pr_g)
                        toks.append(encode_text(pr_g))
                    scores = ctc_vocab_log_probs(lp_k, toks)
                    pr_v = cands[int(np.argmax(scores))]
                else:
                    pr_v = pr_g
                ok_v = pr_v == gt
                hits_v.append(ok_v)
                dom = "height" if is_height[gi] else ("2000" if ser == paths.SERIES_2000 else "early")
                by_dom_g[dom].append(ok_g)
                by_dom_v[dom].append(ok_v)
            metrics["pos_n"] = int(len(hits_g))
            metrics["pos_keep_acc"] = round(float((best_pcode[pos_m] >= 0.5).mean()), 4)
            metrics["greedy_acc"] = round(float(np.mean(hits_g)), 4)
            metrics["vocab_acc"] = round(float(np.mean(hits_v)), 4)
            metrics["cer"] = round(float(ed_sum / max(ch_sum, 1)), 4)
            metrics["by_domain"] = {
                d: {"n": len(by_dom_g[d]), "greedy": round(float(np.mean(by_dom_g[d])), 4), "vocab": round(float(np.mean(by_dom_v[d])), 4)}
                for d in ("early", "2000", "height") if by_dom_g[d]
            }
        if neg_m.any():
            metrics["neg_n"] = int(neg_m.sum())
            metrics["neg_rej_acc"] = round(float((best_pcode[neg_m] < 0.5).mean()), 4)

        vl_mask = has_leader[val_idx] >= 0
        if vl_mask.any():
            yl = has_leader[val_idx][vl_mask]
            sl_p = p_ldr[vl_mask]
            auc = _auroc(yl, sl_p)
            metrics["leader_n"] = int(vl_mask.sum())
            metrics["leader_pos"] = int((yl == 1).sum())
            metrics["leader_auroc"] = round(auc, 4) if auc is not None else None
            tp = int(((sl_p >= 0.5) & (yl == 1)).sum())
            fp = int(((sl_p >= 0.5) & (yl == 0)).sum())
            fn = int(((sl_p < 0.5) & (yl == 1)).sum())
            metrics["leader_f1"] = round(2.0 * tp / max(2 * tp + fp + fn, 1), 4)
        vhas = has_vec[val_idx]
        if vhas.any():
            errs = np.hypot(
                pred_uv[vhas, 0] * WIDE_HALF_FT - dx_arr[val_idx][vhas],
                pred_uv[vhas, 1] * WIDE_HALF_FT - dy_arr[val_idx][vhas],
            )
            metrics["arrow_med_err_ft"] = round(float(np.median(errs)), 1)

    ckpt = {
        "reader_state": {k: v.cpu() for k, v in reader.state_dict().items()},
        "arrow_state": {k: v.cpu() for k, v in arrow.state_dict().items()},
        "chars": CHARS,
        "vocab_size": VOCAB_SIZE,
        "quarter": qname,
        "metrics": metrics,
    }
    return ckpt, metrics


def train_codenet(
    out_dir: Path | None = None,
    inputs_dir: Path | None = None,
    device: str | None = None,
    pretrain_steps: int = DEFAULT_PRETRAIN_STEPS,
    reader_steps: int = DEFAULT_READER_STEPS,
    arrow_steps: int = DEFAULT_ARROW_STEPS,
    seed: int = DEFAULT_SEED,
    keep_existing_arrow: bool = False,
) -> dict:
    """Pre-train shared synthetic CodeReader base once, then fine-tune all 4 held-out CodeNet folds strictly
    on human labels and write atomically into `paths.CODENET_MODEL_DIR`."""
    dev = torch.device(device or find_device.default_device())
    meta, crops = data_mod.load_or_build_human_dataset(inputs_dir=inputs_dir)
    if meta.empty:
        raise RuntimeError("no human CodeNet labels found under pipeline/inputs/")

    target = Path(out_dir or paths.CODENET_MODEL_DIR)
    existing_arrows: dict[str, dict[str, torch.Tensor]] = {}
    if keep_existing_arrow:
        for q in paths.QUARTERS:
            ck_p = target / f"codenet_{q}.pt"
            if ck_p.is_file():
                existing_arrows[q] = torch.load(ck_p, map_location="cpu", weights_only=False)["arrow_state"]
    part = runs.fresh_folder(target)

    summary: dict[str, dict] = {}
    with gpu.gpu_turn(exclusive=True, device=dev):
        base_state = (
            pretrain_synth_reader(
                dev, steps=pretrain_steps, seed=seed,
                save_path=part / "synth_base.pt",
                cache_path=target / "synth_base.pt" if (target / "synth_base.pt").is_file() else SYNTH_BASE_PATH,
            )
            if pretrain_steps > 0
            else None
        )
        for qi, q in enumerate(paths.QUARTERS):
            ckpt, m = train_fold(
                qi, meta, crops, dev,
                reader_steps=reader_steps, arrow_steps=arrow_steps, seed=seed,
                base_reader_state=base_state,
                existing_arrow_state=existing_arrows.get(q),
            )
            torch.save(ckpt, part / f"codenet_{q}.pt")
            summary[q] = m
            log.info("CodeNet [%s]: %s", q, m)
            print(f"CodeNet [{q}]: {m}", flush=True)

    out_summary = {
        "source": "human_labels_plus_synth_fonts",
        "arch": "ctc_strip_crnn_and_arrownet",
        "chars": CHARS,
        "samples": int(len(meta)),
        "code_pos": int((meta["is_code"] == 1).sum()),
        "code_neg": int((meta["is_code"] == 0).sum()),
        "leader_pos": int((meta["has_leader"] == 1).sum()),
        "leader_neg": int((meta["has_leader"] == 0).sum()),
        "quarters": summary,
    }
    (part / "training.json").write_text(json.dumps(out_summary, indent=1) + "\n")
    runs.replace_folder(part, target)
    return out_summary
