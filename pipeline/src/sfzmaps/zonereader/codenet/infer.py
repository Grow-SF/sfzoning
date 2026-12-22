"""Score a series' `prints.parquet` with strictly held-out quarter `CodeNet`:
  - 4-way orientation character-level CTC `CodeReader` (`480 x 240 ft` ink strip + `is_upright` + era-vocab CTC)
  - 4-way equivariant `ArrowNet` leader-arrow detector and tip-vector predictor

Writes `scores.npz` + `summary.json` atomically into `paths.CODENET_DIR` (`data/zonereader/<series>/codenet/`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sfzmaps import gpu
from sfzmaps.find import device as find_device
from sfzmaps.zonereader import codes, grid, labels, paths, runs
from sfzmaps.zonereader.codenet.data import extract_dual_crop, load_ink_and_transform
from sfzmaps.zonereader.codenet.model import (
    ArrowNet,
    CodeReader,
    RAW_SIZE,
    VOCAB_SIZE,
    WIDE_HALF_FT,
    ctc_vocab_log_probs,
    decode_ctc_greedy,
    encode_text,
    warp_batch,
    warp_strip_batch,
)


def era_code_vocabulary(series: str) -> list[str]:
    """Build the clean canonical list of valid zoning or height codes for `series` (for constrained CTC decoding)."""
    from sfzmaps.districts.rules import load_rules
    from sfzmaps.districts.series import SERIES as SERIES_INFO
    from sfzmaps.zonereader.codes import NAMED_NCDS

    info = SERIES_INFO.get(series)
    if info is not None and info.role == "height":
        from sfzmaps.zonereader import table as table_mod
        heights = [
            "OS", "25-X", "26-X", "26-40-X", "28-X", "30-X", "32-X", "40-X", "45-X", "50-N", "50-X", "55-X",
            "65-A", "65-A-1", "65-B", "65-D", "65-D-2", "65-E", "65-J", "65-N", "65-X", "65-85-N", "75-X",
            "80-A", "80-B", "80-D", "80-E", "80-F", "80-J", "80-K", "80-T", "80-X", "80-120-T", "80-130-E",
            "80-130-F", "80-130-T", "84-E", "84-J", "84-R", "84-X", "85-B", "85-X", "88-X", "90-X", "96-X",
            "100-A", "100-G", "105-A", "105-D", "105-E", "105-F", "105-J", "105-K", "105-R", "105-X", "110-MB",
            "118-K", "120-F", "120-X", "130-B", "130-D", "130-E", "130-F", "130-G", "130-L", "130-V", "140-H",
            "150-R", "150-S", "160-B", "160-D", "160-E", "160-F", "160-H", "160-I", "160-S", "180-S",
            "200-E", "200-I", "200-R", "200-S", "200-400-S", "220-F", "225-S", "240-F", "240-G", "240-S",
            "250-R", "250-S", "275-E", "300-G", "300-H", "300-S", "320-E", "320-I", "330-S", "340-I", "350-S",
            "400-I", "400-S", "450-S", "500-I", "500-S", "550-S", "40-X/50-X", "40-X/65-A", "40-X/65-B",
            "40-X/65-J", "40-X/85-B", "HZ-1A", "HZ-3", "HZ-4A", "HZ-5", "HZ-6",
        ]
        return sorted(set(heights) | set(table_mod.load_height_vocabulary()))

    year = info.year if info is not None else 2000
    vocab: set[str] = set()
    df_rules = load_rules()
    for c in df_rules["code"].dropna().astype(str):
        c = c.strip()
        if not c or c == "Named NCDs":
            continue
        if codes.is_valid_code(c, series):
            vocab.add(codes.canon_for_series(c, series))
    if year >= 1987:
        for n in NAMED_NCDS:
            if codes.is_valid_code(n, series):
                vocab.add(n)
    return sorted(vocab)


def load_models(model_dir: Path, device: torch.device) -> list[tuple[CodeReader, ArrowNet]]:
    models: list[tuple[CodeReader, ArrowNet]] = []
    for q in paths.QUARTERS:
        ck = torch.load(model_dir / f"codenet_{q}.pt", map_location="cpu", weights_only=False)
        vs = int(ck.get("vocab_size", VOCAB_SIZE))
        r = CodeReader(vs).to(device)
        r.load_state_dict(ck["reader_state"])
        r.eval()
        a = ArrowNet().to(device)
        a.load_state_dict(ck["arrow_state"])
        a.eval()
        models.append((r, a))
    return models


OOV_MIN_LL = -6.5     # Bayesian OOV floor on best in-vocab CTC log-likelihood (calibrated on 1,238 held-out human codes)
OOV_MAX_GAP = 4.5     # Bayesian OOV max gap (greedy_ll - best_vocab_ll) before rejecting as non-code text
SHORT_MIN_LL = -2.5   # Stricter OOV floor for 1-char codes (`P`, `S`, `C`) so blank/noisy crops never hallucinate `P`
SHORT_MAX_GAP = 1.8   # Stricter gap for 1-char codes so street names containing `P` (PINE, POLK) are rejected
CTC_SOFTMAX_TEMP = 1.6  # Sequence-level CTC temperature (calibrated for both ~50 zoning & ~170 height vocabularies)


def _score_top_k_codes(
    lp_tv: np.ndarray,
    series: str,
    vocab: list[str],
    vocab_tokens: list[list[int]],
    k: int = 3,
) -> tuple[list[str], list[float], float]:
    """Score valid era vocabulary + open-vocab canonical greedy CTC candidate on one `(T, V)` log-prob matrix.
    Returns `(top_k_codes, top_k_probs, p_in_vocab)` where `p_in_vocab` is the Bayesian probability that the
    strip's CTC alignment actually belongs to the era vocabulary rather than street-name/block-number noise."""
    greedy_raw, _ = decode_ctc_greedy(lp_tv)
    if not greedy_raw:
        return ([""] * k), ([0.0] * k), 0.0
    greedy_can = codes.canon_for_series(greedy_raw, series)

    cands = list(vocab)
    toks = list(vocab_tokens)
    # On height series, constrain strictly to the SF Article 2.5 height/bulk vocabulary so CTC never invents
    # non-existent height-bulk pairs like `500-X`, `300-X`, `400-G`, or `40-S`.
    if not paths.is_height(series) and greedy_can and codes.is_valid_code(greedy_can, series) and greedy_can not in cands:
        t = encode_text(greedy_can)
        if t:
            cands.append(greedy_can)
            toks.append(t)
    if not cands:
        return ([greedy_can] + [""] * (k - 1))[:k], ([0.0] * k), 0.0

    raw_ll = ctc_vocab_log_probs(lp_tv, toks)
    order = np.argsort(raw_ll)[::-1]
    top_str = cands[int(order[0])]
    m = float(raw_ll[order[0]])
    g_ll = float(lp_tv.max(axis=1).sum())
    gap = g_ll - m
    if len(top_str) == 1:
        # A 1-char code (`P`, `S`, `C`) only needs 1 non-blank CTC frame and easily aligns to street-name initials
        # or corner noise; require the greedy decode itself to be concise and closely aligned.
        if len(greedy_raw) > 2 or (greedy_can and greedy_can != top_str):
            return ([top_str] + [""] * (k - 1))[:k], ([0.0] * k), 0.0
        margin = min(m - SHORT_MIN_LL, SHORT_MAX_GAP - gap)
    else:
        margin = min(m - OOV_MIN_LL, OOV_MAX_GAP - gap)
    p_in_vocab = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, margin)))))
    exps = np.exp(np.clip((raw_ll - m) / CTC_SOFTMAX_TEMP, -50.0, 0.0))
    probs = exps / max(exps.sum(), 1e-12)
    out_c, out_p = [], []
    for idx in order[:k]:
        out_c.append(cands[int(idx)])
        out_p.append(float(probs[int(idx)]))
    while len(out_c) < k:
        out_c.append("")
        out_p.append(0.0)
    return out_c, out_p, p_in_vocab


@torch.no_grad()
def predict_crops(
    model_pair: tuple[CodeReader, ArrowNet],
    raw_crops: np.ndarray,
    series: str,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run 4-way CTC CodeReader + 4-way equivariant ArrowNet on `(N, 2, 184, 184)` uint8 crops.
    Returns `(top_code, top_prob, p_not, p_leader, arrow_ft, top3_code, top3_prob)`."""
    reader, arrow = model_pair
    N = len(raw_crops)
    raw_vocab = era_code_vocabulary(series)
    vocab, vocab_tokens = [], []
    for c in raw_vocab:
        t = encode_text(c)
        if t:
            vocab.append(c)
            vocab_tokens.append(t)

    top_code = np.full(N, "", dtype=object)
    top_prob = np.zeros(N, dtype=np.float32)
    top3_code = np.full((N, 3), "", dtype=object)
    top3_prob = np.zeros((N, 3), dtype=np.float32)
    p_not = np.ones(N, dtype=np.float32)
    p_ldr = np.zeros(N, dtype=np.float32)
    uv = np.zeros((N, 2), dtype=np.float32)

    for s in range(0, N, batch_size):
        e = min(N, s + batch_size)
        n = e - s
        raw = torch.from_numpy(raw_crops[s:e].astype(np.float32) * (1.0 / 255.0)).to(device)
        z, ones = torch.zeros(n, device=device), torch.ones(n, device=device)

        best_lp: list[np.ndarray | None] = [None] * n
        best_pc = np.zeros(n, dtype=np.float32)
        best_sc = np.full(n, -1.0, dtype=np.float32)

        l_acc = np.zeros(n, dtype=np.float32)
        u_acc = np.zeros(n, dtype=np.float32)
        v_acc = np.zeros(n, dtype=np.float32)

        # Evaluate 8 orientations (cardinal + +/-45 deg for SOMA/Downtown grid) across a 3-scale pyramid
        # (`1.30x` = 370 ft tight, `1.0x` = 480 ft med, `0.68x` = 705 ft wide for giant C-3-R, 450-S, NORTH BEACH NCD)
        # on EVERY series (zoning & height)!
        scales_try = (1.30, 1.0, 0.68)
        for deg in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0):
            ang = math.radians(deg)
            ang_t = torch.full((n,), ang, device=device)
            for sc_val in scales_try:
                sc_t = ones if sc_val == 1.0 else torch.full((n,), sc_val, device=device)
                xs = warp_strip_batch(raw, ang_t, sc_t, z, z)
                lp, clog, ulog = reader(xs)
                lp_np = lp.cpu().numpy()
                pc = torch.sigmoid(clog).cpu().numpy()
                pu = torch.sigmoid(ulog).cpu().numpy()
                for k in range(n):
                    # Exact branch-and-bound: `sc` is bounded above by `pu[k]`, so skip CTC decode when unreachable
                    if float(pu[k]) <= float(best_sc[k]):
                        continue
                    txt, gconf = decode_ctc_greedy(lp_np[:, k, :])
                    c_can = codes.canon_for_series(txt, series) if txt else ""
                    v_bonus = 1.0 if (c_can and codes.is_valid_code(c_can, series)) else 0.50
                    sc = float(pu[k] * (0.4 + 0.6 * gconf) * v_bonus) if txt else float(0.05 * pu[k])
                    if sc > best_sc[k]:
                        best_sc[k] = sc
                        best_pc[k] = float(pc[k])
                        best_lp[k] = lp_np[:, k, :]

            if deg in (0.0, 90.0, 180.0, 270.0):
                xa, _ = warp_batch(raw, ang_t, ones, z, z)
                ll, _, auv = arrow(xa)
                l_acc += torch.sigmoid(ll).cpu().numpy()
                uv_np = auv.cpu().numpy()
                ca, sa = math.cos(-ang), math.sin(-ang)
                u_acc += uv_np[:, 0] * ca - uv_np[:, 1] * sa
                v_acc += uv_np[:, 0] * sa + uv_np[:, 1] * ca

        for k in range(n):
            lp_k = best_lp[k]
            if lp_k is not None:
                cs, ps, p_inv = _score_top_k_codes(lp_k, series, vocab, vocab_tokens, k=3)
                p_valid = float(best_pc[k] * p_inv)
                top_code[s + k] = cs[0]
                top_prob[s + k] = float(p_valid * ps[0])
                for r_i in range(3):
                    top3_code[s + k, r_i] = cs[r_i]
                    top3_prob[s + k, r_i] = float(p_valid * ps[r_i])
                p_not[s + k] = float(1.0 - p_valid)

        p_ldr[s:e] = l_acc / 4.0
        uv[s:e, 0] = u_acc / 4.0
        uv[s:e, 1] = v_acc / 4.0

    return top_code.astype(str), top_prob, p_not, p_ldr, uv * WIDE_HALF_FT, top3_code.astype(str), top3_prob


def deduplicate_scores(
    xy: np.ndarray,
    top_code: np.ndarray,
    top_prob: np.ndarray,
    p_not: np.ndarray,
    p_leader: np.ndarray | None = None,
    same_code_ft: float = 130.0,
    tail_ft: float = 75.0,
    cutoff: float = labels.NON_CODE_CUTOFF,
) -> np.ndarray:
    """Suppress duplicate PrintNet hits on wide multi-part codes (`400-S`, `300-S`, `40-X/85-B`) strictly
    within the same holdout quarter without suppressing leader-arrow prints:
      - Lower-confidence duplicate reading the exact same `top_code` within `same_code_ft`
      - Low-confidence tail hit (`top_prob < 0.35`) within `tail_ft` of a strong read (`top_prob >= 0.55`)
    Returns an updated copy of `p_not` with suppressed duplicates set to `1.0`."""
    out = p_not.astype(np.float32).copy()
    if len(out) <= 1:
        return out
    q_arr = grid.quarter_of(np.asarray(xy, dtype=np.float64))
    ldr = np.zeros(len(out), dtype=np.float32) if p_leader is None else np.asarray(p_leader, dtype=np.float32)
    order = np.argsort(-top_prob)
    kept_by_q: dict[int, list[int]] = {q: [] for q in range(4)}
    for i in order:
        ii = int(i)
        if out[ii] >= cutoff:
            continue
        qi = int(q_arr[ii])
        # Never suppress a print with an active leader arrow pointing into another district
        if float(ldr[ii]) >= labels.LEADER_PROB_MIN:
            kept_by_q[qi].append(ii)
            continue
        xi, yi = float(xy[ii, 0]), float(xy[ii, 1])
        ci, pi = str(top_code[ii]), float(top_prob[ii])
        dup = False
        for j in kept_by_q[qi]:
            d = math.hypot(xi - float(xy[j, 0]), yi - float(xy[j, 1]))
            if (ci == str(top_code[j]) and d < same_code_ft and float(ldr[j]) < labels.LEADER_PROB_MIN) or (
                d < tail_ft and pi < labels.MIN_TOP_PROB and float(top_prob[j]) >= 0.65
            ):
                dup = True
                break
        if dup:
            out[ii] = 1.0
        else:
            kept_by_q[qi].append(ii)
    return out


def score_series(
    series: str | None = None,
    model_dir: Path | None = None,
    out_dir: Path | None = None,
    device: str | None = None,
) -> dict:
    """Score every row of `prints.parquet` for `series` with held-out quarter CodeNet and write `scores.npz` +
    `summary.json` atomically into `paths.CODENET_DIR`."""
    s = series or paths.SERIES
    mdir = Path(model_dir or paths.CODENET_MODEL_DIR)
    target = Path(out_dir or (paths.zonereader_dir(s) / "codenet"))
    pf = paths.zonereader_dir(s) / "prints" / "prints.parquet"
    if not pf.is_file():
        raise FileNotFoundError(f"missing {pf}: run `sfzmaps zonereader --series {s} prints` first")
    prints = pd.read_parquet(pf).reset_index(drop=True)

    dev = torch.device(device or find_device.default_device())
    N = len(prints)
    crops = np.zeros((N, 2, RAW_SIZE, RAW_SIZE), dtype=np.uint8)
    for sheet, sdf in prints.groupby("sheet"):
        ink_u8, _, tr = load_ink_and_transform(s, str(sheet))
        for idx, r in sdf.iterrows():
            crops[int(idx)] = extract_dual_crop(ink_u8, tr, float(r["x"]), float(r["y"]), size=RAW_SIZE)

    top_code = np.full(N, "", dtype=object)
    top_prob = np.zeros(N, dtype=np.float32)
    top3_code = np.full((N, 3), "", dtype=object)
    top3_prob = np.zeros((N, 3), dtype=np.float32)
    p_not = np.ones(N, dtype=np.float32)
    p_ldr = np.zeros(N, dtype=np.float32)
    arrow_ft = np.zeros((N, 2), dtype=np.float32)

    with gpu.gpu_turn(exclusive=True, device=dev):
        models = load_models(mdir, dev)
        q_arr = grid.quarter_of(prints[["x", "y"]].to_numpy(dtype=np.float64)) if N else np.empty(0, dtype=np.int8)
        for qi in range(4):
            idx = np.flatnonzero(q_arr == qi)
            if len(idx):
                tc, tp, pn, pl, aft, t3c, t3p = predict_crops(models[qi], crops[idx], s, dev)
                top_code[idx], top_prob[idx], p_not[idx], p_ldr[idx], arrow_ft[idx] = tc, tp, pn, pl, aft
                top3_code[idx], top3_prob[idx] = t3c, t3p

    if N > 1:
        p_not = deduplicate_scores(prints[["x", "y"]].to_numpy(dtype=np.float64), top_code, top_prob, p_not, p_leader=p_ldr)

    part = runs.fresh_folder(target)
    np.savez_compressed(
        part / "scores.npz",
        top_code=top_code.astype(str),
        top_prob=top_prob.astype(np.float32),
        top3_code=top3_code.astype(str),
        top3_prob=top3_prob.astype(np.float32),
        p_not=p_not.astype(np.float32),
        p_leader=p_ldr.astype(np.float32),
        arrow_ft=arrow_ft.astype(np.float32),
    )
    summary = {
        "series": s,
        "prints": int(N),
        "era_vocab": len(era_code_vocabulary(s)),
        "flagged_leaders": int((p_ldr >= labels.LEADER_PROB_MIN).sum()),
        "flagged_non_codes": int((p_not >= labels.NON_CODE_CUTOFF).sum()),
    }
    (part / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    runs.replace_folder(part, target)
    return summary
