"""Era vocabularies, compiled Trie for exact batched Seq2Seq beam decoding, bounded `seq_llr <= 0`,
physical OBB deduplication, and unified `ZoneSpotter` scoring entry point (`score_series`)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from sfzmaps.zonereader import codes, labels, paths
from sfzmaps.zonereader.codenet.model import (
    ATTN_EOS,
    ATTN_VOCAB_SIZE,
    MAX_DEC_STEPS,
    encode_text,
)


def era_code_vocabulary(series: str, *, is_height: bool | None = None) -> list[str]:
    """Build the clean canonical list of valid zoning or height codes for `series` (for constrained Trie decoding).

    Pass `is_height=True` when evaluating height codes extracted from combined 1972/1975/1980 zoning+height maps."""
    from sfzmaps.districts.rules import load_rules
    from sfzmaps.districts.series import SERIES as SERIES_INFO
    from sfzmaps.zonereader.codes import NAMED_NCDS

    info = SERIES_INFO.get(series)
    use_height = bool(is_height) if is_height is not None else (info is not None and info.role == "height")
    if use_height:
        from sfzmaps.zonereader import table as table_mod
        # Complete SF Article 2.5 height/bulk vocabulary across all eras (1968..2000), including historic
        # bulk letters (`160-A/G`, `200-D/F`, `240-D`, `360-I`, `450-I`, etc.) and `HZ-*` redevelopment codes
        # (which still appear on 2000-digital-height-p08 Hunter's Point Shipyard!).
        heights = [
            "OS", "HZ-1A", "HZ-3", "HZ-4A", "HZ-5", "HZ-6",
            "20-X", "25-X", "26-X", "26-40-X", "28-X", "30-X", "32-X", "35-X", "40-I", "40-X", "45-X",
            "50-N", "50-X", "55-X",
            "65-A", "65-A-1", "65-B", "65-D", "65-D-1", "65-D-2", "65-E", "65-J", "65-N", "65-X", "65-85-N", "75-X",
            "80-A", "80-B", "80-D", "80-E", "80-F", "80-J", "80-K", "80-T", "80-X", "80-120-T", "80-130-E",
            "80-130-F", "80-130-T", "84-E", "84-J", "84-R", "84-X", "84-X-1", "84-X-2", "85-B", "85-X", "88-X",
            "90-X", "96-X",
            "100-A", "100-G", "105-A", "105-D", "105-E", "105-F", "105-J", "105-K", "105-R", "105-X", "110-MB",
            "118-K", "120-F", "120-X", "128-K",
            "130-B", "130-D", "130-E", "130-F", "130-G", "130-L", "130-V",
            "140-H", "140-X", "150-R", "150-S",
            "160-A", "160-B", "160-D", "160-E", "160-F", "160-G", "160-H", "160-I", "160-M", "160-S", "165-I", "180-S",
            "200-D", "200-E", "200-F", "200-I", "200-R", "200-S", "200-400-S",
            "220-F", "225-I", "225-S", "230-G", "240-D", "240-F", "240-G", "240-H", "240-S",
            "250-R", "250-S", "275-E", "300-G", "300-H", "300-S", "320-E", "320-I", "330-S", "340-I", "350-S", "360-I",
            "400-I", "400-S", "450-I", "450-S", "500-I", "500-S", "550-S",
            "40-X/50-X", "40-X/65-A", "40-X/65-B", "40-X/65-J", "40-X/85-B",
        ]
        return sorted(set(heights) | set(table_mod.load_height_vocabulary()))

    year = info.year if info is not None else 2000
    vocab: set[str] = set()
    df_rules = load_rules()
    # Exclude standalone bulk-letter suffixes (`Bulk district X`, `Bulk district S`) from zoning use-district vocab!
    is_bulk = df_rules["name"].fillna("").astype(str).str.startswith("Bulk district")
    for raw_c in df_rules.loc[~is_bulk, "code"].dropna().astype(str):
        for part in (raw_c.split("/") if " / " in raw_c else (raw_c,)):
            c = part.strip()
            if not c or c == "Named NCDs":
                continue
            if codes.is_valid_code(c, series):
                vocab.add(codes.canon_for_series(c, series))
    if year >= 1987:
        for n in NAMED_NCDS:
            if codes.is_valid_code(n, series):
                vocab.add(n)
    return sorted(vocab)


def build_era_vocab_spellings(series: str, *, is_height: bool | None = None) -> tuple[list[str], np.ndarray, list[list[int]]]:
    """Return `(canon_codes, spelling_canon_idx, spelling_tokens)` for exact `logsumexp`-marginalized decoding
    over every canonical code in `series` plus valid printed NCD aliases (`<name> NCD`, `WEST PORTAL NCD`, etc.)."""
    raw_vocab = era_code_vocabulary(series, is_height=is_height)
    canon_codes: list[str] = []
    c2i: dict[str, int] = {}
    sp_idx: list[int] = []
    sp_toks: list[list[int]] = []
    seen_printed: dict[str, int] = {}

    for c in raw_vocab:
        t = encode_text(c)
        if not t or len(t) >= MAX_DEC_STEPS:
            continue
        ci = len(canon_codes)
        canon_codes.append(c)
        c2i[c] = ci
        sp_idx.append(ci)
        sp_toks.append(t)
        seen_printed[c] = ci

    use_height = bool(is_height) if is_height is not None else paths.is_height(series)
    if not use_height:
        extra_forms: list[tuple[str, str]] = []
        for nm in codes.NAMED_NCDS:
            if nm in c2i:
                extra_forms.append((nm, f"{nm} NCD"))
                if "-" in nm:
                    sp_nm = nm.replace("-", " ")
                    extra_forms.append((nm, sp_nm))
                    extra_forms.append((nm, f"{sp_nm} NCD"))
        for alias_k, alias_v in codes.ALIAS.items():
            if alias_v in codes.NAMED_NCDS and alias_v in c2i:
                extra_forms.append((alias_v, alias_k))
                extra_forms.append((alias_v, f"{alias_k} NCD"))
                if "-" in alias_k:
                    sp_k = alias_k.replace("-", " ")
                    extra_forms.append((alias_v, sp_k))
                    extra_forms.append((alias_v, f"{sp_k} NCD"))
        # Stacked 2-line printed spelling variants (verified on audited SF zoning maps: `CR / NC` -> `CR NC`,
        # and abbreviated `NOE VALLEY NCD` -> `24TH-NOE VALLEY` without mutating `codes.ALIAS` for 1990 publish)
        if "CRNC" in c2i:
            extra_forms.append(("CRNC", "CR NC"))
            extra_forms.append(("CRNC", "CR-NC"))
        if "24TH-NOE VALLEY" in c2i:
            extra_forms.append(("24TH-NOE VALLEY", "NOE VALLEY"))
            extra_forms.append(("24TH-NOE VALLEY", "NOE VALLEY NCD"))
        for canon_nm, printed_form in extra_forms:
            ci = c2i[canon_nm]
            if printed_form in seen_printed:
                assert seen_printed[printed_form] == ci, (
                    f"EraTrie printed-form collision for {printed_form!r}: "
                    f"{canon_codes[seen_printed[printed_form]]!r} vs {canon_nm!r}"
                )
                continue
            t = encode_text(printed_form)
            if t and len(t) < MAX_DEC_STEPS:
                seen_printed[printed_form] = ci
                sp_idx.append(ci)
                sp_toks.append(t)

    return canon_codes, np.asarray(sp_idx, dtype=np.int64), sp_toks


@dataclass(frozen=True)
class EraTrie:
    """Compiled flat transition table for fast vectorized Trie-constrained Seq2Seq beam search.

    - `transitions`: `(num_nodes, ATTN_VOCAB_SIZE)` int32 where:
        `-1`         = invalid transition
        `>= 0`       = next active Trie node ID
        `<= -2`      = completed valid spelling (`spelling_idx = -(val + 2)`, only on `ATTN_EOS`!)
    - `valid_toks`: per-node tuple of valid next token IDs for O(degree) CPU expansion."""
    canon_codes: list[str]
    canon_to_idx: dict[str, int]
    spelling_canon_idx: np.ndarray
    spelling_tokens: list[list[int]]
    canon_to_spellings: dict[int, list[int]]
    transitions: np.ndarray
    valid_toks: list[tuple[int, ...]]
    max_len: int


def build_era_trie(series: str, *, is_height: bool | None = None) -> EraTrie:
    """Compile the era vocabulary (including all NCD printed aliases) into an `EraTrie`."""
    canon_codes, sp_idx, sp_toks = build_era_vocab_spellings(series, is_height=is_height)
    transitions: list[list[int]] = [[-1] * ATTN_VOCAB_SIZE]
    c2sp: dict[int, list[int]] = {}
    max_len = 1
    for si, (ci, toks) in enumerate(zip(sp_idx, sp_toks)):
        c2sp.setdefault(int(ci), []).append(si)
        max_len = max(max_len, len(toks) + 1)
        node = 0
        for tok in toks:
            nxt = transitions[node][tok]
            if nxt == -1:
                nxt = len(transitions)
                transitions.append([-1] * ATTN_VOCAB_SIZE)
                transitions[node][tok] = nxt
            node = nxt
        # Encode exact spelling index on EOS so finished spellings never lose identity!
        transitions[node][ATTN_EOS] = -2 - si

    trans_np = np.asarray(transitions, dtype=np.int32)
    valid_toks = [tuple(int(t) for t in np.flatnonzero(row != -1)) for row in trans_np]
    return EraTrie(
        canon_codes=canon_codes,
        canon_to_idx={c: i for i, c in enumerate(canon_codes)},
        spelling_canon_idx=sp_idx,
        spelling_tokens=sp_toks,
        canon_to_spellings=c2sp,
        transitions=trans_np,
        valid_toks=valid_toks,
        max_len=min(max_len, MAX_DEC_STEPS),
    )


def marginalize_and_score_beam(
    trie_finished: list[tuple[float, tuple[int, ...], int]],
    free_finished: list[tuple[float, tuple[int, ...]]],
    trie: EraTrie,
    tau_seq: float = 1.0,
    k: int = 3,
) -> tuple[list[str], list[float], float, float, dict[int, float]]:
    """Compute exact canonical code posterior, bounded `seq_llr <= 0`, & alias-invariant `ll_tok <= 0`:
      - `trie_finished`: list of `(log_prob, tok_tuple, spelling_idx)`
      - `free_finished`: list of `(log_prob, tok_tuple)` (including `()` for empty `[EOS]`!)

    1. Marginalizes duplicate printed spellings (`NORTH BEACH`, `NORTH BEACH NCD`, aliases) into
       canonical codes via exact `logaddexp`.
    2. Computes exact bounded `seq_llr = ll_V - ll_all <= 0` (relative in-vocab vs OOV preference).
    3. Computes alias-invariant, Laplace-smoothed per-token log-likelihood `ll_tok = canon_ll[top] / (len_top + 2)`
       (`in [-10.0, 0.0]`) so low-likelihood garbage blobs / dashed lines are rejected even when free beam is also poor!
    Returns `(top_k_codes, top_k_probs, seq_llr, ll_tok, canon_ll_dict)`."""
    if not trie_finished:
        return [""] * k, [0.0] * k, -30.0, -10.0, {}

    # 1. Deduplicate Trie spellings by token sequence (keeping max `lp` + matching `si`) & marginalize into canonical codes
    union_map: dict[tuple[int, ...], float] = {}
    trie_map: dict[tuple[int, ...], tuple[float, int]] = {}
    canon_ll: dict[int, float] = {}
    canon_best_sp: dict[int, tuple[float, int]] = {}
    for lp, tseq, si in trie_finished:
        if not math.isfinite(lp):
            continue
        prev = trie_map.get(tseq)
        if prev is None or lp > prev[0]:
            trie_map[tseq] = (lp, si)
        prev_u = union_map.get(tseq)
        if prev_u is None or lp > prev_u:
            union_map[tseq] = lp

    # Aggregate deduplicated max-`lp` Trie sequences into canonical log-likelihoods
    for tseq, (lp, si) in trie_map.items():
        ci = int(trie.spelling_canon_idx[si])
        cur = canon_ll.get(ci)
        canon_ll[ci] = lp if cur is None else float(np.logaddexp(cur, lp))
        prev_b = canon_best_sp.get(ci)
        if prev_b is None or lp > prev_b[0]:
            canon_best_sp[ci] = (lp, len(tseq))

    for lp, tseq in free_finished:
        if not math.isfinite(lp):
            continue
        prev_u = union_map.get(tseq)
        if prev_u is None or lp > prev_u:
            union_map[tseq] = lp

    if not canon_ll:
        return [""] * k, [0.0] * k, -30.0, -10.0, {}

    def _lse(vals: list[float]) -> float:
        m = max(vals)
        return float(m + math.log(max(sum(math.exp(max(-60.0, v - m)) for v in vals), 1e-12)))

    ll_v = _lse([v[0] for v in trie_map.values()])
    ll_all = _lse(list(union_map.values()))
    seq_llr = float(np.clip(ll_v - ll_all, -30.0, 0.0))

    tau = max(float(tau_seq), 1e-3)
    items = sorted(canon_ll.items(), key=lambda kv: -kv[1])
    top_ci, top_ll = items[0]
    top_len = canon_best_sp[top_ci][1] if top_ci in canon_best_sp else 1
    ll_tok = float(np.clip(top_ll / float(max(top_len + 2, 2)), -10.0, 0.0))

    scaled = np.array([v / tau for _, v in items], dtype=np.float64)
    scaled -= scaled.max()
    exps = np.exp(np.clip(scaled, -60.0, 0.0))
    probs = exps / max(float(exps.sum()), 1e-12)

    out_c = [trie.canon_codes[ci] for ci, _ in items[:k]]
    out_p = [float(p) for p in probs[:k]]
    while len(out_c) < k:
        out_c.append("")
        out_p.append(0.0)
    return out_c, out_p, seq_llr, ll_tok, canon_ll


def deduplicate_scores(
    xy: np.ndarray,
    top_code: np.ndarray,
    top_prob: np.ndarray,
    p_not: np.ndarray,
    p_leader: np.ndarray | None = None,
    cutoff: float = labels.NON_CODE_CUTOFF,
    box_w_ft: np.ndarray | None = None,
    box_h_ft: np.ndarray | None = None,
    box_angle_deg: np.ndarray | None = None,
    sheets: np.ndarray | None = None,
) -> np.ndarray:
    """Clean physical cross-sheet seam & duplicate-core NMS — ZERO distance heuristics (`same_code_ft`, `tail_ft`,
    `pad_scale`), ZERO suppression of closely spaced real neighbors!

    Suppresses weaker box `i` against stronger kept box `j` (sorted by `P_cal(code | x)` descending) ONLY when:
      1. Cross-sheet seam overlap (`sheets[i] != sheets[j]` and `iou >= 0.10` or center inside box), OR
      2. Same-sheet duplicate core (`iomin >= 0.35`, or center inside box with `iomin >= 0.20`), OR
      3. Unboxed fallback (`box` unavailable): duplicate within `40 ft` reading the same code.
    Returns an updated copy of `p_not` with suppressed duplicates set to `1.0`."""
    from sfzmaps.zonereader.codenet.spotter import obb_overlap, point_in_obb

    del p_leader
    out = p_not.astype(np.float32).copy()
    if len(out) <= 1:
        return out
    has_b = box_w_ft is not None and box_h_ft is not None and box_angle_deg is not None
    sh_arr = np.asarray(sheets, dtype=str) if sheets is not None else None
    p_code = 1.0 - out.astype(np.float64)
    order = np.lexsort((-top_prob.astype(np.float64), -p_code))

    kept: list[int] = []
    for i in order:
        ii = int(i)
        if out[ii] >= cutoff:
            continue
        xi, yi = float(xy[ii, 0]), float(xy[ii, 1])
        ci = str(top_code[ii])
        shi = str(sh_arr[ii]) if sh_arr is not None else ""
        bwi = float(box_w_ft[ii]) if has_b else float("nan")
        bhi = float(box_h_ft[ii]) if has_b else float("nan")
        bai = float(box_angle_deg[ii]) if has_b else float("nan")
        i_has_b = has_b and np.isfinite(bwi) and np.isfinite(bhi) and np.isfinite(bai) and bwi > 0.0 and bhi > 0.0

        dup = False
        for j in kept:
            xj, yj = float(xy[j, 0]), float(xy[j, 1])
            cross_sheet = (sh_arr is not None) and (shi != str(sh_arr[j]))
            if has_b:
                bwj, bhj, baj = float(box_w_ft[j]), float(box_h_ft[j]), float(box_angle_deg[j])
                j_has_b = np.isfinite(bwj) and np.isfinite(bhj) and np.isfinite(baj) and bwj > 0.0 and bhj > 0.0
                if i_has_b and j_has_b:
                    if math.hypot(xi - xj, yi - yj) > 0.55 * (math.hypot(bwi, bhi) + math.hypot(bwj, bhj)):
                        continue
                    iou, iomin = obb_overlap(xj, yj, bwj, bhj, baj, xi, yi, bwi, bhi, bai)
                    ctr_in = point_in_obb(xi, yi, xj, yj, bwj, bhj, baj) or point_in_obb(xj, yj, xi, yi, bwi, bhi, bai)
                    if cross_sheet and (iou >= 0.10 or ctr_in):
                        dup = True
                        break
                    same_c = ci == str(top_code[j])
                    if same_c:
                        if iomin >= 0.35 or (ctr_in and iomin >= 0.20):
                            dup = True
                            break
                    else:
                        # Distinct codes adjacent on the same sheet (`C-2` beside `RC-4`) require heavy overlap!
                        if iomin >= 0.55 or iou >= 0.35 or (ctr_in and iomin >= 0.40):
                            dup = True
                            break
                    continue
            d = math.hypot(xi - xj, yi - yj)
            if (cross_sheet and d < 40.0) or (ci == str(top_code[j]) and d < 40.0):
                dup = True
                break

        if dup:
            out[ii] = 1.0
        else:
            kept.append(ii)
    return out


def score_series(
    series: str | None = None,
    model_dir: Path | None = None,
    device: str | None = None,
) -> dict:
    """Detect and read every printed zoning/height code for `series` in ONE unified `ZoneSpotter` (+ `ArrowNet`)
    pass, writing both `prints/prints.parquet` and `codenet/scores.npz` atomically."""
    from sfzmaps.zonereader.codenet import spotter

    return spotter.spot_series(series=series, model_dir=model_dir, device=device)
