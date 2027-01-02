"""Breakage-detecting tests for `CodeBoxNet`, `CodeRecognizer`, `EraTrie`, calibration, `GlyphBank`, `prints`, and `labels`."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from sfzmaps import config
from sfzmaps.transform import GCP, SheetTransform
from sfzmaps.zonereader import codes, grid, labels, lots as lots_mod, paths, prints
from sfzmaps.zonereader.codenet import (
    arrow,
    calibration,
    data as data_mod,
    glyphbank,
    infer,
    inknet,
    model,
    spotter,
    spotter_model,
    spotter_train,
    synth,
)


def test_seq2seq_encode_decode_and_era_trie_aliases_and_stacked_examples():
    code = "RH-1(D)"
    toks = model.encode_text(code)
    assert len(toks) == len(code) and all(1 <= t < model.ATTN_BOS < model.ATTN_EOS < model.ATTN_VOCAB_SIZE for t in toks)
    assert model.decode_tokens([model.ATTN_BOS, *toks, model.ATTN_EOS, 1, 2]) == code
    assert model.decode_tokens([model.ATTN_BOS, model.ATTN_EOS]) == ""

    h_vocab = infer.era_code_vocabulary("2000-digital-height")
    for expected_h in ("25-X", "26-X", "105-K", "118-K", "128-K", "200-400-S", "HZ-3", "140-X", "160-A", "200-D", "40-I", "450-I"):
        assert expected_h in h_vocab, expected_h
    h_1972 = infer.era_code_vocabulary("1972", is_height=True)
    assert "40-X" in h_1972 and "RH-1" not in h_1972

    z_trie = infer.build_era_trie("2000-digital-zoning")
    for expected in ("RH-1", "CCB", "CRNC", "CVR", "RED", "SPD", "RSD", "HAYES-GOUGH", "NORTH BEACH", "24TH-NOE VALLEY"):
        assert expected in z_trie.canon_codes
    assert "S" not in z_trie.canon_codes and "X" not in z_trie.canon_codes

    def _lookup(trie: infer.EraTrie, text: str) -> tuple[int, int]:
        node = 0
        for tok in model.encode_text(text):
            node = int(trie.transitions[node, tok])
            assert node >= 0, f"missing prefix for {text}"
        end = int(trie.transitions[node, model.ATTN_EOS])
        assert end <= -2, f"not terminal in trie: {text}"
        si = -2 - end
        return si, int(trie.spelling_canon_idx[si])

    _lookup(z_trie, "P")
    _lookup(z_trie, "RH-1")
    _lookup(z_trie, "RH-1(D)")
    _, ci_nv1 = _lookup(z_trie, "24TH-NOE VALLEY")
    _, ci_nv2 = _lookup(z_trie, "NOE VALLEY NCD")
    assert ci_nv1 == ci_nv2
    _, ci_24m = _lookup(z_trie, "24TH-MISSION NCD")
    assert z_trie.canon_codes[ci_24m] == "24TH MISSION"

    # Every stacked synthetic example must be reachable in the zoning or height Trie
    h_trie = infer.build_era_trie("2000-digital-height")
    for parts in synth._STACKED_EXAMPLES:
        joined = ""
        for idx_p, p_s in enumerate(parts):
            if idx_p == 0:
                joined = p_s
            elif joined.endswith("-") or joined.endswith("/") or p_s.startswith("-"):
                joined += p_s
            else:
                joined += " " + p_s
        ok = False
        for tr_c in (z_trie, h_trie):
            nd = 0
            for tk in model.encode_text(joined):
                nd = int(tr_c.transitions[nd, tk])
                if nd < 0:
                    break
            if nd >= 0 and int(tr_c.transitions[nd, model.ATTN_EOS]) <= -2:
                ok = True
                break
        assert ok, f"Stacked example {joined!r} missing from EraTrie"

    assert codes.canon_for_series("24TH-NOE NCD", "2000-digital-zoning") == "24TH-NOE VALLEY"
    assert codes.is_valid_code("128-K", "2000-digital-height")


def test_marginalize_trie_beam_logsumexp_and_edge_cases():
    z_trie = infer.build_era_trie("2000-digital-zoning")

    def _si(text: str) -> tuple[tuple[int, ...], int]:
        toks = tuple(model.encode_text(text))
        node = 0
        for tok in toks:
            node = int(z_trie.transitions[node, tok])
        return toks, -2 - int(z_trie.transitions[node, model.ATTN_EOS])

    tok_rh1, si_rh1 = _si("RH-1")
    tok_nv1, si_nv1 = _si("24TH-NOE VALLEY")
    tok_nv2, si_nv2 = _si("NOE VALLEY NCD")
    ci_nv = int(z_trie.spelling_canon_idx[si_nv1])

    cs, ps, ll_tok, seq_llr, c_ll = infer.marginalize_trie_beam(
        [(-1.0, tok_nv1, si_nv1), (-1.0, tok_nv2, si_nv2), (-4.0, tok_rh1, si_rh1)],
        z_trie, tau_seq=1.0, k=3, free_ll=-0.1,
    )
    assert abs(c_ll[ci_nv] - (-1.0 + math.log(2.0))) < 1e-4
    assert cs[0] == "24TH-NOE VALLEY" and ps[0] > 0.90
    assert -10.0 <= ll_tok <= 0.0 and -20.0 <= seq_llr <= 0.0

    # Empty beam, free_ll=None, and -20.0 LLR floor
    cs_e, ps_e, llt_e, llr_e, cll_e = infer.marginalize_trie_beam([], z_trie, k=3, free_ll=-1.0)
    assert cs_e == ["", "", ""] and ps_e == [0.0, 0.0, 0.0] and llt_e == -10.0 and llr_e == -20.0 and cll_e == {}
    tok_p, si_p = _si("P")
    _, _, _, llr_none, _ = infer.marginalize_trie_beam([(-2.0, tok_p, si_p)], z_trie, free_ll=None)
    _, _, _, llr_clamp, _ = infer.marginalize_trie_beam([(-30.0, tok_p, si_p)], z_trie, free_ll=-0.1)
    assert llr_none == 0.0 and llr_clamp == -20.0


def test_decoupled_models_groupnorm_gradients_and_roi_rotate_crops():
    torch.manual_seed(0)
    # 1. `roi_rotate_crops` propagates finite non-zero gradients into box geometry
    x_pair = torch.rand(2, spotter_model.SPOTTER_IN_CH, 96, 96)
    cx = torch.tensor([48.0, 40.0], requires_grad=True)
    cy = torch.tensor([48.0, 52.0], requires_grad=True)
    w_ft = torch.tensor([180.0, 240.0], requires_grad=True)
    h_ft = torch.tensor([70.0, 80.0], requires_grad=True)
    ang = torch.tensor([0.2, -0.5], requires_grad=True)
    rx = spotter_model.roi_rotate_crops(x_pair, torch.tensor([0, 1]), cx, cy, w_ft, h_ft, ang)
    assert rx.shape == (2, spotter_model.ROI_IN_CH, spotter_model.ROI_H, spotter_model.ROI_W)
    rx.pow(2).mean().backward()
    for t in (cx, cy, w_ft, h_ft, ang):
        assert t.grad is not None and torch.isfinite(t.grad).all() and float(t.grad.abs().sum()) > 0.0

    # 2. Zero BatchNorm2d + full gradients across `CodeBoxNet` via `_box_train_loss`
    box_net = spotter_model.CodeBoxNet(width=8).train()
    rec_net = spotter_model.CodeRecognizer(dm=64, nhead=4).train()
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in box_net.modules())
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in rec_net.modules())

    gen = synth._SynthSceneGen()
    for code in ("28-X", "65-J", "50-N", "80-130-F", "40-X/85-B", "110-MB", "350-S", "200-400-S"):
        assert code in gen.codes
    rng = np.random.default_rng(7)
    tiles = [gen.sample_tile(rng) for _ in range(2)]
    x = torch.from_numpy(np.stack([t["x"] for t in tiles]))
    assert x.shape == (2, spotter_model.SPOTTER_IN_CH, spotter_model.PATCH_PX, spotter_model.PATCH_PX)
    for t in tiles:
        assert abs(float(t["w_reg"].sum()) - len(t["pos_boxes"])) < 1e-4

    tb = torch.from_numpy(np.stack([t["t_box"] for t in tiles]))
    tc = torch.from_numpy(np.stack([t["t_core"] for t in tiles]))
    ms = torch.ones_like(tb)
    pos_b = [dict(pb, b=bi) for bi, t in enumerate(tiles) for pb in t["pos_boxes"]]
    dense = box_net(x)
    assert dense.shape == (2, spotter_model.DENSE_OUT_CH, spotter_model.DENSE_PATCH_PX, spotter_model.DENSE_PATCH_PX)
    loss_b, stats_b = spotter_train._box_train_loss(
        dense, tb, ms, tc, ms,
        torch.from_numpy(np.stack([t["t_off"] for t in tiles])),
        torch.from_numpy(np.stack([t["t_size"] for t in tiles])),
        torch.from_numpy(np.stack([t["t_ori"] for t in tiles])),
        torch.from_numpy(np.stack([t["w_reg"] for t in tiles])),
        pos_b,
    )
    assert torch.isfinite(loss_b) and "corner" in stats_b
    loss_b.backward()
    assert box_net.head[-1].weight.grad is not None and float(box_net.head[-1].weight.grad.abs().sum()) > 0.0

    # 3. Full gradients across `CodeRecognizer` (`out_proj`, `is_code_head`, `roi_ori_head`)
    strips_np, toks_w, ic_w, ang_w = gen.sample_strip_batch(6, rng, return_angles=True)
    mem, cz, ol, or_ = rec_net.encode_rois_with_ori(torch.from_numpy(strips_np))
    tin, tout = spotter_train._pack_seq2seq_targets(toks_w, torch.device("cpu"))
    lg = rec_net.decode_teacher(mem, tin)
    loss_r = (
        torch.nn.functional.cross_entropy(lg.reshape(-1, rec_net.vocab_size), tout.reshape(-1), ignore_index=model.ATTN_PAD)
        + torch.nn.functional.binary_cross_entropy_with_logits(cz, torch.from_numpy(ic_w))
        + spotter_train._roi_ori_loss(ol, or_, torch.from_numpy(ang_w))
    )
    assert torch.isfinite(loss_r)
    loss_r.backward()
    for head in (rec_net.out_proj, rec_net.is_code_head[-1], rec_net.roi_ori_head[-1]):
        assert head.weight.grad is not None and float(head.weight.grad.abs().sum()) > 0.0


def test_codeboxnet_tta_equivariance_and_nonmultiple_dims():
    class _IdealAxisBoxNet(spotter_model.CodeBoxNet):
        def forward(self, x_in: torch.Tensor) -> torch.Tensor:
            p = torch.nn.functional.avg_pool2d(x_in[:, 0:1], spotter_model.DENSE_STRIDE, spotter_model.DENSE_STRIDE)
            gx = torch.nn.functional.pad(p[:, :, :, 2:] - p[:, :, :, :-2], (1, 1, 0, 0))
            gy = torch.nn.functional.pad(p[:, :, 2:, :] - p[:, :, :-2, :], (0, 0, 1, 1))
            nrm = torch.hypot(gx, gy).clamp_min(1e-6)
            ux, uy = gx / nrm, gy / nrm
            d = torch.zeros((x_in.shape[0], spotter_model.DENSE_OUT_CH, p.shape[2], p.shape[3]), dtype=x_in.dtype, device=x_in.device)
            d[:, 2:3] = ux; d[:, 3:4] = uy
            d[:, 6:7] = ux * ux - uy * uy
            d[:, 7:8] = 2.0 * ux * uy
            return d

    ideal_net = _IdealAxisBoxNet(width=8).eval()
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
    for deg_t in (0.0, 37.0, -90.0, 143.0, -143.0, -37.0):
        rad = math.radians(deg_t)
        ramp = (xx * math.cos(rad) + yy * math.sin(rad)).view(1, 1, 64, 64).expand(1, spotter_model.SPOTTER_IN_CH, 64, 64).contiguous()
        for n_tta in (2, 4):
            d_tta = ideal_net.forward_tta(ramp, n_tta=n_tta)
            assert abs(float(d_tta[0, 2, 8, 8]) - math.cos(rad)) < 1e-4
            assert abs(float(d_tta[0, 3, 8, 8]) - math.sin(rad)) < 1e-4
            assert abs(float(d_tta[0, 6, 8, 8]) - math.cos(2.0 * rad)) < 1e-4
            assert abs(float(d_tta[0, 7, 8, 8]) - math.sin(2.0 * rad)) < 1e-4

    # Non-multiple-of-4 & tiny (<32) spatial dims work across forward, forward_tta, and tiled `predict_dense`
    net = spotter_model.CodeBoxNet(width=8).eval()
    with torch.no_grad():
        for h_in, w_in in ((28, 28), (65, 73), (66, 74), (67, 75), (68, 68)):
            eh = math.ceil(h_in / spotter_model.DENSE_STRIDE)
            ew = math.ceil(w_in / spotter_model.DENSE_STRIDE)
            d_odd = net(torch.zeros(1, 1, h_in, w_in))
            assert d_odd.shape == (1, spotter_model.DENSE_OUT_CH, eh, ew) and torch.isfinite(d_odd).all()
            d_tta = net.forward_tta(torch.zeros(1, spotter_model.SPOTTER_IN_CH, h_in, w_in), n_tta=2)
            assert d_tta.shape == (1, spotter_model.DENSE_OUT_CH, eh, ew) and torch.isfinite(d_tta).all()
        with pytest.raises(ValueError, match="n_tta"):
            net.forward_tta(torch.zeros(1, spotter_model.SPOTTER_IN_CH, 64, 64), n_tta=3)

        # Tiled `predict_dense` with non-multiple dims, overlap & active_mask
        img_t = np.zeros((257, 259), dtype=np.uint8)
        img_t[10:70, 10:70] = 200
        act = np.zeros((257, 259), dtype=bool)
        act[0:80, 0:80] = True
        d_tile = spotter.predict_dense(
            net, img_t, torch.device("cpu"), active_mask=act, text_3ft=img_t, zbd_3ft=img_t,
            tile=112, overlap=32, n_tta=2,
        )
        assert d_tile.shape == (spotter_model.DENSE_OUT_CH, 65, 65)
        assert np.all(np.isfinite(d_tile))
        assert float(d_tile[0, 10, 10]) != -10.0 and float(d_tile[0, 64, 64]) == -10.0 and float(d_tile[1, 64, 64]) == -10.0


def test_coderecognizer_roi_ori_head_centered_bins_loss_and_strip_angles():
    # Bin centers sit at -180,-170,...,0,...,+170 so 0, +-90, +-180 have zero residual & no seam tie
    bin_c = spotter_model.roi_ori_bin_centers(torch.device("cpu"))
    assert float(bin_c[0]) == -180.0 and float(bin_c[9]) == -90.0 and float(bin_c[18]) == 0.0 and float(bin_c[27]) == 90.0

    test_ang = torch.tensor([-180.0, -178.0, -90.0, -45.0, 0.0, 2.5, 45.0, 90.0, 178.0])
    diff_rt = ((test_ang.unsqueeze(1) - bin_c.unsqueeze(0) + 180.0) % 360.0) - 180.0
    ideal_lg = -0.5 * (diff_rt / 4.2) ** 2
    ideal_rs = diff_rt.clamp(-5.0, 5.0)
    pred_rt = spotter_model.decode_roi_ori_delta_deg(ideal_lg, ideal_rs)
    err_rt = ((pred_rt - test_ang + 180.0) % 360.0) - 180.0
    assert float(err_rt.abs().max()) < 1e-4
    assert float(spotter_train._roi_ori_loss(ideal_lg, ideal_rs, test_ang)) < float(
        spotter_train._roi_ori_loss(torch.zeros_like(ideal_lg), torch.zeros_like(ideal_rs), test_ang)
    )

    # `predict_roi_delta_deg` matches `encode_rois_with_ori` + `decode_roi_ori_delta_deg` and stays in (-180, 180]
    net = spotter_model.CodeRecognizer(dm=64, nhead=4).eval()
    rx = torch.randn(4, spotter_model.ROI_IN_CH, spotter_model.ROI_H, spotter_model.ROI_W)
    with torch.no_grad():
        _, _, ori_l, ori_r = net.encode_rois_with_ori(rx)
        assert float(ori_r.abs().max()) <= 0.5 * spotter_model.ROI_ORI_BIN_W + 1e-5
        d_pred = net.predict_roi_delta_deg(rx)
        assert torch.allclose(d_pred, spotter_model.decode_roi_ori_delta_deg(ori_l, ori_r), atol=1e-5)
        assert (d_pred > -180.0).all() and (d_pred <= 180.0).all()

    # Smooth analytic (w, h) swap at 0, 90, 180
    assert spotter_model.smooth_swap_wh(200.0, 80.0, 0.0) == (200.0, 80.0)
    w180, h180 = spotter_model.smooth_swap_wh(200.0, 80.0, 180.0)
    assert abs(w180 - 200.0) < 1e-6 and abs(h180 - 80.0) < 1e-6
    w90, h90 = spotter_model.smooth_swap_wh(200.0, 80.0, 90.0)
    assert abs(w90 - 80.0) < 1e-6 and abs(h90 - 200.0) < 1e-6

    # Strip generator returns exact bounded perturbation angles when return_angles=True
    gen = synth._SynthSceneGen(glyph_bank=None)
    s_np, toks_w, ic_w, ang_w = gen.sample_strip_batch(16, np.random.default_rng(7), return_angles=True)
    assert s_np.shape == (16, spotter_model.ROI_IN_CH, spotter_model.ROI_H, spotter_model.ROI_W)
    assert ang_w.shape == (16,) and np.all(np.isfinite(ang_w)) and float(np.abs(ang_w).max()) <= 9.0
    assert (ang_w[ic_w > 0.5] != 0.0).any()


def test_coderecognizer_kv_cache_matches_teacher_and_greedy_loops_bounded():
    torch.manual_seed(0)
    box_net = spotter_model.CodeBoxNet(width=8).eval()
    rec_net = spotter_model.CodeRecognizer(dm=64, nhead=4).eval()
    rx = torch.randn(3, spotter_model.ROI_IN_CH, spotter_model.ROI_H, spotter_model.ROI_W)
    with torch.no_grad():
        mem, code_l = rec_net.encode_rois(rx)
        assert mem.shape == (3, (spotter_model.ROI_H // 8) * (spotter_model.ROI_W // 4), rec_net.dm) and code_l.shape == (3,)
        tgt_in = torch.tensor([
            [model.ATTN_BOS, 5, 12, 3, 18],
            [model.ATTN_BOS, 1, 2, 3, 4],
            [model.ATTN_BOS, 10, 20, 30, 5],
        ], dtype=torch.long)
        logits_full = rec_net.decode_teacher(mem, tgt_in)
        mem_kv = rec_net.precompute_mem_kv(mem)
        self_kv = None
        step_logits = []
        for s in range(tgt_in.shape[1]):
            lg, self_kv = rec_net.decode_step(tgt_in[:, s], s, mem_kv, self_kv)
            step_logits.append(lg)
        assert float((logits_full - torch.stack(step_logits, dim=1)).abs().max()) < 1e-4

        # `score_forced_mem` matches exact sum of log_softmax along target tokens + EOS
        ll_forced = rec_net.score_forced_mem(mem[:1], [[5, 12, 3]])
        lp0 = torch.log_softmax(logits_full[0], dim=-1)
        expected_ll = float(lp0[0, 5] + lp0[1, 12] + lp0[2, 3] + lp0[3, model.ATTN_EOS])
        assert abs(float(ll_forced[0]) - expected_ll) < 1e-4

        # Real `decode_beam_trie` returns valid EraTrie terminal hypotheses sorted by finite log-prob
        trie_z = infer.build_era_trie("2000-digital-zoning")
        beams = rec_net.decode_beam_trie(mem[:2], trie_z, beam_trie=4, top_fin=4)
        assert len(beams) == 2
        for hyps in beams:
            assert len(hyps) >= 1
            lls_b = [h[0] for h in hyps]
            assert all(np.isfinite(v) and v <= 0.0 for v in lls_b) and lls_b == sorted(lls_b, reverse=True)
            for _, toks_b, si_b in hyps:
                assert 0 <= si_b < len(trie_z.spelling_canon_idx)
                assert tuple(toks_b) == tuple(trie_z.spelling_tokens[si_b])

        # Batched eval matches single-item eval
        x2 = torch.randn(2, spotter_model.SPOTTER_IN_CH, 128, 128)
        d2 = box_net(x2)
        rx2 = spotter_model.roi_rotate_crops(
            x2, torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([64.0, 60.0]), torch.tensor([64.0, 68.0]),
            torch.tensor([160.0, 200.0]), torch.tensor([64.0, 72.0]), torch.tensor([0.0, 0.25]),
        )
        m2, uz2 = rec_net.encode_rois(rx2)
        g2, _ = rec_net.greedy_decode_mem(m2)
        for bi in range(2):
            d1 = box_net(x2[bi : bi + 1])
            rx1 = spotter_model.roi_rotate_crops(
                x2[bi : bi + 1], torch.tensor([0], dtype=torch.long),
                torch.tensor([64.0 if bi == 0 else 60.0]), torch.tensor([64.0 if bi == 0 else 68.0]),
                torch.tensor([160.0 if bi == 0 else 200.0]), torch.tensor([64.0 if bi == 0 else 72.0]),
                torch.tensor([0.0 if bi == 0 else 0.25]),
            )
            m1, uz1 = rec_net.encode_rois(rx1)
            g1, _ = rec_net.greedy_decode_mem(m1)
            assert torch.allclose(d2[bi], d1[0], atol=1e-5)
            assert torch.allclose(uz2[bi], uz1[0], atol=1e-5)
            assert g2[bi] == g1[0]

    # `greedy_decode_mem` masks PAD/BOS and bounds `free_ll >= log P(EOS|BOS)` against looping OOD
    class _LoopingRec(spotter_model.CodeRecognizer):
        def decode_step(self, tok_t, step_idx, mem_kvs, self_kvs):
            lg = torch.full((tok_t.shape[0], self.vocab_size), -20.0)
            lg[:, model.ATTN_PAD] = 2.5
            lg[:, model.ATTN_BOS] = 2.4
            lg[:, 1] = 2.0
            lg[:, model.ATTN_EOS] = 0.0
            return lg, []

    lnet = _LoopingRec(dm=64, nhead=4).eval()
    strs, lls = lnet.greedy_decode_mem(torch.zeros(1, 8, lnet.dm), max_steps=6)
    assert len(strs[0]) == 6 and lls[0] > -4.0


def test_extract_proposals_merges_split_cores_and_preserves_neighbors():
    H, W = 180, 260
    dense = np.zeros((spotter_model.DENSE_OUT_CH, H, W), dtype=np.float32)
    dense[0] = -6.0; dense[1] = -6.0
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    sc = spotter.DETECT_FT_PER_PX / spotter_model.OFFSET_SCALE_FT

    def _paint(cx, cy, w_ft, h_ft, ang_deg, core_boxes=None):
        w_px, h_px = w_ft / 3.0, h_ft / 3.0
        mb = np.zeros((H, W), dtype=np.uint8)
        cv2.fillConvexPoly(mb, spotter_model._oriented_rect_poly(cx, cy, w_px, h_px, ang_deg), 1)
        bm = mb > 0
        dense[0, bm] = 3.0
        dense[2, bm] = (cx - gx[bm]) * sc
        dense[3, bm] = (cy - gy[bm]) * sc
        dense[4, bm] = math.log(w_ft / spotter_model.BOX_W_REF_FT)
        dense[5, bm] = math.log(h_ft / spotter_model.BOX_H_REF_FT)
        rad = math.radians(ang_deg)
        dense[6, bm] = math.cos(2.0 * rad)
        dense[7, bm] = math.sin(2.0 * rad)
        for ccx, ccy, cw, ch in (core_boxes or [(cx, cy, w_px * 0.6, h_px * 0.4)]):
            mc = np.zeros((H, W), dtype=np.uint8)
            cv2.fillConvexPoly(mc, spotter_model._oriented_rect_poly(ccx, ccy, cw, ch, ang_deg), 1)
            dense[1, mc > 0] = 3.0

    _paint(80.0, 50.0, 240.0, 66.0, 0.0, core_boxes=[(55.0, 50.0, 18.0, 10.0), (105.0, 50.0, 16.0, 10.0)])
    _paint(210.0, 45.0, 42.0, 42.0, 37.0)
    _paint(160.0, 110.0, 180.0, 42.0, 0.0)
    _paint(160.0, 132.0, 180.0, 42.0, 0.0)

    props = spotter.extract_proposals(dense, dense_stride=1)
    assert len(props) == 4
    wide = min(props, key=lambda d: (d["cx_px"] - 80.0) ** 2 + (d["cy_px"] - 50.0) ** 2)
    diag = min(props, key=lambda d: (d["cx_px"] - 210.0) ** 2 + (d["cy_px"] - 45.0) ** 2)
    assert abs(wide["cx_px"] - 80.0) < 1.5 and 230.0 <= wide["w_ft"] <= 250.0
    assert abs(diag["angle_deg"] - 37.0) < 1e-3 and diag["orient_conf"] > 0.99

    d_empty = np.full((spotter_model.DENSE_OUT_CH, 64, 64), -6.0, dtype=np.float32)
    d_empty[1, 20:32, 20:32] = 4.0
    assert spotter.extract_proposals(d_empty) == []


def test_recognize_proposals_refines_orientation_and_recrops_360():
    z_trie = infer.build_era_trie("2000-digital-zoning")
    tok_p = tuple(model.encode_text("P"))
    si_p = next(i for i, sp in enumerate(z_trie.spelling_tokens) if tuple(sp) == tok_p)

    class _DirectRec(spotter_model.CodeRecognizer):
        def __init__(self, cz_seq: list[float], delta_seq: list[float]):
            super().__init__(dm=64, nhead=4)
            self._cz_seq = cz_seq
            self._delta_seq = delta_seq
            self.n_decoded = 0
            self.seen_rx: list[torch.Tensor] = []

        def predict_roi_delta_deg(self, roi_x):
            return torch.tensor(self._delta_seq[: roi_x.shape[0]], dtype=torch.float32)

        def encode_rois(self, roi_x):
            N = roi_x.shape[0]
            self.seen_rx.append(roi_x.detach().clone())
            return torch.arange(N, dtype=torch.float32).view(N, 1, 1).expand(N, 4, self.dm), torch.tensor(self._cz_seq[:N], dtype=torch.float32)

        def decode_beam_trie(self, mem, trie, beam_trie=6, top_fin=12):
            self.n_decoded += mem.shape[0]
            return [[(-0.2, tok_p, si_p)] for _ in range(mem.shape[0])]

        def greedy_decode_mem(self, mem, max_steps=model.MAX_DEC_STEPS):
            return ["P"] * mem.shape[0], np.array([-0.2] * mem.shape[0], dtype=np.float64)

    img_asym = np.zeros((64, 64), dtype=np.uint8)
    img_asym[28:36, 16:26] = 255  # marker on LEFT half -> 180 deg re-crop moves it to RIGHT half
    props = [
        {"cx_px": 32.0, "cy_px": 32.0, "w_ft": 180.0, "h_ft": 70.0, "angle_deg": 0.0, "orient_conf": 0.9, "det_logit": 2.0},
        {"cx_px": 32.0, "cy_px": 32.0, "w_ft": 90.0, "h_ft": 60.0, "angle_deg": -42.0, "orient_conf": 0.2, "det_logit": 2.0},
    ]
    t_dir = _DirectRec([5.0, 5.0], [180.0, 90.0]).eval()
    out = spotter.recognize_proposals(
        t_dir, calibration.DEFAULT_CALIBRATION, img_asym, props, "2000-digital-zoning",
        torch.device("cpu"), text_3ft=img_asym, trie=z_trie,
    )
    assert t_dir.n_decoded == 2
    assert abs(abs(out[0]["angle_deg"]) - 180.0) < 1e-4 and abs(out[0]["w_ft"] - 180.0) < 1e-4 and abs(out[0]["h_ft"] - 70.0) < 1e-4
    assert abs(out[1]["angle_deg"] - 48.0) < 1e-4 and abs(out[1]["w_ft"] - 60.0) < 1e-4 and abs(out[1]["h_ft"] - 90.0) < 1e-4
    rx0_ch = t_dir.seen_rx[0][0, 0]
    assert float(rx0_ch[:, 128:].mean()) > 0.02 and float(rx0_ch[:, :128].mean()) < 1e-4


def test_fit_nested_spotter_calibration_and_training_helpers():
    rng = np.random.default_rng(7)
    oofs = []
    for _ in range(4):
        ll_list = [{0: -0.2, 1: -4.0, 2: -6.0} if i % 2 == 0 else {0: -4.0, 1: -0.2, 2: -6.0} for i in range(12)]
        ti_list = [0 if i % 2 == 0 else 1 for i in range(12)]
        dz = np.concatenate([rng.normal(2.5, 0.8, 12), rng.normal(-1.5, 0.8, 12)])
        cz = np.concatenate([rng.normal(2.2, 0.8, 12), rng.normal(-2.2, 0.8, 12)])
        dl = np.concatenate([rng.normal(-0.05, 0.04, 12), rng.normal(-3.5, 0.8, 12)])
        dt = np.concatenate([rng.normal(-0.08, 0.04, 12), rng.normal(-1.5, 0.4, 12)])
        dcll = [(-0.2, -4.5, -7.0) for _ in range(12)] + [(-1.8, -2.0, -2.1) for _ in range(12)]
        dy = np.concatenate([np.ones(12), np.zeros(12)])
        td_35 = {"det_z": dz, "code_z": cz, "det_llr": dl, "det_lltok": dt, "det_canon_ll": dcll, "det_y": dy, "det_is_prop": np.ones(24, dtype=bool)}
        ip_50 = np.ones(24, dtype=bool); ip_50[:6] = False
        td_50 = {"det_z": dz, "code_z": cz, "det_llr": dl, "det_lltok": dt, "det_canon_ll": dcll, "det_y": dy, "det_is_prop": ip_50}
        oofs.append({
            "thr_data": {0.35: td_35, 0.50: td_50},
            "seq_ll": ll_list, "seq_ti": ti_list,
            "det_z": dz, "code_z": cz, "det_llr": dl, "det_lltok": dt, "det_canon_ll": dcll, "det_y": dy, "det_is_prop": np.ones(24, dtype=bool),
            "ldr_z": np.concatenate([rng.normal(1.2, 1.1, 20), rng.normal(-1.2, 1.1, 20)]),
            "ldr_y": np.concatenate([np.ones(20), np.zeros(20)]),
            "ldr_gt_total": 25, "ldr_gt_matched": 20, "ldr_neg_codes": 100, "ldr_neg_cand": 20,
        })
    cals, diag = calibration.fit_nested_spotter_calibration(oofs, pi_map_leader=0.057)
    assert len(cals) == 4
    assert all(
        c["w_det"] >= 0.0 and c["w_code"] >= 0.0 and c["w_llr"] >= 0.0 and c["w_lltok"] >= 0.0 and c["w_pseq"] >= 0.0
        and c["prob_thr"] == 0.35 and 0.25 <= c["tau_seq"] <= 6.0 and c["b_ldr"] < 0.0 and 0.15 <= c["tau_ldr"] <= 7.0
        for c in cals
    )
    assert "seq_nll_cal" in diag and "code_ece" in diag and "code_ece_bal" in diag

    # Bayes-prior binary Platt calibrates weighted mean probability to pi_map
    z_ov = np.concatenate([rng.normal(1.2, 1.1, 100), rng.normal(-1.2, 1.1, 100)])
    y_ov = np.concatenate([np.ones(100), np.zeros(100)])
    t_ov, b_ov = calibration._fit_binary_platt(z_ov, y_ov, pi_map=0.057)
    p_ov = 1.0 / (1.0 + np.exp(-np.clip(z_ov / t_ov + b_ov, -30.0, 30.0)))
    w_ov = np.where(y_ov == 1, 0.057 / 100.0, (1.0 - 0.057) / 100.0)
    assert b_ov < -1.0 and abs(float((w_ov * p_ov).sum()) - 0.057) < 0.01

    # `_corrupt_tgt_in` preserves BOS/PAD and stays within printable char tokens
    tin = torch.tensor([[model.ATTN_BOS, 1, 2, len(model.CHARS), model.ATTN_PAD], [model.ATTN_BOS, 0, 0, 0, 0]], dtype=torch.long)
    tin_cor = spotter_train._corrupt_tgt_in(tin, prob=1.0)
    assert (tin_cor[:, 0] == model.ATTN_BOS).all()
    assert int(tin_cor[0, 4]) == model.ATTN_PAD and (tin_cor[1, 1:] == model.ATTN_PAD).all()
    assert 1 <= int(tin_cor[0, 1:4].min()) and int(tin_cor[0, 1:4].max()) <= len(model.CHARS)

    # `_dim_text_rois` is non-in-place and only dims channel 1
    rx_orig = torch.ones(8, spotter_model.ROI_IN_CH, 16, 32)
    rx_clone = rx_orig.clone()
    rx_dim = spotter_train._dim_text_rois(rx_orig, prob=1.0)
    assert torch.equal(rx_orig, rx_clone)
    assert float(rx_dim[:, 1].max()) <= 0.20 + 1e-6 and torch.equal(rx_dim[:, 0], rx_orig[:, 0]) and torch.equal(rx_dim[:, 2:], rx_orig[:, 2:])

    # `_FP16MasterTrainer` steps in FP16 with FP32 EMA, skips overflow steps cleanly, and restores FP32 on exit
    net = spotter_model.CodeBoxNet(width=8).train()
    tr_fp16 = spotter_train._FP16MasterTrainer(net, lr=1e-3, weight_decay=1e-4, use_fp16=True, use_ema=True, ema_decay=0.9)
    assert all(p.dtype == torch.float16 for p in net.parameters())
    out_fp16 = net(torch.randn(1, spotter_model.SPOTTER_IN_CH, 32, 32, dtype=torch.float16)).float()
    assert tr_fp16.step(out_fp16.pow(2).mean()) is True and tr_fp16.ema_step == 1
    w_snap = net.head[-1].weight.detach().clone()
    scale_before = tr_fp16.loss_scale
    out_ov = net(torch.randn(1, spotter_model.SPOTTER_IN_CH, 32, 32, dtype=torch.float16)).float()
    assert tr_fp16.step(out_ov.mean() * float("inf")) is False
    assert tr_fp16.ema_step == 1 and tr_fp16.skipped_steps == 1 and tr_fp16.loss_scale == scale_before * 0.5
    assert torch.equal(net.head[-1].weight.detach(), w_snap)
    tr_fp16.restore_fp32()
    assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in net.parameters())

    # FP16 `CodeRecognizer` masked sums and `roi_rotate_crops` stay finite even with large feature magnitudes
    rec_fp16 = spotter_model.CodeRecognizer(dm=64, nhead=4).half().eval()
    with torch.no_grad():
        f_big = torch.full((2, 160, spotter_model.ROI_H // 8, spotter_model.ROI_W // 4), 150.0, dtype=torch.float16)
        m_big = torch.ones((2, 1, spotter_model.ROI_H // 8, spotter_model.ROI_W // 4), dtype=torch.float16)
        mem_big, cz_big = rec_fp16._encode_roi_mem_and_code(f_big, m_big, torch.device("cpu"))
        ol_big, or_big = rec_fp16._predict_roi_ori_from_feats(f_big, m_big)
        assert torch.isfinite(mem_big).all() and torch.isfinite(cz_big).all()
        assert torch.isfinite(ol_big).all() and torch.isfinite(or_big).all()
        rx_h = spotter_model.roi_rotate_crops(
            torch.rand(1, spotter_model.SPOTTER_IN_CH, 96, 96, dtype=torch.float16),
            torch.tensor([0]), torch.tensor([48.0]), torch.tensor([48.0]),
            torch.tensor([180.0]), torch.tensor([70.0]), torch.tensor([0.2]),
        )
        assert rx_h.dtype == torch.float16 and torch.isfinite(rx_h).all()

    # `_sample_real_spotter_patches` preserves thin 1-px strokes in stride-4 negative supervision mask
    crops_thin = np.zeros((1, 3, model.SPOTTER_RAW_SIZE, model.SPOTTER_RAW_SIZE), dtype=np.uint8)
    mid_c = model.SPOTTER_RAW_SIZE // 2
    crops_thin[0, 1, mid_c, mid_c - 30 : mid_c + 30] = 255
    samp_n = spotter_train._sample_real_spotter_patches(
        crops_thin, np.array([0]), np.array([False]), np.random.default_rng(0), torch.device("cpu"),
        np.array([np.nan], dtype=np.float32), np.array([np.nan], dtype=np.float32), np.array([np.nan], dtype=np.float32),
        np.array([""]), [[]],
    )
    assert int(samp_n["m_box"][0].sum().item()) > 35


def test_kdtree16_partition_and_warp_sheet_3ft_alignment():
    leaves = grid.OCR_KDTREE_LEAVES
    assert len(leaves) == 16 and [len(grid.ocr_fold_leaves(f)) for f in range(4)] == [4, 4, 4, 4]
    ctrs = np.array([[0.5 * (x0 + x1), 0.5 * (y0 + y1)] for x0, y0, x1, y1, _ in leaves], dtype=np.float64)
    exp_f = np.array([f for *_, f in leaves], dtype=np.int8)
    assert np.array_equal(grid.ocr_fold_of(ctrs), exp_f)
    total_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1, _ in leaves)
    grid_area = (grid.WIDTH * grid.FT_PER_PX) * (grid.HEIGHT * grid.FT_PER_PX)
    assert abs(total_area - grid_area) / grid_area < 1e-6

    minx, maxy = 6000000.0, 2110000.0
    W, H = 96, 80
    ink = np.zeros((H, W), dtype=np.uint8)
    for r, c in ((5, 4), (40, 47), (74, 91)):
        ink[r, c] = 255

    class _LinearTr:
        def to_pixel(self, pts):
            out = np.column_stack([
                (pts[:, 0] - minx) / spotter.DETECT_FT_PER_PX - 0.5,
                (maxy - pts[:, 1]) / spotter.DETECT_FT_PER_PX - 0.5,
            ])
            out[(pts[:, 0] > minx + 80 * spotter.DETECT_FT_PER_PX) & (pts[:, 1] > maxy - 16 * spotter.DETECT_FT_PER_PX)] = np.nan
            return out

    warped = spotter._warp_sheet_3ft(_LinearTr(), ink, minx, maxy, W, H, step_c=16)
    for r, c in ((5, 4), (40, 47), (74, 91)):
        assert warped[r, c] >= 250
    assert warped[0:8, 82:96].max() == 0


def test_obb_overlap_and_deduplicate_scores():
    cx, cy = 6008000.0, 2112000.0
    iou, iomin = model.obb_overlap(cx, cy, 240.0, 90.0, -37.0, cx, cy, 240.0, 90.0, -37.0)
    assert abs(iou - 1.0) < 1e-3 and abs(iomin - 1.0) < 1e-3
    assert model.obb_overlap(cx, cy, 240.0, 80.0, -9.0, cx + 19.0, cy + 120.0, 240.0, 80.0, -9.0) == (0.0, 0.0)

    # Cross-sheet duplicate + overlapping same-sheet core suppressed; close parallel & grazing neighbor kept
    xy = np.array([
        [cx, cy],
        [cx + 15.0, cy + 5.0],   # cross-sheet duplicate -> suppress
        [cx + 25.0, cy],         # same-sheet overlapping core -> suppress
        [cx, cy - 110.0],        # close parallel neighbor (zero overlap) -> keep
        [cx + 185.0, cy],        # grazing corner neighbor -> keep
    ])
    out = infer.deduplicate_scores(
        xy,
        np.array(["400-S", "400-S", "50-X", "400-S", "50-X"]),
        np.array([0.92, 0.78, 0.65, 0.88, 0.80], dtype=np.float32),
        np.array([0.02, 0.12, 0.15, 0.04, 0.06], dtype=np.float32),
        box_w_ft=np.array([240.0, 230.0, 140.0, 240.0, 150.0], dtype=np.float32),
        box_h_ft=np.array([80.0, 80.0, 70.0, 80.0, 75.0], dtype=np.float32),
        box_angle_deg=np.zeros(5, dtype=np.float32),
        sheets=np.array(["p01", "p02", "p01", "p01", "p01"]),
    )
    assert (out < 0.50).tolist() == [True, False, False, True, True]
    assert out[1] == 1.0 and out[2] == 1.0


def test_glyphbank_harvests_fold_isolated_glyphs_and_composes_strings():
    crops = np.zeros((2, spotter_model.SPOTTER_IN_CH, model.SPOTTER_RAW_SIZE, model.SPOTTER_RAW_SIZE), dtype=np.uint8)
    ctr = model.SPOTTER_RAW_SIZE // 2
    for bi, txt in enumerate(("40-X", "350-S")):
        cv2.putText(crops[bi, 1], txt, (ctr - 40, ctr + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 3, cv2.LINE_AA)
        crops[bi, 0] = crops[bi, 1]
    meta = pd.DataFrame([
        {"series": "2000-digital-height", "is_height": True, "is_code": 1, "ocr_fold": 0, "has_box": True, "stacked": False, "ctc_text": "40-X", "box_w_ft": 240.0, "box_h_ft": 95.0, "box_angle_deg": 0.0},
        {"series": "2000-digital-height", "is_height": True, "is_code": 1, "ocr_fold": 1, "has_box": True, "stacked": False, "ctc_text": "350-S", "box_w_ft": 260.0, "box_h_ft": 95.0, "box_angle_deg": 0.0},
    ])
    bank = glyphbank.GlyphBank.from_dataset(meta, crops)
    assert len(bank.glyphs) == 9
    b_no0 = bank.for_fold(0)
    assert len(b_no0.glyphs) == 5 and all(g.ocr_fold == 1 for g in b_no0.glyphs)
    assert len(bank.for_fold(0, exclude_indices={1}).glyphs) == 0
    im = b_no0.render_line("530-S", target_h=28, style="height", rng=np.random.default_rng(7))
    assert im is not None and im.shape[0] >= 20 and im.shape[1] >= 40


def test_build_human_dataset_preserves_unaudited_ignores_benchmark_and_extracts_3ch(tmp_path, monkeypatch):
    in_dir = tmp_path / "inputs"
    (in_dir / "hand-labels-training").mkdir(parents=True)
    (in_dir / "hand-labels-2000").mkdir(parents=True)
    warp_dir = tmp_path / "data" / "warp" / "2000-digital-zoning" / "2000-digital-zoning-p01"
    warp_dir.mkdir(parents=True)
    (warp_dir / "transform.json").write_text("{}")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")

    tr = SheetTransform(
        [
            GCP(0.0, 0.0, 6000000.0, 2110000.0, "manual"),
            GCP(100.0, 0.0, 6000300.0, 2110000.0, "manual"),
            GCP(0.0, 100.0, 6000000.0, 2109700.0, "manual"),
            GCP(100.0, 100.0, 6000300.0, 2109700.0, "manual"),
        ],
        1.0,
    )
    ink = np.zeros((128, 128), dtype=np.uint8)
    layers6 = np.zeros((128, 128, 6), dtype=np.uint8)
    # Place an off-center impulse at page (60, 40) -> world (6000180, 2109880), which is (+30 ft E, +30 ft N) of center (6000150, 2109850)
    ink[38:43, 58:63] = 100
    layers6[38:43, 58:63, 0] = 60
    layers6[38:43, 58:63, 1] = 180  # text_all = max(60, 180) = 180
    layers6[38:43, 58:63, 2] = 220  # zbd = 220
    crop3 = data_mod.extract_spotter_crop_3ch(ink, layers6, tr, 6000150.0, 2109850.0, size=64)
    assert crop3.shape == (3, 64, 64)
    # (+30 ft E, +30 ft N) at 3.0 ft/px = (+10 px col, -10 px row) from center 31.5 -> (row=21.5, col=41.5); opposite quadrant must stay 0!
    assert abs(float(crop3[0, 22, 42]) - 100.0) <= 1.0 and float(crop3[0, 42, 22]) == 0.0
    assert abs(float(crop3[1, 22, 42]) - 180.0) <= 1.0 and float(crop3[1, 42, 22]) == 0.0
    assert abs(float(crop3[2, 22, 42]) - 220.0) <= 1.0 and float(crop3[2, 42, 22]) == 0.0

    monkeypatch.setattr(data_mod, "load_ink_and_transform", lambda s, sh: (ink, np.ones((128, 128), bool), tr))
    monkeypatch.setattr(inknet, "load_or_predict_ink_layers_6ch", lambda s, sh, iu, fpp, device=None: layers6)
    (in_dir / "hand-labels-training" / "code_crops.csv").write_text(
        "id,series,sheet,wx,wy,page_x,page_y,quarter,print_idx,is_height,code,rot_deg,status,at\n"
        "c1,2000-digital-zoning,2000-digital-zoning-p01,6000050.0,2109950.0,20,20,0,0,0,RH-1,0,ok,2026-12-21T00:00:00Z\n"
        "c2,2000-digital-zoning,2000-digital-zoning-p01,6000150.0,2109850.0,60,60,0,1,0,RH-2,0,ok,2026-12-21T00:00:00Z\n"
        "c3,2000-digital-zoning,2000-digital-zoning-p01,6000100.0,2109900.0,40,40,0,2,0,,0,not_a_code,2026-12-21T00:00:00Z\n"
    )
    (in_dir / "hand-labels-training" / "ocr_training_boxes.csv").write_text(
        "id,series,sheet,quarter,source,is_height,orig_wx,orig_wy,orig_code,cx_ft,cy_ft,w_ft,h_ft,angle_deg,code,stacked,status,at\n"
        "aud_1,2000-digital-zoning,2000-digital-zoning-p01,nw,human_codes,0,6000050.0,2109950.0,RH-1,6000052.0,2109951.0,180.0,70.0,0.0,RH-1,0,ok,2026-12-23T00:00:00Z\n"
        "aud_3,2000-digital-zoning,2000-digital-zoning-p01,nw,human_codes_neg,0,6000100.0,2109900.0,,6000100.0,2109900.0,,,,,0,not_a_code,2026-12-23T00:00:00Z\n"
    )
    # Plant a benchmark CSV and verify build_human_dataset never ingests it
    (in_dir / "hand-labels-training" / "arrow_benchmark.csv").write_text(
        "id,series,sheet,wx,wy,code,stratum,status,dx_ft,dy_ft\n"
        "ab1,2000-digital-zoning,2000-digital-zoning-p01,6000200.0,2109800.0,M-2,exhaustive_sheet,leader,80.0,0.0\n"
    )
    meta, _ = data_mod.build_human_dataset(inputs_dir=in_dir)
    assert len(meta) == 3
    assert set(meta[meta["audited"]]["audit_id"]) == {"aud_1", "aud_3"}
    assert meta[~meta["audited"]]["code"].tolist() == ["RH-2"]
    assert "M-2" not in set(meta["code"])
    r1 = meta[meta["audit_id"] == "aud_1"].iloc[0]
    assert abs(float(r1["orig_wx"]) - 6000050.0) < 1e-6 and abs(float(r1["wx"]) - 6000052.0) < 1e-6


def test_checkpoint_guards_reject_stale_arch_and_version(tmp_path):
    bn = spotter_model.CodeBoxNet(width=8)
    rn = spotter_model.CodeRecognizer(dm=64, nhead=4)
    for f in paths.OCR_FOLDS:
        torch.save({
            "arch": "zonespotter_old", "roi_h": spotter.ROI_H, "box_width": 8, "rec_dm": 64, "rec_heads": 4,
            "vocab_size": model.ATTN_VOCAB_SIZE, "box_state": bn.state_dict(), "rec_state": rn.state_dict(), "arrow_state": {},
        }, tmp_path / f"codenet_{f}.pt")
    with pytest.raises(ValueError, match="arch="):
        spotter.load_spotter_models(model_dir=tmp_path, device=torch.device("cpu"))

    for f in paths.OCR_FOLDS:
        torch.save({
            "arch": spotter.SPOTTER_ARCH, "roi_h": spotter.ROI_H, "box_width": 8, "dense_stride": 2,
            "rec_dm": 64, "rec_heads": 4, "vocab_size": model.ATTN_VOCAB_SIZE,
            "box_state": bn.state_dict(), "rec_state": rn.state_dict(), "arrow_state": {},
        }, tmp_path / f"codenet_{f}.pt")
    with pytest.raises(ValueError, match="dense_stride"):
        spotter.load_spotter_models(model_dir=tmp_path, device=torch.device("cpu"))

    for f in paths.OCR_FOLDS:
        torch.save({
            "arch": spotter.SPOTTER_ARCH, "roi_h": spotter.ROI_H, "box_width": 8, "rec_dm": 64, "rec_heads": 4,
            "vocab_size": model.ATTN_VOCAB_SIZE, "box_state": bn.state_dict(), "rec_state": rn.state_dict(), "arrow_state": {},
        }, tmp_path / f"codenet_{f}.pt")
    with pytest.raises(ValueError, match="arrow_arch"):
        spotter.load_spotter_models(model_dir=tmp_path, device=torch.device("cpu"))

    # Pretrain base cache validates step count (accepts >= steps, rejects undertrained < steps) and handles steps=0 cleanly
    ok_box = tmp_path / "ok_box.pt"
    sentinel_sd = {"sentinel": torch.tensor(1.0)}
    torch.save({
        "arch": spotter.SPOTTER_ARCH, "patch_px": spotter_model.PATCH_PX, "dense_stride": spotter_model.DENSE_STRIDE,
        "box_width": spotter_model.DEFAULT_BOX_WIDTH, "synth_version": spotter_train.BOX_SYNTH_VERSION,
        "steps": 600, "state_dict": sentinel_sd,
    }, ok_box)
    assert "sentinel" in spotter_train.pretrain_box_base(torch.device("cpu"), steps=600, save_path=ok_box)
    under_box = tmp_path / "under_box.pt"
    torch.save({
        "arch": spotter.SPOTTER_ARCH, "patch_px": spotter_model.PATCH_PX, "dense_stride": spotter_model.DENSE_STRIDE,
        "box_width": spotter_model.DEFAULT_BOX_WIDTH, "synth_version": spotter_train.BOX_SYNTH_VERSION,
        "steps": 0, "state_dict": sentinel_sd,
    }, under_box)
    retrained_box = spotter_train.pretrain_box_base(torch.device("cpu"), steps=1, save_path=under_box)
    assert "sentinel" not in retrained_box and "head.3.weight" in retrained_box
    assert spotter_train.pretrain_box_base(torch.device("cpu"), steps=0, save_path=under_box)
    assert spotter_train.pretrain_rec_base(torch.device("cpu"), steps=0, save_path=under_box)

    ink_dir = tmp_path / "ink_old"
    ink_dir.mkdir()
    torch.save({"version": 3, "width": 20, "state_dict": {}}, ink_dir / "inknet.pt")
    with pytest.raises(ValueError, match="INKNET_VERSION"):
        inknet.load_inknet(model_dir=ink_dir, device=torch.device("cpu"))


def test_prints_under_keep_mask_opposite_street_lots_and_arrow_options(tmp_path, monkeypatch):
    # 1. `prints.under` + pattern series rejection
    lot = np.full((30, 30), -1, dtype=np.int32)
    lot[2:8, 3:8] = 42       # north side of street
    lot[16:22, 3:8] = 99     # south side across 32-ft street (rows 8..15)
    grown = np.broadcast_to(np.where(np.arange(30)[:, None] < 12, 42, 99), (30, 30)).astype(np.int32)
    mapped = np.zeros((30, 30), dtype=bool)
    mapped[1:28, 1:28] = True
    pts = grid.to_map(np.array([[5.5, 5.5], [5.5, 10.5], [0.5, 0.5], [50.5, 50.5]]))
    on, lab, st = prints.under(pts, lot, grown, mapped)
    assert on.tolist() == [True, True, False, False]
    assert lab.tolist() == [42, 42, -1, -1]
    assert st.tolist() == [False, True, False, False]

    monkeypatch.setattr(paths, "SERIES", "1921")
    with pytest.raises(ValueError, match="pattern-infer"):
        prints.build_prints()

    # 2. `labels._opposite_street_lots` finds lot 99 across street within 75 ft and returns -1 when on-lot or too far
    df_opp = pd.DataFrame({
        "x": [pts[0, 0], pts[1, 0], grid.to_map(np.array([[28.5, 28.5]]))[0, 0]],
        "y": [pts[0, 1], pts[1, 1], grid.to_map(np.array([[28.5, 28.5]]))[0, 1]],
        "lab_lot": [42, 42, 99],
        "street": [False, True, True],
    })
    opp = labels._opposite_street_lots(df_opp, type("L", (), {"lot": lot})(), max_ft=40.0)
    assert opp.tolist() == [-1, 99, -1]

    # 3. `labels.keep_print_mask` enforces exact Bayes boundary p_not < 0.50 and canonical code
    mask = labels.keep_print_mask(
        pd.DataFrame({"det_score": [0.9, 0.9, 0.5, 0.8]}),
        {"p_not": np.array([0.05, 0.55, 0.25, 0.10], np.float32), "top_code": np.array(["P", "P", "RH-1", ""])},
        "2000-digital-zoning",
    )
    assert mask.tolist() == [True, False, True, False]

    # 4. Multi-arrow `arrow_options` + `readings` suppressing opposite-side street copy when ANY tip >= 0.50
    ser = "2000-digital-zoning"
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    grown_m = np.full((30, 30), 10, dtype=np.int32)
    grown_m[5:12, 18:25] = 21
    grown_m[18:25, 5:12] = 22
    lot_m = np.full((30, 30), -1, dtype=np.int32)
    lot_m[5:12, 5:12] = 10
    lot_m[18:25, 5:12] = 22
    ldir_lots = paths.zonereader_dir(ser) / "lots"
    ldir_lots.mkdir(parents=True)
    np.savez(
        ldir_lots / "lots.npz",
        lot=lot_m, grown=grown_m, pairs=np.zeros((0, 4), dtype=np.int32),
        scored=np.ones(23, dtype=bool), known=np.ones(23, dtype=bool),
        quarter=np.zeros(23, dtype=np.int8), table=np.array([""] * 23),
    )
    p_ctr = grid.to_map(np.array([[15.0, 15.0]]))[0]
    p_t1 = grid.to_map(np.array([[21.0, 8.0]]))[0] - p_ctr
    p_t2 = grid.to_map(np.array([[8.0, 21.0]]))[0] - p_ctr
    pdir = paths.zonereader_dir(ser) / "prints"; ldir = paths.zonereader_dir(ser) / "codenet"
    pdir.mkdir(parents=True); ldir.mkdir(parents=True)
    pd.DataFrame({"sheet": ["sh1", "sh1"], "x": [float(p_ctr[0])] * 2, "y": [float(p_ctr[1])] * 2, "lab_lot": [10, 10], "street": [True, True]}).to_parquet(pdir / "prints.parquet", index=False)
    np.savez(
        ldir / "scores.npz",
        p_not=np.array([0.05, 0.05], dtype=np.float32),
        top_code=np.array(["RH-3", "RM-2"]),
        top_prob=np.array([0.95, 0.95], dtype=np.float32),
        p_leader=np.array([0.90, 0.05], dtype=np.float32),
        arrow_ft=np.array([[p_t1[0], p_t1[1]], [p_t1[0], p_t1[1]]], dtype=np.float32),
        arrow_tips_ft=np.array([[[p_t1[0], p_t1[1]], [p_t2[0], p_t2[1]], [0.0, 0.0]]] * 2, dtype=np.float32),
        arrow_tips_p=np.array([[0.90, 0.78, 0.02], [0.05, 0.84, 0.01]], dtype=np.float32),
    )
    src = labels.assemble_source(ser)
    opts = labels.arrow_options("NE", source=src, series=ser)
    assert sorted((tl, round(pl, 2), is_own) for tl, pl, is_own in opts[0]) == [(10, 0.10, True), (21, 0.90, False), (22, 0.78, False)]
    assert sorted((tl, round(pl, 2), is_own) for tl, pl, is_own in opts[1]) == [(10, 0.16, True), (22, 0.84, False)]

    # Print 1 has p_leader=0.05 < 0.50, but arrow_tips_p[1, 1]=0.84 >= 0.50 -> must suppress opposite-side copy!
    rd_sup = labels.readings("NW", source=src, series=ser)
    assert (~rd_sup.far).all() and len(rd_sup.lot) == 2
    # Control: dropping arrow_tips_p < 0.50 emits opposite-side street copy (lot 22)
    np.savez(
        ldir / "scores.npz",
        p_not=np.array([0.05, 0.05], dtype=np.float32),
        top_code=np.array(["RH-3", "RM-2"]),
        top_prob=np.array([0.95, 0.95], dtype=np.float32),
        p_leader=np.array([0.05, 0.05], dtype=np.float32),
        arrow_ft=np.zeros((2, 2), dtype=np.float32),
        arrow_tips_ft=np.zeros((2, 3, 2), dtype=np.float32),
        arrow_tips_p=np.full((2, 3), 0.10, dtype=np.float32),
    )
    rd_unsup = labels.readings("NW", source=src, series=ser)
    assert rd_unsup.far.sum() == 2 and set(rd_unsup.lot[rd_unsup.far].tolist()) == {22}


def test_spot_series_end_to_end_runs_real_models_zero_function_mocks(tmp_path, monkeypatch):
    """True end-to-end `spot_series` test with ZERO function mocks: writes real tiny `InkNet`, `CodeBoxNet`,
    `CodeRecognizer`, `ArrowNet`, sheet scan, frame mask, `transform.json`, and `lots.npz` to disk, then runs
    the entire real inference pipeline (`load_spotter_models`, `load_ink_and_transform`, `load_or_predict_ink_layers_6ch`,
    `predict_dense`, `extract_proposals`, `recognize_proposals`, `predict_sheet_arrows`,
    `deduplicate_scores`, `assign_arrows_to_codes`, `prints.under`, and atomic `prints.parquet` + `scores.npz`)."""
    ser = "2000-digital-zoning"
    sh = "s01"
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path / "data" / "zonereader")
    ink_mdir = tmp_path / "models_ink"
    ink_mdir.mkdir()
    monkeypatch.setattr(paths, "INKNET_MODEL_DIR", ink_mdir)

    # 1. Real InkNet checkpoint on disk
    inet = inknet.InkNet(width=4).eval()
    torch.save({
        "state_dict": inet.state_dict(), "width": 4, "out_ch": inknet.INKNET_CHANNELS,
        "version": inknet.INKNET_VERSION, "ft_per_px": inknet.INKNET_FT_PER_PX,
    }, ink_mdir / "inknet.pt")
    inknet._MODEL_CACHE.clear()

    # 2. Real 64x64 sheet scan + frame mask + transform.json placed inside real SF OCR fold leaf 0
    wx0, wy1 = grid.X0 + 8.0, grid.Y1 - 8.0
    tr = SheetTransform(
        [GCP(0.0, 0.0, wx0, wy1, "manual"), GCP(64.0, 0.0, wx0 + 112.0, wy1, "manual"),
         GCP(0.0, 64.0, wx0, wy1 - 112.0, "manual"), GCP(64.0, 64.0, wx0 + 112.0, wy1 - 112.0, "manual")],
        1.0,
    )
    (tmp_path / "data" / "warp" / ser / sh).mkdir(parents=True)
    (tmp_path / "data" / "warp" / ser / sh / "transform.json").write_text(json.dumps(tr.to_json()))
    (tmp_path / "work" / ser / sh).mkdir(parents=True)
    pg = np.full((64, 64), 255, dtype=np.uint8)
    cv2.putText(pg, "RH-1", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    cv2.imwrite(str(tmp_path / "work" / ser / sh / "page.png"), pg)
    (tmp_path / "data" / "frame" / ser / sh).mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "data" / "frame" / ser / sh / "outside.png"), np.zeros((64, 64), dtype=np.uint8))

    # 3. Real page/sheets.png + real lots/lots.npz
    sdir = paths.zonereader_dir(ser)
    (sdir / "page").mkdir(parents=True)
    (sdir / "lots").mkdir(parents=True)
    H_g, W_g = 32, 32
    cv2.imwrite(str(sdir / "page" / "sheets.png"), np.full((H_g, W_g), 255, dtype=np.uint8))
    lot = np.full((H_g, W_g), 7, dtype=np.int32)
    lot[:, :2] = -1
    grown = np.full((H_g, W_g), 7, dtype=np.int32)
    np.savez(
        sdir / "lots" / "lots.npz",
        lot=lot, grown=grown, pairs=np.zeros((0, 4), dtype=np.int32),
        scored=np.ones(8, dtype=bool), known=np.ones(8, dtype=bool),
        quarter=np.zeros(8, dtype=np.int8), table=np.array(["RH-1"] * 8),
    )

    # 4. Real 4-fold CodeBoxNet + CodeRecognizer + ArrowNet checkpoints on disk (bias nudged so real forward passes emit proposals + arrows)
    mdir = tmp_path / "models_codenet"
    mdir.mkdir()
    torch.manual_seed(0)
    bn = spotter_model.CodeBoxNet(width=8).eval()
    with torch.no_grad():
        bn.head[-1].bias[0] = 2.0  # box_logit > 0
        bn.head[-1].bias[1] = 2.0  # core_logit > 0
    rn = spotter_model.CodeRecognizer(dm=64, nhead=4).eval()
    an = arrow.ArrowNet(in_ch=arrow.ARROW_IN_CH, width=8).eval()
    with torch.no_grad():
        an.head.bias[0] = 1.5  # tip_loc logit > 0
        an.head.bias[1] = 1.5  # tip_cls logit > 0
        an.head.weight[2:4].zero_()  # zero source-vector weights -> arrow tails terminate deterministically on code box
        an.head.bias[2:4].zero_()
    cal = dict(calibration.DEFAULT_CALIBRATION)
    cal["prob_thr"] = 0.20
    cal["b_code"] = 20.0  # ensures kept codes pass NON_CODE_CUTOFF so real ArrowNet + assign_arrows_to_codes execute
    for f in paths.OCR_FOLDS:
        torch.save({
            "arch": spotter.SPOTTER_ARCH, "roi_h": spotter.ROI_H,
            "box_width": 8, "rec_dm": 64, "rec_heads": 4,
            "vocab_size": model.ATTN_VOCAB_SIZE, "box_state": bn.state_dict(), "rec_state": rn.state_dict(),
            "arrow_arch": arrow.ARROW_ARCH, "arrow_in_ch": arrow.ARROW_IN_CH,
            "arrow_width": 8, "arrow_state": an.state_dict(), "calibration": cal,
        }, mdir / f"codenet_{f}.pt")

    out = spotter.spot_series(ser, model_dir=mdir, device="cpu")
    assert out["prints"] >= 1 and out["kept_codes"] >= 1 and out["flagged_leaders"] >= 1
    df_pr = pd.read_parquet(sdir / "prints" / "prints.parquet")
    assert list(df_pr.columns) == prints.COLUMNS and len(df_pr) == out["prints"]
    assert (df_pr["lab_lot"] == 7).all() and np.isfinite(df_pr[["x", "y", "page_x", "page_y"]].to_numpy()).all()
    sc = np.load(sdir / "codenet" / "scores.npz", allow_pickle=False)
    vocab = set(infer.era_code_vocabulary(ser))
    assert set(sc["top_code"].tolist()).issubset(vocab)
    assert sc["arrow_tips_ft"].shape == (out["prints"], arrow.ARROW_MAX_TIPS, 2)
    assert sc["top_code"].dtype.kind == "U" and sc["top3_code"].dtype.kind == "U"
    assert np.all((sc["p_not"] >= 0.0) & (sc["p_not"] <= 1.0))
    assert labels.keep_print_mask(df_pr, sc, ser).sum() == out["kept_codes"]
    assert {"sheets", "prints", "in_street", "by_sheet"}.issubset(json.loads((sdir / "prints" / "summary.json").read_text()).keys())
    inknet._MODEL_CACHE.clear()


def test_shared_mem_kv_beam_and_greedy_parity():
    torch.manual_seed(7)
    net = spotter_model.CodeRecognizer(dm=64, nhead=4).eval()
    rx = torch.randn(4, spotter_model.ROI_IN_CH, spotter_model.ROI_H, spotter_model.ROI_W)
    trie_z = infer.build_era_trie("2000-digital-zoning")
    with torch.no_grad():
        mem, _ = net.encode_rois(rx)
        mem_kvs = net.precompute_mem_kv(mem)
        beams_a = net.decode_beam_trie(mem, trie_z, beam_trie=6, top_fin=8)
        beams_b = net.decode_beam_trie(mem, trie_z, beam_trie=6, top_fin=8, mem_kvs=mem_kvs)
        g_str_a, g_ll_a = net.greedy_decode_mem(mem)
        g_str_b, g_ll_b = net.greedy_decode_mem(mem, mem_kvs=mem_kvs)
        beams_f, g_str_f, g_ll_f = net.decode_beam_trie_with_greedy(mem, trie_z, beam_trie=6, top_fin=8, mem_kvs=mem_kvs)
        assert net.decode_beam_trie_with_greedy(torch.zeros(0, 4, net.dm), trie_z)[0] == []
        _, gs0, gll0 = net.decode_beam_trie_with_greedy(mem[:2], trie_z, max_steps=0)
        assert gs0 == ["", ""] and np.allclose(gll0, 0.0)
        with pytest.raises(ValueError, match="beam_trie"):
            net.decode_beam_trie_with_greedy(mem[:1], trie_z, beam_trie=0)
        # Asymmetric max_steps (< trie.max_len and > trie.max_len) and beam_trie=1 match separate decoders
        for bt_t, ms_t in ((1, 3), (3, trie_z.max_len + 4)):
            b_sep = net.decode_beam_trie(mem[:2], trie_z, beam_trie=bt_t, top_fin=6)
            gs_sep, gl_sep = net.greedy_decode_mem(mem[:2], max_steps=ms_t)
            b_fus, gs_fus, gl_fus = net.decode_beam_trie_with_greedy(mem[:2], trie_z, beam_trie=bt_t, top_fin=6, max_steps=ms_t)
            assert gs_sep == gs_fus and np.allclose(gl_sep, gl_fus, atol=1e-5)
            assert len(b_sep) == len(b_fus) and all(len(a) == len(b) for a, b in zip(b_sep, b_fus))
    assert len(beams_a) == len(beams_b) == len(beams_f) == 4
    for ha, hb, hf in zip(beams_a, beams_b, beams_f):
        assert len(ha) == len(hb) == len(hf)
        for (lla, ta, sia), (llb, tb, sib), (llf, tf, sif) in zip(ha, hb, hf):
            assert ta == tb == tf and sia == sib == sif and abs(lla - llb) < 1e-5 and abs(lla - llf) < 1e-5
    assert g_str_a == g_str_b == g_str_f
    assert np.allclose(g_ll_a, g_ll_b, atol=1e-5) and np.allclose(g_ll_a, g_ll_f, atol=1e-5)


def test_recognize_proposals_handles_odd_dims_and_out_of_bounds():
    torch.manual_seed(3)
    net = spotter_model.CodeRecognizer(dm=64, nhead=4).eval()
    cal = dict(calibration.DEFAULT_CALIBRATION)
    raw = np.full((127, 131), 40, dtype=np.uint8)
    raw[40:96, 40:96] = 220
    props = [
        {"cx_px": 72.0, "cy_px": 64.0, "w_ft": 80.0, "h_ft": 40.0, "angle_deg": 10.0, "det_logit": 2.0, "det_score": 0.9, "orient_conf": 0.9},
        {"cx_px": 400.0, "cy_px": 400.0, "w_ft": 80.0, "h_ft": 40.0, "angle_deg": 0.0, "det_logit": 0.5, "det_score": 0.6, "orient_conf": 0.8},
    ]
    trie_z = infer.build_era_trie("2000-digital-zoning")
    out = spotter.recognize_proposals(net, cal, raw, props, "2000-digital-zoning", torch.device("cpu"), trie=trie_z)
    out_exact = spotter.recognize_proposals(
        net, cal, raw, props, "2000-digital-zoning", torch.device("cpu"), trie=trie_z,
        raw_txt_2ch=np.stack([raw, raw], axis=-1), reuse_ori_deg=0.0,
    )
    assert len(out) == 2 and len(out_exact) == 2
    assert all(0.0 <= d["p_not"] <= 1.0 and np.isfinite(d["top_prob"]) for d in out)
    # Native `CodeRecognizer` exercises Pass-1 reuse, 180-deg GPU flip, and wide-box re-crop (aspect-aware tolerance)
    orig_pred_ori = spotter_model.CodeRecognizer._predict_roi_ori_from_feats
    seen_recrop_counts: list[int] = []
    orig_enc = spotter_model.CodeRecognizer._encode_roi_feats

    def _spy_enc(self, rx_in):
        seen_recrop_counts.append(int(rx_in.shape[0]))
        return orig_enc(self, rx_in)

    def _forced_ori(self, f, m):
        # 4 proposals: small angle narrow box (reuse), 180-deg narrow box (GPU flip), wide NCD 2.5 deg (must recrop!), 45 deg (recrop)
        targets = torch.tensor([1.0, 179.5, 2.5, 45.0], device=f.device, dtype=torch.float32)[: f.shape[0]]
        bc = spotter_model.roi_ori_bin_centers(f.device)
        diff = ((targets.unsqueeze(1) - bc.unsqueeze(0) + 180.0) % 360.0) - 180.0
        return -5.0 * (diff ** 2), diff.clamp(-5.0, 5.0)

    spotter_model.CodeRecognizer._encode_roi_feats = _spy_enc
    spotter_model.CodeRecognizer._predict_roi_ori_from_feats = _forced_ori
    try:
        props_mix = [
            {"cx_px": 64.0, "cy_px": 64.0, "w_ft": 90.0, "h_ft": 45.0, "angle_deg": 0.0, "det_logit": 2.0, "det_score": 0.9, "orient_conf": 0.9},
            {"cx_px": 64.0, "cy_px": 64.0, "w_ft": 90.0, "h_ft": 45.0, "angle_deg": 0.0, "det_logit": 2.0, "det_score": 0.9, "orient_conf": 0.9},
            {"cx_px": 64.0, "cy_px": 64.0, "w_ft": 1000.0, "h_ft": 50.0, "angle_deg": 0.0, "det_logit": 2.0, "det_score": 0.9, "orient_conf": 0.9},
            {"cx_px": 64.0, "cy_px": 64.0, "w_ft": 120.0, "h_ft": 50.0, "angle_deg": 0.0, "det_logit": 2.0, "det_score": 0.9, "orient_conf": 0.9},
        ]
        out_mix = spotter.recognize_proposals(net, cal, raw, props_mix, "2000-digital-zoning", torch.device("cpu"), trie=trie_z)
        assert len(out_mix) == 4
        # Pass 1 encodes all 4; Pass 2 encodes 3 (flip + wide-box 2.5 deg + 45 deg), skipping ONLY narrow 1.0 deg!
        assert seen_recrop_counts == [4, 3]
    finally:
        spotter_model.CodeRecognizer._encode_roi_feats = orig_enc
        spotter_model.CodeRecognizer._predict_roi_ori_from_feats = orig_pred_ori

    with pytest.raises(ValueError, match="incompatible"):
        spotter.recognize_proposals(net, cal, raw, props, "2000-digital-zoning", torch.device("cpu"), trie=trie_z, raw_txt_2ch=np.zeros((10, 10, 2), dtype=np.uint8))


def test_merge_collinear_proposals_merges_split_ncd_and_keeps_real_neighbors():
    # 1. `_union_collinear_obb` handles 180-deg wrapped angles identically
    a_w = {"wx": 6000000.0, "wy": 2110000.0, "w_ft": 400.0, "h_ft": 100.0, "angle_deg": 0.0}
    b_w = {"wx": 6000430.0, "wy": 2110000.0, "w_ft": 350.0, "h_ft": 100.0, "angle_deg": 180.0}
    mwx, mwy, mw, mh, mang = spotter._union_collinear_obb(a_w, b_w)
    assert abs(mwx - 6000202.5) < 1e-3 and abs(mwy - 2110000.0) < 1e-3
    assert abs(mw - 805.0) < 1e-3 and abs(mh - 100.0) < 1e-3 and abs(mang) < 1e-3

    # 2. Bayesian merge accepts split `UNION` + `NCD` when merged posterior strictly beats both fragments,
    #    and rejects merging two confident real neighbors `RH-2` + `RM-1` when merged posterior is weaker.
    z_trie = infer.build_era_trie("2000-digital-zoning")
    tok_union = tuple(model.encode_text("UNION NCD"))
    si_union = next(i for i, sp in enumerate(z_trie.spelling_tokens) if tuple(sp) == tok_union)
    tok_rh2 = tuple(model.encode_text("RH-2"))
    si_rh2 = next(i for i, sp in enumerate(z_trie.spelling_tokens) if tuple(sp) == tok_rh2)

    class _MergeRec(spotter_model.CodeRecognizer):
        def __init__(self):
            super().__init__(dm=64, nhead=4)

        def predict_roi_delta_deg(self, roi_x):
            return torch.zeros(roi_x.shape[0], dtype=torch.float32)

        def encode_rois(self, roi_x):
            # Mark merged UNION NCD (first candidate) strong (+8.0) and merged RH-2+RM-1 weak (-4.0)
            N = roi_x.shape[0]
            cz = torch.tensor([8.0 if i == 0 else -4.0 for i in range(N)], dtype=torch.float32)
            return torch.zeros((N, 4, self.dm), dtype=torch.float32), cz

        def decode_beam_trie(self, mem, trie, beam_trie=6, top_fin=12):
            return [[(-0.05, tok_union, si_union)] if i == 0 else [(-3.0, tok_rh2, si_rh2)] for i in range(mem.shape[0])]

        def greedy_decode_mem(self, mem, max_steps=model.MAX_DEC_STEPS):
            return ["UNION NCD"] * mem.shape[0], np.array([-0.05] * mem.shape[0], dtype=np.float64)

    rec = _MergeRec().eval()
    cal = dict(calibration.DEFAULT_CALIBRATION)
    cal["w_code"] = 1.0; cal["w_det"] = 0.0; cal["w_llr"] = 0.0; cal["w_lltok"] = 0.0; cal["w_pseq"] = 0.0; cal["b_code"] = 0.0
    models_4 = [(None, rec, None, cal)] * 4
    w_raw = np.zeros((128, 128), dtype=np.uint8)
    rt2 = np.zeros((128, 128, 2), dtype=np.uint8)
    # Pair 1: split UNION + NC-2 (moderate probabilities) -> should merge to UNION
    # Pair 2: real RH-2 + RM-1 (high probabilities, 500 ft south in same fold) -> must stay separate
    spotted = [
        {"wx": 6000000.0, "wy": 2110000.0, "w_ft": 400.0, "h_ft": 100.0, "angle_deg": 0.0, "orient_conf": 0.9, "det_logit": 3.0, "det_score": 0.95, "top_code": "UNION", "top_prob": 0.50, "p_not": 0.45},
        {"wx": 6000430.0, "wy": 2110000.0, "w_ft": 350.0, "h_ft": 100.0, "angle_deg": 0.0, "orient_conf": 0.9, "det_logit": 3.0, "det_score": 0.95, "top_code": "NC-2", "top_prob": 0.45, "p_not": 0.30},
        {"wx": 6000000.0, "wy": 2109500.0, "w_ft": 200.0, "h_ft": 80.0, "angle_deg": 0.0, "orient_conf": 0.9, "det_logit": 4.0, "det_score": 0.99, "top_code": "RH-2", "top_prob": 0.95, "p_not": 0.02},
        {"wx": 6000260.0, "wy": 2109500.0, "w_ft": 200.0, "h_ft": 80.0, "angle_deg": 0.0, "orient_conf": 0.9, "det_logit": 4.0, "det_score": 0.99, "top_code": "RM-1", "top_prob": 0.95, "p_not": 0.02},
    ]
    merged = spotter._merge_collinear_proposals(
        spotted, models_4, w_raw, w_raw, rt2, 5999000.0, 2111000.0, "2000-digital-zoning", torch.device("cpu"), z_trie,
    )
    assert len(merged) == 3
    codes_out = sorted(d["top_code"] for d in merged)
    assert codes_out == ["RH-2", "RM-1", "UNION"]
    u_box = next(d for d in merged if d["top_code"] == "UNION")
    assert u_box["w_ft"] > 750.0 and u_box["p_not"] < 0.01


def test_warp_sheet_7ch_fp32_parity_and_dedup_edge_cases():
    tr = SheetTransform(
        [GCP(0.0, 0.0, 100.0, 400.0, "manual"), GCP(100.0, 0.0, 400.0, 400.0, "manual"),
         GCP(0.0, 100.0, 100.0, 100.0, "manual"), GCP(100.0, 100.0, 400.0, 100.0, "manual")],
        1.0,
    )
    rng = np.random.default_rng(19)
    ink = rng.integers(0, 255, size=(100, 100), dtype=np.uint8)
    l6 = rng.integers(0, 255, size=(100, 100, 6), dtype=np.uint8)
    w7 = spotter._warp_sheet_7ch_3ft(tr, ink, l6, 90.0, 410.0, 108, 108)
    assert w7.shape == (108, 108, 7) and w7.dtype == np.uint8
    assert w7[0, 0].sum() == 0  # out-of-sheet corner masked to 0
    assert w7[54, 54].sum() > 0

    # `deduplicate_scores` handles NaN/0/inf dims and mixed boxed/unboxed pairs
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [100.0, 0.0]], dtype=np.float64)
    tc = np.array(["RH-1", "RH-1", "RH-2"])
    tp = np.array([0.9, 0.5, 0.8], dtype=np.float32)
    pn = np.array([0.05, 0.1, 0.05], dtype=np.float32)
    pl = np.zeros(3, dtype=np.float32)
    bw = np.array([np.nan, 0.0, 80.0], dtype=np.float32)
    bh = np.array([np.nan, -5.0, 40.0], dtype=np.float32)
    ba = np.array([0.0, np.nan, 0.0], dtype=np.float32)
    out_pn = infer.deduplicate_scores(xy, tc, tp, pn, pl, box_w_ft=bw, box_h_ft=bh, box_angle_deg=ba)
    assert out_pn[0] == pn[0] and out_pn[1] == 1.0 and out_pn[2] == pn[2]


def test_arrow_fp16_train_and_eval_restores_fp32():
    torch.manual_seed(5)
    rng = np.random.default_rng(5)
    ar = arrow.ArrowNet(in_ch=arrow.ARROW_IN_CH, width=8)
    c7 = rng.integers(0, 255, size=(arrow.ARROW_IN_CH, arrow.ARROW_RAW_SIZE, arrow.ARROW_RAW_SIZE), dtype=np.uint8)
    ex = [
        {"id": "p", "fold": 1, "fov_ft": 768.0, "arrows": [(40.0, 20.0, -40.0, -20.0)], "exhaustive": True, "crop7": c7},
        {"id": "n", "fold": 1, "fov_ft": 768.0, "arrows": [], "exhaustive": True, "crop7": c7},
        {"id": "v", "fold": 0, "fov_ft": 768.0, "arrows": [(20.0, 10.0, -20.0, -10.0)], "exhaustive": True, "crop7": c7},
    ]
    arrow._train_one_arrow_fold(ar, ex, [], 0, dev=torch.device("cpu"), steps=2, rng=rng, use_fp16=True)
    assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in ar.parameters())
    # `eval_oof_arrow_fold` also handles an FP16 ArrowNet cleanly
    ar_half = arrow.ArrowNet(in_ch=arrow.ARROW_IN_CH, width=8).half().eval()
    zs, ys, _, _, _ = arrow.eval_oof_arrow_fold(ar_half, [ex[2]], torch.device("cpu"))
    assert zs.dtype == np.float64 and ys.dtype == np.float64


def test_greedy_and_beam_edge_cases():
    torch.manual_seed(2)
    net = spotter_model.CodeRecognizer(dm=64, nhead=4).eval()
    trie_z = infer.build_era_trie("2000-digital-zoning")
    with torch.no_grad():
        empty_mem = torch.zeros(0, 4, net.dm)
        assert net.greedy_decode_mem(empty_mem)[0] == []
        assert net.decode_beam_trie(empty_mem, trie_z, beam_trie=1) == []
        mem2 = torch.randn(2, 8, net.dm)
        s0, ll0 = net.greedy_decode_mem(mem2, max_steps=0)
        assert s0 == ["", ""] and len(ll0) == 2
        b1 = net.decode_beam_trie(mem2, trie_z, beam_trie=1, top_fin=2)
        assert len(b1) == 2 and all(len(h) >= 1 for h in b1)


def test_ink_percentile_lut_and_try_load_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(paths, "ZONEREADER_DIR", tmp_path / "data" / "zonereader")
    monkeypatch.setattr(paths, "INKNET_MODEL_DIR", tmp_path / "data" / "zonereader" / "inknet")
    ser, sh = "2000-digital-zoning", "s01"
    (tmp_path / "work" / ser / sh).mkdir(parents=True)
    (tmp_path / "data" / "warp" / ser / sh).mkdir(parents=True)
    (tmp_path / "data" / "frame" / ser / sh).mkdir(parents=True)
    rng = np.random.default_rng(5)
    img = rng.integers(10, 250, size=(64, 64), dtype=np.uint8)
    outside = np.zeros((64, 64), dtype=np.uint8)
    outside[:8, :] = 255
    cv2.imwrite(str(tmp_path / "work" / ser / sh / "page.png"), img)
    cv2.imwrite(str(tmp_path / "data" / "frame" / ser / sh / "outside.png"), outside)
    tr = SheetTransform(
        [GCP(0.0, 0.0, 0.0, 128.0, "manual"), GCP(64.0, 0.0, 128.0, 128.0, "manual"),
         GCP(0.0, 64.0, 0.0, 0.0, "manual"), GCP(64.0, 64.0, 128.0, 0.0, "manual")],
        1.0,
    )
    (tmp_path / "data" / "warp" / ser / sh / "transform.json").write_text(json.dumps(tr.to_json()))

    ink_u8, crop, _ = inknet.load_ink_and_transform(ser, sh)
    # Exact bit-level parity against direct `np.percentile` reference formula
    p_lo, p_hi = np.percentile(img[crop], [1, 90])
    denom = max(float(p_hi - p_lo), 40.0)
    ref = np.rint(np.clip((float(p_hi) - img.astype(np.float32)) / denom, 0.0, 1.0) * 255.0).astype(np.uint8)
    ref[~crop] = 0
    assert np.array_equal(ink_u8, ref)

    # `try_load_cached_ink_layers_6ch` returns None on cold miss and exact layers on cache hit
    assert inknet.try_load_cached_ink_layers_6ch(ser, sh, img.shape) is None
    # Build tiny InkNet checkpoint + populate cache, then verify `try_load_cached_ink_layers_6ch` hits
    inknet._MODEL_CACHE.clear()
    inknet._TAG_CACHE.clear()
    (paths.INKNET_MODEL_DIR).mkdir(parents=True, exist_ok=True)
    inet = inknet.InkNet(width=8).eval()
    torch.save({"version": inknet.INKNET_VERSION, "in_ch": 1, "out_ch": 6, "width": 8, "state_dict": inet.state_dict()}, paths.INKNET_MODEL_DIR / "inknet.pt")
    full6 = inknet.load_or_predict_ink_layers_6ch(ser, sh, ink_u8, 2.0, device="cpu")
    cached6 = inknet.try_load_cached_ink_layers_6ch(ser, sh, img.shape)
    assert cached6 is not None and np.array_equal(cached6, full6)
    inknet._MODEL_CACHE.clear()
    inknet._TAG_CACHE.clear()


def test_masked_bce_dice_ohem_explicit_n_neg_parity():
    torch.manual_seed(9)
    lg = torch.randn(3, 32, 32)
    tg = (torch.rand(3, 32, 32) > 0.85).float()
    mk = (torch.rand(3, 32, 32) > 0.20).float()
    n_neg = int(((mk > 0.5) & (tg < 0.5)).sum().item())
    l_auto = spotter_train._masked_bce_dice_ohem(lg, tg, mk)
    l_expl = spotter_train._masked_bce_dice_ohem(lg, tg, mk, n_neg=n_neg)
    assert torch.allclose(l_auto, l_expl, atol=1e-6)
