"""Tests for unified end-to-end `ZoneSpotter` (+ `ArrowNet` + `InkNet`), `prints`, and `codenet.infer`."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from sfzmaps.zonereader import grid, paths, prints
from sfzmaps.zonereader.codenet import arrow, calibration, glyphbank, infer, inknet, model, spotter, spotter_model, spotter_train, synth


def test_under_maps_world_points_to_lots_and_streets():
    lot = np.full((10, 10), -1, dtype=np.int32)
    lot[2:5, 3:6] = 42
    grown = np.full((10, 10), 42, dtype=np.int32)
    mapped = np.zeros((10, 10), dtype=bool)
    mapped[1:8, 1:8] = True

    pts = np.vstack([
        grid.to_map(np.array([[4.5, 3.5]])),   # inside lot 42
        grid.to_map(np.array([[2.5, 2.5]])),   # in street, grown -> 42
        grid.to_map(np.array([[0.5, 0.5]])),   # unmapped
        grid.to_map(np.array([[50.5, 50.5]])), # out of bounds
    ])
    on, lab, street = prints.under(pts, lot, grown, mapped)
    assert on.tolist() == [True, True, False, False]
    assert lab.tolist() == [42, 42, -1, -1]
    assert street.tolist() == [False, True, False, False]


def test_build_prints_delegates_to_zonespotter_and_rejects_pattern(monkeypatch):
    monkeypatch.setattr(paths, "SERIES", "2000-digital-zoning")
    monkeypatch.setattr(paths, "sheet_names", lambda s=None: ["p01"])
    called = []
    monkeypatch.setattr(spotter, "spot_series", lambda s, model_dir=None, device=None: called.append(s) or {"series": s, "prints": 2})
    summary = prints.build_prints()
    assert summary["prints"] == 2 and called == ["2000-digital-zoning"]

    monkeypatch.setattr(paths, "SERIES", "1921")
    with pytest.raises(ValueError, match="pattern-infer"):
        prints.build_prints()


def test_deduplicate_scores_suppresses_cross_sheet_and_duplicate_core_without_dropping_neighbors():
    cx, cy = 6008000.0, 2112000.0
    xy = np.array([
        [cx, cy],                # 0: strong 400-S on p01 (240x80 ft)
        [cx + 15.0, cy + 5.0],   # 1: cross-sheet duplicate on p02 -> suppress!
        [cx + 25.0, cy],         # 2: same-sheet duplicate core overlapping > 35% -> suppress!
        [cx, cy - 110.0],        # 3: close parallel 400-S (only 110 ft away, zero overlap) -> KEEP!
        [cx + 185.0, cy],        # 4: grazing corner neighbor (tiny overlap < 0.15) -> KEEP!
    ])
    top_code = np.array(["400-S", "400-S", "50-X", "400-S", "50-X"])
    top_prob = np.array([0.92, 0.78, 0.65, 0.88, 0.80], dtype=np.float32)
    p_not = np.array([0.02, 0.12, 0.15, 0.04, 0.06], dtype=np.float32)
    bw = np.array([240.0, 230.0, 140.0, 240.0, 150.0], dtype=np.float32)
    bh = np.array([80.0, 80.0, 70.0, 80.0, 75.0], dtype=np.float32)
    ba = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    sheets = np.array(["p01", "p02", "p01", "p01", "p01"])

    out = infer.deduplicate_scores(xy, top_code, top_prob, p_not, box_w_ft=bw, box_h_ft=bh, box_angle_deg=ba, sheets=sheets)
    assert out[0] < 0.50
    assert out[1] == 1.0
    assert out[2] == 1.0
    assert out[3] < 0.50
    assert out[4] < 0.50


def test_kdtree16_partition_complete_balanced_and_deterministic():
    leaves = grid.OCR_KDTREE_LEAVES
    assert len(leaves) == 16
    assert [len(grid.ocr_fold_leaves(f)) for f in range(4)] == [4, 4, 4, 4]
    ctrs = np.array([[0.5 * (x0 + x1), 0.5 * (y0 + y1)] for x0, y0, x1, y1, _ in leaves], dtype=np.float64)
    exp_f = np.array([f for *_, f in leaves], dtype=np.int8)
    assert np.array_equal(grid.ocr_fold_of(ctrs), exp_f)
    assert np.array_equal(grid.ocr_fold_of(ctrs), grid.ocr_fold_of(ctrs))
    total_area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1, _ in leaves)
    grid_area = (grid.WIDTH * grid.FT_PER_PX) * (grid.HEIGHT * grid.FT_PER_PX)
    assert abs(total_area - grid_area) / grid_area < 1e-6


def test_warp_sheet_3ft_preserves_exact_alignment_and_sanitizes_nans():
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
    assert warped.shape == (H, W)
    for r, c in ((5, 4), (40, 47), (74, 91)):
        assert warped[r, c] >= 250, f"shifted dot at {(r, c)}: got {warped[r, c]}"
    assert warped[0:8, 82:96].max() == 0


def test_era_trie_and_marginalize_beam_scores_aliases_and_height_vocab():
    from sfzmaps.zonereader import codes

    h_vocab = infer.era_code_vocabulary("2000-digital-height")
    for expected_h in ("25-X", "26-X", "105-K", "118-K", "128-K", "200-400-S", "HZ-3", "140-X", "160-A", "200-D", "40-I", "450-I"):
        assert expected_h in h_vocab, expected_h
    # Combined-sheet historical series (`1972`/`1975`/`1980`) MUST support explicit `is_height=True` override!
    h_1972 = infer.era_code_vocabulary("1972", is_height=True)
    assert "40-X" in h_1972 and "RH-1" not in h_1972

    z_trie = infer.build_era_trie("2000-digital-zoning")
    for expected in ("RH-1", "CCB", "CRNC", "CVR", "RED", "SPD", "RSD", "HAYES-GOUGH", "NORTH BEACH", "24TH-NOE VALLEY"):
        assert expected in z_trie.canon_codes
    assert "S" not in z_trie.canon_codes and "X" not in z_trie.canon_codes

    def _lookup_spelling(trie: infer.EraTrie, text: str) -> tuple[int, int]:
        node = 0
        for tok in model.encode_text(text):
            node = int(trie.transitions[node, tok])
            assert node >= 0, f"missing prefix for {text}"
        end = int(trie.transitions[node, model.ATTN_EOS])
        assert end <= -2, f"not terminal in trie: {text}"
        si = -2 - end
        return si, int(trie.spelling_canon_idx[si])

    # Prefix + extension both live cleanly in EraTrie (`P` and `PDR`, `RH-1` and `RH-1(D)`)
    si_rh1, ci_rh1 = _lookup_spelling(z_trie, "RH-1")
    _lookup_spelling(z_trie, "P")
    _lookup_spelling(z_trie, "RH-1(D)")
    # Alias spelling `NOE VALLEY NCD` maps to the exact same canonical index as `24TH-NOE VALLEY`
    si_nv1, ci_nv1 = _lookup_spelling(z_trie, "24TH-NOE VALLEY")
    si_nv2, ci_nv2 = _lookup_spelling(z_trie, "NOE VALLEY NCD")
    assert ci_nv1 == ci_nv2

    # Marginalize Trie beam hypotheses: exact logsumexp over printed aliases!
    tok_rh1 = tuple(model.encode_text("RH-1"))
    tok_nv1 = tuple(model.encode_text("24TH-NOE VALLEY"))
    tok_nv2 = tuple(model.encode_text("NOE VALLEY NCD"))
    trie_h = [(-1.0, tok_nv1, si_nv1), (-1.0, tok_nv2, si_nv2), (-4.0, tok_rh1, si_rh1)]
    cs, ps, ll_tok, seq_llr, c_ll = infer.marginalize_trie_beam(trie_h, z_trie, tau_seq=1.0, k=3, free_ll=-0.1)
    assert -10.0 <= ll_tok <= 0.0 and -20.0 <= seq_llr <= 0.0
    assert abs(c_ll[ci_nv1] - (-1.0 + math.log(2.0))) < 1e-4  # exact logsumexp of two aliases!
    assert cs[0] == "24TH-NOE VALLEY" and ps[0] > 0.90

    # Every `_STACKED_EXAMPLES` joined string (`HAYES GOUGH NCD`, `CR NC`, `200-400-S`, etc.) MUST be in EraTrie!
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
        ok_any = False
        for tr_c in (z_trie, h_trie):
            nd = 0
            for tk in model.encode_text(joined):
                nd = int(tr_c.transitions[nd, tk])
                if nd < 0:
                    break
            if nd >= 0 and int(tr_c.transitions[nd, model.ATTN_EOS]) <= -2:
                ok_any = True
                break
        assert ok_any, f"Stacked example {joined!r} missing from EraTrie!"

    assert codes.canon_for_series("24TH-NOE NCD", "2000-digital-zoning") == "24TH-NOE VALLEY"
    assert codes.is_valid_code("128-K", "2000-digital-height")


def test_zonespotter_v3_end_to_end_gradients_groupnorm_tta_and_kv_cache():
    """Verify core ZoneSpotter v4 invariants:
      1. Zero `BatchNorm2d` modules anywhere in `ZoneSpotter` (100% GroupNorm!).
      2. End-to-end `_spotter_train_step` yields finite, non-zero gradients in detector + 2D-Attn decoder + `is_code_head` + `roi_ori_head`.
      3. Exact `180°` `(cos 2θ, sin 2θ)` + `(dx, dy)` 4-way TTA equivariance (`forward_dense_tta4`) and continuous `360°` `roi_ori_head` decode.
      4. KV-cached `decode_step` matches full `decode_teacher` to `<1e-4` & `decode_beam_trie` returns valid Trie hypotheses."""
    torch.manual_seed(0)
    net = spotter.ZoneSpotter(width=8).train()
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in net.modules())
    gen = synth._SynthSceneGen()
    rng = np.random.default_rng(7)
    tiles = [gen.sample_tile(rng) for _ in range(2)]
    x = torch.from_numpy(np.stack([t["x"] for t in tiles]))
    tb = torch.from_numpy(np.stack([t["t_box"] for t in tiles]))
    tc = torch.from_numpy(np.stack([t["t_core"] for t in tiles]))
    ms = torch.ones_like(tb)
    toff = torch.from_numpy(np.stack([t["t_off"] for t in tiles]))
    tsize = torch.from_numpy(np.stack([t["t_size"] for t in tiles]))
    tori = torch.from_numpy(np.stack([t["t_ori"] for t in tiles]))
    w_reg = torch.from_numpy(np.stack([t["w_reg"] for t in tiles]))
    pos_b = []
    neg_b = []
    for bi, t in enumerate(tiles):
        for pb in t["pos_boxes"]:
            d = dict(pb); d["b"] = bi; pos_b.append(d)
        for nb in t["neg_boxes"][:3]:
            neg_b.append((bi, nb[0], nb[1], nb[2], nb[3], nb[4], nb[5]))
    # Include a real-style `not_a_code` RoI (`tokens=None`) to verify `is_code_head`-only negative path!
    neg_b.append((0, 64.0, 64.0, 140.0, 60.0, 0.0, None))
    assert x.shape == (2, spotter_model.SPOTTER_IN_CH, spotter_model.PATCH_PX, spotter_model.PATCH_PX)
    for bi, t in enumerate(tiles):
        assert abs(float(t["w_reg"].sum()) - len(t["pos_boxes"])) < 1e-4

    aux_np, aux_toks, aux_ic = gen.sample_strip_batch(4, rng, oov_heavy=True)
    assert aux_np.shape == (4, spotter_model.ROI_IN_CH, spotter.ROI_H, spotter_model.ROI_W)
    loss, stats = spotter_train._spotter_train_step(
        net, x, tb, ms, tc, ms, toff, tsize, tori, w_reg, pos_b, neg_b, rng,
        label_smoothing=0.02, aux_strips=(torch.from_numpy(aux_np), aux_toks, torch.from_numpy(aux_ic)),
    )
    assert torch.isfinite(loss) and "code" in stats
    loss.backward()
    for name, p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"
    assert float(net.geom_head[-1].weight.grad.abs().sum()) > 0.0
    assert float(net.ori_head[-1].weight.grad.abs().sum()) > 0.0
    assert float(net.out_proj.weight.grad.abs().sum()) > 0.0
    assert float(net.is_code_head[-1].weight.grad.abs().sum()) > 0.0
    assert float(net.roi_ori_head[-1].weight.grad.abs().sum()) > 0.0

    # Exact 8-ch `(cos 2θ, sin 2θ)` + `(dx, dy)` 4-way TTA equivariance + continuous `roi_ori_head` decode tests
    class _IdealAxisSpotter(spotter.ZoneSpotter):
        def forward_dense(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            p = torch.nn.functional.avg_pool2d(x_in[:, 0:1], 2, 2)
            gx = torch.nn.functional.pad(p[:, :, :, 2:] - p[:, :, :, :-2], (1, 1, 0, 0))
            gy = torch.nn.functional.pad(p[:, :, 2:, :] - p[:, :, :-2, :], (0, 0, 1, 1))
            nrm = torch.hypot(gx, gy).clamp_min(1e-6)
            ux, uy = gx / nrm, gy / nrm
            d = torch.zeros((x_in.shape[0], spotter_model.DENSE_OUT_CH, p.shape[2], p.shape[3]), dtype=x_in.dtype, device=x_in.device)
            d[:, 2:3] = ux
            d[:, 3:4] = uy
            d[:, 6:7] = ux * ux - uy * uy
            d[:, 7:8] = 2.0 * ux * uy
            return d, torch.zeros((x_in.shape[0], self.feat_ch, p.shape[2], p.shape[3]))

    ideal_net = _IdealAxisSpotter(width=8).eval()
    yy_i, xx_i = torch.meshgrid(torch.linspace(-1, 1, 64), torch.linspace(-1, 1, 64), indexing="ij")
    for deg_t in (0.0, 37.0, -90.0, 143.0, -143.0, -37.0):
        rad_t = math.radians(deg_t)
        ramp_img = (xx_i * math.cos(rad_t) + yy_i * math.sin(rad_t)).view(1, 1, 64, 64).expand(1, spotter_model.SPOTTER_IN_CH, 64, 64).contiguous()
        d_tta_i, _ = ideal_net.forward_dense_tta4(ramp_img)
        assert abs(float(d_tta_i[0, 2, 16, 16]) - math.cos(rad_t)) < 1e-4
        assert abs(float(d_tta_i[0, 3, 16, 16]) - math.sin(rad_t)) < 1e-4
        assert abs(float(d_tta_i[0, 6, 16, 16]) - math.cos(2.0 * rad_t)) < 1e-4
        assert abs(float(d_tta_i[0, 7, 16, 16]) - math.sin(2.0 * rad_t)) < 1e-4

    # Continuous `360°` RoI orientation decode (centered at -180,-170,...,0,...,+170) + `_roi_ori_loss` round-trip + smooth `(w, h)` swap
    logits_t = torch.full((4, spotter_model.ROI_ORI_BINS), -10.0)
    res_t = torch.zeros((4, spotter_model.ROI_ORI_BINS))
    logits_t[0, 18] = 10.0; res_t[0, 18] = 2.5    # bin 18 center = 0.0 -> +2.5 deg
    logits_t[1, 0] = 10.0; res_t[1, 0] = 2.0      # bin 0 center = -180.0 -> -178.0 deg
    logits_t[2, 0] = 10.0; res_t[2, 0] = -2.0     # bin 0 center = -180.0 - 2.0 -> wraps to +178.0 deg
    logits_t[3, 22] = 10.0; res_t[3, 22] = 5.0    # bin 22 center = +40.0 + 5.0 -> +45.0 deg
    dec_d = spotter_model.decode_roi_ori_delta_deg(logits_t, res_t)
    assert abs(float(dec_d[0]) - 2.5) < 1e-4
    assert abs(float(dec_d[1]) - (-178.0)) < 1e-4
    assert abs(float(dec_d[2]) - 178.0) < 1e-4
    assert abs(float(dec_d[3]) - 45.0) < 1e-4
    # Verify `_roi_ori_loss` places 0°, ±90°, ±180° at bin centers (zero residual) and round-trips across (-180°, 180°]
    test_ang = torch.tensor([-180.0, -178.0, -90.0, -45.0, 0.0, 2.5, 45.0, 90.0, 178.0])
    bin_c = spotter_model.roi_ori_bin_centers(torch.device("cpu"))
    diff_rt = ((test_ang.unsqueeze(1) - bin_c.unsqueeze(0) + 180.0) % 360.0) - 180.0
    ideal_lg = -0.5 * (diff_rt / 4.2) ** 2
    ideal_rs = diff_rt.clamp(-5.0, 5.0)
    pred_rt = spotter_model.decode_roi_ori_delta_deg(ideal_lg, ideal_rs)
    err_rt = ((pred_rt - test_ang + 180.0) % 360.0) - 180.0
    assert float(err_rt.abs().max()) < 1e-4
    assert float(spotter_train._roi_ori_loss(ideal_lg, ideal_rs, test_ang)) < float(spotter_train._roi_ori_loss(torch.zeros_like(ideal_lg), torch.zeros_like(ideal_rs), test_ang))
    assert spotter_model.smooth_swap_wh(200.0, 80.0, 0.0) == (200.0, 80.0)
    w180, h180 = spotter_model.smooth_swap_wh(200.0, 80.0, 180.0)
    assert abs(w180 - 200.0) < 1e-6 and abs(h180 - 80.0) < 1e-6
    w90, h90 = spotter_model.smooth_swap_wh(200.0, 80.0, 90.0)
    assert abs(w90 - 80.0) < 1e-6 and abs(h90 - 200.0) < 1e-6

    # Odd spatial dimension check on `forward_dense` + `forward_dense_tta4`
    net.eval()
    with torch.no_grad():
        d_odd, u_odd = net.forward_dense(torch.zeros(1, 1, 65, 73))
        assert d_odd.shape == (1, spotter_model.DENSE_OUT_CH, 33, 37) and u_odd.shape == (1, net.feat_ch, 33, 37)
        d_tta, u_tta = net.forward_dense_tta4(torch.zeros(1, spotter_model.SPOTTER_IN_CH, 65, 73))
        assert d_tta.shape == (1, spotter_model.DENSE_OUT_CH, 33, 37) and u_tta.shape == (1, net.feat_ch, 33, 37)

        # KV-cached incremental `decode_step` MUST match full parallel `decode_teacher`!
        rx = torch.randn(3, spotter_model.ROI_IN_CH, spotter.ROI_H, spotter_model.ROI_W)
        ru = torch.randn(3, net.feat_ch, spotter.ROI_H // 2, spotter_model.ROI_W // 2)
        mem, code_l = net.encode_rois(rx, ru)
        assert mem.shape == (3, (spotter.ROI_H // 8) * (spotter_model.ROI_W // 4), net.dm) and code_l.shape == (3,)
        tgt_in = torch.tensor([
            [model.ATTN_BOS, 5, 12, 3, 18],
            [model.ATTN_BOS, 1, 2, 3, 4],
            [model.ATTN_BOS, 10, 20, 30, 5],
        ], dtype=torch.long)
        logits_full = net.decode_teacher(mem, tgt_in)
        mem_kv = net.precompute_mem_kv(mem)
        self_kv = None
        step_logits = []
        for s in range(tgt_in.shape[1]):
            lg, self_kv = net.decode_step(tgt_in[:, s], s, mem_kv, self_kv)
            step_logits.append(lg)
        logits_inc = torch.stack(step_logits, dim=1)
        assert float((logits_full - logits_inc).abs().max()) < 1e-4

        # `score_forced_mem` matches exact sum of log_softmax along target tokens + EOS
        toks = [5, 12, 3]
        ll_forced = net.score_forced_mem(mem[:1], [toks])
        lp0 = torch.log_softmax(logits_full[0], dim=-1)
        expected_ll = float(lp0[0, 5] + lp0[1, 12] + lp0[2, 3] + lp0[3, model.ATTN_EOS])
        assert abs(float(ll_forced[0]) - expected_ll) < 1e-4

        # Single Trie beam search returns valid finished hypotheses
        trie_z = infer.build_era_trie("2000-digital-zoning")
        tf = net.decode_beam_trie(mem[:2], trie_z, beam_trie=4)
        assert len(tf) == 2 and all(len(h) >= 1 for h in tf)


def test_extract_proposals_merges_split_cores_and_preserves_parallel_neighbors():
    H, W = 180, 260
    dense = np.zeros((spotter_model.DENSE_OUT_CH, H, W), dtype=np.float32)
    dense[0] = -6.0
    dense[1] = -6.0
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    sc = spotter.DETECT_FT_PER_PX / spotter_model.OFFSET_SCALE_FT

    def _paint(cx, cy, w_ft, h_ft, ang_deg, core_boxes=None, is_sq=False):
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

    # 1. Wide-kerned `RC   4` with TWO split cores voting for the SAME full 240x66 ft box -> MUST merge into 1!
    _paint(80.0, 50.0, 240.0, 66.0, 0.0, core_boxes=[(55.0, 50.0, 18.0, 10.0), (105.0, 50.0, 16.0, 10.0)])
    # 2. Diagonal rotated box at 37 deg (`180°` axis preservation on dense `(cos 2θ, sin 2θ)`)
    _paint(210.0, 45.0, 42.0, 42.0, 37.0)
    # 3. Two close parallel horizontal codes at y=110 and y=132 -> MUST stay separate (2 proposals)!
    _paint(160.0, 110.0, 180.0, 42.0, 0.0)
    _paint(160.0, 132.0, 180.0, 42.0, 0.0)

    props = spotter.extract_proposals(dense, dense_stride=1)
    assert len(props) == 4
    wide = min(props, key=lambda d: (d["cx_px"] - 80.0) ** 2 + (d["cy_px"] - 50.0) ** 2)
    diag = min(props, key=lambda d: (d["cx_px"] - 210.0) ** 2 + (d["cy_px"] - 45.0) ** 2)
    assert abs(wide["cx_px"] - 80.0) < 1.5 and 230.0 <= wide["w_ft"] <= 250.0
    assert abs(diag["angle_deg"] - 37.0) < 1e-3 and diag["orient_conf"] > 0.99

    # Empty-box core blob ("box around nothing") MUST be rejected!
    d_empty = np.full((spotter_model.DENSE_OUT_CH, 64, 64), -6.0, dtype=np.float32)
    d_empty[1, 20:32, 20:32] = 4.0
    assert spotter.extract_proposals(d_empty) == []


def test_fit_nested_spotter_calibration_and_inference_pipeline():
    net = spotter.ZoneSpotter(width=8).eval()
    blank = np.zeros((64, 64), dtype=np.uint8)
    d_out, u_out = spotter.predict_dense_and_features(net, blank, torch.device("cpu"), tile=128, overlap=16)
    assert d_out.shape == (spotter_model.DENSE_OUT_CH, 32, 32) and u_out.shape == (net.feat_ch, 32, 32)
    assert spotter.extract_proposals(d_out) == []

    # Recognize proposals on synthetic feature map (tests CPU local-crop 3-ch RoIRotate -> encode_rois -> KV-cached beam path)
    props = [{
        "cx_px": 32.0, "cy_px": 32.0, "w_ft": 180.0, "h_ft": 70.0,
        "angle_deg": -9.0, "orient_conf": 0.9, "box_logit": 2.1, "core_logit": 1.9,
        "det_logit": 2.0, "det_score": 0.88,
    }]
    scored = spotter.recognize_proposals_on_features(net, calibration.DEFAULT_CALIBRATION, u_out, blank, props, "2000-digital-zoning", torch.device("cpu"), text_3ft=blank)
    assert len(scored) == 1 and 0.0 <= scored[0]["p_not"] <= 1.0 and len(scored[0]["top3_code"]) == 3

    # Nested OOF calibration fits strictly (prob_thr via inner LOO bal-Brier, w_det, w_code, w_llr, w_lltok, w_pseq, b_code, tau_seq, tau_ldr, b_ldr)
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
        # At thr=0.35: all pos survive & negs are clean; at thr=0.50: half pos missed!
        td_35 = {"det_z": dz, "code_z": cz, "det_llr": dl, "det_lltok": dt, "det_canon_ll": dcll, "det_y": dy, "det_is_prop": np.ones(24, dtype=bool)}
        ip_50 = np.ones(24, dtype=bool); ip_50[:6] = False
        td_50 = {"det_z": dz, "code_z": cz, "det_llr": dl, "det_lltok": dt, "det_canon_ll": dcll, "det_y": dy, "det_is_prop": ip_50}
        oofs.append({
            "thr_data": {0.35: td_35, 0.50: td_50},
            "seq_ll": ll_list, "seq_ti": ti_list,
            "det_z": dz, "code_z": cz, "det_llr": dl, "det_lltok": dt, "det_canon_ll": dcll, "det_y": dy, "det_is_prop": np.ones(24, dtype=bool),
            "ldr_z": np.concatenate([rng.normal(1.2, 1.1, 20), rng.normal(-1.2, 1.1, 20)]),
            "ldr_y": np.concatenate([np.ones(20), np.zeros(20)]),
        })
    cals, diag = calibration.fit_nested_spotter_calibration(oofs, pi_map_leader=0.057)
    assert len(cals) == 4
    assert all("tau_up" not in c and c["w_det"] >= 0.0 and c["w_code"] >= 0.0 and c["w_llr"] >= 0.0 and c["w_lltok"] >= 0.0 and c["w_pseq"] >= 0.0 and c["prob_thr"] == 0.35 and 0.25 <= c["tau_seq"] <= 6.0 and c["b_ldr"] < 0.0 and 0.15 <= c["tau_ldr"] <= 7.0 for c in cals)
    # Realistic overlapping logits calibrate weighted mean predicted probability to pi_map
    z_ov = np.concatenate([rng.normal(1.2, 1.1, 100), rng.normal(-1.2, 1.1, 100)])
    y_ov = np.concatenate([np.ones(100), np.zeros(100)])
    t_ov, b_ov = calibration._fit_binary_platt(z_ov, y_ov, pi_map=0.057)
    p_ov = 1.0 / (1.0 + np.exp(-np.clip(z_ov / t_ov + b_ov, -30.0, 30.0)))
    w_ov = np.where(y_ov == 1, 0.057 / 100.0, (1.0 - 0.057) / 100.0)
    assert b_ov < -1.0 and abs(float((w_ov * p_ov).sum()) - 0.057) < 0.01
    assert "seq_nll_cal" in diag and "code_ece" in diag and "code_ece_bal" in diag

    # `_corrupt_tgt_in` MUST NEVER corrupt PAD (0), BOS (43), or EOS (44), and MUST stay in [1..len(CHARS)]!
    tin_test = torch.tensor([
        [model.ATTN_BOS, 1, 2, len(model.CHARS), model.ATTN_PAD],
        [model.ATTN_BOS, model.ATTN_PAD, model.ATTN_PAD, model.ATTN_PAD, model.ATTN_PAD],
    ], dtype=torch.long)
    tin_cor = spotter_train._corrupt_tgt_in(tin_test, prob=1.0)
    assert (tin_cor[:, 0] == model.ATTN_BOS).all()
    assert int(tin_cor[0, 4]) == model.ATTN_PAD and (tin_cor[1, 1:] == model.ATTN_PAD).all()
    assert int(tin_cor[0, 1:4].min()) >= 1 and int(tin_cor[0, 1:4].max()) <= len(model.CHARS)

    # `_dim_text_rois` MUST be non-in-place and only touch channel 1 (`text_all`)!
    rx_orig = torch.ones(8, spotter_model.ROI_IN_CH, 16, 32)
    rx_clone = rx_orig.clone()
    rx_dim = spotter_train._dim_text_rois(rx_orig, prob=1.0)
    assert torch.equal(rx_orig, rx_clone)
    assert float(rx_dim[:, 1].max()) <= 0.20 + 1e-6 and torch.equal(rx_dim[:, 0], rx_orig[:, 0]) and torch.equal(rx_dim[:, 2:], rx_orig[:, 2:])

    # `EraTrie` maps `"24TH-MISSION NCD"` -> `"24TH MISSION"` cleanly
    trie_z = infer.build_era_trie("2000-digital-zoning")
    t_24m = tuple(model.encode_text("24TH-MISSION NCD"))
    si_24m = [i for i, sp in enumerate(trie_z.spelling_tokens) if tuple(sp) == t_24m]
    assert len(si_24m) == 1 and trie_z.canon_codes[int(trie_z.spelling_canon_idx[si_24m[0]])] == "24TH MISSION"

    # `_SpotterEMA` matches exact `d * shadow + (1 - d) * src` update over floating-point GroupNorm parameters
    ema_m = spotter_train._SpotterEMA(net, max_decay=0.9)
    first_w_key = next(k for k, v in net.state_dict().items() if v.is_floating_point() and v.numel() > 1)
    before_w = ema_m.shadow[first_w_key].clone()
    with torch.no_grad():
        net.state_dict()[first_w_key].add_(2.0)
    src_w = net.state_dict()[first_w_key].clone()
    ema_m.update(net)
    d1 = min(0.9, 2.0 / 11.0)
    assert torch.allclose(ema_m.shadow[first_w_key], before_w * d1 + src_w * (1.0 - d1), atol=1e-5)
    for k, v in ema_m.shadow.items():
        if k.endswith("num_batches_tracked"):
            assert v.dtype == torch.int64

    # Batched (`B=2`) eval path matches single-item (`B=1`) dense + RoI + teacher CE + greedy decode
    net.eval()
    x2 = torch.randn(2, spotter_model.SPOTTER_IN_CH, 128, 128)
    with torch.no_grad():
        d2, u2 = net.forward_dense(x2)
        rx2, ru2 = spotter_model.roi_rotate_differentiable(
            u2, x2,
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([64.0, 60.0]), torch.tensor([64.0, 68.0]),
            torch.tensor([160.0, 200.0]), torch.tensor([64.0, 72.0]),
            torch.tensor([0.0, 0.25]),
        )
        m2, uz2 = net.encode_rois(rx2, ru2)
        g2, _ = net.greedy_decode_mem(m2)
        for bi in range(2):
            d1_s, u1_s = net.forward_dense(x2[bi : bi + 1])
            rx1, ru1 = spotter_model.roi_rotate_differentiable(
                u1_s, x2[bi : bi + 1],
                torch.tensor([0], dtype=torch.long),
                torch.tensor([64.0 if bi == 0 else 60.0]), torch.tensor([64.0 if bi == 0 else 68.0]),
                torch.tensor([160.0 if bi == 0 else 200.0]), torch.tensor([64.0 if bi == 0 else 72.0]),
                torch.tensor([0.0 if bi == 0 else 0.25]),
            )
            m1, uz1 = net.encode_rois(rx1, ru1)
            g1, _ = net.greedy_decode_mem(m1)
            assert torch.allclose(d2[bi], d1_s[0], atol=1e-5)
            assert torch.allclose(uz2[bi], uz1[0], atol=1e-5)
            assert g2[bi] == g1[0]


def test_inknet_predict_layers_masks_whitespace_and_tiles_seamlessly():
    net = inknet.InkNet(width=8).eval()
    ink = np.zeros((200, 200), dtype=np.uint8)
    ink[40:160, 100:104] = 255
    ink[90:115, 80:120] = 255

    txt, zbd, blk = inknet.predict_ink_layers(net, ink, ft_per_px=3.0, device=torch.device("cpu"), tile=128, overlap=32)
    for arr in (txt, zbd, blk):
        assert arr.shape == ink.shape and arr.dtype == np.uint8
        assert arr[ink <= inknet.INKNET_PAPER_CUTOFF].max() == 0

    z1, z2, z3 = inknet.predict_ink_layers(net, np.zeros((64, 64), dtype=np.uint8), ft_per_px=1.5, device=torch.device("cpu"))
    assert z1.max() == 0 and z2.max() == 0 and z3.max() == 0

    raw, tgt = inknet.make_synth_tile(np.random.default_rng(7), size=128)
    assert raw.shape == (1, 128, 128) and tgt.shape == (inknet.INKNET_CHANNELS, 128, 128)
    assert ((tgt > 0.5) & (raw <= inknet.INKNET_PAPER_CUTOFF / 255.0)).sum() == 0
    l6 = inknet.predict_ink_layers_6ch(net, ink, ft_per_px=3.0, device=torch.device("cpu"), tile=128, overlap=32)
    assert l6.shape == (200, 200, inknet.INKNET_CHANNELS) and l6[ink <= inknet.INKNET_PAPER_CUTOFF].max() == 0


def test_obb_overlap_and_strict_non_overlapping_dedup():
    cx, cy = 6008000.0, 2112000.0
    iou, iomin = model.obb_overlap(cx, cy, 240.0, 90.0, -37.0, cx, cy, 240.0, 90.0, -37.0)
    assert abs(iou - 1.0) < 1e-3 and abs(iomin - 1.0) < 1e-3

    iou2, iomin2 = model.obb_overlap(cx, cy, 240.0, 80.0, -9.0, cx + 19.0, cy + 120.0, 240.0, 80.0, -9.0)
    assert iou2 == 0.0 and iomin2 == 0.0

    xy = np.array([
        [cx, cy],
        [cx + 120.0, cy + 20.0],
        [cx, cy - 160.0],
    ])
    bw = np.array([360.0, 180.0, 220.0], dtype=np.float32)
    bh = np.array([130.0, 100.0, 85.0], dtype=np.float32)
    ba = np.array([-9.0, -9.0, -9.0], dtype=np.float32)
    out = infer.deduplicate_scores(
        xy,
        np.array(["RH-3", "C-M", "RH-2"]),
        np.array([0.92, 0.72, 0.85], dtype=np.float32),
        np.array([0.02, 0.08, 0.03], dtype=np.float32),
        box_w_ft=bw, box_h_ft=bh, box_angle_deg=ba,
    )
    assert out[0] < 0.35 and out[1] == 1.0 and out[2] < 0.35


def test_glyphbank_harvests_clean_fold_isolated_glyphs_and_composes_strings():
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
    assert len(bank.for_fold(0, exclude_indices={1}).glyphs) == 0  # inner-val exclusion works!
    rng = np.random.default_rng(7)
    im = b_no0.render_line("530-S", target_h=28, style="height", rng=rng)
    assert im is not None and im.shape[0] >= 20 and im.shape[1] >= 40
    # ArrowNet v6 predicts 4 dense stride-4 maps `[tip_loc, tip_cls, src_dx, src_dy]` over 7-ch 3.0 ft/px tiles
    an = arrow.ArrowNet(in_ch=arrow.ARROW_IN_CH, width=8).eval()
    xa = torch.zeros((2, arrow.ARROW_IN_CH, arrow.ARROW_IN_SIZE, arrow.ARROW_IN_SIZE))
    ya = an.forward_tta4(xa)
    assert ya.shape == (2, 4, arrow.ARROW_HM_SIZE, arrow.ARROW_HM_SIZE)


def test_spot_series_writes_exact_prints_and_scores_contract(tmp_path, monkeypatch):
    """Contract test: `spot_series` must write `prints.parquet` matching `prints.COLUMNS` and
    `scores.npz` loadable with `allow_pickle=False` containing `p_not` for `labels.keep_print_mask`."""
    import json

    from sfzmaps.transform import GCP, SheetTransform
    from sfzmaps.zonereader import grid, labels, lots as lots_mod, paths, prints as pr_mod
    from sfzmaps.zonereader.codenet import data as data_mod

    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    ser = "2000-digital-zoning"
    sdir = paths.zonereader_dir(ser)
    (sdir / "page").mkdir(parents=True)
    H_g, W_g = 32, 32
    sheets_png = np.full((H_g, W_g), 255, dtype=np.uint8)
    cv2.imwrite(str(sdir / "page" / "sheets.png"), sheets_png)

    lot = np.full((H_g, W_g), 7, dtype=np.int32)
    lot[:, :4] = -1  # street strip on the west edge
    grown = np.full((H_g, W_g), 7, dtype=np.int32)

    class _FakeLots:
        pass

    fl = _FakeLots()
    fl.lot = lot
    fl.grown = grown
    monkeypatch.setattr(lots_mod, "load_lots", lambda s: fl)
    monkeypatch.setattr(paths, "sheet_names", lambda s: ["s01"])

    # Sheet spanning the top-left 32x32 grid cells (`4 ft/px` grid -> 128 x 128 ft)
    wx0, wy1 = grid.X0 + 8.0, grid.Y1 - 8.0
    tr = SheetTransform(
        [
            GCP(0.0, 0.0, wx0, wy1, "manual"),
            GCP(64.0, 0.0, wx0 + 112.0, wy1, "manual"),
            GCP(0.0, 64.0, wx0, wy1 - 112.0, "manual"),
            GCP(64.0, 64.0, wx0 + 112.0, wy1 - 112.0, "manual"),
        ],
        1.0,
    )
    ink = np.zeros((64, 64), dtype=np.uint8)
    layers6 = np.zeros((64, 64, 6), dtype=np.uint8)
    crop = np.ones((64, 64), dtype=bool)
    monkeypatch.setattr(inknet, "load_ink_and_transform", lambda s, sh: (ink, crop, tr))
    monkeypatch.setattr(inknet, "load_or_predict_ink_layers_6ch", lambda s, sh, iu, fpp, device=None: layers6)

    sp_net = spotter.ZoneSpotter(width=8).eval()
    ar_net = arrow.ArrowNet(in_ch=arrow.ARROW_IN_CH).eval()
    cal = dict(calibration.DEFAULT_CALIBRATION)
    monkeypatch.setattr(spotter, "load_spotter_models", lambda md, dev: [(sp_net, ar_net, cal) for _ in paths.OCR_FOLDS])

    # Place one synthetic detection strictly inside fold 0 of our tiny mapped area
    wx_t = wx0 + 48.0
    wy_t = wy1 - 48.0
    f_t = int(grid.ocr_fold_of(np.array([[wx_t, wy_t]]))[0])
    minx_est = wx0 - 60.0
    maxy_est = wy1 + 60.0
    cx_t = (wx_t - minx_est) / spotter.DETECT_FT_PER_PX - 0.5
    cy_t = (maxy_est - wy_t) / spotter.DETECT_FT_PER_PX - 0.5

    monkeypatch.setattr(spotter, "predict_dense_and_features", lambda *a, **kw: (np.full((8, 16, 16), -6.0, np.float32), np.zeros((32, 16, 16), np.float32)))
    call_n = {"i": 0}
    def _fake_extract(dense, prob_thr=0.35):
        # Emit our one proposal when its owning fold runs
        call_n["i"] += 1
        return [{
            "cx_px": cx_t, "cy_px": cy_t, "w_ft": 180.0, "h_ft": 70.0,
            "angle_deg": 0.0, "orient_conf": 0.9, "box_logit": 3.0, "core_logit": 3.0,
            "det_logit": 3.0, "det_score": 0.95,
        }]
    monkeypatch.setattr(spotter, "extract_proposals", _fake_extract)
    monkeypatch.setattr(
        spotter,
        "recognize_proposals_on_features",
        lambda net, cal, u1, raw, props, ser, dev, text_3ft=None, trie=None: [
            dict(p, top_code="RH-1", top_prob=0.92, top3_code=["RH-1", "RH-2", "RM-1"], top3_prob=[0.92, 0.05, 0.02], p_not=0.04)
            for p in props
        ],
    )
    monkeypatch.setattr(grid, "ocr_fold_leaves", lambda fi: [(wx0 - 100.0, wy1 - 200.0, wx0 + 200.0, wy1 + 100.0, fi)] if fi == f_t else [])

    out = spotter.spot_series(ser, device="cpu")
    assert out["prints"] == 1 and out["kept_codes"] == 1

    df_pr = pd.read_parquet(sdir / "prints" / "prints.parquet")
    assert list(df_pr.columns) == pr_mod.COLUMNS
    assert int(df_pr["lab_lot"].iloc[0]) == 7 and bool(df_pr["street"].iloc[0]) is False
    pr_sum = json.loads((sdir / "prints" / "summary.json").read_text())
    assert {"sheets", "prints", "in_street", "by_sheet"}.issubset(pr_sum.keys())

    sc = np.load(sdir / "codenet" / "scores.npz", allow_pickle=False)
    for k in ("top_code", "top_prob", "top3_code", "top3_prob", "p_not", "p_not_raw", "p_leader", "arrow_ft", "arrow_tips_ft", "arrow_tips_p"):
        assert k in sc, k
    assert sc["arrow_tips_ft"].shape == (1, arrow.ARROW_MAX_TIPS, 2) and sc["arrow_tips_p"].shape == (1, arrow.ARROW_MAX_TIPS)
    assert sc["top_code"].dtype.kind == "U" and sc["top3_code"].dtype.kind == "U"
    keep = labels.keep_print_mask(df_pr, sc, ser)
    assert keep.tolist() == [True]


def test_build_human_dataset_marks_audited_flag_without_purging_legacy_rows(tmp_path, monkeypatch):
    """`build_human_dataset` must preserve all legacy rows for human auditing while marking `audited=True`
    strictly on rows explicitly adjudicated in `ocr_training_boxes.csv`."""
    from sfzmaps import config
    from sfzmaps.transform import GCP, SheetTransform
    from sfzmaps.zonereader.codenet import data as data_mod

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
            GCP(100.0, 0.0, 6000250.0, 2110000.0, "manual"),
            GCP(0.0, 100.0, 6000000.0, 2109750.0, "manual"),
            GCP(100.0, 100.0, 6000250.0, 2109750.0, "manual"),
        ],
        1.0,
    )
    ink = np.full((128, 128), 255, dtype=np.uint8)
    layers6 = np.full((128, 128, 6), 255, dtype=np.uint8)
    crop = np.ones((128, 128), dtype=bool)
    monkeypatch.setattr(data_mod, "load_ink_and_transform", lambda s, sh: (ink, crop, tr))
    monkeypatch.setattr(inknet, "load_or_predict_ink_layers_6ch", lambda s, sh, iu, fpp, device=None: layers6)

    # One audited positive (`ok`), one audited negative (`not_a_code`), one unaudited legacy positive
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

    meta, _ = data_mod.build_human_dataset(inputs_dir=in_dir)
    assert len(meta) == 3  # unaudited c2 is preserved for audit queue!
    aud_rows = meta[meta["audited"]]
    unaud_rows = meta[~meta["audited"]]
    assert len(aud_rows) == 2 and set(aud_rows["audit_id"]) == {"aud_1", "aud_3"}
    assert len(unaud_rows) == 1 and unaud_rows["code"].iloc[0] == "RH-2"
    r1 = meta[meta["audit_id"] == "aud_1"].iloc[0]
    assert abs(float(r1["orig_wx"]) - 6000050.0) < 1e-6 and abs(float(r1["wx"]) - 6000052.0) < 1e-6


def test_extract_spotter_crop_3ch_and_v3_decoder_guards():
    """Verify P2 invariants:
      1. `extract_spotter_crop_3ch` preserves exact `[raw, max(code_text, other_text), zbd]` channel order.
      2. `greedy_decode_mem` masks `ATTN_PAD`/`ATTN_BOS` and floors `free_ll >= log P(EOS|BOS)` against looping OOD.
      3. `marginalize_trie_beam` handles empty beams, `free_ll=None`, and `-20.0` LLR clamp.
      4. `recognize_proposals_on_features` refines each proposal with learned `predict_roi_delta_deg` + `smooth_swap_wh`
         and re-crops the RoI at the refined angle before running single-pass OCR decoding."""
    from sfzmaps.transform import GCP, SheetTransform
    from sfzmaps.zonereader.codenet import data as data_mod

    tr = SheetTransform(
        [
            GCP(0.0, 0.0, 6000000.0, 2110000.0, "manual"),
            GCP(100.0, 0.0, 6000300.0, 2110000.0, "manual"),
            GCP(0.0, 100.0, 6000000.0, 2109700.0, "manual"),
            GCP(100.0, 100.0, 6000300.0, 2109700.0, "manual"),
        ],
        1.0,
    )
    ink = np.full((128, 128), 100, dtype=np.uint8)
    layers6 = np.zeros((128, 128, 6), dtype=np.uint8)
    layers6[:, :, 0] = 60   # code_text
    layers6[:, :, 1] = 180  # other_text -> max = 180
    layers6[:, :, 2] = 220  # zbd
    crop3 = data_mod.extract_spotter_crop_3ch(ink, layers6, tr, 6000150.0, 2109850.0, size=64)
    assert crop3.shape == (3, 64, 64)
    assert abs(float(crop3[0, 32, 32]) - 100.0) <= 1.0
    assert abs(float(crop3[1, 32, 32]) - 180.0) <= 1.0
    assert abs(float(crop3[2, 32, 32]) - 220.0) <= 1.0

    # `marginalize_trie_beam` edge cases
    z_trie = infer.build_era_trie("2000-digital-zoning")
    cs_e, ps_e, llt_e, llr_e, cll_e = infer.marginalize_trie_beam([], z_trie, k=3, free_ll=-1.0)
    assert cs_e == ["", "", ""] and ps_e == [0.0, 0.0, 0.0] and llt_e == -10.0 and llr_e == -20.0 and cll_e == {}
    tok_p = tuple(model.encode_text("P"))
    si_p = next(i for i, sp in enumerate(z_trie.spelling_tokens) if tuple(sp) == tok_p)
    _, _, _, llr_none, _ = infer.marginalize_trie_beam([(-2.0, tok_p, si_p)], z_trie, free_ll=None)
    _, _, _, llr_clamp, _ = infer.marginalize_trie_beam([(-30.0, tok_p, si_p)], z_trie, free_ll=-0.1)
    assert llr_none == 0.0 and llr_clamp == -20.0

    # `greedy_decode_mem` must mask PAD/BOS and bound `free_ll >= eos0_ll` even when forced into an infinite loop
    class _LoopingSpotter(spotter_model.ZoneSpotter):
        def decode_step(self, tok_t, step_idx, mem_kvs, self_kvs):
            N = tok_t.shape[0]
            lg = torch.full((N, self.vocab_size), -20.0)
            lg[:, model.ATTN_PAD] = 2.5    # illegal PAD would win if unmasked!
            lg[:, model.ATTN_BOS] = 2.4    # illegal BOS would win if unmasked!
            lg[:, 1] = 2.0                 # valid char loops forever -> ll_tot << eos0_ll
            lg[:, model.ATTN_EOS] = 0.0    # step-0 EOS has log_prob ~ -3.5 vs 6-step loop ~ -9.6
            return lg, []

    lnet = _LoopingSpotter(width=8).eval()
    strs, lls = lnet.greedy_decode_mem(torch.zeros(1, 8, lnet.dm), max_steps=6)
    assert len(strs[0]) == 6 and lls[0] > -4.0  # bounded by step-0 EOS, not -9.6 from looping!

    # `recognize_proposals_on_features`: learned `predict_roi_delta_deg` refinement + actual re-crop + smooth `(w, h)` swap!
    class _DirectSpotter(spotter_model.ZoneSpotter):
        def __init__(self, cz_seq: list[float], delta_seq: list[float]):
            super().__init__(width=8)
            self._cz_seq = cz_seq
            self._delta_seq = delta_seq
            self.n_decoded = 0
            self.seen_rx: list[torch.Tensor] = []

        def predict_roi_delta_deg(self, roi_x, roi_u=None):
            return torch.tensor(self._delta_seq[: roi_x.shape[0]], dtype=torch.float32)

        def encode_rois(self, roi_x, roi_u=None):
            N = roi_x.shape[0]
            self.seen_rx.append(roi_x.detach().clone())
            cz = torch.tensor(self._cz_seq[:N], dtype=torch.float32)
            return torch.arange(N, dtype=torch.float32).view(N, 1, 1).expand(N, 4, self.dm), cz

        def decode_beam_trie(self, mem, trie, beam_trie=6, top_fin=12):
            self.n_decoded += mem.shape[0]
            return [[(-0.2, tok_p, si_p)] for _ in range(mem.shape[0])]

        def greedy_decode_mem(self, mem, max_steps=model.MAX_DEC_STEPS):
            return ["P"] * mem.shape[0], np.array([-0.2 for _ in range(mem.shape[0])], dtype=np.float64)

    u_dummy = np.zeros((32, 32, 32), dtype=np.float32)
    # Paint an asymmetric marker strictly on the LEFT half (`x < 32`) so a `180°` re-crop flips it to the RIGHT half!
    img_asym = np.zeros((64, 64), dtype=np.uint8)
    img_asym[28:36, 16:26] = 255
    props_360 = [
        {"cx_px": 32.0, "cy_px": 32.0, "w_ft": 180.0, "h_ft": 70.0, "angle_deg": 0.0, "orient_conf": 0.9, "det_logit": 2.0},
        {"cx_px": 32.0, "cy_px": 32.0, "w_ft": 90.0, "h_ft": 60.0, "angle_deg": -42.0, "orient_conf": 0.2, "det_logit": 2.0},
    ]
    t_dir = _DirectSpotter([5.0, 5.0], [180.0, 90.0]).eval()
    out_dir = spotter.recognize_proposals_on_features(t_dir, calibration.DEFAULT_CALIBRATION, u_dummy, img_asym, props_360, "2000-digital-zoning", torch.device("cpu"), text_3ft=img_asym, trie=z_trie)
    assert t_dir.n_decoded == 2
    assert abs(abs(out_dir[0]["angle_deg"]) - 180.0) < 1e-4 and abs(out_dir[0]["w_ft"] - 180.0) < 1e-4 and abs(out_dir[0]["h_ft"] - 70.0) < 1e-4
    assert abs(out_dir[1]["angle_deg"] - 48.0) < 1e-4 and abs(out_dir[1]["w_ft"] - 60.0) < 1e-4 and abs(out_dir[1]["h_ft"] - 90.0) < 1e-4
    # Confirm item 0 was actually re-cropped at `180°` (marker moved from left half to right half of `roi_x[0, 0]`)!
    rx0_ch = t_dir.seen_rx[0][0, 0]
    assert float(rx0_ch[:, 128:].mean()) > 0.02 and float(rx0_ch[:, :128].mean()) < 1e-4
