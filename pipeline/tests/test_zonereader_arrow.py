"""Breakage-detecting tests for sheet-wide `ArrowNet` and `arrow_benchmark`."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sfzmaps.transform import GCP, SheetTransform
from sfzmaps.zonereader import grid, labels, paths
from sfzmaps.zonereader.codenet import arrow, arrow_benchmark


class _IdealArrowNet(arrow.ArrowNet):
    """Analytic equivariant test double: ch0 = tip impulse, ch1 = owner impulse."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.in_ch = arrow.ARROW_IN_CH

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        Hh, Wh = H // arrow.ARROW_HM_STRIDE, W // arrow.ARROW_HM_STRIDE
        hm_tip = torch.nn.functional.avg_pool2d(x[:, 0:1], arrow.ARROW_HM_STRIDE).squeeze(1) * 14.0 - 6.0
        hm_src = torch.nn.functional.avg_pool2d(x[:, 1:2], arrow.ARROW_HM_STRIDE).squeeze(1)
        cell_ft = arrow.ARROW_HM_STRIDE * arrow.ARROW_FT_PER_PX
        half_x = (W * 0.5) * arrow.ARROW_FT_PER_PX
        half_y = (H * 0.5) * arrow.ARROW_FT_PER_PX
        xs_c = (torch.arange(Wh, dtype=x.dtype, device=x.device) + 0.5) * cell_ft - half_x
        ys_c = half_y - (torch.arange(Hh, dtype=x.dtype, device=x.device) + 0.5) * cell_ft
        gy_c, gx_c = torch.meshgrid(ys_c, xs_c, indexing="ij")
        ws = hm_src.flatten(1).clamp_min(0.0)
        ws_sum = ws.sum(dim=1, keepdim=True).clamp_min(1e-6)
        sx = (ws * gx_c.flatten().unsqueeze(0)).sum(dim=1) / ws_sum.squeeze(1)
        sy = (ws * gy_c.flatten().unsqueeze(0)).sum(dim=1) / ws_sum.squeeze(1)
        du = (sx.view(B, 1, 1) - gx_c.unsqueeze(0)) / arrow.ARROW_SRC_SCALE_FT
        dv = (sy.view(B, 1, 1) - gy_c.unsqueeze(0)) / arrow.ARROW_SRC_SCALE_FT
        return torch.stack([hm_tip, hm_tip, du, dv], dim=1)


def test_extract_arrow_crop_7ch_align_corners_false_center_accuracy():
    tr = SheetTransform(
        [
            GCP(0.0, 0.0, 0.0, 1500.0, "manual"),
            GCP(500.0, 0.0, 1500.0, 1500.0, "manual"),
            GCP(0.0, 500.0, 0.0, 0.0, "manual"),
            GCP(500.0, 500.0, 1500.0, 0.0, "manual"),
        ],
        1.0,
    )
    sh_ink = np.zeros((500, 500), dtype=np.uint8)
    sh_l6 = np.zeros((500, 500, 6), dtype=np.uint8)
    yy, xx = np.meshgrid(np.arange(500, dtype=np.float32), np.arange(500, dtype=np.float32), indexing="ij")
    px_t, py_t = tr.to_pixel(np.array([[890.0, 665.0]]))[0]
    sh_ink[:] = np.clip(np.round(np.exp(-((xx - px_t) ** 2 + (yy - py_t) ** 2) / (2.0 * 2.5 ** 2)) * 255.0), 0, 255).astype(np.uint8)
    sh_l6[..., 4] = sh_ink

    c7 = arrow.extract_arrow_crop_7ch(sh_ink, sh_l6, tr, 750.0, 750.0, out_size=arrow.ARROW_RAW_SIZE)
    assert c7.shape == (arrow.ARROW_IN_CH, arrow.ARROW_RAW_SIZE, arrow.ARROW_RAW_SIZE)
    mid = (arrow.ARROW_RAW_SIZE - 1) * 0.5
    rr, cc = np.meshgrid(np.arange(arrow.ARROW_RAW_SIZE, dtype=np.float32), np.arange(arrow.ARROW_RAW_SIZE, dtype=np.float32), indexing="ij")
    for ch in (0, 5):
        w = c7[ch].astype(np.float64)
        gx = ((cc * w).sum() / w.sum() - mid) * arrow.ARROW_FT_PER_PX
        gy = (mid - (rr * w).sum() / w.sum()) * arrow.ARROW_FT_PER_PX
        assert abs(gx - 140.0) <= 0.75 and abs(gy - (-85.0)) <= 0.75


def test_arrownet_forward_tta4_rotational_equivariance():
    tip_x, tip_y = 120.0, -72.0
    src_x, src_y = -60.0, 96.0
    S = arrow.ARROW_IN_SIZE
    rr, cc = np.meshgrid(np.arange(S, dtype=np.float32), np.arange(S, dtype=np.float32), indexing="ij")
    mid = (S - 1) * 0.5
    x = torch.zeros((1, arrow.ARROW_IN_CH, S, S), dtype=torch.float32)
    x[0, 0] = torch.from_numpy(np.exp(-((cc - (mid + tip_x / 3.0)) ** 2 + (rr - (mid - tip_y / 3.0)) ** 2) / (2.0 * 2.5 ** 2)))
    x[0, 1] = torch.from_numpy(np.exp(-((cc - (mid + src_x / 3.0)) ** 2 + (rr - (mid - src_y / 3.0)) ** 2) / (2.0 * 2.5 ** 2)))

    for n_tta in (2, 4):
        out_tta = _IdealArrowNet().forward_tta(x, n_tta=n_tta)[0].numpy()
        half_in = (S * 0.5) * arrow.ARROW_FT_PER_PX
        pks = arrow._decode_heatmap_peaks(out_tta, -half_in, half_in, loc_thr=-2.0)
        assert len(pks) == 1
        assert abs(pks[0]["tip_wx"] - tip_x) < 4.5 and abs(pks[0]["tip_wy"] - tip_y) < 4.5
        assert abs(pks[0]["src_wx"] - src_x) < 4.5 and abs(pks[0]["src_wy"] - src_y) < 4.5
    with pytest.raises(ValueError, match="n_tta"):
        _IdealArrowNet().forward_tta(x, n_tta=3)


def test_assign_arrows_to_codes_obb_tail_termination_dual_and_shadowing():
    wx_c = np.array([1000.0, 1400.0, 1000.0])
    wy_c = np.array([2000.0, 2000.0, 2000.0])
    bw_c = np.array([120.0, 100.0, 120.0])
    bh_c = np.array([50.0, 50.0, 50.0])
    ba_c = np.array([90.0, 0.0, 0.0])  # #0 is vertical (120 ft along Y, 50 ft along X)
    keep_c = np.array([True, True, False])  # #2 overlaps #0 but keep=False -> must not steal
    cals = [{"tau_ldr": 1.0, "b_ldr": 0.0}]
    arrs = [
        {"tip_wx": 1000.0, "tip_wy": 2160.0, "z_union": 2.0, "src_wx": 1010.0, "src_wy": 2050.0, "fold": 0},
        {"tip_wx": 1000.0, "tip_wy": 1840.0, "z_union": 3.5, "src_wx": 990.0, "src_wy": 1945.0, "fold": 0},  # higher z -> slot 0
        {"tip_wx": 1600.0, "tip_wy": 2150.0, "z_union": 4.0, "src_wx": 1520.0, "src_wy": 2000.0, "fold": 0},  # 70 ft past #1 edge -> rejected
        {"tip_wx": 1000.0, "tip_wy": 2160.0, "z_union": 5.0, "src_wx": float("nan"), "src_wy": 2000.0, "fold": 0},  # NaN -> rejected
    ]
    p_l, aft_l, t_ft, t_p = arrow.assign_arrows_to_codes(arrs, wx_c, wy_c, bw_c, bh_c, ba_c, cals, keep=keep_c)
    assert p_l[0] > 0.95 and t_p[0, 0] > t_p[0, 1] > 0.85 and t_p[0, 2] == 0.0
    assert abs(float(aft_l[0, 1]) - (-160.0)) < 1e-3 and abs(float(t_ft[0, 1, 1]) - 160.0) < 1e-3
    assert p_l[1] == 0.0 and p_l[2] == 0.0

    # Closer-center invalid tiny box (d_obb=41 ft) must not shadow valid wide box (d_obb=40 ft)
    p_sh, _, _, _ = arrow.assign_arrows_to_codes(
        [{"tip_wx": 1000.0, "tip_wy": 2200.0, "z_union": 3.0, "src_wx": 1000.0, "src_wy": 2000.0, "fold": 0}],
        np.array([1640.0, 1053.0]), np.array([2000.0, 2000.0]),
        np.array([1200.0, 24.0]), np.array([50.0, 50.0]), np.array([0.0, 0.0]), cals,
    )
    assert p_sh[0] > 0.90 and p_sh[1] == 0.0


def test_predict_sheet_arrows_empty_odd_dims_code_xy_and_model_count_guard():
    net = _IdealArrowNet()
    assert arrow.predict_sheet_arrows([net], np.zeros((16, 16, 7), np.uint8), 0.0, 100.0, torch.device("cpu")) == []
    with pytest.raises(ValueError, match="expected 1 or"):
        arrow.predict_sheet_arrows([net, net], np.zeros((64, 64, 7), np.uint8), 0.0, 200.0, torch.device("cpu"))

    w7 = np.zeros((261, 263, 7), dtype=np.uint8)
    w7[126:134, 126:134, 0] = 255
    w7[96:104, 96:104, 1] = 255
    pks = arrow.predict_sheet_arrows([net], w7, 0.0, 261 * 3.0, torch.device("cpu"), overlap_px=0, loc_thr=-2.0)
    assert len(pks) == 1 and pks[0]["tip_wx"] > 350.0
    assert arrow.predict_sheet_arrows([net], w7, 0.0, 261 * 3.0, torch.device("cpu"), overlap_px=0, loc_thr=-2.0, code_xy=np.empty((0, 2))) == []
    assert arrow.predict_sheet_arrows([net], w7, 0.0, 261 * 3.0, torch.device("cpu"), overlap_px=0, loc_thr=-2.0, code_xy=np.array([[9999.0, 9999.0]])) == []
    pks_near = arrow.predict_sheet_arrows([net], w7, 0.0, 261 * 3.0, torch.device("cpu"), overlap_px=0, loc_thr=-2.0, code_xy=np.array([[300.0, 480.0]]))
    assert len(pks_near) == 1 and abs(pks_near[0]["tip_wx"] - pks[0]["tip_wx"]) < 1e-4

    # Overlap ramp blending (tile_px=256, overlap_px=64 -> 2x2 overlapping tiles) + 4-fold model routing finds exact peak without splitting
    pks_ov = arrow.predict_sheet_arrows(
        [net, net, net, net], w7, 0.0, 261 * 3.0, torch.device("cpu"),
        tile_px=256, overlap_px=64, loc_thr=-2.0,
    )
    assert len(pks_ov) == 1 and abs(pks_ov[0]["tip_wx"] - pks[0]["tip_wx"]) < 4.5 and abs(pks_ov[0]["tip_wy"] - pks[0]["tip_wy"]) < 4.5

    # Spatial-hash NMS in `_decode_heatmap_peaks`: non-finite guard, nms_ft <= 0, and randomized parity vs brute-force Euclidean NMS
    hm_inf = np.full((4, 16, 16), -10.0, dtype=np.float32)
    hm_inf[0, 5, 5] = float("inf")
    hm_inf[0, 10, 10] = 3.0
    pks_inf = arrow._decode_heatmap_peaks(hm_inf, 6000000.0, 2110000.0, loc_thr=0.0, nms_ft=36.0)
    assert len(pks_inf) == 1 and abs(pks_inf[0]["tip_loc"] - 3.0) < 1e-5
    hm_flat = np.full((4, 16, 16), -10.0, dtype=np.float32)
    hm_flat[0, 6, 6] = 4.0; hm_flat[0, 6, 8] = 3.0
    assert len(arrow._decode_heatmap_peaks(hm_flat, 0.0, 192.0, loc_thr=0.0, nms_ft=-36.0)) == 2
    assert len(arrow._decode_heatmap_peaks(hm_flat, 0.0, 192.0, loc_thr=0.0, nms_ft=0.0)) == 2

    rng_nms = np.random.default_rng(17)
    hm_r = np.full((4, 48, 48), -10.0, dtype=np.float32)
    hm_r[0, 1:47:2, 1:47:2] = rng_nms.uniform(-1.0, 6.0, size=(23, 23)).astype(np.float32)
    pks_hash = arrow._decode_heatmap_peaks(hm_r, 5979300.0, 2124100.0, loc_thr=0.5, nms_ft=36.0)
    pks_all = arrow._decode_heatmap_peaks(hm_r, 5979300.0, 2124100.0, loc_thr=0.5, nms_ft=0.0)
    bf_kept: list[dict] = []
    for cand in pks_all:
        if not any(math.hypot(cand["tip_wx"] - k["tip_wx"], cand["tip_wy"] - k["tip_wy"]) < 36.0 for k in bf_kept):
            bf_kept.append(cand)
    assert len(pks_hash) == len(bf_kept) and all(
        abs(a["tip_wx"] - b["tip_wx"]) < 1e-6 and abs(a["tip_wy"] - b["tip_wy"]) < 1e-6 for a, b in zip(pks_hash, bf_kept)
    )


def test_eval_oof_arrow_fold_rejects_wrong_direction_peaks():
    net = _IdealArrowNet()
    z_e, y_e, _, _, cnt_e = arrow.eval_oof_arrow_fold(net, [], torch.device("cpu"))
    assert len(z_e) == 0 and len(y_e) == 0 and cnt_e["gt_total"] == 0

    # Code at center (0, 0), predicted tip at (+180, 0), GT arrow points (-180, 0) -> must score as y=0 (FP)
    bad_crop = np.zeros((arrow.ARROW_IN_CH, arrow.ARROW_IN_SIZE, arrow.ARROW_IN_SIZE), dtype=np.uint8)
    bad_crop[1, 122:134, 122:134] = 255
    bad_crop[0, 124:132, 184:192] = 255
    z_o, y_o, te_o, _, cnt_o = arrow.eval_oof_arrow_fold(
        net,
        [{"fov_ft": 768.0, "crop7": bad_crop, "arrows": [(-180.0, 0.0, 0.0, 0.0)]}],
        torch.device("cpu"),
    )
    assert len(te_o) == 0 and cnt_o["gt_total"] == 1 and cnt_o["gt_matched"] == 0 and cnt_o["neg_cand"] == 1
    assert not (y_o == 1.0).any() and float(z_o[y_o == 0.0].max()) > 0.0


def test_prep_arrow_batch_masks_edge_clipped_arrow_skirt():
    """An arrow whose transformed tip falls just outside the 768x768 ft crop window must mask its
    36-ft skirt out of `loc_m` and `cls_m` instead of turning the visible tip tail into hard negatives."""
    class _FixedRng:
        def uniform(self, lo, hi, size=None):
            # Zero rotation, unit scale (1.0), zero shift
            val = 1.0 if lo > 0.5 else 0.0
            return np.full(size, val, dtype=np.float64)

        def choice(self, a, size=None):
            return np.ones(size, dtype=np.float64)

    # Tip at (+390, 0): 6 ft outside half_out = 384 ft -> clipped, skirt covers cells within 36 ft of (390, 0)
    clipped_item = {
        "id": "e0", "fold": 0, "fov_ft": 900.0,
        "crop7": np.zeros((7, arrow.ARROW_RAW_SIZE, arrow.ARROW_RAW_SIZE), np.uint8),
        "arrows": [(390.0, 0.0, 260.0, 0.0)],
        "exhaustive": True,
    }
    clean_item = {**clipped_item, "arrows": []}
    *_, y_loc, loc_m, y_cls, cls_m, _, _ = arrow._prep_arrow_batch_cpu([clipped_item, clean_item], _FixedRng())
    # Right-edge center cell (row 31/32, col 63 -> x=+378 ft, dist=12 ft <= 36 ft) must be masked out (0.0),
    # while clean_item at the exact same cell stays supervised (1.0)!
    assert loc_m[0, 31, 63] == 0.0 and cls_m[0, 31, 63] == 0.0
    assert loc_m[1, 31, 63] == 1.0 and cls_m[1, 31, 63] == 1.0
    assert float(y_loc[0].max()) == 0.0 and float(y_cls[0].max()) == 0.0


def test_arrow_losses_and_two_step_cpu_train_update_all_head_channels():
    # Geometry invariant: zero corner clipping at worst-case shift (100 ft) + scale (0.86) + 45 deg rotation
    raw_half_ft = arrow.ARROW_RAW_SIZE * 0.5 * arrow.ARROW_FT_PER_PX
    in_half_ft = arrow.ARROW_IN_SIZE * 0.5 * arrow.ARROW_FT_PER_PX
    assert 100.0 * math.sqrt(2.0) + math.sqrt(2.0) * in_half_ft / 0.86 < raw_half_ft

    # Focal losses remain finite on all-negative batches and backpropagate strongly on single positives
    tl_neg = torch.full((2, 8, 8), -18.0, requires_grad=True)
    m_ones = torch.ones_like(tl_neg)
    assert torch.isfinite(arrow.centernet_focal_loss(tl_neg, torch.zeros_like(tl_neg), m_ones))
    assert torch.isfinite(arrow.disk_focal_bce(tl_neg, torch.zeros_like(tl_neg), m_ones))
    tl_pos = torch.full((1, 8, 8), -20.0, requires_grad=True)
    gt1 = torch.zeros_like(tl_pos)
    gt1[0, 3, 4] = 1.0
    loss1 = arrow.centernet_focal_loss(tl_pos, gt1, torch.ones_like(tl_pos)) + arrow.disk_focal_bce(tl_pos, gt1, torch.ones_like(tl_pos))
    loss1.backward()
    assert torch.isfinite(loss1) and float(tl_pos.grad[0, 3, 4]) < -1.0

    # Channel guard + 2-step CPU real-crop training with non-zero ink verifies real gradients update all 4 head channels
    # (non-zero input is essential so head.weight.grad != 0 instead of merely triggering AdamW weight decay!).
    an = arrow.ArrowNet(in_ch=arrow.ARROW_IN_CH, width=8)
    with pytest.raises(ValueError, match="expected"):
        an(torch.zeros((1, 5, 64, 64)))
    h_before = an.head.weight.detach().clone()
    ink_c7 = np.zeros((arrow.ARROW_IN_CH, arrow.ARROW_RAW_SIZE, arrow.ARROW_RAW_SIZE), dtype=np.uint8)
    mid_r = arrow.ARROW_RAW_SIZE // 2
    ink_c7[:, mid_r - 80 : mid_r + 80, mid_r - 80 : mid_r + 80] = 180
    ex_syn = [
        {"id": "p0", "fold": 1, "fov_ft": 768.0, "crop7": ink_c7, "arrows": [(80.0, -40.0, -30.0, 20.0)], "exhaustive": True},
        {"id": "n0", "fold": 1, "fov_ft": 768.0, "crop7": ink_c7, "arrows": [], "exhaustive": True},
    ]
    # Also verify `_upload_and_warp_arrow_batch` aligns the warped image impulse with the target tip coordinates (catches -py_ft sign flips)
    tip_c7 = np.zeros((arrow.ARROW_IN_CH, arrow.ARROW_RAW_SIZE, arrow.ARROW_RAW_SIZE), dtype=np.uint8)
    tip_r = int(round((arrow.ARROW_RAW_SIZE - 1) * 0.5 - (-40.0) / arrow.ARROW_FT_PER_PX))
    tip_c = int(round((arrow.ARROW_RAW_SIZE - 1) * 0.5 + 80.0 / arrow.ARROW_FT_PER_PX))
    tip_c7[0, tip_r - 3 : tip_r + 4, tip_c - 3 : tip_c + 4] = 255
    x_w, y_loc_w, _, _, _, _, _ = arrow._sample_arrow_batch(
        [{"id": "a0", "fold": 1, "fov_ft": 768.0, "crop7": tip_c7, "arrows": [(80.0, -40.0, 0.0, 0.0)], "exhaustive": True}],
        np.random.default_rng(7), torch.device("cpu"),
    )
    hr_t, hc_t = divmod(int(y_loc_w[0].argmax()), arrow.ARROW_HM_SIZE)
    ir_t, ic_t = divmod(int(x_w[0, 0].argmax()), arrow.ARROW_IN_SIZE)
    assert abs(ir_t / arrow.ARROW_HM_STRIDE - hr_t) <= 1.5 and abs(ic_t / arrow.ARROW_HM_STRIDE - hc_t) <= 1.5

    arrow._train_one_arrow_fold(an, ex_syn, [], val_fold=0, dev=torch.device("cpu"), steps=2, rng=np.random.default_rng(31))
    for ch_h in range(4):
        delta = float((an.head.weight[ch_h].detach() - h_before[ch_h]).abs().max())
        assert delta > 1e-4, f"dense head ch {ch_h} barely moved ({delta:.2e}); expected real gradient > 1e-4"


def test_committed_arrow_crops_have_zero_overlap_with_arrow_benchmark():
    """Verify the actual committed `arrow_crops.csv` training windows never overlap any labeled
    `arrow_benchmark.csv` point on the same `(series, sheet)`."""
    root = Path(__file__).resolve().parents[1] / "inputs" / "hand-labels-training"
    bench = []
    with (root / "arrow_benchmark.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            if str(r.get("status", "")).strip() in ("leader", "none", "not_a_code"):
                bench.append((str(r["series"]).strip(), str(r["sheet"]).strip(), float(r["wx"]), float(r["wy"]), r["id"]))
    assert len(bench) > 0

    overlaps = []
    with (root / "arrow_crops.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            if str(r.get("status", "")).strip() != "ok":
                continue
            ser, sh = str(r["series"]).strip(), str(r["sheet"]).strip()
            wx, wy = float(r["wx"]), float(r["wy"])
            half = 0.5 * float(r.get("fov_ft") or 768.0)
            for bs, bsh, bwx, bwy, bid in bench:
                if bs == ser and bsh == sh and abs(bwx - wx) <= half and abs(bwy - wy) <= half:
                    overlaps.append((r["id"], bid))
    assert overlaps == [], f"arrow_crops.csv overlaps frozen benchmark: {overlaps[:5]}"


def test_arrow_benchmark_lookup_and_metrics_single_and_multi_arrow(tmp_path, monkeypatch):
    # 1. `_lookup_parcel_codes`: exact parcel, near-border fallback (<=16 ft), far street, OOB, NaN
    lot_r = np.full((20, 20), -1, dtype=np.int32)
    lot_r[8:12, 8:12] = 0
    grown_r = np.zeros((20, 20), dtype=np.int32)
    tbl = np.array(["RH-2"], dtype=object)
    pts_w = grid.to_map(np.array([[10.5, 10.5], [13.5, 10.5], [18.5, 18.5], [-5.0, 10.5]]))
    exact, near, li = arrow_benchmark._lookup_parcel_codes(
        np.append(pts_w[:, 0], np.nan), np.append(pts_w[:, 1], np.nan), lot_r, grown_r, tbl, near_px=4,
    )
    assert exact.tolist() == ["RH-2", "", "", "", ""]
    assert near.tolist() == ["RH-2", "RH-2", "", "", ""]
    assert li.tolist() == [0, -1, -1, -1, -1]

    # 2. `benchmark_human_arrows`: filters by keep_print_mask, separates codes_only vs not_a_code, strips whitespace
    ser = "2000-digital-zoning"
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    pdir = paths.zonereader_dir(ser) / "prints"
    ldir = paths.zonereader_dir(ser) / "codenet"
    pdir.mkdir(parents=True); ldir.mkdir(parents=True)
    pd.DataFrame({
        "sheet": ["sh1"] * 5,
        "x": [1000.0, 1005.0, 2000.0, 3000.0, 4000.0],
        "y": [1000.0, 1000.0, 2000.0, 3000.0, 4000.0],
    }).to_parquet(pdir / "prints.parquet", index=False)
    np.savez(
        ldir / "scores.npz",
        p_not=np.array([0.05, 0.95, 0.05, 0.05, 0.05], dtype=np.float32),  # row 1 rejected -> must not shadow row 0
        top_code=np.array(["RM-1", "RM-1", "P", "RH-2", "NC-1"]),
        p_leader=np.array([0.90, 0.00, 0.80, 0.10, 0.20], dtype=np.float32),
        arrow_ft=np.array([[100.0, 0.0], [0.0, 0.0], [50.0, 50.0], [0.0, 0.0], [90.0, 10.0]], dtype=np.float32),
    )
    bcsv = tmp_path / "arrow_benchmark.csv"
    with bcsv.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "series", "sheet", "wx", "wy", "code", "stratum", "status", "dx_ft", "dy_ft"])
        w.writeheader()
        w.writerow({"id": "a1", "series": ser, "sheet": "sh1", "wx": 1004.0, "wy": 1000.0, "code": "RM-1", "stratum": "exhaustive_sheet", "status": " leader ", "dx_ft": " 110.0 ", "dy_ft": "0.0"})
        w.writerow({"id": "a2", "series": ser, "sheet": "sh1", "wx": 2000.0, "wy": 2000.0, "code": "P", "stratum": "flagged_audit", "status": "not_a_code", "dx_ft": "", "dy_ft": ""})
        w.writerow({"id": "a3", "series": ser, "sheet": "sh1", "wx": 3000.0, "wy": 3000.0, "code": "RH-2", "stratum": "exhaustive_sheet", "status": "none", "dx_ft": "", "dy_ft": ""})
        w.writerow({"id": "a4", "series": ser, "sheet": "sh1", "wx": 4000.0, "wy": 4000.0, "code": "NC-1", "stratum": "missed_outside", "status": "leader", "dx_ft": 90.0, "dy_ft": 10.0})
    rep = arrow_benchmark.benchmark_human_arrows(csv_path=bcsv)
    assert rep["n_labeled"] == 4 and rep["n_matched"] == 4 and rep["n_not_a_code"] == 1
    assert rep["overall"]["tp"] == 1 and rep["overall"]["fp"] == 1 and rep["overall"]["fn"] == 1
    assert rep["overall_codes_only"]["tp"] == 1 and rep["overall_codes_only"]["fp"] == 0 and rep["overall_codes_only"]["fn"] == 1
    assert rep["overall"]["tip_p50_tp_ft"] == 10.0 and rep["overall"]["tip_within_50ft_tp"] == 1.0
    assert set(rep["by_stratum"].keys()) == {"exhaustive_sheet", "flagged_audit", "missed_outside"}
    assert len(rep["worst_fps"]) == 1 and rep["worst_fps"][0]["id"] == "a2" and rep["worst_fps"][0]["status"] == "not_a_code"
    assert len(rep["worst_fns"]) == 1 and rep["worst_fns"][0]["id"] == "a4"

    # 3. Multi-arrow one-to-one recall, symmetric extra_tip_fps, single-tip primary error purity, & multi-tip parcel_hit
    ser2 = "1996-2000-zoning"
    pdir2 = paths.zonereader_dir(ser2) / "prints"
    ldir2 = paths.zonereader_dir(ser2) / "codenet"
    lotdir2 = paths.zonereader_dir(ser2) / "lots"
    pdir2.mkdir(parents=True); ldir2.mkdir(parents=True); lotdir2.mkdir(parents=True)
    g_xy0, g_xy1, g_xy2 = grid.to_map(np.array([[10.5, 10.5], [20.5, 10.5], [10.5, 20.5]]))
    grown2 = np.full((32, 32), -1, dtype=np.int32)
    grown2[10, 10] = 0; grown2[10, 20] = 1; grown2[20, 10] = 2
    np.savez(lotdir2 / "lots.npz", grown=grown2)
    dx1, dy1 = float(g_xy1[0] - g_xy0[0]), float(g_xy1[1] - g_xy0[1])
    dx2, dy2 = float(g_xy2[0] - g_xy0[0]), float(g_xy2[1] - g_xy0[1])
    pd.DataFrame({"sheet": ["sh1", "sh2", "sh3", "sh4", "sh5"], "x": [float(g_xy0[0])] * 5, "y": [float(g_xy0[1])] * 5}).to_parquet(pdir2 / "prints.parquet", index=False)
    np.savez(
        ldir2 / "scores.npz",
        p_not=np.array([0.05] * 5, dtype=np.float32),
        top_code=np.array(["RH-3", "RH-2", "RH-1", "RM-2", "NC-1"]),
        p_leader=np.array([0.92, 0.85, 0.10, 0.90, 0.90], dtype=np.float32),
        arrow_ft=np.array([[300.0, 300.0], [np.nan, np.nan], [0.0, 0.0], [0.0, 0.0], [200.0, 0.0]], dtype=np.float32),
        arrow_tips_ft=np.array([
            [[300.0, 300.0], [dx1, dy1], [0.0, 0.0]],   # slot0=WRONG, slot1=HIT -> symmetric extra_tip_fps = 1
            [[np.nan, np.nan], [dx2, dy2], [0.0, 0.0]],  # slot0=NaN, slot1=HIT -> parcel_hit still checks slot1
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],        # TN negative
            [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],        # 1 tip at midpoint of two GT tips 70 ft apart -> matches 1 of 2
            [[200.0, 0.0], [0.0, 0.0], [0.0, 0.0]],      # single-tip item: primary err 200 ft (not masked by FP slot1 at 0,0!)
        ], dtype=np.float32),
        arrow_tips_p=np.array([
            [0.92, 0.80, 0.01], [0.85, 0.80, 0.01], [0.10, 0.01, 0.01], [0.90, 0.01, 0.01], [0.90, 0.65, 0.01],
        ], dtype=np.float32),
    )
    bcsv2 = tmp_path / "arrow_bench_sym.csv"
    with bcsv2.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "series", "sheet", "wx", "wy", "code", "stratum", "status", "dx_ft", "dy_ft", "extra_tips"])
        w.writeheader()
        w.writerow({"id": "s1", "series": ser2, "sheet": "sh1", "wx": float(g_xy0[0]), "wy": float(g_xy0[1]), "code": "RH-3", "stratum": "exhaustive_sheet", "status": "leader", "dx_ft": dx1, "dy_ft": dy1, "extra_tips": f"{dx2:.2f},{dy2:.2f};nan,inf"})
        w.writerow({"id": "s2", "series": ser2, "sheet": "sh2", "wx": float(g_xy0[0]), "wy": float(g_xy0[1]), "code": "RH-2", "stratum": "exhaustive_sheet", "status": "leader", "dx_ft": dx1, "dy_ft": dy1, "extra_tips": f"{dx2:.2f},{dy2:.2f}"})
        w.writerow({"id": "s3", "series": ser2, "sheet": "sh3", "wx": float(g_xy0[0]), "wy": float(g_xy0[1]), "code": "RH-1", "stratum": "exhaustive_sheet", "status": "none", "dx_ft": "", "dy_ft": "", "extra_tips": ""})
        w.writerow({"id": "s4", "series": ser2, "sheet": "sh4", "wx": float(g_xy0[0]), "wy": float(g_xy0[1]), "code": "RM-2", "stratum": "all", "status": "leader", "dx_ft": -35.0, "dy_ft": 0.0, "extra_tips": "35.0,0.0"})
        w.writerow({"id": "s5", "series": ser2, "sheet": "sh5", "wx": float(g_xy0[0]), "wy": float(g_xy0[1]), "code": "NC-1", "stratum": "single", "status": "leader", "dx_ft": 0.0, "dy_ft": 0.0, "extra_tips": ""})
    rep2 = arrow_benchmark.benchmark_human_arrows(csv_path=bcsv2)
    assert rep2["multi_arrow"] == {
        "items": 3, "gt_tips": 6, "matched_tips_50ft": 3, "tip_recall": 0.5,
        "extra_tip_preds": 2, "extra_tip_fps": 2,
    }
    assert rep2["by_stratum"]["single"]["tip_p50_tp_ft"] == 200.0
    assert rep2["by_stratum"]["exhaustive_sheet"]["prev_weighted_precision_at_0.50"] == 1.0
    assert rep2["by_stratum"]["exhaustive_sheet"]["prev_weighted_f1_at_0.50"] == 1.0
    assert rep2["overall"]["tip_parcel_hit_all_pos"] == round(2.0 / 3.0, 4)
