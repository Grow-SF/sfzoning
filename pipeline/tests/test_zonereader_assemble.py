"""Breakage-detecting tests for Bayesian hierarchical wall-bounded region assembly (`sfzmaps.zonereader.assemble`)."""
from __future__ import annotations

import numpy as np
import pytest

from sfzmaps.zonereader import assemble, labels, runs


def test_assemble_seals_wall_crack_and_never_floods_adjacent_district():
    """A 10-lot district (`28-X`) separated from a 10-lot `40-X` district by 9 strong walls (+2.5) and
    1 cracked wall (-1.5) must NEVER be flooded by `40-X`: average-linkage sees the entire 10-edge border
    (mean +2.1 >> merge_cutoff) and keeps both districts intact."""
    # Two 2x5 strips (lots 0..9 = 40-X, lots 10..19 = 28-X) touching along 10 cross-border edges
    edges_a, edges_b, odds = [], [], []
    for base in (0, 10):
        for r in range(2):
            for c in range(5):
                u = base + r * 5 + c
                if c + 1 < 5:
                    edges_a.append(u); edges_b.append(u + 1); odds.append(-6.0)
                if r + 1 < 2:
                    edges_a.append(u); edges_b.append(u + 5); odds.append(-6.0)
    # 10 border edges between strip 0 (lots 5..9) and strip 1 (lots 10..14), plus diagonal touches:
    # 9 strong walls (+2.5) and 1 crack (-1.5)!
    for k in range(5):
        edges_a.append(5 + k); edges_b.append(10 + k); odds.append(-1.5 if k == 2 else 2.5)
        if k + 1 < 5:
            edges_a.append(5 + k); edges_b.append(11 + k); odds.append(2.5)
    # Extra border edge so 9 walls + 1 crack
    edges_a.append(6); edges_b.append(10); odds.append(2.5)

    # 40-X has 2 strong prints (lots 0, 4); 28-X has 1 print (lot 17)
    rd = labels.Readings(
        lot=np.array([0, 4, 17], dtype=np.int64),
        code=np.array([0, 0, 1], dtype=np.int64),
        trust=np.array([0.90, 0.90, 0.65]),
        label=np.array([0, 1, 2], dtype=np.int64),
        far=np.array([False, False, False]),
        names=["40-X", "28-X"],
    )
    pred, post, reg, names = assemble.assemble_quarter_regions(
        20, np.array(edges_a), np.array(edges_b), np.array(odds), rd, log=lambda *_: None,
    )
    out = np.asarray(names)[pred]
    assert np.all(out[:10] == "40-X")
    assert np.all(out[10:] == "28-X")
    assert reg[0] != reg[10]


def test_assemble_marks_unlabeled_bounded_district_unknown_instead_of_flooding():
    """A walled district with ZERO printed labels inside it must be assigned `UNKNOWN`, never flooded by `40-X`."""
    edges_a = np.array([0, 1, 3, 4, 1, 2])
    edges_b = np.array([1, 2, 4, 5, 4, 5])
    # Lots {0,1,2} interior (-6), lots {3,4,5} interior (-6), wall (+3.0) between them
    odds = np.array([-6.0, -6.0, -6.0, -6.0, 3.0, 3.0])
    rd = labels.Readings(
        lot=np.array([0], dtype=np.int64),
        code=np.array([0], dtype=np.int64),
        trust=np.array([0.92]),
        label=np.array([0], dtype=np.int64),
        far=np.array([False]),
        names=["40-X"],
    )
    pred, post, _, names = assemble.assemble_quarter_regions(6, edges_a, edges_b, odds, rd, log=lambda *_: None)
    out = np.asarray(names)[pred]
    assert np.all(out[:3] == "40-X")
    assert np.all(out[3:] == assemble.UNKNOWN_CODE)
    assert np.all(post[3:] == 0.0)


def test_assemble_allows_same_code_across_false_wall_without_repulsion():
    """Two adjacent districts separated by a false wall (e.g. a highway) that both have `40-X` prints
    must both receive `40-X` cleanly (zero repulsion)."""
    edges_a = np.array([0, 2, 1])
    edges_b = np.array([1, 3, 2])
    odds = np.array([-6.0, -6.0, 4.0])  # false wall between lot 1 and lot 2
    rd = labels.Readings(
        lot=np.array([0, 3], dtype=np.int64),
        code=np.array([0, 0], dtype=np.int64),
        trust=np.array([0.85, 0.85]),
        label=np.array([0, 1], dtype=np.int64),
        far=np.array([False, False]),
        names=["40-X"],
    )
    pred, _, _, names = assemble.assemble_quarter_regions(4, edges_a, edges_b, odds, rd, log=lambda *_: None)
    assert np.all(np.asarray(names)[pred] == "40-X")


def test_assemble_rejects_final_with_walls_or_true_borders(tmp_path):
    with pytest.raises(ValueError, match="zonereader-assemble stage"):
        assemble.check_run(runs.FINAL_RUN, walls_dir=tmp_path)
    with pytest.raises(ValueError, match="zonereader-assemble stage"):
        assemble.check_run(runs.FINAL_RUN, true_borders=True)


def test_assemble_regions_handles_empty_readings_and_caps_multi_arrow_vote_mass():
    e_i = np.empty(0, dtype=np.int64)
    rd_e = labels.Readings(e_i, e_i, np.empty(0), e_i, np.empty(0, dtype=bool), [])
    pred, post, reg, names = assemble.assemble_quarter_regions(5, np.array([0]), np.array([1]), np.array([-1.0]), rd_e, log=lambda *_: None)
    assert names == [assemble.UNKNOWN_CODE] and np.all(pred == 0) and np.all(post == 0.0) and len(reg) == 5

    # Multi-arrow print 0 (RH-3, 0.95) pointing to lots 1 & 2 plus own lot 0 must cap total mass <= 1.0 * 0.95
    # when {0, 1, 2} merge so two 0.50 RM-2 prints (total 1.00) win instead of losing to uncapped 1.76 * 0.95.
    rd_m = labels.Readings(
        lot=np.array([0, 1, 2], dtype=np.int64),
        code=np.array([0, 1, 1], dtype=np.int64),
        trust=np.array([0.95, 0.50, 0.50], dtype=np.float64),
        label=np.array([0, 1, 2], dtype=np.int64),
        far=np.array([False, False, False], dtype=bool),
        names=["RH-3", "RM-2"],
    )
    opts_cap = {0: [(1, 0.90, False), (2, 0.85, False), (0, 0.10, True)]}
    pred_c, _, _, names_c = assemble.assemble_quarter_regions(
        3, np.array([0, 1], np.int32), np.array([1, 2], np.int32), np.array([-5.0, -5.0], np.float32),
        rd_m, options=opts_cap, log=lambda *_: None,
    )
    assert names_c[int(pred_c[1])] == "RM-2" and names_c[int(pred_c[2])] == "RM-2"

    # Street-split preserves full confidence in peak_by_lot; 0.50 arrow tip scales peak by 0.50
    rd_st = labels.Readings(
        lot=np.array([0, 1], np.int64), code=np.array([0, 0], np.int64),
        trust=np.array([0.90, 0.90]), label=np.array([0, 0], np.int64),
        far=np.array([False, True]), names=["RH-1"],
    )
    _, pk_st = assemble._collect_lot_votes(2, rd_st)
    assert abs(float(pk_st[0][0]) - 0.90) < 1e-6 and abs(float(pk_st[1][0]) - 0.90) < 1e-6
    rd_ar = labels.Readings(
        lot=np.array([0], np.int64), code=np.array([0], np.int64),
        trust=np.array([0.90]), label=np.array([0], np.int64),
        far=np.array([False]), names=["RH-1"],
    )
    _, pk_ar = assemble._collect_lot_votes(2, rd_ar, options={0: [(1, 0.50, False), (0, 0.50, True)]})
    assert abs(float(pk_ar[1][0]) - 0.45) < 1e-6


def test_apply_review_overrides_supports_district_zfill_block_and_duplicate_blklots():
    from sfzmaps.zonereader import reviews

    blklots = np.array(["0123001", "0123002", "0999001", "0999001", "0555001"])
    pred = np.zeros(5, dtype=np.int32)
    post = np.full(5, 0.5, dtype=np.float32)
    names = [assemble.UNKNOWN_CODE]
    cons = [
        reviews.ReviewConstraint(kind="block", target="123", code="RH-1"),
        reviews.ReviewConstraint(kind="blklot", target="0999001", code="C-2"),
        reviews.ReviewConstraint(kind="district", target="0555001;0123002", code="50-X"),
    ]
    out_p, out_po, out_names, n_rev = assemble._apply_review_overrides(pred, post, names, blklots, cons)
    out = np.asarray(out_names)[out_p]
    assert n_rev == 5
    assert out.tolist() == ["RH-1", "50-X", "C-2", "C-2", "50-X"]
    assert np.all(out_po == 1.0)


def test_assemble_conflict_barrier_and_arrow_options_and_deterministic_log():
    # Two adjacent lots with weak open edge (-2.0) holding conflicting confident labels must NOT merge
    # because the BHC Bayes factor raises the effective merge score above DEFAULT_MERGE_CUTOFF (-1.0).
    rd = labels.Readings(
        lot=np.array([0, 1], dtype=np.int64),
        code=np.array([0, 1], dtype=np.int64),
        trust=np.array([0.85, 0.85]),
        label=np.array([0, 1], dtype=np.int64),
        far=np.array([False, False]),
        names=["40-X", "65-A"],
    )
    logs1, logs2 = [], []
    p1, _, r1, n1 = assemble.assemble_quarter_regions(
        2, np.array([0]), np.array([1]), np.array([-2.0]), rd, log=logs1.append,
    )
    p2, _, _, _ = assemble.assemble_quarter_regions(
        2, np.array([0]), np.array([1]), np.array([-2.0]), rd, log=logs2.append,
    )
    assert np.asarray(n1)[p1].tolist() == ["40-X", "65-A"] and r1[0] != r1[1]
    assert logs1 == logs2 and "s;" not in logs1[0]  # byte-identical, no wall-clock timing

    # Arrow option routes a print sitting on lot 0 (40-X) into walled lot 1 (no on-parcel print)
    rd_arr = labels.Readings(
        lot=np.array([0], dtype=np.int64),
        code=np.array([0], dtype=np.int64),
        trust=np.array([0.90]),
        label=np.array([0], dtype=np.int64),
        far=np.array([False]),
        names=["130-E"],
    )
    opts = {0: [(1, 0.85, False), (0, 0.15, True)]}
    pa, _, _, na = assemble.assemble_quarter_regions(
        2, np.array([0]), np.array([1]), np.array([4.0]), rd_arr, options=opts, log=lambda *_: None,
    )
    assert np.asarray(na)[pa].tolist() == [assemble.UNKNOWN_CODE, "130-E"]

    # Street-printed label split 50/50 across facing lots (0, 1) with trust=0.60 (0.5*0.60=0.30 < DEFAULT_MIN_REGION_VOTE 0.35!)
    # must NEVER drop to UNKNOWN when bounded by walls, and its continuous BHC Bayes factor (~+0.29 for a 50/50
    # split 0.60 print vs 0.85 opposing print) protects lot 1 across a borderline edge (-1.1)!
    rd_st = labels.Readings(
        lot=np.array([0, 1, 2], dtype=np.int64),
        code=np.array([0, 0, 1], dtype=np.int64),
        trust=np.array([0.60, 0.60, 0.85]),
        label=np.array([0, 0, 1], dtype=np.int64),
        far=np.array([False, True, False]),
        names=["RH-1", "NC-1", "RH-2", "RH-3", "RM-1", "C-2", "M-1", "P"],
    )
    # Wall (+4.0) between 0 and 1; borderline edge (-1.1) between 1 and 2 -> 1 stays RH-1 (not UNKNOWN, not merged into 2!)
    ps, _, rs, ns = assemble.assemble_quarter_regions(
        3, np.array([0, 1]), np.array([1, 2]), np.array([4.0, -1.1]), rd_st, log=lambda *_: None,
    )
    assert np.asarray(ns)[ps].tolist() == ["RH-1", "RH-1", "NC-1"] and rs[1] != rs[2]
    # And when 0 and 1 merge, total vote mass of physical print 0 is conserved at 0.60 (not 1.75 * 0.60)
    votes, _ = assemble._collect_lot_votes(3, rd_st)
    assert abs(float(votes[0].sum() + votes[1].sum()) - 0.60) < 1e-6


def test_assemble_split_parcel_wormhole_never_merges_conflicting_districts():
    """Exact regression test for the 1960 Market St R-4/C-2 leak:
    two districts separated by solid walls (+3.5) bridged by a single unlabeled split parcel (W) with
    very open edges (-5.0 to R-4, -4.5 to C-2) plus 3 walls (+3.0) along its other faces must NEVER
    merge C-2 into R-4 (single-linkage premerge used to collapse W into R-4 and then flood C-2 before
    average-linkage saw the walls)."""
    # Lots 0..5 = R-4, lots 6..11 = C-2, lot 12 = unlabeled split-parcel wormhole
    edges_a, edges_b, odds = [], [], []
    # Open interiors inside R-4 (0..5) and C-2 (6..11)
    for base in (0, 6):
        for i in range(5):
            edges_a.append(base + i); edges_b.append(base + i + 1); odds.append(-5.5)
    # Solid walls between R-4 and C-2 (6 wall edges)
    for i in range(6):
        edges_a.append(i); edges_b.append(6 + i); odds.append(3.5)
    # Unlabeled split-parcel wormhole (lot 12): wide open to lot 5 (R-4) and lot 6 (C-2), plus 3 walls to R-4
    edges_a.extend([12, 12, 12, 12, 12])
    edges_b.extend([5, 6, 2, 3, 4])
    odds.extend([-5.0, -4.5, 3.0, 3.0, 3.0])

    rd = labels.Readings(
        lot=np.array([0, 2, 8], dtype=np.int64),
        code=np.array([0, 0, 1], dtype=np.int64),
        trust=np.array([0.87, 0.87, 0.73]),
        label=np.array([0, 1, 2], dtype=np.int64),
        far=np.array([False, False, False]),
        names=["R-4", "C-2", "R-1", "R-2", "R-3", "C-1", "M-1", "P"],
    )
    pred, _, reg, names = assemble.assemble_quarter_regions(
        13, np.array(edges_a), np.array(edges_b), np.array(odds), rd, log=lambda *_: None,
    )
    out = np.asarray(names)[pred]
    assert np.all(out[:6] == "R-4")
    assert np.all(out[6:12] == "C-2")
    assert reg[0] != reg[6]


def test_assemble_bayesian_merge_absorbs_stray_misread_and_respects_label_updates():
    """Continuous BHC merge must absorb a single stray misread print surrounded by open interior edges,
    while maintaining exact priority-queue ordering when an unlabeled region acquires a label mid-merge."""
    # Case 1: Lot 0 has a stray misread print (RH-2, 0.80) surrounded by 5 open (-5.0) edges into RH-1 (lots 1..5)
    edges_a = [0, 0, 0, 0, 0, 1, 2, 3, 4]
    edges_b = [1, 2, 3, 4, 5, 2, 3, 4, 5]
    odds = [-5.0] * len(edges_a)
    rd = labels.Readings(
        lot=np.array([0, 1, 3, 5], dtype=np.int64),
        code=np.array([1, 0, 0, 0], dtype=np.int64),
        trust=np.array([0.80, 0.90, 0.90, 0.90]),
        label=np.array([0, 1, 2, 3], dtype=np.int64),
        far=np.array([False, False, False, False]),
        names=["RH-1", "RH-2", "NC-1", "P"],
    )
    pred, _, _, names = assemble.assemble_quarter_regions(
        6, np.array(edges_a), np.array(edges_b), np.array(odds), rd, log=lambda *_: None,
    )
    assert np.all(np.asarray(names)[pred] == "RH-1")

    # Case 2: Unlabeled lot 1 connects to labeled lot 0 (R-4, edge -6.0) and labeled lot 2 (C-2, edge -2.2),
    # and lot 1 also connects to unlabeled lot 3 (edge -2.1) which connects to lot 0 (-6.0).
    # After 0 absorbs 1 (acquiring R-4), the stale (1, 2) edge at -2.2 must be re-evaluated with BHC(R-4, C-2)
    # and blocked instead of merging at its stale unlabeled score!
    rd2 = labels.Readings(
        lot=np.array([0, 2], dtype=np.int64),
        code=np.array([0, 1], dtype=np.int64),
        trust=np.array([0.92, 0.92]),
        label=np.array([0, 1], dtype=np.int64),
        far=np.array([False, False]),
        names=["R-4", "C-2", "R-1", "R-2", "R-3", "P"],
    )
    p2, _, r2, n2 = assemble.assemble_quarter_regions(
        4,
        np.array([0, 1, 1, 0]),
        np.array([1, 2, 3, 3]),
        np.array([-6.0, -2.2, -2.1, -6.0]),
        rd2,
        log=lambda *_: None,
    )
    out2 = np.asarray(n2)[p2]
    assert out2[0] == "R-4" and out2[1] == "R-4" and out2[3] == "R-4" and out2[2] == "C-2"
    assert r2[0] != r2[2]

    # Case 3 (conflict-easing refresh): lot 0 starts with misread C-2 (0.80) bordering lot 1 (R-4, 0.90)
    # across edge -2.0 (initially blocked: score = -0.727 >= -1.0, never pushed to heap). Lot 0 connects via
    # -5.0 edges to 3 genuine R-4 (0.90) lots (2, 3, 4). Once lot 0 absorbs them, its conflict with lot 1
    # disappears and the refresh loop must push and merge (0, 1).
    rd3 = labels.Readings(
        lot=np.array([0, 1, 2, 3, 4], dtype=np.int64),
        code=np.array([1, 0, 0, 0, 0], dtype=np.int64),
        trust=np.array([0.80, 0.90, 0.90, 0.90, 0.90]),
        label=np.array([0, 1, 2, 3, 4], dtype=np.int64),
        far=np.array([False, False, False, False, False]),
        names=["R-4", "C-2", "R-1", "R-2", "R-3", "C-1", "M-1", "P"],
    )
    p3, _, r3, n3 = assemble.assemble_quarter_regions(
        5,
        np.array([0, 0, 0, 0, 2, 3]),
        np.array([1, 2, 3, 4, 3, 4]),
        np.array([-2.0, -5.0, -5.0, -5.0, -5.0, -5.0]),
        rd3,
        log=lambda *_: None,
    )
    assert np.all(np.asarray(n3)[p3] == "R-4") and len(set(r3.tolist())) == 1


def test_assemble_deduplicates_multi_arrow_and_street_split_nll_and_validates_bf_weight():
    """Merging multiple tips of a single multi-arrow print or two halves of a street-split print must NEVER
    inflate the BHC conflict Bayes factor beyond a single physical print; `bf_weight=0` disables the barrier
    and negative `bf_weight` raises `ValueError`."""
    vocab20 = [f"Z{i}" for i in range(20)]

    # 1. Multi-arrow misread (print 0: Z1 @ 0.90 spanning lots 0..3 with tips 0.90, 0.85, 0.85, stay 0.10)
    # bordering 2 genuine Z0 @ 0.90 prints (lots 4, 5) across 3 open edges (-4.0).
    # Without per-print NLL capping, bf inflates 3.2x (7.37 -> score +0.26 >= -1.0, blocking merge!);
    # capped to 1 physical print, bf = 2.30 -> score = -4.0 + 2.30 / sqrt(3) = -2.67 < -1.0 (absorbs cleanly!).
    rd_ma = labels.Readings(
        lot=np.array([0, 4, 5], dtype=np.int64),
        code=np.array([1, 0, 0], dtype=np.int64),
        trust=np.array([0.90, 0.90, 0.90]),
        label=np.array([0, 1, 2], dtype=np.int64),
        far=np.array([False, False, False]),
        names=vocab20,
    )
    opts_ma = {0: [(1, 0.90, False), (2, 0.85, False), (3, 0.85, False), (0, 0.10, True)]}
    ea = [0, 1, 2, 4, 1, 2, 3]
    eb = [1, 2, 3, 5, 4, 4, 5]
    lo = [-6.0, -6.0, -6.0, -6.0, -4.0, -4.0, -4.0]
    p_ma, _, r_ma, n_ma = assemble.assemble_quarter_regions(
        6, np.array(ea), np.array(eb), np.array(lo), rd_ma, options=opts_ma, log=lambda *_: None,
    )
    assert np.all(np.asarray(n_ma)[p_ma] == "Z0") and len(set(r_ma.tolist())) == 1

    # 2. Merged 50/50 street-split print (q=0.60 across lots 0, 1) must have the exact same BHC conflict
    # as a single unsplit q=0.60 print (bf ≈ 0.713 at K=20, NOT K^2-inflated 1.192):
    # across edge -2.0 against opposing Z1 @ 0.85 (lot 2), -2.0 + 0.713 = -1.29 < -1.0 -> merges cleanly.
    rd_sp = labels.Readings(
        lot=np.array([0, 1, 2], dtype=np.int64),
        code=np.array([0, 0, 1], dtype=np.int64),
        trust=np.array([0.60, 0.60, 0.85]),
        label=np.array([0, 0, 1], dtype=np.int64),
        far=np.array([False, True, False]),
        names=vocab20,
    )
    p_sp, _, r_sp, _ = assemble.assemble_quarter_regions(
        3, np.array([0, 1]), np.array([1, 2]), np.array([-6.0, -2.0]), rd_sp, log=lambda *_: None,
    )
    assert r_sp[0] == r_sp[2]

    # 3. `bf_weight=0.0` disables conflict barrier; negative `bf_weight` raises ValueError
    rd_cf = labels.Readings(
        lot=np.array([0, 1], dtype=np.int64),
        code=np.array([0, 1], dtype=np.int64),
        trust=np.array([0.90, 0.90]),
        label=np.array([0, 1], dtype=np.int64),
        far=np.array([False, False]),
        names=vocab20,
    )
    _, _, r_no_bf, _ = assemble.assemble_quarter_regions(
        2, np.array([0]), np.array([1]), np.array([-2.0]), rd_cf, bf_weight=0.0, log=lambda *_: None,
    )
    assert r_no_bf[0] == r_no_bf[1]
    with pytest.raises(ValueError, match="bf_weight"):
        assemble.assemble_quarter_regions(2, np.array([0]), np.array([1]), np.array([-2.0]), rd_cf, bf_weight=-0.1)


def test_published_majority_never_floods_unknown_district_from_neighbor():
    from shapely.geometry import box
    from sfzmaps.districts import solved

    # Lot 0 is RH-1, lot 1 is UNKNOWN (walled unlabeled district), lot 2 has no overlap (should take nearest coded RH-1)
    table = [box(0, 0, 10, 10), box(10, 0, 20, 10)]
    codes = np.array(["RH-1", "UNKNOWN"])
    lots = [box(0, 0, 10, 10), box(10, 0, 20, 10), box(25, 0, 35, 10)]
    out, how, _ = solved._majority(lots, table, codes, None)
    assert out.tolist() == ["RH-1", "UNKNOWN", "RH-1"]
    assert how.tolist() == ["area", "area", "nearest"]


def test_assemble_never_bleeds_across_unmapped_missing_sheet_gap(tmp_path, monkeypatch):
    """Unmapped parcels (`lot_mapped == False`, e.g. missing sheet) must stay UNKNOWN, strip stray readings,
    NEVER conduct a flood between mapped districts, and NEVER pollute adjacent eras via `temporal.blend_walls`."""
    import cv2
    from sfzmaps.zonereader import city as city_mod, lots as lots_mod, paths, runs

    # 1. Verify `_load_lot_mapped` loads `page/sheets.png` + `lots.load_lots()` cleanly and handles missing/mismatch
    ser = "1996-2000-zoning"
    monkeypatch.setattr(paths, "ZONEREADER_ROOT", tmp_path)
    monkeypatch.setattr(paths, "SERIES", ser)
    page_dir = paths.zonereader_dir(ser) / "page"
    lots_dir = paths.zonereader_dir(ser) / "lots"
    page_dir.mkdir(parents=True)
    lots_dir.mkdir(parents=True)
    monkeypatch.setattr(paths, "PAGE_DIR", page_dir)
    monkeypatch.setattr(paths, "LOTS_DIR", lots_dir)
    lot_ras = np.array([[0, 0, 1, 1], [0, 0, 1, 1], [3, 3, 2, 2], [3, 3, 2, 2]], dtype=np.int32)
    np.savez(
        lots_dir / "lots.npz",
        lot=lot_ras, grown=lot_ras, pairs=lots_mod.neighbour_pairs(lot_ras, lot_ras),
        scored=np.ones(4, dtype=bool), known=np.ones(4, dtype=bool),
        quarter=np.zeros(4, dtype=np.int8), table=np.array([""] * 4),
    )
    assert assemble._load_lot_mapped(4) is None  # missing sheets.png -> None (with warning)
    cv2.imwrite(str(page_dir / "sheets.png"), np.ones((2, 2), dtype=np.uint8))
    assert assemble._load_lot_mapped(4) is None  # shape mismatch -> None (with warning)
    sh = np.zeros((4, 4), dtype=np.uint8)
    sh[:, :2] = 1
    cv2.imwrite(str(page_dir / "sheets.png"), sh)
    lm = assemble._load_lot_mapped(4)
    assert lm is not None and lm.tolist() == [True, False, False, True]

    # 2. Verify length mismatch guard in `assemble_quarter_regions`
    rd = labels.Readings(
        lot=np.array([0, 1, 3], dtype=np.int64),   # lot 1 is unmapped -> its stray reading must be stripped!
        code=np.array([0, 1, 1], dtype=np.int64),
        trust=np.array([0.95, 0.99, 0.95]),
        label=np.array([0, 2, 1], dtype=np.int64),
        far=np.array([False, False, False]),
        names=["RH-2", "P"],
    )
    a = np.array([0, 1, 2], dtype=np.int64)
    b = np.array([1, 2, 3], dtype=np.int64)
    odds = np.array([-6.0, -6.0, -6.0], dtype=np.float32)
    with pytest.raises(ValueError, match="lot_mapped"):
        assemble.assemble_quarter_regions(4, a, b, odds, rd, lot_mapped=np.ones(2, dtype=bool), log=lambda *_: None)

    # 3. Chain 0 - 1 - 2 - 3 where lots 1 & 2 are unmapped: stay UNKNOWN (even with stray reading on lot 1) & block flood
    pred, post, reg_id, names = assemble.assemble_quarter_regions(
        4, a, b, odds, rd, lot_mapped=lm, log=lambda *_: None,
    )
    assert np.asarray(names)[pred].tolist() == ["RH-2", assemble.UNKNOWN_CODE, assemble.UNKNOWN_CODE, "P"]
    assert post[1] == 0.0 and post[2] == 0.0 and reg_id[0] != reg_id[3]

    # 4. `_blended_wall_odds` must ignore `NaN` unmapped pairs from adjacent eras and fill own `NaN` with `UNREAD_ODDS`
    w_self = paths.zonereader_dir(ser) / "walls"
    w_nbr = paths.zonereader_dir("2000-digital-zoning") / "walls"
    w_self.mkdir(parents=True)
    w_nbr.mkdir(parents=True)
    np.savez_compressed(w_self / "walls_nw.npz", lo_ab=np.array([-1.5, np.nan, -1.2], dtype=np.float32))
    np.savez_compressed(w_nbr / "walls_nw.npz", lo_ab=np.array([np.nan, -4.0, -3.2], dtype=np.float32))
    monkeypatch.setattr(runs, "WALLS_DIR", w_self)
    blended = assemble._blended_wall_odds("nw")
    assert abs(blended[0] - (-1.5)) < 1e-6                      # neighbor NaN ignored -> own -1.5 untouched!
    assert abs(blended[1] - city_mod.UNREAD_ODDS) < 1e-6        # own NaN stays unread (+10.0), never overwritten!
    assert abs(blended[2] - (0.75 * -1.2 + 0.25 * -3.2)) < 1e-6  # both finite -> blended normally!


def test_assemble_join_remaps_divergent_quarter_vocabularies(tmp_path, monkeypatch):
    """`assemble.join` must remap per-quarter `names` arrays accurately when quarters have different code orders
    or subsets (and take each lot strictly from its own held-out quarter file)."""
    from sfzmaps.zonereader import city as city_mod, paths

    run_dir = tmp_path / "run"
    (run_dir / "runs").mkdir(parents=True)
    # 4 lots, one per quarter (nw=0, ne=1, sw=2, se=3)
    fake_city = type("_C", (), {"n": 4, "quarter": np.array([0, 1, 2, 3], dtype=np.int8)})()
    monkeypatch.setattr(assemble, "city", lambda: fake_city)

    # Quarter files intentionally use different code orderings & subsets, plus wrong codes for other quarters!
    q_specs = [
        ("nw", ["RH-1", "P"], [0, 1, 1, 1], [0.91, 0.1, 0.1, 0.1]),        # lot 0 -> RH-1 (0.91)
        ("ne", ["M-1", "NC-2", "RH-1"], [2, 1, 0, 0], [0.1, 0.82, 0.1, 0.1]),  # lot 1 -> NC-2 (0.82)
        ("sw", ["P"], [0, 0, 0, 0], [0.1, 0.1, 0.73, 0.1]),                # lot 2 -> P (0.73)
        ("se", ["UNKNOWN", "C-3-O"], [0, 0, 0, 1], [0.0, 0.0, 0.0, 0.95]), # lot 3 -> C-3-O (0.95)
    ]
    for q, names, pred, post in q_specs:
        np.savez_compressed(
            run_dir / "runs" / f"trial-{q}.npz",
            names=np.array(names),
            pred=np.array(pred, dtype=np.int32),
            posterior=np.array(post, dtype=np.float32),
        )
    codes_j, post_j = assemble.join("trial", folder=run_dir)
    assert codes_j.tolist() == ["RH-1", "NC-2", "P", "C-3-O"]
    np.testing.assert_allclose(post_j, [0.91, 0.82, 0.73, 0.95], atol=1e-5)
    z = np.load(run_dir / "runs" / "trial.npz", allow_pickle=False)
    assert z["names"][z["pred"]].tolist() == ["RH-1", "NC-2", "P", "C-3-O"]
    np.testing.assert_allclose(z["posterior"], [0.91, 0.82, 0.73, 0.95], atol=1e-5)


