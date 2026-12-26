"""Breakage-detecting tests for flood-free wall-bounded region assembly (`sfzmaps.zonereader.assemble`)."""
from __future__ import annotations

import numpy as np
import pytest
from typer.testing import CliRunner

from sfzmaps import cli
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


def test_assemble_rejects_final_with_walls_or_true_borders_and_cli_dispatches(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="zonereader-assemble stage"):
        assemble.check_run(runs.FINAL_RUN, walls_dir=tmp_path)
    with pytest.raises(ValueError, match="zonereader-assemble stage"):
        assemble.check_run(runs.FINAL_RUN, true_borders=True)

    called = []
    monkeypatch.setattr(cli, "_in_one_thread", lambda argv: None)
    monkeypatch.setattr(assemble, "assemble_and_report", lambda run, walls, tb: called.append((run, walls, tb)) or {"ok": True})
    monkeypatch.setattr("sfzmaps.zonereader.paths.is_2000", lambda: False)
    res = CliRunner().invoke(cli.app, ["zonereader", "assemble", "trial", "--true-borders"])
    assert res.exit_code == 0, res.output
    assert called == [("trial", None, True)]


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
    # Two adjacent lots with weak open edge (-2.0, between conflict_override -3.5 and merge_cutoff -1.0)
    # holding conflicting confident labels must NOT merge!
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

    # Street-printed label split 50/50 across facing lots (0, 1) must still act as a conflict anchor against
    # conflicting lot 2 across a weak open border (-2.0) AND never drop to UNKNOWN when trust=0.60!
    rd_st = labels.Readings(
        lot=np.array([0, 1, 2], dtype=np.int64),
        code=np.array([0, 0, 1], dtype=np.int64),
        trust=np.array([0.85, 0.85, 0.85]),
        label=np.array([0, 0, 1], dtype=np.int64),
        far=np.array([False, True, False]),
        names=["RH-1", "NC-1"],
    )
    # Wall (+4.0) between 0 and 1; weak open edge (-2.0) between 1 and 2 -> 1 must NOT merge into 2!
    ps, _, rs, ns = assemble.assemble_quarter_regions(
        3, np.array([0, 1]), np.array([1, 2]), np.array([4.0, -2.0]), rd_st, log=lambda *_: None,
    )
    assert np.asarray(ns)[ps].tolist() == ["RH-1", "RH-1", "NC-1"] and rs[1] != rs[2]
    # And when 0 and 1 merge, total vote mass of physical print 0 is conserved at 0.85 (not 1.75 * 0.85)
    votes, _ = assemble._collect_lot_votes(3, rd_st)
    assert abs(float(votes[0].sum() + votes[1].sum()) - 0.85) < 1e-6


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

