"""sfzmaps.place.streets and sfzmaps.place.data: the street mask, the skeleton graph (skan's step rewritten),
the crossings read off it, and their file."""
import json
import math

import numpy as np
import pytest

from place_synthetic import angle_set_close, band_with_spur, chance_with_holes, jogged_crossing, plus_mask
from sfzmaps.place import data as place_data, streets

STREET_PX = 14   # the 1921 whole page's measured street width, 13.93 px (data/place/stitch-first/whole/c2/fit.json
                 # inputs.street_px), to a whole px: a mask is whole px


def test_a_path_of_straight_and_diagonal_steps_measures_as_skan_does():
    skel = np.zeros((12, 14), bool)
    skel[5, 5:9] = True
    skel[6, 9] = True
    skel[7, 10] = True                                                   # 3 straight steps, then 2 diagonal
    g = streets.skeleton_graph(skel)
    assert len(g.branches) == 1 and g.branches[0].kind == 0
    assert g.branches[0].distance == pytest.approx(3 + 2 * math.sqrt(2), abs=1e-12)


def test_a_plus_is_one_crossing_with_four_arms():
    street = plus_mask(201, centre=(100, 100), width=STREET_PX)          # two STREET_PX bands crossing
    c, info = streets.street_crossings(street)
    assert len(c.xy) == 1
    # the mask's own centre: an even width's middle falls half a px past `centre` (place_synthetic._band_rows)
    rows = np.flatnonzero(street.all(axis=1))
    middle = (rows[0] + rows[-1]) / 2
    assert middle == 100 + (0.5 if STREET_PX % 2 == 0 else 0.0)
    assert np.abs(c.xy[0] - (middle, middle)).max() <= 0.5              # half a px: the skeleton's quantisation
    tol = math.atan(1.0 / c.reach_px[0])                                 # one px at the reading distance
    assert angle_set_close(c.arms[0], [0, math.pi / 2, math.pi, -math.pi / 2], tol)


def test_a_bump_shorter_than_the_street_is_pruned_and_a_longer_spur_is_a_crossing():
    assert len(streets.street_crossings(band_with_spur(STREET_PX, spur=STREET_PX // 2))[0].xy) == 0
    c, _ = streets.street_crossings(band_with_spur(STREET_PX, spur=2 * STREET_PX))
    assert len(c.xy) == 1 and len(c.arms[0]) == 3


def test_bump_pruning_still_cutting_at_its_last_round_is_refused(monkeypatch):
    monkeypatch.setattr(streets, "PRUNE_ROUNDS", 1)                     # the bump is cut in round 1
    with pytest.raises(RuntimeError, match="still cut 1 bumps in round 1 .*PRUNE_ROUNDS = 1"):
        streets.street_crossings(band_with_spur(STREET_PX, spur=STREET_PX // 2))


def test_the_skeleton_graphs_coordinates_are_float_row_col():
    skel = np.zeros((5, 6), bool)
    skel[2, 1:5] = True
    g = streets.skeleton_graph(skel)
    assert g.coordinates.dtype == np.float64
    assert np.array_equal(g.coordinates, [[2.0, 1.0], [2.0, 2.0], [2.0, 3.0], [2.0, 4.0]])


def test_two_junctions_closer_than_a_street_width_are_one_crossing():
    c, _ = streets.street_crossings(jogged_crossing(STREET_PX, jog=STREET_PX // 2))   # side streets offset
    assert len(c.xy) == 1 and len(c.arms[0]) == 4


def test_small_holes_in_a_street_are_filled_and_blocks_kept():
    # four one-px specks (lettering) and four 55 px blocks (277 ft, the 1921 crossing spacing, data/place/
    # stitch-first's test layout, at 5.0 ft/px) in a street chance of 1 everywhere else
    chance = chance_with_holes(specks=4, blocks=4, block_px=55)
    mask, info = streets.street_mask(chance)
    assert info["holes"] == 8 and info["holes_filled"] == 4
    # uint8 levels path matches float path identically, including 127/128 threshold boundary and zero-hole masks
    lv = np.rint(np.clip(chance, 0, 1) * 255).astype(np.uint8)
    lv[0, 0] = 127
    lv[0, 1] = 128
    m_f, i_f = streets.street_mask(lv.astype(np.float32) / 255.0)
    m_u, i_u = streets.street_mask_from_levels(lv)
    assert np.array_equal(m_f, m_u) and i_f == i_u and not m_u[0, 0] and m_u[0, 1]
    z_f, zi_f = streets.street_mask(np.ones((8, 8), np.float32))
    z_u, zi_u = streets.street_mask_from_levels(np.full((8, 8), 255, np.uint8))
    assert np.array_equal(z_f, z_u) and zi_f == zi_u and zi_u["holes"] == 0


def test_skeleton_graph_handles_empty_skeleton_and_power_of_two_cycle():
    empty = streets.skeleton_graph(np.zeros((8, 8), bool))
    assert len(empty.branches) == 0 and empty.coordinates.shape == (0, 2)
    # 4-pixel (2^2) isolated cycle: exercises pointer-doubling early exit with degree-2 cycles
    cyc = np.zeros((7, 7), bool)
    cyc[2, 3] = cyc[3, 2] = cyc[3, 4] = cyc[4, 3] = True
    g = streets.skeleton_graph(cyc)
    assert len(g.branches) == 1 and g.branches[0].kind == 3
    assert g.branches[0].distance == pytest.approx(4 * math.sqrt(2), abs=1e-12)


def test_crossings_round_trip_through_their_file(tmp_path):
    skeleton = np.zeros((7, 11), bool)
    skeleton[3, 1:10] = True
    skeleton[1:6, 5] = True
    c = place_data.Crossings(xy=np.array([[5.0, 3.0], [9.25, 2.5]]),
                             arms=[np.array([0.0, math.pi / 2, math.pi, -math.pi / 2]), np.array([0.1, 2.0, -2.0])],
                             width_px=np.array([14.0, 12.5]), reach_px=np.array([14.0, 16.75]), skeleton=skeleton)
    meta = {"model_sha256": "ab" * 32, "frame_sha256": "cd" * 32, "crossings": 2}
    f = place_data.crossings_path(tmp_path, "1921", "20180102094142210")
    assert f == tmp_path / "1921" / "20180102094142210.npz"
    place_data.save_crossings(f, c, meta)
    got = place_data.load_crossings(f)
    for name in ("xy", "width_px", "reach_px", "skeleton"):
        assert np.array_equal(getattr(got, name), getattr(c, name)) and getattr(got, name).dtype == getattr(c, name).dtype
    assert len(got.arms) == len(c.arms) and all(np.array_equal(a, b) for a, b in zip(got.arms, c.arms))
    assert np.array_equal(got.scan_xy, c.xy * [1, -1])
    assert place_data.crossings_meta(f) == meta
    assert list(json.loads(f.with_suffix(".json").read_text())) == sorted(meta)
    first = f.read_bytes()
    place_data.save_crossings(f, c, meta)
    assert f.read_bytes() == first                                       # the same crossings, the same bytes


def test_the_finders_reads_and_crossings_of_a_sheet_that_left_the_series_are_removed(tmp_path, monkeypatch):
    # s2 was read and crossed before it was listed as a duplicate scan; another series' reads are never touched
    from sfzmaps.find import read, wholesheet
    size = 201                                              # the stage tests' synthetic page (test_place_stage.py)
    run = tmp_path / "find" / "runs" / streets.RUN
    run.mkdir(parents=True)
    (run / "model.pt").write_bytes(b"weights")
    cut = tmp_path / "outside.png"
    cut.write_bytes(b"cut")
    monkeypatch.setattr(streets, "series_sheets", lambda series: ["s1"])
    monkeypatch.setattr(streets, "frame_cut_path", lambda series, sheet: cut)
    monkeypatch.setattr(wholesheet, "check", lambda sid: None)
    monkeypatch.setattr(streets, "_network", lambda path: "net")

    def predict_sheet(net, sid, device, *, lum=None, keep=None):
        street = plus_mask(size, (100, 100), STREET_PX).astype(np.float32)
        return read.levels(np.stack([street, np.zeros_like(street)])), 0.0
    monkeypatch.setattr(wholesheet, "predict_sheet", predict_sheet)
    for folder in (run / "sheets" / "1921", tmp_path / "streets" / "1921", run / "sheets" / "1948"):
        folder.mkdir(parents=True)
        for name in ("s2.npz", "s2.png", "s2.json"):
            (folder / name).write_text("old")
    (run / "sheets" / "1921" / "s1.png").write_text("stale picture")
    assert streets.streets_series("1921", root=tmp_path, device="cpu") == {"s1": 1}
    assert sorted(p.name for p in (run / "sheets" / "1921").iterdir()) == ["s1.npz"]
    assert sorted(p.name for p in (tmp_path / "streets" / "1921").iterdir()) == ["s1.json", "s1.npz"]
    assert sorted(p.name for p in (run / "sheets" / "1948").iterdir()) == ["s2.json", "s2.npz", "s2.png"]
