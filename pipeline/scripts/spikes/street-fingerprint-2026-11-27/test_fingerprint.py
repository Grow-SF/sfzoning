"""Tests for the fingerprint spike's own steps on a made-up city (the earlier spike's generator)."""
import json
import math
import re
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import shapely
import shapely.affinity
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import sheetdata  # noqa: E402,F401  (puts the earlier spike's folder on the path)
import agree  # noqa: E402
import eigen  # noqa: E402
import fingerprint as fp  # noqa: E402
import geom  # noqa: E402
import seams  # noqa: E402
from sfzmaps import config  # noqa: E402
from sfzmaps.transform import GCP, SheetTransform  # noqa: E402
from test_spike import _synthetic_city  # noqa: E402


def _sheet(rng):
    """A crop of the city: 35% of its crossings missed, 5 ft drawing error, 40% of the found ones false."""
    city = _synthetic_city()
    lo = city.min(0)
    inside = city[(city[:, 0] < lo[0] + 6000) & (city[:, 1] < lo[1] + 5000)]
    real = inside[rng.random(len(inside)) > 0.35]
    false = rng.random((int(0.4 / 0.6 * len(real)), 2)) * [6000, 5000] + lo
    return city, real, np.vstack([real + rng.normal(0, 5.0, real.shape), false])


def test_vote_top_spike_is_the_true_shift():
    rng = np.random.default_rng(11)
    city, real, pts = _sheet(rng)
    shift = np.array([-41234.0, 17321.0])
    district = fp.District(city, np.array([city.min(0), city.max(0)]), fp.zone_ft(city))
    peaks, info = fp.vote(pts - shift, district, tol=3 * math.sqrt(2) * 5.0)
    assert info["votes"] > 0
    assert math.dist(peaks[0][1], shift) < fp.BIN_FT


def test_eigenvector_keeps_real_matches_and_drops_false_crossings():
    rng = np.random.default_rng(12)
    city, real, pts = _sheet(rng)
    truth = (1 / 4.0, math.radians(3.0), np.array([120.0, -80.0]))
    scan = geom.apply(*truth, pts)
    pl = geom.similarity(scan[:len(real)], real)
    cvec = lambda r: (np.full(len(r), 5.0), np.full(len(r), 20.0), np.full(len(r), 0.2))
    res = eigen.match(scan, pl, city, cKDTree(city), cvec)
    right = sum(i < len(real) and math.dist(city[a], real[i]) < 1e-6 for i, a in res["pairs"])
    assert right >= 0.9 * len(real)
    assert len(res["pairs"]) - right <= 0.1 * len(real)


def test_fast_surface_equals_slow():
    import spectrum
    rng = np.random.default_rng(13)
    LPs, LPm = rng.random((90, 72)), rng.random((40, 72))
    assert np.allclose(spectrum.surface(LPs, LPm), spectrum.surface_slow(LPs, LPm))


def _cand(ev, box, g_ft):
    return agree.Cand(ev, shapely.box(*box), math.log(g_ft))


# Numbers measured on 1921 (spec, "What was measured"): a kept area covers about 9,850 x 13,000 ft; the right picks'
# G is 9,638-10,050 ft; Bayview's step 3 pick has evidence sqrt(2 x 13,696) = 165.5 and lies 69% over its neighbours,
# its right candidate sqrt(2 x 5,574) = 105.6 and 27-29%.
_FAR = [10026.0, 9892.0, 9846.0, 9738.0]            # right picks' G of four sheets elsewhere


def _series(c_cands):
    s = {"A": [_cand(246.0, (0, 0, 9850, 13000), 9866.0)],
         "B": [_cand(566.0, (6700, 0, 16550, 13000), 9877.0)],
         "C": c_cands}
    for k, g in enumerate(_FAR):                     # far off: no overlap, they give the scale's spread
        s[f"F{k}"] = [_cand(300.0, (60000 + 20000 * k, 60000, 69850 + 20000 * k, 73000), g)]
    return s


def test_pick_moves_a_sheet_off_its_neighbours_ground():
    over = _cand(165.5, (3000, -4000, 12850, 9000), 9816.0)      # step 3's pick: lies over A and B
    own = _cand(105.6, (3000, -9500, 12850, 3500), 9783.0)       # on its own ground
    s = _series([over, own])
    ab = [s["A"][0].foot, s["B"][0].foot]
    assert agree.new_share(over.foot, ab) == pytest.approx(4000 / 13000, abs=1e-6)
    assert agree.new_share(own.foot, ab) == pytest.approx(9500 / 13000, abs=1e-6)
    pick, passes, _ = agree.pick_sheets(s)
    assert pick["C"] == 1 and passes is not None
    assert all(pick[k] == 0 for k in s if k != "C")
    again, _, _ = agree.pick_sheets(s, start={**{k: 0 for k in s}, "C": 1})
    assert again == pick


def test_scale_far_from_the_series_loses_to_a_weaker_candidate():
    g = 9912.0                                                    # Lake Merced's right G
    big = _cand(165.5, (3000, -30000, 12850, -17000), 2.19 * g)   # 11.343 / 5.175 ft per px: the wrong scale seen
    right = _cand(105.6, (3000, -30000, 12850, -17000), g)        # same ground: only the scale differs
    pick, _, info = agree.pick_sheets(_series([big, right]))
    assert pick["C"] == 1
    assert info["w"]["C"][0] < 1e-6 < 0.5 < info["w"]["C"][1]
    assert all(np.isfinite(v) for v in info["log_values"]["C"])


def test_no_scale_evidence_without_two_other_sheets_and_no_ground_without_area():
    s = {"A": [_cand(246.0, (0, 0, 9850, 13000), 9866.0)],
         "B": [_cand(165.5, (0, 0, 9850, 13000), 21700.0), _cand(105.6, (20000, 0, 29850, 13000), 9783.0)]}
    w, _ = agree.scale_fit(s, {"A": 0, "B": 0})
    assert w == {"A": [1.0], "B": [1.0, 1.0]}
    assert agree.new_share(shapely.Polygon(), [s["A"][0].foot]) == 0.0
    pick, _, _ = agree.pick_sheets(s)
    assert pick["B"] == 1                                          # candidate 0 lies wholly on A's ground


def _rotated_sheets(rng, n):
    """n sheet-sized areas, each turned a few degrees and moved, so their union has slanted edges."""
    return [shapely.affinity.translate(
        shapely.affinity.rotate(shapely.box(0, 0, 9850, 13000), rng.uniform(-5, 5), origin=(0, 0)),
        rng.uniform(0, 9000), rng.uniform(0, 13000)) for _ in range(n)]


def test_new_share_is_a_share_and_a_footprint_on_others_ground_never_wins():
    rng = np.random.default_rng(1)
    for _ in range(300):
        a, b, c = _rotated_sheets(rng, 3)
        assert 0.0 <= agree.new_share(a, [a, b, c]) <= 1.0     # a is among the others: wholly covered
    # three rotated, overlapping neighbours; C's step 3 pick lies wholly on them, its other candidate on its own ground
    for _ in range(100):
        a, b, c = _rotated_sheets(rng, 3)
        s = {"A": [agree.Cand(246.0, a, math.log(9866.0))], "B": [agree.Cand(566.0, b, math.log(9877.0))],
             "C": [agree.Cand(165.5, shapely.union_all([a, b]), math.log(9816.0)),
                   agree.Cand(105.6, shapely.affinity.translate(c, 90000, 0), math.log(9783.0))]}
        with warnings.catch_warnings():
            warnings.simplefilter("error")                      # a NaN from a negative share would warn in log
            pick, _, info = agree.pick_sheets(s)
        assert not any(np.isnan(v) for vs in info["log_values"].values() for v in vs)
        assert all(0.0 <= x <= 1.0 for xs in info["shares"].values() for x in xs)
        assert pick["C"] == 1


def test_short_side_of_a_pixel_outline_is_right_and_quiet():
    mask = np.zeros((50, 80), bool)
    mask[10:40, 5:75] = True                                      # 70 wide, 30 high: axis-aligned edges
    mask[10:20, 5:15] = False                                     # a notch; the rectangle around it is the same
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert agree.short_side_px(agree.kept_outline(mask)) == pytest.approx(30.0)


def test_sheet_wholly_on_other_ground_keeps_its_pick():
    s = _series([_cand(165.5, (0, 0, 9850, 13000), 9816.0), _cand(105.6, (6700, 0, 16550, 13000), 9783.0)])
    pick, passes, _ = agree.pick_sheets(s)
    assert pick["C"] == 0 and passes is not None


def _cvec(r):
    """The allowance table's first cell (measured): core 10.2 ft, broad 30.6 ft."""
    n = len(np.atleast_1d(r))
    return np.full(n, 10.2), np.full(n, 30.6), np.full(n, 0.2)


def test_shared_crossings_pair_the_same_printed_crossing():
    rng = np.random.default_rng(21)
    city = _synthetic_city()
    lo = city.min(0)
    strip = city[(city[:, 0] > lo[0] + 2000) & (city[:, 0] < lo[0] + 3200)]
    ia = np.flatnonzero(rng.random(len(strip)) > 0.35)            # the finder misses 35% (as in _sheet)
    ib = np.flatnonzero(rng.random(len(strip)) > 0.35)
    Wa = strip[ia] + rng.normal(0, 10.2, (len(ia), 2))             # core of a well drawn crossing
    Wb = strip[ib] + [30.0, 0.0] + rng.normal(0, 10.2, (len(ib), 2))   # 1921 "neither" ties: 30 ft apart (median)
    overlap = shapely.box(lo[0] + 1900, lo[1] - 100, lo[0] + 3300, city[:, 1].max() + 100)
    pairs = seams.shared_crossings(Wa, Wb, overlap, _cvec)
    common = len(np.intersect1d(ia, ib))
    right = sum(ia[i] == ib[j] for i, j in pairs)
    assert right >= 0.9 * common
    assert len(pairs) - right <= 0.1 * common


def _seam_pair():
    """Two sheets at 5 ft per px over a 400 ft grid. a is pinned by today's crossings west of x = 1,600 ft, b east
    of 2,400; both draw the strip between, where today's map has nothing, and b draws it 30 ft east (the measured
    median gap of such crossings on 1921)."""
    O = np.array([6.0e6, 2.1e6])
    grid = np.array([(x, y) for x in np.arange(0, 4001, 400.0) for y in np.arange(0, 4001, 400.0)]) + O
    out = {}
    for name, x0, sel, pinned in (("a", 0.0, lambda x: x <= 2400, lambda x: x < 1600),
                                  ("b", 1600.0, lambda x: x >= 1600, lambda x: x > 2400)):
        idx = np.flatnonzero(sel(grid[:, 0] - O[0]))
        x = grid[idx, 0] - O[0]
        pin = pinned(x)
        east = np.where(~pin, 30.0, 0.0) if name == "b" else np.zeros(len(idx))
        page = np.c_[(x - x0 + east) / 5.0, (O[1] + 4000 - grid[idx, 1]) / 5.0]
        T = SheetTransform([GCP(*page[k], *grid[idx[k]], "auto") for k in np.flatnonzero(pin)],
                           config.TPS_SMOOTHING)
        foot = shapely.box(O[0] + x0 - 200, O[1] - 200, O[0] + x0 + 2600, O[1] + 4200)
        out[name] = seams.Sheet(page=page, T=T, foot=foot,
                                today={int(k): int(idx[k]) for k in np.flatnonzero(pin)}, ft_per_px=5.0)
    return out, grid


def test_ties_close_the_seam_and_leave_pinned_crossings():
    sheets, grid = _seam_pair()
    ties = seams.ties(sheets, grid, _cvec)
    assert len(ties) == 33 and all(t.kind == "neither" for t in ties)
    before = seams.apart({k: s.T for k, s in sheets.items()}, sheets, ties)
    T2 = seams.with_ties(sheets, ties)
    after = seams.apart(T2, sheets, ties)
    assert np.median(after) < 0.2 * np.median(before)               # plan-scratch m7: 30.0 -> 2.5 ft
    for k, s in sheets.items():
        pins = np.array([[g.px, g.py] for g in s.T.gcps])
        moved = np.hypot(*(T2[k].to_world(pins) - s.T.to_world(pins)).T)
        assert np.median(moved) < 1.0                                # m7: 0.35 ft


def test_a_crossing_tied_to_two_sheets_gets_one_control_point():
    sheets, _ = _seam_pair()
    a = sheets["a"]
    assert 50 not in a.today                                         # a strip crossing (x = 1,600 ft)
    t1 = seams.Tie("a", 50, "b", 0, "neither", np.array([6.0e6 + 2000.0, 2.1e6 + 2000.0]))
    t2 = seams.Tie("a", 50, "c", 0, "neither", np.array([6.0e6 + 2010.0, 2.1e6 + 2004.0]))
    T2 = seams.with_ties({"a": a}, [t1, t2])
    new = T2["a"].gcps[len(a.T.gcps):]
    assert len(new) == 1
    assert (new[0].wx, new[0].wy) == pytest.approx((6.0e6 + 2005.0, 2.1e6 + 2002.0))
    assert (new[0].px, new[0].py) == pytest.approx(tuple(a.page[50]))


def test_no_ties_between_sheets_that_do_not_overlap():
    sheets, grid = _seam_pair()
    sheets["b"].foot = shapely.affinity.translate(sheets["b"].foot, 50000.0, 0.0)
    assert seams.ties(sheets, grid, _cvec) == []


class _IdentityT:
    """A stand-in placement that puts every page point on the same map point, with the given control points."""

    def __init__(self, cps):
        self.gcps = [GCP(x, y, x, y, "auto") for x, y in cps]

    def to_world(self, xy):
        return np.asarray(xy, float)


def _growing_cvec(r):
    """A core that grows with distance, 10 ft + 1 ft per 100 ft (the real table's grows from 10.2 to 29.7 ft)."""
    r = np.atleast_1d(np.asarray(r, float))
    return 10.0 + r / 100.0, np.full(len(r), 30.6), np.full(len(r), 0.2)


def test_tie_kinds_and_targets_weigh_each_estimate_by_its_own_inverse_variance(monkeypatch):
    # sheet a has a control point at (0, 0), sheet b at (1010, 0); 1 ft per page px and an identity placement
    a = seams.Sheet(page=np.array([[100.0, 0], [200, 0], [300, 0], [600, 0]]), T=_IdentityT([(0, 0)]),
                    foot=shapely.box(0, -5, 700, 5), today={0: 5, 1: 6, 2: 8}, ft_per_px=1.0)
    b = seams.Sheet(page=np.array([[100.0, 0], [200, 0], [1210, 0], [610, 0]]), T=_IdentityT([(1010, 0)]),
                    foot=shapely.box(100, -5, 1300, 5), today={0: 5, 1: 7}, ft_per_px=1.0)
    today_xy = np.zeros((9, 2))
    today_xy[8] = (1210.0, 5.0)                     # the crossing a matched to, in the "one today" tie
    # pairs of crossings, as eigen.match would find them: same today (both on 5), different today (6 vs 7),
    # one today (a on 8, b none), neither
    monkeypatch.setattr(seams, "shared_crossings", lambda Wa, Wb, overlap, cvec: [(0, 0), (1, 1), (2, 2), (3, 3)])
    got = seams.ties({"a": a, "b": b}, today_xy, _growing_cvec)
    assert [t.kind for t in got] == ["same today", "different today", "one today", "neither"]
    # "one today": a's estimate is today's crossing (1210, 5) with the well-drawn core 10 ft (core at 0 ft);
    # b's is its own (1210, 0), 200 ft from its control point (1010, 0): core 10 + 200 / 100 = 12 ft.
    # weights 1/10^2 and 1/12^2, that is 144 : 100, so today's crossing has 144 / 244 of the say.
    assert got[2].target == pytest.approx([1210.0, 5.0 * 144 / 244])
    # "neither": a's estimate (600, 0) is 600 ft from its control point: core 16; b's (610, 0) is 400 ft from its:
    # core 14.  Weights 1/16^2 and 1/14^2, that is 196 : 256, so b has 256 / 452 of the say.
    assert got[3].target == pytest.approx([600.0 + 10.0 * 256 / 452, 0.0])


def _three_sheets_with_one_scale():
    """Three sheets whose picks all have the same G, so each sheet's two others have an SD of exactly 0."""
    g = 9866.0
    return {"A": [_cand(246.0, (0, 0, 9850, 13000), g), _cand(100.0, (0, 20000, 9850, 33000), 2 * g)],
            "B": [_cand(246.0, (20000, 0, 29850, 13000), g), _cand(100.0, (20000, 20000, 29850, 33000), 2 * g)],
            "C": [_cand(246.0, (40000, 0, 49850, 13000), g), _cand(100.0, (40000, 20000, 49850, 33000), 2 * g)]}


def test_others_with_identical_g_give_no_scale_evidence_and_no_nan():
    s = _three_sheets_with_one_scale()
    w, _ = agree.scale_fit(s, {"A": 0, "B": 0, "C": 0})
    assert w == {k: [1.0, 1.0] for k in s}
    pick, _, info = agree.pick_sheets(s)
    assert pick == {"A": 0, "B": 0, "C": 0}
    assert not any(math.isnan(v) for vs in info["log_values"].values() for v in vs)
    assert all(v == -math.inf or math.isfinite(v) for vs in info["log_values"].values() for v in vs)


def _tj(n):
    return {"smoothing": 0.1, "gcps": [{"px": float(n), "py": 0.0, "wx": 0.0, "wy": 0.0, "source": "auto",
                                        "enabled": True}]}


def _old_set(out):
    for name in ("placed_tiled", "placed_agree", "placed_lines"):
        for sheet in ("1921/dropped", "1921/kept", "1948/other"):
            f = out / name / sheet / "transform.json"
            f.parent.mkdir(parents=True)
            f.write_text("old")
    (out / "agree").mkdir()
    (out / "agree" / "1921_agree.json").write_text("old record")


def test_writing_a_series_swaps_in_the_whole_new_set(tmp_path):
    import agree_series
    _old_set(tmp_path)
    (tmp_path / "placed_agree" / ".1921.new" / "junk").mkdir(parents=True)      # an interrupted earlier run's leftover
    (tmp_path / "placed_tiled" / ".1921.old" / "junk").mkdir(parents=True)      # a finished run's, left before removal
    new = {name: {"1921/kept": _tj(1), "1921/added": _tj(2)} for name in ("placed_tiled", "placed_agree")}
    agree_series.write_series("1921", new, {"ties": []}, tmp_path)
    for name in ("placed_tiled", "placed_agree"):
        assert sorted(p.name for p in (tmp_path / name).iterdir()) == ["1921", "1948"]     # no .new / .old left
        assert sorted(p.name for p in (tmp_path / name / "1921").iterdir()) == ["added", "kept"]
        assert json.loads((tmp_path / name / "1921" / "kept" / "transform.json").read_text()) == _tj(1)
        assert (tmp_path / name / "1948" / "other" / "transform.json").read_text() == "old"
    assert (tmp_path / "placed_lines" / "1921" / "dropped" / "transform.json").read_text() == "old"
    assert json.loads((tmp_path / "agree" / "1921_agree.json").read_text()) == {"ties": []}
    assert sorted(p.name for p in (tmp_path / "agree").iterdir()) == ["1921_agree.json"]
    with pytest.raises(ValueError, match="not a series name"):
        agree_series.write_series("..", new, {}, tmp_path)


def test_an_interrupted_write_leaves_the_old_set_whole(tmp_path):
    import agree_series
    _old_set(tmp_path)
    bad = {"placed_tiled": {"1921/kept": _tj(1), "1921/broken": {"gcps": object()}},
           "placed_agree": {"1921/kept": _tj(1)}}
    with pytest.raises(TypeError):
        agree_series.write_series("1921", bad, {"ties": []}, tmp_path)
    for name in ("placed_tiled", "placed_agree"):
        assert sorted(p.name for p in (tmp_path / name / "1921").iterdir()) == ["dropped", "kept"]
        assert (tmp_path / name / "1921" / "kept" / "transform.json").read_text() == "old"
    assert (tmp_path / "agree" / "1921_agree.json").read_text() == "old record"


def _tree(root):
    return {str(p.relative_to(root)): (p.read_text() if p.is_file() else None) for p in root.rglob("*")}


def test_writing_refuses_other_folders_dotted_series_and_foreign_sheets_before_touching_anything(tmp_path):
    import agree_series
    _old_set(tmp_path)
    before = _tree(tmp_path)
    ok = {"1921/kept": _tj(1)}
    for folders in ({"placed_lines": ok}, {"": ok}, {"..": ok}, {"placed_tiled": ok, ".": ok}):
        with pytest.raises(ValueError, match="not a folder this script writes"):
            agree_series.write_series("1921", folders, {}, tmp_path)
    for series in (".1921.new", ".1921.old", ".hidden"):
        with pytest.raises(ValueError, match="not a series name"):
            agree_series.write_series(series, {"placed_tiled": {f"{series}/kept": _tj(1)}}, {}, tmp_path)
    for sid in ("1948/other", "1921/", "1921/..", "1921/a/b"):
        with pytest.raises(ValueError, match="not a sheet of series"):
            agree_series.write_series("1921", {"placed_tiled": ok, "placed_agree": {sid: _tj(1)}}, {}, tmp_path)
    assert _tree(tmp_path) == before                                    # nothing created, removed or changed


def test_a_failure_during_the_swap_keeps_the_old_set_and_the_next_run_puts_it_back(tmp_path, monkeypatch):
    import agree_series
    _old_set(tmp_path)
    real = Path.rename

    def fails_on_placed_agree(self, target):
        if self.name == ".1921.new" and self.parent.name == "placed_agree":
            raise OSError("disk gone")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", fails_on_placed_agree)
    new = {name: {"1921/kept": _tj(1), "1921/added": _tj(2)} for name in ("placed_tiled", "placed_agree")}
    with pytest.raises(OSError, match="disk gone"):
        agree_series.write_series("1921", new, {"ties": []}, tmp_path)
    monkeypatch.undo()
    assert not (tmp_path / "placed_agree" / "1921").exists()          # the failure struck between the two renames
    for name in ("placed_tiled", "placed_agree"):                      # the old set is still whole, beside
        assert (tmp_path / name / ".1921.old" / "kept" / "transform.json").read_text() == "old"
    assert (tmp_path / "agree" / "1921_agree.json").read_text() == "old record"
    bad = {"placed_tiled": {"1921/kept": _tj(1), "1921/broken": {"gcps": object()}}, "placed_agree": {}}
    with pytest.raises(TypeError):                                      # a second failure, while writing
        agree_series.write_series("1921", bad, {"ties": []}, tmp_path)
    for name in ("placed_tiled", "placed_agree"):                      # the old set is back in place, whole
        assert sorted(p.name for p in (tmp_path / name / "1921").iterdir()) == ["dropped", "kept"]
        assert (tmp_path / name / "1921" / "kept" / "transform.json").read_text() == "old"
        assert not (tmp_path / name / ".1921.old").exists()
    assert (tmp_path / "agree" / "1921_agree.json").read_text() == "old record"


_NEW = {name: {"1921/kept": _tj(1), "1921/added": _tj(2)} for name in ("placed_tiled", "placed_agree")}
_BAD = {"placed_tiled": {"1921/kept": _tj(1), "1921/broken": {"gcps": object()}}, "placed_agree": {}}


def _cut_short(monkeypatch, out, fails):
    """Run a write of _NEW that dies where fails(path) says, and undo the patch."""
    import agree_series
    real_rename, real_replace = Path.rename, agree_series.os.replace

    def rename(self, target):
        if fails(self):
            raise OSError("disk gone")
        return real_rename(self, target)

    def replace(src, dst):
        if fails(Path(src)):
            raise OSError("disk gone")
        return real_replace(src, dst)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(agree_series.os, "replace", replace)
    with pytest.raises(OSError, match="disk gone"):
        agree_series.write_series("1921", _NEW, {"ties": []}, out)
    monkeypatch.undo()


def _then_fails_while_writing(out):
    import agree_series
    with pytest.raises(TypeError):
        agree_series.write_series("1921", _BAD, {"ties": []}, out)


def _live_old(out, name):
    return (sorted(p.name for p in (out / name / "1921").iterdir()) == ["dropped", "kept"]
            and (out / name / "1921" / "kept" / "transform.json").read_text() == "old")


def test_a_first_write_cut_short_between_its_renames_leaves_no_unrecorded_set(tmp_path, monkeypatch):
    _cut_short(monkeypatch, tmp_path, lambda p: p.name == ".1921.new" and p.parent.name == "placed_agree")
    assert (tmp_path / "placed_tiled" / "1921").is_dir()                # swapped in, but never recorded
    _then_fails_while_writing(tmp_path)
    for name in ("placed_tiled", "placed_agree"):
        assert not (tmp_path / name / "1921").exists()
    assert not (tmp_path / "agree" / "1921_agree.json").exists()
    assert not (tmp_path / "agree" / "1921_agree.json.tmp").exists()


def test_a_swap_cut_short_before_the_record_puts_back_the_old_folder_and_drops_the_first_ever_one(tmp_path,
                                                                                                    monkeypatch):
    _old_set(tmp_path)
    shutil.rmtree(tmp_path / "placed_agree" / "1921")                   # placed_agree is written for the first time
    _cut_short(monkeypatch, tmp_path, lambda p: p.name == "1921_agree.json.tmp")
    _then_fails_while_writing(tmp_path)
    assert _live_old(tmp_path, "placed_tiled")
    assert not (tmp_path / "placed_agree" / "1921").exists()
    assert (tmp_path / "agree" / "1921_agree.json").read_text() == "old record"


def test_recovery_never_drops_a_recorded_set(tmp_path, monkeypatch):
    import agree_series
    _old_set(tmp_path)                                                   # cut short before any rename
    _cut_short(monkeypatch, tmp_path, lambda p: p.name == "1921" and p.parent.name == "placed_tiled")
    for name in ("placed_tiled", "placed_agree"):                       # and the next run cut short in its recovery,
        shutil.rmtree(tmp_path / name / ".1921.new")                    # after it cleared the .new folders
    _then_fails_while_writing(tmp_path)
    assert _live_old(tmp_path, "placed_tiled") and _live_old(tmp_path, "placed_agree")
    assert (tmp_path / "agree" / "1921_agree.json").read_text() == "old record"
    first = tmp_path / "first"                                           # a first write, then a normal second one
    agree_series.write_series("1921", _NEW, {"ties": [1]}, first)
    _then_fails_while_writing(first)
    for name in ("placed_tiled", "placed_agree"):
        assert sorted(p.name for p in (first / name / "1921").iterdir()) == ["added", "kept"]
    assert json.loads((first / "agree" / "1921_agree.json").read_text()) == {"ties": [1]}
    agree_series.write_series("1921", {n: {"1921/kept": _tj(3)} for n in _NEW}, {"ties": [2]}, first)
    for name in ("placed_tiled", "placed_agree"):
        assert sorted(p.name for p in (first / name).iterdir()) == ["1921"]
        assert json.loads((first / name / "1921" / "kept" / "transform.json").read_text()) == _tj(3)
    assert json.loads((first / "agree" / "1921_agree.json").read_text()) == {"ties": [2]}


def test_a_first_write_cut_short_after_its_record_keeps_the_recorded_set(tmp_path, monkeypatch):
    import agree_series
    real = Path.unlink

    def unlink(self, missing_ok=False):
        if self.name == ".1921.none":                                   # the cleanup after the record is in place
            raise OSError("disk gone")
        return real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(OSError, match="disk gone"):
        agree_series.write_series("1921", _NEW, {"ties": [1]}, tmp_path)
    monkeypatch.undo()
    assert (tmp_path / "placed_tiled" / ".1921.none").exists()          # a marker beside a set that is recorded
    _then_fails_while_writing(tmp_path)
    for name in ("placed_tiled", "placed_agree"):
        assert sorted(p.name for p in (tmp_path / name / "1921").iterdir()) == ["added", "kept"]
        assert not (tmp_path / name / ".1921.none").exists()
    assert json.loads((tmp_path / "agree" / "1921_agree.json").read_text()) == {"ties": [1]}


def test_writing_refuses_part_of_the_set_before_touching_anything(tmp_path):
    import agree_series
    _old_set(tmp_path)
    before = _tree(tmp_path)
    for part in ({"placed_tiled": {"1921/kept": _tj(1)}}, {"placed_agree": {"1921/kept": _tj(1)}}, {}):
        with pytest.raises(ValueError, match="writes placed_tiled and placed_agree together"):
            agree_series.write_series("1921", part, {"ties": []}, tmp_path)
    assert _tree(tmp_path) == before


def test_rerun_check_and_agree_series_share_one_folder_list():
    import agree_series
    import rerun_check
    import series_set
    assert agree_series.FOLDERS is series_set.FOLDERS is rerun_check.FOLDERS == ("placed_tiled", "placed_agree")


def _refused(out):
    import series_set
    with pytest.raises(SystemExit, match="an interrupted write of 1921 was found: run agree_series.py 1921 again"):
        series_set.whole_set("1921", out)


def _passes(out):
    import series_set
    assert series_set.whole_set("1921", out) is None


@pytest.mark.parametrize("fails", [
    lambda p: p.name == ".1921.new" and p.parent.name == "placed_tiled",     # placed_tiled moved aside, none live
    lambda p: p.name == "1921" and p.parent.name == "placed_agree",          # new placed_tiled beside old agree
    lambda p: p.name == ".1921.new" and p.parent.name == "placed_agree",     # placed_agree moved aside, none live
    lambda p: p.name == "1921_agree.json.tmp"])                              # both new, the old record
def test_readers_refuse_a_swap_cut_short(tmp_path, monkeypatch, fails):
    _old_set(tmp_path)
    _cut_short(monkeypatch, tmp_path, fails)
    _refused(tmp_path)


def test_readers_refuse_a_first_write_cut_short_and_a_putting_back_cut_short(tmp_path, monkeypatch):
    _cut_short(monkeypatch, tmp_path, lambda p: p.name == ".1921.new" and p.parent.name == "placed_agree")
    assert (tmp_path / "placed_tiled" / ".1921.none").exists()          # swapped in with nothing before it
    _refused(tmp_path)
    again = tmp_path / "again"                                           # the next run dies putting the old set back:
    _old_set(again)                                                      # placed_tiled's live copy removed, its .old
    _cut_short(monkeypatch, again, lambda p: p.name == "1921" and p.parent.name == "placed_agree")
    shutil.rmtree(again / "placed_tiled" / "1921")                       # not yet renamed back
    _refused(again)
    lone = tmp_path / "lone"                                             # an .old folder with no live one, no .tmp
    _old_set(lone)
    (lone / "placed_agree" / "1921").rename(lone / "placed_agree" / ".1921.old")
    _refused(lone)


def test_readers_accept_a_whole_set_with_or_without_leftovers_of_a_finished_or_unstarted_swap(tmp_path,
                                                                                               monkeypatch):
    import agree_series
    _old_set(tmp_path)
    _passes(tmp_path)                                                    # a clean set
    (tmp_path / "placed_agree" / ".1921.new").mkdir()                   # a leftover .new beside the whole old set
    _passes(tmp_path)
    shutil.rmtree(tmp_path / "placed_agree" / ".1921.new")
    _cut_short(monkeypatch, tmp_path, lambda p: p.name == "1921" and p.parent.name == "placed_tiled")
    assert (tmp_path / "agree" / "1921_agree.json.tmp").exists()        # written, but no folder swapped yet
    _passes(tmp_path)
    first = tmp_path / "first"                                           # a record in place, .none left beside
    real = Path.unlink

    def unlink(self, missing_ok=False):
        if self.name == ".1921.none":
            raise OSError("disk gone")
        return real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    with pytest.raises(OSError, match="disk gone"):
        agree_series.write_series("1921", _NEW, {"ties": [1]}, first)
    monkeypatch.undo()
    _passes(first)
    (first / "placed_tiled" / ".1921.old").mkdir()                      # an .old not yet removed after the record
    _passes(first)


def test_every_reader_of_the_set_refuses_one_cut_short(tmp_path, monkeypatch):
    import diff_today
    import rerun_check
    import seam_look
    import spot_look
    import stitch
    import tiling
    _old_set(tmp_path)
    _cut_short(monkeypatch, tmp_path, lambda p: p.name == "1921" and p.parent.name == "placed_agree")
    monkeypatch.setattr(sheetdata, "OUT", tmp_path)
    says = "an interrupted write of 1921 was found"
    for run in (lambda: stitch.main("1921", 6.5), lambda: seam_look.main("1921", "kept", "dropped"),
                lambda: diff_today.main("1921"), lambda: rerun_check.main(["1921", str(tmp_path / "snap")]),
                lambda: spot_look.main("1921", (0.0, 0.0, 1.0, 1.0), "t", None, None),
                lambda: tiling.main("1921", None)):
        with pytest.raises(SystemExit, match=says):
            run()
    stitch_step3 = []                                  # step 3's stitch reads none of the set: it is not refused
    monkeypatch.setattr(stitch.run_series, "sheets_of", lambda series: stitch_step3.append(series) or ([], []))
    with pytest.raises(SystemExit, match="no sheet has a placement in placed_lines, placed"):
        stitch.main("1921", 6.5, ("placed_lines", "placed"))
    assert stitch_step3 == ["1921"]


def _affine_tj(dx=0.0):
    return {"smoothing": 0.1, "gcps": [{"px": px, "py": py, "wx": 6.5 * px + dx, "wy": 6.5 * py, "source": "auto",
                                        "enabled": True} for px, py in ((0.0, 0.0), (100.0, 0.0), (0.0, 100.0),
                                                                        (100.0, 100.0))]}


def _snap_and_live(tmp_path, monkeypatch):
    snap, live = tmp_path / "snap", tmp_path / "live"
    for root in (snap, live):
        for name in ("placed_tiled", "placed_agree"):
            f = root / name / "1921" / "s1" / "transform.json"
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps(_affine_tj()))
    monkeypatch.setattr(sheetdata, "OUT", live)
    return snap, live


def test_rerun_check_passes_identical_transforms_and_reports_a_moved_one(tmp_path, monkeypatch):
    import rerun_check
    snap, live = _snap_and_live(tmp_path, monkeypatch)
    assert rerun_check.same_transforms("1921", snap) == []
    (live / "placed_agree" / "1921" / "s1" / "transform.json").write_text(json.dumps(_affine_tj(dx=10.0)))
    (live / "placed_tiled" / "1921" / "s2").mkdir()
    (live / "placed_tiled" / "1921" / "s2" / "transform.json").write_text(json.dumps(_affine_tj()))
    assert rerun_check.same_transforms("1921", snap) == [
        "placed_tiled: 1921/s2 only in the rerun",
        "placed_agree: 1921/s1 differs, largest control point move 10.000 ft"]


def test_rerun_check_reports_a_snapshot_with_nothing_to_compare(tmp_path, monkeypatch):
    import rerun_check
    snap, live = _snap_and_live(tmp_path, monkeypatch)
    shutil.rmtree(snap / "placed_tiled")
    (snap / "placed_agree" / "1921" / "s1" / "transform.json").unlink()
    (live / "placed_agree" / "1921" / "s1" / "transform.json").unlink()
    assert rerun_check.same_transforms("1921", snap) == [
        f"placed_tiled: the snapshot has no {snap / 'placed_tiled' / '1921'}",
        f"placed_agree: the snapshot's {snap / 'placed_agree' / '1921'} holds no transforms"]
    assert rerun_check.same_pictures("1921", snap) == [f"pictures: the snapshot {snap} holds no 1921 pictures",
                                                       f"pictures: the snapshot {snap} holds no 1921 sidecars"]
    assert rerun_check.record_check("1921", snap) == [f"record: no {snap / 'agree' / '1921_agree.json'}"]
    (snap / "agree").mkdir()
    (snap / "agree" / "1921_agree.json").write_text("{}")
    assert rerun_check.record_check("1921", snap) == [f"record: no {live / 'agree' / '1921_agree.json'}"]


def test_same_record_accepts_only_the_added_tie_fields():
    import rerun_check
    old = {"passes": 2, "sheets": {"s": {"pick": 0}}, "ties": [{"a": "s", "i": 1}]}
    added = {"today_a", "today_b"}
    assert rerun_check.same_record(old, {**old, "ties": [{"a": "s", "i": 1, "today_a": 4, "today_b": None}]},
                                   added) == []
    assert rerun_check.same_record(old, {**old, "ties": [{"a": "s", "i": 1, "w": 1.0}]}, added) == [
        "record: tie 0 has the unexpected field w"]
    assert rerun_check.same_record(old, {**old, "ties": [{"a": "s", "i": 2}]}, added) == ["record: tie 0 i 1 -> 2"]
    assert rerun_check.same_record(old, {**old, "ties": [{"a": "s"}]}, added) == ["record: tie 0 i missing"]
    assert rerun_check.same_record(old, {**old, "ties": []}, added) == ["record: 1 ties before, 0 now"]
    assert rerun_check.same_record(old, {"sheets": {"s": {"pick": 1}}, "ties": old["ties"]}, added) == [
        "record: passes missing", "record: sheets/s differs"]
    assert rerun_check.same_record(old, {**old, "extra": 1, "today_a": 2}, added) == [
        "record: extra is new", "record: today_a is new"]        # the added fields are allowed on ties only


def test_a_sidecar_may_gain_only_the_grid_error(tmp_path, monkeypatch):
    import rerun_check
    snap, live = tmp_path / "snap", tmp_path / "live"
    old = {"x0": 0.0, "kinds": {"1921/s1": "placed_agree"}}
    for root, side in ((snap, old), (live, {**old, "grid_error_px": {}, "extra": 1})):
        (root / "stitched").mkdir(parents=True)
        (root / "stitched" / "1921_stitched.jpg").write_bytes(b"jpg")
        (root / "stitched" / "1921_stitched.json").write_text(json.dumps(side))
    monkeypatch.setattr(sheetdata, "OUT", live)
    assert rerun_check.same_pictures("1921", snap) == ["pictures: stitched/1921_stitched.json extra is new"]
    (live / "stitched" / "1921_stitched.json").write_text(json.dumps({**old, "grid_error_px": {}}))
    assert rerun_check.same_pictures("1921", snap) == []


def test_a_new_stale_record_passes_only_when_empty_and_is_named():
    import rerun_check
    old = {"x0": 0.0}
    # an older stitch.py wrote no stale record; today's writes {} when nothing is stale: equal, and said so
    assert rerun_check.same_sidecar(old, {**old, "stale": {}, "grid_error_px": {}}, "s.json") == (
        [], ["pictures: s.json stale: {} where the snapshot has no such key (nothing stale)"],
        ["grid_error_px", "stale"])                    # the new keys accepted, named for the printout
    # a stale record that names a sheet means a picture drawn from an out-of-date placement: a difference
    stale = {"1921/A": [["placed_agree", "a", "placed_lines", "b"]]}
    assert rerun_check.same_sidecar(old, {**old, "stale": stale}, "s.json") == (
        [f"pictures: s.json stale is new: {json.dumps(stale)}"], [], [])
    # a stale record in both is compared as any old key
    assert rerun_check.same_sidecar({**old, "stale": {}}, {**old, "stale": {}}, "s.json") == ([], [], [])
    assert rerun_check.same_sidecar({**old, "stale": {}}, {**old, "stale": stale}, "s.json") == (
        ["pictures: s.json stale differs"], [], [])


def test_the_pictures_line_names_the_new_sidecar_keys_found():
    import rerun_check
    assert rerun_check.pictures_line(11, 3, ["grid_error_px", "stale"]) == (
        "pictures: 11 byte-identical, 3 sidecars identical on their old keys; new keys found and accepted: "
        "grid_error_px, stale")
    assert rerun_check.pictures_line(2, 1, []) == ("pictures: 2 byte-identical, 1 sidecars identical on their old "
                                                   "keys; no new keys")


def test_a_newer_lower_precedence_transform_is_reported_stale(tmp_path):
    import os
    import stitch
    files = []
    for kind, mtime in (("placed_agree", 1000), ("placed_lines", 2000), ("placed", 500)):
        f = tmp_path / f"{kind}.json"
        f.write_text("{}")
        os.utime(f, (mtime, mtime))
        files.append((kind, f))
    # the first is the one used; only placed_lines (2000 s) is newer than it (1000 s); placed (500 s) is older
    assert stitch.newer_than_used(files) == [("placed_lines", files[1][1])]
    assert stitch.newer_than_used(files[:1]) == []
    assert stitch.newer_than_used([]) == []


def test_the_coarse_grid_error_is_kept_and_printed_with_or_without_samples():
    import stitch
    err = np.array([0.02, 0.0507126, 0.01])
    entry, text = stitch.grid_error(err)
    # a sheet with samples: the recorded worst is the largest error, the text is today's printed one
    assert entry == {"worst": float(err.max()), "sampled": 3}
    assert text == f"worst {err.max():.3f} page px of {len(err)} sampled" == "worst 0.051 page px of 3 sampled"
    # no sampled px has a finite warp: nothing to take the largest of, recorded as None and said so
    entry, text = stitch.grid_error(np.array([]))
    assert entry == {"worst": None, "sampled": 0}
    assert text == "worst none: no sampled px has a finite warp"


def test_a_pick_that_is_not_step_3s_says_what_step_3s_candidate_had():
    import agree_series
    table = [[0.0, 165.5, 0.0, 1.0, 3962.0], [0.0, 105.6, 0.69, 0.98, 67.0]]
    assert agree_series.moved_note(0, table) == ""
    note = agree_series.moved_note(1, table)
    assert "step 3's candidate 1" in note and "evidence 166" in note and "new ground 0%" in note
    assert "scale fit 1.00" in note


class _Nan:
    area = float("nan")

    def difference(self, other):
        return self


class _Foot:
    area = 100.0

    def difference(self, other):
        return _Nan()


def test_new_share_refuses_a_nan_area_instead_of_giving_a_full_share():
    with pytest.raises(ValueError, match="not finite"):
        agree.new_share(_Nan(), [])
    with pytest.raises(ValueError, match="not finite"):
        agree.new_share(_Foot(), [shapely.box(0, 0, 1, 1)])


def test_kept_area_lands_on_the_map_the_right_way_up():
    mask = np.zeros((50, 80), bool)
    mask[10:40, 5:75] = True
    mask[10:20, 5:15] = False                   # a notch at the page's top-left (low rows are the top of the page)
    kept = agree.kept_outline(mask)
    assert kept.area == pytest.approx(70 * 30 - 10 * 10)
    assert not kept.contains(shapely.Point(10, 15)) and kept.contains(shapely.Point(10, 35))
    foot = agree.footprint(kept, (2.0, 0.0, np.array([1000.0, 5000.0])))
    assert foot.area == pytest.approx(4 * (70 * 30 - 10 * 10))
    # the page's top is north: rows 10-40 land at y 4,980-4,920; a sign slip in the flip gives 5,020-5,080 (mirrored)
    assert foot.bounds == pytest.approx((1010.0, 4920.0, 1150.0, 4980.0))
    assert not foot.contains(shapely.Point(1020.0, 4970.0))     # the notch (page row 15)
    assert foot.contains(shapely.Point(1020.0, 4930.0))         # page row 35, below it


def test_kept_outline_refuses_a_page_with_nothing_kept():
    with pytest.raises(ValueError, match="keeps nothing"):
        agree.kept_outline(np.zeros((5, 5), bool))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_scale_fit_refuses_a_ground_that_is_not_finite(bad):
    box = shapely.box(0, 0, 1, 1)
    s = {k: [agree.Cand(1.0, box, math.log(9866.0) + 0.01 * n)] for n, k in enumerate("ABCD")}
    s["B"].append(agree.Cand(1.0, box, bad))
    with pytest.raises(ValueError, match="sheet B candidate 2 .*not finite"):
        agree.scale_fit(s, {k: 0 for k in s})


def test_scale_fit_refuses_a_series_share_of_exactly_one():
    # measured (plan-scratch p10/p11): A's and C's picks have the same G to the last bit, so B (whose two others they
    # are) has no spread and no scale evidence, yet B's far candidate still sets the uniform part's range.  A's and
    # C's candidates all sit at the series' G, so EM gives the uniform part no share: pi = 1.0 exactly.
    box, g = shapely.box(0, 0, 1, 1), math.log(9866.0)
    s = {"A": [agree.Cand(1.0, box, g)], "B": [agree.Cand(1.0, box, g + 1e-6), agree.Cand(1.0, box, g - 3.0)],
         "C": [agree.Cand(1.0, box, g)]}
    with pytest.raises(RuntimeError, match="pi is 1.0"):
        agree.scale_fit(s, {"A": 0, "B": 0, "C": 0})


def test_a_sheet_without_control_points_has_no_spread():
    s = seams.Sheet(page=np.array([[0.0, 0.0]]), T=_IdentityT([]), foot=shapely.box(0, 0, 1, 1), today={},
                    ft_per_px=1.0)
    with pytest.raises(ValueError, match="no control points"):
        seams.spread_at(s, 0, _cvec)


def test_seam_picture_refuses_a_box_outside_the_picture_or_without_area():
    import seam_look
    img = np.zeros((100, 100, 3), np.uint8)
    side = {"x0": 0.0, "y1": 1000.0, "ft": 10.0}               # the picture covers x 0-1,000 ft, y 0-1,000 ft
    none, flags = np.zeros((0, 2)), np.zeros(0, bool)
    with pytest.raises(ValueError, match="outside the picture"):
        seam_look._panel(img, side, (5000.0, 900.0, 6000.0, 800.0), none, none, flags, "BEFORE")
    with pytest.raises(ValueError, match="no area"):
        seam_look._panel(img, side, (100.0, 500.0, 100.0, 400.0), none, none, flags, "BEFORE")


def test_seam_picture_refuses_a_stitched_picture_drawn_without_one_of_the_sheets(tmp_path, monkeypatch):
    import seam_look
    (tmp_path / "agree").mkdir()
    (tmp_path / "stitched").mkdir()
    tie = {"a": "1921/a", "i": 0, "b": "1921/b", "j": 0, "kind": "neither"}
    (tmp_path / "agree" / "1921_agree.json").write_text(json.dumps({"ties": [tie]}))
    side = {"x0": 0.0, "y1": 1000.0, "ft": 10.0, "kinds": {"1921/a": "placed_tiled"}}     # sheet b was not drawn
    (tmp_path / "stitched" / "1921_stitched_tiled.json").write_text(json.dumps(side))
    monkeypatch.setattr(sheetdata, "OUT", tmp_path)
    with pytest.raises(SystemExit, match=r"1921_stitched_tiled\.jpg was drawn without 1921/b$"):
        seam_look.main("1921", "a", "b")


def test_two_crossings_of_today_are_told_apart_by_their_street_names():
    import diff_today
    f = frozenset
    rel = diff_today.street_relation
    assert rel(f({"DETROIT ST", "MONTEREY BLVD"}), f({"MONTEREY BLVD", "DETROIT ST"})) == "same streets"
    assert rel(f({"MISSION ST", "ROLPH ST"}), f({"MISSION ST", "NIAGARA AVE"})) == "shares a street"
    assert rel(f({"BERNAL HEIGHTS BLVD", "NEVADA ST", "POWHATTAN AVE"}), f({"NEVADA ST", "POWHATTAN AVE"})) \
        == "shares a street"
    assert rel(f({"DEL VALE AVE", "ENCLINE CT"}), f({"MARIETTA DR", "REPOSA WAY"})) == "no street shared"
    with pytest.raises(ValueError, match="no street name"):
        rel(f(), f({"MISSION ST"}))


def test_overview_dots_and_labels_never_hide_one_another():
    import diff_today
    # a pile like the overview's worst: two coincident dots, two almost on them, one a dot apart, one alone
    true = np.array([[300.0, 300.0], [300.0, 300.0], [303.0, 301.0], [298.0, 305.0], [318.0, 300.0], [700.0, 500.0]])
    need, r = 24.0, 12.0
    shown = diff_today.spread_dots(true, need)
    d = np.hypot(*(shown[:, None] - shown[None]).transpose(2, 0, 1))
    assert d[~np.eye(len(true), dtype=bool)].min() >= need - 1e-6
    assert np.hypot(*(shown[5] - true[5])) == 0            # a dot with room is not moved
    sizes = [(40, 30), (60, 30), (40, 30), (40, 30), (40, 30), (40, 30)]
    boxes = diff_today.place_labels(shown, sizes, r, 1000, 800)
    for k, b in enumerate(boxes):
        assert (b[2] - b[0], b[3] - b[1]) == pytest.approx(sizes[k])
        assert 0 <= b[0] and 0 <= b[1] and b[2] <= 1000 and b[3] <= 800
        for x, y in shown:                                    # no label over any dot
            assert b[2] <= x - r or x + r <= b[0] or b[3] <= y - r or y + r <= b[1]
        for c in boxes[k + 1:]:                               # no label over another
            assert b[2] <= c[0] or c[2] <= b[0] or b[3] <= c[1] or c[3] <= b[1]


def test_an_overview_label_is_never_nearer_another_dot_than_its_own():
    import diff_today
    # dot 1 sits just clear of where dot 0's label would first go (east of it), nearer that spot than dot 0 is
    dots, r = np.array([[100.0, 100.0], [171.0, 110.0]]), 12.0
    boxes = diff_today.place_labels(dots, [(40, 30), (40, 30)], r, 1000, 800)
    for k, b in enumerate(boxes):
        near = np.clip(dots, [b[0], b[1]], [b[2], b[3]])      # each dot's nearest point of the box
        edge = np.hypot(*(dots - near).T)
        centre = np.hypot(*(dots - [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]).T)
        assert edge[k] < edge[1 - k] and centre[k] < centre[1 - k]


def test_ties_on_one_printed_crossing_share_one_group_in_any_order():
    import diff_today
    tie = lambda n, a, b: {"n": n, "a": f"1921/{a}", "i": 0, "b": f"1921/{b}", "j": 0}
    # A-B and C-D start two groups; B-C then joins them: one printed crossing, one group
    rows = [tie(1, "A", "B"), tie(2, "C", "D"), tie(3, "B", "C"), tie(4, "E", "F")]
    groups = diff_today.same_crossing_groups(rows)
    assert sorted(sorted(r["n"] for r in g) for g in groups) == [[1, 2, 3], [4]]


def test_a_tie_without_a_street_name_is_refused_by_name():
    import diff_today
    t = {"a": "1921/20180102094142210", "i": 427, "b": "1921/20180102094149543", "j": 595,
         "today_a": 2087, "today_b": 2089}
    with pytest.raises(ValueError, match=r"1921/20180102094142210 crossing 427 / 1921/20180102094149543 crossing 595"
                                         r" \(today's crossings 2087 / 2089\): no street name"):
        diff_today.tie_relation(t, frozenset(), frozenset({"MISSION ST"}))
    assert diff_today.tie_relation(t, frozenset({"MISSION ST"}), frozenset({"MISSION ST"})) == "same streets"


def test_line_offsets_read_each_sheets_line_band_by_band():
    import spot_look
    a, b = np.zeros((500, 60)), np.zeros((500, 60))
    a[:, 10] = 1.0                                    # a's line: column 10 black all the way down
    b[:250, 22] = 1.0                                 # b's: column 22 in the north band, 25 in the south band
    b[250:, 25] = 1.0
    r = np.arange(500)
    b[r, (r * 7) % 60] = 1.0                          # hatching: a diagonal darkens each column in few rows
    got = spot_look.line_offsets(a, b, x0=1000.0, y1=5000.0, ft=2.0, band_px=250)
    assert got == [(4750.0, 250, 1021.0, 1.0, 1045.0, 1.0, 24.0), (4250.0, 250, 1021.0, 1.0, 1051.0, 1.0, 30.0)]
    # b's south band holds only the hatching: its darkest column (6, black in 5 of 250 rows) is reported as it is
    b[250:, 25] = 0.0
    b[r, (r * 7) % 60] = 1.0
    assert spot_look.line_offsets(a, b, 1000.0, 5000.0, 2.0, 250)[1] == (4250.0, 250, 1021.0, 1.0, 1013.0, 0.02,
                                                                          -8.0)
    # no threshold: a faint line half dark all the way down outweighs a black stroke in a third of the rows
    a[250:, :] = 0.0
    a[250:, 40] = 0.5
    a[250:333, 50] = 1.0
    assert spot_look.line_offsets(a, b, 1000.0, 5000.0, 2.0, 250)[1][2:4] == (1081.0, 0.5)
    # a band with no darkness at all (white, or outside the sheet's map area) is no reading, never a position
    a[250:, :] = 0.0
    assert spot_look.line_offsets(a, b, 1000.0, 5000.0, 2.0, 250)[1] == (4250.0, 250, None, 0.0, 1013.0, 0.02, None)


def test_equally_dark_columns_are_read_at_the_centre_of_their_run():
    import spot_look
    blank = np.zeros((10, 20))
    a = np.zeros((10, 20))
    a[:, 6:8] = 1.0                                   # two adjacent columns equally dark (a saturated 2 px line)
    x = spot_look.line_offsets(a, blank, 1000.0, 5000.0, 2.0, 10)[0][2]
    assert x == 1000.0 + 7.0 * 2.0                    # midway between columns 6 and 7: on the px edge, half a px
    a[:, 8] = 1.0                                     # three adjacent: the middle one, column 7
    assert spot_look.line_offsets(a, blank, 1000.0, 5000.0, 2.0, 10)[0][2] == 1000.0 + 7.5 * 2.0
    a[:, 15] = 1.0                                    # an equally dark column apart from the run: the first run stays
    assert spot_look.line_offsets(a, blank, 1000.0, 5000.0, 2.0, 10)[0][2] == 1000.0 + 7.5 * 2.0
    # a half-px x (columns 3 and 4 tied, enlarged 6x: px 18-23 and 24-29): the bar centred on their shared edge
    assert spot_look.bar_px(1000.0 + 4.0 * 2.0, 1000.0, 2.0, 6) == 24


def test_darkness_has_no_threshold_and_nothing_outside_the_map_area():
    import spot_look
    grey = np.array([[0, 51, 128, 255], [0, 0, 0, 0]], np.uint8)
    kept = np.array([[True, True, True, True], [False, False, True, False]])
    assert spot_look.darkness(grey, kept) == pytest.approx(np.array([[1.0, 0.8, 127 / 255, 0.0], [0, 0, 1.0, 0]]))


def test_ink_is_blended_by_darkness_and_coinciding_ink_multiplies():
    import spot_look
    white, black, mid = (np.full((1, 3), v, np.uint8) for v in (255, 0, 51))
    kept, gone = np.ones((1, 3), bool), np.zeros((1, 3), bool)
    blue, orange = (255, 90, 0), (0, 140, 255)
    img, alpha = spot_look.ink_layer([black], [kept], [blue])
    assert (img == blue).all() and (alpha == 1.0).all()
    img, alpha = spot_look.ink_layer([white], [kept], [blue])
    assert (img == 255).all() and (alpha == 0.0).all()
    img, _ = spot_look.ink_layer([mid], [kept], [blue])             # darkness 0.8: 80% of the way to blue
    assert img[0, 0].tolist() == [255, round(255 - 0.8 * 165), round(255 - 0.8 * 255)]
    img, _ = spot_look.ink_layer([black, black], [kept, kept], [blue, orange])
    assert img[0, 0].tolist() == [0, round(90 * 140 / 255), 0]       # both black: the colours multiply to dark
    img, alpha = spot_look.ink_layer([black], [gone], [blue])       # outside every map area: grey, no ink
    assert (img == spot_look.OUTSIDE).all() and (alpha == 0.0).all()


def _line_args(**kw):
    a = {"box": ["1000", "2000", "3000", "4000"], "window": ["1500", "1600"], "sheets": "A,B"}
    a.update(kw)
    argv = ["1921", *a["box"], "--name", "t"]
    if a["window"] is not None:
        argv += ["--line-window", *a["window"]]
    if a["sheets"] is not None:
        argv += ["--line-sheets", a["sheets"]]
    return argv


@pytest.mark.parametrize("kw, says", [
    ({"box": ["3000", "2000", "1000", "4000"]}, r"the box: X1 must be east of X0 \(given X0 3000, X1 1000\)"),
    ({"box": ["1000", "4000", "3000", "2000"]}, r"the box: Y1 must be north of Y0 \(given Y0 4000, Y1 2000\)"),
    ({"window": ["1600", "1500"]}, r"--line-window: XB must be east of XA \(given XA 1600, XB 1500\)"),
    ({"window": ["1500", "1500"]}, r"--line-window: XB must be east of XA \(given XA 1500, XB 1500\)"),
    ({"window": ["900", "1600"]}, r"--line-window: must lie inside the box's x 1000-3000 \(given 900-1600\)"),
    ({"window": ["1500", "3100"]}, r"--line-window: must lie inside the box's x 1000-3000 \(given 1500-3100\)"),
    ({"sheets": "A,B,C"}, r"--line-sheets: needs two different sheet names, comma separated \(given 'A,B,C'\)"),
    ({"sheets": "A"}, r"--line-sheets: needs two different sheet names, comma separated \(given 'A'\)"),
    ({"sheets": "A,A"}, r"--line-sheets: needs two different sheet names, comma separated \(given 'A,A'\)"),
    ({"sheets": None}, r"--line-window and --line-sheets go together"),
])
def test_spot_refuses_bad_arguments_before_any_warping(monkeypatch, capsys, kw, says):
    import spot_look
    monkeypatch.setattr(spot_look.warpbox, "warp_box", lambda *a: pytest.fail("warped"))
    monkeypatch.setattr(spot_look, "main", lambda *a, **k: pytest.fail("ran"))
    with pytest.raises(SystemExit) as e:
        spot_look.cli(_line_args(**kw))
    assert e.value.code == 2
    assert re.search(says, capsys.readouterr().err)


def _placed(out, sid, kinds=("placed_tiled", "placed_agree")):
    for kind in kinds:
        f = out / kind / sid / "transform.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}")


def test_spot_refuses_a_line_sheet_that_cannot_reach_the_box_before_any_warping(tmp_path, monkeypatch, capsys):
    import spot_look
    for s in ("A", "B", "C"):
        _placed(tmp_path, f"1921/{s}")
    monkeypatch.setattr(sheetdata, "OUT", tmp_path)
    monkeypatch.setattr(spot_look.run_series, "sheets_of", lambda series: ([f"1921/{s}" for s in "ABCD"], []))
    far = {"1921/A": (0, 0, 5000, 5000), "1921/B": (90000, 0, 95000, 5000), "1921/C": (0, 0, 5000, 5000)}
    monkeypatch.setattr(spot_look, "_border_world", lambda sid, kind: shapely.box(*far[sid]))
    monkeypatch.setattr(spot_look.warpbox, "warp_box", lambda *a: pytest.fail("warped"))
    for sheets, missing in (("A,B", "1921/B"), ("A,D", "1921/D")):          # B is far off; D has no placement
        with pytest.raises(SystemExit) as e:
            spot_look.cli(_line_args(sheets=sheets))
        assert e.value.code == 2
        err = capsys.readouterr().err
        assert f"--line-sheets: {missing} is not a placed sheet of 1921 that may reach the box" in err
        assert "(those that may: 1921/A, 1921/C)" in err


def test_a_sheet_without_a_placement_is_left_out_by_name(tmp_path):
    import spot_look
    _placed(tmp_path, "1921/A")
    _placed(tmp_path, "1921/B", ("placed_tiled",))                         # Part 1 only
    placed, left = spot_look.placed_only(["1921/A", "1921/B", "1921/C"], tmp_path)
    assert placed == ["1921/A"]
    assert left == {"1921/B": ["placed_agree"], "1921/C": ["placed_tiled", "placed_agree"]}


def test_before_caption_says_same_as_step_3_only_when_every_sheet_is(tmp_path):
    import spot_look

    def put(kind, sid, text):
        f = tmp_path / kind / sid / "transform.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)

    for kind in ("placed", "placed_tiled"):
        put(kind, "1921/A", '{"t": 1}')
        put(kind, "1921/B", '{"t": 2}')
    same = "BEFORE (Part 1; for these sheets the same as step 3)"
    assert spot_look.before_label(tmp_path, ["1921/A", "1921/B"]) == same
    put("placed_tiled", "1921/B", '{"t": 2.0}')       # same numbers, other bytes: not the same file
    assert spot_look.before_label(tmp_path, ["1921/A", "1921/B"]) == "BEFORE (Part 1; differs from step 3: 1921/B)"
    (tmp_path / "placed" / "1921/A" / "transform.json").unlink()
    assert spot_look.before_label(tmp_path, ["1921/A", "1921/B"]) == \
        "BEFORE (Part 1; differs from step 3: 1921/A, 1921/B)"
    # step 3 draws placed_lines first, then placed (stitch.py --kinds placed_lines,placed): as Lake Merced, a
    # placed_tiled that is placed_lines' bytes is step 3's, whatever placed/ holds
    put("placed", "1921/A", '{"t": 1}')
    put("placed_tiled", "1921/B", '{"t": 2}')
    put("placed_tiled", "1921/A", '{"lines": 1}')
    put("placed_lines", "1921/A", '{"lines": 1}')
    assert spot_look.before_label(tmp_path, ["1921/A", "1921/B"]) == same
    put("placed_lines", "1921/B", '{"lines": 2}')     # B's step 3 is now its placed_lines, which placed_tiled is not
    assert spot_look.before_label(tmp_path, ["1921/A", "1921/B"]) == "BEFORE (Part 1; differs from step 3: 1921/B)"


def test_a_bar_sits_on_the_centre_of_the_column_the_measurement_picked():
    import spot_look
    # window from x 1000 ft at 2 ft per px, enlarged 4x: column c (centre x 1000 + (c + 0.5) * 2) spans px 4c..4c+3
    assert spot_look.bar_px(1021.0, 1000.0, 2.0, 4) == 42          # column 10: px 40-43, centre 42
    assert spot_look.bar_px(1001.0, 1000.0, 2.0, 4) == 2           # column 0
    assert spot_look.bar_px(None, 1000.0, 2.0, 4) is None          # no ink in the band: no bar


def test_marks_stay_at_least_4_px_wide_when_the_line_picture_is_shrunk_to_1800_px():
    import spot_look
    assert spot_look.mark_sizes(1800)["bar"] == 4
    assert spot_look.mark_sizes(7301)["bar"] == 17               # the Glen Park line picture's size (5792 x 7301)
    assert spot_look.mark_sizes(5956)["bar"] == 14               # a longer side that is not a multiple of 1800
    for long_px in (1800, 2500, 3999, 4000, 5956, 6000, 7999):
        s = spot_look.mark_sizes(long_px)
        shrink = 1800 / long_px
        assert s["bar"] * shrink >= 4 > (s["bar"] - 1) * shrink  # both sheets' bars: the narrowest still 4 px wide
        assert s["tick"] * shrink >= 3 - 1e-9                    # ticks stay 3 px
        assert not {"bar_wide", "bar_narrow", "edge"} & set(s)   # one width for both sheets, no edge to close a gap


def test_pieces_are_gridded_to_the_smallest_longer_side():
    import spot_look
    # four pieces 1300 x 1940 px, 40 px apart: 2 x 2 gives 2640 x 3920 (longer side 3920), the smallest
    assert spot_look.piece_grid(4, 1300, 1940, 40) == 2
    assert spot_look.piece_grid(4, 1300, 400, 40) == 1           # short pieces stack in one column
    assert spot_look.piece_grid(1, 1300, 1940, 40) == 1


def test_band_text_reports_each_band_as_measured():
    import spot_look
    assert spot_look.band_text((2097870.0, 92, 6000025.0, 0.954, 6000036.0, 0.976, 10.9), "blue", "green") == \
        ["y 2097870", "+10.9 ft", "blue ink 0.95", "green ink 0.98"]
    assert spot_look.band_text((2100375.0, 92, 5999949.0, 0.126, None, 0.0, None), "blue", "green") == \
        ["y 2100375", "no offset", "blue ink 0.13", "green no ink"]


def _pair_args(**kw):
    a = {"box": ["1000", "2000", "3000", "4000"], "sheets": "A,B", "window": ["1500", "1600"], "arrow": "3000",
         "clear": None}
    a.update(kw)
    argv = ["1921", *a["box"], "--name", "t", "--sheets", a["sheets"], "--line-window", *a["window"],
            "--arrow-y", a["arrow"]]
    if a["clear"] is not None:
        argv += ["--keep-clear", *a["clear"]]
    return argv


@pytest.mark.parametrize("kw, says", [
    ({"box": ["3000", "2000", "1000", "4000"]}, r"the box: X1 must be east of X0 \(given X0 3000, X1 1000\)"),
    ({"box": ["1000", "4000", "3000", "2000"]}, r"the box: Y1 must be north of Y0 \(given Y0 4000, Y1 2000\)"),
    ({"sheets": "A,B,C"}, r"--sheets: needs two different sheet names, comma separated \(given 'A,B,C'\)"),
    ({"sheets": "A,A"}, r"--sheets: needs two different sheet names, comma separated \(given 'A,A'\)"),
    ({"window": ["1600", "1500"]}, r"--line-window: XB must be east of XA \(given XA 1600, XB 1500\)"),
    ({"window": ["900", "1600"]}, r"--line-window: must lie inside the box's x 1000-3000 \(given 900-1600\)"),
    ({"clear": ["2000", "3000", "1500", "3500"]}, r"--keep-clear: X1 must be east of X0 \(given X0 2000, X1 1500\)"),
])
def test_pair_picture_refuses_bad_arguments_before_any_warping(monkeypatch, capsys, kw, says):
    import spot_pair
    monkeypatch.setattr(spot_pair.warpbox, "warp_box", lambda *a: pytest.fail("warped"))
    monkeypatch.setattr(spot_pair, "main", lambda *a, **k: pytest.fail("ran"))
    with pytest.raises(SystemExit) as e:
        spot_pair.cli(_pair_args(**kw))
    assert e.value.code == 2
    assert re.search(says, capsys.readouterr().err)


def test_same_within_one_scan_px_of_the_coarser_sheet_compares_the_signed_offsets():
    import spot_pair
    assert spot_pair.same_within_scan_px(16.1, 16.5, 5.21)          # the Glen Park magnifiers: unchanged
    assert spot_pair.same_within_scan_px(-16.1, -21.3, 5.21)        # within one px, same side: the same
    assert not spot_pair.same_within_scan_px(16.1, 21.4, 5.21)      # a little over one px: not
    assert not spot_pair.same_within_scan_px(19.0, 13.7, 5.21)      # more than one px apart
    assert not spot_pair.same_within_scan_px(16.1, 16.5, 0.3)       # a finer scan tells them apart
    assert not spot_pair.same_within_scan_px(-16.1, 16.1, 5.21)     # the copies swapped sides: the line moved 32 ft


def test_one_rule_decides_what_the_arrowed_line_did():
    import spot_pair
    change = spot_pair.line_change
    assert change(15.1, 15.9, 5.215) == "unchanged"                 # both apart, the same within a scan px
    assert change(19.4, 9.6, 5.215) == "changed"                    # both apart, closer by more than a scan px
    assert change(15.1, 2.0, 5.215) == "closed"                     # apart, then under a scan px: cannot be told
    assert change(15.1, -5.2, 5.215) == "closed"                    # from none, either side
    assert change(2.0, 15.0, 5.215) == "opened"                     # one line, then apart
    assert change(1.0, -2.0, 5.215) == "one line"                   # under a scan px before and after
    assert change(-16.1, 16.1, 5.215) == "swapped"                  # apart on the other side
    # one line up to the bound as the plates state it (5.215 ft rounded up to 5.3), so what is said and what is
    # decided cannot differ: a gap exactly at the scan px, or at the stated bound, is one line; just over it is apart
    assert change(15.1, 5.215, 5.215) == "closed"
    assert change(15.1, 5.3, 5.215) == "closed"
    assert change(15.1, 5.31, 5.215) == "changed"
    for b, a in ((None, 15.9), (15.1, None)):
        with pytest.raises(ValueError, match="no gap to show: no reading of a sheet in the magnified ground"):
            change(b, a, 5.215)


def test_a_two_copy_gap_always_prints_above_the_stated_one_line_bound():
    import spot_pair
    assert spot_pair.stated_bound(5.215) == 5.3                     # rounded up to a tenth of a foot
    assert spot_pair.stated_bound(5.3) == 5.3                       # already a tenth: not pushed up by float noise
    assert spot_pair.stated_bound(0.3) == 0.3
    gap = lambda g: spot_pair.gap_ft_text(g, 5.215)
    assert gap(5.31) == "5.4"                                        # 5 would not be above 5.3: a tenth, rounded up
    assert gap(6.4) == "6" and gap(6.6) == "7"                       # whole feet clearly above the bound
    assert gap(-15.1) == "15" and gap(15.9) == "16"                  # the Glen Park pair, as before
    for g in (5.215, 5.3, -2.0):                                     # within the bound: one line, never a gap
        with pytest.raises(ValueError, match="within the stated one-line bound of 5.3 ft"):
            gap(g)
    for g in np.arange(5.301, 9.0, 0.007):                           # every printed gap lies above the bound
        assert float(gap(g)) > spot_pair.stated_bound(5.215)


def test_the_verdict_and_the_printed_gap_judge_the_bound_in_the_same_rounded_tenths():
    import spot_pair
    # a hair above 5.3 in float is 5.3 in the printed tenths: one line, never "two copies, about 5.3 ft apart"
    for hair in (5.300000000000001, 5.30000000004):
        assert spot_pair.within_bound(hair, 5.215)
        assert spot_pair.line_change(15.1, hair, 5.215) == "closed"
        assert spot_pair.plate_lines(2.0, hair, 5.215)["placed_agree"] == \
            ["one line:", "the two copies agree to within 5.3 ft"]
        with pytest.raises(ValueError, match="within the stated one-line bound"):
            spot_pair.gap_ft_text(hair, 5.215)
    assert not spot_pair.within_bound(5.31, 5.215)
    assert spot_pair.line_change(15.1, 5.31, 5.215) == "changed"
    assert spot_pair.plate_lines(2.0, 5.31, 5.215)["placed_agree"] == ["two copies of this line,", "about 5.4 ft apart"]
    assert spot_pair.within_bound(5.215, 5.215) and spot_pair.within_bound(-5.3, 5.215)


def test_a_missing_reading_says_whether_the_sheet_has_no_ink_or_no_map_there():
    import spot_pair
    r = {"x_a": 6000007.3, "x_b": None}
    names = ("1921/A", "1921/B")
    assert spot_pair.reading_problem(r, (True, True), names) == "sheet 1921/B has no ink at the arrow"
    assert spot_pair.reading_problem(r, (True, False), names) == "the arrow is outside sheet 1921/B's map area"
    assert spot_pair.reading_problem({"x_a": None, "x_b": None}, (False, True), names) == \
        "the arrow is outside sheet 1921/A's map area; sheet 1921/B has no ink at the arrow"
    assert spot_pair.reading_problem({"x_a": 1.0, "x_b": 2.0}, (True, True), names) is None


def test_pair_plates_follow_the_rule_in_plain_words():
    import spot_pair
    two = lambda n: ["two copies of this line,", f"about {n} ft apart"]
    one = ["one line:", "the two copies agree to within 5.3 ft"]        # 5.215 ft scan px, rounded up to a tenth
    p = spot_pair.plate_lines
    assert p(2.0, 5.31, 5.215) == {"placed_tiled": one, "placed_agree": two("5.4")}   # never "about 5" under 5.3
    assert p(16.1, 16.6, 5.215) == {"placed_tiled": two(16),
                                    "placed_agree": ["still two copies,", "about 17 ft apart: unchanged"]}
    assert p(19.4, 9.6, 5.215) == {"placed_tiled": two(19), "placed_agree": two(10)}
    assert p(19.4, 2.0, 5.215) == {"placed_tiled": two(19), "placed_agree": one}
    assert p(2.0, 15.0, 5.215) == {"placed_tiled": one, "placed_agree": two(15)}
    assert p(1.0, -2.0, 5.215) == {"placed_tiled": one, "placed_agree": one}
    assert p(-16.1, 16.1, 5.215) == {"placed_tiled": two(16),
                                     "placed_agree": ["still two copies,", "about 16 ft apart, now on the other side"]}
    with pytest.raises(ValueError, match="no gap to show"):
        p(16.1, None, 5.215)
    # the bound is never smaller than the gap it covers, nor 0 ft for a fine scan
    assert p(0.2, 0.0, 0.3)["placed_agree"] == ["one line:", "the two copies agree to within 0.3 ft"]


def test_pair_note_says_where_the_change_is():
    import spot_pair
    ties = {"n": 51, "before": 35.9, "after": 15.6}
    head = ("Where the sheets agree the ink is dark. Blue and green side by side = they disagree. Across the grid, "
            "crossings both sheets drew went from 36 to 16 ft apart (median of 51); ")
    note = lambda b, a: spot_pair.note_text(ties, b, a, 5.215)
    assert note(15.1, 15.9) == head + "the arrowed line did not close."
    assert note(19.4, -9.6) == head + "the arrowed line's copies swapped sides, now about 10 ft apart."
    assert note(19.4, 9.6) == head + "the arrowed line went from about 19 to 10 ft apart."
    assert note(19.4, 2.0) == head + "the arrowed line closed (to within 5.3 ft)."
    assert note(2.0, 15.0) == head + "the arrowed line came apart, now about 15 ft."
    assert note(2.0, 5.31) == head + "the arrowed line came apart, now about 5.4 ft."
    assert note(1.0, -2.0) == head + "the arrowed line was one line before and after (to within 5.3 ft)."


def test_the_verdict_recorded_is_the_one_the_plates_and_note_are_built_from():
    import spot_pair
    ties = {"n": 51, "before": 35.9, "after": 15.6}
    w = spot_pair.wording(ties, 6.0, 2.0, 5.215)       # apart, then under a scan px: closed (the old key said "same")
    assert w["line_change"] == "closed"
    assert w["plates"] == spot_pair.plate_lines(6.0, 2.0, 5.215)
    assert w["plates"]["placed_agree"] == ["one line:", "the two copies agree to within 5.3 ft"]
    assert w["note"] == spot_pair.note_text(ties, 6.0, 2.0, 5.215) and w["note"].endswith("closed (to within 5.3 ft).")
    assert set(w) == {"line_change", "plates", "note"}
    # copies that coincide at the magnifier are drawn and worded as one line, not refused
    w = spot_pair.wording(ties, 0.0, 0.0, 5.215)
    assert w["line_change"] == "one line" and w["plates"]["placed_tiled"][0] == "one line:"


def test_the_plates_number_is_read_from_the_magnifiers_own_ground():
    import spot_pair
    # a magnifier 40 px square at 0.5 ft per px from x 100, y 1000; the line window x 105-115 holds columns 10-29
    a, b = np.zeros((40, 40)), np.zeros((40, 40))
    a[:, 14] = 1.0                                   # a's line at column 14 (x 107.25), b's at 21 and 22 (tie)
    b[:, 21:23] = 1.0
    b[:, 35] = 1.0                                   # outside the window: never read
    r = spot_pair.magnifier_reading(a, b, 100.0, 1000.0, 0.5, (105.0, 115.0))
    assert (r["x_a"], r["x_b"]) == (107.25, 111.0)
    assert r["b_minus_a"] == 3.75 and r["ink_share_a"] == 1.0
    assert r["px_ft"] == 0.5 and r["band_rows"] == 40          # every row of the magnifier, one band
    assert r["x_range"] == [105.0, 115.0] and r["y_range"] == [980.0, 1000.0]
    r = spot_pair.magnifier_reading(a, b, 100.0, 1000.0, 0.5, (95.0, 108.0))   # clipped to the magnifier's ground
    assert r["x_range"] == [100.0, 108.0] and r["x_b"] is None and r["b_minus_a"] is None


def test_magnifier_draws_one_scan_px_of_the_coarser_sheet_6_px_wide_in_a_whole_view():
    import spot_pair
    # Glen Park: map 4.693 ft per px, coarser scan px 5.215 ft, picture 7605 px long shown whole at 1800 px: 23x
    assert spot_pair.inset_zoom(5.215, 4.693, 7605) == 23
    for scan, ft, long_px in ((5.215, 4.693, 7605), (5.215, 4.693, 1800), (2.0, 2.0, 7999), (9.0, 2.72, 3000)):
        z = spot_pair.inset_zoom(scan, ft, long_px)
        seen = lambda k: scan / ft * k * 1800 / long_px
        assert seen(z) >= 6 > seen(z - 1)                        # the smallest whole enlargement that does it
    with pytest.raises(ValueError, match="no scan px"):
        spot_pair.inset_zoom(0.0, 2.72, 5600)


@pytest.mark.parametrize("kw, says", [
    # the magnified ground 100 ft below the box's top edge
    ({"arrow": "3900"}, r"the magnified ground, \d+ ft square centred on x 1550, y 3900, does not lie inside the box x "
                        r"1000-3000, y 2000-4000: --arrow-y and the line window's middle must be at least \d+ ft "
                        r"inside it"),
    # kept-clear ground on both sides of the line window: no room for the magnifier wherever the copies lie in it
    ({"clear": ["1000", "2000", "1500", "4000", "--keep-clear", "1600", "2000", "3000", "4000"]},
     r"no room for the magnifier \(\d+ px square, \d+ px from the arrow's tip\) beside the line window x 1500-1600 at "
     r"y 3000, in a panel \d+ x \d+ px clear of the line window and the --keep-clear ground"),
])
def test_what_the_planned_layout_cannot_hold_is_refused_before_any_warping(tmp_path, monkeypatch, capsys, kw, says):
    import spot_pair
    for s in ("A", "B"):
        _placed(tmp_path, f"1921/{s}")
    monkeypatch.setattr(sheetdata, "OUT", tmp_path)
    monkeypatch.setattr(spot_pair.run_series, "sheets_of", lambda series: (["1921/A", "1921/B"], []))
    monkeypatch.setattr(spot_pair.warpbox, "own_ft_per_px", lambda sid, kind: {"1921/A": 5.215, "1921/B": 4.693}[sid])
    monkeypatch.setattr(spot_pair.warpbox, "warp_box", lambda *a, **k: pytest.fail("the magnifier was warped"))
    monkeypatch.setattr(spot_pair.spot_look, "covering", lambda *a, **k: pytest.fail("the box was warped"))
    with pytest.raises(SystemExit) as e:
        spot_pair.cli(_pair_args(**kw))
    assert e.value.code == 2
    assert re.search(says, capsys.readouterr().err)


def test_the_magnifier_has_room_when_some_tip_in_the_line_window_leaves_it_room():
    import spot_pair
    # panel 2000 x 1500 px, a 400 px inset, arrow 100 px, tip clearance 10 px; the window spans columns 1200-1260
    room = lambda keep: spot_pair.magnifier_room(2000, 1500, 400, (1200, 1260), 700, 10, 100, keep)
    assert room([]) is None
    assert room([(0, 0, 1000, 1500)]) is None                  # west blocked: east of the window has room
    assert room([(0, 0, 1000, 1500), (1500, 0, 2000, 1500)]).startswith("no room for the magnifier (400 px square")
    # an inset that only fits west when the copies lie towards the window's east side still has room
    assert room([(0, 0, 700, 1500), (1500, 0, 2000, 1500)]) is None


def test_magnifier_sits_beside_its_spot_clear_of_what_must_stay_visible():
    import spot_pair
    # panel 2000 x 1500 px, a 400 px inset, arrow 100 px; the arrow's tip just west of the line at (1200, 700), or
    # just east of it at (1260, 700): west first, centred on the tip's row
    w, e = (1200, 700), (1260, 700)
    assert spot_pair.inset_place(2000, 1500, 400, w, e, 100, []) == (700, 500, "west")
    # moved inside the panel near the top
    assert spot_pair.inset_place(2000, 1500, 400, (1200, 50), (1260, 50), 100, []) == (700, 0, "west")
    # no room to the west: east of the east tip
    assert spot_pair.inset_place(2000, 1500, 400, (300, 700), (360, 700), 100, []) == (460, 500, "east")
    # west is kept clear (the circled 13, say): east
    assert spot_pair.inset_place(2000, 1500, 400, w, e, 100, [(650, 600, 760, 640)]) == (1360, 500, "east")
    # a keep-clear box only touching the inset's edge does not block it
    assert spot_pair.inset_place(2000, 1500, 400, w, e, 100, [(1100, 0, 1300, 1500)]) == (700, 500, "west")
    with pytest.raises(ValueError, match="no room for the magnifier beside the spot at \\(1200, 700\\)"):
        spot_pair.inset_place(2000, 1500, 400, w, e, 100, [(0, 0, 900, 1500), (1500, 0, 2000, 1500)])


def test_the_magnified_ground_must_lie_inside_the_box():
    import spot_pair
    box = (1000.0, 2000.0, 3000.0, 4000.0)
    assert spot_pair.ground_problem(box, (2000.0, 3000.0), 241.4) is None
    assert spot_pair.ground_problem(box, (2000.0, 3880.0), 240.0) is None        # touching the top edge
    assert spot_pair.ground_problem(box, (2000.0, 3880.0), 240.2) is not None    # just over it
    for centre in ((2000.0, 3900.0), (2000.0, 2100.0), (1100.0, 3000.0), (2900.0, 3000.0)):
        msg = spot_pair.ground_problem(box, centre, 241.4)
        assert msg == (f"the magnified ground, 241 ft square centred on x {centre[0]:.0f}, y {centre[1]:.0f}, does "
                       f"not lie inside the box x 1000-3000, y 2000-4000: --arrow-y and the line window's middle must "
                       f"be at least 121 ft inside it")


def test_pair_ties_are_the_two_sheets_crossings_in_the_box_either_way_round():
    import spot_pair
    t = lambda a, b, x, y, bf, af: {"a": a, "b": b, "target": [x, y], "before_ft": bf, "after_ft": af,
                                    "kind": "neither"}
    ties = [t("S/A", "S/B", 10, 10, 30.0, 10.0), t("S/B", "S/A", 20, 20, 50.0, 20.0),
            t("S/A", "S/B", 30, 30, 40.0, 30.0),
            t("S/A", "S/C", 15, 15, 99.0, 99.0),       # another pair
            t("S/A", "S/B", 500, 15, 99.0, 99.0)]      # outside the box
    assert spot_pair.pair_ties(ties, "S/A", "S/B", (0, 0, 100, 100)) == {"n": 3, "before": 40.0, "after": 20.0}
    assert spot_pair.pair_ties(ties, "S/A", "S/D", (0, 0, 100, 100)) == {"n": 0, "before": None, "after": None}
