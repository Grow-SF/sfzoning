"""sfzmaps.place.reference and the data/placeref files (sfzmaps.place.placeref): today's crossings, the distance fit
and the allowance table, the real matches, the stretch spread, and the files.

Apart from `test_fit_distances_with_badly_drawn_crossings` and `test_allowance_table_recovers_known_spread`, the numbers
are measured: today's map's node join 1.1244 ft and retired split 12.394 ft and its median crossing spacing 223.18 ft
(`reference.build_city` on data/ref/streets.parquet, and `bands_for`'s first band, 446.36 ft, on 2000 p08); 2000 p08's
distance fit against #76's trial placement (core 3.369 ft, broad 25.68 ft, badly drawn share of the real 0.4507, extra
0.2669; under data/warp's placement they are 2.089 ft, 12.77 ft, 0.523, 0.3285) and its scale under today's placement
(4.036 ft/px); the 2000 map's stretch spread 0.0092 (M0) and the warp's grid spacing 50 px
(`probabilistic.GRID_SPACING`)."""
import csv
import json
import math

import cv2
import numpy as np
import pytest
import shapely
from PIL import Image

from sfzmaps import config
from sfzmaps.place import crossings, placeref, reference
from sfzmaps.place.crossings import Crossings
from sfzmaps.place.fingerprint import apply
from sfzmaps.place.placeref import Allowances, City
from sfzmaps.transform import GCP, Correction, SheetTransform

from place_synthetic import allowance_table as fixture_table

JOIN_FT, SPLIT_FT = 1.1244038508988852, 12.393678197336598      # today's map (build_city on data/ref)
SPACING_FT = 223.18                                             # today's median crossing spacing
CORE_FT, BROAD_FT, BROAD_SHARE, EXTRA = 3.369, 25.68, 0.4507, 0.2669  # 2000 p08 against #76's trial placement
FT_PER_PX = 4.036                                               # 2000 p08 under today's placement
STRETCH = 0.0092                                                # M0's stretch spread of the 2000 map
GRID_PX = 50.0                                                  # the warp's correction grid spacing


# ---------------------------------------------------------------- the fits (moved)

def test_fit_distances_with_badly_drawn_crossings():
    rng = np.random.default_rng(4)
    n, rho = 6000, 6e-6
    kind = rng.choice(3, n, p=[0.55, 0.15, 0.30])            # well drawn, badly drawn, nothing there
    ray = lambda s, k: s * np.sqrt(-2 * np.log(rng.random(k)))
    d = np.where(kind == 0, ray(4.0, n), np.where(kind == 1, ray(18.0, n),
                                                    np.sqrt(-np.log(rng.random(n)) / (math.pi * rho))))
    fit = reference.fit_distances3(d, np.full(n, rho))
    assert abs(fit["core"] - 4.0) / 4.0 < 0.1
    assert abs(fit["broad"] - 18.0) / 18.0 < 0.15
    assert abs(fit["extra"] - 0.30) < 0.03
    assert abs(fit["broad_share_of_real"] - 0.15 / 0.70) < 0.04


def _synthetic_sheet(n=400, sd=5.0, seed=5):
    rng = np.random.default_rng(seed)
    W = rng.random((n, 2)) * 8000 + [6e6, 2.1e6]
    s, th, t = 1 / 4.0, math.radians(2.0), np.array([300.0, -900.0])       # map ft -> scan px (y up)
    P = apply(s, th, t, W + rng.normal(0, sd, (n, 2)))
    return P, W


def test_allowance_table_recovers_known_spread():
    bands = [(800.0, 1131.0), (1600.0, 2263.0)]
    tab = lambda sd: reference.allowance_table(*_synthetic_sheet(sd=sd), bands_ft=bands, r_bins=6, codes_per_band=300,
                                               rng=np.random.default_rng(0), adaptive=False)
    t0, t5, t10 = tab(0.0), tab(5.0), tab(10.0)
    noise_median = 5.0 * math.sqrt(2 * math.log(2))           # one crossing's own error, no code-fit error
    for b0, b5, b10 in zip(t0["bands"], t5["bands"], t10["bands"]):
        cells = [c for c in b5["cells"] if c["n"] >= 200]
        assert cells
        assert all(c["median"] < 1e-6 for c in b0["cells"] if "median" in c)       # perfect data: no error
        assert all(c["median"] >= noise_median - (c["median_hi"] - c["median_lo"]) for c in cells)
        assert cells[-1]["median"] > cells[0]["median"]       # the code's fit error grows with distance
        for c5, c10 in zip(b5["cells"], b10["cells"]):        # errors scale with the drawing error
            if "median" in c5:
                assert abs(c10["median"] / c5["median"] - 2) < 0.05


def test_an_em_fit_still_moving_at_its_stop_keeps_its_last_round_and_says_so():
    """the distance fits keep the approved stop (EM_ROUNDS, last round kept) and record how they stopped"""
    rng = np.random.default_rng(0)
    d = np.where(rng.random(500) < 1 - BROAD_SHARE, CORE_FT, BROAD_FT) * np.sqrt(-2 * np.log(rng.random(500)))
    for fit in (reference.fit_two_rayleigh(d, iters=3),
                reference.fit_distances3(d, np.full(len(d), 1 / SPACING_FT ** 2), iters=3)):
        assert fit["stop"]["settled"] is False and fit["stop"]["rounds"] == 3
        assert max(fit["stop"]["last_step"].values()) > 0 and fit["core"] > 0
    settled = reference.fit_two_rayleigh(d)
    assert settled["stop"]["settled"] is True and settled["stop"]["rounds"] < reference.EM_ROUNDS
    assert settled["stop"]["last_step"]["s1_ft"] < reference.EM_SIGMA_TOL * settled["broad"]


# ---------------------------------------------------------------- today's crossings

def _plus(arm_ft: float) -> list:
    """four active segments from the origin, east, north, west and south"""
    return [shapely.LineString([(0.0, 0.0), (dx * arm_ft, dy * arm_ft)])
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1))]


def _reference(lines, active):
    active = np.asarray(active, bool)
    return reference.build_reference(lines, active, reference.inactive_medians(lines, active), JOIN_FT, SPLIT_FT)


def test_a_node_of_three_active_ends_is_todays_crossing_and_a_kept_retired_end_makes_a_retired_one():
    # one inactive segment ending at the crossing and running diagonally away, far from every active street (its
    # median distance to them is SPACING_FT / (2 sqrt 2) = 79 ft, over the retired split)
    gone = shapely.LineString([(0.0, 0.0), (SPACING_FT / math.sqrt(2), SPACING_FT / math.sqrt(2))])
    xy, status, counts = _reference(_plus(SPACING_FT) + [gone], [True] * 4 + [False])
    assert sorted(status.tolist()) == ["retired", "today"]          # the arms' far ends are single ends: nothing
    np.testing.assert_array_equal(xy, np.zeros((2, 2)))
    assert counts == {"inactive_dropped": 0, "inactive_kept": 1}
    xy, status, _ = _reference(_plus(SPACING_FT), [True] * 4)          # without it: today's crossing alone
    assert status.tolist() == ["today"]


def test_an_inactive_segment_lying_on_an_active_street_is_dropped():
    # bookkeeping: an inactive copy of the east arm, a few ft off it (under the retired split), makes no crossing
    copy = shapely.LineString([(0.0, SPLIT_FT / 4), (SPACING_FT, SPLIT_FT / 4)])
    _, status, counts = _reference(_plus(SPACING_FT) + [copy], [True] * 4 + [False])
    assert status.tolist() == ["today"]
    assert counts == {"inactive_dropped": 1, "inactive_kept": 0}


# ---------------------------------------------------------------- the real matches

def _truth() -> SheetTransform:
    """page px (x, row) -> ft at FT_PER_PX, rows down: four corner GCPs (an affine-only placement)"""
    x0, y0 = 6.0e6, 2.12e6
    corners = [(0.0, 0.0), (5000.0, 0.0), (0.0, 5000.0), (5000.0, 5000.0)]
    return SheetTransform([GCP(px, py, x0 + FT_PER_PX * px, y0 - FT_PER_PX * py, "auto") for px, py in corners],
                          config.TPS_SMOOTHING)


def _drawn_sheet(n_grid: int, seed: int):
    """today's crossings on an n_grid x n_grid grid SPACING_FT apart, and a sheet's found crossings: each map crossing
    drawn with chance 1 - EXTRA, well (CORE_FT) or badly (BROAD_FT, share BROAD_SHARE), plus the EXTRA share found
    where nothing is; map crossing 0 drawn twice, 3 ft off (row 0) and 1 ft off (the last row). Returns the city, the
    truth, the crossings and the page grid."""
    rng = np.random.default_rng(seed)
    truth = _truth()
    g = np.arange(n_grid) * SPACING_FT + 200 * FT_PER_PX
    gx, gy = np.meshgrid(g, g)
    page_grid = np.c_[gx.ravel(), gy.ravel()] / FT_PER_PX                    # map crossings on the page, px
    city_xy = truth.to_world(page_grid)
    city = City(xy=city_xy, status=np.full(len(city_xy), "today"), lines=[])
    drawn = rng.random(len(city_xy)) >= EXTRA
    sd = np.where(rng.random(len(city_xy)) < BROAD_SHARE, BROAD_FT, CORE_FT) / FT_PER_PX
    found = page_grid[drawn] + rng.normal(size=(int(drawn.sum()), 2)) * sd[drawn, None]
    n_extra = int(round(EXTRA / (1 - EXTRA) * drawn.sum()))
    extra = page_grid.min(0) + rng.random((n_extra, 2)) * np.ptp(page_grid, axis=0)
    near, far = page_grid[0] + [1.0 / FT_PER_PX, 0.0], page_grid[0] + [0.0, 3.0 / FT_PER_PX]
    xy = np.vstack([far, found[1:] if drawn[0] else found, extra, near])
    c = Crossings(xy=xy, arms=[np.zeros(3)] * len(xy), width_px=np.ones(len(xy)), reach_px=np.ones(len(xy)),
                  skeleton=np.zeros((2, 2), bool))
    return city, truth, c, page_grid


def test_a_map_crossing_keeps_only_its_nearest_found_crossing():
    # map crossing 0 drawn twice: 1 ft and 3 ft off (both well within a well-drawn crossing's spread)
    city, truth, c, _ = _drawn_sheet(20, seed=3)
    xy, city_xy = c.xy, city.xy
    rm = reference.real_matches(c, truth, city)
    assert len(xy) - 1 in rm["idx"] and 0 not in rm["idx"]                 # the nearer of the two kept
    assert len(np.unique(rm["W"], axis=0)) == len(rm["W"])                  # one found crossing per map crossing
    np.testing.assert_array_equal(rm["P"], xy[rm["idx"]] * [1, -1])         # scan px, y up
    i0 = int(np.flatnonzero(rm["idx"] == len(xy) - 1)[0])
    np.testing.assert_array_equal(rm["W"][i0], city_xy[0])
    assert rm["found"] == len(xy)


def _training_sheet(tmp_path, monkeypatch, n_grid=10, with_correction=True):
    """the training sheet's files in a tmp data folder: its crossings (data/streets) and today's placement
    (data/warp: `_truth` with a zero correction on the warp's grid, or none); returns the city and crossings"""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    series, sheet = reference.TRAINING_SERIES, reference.ALLOWANCE_SHEETS[0]
    city, truth, c, page_grid = _drawn_sheet(n_grid, seed=5)
    crossings.save(crossings.path(tmp_path / "data" / "streets", series, sheet), c, {"test": "synthetic"})
    folder = tmp_path / "data" / "warp" / series / sheet
    folder.mkdir(parents=True)
    doc = truth.to_json()
    if with_correction:
        n = int(np.ceil(page_grid.max() / GRID_PX)) + 3
        Correction(grid=np.zeros((2, n, n)), spacing=GRID_PX, origin=np.array([-GRID_PX, -GRID_PX])).save(
            folder / "correction.npz", kind="test")
        doc["correction"] = {"file": "correction.npz"}
    (folder / "transform.json").write_text(json.dumps(doc))
    return city, c, truth


def test_the_stage_measures_the_last_band_alone_from_its_own_seed(tmp_path, monkeypatch):
    city, c, truth = _training_sheet(tmp_path, monkeypatch)
    calls = []
    band_codes = reference.band_codes

    def spy(W, lo, hi, m=None):
        calls.append((lo, hi))
        return band_codes(W, lo, hi, m)
    monkeypatch.setattr(reference, "band_codes", spy)
    allow, record = reference.measure_allowances(city)
    rm = reference.real_matches(c, truth, city)
    bands = reference.bands_for(rm["W"], city.xy)
    assert len(bands) > 1 and calls == [bands[-1]]                    # one band sampled: the last
    calls.clear()
    want = reference.allowance_table(rm["P"], rm["W"], bands[-1:], rng=np.random.default_rng(reference.TABLE_SEED))
    assert allow.table == {"bands": want["bands"]}
    assert allow.extra == rm["fd"]["extra"] and allow.training == (
        f"{reference.TRAINING_SERIES}/{reference.ALLOWANCE_SHEETS[0]}",)
    assert record["truth"] == f"warp/{reference.TRAINING_SERIES}/{reference.ALLOWANCE_SHEETS[0]}"
    assert (record["found"], record["real"]) == (len(c.xy), len(rm["P"]))
    assert record["band_edges_ft"] == [list(b) for b in bands]
    assert len(record["em_stops"]) == sum("core" in x for x in want["bands"][0]["cells"])


def test_the_allowances_refuse_a_truth_without_its_correction_and_missing_crossings(tmp_path, monkeypatch):
    city, _, _ = _training_sheet(tmp_path, monkeypatch, with_correction=False)
    with pytest.raises(ValueError, match="has no correction"):
        reference.measure_allowances(city)
    with pytest.raises(FileNotFoundError, match="sfzmaps build streets-2000-digital-zoning"):
        reference.measure_allowances(city, streets_root=tmp_path / "nowhere")


# ---------------------------------------------------------------- the stretch spread

def _affine_correction(slopes) -> Correction:
    origin = np.array([-GRID_PX, -GRID_PX])
    n = 23
    cols, rows = np.meshgrid(np.arange(n), np.arange(n))
    x, y = origin[0] + cols * GRID_PX, origin[1] + rows * GRID_PX
    a, b, c, d = slopes
    return Correction(grid=np.stack([0.5 + a * x + b * y, -1.0 + c * x + d * y]), spacing=GRID_PX, origin=origin)


def test_an_affine_correction_stretches_nothing():
    keep = np.ones((1000, 1000), bool)
    J = reference.correction_jacobians(_affine_correction((STRETCH, -STRETCH / 2, STRETCH / 3, STRETCH)), keep)
    assert len(J) > 100
    np.testing.assert_allclose(J[0], [[1 + STRETCH, -STRETCH / 2], [STRETCH / 3, 1 + STRETCH]], atol=1e-12)
    out = reference.stretch_spread([J])
    assert out["value"] < 1e-12 and out["per_sheet"][0] < 1e-12


def test_the_stretch_pools_every_node_of_every_sheet():
    eye = np.eye(2)
    a, b = STRETCH, 2 * STRETCH
    sheet_a = np.stack([eye, eye, eye + [[a, 0.0], [0.0, 0.0]]])           # median I: K = 0, 0, [[a, 0], [0, 0]]
    sheet_b = np.stack([eye] * 4 + [eye + [[0.0, b], [0.0, 0.0]]])          # median I: K = 0 x 4, [[0, b], [0, 0]]
    out = reference.stretch_spread([sheet_a, sheet_b])
    assert out["nodes"] == 8
    assert out["value"] == pytest.approx(math.sqrt((a * a + b * b) / (4 * 8)), rel=1e-12)     # 4 entries a node
    assert out["per_sheet"] == pytest.approx([math.sqrt(a * a / 12), math.sqrt(b * b / 20)], rel=1e-12)


def _warped_sheet(tmp_path, series, sheet, corr, shape=(1000, 1000)):
    folder = tmp_path / "data" / "warp" / series / sheet
    folder.mkdir(parents=True)
    if corr is not None:
        corr.save(folder / "correction.npz", kind="test")
    (folder / "transform.json").write_text(json.dumps({"smoothing": config.TPS_SMOOTHING, "gcps": []}))
    frame = tmp_path / "data" / "frame" / series / sheet
    frame.mkdir(parents=True)
    cv2.imwrite(str(frame / "outside.png"), np.zeros(shape, np.uint8))
    work = tmp_path / "data" / "work" / series / sheet
    work.mkdir(parents=True)
    Image.new("L", (shape[1], shape[0])).save(work / "page.png")


def test_the_stretch_reads_every_warped_sheet_less_the_duplicates(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "data" / "work")
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
    series = reference.TRAINING_SERIES
    bent = Correction(grid=np.stack([np.sin(np.arange(23 * 23).reshape(23, 23) / 7.0)] * 2), spacing=GRID_PX,
                      origin=np.array([-GRID_PX, -GRID_PX]))
    _warped_sheet(tmp_path, series, "p1", _affine_correction((STRETCH, 0, 0, STRETCH)))
    _warped_sheet(tmp_path, series, "p2", _affine_correction((0, STRETCH, STRETCH, 0)))
    _warped_sheet(tmp_path, series, "p3", bent)                         # a duplicate scan: left out
    _warped_sheet(tmp_path, series, "p4", None)                         # no correction: left out
    (tmp_path / "inputs" / series).mkdir(parents=True)
    with (tmp_path / "inputs" / series / "duplicate_scans.csv").open("w", newline="") as f:
        csv.writer(f).writerows([["sheet", "kept", "reason"], ["p3", "p2", "test"]])
    out = reference.measure_stretch()
    assert sorted(out["per_sheet"]) == ["p1", "p2"]
    assert out["stretch_spread"] < 1e-12
    on = len(reference.correction_jacobians(_affine_correction((0, 0, 0, 0)), np.ones((1000, 1000), bool)))
    assert out["nodes"] == 2 * on


def test_a_stitched_placement_is_never_read_as_the_reference_truth_or_stretch(tmp_path, monkeypatch):
    # the guard for the day the training series is itself placed by the stitch: its data/warp folders then hold
    # composites, not the sheet warp's own fits
    from sfzmaps.place import warpkind
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "data" / "work")
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
    series = reference.TRAINING_SERIES
    _warped_sheet(tmp_path, series, "p1", _affine_correction((STRETCH, 0, 0, STRETCH)))
    folder = tmp_path / "data" / "warp" / series / "p1"
    doc = json.loads((folder / "transform.json").read_text())
    (folder / "transform.json").write_text(json.dumps({**doc, "placement": warpkind.STITCHED}))
    with pytest.raises(ValueError, match=r"p1: a stitched placement.*the reference's stretch spread"):
        reference.measure_stretch()
    with pytest.raises(ValueError, match=r"p1: a stitched placement.*the reference's allowances"):
        reference._truth(series, "p1")


# ---------------------------------------------------------------- the files

def test_the_reference_files_round_trip(tmp_path):
    city = City(xy=np.array([[6.0e6, 2.1e6], [6.0e6 + SPACING_FT, 2.1e6], [6.0e6, 2.1e6]]),
                status=np.array(["today", "today", "retired"]),
                lines=[np.array([[6.0e6, 2.1e6], [6.0e6 + SPACING_FT, 2.1e6]]),
                       np.array([[6.0e6, 2.1e6], [6.0e6, 2.1e6 + 100.0], [6.0e6 + 5.0, 2.1e6 + SPACING_FT]])])
    allow = Allowances(table=fixture_table(), extra=EXTRA, training=("2000-digital-zoning/2000-digital-zoning-p08",))
    record = {"truth": "warp/2000-digital-zoning/2000-digital-zoning-p08", "found": 604, "real": 446,
              "fd": {"core": CORE_FT, "broad": BROAD_FT, "extra": EXTRA, "broad_share_of_real": BROAD_SHARE}}
    stretch = {"stretch_spread": STRETCH, "nodes": 46973, "per_sheet": {"2000-digital-zoning-p08": 0.0076},
               "source": "test"}
    first, second = tmp_path / "a", tmp_path / "b"
    for root in (first, second):
        placeref.save_city(root, city, JOIN_FT, SPLIT_FT)
        placeref.save_allowances(root, allow, record)
        placeref.save_stretch(root, stretch)
    for name in ("today.npz", "allowances.json", "stretch.json"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    got_city, got_allow, got_stretch = placeref.load(first)
    np.testing.assert_array_equal(got_city.xy, city.xy)
    assert got_city.status.tolist() == city.status.tolist() and got_city.status.dtype.kind == "U"
    assert len(got_city.lines) == 2
    for a, b in zip(got_city.lines, city.lines):
        np.testing.assert_array_equal(a, b)
    assert got_allow == allow
    assert got_stretch == STRETCH
    saved = json.loads((first / "allowances.json").read_text())
    assert {k: saved[k] for k in record} == record
    with pytest.raises(ValueError, match="may not hold"):
        placeref.save_allowances(tmp_path / "c", allow, {"extra": 0.5})
