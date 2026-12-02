"""sfzmaps.place.rough and sfzmaps.place.placeref: the district boxes, the way up, the allowances read from the
table, and the start from what is known."""
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import shapely

from sfzmaps import config
from sfzmaps.place import rough
from sfzmaps.place.placeref import Allowances, City
from sfzmaps.place.rough import MissingDistrict, MissingWayUp, RoughInput

FIXTURE = Path(__file__).parent / "fixtures" / "place" / "allowance_table_p08_last_band.json"


def table_from_fixture() -> dict:
    """The allowance table as `Allowances` takes it ({"bands": [...]}): p08's last band (the band every reader uses,
    `fingerprint.cells_vec`, `Allowances.tol`) behind a made-up earlier band at the same distances with twice its
    spreads, so a reader that took the wrong band would read other numbers."""
    band = json.loads(FIXTURE.read_text())["band"]
    earlier = {**band, "cells": [{**c, "core": 2 * c["core"], "broad": 2 * c["broad"]} for c in band["cells"]]}
    return {"bands": [earlier, band]}


cells = table_from_fixture()["bands"][-1]["cells"]
first_cell = cells[0]


def test_the_allowances_read_the_tables_last_band():
    allow = Allowances(table_from_fixture(), extra=0.2668791165534588,           # p08's measured extra (the
                       training=("2000-digital-zoning/2000-digital-zoning-p08",))  # spike's fd for that sheet)
    core, broad, share = allow.cvec(np.array([858.3]))
    assert (core[0], broad[0]) == (first_cell["core"], first_cell["broad"])   # the r 858.3 ft cell
    assert allow.tol == 3 * math.sqrt(2) * min(c["core"] for c in cells)
    assert allow.keep_share == 1 - 0.2668791165534588


# Rows copied from the hand-made inputs as of 2026-11-29 (inputs/page_kinds.csv rows 18 and 24, inputs/districts.csv
# rows excelsior, glen_park and sunnyside), written into the test's own inputs folder: no test reads the repository's.
# The way up of row 24 (Section 12, scanned with north at its right edge) as recorded 2026-12-01.
_PAGE_KINDS = (
    "series,sheet,kind,checked,maps,district,district_checked,way_up,way_up_checked\r\n"
    "1921,20180102094341084,map,owner 2026-11-19 (not in the non-map list),,,,,\r\n"
    "1921,20180102100525362,map,owner 2026-11-19 (not in the non-map list),,excelsior; glen_park; sunnyside,"
    "\"claude 2026-11-27, by eye from the scan\",90,\"claude 2026-12-01, by eye from the scan\"\r\n")
_DISTRICTS = (
    "district,west,south,east,north,covers\n"
    "excelsior,-122.4450,37.7080,-122.4150,37.7320,\"Excelsior, Outer Mission, Crocker-Amazon, Mission Terrace\"\n"
    "glen_park,-122.4480,37.7280,-122.4250,37.7440,\"Glen Park, Diamond Heights, Glen Canyon\"\n"
    "sunnyside,-122.4620,37.7250,-122.4370,37.7360,\"Sunnyside, Westwood Park, Balboa Park, City College\"\n")


def _inputs_copy(edit: tuple[str, str] | None = None) -> None:
    """The copied rows written as inputs/page_kinds.csv and inputs/districts.csv in the test's inputs folder
    (config.INPUTS_DIR, under tmp_path); `edit` = (old text, new text) changes one row of page_kinds."""
    config.INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.INPUTS_DIR / "districts.csv").write_text(_DISTRICTS)
    text = _PAGE_KINDS
    if edit:
        assert text.count(edit[0]) == 1
        text = text.replace(*edit)
    (config.INPUTS_DIR / "page_kinds.csv").write_text(text)


def test_a_sheet_with_a_district_gets_the_box_round_its_names(tmp_path, monkeypatch):
    _inputs_copy()
    from pyproj import Transformer
    # the box round all three names: west of sunnyside, south of excelsior, east of excelsior, north of glen_park
    w, s, e, n = -122.4620, 37.7080, -122.4150, 37.7440
    xs, ys = Transformer.from_crs("EPSG:4326", "EPSG:2227", always_xy=True).transform([w, w, e, e], [s, n, s, n])
    assert np.array_equal(rough.district_box("1921/20180102100525362"),
                          [[min(xs), min(ys)], [max(xs), max(ys)]])


def test_a_sheet_with_no_district_row_is_refused_naming_page_kinds(tmp_path, monkeypatch):
    _inputs_copy()
    with pytest.raises(MissingDistrict, match="inputs/page_kinds.csv"):
        rough.district_box("1921/20180102094341084")    # a row with an empty district (a duplicate scan's)


def test_an_unknown_district_name_is_refused_naming_districts_csv(tmp_path, monkeypatch):
    _inputs_copy(("excelsior; glen_park", "excelsior; glen park"))
    with pytest.raises(MissingDistrict, match="inputs/districts.csv.*glen park"):
        rough.district_box("1921/20180102100525362")    # "glen park" for glen_park


def test_a_bad_cell_in_districts_csv_is_refused_naming_the_file_row_and_column(tmp_path, monkeypatch):
    _inputs_copy()
    text = _DISTRICTS.replace("glen_park,-122.4480,", "glen_park,,")
    (config.INPUTS_DIR / "districts.csv").write_text(text)
    with pytest.raises(MissingDistrict, match="inputs/districts.csv.*'glen_park'.*`west`"):
        rough.names()


# ---------------------------------------------------------------- the way up

def test_the_recorded_way_up_is_the_turn_in_the_spectrums_convention(tmp_path, monkeypatch):
    _inputs_copy()
    assert rough.way_up("1921/20180102100525362") == math.pi / 2          # north at the scan's right edge
    _inputs_copy((",90,", ",-90,"))
    assert rough.way_up("1921/20180102100525362") == -math.pi / 2         # north at its left edge
    _inputs_copy((",90,", ",0,"))
    assert rough.way_up("1921/20180102100525362") == 0.0                  # north at its top


def test_a_sheet_with_no_way_up_is_refused_naming_the_file_and_column(tmp_path, monkeypatch):
    _inputs_copy()
    with pytest.raises(MissingWayUp, match="inputs/page_kinds.csv.*`way_up`"):
        rough.way_up("1921/20180102094341084")          # a row with an empty way_up (a duplicate scan's)
    _inputs_copy((",90,", ",,"))
    with pytest.raises(MissingWayUp, match="1921/20180102100525362: no way up in inputs/page_kinds.csv"):
        rough.way_up("1921/20180102100525362")


def test_a_half_turn_or_odd_way_up_is_refused(tmp_path, monkeypatch):
    for bad in ("180", "45", "north"):                  # owner: no sheet is scanned upside down; quarter turns only
        _inputs_copy((",90,", f",{bad},"))
        with pytest.raises(MissingWayUp, match=f"`way_up` is '{bad}'.*0, 90 or -90"):
            rough.way_up("1921/20180102100525362")


# ---------------------------------------------------------------- the kept outline

def test_short_side_of_a_pixel_outline_is_right_and_quiet():
    mask = np.zeros((50, 80), bool)
    mask[10:40, 5:75] = True                                      # 70 wide, 30 high: axis-aligned edges
    mask[10:20, 5:15] = False                                     # a notch; the rectangle around it is the same
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert rough.short_side_px(rough.kept_outline(mask)) == pytest.approx(30.0)


def test_the_kept_outline_is_in_page_px_with_its_notch():
    mask = np.zeros((50, 80), bool)
    mask[10:40, 5:75] = True
    mask[10:20, 5:15] = False                   # a notch at the page's top-left (low rows are the top of the page)
    kept = rough.kept_outline(mask)
    assert kept.area == pytest.approx(70 * 30 - 10 * 10)
    assert not kept.contains(shapely.Point(10, 15)) and kept.contains(shapely.Point(10, 35))


def test_kept_outline_refuses_a_page_with_nothing_kept():
    with pytest.raises(ValueError, match="keeps nothing"):
        rough.kept_outline(np.zeros((5, 5), bool))


# ---------------------------------------------------------------- a made-up city and allowances, for the start below

def _grid_city() -> City:
    """A 10 x 10 grid of 400 ft blocks (the spike's synthetic city's block, test_place_fingerprint._synthetic_city),
    its crossings and its streets, at EPSG:2227-sized coordinates."""
    o = np.array([6e6, 2.1e6])
    xy = np.array([(i * 400.0, j * 400.0) for i in range(10) for j in range(10)]) + o
    lines = [np.array([[i * 400.0, 0.0], [i * 400.0, 3600.0]]) + o for i in range(10)] + \
            [np.array([[0.0, j * 400.0], [3600.0, j * 400.0]]) + o for j in range(10)]
    return City(xy=xy, status=np.full(len(xy), "today"), lines=lines)


def _allow() -> Allowances:
    return Allowances(table_from_fixture(), extra=0.2668791165534588,
                      training=("2000-digital-zoning/2000-digital-zoning-p08",))


# ---------------------------------------------------------------- the start from what is known (the owner's method)
# Each sheet: its kept frame laid on its box at one of its series' shared sizes and at its known turn (way up plus the
# box's print turn), then the street-crossing matching near that start.  Numbers below were measured on the real sheets
# on 2026-12-01 (pipeline/data/place/stitch-pipeline/owner-method/sizes.json, result-1948.json, boxes.json,
# spread.json): each source is named where it is used.

# 1921's 14 sheets' first spectrum answers as G (ft per px x the kept frame's short side), and every sheet's other
# two answers; Section 14 (20180102094355582) answers 20,076 ft first, about twice the others (sizes.json)
_G1921_FIRST = [10094.1, 9917.7, 9867.4, 9647.1, 9733.3, 10034.4, 10090.0, 9901.6, 9871.2, 9815.8, 9894.4, 9859.7,
                20075.9, 9771.6]
_G1921_EVERY = _G1921_FIRST + [7042.4, 14111.0, 13933.9, 7023.9, 19672.8, 4924.6, 19233.6, 21362.9, 4857.6, 19502.6,
                               4982.9, 20005.8, 5060.9, 20217.4, 6977.6, 13981.0, 4951.1, 19680.3, 4132.9, 4923.4,
                               4938.1, 14909.1, 10951.3, 19657.5, 28205.6, 15871.4, 3972.9, 19579.5]
# 1948's 14 sheets' first answers and the others (sizes.json): sheets 2, 3, 5A and 14 print more ground per frame
_G1948_FIRST = [10162.4, 9882.3, 9682.4, 9737.4, 9759.2, 11411.9, 11741.4, 11287.3, 10096.2, 10817.0, 10253.6, 10082.8,
                10069.2, 10035.3]
_G1948_EVERY = _G1948_FIRST + [7125.6, 14349.3, 4932.0, 4140.2, 19400.7, 4856.5, 19413.6, 4835.4, 19554.6, 8699.0,
                               10020.7, 8496.5, 8315.5, 16578.8, 22729.8, 5633.2, 20229.8, 5064.0, 11314.9, 5398.5,
                               20545.2, 22367.9, 20203.0, 5032.1, 20075.1, 14432.4, 20007.6, 5008.4]


def test_a_lone_odd_size_answer_is_neither_a_group_nor_a_size_any_sheet_tries():
    g = rough.size_groups(_G1921_FIRST, _G1921_EVERY)
    assert g.k == 1                                            # Section 14's 20,076 ft predicts no other sheet
    assert g.sizes == [pytest.approx(9884.0, rel=1e-3)]       # sizes.json: 9,884 ft, sd 1.28%
    assert g.sd_log == pytest.approx(0.01277, rel=0.02)
    assert g.loo[1] > max(v for k, v in g.loo.items() if k != 1)
    # fits with many groups collapse their spread and never settle: counted, not chosen
    assert g.unsettled and 1 not in g.unsettled


def test_a_series_printed_at_two_sizes_gets_two_groups():
    g = rough.size_groups(_G1948_FIRST, _G1948_EVERY)
    assert g.k == 2
    assert g.sizes == [pytest.approx(9977.0, rel=1e-3), pytest.approx(11313.0, rel=1e-3)]


def test_two_sheets_have_one_size_and_one_sheet_its_own():
    assert rough.size_groups([9867.4, 9901.6], [9867.4, 9901.6, 4924.6, 19672.8]).sizes == [
        pytest.approx(math.exp((math.log(9867.4) + math.log(9901.6)) / 2), rel=1e-6)]
    one = rough.size_groups([9867.4], [9867.4, 4924.6, 19672.8])
    assert (one.k, one.sizes, one.sd_log) == (1, [9867.4], None)


# result-1948.json: the best match score (and matched pairs) of each sheet at each of 1948's two sizes (G 9,977 and
# 11,313 ft), after the trimmed crossing fit: sheet 13 (printed small) and sheet 2 (printed large)
_G1948 = (9976.634344080863, 11313.133806242491)
_SCORE_AT = {"1948/13": {_G1948[0]: (133763.8432577059, 707), _G1948[1]: (3201.3308695419064, 196)},
             "1948/2": {_G1948[0]: (3262.0481919441227, 200), _G1948[1]: (225365.30389904932, 825)}}


def _matching_by_size(monkeypatch, sid, short):
    """the matching machinery replaced by measured numbers: each size's frame-on-box start gives one local spike at
    the start itself, its trimmed fit keeps it, and its match scores as measured at that size"""
    fp = rough.fingerprint
    monkeypatch.setattr(fp, "District", lambda *a: None)
    monkeypatch.setattr(fp, "turned", lambda scan, s, th: s)
    monkeypatch.setattr(fp, "local_vote", lambda s, district, tol, t0, sd, **k: [(1.0, np.asarray(t0, float))])
    monkeypatch.setattr(fp, "tricp", lambda scan, pl, *a: (pl, None, None, 1))

    def match(scan, pl, *a):
        score, n = _SCORE_AT[sid][min(_G1948, key=lambda G: abs(G / short - pl[0]))]
        return {"score": score, "pairs": [(0, 0)] * n}
    monkeypatch.setattr(fp, "match", match)


@pytest.mark.parametrize("sid, size", [("1948/13", 0), ("1948/2", 1)])
def test_each_sheet_tries_every_size_of_its_series_and_its_own_match_picks(monkeypatch, sid, size):
    short = 4000.0
    _matching_by_size(monkeypatch, sid, short)
    laid = [(G, (G / short, 0.0, np.array([6.0e6, 2.1e6]))) for G in _G1948]
    found = rough.local_candidates(np.zeros((5, 2)), laid, _grid_city(), _allow(), 400.0,
                                   np.array([[6.0e6, 2.1e6], [6.01e6, 2.11e6]]), np.array([134.0, 195.0]))
    assert [c["size_G"] for c in found] == [_G1948[size], _G1948[1 - size]]      # both sizes tried, best first
    assert found[0]["pl"][0] == _G1948[size] / short


def test_a_far_spike_with_more_votes_loses_to_one_near_the_start():
    """1921 Section 14: a wrong spike 681 ft from the frame-on-box start outscored the right one by the unweighted
    vote; the shift spread round the start (134 ft east, 195 ft north: measured on 1921, spread.json) keeps the vote
    near the start.  Synthetic: crossings scattered at random; the scan holds 40 of them moved to the start's
    neighbourhood and 120 others moved 681 ft away from it."""
    rng = np.random.default_rng(20261201)
    city = rng.uniform(0, 8000, (1500, 2)) + [6.0e6, 2.1e6]
    t0 = np.array([30.0, -40.0])                               # the frame-on-box start's shift
    far = t0 + 681.0 * np.array([math.cos(1.0), math.sin(1.0)])
    near = t0 + np.array([20.0, 35.0])                         # the right place, within the spread
    scan = np.vstack([city[:40] - near, city[200:320] - far])
    fp = rough.fingerprint
    district = fp.District(city, np.array([city.min(0), city.max(0)]), fp.zone_ft(city))
    tol = _allow().tol
    local = fp.local_vote(scan, district, tol, t0, np.array([134.0, 195.0]), n_peaks=1)
    assert np.hypot(*(local[0][1] - near)) < fp.BIN_FT


# ---- the turn, the box, the anchors' spread and the refusals: inputs written into the test's own inputs folder

_KNOWN_PAGE_KINDS = (
    "series,sheet,kind,checked,maps,district,district_checked,way_up,way_up_checked\n"
    "1935,20180102102853571-p08,map,owner,,section_8,test,90,test\n"
    "1921,20180102094142210,map,owner,,section_1,test,0,test\n"
    "1935,20180102102853571-p01,map,owner,,section_1,test,90,test\n")
# inputs/print_turns.csv rows as committed 2026-12-01: Section 8 printed on the diagonal (1935 p08), Section 1 at +8.78
# (1935 p01) and, on 1921's own plate, at +6.91
_PRINT_TURNS = ("district,series,print_turn,read_on,read_by\n"
                "section_8,,-45.87,test,test\nsection_1,,8.78,test,test\nsection_1,1921,6.91,test,test\n")
_KNOWN_DISTRICTS = ("district,west,south,east,north,covers\n"
                    "section_8,-122.423998,37.754578,-122.368347,37.798725,test\n"
                    "section_1,-122.426910,37.774689,-122.386193,37.813884,test\n")
# inputs/sheet_anchors.csv's 1935 p01 row (Leavenworth St at Turk St and at Lombard St)
_ANCHOR_HEAD = ("series,sheet,a1_street1,a1_street2,a1_px_x,a1_px_y,a1_ground_x_ft,a1_ground_y_ft,a1_node_cnn,"
                "a2_street1,a2_street2,a2_px_x,a2_px_y,a2_ground_x_ft,a2_ground_y_ft,a2_node_cnn,"
                "ground_source,read_by\n")
_ANCHORS = _ANCHOR_HEAD + ("1935,20180102102853571-p01,LEAVENWORTH,TURK,1312.0,1151.0,6008560.7,2113151.5,24934000,"
                           "LEAVENWORTH,LOMBARD,3872.5,1181.0,6007575.1,2120239.6,25530000,test,test\n")


def _known_inputs(print_turns=_PRINT_TURNS, anchors=_ANCHORS):
    config.INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.INPUTS_DIR / "page_kinds.csv").write_text(_KNOWN_PAGE_KINDS)
    (config.INPUTS_DIR / "districts.csv").write_text(_KNOWN_DISTRICTS)
    (config.INPUTS_DIR / "print_turns.csv").write_text(print_turns)
    (config.INPUTS_DIR / "sheet_anchors.csv").write_text(anchors)


def _rotated_mask(deg: float, h: int = 2000, w: int = 2800) -> np.ndarray:
    """a kept frame: a w x h rectangle turned `deg` counter-clockwise on the scan (y up), in a larger page (half the
    1935 sheets' kept frames a side, so a pixel's step turns its edge by under 0.03 degrees)"""
    a = math.radians(deg)
    yy, xx = np.mgrid[0:h + 200, 0:w + 200].astype(float)
    x, y = xx - (w + 200) / 2, -(yy - (h + 200) / 2)            # scan coordinates, y up, about the page's centre
    u, v = x * math.cos(a) + y * math.sin(a), -x * math.sin(a) + y * math.cos(a)
    return (np.abs(u) <= w / 2) & (np.abs(v) <= h / 2)


def test_a_diagonal_section_starts_at_its_recorded_turn():
    _known_inputs()
    turn = rough.start_turn("1935/20180102102853571-p08")
    # way up 90 plus Section 8's print turn -45.87: the scan turned 44.13 deg (boxes.json)
    assert math.degrees(turn) == pytest.approx(44.13, abs=0.05)


def test_a_series_own_print_turn_holds_for_its_sheets_and_the_shared_one_for_the_others():
    _known_inputs()
    assert math.degrees(rough.print_turn("1921/20180102094142210")) == pytest.approx(6.91)
    assert math.degrees(rough.print_turn("1935/20180102102853571-p01")) == pytest.approx(8.78)


def test_a_sheet_whose_box_has_no_print_turn_is_refused_naming_the_file_and_column():
    _known_inputs(print_turns="district,series,print_turn,read_on,read_by\nsection_1,,9.40,test,test\n")
    with pytest.raises(rough.MissingPrintTurn, match=r"1935/20180102102853571-p08: .*inputs/print_turns.csv.*"
                                                     r"`print_turn`.*section_8"):
        rough.print_turn("1935/20180102102853571-p08")
    _known_inputs(print_turns="district,series,print_turn,read_on,read_by\nsection_8,,about -45,test,test\n")
    with pytest.raises(rough.MissingPrintTurn, match="inputs/print_turns.csv.*`print_turn` is 'about -45'"):
        rough.print_turn("1935/20180102102853571-p08")


def test_the_frame_laid_on_its_box_is_centred_on_it_at_the_size_and_turn():
    rect = np.array([[0.0, 0.0], [560.0, 0.0], [560.0, -400.0], [0.0, -400.0]])     # scan coordinates, y up
    box = np.array([[6.0e6, 2.1e6], [6.02e6, 2.11e6]])
    s, th, t = rough.frame_on_box(17.5, math.radians(-45.46), rect, box)
    w = rough.fingerprint.apply(s, th, t, rect)
    assert (s, th) == (17.5, math.radians(-45.46))
    assert (w.min(0) + w.max(0)) / 2 == pytest.approx(box.mean(0))


def test_the_anchors_give_the_similarity_through_their_two_corners():
    _known_inputs()
    s, th, t = rough.anchor_placements()["1935/20180102102853571-p01"]
    for px, ground in (((1312.0, 1151.0), (6008560.7, 2113151.5)), ((3872.5, 1181.0), (6007575.1, 2120239.6))):
        assert rough.fingerprint.apply(s, th, t, np.array([[px[0], -px[1]]]))[0] == pytest.approx(ground)


def test_a_bad_cell_in_sheet_anchors_csv_is_refused_naming_the_file_row_and_column():
    _known_inputs(anchors=_ANCHORS.replace(",3872.5,", ",about 3870,"))
    with pytest.raises(rough.MissingAnchors, match="inputs/sheet_anchors.csv.*1935/20180102102853571-p01.*`a2_px_x`"):
        rough.anchor_placements()


def test_the_spread_is_the_rms_of_the_anchored_sheets_offsets_per_axis():
    # two of 1921's measured offsets (owner-method spread.json: Section 10 and Section 8)
    sd = rough.start_spread({"1921/a": np.array([-101.0, -429.0]), "1921/b": np.array([-353.0, -333.0])}, "1921")
    assert sd == pytest.approx([math.sqrt((101 ** 2 + 353 ** 2) / 2), math.sqrt((429 ** 2 + 333 ** 2) / 2)])


def test_a_series_with_no_anchored_sheet_is_refused_naming_the_anchors_file():
    with pytest.raises(rough.MissingAnchors, match="1948: no sheet .*inputs/sheet_anchors.csv"):
        rough.start_spread({}, "1948")


def _known_input(sid, keep=None):
    keep = _rotated_mask(0.0, 400, 560) if keep is None else keep
    return RoughInput(sid, np.zeros((0, 2)), np.zeros((600, 760), bool), keep)


def test_known_starts_refuse_before_any_work(monkeypatch):
    city = _grid_city()
    monkeypatch.setattr(rough.fingerprint, "turn_scale", lambda *a, **k: pytest.fail("worked before refusing"))
    sid = "1935/20180102102853571-p08"
    _known_inputs(print_turns="district,series,print_turn,read_on,read_by\n")
    with pytest.raises(rough.MissingPrintTurn, match="inputs/print_turns.csv"):
        rough.known_starts({sid: _known_input(sid)}, city, _allow())
    _known_inputs()
    with pytest.raises(rough.MissingKeptFrame, match=f"{sid}: its frame cut keeps nothing.*outside.png"):
        rough.known_starts({sid: _known_input(sid, np.zeros((600, 760), bool))}, city, _allow())
    with pytest.raises(rough.MissingAnchors, match="1935: no sheet .*inputs/sheet_anchors.csv"):
        rough.known_starts({sid: _known_input(sid)}, city, _allow())       # p08 has no anchors row
    no_way_up = _KNOWN_PAGE_KINDS.replace("section_8,test,90,", "section_8,test,,")
    (config.INPUTS_DIR / "page_kinds.csv").write_text(no_way_up)
    with pytest.raises(MissingWayUp, match="inputs/page_kinds.csv.*`way_up`"):
        rough.known_starts({sid: _known_input(sid)}, city, _allow())
    (config.INPUTS_DIR / "page_kinds.csv").write_text(_KNOWN_PAGE_KINDS.replace(",section_8,test,90,", ",,test,90,"))
    with pytest.raises(MissingDistrict, match="inputs/page_kinds.csv"):
        rough.known_starts({sid: _known_input(sid)}, city, _allow())
