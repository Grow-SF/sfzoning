"""The score (issue #69, spec "The score: alignment with streets, in feet"): block-boundary offsets measured by cuts
across today's streets, on a synthetic page with a known answer.

The page: four blocks around two crossing streets (page x 320 and page y 320), with a street round them, each block
printed as its outline (a 3 px line centred on the block's edge), at 4 ft/px north-up.  Today's geometry is the
same blocks and centre lines, so an exact placement reads 0 everywhere."""
import json

import geopandas as gpd
import numpy as np
import shapely

from sfzmaps import config
from sfzmaps.place import inputs, measures


class Affine:
    """A plain affine placement: world = A @ px + t."""

    def __init__(self, A, t):
        self.A, self.t = np.asarray(A, float), np.asarray(t, float)

    def to_world(self, px):
        return np.asarray(px, float) @ self.A.T + self.t

    def to_page(self, w):
        return (np.asarray(w, float) - self.t) @ np.linalg.inv(self.A).T

    def ft_per_px(self, shape):
        return float(np.sqrt(abs(np.linalg.det(self.A))))


FT_PER_PX = 4.0
EXACT = Affine([[FT_PER_PX, 0.0], [0.0, -FT_PER_PX]], [6_000_000.0, 2_100_000.0])   # page x east, page y south
QUARTER_PX_FT = 0.25 * FT_PER_PX
SIZE = 640
LINE_PX = 3
# the blocks in page px (x0, y0, x1, y1): A north-west, B north-east, C south-west, D south-east
BLOCKS = {"A": (48, 48, 312, 312), "B": (328, 48, 592, 312), "C": (48, 328, 312, 592), "D": (328, 328, 592, 592)}
GRID_PX = 280                                       # the grid's period: one block and one street


def _world_box(x0, y0, x1, y1):
    sw, ne = EXACT.to_world(np.array([[x0, y1], [x1, y0]], float))
    return shapely.box(*sw, *ne)


# the fixture's street nodes (page px -> node cnn): the middle crossing is node 20
NODES = {(320, 40): 10.0, (320, 320): 20.0, (40, 320): 30.0, (320, 600): 40.0, (600, 320): 50.0,
         (40, 40): 1.0, (600, 40): 2.0, (40, 600): 3.0, (600, 600): 4.0}


def _street(cnn, name, a, b):
    w = EXACT.to_world(np.array([a, b], float))
    return {"cnn": cnn, "street": name, "streetname": f"{name} ST", "st_type": "ST", "f_node_cnn": NODES.get(a),
            "t_node_cnn": NODES.get(b), "active": True, "geometry": shapely.LineString(w)}


def _geometry():
    lots = gpd.GeoDataFrame({"block_num": [f"000{i + 1}" for i in range(4)],
                             "geometry": [_world_box(*b) for b in BLOCKS.values()]}, crs=config.WORK_CRS)
    streets = gpd.GeoDataFrame([
        _street("1", "MIDDLE", (320, 40), (320, 320)), _street("2", "MIDDLE", (320, 320), (320, 600)),
        _street("3", "CROSS", (40, 320), (320, 320)), _street("4", "CROSS", (320, 320), (600, 320)),
        _street("5", "WEST", (40, 40), (40, 320)), _street("6", "WEST", (40, 320), (40, 600)),
        _street("7", "EAST", (600, 40), (600, 320)), _street("8", "EAST", (600, 320), (600, 600)),
        _street("9", "NORTH", (40, 40), (320, 40)), _street("10", "NORTH", (320, 40), (600, 40)),
        _street("11", "SOUTH", (40, 600), (320, 600)), _street("12", "SOUTH", (320, 600), (600, 600)),
    ], crs=config.WORK_CRS)
    return lots, streets


def _outline(page, x0, y0, x1, y1, width=LINE_PX, east_width=None):
    """a block's outline, each side a stroke `width` px wide centred on the block's edge (odd widths: exact);
    `east_width` draws the east side wider"""
    h = width // 2
    page[y0 - h:y0 + h + 1, x0 - h:x1 + h + 1] = 0
    page[y1 - h:y1 + h + 1, x0 - h:x1 + h + 1] = 0
    page[y0 - h:y1 + h + 1, x0 - h:x0 + h + 1] = 0
    e = (east_width or width) // 2
    page[y0 - h:y1 + h + 1, x1 - e:x1 + e + 1] = 0


def _page(blocks=BLOCKS, skip=(), east_width=None):
    page = np.full((SIZE, SIZE), 255, np.uint8)
    for k, b in blocks.items():
        if k not in skip:
            _outline(page, *b, east_width=east_width if k == "A" else None)
    return page


def _sheet(monkeypatch, page, keep=None, reads=(), geometry=None):
    lots, streets = geometry or _geometry()
    keep = np.ones(page.shape, bool) if keep is None else keep
    monkeypatch.setattr(measures, "erased_page", lambda series, sheet: page)
    monkeypatch.setattr(measures, "frame_cut", lambda series, sheet: keep)
    monkeypatch.setattr(measures, "series_lots", lambda series: lots)
    monkeypatch.setattr(measures, "sheet_reads", lambda series, sheet: list(reads))
    monkeypatch.setattr(inputs, "_year_lots", lambda series: lots)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)


def _unit(df, page_xy):
    """the unit whose middle is nearest a page point"""
    w = EXACT.to_world(np.array([page_xy], float))[0]
    d = np.hypot(df["x_ft"] - w[0], df["y_ft"] - w[1])
    return df.loc[d.idxmin()]


def _middle_units(df):
    """the two units of the middle street's north segment (cnn 1): block A's east side and block B's west side"""
    return _unit(df, (312, 180)), _unit(df, (328, 180))


def test_exact_street_measures_zero(monkeypatch):
    _sheet(monkeypatch, _page())
    df = measures.street_cuts("s", "sheet", EXACT)
    assert len(df) == 16                     # 4 middle segments x 2 sides, 8 outer segments x their inner side
    assert set(df["side"]) == {"L", "R"}
    assert (df["state"] == "measured").all(), df[["seg_id", "side", "state"]]
    assert (df["stations"] > 10).all()
    assert (df["offset_ft"].abs() <= QUARTER_PX_FT).all(), df[["seg_id", "side", "offset_ft"]]
    assert set(df["street"]) == {"MIDDLE ST", "CROSS ST", "WEST ST", "EAST ST", "NORTH ST", "SOUTH ST"}


def test_shift_across_the_street(monkeypatch):
    page = np.full((SIZE, SIZE), 255, np.uint8)
    page[:, 3:] = _page()[:, :-3]                     # the print 3 px east: across the middle street
    _sheet(monkeypatch, page)
    df = measures.street_cuts("s", "sheet", EXACT)
    a, b = _middle_units(df)
    shift = 3 * FT_PER_PX
    assert np.sign(a["offset_ft"]) == np.sign(b["offset_ft"]) != 0
    assert abs(abs(a["offset_ft"]) - shift) <= QUARTER_PX_FT and abs(abs(b["offset_ft"]) - shift) <= QUARTER_PX_FT
    assert abs(abs(a["street_offset_ft"]) - shift) <= QUARTER_PX_FT
    assert a["street_offset_ft"] == b["street_offset_ft"]
    assert abs(a["width_diff_ft"]) <= QUARTER_PX_FT


def test_wider_printed_street(monkeypatch):
    wide = {"A": (48, 48, 310, 312), "B": (330, 48, 592, 312), "C": (48, 328, 310, 592), "D": (330, 328, 592, 592)}
    _sheet(monkeypatch, _page(wide))
    df = measures.street_cuts("s", "sheet", EXACT)
    a, b = _middle_units(df)
    two = 2 * FT_PER_PX
    assert sorted([a["offset_ft"], b["offset_ft"]]) == [pytest_approx(-two), pytest_approx(two)]
    assert abs(a["street_offset_ft"]) <= QUARTER_PX_FT
    assert abs(a["width_diff_ft"] - 4 * FT_PER_PX) <= QUARTER_PX_FT


def pytest_approx(v):
    import pytest
    return pytest.approx(v, abs=QUARTER_PX_FT)


def test_thick_line_on_one_side(monkeypatch):
    _sheet(monkeypatch, _page(east_width=7))           # block A's east side: a 7 px stroke centred on the face
    df = measures.street_cuts("s", "sheet", EXACT)
    a, _ = _middle_units(df)
    assert a["state"] == "measured"
    assert abs(a["offset_ft"]) <= 0.5 * FT_PER_PX


def test_lettering_in_the_street_is_ignored(monkeypatch):
    _sheet(monkeypatch, _page())
    before = _middle_units(measures.street_cuts("s", "sheet", EXACT))
    page = _page()
    for y in range(60, 300, 10):                       # 3 rows in every 10: blobs at 30% of the stations
        page[y:y + 3, 318:322] = 0
    _sheet(monkeypatch, page)
    after = _middle_units(measures.street_cuts("s", "sheet", EXACT))
    for u0, u1 in zip(before, after):
        assert u1["state"] == "measured"
        assert abs(u1["offset_ft"] - u0["offset_ft"]) <= QUARTER_PX_FT


def test_side_without_ink_is_not_printed(monkeypatch):
    _sheet(monkeypatch, _page(skip=("A",)))            # block A's outline erased
    df = measures.street_cuts("s", "sheet", EXACT)
    a, b = _middle_units(df)
    assert a["state"] == "not printed" and b["state"] == "measured"
    west = _unit(df, (180, 312))                        # A's south side, across the cross street from C
    c = _unit(df, (180, 328))
    assert west["state"] == "not printed" and c["state"] == "measured"
    assert abs(b["offset_ft"]) <= QUARTER_PX_FT and abs(c["offset_ft"]) <= QUARTER_PX_FT
    assert np.isnan(b["street_offset_ft"]) and np.isnan(b["width_diff_ft"])


def test_cut_area_is_not_observed(monkeypatch):
    keep = np.ones((SIZE, SIZE), bool)
    keep[326:595, 326:595] = False                      # the frame cut deleted block D
    page = _page()
    page[~keep] = 255
    _sheet(monkeypatch, page, keep=keep)
    df = measures.street_cuts("s", "sheet", EXACT)
    for xy in ((328, 460), (460, 328), (592, 460), (460, 592)):      # D's four sides
        assert _unit(df, xy)["state"] == "not observed"
    for xy in ((312, 460), (460, 312)):                               # the sides facing D across the street
        u = _unit(df, xy)
        assert u["state"] == "measured" and abs(u["offset_ft"]) <= QUARTER_PX_FT
    s = measures.summarise_cuts(df, measures.TILE_FT)
    assert s["states"] == {"measured": 12, "not printed": 0, "not observed": 4,
                           "not observed (no width)": 0}


def _block_reads():
    lots, _ = _geometry()
    out = []
    for (x0, y0, x1, y1), poly in zip(BLOCKS.values(), lots.geometry):
        out.append(inputs.Read(kind="block_number", text="0001", page_xy=np.array([(x0 + x1) / 2, (y0 + y1) / 2]),
                               confidence=1.0, block_poly=poly))
    out.append(inputs.Read(kind="street_name", text="MIDDLE ST", page_xy=np.array([320.0, 100.0]), confidence=1.0))
    out.append(inputs.Read(kind="block_number", text="9999", page_xy=np.array([100.0, 100.0]), confidence=1.0))
    return out


def test_reads_in_blocks_catches_a_block_shift(monkeypatch):
    _sheet(monkeypatch, _page(), reads=_block_reads())
    exact = measures.reads_in_blocks("s", "sheet", EXACT)
    assert exact == {"reads": 4, "inside": 4, "share": 1.0}
    # one block over: the page's block A sits on today's block B, its middle street on today's outer street
    over = Affine(EXACT.A, EXACT.t + [GRID_PX * FT_PER_PX, 0.0])
    df = measures.street_cuts("s", "sheet", over)
    measured = df[df["state"] == "measured"]
    assert len(measured) >= 3
    assert (measured["offset_ft"].abs() <= QUARTER_PX_FT).all()
    shifted = measures.reads_in_blocks("s", "sheet", over)
    assert shifted["reads"] == 4 and shifted["share"] == 0.0


def test_marks_check_finds_the_printed_crossing(monkeypatch, tmp_path):
    """the measure's printed crossing of the two middle streets (page 320, 320) against two markers' marks"""
    _sheet(monkeypatch, _page())
    monkeypatch.setattr(measures, "today", lambda series, sheet: EXACT)
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    (tmp_path / "inputs" / "s").mkdir(parents=True)
    (tmp_path / "inputs" / "s" / "crossing_marks.csv").write_text(
        "sheet,crossing,street_a,street_b,marker,px,py\n"
        "sheet,20,CROSS ST,MIDDLE ST,one,320,320\n"
        "sheet,20,CROSS ST,MIDDLE ST,two,323,324\n")
    out = measures.marks_check("s")
    assert out["crossings"] == 1 and out["measured"] == 1
    assert np.allclose(out["per_crossing"][0]["measure_px"], [320, 320], atol=0.25)
    mv, mm = out["measure_vs_marks"], out["marker_vs_marker"]
    assert mv["n"] == 2 and abs(mv["median_px"] - 2.5) <= 0.25
    assert mm["n"] == 1 and mm["median_px"] == 5.0 and mm["median_ft"] == 5.0 * FT_PER_PX
    assert (tmp_path / "data" / "place" / "marks" / "s" / "marks_check.json").exists()


def test_centre_line_along_a_block_edge_has_no_face(monkeypatch):
    """p03's Park Blvd: a road's centre line drawn along the edge of the Presidio's one block (0.0003 ft off it in
    the lots' coordinates) is no street face: the cut starts on the block"""
    _sheet(monkeypatch, _page())
    lots, streets = _geometry()
    edge = _street("13", "EDGE", (48 - 0.0003 / FT_PER_PX, 100), (48 - 0.0003 / FT_PER_PX, 200))
    streets = gpd.GeoDataFrame([*streets.to_dict("records"), edge], geometry="geometry", crs=config.WORK_CRS)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    df = measures.street_cuts("s", "sheet", EXACT)
    assert "EDGE ST" not in set(df["street"])


# ---- ruling P7: the printed street is the pair of strokes that best matches today's street; ruling P8: an edge
# farther from its face than the street is wide is not this street's edge

def _wide_geometry():
    """the middle north-south street 32 px wide (blocks B and D start at page x 344, the centre line at 328)"""
    lots, streets = _geometry()
    wide = dict(BLOCKS, B=(344, 48, 592, 312), D=(344, 328, 592, 592))
    lots = gpd.GeoDataFrame({"block_num": [f"000{i + 1}" for i in range(4)],
                             "geometry": [_world_box(*b) for b in wide.values()]}, crs=config.WORK_CRS)
    streets.loc[0, "geometry"] = _street("1", "MIDDLE", (328, 40), (328, 320))["geometry"]
    streets.loc[1, "geometry"] = _street("2", "MIDDLE", (328, 320), (328, 600))["geometry"]
    return lots, streets, wide


def test_district_line_in_the_street_beside_the_block_line(monkeypatch):
    """(a) a 7 px district line in the street, 8 px outside block A's thin line (which is on today's face): A's side
    reads 0, not 8 px"""
    lots, streets, wide = _wide_geometry()
    page = _page(wide)
    page[48:313, 317:324] = 0                          # centred on page x 320, 8 px east of A's east side
    _sheet(monkeypatch, page, geometry=(lots, streets))
    df = measures.street_cuts("s", "sheet", EXACT)
    a, b = _unit(df, (312, 180)), _unit(df, (344, 180))
    assert a["state"] == "measured" and b["state"] == "measured"
    assert abs(a["offset_ft"]) <= QUARTER_PX_FT and abs(b["offset_ft"]) <= QUARTER_PX_FT


def test_line_down_the_middle_of_the_street(monkeypatch):
    """(b) a line down the middle street's middle: both sides read 0 and the width difference 0"""
    page = _page()
    page[48:313, 318:323] = 0                          # 5 px centred on the centre line (page x 320)
    _sheet(monkeypatch, page)
    a, b = _middle_units(measures.street_cuts("s", "sheet", EXACT))
    for u in (a, b):
        assert u["state"] == "measured" and abs(u["offset_ft"]) <= QUARTER_PX_FT
    assert abs(a["width_diff_ft"]) <= QUARTER_PX_FT


def test_far_ink_in_a_huge_block_is_not_its_edge(monkeypatch):
    """(c) a huge block whose face is not printed, with ink 300 px inside it: that side is "not printed" (ink there,
    not this street's edge), not measured at 300 px"""
    page = np.full((640, 1400), 255, np.uint8)
    _outline(page, 20, 48, 92, 592)                    # block W, printed; the huge block E (108-1300) is not
    page[48:593, 407:410] = 0                          # ink 300 px inside E
    lots = gpd.GeoDataFrame({"block_num": ["0001", "0002"],
                             "geometry": [_world_box(20, 48, 92, 592), _world_box(108, 48, 1300, 592)]},
                            crs=config.WORK_CRS)
    streets = gpd.GeoDataFrame([_street("1", "LONG", (100, 20), (100, 620))], crs=config.WORK_CRS)
    _sheet(monkeypatch, page, geometry=(lots, streets))
    df = measures.street_cuts("s", "sheet", EXACT)
    w, e = _unit(df, (92, 320)), _unit(df, (108, 320))
    assert w["state"] == "measured" and abs(w["offset_ft"]) <= QUARTER_PX_FT
    assert e["state"] == "not printed" and e["not_printed_kind"] == "ink, not this street's edge"


# ---- fix round 1: rulings P10 (compare_cuts), P11 (a line in the street is not a side's edge), P12 (marks_check
# per arm)

def test_line_down_the_middle_with_one_side_unprinted(monkeypatch):
    """(P11; p13's Ulloa St) block A's outline absent and a line down the middle street's middle: A's side is "not
    printed" (ink, not this street's edge), B's side measured at 0"""
    page = _page(skip=("A",))
    page[48:313, 318:323] = 0                          # 5 px centred on the centre line (page x 320)
    _sheet(monkeypatch, page)
    a, b = _middle_units(measures.street_cuts("s", "sheet", EXACT))
    assert a["state"] == "not printed" and a["not_printed_kind"] == "ink, not this street's edge"
    assert b["state"] == "measured" and abs(b["offset_ft"]) <= QUARTER_PX_FT


def _shifted_placement(px):
    """the placement moved `px` page px along both page axes (every street off by px across)"""
    return Affine(EXACT.A, EXACT.t + np.array([px * FT_PER_PX, -px * FT_PER_PX]))


def test_compare_cuts_never_rewards_a_gross_shift(monkeypatch):
    """(P10) against the exact placement's measured units, a 10 px (40 ft) shift never scores better than a 3 px
    (12 ft) one: units that drop out count as beyond the worst; the paired difference at 3 px is 3 px"""
    _sheet(monkeypatch, _page())
    ref = measures.street_cuts("s", "sheet", EXACT)
    c3 = measures.compare_cuts(ref, measures.street_cuts("s", "sheet", _shifted_placement(3)), measures.TILE_FT)
    c10 = measures.compare_cuts(ref, measures.street_cuts("s", "sheet", _shifted_placement(10)), measures.TILE_FT)
    assert c3["dropouts"] == 0 and c3["dropout_share"] == 0.0
    assert abs(c3["median_ft"] - 3 * FT_PER_PX) <= QUARTER_PX_FT
    assert abs(c3["paired_diff_ft"]["median"] - 3 * FT_PER_PX) <= QUARTER_PX_FT
    lo, hi = c3["paired_diff_ft"]["median_interval"]
    assert lo <= c3["paired_diff_ft"]["median"] <= hi
    # a quantile among the dropouts is null in the JSON, with a sibling key saying so
    assert c10["median_in_dropouts"] or c10["median_ft"] > c3["median_ft"] + 3 * FT_PER_PX
    assert not c3["median_in_dropouts"] and not c3["p90_in_dropouts"]
    json.dumps(c10, allow_nan=False)
    assert c10["dropouts"] > 0 and c10["units"] == c3["units"] == (ref["state"] == "measured").sum()


def test_summary_reports_the_measured_share(monkeypatch):
    keep = np.ones((SIZE, SIZE), bool)
    keep[326:595, 326:595] = False                      # block D cut: its 4 sides not observed
    page = _page(skip=("A",))
    page[~keep] = 255
    _sheet(monkeypatch, page, keep=keep)
    s = measures.summarise_cuts(measures.street_cuts("s", "sheet", EXACT), measures.TILE_FT)
    observed = s["units"] - s["states"]["not observed"] - s["states"]["not observed (no width)"]
    assert s["measured_share"] == round(s["states"]["measured"] / observed, 4) and s["measured_share"] < 1


def test_marks_check_on_a_street_that_bends_at_the_crossing(monkeypatch, tmp_path):
    """(P12; p11's Berkeley Way) BEND ST runs down from the north and turns east at the crossing, OTHER ST comes
    from the west and goes on south: each arm is fitted alone, and the printed crossing is where the arms meet"""
    _sheet(monkeypatch, _page())
    lots, streets = _geometry()
    names = ["BEND ST", "OTHER ST", "OTHER ST", "BEND ST"]                 # cnn 1 (north), 2 (south), 3, 4
    for k, n in enumerate(names):
        streets.loc[k, "streetname"] = n
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    monkeypatch.setattr(measures, "today", lambda series, sheet: EXACT)
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    (tmp_path / "inputs" / "s").mkdir(parents=True)
    (tmp_path / "inputs" / "s" / "crossing_marks.csv").write_text(
        "sheet,crossing,street_a,street_b,marker,px,py,confidence\n"
        "sheet,20,BEND ST,OTHER ST,one,320,320,good\n"
        "sheet,20,BEND ST,OTHER ST,two,321,320,unsure: lettering\n")
    out = measures.marks_check("s")
    assert np.allclose(out["per_crossing"][0]["measure_px"], [320, 320], atol=0.25)
    assert out["per_crossing"][0]["arms"] == 4
    assert out["good_only"]["crossings"] == 0                   # marker two is unsure
    assert "covers" in out


def test_line_near_a_one_sided_streets_centre_line_is_not_its_edge(monkeypatch):
    """(P11 under "nearest outward"; p13's Lake Merced Hill St South) the outer WEST street has a block on one side
    only and no far face: a line down its centre line is not block A's edge"""
    page = _page()
    page[48:313, 38:43] = 0                            # 5 px on WEST's centre line (page x 40)
    _sheet(monkeypatch, page)
    df = measures.street_cuts("s", "sheet", EXACT)
    w = _unit(df, (48, 180))
    assert w["rule"] == "nearest outward"
    assert w["state"] == "not printed" and w["not_printed_kind"] == "ink, not this street's edge"


def test_marks_check_needs_an_arm_of_each_street(monkeypatch, tmp_path):
    """(fix round 2; p11's Linda Vista Steps / Rolph St) two arms of one street meet where it bends, but the other
    street has no printed middle line (its channel printed solid): the crossing is not measured, and says why"""
    page = _page()
    page[311:330, 40:321] = 0                          # OTHER ST's west arm printed solid
    page[311:601, 311:330] = 0                         # and its south arm
    _sheet(monkeypatch, page)
    lots, streets = _geometry()
    for k, n in enumerate(["BEND ST", "OTHER ST", "OTHER ST", "BEND ST"]):
        streets.loc[k, "streetname"] = n
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    monkeypatch.setattr(measures, "today", lambda series, sheet: EXACT)
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    (tmp_path / "inputs" / "s").mkdir(parents=True)
    (tmp_path / "inputs" / "s" / "crossing_marks.csv").write_text(
        "sheet,crossing,street_a,street_b,marker,px,py,confidence\n"
        "sheet,20,BEND ST,OTHER ST,one,320,320,good\n")
    out = measures.marks_check("s")
    rec = out["per_crossing"][0]
    assert rec["arms"] == 2 and rec["measure_px"] is None
    assert "OTHER ST" in rec["why"] and "BEND ST" not in rec["why"]
    assert out["measured"] == 0
