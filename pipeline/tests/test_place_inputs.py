"""sfzmaps.place.inputs: ink by probability, strokes, today's street segments with both faces, raw reads, the drawn
map."""
import json

import cv2
import geopandas as gpd
import numpy as np
import pytest
import shapely

from sfzmaps import config
from sfzmaps.place import inputs

P05 = ("2000-digital-zoning", "2000-digital-zoning-p05")


def test_two_tone_on_binary_page():
    page = np.full((60, 80), 255, np.uint8)
    page[10:30, 20:50] = 0
    p_ink, fit = inputs.ink_probability(page)
    assert p_ink.shape == page.shape
    assert np.allclose(p_ink[page == 0], 1.0)
    assert np.allclose(p_ink[page == 255], 0.0)
    assert fit.mean[0] == pytest.approx(0.0) and fit.mean[1] == pytest.approx(255.0)
    assert np.all(fit.sd ** 2 >= 1 / 12 - 1e-12)                  # the rounding floor holds a one-level group up


def test_two_tone_on_grey_page():
    rng = np.random.default_rng(0)
    n = 400_000
    ink = rng.random(n) < 0.3
    v = np.where(ink, rng.normal(40, 8, n), rng.normal(220, 10, n))
    page = np.clip(np.round(v), 0, 255).astype(np.uint8).reshape(400, 1000)
    p_ink, fit = inputs.ink_probability(page)
    assert abs(fit.mean[0] - 40) < 1 and abs(fit.mean[1] - 220) < 1
    assert p_ink[page < 100].mean() > 0.99 and p_ink[page > 180].mean() < 0.01


def test_strokes_split_at_branch():
    page = np.full((120, 140), 255, np.uint8)
    cv2.line(page, (20, 30), (120, 30), 0, 3)                      # the bar
    cv2.line(page, (70, 30), (70, 100), 0, 3)                      # the stem, meeting the bar's middle
    p_ink, _ = inputs.ink_probability(page)
    st = inputs.strokes(p_ink, np.ones(page.shape, bool))
    assert len(st.rows) == len(st.cols) == len(st.stroke_id) == len(st.thin) == len(st.ink) > 0
    assert len(np.unique(st.stroke_id)) == 3
    assert np.all(st.ink > 0.5)


def _street(cnn, coords, st_type="ST", street="MIDDLE", active=True):
    return {"cnn": cnn, "street": street, "streetname": f"{street} {st_type}", "st_type": st_type,
            "f_node_cnn": None, "t_node_cnn": None, "active": active, "geometry": shapely.LineString(coords)}


def _two_blocks_and_streets():
    """block A west of a north-south street at x = 120, block B east of it; streets all round"""
    lots = gpd.GeoDataFrame({"block_num": ["0001", "0001", "0002"], "blklot": ["0001001", "0001002", "0002001"],
                             "geometry": [shapely.box(0, 0, 100, 100), shapely.box(0, 100, 100, 200),
                                          shapely.box(140, 0, 240, 200)]}, crs=2227)
    streets = gpd.GeoDataFrame([
        _street("1", [(120, -60), (120, 260)]),
        _street("2", [(-20, -60), (-20, 260)], street="WEST"),
        _street("3", [(260, -60), (260, 260)], street="EAST"),
        _street("4", [(-60, -20), (300, -20)], st_type="AVE", street="SOUTH"),
        _street("5", [(-60, 220), (300, 220)], st_type="AVE", street="NORTH"),
    ], crs=2227)
    return lots, streets


def test_segment_faces_both_sides(monkeypatch):
    lots, streets = _two_blocks_and_streets()
    monkeypatch.setattr(inputs, "_year_lots", lambda series: lots)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    segs = inputs.segments("s", shapely.box(-100, -100, 400, 400), 5.0)
    assert len(segs.seg_id) == len(segs.street_class) == len(segs.centre) == 5
    n = len(segs.face_pts)
    assert segs.face_tan.shape == (n, 2) and segs.face_seg.shape == (n,) and segs.order.shape == (n,)
    x, y = segs.face_pts.T
    inner = (y > 10) & (y < 190)                                   # clear of the corners, where streets tie
    west_face, east_face = inner & np.isclose(x, 100), inner & np.isclose(x, 140)
    assert west_face.sum() > 10 and east_face.sum() > 10
    assert set(segs.seg_id[segs.face_seg[west_face | east_face]]) == {"1"}
    assert np.allclose(np.abs(segs.face_tan[west_face | east_face]), [0, 1])
    assert np.allclose(segs.order[west_face | east_face], y[west_face | east_face] + 60)
    assert set(segs.street_class) == {"ST", "AVE"}


@pytest.fixture
def ref_streets(tmp_path, monkeypatch):
    """write a streets.parquet under a tmp REF_DIR and read it through the real loader (cache cleared both ways)"""
    monkeypatch.setattr(config, "REF_DIR", tmp_path / "ref")
    (tmp_path / "ref").mkdir()

    def write(frame):
        frame.to_parquet(tmp_path / "ref" / "streets.parquet")
        inputs._streets.cache_clear()
    yield write
    inputs._streets.cache_clear()


def test_inactive_street_kept_unless_it_repeats_an_active_one(monkeypatch, ref_streets):
    lots, _ = _two_blocks_and_streets()
    rows = [
        {**_street("1", [(120, -60), (120, 260)]), "f_node_cnn": "10", "t_node_cnn": "11"},
        # an inactive copy of street 1 (its node pair reversed): no second segment
        {**_street("1a", [(120, -60), (120, 260)], active=False), "f_node_cnn": "11", "t_node_cnn": "10"},
        # an inactive copy by cnn
        {**_street("1", [(121, -60), (121, 260)], active=False), "f_node_cnn": "98", "t_node_cnn": "99"},
        # a street gone today, with nodes of its own: its own segment
        {**_street("6", [(-20, -60), (-20, 260)], street="GONE", active=False), "f_node_cnn": "12",
         "t_node_cnn": "13"},
    ]
    ref_streets(gpd.GeoDataFrame(rows, crs=2227))
    monkeypatch.setattr(inputs, "_year_lots", lambda series: lots)
    segs = inputs.segments("s", shapely.box(-100, -100, 400, 400), 5.0)
    assert sorted(segs.seg_id) == ["1", "6"]
    x = segs.face_pts[:, 0]
    assert set(segs.seg_id[segs.face_seg[np.isclose(x, 0)]]) == {"6"}     # block A's west face: the gone street


def test_street_read_with_a_type_matches_only_that_type(tmp_path, monkeypatch):
    """'20TH AVE' and 20th St share the name '20TH'; a read that says AVE takes only the avenue, one with no type
    takes both, one whose type has no line of that name takes none (a misread)"""
    lots, _ = _two_blocks_and_streets()
    streets = gpd.GeoDataFrame([_street("1", [(0, 0), (0, 100)], st_type="AVE", street="20TH"),
                                _street("2", [(5000, 0), (5000, 100)], st_type="ST", street="20TH")], crs=2227)
    monkeypatch.setattr(inputs, "_year_lots", lambda series: lots)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    _labels_sheet(tmp_path, monkeypatch, [
        {"kind": "street_name", "text": "20TH AVE", "x": 1, "y": 1, "confidence": 0.9},
        {"kind": "street_name", "text": "Twentieth Avenue", "x": 1, "y": 1, "confidence": 0.9},
        {"kind": "street_name", "text": "20TH ST.", "x": 1, "y": 1, "confidence": 0.9},
        {"kind": "street_name", "text": "20TH", "x": 1, "y": 1, "confidence": 0.9},
        {"kind": "street_name", "text": "20TH BLVD", "x": 1, "y": 1, "confidence": 0.9},
    ])
    ave, avenue, st, bare, blvd = inputs.reads("s", "x")
    assert [g.equals(streets.geometry[0]) for g in ave.street_lines] == [True]
    assert [g.equals(streets.geometry[0]) for g in avenue.street_lines] == [True]
    assert [g.equals(streets.geometry[1]) for g in st.street_lines] == [True]
    assert len(bare.street_lines) == 2
    assert blvd.street_lines == []


def test_street_row_without_a_type_takes_any_typed_read(tmp_path, monkeypatch):
    """a centre line whose st_type is blank has an unknown type, not a different one: 'C ST' still finds it"""
    lots, _ = _two_blocks_and_streets()
    row = _street("1", [(0, 0), (0, 100)], street="C")
    row["st_type"] = None
    streets = gpd.GeoDataFrame([row, _street("2", [(900, 0), (900, 100)], st_type="AVE", street="C")], crs=2227)
    monkeypatch.setattr(inputs, "_year_lots", lambda series: lots)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    _labels_sheet(tmp_path, monkeypatch, [{"kind": "street_name", "text": "C ST", "x": 1, "y": 1, "confidence": 0.9}])
    (c_st,) = inputs.reads("s", "x")
    assert [g.equals(streets.geometry[0]) for g in c_st.street_lines] == [True]     # the untyped row, not the AVE


def test_block_read_without_exact_match_takes_every_block_of_its_digits(tmp_path, monkeypatch):
    lots = gpd.GeoDataFrame({"block_num": ["2999A", "2999B", "3000"],
                             "geometry": [shapely.box(0, 0, 10, 10), shapely.box(20, 0, 30, 10),
                                          shapely.box(40, 0, 50, 10)]}, crs=2227)
    _, streets = _two_blocks_and_streets()
    monkeypatch.setattr(inputs, "_year_lots", lambda series: lots)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    _labels_sheet(tmp_path, monkeypatch, [
        {"kind": "block_number", "text": "2999", "x": 1, "y": 1, "confidence": 0.9},
        {"kind": "block_number", "text": "2999B", "x": 1, "y": 1, "confidence": 0.9},
        {"kind": "block_number", "text": "A2999", "x": 1, "y": 1, "confidence": 0.9},     # letter first
        {"kind": "block_number", "text": "256t", "x": 1, "y": 1, "confidence": 0.9},
    ])
    loose, exact, letter_first, padded = inputs.reads("s", "x")
    both = shapely.union_all([lots.geometry[0], lots.geometry[1]])
    assert loose.block_poly.equals(both)
    assert exact.block_poly.equals(lots.geometry[1])
    assert letter_first.block_poly.equals(both)                   # no exact key: every block of its digits
    assert padded.block_poly is None                              # '0256T' is not among these lots
    assert inputs._block_key("256t") == "0256T" and inputs._block_key("A2999") == "A2999"


def _labels_sheet(tmp_path, monkeypatch, labels):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    folder = config.WORK_DIR / "s" / "x"
    folder.mkdir(parents=True)
    (folder / "labels.json").write_text(json.dumps({"labels": labels}))


def test_unmatched_street_read_is_misread(tmp_path, monkeypatch):
    lots, streets = _two_blocks_and_streets()
    monkeypatch.setattr(inputs, "_year_lots", lambda series: lots)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    _labels_sheet(tmp_path, monkeypatch, [
        {"kind": "street_name", "text": "ZZQ ST", "x": 5, "y": 6, "confidence": 0.9},
        {"kind": "street_name", "text": "Middle St.", "x": 7, "y": 8, "confidence": 0.8},
        {"kind": "block_number", "text": "0002", "x": 9, "y": 10, "confidence": 0.7},
        {"kind": "block_number", "text": "9999", "x": 9, "y": 10, "confidence": 0.7},
        {"kind": "place_name", "text": "GOLDEN GATE PARK", "x": 1, "y": 2, "confidence": 0.6},
    ])
    rs = inputs.reads("s", "x")
    assert [r.kind for r in rs] == ["street_name", "street_name", "block_number", "block_number", "place_name"]
    assert rs[0].street_lines == [] and rs[0].block_poly is None
    assert np.allclose(rs[0].page_xy, [5, 6]) and rs[0].confidence == 0.9
    assert len(rs[1].street_lines) == 1 and rs[1].street_lines[0].equals(streets.geometry[0])
    assert rs[2].block_poly is not None and rs[2].block_poly.equals(lots.geometry[2])
    assert rs[3].block_poly is None
    assert rs[4].block_poly is None and rs[4].street_lines == []


@pytest.mark.skipif(not (config.WORK_DIR / P05[0] / P05[1] / "labels.json").exists()
                    or not (config.REF_DIR / "parcels.parquet").exists(), reason="needs pipeline/data (2000 p05)")
def test_block_read_gets_polygon():
    rs = [r for r in inputs.reads(*P05) if r.kind == "block_number" and r.text == "1797"]
    assert len(rs) == 1 and rs[0].block_poly is not None
    lots = inputs._year_lots(P05[0])
    block = shapely.union_all(lots[lots["block_num"] == "1797"].geometry.values)
    assert rs[0].block_poly.contains(block.centroid)


def test_cut_ink_excluded(tmp_path, monkeypatch):
    """ink on an area the frame cut deleted (a legend inside the frame) gives no stroke"""
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    rng = np.random.default_rng(1)
    size = 900
    page = np.full((size, size), 255, np.uint8)
    for _ in range(60):
        x0, y0, x1, y1 = rng.uniform(40, size - 40, 4)
        cv2.line(page, (int(x0), int(y0)), (int(x1), int(y1)), 0, 2)
    box = {"x0": 500, "y0": 600, "x1": 800, "y1": 820}            # a legend inside the frame
    page[box["y0"]:box["y1"], box["x0"]:box["x1"]] = 255
    for y in range(box["y0"] + 20, box["y1"] - 10, 25):
        cv2.line(page, (box["x0"] + 20, y), (box["x1"] - 20, y), 0, 3)
    folder = config.WORK_DIR / "s" / "x"
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "page.png"), page)
    cut = np.zeros(page.shape, np.uint8)
    cut[box["y0"]:box["y1"], box["x0"]:box["x1"]] = 255
    frame = config.DATA_DIR / "frame" / "s" / "x"
    frame.mkdir(parents=True)
    cv2.imwrite(str(frame / "outside.png"), cut)

    def in_box(st):
        return ((st.cols >= box["x0"]) & (st.cols < box["x1"]) & (st.rows >= box["y0"]) & (st.rows < box["y1"]))

    p_ink, _ = inputs.ink_probability(page)
    assert in_box(inputs.strokes(p_ink, np.ones(page.shape, bool))).sum() > 100    # the legend has ink
    keep = inputs.frame_cut("s", "x")
    st = inputs.strokes(p_ink, keep)
    assert len(st.rows) > 1000 and in_box(st).sum() == 0
    assert not hasattr(inputs, "drawn_map")                       # the old outline is gone


# ------------------------------------------- the frame cut, the erased page and the duplicate list (task 1)

SER, SHT = "s", "a"


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """a tmp data tree: sheet `a` with a 4 x 4 page, one placement, no frame cut; and an empty inputs dir"""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "data" / "work")
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
    (tmp_path / "inputs" / SER).mkdir(parents=True)
    return tmp_path


def _sheet(tree, name, shape=(4, 4), warp=True, cut=None, erased=None):
    w = tree / "data" / "work" / SER / name
    w.mkdir(parents=True)
    cv2.imwrite(str(w / "page.png"), np.full(shape, 200, np.uint8))
    if warp:
        (tree / "data" / "warp" / SER / name).mkdir(parents=True)
        (tree / "data" / "warp" / SER / name / "transform.json").write_text("{}")
    f = tree / "data" / "frame" / SER / name
    f.mkdir(parents=True, exist_ok=True)
    if cut is not None:
        cv2.imwrite(str(f / "outside.png"), cut)
    if erased is not None:
        cv2.imwrite(str(f / "erased.png"), erased)


def test_frame_cut_missing_or_misshapen_is_refused(tree):
    _sheet(tree, SHT)
    with pytest.raises(FileNotFoundError, match="sfzmaps frame"):
        inputs.frame_cut(SER, SHT)
    with pytest.raises(FileNotFoundError, match="sfzmaps frame"):
        inputs.erased_page(SER, SHT)
    cv2.imwrite(str(tree / "data" / "frame" / SER / SHT / "outside.png"), np.zeros((5, 4), np.uint8))
    cv2.imwrite(str(tree / "data" / "frame" / SER / SHT / "erased.png"), np.zeros((5, 4), np.uint8))
    with pytest.raises(ValueError, match="shape"):
        inputs.frame_cut(SER, SHT)
    with pytest.raises(ValueError, match="shape"):
        inputs.erased_page(SER, SHT)


def test_frame_cut_keeps_where_outside_is_zero(tree):
    cut = np.zeros((4, 4), np.uint8)
    cut[1, 2] = 255
    erased = np.full((4, 4), 17, np.uint8)
    _sheet(tree, SHT, cut=cut, erased=erased)
    keep = inputs.frame_cut(SER, SHT)
    assert keep.dtype == bool and keep.shape == (4, 4)
    assert np.array_equal(~keep, cut > 0)
    page = inputs.erased_page(SER, SHT)
    assert page.dtype == np.uint8 and page.shape == (4, 4) and (page == 17).all()


def test_duplicate_sheet_is_refused(tree):
    for n in ("a", "b", "c"):
        _sheet(tree, n, cut=np.zeros((4, 4), np.uint8))
    _sheet(tree, "d", warp=False, cut=np.zeros((4, 4), np.uint8))          # no placement today: not a sheet yet
    assert inputs.duplicate_scans(SER) == {}
    assert inputs.sheets(SER) == ["a", "b", "c"]
    inputs.require_sheet(SER, "b")                                          # no list: nothing is refused
    (tree / "inputs" / SER / "duplicate_scans.csv").write_text("sheet,kept,reason\nb,a,same scan\n")
    assert inputs.duplicate_scans(SER) == {"b": "a"}
    assert inputs.sheets(SER) == ["a", "c"]
    with pytest.raises(ValueError, match="a") as e:
        inputs.require_sheet(SER, "b")
    assert "duplicate" in str(e.value)
    inputs.require_sheet(SER, "a")
