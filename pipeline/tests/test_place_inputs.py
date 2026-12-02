"""sfzmaps.place.inputs: the frame cut and erased page, the duplicate scans, today's street segments with both faces."""
import cv2
import geopandas as gpd
import numpy as np
import pytest
import shapely

from sfzmaps import config
from sfzmaps.place import inputs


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


# ---------------------------------------------------- the frame cut, the erased page and the duplicate list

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


def test_the_duplicate_scans_are_read_from_the_series_list(tree):
    assert inputs.duplicate_scans(SER) == {}
    (tree / "inputs" / SER / "duplicate_scans.csv").write_text("sheet,kept,reason\nb,a,same scan\n")
    assert inputs.duplicate_scans(SER) == {"b": "a"}
