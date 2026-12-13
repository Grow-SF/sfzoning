"""Tests for `sfzmaps.place.data`: frame cuts, `on_map`, `kept_outline`, `way_up`, districts, and duplicate scans."""
import math

import cv2
import numpy as np
import pytest

from sfzmaps import config
from sfzmaps.place import data as inputs

SER, SHT = "s", "a"


@pytest.fixture
def tree(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "data" / "work")
    monkeypatch.setattr(config, "INPUTS_DIR", tmp_path / "inputs")
    (tmp_path / "inputs" / SER).mkdir(parents=True)
    return tmp_path


def _sheet(tree, name, shape=(4, 4), cut=None):
    w = tree / "data" / "work" / SER / name
    w.mkdir(parents=True)
    cv2.imwrite(str(w / "page.png"), np.full(shape, 200, np.uint8))
    if cut is not None:
        f = tree / "data" / "frame" / SER / name
        f.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f / "outside.png"), cut)


def test_frame_cut_missing_or_misshapen_is_refused(tree):
    _sheet(tree, SHT)
    with pytest.raises(FileNotFoundError, match="sfzmaps frame"):
        inputs.frame_cut(SER, SHT)
    f = tree / "data" / "frame" / SER / SHT
    f.mkdir(parents=True)
    cv2.imwrite(str(f / "outside.png"), np.zeros((5, 4), np.uint8))
    with pytest.raises(ValueError, match="shape"):
        inputs.frame_cut(SER, SHT)


def test_frame_cut_on_map_and_kept_outline(tree):
    cut = np.zeros((10, 10), np.uint8)
    cut[:2, :] = 255
    _sheet(tree, SHT, shape=(10, 10), cut=cut)
    keep = inputs.frame_cut(SER, SHT)
    assert keep.dtype == bool and keep.shape == (10, 10) and np.array_equal(~keep, cut > 0)
    pts = np.array([[5.0, 5.0], [5.0, 0.5], [-1.0, 5.0], [np.nan, 5.0]])
    assert list(inputs.on_map(keep, pts)) == [True, False, False, False]
    poly = inputs.kept_outline(keep)
    assert poly.area == pytest.approx(80.0, abs=1.0)
    with pytest.raises(ValueError, match="keeps nothing"):
        inputs.kept_outline(np.zeros((4, 4), dtype=bool))


def test_way_up_districts_and_duplicates(tree):
    (tree / "inputs" / "page_kinds.csv").write_text(
        "series,sheet,kind,district,way_up\n"
        "s,a,map,downtown;soma,90\n"
        "s,b,map,,\n"
        "s,c,map,,180\n"
    )
    (tree / "inputs" / "districts.csv").write_text(
        "district,west,south,east,north\n"
        "downtown,-122.41,37.78,-122.39,37.80\n"
    )
    (tree / "inputs" / SER / "duplicate_scans.csv").write_text("sheet,kept,reason\ndup,a,rescan\n")

    assert inputs.way_up("s/a") == pytest.approx(math.pi / 2)
    with pytest.raises(inputs.MissingWayUp, match="no way up"):
        inputs.way_up("s/b")
    with pytest.raises(inputs.MissingWayUp, match="180"):
        inputs.way_up("s/c")
    assert inputs.names() == {"downtown": (-122.41, 37.78, -122.39, 37.80)}
    assert inputs.annotations() == {"s/a": ["downtown", "soma"]}
    assert inputs.duplicate_scans(SER) == {"dup": "a"}
    assert inputs.duplicate_scans("other") == {}
