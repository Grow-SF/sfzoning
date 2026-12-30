import json

import cv2
import numpy as np
import pytest

from sfzmaps import config
from sfzmaps.transform import GCP, SheetTransform
from sfzmaps.zonereader import grid, page, paths

X0, Y1 = 5979300.0, 2124100.0     # the grid's top-left corner, EPSG:2227 ft


def test_grid_round_trip_and_north_up():
    assert np.allclose(grid.to_grid([X0, Y1]), [0, 0])
    assert np.allclose(grid.to_grid([X0, Y1 - 4.0]), [0, 1])        # 4 ft south: one row down
    assert np.allclose(grid.to_grid([X0 + 4.0, Y1]), [1, 0])        # 4 ft east: one column right
    pts = np.array([[6000000.5, 2100000.25], [5990000.0, 2110001.0]])
    assert np.allclose(grid.to_map(grid.to_grid(pts)), pts)
    assert (grid.WIDTH, grid.HEIGHT, grid.FT_PER_PX) == (11900, 9825, 4.0)


class Shifted:
    """A sheet laid one page px per grid px, north up: the centre of grid px (col, row) is page px
    (col - dx, row - dy).  Written out in feet, not through the grid module."""

    def __init__(self, dx, dy):
        self.dx, self.dy = dx, dy

    def to_pixel(self, w):
        w = np.atleast_2d(np.asarray(w, float))
        return np.c_[(w[:, 0] - X0) / 4.0 - 0.5 - self.dx, (Y1 - w[:, 1]) / 4.0 - 0.5 - self.dy]

    def to_world(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        return np.c_[X0 + (p[:, 0] + self.dx + 0.5) * 4.0, Y1 - (p[:, 1] + self.dy + 0.5) * 4.0]


def _on_grid(a, dx, dy, shape):
    """A page-sized array moved to where Shifted(dx, dy) lays it on a grid of `shape` (False / 0 elsewhere)."""
    out = np.zeros(shape, a.dtype)
    out[dy:, dx:] = a[:shape[0] - dy, :shape[1] - dx]
    return out


def _rect_crop(shape: tuple[int, int], x0: int, y0: int, x1: int, y1: int, cut=None) -> np.ndarray:
    crop = np.zeros(shape, bool)
    crop[y0:y1 + 1, x0:x1 + 1] = True
    if cut is not None:
        cx0, cy0, cx1, cy1 = cut
        crop[cy0:cy1 + 1, cx0:cx1 + 1] = False
    return crop


def test_load_crop_reads_frame_cut_and_refuses_missing_wrong_shape_or_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(paths, "SERIES", "2000-digital-zoning")
    with pytest.raises(FileNotFoundError, match="missing frame cut"):
        page.load_crop("s1", (20, 30))

    f = page.frame_cut_path("s1")
    f.parent.mkdir(parents=True)
    outside = np.full((20, 30), 255, np.uint8)
    outside[5:15, 8:22] = 0
    cv2.imwrite(str(f), outside)
    got = page.load_crop("s1", (20, 30))
    assert got.dtype == bool and got.shape == (20, 30)
    assert got[5:15, 8:22].all() and not got[:5, :].any()
    np.testing.assert_allclose(page.crop_quad(got), [[8, 5], [21, 5], [21, 14], [8, 14]])

    with pytest.raises(ValueError, match="its page"):
        page.load_crop("s1", (25, 30))

    cv2.imwrite(str(f), np.full((20, 30), 255, np.uint8))
    with pytest.raises(ValueError, match="empty frame cut"):
        page.load_crop("s1", (20, 30))


def test_a_sheet_lands_where_its_transform_says():
    shape = (300, 420)
    pg = np.full((300, 400), 255, np.uint8)
    pg[150, 200] = 0                  # in the crop
    pg[115, 120] = 0                  # masked out by frame cut
    pg[20, 20] = 0                    # outside the frame
    pg[60:70, 300:303] = 90           # dark grey: ink too (below 128)
    pg[80, 80] = 200                  # light grey: paper
    crop = _rect_crop(pg.shape, 50, 40, 350, 250, cut=(100, 100, 140, 130))
    quad = page.crop_quad(crop)

    tr = Shifted(30, 20)
    ink, sheets = np.zeros(shape, bool), np.zeros(shape, np.uint8)
    page.lay_sheet(tr, pg, crop, ink, sheets)
    assert ink[170, 230]                                    # page (200, 150) at grid col 230, row 170
    assert ink.sum() == 1 + 30                              # nothing masked out or outside the frame
    assert np.array_equal(sheets, _on_grid(crop, 30, 20, shape).astype(np.uint8))
    assert np.array_equal(ink, _on_grid(crop & (pg < 128), 30, 20, shape))

    box = page.grid_box(tr, quad, shape)
    assert box != (0, shape[0], 0, shape[1])
    ink2, sheets2 = np.zeros(shape, bool), np.zeros(shape, np.uint8)
    page.lay_sheet(tr, pg, crop, ink2, sheets2, box)
    assert np.array_equal(ink2, ink) and np.array_equal(sheets2, sheets)


def test_two_sheets_union_and_count():
    shape = (300, 420)
    a = np.full((300, 400), 255, np.uint8)
    b = np.full((300, 400), 255, np.uint8)
    a[150, 200] = 0                   # grid (170, 230), where b is blank: still ink
    b[150, 200] = 0                   # grid (190, 240)
    a[160, 240] = 0                   # grid (180, 270) ...
    b[140, 230] = 0                   # ... and b at the same grid px: one ink px
    crop = _rect_crop(a.shape, 50, 40, 350, 250)
    ink, sheets = np.zeros(shape, bool), np.zeros(shape, np.uint8)
    page.lay_sheet(Shifted(30, 20), a, crop, ink, sheets)
    page.lay_sheet(Shifted(40, 40), b, crop, ink, sheets)
    assert ink[170, 230] and ink[190, 240] and ink[180, 270] and ink.sum() == 3
    want = _on_grid(crop, 30, 20, shape).astype(np.uint8) + _on_grid(crop, 40, 40, shape)
    assert np.array_equal(sheets, want) and sheets.max() == 2


@pytest.mark.parametrize("series", ["2000-digital-zoning", "1921"])
def test_build_page_uses_frame_cut_uniformly_and_clears_stale_files(tmp_path, monkeypatch, series):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(paths, "SERIES", series)
    page_dir = tmp_path / "data" / "zonereader" / series / "page"
    monkeypatch.setattr(paths, "PAGE_DIR", page_dir)
    monkeypatch.setattr(grid, "WIDTH", 64)
    monkeypatch.setattr(grid, "HEIGHT", 64)

    # Plant stale files in PAGE_DIR to verify atomic rebuild removes them
    (page_dir / "crops").mkdir(parents=True)
    (page_dir / "crops" / "stale.png").write_bytes(b"old")

    warp = tmp_path / "data" / "warp" / series / "s1"
    warp.mkdir(parents=True)
    corners = [(0, 0), (32, 0), (0, 32), (32, 32)]
    tr = SheetTransform([GCP(x, y, X0 + 4 * (x + 0.5), Y1 - 4 * (y + 0.5), "manual") for x, y in corners], 1.0)
    (warp / "transform.json").write_text(json.dumps(tr.to_json()))

    work = tmp_path / "work" / series / "s1"
    work.mkdir(parents=True)
    pg = np.full((32, 32), 255, np.uint8)
    pg[10, 12] = 0        # inside frame cut
    pg[2, 2] = 0          # outside frame cut
    cv2.imwrite(str(work / "page.png"), pg)

    frame_dir = tmp_path / "data" / "frame" / series / "s1"
    frame_dir.mkdir(parents=True)
    outside = np.full((32, 32), 255, np.uint8)
    outside[5:25, 5:25] = 0
    cv2.imwrite(str(frame_dir / "outside.png"), outside)

    s = page.build_page()
    assert s["sheets"] == 1 and s["ink_px"] >= 1
    assert sorted(p.name for p in page_dir.iterdir()) == ["frames.json", "ink.png", "sheets.png"]
    ink = page.load_ink()
    assert ink[10, 12] and not ink[2, 2]
