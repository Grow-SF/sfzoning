import cv2
import numpy as np
import pytest

from sfzmaps import config
from sfzmaps.solver import grid, page, paths

X0, Y1 = 5979300.0, 2124100.0     # the grid's top-left corner, EPSG:2227 ft


def test_grid_round_trip_and_north_up():
    assert np.allclose(grid.to_grid([X0, Y1]), [0, 0])
    assert np.allclose(grid.to_grid([X0, Y1 - 4.0]), [0, 1])        # 4 ft south: one row down
    assert np.allclose(grid.to_grid([X0 + 4.0, Y1]), [1, 0])        # 4 ft east: one column right
    pts = np.array([[6000000.5, 2100000.25], [5990000.0, 2110001.0]])
    assert np.allclose(grid.to_map(grid.to_grid(pts)), pts)
    assert (grid.WIDTH, grid.HEIGHT, grid.FT_PER_PX) == (11900, 9825, 4.0)


def test_sheet_crop_reads_frame_outside_and_subtracts_cuts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(paths, "SERIES", "2000-digital-zoning")
    pg = np.full((300, 400), 255, np.uint8)
    outside = np.full((300, 400), 255, np.uint8)
    outside[40:251, 50:351] = 0
    outside[180:200, 200:230] = 255    # interior cutout from frame finder
    cut_file = tmp_path / "data" / "frame" / "2000-digital-zoning" / "s1" / "outside.png"
    cut_file.parent.mkdir(parents=True)
    cv2.imwrite(str(cut_file), outside)
    quad, crop = page.sheet_crop("s1", pg, {"s1": [[100, 100, 140, 130], [-10, -10, -5, -5]]})
    assert crop[40, 50] and crop[250, 350] and not crop[39, 50] and not crop[40, 351]
    assert not crop[190, 215]          # interior cutout preserved
    assert not crop[100, 100] and not crop[130, 140] and crop[131, 140]
    np.testing.assert_array_equal(quad, [[50, 40], [350, 40], [350, 250], [50, 250]])

    # All-outside mask falls back to full-page bounding quad with empty crop
    empty_file = tmp_path / "data" / "frame" / "2000-digital-zoning" / "empty" / "outside.png"
    empty_file.parent.mkdir(parents=True)
    cv2.imwrite(str(empty_file), np.full((300, 400), 255, np.uint8))
    q_empty, c_empty = page.sheet_crop("empty", pg, {})
    assert not c_empty.any()
    np.testing.assert_array_equal(q_empty, [[0, 0], [399, 0], [399, 299], [0, 299]])

    # Shape mismatch fails loudly
    bad_file = tmp_path / "data" / "frame" / "2000-digital-zoning" / "bad" / "outside.png"
    bad_file.parent.mkdir(parents=True)
    cv2.imwrite(str(bad_file), np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError, match="its page"):
        page.sheet_crop("bad", pg, {})

    # Missing frame cut fails loudly naming the frame stage
    with pytest.raises(FileNotFoundError, match="sfzmaps build frame"):
        page.sheet_crop("missing", pg, {})


@pytest.mark.parametrize("series", ["2000-digital-zoning", "1960"])
def test_build_page_writes_crops_and_removes_stale_crops(tmp_path, monkeypatch, series):
    import json
    from sfzmaps.transform import GCP, SheetTransform

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(paths, "SERIES", series)
    monkeypatch.setattr(paths, "PAGE_DIR", tmp_path / "solver" / "page")
    monkeypatch.setattr(paths, "CUTS_FILE", tmp_path / "cuts.json")
    monkeypatch.setattr(grid, "WIDTH", 60)
    monkeypatch.setattr(grid, "HEIGHT", 60)
    if series == "2000-digital-zoning":
        (tmp_path / "cuts.json").write_text(json.dumps({"s1": [{"box": [25, 25, 30, 30]}]}))
    h, w = 40, 40
    pg = np.full((h, w), 255, np.uint8)
    pg[15, 20] = 0    # kept ink
    pg[27, 27] = 0    # inside cut box on 2000, kept on 1960
    pg[2, 2] = 0      # outside frame
    outside = np.full((h, w), 255, np.uint8)
    outside[5:35, 5:35] = 0
    work_dir = tmp_path / "work" / series / "s1"
    warp_dir = tmp_path / "data" / "warp" / series / "s1"
    frame_dir = tmp_path / "data" / "frame" / series / "s1"
    for d in (work_dir, warp_dir, frame_dir):
        d.mkdir(parents=True)
    cv2.imwrite(str(work_dir / "page.png"), pg)
    cv2.imwrite(str(frame_dir / "outside.png"), outside)
    corners = [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]
    tr = SheetTransform([GCP(x, y, X0 + (x + 0.5) * 4.0, Y1 - (y + 0.5) * 4.0, "manual")
                         for x, y in corners], 1.0)
    (warp_dir / "transform.json").write_text(json.dumps(tr.to_json()))
    # Seed a stale crop to verify build_page cleans it up
    stale = paths.PAGE_DIR / "crops" / "old_sheet.png"
    stale.parent.mkdir(parents=True)
    cv2.imwrite(str(stale), np.zeros((10, 10), np.uint8))

    summary = page.build_page()
    assert summary["sheets"] == 1
    assert not stale.exists()
    crop = page.load_crop("s1", (h, w))
    assert crop[15, 20] and not crop[2, 2]
    assert crop[27, 27] == (series != "2000-digital-zoning")
    ink = page.load_ink()
    assert ink[15, 20] and not ink[2, 2]
    assert ink[27, 27] == (series != "2000-digital-zoning")


def test_load_crop_reads_saved_crop_and_checks_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "PAGE_DIR", tmp_path / "page")
    want = np.zeros((40, 60), bool)
    want[5:35, 10:50] = True
    f = page.crop_file("s1")
    f.parent.mkdir(parents=True)
    cv2.imwrite(str(f), want.astype(np.uint8) * 255)
    np.testing.assert_array_equal(page.load_crop("s1", (40, 60)), want)
    with pytest.raises(ValueError, match="its page"):
        page.load_crop("s1", (41, 60))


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


QUAD = np.array([[50.0, 40.0], [350.0, 40.0], [350.0, 250.0], [50.0, 250.0]])   # page px: TL, TR, BR, BL


def _rect_crop(shape, cuts=()):
    crop = np.zeros(shape, bool)
    crop[40:251, 50:351] = True
    for x0, y0, x1, y1 in cuts:
        crop[y0:y1 + 1, x0:x1 + 1] = False
    return crop


def test_a_sheet_lands_where_its_transform_says():
    shape = (300, 420)
    pg = np.full((300, 400), 255, np.uint8)
    pg[150, 200] = 0                  # in the crop
    pg[115, 120] = 0                  # in the cut box
    pg[20, 20] = 0                    # outside the frame
    pg[60:70, 300:303] = 90           # dark grey: ink too (below 128)
    pg[80, 80] = 200                  # light grey: paper
    crop = _rect_crop(pg.shape, [[100, 100, 140, 130]])

    tr = Shifted(30, 20)
    ink, sheets = np.zeros(shape, bool), np.zeros(shape, np.uint8)
    page.lay_sheet(tr, pg, crop, ink, sheets)
    assert ink[170, 230]                                    # page (200, 150) at grid col 230, row 170
    assert ink.sum() == 1 + 30                              # nothing from the cut box or outside the frame
    assert np.array_equal(sheets, _on_grid(crop, 30, 20, shape).astype(np.uint8))
    assert np.array_equal(ink, _on_grid(crop & (pg < 128), 30, 20, shape))

    box = page.grid_box(tr, QUAD, shape)                     # only where the crop can reach: the same result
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
    crop = _rect_crop(a.shape)
    ink, sheets = np.zeros(shape, bool), np.zeros(shape, np.uint8)
    page.lay_sheet(Shifted(30, 20), a, crop, ink, sheets)
    page.lay_sheet(Shifted(40, 40), b, crop, ink, sheets)
    assert ink[170, 230] and ink[190, 240] and ink[180, 270] and ink.sum() == 3
    want = _on_grid(crop, 30, 20, shape).astype(np.uint8) + _on_grid(crop, 40, 40, shape)
    assert np.array_equal(sheets, want) and sheets.max() == 2
