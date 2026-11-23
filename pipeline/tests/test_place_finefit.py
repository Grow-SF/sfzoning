"""Today's line fit from the start (issue #69 plan, Task 4): the sheet warp's fit on a sheet placed by a similarity,
with nothing from the old placement.

The synthetic sheet: a 4 x 4 grid of blocks with streets between them, at 4 ft/px turned half a degree, printed as
block outlines (cv2 thickness 2: 3 px of ink) with a few heavy bars (lettering) inside the blocks."""
import json
from types import SimpleNamespace

import cv2
import geopandas as gpd
import numpy as np
import pytest
import shapely

from sfzmaps import config
from sfzmaps.place import finefit, inputs
from sfzmaps.place.start import Similarity
from sfzmaps.sheetwarp import targets
from sfzmaps.transform import Correction

SERIES = "s"
SHEET = "s-p01"
SIZE = 720
SIM = Similarity(4.0, np.radians(0.5), np.array([6_000_000.0, 2_100_000.0]))
BLOCK_PX, STREET_PX, FIRST_PX = 120, 32, 56          # blocks 120 px, streets 32 px; the first block's corner
BOW_PX = 3.0
STRETCH_SPREAD = 0.0092                              # M0's stretch_spread of the 2000 series


def _block_boxes():
    """the blocks' page boxes under SIM (x0, y0, x1, y1)"""
    starts = [FIRST_PX + k * (BLOCK_PX + STREET_PX) for k in range(4)]
    return [(x, y, x + BLOCK_PX, y + BLOCK_PX) for y in starts for x in starts]


def _geometry():
    """today's lots (one per block) and street centre lines (between the blocks), placed in the world by SIM"""
    blocks = [shapely.Polygon(SIM.to_world(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)))
              for x0, y0, x1, y1 in _block_boxes()]
    lots = gpd.GeoDataFrame({"block_num": [f"{i + 1:04d}" for i in range(len(blocks))], "geometry": blocks},
                            crs=config.WORK_CRS)
    mids = [FIRST_PX - STREET_PX / 2 + k * (BLOCK_PX + STREET_PX) for k in range(5)]
    rows = []
    for i, m in enumerate(mids):
        for j, (a, b) in enumerate((((m, 20), (m, SIZE - 20)), ((20, m), (SIZE - 20, m)))):
            rows.append({"cnn": f"{i}{j}", "street": f"S{i}{j}", "streetname": f"S{i}{j} ST", "st_type": "ST",
                         "f_node_cnn": None, "t_node_cnn": None, "active": True,
                         "geometry": shapely.LineString(SIM.to_world(np.array([a, b], float)))})
    return lots, gpd.GeoDataFrame(rows, geometry="geometry", crs=config.WORK_CRS)


def _bow(p):
    """a smooth bow of up to BOW_PX px across the page"""
    return BOW_PX * np.c_[np.sin(np.pi * p[:, 1] / SIZE), np.sin(np.pi * p[:, 0] / SIZE)]


def _truth(w):
    """where the print has a world point: SIM's page px plus the bow there"""
    p = SIM.to_page(w)
    return p + _bow(p)


def _page(lots):
    page = np.full((SIZE, SIZE), 255, np.uint8)
    for g in lots.geometry:
        q = _truth(shapely.get_coordinates(shapely.segmentize(g.exterior, 2.0)))
        cv2.polylines(page, [np.round(q * 16).astype(np.int32)], True, 0, 2, cv2.LINE_8, shift=4)
    for x0, y0, x1, y1 in _block_boxes():            # lettering: a heavy bar in each block
        cv2.line(page, (x0 + 30, y0 + 60), (x0 + 80, y0 + 60), 0, 8)
    return page


def _sheet(monkeypatch, tmp_path, cut=None):
    """the sheet's folder with only page.png, page.json and labels.json, and its frame cut (`cut`: True = deleted)"""
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    lots, streets = _geometry()
    monkeypatch.setattr(inputs, "_year_lots", lambda series: lots)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    monkeypatch.setattr(finefit, "for_series", lambda series: SimpleNamespace(STRETCH_SPREAD=STRETCH_SPREAD))
    page = _page(lots)
    folder = config.WORK_DIR / SERIES / SHEET
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "page.png"), page)
    (folder / "page.json").write_text(json.dumps({"kind": "map", "mask_boxes": []}))
    (folder / "labels.json").write_text(json.dumps([]))
    frame = config.DATA_DIR / "frame" / SERIES / SHEET
    frame.mkdir(parents=True)
    cut = np.zeros(page.shape, bool) if cut is None else cut
    cv2.imwrite(str(frame / "outside.png"), cut.astype(np.uint8) * 255)
    cv2.imwrite(str(frame / "erased.png"), np.where(cut, 255, page).astype(np.uint8))
    return lots, page


def test_placed_sheet_needs_no_old_inputs(monkeypatch, tmp_path):
    cut = np.zeros((SIZE, SIZE), bool)
    cut[300:420, 300:420] = True                      # a cut box inside the map (a legend), over block lines
    _sheet(monkeypatch, tmp_path, cut=cut)
    assert sorted(p.name for p in (config.WORK_DIR / SERIES / SHEET).iterdir()) == ["labels.json", "page.json",
                                                                                   "page.png"]
    sheet = finefit.PlacedSheet(SERIES, SHEET, SIM)
    sides = targets.block_side_points(sheet)
    aim = targets.fit_targets(sheet)
    assert len(sides.pts) > 1000 and aim.maps.shape[0] == 18
    # the sides lie where the base puts them, and none on the cut box (the area keeps its holes)
    assert np.allclose(sides.px, SIM.to_page(sides.pts))
    inside = (sides.px[:, 0] > 304) & (sides.px[:, 0] < 416) & (sides.px[:, 1] > 304) & (sides.px[:, 1] < 416)
    assert not inside.any()
    assert not sheet.ink[cut].any() and sheet.ink.any()
    assert sheet.ft_per_px == pytest.approx(4.0)
    # the outlines' half width (distance to paper on their centre line: 2 px), not the heavy bars' (5 px)
    assert sheet.block_line_half_width == pytest.approx(2.0, abs=0.25)
    assert finefit.street_width_px(sheet) == pytest.approx(STREET_PX, abs=1.0)
    # the ablation: the thin-ink cut given instead of measured, its fit in its own folder
    assert finefit.PlacedSheet(SERIES, SHEET, SIM, 1.5).block_line_half_width == 1.5
    assert finefit.fine_name() == "fine" and finefit.fine_name(2.0) == "fine-thin2"
    fi = finefit.fine_inputs(sheet, sides, aim, finefit.for_series(SERIES))
    assert len(fi.gbase) == 0 and len(fi.gpx) == 0 and fi.tau_j == STRETCH_SPREAD


def test_fine_recovers_a_known_bend(monkeypatch, tmp_path):
    monkeypatch.setenv("SFZMAPS_WARP_DEVICE", "cpu")
    lots, _ = _sheet(monkeypatch, tmp_path)
    faces = np.vstack([shapely.get_coordinates(shapely.segmentize(g.exterior, 4.0)) for g in lots.geometry])
    before = np.linalg.norm(SIM.to_page(faces) - _truth(faces), axis=1)
    fine = finefit.fine_from_start(SERIES, SHEET, SIM)
    after = np.linalg.norm(fine.to_page(faces) - _truth(faces), axis=1)
    assert np.median(before) > 2.0
    assert np.median(after) < 1.0
    # written beside the sheet's other placements, and read back the same
    folder = config.DATA_DIR / "place" / SERIES / SHEET / "fine"
    assert (folder / "correction.npz").exists() and (folder / "placement.json").exists()
    again = finefit.load_fine(SERIES, SHEET)
    assert np.allclose(again.to_page(faces), fine.to_page(faces))


def test_corrected_round_trip():
    rng = np.random.default_rng(2)
    grid = rng.normal(0, 2.0, (2, 9, 9)).astype(np.float32)          # up to a few px, 50 px apart: a gentle field
    c = finefit.Corrected(SIM, Correction(grid, 50.0, np.array([10.0, 20.0])))
    px = rng.uniform(0, 400, (500, 2))
    w = c.to_world(px)
    assert np.abs(c.to_page(w) - px).max() < 1e-3
    # the warp's convention: the correction is added where the base puts a point
    w2 = SIM.to_world(px)
    assert np.allclose(c.to_page(w2), px + Correction(grid, 50.0, np.array([10.0, 20.0])).u(px))
    assert c.ft_per_px((400, 400)) == pytest.approx(4.0, rel=0.05)
