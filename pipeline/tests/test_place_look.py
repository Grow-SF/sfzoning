"""The pictures of a placed series on today's map (`place look`): today's outlines on their own pixels, every picture
under the owner's 8,000 px, outlines bold but narrower than a street."""
import numpy as np

from sfzmaps.place import look

CYAN = (0, 255, 255)


def blank(win: look.Window) -> np.ndarray:
    return np.full((win.H, win.W, 3), 255, np.uint8)


def world_to_px(win: look.Window, pts) -> np.ndarray:
    return win.to_px(np.asarray(pts, float))


def lit_columns(rgb: np.ndarray, colour=CYAN) -> set[int]:
    """the picture columns holding a pixel drawn fully in `colour`"""
    full = (rgb == np.array(colour, np.uint8)).all(axis=2)
    return set(np.nonzero(full.any(axis=0))[0].tolist())


def test_a_block_side_on_a_world_line_is_drawn_on_its_own_pixel_column():
    win = look.Window(x0=0.0, y1=100.0, ft_per_px=1.0, W=40, H=40)
    rgb = look.draw_lines(blank(win), [world_to_px(win, [[10.5, 90.0], [10.5, 70.0]])], 2, CYAN)
    assert lit_columns(rgb) == {10}                            # the px whose centre is x = 10.5 ft


def test_no_picture_exceeds_the_owners_limit():
    # the 1921 whole, 9807 x 8340 px at 4.7378 ft/px (whole/frame.json), at Section 12's own 2.719 ft/px
    win = look.window_for((0.0, 0.0, 9807 * 4.737820907627363, 8340 * 4.737820907627363), ft_per_px=2.719)
    assert max(win.W, win.H) <= look.LIMIT_PX and look.titled(blank(win), "RESULT: x", []).shape[0] < 8000


def test_outlines_are_a_quarter_street_and_two_to_five_px():
    assert look.outline_px(66.0, 4.7378) == 3                  # the measured whole street (13.93 px at 4.7378)
    assert look.outline_px(66.0, 1.0) == 5 and look.outline_px(66.0, 40.0) == 2


def write_sheet(folder, x0: float, rgb: tuple, footprint: tuple, ink: tuple | None = None, w: int = 30, h: int = 20):
    """`folder/warped_paper.tif`: a sheet opaque all over, `w` x `h` px at 1 ft/px from (x0, h) ft (EPSG:2227) in
    colour `rgb`, black ink in the columns `ink` (x ft, x ft), and beside it the footprint `footprint` (x0, x1 ft, the
    whole height): the outline of its inked content, as `warp` writes one"""
    import json

    import rasterio
    from rasterio.transform import from_origin
    folder.mkdir(parents=True)
    arr = np.empty((4, h, w), np.uint8)
    arr[:3] = np.asarray(rgb, np.uint8)[:, None, None]
    arr[3] = 255
    if ink is not None:
        arr[:3, :, int(ink[0] - x0):int(ink[1] - x0)] = 0
    path = folder / "warped_paper.tif"
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=4, dtype="uint8", crs="EPSG:2227",
                       transform=from_origin(x0, h, 1.0, 1.0)) as dst:
        dst.write(arr)
    f0, f1 = footprint
    ring = [[f0, 0.0], [f1, 0.0], [f1, float(h)], [f0, float(h)], [f0, 0.0]]
    (folder / "warped_paper.footprint.geojson").write_text(json.dumps(
        {"type": "FeatureCollection",
         "features": [{"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}))
    return path


def test_blank_paper_outside_the_footprint_is_paper_and_a_neighbours_blank_paper_never_hides_ink(tmp_path):
    # lower sheet A: x 0-30 ft, ink at x 20-24 inside its footprint (x 0-25); upper sheet B: x 10-40 ft, blank paper
    # all over, its footprint (its inked content) only x 32-40; nothing east of x 40 (the window runs to x 44)
    a = write_sheet(tmp_path / "a", 0.0, (200, 210, 230), (0.0, 25.0), ink=(20.0, 24.0))
    b = write_sheet(tmp_path / "b", 10.0, (180, 190, 160), (32.0, 40.0))
    win = look.Window(x0=0.0, y1=20.0, ft_per_px=1.0, W=44, H=20)
    img, covered = look.render_rasters([a, b], win)
    row = 10
    assert np.allclose(img[row, 30:32], (160, 190, 180), atol=1)     # B's blank paper outside its footprint: B's own
    assert np.allclose(img[row, 26:29], (160, 190, 180), atol=1)     # colour (BGR), over A's blank paper below it
    assert np.allclose(img[row, 21:23], 0, atol=1)                   # A's ink, under B's blank paper, still shows
    assert np.allclose(img[row, 2:9], (230, 210, 200), atol=1)       # A alone
    assert covered[:, :40].all() and not covered[:, 41:].any()      # covered: some sheet's paper is there
    assert (img[:, 41:] == look.COLOURS["uncovered"]).all()         # grey only where no sheet's paper reaches


def write_archive(path, tiles: dict, name: str = "SF zoning 1921 (paper)"):
    """a PMTiles archive holding lossless (PNG) raster tiles {(z, x, y): image}, as the pipeline's archives hold WEBP
    ones, named as `stitch.publish_layer` names them"""
    import cv2
    from pmtiles.tile import Compression, TileType, zxy_to_tileid
    from pmtiles.writer import write

    with write(str(path)) as w:
        for tid, img in sorted((zxy_to_tileid(*k), v) for k, v in tiles.items()):
            w.write_tile(tid, cv2.imencode(".png", img)[1].tobytes())
        meta = {} if name is None else {"name": name}
        w.finalize({"tile_type": TileType.PNG, "tile_compression": Compression.NONE}, meta)
    return path


def write_one_tile_archive(path, z: int, x: int, y: int, tile: np.ndarray, name: str = "SF zoning 1921 (paper)"):
    return write_archive(path, {(z, x, y): tile}, name)


def tile_box_m(z: int, x: int, y: int) -> tuple[float, float, float, float]:
    """the web-mercator box (x0, y0, x1, y1) metres of XYZ tile z/x/y, from EPSG:3857's own sphere"""
    from pyproj import CRS
    r = CRS("EPSG:3857").ellipsoid.semi_major_metre * np.pi
    side = 2 * r / 2 ** z
    return -r + x * side, r - (y + 1) * side, -r + (x + 1) * side, r - y * side


def test_a_tile_lands_where_its_zoom_x_y_says(tmp_path):
    from pyproj import Transformer
    # z16 tile over Glen Park (the published 1921 archives' zooms run 11-18); every px a different colour
    z, x, y, side = 16, 10489, 25339, 256
    rr, cc = np.mgrid[0:side, 0:side]
    tile = np.dstack([rr, cc, np.full_like(rr, 7)]).astype(np.uint8)
    archive = write_one_tile_archive(tmp_path / "one.pmtiles", z, x, y, tile)
    tx0, ty0, tx1, ty1 = tile_box_m(z, x, y)
    pad = (tx1 - tx0) / 4                          # ground on every side of the tile that no tile covers
    box_ft = Transformer.from_crs("EPSG:3857", "EPSG:2227", always_xy=True).transform_bounds(
        tx0 - pad, ty0 - pad, tx1 + pad, ty1 + pad)
    img, covered, win = look.render_tiles(archive, box_ft)
    assert win.zoom == z and np.isclose(win.m_per_px, (tx1 - tx0) / side)
    # each tile px's centre lands on the picture px holding that tile px's colour
    m = (tx1 - tx0) / side
    centres = np.c_[tx0 + (cc.ravel() + 0.5) * m, ty1 - (rr.ravel() + 0.5) * m]
    px = np.round(win.to_px(centres)).astype(int)
    assert (img[px[:, 1], px[:, 0]] == tile.reshape(-1, 3)).all() and covered[px[:, 1], px[:, 0]].all()
    assert covered.sum() == side * side            # and nothing else is covered: the ground round it is grey
    assert (img[~covered] == look.COLOURS["uncovered"]).all()


def bar_panel(column: int, size: int = 400, width: int = 3) -> np.ndarray:
    img = np.full((size, size, 3), 255, np.uint8)
    img[100:300, column:column + width] = 0
    return img


def test_a_difference_is_ringed_only_where_a_printed_line_moves_more_than_the_red_lines_width():
    covered = np.ones((400, 400), bool)
    lw, margin = 5, look.MARK_RADIUS_PX + 12       # today's outlines at their widest (OUTLINE_MAX_PX); the ring's room
    same = look.difference_spot(bar_panel(200), bar_panel(200), covered, covered, lw, margin)
    nudged = look.difference_spot(bar_panel(200), bar_panel(203), covered, covered, lw, margin)
    moved = look.difference_spot(bar_panel(200), bar_panel(230), covered, covered, lw, margin)
    assert same == (None, False) and nudged == (None, False)
    (c, r), differs = moved
    assert differs and 200 <= c <= 233 and 100 <= r <= 300
    assert margin <= c <= 400 - 1 - margin and margin <= r <= 400 - 1 - margin   # the ring wholly inside


def test_a_layer_beside_itself_is_not_ringed_and_beside_a_moved_copy_is(tmp_path, monkeypatch):
    import cv2
    from pyproj import Transformer
    monkeypatch.setattr(look, "block_outlines", lambda box_ft, series=None: [])   # no lot records in a test
    z, x, y = 16, 10489, 25339
    tile = np.full((256, 256, 3), 240, np.uint8)
    moved = tile.copy()
    tile[40:220, 100:104] = 0                      # a printed street side ...
    moved[40:220, 130:134] = 0                     # ... and the same side 30 tile px (about 90 ft at z16) east
    today = write_one_tile_archive(tmp_path / "today.pmtiles", z, x, y, tile)
    same = write_one_tile_archive(tmp_path / "same.pmtiles", z, x, y, tile)
    new = write_one_tile_archive(tmp_path / "new.pmtiles", z, x, y, moved)
    box_ft = Transformer.from_crs("EPSG:3857", "EPSG:2227", always_xy=True).transform_bounds(*tile_box_m(z, x, y))
    places = [("the test ground", box_ft)]
    pictures = {}
    for label, after in (("same", same), ("moved", new)):
        (path,) = look.published_pictures("1921", today, after, places, 66.0, tmp_path / label, ext="png")
        pictures[label] = cv2.imread(str(path))
        assert path.name == "the-test-ground.png" and max(pictures[label].shape[:2]) < 8000
    ringed = {k: int((v == np.array(look.COLOURS["mark"], np.uint8)).all(axis=2).sum()) for k, v in pictures.items()}
    assert ringed["same"] == 0 and ringed["moved"] > 0


def test_a_difference_only_at_the_edge_is_said_but_not_ringed():
    covered = np.ones((400, 400), bool)
    left, right = bar_panel(200), bar_panel(200)
    right[0:8, 0:8] = 0                            # printing in the corner, out of reach of any ring wholly inside
    assert look.difference_spot(left, right, covered, covered, 5, look.MARK_RADIUS_PX + 12) == (None, True)


def test_a_difference_where_only_one_side_has_tiles_is_not_ringed():
    # the moved line lies where the right side has no tile: its grey already shows the change of coverage
    left, right = bar_panel(200), bar_panel(230)
    left_cov = np.ones((400, 400), bool)
    right_cov = np.ones((400, 400), bool)
    right_cov[:, 190:] = False
    assert look.difference_spot(left, right, left_cov, right_cov, 5, look.MARK_RADIUS_PX + 12) == (None, False)


def test_transparent_paper_is_grey_ground_and_transparent_ink_is_white_paper(tmp_path):
    from pyproj import Transformer
    z, x, y = 16, 10489, 25339
    tile = np.zeros((256, 256, 4), np.uint8)
    tile[:, :128] = (30, 30, 30, 255)              # printed, opaque, on the west half; nothing on the east half
    box_ft = Transformer.from_crs("EPSG:3857", "EPSG:2227", always_xy=True).transform_bounds(*tile_box_m(z, x, y))
    paper = write_one_tile_archive(tmp_path / "paper.pmtiles", z, x, y, tile, "SF zoning 1921 (paper)")
    ink = write_one_tile_archive(tmp_path / "ink.pmtiles", z, x, y, tile, "SF zoning 1921")
    for archive, east, east_covered in ((paper, look.COLOURS["uncovered"], False),
                                        (ink, look.COLOURS["unprinted"], True)):
        img, covered, win = look.render_tiles(archive, box_ft)
        tx0, ty0, tx1, ty1 = tile_box_m(z, x, y)
        (cw, rw), (ce, re) = np.round(win.to_px([[tx0 + (tx1 - tx0) / 4, (ty0 + ty1) / 2],
                                                 [tx1 - (tx1 - tx0) / 4, (ty0 + ty1) / 2]])).astype(int)
        assert (img[rw, cw] == 30).all() and covered[rw, cw]
        assert (img[re, ce] == east).all() and covered[re, ce] == east_covered


def test_an_archive_not_named_as_a_published_layer_is_refused(tmp_path):
    import pytest
    tile = np.full((256, 256, 3), 240, np.uint8)
    assert look.tile_layer(write_one_tile_archive(tmp_path / "p.pmtiles", 16, 0, 0, tile), "1921") == "paper"
    assert look.tile_layer(write_one_tile_archive(tmp_path / "i.pmtiles", 16, 0, 0, tile, "SF zoning 1921")) == "ink"
    for i, name in enumerate((None, "sfzmaps", "SF zoning 1921 (paper) old", "SF zoning 1948 (paper)")):
        with pytest.raises(ValueError, match="named"):
            look.tile_layer(write_one_tile_archive(tmp_path / f"{i}.pmtiles", 16, 0, 0, tile, name), "1921")


def test_todays_outline_lands_on_the_tile_px_printed_at_the_same_ground(tmp_path, monkeypatch):
    from pyproj import Transformer
    z, x, y, (i, j) = 18, 41957, 101357, (37, 201)    # a z18 tile by the Embarcadero; its printed px
    tx0, ty0, tx1, ty1 = tile_box_m(z, x, y)
    m = (tx1 - tx0) / 256
    tile = np.full((256, 256, 3), 240, np.uint8)
    tile[j, i] = 0
    archive = write_one_tile_archive(tmp_path / "mark.pmtiles", z, x, y, tile)
    to_ft = Transformer.from_crs("EPSG:3857", "EPSG:2227", always_xy=True)
    gx, gy = to_ft.transform(tx0 + (i + 0.5) * m, ty1 - (j + 0.5) * m)   # the printed px's centre, in ground ft
    # today's outline: a block side through that ground point, 40 ft each way (EPSG:2227)
    monkeypatch.setattr(look, "block_outlines", lambda box_ft, series=None: [np.array([[gx, gy - 40.0],
                                                                                      [gx, gy + 40.0]])])
    img, covered, win = look.render_tiles(archive, to_ft.transform_bounds(tx0, ty0, tx1, ty1))
    printed = np.argwhere((img == 0).all(axis=2))
    lined = look.draw_lines(np.full_like(img, 255), look.tile_block_lines(win), 1, CYAN)
    assert len(printed) == 1
    r, c = printed[0]
    assert (lined[r, c] == CYAN).all()


def test_a_pair_keeps_the_finest_zoom_when_only_its_height_exceeds_half_the_width(tmp_path):
    from pyproj import Transformer
    tile = np.full((256, 256, 3), 240, np.uint8)
    archive = write_archive(tmp_path / "two.pmtiles", {(17, 0, 0): tile, (18, 0, 0): tile})
    # a box 1,000 ft wide and 1,600 ft tall downtown: at z18 about 650 x 1,040 px, at z17 half that
    x0, y0 = 6012000.0, 2114000.0
    box_ft = (x0, y0, x0 + 1000.0, y0 + 1600.0)
    to_m = Transformer.from_crs("EPSG:2227", "EPSG:3857", always_xy=True)
    bx0, by0, bx1, by1 = to_m.transform_bounds(*box_ft)
    m18 = (tile_box_m(18, 0, 0)[2] - tile_box_m(18, 0, 0)[0]) / 256
    w, h = int(np.ceil((bx1 - bx0) / m18)) + 1, int(np.ceil((by1 - by0) / m18)) + 1
    assert look.tile_zoom(archive, box_ft, w, h) == 18
    assert look.tile_zoom(archive, box_ft, w) == 17    # height held to the width's limit too: one zoom out
    pw, ph = look.pair_limits()
    assert ph > pw and 2 * pw + look.PANEL_GAP_PX <= look.LIMIT_PX
    pair = look.side_by_side(np.zeros((ph, pw, 3), np.uint8), np.zeros((ph, pw, 3), np.uint8), ("L", "R"))
    assert look.titled(pair, "RESULT: x", ["a line"]).shape[0] < 8000
