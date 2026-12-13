import json
import math

import cv2
import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import Point, Polygon, box, shape

from sfzmaps import warp
from sfzmaps import warp as apply
from sfzmaps.transform import GCP, Correction, SheetTransform
from synthetic import make_sheet

PX_PER_FT = 0.55
# How far a placement can push a page's paper past its edge: the stitch moves Bayview 325427's south-east corner
# 221 ft from its stiff start, at that sheet's 5.386 ft/px: 41.03 px.
PUSH_PX = 221.0 / 5.386


def _blocks():
    rows, geoms = [], []
    for i in range(5):
        for j in range(5):
            rows.append(f"{i * 5 + j + 1:04d}")
            x, y = 6_005_000.0 + j * 460, 2_115_000.0 + i * 330
            geoms.append(box(x, y, x + 400, y + 270))
    return gpd.GeoDataFrame({"block_num": rows}, geometry=geoms, crs="EPSG:2227")


def _stretch(p):
    a = 8.0
    x, y = p[..., 0], p[..., 1]
    return np.stack([x + a * np.sin(x / 700 + 0.3) * np.cos(y / 900),
                     y + a * np.cos(x / 800) * np.sin(y / 600 + 1.0)], axis=-1)


def _outside_with_corner(shape: tuple[int, int]) -> np.ndarray:
    """Frame outside mask with a top-left corner cutout (0..250, 0..300) touching the page edge."""
    out = np.zeros(shape, bool)
    out[0:250, 0:300] = True
    return out


@pytest.fixture(scope="module")
def warped(tmp_path_factory):
    d = tmp_path_factory.mktemp("warp")
    sheet = make_sheet(_blocks(), px_per_ft=PX_PER_FT, rotation_deg=3.0, distortion=_stretch,
                       style="filled", seed=1)
    h, w = sheet.img.shape
    xs, ys = np.meshgrid(np.linspace(0, w - 1, 8), np.linspace(0, h - 1, 8))
    P = np.c_[xs.ravel(), ys.ravel()]
    W = sheet.true_px_to_world(P)
    t = SheetTransform([GCP(*p, *q, "auto") for p, q in zip(P, W)], smoothing=1.0).fit()
    png = d / "page.png"
    sheet.img[0:250, 0:300] = 0  # ink under the outside mask to prove masking, not paper
    cv2.imwrite(str(png), sheet.img)
    out = warp.warp_sheet(png, t, _outside_with_corner((h, w)), d / "out.tif")
    return sheet, t, out


def test_warp_places_pixel_correctly(warped):
    sheet, t, out = warped
    with rasterio.open(out) as ds:
        assert ds.crs.to_epsg() == 2227
        assert ds.count == 4
        res = ds.res[0]
        alpha = ds.read(4)
        for g in _blocks().geometry[7:18:5]:  # interior blocks
            for cx, cy, sx, sy in [(g.bounds[0], g.bounds[1], 1, 1), (g.bounds[2], g.bounds[3], -1, -1)]:
                r_in, c_in = ds.index(cx + sx * 3 * res, cy + sy * 3 * res)
                r_out, c_out = ds.index(cx - sx * 4 * res, cy - sy * 4 * res)
                assert alpha[r_in, c_in] == 255
                assert alpha[r_out, c_out] == 0


def test_paper_is_transparent(warped):
    sheet, t, out = warped
    with rasterio.open(out) as ds:
        rgba = ds.read()
        # world point in a street between blocks (paper)
        r, c = ds.index(6_005_000.0 + 430, 2_115_000.0 + 135)
    assert rgba[3, r, c] == 0
    assert (rgba[3] == 0).mean() > 0.2


def test_no_white_halo(tmp_path):
    """Soft (anti-aliased) ink on white paper: partially transparent pixels stay dark."""
    sheet = make_sheet(_blocks(), px_per_ft=PX_PER_FT, rotation_deg=3.0, distortion=_stretch,
                       style="filled", seed=1)
    soft = cv2.GaussianBlur(sheet.img, (0, 0), 1.5)
    png = tmp_path / "soft.png"
    cv2.imwrite(str(png), soft)
    h, w = soft.shape
    P = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    t = SheetTransform([GCP(*p, *sheet.true_px_to_world(p), "auto") for p in P], smoothing=1.0).fit()
    out = warp.warp_sheet(png, t, np.zeros((h, w), bool), tmp_path / "o.tif")
    with rasterio.open(out) as ds:
        rgba = ds.read()
    semi = (rgba[3] > 0) & (rgba[3] < 255)
    assert semi.sum() > 1000
    assert rgba[0][semi].max() < 150, rgba[0][semi].max()  # paper white is 255
    assert rgba[0][semi].mean() < 120


def test_outside_mask_is_transparent(warped):
    sheet, t, out = warped
    wx, wy = t.to_world(np.array([[150.0, 120.0]]))[0]
    with rasterio.open(out) as ds:
        r, c = ds.index(wx, wy)
        assert ds.read(4)[r, c] == 0


def test_resolution_is_median_scale(warped):
    sheet, t, out = warped
    with rasterio.open(out) as ds:
        assert ds.res[0] == pytest.approx(1 / PX_PER_FT, rel=0.05)


def test_color_paper_rule():
    img = np.full((200, 200, 3), (225, 235, 240), np.uint8)  # warm paper tone, BGR
    img[50:100, 50:100] = (40, 40, 200)  # red ink
    img[120:160, 20:60] = (190, 120, 60)  # blue-ish colored area, luminance < otsu
    a = warp.paper_alpha(img)
    assert a[10, 10] == 0
    assert a[75, 75] == 255
    assert a[140, 40] == 255
    # Pure bimodal {0, 255} BGR (where OpenCV Otsu returns 0.0) must still mark black ink opaque
    bw = np.full((64, 64, 3), 255, np.uint8)
    bw[20:40, 20:40] = 0
    a_bw = warp.paper_alpha(bw)
    assert a_bw[30, 30] == 255 and a_bw[5, 5] == 0


def test_gray_alpha_soft_edge():
    g = np.full((10, 10), 255, np.uint8)
    g[:, 5:] = 0
    g[:, 4] = 175  # anti-aliased edge pixel
    a = warp.paper_alpha(g)
    assert a[0, 0] == 0 and a[0, 8] == 255
    assert 0 < a[0, 4] < 255


def _edge_crossing(profile, lo, hi):
    """Sub-pixel index (pixel-centre coords) where alpha crosses 128 within [lo, hi)."""
    for i in range(lo, hi - 1):
        a, b = float(profile[i]), float(profile[i + 1])
        if (a - 128) * (b - 128) <= 0 and a != b:
            return i + (128 - a) / (b - a)
    raise AssertionError("no edge found")


def test_warp_edges_within_one_pixel_of_truth(tmp_path):
    """Warped block edges land at their true world position (no half-pixel GCP offset)."""
    blocks = _blocks()
    sheet = make_sheet(blocks, px_per_ft=PX_PER_FT, rotation_deg=0.0, distortion=lambda p: p,
                       style="filled", seed=1)
    h, w = sheet.img.shape
    P = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    t = SheetTransform([GCP(*p, *sheet.true_px_to_world(p), "auto") for p in P], smoothing=1.0).fit()
    png = tmp_path / "p.png"
    cv2.imwrite(str(png), sheet.img)
    out = warp.warp_sheet(png, t, np.zeros((h, w), bool), tmp_path / "o.tif")
    errs_x, errs_y = [], []
    with rasterio.open(out) as ds:
        alpha = ds.read(4)
        res, left, top = ds.res[0], ds.bounds.left, ds.bounds.top
        for g in blocks.geometry:
            x0, y0, x1, y1 = g.bounds
            cx, cy = (x0 + x1) / 2 + 60, (y0 + y1) / 2 + 40
            r, c = ds.index(cx, cy)
            for xe in (x0, x1):
                ce = int((xe - left) / res)
                f = _edge_crossing(alpha[r], ce - 4, ce + 5)
                errs_x.append(left + (f + 0.5) * res - xe)
            for ye in (y0, y1):
                re_ = int((top - ye) / res)
                f = _edge_crossing(alpha[:, c], re_ - 4, re_ + 5)
                errs_y.append(top - (f + 0.5) * res - ye)
    for e in errs_x + errs_y:
        assert abs(e) < res, e
    assert abs(np.mean(errs_x)) < 0.3 * res and abs(np.mean(errs_y)) < 0.3 * res, \
        (np.mean(errs_x) / res, np.mean(errs_y) / res)


def _framed_page(h=1600, w=1800, margin=120):
    img = np.full((h, w), 255, np.uint8)
    cv2.rectangle(img, (margin - 20, margin - 20), (w - margin + 20, h - margin + 20), 0, 12)
    img[600:700, 700:900] = 0   # ink well inside
    outside = np.ones((h, w), bool)
    outside[margin:h - margin, margin:w - margin] = False
    return img, outside


def test_split_frame_outside_separates_border_from_floating_interior():
    outside = np.zeros((200, 300), bool)
    b0, i0 = warp.split_frame_outside(outside)
    assert not b0.any() and not i0.any()
    b1, i1 = warp.split_frame_outside(np.ones((200, 300), bool))
    assert b1.all() and not i1.any()
    outside[:20, :] = True              # top border margin
    outside[:, -15:] = True             # right border margin
    outside[100:130, 120:160] = True    # floating interior compass rose
    border, interior = warp.split_frame_outside(outside)
    assert border[:20, :].all() and border[:, -15:].all()
    assert not border[100:130, 120:160].any()
    assert interior[100:130, 120:160].all()
    assert np.array_equal(border | interior, outside)
    assert not (border & interior).any()


def test_peel_border_slivers_drops_cut_frame_bar_but_keeps_crossing_streets():
    """A thin frame-bar sliver left inside `keep` by a mid-stroke cut is peeled into `outside`,
    preventing `paper_content` from bridging across a blank margin, while a street line extending
    into the map survives untouched."""
    img = np.full((1600, 1800), 255, np.uint8)
    outside = np.ones((1600, 1800), bool)
    outside[100:1500, 100:1600] = False
    # Leftover 7-px sliver of a black printed frame bar flush against the right cut (col 1593..1599)
    img[200:1400, 1593:1600] = 0
    # Real street grid on the left, separated by a 60-px blank margin from the frame bar
    # (close enough that MORPH_CLOSE bridges across the margin if the frame-bar sliver isn't peeled)
    for y in range(250, 1350, 60):
        img[y:y + 4, 200:1530] = 0
    for x in range(200, 1540, 60):
        img[250:1350, x:x + 4] = 0
    # Real street crossing all the way out to the top cut (extending 300 px deep into the map)
    img[100:400, 800:806] = 0

    # Short letter (~18 px) right next to a floating interior cutout AND a short dash near the border must NOT be peeled
    outside[500:600, 500:600] = True
    img[485:499, 520:534] = 0                 # 14x14 letter right above interior cutout
    img[101:113, 400:425] = 0                 # 12x25 short dash near outer border

    # Without peeling, the frame-bar sliver pulls the blank margin into paper_content
    assert warp.paper_content(img, outside)[800, 1560] == 255

    peeled = warp.peel_border_slivers(img, outside)
    assert peeled[500, 1596]                  # leftover long frame-bar sliver peeled
    assert not peeled[105, 803]               # crossing street kept all the way to the cut
    assert not peeled[492, 527]               # letter abutting interior cutout untouched
    assert not peeled[107, 412]               # short dash near outer border untouched
    assert not peeled[300, 500]               # interior map ink untouched
    c = warp.paper_content(img, peeled)
    assert c[800, 1560] == 0                  # blank margin between blocks and peeled bar is NOT content
    assert c[800, 800] == 255                 # street grid IS content


def test_warp_writes_footprint_and_clears_frame(tmp_path):
    img, outside = _framed_page()
    png = tmp_path / "p.png"
    cv2.imwrite(str(png), img)
    h, w = img.shape
    P = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    W = P * 2.0 * np.array([1, -1]) + np.array([6_000_000.0, 2_120_000.0])
    t = SheetTransform([GCP(*p, *q, "auto") for p, q in zip(P, W)], smoothing=1.0).fit()
    out = warp.warp_sheet(png, t, outside, tmp_path / "w.tif")
    with rasterio.open(out) as ds:
        a = ds.read(4)
        r, c = ds.index(6_000_000 + 2 * 600, 2_120_000 - 2 * 100)   # on the top stroke (outside)
        assert a[r, c] == 0
        r, c = ds.index(6_000_000 + 2 * 800, 2_120_000 - 2 * 650)   # in the ink well
        assert a[r, c] == 255
    fp = json.loads((tmp_path / "w.footprint.geojson").read_text())
    g = shape(fp["features"][0]["geometry"])
    assert g.contains(Point(6_000_000 + 2 * 800, 2_120_000 - 2 * 650))
    assert not g.contains(Point(6_000_000 + 2 * 100, 2_120_000 - 2 * 800))


def test_the_footprint_stays_on_the_page_when_the_warped_image_is_resampled(tmp_path):
    img, outside = _framed_page()
    png = tmp_path / "p.png"
    cv2.imwrite(str(png), img)
    h, w = img.shape
    P = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    W = P * 2.0 * np.array([1, -1]) + np.array([6_000_000.0, 2_120_000.0])
    t = SheetTransform([GCP(*p, *q, "auto") for p, q in zip(P, W)], smoothing=1.0).fit()
    plain = warp.warp_sheet(png, t, outside, tmp_path / "plain.tif")
    shifted = warp.warp_sheet(png, t, outside, tmp_path / "shifted.tif", resample=lambda rgba: np.roll(rgba, 25, axis=1))
    assert (tmp_path / "shifted.footprint.geojson").read_text() == (tmp_path / "plain.footprint.geojson").read_text()
    with rasterio.open(plain) as a, rasterio.open(shifted) as b:
        assert not np.array_equal(a.read(), b.read())


def test_footprint_skips_blank_corner_of_frame():
    """Content only in the left part of the frame: the blank right part is not in the footprint."""
    img, outside = _framed_page()
    img[600:700, 700:900] = 255
    for y in range(250, 1400, 60):
        cv2.line(img, (250, y), (800, y), 0, 6)          # content block at x 250-800
    h, w = img.shape
    P = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    W = P * np.array([1, -1]) + np.array([6_000_000.0, 2_120_000.0])   # 1 ft/px
    t = SheetTransform([GCP(*p, *q, "auto") for p, q in zip(P, W)], smoothing=1.0).fit()
    g = warp.footprint_polygons(outside, warp.make_rgba(img, outside)[..., 3], t)
    assert g.contains(Point(6_000_000 + 500, 2_120_000 - 800))
    assert not g.contains(Point(6_000_000 + 1400, 2_120_000 - 800))
    assert g.bounds[2] < 6_000_000 + 900


def test_combine_rings_repairs_bowtie():
    bow = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])      # self-intersecting
    hole = Polygon([(2, 4), (3, 4), (3, 6), (2, 6)])
    assert not bow.is_valid
    g = warp._combine_rings([bow, hole])
    assert g.is_valid and not g.is_empty and g.area > 0


def test_footprint_falls_back_to_bbox_on_failure(monkeypatch, caplog):
    img = np.full((400, 500), 255, np.uint8)
    cv2.line(img, (100, 100), (300, 200), 0, 4)
    outside = np.ones((400, 500), bool)
    outside[50:350, 50:450] = False
    h, w = img.shape
    P = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    W = P * np.array([1, -1]) + np.array([6_000_000.0, 2_120_000.0])
    t = SheetTransform([GCP(*p, *q, "auto") for p, q in zip(P, W)], smoothing=1.0).fit()

    def boom(rings):
        raise RuntimeError("TopologyException")
    monkeypatch.setattr(warp, "_combine_rings", boom)
    with caplog.at_level("WARNING"):
        g = warp.footprint_polygons(outside, warp.make_rgba(img, outside)[..., 3], t)
    assert g.is_valid and g.area > 0
    assert "falling back" in caplog.text


def test_paper_mode_keeps_map_cuts_border_and_paints_floating_interior_cutout():
    """Paper mode: border components of `outside` are transparent (with paper_rgb so cubic
    resampling never bleeds erased frame bars), while floating interior cutouts (compass roses,
    legends over water) stay opaque and are filled with plain paper."""
    img, outside = _framed_page()
    img[400:420, 400:420] = 200       # light grey paper tone
    img[900:1000, 1000:1100] = 0      # floating legend ink
    outside[900:1000, 1000:1100] = True
    rgba = warp.make_rgba(img, outside, paper=True)
    a, rgb = rgba[..., 3], rgba[..., :3]
    assert a[400:420, 400:420].min() == 255
    assert tuple(rgb[300, 300]) == warp.PAPER_TINT                                # white -> cream
    assert tuple(rgb[410, 410]) == tuple(round(200 * c / 255) for c in warp.PAPER_TINT)
    assert a[600:700, 700:900].min() == 255 and rgb[600:700, 700:900].max() == 0   # ink stays black
    assert a[:120].max() == 0                                                     # border margin/frame cut away
    assert (rgb[:120] == warp.PAPER_TINT).all()                                   # no black bar left for cubic bleed
    assert a[900:1000, 1000:1100].min() == 255                                    # floating interior cutout: paper,
    assert (rgb[900:1000, 1000:1100] == warp.PAPER_TINT).all()                    # not a hole
    # Ink mode cuts BOTH border and floating interior cutouts to alpha 0
    ink_rgba = warp.make_rgba(img, outside, paper=False)
    assert ink_rgba[900:1000, 1000:1100, 3].max() == 0
    assert ink_rgba[600:700, 700:900, 3].min() == 255


def test_paper_mode_leaves_colour_pages_untouched_and_paints_floating_cutouts():
    img = np.full((600, 800, 3), (231, 242, 246), np.uint8)   # BGR paper of a 1948 photo
    img[200:260, 300:360] = (10, 10, 10)                      # floating compass rose ink
    outside = np.ones((600, 800), bool)
    outside[50:550, 50:750] = False
    outside[200:260, 300:360] = True
    rgba = warp.make_rgba(img, outside, paper=True)
    assert tuple(rgba[300, 400, :3]) == (246, 242, 231)
    assert rgba[10, 10, 3] == 0
    assert rgba[230, 330, 3] == 255                           # floating cutout stays opaque ...
    assert tuple(rgba[230, 330, :3]) == (246, 242, 231)       # ... painted with the photo's paper colour
    # All-outside color page does not crash
    empty = warp.make_rgba(img, np.ones((600, 800), bool), paper=True)
    assert empty[..., 3].max() == 0
    # Shape mismatch raises ValueError in both make_rgba and paper_content
    with pytest.raises(ValueError, match="outside mask shape"):
        warp.make_rgba(img, np.zeros((10, 10), bool))
    with pytest.raises(ValueError, match="outside mask shape"):
        warp.paper_content(img, np.zeros((10, 10), bool))


def test_paper_mode_pad_and_remap_preserve_cream_on_bleed_edge(tmp_path):
    """Padded cubic resampling at a kept bleed edge must not ring black (0,0,0) into cream paper."""
    h, w, pad = 64, 64, 4
    img = np.full((h, w), 255, np.uint8)
    png = tmp_path / "blank.png"
    cv2.imwrite(str(png), img)
    P = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]], float)
    W = P * np.array([1.0, -1.0]) + np.array([6_000_000.0, 2_120_000.0])
    t = SheetTransform([GCP(*p, *q, "auto") for p, q in zip(P, W)], smoothing=1.0).fit()
    grid = np.zeros((2, 2, 2), float)
    grid[1] = -0.3  # fractional shift right at the top bleed edge
    corr = Correction(grid=grid, spacing=float(max(h, w) + 2 * pad), origin=np.array([-pad, -pad], float))
    out = warp.warp_sheet(png, t, np.zeros((h, w), bool), tmp_path / "paper.tif",
                          paper=True, correction=corr, pad=pad)
    with rasterio.open(out) as ds:
        rgba = np.moveaxis(ds.read(), 0, 2)
    opaque = rgba[..., 3] > 128
    assert opaque.any()
    # Every opaque pixel (including right on the shifted bleed edge) stays cream PAPER_TINT, never gray/black
    diff = np.abs(rgba[opaque, :3].astype(int) - np.asarray(warp.PAPER_TINT, int))
    assert diff.max() <= 3, f"darkened edge RGB: max diff {diff.max()}"


def test_paper_content_excludes_blank_margin_and_floating_interior_cutout():
    """Paper is opaque over a floating interior cutout, but `paper_content` (what stitch draws
    over other sheets) excludes both blank margins and floating cutouts."""
    img = np.full((1600, 1800), 255, np.uint8)
    for x in range(200, 900, 60):
        img[200:1000, x:x + 4] = 0
    for y in range(200, 1000, 60):
        img[y:y + 4, 200:900] = 0
    img[1300:1500, 1300:1700] = 0                       # floating legend ink
    outside = np.zeros((1600, 1800), bool)
    outside[1250:1550, 1250:1750] = True                # interior cutout (not touching page edge)
    a = warp.make_rgba(img, outside, paper=True)[..., 3]
    assert (a == 255).all()                             # opaque everywhere (no border cutout)
    c = warp.paper_content(img, outside)
    assert c[500, 500] == 255                           # between the drawn lines
    assert c[1400, 1500] == 0                           # the floating cutout is not content
    assert c[1450, 200] == 0                            # blank margin


def push_correction(shape, reach):
    """a correction moving the whole page PUSH_PX px to the right (u = -PUSH_PX everywhere: page px p takes the scan
    at p - PUSH_PX), its nodes reaching `reach` px past the page on every side"""
    h, w = shape
    grid = np.zeros((2, 2, 2))
    grid[0] = -PUSH_PX
    return Correction(grid=grid, spacing=float(max(h, w) - 1 + 2 * reach), origin=np.array([-reach, -reach], float))


def cut_through_the_last_blocks(img, world_to_px):
    """the page cut through the middle of its right-hand column of blocks, so that its last column is ink: (the cut
    page, its last column, the rows where that column's ink has ink above and below it too)"""
    x_last = int(round(world_to_px(np.asarray(_blocks().geometry[14].centroid.coords))[0, 0]))
    page = img[:, :x_last + 1]
    ink = page[:, -2:] < 128
    rows = np.flatnonzero(ink[:-2].all(1) & ink[1:-1].all(1) & ink[2:].all(1)) + 1
    assert len(rows) > 100
    return page, x_last, rows


def alpha_at(tif, world):
    """the warped raster's alpha at each world point (n, 2); 0 off the raster"""
    with rasterio.open(tif) as ds:
        r, c = rasterio.transform.rowcol(ds.transform, world[:, 0], world[:, 1])
        r, c = np.asarray(r), np.asarray(c)
        inside = (r >= 0) & (r < ds.height) & (c >= 0) & (c < ds.width)
        a = np.zeros(len(r), np.uint8)
        a[inside] = ds.read(4)[r[inside], c[inside]]
    return a


def test_a_pad_keeps_paper_the_correction_pushes_past_the_page_edge(warped, tmp_path):
    sheet, t, out = warped
    page, x_last, rows = cut_through_the_last_blocks(cv2.imread(str(out.parent / "page.png"), cv2.IMREAD_UNCHANGED),
                                                     sheet.world_to_px)
    png = tmp_path / "cut.png"
    cv2.imwrite(str(png), page)
    pushed = t.to_world(np.c_[np.full(len(rows), x_last + PUSH_PX), rows])           # where the push puts them
    pad = math.ceil(PUSH_PX)
    correction = push_correction(page.shape, pad)
    outside = _outside_with_corner(page.shape)

    def warped_alpha(p):
        return alpha_at(warp.warp_sheet(png, t, outside, tmp_path / f"pad{p}.tif",
                                        resample=apply._resampled_by(correction, cv2.INTER_LINEAR, p), pad=p), pushed)

    kept = warped_alpha(pad)
    assert (kept > 0).all() and np.median(kept) == 255   # the last ink column, pushed past the page edge, is kept
    assert (warped_alpha(0) == 0).all()                  # with no pad it is lost


@pytest.mark.parametrize("pad", [0, math.ceil(PUSH_PX)])
def test_with_a_pad_the_dense_grid_runs_from_minus_pad_to_the_last_px_plus_pad(warped, pad):
    sheet, t, out = warped
    h, w = sheet.img.shape
    grid = t.dense_grid((h, w), warp.GRID_STEP, pad)
    xs, ys = sorted({g.px for g in grid}), sorted({g.py for g in grid})
    assert xs[0] == ys[0] == -pad and xs[-1] == w - 1 + pad and ys[-1] == h - 1 + pad
    assert set(np.diff(xs[:-1])) == set(np.diff(ys[:-1])) == {warp.GRID_STEP}
    P = np.array([[g.px, g.py] for g in grid])
    assert np.array_equal(np.array([[g.wx, g.wy] for g in grid]), t.to_world(P))
