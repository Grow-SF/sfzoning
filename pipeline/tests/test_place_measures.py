"""The placement measures (sfzmaps.place.measures): M2's bend, the fixed side set, the tile bootstrap and M1's
window shift, each on a synthetic case with a known answer."""
import json

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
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


class Bowed(Affine):
    """4 ft/px, x east and y north, with a bow of `sagitta` ft (north) along page row 0 from x = 0 to `length_px`:
    zero at both ends, `sagitta` in the middle."""

    def __init__(self, sagitta, length_px):
        super().__init__([[4.0, 0.0], [0.0, -4.0]], [0.0, 0.0])
        self.sagitta, self.length_px = sagitta, length_px

    def to_world(self, px):
        w = super().to_world(px)
        u = np.asarray(px, float)[:, 0] / self.length_px
        return w + np.c_[np.zeros(len(w)), 4 * self.sagitta * u * (1 - u)]


def line(p0, p1):
    return measures.PrintLine(p0=np.asarray(p0, float), p1=np.asarray(p1, float))


def test_bend_of_straight_line_is_zero():
    p = Affine([[3.7, 0.8], [-0.5, -4.1]], [6_000_000.0, 2_100_000.0])
    b = measures.bend_ft([line((10, 20), (400, 300)), line((0, 0), (0, 250))], p)
    assert b.shape == (2,)
    assert (b < 1e-6).all()


def test_bend_of_bowed_line():
    # bend is the largest deviation from the mapped points' own best-fit line (the 11-18 definition), not from the
    # chord: a parabolic bow of sagitta s sits 2s/3 off that line at its ends and s/3 at its middle
    p = Bowed(sagitta=3.0, length_px=250.0)          # 250 px at 4 ft/px: a 1000 ft line
    b = measures.bend_ft([line((0, 0), (250, 0))], p)
    assert abs(b[0] - 2.0) < 0.05


def _two_blocks():
    """two 200 ft square blocks, one at world x 100-300, one at x 600-800 (y 100-300)"""
    return gpd.GeoDataFrame({"block_num": ["0001", "0002"]},
                            geometry=[shapely.box(100, 100, 300, 300), shapely.box(600, 100, 800, 300)],
                            crs=config.WORK_CRS)


def test_fixed_sides_same_for_both(monkeypatch):
    keep = np.zeros((500, 1000), bool)
    keep[:, :900] = True                              # kept paper (the frame cut): page columns 0-899
    monkeypatch.setattr(measures, "frame_cut", lambda series, sheet: keep)
    monkeypatch.setattr(measures, "series_lots", lambda series: _two_blocks())
    a = Affine(np.eye(2), [0.0, 0.0])                # both blocks on kept paper
    b = Affine(np.eye(2), [-150.0, 0.0])             # world x 800 lands on page x 950: on the cut
    ab = measures.fixed_sides("s", "sheet", [a, b])
    ba = measures.fixed_sides("s", "sheet", [b, a])
    for k in ("pts", "sid", "ta", "tb"):
        np.testing.assert_array_equal(getattr(ab, k), getattr(ba, k))
    only_a = measures.fixed_sides("s", "sheet", [a])
    assert np.isclose(only_a.pts[:, 0], 800).any()           # block 0002's east side, on the map under a alone
    assert not np.isclose(ab.pts[:, 0], 800).any()           # dropped when b is compared too
    assert np.isclose(ab.pts[:, 0], 600).any() and np.isclose(ab.pts[:, 0], 100).any()


def test_tile_interval_covers():
    rng = np.random.default_rng(0)
    g = np.arange(20) * 10.0
    xy = np.array([(x, y) for y in g for x in g])     # 400 points, 10 ft apart
    v = rng.normal(size=400)
    lo, hi = measures.tile_interval(v, xy, tile_ft=10.0)
    assert lo < 0 < hi
    # values shared within 50 ft tiles (25 points each): resampling whole tiles widens the interval, resampling
    # single points does not see the shared part
    tile = (xy[:, 0] // 50) * 4 + xy[:, 1] // 50
    shared = v + rng.normal(size=16)[tile.astype(int)]
    lo1, hi1 = measures.tile_interval(shared, xy, tile_ft=10.0)
    lo25, hi25 = measures.tile_interval(shared, xy, tile_ft=50.0)
    assert hi25 - lo25 > hi1 - lo1


def _ink_page(rng, size=900):
    """a white page with a printed frame and random straight strokes in every direction inside it"""
    page = np.full((size, size), 255, np.uint8)
    cv2.rectangle(page, (20, 20), (size - 21, size - 21), 0, 6)
    for _ in range(90):
        x0, y0, x1, y1 = rng.uniform(40, size - 40, 4)
        cv2.line(page, (int(x0), int(y0)), (int(x1), int(y1)), 0, 2)
    return page


def _write_page(name, page, series="s", cut=None, erased=None):
    """a sheet folder under config.WORK_DIR with its page.png and page.json (no mask boxes), and its frame cut under
    config.DATA_DIR/frame: `cut` (True = deleted; none by default) and the erased page (the page by default)"""
    folder = config.WORK_DIR / series / name
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "page.png"), page)
    (folder / "page.json").write_text(json.dumps({"kind": "map", "mask_boxes": []}))
    frame = config.DATA_DIR / "frame" / series / name
    frame.mkdir(parents=True)
    cut = np.zeros(page.shape, bool) if cut is None else cut
    cv2.imwrite(str(frame / "outside.png"), cut.astype(np.uint8) * 255)
    cv2.imwrite(str(frame / "erased.png"), page if erased is None else erased)


def _shifted(a, dx, dy):
    """the same print moved dx px right and dy px down the page"""
    b = np.full_like(a, 255)
    b[dy:, dx:] = a[:a.shape[0] - dy, :a.shape[1] - dx]
    return b


NORTH_UP_4FT = Affine([[4.0, 0.0], [0.0, -4.0]], [6_000_000.0, 2_100_000.0])   # page x east, page y south


def _tmp_data(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


def _streets_and_lots(monkeypatch, lots, placed, page_lines=()):
    """today's street centre lines (page px ends, placed by `placed`) and lots for the score's cuts, and no reads"""
    rows = [{"cnn": str(i + 1), "street": "S", "streetname": "S ST", "st_type": "ST", "f_node_cnn": None,
             "t_node_cnn": None, "active": True, "geometry": shapely.LineString(placed.to_world(np.array(ln, float)))}
            for i, ln in enumerate(page_lines)]
    streets = gpd.GeoDataFrame(rows, geometry="geometry", crs=config.WORK_CRS) if rows else gpd.GeoDataFrame(
        {"cnn": ["0"], "street": ["FAR"], "streetname": ["FAR ST"], "st_type": ["ST"], "f_node_cnn": [None],
         "t_node_cnn": [None], "active": [True]},
        geometry=[shapely.LineString([(0, 0), (1, 1)])], crs=config.WORK_CRS)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    monkeypatch.setattr(inputs, "_year_lots", lambda series: lots)
    monkeypatch.setattr(measures, "sheet_reads", lambda series, sheet: [])


def test_overlap_shift_recovers(monkeypatch, tmp_path):
    _tmp_data(monkeypatch, tmp_path)
    a = _ink_page(np.random.default_rng(3))
    _write_page("a", a)
    _write_page("b", _shifted(a, 5, 0))               # the same print, 5 px further east on the page
    df = measures.overlap_windows(("s", "a", NORTH_UP_4FT), ("s", "b", NORTH_UP_4FT))
    ok = df[df["measurable"]]
    assert len(ok) >= 10
    assert abs(float(np.median(ok["shift_ft"])) - 5 * 4.0) < 0.5 * 4.0


def test_overlap_shift_sign_east_and_south(monkeypatch, tmp_path):
    """dx_ft, dy_ft: where b's ink lies against a's, in world ft, x east and y north (the 11-18 convention)."""
    _tmp_data(monkeypatch, tmp_path)
    a = _ink_page(np.random.default_rng(3))
    _write_page("a", a)
    _write_page("b", _shifted(a, 5, 3))               # b's print 5 px east and 3 px south of a's
    df = measures.overlap_windows(("s", "a", NORTH_UP_4FT), ("s", "b", NORTH_UP_4FT))
    ok = df[df["measurable"]]
    assert len(ok) >= 10
    assert abs(float(np.median(ok["dx_ft"])) - 5 * 4.0) < 0.5 * 4.0       # east: positive
    assert abs(float(np.median(ok["dy_ft"])) + 3 * 4.0) < 0.5 * 4.0       # south: negative


# ---- M2's detector: 2 ft/px, so a line needs 250 px (500 ft) and may skip 65 px (130 ft) ----------------------------

def _blank(h=700, w=900):
    return np.full((h, w), 255, np.uint8)


def test_detect_lines_keeps_a_straight_stroke_across_crossings():
    page = _blank()
    cv2.line(page, (100, 300), (800, 300), 0, 2)      # 700 px: 1,400 ft
    for cx in (300, 450, 600):                        # three short strokes crossing it at 35 degrees
        dx, dy = 60 * np.cos(np.radians(35)), 60 * np.sin(np.radians(35))
        cv2.line(page, (int(cx - dx), int(300 - dy)), (int(cx + dx), int(300 + dy)), 0, 2)
    reasons = {}
    lines = measures.detect_lines(page, 2.0, reasons)
    assert len(lines) == 1, reasons
    ln = lines[0]
    # the whole stroke, not cut at the crossings (gaps up to 130 ft carry across)
    assert abs(ln.p0[0] - 100) <= 2 and abs(ln.p1[0] - 800) <= 2
    assert abs(ln.p0[1] - ln.p1[1]) < 0.1
    assert min(ln.stats["angle_deg"], 180 - ln.stats["angle_deg"]) < 0.1
    # the crossings' centres are dropped (a crossing stroke's centre moves faster than STEADY_PX_PER_PX): no stroke
    # centre left off the line, before any smoothing.  With them kept, the largest residual is about 1 px.
    assert ln.stats["scan_res_max_px"] < 0.5


def test_detect_lines_residual_gate_rejects_a_wavy_stroke():
    page = _blank()
    x = np.arange(100, 801)
    y = 300 + 1.3 * np.sin(2 * np.pi * (x - 100) / 80)      # within the 1.5 px band, but more than 1 px off
    cv2.polylines(page, [np.round(np.c_[x, y] * 16).astype(np.int32)], False, 0, 2, cv2.LINE_8, shift=4)
    reasons = {}
    assert measures.detect_lines(page, 2.0, reasons) == []
    assert reasons.get("residual_ge_1px", 0) >= 1


def test_detect_lines_coverage_gate_rejects_sparse_dashes():
    page = _blank()
    for x0 in range(100, 800, 15):
        page[299:301, x0:x0 + 5] = 0                  # one third inked
    reasons = {}
    assert measures.detect_lines(page, 2.0, reasons) == []
    assert reasons.get("coverage", 0) >= 1


def test_detect_lines_drops_short_and_bowed_strokes():
    page = _blank()
    cv2.line(page, (100, 150), (300, 150), 0, 2)      # 200 px: 400 ft, under 500
    x = np.arange(100, 801)
    u = (x - 100) / 700
    cv2.polylines(page, [np.round(np.c_[x, 450 + 4 * 6.0 * u * (1 - u)]).astype(np.int32)], False, 0, 2)
    assert measures.detect_lines(page, 2.0) == []


class _Scale:
    def __init__(self, ft_per_px):
        self.ftpx = ft_per_px

    def ft_per_px(self, shape):
        return self.ftpx


def test_straight_lines_keeps_only_lines_well_inside_the_kept_paper(monkeypatch, tmp_path):
    _tmp_data(monkeypatch, tmp_path)
    page = _blank()
    cv2.line(page, (150, 350), (750, 350), 0, 2)      # well inside the kept paper
    cv2.line(page, (150, 120), (750, 120), 0, 2)      # kept, 20 px (40 ft) from the cut's edge: a border rule
    cv2.line(page, (150, 600), (750, 690), 0, 2)      # runs onto the cut
    keep = np.zeros(page.shape, bool)
    keep[100:650, 100:800] = True
    _write_page("sheet", page, cut=~keep)
    monkeypatch.setattr(measures, "today", lambda series, sheet: _Scale(2.0))
    assert len(measures.detect_lines(page, 2.0)) == 3
    lines = measures.straight_lines("s", "sheet")
    assert len(lines) == 1
    assert abs(lines[0].p0[1] - 350) < 1


def test_measures_read_the_erased_page(monkeypatch, tmp_path):
    """the measures read the frame cut's erased page, not page.png: a frame rule the cut erased (paper on the erased
    page) is no line, though page.png still prints it"""
    _tmp_data(monkeypatch, tmp_path)
    page = _blank()
    cv2.line(page, (150, 350), (750, 350), 0, 2)      # a street line, on both pages
    cv2.line(page, (150, 500), (750, 500), 0, 2)      # a frame rule, well inside the kept paper on page.png
    erased = page.copy()
    erased[495:506, :] = 255                          # erased by the frame cut: paper
    _write_page("sheet", page, erased=erased)
    monkeypatch.setattr(measures, "today", lambda series, sheet: _Scale(2.0))
    assert len(measures.detect_lines(page, 2.0)) == 2
    lines = measures.straight_lines("s", "sheet")
    assert len(lines) == 1
    assert abs(lines[0].p0[1] - 350) < 1
    monkeypatch.setattr(measures, "erased_page", lambda series, sheet: page)
    assert len(measures.straight_lines("s", "sheet")) == 2      # the same call on page.png sees the rule


# ---- fit to print and the baseline file: one 600 ft block printed as its outline, 2 ft/px ----------------------------

PLACED = Affine([[2.0, 0.0], [0.0, -2.0]], [6_000_000.0, 2_101_000.0])          # world = (6e6 + 2x, 2101000 - 2y)


def _one_block_sheet(monkeypatch, tmp_path):
    _tmp_data(monkeypatch, tmp_path)
    page = _blank(700, 700)
    cv2.rectangle(page, (200, 200), (500, 500), 0, 2)
    _write_page("sheet", page)
    sw, ne = PLACED.to_world(np.array([[200.5, 500.5], [500.5, 200.5]]))      # the outline's page corners
    block = shapely.box(*sw, *ne)
    lots = gpd.GeoDataFrame({"block_num": ["0001"]}, geometry=[block], crs=config.WORK_CRS)
    monkeypatch.setattr(measures, "series_lots", lambda series: lots)
    monkeypatch.setattr(measures, "today", lambda series, sheet: PLACED)
    _streets_and_lots(monkeypatch, lots, PLACED, [[(520.5, 150), (520.5, 550)]])   # a street east of the block


def test_fit_to_print_on_and_off_the_print(monkeypatch, tmp_path):
    _one_block_sheet(monkeypatch, tmp_path)
    off5 = Affine(PLACED.A, PLACED.t + [10.0, -10.0])  # every point 5 px right and 5 px down the page
    sides = measures.fixed_sides("s", "sheet", [PLACED, off5])
    assert len(sides.pts) > 1000
    on = measures.fit_to_print("s", "sheet", PLACED, sides)
    off = measures.fit_to_print("s", "sheet", off5, sides)
    assert (on <= 1).mean() > 0.95
    assert (off <= 2).mean() < 0.1 and (off <= 7).mean() > 0.95
    gone = Affine(PLACED.A, PLACED.t + [10_000.0, 0.0])  # 5,000 px left of the page
    assert np.isinf(measures.fit_to_print("s", "sheet", gone, sides)).all()


def _strict(text):
    def no_constant(c):
        raise ValueError(f"not JSON: {c}")
    return json.loads(text, parse_constant=no_constant)


def test_write_baseline_file(monkeypatch, tmp_path):
    _one_block_sheet(monkeypatch, tmp_path)
    path, out = measures.write_baseline("s", "sheet")
    assert path == tmp_path / "data" / "place" / "baseline" / "s" / "sheet.json"
    assert _strict(path.read_text()) == out
    assert (out["series"], out["sheet"], out["placement"]) == ("s", "sheet", "today")
    assert out["ft_per_px"] == 2.0 and out["tile_ft"] == measures.TILE_FT
    fit = out["fit_to_print"]
    assert fit["sides"] == 4 and fit["points"] > 1000 and fit["median_px"] == 0.0
    assert set(fit["within"]) == {str(k) for k in measures.FIT_WITHIN_PX}
    for k, w in fit["within"].items():
        lo, hi = w["interval"]
        assert w["share"] > 0.95 and lo <= w["share"] <= hi
    m2 = out["m2"]
    assert m2["lines"] == 4 and abs(m2["len_ft_median"] - 600) < 10
    assert m2["bend_ft"]["median"] < 0.01 and m2["bend_ft"]["p90"] < 0.01
    # the score: the block's east side faces a street with no block across it and no other street of its class to
    # take a width from (ruling P8): not observed (no width)
    b = out["boundaries"]
    assert b["states"] == {"measured": 0, "not printed": 0, "not observed": 0, "not observed (no width)": 1}
    assert b["rules"] == {"pairs": 0, "pairs, far face from the segment": 0, "nearest outward": 1}
    assert out["reads_in_blocks"] == {"reads": 0, "inside": 0, "share": None}
    assert measures.stations_path("s", "sheet").exists()
    st = pd.read_parquet(measures.stations_path("s", "sheet"))
    # its printed edge is still read: cv2's 2 px outline is 3 px centred on px 500, the block's face at 500.5: half
    # a px, 1 ft, within a quarter px
    assert abs(st["offset_ft"].abs().median() - 1.0) <= 0.5
    assert measures.look_path("s", "sheet").exists()


def test_measure_sheet_with_no_side_on_the_map(monkeypatch, tmp_path):
    _one_block_sheet(monkeypatch, tmp_path)
    away = Affine(PLACED.A, PLACED.t + [10_000.0, 0.0])
    out = measures.measure_sheet("s", "sheet", away, "away")
    _strict(json.dumps(out))
    fit = out["fit_to_print"]
    assert fit["points"] == 0 and fit["sides"] == 0 and fit["median_px"] is None
    assert all(w == {"share": None, "interval": [None, None]} for w in fit["within"].values())
    assert out["m2"]["lines"] == 4                 # found on the scan alone, whatever the placement


# ---- print to lines: the ink side of fit to print (ruling P4) --------------------------------------------------------

def _one_line_sheet(monkeypatch, tmp_path, extra_blocks=(), far_line=False):
    """a page with one printed thin line (page row 350, columns 100-600), a heavy one far off, and today's block whose
    south side runs along the thin line, wider than the print; `extra_blocks` (page boxes x0, y0, x1, y1) are more of
    today's blocks; `far_line` adds a thin printed line at row 500 that is none of today's lines"""
    _tmp_data(monkeypatch, tmp_path)
    page = _blank(700, 700)
    cv2.line(page, (100, 350), (600, 350), 0, 2)
    cv2.line(page, (100, 40), (600, 40), 0, 9)       # heavy ink (as a district line): the stroke widths' other group
    if far_line:
        cv2.line(page, (100, 500), (600, 500), 0, 2)
    _write_page("sheet", page)

    def block(x0, y0, x1, y1):
        sw, ne = PLACED.to_world(np.array([[x0, y1], [x1, y0]], float))
        return shapely.box(*sw, *ne)

    boxes = [(50.0, 100.0, 650.0, 350.0), *extra_blocks]
    lots = gpd.GeoDataFrame({"block_num": [f"{i:04d}" for i in range(len(boxes))]},
                            geometry=[block(*b) for b in boxes], crs=config.WORK_CRS)
    monkeypatch.setattr(measures, "series_lots", lambda series: lots)
    monkeypatch.setattr(measures, "today", lambda series, sheet: PLACED)
    _streets_and_lots(monkeypatch, lots, PLACED)


def test_print_to_lines_on_the_line(monkeypatch, tmp_path):
    _one_line_sheet(monkeypatch, tmp_path)
    d, xy = measures.print_to_lines("s", "sheet", PLACED)
    assert len(d) > 400 and xy.shape == (len(d), 2)
    assert (d <= 1).mean() == 1.0


def test_print_to_lines_five_px_off(monkeypatch, tmp_path):
    _one_line_sheet(monkeypatch, tmp_path)
    off5 = Affine(PLACED.A, PLACED.t + [0.0, -10.0])           # every face 5 px down the page
    d, _ = measures.print_to_lines("s", "sheet", off5)
    assert len(d) > 400 and (d <= 2).mean() == 0.0


def test_print_to_lines_ignores_lines_on_blank_paper(monkeypatch, tmp_path):
    """the invariant is the within-k shares: a line of today's that no thin ink lies within 2 px of leaves them as
    they were, though it is nearer to some far ink (the row-500 line, 150 px from its nearest line before, 5 px
    after) and so changes that ink's distance; the line side (fit to print) falls"""
    _one_line_sheet(monkeypatch, tmp_path, far_line=True)
    d0, _ = measures.print_to_lines("s", "sheet", PLACED)
    f0 = measures.fit_to_print("s", "sheet", PLACED, measures.fixed_sides("s", "sheet", [PLACED]))
    _one_line_sheet(monkeypatch, tmp_path / "more", extra_blocks=[(100.0, 505.0, 400.0, 650.0)], far_line=True)
    d1, _ = measures.print_to_lines("s", "sheet", PLACED)
    f1 = measures.fit_to_print("s", "sheet", PLACED, measures.fixed_sides("s", "sheet", [PLACED]))
    assert len(d0) == len(d1)
    assert (d1 < d0 - 100).sum() > 100                      # the far ink is now 5 px from a line
    for k in measures.PRINT_WITHIN_PX:
        assert (d1 <= k).mean() == (d0 <= k).mean()
    assert len(f1) > len(f0) and (f1 <= 1).mean() < (f0 <= 1).mean()


def test_measure_sheet_reports_print_to_lines(monkeypatch, tmp_path):
    _one_line_sheet(monkeypatch, tmp_path)
    out = measures.measure_sheet("s", "sheet", PLACED, "today")
    pl = out["print_to_lines"]
    assert pl["ink_centres"] > 400 and pl["share_at_cap"] == 0.0 and "median_px" not in pl
    assert set(pl["within"]) == {"1", "2"}
    for w in pl["within"].values():
        lo, hi = w["interval"]
        assert w["share"] == 1.0 and lo <= 1.0 <= hi
