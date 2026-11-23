"""M0 (sfzmaps.place.m0): the measurements the placement model and its synthetic cases draw on, and the settings
derived from them (sfzmaps.place.settings)."""
import json

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from sfzmaps import config
from sfzmaps.place import inputs, m0, measures, settings
from sfzmaps.transform import GCP, Correction, SheetTransform

KEYS = ("line_spread_px", "ink_jitter_sd_px", "ink_noise_corr_len_ft", "ink_noise_corr_len_straight_ft",
        "line_width_px", "correction_spectrum", "anchor_miss",
        "unprinted_share", "start_error", "reads_per_sheet", "grid_spacing_ft", "blank_beyond_map_ft",
        "district_lines_along_streets_ft", "names_in_corridor_share", "stretch_spread", "direction_spread")


# ---- the correlation length (Geyer's initial positive sequence) ---------------------------------------------------

def test_noise_corr_len_of_white_noise():
    rng = np.random.default_rng(0)
    runs = [rng.normal(size=500) for _ in range(200)]
    tau = m0.noise_corr_len(runs)
    assert abs(tau - 1.0) <= 1.0                     # within one sample spacing of independent samples


def test_noise_corr_len_of_white_noise_with_gaps():
    """samples dropped along a line (crossings) leave gaps; lags are counted by position, not by index"""
    rng = np.random.default_rng(1)
    runs = []
    for _ in range(200):
        pos = np.sort(rng.choice(800, 500, replace=False)).astype(float)
        runs.append((pos, rng.normal(size=500)))
    assert abs(m0.noise_corr_len(runs) - 1.0) <= 1.0


def test_noise_corr_len_of_ar1():
    rng = np.random.default_rng(2)
    rho = 0.8
    runs = []
    for _ in range(200):
        e = rng.normal(size=2000)
        x = np.empty_like(e)
        x[0] = e[0] / np.sqrt(1 - rho ** 2)
        for i in range(1, len(e)):
            x[i] = rho * x[i - 1] + e[i]
        runs.append(x)
    tau = m0.noise_corr_len(runs)
    assert abs(tau - (1 + rho) / (1 - rho)) <= 0.15 * 9.0


# ---- m0 on a two-sheet fixture --------------------------------------------------------------------------------------

FT_PER_PX = 2.0
X0, Y0 = 6_000_000.0, 2_101_000.0                    # world = (X0 + 2 x, Y0 - 2 y): page x east, page y south
PAGE = 1000                                          # px: 2,000 ft square
AVES = ["19TH", "20TH", "21ST", "22ND", "23RD", "24TH", "25TH"]   # north-south, 300 ft apart
STS = ["IRVING", "JUDAH", "KIRKHAM", "LAWTON"]                    # east-west, 600 ft apart
STREET_FT = 60.0


def _world(px):
    px = np.asarray(px, float)
    return np.c_[X0 + FT_PER_PX * px[:, 0], Y0 - FT_PER_PX * px[:, 1]]


def _grid():
    """the avenues' and streets' centre lines (world ft) and the blocks between them"""
    ax = [X0 + 200 + 300 * i for i in range(len(AVES))]
    sy = [Y0 - 200 - 600 * j for j in range(len(STS))]
    streets, blocks = [], []
    lo_y, hi_y, lo_x, hi_x = sy[-1] - 100, sy[0] + 100, ax[0] - 100, ax[-1] + 100
    for i, (name, x) in enumerate(zip(AVES, ax)):
        streets.append({"cnn": f"a{i}", "street": name, "streetname": f"{name} AVE", "st_type": "AVE",
                        "f_node_cnn": None, "t_node_cnn": None, "active": True,
                        "geometry": shapely.LineString([(x, lo_y), (x, hi_y)])})
    for j, (name, y) in enumerate(zip(STS, sy)):
        streets.append({"cnn": f"s{j}", "street": name, "streetname": f"{name} ST", "st_type": "ST",
                        "f_node_cnn": None, "t_node_cnn": None, "active": True,
                        "geometry": shapely.LineString([(lo_x, y), (hi_x, y)])})
    h = STREET_FT / 2
    n = 0
    for i in range(len(ax) - 1):
        for j in range(len(sy) - 1):
            n += 1
            blocks.append({"block_num": f"{n:04d}", "blklot": f"{n:04d}001",
                           "geometry": shapely.box(ax[i] + h, sy[j + 1] + h, ax[i + 1] - h, sy[j] - h)})
    return (gpd.GeoDataFrame(streets, crs=config.WORK_CRS), gpd.GeoDataFrame(blocks, crs=config.WORK_CRS))


def _page(blocks):
    page = np.full((PAGE, PAGE), 255, np.uint8)
    for g in blocks.geometry:
        x0, y0, x1, y1 = g.bounds
        a = np.round([(x0 - X0) / FT_PER_PX, (Y0 - y1) / FT_PER_PX]).astype(int)
        b = np.round([(x1 - X0) / FT_PER_PX, (Y0 - y0) / FT_PER_PX]).astype(int)
        cv2.rectangle(page, tuple(a.tolist()), tuple(b.tolist()), 0, 2)
    cv2.line(page, (120, 115), (880, 115), 0, 6)     # a heavy line along the northern blocks' sides
    ink = page < 128
    edge = cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) ^ ink
    page[edge & (np.random.default_rng(9).random(page.shape) < 0.3)] = 0     # ragged stroke edges: ink noise
    return page


def _gcps(dx_ft=0.0):
    P = np.array([[x, y] for x in np.linspace(0, PAGE, 4) for y in np.linspace(0, PAGE, 4)])
    W = _world(P) + [dx_ft, 0.0]
    return [GCP(float(p[0]), float(p[1]), float(w[0]), float(w[1]), "auto") for p, w in zip(P, W)]


def _sheet(name, blocks, streets, rng):
    work = config.WORK_DIR / "s" / name
    warp = config.DATA_DIR / "warp" / "s" / name
    frame = config.DATA_DIR / "frame" / "s" / name
    for f in (work, warp, frame):
        f.mkdir(parents=True)
    page = _page(blocks)
    cv2.imwrite(str(work / "page.png"), page)
    cv2.imwrite(str(frame / "erased.png"), page)                       # the frame cut: nothing cut
    cv2.imwrite(str(frame / "outside.png"), np.zeros(page.shape, np.uint8))
    (work / "page.json").write_text(json.dumps({"kind": "map", "mask_boxes": []}))
    to_page = {"x": lambda x: (x - X0) / FT_PER_PX, "y": lambda y: (Y0 - y) / FT_PER_PX}
    labels = []
    for num, g in zip(blocks["block_num"], blocks.geometry):
        c = g.centroid
        labels.append({"kind": "block_number", "text": num, "x": int(round(to_page["x"](c.x) + rng.normal(0, 3))),
                       "y": int(round(to_page["y"](c.y) + rng.normal(0, 3))), "confidence": 0.9})
    for name_, g in zip(streets["streetname"], streets.geometry):
        c = g.interpolate(0.37, normalized=True)
        labels.append({"kind": "street_name", "text": name_, "x": int(round(to_page["x"](c.x) + rng.normal(0, 3))),
                       "y": int(round(to_page["y"](c.y) + rng.normal(0, 3))), "confidence": 0.9})
    labels.append({"kind": "street_name", "text": "ZZQ ST", "x": 500, "y": 500, "confidence": 0.5})
    labels.append({"kind": "place_name", "text": "A PARK", "x": 400, "y": 400, "confidence": 0.5})
    (work / "labels.json").write_text(json.dumps({"labels": labels}))
    (work / "rough.json").write_text(json.dumps(
        {"transform": SheetTransform(_gcps(dx_ft=12.0), 1000.0).to_json()}))
    n = PAGE // 50 + 1
    Correction(grid=np.stack([cv2.GaussianBlur(rng.normal(0, 3, (n, n)), (0, 0), 2.0) for _ in range(2)]),
               spacing=50.0, origin=np.zeros(2)).save(warp / "correction.npz")
    t = SheetTransform(_gcps(), 0.1, Correction.load(warp / "correction.npz"))
    (warp / "transform.json").write_text(json.dumps(t.to_json()))


@pytest.fixture
def two_sheets(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    streets, blocks = _grid()
    monkeypatch.setattr(inputs, "_year_lots", lambda series: blocks)
    monkeypatch.setattr(measures, "series_lots", lambda series: blocks)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    rng = np.random.default_rng(5)
    for name in ("a", "b"):
        _sheet(name, blocks, streets, rng)
    return tmp_path


def _strict(text):
    def no_constant(c):
        raise ValueError(f"not JSON: {c}")
    return json.loads(text, parse_constant=no_constant)


def test_every_m0_key_has_source(two_sheets):
    out = m0.m0("s")
    for k in KEYS:
        assert k in out, k
        assert set(out[k]) >= {"value", "source"}, k
        assert isinstance(out[k]["source"], str) and out[k]["source"].strip(), k
    path = config.DATA_DIR / "place" / "m0" / "s.json"
    assert _strict(path.read_text()) == out
    assert (config.DATA_DIR / "place" / "m0" / "s" / "report.md").exists()
    # the fixture's numbers come through: a 300 ft avenue and 600 ft block spacing, both sheets' reads all matched
    # but one street read, the rough fit 12 ft east of today's
    g = out["grid_spacing_ft"]["value"]
    assert abs(g["avenue"]["median"] - 300) < 1 and abs(g["block"]["median"] - 600) < 1
    reads = out["reads_per_sheet"]["value"]
    assert set(reads) == {"a", "b"}
    # Lawton's read lies on page row 1000 +- 3, so it may be off the page: not observed, in no count
    r = reads["a"]["street_name"]
    assert r["count"] - r["matched"] == 1                                       # ZZQ ST
    assert r["count"] + reads["a"]["not_observed"] == len(AVES) + len(STS) + 1
    assert reads["a"]["block_number"]["count"] == reads["a"]["block_number"]["matched"] > 0
    start = out["start_error"]["value"]["a"]
    assert abs(start["affine"]["shift_ft"][0] + 12) < 0.5 and abs(start["affine"]["shift_ft"][1]) < 0.5
    assert 0 < start["rest_ft"]["p90"] < 20             # the rest: today's correction (the rough fit has none)
    assert out["ink_jitter_sd_px"]["value"] > 0 and out["ink_noise_corr_len_ft"]["value"] > 0
    # the printed outlines sit on today's block sides, moved only by today's small correction
    assert 0 < out["line_spread_px"]["value"] < 3


def test_settings_from_m0(two_sheets):
    out = m0.m0("s")
    s = settings.for_series("s")
    assert s.SIGMA_LINE_PX == out["line_spread_px"]["value"]
    assert s.FACE_STEP_PX == s.SIGMA_LINE_PX
    assert s.face_step_ft(5.0) == pytest.approx(5.0 * s.SIGMA_LINE_PX)          # each sheet at its own scale
    # phase B laid the face points at each sheet's own ft/px
    for sheet, step in out["unprinted_share"]["face_step_ft"].items():
        assert step == pytest.approx(s.SIGMA_LINE_PX * out["sheets"]["ft_per_px"][sheet], rel=1e-4)
    assert set(m0.KEYS) <= set(out)
    # the new settings come from the same file
    assert s.STRETCH_SPREAD == out["stretch_spread"]["value"] and s.STRETCH_SPREAD > 0
    assert s.DIRECTION_KAPPA == out["direction_spread"]["value"]["kappa"] and s.DIRECTION_KAPPA > 0
    cs = out["correction_spectrum"]["value"]
    assert (s.FIELD_AMP_PX, s.FIELD_LENGTH_PX, s.FIELD_NU) == (cs["amp_px"], cs["length_px"], cs["nu"])
    rs = out["anchor_miss"]["value"]["read_spreads"]
    assert s.READ_SPREADS == {k: {"spread_ft": rs[k]["spread_ft"], "misread": rs[k]["misread"]}
                              for k in ("block", "street")}
    assert s.INK_NOISE_CORR_FT == out["ink_noise_corr_len_ft"]["value"]


# ---- the frame cut: a cut area is not observed ----------------------------------------------------------------------

def test_cut_area_is_not_observed(two_sheets):
    """21st Ave runs down page column 400 of sheet a; with a band of the page round it cut, none of its face points is
    in the fixed side set or in M0's face points, and the avenue's segment is not counted printed or unprinted"""
    today = measures.today("s", "a")
    band = np.zeros((PAGE, PAGE), bool)
    band[:, 370:431] = True

    def on_band(px):
        q = np.round(px).astype(int)
        return band[np.clip(q[:, 1], 0, PAGE - 1), np.clip(q[:, 0], 0, PAGE - 1)]

    before = measures.fixed_sides("s", "a", [today])
    b0 = m0.phase_b("s", "a", 1.0)
    assert on_band(today.to_page(before.pts)).sum() > 100 and on_band(today.to_page(b0["pts"])).sum() > 100
    seg_21st = list(b0["seg_id"]).index("a2")
    assert (b0["face_seg"] == seg_21st).sum() > 100

    cv2.imwrite(str(config.DATA_DIR / "frame" / "s" / "a" / "outside.png"), band.astype(np.uint8) * 255)
    after = measures.fixed_sides("s", "a", [today])
    assert not on_band(today.to_page(after.pts)).any()
    assert len(after.pts) < len(before.pts)
    b = m0.phase_b("s", "a", 1.0)
    assert not on_band(today.to_page(b["pts"])).any()
    _, segs, _ = m0._pool_unprinted([b], 1.0, {"a": 0.1}, 1.0)
    assert "a2" not in set(segs["seg_id"])
    assert segs["points"].sum() == np.isfinite(b["d_thin"]).sum()


# ---- today's correction: its stretch and shear ----------------------------------------------------------------------

def _grid_nodes(n, spacing, origin):
    cols, rows = np.meshgrid(np.arange(n), np.arange(n))
    return origin[0] + cols * spacing, origin[1] + rows * spacing


def test_stretch_spread_of_affine_is_zero():
    """a correction that is one affine stretches and shears the same everywhere: no spread about its median"""
    origin = np.array([10.0, 20.0])
    x, y = _grid_nodes(23, 50.0, origin)
    affine = Correction(grid=np.stack([0.5 + 0.003 * x - 0.002 * y, -1.0 + 0.001 * x + 0.004 * y]), spacing=50.0,
                        origin=origin)
    keep = np.zeros((1200, 1200), bool)
    keep[100:900, 50:1000] = True
    J = m0.correction_jacobians(affine, keep)
    assert J.shape[1:] == (2, 2) and len(J) > 100
    np.testing.assert_allclose(J[0], [[1.003, -0.002], [0.001, 1.004]], atol=1e-12)
    other = Correction(grid=2.0 * affine.grid, spacing=50.0, origin=origin)
    assert m0.stretch_spread([J, m0.correction_jacobians(other, keep)])["value"] < 1e-9
    bent = Correction(grid=np.stack([3.0 * np.sin(x / 150.0), 2.0 * np.cos(y / 200.0)]), spacing=50.0, origin=origin)
    assert m0.stretch_spread([m0.correction_jacobians(bent, keep)])["value"] > 1e-3


# ---- the direction spread: an axial von Mises plus a uniform part ---------------------------------------------------

def test_direction_spread_recovered():
    """axial angles (period 180 degrees) from a von Mises of concentration 50 on the doubled angle, 20% of them
    uniform: EM finds the concentration and the uniform share"""
    rng = np.random.default_rng(11)
    n = 20_000
    other = rng.random(n) < 0.2
    delta = np.where(other, rng.uniform(-np.pi / 2, np.pi / 2, n), rng.vonmises(0.0, 50.0, n) / 2)
    delta += np.pi * rng.integers(-2, 3, n)              # the same axes, a half turn or two round
    fit = m0.axial_von_mises(delta)
    assert fit["kappa"] == pytest.approx(50.0, rel=0.15)
    assert fit["uniform_share"] == pytest.approx(0.2, abs=0.02)


# ---- the reads' spreads: the misread share with the spread held fixed ------------------------------------------------

def test_block_misread_share_with_fixed_spread():
    """block reads: right ones uniform in their 240 x 600 ft block plus 9 ft of read-position noise, misreads anywhere
    on a 10,000 ft square page; with the spread held at 9 ft, EM finds the misread share"""
    rng = np.random.default_rng(12)
    block = shapely.box(0, 0, 240, 600)
    right = np.c_[rng.uniform(0, 240, 1000), rng.uniform(0, 600, 1000)] + rng.normal(0, 9.0, (1000, 2))
    wrong = rng.uniform(-5000, 5000, (200, 2))
    pts = shapely.points(np.r_[right, wrong])
    inside = shapely.contains(block, pts)
    signed = np.where(inside, -shapely.distance(block.boundary, pts), shapely.distance(block, pts))
    fit = m0.block_misread_share(signed, np.full(len(signed), block.area), np.full(len(signed), 1e8), 9.0)
    assert fit["eps"] == pytest.approx(200 / 1200, abs=0.02)
    right_ok, wrong_ok = (fit["post_right"][:1000] > 0.5).mean(), (fit["post_right"][1000:] < 0.5).mean()
    assert right_ok > 0.97 and wrong_ok > 0.97


# ---- the settings ----------------------------------------------------------------------------------------------------

def test_settings_have_every_field(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    path = settings.m0_path("fix")
    path.parent.mkdir(parents=True)
    src = {"source": "fixture"}
    d = {"line_spread_px": {"value": 1.1} | src,
         "stretch_spread": {"value": 0.004} | src,
         "direction_spread": {"value": {"kappa": 60.0, "uniform_share": 0.2}} | src,
         "correction_spectrum": {"value": {"nu": 1.5, "amp_px": 1.7, "length_px": 175.0}} | src,
         "ink_noise_corr_len_ft": {"value": 10.2} | src,
         "anchor_miss": {"value": {"read_spreads": {"block": {"spread_ft": 8.9, "misread": 0.05, "reads": 9},
                                                    "street": {"spread_ft": 8.9, "misread": 0.18, "reads": 9},
                                                    "source": "fixture"}}} | src}
    path.write_text(json.dumps(d))
    s = settings.for_series("fix")
    assert s.SIGMA_LINE_PX == 1.1 and s.FACE_STEP_PX == 1.1
    assert s.STRETCH_SPREAD == 0.004
    assert s.DIRECTION_KAPPA == 60.0
    assert (s.FIELD_AMP_PX, s.FIELD_LENGTH_PX, s.FIELD_NU) == (1.7, 175.0, 1.5)
    assert s.READ_SPREADS == {"block": {"spread_ft": 8.9, "misread": 0.05},
                              "street": {"spread_ft": 8.9, "misread": 0.18}}
    assert s.INK_NOISE_CORR_FT == 10.2
    for k in ("STRETCH_SPREAD", "DIRECTION_KAPPA", "FIELD_AMP_PX", "FIELD_LENGTH_PX", "FIELD_NU", "READ_SPREADS",
              "INK_NOISE_CORR_FT"):
        assert s.sources[k].strip(), k
    del d["direction_spread"]
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="direction_spread"):
        settings.for_series("fix")


# ---- the line spread and the noise about the field's smooth curve -------------------------------------------------

def test_pooled_two_part_recovers_spread_and_shares():
    """two sheets' distances: a half-normal of one spread (the printed lines) and a uniform over 0..255 (other ink)
    at different shares: the spread is shared, the shares are each sheet's"""
    rng = np.random.default_rng(3)
    groups = []
    for eps, n in ((0.1, 40_000), (0.4, 20_000)):
        k = rng.random(n) < eps
        groups.append(np.where(k, rng.uniform(0, 255, n), np.abs(rng.normal(0, 1.3, n))))
    fit = m0.pooled_two_part(groups, 255.0)
    assert fit["sigma"] == pytest.approx(1.3, rel=0.03)
    assert fit["eps"][0] == pytest.approx(0.1, abs=0.01) and fit["eps"][1] == pytest.approx(0.4, abs=0.015)


def test_noise_about_the_field_curve():
    """a line bent at the field's scale plus short-correlated ink noise: about the straight line the length is the
    bend's; about the field's smooth curve it is the noise's own (AR(1), rho 0.5: 3 samples)"""
    rng = np.random.default_rng(4)
    rho, runs = 0.5, []
    t = np.arange(1000.0)
    for _ in range(40):
        e = rng.normal(0, 0.3 * np.sqrt(1 - rho ** 2), len(t))
        x = np.empty_like(e)
        x[0] = rng.normal(0, 0.3)
        for i in range(1, len(e)):
            x[i] = rho * x[i - 1] + e[i]
        bend = 2.0 * np.sin(2 * np.pi * t / 800 + rng.uniform(0, 2 * np.pi))
        runs.append((t, x + bend))
    straight = m0.noise_corr_len(runs)
    curve = m0.noise_corr_len(m0.about_field_curve(runs, nu=1.5, length_px=200.0, amp_px=2.0, noise_sd_px=0.3))
    assert straight > 5 * curve
    assert curve == pytest.approx((1 + rho) / (1 - rho), rel=0.35)


def test_settings_raise_without_m0(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    with pytest.raises(FileNotFoundError, match="sfzmaps place m0"):
        settings.for_series("never-measured")


# ---- fix round 1: noise sd by evidence, segment posteriors, REML spectrum, the anchors' covariance -------------------

def _matern_draw(rng, xy, nu, length, amp):
    D = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    K = amp ** 2 * m0.matern(D, nu, length) + 1e-9 * np.eye(len(xy))
    return np.linalg.cholesky(K) @ rng.normal(size=len(xy))


def test_noise_sd_by_evidence_recovers_white_noise():
    """lines bent by a field of known spectrum plus white noise of sd 0.2: the marginal likelihood finds 0.2"""
    rng = np.random.default_rng(6)
    runs = []
    t = np.arange(400.0)
    for _ in range(30):
        f = _matern_draw(rng, np.c_[t, np.zeros_like(t)], 1.5, 150.0, 1.0)
        runs.append((t, f + rng.normal(0, 0.2, len(t))))
    lam, z = m0.field_spectra(runs, 1.5, 150.0, 1.0)
    whole = float(np.sqrt(np.mean(np.concatenate([r[1] - r[1].mean() for r in runs]) ** 2)))
    fit = m0.noise_sd_by_evidence(lam, z, whole)
    assert fit["interior"]
    assert fit["sd_px"] == pytest.approx(0.2, rel=0.1)
    lo, hi = fit["interval"]
    assert lo < fit["sd_px"] < hi


def test_segment_posterior_does_not_hinge_on_one_point():
    """an unprinted segment with a few chance hits of other ink stays unprinted, and a printed one with a gap stays
    printed, at two face spacings (the old any-point rule called the first printed)"""
    rng = np.random.default_rng(7)
    sigma, eps, temper = 1.0, 0.15, 1.0
    for n in (20, 80):
        unprinted = rng.uniform(0, 255, n)
        unprinted[:3] = [0.3, 0.8, 1.1]                     # chance near hits
        printed = np.abs(rng.normal(0, sigma, n))
        printed[: n // 5] = rng.uniform(0, 255, n // 5)     # a gap: text across the line
        for d, want_printed in ((unprinted, False), (printed, True)):
            z = temper * m0.segment_log_lr(d, eps, sigma, 255.0).sum()
            assert (z > 0) == want_printed


def test_spectrum_takes_out_each_grids_affine():
    """a correction grid that is a large affine plus a small Matérn field: the REML fit's amplitude is the field's,
    not inflated by the affine"""
    rng = np.random.default_rng(8)
    g = np.arange(0, 1000, 50.0)
    xy = np.array([(x, y) for y in g for x in g])
    Y = np.stack([_matern_draw(rng, xy, 1.5, 200.0, 1.0) for _ in range(2)], 1)
    Y += np.c_[3.0 + 0.004 * xy[:, 0], -2.5 + 0.003 * xy[:, 1]]           # shift and stretch
    lengths = np.geomspace(50, 1400, 12)
    sheet = {"sheet": "s-p01", "fields": {"xy": xy, "f": Y}, "tables": m0._matern_tables(xy, {"f": Y}, lengths)}
    fit = m0._fit_spectrum("f", [sheet], lengths, 4.0)
    assert fit["amp_px"] == pytest.approx(1.0, rel=0.35)
    assert fit["length_px"] == pytest.approx(200.0, rel=0.5)


def test_anchor_covariance_recovers_length():
    """block and street reads displaced by a field of known amplitude and length (plus their nuggets and a per-sheet
    shift): the restricted likelihood finds the length and amplitude inside their intervals"""
    rng = np.random.default_rng(9)
    rows = []
    for sheet in ("p01", "p02"):
        p = rng.uniform(0, 8000, (220, 2))
        ux, uy = (_matern_draw(rng, p, 1.5, 900.0, 10.0) for _ in range(2))
        shift = rng.normal(0, 20, 2)
        for k, (x, y) in enumerate(p):
            u = np.array([ux[k], uy[k]]) + shift
            if k % 3:
                rows.append({"sheet": sheet, "kind": "block_number", "matched": True, "wx": x, "wy": y,
                             "ox_ft": u[0] + rng.normal(0, 0.2 * 240 / np.sqrt(12)),
                             "oy_ft": u[1] + rng.normal(0, 0.2 * 600 / np.sqrt(12)), "bw_ft": 240.0, "bh_ft": 600.0,
                             "nx": np.nan, "ny": np.nan, "perp_ft": np.nan, "dist_ft": 0.0})
            else:
                a = rng.uniform(0, np.pi)
                n = np.array([np.cos(a), np.sin(a)])
                rows.append({"sheet": sheet, "kind": "street_name", "matched": True, "wx": x, "wy": y,
                             "ox_ft": np.nan, "oy_ft": np.nan, "bw_ft": np.nan, "bh_ft": np.nan, "nx": n[0],
                             "ny": n[1], "perp_ft": u @ n + rng.normal(0, 3.0), "dist_ft": 1.0})
    reads = pd.DataFrame(rows)
    cov = m0._anchor_covariance(reads, pd.Series(1.0, index=reads.index), 11_000.0)
    lo, hi = cov["length_interval"]
    assert lo < cov["length_ft"] < hi and lo < 900.0 < hi
    alo, ahi = cov["amp_interval"]
    assert alo < 10.0 < ahi



def test_anchor_covariance_from_street_reads_alone():
    """street reads only (the measure M0 reports), each a signed displacement across its street: the block nugget
    is not a parameter, and the length and amplitude are found inside their intervals"""
    rng = np.random.default_rng(10)
    rows = []
    for sheet in ("p01", "p02", "p03"):
        p = rng.uniform(0, 8000, (250, 2))
        ux, uy = (_matern_draw(rng, p, 1.5, 900.0, 10.0) for _ in range(2))
        shift = rng.normal(0, 20, 2)
        for k, (x, y) in enumerate(p):
            a = rng.uniform(0, np.pi)
            n = np.array([np.cos(a), np.sin(a)])
            u = np.array([ux[k], uy[k]]) + shift
            rows.append({"sheet": sheet, "kind": "street_name", "matched": True, "wx": x, "wy": y,
                         "ox_ft": np.nan, "oy_ft": np.nan, "bw_ft": np.nan, "bh_ft": np.nan, "nx": n[0],
                         "ny": n[1], "perp_ft": u @ n + rng.normal(0, 3.0), "dist_ft": 1.0})
    reads = pd.DataFrame(rows)
    st = m0._anchor_covariance(reads, pd.Series(1.0, index=reads.index), 11_000.0, ("street_name",))
    assert st["nugget_block_scale"] is None and st["identified"]
    lo, hi = st["length_interval"]
    assert lo < 900.0 < hi
    alo, ahi = st["amp_interval"]
    assert alo < 10.0 < ahi


# ---- fix round 1: the line spread with unprinted sides as their own part ---------------------------------------------

def _sides_with_blank_paper(rng, sheets=3, sides=300, unprinted=0.4):
    """per sheet (distances, side ids): printed sides' points half-normal (sigma 1.0) with 10% gaps (other ink,
    uniform 0-255); unprinted sides' points (today's lines on blank paper) piled up near the 255 px cap"""
    groups = []
    for _ in range(sheets):
        ds, ids = [], []
        for s in range(sides):
            n = int(rng.integers(30, 120))
            if rng.random() < unprinted:
                d = np.minimum(255.0, 255.0 - np.abs(rng.normal(0.0, 25.0, n)) + rng.uniform(0, 30, n))
            else:
                d = np.where(rng.random(n) < 0.1, rng.uniform(0, 255, n), np.abs(rng.normal(0.0, 1.0, n)))
            ds.append(d)
            ids.append(np.full(n, s))
        groups.append((np.concatenate(ds), np.concatenate(ids)))
    return groups


def test_line_spread_with_unprinted_sides():
    """sides on blank paper are unprinted as a whole, so they do not raise the gap share and shrink the spread; the
    old two-part fit, on the same distances, takes them as other ink (eps about 0.46) and gives a lower spread (0.988
    against 1.003 here; the printed sides are an exact half-normal, so the narrowing is small)"""
    rng = np.random.default_rng(13)
    groups = _sides_with_blank_paper(rng)
    fit = m0.pooled_side_states(groups, 255.0, temper=1.0)
    assert fit["sigma"] == pytest.approx(1.0, rel=0.05)
    assert all(e == pytest.approx(0.1, abs=0.02) for e in fit["eps"])
    assert all(p == pytest.approx(0.6, abs=0.06) for p in fit["printed"])
    old = m0.pooled_two_part([d for d, _ in groups], 255.0)
    assert old["sigma"] < fit["sigma"] and min(old["eps"]) > 0.4


def test_direction_spread_weighted_by_printed_sides():
    """angles from unprinted segments (uniform: no line of their own) weighted out by their segment's printed
    posterior leave the axial part's concentration and a uniform share of the printed points' own gaps"""
    rng = np.random.default_rng(14)
    n = 20_000
    printed = np.where(rng.random(n) < 0.1, rng.uniform(-np.pi / 2, np.pi / 2, n), rng.vonmises(0.0, 50.0, n) / 2)
    blank = rng.uniform(-np.pi / 2, np.pi / 2, n)
    delta = np.r_[printed, blank]
    w = np.r_[np.ones(n), np.zeros(n)]
    fit = m0.axial_von_mises(delta, w)
    assert fit["kappa"] == pytest.approx(50.0, rel=0.15)
    assert fit["uniform_share"] == pytest.approx(0.1, abs=0.02)
    assert m0.axial_von_mises(delta)["uniform_share"] > 0.5
