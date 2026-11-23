"""The start (issue #69 plan, Task 3): a sheet's scale, rotation and shift on today's city from its raw reads and its
printed lines alone.

The fixture: 20 of today's blocks of 2000-digital-zoning-p05 (the Outer Sunset round 36th Ave and Lawton St: the
2000 lots dissolved by block, `tests/fixtures/place_start_p05_blocks.geojson`) and the street centre lines over them
(`place_start_p05_streets.geojson`), drawn at 1 px onto a blank page through a known `Similarity`; a block read at
each block's centroid and a street read on each of three streets."""
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pytest
import shapely

from sfzmaps.place import inputs, start
from sfzmaps.place.settings import Settings

FIXTURES = Path(__file__).parent / "fixtures"
MARGIN_PX = 40
P05_ROTATION = np.radians(1.32)                 # today's placement of p05 turns the page 1.32 degrees
STREETS = ("LAWTON", "NORIEGA", "36TH")         # two lettered streets and an avenue

# the 2000 map's M0 values (data/place/m0/2000-digital-zoning.json, 11-22)
SETTINGS = Settings(series="s", SIGMA_LINE_PX=1.171062, FACE_STEP_PX=1.171062, STRETCH_SPREAD=0.004,
                    DIRECTION_KAPPA=123.891751, FIELD_AMP_PX=1.7, FIELD_LENGTH_PX=175.0, FIELD_NU=2.5,
                    READ_SPREADS={"block": {"spread_ft": 8.859695, "misread": 0.106878},
                                  "street": {"spread_ft": 8.859695, "misread": 0.183308}},
                    INK_NOISE_CORR_FT=10.23504, sources={})


def _geometry():
    blocks = gpd.read_file(FIXTURES / "place_start_p05_blocks.geojson")
    streets = gpd.read_file(FIXTURES / "place_start_p05_streets.geojson")
    return blocks, streets


def _truth(blocks, ft_per_px, rotation):
    """a similarity putting the blocks in the middle of a page with MARGIN_PX round them, and the page's shape"""
    probe = start.Similarity(ft_per_px, rotation, np.zeros(2))
    corners = probe.to_page(shapely.get_coordinates(shapely.envelope(shapely.union_all(blocks.geometry.values))))
    lo, hi = corners.min(0), corners.max(0)
    w, h = (np.ceil(hi - lo) + 2 * MARGIN_PX).astype(int)
    centre_world = probe.to_world(((lo + hi) / 2)[None])[0]
    shift = centre_world - (probe.to_world(np.array([[w / 2, h / 2]]))[0] - probe.shift_ft)
    return start.Similarity(ft_per_px, rotation, shift), (int(h), int(w))


def _page(blocks, truth, shape):
    """today's block faces drawn 1 px wide, black on white, through `truth`"""
    page = np.full(shape, 255, np.uint8)
    for g in blocks.geometry:
        for ring in shapely.get_parts(shapely.boundary(g)):
            px = truth.to_page(shapely.get_coordinates(shapely.segmentize(ring, 2.0)))
            cv2.polylines(page, [np.round(px * 16).astype(np.int32)], False, 0, 1, cv2.LINE_8, shift=4)
    return page


def _label_at(g):
    """where a block's number is printed: its centroid, or for a block whose centroid falls outside it (an L-shaped
    block), a point inside it"""
    c = shapely.centroid(g)
    return c if g.contains(c) else shapely.point_on_surface(g)


def _reads(blocks, streets, truth, wrong=0):
    """a block read at each block's centroid (`_label_at`), and `wrong` more at the first blocks' centroids naming the block
    half the list away (a read matched to a wrong block); a street read halfway along one of each STREETS' lines"""
    out = []
    polys = list(blocks.geometry)
    for num, g in zip(blocks["block_num"], polys):
        out.append(inputs.Read(kind="block_number", text=str(num), page_xy=truth.to_page(
            shapely.get_coordinates(_label_at(g)))[0], confidence=1.0, block_poly=g))
    for i in range(wrong):
        j = (i + len(polys) // 2) % len(polys)
        out.append(inputs.Read(kind="block_number", text=str(blocks["block_num"].iloc[j]), page_xy=truth.to_page(
            shapely.get_coordinates(_label_at(polys[i])))[0], confidence=1.0, block_poly=polys[j]))
    area = shapely.envelope(shapely.union_all(polys))
    for name in STREETS:
        lines = [g for s, g in zip(streets["street"], streets.geometry) if s == name]
        inside = [g for g in lines if g.within(area)]
        at = shapely.line_interpolate_point(inside[0], 0.5, normalized=True)
        out.append(inputs.Read(kind="street_name", text=f"{name} ST", page_xy=truth.to_page(
            shapely.get_coordinates(at))[0], confidence=1.0, street_lines=lines))
    return out


def _sheet(monkeypatch, ft_per_px=3.98, rotation=P05_ROTATION, wrong=0, reads=None):
    """the fixture page through a known similarity, with its reads; returns the truth and the page's shape"""
    blocks, streets = _geometry()
    truth, shape = _truth(blocks, ft_per_px, rotation)
    page = _page(blocks, truth, shape)
    rs = _reads(blocks, streets, truth, wrong) if reads is None else reads(blocks, streets, truth)
    monkeypatch.setattr(start, "erased_page", lambda series, sheet: page)
    monkeypatch.setattr(start, "frame_cut", lambda series, sheet: np.ones(shape, bool))
    monkeypatch.setattr(start, "reads", lambda series, sheet: list(rs))
    monkeypatch.setattr(start, "for_series", lambda series: SETTINGS)
    monkeypatch.setattr(inputs, "_year_lots", lambda series: blocks)
    monkeypatch.setattr(inputs, "_streets", lambda: streets)
    return truth, shape


def _centre_px(found, truth, shape) -> float:
    """how far (px, at the truth's scale) the found start puts the page's centre from where the truth does"""
    c = np.array([[shape[1] / 2, shape[0] / 2]])
    return float(np.hypot(*(found.to_world(c)[0] - truth.to_world(c)[0])) / truth.scale_ft_per_px)


def _turn_deg(a, b) -> float:
    return float(abs(np.degrees((a - b + np.pi) % (2 * np.pi) - np.pi)))


def _assert_recovered(found, truth, shape):
    assert abs(found.scale_ft_per_px / truth.scale_ft_per_px - 1) < 0.005, (found, truth)
    assert _turn_deg(found.rotation_rad, truth.rotation_rad) < 0.2, (found, truth)
    assert _centre_px(found, truth, shape) < 2.0, (found, truth)
    assert np.hypot(*(found.shift_ft - truth.shift_ft)) / truth.scale_ft_per_px < 2.0, (found, truth)


def test_start_recovers_similarity(monkeypatch):
    truth, shape = _sheet(monkeypatch)
    starts = start.find_starts("s", "sheet")
    best = starts[0]
    assert best.status == "ok"
    assert best.cov.shape == (4, 4) and np.all(np.isfinite(best.cov))
    assert np.isfinite(best.log_post)
    _assert_recovered(best.similarity, truth, shape)
    assert [s.log_post for s in starts] == sorted((s.log_post for s in starts), reverse=True)


def test_start_finds_quarter_turn(monkeypatch):
    truth, shape = _sheet(monkeypatch, rotation=P05_ROTATION + np.pi / 2)
    best = start.find_starts("s", "sheet")[0]
    assert best.status == "ok"
    assert _turn_deg(best.similarity.rotation_rad, truth.rotation_rad) < 1.0
    assert _turn_deg(best.similarity.rotation_rad, np.pi / 2) < 1.0 + np.degrees(P05_ROTATION)


@pytest.mark.parametrize("ft_per_px", [2.72, 5.4])
def test_start_scale_free(monkeypatch, ft_per_px):
    truth, shape = _sheet(monkeypatch, ft_per_px=ft_per_px)
    best = start.find_starts("s", "sheet")[0]
    assert best.status == "ok"
    assert abs(best.similarity.scale_ft_per_px / ft_per_px - 1) < 0.005


def test_too_few_reads_reports_why(monkeypatch):
    def one_block(blocks, streets, truth):
        return _reads(blocks, streets, truth)[:1]
    _sheet(monkeypatch, reads=one_block)
    starts = start.find_starts("s", "sheet")
    assert len(starts) == 1
    assert starts[0].status.startswith("cannot place")
    assert "1 block read" in starts[0].status
    assert starts[0].similarity is None and np.isnan(starts[0].cov).all()


def test_misreads_do_not_move_the_start(monkeypatch):
    truth, shape = _sheet(monkeypatch)
    clean = start.find_starts("s", "sheet")[0].similarity
    _sheet(monkeypatch, wrong=4)                         # 4 of 20: 20% more reads, each matched to a wrong block
    misread = start.find_starts("s", "sheet")[0].similarity
    assert _centre_px(misread, clean, shape) < 2.0
    assert np.hypot(*(misread.shift_ft - clean.shift_ft)) / clean.scale_ft_per_px < 2.0


def test_distance_to_another_placement_in_ft(monkeypatch):
    """the CLI's distance from today's placement (measures.distance_ft): a placement 3 px off another along the page
    reads 3 px in ft at every face point"""
    from sfzmaps.place import measures
    blocks, _ = _geometry()
    truth, shape = _truth(blocks, 3.98, P05_ROTATION)
    moved = start.Similarity(truth.scale_ft_per_px, truth.rotation_rad, truth.shift_ft - truth.matrix() @ [3.0, 0.0])
    monkeypatch.setattr(measures, "series_lots", lambda series: blocks)
    monkeypatch.setattr(measures, "frame_cut", lambda series, sheet: np.ones(shape, bool))
    d = measures.distance_ft(moved, truth, "s", "sheet")
    assert d["points"] > 1000
    for k in ("median", "p90", "max"):
        assert d[k] == pytest.approx(3 * 3.98, abs=1e-3)


# ---- fix round 1 (review of Task 3) ----------------------------------------------------------------------------------

def _start_tuple(s):
    return (s.status, s.similarity.scale_ft_per_px, s.similarity.rotation_rad, tuple(s.similarity.shift_ft),
            s.log_post, s.cov.tobytes())


def test_reads_likelihood_is_a_page_density(monkeypatch):
    """the reads are page px: with the page shrunk toward a point (scale -> 0) every read is misread, and the
    likelihood must stay bounded, not grow without end"""
    truth, shape = _sheet(monkeypatch)
    keep = np.ones(shape, bool)
    R = start._prepare_reads(start.reads("s", "sheet"), keep, SETTINGS)
    c = np.array([[shape[1] / 2, shape[0] / 2]])
    lls = []
    for f in (1e-3, 1e-6, 1e-9):
        s = truth.scale_ft_per_px * f
        m = start.Similarity(s, truth.rotation_rad, np.zeros(2)).matrix()
        lls.append(start.reads_loglik(R, start.Similarity(s, truth.rotation_rad, truth.to_world(c)[0] - m @ c[0])))
    assert lls[2] <= lls[1] + 1e-6 and lls[1] <= lls[0] + 1e-6, lls
    assert start.reads_loglik(R, truth) > lls[0]


def test_agreeing_pairs_are_disjoint():
    """a mode's support counts read pairs that share no read: one read paired with many others is one pair"""
    star = {"i": np.array([0, 0, 0, 4]), "j": np.array([1, 2, 3, 5]), "log_scale": np.full(4, 1.0),
            "rotation": np.full(4, 0.1), "sd": np.full(4, 0.01)}
    assert start._disjoint_agreeing(star, 1.0, 0.1) == 2
    star_only = {k: v[:3] for k, v in star.items()}
    assert start._disjoint_agreeing(star_only, 1.0, 0.1) == 1
    far = {k: v.copy() for k, v in star.items()}
    far["log_scale"][3] = 2.0                                   # (4, 5) votes far from the mode
    assert start._disjoint_agreeing(far, 1.0, 0.1) == 1


def test_junk_modes_from_random_reads_are_not_ok(monkeypatch):
    """15 more block reads at random page px, each matched to a random block (a minority: with most reads misread a
    sheet cannot be placed): every "ok" start is the true one"""
    def noisy(blocks, streets, truth):
        rs = _reads(blocks, streets, truth)
        rng = np.random.default_rng(7)
        polys = list(blocks.geometry)
        h, w = _truth(blocks, 3.98, P05_ROTATION)[1]
        for _ in range(15):
            k = int(rng.integers(len(polys)))
            rs.append(inputs.Read(kind="block_number", text=str(blocks["block_num"].iloc[k]),
                                  page_xy=rng.uniform([0, 0], [w, h]), confidence=1.0, block_poly=polys[k]))
        return rs
    truth, shape = _sheet(monkeypatch, reads=noisy)
    starts = start.find_starts("s", "sheet")
    assert starts[0].status == "ok"
    assert _centre_px(starts[0].similarity, truth, shape) < 2.0
    for s in starts:
        if s.status == "ok":
            assert _centre_px(s.similarity, truth, shape) < 2.0, s.similarity


def test_reads_on_a_wrong_map_cannot_place(monkeypatch):
    """block reads at the blocks' labels but each matched to another block (a shuffled map): cannot place"""
    def shuffled(blocks, streets, truth):
        rs = [r for r in _reads(blocks, streets, truth) if r.kind == "block_number"]
        polys = [r.block_poly for r in rs]
        order = np.random.default_rng(3).permutation(len(polys))
        while np.any(order == np.arange(len(polys))):
            order = np.roll(order, 1)
        for r, k in zip(rs, order):
            r.block_poly = polys[k]
        return rs
    _sheet(monkeypatch, reads=shuffled)
    starts = start.find_starts("s", "sheet")
    assert all(s.status.startswith("cannot place") for s in starts), [s.status for s in starts]
    assert all(s.similarity is None and np.isnan(s.cov).all() for s in starts)


def test_starts_are_deterministic(monkeypatch):
    _sheet(monkeypatch)
    a = [_start_tuple(s) for s in start.find_starts("s", "sheet")]
    b = [_start_tuple(s) for s in start.find_starts("s", "sheet")]
    assert a == b


# ---- fix round 2: candidates that span where the reads and the lines disagree ----------------------------------------

READS_TURN_DEG = 1.0                                    # the reads' bias: many reads-sd with a street read per segment


def _biased_reads(blocks, streets, truth):
    """a block read at each block's label point and a street read halfway along every street segment inside the
    blocks' envelope, all turned READS_TURN_DEG about the page's middle: the reads alone say another rotation"""
    rs = _reads(blocks, streets, truth)
    rs = [r for r in rs if r.kind == "block_number"]
    area = shapely.envelope(shapely.union_all(list(blocks.geometry)))
    for name, g in zip(streets["street"], streets.geometry):
        if g.within(area):
            at = shapely.line_interpolate_point(g, 0.5, normalized=True)
            lines = [h for n, h in zip(streets["street"], streets.geometry) if n == name]
            rs.append(inputs.Read(kind="street_name", text=f"{name} ST", page_xy=truth.to_page(
                shapely.get_coordinates(at))[0], confidence=1.0, street_lines=lines))
    h, w = _truth(blocks, 3.98, P05_ROTATION)[1]
    mid = np.array([w / 2, h / 2])
    a = np.radians(READS_TURN_DEG)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    for r in rs:
        r.page_xy = mid + turn @ (r.page_xy - mid)
    return rs


def test_candidates_span_reads_and_lines(monkeypatch):
    """the reads say a rotation many of their own sd from the lines': after the first pass the candidates are drawn
    on both sides of the lines' rotation, and the start is the lines' (the joint optimum)"""
    truth, shape = _sheet(monkeypatch, reads=_biased_reads)
    best = start.find_starts("s", "sheet")[0]
    assert best.status == "ok"
    ro = best.info["mode"]["reads_only"]
    gap = abs(ro["posterior_mean"]["rotation_deg"] - np.degrees(truth.rotation_rad))
    assert gap > 4 * ro["sd"]["rotation_deg"], ro                    # the reads alone are many sd away
    passes = best.info["mode"]["passes"]
    assert len(passes) >= 2 and passes[0]["best_outside_the_draws"]
    lo, hi = passes[1]["draws"]["rotation_deg"]
    lines_deg, reads_deg = np.degrees(truth.rotation_rad), ro["posterior_mean"]["rotation_deg"]
    assert lo < min(lines_deg, reads_deg) and hi > max(lines_deg, reads_deg), (passes[1]["draws"], reads_deg)
    assert _turn_deg(best.similarity.rotation_rad, truth.rotation_rad) < 0.2
    assert _centre_px(best.similarity, truth, shape) < 2.0
