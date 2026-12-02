"""The placement's stage functions (`place.streets.streets_series`, `place.stage.place_series`): the refusals by name
before anything is read or written (a sheet's input missing or made from another frame cut), the
duplicate scans left out, the folders the stage owns, the joint stitch's path on a usable series and on series with no
tie, and the whole's step limit.

The pages are synthetic: 201 x 201 px with two streets 14 px wide crossing (the 1921 whole page's measured street
width, data/place/stitch-first/whole/c2/fit.json inputs.street_px, to a whole px, as tests/test_place_streets.py);
the heavy steps (the finder's network, the GPU warp of the whole, gdalwarp) are stubbed where a test is about the
plumbing, and each stub says so.
"""
import dataclasses
import json
import math

import numpy as np
import pytest
from PIL import Image

from place_synthetic import (OFFSET_FT, allowance_table, empty_evidence, plus_mask, synth_chain, synth_two_sheets,
                             two_far_apart)
from sfzmaps import config
from sfzmaps.find import read, wholesheet
from sfzmaps.frame import data as frame_data
from sfzmaps.place import (compose, crossings, fingerprint, pairs, placeref, rough, stage, stitch, streets, warpkind,
                           whole)
from sfzmaps.place.similarity import Similarity
from sfzmaps.sheetwarp import probabilistic
from sfzmaps.transform import Correction

SERIES = "1921"
SIZE, STREET_PX = 201, 14            # see the module
FT_PER_PX = 5.0                      # 1921's pages, 4.7-5.4 ft/px (tests/place_synthetic.SCALES)
GAP_FT = 1000.0                      # test-only: the synthetic sheets' rough starts this far apart (no overlap)
FILES = ("correction.npz", "scores.json", "transform.json")      # what the stubbed write_sheet writes
FOR_THE_LOG = {"machine_bytes": 123456789123, "probe": {"driver_allocated_bytes": 98765432101}}


def _world(tmp_path, monkeypatch, sheets=("s1", "s2", "s3"), dups=None, cut=None, pages=None):
    """Series 1921 with map pages `sheets` (one text page beside them), each with a district; the duplicates `dups`
    ({sheet: kept}, also map pages); pages for `pages` (default every sheet) and frame cuts for `cut` (default every
    sheet), the frame cut keeping all but a 5 px strip on the left. Returns the data folder."""
    data, inp = tmp_path / "data", tmp_path / "inputs"
    for mod, name, value in ((config, "DATA_DIR", data), (config, "INPUTS_DIR", inp), (config, "WORK_DIR", data / "work"),
                             (frame_data, "OUT", data / "frame"), (frame_data, "WORK", data / "work")):
        monkeypatch.setattr(mod, name, value)
    dups = dict(dups or {})
    inp.mkdir(parents=True)
    rows = ["series,sheet,kind,checked,maps,district,district_checked,way_up,way_up_checked,map_type,map_type_checked",
            f"{SERIES},t0,text,,,,,,,,"]
    rows += [f"{SERIES},{s},map,,,d,test,0,test,zoning,test" for s in (*sheets, *dups)]
    (inp / "page_kinds.csv").write_text("\n".join(rows) + "\n")
    (inp / "districts.csv").write_text("district,west,south,east,north\nd,-122.52,37.70,-122.35,37.82\n")
    (inp / "print_turns.csv").write_text("district,series,print_turn,read_on,read_by\nd,,0.0,test,test\n")
    if dups:
        (inp / SERIES).mkdir()
        (inp / SERIES / "duplicate_scans.csv").write_text(
            "sheet,kept,reason\n" + "".join(f"{s},{k},test\n" for s, k in dups.items()))
    page = np.where(plus_mask(SIZE, (100, 100), STREET_PX), 30, 255).astype(np.uint8)
    outside = np.zeros((SIZE, SIZE), np.uint8)
    outside[:, :5] = 255
    for s in (*sheets, *dups):
        if s in (pages if pages is not None else sheets):
            (data / "work" / SERIES / s).mkdir(parents=True)
            Image.fromarray(page, "L").save(data / "work" / SERIES / s / "page.png")
            (data / "work" / SERIES / s / "page.json").write_text(json.dumps({"kind": "map", "mask_boxes": []}))
        if s in (cut if cut is not None else sheets):
            (data / "frame" / SERIES / s).mkdir(parents=True)
            Image.fromarray(outside, "L").save(data / "frame" / SERIES / s / "outside.png")
            Image.fromarray(page, "L").save(data / "frame" / SERIES / s / "erased.png")
    return data


def _strict(path):
    """the JSON file parsed with NaN and Infinity refused"""
    def no_constant(name):
        raise AssertionError(f"{path.name} holds {name}")
    return json.loads(path.read_text(), parse_constant=no_constant)


def _tree(root):
    """{path under root: bytes} of every file under root"""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _write_crossings(data, sheet, frame_sha=None):
    """the sheet's crossings (those of its page's two streets) with the sidecar the streets stage writes"""
    c, info = streets.street_crossings(plus_mask(SIZE, (100, 100), STREET_PX))
    cut = data / "frame" / SERIES / sheet / "outside.png"
    crossings.save(crossings.path(data / "streets", SERIES, sheet), c,
                   {"frame_cut_sha256": frame_sha or streets.sha256(cut), **info})


def _write_reference(data):
    """a placeref the stubbed rough start never reads but the stage loads"""
    root = data / "placeref"
    placeref.save_city(root, placeref.City(np.zeros((3, 2)), np.array(["today"] * 3), [np.zeros((2, 2))]), 1.0, 2.0)
    placeref.save_allowances(root, placeref.Allowances(allowance_table(), 0.3, ("test/p",)), {"truth": "test"})
    placeref.save_stretch(root, {"stretch_spread": 0.0092, "nodes": 1, "per_sheet": {}, "source": "test"})


def _refuse_if_reached(monkeypatch):
    def reached(*a, **k):
        raise AssertionError("the stage went past its input checks")
    monkeypatch.setattr(rough, "known_starts", reached)


def _nothing_written(out):
    return not (out / "warp").exists() and not (out / "stitch").exists()


# ------------------------------------------------------------------------- refusals before anything is written

def test_a_sheet_without_its_crossings_is_refused_by_name_before_anything_is_written(tmp_path, monkeypatch):
    # crossings for two of three sheets
    data = _world(tmp_path, monkeypatch)
    for s in ("s1", "s2"):
        _write_crossings(data, s)
    _write_reference(data)
    _refuse_if_reached(monkeypatch)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"1921/s3.*sfzmaps build streets-1921") as e:
        stage.place_series(SERIES, out_root=out, workers=1)
    assert "1921/s1" not in str(e.value) and "1921/s2" not in str(e.value)
    assert _nothing_written(out)


def test_crossings_made_from_another_frame_cut_are_refused(tmp_path, monkeypatch):
    # s2's frame cut re-predicted after its crossings were made; s3's page has lost its frame cut
    data = _world(tmp_path, monkeypatch)
    for s in ("s1", "s2", "s3"):
        _write_crossings(data, s, frame_sha="0" * 64 if s == "s2" else None)
    (data / "frame" / SERIES / "s3" / "outside.png").unlink()
    _write_reference(data)
    _refuse_if_reached(monkeypatch)
    out = tmp_path / "out"
    with pytest.raises(ValueError) as e:
        stage.place_series(SERIES, out_root=out, workers=1)
    lines = str(e.value).splitlines()
    assert any(ln.startswith("1921/s2: its street crossings") and "another frame cut" in ln
               and "sfzmaps build streets-1921" in ln for ln in lines), lines
    assert any(ln.startswith("1921/s3: no frame cut") and "sfzmaps build streets-1921" in ln for ln in lines), lines
    assert not any(ln.startswith("1921/s1") for ln in lines)
    assert _nothing_written(out)


def test_a_missing_reference_is_refused_naming_its_stage(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch)
    for s in ("s1", "s2", "s3"):
        _write_crossings(data, s)
    _refuse_if_reached(monkeypatch)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"placeref.*sfzmaps build place-reference"):
        stage.place_series(SERIES, out_root=out, workers=1)
    assert _nothing_written(out)


# ------------------------------------------------------------------------- the folders the stage owns

# what `rough.known_starts` says of the series, as the stub gives it (written to starts.json under `series`)
_START_INFO = {SERIES: {"sizes_G": [9884.0], "sd_log": 0.0128, "k": 1, "loo": {"1": 3.5}, "loo_unsettled": {},
                        "spread_ft": [134.0, 195.0], "offsets_ft": {f"{SERIES}/s1": [-101.0, -429.0]}}}


def _rough_starts_apart(inputs, city, allow):
    """stub of the rough start: sheet k north up at FT_PER_PX, GAP_FT east of sheet k - 1 (no overlap, no tie)"""
    out = {}
    for k, sid in enumerate(sorted(inputs)):
        sim = Similarity(FT_PER_PX, 0.0, np.array([6.0e6 + k * (SIZE * FT_PER_PX + GAP_FT), 2.1e6]))
        out[sid] = rough.RoughStart(sim, 0, 1, 4, [{"score": 311.0, "pairs": 4, "size_G": 9884.0, "votes": 2.5,
                                                    "from_start_ft": 40.0}])
    return out, _START_INFO


def _fake_whole(shift_px=(0.0, 0.0), steps=225):
    """stub of the whole's GPU warp: the real frame grid, a page and kept paper of its size, and a correction of
    `shift_px` (frame px) everywhere on nodes GRID_SPACING apart; `steps` each of its five stages took; the grid at
    `ft` as `whole.whole_grid` gives it"""
    def fit_whole(series, placed, sheets, stretch_spread, ft=None):
        grid = whole.whole_grid(placed, sheets, ft)
        rows = math.ceil(grid.H / probabilistic.GRID_SPACING) + 1
        cols = math.ceil(grid.W / probabilistic.GRID_SPACING) + 1
        g = np.stack([np.full((rows, cols), shift_px[0]), np.full((rows, cols), shift_px[1])]).astype(np.float32)
        corr = Correction(g, float(probabilistic.GRID_SPACING), np.zeros(2))
        stages = [{"stage": k, "s": 7.0 / 2 ** k, "steps": steps, "eps": 0.01, "sigma": 1.0} for k in range(5)]
        info = {"stages": stages, "settled": steps < probabilistic.ITERS, "floor_px": 1.06, "device": "cpu",
                "memory_need": {"total": 1}}
        return whole.WholeFit(grid, np.full((grid.H, grid.W), 255, np.uint8), np.ones((grid.H, grid.W), bool), corr,
                              info, dict(FOR_THE_LOG))
    return fit_whole


def _stub_write_sheet(out_dir, series, sheet, comp, sc, stitch_record, whole_record):
    """stub of compose.write_sheet (gdalwarp): a fresh folder holding FILES"""
    assert not out_dir.exists()
    out_dir.mkdir(parents=True)
    for f in FILES:
        (out_dir / f).write_text(json.dumps({"sheet": sheet, "pad": sc.pad_px, **stitch_record}))


def test_folders_of_sheets_no_longer_placed_are_removed(tmp_path, monkeypatch):
    # design test 12: a duplicate's old folder and a stray sheet's folder go; the placed sheets' folders hold exactly
    # the written files; the record holds no reading of the machine's memory
    data = _world(tmp_path, monkeypatch, dups={"s4": "s3"})
    for s in ("s1", "s2", "s3"):
        _write_crossings(data, s)
    _write_reference(data)
    monkeypatch.setattr(rough, "known_starts", _rough_starts_apart)
    monkeypatch.setattr(whole, "fit_whole", _fake_whole())
    monkeypatch.setattr(compose, "write_sheet", _stub_write_sheet)
    out = tmp_path / "out"
    warp = out / "warp" / SERIES
    for name, f in (("s1", "old_warped.tif"), ("s4", "warped.tif"), ("stray", "warped.tif"), (".s2.new", "half")):
        (warp / name).mkdir(parents=True)
        (warp / name / f).write_text("old")
    (out / "stitch" / SERIES).mkdir(parents=True)
    (out / "stitch" / SERIES / "old.json").write_text("{}")
    got = stage.place_series(SERIES, out_root=out, workers=1)
    assert sorted(p.name for p in warp.iterdir()) == ["s1", "s2", "s3"]
    for s in ("s1", "s2", "s3"):
        assert sorted(p.name for p in (warp / s).iterdir()) == sorted(FILES)
    rec = out / "stitch" / SERIES
    assert sorted(p.name for p in rec.iterdir()) == ["pairs.json", "starts.json", "stitch", "whole"]
    assert sorted(p.name for p in (rec / "whole").iterdir()) == ["correction.npz", "fit.json", "frame.json",
                                                                  "keep.png", "page.png"]
    assert (rec / "stitch" / "noise_model.json").exists() and (rec / "stitch" / "fit.json").exists()
    for f in rec.rglob("*.json"):                                   # strict JSON: no NaN or Infinity anywhere

        def no_constant(name, f=f):
            raise AssertionError(f"{f.name} holds {name}")
        json.loads(f.read_text(), parse_constant=no_constant)
    starts = json.loads((rec / "starts.json").read_text())
    assert starts["series"] == _START_INFO                          # the series' sizes and spread, as the start said
    assert starts["sheets"][f"{SERIES}/s1"]["values"] == [{"score": 311.0, "pairs": 4, "size_G": 9884.0, "votes": 2.5,
                                                            "from_start_ft": 40.0}]
    fit_doc = json.loads((rec / "whole" / "fit.json").read_text())
    assert [r["settled"] for r in fit_doc["stages"]] == [True] * 5 and fit_doc["stretch_spread"] == 0.0092
    for f in rec.rglob("*"):
        if f.is_file():
            b = f.read_bytes()
            assert b"123456789123" not in b and b"98765432101" not in b and b"probe" not in b, f
            assert str(tmp_path).encode() not in b, f
    assert got["ties"] == 0 and got["untied"] == [f"{SERIES}/s1", f"{SERIES}/s2", f"{SERIES}/s3"]
    assert set(got["sheets"]) == {f"{SERIES}/s1", f"{SERIES}/s2", f"{SERIES}/s3"}
    assert not any(p.name.startswith(".") for p in (out / "stitch").iterdir())


def test_a_refusal_while_writing_leaves_the_old_folders_as_they_were(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch)
    for s in ("s1", "s2", "s3"):
        _write_crossings(data, s)
    _write_reference(data)
    monkeypatch.setattr(rough, "known_starts", _rough_starts_apart)
    monkeypatch.setattr(whole, "fit_whole", _fake_whole())

    def write_two_then_refuse(out_dir, series, sheet, *a):
        if sheet == "s3":
            raise ValueError("1921/s3: refused while writing")
        _stub_write_sheet(out_dir, series, sheet, *a)
    monkeypatch.setattr(compose, "write_sheet", write_two_then_refuse)
    out = tmp_path / "out"
    (out / "warp" / SERIES / "s1").mkdir(parents=True)
    (out / "warp" / SERIES / "s1" / "warped.tif").write_text("old")
    with pytest.raises(ValueError, match="1921/s3: refused while writing"):
        stage.place_series(SERIES, out_root=out, workers=1)
    assert sorted(p.name for p in (out / "warp" / SERIES).iterdir()) == ["s1"]
    assert (out / "warp" / SERIES / "s1" / "warped.tif").read_text() == "old"
    assert not (out / "stitch").exists() or not any((out / "stitch").iterdir())


# ------------------------------------------------------------------------- the streets of a series

def _stub_read(net, sid, device, run_folder, run):
    """stub of wholesheet.read_sheet (the finder's network): the read of the page's two streets, stored as the finder
    stores a read"""
    street = plus_mask(SIZE, (100, 100), STREET_PX).astype(np.float32)
    f = wholesheet.paths(run_folder, sid)[0]
    read.save(f, np.stack([street, np.zeros_like(street)]))
    return {"seconds": 0.0, "read": f}


def test_the_streets_of_a_series_leave_a_duplicate_out_and_refuse_an_uncut_sheet_before_reading(tmp_path,
                                                                                                 monkeypatch):
    # s2 is a duplicate scan (left out, never refused); s3 has no frame cut (refused by name, nothing read)
    data = _world(tmp_path, monkeypatch, sheets=("s1", "s3"), dups={"s2": "s1"}, cut=("s1", "s2"))
    run = data / "find" / "runs" / streets.RUN
    run.mkdir(parents=True)
    (run / "model.pt").write_bytes(b"weights")

    def never(*a, **k):
        raise AssertionError("read before the refusal")
    monkeypatch.setattr(streets, "_network", never)
    monkeypatch.setattr(wholesheet, "read_sheet", never)
    with pytest.raises(ValueError) as e:
        streets.streets_series(SERIES, root=data, device="cpu")
    assert "1921/s3: no frame cut" in str(e.value) and "s2" not in str(e.value)
    assert not (data / "streets").exists() and not (run / "sheets").exists()

    # cut s3: both sheets read and their crossings written, the duplicate left out, a gone sheet's files removed
    (data / "frame" / SERIES / "s3").mkdir()
    Image.fromarray(np.zeros((SIZE, SIZE), np.uint8), "L").save(data / "frame" / SERIES / "s3" / "outside.png")
    (data / "streets" / SERIES).mkdir(parents=True)
    for f in ("gone.npz", "gone.json"):
        (data / "streets" / SERIES / f).write_text("old")
    monkeypatch.setattr(streets, "_network", lambda path: "net")
    monkeypatch.setattr(wholesheet, "read_sheet", _stub_read)
    assert streets.streets_series(SERIES, root=data, device="cpu") == {"s1": 1, "s3": 1}
    assert streets.series_sheets(SERIES) == ["s1", "s3"]
    assert sorted(p.name for p in (data / "streets" / SERIES).iterdir()) == ["s1.json", "s1.npz", "s3.json", "s3.npz"]
    meta = crossings.meta(crossings.path(data / "streets", SERIES, "s3"))
    assert meta["frame_cut_sha256"] == streets.sha256(data / "frame" / SERIES / "s3" / "outside.png")
    assert meta["model_sha256"] == streets.sha256(run / "model.pt")
    assert meta["read_sha256"] == streets.sha256(run / "sheets" / SERIES / "s3.npz")
    assert meta["run"] == streets.RUN and meta["crossings"] == 1


def _add_map_page(sheet, map_type):
    with open(config.INPUTS_DIR / "page_kinds.csv", "a") as f:
        f.write(f"{SERIES},{sheet},map,,,d,test,0,test,{map_type},test\n")


def test_only_the_zoning_map_pages_that_are_not_duplicates_are_sheets_of_a_series(tmp_path, monkeypatch):
    # s1 zoning; s2 a duplicate zoning scan; h height; g sign
    _world(tmp_path, monkeypatch, sheets=("s1",), dups={"s2": "s1"})
    _add_map_page("h", "height")
    _add_map_page("g", "sign")
    assert streets.series_sheets(SERIES) == ["s1"]


@pytest.mark.parametrize("map_type", ["", "zonning"])
def test_a_map_page_with_a_blank_or_unknown_type_is_refused_by_name(tmp_path, monkeypatch, map_type):
    _world(tmp_path, monkeypatch, sheets=("s1",))
    _add_map_page("s9", map_type)
    with pytest.raises(ValueError, match="s9"):
        streets.series_sheets(SERIES)


def test_a_series_with_no_zoning_page_is_refused_by_the_streets_and_the_placement(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch)
    path = config.INPUTS_DIR / "page_kinds.csv"
    path.write_text(path.read_text().replace(",zoning,test", ",height,test"))
    _refuse_if_reached(monkeypatch)
    with pytest.raises(ValueError, match=SERIES):
        streets.streets_series(SERIES, root=data, device="cpu")
    with pytest.raises(ValueError, match=SERIES):
        stage.place_series(SERIES, out_root=tmp_path / "out", workers=1)


# ------------------------------------------------------------------------- the stitch's path, and no tie at all

def test_the_stage_path_places_a_usable_series():
    # synth_chain: A-B-C, a usable bent fit (place_synthetic); fit_joint -> require_usable -> placements
    sheets, ev = synth_chain()
    fit, placed = stage.stitch_sheets(sheets, ev)
    assert fit.fitted and not fit.untied and sorted(placed) == ["A", "B", "C"]
    q = np.array([[100.0, 200.0], [2000.0, 3000.0]])
    for k in placed:
        assert np.allclose(placed[k].sim.to_world(q), fit.sims[k].to_world(q))


@pytest.mark.parametrize("which", ["two sheets, no tie", "one sheet"])
def test_a_series_with_no_tie_places_each_sheet_from_its_rough_start_through_the_whole(which):
    sheets = two_far_apart() if which == "two sheets, no tie" else {"A": two_far_apart()["A"]}
    fit, placed = stage.stitch_sheets(sheets, empty_evidence())
    assert not fit.fitted and fit.untied == list(sheets)
    shift = (3.0, -2.0)                                        # the whole's correction, frame px
    wf = _fake_whole(shift)("s", placed, sheets, 0.0092)
    comps = compose.finals(fit, wf.grid, wf.correction)
    q = np.array([[10.0, 20.0], [1200.0, 3000.0], [2549.0, 0.0]])
    for k, s in sheets.items():
        # r' + c = r, so the world point is the rough start's moved by -c frame px (x right, rows down)
        want = s.stiff.to_world(q) + wf.grid.ft * np.array([-shift[0], shift[1]])
        assert np.allclose(comps[k].to_world(q), want, atol=1e-6)


def test_the_whole_cut_off_by_its_step_limit_is_refused_by_stage(monkeypatch):
    # the ruling on the whole's fit: a stage that used all ITERS steps did not settle; the stage names it
    sheets = two_far_apart()
    fit, placed = stage.stitch_sheets(sheets, empty_evidence())
    monkeypatch.setattr(whole, "fit_whole", _fake_whole(steps=probabilistic.ITERS))
    with pytest.raises(ValueError, match=r"warp-1921: .*step limit.*stage\(s\) 0 \(.*nothing placed"):
        stage.warp_whole(SERIES, placed, sheets, 0.0092)
    monkeypatch.setattr(whole, "fit_whole", _fake_whole(steps=probabilistic.ITERS - 1))
    wf = stage.warp_whole(SERIES, placed, sheets, 0.0092)
    assert [r["settled"] for r in wf.info["stages"]] == [True] * 5


def test_the_series_command_prints_the_refusal_and_exits_1(tmp_path, monkeypatch):
    from find_fixtures import invoke
    _world(tmp_path, monkeypatch)
    r = invoke(["place", "series", SERIES, "--out", str(tmp_path / "out")])
    assert r.exit_code == 1 and "1921/s1: no street crossings" in r.output and "streets-1921" in r.output
    assert _nothing_written(tmp_path / "out")


# ------------------------------------------------------------------------- fix round 1: a tied series, the gate

def _three_ready(tmp_path, monkeypatch, sheets=("s1", "s2", "s3"), districts=None):
    """the world with every sheet's crossings and the reference written"""
    data = _world(tmp_path, monkeypatch, sheets=sheets)
    for s in sheets:
        _write_crossings(data, s)
    _write_reference(data)
    if districts is not None:
        rows = (config.INPUTS_DIR / "page_kinds.csv").read_text().splitlines()
        (config.INPUTS_DIR / "page_kinds.csv").write_text(
            "\n".join(r.replace(",d,test", f",{districts[r.split(',')[1]]},test") if r.split(",")[1] in districts
                      else r for r in rows) + "\n")
    return data


def _tied_world(tmp_path, monkeypatch, shift_px=(0.0, 0.0)):
    """the world with sheets A, B, C tied as synth_chain's usable series (place_synthetic): its rough starts and ties
    stubbed in by name (the world's 201 px pages are too small to tie by themselves), the whole's GPU warp stubbed
    (`_fake_whole(shift_px)`). Returns (sid by sheet, the ties)."""
    _three_ready(tmp_path, monkeypatch, sheets=("A", "B", "C"))
    sheets, ev = synth_chain()
    sid = {k: f"{SERIES}/{k}" for k in sheets}
    ties = [pairs.Tie(sid[a], n, sid[b], n, pa, pb, float(math.sqrt(area / math.pi)))
            for n, (a, pa, b, pb, area) in enumerate(zip(ev.a, ev.pa, ev.b, ev.pb, ev.chance_area_ft2))]
    monkeypatch.setattr(rough, "known_starts", lambda inputs, city, allow: ({
        sid[k]: rough.RoughStart(s.stiff, 0, 1, 4, [{"score": 1.0, "pairs": 4, "size_G": 9884.0, "votes": 1.0,
                                                     "from_start_ft": 0.0}]) for k, s in sheets.items()}, _START_INFO))
    # the stage pairs by seam (pairs.pair_seams, 2026-11-30); one stubbed seam per pair of sheets the ties join
    seams = [pairs.SeamRecord(a, b, [t for t in ties if (t.a, t.b) == (a, b)], {"status": "stub"})
             for a, b in sorted({(t.a, t.b) for t in ties})]
    monkeypatch.setattr(pairs, "pair_seams", lambda sheets_in, cvec: seams)
    monkeypatch.setattr(whole, "fit_whole", _fake_whole(shift_px))
    return sid, ties


def test_a_tied_series_goes_through_the_stage_and_its_record_is_strict_json(tmp_path, monkeypatch):
    # I1 (a): synth_chain's usable tied series A-B-C (place_synthetic) through place_series: its rough starts and ties
    # stubbed in by name (the world's pages are too small to tie), the joint fit, placements, record and stitch
    # records real; the whole's GPU warp and gdalwarp stubbed
    sid, ties = _tied_world(tmp_path, monkeypatch)
    monkeypatch.setattr(compose, "write_sheet", _stub_write_sheet)
    out = tmp_path / "out"
    got = stage.place_series(SERIES, out_root=out, workers=1)
    assert got["ties"] == len(ties) > 0 and got["fitted"] and got["untied"] == []
    assert all(s["ties"] > 0 and not s["untied"] for s in got["sheets"].values())
    rec = out / "stitch" / SERIES
    for f in rec.rglob("*.json"):
        _strict(f)
    assert len(_strict(rec / "pairs.json")["ties"]) == len(ties)
    assert [(s["a"], s["b"]) for s in _strict(rec / "pairs.json")["seams"]] == sorted({(t.a, t.b) for t in ties})
    doc = _strict(rec / "stitch" / "fit.json")
    assert doc["fitted"] and doc["converged"] and not doc["on_bound"] and doc["untied"] == []
    for s in ("A", "B", "C"):
        written = json.loads((out / "warp" / SERIES / s / "scores.json").read_text())
        assert written["ties"] > 0 and written["group"] == sorted(sid.values())


def test_the_whole_s_resolution_is_its_own_when_no_series_sets_it(tmp_path, monkeypatch):
    # place_series hands fit_whole None unless a series sets the resolution: the whole's own (whole.frame_ft)
    _tied_world(tmp_path, monkeypatch)
    monkeypatch.setattr(compose, "write_sheet", _stub_write_sheet)
    fake, seen = _fake_whole(), []

    def recording(series, placed, sheets, stretch_spread, ft=None):
        seen.append(ft)
        return fake(series, placed, sheets, stretch_spread, ft)
    monkeypatch.setattr(whole, "fit_whole", recording)
    stage.place_series(SERIES, out_root=tmp_path / "default", workers=1)
    assert seen == [None]
    grid = json.loads((tmp_path / "default" / "stitch" / SERIES / "whole" / "frame.json").read_text())["grid"]
    assert grid["ft"] == whole.frame_ft(synth_chain()[0])


def _recording_whole(monkeypatch):
    """fit_whole stubbed (`_fake_whole`), recording each call's `ft`"""
    fake, seen = _fake_whole(), []

    def recording(series, placed, sheets, stretch_spread, ft=None):
        seen.append(ft)
        return fake(series, placed, sheets, stretch_spread, ft)
    monkeypatch.setattr(whole, "fit_whole", recording)
    return seen


def test_the_series_that_sets_the_resolution_keeps_its_own_whole(tmp_path, monkeypatch):
    # decision of 2026-12-01: every switched series' whole at the resolution of `whole_from`'s whole by its own rule;
    # `whole_from` itself is placed exactly as before (fit_whole gets None: its own `frame_ft`), its resolution never
    # computed a second time
    _tied_world(tmp_path, monkeypatch)
    monkeypatch.setattr(compose, "write_sheet", _stub_write_sheet)
    seen = _recording_whole(monkeypatch)
    monkeypatch.setattr(stage, "whole_resolution", lambda *a: pytest.fail("computed for the series that sets it"))
    stage.place_series(SERIES, out_root=tmp_path / "own", workers=1, whole_from=SERIES)
    stage.place_series(SERIES, out_root=tmp_path / "none", workers=1)
    assert seen == [None, None]
    assert _tree(tmp_path / "own") == _tree(tmp_path / "none")


def test_another_series_is_warped_at_the_resolution_of_the_series_that_sets_it(tmp_path, monkeypatch):
    _tied_world(tmp_path, monkeypatch)
    monkeypatch.setattr(compose, "write_sheet", _stub_write_sheet)
    seen, asked = _recording_whole(monkeypatch), []
    setter_ft = 2 * FT_PER_PX                              # test-only: any ft other than the series' own

    def resolution(source, city, allow):
        asked.append(source)
        return setter_ft
    monkeypatch.setattr(stage, "whole_resolution", resolution)
    stage.place_series(SERIES, out_root=tmp_path / "out", workers=1, whole_from="setter")
    assert asked == ["setter"] and seen == [setter_ft]
    assert json.loads((tmp_path / "out" / "stitch" / SERIES / "whole" / "frame.json").read_text())["grid"]["ft"] == \
        setter_ft


def test_the_resolution_of_a_series_is_its_own_whole_s_rule_on_its_rough_starts(tmp_path, monkeypatch):
    # whole_resolution(S) is what warp-S hands fit_whole's own rule: frame_ft over its sheets' rough starts
    _tied_world(tmp_path, monkeypatch)
    city, allow, _ = stage.reference()
    sheets, _ = synth_chain()
    assert len({s.ft_per_px for s in sheets.values()}) > 1                 # the median picks among different scales
    assert stage.whole_resolution(SERIES, city, allow) == whole.frame_ft(sheets)


def test_the_series_that_sets_the_resolution_is_refused_by_name_when_a_page_or_its_crossings_are_missing(tmp_path,
                                                                                                        monkeypatch):
    # its crossings, frame cuts and pages (each frame cut is checked against its page's size) are read
    data = _three_ready(tmp_path, monkeypatch)
    _refuse_if_reached(monkeypatch)
    city, allow, _ = stage.reference()
    (data / "work" / SERIES / "s1" / "page.png").unlink()
    (data / "streets" / SERIES / "s2.npz").unlink()
    with pytest.raises(ValueError, match=rf"(?s){SERIES}/s1: no page image.*{SERIES}/s2: no street crossings.*"
                                         rf"streets-{SERIES}"):
        stage.whole_resolution(SERIES, city, allow)


def test_the_command_names_the_series_that_sets_the_resolution(tmp_path, monkeypatch):
    from find_fixtures import invoke
    from sfzmaps.place import switch
    _world(tmp_path, monkeypatch)
    calls = []

    def reached(series, **kwargs):
        calls.append(kwargs)
        raise ValueError("stage reached")
    monkeypatch.setattr(stage, "place_series", reached)
    r = invoke(["place", "series", SERIES])
    assert r.exit_code == 1 and "stage reached" in r.output
    assert calls == [{"whole_from": switch.WHOLE_FT_SERIES}]


def test_the_record_holds_every_seam_as_pair_seams_gave_it(tmp_path, monkeypatch, caplog):
    sid, ties = _tied_world(tmp_path, monkeypatch)
    monkeypatch.setattr(compose, "write_sheet", _stub_write_sheet)
    out = tmp_path / "out"
    with caplog.at_level("INFO", logger=stage.log.name):
        stage.place_series(SERIES, out_root=out, workers=1)
    text = (out / "stitch" / SERIES / "pairs.json").read_text()
    doc = _strict(out / "stitch" / SERIES / "pairs.json")
    assert [(s["a"], s["b"]) for s in doc["seams"]] == sorted({(t.a, t.b) for t in ties})
    assert all(s["status"] == "stub" for s in doc["seams"]) and len(doc["ties"]) == len(ties)
    assert doc["seams_margin"] == stage.SEAMS_MARGIN and str(tmp_path) not in text
    seams = sorted({(t.a, t.b) for t in ties})
    logged = [r.getMessage() for r in caplog.records if " seam " in r.getMessage()]
    assert logged == [f"{SERIES}: seam {a}|{b}: stub, {sum((t.a, t.b) == (a, b) for t in ties)} ties"
                      for a, b in seams]


def test_a_seam_s_log_line_gives_its_status_ties_and_each_side_s_offset_turn_and_margin():
    # the made-up two-sheet seam of test_place_pairs (b's rough start OFFSET_FT off), paired for real
    sheets, _ = synth_two_sheets(offset_ft=OFFSET_FT)
    (s,) = pairs.pair_seams(sheets, fingerprint.cells_vec(allowance_table()))
    a, b = s.record["from_a"], s.record["from_b"]
    assert stage.seam_line(s) == (
        f"seam {s.a}|{s.b}: paired, {len(s.ties)} ties; "
        f"from_a offset ({a['offset_ft'][0]:.1f}, {a['offset_ft'][1]:.1f}) ft, turn {a['turn_deg']:.3f} deg, "
        f"margin {a['margin_nats']:.1f} nats; "
        f"from_b offset ({b['offset_ft'][0]:.1f}, {b['offset_ft'][1]:.1f}) ft, turn {b['turn_deg']:.3f} deg, "
        f"margin {b['margin_nats']:.1f} nats")


def test_an_unusable_fit_is_refused_by_the_stage_and_nothing_is_written(tmp_path, monkeypatch):
    # I1 (b): the stage's only gate on the joint fit is stitch.require_usable
    _three_ready(tmp_path, monkeypatch)
    monkeypatch.setattr(rough, "known_starts", _rough_starts_apart)
    real = stitch.fit_joint

    def on_a_bound(sheets, evidence, bend):
        return dataclasses.replace(real(sheets, evidence, bend=bend), fitted=True, converged=True,
                                   on_bound=["sigma_ft crossings"])
    monkeypatch.setattr(stitch, "fit_joint", on_a_bound)

    def reached(*a, **k):
        raise AssertionError("the stage went past the gate")
    monkeypatch.setattr(whole, "fit_whole", reached)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"sigma_ft crossings on a bound.*nothing placed"):
        stage.place_series(SERIES, out_root=out, workers=1)
    assert _nothing_written(out)


def test_the_record_is_written_before_the_composites(tmp_path, monkeypatch):
    _three_ready(tmp_path, monkeypatch)
    monkeypatch.setattr(rough, "known_starts", _rough_starts_apart)
    monkeypatch.setattr(whole, "fit_whole", _fake_whole())
    out = tmp_path / "out"
    seen = []

    def check_then_write(out_dir, *a):
        new = out / "stitch" / f".{SERIES}.new"
        seen.append(all((new / f).is_file() for f in ("starts.json", "pairs.json", "stitch/fit.json",
                                                       "whole/fit.json", "whole/correction.npz")))
        _stub_write_sheet(out_dir, *a)
    monkeypatch.setattr(compose, "write_sheet", check_then_write)
    stage.place_series(SERIES, out_root=out, workers=1)
    assert seen == [True, True, True]


def test_a_sheet_whose_district_is_unknown_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    _three_ready(tmp_path, monkeypatch, districts={"s2": "nowhere"})
    _refuse_if_reached(monkeypatch)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"1921/s2: inputs/districts.csv has no district named 'nowhere'"):
        stage.place_series(SERIES, out_root=out, workers=1)
    assert _nothing_written(out)


def test_a_sheet_with_no_way_up_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    _three_ready(tmp_path, monkeypatch)
    rows = (config.INPUTS_DIR / "page_kinds.csv").read_text().replace(f"{SERIES},s3,map,,,d,test,0,test,zoning,test",
                                                                      f"{SERIES},s3,map,,,d,test,,,zoning,test")
    (config.INPUTS_DIR / "page_kinds.csv").write_text(rows)
    _refuse_if_reached(monkeypatch)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"1921/s3: no way up in inputs/page_kinds.csv"):
        stage.place_series(SERIES, out_root=out, workers=1)
    assert _nothing_written(out)


def test_a_sheet_with_no_print_turn_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    _three_ready(tmp_path, monkeypatch, districts={"s2": "e"})
    (config.INPUTS_DIR / "districts.csv").write_text(
        "district,west,south,east,north\nd,-122.52,37.70,-122.35,37.82\ne,-122.52,37.70,-122.35,37.82\n")
    _refuse_if_reached(monkeypatch)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"1921/s2: no print turn in inputs/print_turns.csv \(its `print_turn`"):
        stage.place_series(SERIES, out_root=out, workers=1)
    assert _nothing_written(out)


def test_a_sheet_without_its_erased_page_is_refused_by_name(tmp_path, monkeypatch):
    # m2: the whole reads erased.png minutes later; it is checked with the frame cut, up front
    data = _three_ready(tmp_path, monkeypatch)
    (data / "frame" / SERIES / "s1" / "erased.png").unlink()
    _refuse_if_reached(monkeypatch)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"1921/s1: no frame cut \(.*erased\.png\).*sfzmaps build streets-1921"):
        stage.place_series(SERIES, out_root=out, workers=1)
    assert _nothing_written(out)


# ------------------------------------------------------------------------- fix round 1: workers, the swap

def _run_real(tmp_path, monkeypatch, name, workers):
    """the three-sheet world placed with the real composites and files (gdalwarp), `workers` at a time"""
    monkeypatch.setattr(rough, "known_starts", _rough_starts_apart)
    monkeypatch.setattr(whole, "fit_whole", _fake_whole((3.0, -2.0)))
    out = tmp_path / name
    stage.place_series(SERIES, out_root=out, workers=workers)
    return out


def test_one_worker_and_several_write_the_same_bytes(tmp_path, monkeypatch):
    # I2: the sheets are composed side by side in spawned workers; neither their number nor their order reaches a
    # file. On the TIED world (synth_chain), so every sheet is bent and its composite goes through the stitch grid;
    # the real composites and files (gdalwarp)
    _tied_world(tmp_path, monkeypatch, shift_px=(3.0, -2.0))
    one = tmp_path / "one"
    three = tmp_path / "three"
    got = stage.place_series(SERIES, out_root=one, workers=1)
    again = stage.place_series(SERIES, out_root=three, workers=3)
    a, b = _tree(one), _tree(three)
    assert sorted(a) == sorted(b) and a == b
    assert {k.split("/")[2] for k in a if k.startswith("warp/")} == {"A", "B", "C"}
    assert {"correction.npz", "scores.json", "transform.json", "warped.tif"} <= {
        k.split("/")[-1] for k in a if k.startswith(f"warp/{SERIES}/A/")}
    assert got["ties"] > 0 and not got["untied"] and _strict(one / "stitch" / SERIES / "stitch" / "fit.json")["bend"]
    for s in ("A", "B", "C"):
        scores = json.loads(a[f"warp/{SERIES}/{s}/scores.json"])
        mine = got["sheets"][f"{SERIES}/{s}"]
        assert mine == {**again["sheets"][f"{SERIES}/{s}"], "seconds": mine["seconds"]}
        # the worker returns the errors as scores.json names them: the total and its two terms (compose.SheetCorrection:
        # error_px = stitch_error_px + grid_error_px; scores.json's "error_px" is checked once write_sheet writes it)
        for k in ("grid_error_px", "stitch_error_px", "error_px"):
            assert mine[k] == scores[k], k
        assert mine["error_px"] == pytest.approx(mine["grid_error_px"] + mine["stitch_error_px"], rel=1e-12)
        assert mine["stitch_error_px"] > 0                     # bent: the stitch grid's own error is measured


def test_a_sheet_failing_in_a_worker_is_named_and_nothing_is_written(tmp_path, monkeypatch):
    data = _three_ready(tmp_path, monkeypatch)
    (data / "work" / SERIES / "s2" / "page.json").unlink()            # write_sheet fails on s2, in its worker
    out = tmp_path / "out"
    (out / "warp" / SERIES / "s1").mkdir(parents=True)
    (out / "warp" / SERIES / "s1" / "warped.tif").write_text("old")
    with pytest.raises(ValueError) as e:
        _run_real(tmp_path, monkeypatch, "out", 3)
    lines = str(e.value).splitlines()
    assert lines[0].startswith("1921/s2: ") and lines[-1] == "nothing placed" and len(lines) == 2, lines
    assert _tree(out / "warp") == {f"{SERIES}/s1/warped.tif": b"old"}
    assert not (out / "stitch").exists() or not any((out / "stitch").iterdir())


def test_a_failed_swap_leaves_the_old_series_whole(tmp_path, monkeypatch):
    # m1: every sheet is written under one new series folder and swapped in with one rename; a kill in the swap
    # (here: the swap raising) leaves the old series as it was, none of its sheets mixed with new ones
    _three_ready(tmp_path, monkeypatch)
    monkeypatch.setattr(rough, "known_starts", _rough_starts_apart)
    monkeypatch.setattr(whole, "fit_whole", _fake_whole())
    monkeypatch.setattr(compose, "write_sheet", _stub_write_sheet)
    out = tmp_path / "out"
    old = {f"{SERIES}/{s}/warped.tif": b"old" for s in ("s1", "s2", "stray")}
    for k, v in old.items():
        (out / "warp" / k).parent.mkdir(parents=True, exist_ok=True)
        (out / "warp" / k).write_bytes(v)

    def killed(new, final):
        raise KeyboardInterrupt("killed in the swap")
    monkeypatch.setattr(stage, "_swap_in", killed)
    with pytest.raises(KeyboardInterrupt):
        stage.place_series(SERIES, out_root=out, workers=1)
    assert _tree(out / "warp") == old


def test_the_swap_puts_the_old_folder_back_when_the_rename_fails(tmp_path):
    final = tmp_path / "1921"
    final.mkdir()
    (final / "a").write_text("old")
    with pytest.raises(FileNotFoundError):
        stage._swap_in(tmp_path / ".1921.new", final)                # no new folder: the rename fails
    assert _tree(tmp_path) == {"1921/a": b"old"}


def test_the_stitched_kind_is_the_one_compose_writes():
    assert compose.KIND == warpkind.STITCHED
