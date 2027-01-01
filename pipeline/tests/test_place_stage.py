"""Stage tests for `place.streets.streets_series` and `place.warp.place_series`.

Covers: named refusals before anything is read or written (missing/stale crossings, missing
frame cut, missing `today.npz`, missing neighbours), duplicate-scan exclusion, atomic folder
ownership and rollback on failure, and worker-count determinism.
"""
import json

import numpy as np
import pytest
from PIL import Image

from place_synthetic import plus_mask
from sfzmaps import config
from sfzmaps.find import read, wholesheet
from sfzmaps.frame import data as frame_data
from sfzmaps.place import data as place_data, join as join_run, look, streets, warp as stage
from sfzmaps.place.data import Similarity
coupled_warp = stage

SERIES = "1921"
SIZE, STREET_PX = 201, 14
FT_PER_PX = 5.0
FILES = ("correction.npz", "scores.json", "transform.json")


def _world(tmp_path, monkeypatch, sheets=("s1", "s2", "s3"), dups=None, cut=None, pages=None, neighbours=True):
    """Synthetic series with map pages, frame cuts, page_kinds.csv, and sheet_neighbours.csv."""
    data, inp = tmp_path / "data", tmp_path / "inputs"
    for mod, name, value in ((config, "DATA_DIR", data), (config, "INPUTS_DIR", inp), (config, "WORK_DIR", data / "work"),
                             (frame_data, "OUT", data / "frame"), (frame_data, "WORK", data / "work")):
        monkeypatch.setattr(mod, name, value)
    dups = dict(dups or {})
    inp.mkdir(parents=True)
    rows = ["series,sheet,kind,checked,maps,district,district_checked,way_up,way_up_checked",
            f"{SERIES},t0,text,,,,,,"]
    rows += [f"{SERIES},{s},map,,,d,test,0,test" for s in (*sheets, *dups)]
    (inp / "page_kinds.csv").write_text("\n".join(rows) + "\n")
    nb_rows = ["series,sheet,side,neighbour,source,checked"]
    if neighbours and len(sheets) >= 2:
        for a, b in zip(sheets, sheets[1:]):
            nb_rows.append(f"{SERIES},{a},E,{b},test,test")
            nb_rows.append(f"{SERIES},{b},W,{a},test,test")
    (inp / "sheet_neighbours.csv").write_text("\n".join(nb_rows) + "\n")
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
    return data


def _tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _write_crossings(data, sheet, frame_sha=None):
    c, info = streets.street_crossings(plus_mask(SIZE, (100, 100), STREET_PX))
    cut = data / "frame" / SERIES / sheet / "outside.png"
    place_data.save_crossings(place_data.crossings_path(data / "streets", SERIES, sheet), c,
                              {"frame_cut_sha256": frame_sha or streets.sha256(cut), **info})


def _write_reference(data):
    root = data / "placeref"
    pts = np.array([[6_000_000.0 + i * 220.0, 2_100_000.0 + j * 220.0] for i in range(4) for j in range(4)])
    place_data.save_city(root, place_data.City(pts, np.array(["today"] * len(pts)), [np.zeros((2, 2))]), 1.0, 2.0)


def _refuse_if_reached(monkeypatch):
    def reached(*a, **k):
        raise AssertionError("the stage went past its input checks")
    monkeypatch.setattr(join_run, "join_series", reached)


def _nothing_written(out):
    return not (out / "warp").exists() and not (out / "stitch").exists()


def _stub_join_and_fit(monkeypatch, sheets=("s1", "s2", "s3")):
    """Stub join_series and coupled_warp.fit_series so stage plumbing tests don't need full SF scans."""
    sims = {s: Similarity(FT_PER_PX, 0.0, np.array([6_000_000.0 + k * 1500.0, 2_102_000.0]))
            for k, s in enumerate(sheets)}

    def fake_join(series, out=None, previews=True):
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"placement-{series}.json").write_text(json.dumps({"series": series, "sheets": {}}))
        return {"series": series, "world": sims, "not_joined": {}}

    def fake_fit(series, placed=None):
        warps, keeps = {}, {}
        for s, sim in sims.items():
            shape = (SIZE, SIZE)
            A = coupled_warp._sim_to_affine(sim, shape)
            grid = coupled_warp.SheetGrid.for_page(shape, spacing=100.0)
            warps[s] = coupled_warp.SheetWarp(s, shape, A, grid, np.zeros((grid.n_nodes, 2)))
            kp = np.ones(shape, dtype=bool)
            kp[:, :5] = False
            keeps[s] = kp
        stats = {
            "n_sheets": len(warps), "n_nodes": sum(w.grid.n_nodes for w in warps.values()),
            "d_block_ft": 220.0, "n_seam_ties": 4, "seam_med_ft": 3.2, "seam_p90_ft": 6.1,
            "n_world_ties": 12, "world_med_ft": 4.5, "world_p90_ft": 9.0, "unstretched": [],
            "sheets": {s: {"n_world_ties": 4, "world_med_ft": 4.5, "max_delta_ft": 0.0} for s in warps},
        }
        return coupled_warp.CoupledFit(warps=warps, stats=stats), keeps

    monkeypatch.setattr(join_run, "join_series", fake_join)
    monkeypatch.setattr(coupled_warp, "fit_series", fake_fit)


def _stub_write_sheet(out_dir, series, sheet, warp, keep, series_stats):
    assert not out_dir.exists()
    out_dir.mkdir(parents=True)
    for f in FILES:
        (out_dir / f).write_text(json.dumps({"sheet": sheet, "chosen": coupled_warp.CHOSEN}))
    return {"pad_px": 0, "grid_spacing_px": 50.0, "world_med_ft": 4.5, "n_world_ties": 4, "seconds": 0.1}


# ------------------------------------------------------------------------- refusals before anything is written

def test_a_sheet_without_its_crossings_is_refused_by_name_before_anything_is_written(tmp_path, monkeypatch):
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


def test_missing_neighbours_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch, neighbours=False)
    for s in ("s1", "s2", "s3"):
        _write_crossings(data, s)
    _write_reference(data)
    _refuse_if_reached(monkeypatch)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"sheet_neighbours\.csv"):
        stage.place_series(SERIES, out_root=out, workers=1)
    assert _nothing_written(out)


def test_unjoined_sheet_is_refused_before_anything_is_written(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch)
    for s in ("s1", "s2", "s3"):
        _write_crossings(data, s)
    _write_reference(data)
    sims = {s: Similarity(FT_PER_PX, 0.0, np.array([6_000_000.0 + k * 1500.0, 2_102_000.0]))
            for k, s in enumerate(("s1", "s2"))}
    monkeypatch.setattr(join_run, "join_series", lambda series, out=None, previews=True: {
        "series": series, "world": sims, "not_joined": {"s3": "all neighbour pairs failed", "extra_su": "no neighbour"},
    })
    out = tmp_path / "out"
    with pytest.raises(ValueError) as e:
        stage.place_series(SERIES, out_root=out, workers=1)
    assert "1921/s3: not joined (all neighbour pairs failed)" in str(e.value)
    assert "extra_su" not in str(e.value) and str(e.value).endswith("\nnothing placed")
    assert not (out / "warp").exists()
    assert not (out / "stitch").exists() or not any((out / "stitch").iterdir())


def test_stage_runs_real_fit_series_with_only_today_npz_and_writes_street_ft_for_look(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch, sheets=("s1", "s2"))
    for s in ("s1", "s2"):
        _write_crossings(data, s)
    _write_reference(data)  # writes today.npz only (no allowances.json or stretch.json)
    sims = {
        "s1": Similarity(FT_PER_PX, 0.0, np.array([6_000_000.0, 2_101_000.0])),
        "s2": Similarity(FT_PER_PX, 0.0, np.array([6_000_600.0, 2_101_000.0])),
    }
    monkeypatch.setattr(join_run, "join_series", lambda series, out=None, previews=True: {
        "series": series, "world": sims, "not_joined": {},
    })
    monkeypatch.setattr(coupled_warp, "write_sheet", _stub_write_sheet)
    out = tmp_path / "out"
    got = stage.place_series(SERIES, out_root=out, workers=1)
    assert got["stats"]["street_ft"] > 0
    assert look.measured_street_ft(out, SERIES) == got["stats"]["street_ft"]


# ------------------------------------------------------------------------- atomic ownership, determinism, rollback

def test_folders_of_sheets_no_longer_placed_are_removed(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch, dups={"s4": "s3"})
    for s in ("s1", "s2", "s3"):
        _write_crossings(data, s)
    _write_reference(data)
    _stub_join_and_fit(monkeypatch)
    monkeypatch.setattr(coupled_warp, "write_sheet", _stub_write_sheet)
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
    assert sorted(p.name for p in rec.iterdir()) == ["join", "warp.json"]
    for f in rec.rglob("*.json"):
        json.loads(f.read_text(), parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))
        assert str(tmp_path) not in f.read_text()
    assert set(got["sheets"]) == {f"{SERIES}/s1", f"{SERIES}/s2", f"{SERIES}/s3"}
    assert not any(p.name.startswith(".") for p in (out / "stitch").iterdir())


def test_one_worker_and_several_write_the_same_bytes(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch)
    for s in ("s1", "s2", "s3"):
        _write_crossings(data, s)
    _write_reference(data)
    _stub_join_and_fit(monkeypatch)
    one, three = tmp_path / "one", tmp_path / "three"
    stage.place_series(SERIES, out_root=one, workers=1)
    stage.place_series(SERIES, out_root=three, workers=3)
    a, b = _tree(one), _tree(three)
    assert sorted(a) == sorted(b) and a == b
    assert {"correction.npz", "scores.json", "transform.json", "warped.tif", "warped_paper.tif"} <= {
        k.split("/")[-1] for k in a if k.startswith(f"warp/{SERIES}/s1/")}
    # write_rasters=False (Pass-1 bootstrap) writes only transforms/scores and skips GeoTIFF warping
    boot = tmp_path / "boot"
    stage.place_series(SERIES, out_root=boot, workers=1, write_rasters=False)
    boot_files = {p.name for p in (boot / "warp" / SERIES / "s1").iterdir()}
    assert boot_files == {"correction.npz", "scores.json", "transform.json"}


def test_a_sheet_failing_in_a_worker_is_named_and_nothing_is_written(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch)
    for s in ("s1", "s2", "s3"):
        _write_crossings(data, s)
    _write_reference(data)
    _stub_join_and_fit(monkeypatch)
    (data / "work" / SERIES / "s2" / "page.png").write_bytes(b"not a png")
    out = tmp_path / "out"
    (out / "warp" / SERIES / "s1").mkdir(parents=True)
    (out / "warp" / SERIES / "s1" / "warped.tif").write_text("old")
    with pytest.raises(ValueError) as e:
        stage.place_series(SERIES, out_root=out, workers=3)
    lines = str(e.value).splitlines()
    assert lines[0].startswith("1921/s2: ") and lines[-1] == "nothing placed" and len(lines) == 2, lines
    assert _tree(out / "warp") == {f"{SERIES}/s1/warped.tif": b"old"}
    assert not (out / "stitch").exists() or not any((out / "stitch").iterdir())


def test_the_swap_puts_the_old_folder_back_when_the_rename_fails(tmp_path):
    final = tmp_path / "1921"
    final.mkdir()
    (final / "a").write_text("old")
    with pytest.raises(FileNotFoundError):
        stage._swap_in(tmp_path / ".1921.new", final)
    assert _tree(tmp_path) == {"1921/a": b"old"}


# ------------------------------------------------------------------------- the streets of a series

def _stub_predict(net, sid, device, *, lum=None, keep=None):
    street = plus_mask(SIZE, (100, 100), STREET_PX).astype(np.float32)
    lv = read.levels(np.stack([street, np.zeros_like(street)]))
    return lv, 0.0


def test_the_streets_of_a_series_leave_a_duplicate_out_and_refuse_an_uncut_sheet_before_reading(tmp_path, monkeypatch):
    data = _world(tmp_path, monkeypatch, sheets=("s1", "s3"), dups={"s2": "s1"}, cut=("s1", "s2"))
    run = data / "find" / "runs" / streets.RUN
    run.mkdir(parents=True)
    (run / "model.pt").write_bytes(b"weights")

    def never(*a, **k):
        raise AssertionError("read before the refusal")
    monkeypatch.setattr(streets, "_network", never)
    monkeypatch.setattr(wholesheet, "predict_sheet", never)
    with pytest.raises(ValueError) as e:
        streets.streets_series(SERIES, root=data, device="cpu")
    assert "1921/s3: no frame cut" in str(e.value) and "s2" not in str(e.value)
    assert not (data / "streets").exists() and not (run / "sheets").exists()

    (data / "frame" / SERIES / "s3").mkdir()
    Image.fromarray(np.zeros((SIZE, SIZE), np.uint8), "L").save(data / "frame" / SERIES / "s3" / "outside.png")
    (data / "streets" / SERIES).mkdir(parents=True)
    for f in ("gone.npz", "gone.json"):
        (data / "streets" / SERIES / f).write_text("old")
    monkeypatch.setattr(streets, "_network", lambda path: "net")
    monkeypatch.setattr(wholesheet, "predict_sheet", _stub_predict)
    assert streets.streets_series(SERIES, root=data, device="cpu") == {"s1": 1, "s3": 1}
    assert streets.series_sheets(SERIES) == ["s1", "s3"]
    assert sorted(p.name for p in (data / "streets" / SERIES).iterdir()) == ["s1.json", "s1.npz", "s3.json", "s3.npz"]
    assert sorted(p.name for p in (run / "sheets" / SERIES).iterdir()) == ["s1.npz", "s3.npz"]
    meta = place_data.crossings_meta(place_data.crossings_path(data / "streets", SERIES, "s3"))
    assert meta["frame_cut_sha256"] == streets.sha256(data / "frame" / SERIES / "s3" / "outside.png")
    assert meta["model_sha256"] == streets.sha256(run / "model.pt")
    assert meta["read_sha256"] == streets.sha256(run / "sheets" / SERIES / "s3.npz")
    assert meta["run"] == streets.RUN and meta["crossings"] == 1

    # Parallel workers produce identical crossings bytes to serial workers, and save_reads=False skips heatmaps.
    data_serial = tmp_path / "serial"
    (data_serial / "find" / "runs" / streets.RUN).mkdir(parents=True)
    (data_serial / "find" / "runs" / streets.RUN / "model.pt").write_bytes(b"weights")
    assert streets.streets_series(SERIES, root=data_serial, device="cpu", workers=1) == {"s1": 1, "s3": 1}

    data_no_reads = tmp_path / "no_reads"
    (data_no_reads / "find" / "runs" / streets.RUN).mkdir(parents=True)
    (data_no_reads / "find" / "runs" / streets.RUN / "model.pt").write_bytes(b"weights")
    assert streets.streets_series(SERIES, root=data_no_reads, device="cpu", save_reads=False, workers=2) == {
        "s1": 1, "s3": 1,
    }
    assert not (data_no_reads / "find" / "runs" / streets.RUN / "sheets").exists()
    assert sorted(p.name for p in (data_no_reads / "streets" / SERIES).iterdir()) == [
        "s1.json", "s1.npz", "s3.json", "s3.npz",
    ]
    for sh in ("s1", "s3"):
        assert (data_no_reads / "streets" / SERIES / f"{sh}.npz").read_bytes() == (
            data_serial / "streets" / SERIES / f"{sh}.npz"
        ).read_bytes()
    assert "read_sha256" not in place_data.crossings_meta(
        place_data.crossings_path(data_no_reads / "streets", SERIES, "s3")
    )
