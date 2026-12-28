"""Stage tests for `place.streets.streets_series` and `place.warp.place_series`.

Covers: named refusals before anything is read or written (missing/stale crossings, missing
frame cut, missing `today.npz`, missing neighbours), duplicate-scan exclusion, atomic folder
ownership and rollback on failure, and worker-count determinism.
"""
import json
import math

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

def _stub_read(net, sid, device, run_folder, run):
    street = plus_mask(SIZE, (100, 100), STREET_PX).astype(np.float32)
    f = wholesheet.paths(run_folder, sid)[0]
    read.save(f, np.stack([street, np.zeros_like(street)]))
    return {"seconds": 0.0, "read": f}


def test_the_streets_of_a_series_leave_a_duplicate_out_and_refuse_an_uncut_sheet_before_reading(tmp_path, monkeypatch):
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
    meta = place_data.crossings_meta(place_data.crossings_path(data / "streets", SERIES, "s3"))
    assert meta["frame_cut_sha256"] == streets.sha256(data / "frame" / SERIES / "s3" / "outside.png")
    assert meta["model_sha256"] == streets.sha256(run / "model.pt")
    assert meta["read_sha256"] == streets.sha256(run / "sheets" / SERIES / "s3.npz")
    assert meta["run"] == streets.RUN and meta["crossings"] == 1


# ------------------------------------------------------------------------- global bidirectional affine Stage 0

def test_fit_coupled_escapes_periodic_grid_local_optimum_with_anisotropic_stretch():
    """A stretched Manhattan grid initialized 2 blocks off snaps to the true coastline via bidirectional affine cost."""
    # World grid: 14 avenues (300 ft apart) x 12 streets (600 ft apart) + park cutout (missing 3x3 interior crossings)
    d_x, d_y = 300.0, 600.0
    world_pts = []
    for i in range(14):
        for j in range(12):
            if 5 <= i <= 7 and 4 <= j <= 6:
                continue  # park cutout breaks periodic symmetry
            world_pts.append([6_000_000.0 + i * d_x, 2_100_000.0 + j * d_y])
    city_xy = np.array(world_pts, dtype=np.float64)

    # Sheet covers avenues 0..9, streets 0..10 at 3.0 ft/px in X and 3.12 ft/px in Y (+4% anisotropic stretch!)
    sx_true, sy_true = 3.0, 3.12
    sheet_world = city_xy[(city_xy[:, 0] <= 6_000_000.0 + 9 * d_x + 1.0) & (city_xy[:, 1] <= 2_100_000.0 + 10 * d_y + 1.0)]
    origin_w = np.array([5_999_700.0, 2_100_000.0 + 10.5 * d_y])
    px = np.column_stack([
        (sheet_world[:, 0] - origin_w[0]) / sx_true,
        (origin_w[1] - sheet_world[:, 1]) / sy_true,
    ])
    h, w = int(math.ceil(px[:, 1].max() + 120)), int(math.ceil(px[:, 0].max() + 120))
    keep = np.ones((h, w), dtype=bool)

    # Bad rough placement: isotropic scale AND shifted 2 avenues west (-600 ft) + 1 street south (-600 ft)
    sim_bad = Similarity(3.04, 0.0, np.array([origin_w[0] - 2.0 * d_x, origin_w[1] - 1.0 * d_y]))
    fit = coupled_warp.fit_coupled(["s1"], [], {"s1": px}, {"s1": sim_bad}, {"s1": (h, w)}, city_xy, keeps={"s1": keep})
    err = np.hypot(*(fit.warps["s1"].to_world(px) - sheet_world).T)
    assert float(np.median(err)) < 5.0
    assert float(err.max()) < 15.0


def test_fit_coupled_snaps_sparse_sheet_using_bidirectional_neighbour_seam():
    """A sparse sheet (like 1921 Lake Merced) shifted 1 block into its northern neighbour snaps back via seam cost."""
    d_x, d_y = 300.0, 600.0
    city_xy = np.array(
        [[6_000_000.0 + i * d_x, 2_100_000.0 + j * d_y] for i in range(12) for j in range(14)],
        dtype=np.float64,
    )
    scale = 4.0
    # North sheet s_north covers j=4..13 (120 crossings, dense)
    w_north = city_xy[city_xy[:, 1] >= 2_100_000.0 + 4 * d_y - 1.0]
    org_n = np.array([5_999_600.0, 2_100_000.0 + 13.5 * d_y])
    px_n = np.column_stack([(w_north[:, 0] - org_n[0]) / scale, (org_n[1] - w_north[:, 1]) / scale])
    shape_n = (int(math.ceil(px_n[:, 1].max() + 80)), int(math.ceil(px_n[:, 0].max() + 80)))
    keep_n = np.ones(shape_n, dtype=bool)

    # Sparse south sheet s_south covers j=4..6 at top of sheet (36 crossings), bottom half is unbuilt (empty paper)
    w_south = city_xy[(city_xy[:, 1] >= 2_100_000.0 + 4 * d_y - 1.0) & (city_xy[:, 1] <= 2_100_000.0 + 6 * d_y + 1.0)]
    org_s = np.array([5_999_600.0, 2_100_000.0 + 6.5 * d_y])
    px_s = np.column_stack([(w_south[:, 0] - org_s[0]) / scale, (org_s[1] - w_south[:, 1]) / scale])
    shape_s = (int(math.ceil(px_s[:, 1].max() + 800)), int(math.ceil(px_s[:, 0].max() + 80)))
    keep_s = np.ones(shape_s, dtype=bool)

    sim_n = Similarity(scale, 0.0, org_n)
    # Shift sparse south sheet 1 full block (+600 ft) north into s_north
    sim_s_bad = Similarity(scale, 0.0, org_s + np.array([0.0, d_y]))
    fit = coupled_warp.fit_coupled(
        ["s_north", "s_south"], [("s_north", "s_south")],
        {"s_north": px_n, "s_south": px_s},
        {"s_north": sim_n, "s_south": sim_s_bad},
        {"s_north": shape_n, "s_south": shape_s},
        city_xy,
        keeps={"s_north": keep_n, "s_south": keep_s},
    )
    err_s = np.hypot(*(fit.warps["s_south"].to_world(px_s) - w_south).T)
    assert float(np.median(err_s)) < 10.0


def test_fit_coupled_keeps_abutting_sheets_in_place_regardless_of_order():
    """Cleanly abutting sheets (0 overlapping crossings) stay put instead of sliding onto each other."""
    d_x, d_y = 300.0, 600.0
    world_pts = [
        [6_000_000.0 + i * d_x, 2_100_000.0 + j * d_y]
        for i in range(14) for j in range(14)
        if not (5 <= i <= 7 and 2 <= j <= 3)
    ]
    city_xy = np.array(world_pts, dtype=np.float64)
    scale = 4.0
    # s_north covers j=7..13 (98 crossings, dense), s_south covers j=0..5 (56 crossings, sparse): 0 overlap!
    w_north = city_xy[city_xy[:, 1] >= 2_100_000.0 + 7 * d_y - 1.0]
    w_south = city_xy[city_xy[:, 1] <= 2_100_000.0 + 5 * d_y + 1.0]
    org_n = np.array([5_999_700.0, 2_100_000.0 + 13.4 * d_y])
    org_s = np.array([5_999_700.0, 2_100_000.0 + 5.4 * d_y])
    px_n = np.column_stack([(w_north[:, 0] - org_n[0]) / scale, (org_n[1] - w_north[:, 1]) / scale])
    px_s = np.column_stack([(w_south[:, 0] - org_s[0]) / scale, (org_s[1] - w_south[:, 1]) / scale])
    sh_n = (int(math.ceil(px_n[:, 1].max() + 40)), int(math.ceil(px_n[:, 0].max() + 40)))
    sh_s = (int(math.ceil(px_s[:, 1].max() + 40)), int(math.ceil(px_s[:, 0].max() + 40)))
    kn, ks = np.ones(sh_n, dtype=bool), np.ones(sh_s, dtype=bool)
    kn[:, :10] = False  # exercise non-trivial frame-cut mask
    ks[:, :10] = False
    sim_n, sim_s = Similarity(scale, 0.0, org_n), Similarity(scale, 0.0, org_s)

    for order in (["s_north", "s_south"], ["s_south", "s_north"]):
        fit = coupled_warp.fit_coupled(
            order, [("s_north", "s_south")],
            {"s_north": px_n, "s_south": px_s},
            {"s_north": sim_n, "s_south": sim_s},
            {"s_north": sh_n, "s_south": sh_s},
            city_xy,
            keeps={"s_north": kn, "s_south": ks},
        )
        assert float(np.median(np.hypot(*(fit.warps["s_north"].to_world(px_n) - w_north).T))) < 5.0
        assert float(np.median(np.hypot(*(fit.warps["s_south"].to_world(px_s) - w_south).T))) < 5.0


def test_fit_coupled_recovers_near_center_anisotropic_stretch_and_small_sparse_shift():
    """Full-affine deduplication retains near-center stretched candidates, and sparse refinement handles <0.35*d_block shifts."""
    d_x, d_y = 300.0, 600.0
    city_xy = np.array(
        [[6_000_000.0 + i * d_x, 2_100_000.0 + j * d_y]
         for i in range(36) for j in range(10)
         if not (16 <= i <= 18 and 4 <= j <= 6)],
        dtype=np.float64,
    )
    # 4% X stretch centered right at the sheet's true world centroid (0 ft center error, large corner stretch)
    sx, sy = 2.88, 3.00
    w_cen = city_xy.mean(axis=0)
    px = np.column_stack([(city_xy[:, 0] - w_cen[0]) / sx, (w_cen[1] - city_xy[:, 1]) / sy])
    px -= px.min(axis=0) - 40.0
    shape = (int(math.ceil(px[:, 1].max() + 40)), int(math.ceil(px[:, 0].max() + 40)))
    c_px = px.mean(axis=0)
    s_iso = 3.00
    sim_iso = Similarity(s_iso, 0.0, np.array([w_cen[0] - s_iso * c_px[0], w_cen[1] + s_iso * c_px[1]]))
    fit = coupled_warp.fit_coupled(["s1"], [], {"s1": px}, {"s1": sim_iso}, {"s1": shape}, city_xy)
    assert float(np.median(np.hypot(*(fit.warps["s1"].to_world(px) - city_xy).T))) < 5.0

    # Sparse sheet (n=40) starting 0.25 * d_block (75 ft) off recovers exact alignment
    sub_w = city_xy[(city_xy[:, 0] <= 6_000_000.0 + 7 * d_x + 1.0) & (city_xy[:, 1] <= 2_100_000.0 + 4 * d_y + 1.0)]
    org = np.array([5_999_700.0, 2_100_000.0 + 4.5 * d_y])
    px_sp = np.column_stack([(sub_w[:, 0] - org[0]) / 4.0, (org[1] - sub_w[:, 1]) / 4.0])
    sh_sp = (int(math.ceil(px_sp[:, 1].max() + 60)), int(math.ceil(px_sp[:, 0].max() + 60)))
    A_sp = coupled_warp._sim_to_affine(Similarity(4.0, 0.0, org + np.array([75.0, 0.0])), sh_sp)
    cands = coupled_warp._propose_sparse_candidates(px_sp, A_sp, sh_sp, city_xy, [], d_x)
    min_err = min(float(np.median(np.hypot(*(coupled_warp._apply_affine(px_sp, A) - sub_w).T))) for A in cands)
    assert min_err < 2.0


def test_affine_valid_rejects_nan_and_large_rotations():
    A0 = np.array([[3.0, 0.0], [0.0, -3.0], [6_000_000.0, 2_100_000.0]])
    assert coupled_warp._affine_valid(A0, A0)
    A_nan = A0.copy()
    A_nan[0, 0] = float("nan")
    assert not coupled_warp._affine_valid(A_nan, A0)
    A_flip180 = np.array([[-3.0, 0.0], [0.0, 3.0], [6_000_000.0, 2_100_000.0]])
    assert not coupled_warp._affine_valid(A_flip180, A0)
